"""General-alphabet (base-q) universal/constrained PBM design and thermodynamic gapped k-mer modeling.

Supports both canonical 4-letter Ex-uPBM arrays ({A, C, G, T}) and modified 6-letter 5mC
Mod-uPBM arrays ({A, C, M, W, G, T}, where M = 5-methylcytosine and W = G paired with 5mC,
with exact Watson-Crick + 5mC involution A<->T, C<->G, M<->W).

Capabilities:
  - General base-q encoding, double-stranded reverse-complement involution tables, and
    radix-tensor gapped k-mer projections (exact adjoint <M^T w, c> == <w, M c>).
  - QaryPrimalGkmModel: matrix-free GPU Conjugate-Gradient Ridge over q^l lookup tables
    (e.g., 6^8 = 1,679,616 methylated 8-mers in < 0.3 s).
  - OccupancyGkmModel: thermodynamic Langmuir occupancy model summing over sliding l-mer
    free energies v = M^T w with learned glass-to-solution positional steric weights alpha_t.
    Collapses to an exact (q^l,) free-energy lookup table v compatible with de Bruijn DP.
  - BiophysicalPwmBaseline: GPU PyTorch implementation of position-independent energetic
    Langmuir PWM (Bayer, O'Hagan, Miodownik & Afek, NAR 2025, Eq. 6-7) for head-to-head
    comparison against higher-order gapped k-mer free energies.
  - Native base-q Eulerian de Bruijn cycle & synthesis/hairpin-safe Mod-uPBM probe designer:
    eliminates the GF(7^7) -> 6-letter replacement hack on non-prime-power alphabets (q = 6)
    and removes homopolymer (>=4) and internal competing hairpin-stem (>=6 bp) violations.
"""

from __future__ import annotations

import itertools
import math
import time
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .design import (
    BackgroundMarkovModel,
    _safe_logsumexp,
    build_forbidden_lmer_bitset,
    calibrate_boltzmann_tilt,
    flat_debruijn_boltzmann_sample,
    pack_forbidden_mask,
    sharpen_lmer_table,
)
from .encoding import (
    ACGT_TO_AGCT,
    decode_lmer_agct,
    decode_seq,
    encode_seqs,
    pack_lmers_rolling,
    rc_lmer_table,
    rc_lmer_table_long,
)
from .lmer_table import (
    GkmProjectFunction,
    PrimalGkmModel,
    _prepare_response_fit,
    build_gapped_kmer_masks,
    gapped_kmer_templates,
    inverse_transform_response,
    load_checkpoint,
    project_gkm_to_lmer,
    project_lmer_to_gkm,
    resolve_basis_mode,
)
from .projection import SubsetSumProjector, get_projector, motif_codes, short_motif_marginals

DNA4_ALPHABET = "ACGT"
DNA4_COMP = (3, 2, 1, 0)

# Double-stranded 5mC alphabet: A(0)<->T(5), C(1)<->G(4), M(2)<->W(3)
MOD_5MC_ALPHABET = "ACMWGT"
MOD_5MC_COMP = (5, 4, 3, 2, 1, 0)


# ---------------------------------------------------------------------------
# 1. General-Alphabet (Base-q) Encoding, Reverse Complement & l-mer Packing
# ---------------------------------------------------------------------------


def encode_qary_seqs(seqs: Sequence[str], alphabet: str = MOD_5MC_ALPHABET) -> np.ndarray:
    """Encode equal-length strings over `alphabet` into a (N, L) uint8 array in [0, q)."""
    if isinstance(seqs, (str, bytes)):
        raise TypeError("encode_qary_seqs expects a sequence of strings, not a bare string.")
    if len(seqs) == 0:
        return np.empty((0, 0), dtype=np.uint8)
    alpha_u = alphabet.upper()
    q = len(alpha_u)
    lut = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(alpha_u):
        lut[ord(ch)] = idx
        lut[ord(ch.lower())] = idx

    seq_len = len(seqs[0])
    for s in seqs:
        if len(s) != seq_len:
            raise ValueError(f"All sequences must have equal length; got {seq_len} and {len(s)}.")
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), seq_len)
    enc = lut[raw]
    if int(enc.max()) >= q:
        raise ValueError(f"Sequence contains characters outside alphabet {alpha_u!r}.")
    return enc


def decode_qary_seq(arr: np.ndarray | Sequence[int], alphabet: str = MOD_5MC_ALPHABET) -> str:
    """Decode a 1D integer array in [0, q) into a string over `alphabet`."""
    alpha_arr = np.frombuffer(alphabet.upper().encode("ascii"), dtype=np.uint8)
    idx = np.asarray(arr, dtype=np.int64).reshape(-1)
    return alpha_arr[idx].tobytes().decode("ascii")


def reverse_complement_qary_str(
    seq: str,
    alphabet: str = MOD_5MC_ALPHABET,
    comp: Sequence[int] = MOD_5MC_COMP,
) -> str:
    """Return the exact double-stranded reverse complement of `seq` under involution `comp`."""
    alpha_u = alphabet.upper()
    trans = {alpha_u[i]: alpha_u[int(comp[i])] for i in range(len(alpha_u))}
    return "".join(trans[c] for c in reversed(seq.upper()))


def rc_qary_lmer_table(
    q: int,
    l: int,
    comp: Sequence[int] = MOD_5MC_COMP,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return exact (q^l,) int64 reverse-complement involution table."""
    if len(comp) != q:
        raise ValueError(f"Expected comp of length q={q}, got {len(comp)}.")
    comp_arr = np.asarray(comp, dtype=np.int64)
    if not np.array_equal(comp_arr[comp_arr], np.arange(q, dtype=np.int64)):
        raise ValueError("comp must be an involution (comp[comp[i]] == i).")
    n = q**l
    u = np.arange(n, dtype=np.int64)
    rc = np.zeros(n, dtype=np.int64)
    tmp = u.copy()
    for _ in range(l):
        d = tmp % q
        tmp //= q
        rc = rc * q + comp_arr[d]
    return torch.as_tensor(rc, dtype=torch.long, device=device)


def _as_digit_tensor(
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    q: int,
    alphabet: str,
    device: torch.device | str | None,
) -> torch.Tensor:
    """Return an (N, L) integer digit tensor in [0, q) for strings or integer arrays/tensors.

    Strings are parsed with ``alphabet``. Integer arrays and tensors must already hold digit codes
    in the order of ``alphabet`` (code ``i`` = ``alphabet[i]``) and are range-checked.
    """
    if isinstance(seqs, torch.Tensor):
        s_t = seqs.to(device=device or seqs.device)
    elif isinstance(seqs, np.ndarray):
        arr = seqs
        if arr.dtype.kind not in "iu":
            raise TypeError(f"Integer digit codes expected, got a NumPy array of dtype {arr.dtype}.")
        if arr.dtype.kind == "u" and arr.dtype.itemsize > 1:
            arr = arr.astype(np.int64)
        s_t = torch.as_tensor(np.ascontiguousarray(arr), device=device or "cpu")
    else:
        return torch.as_tensor(encode_qary_seqs(seqs, alphabet=alphabet), device=device or "cpu")
    if s_t.dtype == torch.bool or s_t.is_floating_point() or torch.is_complex(s_t):
        raise TypeError(f"Integer digit codes expected, got a tensor of dtype {s_t.dtype}.")
    if s_t.ndim == 1:
        s_t = s_t.unsqueeze(0)
    if s_t.ndim != 2:
        raise ValueError(f"Expected 1D or 2D sequence array/tensor, got shape {tuple(s_t.shape)}.")
    if s_t.numel() > 0 and (int(s_t.min()) < 0 or int(s_t.max()) >= q):
        raise ValueError(
            f"Integer sequence codes must lie in [0, {q}) (code i = alphabet[i] for alphabet {alphabet!r})."
        )
    return s_t


def extract_qary_lmers(
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    q: int,
    l: int,
    alphabet: str = MOD_5MC_ALPHABET,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Pack all sliding l-mers of equal-length base-q sequences into (N, L - l + 1) integer codes.

    Strings are parsed with ``alphabet``; integer arrays/tensors hold digit codes in ``alphabet``
    order. Codes are int64 by default; pass ``dtype=torch.int32`` to halve memory when ``q**l`` fits.
    """
    s_t = _as_digit_tensor(seqs, q=q, alphabet=alphabet, device=device)
    if s_t.ndim == 1:
        s_t = s_t.unsqueeze(0)
    if s_t.shape[-1] < l:
        raise ValueError(f"Sequence length {s_t.shape[-1]} < l={l}.")
    return pack_lmers_rolling(s_t, q=q, l=l, dtype=dtype)


# ---------------------------------------------------------------------------
# 2. Radix-Tensor Arbitrary-q Gapped k-mer Projections & Autograd Op
# ---------------------------------------------------------------------------


def build_qary_gapped_masks(
    l: int,
    k: int,
    basis_mode: str = "span_anchored",
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return list of (kept_axes, gap_axes) tuples for radix-(q^l) projections.

    ``basis_mode`` is ``'gkm'``, ``'left_anchored'`` or ``'full_span'`` (see
    :func:`gkmpbm.lmer_table.resolve_basis_mode`). The legacy name ``'span_anchored'`` means
    ``'full_span'`` on this general base-q path.
    """
    if not (1 <= k <= l):
        raise ValueError(f"Require 1 <= k <= l, got l={l}, k={k}.")
    mode = resolve_basis_mode(basis_mode, "full_span")
    if mode == "full_span" and k < 2:
        raise ValueError("span_anchored / full_span requires k >= 2.")
    kept_list = gapped_kmer_templates(l, k, mode)
    masks = []
    for kept in kept_list:
        kept_set = set(kept)
        gap = tuple(ax for ax in range(l) if ax not in kept_set)
        masks.append((tuple(kept), gap))
    return masks


def _projector_for_masks(
    masks: Sequence[tuple[tuple[int, ...], tuple[int, ...]]], q: int, l: int
) -> SubsetSumProjector:
    return get_projector(q, l, [kept for kept, _ in masks])


def project_qary_lmer_to_gkm(
    c: torch.Tensor,
    masks: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    q: int,
    l: int,
    k: int,
    rc_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact adjoint M c: (q^l,) -> (n_masks, q^k), sharing partial sums between templates."""
    c_in = 0.5 * (c + c[rc_idx]) if rc_idx is not None else c
    return _projector_for_masks(masks, q, l).adjoint(c_in.reshape(-1))


def project_qary_gkm_to_lmer(
    w: torch.Tensor,
    masks: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    q: int,
    l: int,
    k: int,
    rc_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact projection M^T w: (n_masks, q^k) -> (q^l,), sharing partial sums between templates."""
    v = _projector_for_masks(masks, q, l).forward(w)
    if rc_idx is not None:
        v = 0.5 * (v + v[rc_idx])
    return v


class QaryGkmProjectFunction(torch.autograd.Function):
    """Differentiable autograd wrapper for base-q radix projection w -> v = M^T w."""

    @staticmethod
    def forward(ctx, w, masks, q: int, l: int, k: int, rc_idx):
        ctx.masks = masks
        ctx.q = q
        ctx.l = l
        ctx.k = k
        ctx.rc_idx = rc_idx
        return project_qary_gkm_to_lmer(w, masks, q=q, l=l, k=k, rc_idx=rc_idx)

    @staticmethod
    def backward(ctx, grad_v):
        grad_w = project_qary_lmer_to_gkm(
            grad_v.contiguous(),
            ctx.masks,
            q=ctx.q,
            l=ctx.l,
            k=ctx.k,
            rc_idx=ctx.rc_idx,
        )
        return grad_w, None, None, None, None, None


# ---------------------------------------------------------------------------
# 3. General-Alphabet Linear PrimalGkm Ridge & Thermodynamic OccupancyGkm
# ---------------------------------------------------------------------------


def _resolve_q_alphabet_comp(
    q: int | None,
    alphabet: str | None,
    comp: Sequence[int] | None,
    default_q: int,
) -> tuple[int, str, tuple[int, ...]]:
    """Validate and resolve (q, alphabet, reverse-complement involution comp)."""
    if alphabet is not None:
        alpha_u = alphabet.upper()
        q_val = len(alpha_u) if q is None else int(q)
        if len(alpha_u) != q_val:
            raise ValueError(
                f"alphabet {alpha_u!r} has length {len(alpha_u)}, which does not match q={q_val}."
            )
    else:
        q_val = int(default_q) if q is None else int(q)
        if q_val == 4:
            alpha_u = DNA4_ALPHABET
        elif q_val == 6:
            alpha_u = MOD_5MC_ALPHABET
        else:
            raise ValueError(
                f"alphabet must be provided explicitly when q={q_val} is not 4 or 6."
            )

    if len(set(alpha_u)) != q_val:
        raise ValueError(f"alphabet {alpha_u!r} contains duplicate symbols.")

    if comp is None:
        if alpha_u == DNA4_ALPHABET:
            comp_t = DNA4_COMP
        elif alpha_u == MOD_5MC_ALPHABET:
            comp_t = MOD_5MC_COMP
        else:
            raise ValueError(
                f"comp involution must be provided explicitly for custom alphabet {alpha_u!r}."
            )
    else:
        comp_t = tuple(int(c) for c in comp)
        if len(comp_t) != q_val:
            raise ValueError(f"comp length {len(comp_t)} != q={q_val}.")
        if any(c < 0 or c >= q_val for c in comp_t):
            raise ValueError(f"comp entries {comp_t} must all lie in [0, {q_val}).")
        if any(comp_t[comp_t[i]] != i for i in range(q_val)):
            raise ValueError(
                f"comp={comp_t} is not a valid involution (require comp[comp[i]] == i for all i)."
            )
    return q_val, alpha_u, comp_t


def _decode_qary_lmer_code(code: int, q: int, l: int, alphabet: str) -> str:
    """Decode a base-q integer l-mer code (MSB first) into a string over `alphabet`."""
    alpha_u = alphabet.upper()
    tmp = int(code)
    chars = [""] * l
    for p in range(l - 1, -1, -1):
        chars[p] = alpha_u[tmp % q]
        tmp //= q
    return "".join(chars)


def _resample_pos_weights(a_t: torch.Tensor, n_win: int, what: str) -> torch.Tensor:
    """Linearly stretch a fitted per-window profile to ``n_win`` windows, and say so."""
    warnings.warn(
        f"{what} was fitted on probes with {int(a_t.numel())} sliding windows but is being applied to "
        f"probes with {n_win}; the positional profile is linearly interpolated to the new length. "
        "Pass use_pos_weights=False to ignore it instead.",
        RuntimeWarning,
        stacklevel=3,
    )
    return F.interpolate(a_t.view(1, 1, -1), size=n_win, mode="linear", align_corners=True).view(n_win)


def _y_center_scale(y: np.ndarray | torch.Tensor, standardize: bool) -> tuple[float, float]:
    """Centre and scale used to standardise the response before fitting (0, 1 when disabled)."""
    if not standardize:
        return 0.0, 1.0
    y64 = torch.as_tensor(y).detach().to(dtype=torch.float64).reshape(-1)
    if y64.numel() == 0:
        return 0.0, 1.0
    center = float(y64.mean())
    scale = float(y64.std(unbiased=False))
    if not math.isfinite(scale) or scale <= 1e-12 * max(1.0, abs(center)):
        scale = 1.0
    return center, scale


class QaryPrimalGkmModel:
    """Matrix-free GPU Conjugate-Gradient gapped k-mer Ridge for arbitrary alphabet size q."""

    def __init__(
        self,
        q: int | None = None,
        l: int = 8,
        k: int = 5,
        alphabet: str | None = None,
        comp: Sequence[int] | None = None,
        basis_mode: str = "span_anchored",
        rc_symmetric: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        self.q, self.alphabet, self.comp = _resolve_q_alphabet_comp(
            q=q, alphabet=alphabet, comp=comp, default_q=6
        )
        self.l = int(l)
        self.k = int(k)
        # Explicit basis name; the legacy 'span_anchored' means 'full_span' on the base-q path.
        self.basis_mode = resolve_basis_mode(basis_mode, "full_span")
        self.rc_symmetric = bool(rc_symmetric)
        self.device = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        self.masks = build_qary_gapped_masks(self.l, self.k, basis_mode=self.basis_mode)
        self.n_masks = len(self.masks)
        self.n_lmers = self.q**self.l
        self.n_kmers = self.q**self.k
        self.rc_idx = (
            rc_qary_lmer_table(self.q, self.l, self.comp, device=self.device)
            if self.rc_symmetric
            else None
        )
        self.w: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.bias: float = 0.0
        self.alpha_pos: torch.Tensor | None = None
        self.y_transform_meta: dict[str, object] | None = None

    @torch.no_grad()
    def fit_ridge(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        lam: float = 1e4,
        max_iter: int = 80,
        tol: float = 1e-5,
        alpha_pos: torch.Tensor | None = None,
        y_transform: str | None = "none",
        y_clip_quantiles: tuple[float, float] | None = None,
        asinh_cofactor: float | None = None,
        val_frac: float | None = None,
        val_seed: int = 0,
    ) -> dict[str, float | str]:
        """Solve the gapped k-mer ridge regression by matrix-free Conjugate Gradient.

        With ``val_frac`` (e.g. ``0.2``) that share of the probes is held out at random
        (``val_seed``; identical sequences stay together), the model is fitted on the rest, and the
        returned dict gains held-out metrics: ``val_r``, ``val_rho``, ``val_top_precision``,
        ``val_kmer_median_r``, ``val_kmer_median_rho``, ``val_mse``, ``n_train`` and ``n_val``. The
        model then holds the training-part fit; use :func:`gkmpbm.fit_cv` to choose ``lam`` and
        refit on every probe.
        """
        if val_frac is not None:
            from .validation import _fit_with_holdout

            return _fit_with_holdout(
                self, self.fit_ridge, seqs, y, val_frac, val_seed,
                dict(lam=lam, max_iter=max_iter, tol=tol, alpha_pos=alpha_pos, y_transform=y_transform,
                     y_clip_quantiles=y_clip_quantiles, asinh_cofactor=asinh_cofactor),
            )
        t0 = time.perf_counter()
        lmers = extract_qary_lmers(seqs, q=self.q, l=self.l, alphabet=self.alphabet, device=self.device)
        n_seq, n_win = lmers.shape
        y_use, m_name, tr_meta = _prepare_response_fit(
            y, y_transform=y_transform, y_clip_quantiles=y_clip_quantiles, asinh_cofactor=asinh_cofactor
        )
        if isinstance(y_use, np.ndarray) and not y_use.flags.writeable:
            y_use = y_use.copy()
        y_t = torch.as_tensor(y_use, dtype=torch.float32, device=self.device).reshape(-1)
        if y_t.shape[0] != n_seq:
            raise ValueError(f"y length {y_t.shape[0]} != n_seq {n_seq}.")
        self.y_transform_meta = tr_meta

        y_mean = y_t.mean()
        y_c = y_t - y_mean
        flat_lmers = lmers.reshape(-1)
        if alpha_pos is None:
            a_t = None
            a_flat = None
        else:
            a_t = torch.as_tensor(alpha_pos, dtype=torch.float32, device=self.device).reshape(n_win)
            a_flat = a_t.unsqueeze(0).expand(n_seq, n_win).reshape(-1)

        def apply_x_raw(v_vec: torch.Tensor) -> torch.Tensor:
            vals = v_vec[lmers]
            if a_t is not None:
                vals = vals * a_t.unsqueeze(0)
            return vals.sum(dim=1)

        def apply_xt(r_vec: torch.Tensor) -> torch.Tensor:
            r_c = r_vec - r_vec.mean()
            w_flat = r_c.unsqueeze(1).expand(n_seq, n_win).reshape(-1)
            if a_flat is not None:
                w_flat = w_flat * a_flat
            return torch.bincount(flat_lmers, weights=w_flat, minlength=self.n_lmers).to(torch.float32)

        def apply_a(w_mat: torch.Tensor) -> torch.Tensor:
            v_cur = project_qary_gkm_to_lmer(w_mat, self.masks, self.q, self.l, self.k, self.rc_idx)
            preds = apply_x_raw(v_cur)
            preds = preds - preds.mean()
            c_cur = apply_xt(preds)
            g_cur = project_qary_lmer_to_gkm(c_cur, self.masks, self.q, self.l, self.k, self.rc_idx)
            return g_cur + float(lam) * w_mat

        c_rhs = apply_xt(y_c)
        b = project_qary_lmer_to_gkm(c_rhs, self.masks, self.q, self.l, self.k, self.rc_idx)
        w = torch.zeros_like(b)
        r = b.clone()
        p = r.clone()
        rsold = float((r.double() * r.double()).sum().item())
        b_norm = math.sqrt(max(rsold, 1e-30))
        iters = 0
        rel_resid = 0.0
        for it in range(1, max_iter + 1):
            iters = it
            ap = apply_a(p)
            pap = float((p.double() * ap.double()).sum().item())
            if pap <= 0.0:
                break
            step = rsold / pap
            w.add_(p, alpha=step)
            if it % 25 == 0:
                r = b - apply_a(w)
            else:
                r.sub_(ap, alpha=step)
            rsnew = float((r.double() * r.double()).sum().item())
            rel_resid = math.sqrt(max(rsnew, 0.0)) / b_norm
            if rel_resid < tol:
                break
            beta = rsnew / max(rsold, 1e-30)
            p.mul_(beta).add_(r)
            rsold = rsnew

        self.w = w.detach()
        self.v = project_qary_gkm_to_lmer(
            self.w, self.masks, self.q, self.l, self.k, self.rc_idx
        ).to(torch.float32).detach()
        raw_preds = apply_x_raw(self.v)
        self.bias = float(y_mean.item()) - float(raw_preds.mean().item())
        self.alpha_pos = None if a_t is None else a_t.detach().clone()
        return {
            "iters": iters,
            "rel_resid": rel_resid,
            "fit_sec": round(time.perf_counter() - t0, 3),
            "y_transform": m_name,
        }

    @torch.no_grad()
    def predict(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        use_pos_weights: bool = True,
        inverse_transform: bool = False,
    ) -> torch.Tensor:
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        lmers = extract_qary_lmers(seqs, q=self.q, l=self.l, alphabet=self.alphabet, device=self.device)
        n_seq, n_win = lmers.shape
        out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        a_t = self.alpha_pos if (use_pos_weights and self.alpha_pos is not None) else None
        if a_t is not None and int(a_t.numel()) != n_win:
            a_t = _resample_pos_weights(a_t, n_win, "alpha_pos")
        chunk = 65536
        for i0 in range(0, n_seq, chunk):
            i1 = min(n_seq, i0 + chunk)
            vals = self.v[lmers[i0:i1]]
            if a_t is not None:
                vals = vals * a_t.unsqueeze(0)
            out[i0:i1] = vals.sum(dim=1) + self.bias
        if inverse_transform and self.y_transform_meta is not None:
            return inverse_transform_response(out, self.y_transform_meta).to(
                device=self.device, dtype=torch.float32
            )
        return out

    @torch.no_grad()
    def score_short_motifs(self, motifs: Sequence[str]) -> np.ndarray:
        """Score exact l-mers or shorter/longer candidate motifs (mixed lengths allowed).

        Motifs shorter than ``l`` are scored exactly: the table is averaged over every flanking
        context and summed over the ``l - m + 1`` alignments of the motif inside an l-mer window.
        """
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        if len(motifs) == 0:
            return np.empty(0, dtype=np.float64)
        out = np.empty(len(motifs), dtype=np.float64)
        by_len: dict[int, list[int]] = {}
        for i, m in enumerate(motifs):
            by_len.setdefault(len(m), []).append(i)

        for m_len, idxs in by_len.items():
            sub_m = [motifs[i] for i in idxs]
            if m_len >= self.l:
                preds = self.predict(sub_m, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                for out_i, val in zip(idxs, preds):
                    out[out_i] = val
                continue

            # Exact marginalisation over all flanking contexts and alignments (no sampling).
            marg = short_motif_marginals(self.v, q=self.q, l=self.l, m=m_len)
            digits = torch.as_tensor(encode_qary_seqs(sub_m, alphabet=self.alphabet), device=self.v.device)
            vals = (self.bias + marg[motif_codes(digits, self.q)]).cpu().numpy().astype(np.float64)
            for out_i, val in zip(idxs, vals):
                out[out_i] = val
        return out

    def save(self, path: str | Path) -> None:
        """Save fitted BiophysicalPwmBaseline checkpoint portably (CPU tensors, weights_only-safe)."""
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("Cannot save an unfitted BiophysicalPwmBaseline.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "BiophysicalPwmBaseline",
                "q": self.q,
                "motif_len": self.motif_len,
                "alphabet": self.alphabet,
                "comp": self.comp,
                "pwm": self.pwm.detach().cpu(),
                "mu_fwd": self.mu_fwd.detach().cpu(),
                "mu_rev": self.mu_rev.detach().cpu(),
                "c0": float(self.c0),
                "c1": float(self.c1),
                "y_transform_meta": self.y_transform_meta,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path | dict, device: torch.device | str | None = None) -> "BiophysicalPwmBaseline":
        """Load a saved BiophysicalPwmBaseline checkpoint onto ``device``."""
        ck = path if isinstance(path, dict) else load_checkpoint(path)
        model = cls(
            q=int(ck["q"]),
            motif_len=int(ck["motif_len"]),
            alphabet=str(ck.get("alphabet", DNA4_ALPHABET)),
            comp=tuple(int(c) for c in ck.get("comp", DNA4_COMP)),
            device=device,
        )
        model.pwm = ck["pwm"].to(device=model.device, dtype=torch.float32)
        model.mu_fwd = ck["mu_fwd"].to(device=model.device, dtype=torch.float32)
        model.mu_rev = ck["mu_rev"].to(device=model.device, dtype=torch.float32)
        model.c0 = float(ck["c0"])
        model.c1 = float(ck["c1"])
        model.y_transform_meta = ck.get("y_transform_meta")
        return model

    @torch.no_grad()
    def top_lmers(self, top_n: int = 50, canonical_ds: bool = True) -> pd.DataFrame:
        """Return top-scoring l-mers from the collapsed q^l lookup table v."""
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        v_np = self.v.detach().cpu().numpy().astype(np.float64)
        rc_np = rc_qary_lmer_table(self.q, self.l, self.comp, device="cpu").numpy().astype(np.int64)
        u_all = np.arange(v_np.size, dtype=np.int64)
        cand = u_all[u_all <= rc_np] if (canonical_ds and self.rc_symmetric) else u_all
        n_take = min(int(top_n), int(cand.size))
        if n_take <= 0:
            return pd.DataFrame(columns=["lmer", "rc_lmer", "weight_v"])
        sub_v = v_np[cand]
        part = np.argpartition(sub_v, -n_take)[-n_take:]
        top_u = cand[part[np.argsort(-sub_v[part])]]
        rows = []
        for u in top_u:
            ui = int(u)
            ri = int(rc_np[ui])
            rows.append(
                {
                    "lmer": _decode_qary_lmer_code(ui, self.q, self.l, self.alphabet),
                    "rc_lmer": _decode_qary_lmer_code(ri, self.q, self.l, self.alphabet),
                    "weight_v": float(v_np[ui]),
                }
            )
        return pd.DataFrame(rows)

    def save(self, path: str | Path) -> None:
        """Save fitted QaryPrimalGkmModel checkpoint portably (CPU tensors)."""
        if self.v is None or self.w is None:
            raise RuntimeError("Cannot save an unfitted QaryPrimalGkmModel.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "QaryPrimalGkmModel",
                "q": self.q,
                "l": self.l,
                "k": self.k,
                "alphabet": self.alphabet,
                "comp": self.comp,
                "basis_mode": self.basis_mode,
                "rc_symmetric": self.rc_symmetric,
                "w": self.w.detach().cpu(),
                "v": self.v.detach().cpu(),
                "bias": float(self.bias),
                "alpha_pos": None if self.alpha_pos is None else self.alpha_pos.detach().cpu(),
                "y_transform_meta": self.y_transform_meta,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path | dict, device: torch.device | str | None = None) -> "QaryPrimalGkmModel":
        """Load a saved QaryPrimalGkmModel checkpoint (a path, or a dict from `load_checkpoint`) onto `device`."""
        ck = path if isinstance(path, dict) else load_checkpoint(path)
        model = cls(
            q=int(ck["q"]),
            l=int(ck["l"]),
            k=int(ck["k"]),
            alphabet=str(ck["alphabet"]),
            comp=tuple(int(c) for c in ck["comp"]),
            basis_mode=str(ck.get("basis_mode", "span_anchored")),
            rc_symmetric=bool(ck.get("rc_symmetric", True)),
            device=device,
        )
        model.w = ck["w"].to(device=model.device, dtype=torch.float32)
        model.v = ck["v"].to(device=model.device, dtype=torch.float32)
        model.bias = float(ck["bias"])
        model.alpha_pos = (
            None
            if ck.get("alpha_pos") is None
            else ck["alpha_pos"].to(device=model.device, dtype=torch.float32)
        )
        model.y_transform_meta = ck.get("y_transform_meta")
        return model


class OccupancyGkmModel:
    """Thermodynamic Langmuir-occupancy gapped k-mer model collapsing to an exact (q^l,) table v.

        y_hat_i = c0 + c1 * sum_t alpha_t * sigmoid(v[u_{i, t}] + mu),   v = M^T w

    For q == 4, the table `self.v` (4^l,) is stored in the internal 2-bit AGCT order so it is
    bit-for-bit compatible with `gkmpbm.flat_debruijn_boltzmann_sample` and
    `gkmpbm.design_focused_pbm_probes`.
    For q == 6, uses the modified-base alphabet `ACMWGT` with involution A<->T, C<->G, M<->W.

    Sequence inputs (``fit`` / ``predict``): strings over ``self.alphabet``, or integer NumPy arrays /
    tensors of digit codes in the order of ``self.alphabet`` (code ``i`` = ``alphabet[i]``; for
    4-letter DNA that is A=0, C=1, G=2, T=3, the same codes `encode_qary_seqs(..., "ACGT")` returns).
    The internal AGCT order of the q == 4 table is never exposed through sequence inputs.

    ``basis_mode`` selects the gapped k-mer templates: ``'gkm'``, ``'left_anchored'`` or
    ``'full_span'``. The legacy default ``'span_anchored'`` means ``'left_anchored'`` for 4-letter
    DNA and ``'full_span'`` for any other alphabet; pass an explicit name to use the same basis for
    both. ``self.basis_mode`` always holds the explicit name.
    """

    def __init__(
        self,
        q: int | None = None,
        l: int = 11,
        k: int = 7,
        alphabet: str | None = None,
        comp: Sequence[int] | None = None,
        basis_mode: str = "span_anchored",
        rc_symmetric: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        self.q, self.alphabet, self.comp = _resolve_q_alphabet_comp(
            q=q, alphabet=alphabet, comp=comp, default_q=4
        )
        self.l = int(l)
        self.k = int(k)
        self.rc_symmetric = bool(rc_symmetric)
        self.device = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        if self.q == 4 and self.alphabet == DNA4_ALPHABET and self.comp == DNA4_COMP:
            self.use_fast_dna4 = True
            self.basis_mode = resolve_basis_mode(basis_mode, "left_anchored")
            kept_np, gap_np = build_gapped_kmer_masks(l=self.l, k=self.k, basis_mode=self.basis_mode)
            self.kept_shifts = torch.as_tensor(kept_np, dtype=torch.int32, device=self.device)
            self.gap_shifts = torch.as_tensor(gap_np, dtype=torch.int32, device=self.device)
            self.n_masks = int(kept_np.shape[0])
            self.n_lmers = 1 << (2 * self.l)
            self.n_kmers = 1 << (2 * self.k)
            self.masks = None
            self.rc_idx = rc_lmer_table_long(self.l, device=self.device) if self.rc_symmetric else None
        else:
            self.use_fast_dna4 = False
            self.basis_mode = resolve_basis_mode(basis_mode, "full_span")
            self.masks = build_qary_gapped_masks(self.l, self.k, basis_mode=self.basis_mode)
            self.n_masks = len(self.masks)
            self.n_lmers = self.q**self.l
            self.n_kmers = self.q**self.k
            self.rc_idx = (
                rc_qary_lmer_table(self.q, self.l, self.comp, device=self.device)
                if self.rc_symmetric
                else None
            )

        self.w: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.mu: float = -5.0
        self.c0: float = 0.0
        self.c1: float = 1.0
        self.alpha_pos: torch.Tensor | None = None
        self.y_transform_meta: dict[str, object] | None = None

    def _pack_lmers(self, seqs: Sequence[str] | np.ndarray | torch.Tensor) -> torch.Tensor:
        """Return (N, W) l-mer codes indexing ``self.v`` for strings or alphabet-order digit codes."""
        if self.use_fast_dna4:
            if isinstance(seqs, (torch.Tensor, np.ndarray)):
                d = _as_digit_tensor(seqs, q=4, alphabet=self.alphabet, device=self.device)
                d = d.to(torch.uint8)
                # public ACGT digit order -> internal 2-bit AGCT order (swap C=1 and G=2)
                s_t = torch.where((d == 1) | (d == 2), 3 - d, d)
            else:
                s_t = encode_seqs(seqs, device=self.device, dtype=torch.uint8)
            if s_t.shape[-1] < self.l:
                raise ValueError(f"Sequence length {s_t.shape[-1]} < l={self.l}.")
            return pack_lmers_rolling(s_t, q=4, l=self.l, dtype=torch.int32)
        code_dtype = torch.int32 if self.n_lmers <= 2**31 - 1 else torch.int64
        return extract_qary_lmers(
            seqs, q=self.q, l=self.l, alphabet=self.alphabet, device=self.device, dtype=code_dtype
        )

    def _project_w(self, w_param: torch.Tensor) -> torch.Tensor:
        if self.use_fast_dna4:
            return GkmProjectFunction.apply(
                w_param, self.kept_shifts, self.gap_shifts, self.l, self.k, self.rc_symmetric
            )
        assert self.masks is not None
        return QaryGkmProjectFunction.apply(w_param, self.masks, self.q, self.l, self.k, self.rc_idx)

    def _project_w_nograd(self, w_mat: torch.Tensor) -> torch.Tensor:
        if self.use_fast_dna4:
            return project_gkm_to_lmer(
                w_mat, self.kept_shifts, l=self.l, k=self.k, rc_symmetric=self.rc_symmetric
            ).to(torch.float32)
        assert self.masks is not None
        return project_qary_gkm_to_lmer(
            w_mat, self.masks, self.q, self.l, self.k, self.rc_idx
        ).to(torch.float32)

    def _project_c_nograd(self, c_vec: torch.Tensor) -> torch.Tensor:
        if self.use_fast_dna4:
            return project_lmer_to_gkm(
                c_vec, self.kept_shifts, self.gap_shifts, l=self.l, k=self.k, rc_symmetric=self.rc_symmetric
            ).to(torch.float32)
        assert self.masks is not None
        return project_qary_lmer_to_gkm(
            c_vec, self.masks, self.q, self.l, self.k, self.rc_idx
        ).to(torch.float32)

    @torch.no_grad()
    def _ridge_warm_start(
        self,
        lmers_all: torch.Tensor,
        y_t: torch.Tensor,
        n_cg_iters: int = 35,
        seed: int = 42,
    ) -> tuple[torch.Tensor, float, float, float]:
        """Run fast matrix-free CG Ridge warm-start and calibrate initial (w, mu, c0, c1) in active Langmuir zone."""
        n_seq, n_win = lmers_all.shape
        lam_cg = max(500.0, 0.3 * float(n_seq))
        y_c = y_t - y_t.mean()
        chunk = 131072

        def apply_x_raw(v_vec: torch.Tensor) -> torch.Tensor:
            out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
            for i0 in range(0, n_seq, chunk):
                i1 = min(n_seq, i0 + chunk)
                out[i0:i1] = v_vec[lmers_all[i0:i1].long()].sum(dim=1)
            return out

        def apply_xt(r_vec: torch.Tensor) -> torch.Tensor:
            r_c = r_vec - r_vec.mean()
            acc = torch.zeros((self.n_lmers,), dtype=torch.float32, device=self.device)
            for i0 in range(0, n_seq, chunk):
                i1 = min(n_seq, i0 + chunk)
                u_ch = lmers_all[i0:i1].reshape(-1).long()
                w_ch = r_c[i0:i1].unsqueeze(1).expand(i1 - i0, n_win).reshape(-1)
                acc.add_(torch.bincount(u_ch, weights=w_ch, minlength=self.n_lmers).to(torch.float32))
            return acc

        def apply_a(w_mat: torch.Tensor) -> torch.Tensor:
            v_cur = self._project_w_nograd(w_mat)
            preds = apply_x_raw(v_cur)
            preds = preds - preds.mean()
            c_cur = apply_xt(preds)
            return self._project_c_nograd(c_cur) + lam_cg * w_mat

        b = self._project_c_nograd(apply_xt(y_c))
        w_cg = torch.zeros_like(b)
        r = b.clone()
        p = r.clone()
        rsold = float((r.double() * r.double()).sum().item())
        b_norm = math.sqrt(max(rsold, 1e-30))
        for it in range(1, n_cg_iters + 1):
            ap = apply_a(p)
            pap = float((p.double() * ap.double()).sum().item())
            if pap <= 0.0:
                break
            step = rsold / pap
            w_cg.add_(p, alpha=step)
            r = (b - apply_a(w_cg)) if (it % 20 == 0) else (r - step * ap)
            rsnew = float((r.double() * r.double()).sum().item())
            if math.sqrt(max(rsnew, 0.0)) / b_norm < 1e-4:
                break
            p.mul_(rsnew / max(rsold, 1e-30)).add_(r)
            rsold = rsnew

        # Center each mask row to zero mean (minimizes ||w||_2^2; global offset absorbed into mu)
        w_cg = w_cg - w_cg.mean(dim=1, keepdim=True)
        v_cg = self._project_w_nograd(w_cg)

        n_sub = min(n_seq, 32768)
        if n_seq > n_sub:
            gen_ws = torch.Generator(device=self.device).manual_seed(seed)
            perm_sub = torch.randperm(n_seq, generator=gen_ws, device=self.device)[:n_sub]
            u_sub = lmers_all[perm_sub].long()
            y_sub = y_t[perm_sub]
        else:
            u_sub = lmers_all.long()
            y_sub = y_t
        v_sub = v_cg[u_sub]
        vmax_p = v_sub.max(dim=1).values
        vmed = float(v_sub.median().item())
        spread = float(torch.quantile(vmax_p, 0.995).item()) - vmed

        if spread > 1e-6 and math.isfinite(spread):
            w_init = (w_cg * (4.5 / spread)).contiguous()
            mu_init = -3.2
            v_init = self._project_w_nograd(w_init)
            occ0 = torch.sigmoid(v_init[u_sub] + mu_init).sum(dim=1)
            occ_mean = float(occ0.mean().item())
            y_mean_sub = float(y_sub.mean().item())
            cov_oy = float(((occ0 - occ_mean) * (y_sub - y_mean_sub)).mean().item())
            var_o = float(((occ0 - occ_mean) ** 2).mean().item())
            c1_init = max(cov_oy / max(var_o, 1e-6), 0.5)
            c0_init = y_mean_sub - c1_init * occ_mean
            return w_init, mu_init, c0_init, c1_init

        y_np = y_t.detach().cpu().numpy()
        c0_fb = float(np.percentile(y_np, 20))
        c1_fb = max(float(np.percentile(y_np, 99.9) - c0_fb), 1.0)
        return torch.zeros_like(w_cg), -5.0, c0_fb, c1_fb

    def fit(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        lam: float = 200.0,
        smooth_pos_lam: float = 20.0,
        lr: float = 0.035,
        n_steps: int = 320,
        batch_size: int | None = None,
        seed: int = 42,
        warm_start_ridge: bool | None = None,
        standardize_y: bool = True,
        y_transform: str | None = "none",
        y_clip_quantiles: tuple[float, float] | None = None,
        asinh_cofactor: float | None = None,
        val_frac: float | None = None,
        val_seed: int = 0,
    ) -> dict[str, float | str]:
        """Fit the occupancy model by AdamW with cosine learning-rate decay.

        Args:
            seqs: Equal-length probes (strings, or integer digit codes in ``self.alphabet`` order).
            y: One response per probe, in any units.
            lam: L2 penalty on the template weights ``w`` (per-probe scale ``lam / n``).
            warm_start_ridge: Initialise ``w`` from a fast Conjugate-Gradient ridge fit. ``None``
                (default) enables it for every alphabet; ``False`` starts from ``w = 0``.
            standardize_y: Fit on ``(y - mean) / sd`` and convert ``c0`` / ``c1`` back afterwards
                (default). This makes the fit independent of the units of ``y``: without it, ``lam``,
                the optimiser step and the initial ``c1`` all depend on the scale of ``y``. Set to
                ``False`` to fit on ``y`` as given.
            y_transform: Optional variance-stabilizing transform applied before fitting
                (one of ``RESPONSE_TRANSFORMS``; default ``'none'``).
            y_clip_quantiles: Optional ``(lo, hi)`` quantile bounds used to winsorize ``y`` before
                transforming and fitting.
            asinh_cofactor: Optional positive cofactor for ``y_transform='asinh'`` (defaults to
                robust MAD-scaled dispersion).
            val_frac: Hold out this share of the probes (e.g. ``0.2``) at random, fit on the rest
                and report held-out metrics. Identical sequences (replicate spots) stay on one
                side. The response transform and standardisation are estimated on the training
                part only. The model then holds the training-part fit; use :func:`gkmpbm.fit_cv`
                to choose ``lam`` and refit on every probe.
            val_seed: Seed of the random held-out split.

        Returns a dict with ``train_mse`` and ``train_r`` over all training probes, ``final_mse``
        (last minibatch), all in the (transformed) units fitted, plus ``n_steps``, ``fit_sec``,
        ``y_center``, ``y_scale``, and ``y_transform``. With ``val_frac`` it also holds ``val_r``
        (Pearson), ``val_rho`` (Spearman), ``val_top_precision`` (share of the top-1% predicted
        probes that are among the top-1% observed), ``val_kmer_median_r`` / ``val_kmer_median_rho``
        (observed against predicted k-mer medians, ``kmer_k``), ``val_mse``, ``n_train``, ``n_val``.
        """
        if val_frac is not None:
            from .validation import _fit_with_holdout

            return _fit_with_holdout(
                self, self.fit, seqs, y, val_frac, val_seed,
                dict(lam=lam, smooth_pos_lam=smooth_pos_lam, lr=lr, n_steps=n_steps, batch_size=batch_size,
                     seed=seed, warm_start_ridge=warm_start_ridge, standardize_y=standardize_y,
                     y_transform=y_transform, y_clip_quantiles=y_clip_quantiles, asinh_cofactor=asinh_cofactor),
            )
        t0 = time.perf_counter()
        lmers_all = self._pack_lmers(seqs)
        n_seq, n_win = lmers_all.shape
        y_use, m_name, tr_meta = _prepare_response_fit(
            y, y_transform=y_transform, y_clip_quantiles=y_clip_quantiles, asinh_cofactor=asinh_cofactor
        )
        y_center, y_scale = _y_center_scale(y_use, standardize_y)
        y_t = torch.as_tensor(y_use, device=self.device).reshape(-1).to(torch.float64)
        y_t = ((y_t - y_center) / y_scale).to(torch.float32)
        if y_t.shape[0] != n_seq:
            raise ValueError(f"y length {y_t.shape[0]} != n_seq {n_seq}.")
        self.y_transform_meta = tr_meta

        if batch_size is None:
            if n_seq <= 16384:
                bs = n_seq
            elif n_seq <= 65536:
                bs = 16384
            else:
                bs = 32768
        else:
            bs = min(int(batch_size), n_seq)

        use_ws = True if warm_start_ridge is None else bool(warm_start_ridge)
        if use_ws:
            w_init, mu_init, c0_init, c1_init = self._ridge_warm_start(lmers_all, y_t, seed=seed)
        else:
            y_np = y_t.detach().cpu().numpy()
            c0_init = float(np.percentile(y_np, 20))
            c1_init = max(float(np.percentile(y_np, 99.9) - c0_init), 1.0)
            mu_init = -5.0
            w_init = torch.zeros((self.n_masks, self.n_kmers), dtype=torch.float32, device=self.device)

        # Inverse softplus for positive c1_init
        raw_c1_init = math.log(math.expm1(c1_init)) if c1_init < 20.0 else c1_init

        w_param = nn.Parameter(w_init.clone())
        mu_param = nn.Parameter(torch.tensor(mu_init, dtype=torch.float32, device=self.device))
        c0_param = nn.Parameter(torch.tensor(c0_init, dtype=torch.float32, device=self.device))
        raw_c1_param = nn.Parameter(torch.tensor(raw_c1_init, dtype=torch.float32, device=self.device))
        eta_pos = nn.Parameter(torch.zeros((n_win,), dtype=torch.float32, device=self.device))

        # The warm start puts c0 and c1 at their least-squares optimum, so on a full batch their
        # first gradients are pure rounding noise. Adam's first step has size lr whatever the size of
        # the gradient, which would turn that noise into a +-lr coin flip: repeated fits (and fits of
        # the same data in other units) then differ by ~2% of the response sd. In standardised units
        # a gradient below ~1e-3 is negligible, so Adam's denominator is floored there for these two
        # parameters. Without standardisation the default is kept, so legacy fits are reproduced.
        scale_eps = 1e-3 if standardize_y else 1e-8
        opt = torch.optim.AdamW(
            [
                {"params": [w_param], "lr": lr, "weight_decay": 0.0},
                {"params": [mu_param, eta_pos], "lr": lr * 0.5, "weight_decay": 0.0},
                {"params": [c0_param, raw_c1_param], "lr": lr * 0.5, "weight_decay": 0.0, "eps": scale_eps},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(n_steps), 1), eta_min=lr * 0.05)

        gen = torch.Generator(device=self.device).manual_seed(seed)
        perm = torch.arange(n_seq, device=self.device)
        cursor = n_seq
        lam_scale = float(lam) / float(n_seq)
        last_mse_t: torch.Tensor | None = None
        u_full = lmers_all.long() if bs >= n_seq else None  # full-batch index built once, not per step

        for _ in range(n_steps):
            if u_full is None:
                if cursor + bs > n_seq:
                    perm = torch.randperm(n_seq, generator=gen, device=self.device)
                    cursor = 0
                idx = perm[cursor : cursor + bs]
                cursor += bs
                u_b = lmers_all[idx].long()
                y_b = y_t[idx]
            else:
                u_b = u_full
                y_b = y_t

            opt.zero_grad(set_to_none=True)
            v_cur = self._project_w(w_param)
            alpha = F.softplus(eta_pos)
            alpha = alpha / alpha.mean().clamp(min=1e-6)
            c1 = F.softplus(raw_c1_param)
            occ = torch.sigmoid(v_cur[u_b] + mu_param)
            y_hat = c0_param + c1 * (occ * alpha.unsqueeze(0)).sum(dim=1)
            mse = F.mse_loss(y_hat, y_b)
            reg_w = 0.5 * lam_scale * (w_param * w_param).sum()
            reg_pos = (
                0.02 * float(smooth_pos_lam)
                * (((eta_pos[1:] - eta_pos[:-1]) ** 2).mean() + 0.1 * (eta_pos * eta_pos).mean())
                if n_win > 1
                else 0.0
            )
            loss = mse + reg_w + reg_pos
            loss.backward()
            opt.step()
            sched.step()
            last_mse_t = mse.detach()  # read back once after the loop: no per-step GPU sync

        del u_full
        with torch.no_grad():
            self.w = w_param.detach().clone()
            if self.use_fast_dna4:
                self.v = project_gkm_to_lmer(
                    self.w, self.kept_shifts, l=self.l, k=self.k, rc_symmetric=self.rc_symmetric
                ).to(torch.float32).detach()
            else:
                assert self.masks is not None
                self.v = project_qary_gkm_to_lmer(
                    self.w, self.masks, self.q, self.l, self.k, self.rc_idx
                ).to(torch.float32).detach()
            self.mu = float(mu_param.detach().item())
            c0_z = float(c0_param.detach().item())
            c1_z = float(F.softplus(raw_c1_param).detach().item())
            al = F.softplus(eta_pos.detach())
            self.alpha_pos = (al / al.mean().clamp(min=1e-6)).clone()
            # c0 and c1 are the only parameters that carry the units of y
            self.c0 = y_center + y_scale * c0_z
            self.c1 = y_scale * c1_z

            # Fit quality over ALL training probes with the final parameters (standardised units)
            sums = torch.zeros(5, dtype=torch.float64, device=self.device)
            for i0 in range(0, n_seq, 65536):
                i1 = min(n_seq, i0 + 65536)
                occ = torch.sigmoid(self.v[lmers_all[i0:i1].long()] + self.mu)
                p_z = (c0_z + c1_z * (occ * self.alpha_pos.unsqueeze(0)).sum(dim=1)).double()
                t_z = y_t[i0:i1].double()
                sums += torch.stack([p_z.sum(), t_z.sum(), (p_z * p_z).sum(), (t_z * t_z).sum(), (p_z * t_z).sum()])
            sp, st, spp, stt, spt = (float(x) for x in sums.tolist())
            n_f = float(max(n_seq, 1))
            mse_z = (spp - 2.0 * spt + stt) / n_f
            var_p = spp / n_f - (sp / n_f) ** 2
            var_t = stt / n_f - (st / n_f) ** 2
            cov = spt / n_f - (sp / n_f) * (st / n_f)
            train_r = cov / math.sqrt(var_p * var_t) if (var_p > 0.0 and var_t > 0.0) else float("nan")

        final_mse = float("nan") if last_mse_t is None else float(last_mse_t.item()) * y_scale * y_scale
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "final_mse": final_mse,
            "train_mse": mse_z * y_scale * y_scale,
            "train_r": train_r,
            "n_steps": n_steps,
            "fit_sec": round(time.perf_counter() - t0, 3),
            "y_center": y_center,
            "y_scale": y_scale,
            "y_transform": m_name,
        }

    @torch.no_grad()
    def predict(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        use_pos_weights: bool = True,
        inverse_transform: bool = False,
    ) -> torch.Tensor:
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        lmers = self._pack_lmers(seqs)
        n_seq, n_win = lmers.shape
        out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        a_t = self.alpha_pos if (use_pos_weights and self.alpha_pos is not None) else None
        if a_t is not None and int(a_t.numel()) != n_win:
            a_t = _resample_pos_weights(a_t, n_win, "alpha_pos")
        chunk = 65536
        for i0 in range(0, n_seq, chunk):
            i1 = min(n_seq, i0 + chunk)
            occ = torch.sigmoid(self.v[lmers[i0:i1].long()] + self.mu)
            if a_t is not None:
                occ = occ * a_t.unsqueeze(0)
            out[i0:i1] = self.c0 + self.c1 * occ.sum(dim=1)
        if inverse_transform and self.y_transform_meta is not None:
            return inverse_transform_response(out, self.y_transform_meta).to(
                device=self.device, dtype=torch.float32
            )
        return out

    @torch.no_grad()
    def score_short_motifs(self, motifs: Sequence[str]) -> np.ndarray:
        """Score exact l-mers or shorter/longer candidate motifs (mixed lengths allowed).

        A motif shorter than ``l`` is scored as ``c0 + c1 * sum over its (l - m + 1) alignments in an
        l-mer window of the mean site occupancy over every flanking context``. This is computed
        exactly from the ``(q,) * l`` occupancy table, with no flank sampling.
        """
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        if len(motifs) == 0:
            return np.empty(0, dtype=np.float64)

        occ_table: torch.Tensor | None = None
        out = np.empty(len(motifs), dtype=np.float64)
        by_len: dict[int, list[int]] = {}
        for i, m in enumerate(motifs):
            by_len.setdefault(len(m), []).append(i)

        for m_len, idxs in by_len.items():
            sub_m = [motifs[i] for i in idxs]
            if m_len >= self.l:
                preds = self.predict(sub_m, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                for out_i, val in zip(idxs, preds):
                    out[out_i] = val
                continue

            # Exact marginalisation of site occupancy over all flanking contexts and alignments.
            if occ_table is None:
                v_tab = self.v.double() if self.n_lmers <= (1 << 26) else self.v
                occ_table = torch.sigmoid(v_tab + self.mu)
            marg = short_motif_marginals(occ_table, q=self.q, l=self.l, m=m_len)
            if self.use_fast_dna4:
                digits = encode_seqs(sub_m, device=self.v.device)  # internal AGCT order, as in self.v
            else:
                digits = torch.as_tensor(encode_qary_seqs(sub_m, alphabet=self.alphabet), device=self.v.device)
            vals = (self.c0 + self.c1 * marg[motif_codes(digits, self.q)]).cpu().numpy().astype(np.float64)
            for out_i, val in zip(idxs, vals):
                out[out_i] = val
        return out

    def save(self, path: str | Path) -> None:
        """Save fitted BiophysicalPwmBaseline checkpoint portably (CPU tensors, weights_only-safe)."""
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("Cannot save an unfitted BiophysicalPwmBaseline.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "BiophysicalPwmBaseline",
                "q": self.q,
                "motif_len": self.motif_len,
                "alphabet": self.alphabet,
                "comp": self.comp,
                "pwm": self.pwm.detach().cpu(),
                "mu_fwd": self.mu_fwd.detach().cpu(),
                "mu_rev": self.mu_rev.detach().cpu(),
                "c0": float(self.c0),
                "c1": float(self.c1),
                "y_transform_meta": self.y_transform_meta,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path | dict, device: torch.device | str | None = None) -> "BiophysicalPwmBaseline":
        """Load a saved BiophysicalPwmBaseline checkpoint onto ``device``."""
        ck = path if isinstance(path, dict) else load_checkpoint(path)
        model = cls(
            q=int(ck["q"]),
            motif_len=int(ck["motif_len"]),
            alphabet=str(ck.get("alphabet", DNA4_ALPHABET)),
            comp=tuple(int(c) for c in ck.get("comp", DNA4_COMP)),
            device=device,
        )
        model.pwm = ck["pwm"].to(device=model.device, dtype=torch.float32)
        model.mu_fwd = ck["mu_fwd"].to(device=model.device, dtype=torch.float32)
        model.mu_rev = ck["mu_rev"].to(device=model.device, dtype=torch.float32)
        model.c0 = float(ck["c0"])
        model.c1 = float(ck["c1"])
        model.y_transform_meta = ck.get("y_transform_meta")
        return model

    @torch.no_grad()
    def top_lmers(self, top_n: int = 50, canonical_ds: bool = True) -> pd.DataFrame:
        """Return top-scoring l-mers with site occupancy and single-site predicted signal."""
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        v_np = self.v.detach().cpu().numpy().astype(np.float64)
        if self.use_fast_dna4:
            rc_np = rc_lmer_table(self.l, device="cpu").numpy().astype(np.int64)
        else:
            rc_np = rc_qary_lmer_table(self.q, self.l, self.comp, device="cpu").numpy().astype(np.int64)

        u_all = np.arange(v_np.size, dtype=np.int64)
        cand = u_all[u_all <= rc_np] if (canonical_ds and self.rc_symmetric) else u_all
        n_take = min(int(top_n), int(cand.size))
        if n_take <= 0:
            return pd.DataFrame(
                columns=["lmer", "rc_lmer", "energy_v", "site_occupancy", "single_site_pred"]
            )
        sub_v = v_np[cand]
        part = np.argpartition(sub_v, -n_take)[-n_take:]
        top_u = cand[part[np.argsort(-sub_v[part])]]
        rows = []
        for u in top_u:
            ui = int(u)
            ri = int(rc_np[ui])
            val = float(v_np[ui])
            x_lin = max(-60.0, min(60.0, val + self.mu))
            occ = 1.0 / (1.0 + math.exp(-x_lin))
            if self.use_fast_dna4:
                s_fwd = decode_lmer_agct(ui, l=self.l)
                s_rc = decode_lmer_agct(ri, l=self.l)
            else:
                s_fwd = _decode_qary_lmer_code(ui, self.q, self.l, self.alphabet)
                s_rc = _decode_qary_lmer_code(ri, self.q, self.l, self.alphabet)
            rows.append(
                {
                    "lmer": s_fwd,
                    "rc_lmer": s_rc,
                    "energy_v": val,
                    "site_occupancy": occ,
                    "single_site_pred": float(self.c0 + self.c1 * occ),
                }
            )
        return pd.DataFrame(rows)

    def save(self, path: str | Path) -> None:
        """Save fitted OccupancyGkmModel checkpoint portably (CPU tensors)."""
        if self.v is None or self.w is None or self.alpha_pos is None:
            raise RuntimeError("Cannot save an unfitted OccupancyGkmModel.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        comp_save = None if self.use_fast_dna4 else self.comp
        alpha_save = None if self.use_fast_dna4 else self.alphabet
        torch.save(
            {
                "model_class": "OccupancyGkmModel",
                "q": self.q,
                "l": self.l,
                "k": self.k,
                "alphabet": alpha_save,
                "comp": comp_save,
                "basis_mode": self.basis_mode,
                "rc_symmetric": self.rc_symmetric,
                "w": self.w.detach().cpu(),
                "v": self.v.detach().cpu(),
                "mu": float(self.mu),
                "c0": float(self.c0),
                "c1": float(self.c1),
                "alpha_pos": self.alpha_pos.detach().cpu(),
                "y_transform_meta": self.y_transform_meta,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path | dict, device: torch.device | str | None = None) -> "OccupancyGkmModel":
        """Load a saved OccupancyGkmModel checkpoint (a path, or a dict from `load_checkpoint`) onto `device`."""
        ck = path if isinstance(path, dict) else load_checkpoint(path)
        model = cls(
            q=int(ck["q"]),
            l=int(ck["l"]),
            k=int(ck["k"]),
            alphabet=ck.get("alphabet"),
            comp=None if ck.get("comp") is None else tuple(int(c) for c in ck["comp"]),
            basis_mode=str(ck.get("basis_mode", "span_anchored")),
            rc_symmetric=bool(ck.get("rc_symmetric", True)),
            device=device,
        )
        model.w = ck["w"].to(device=model.device, dtype=torch.float32)
        model.v = ck["v"].to(device=model.device, dtype=torch.float32)
        model.mu = float(ck["mu"])
        model.c0 = float(ck["c0"])
        model.c1 = float(ck["c1"])
        model.alpha_pos = ck["alpha_pos"].to(device=model.device, dtype=torch.float32)
        model.y_transform_meta = ck.get("y_transform_meta")
        return model


# ---------------------------------------------------------------------------
# 4. Afek Biophysical Position-Independent Energetic PWM Baseline (NAR 2025 Eq. 6-7)
# ---------------------------------------------------------------------------


class BiophysicalPwmBaseline:
    """Position-independent energetic Langmuir PWM matching Bayer & Afek (NAR 2025, Eq. 6-7).

    Models probe fluorescence via two-state TF-DNA occupancy summed over forward and
    reverse-complement sliding windows with position- and strand-specific chemical potential:

        y_hat_i = c0 + c1 * sum_{t, strand} sigmoid(-E(s_{i,t,strand}) + mu_{t, strand})
    """

    def __init__(
        self,
        q: int = 4,
        motif_len: int = 10,
        alphabet: str = DNA4_ALPHABET,
        comp: Sequence[int] = DNA4_COMP,
        device: torch.device | str | None = None,
    ) -> None:
        self.q = int(q)
        self.motif_len = int(motif_len)
        self.alphabet = alphabet.upper()
        self.comp = tuple(int(c) for c in comp)
        self.device = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        self.comp_t = torch.tensor(self.comp, dtype=torch.long, device=self.device)
        self.pwm: torch.Tensor | None = None  # (motif_len, q), higher = stronger affinity (-E)
        self.mu_fwd: torch.Tensor | None = None
        self.mu_rev: torch.Tensor | None = None
        self.c0: float = 0.0
        self.c1: float = 1.0
        self.y_transform_meta: dict[str, object] | None = None

    def _to_onehot(self, seqs: Sequence[str] | np.ndarray | torch.Tensor) -> torch.Tensor:
        t = _as_digit_tensor(seqs, q=self.q, alphabet=self.alphabet, device=self.device).long()
        return F.one_hot(t, num_classes=self.q).permute(0, 2, 1).to(torch.float32).contiguous()

    def fit(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        lr: float = 0.05,
        n_steps: int = 450,
        batch_size: int | None = None,
        n_restarts: int = 4,
        seed: int = 42,
        standardize_y: bool = True,
        y_transform: str | None = "none",
        y_clip_quantiles: tuple[float, float] | None = None,
        asinh_cofactor: float | None = None,
        val_frac: float | None = None,
        val_seed: int = 0,
    ) -> dict[str, float | str]:
        """Fit by AdamW with restarts; the best restart is the one with the lowest error on a fixed
        random calibration subsample. ``standardize_y``, ``y_transform``, ``val_frac`` and
        ``val_seed`` work as in :meth:`OccupancyGkmModel.fit`."""
        if val_frac is not None:
            from .validation import _fit_with_holdout

            return _fit_with_holdout(
                self,
                self.fit,
                seqs,
                y,
                val_frac,
                val_seed,
                dict(
                    lr=lr,
                    n_steps=n_steps,
                    batch_size=batch_size,
                    n_restarts=n_restarts,
                    seed=seed,
                    standardize_y=standardize_y,
                    y_transform=y_transform,
                    y_clip_quantiles=y_clip_quantiles,
                    asinh_cofactor=asinh_cofactor,
                ),
            )
        t0 = time.perf_counter()
        if n_restarts < 1:
            raise ValueError(f"Expected n_restarts >= 1, got {n_restarts}.")
        arr = (
            _as_digit_tensor(seqs, q=self.q, alphabet=self.alphabet, device="cpu")
            .numpy()
            .astype(np.uint8, copy=False)
        )
        n_seq, seq_len = arr.shape
        if seq_len < self.motif_len:
            raise ValueError(f"Sequence length {seq_len} < motif_len={self.motif_len}.")
        n_win = seq_len - self.motif_len + 1
        y_use, m_name, tr_meta = _prepare_response_fit(
            y, y_transform=y_transform, y_clip_quantiles=y_clip_quantiles, asinh_cofactor=asinh_cofactor
        )
        y_center, y_scale = _y_center_scale(y_use, standardize_y)
        y_t = torch.as_tensor(y_use, device=self.device).reshape(-1).to(torch.float64)
        if y_t.shape[0] != n_seq:
            raise ValueError(f"y length {y_t.shape[0]} != n_seq {n_seq}.")
        y_t = ((y_t - y_center) / y_scale).to(torch.float32)
        self.y_transform_meta = tr_meta
        x_idx_all = torch.as_tensor(arr, dtype=torch.long, device=self.device)
        bs = n_seq if (batch_size is None and n_seq <= 32768) else min(int(batch_size or 32768), n_seq)

        y_np = y_t.detach().cpu().numpy().astype(np.float64)
        # Empirical-Bayes top double-stranded k-mer seeding (fair Afek NAR 2025 initialization)
        seed_k = min(6 if self.q >= 6 else 8, self.motif_len)
        rc_seed = rc_qary_lmer_table(self.q, seed_k, self.comp, device="cpu").numpy()
        canon_seed = np.minimum(np.arange(self.q**seed_k, dtype=np.int64), rc_seed)
        n_sw = seq_len - seed_k + 1
        s_codes = np.zeros((n_seq, n_sw), dtype=np.int64)
        for p in range(seed_k):
            s_codes = s_codes * self.q + arr[:, p : p + n_sw]
        c_codes = canon_seed[s_codes]
        c_sorted = np.sort(c_codes, axis=1)
        keep_s = np.ones_like(c_sorted, dtype=bool)
        if n_sw > 1:
            keep_s[:, 1:] = c_sorted[:, 1:] != c_sorted[:, :-1]
        row_idx = np.broadcast_to(np.arange(n_seq, dtype=np.int32)[:, None], c_sorted.shape)[keep_s]
        flat_c = c_sorted[keep_s]
        y_med = float(np.median(y_np))
        y_cent = y_np - y_med
        k_cnt = np.bincount(flat_c, minlength=self.q**seed_k).astype(np.float64)
        k_sum = np.bincount(flat_c, weights=y_cent[row_idx], minlength=self.q**seed_k)
        min_cnt = max(3, min(10, n_seq // 1000))
        eb_score = np.where(k_cnt >= min_cnt, k_sum / (k_cnt + 5.0), -1e18)
        top_code = int(np.argmax(eb_score))
        top_digits = np.empty(seed_k, dtype=np.int64)
        tmp_c = top_code
        for p in range(seed_k - 1, -1, -1):
            top_digits[p] = tmp_c % self.q
            tmp_c //= self.q

        slack = self.motif_len - seed_k
        n_sub = min(n_seq, 16384)
        if n_seq > n_sub:  # random calibration subsample: probe order must not matter
            gen_sub = torch.Generator(device=self.device).manual_seed(seed + 7919)
            sub_idx = torch.randperm(n_seq, generator=gen_sub, device=self.device)[:n_sub]
            x_sub = x_idx_all[sub_idx]
            yb_sub = y_t[sub_idx]
        else:
            x_sub = x_idx_all
            yb_sub = y_t
        xb_sub = F.one_hot(x_sub, num_classes=self.q).permute(0, 2, 1).to(torch.float32)
        top_probe_idx = int(np.argmax(y_np))
        c0_pct = float(np.percentile(y_np, 20))
        c1_pct = max(float(np.percentile(y_np, 99.9) - c0_pct), 1.0)
        raw_c1_pct = math.log(math.expm1(c1_pct)) if c1_pct < 20.0 else c1_pct

        best_loss = float("inf")
        best_state = None

        for r_i in range(n_restarts):
            gen = torch.Generator(device=self.device).manual_seed(seed + 97 * r_i)
            if n_restarts >= 2 and r_i == n_restarts - 1:
                # Hybrid pool final restart: top-probe central bump + mu=-5.0 percentile init
                pwm_init = torch.randn((self.motif_len, self.q), generator=gen, device=self.device) * 0.25
                p0 = arr[top_probe_idx]
                mid0 = max(0, (seq_len - self.motif_len) // 2)
                for j in range(self.motif_len):
                    pwm_init[j, int(p0[mid0 + j])] += 0.6
                pwm_p = nn.Parameter(pwm_init)
                mu_f = nn.Parameter(torch.full((n_win,), -5.0, dtype=torch.float32, device=self.device))
                mu_r = nn.Parameter(torch.full((n_win,), -5.0, dtype=torch.float32, device=self.device))
                c0_p = nn.Parameter(torch.tensor(c0_pct, dtype=torch.float32, device=self.device))
                raw_c1_p = nn.Parameter(torch.tensor(raw_c1_pct, dtype=torch.float32, device=self.device))
            else:
                pwm_init = torch.randn((self.motif_len, self.q), generator=gen, device=self.device) * 0.20
                off = r_i % (slack + 1)
                for j in range(seed_k):
                    pwm_init[off + j, int(top_digits[j])] += 2.2
                pwm_init = pwm_init - pwm_init.mean(dim=1, keepdim=True)

                # Closed-form OLS calibration of (c0, c1) at mu = -3.0 on subsample
                with torch.no_grad():
                    wf0 = pwm_init.T.unsqueeze(0)
                    wr0 = pwm_init.flip(0)[:, self.comp_t].T.unsqueeze(0)
                    occ0 = (
                        torch.sigmoid(F.conv1d(xb_sub, wf0).squeeze(1) - 3.0)
                        + torch.sigmoid(F.conv1d(xb_sub, wr0).squeeze(1) - 3.0)
                    ).sum(dim=1)
                    o_m = float(occ0.mean().item())
                    y_m = float(yb_sub.mean().item())
                    cov_oy = float(((occ0 - o_m) * (yb_sub - y_m)).mean().item())
                    var_o = float(((occ0 - o_m) ** 2).mean().item())
                    c1_init = max(cov_oy / max(var_o, 1e-6), 0.5)
                    c0_init = y_m - c1_init * o_m
                    raw_c1_init = math.log(math.expm1(c1_init)) if c1_init < 20.0 else c1_init

                pwm_p = nn.Parameter(pwm_init)
                mu_f = nn.Parameter(torch.full((n_win,), -3.0, dtype=torch.float32, device=self.device))
                mu_r = nn.Parameter(torch.full((n_win,), -3.0, dtype=torch.float32, device=self.device))
                c0_p = nn.Parameter(torch.tensor(c0_init, dtype=torch.float32, device=self.device))
                raw_c1_p = nn.Parameter(torch.tensor(raw_c1_init, dtype=torch.float32, device=self.device))

            opt = torch.optim.AdamW([pwm_p, mu_f, mu_r, c0_p, raw_c1_p], lr=lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(n_steps), 1), eta_min=lr * 0.05)

            perm = torch.arange(n_seq, device=self.device)
            cursor = n_seq
            xb_full = (
                F.one_hot(x_idx_all, num_classes=self.q).permute(0, 2, 1).to(torch.float32)
                if bs >= n_seq
                else None
            )
            for _ in range(n_steps):
                if xb_full is None:
                    if cursor + bs > n_seq:
                        perm = torch.randperm(n_seq, generator=gen, device=self.device)
                        cursor = 0
                    idx = perm[cursor : cursor + bs]
                    cursor += bs
                    xb = F.one_hot(x_idx_all[idx], num_classes=self.q).permute(0, 2, 1).to(torch.float32)
                    yb = y_t[idx]
                else:
                    xb = xb_full
                    yb = y_t

                opt.zero_grad(set_to_none=True)
                pwm_c = pwm_p - pwm_p.mean(dim=1, keepdim=True)
                w_fwd = pwm_c.T.unsqueeze(0)  # (1, q, motif_len)
                w_rev = pwm_c.flip(0)[:, self.comp_t].T.unsqueeze(0)
                s_f = F.conv1d(xb, w_fwd).squeeze(1)
                s_r = F.conv1d(xb, w_rev).squeeze(1)
                occ = torch.sigmoid(s_f + mu_f.unsqueeze(0)) + torch.sigmoid(s_r + mu_r.unsqueeze(0))
                y_hat = c0_p + F.softplus(raw_c1_p) * occ.sum(dim=1)
                mse = F.mse_loss(y_hat, yb)
                reg = 1e-4 * (pwm_c * pwm_c).sum() + 1e-3 * (
                    ((mu_f[1:] - mu_f[:-1]) ** 2).sum() + ((mu_r[1:] - mu_r[:-1]) ** 2).sum()
                )
                (mse + reg).backward()
                opt.step()
                sched.step()

            # Compare restarts on the same calibration subsample with their final parameters
            with torch.no_grad():
                pwm_c = pwm_p - pwm_p.mean(dim=1, keepdim=True)
                s_f = F.conv1d(xb_sub, pwm_c.T.unsqueeze(0)).squeeze(1)
                s_r = F.conv1d(xb_sub, pwm_c.flip(0)[:, self.comp_t].T.unsqueeze(0)).squeeze(1)
                occ = torch.sigmoid(s_f + mu_f.unsqueeze(0)) + torch.sigmoid(s_r + mu_r.unsqueeze(0))
                last_mse = float(F.mse_loss(c0_p + F.softplus(raw_c1_p) * occ.sum(dim=1), yb_sub).item())

            if last_mse < best_loss:
                best_loss = last_mse
                with torch.no_grad():
                    pwm_c = (pwm_p - pwm_p.mean(dim=1, keepdim=True)).detach().clone()
                    best_state = (
                        pwm_c,
                        mu_f.detach().clone(),
                        mu_r.detach().clone(),
                        float(c0_p.detach().item()),
                        float(F.softplus(raw_c1_p).detach().item()),
                    )

        assert best_state is not None
        self.pwm, self.mu_fwd, self.mu_rev, c0_z, c1_z = best_state
        self.c0 = y_center + y_scale * c0_z
        self.c1 = y_scale * c1_z
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "final_mse": best_loss * y_scale * y_scale,
            "fit_sec": round(time.perf_counter() - t0, 3),
            "y_center": y_center,
            "y_scale": y_scale,
            "y_transform": m_name,
        }

    @torch.no_grad()
    def predict(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        use_pos_weights: bool = True,
        inverse_transform: bool = False,
    ) -> torch.Tensor:
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("BiophysicalPwmBaseline has not been fitted yet.")
        s_t = _as_digit_tensor(seqs, q=self.q, alphabet=self.alphabet, device=self.device).long()
        n_seq, seq_len = s_t.shape
        if seq_len < self.motif_len:
            raise ValueError(f"Sequence length {seq_len} < motif_len={self.motif_len}.")
        n_win = seq_len - self.motif_len + 1
        w_fwd = self.pwm.T.unsqueeze(0)
        w_rev = self.pwm.flip(0)[:, self.comp_t].T.unsqueeze(0)

        if use_pos_weights:
            mf, mr = self.mu_fwd, self.mu_rev
            if int(mf.numel()) != n_win:
                mf = _resample_pos_weights(mf, n_win, "The positional chemical potential (mu_fwd / mu_rev)")
                mr = F.interpolate(mr.view(1, 1, -1), size=n_win, mode="linear", align_corners=True).view(n_win)
        else:
            m_avg = 0.5 * (float(self.mu_fwd.mean().item()) + float(self.mu_rev.mean().item()))
            mf = torch.full((n_win,), m_avg, dtype=torch.float32, device=self.device)
            mr = mf

        out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        chunk = 32768
        for i0 in range(0, n_seq, chunk):
            i1 = min(n_seq, i0 + chunk)
            xb = F.one_hot(s_t[i0:i1], num_classes=self.q).permute(0, 2, 1).to(torch.float32)
            s_f = F.conv1d(xb, w_fwd).squeeze(1)
            s_r = F.conv1d(xb, w_rev).squeeze(1)
            occ = torch.sigmoid(s_f + mf.unsqueeze(0)) + torch.sigmoid(s_r + mr.unsqueeze(0))
            out[i0:i1] = self.c0 + self.c1 * occ.sum(dim=1)
        if inverse_transform and self.y_transform_meta is not None:
            return inverse_transform_response(out, self.y_transform_meta).to(
                device=self.device, dtype=torch.float32
            )
        return out

    @torch.no_grad()
    def score_short_motifs(self, motifs: Sequence[str], max_flank_contexts: int = 1 << 20) -> np.ndarray:
        """Score motifs of any length (mixed lengths allowed) with the energetic PWM.

        Motifs at least ``motif_len`` long are scored by :meth:`predict` without positional weights.
        A shorter motif is scored the same way :meth:`OccupancyGkmModel.score_short_motifs` scores
        it: summed over its ``motif_len - m + 1`` alignments on the PWM and its reverse complement,
        with the *occupancy* averaged over every choice of the uncovered PWM positions. The average is
        exact up to ``max_flank_contexts`` flank combinations per alignment and uses that many seeded
        random flank contexts above it.
        """
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("BiophysicalPwmBaseline has not been fitted yet.")
        if len(motifs) == 0:
            return np.empty(0, dtype=np.float64)
        out = np.empty(len(motifs), dtype=np.float64)
        by_len: dict[int, list[int]] = {}
        for i, m in enumerate(motifs):
            by_len.setdefault(len(m), []).append(i)

        m_avg = 0.5 * (float(self.mu_fwd.mean().item()) + float(self.mu_rev.mean().item()))
        pwm_f = self.pwm.double()  # (M, q)
        pwm_r = self.pwm.flip(0)[:, self.comp_t].double()

        def flank_energies(pwm: torch.Tensor, off: int, m_len: int) -> torch.Tensor:
            """Energies of the uncovered PWM positions over all (or sampled) flank contexts."""
            rows = [p for p in range(self.motif_len) if not (off <= p < off + m_len)]
            if self.q ** len(rows) <= max_flank_contexts:
                vals = torch.zeros(1, dtype=torch.float64, device=self.device)
                for p in rows:
                    vals = (vals.unsqueeze(1) + pwm[p].unsqueeze(0)).reshape(-1)
                return vals
            gen = torch.Generator(device=self.device).manual_seed(12345 + 131 * off + m_len)
            draws = torch.randint(
                0, self.q, (max_flank_contexts, len(rows)), generator=gen, device=self.device
            )
            return pwm[rows].gather(1, draws.T).sum(dim=0)

        for m_len, idxs in by_len.items():
            sub_m = [motifs[i] for i in idxs]
            if m_len >= self.motif_len:
                preds = self.predict(sub_m, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                for out_i, val in zip(idxs, preds):
                    out[out_i] = val
                continue
            arr_t = torch.as_tensor(
                encode_qary_seqs(sub_m, alphabet=self.alphabet), dtype=torch.long, device=self.device
            )
            xb = F.one_hot(arr_t, num_classes=self.q).permute(0, 2, 1).to(torch.float64)  # (N, q, m)
            total = torch.zeros((len(sub_m),), dtype=torch.float64, device=self.device)
            for off in range(self.motif_len - m_len + 1):
                for pwm in (pwm_f, pwm_r):
                    core = F.conv1d(xb, pwm[off : off + m_len].T.unsqueeze(0)).reshape(-1)  # (N,)
                    fl = flank_energies(pwm, off, m_len)
                    step = max(1, (1 << 24) // int(fl.numel()))
                    for i0 in range(0, len(sub_m), step):
                        total[i0 : i0 + step] += torch.sigmoid(
                            core[i0 : i0 + step].unsqueeze(1) + fl.unsqueeze(0) + m_avg
                        ).mean(dim=1)
            vals = (self.c0 + self.c1 * total).cpu().numpy()
            for out_i, val in zip(idxs, vals):
                out[out_i] = val
        return out

    def save(self, path: str | Path) -> None:
        """Save fitted BiophysicalPwmBaseline checkpoint portably (CPU tensors, weights_only-safe)."""
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("Cannot save an unfitted BiophysicalPwmBaseline.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "BiophysicalPwmBaseline",
                "q": self.q,
                "motif_len": self.motif_len,
                "alphabet": self.alphabet,
                "comp": self.comp,
                "pwm": self.pwm.detach().cpu(),
                "mu_fwd": self.mu_fwd.detach().cpu(),
                "mu_rev": self.mu_rev.detach().cpu(),
                "c0": float(self.c0),
                "c1": float(self.c1),
                "y_transform_meta": self.y_transform_meta,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path | dict, device: torch.device | str | None = None) -> "BiophysicalPwmBaseline":
        """Load a saved BiophysicalPwmBaseline checkpoint onto ``device``."""
        ck = path if isinstance(path, dict) else load_checkpoint(path)
        model = cls(
            q=int(ck["q"]),
            motif_len=int(ck["motif_len"]),
            alphabet=str(ck.get("alphabet", DNA4_ALPHABET)),
            comp=tuple(int(c) for c in ck.get("comp", DNA4_COMP)),
            device=device,
        )
        model.pwm = ck["pwm"].to(device=model.device, dtype=torch.float32)
        model.mu_fwd = ck["mu_fwd"].to(device=model.device, dtype=torch.float32)
        model.mu_rev = ck["mu_rev"].to(device=model.device, dtype=torch.float32)
        model.c0 = float(ck["c0"])
        model.c1 = float(ck["c1"])
        model.y_transform_meta = ck.get("y_transform_meta")
        return model


# ---------------------------------------------------------------------------
# 5. Native Arbitrary-q Eulerian & Constrained Hairpin-Safe Mod-uPBM Design
# ---------------------------------------------------------------------------


def generate_qary_eulerian_debruijn(
    q: int,
    order: int,
    seed: int = 0,
    prefer_non_homopolymer: bool = True,
) -> np.ndarray:
    """Generate an exact order-n de Bruijn cycle of length q^order over ANY alphabet size q >= 2.

    Unlike LFSRs (which require q to be a prime power and therefore cannot directly generate
    q = 6 5mC sequences without a GF(7^7) bloat/replacement hack), Hierholzer's Eulerian
    algorithm on B(q, order) works identically for every composite q (q = 6, 10, ...).
    """
    if q < 2 or order < 2:
        raise ValueError(f"Require q >= 2 and order >= 2, got q={q}, order={order}.")
    n_nodes = q ** (order - 1)
    mod_mask = n_nodes  # next_node = (u * q + sym) % n_nodes
    rng = np.random.default_rng(seed)

    # Precompute outgoing edge order per vertex (placing homopolymer extension last when requested)
    out_order = np.empty((n_nodes, q), dtype=np.uint8)
    base_syms = np.arange(q, dtype=np.uint8)
    if prefer_non_homopolymer:
        for u in range(n_nodes):
            last_sym = u % q
            others = base_syms[base_syms != last_sym].copy()
            rng.shuffle(others)
            out_order[u, : q - 1] = others
            out_order[u, q - 1] = last_sym
    else:
        for u in range(n_nodes):
            row = base_syms.copy()
            rng.shuffle(row)
            out_order[u] = row

    next_ptr = np.zeros(n_nodes, dtype=np.uint8)
    start_node = int(rng.integers(0, n_nodes))
    node_stack = [start_node]
    sym_stack = [-1]
    circuit: list[int] = []

    while node_stack:
        u = node_stack[-1]
        p = int(next_ptr[u])
        if p < q:
            sym = int(out_order[u, p])
            next_ptr[u] = p + 1
            v = (u * q + sym) % mod_mask
            node_stack.append(v)
            sym_stack.append(sym)
        else:
            node_stack.pop()
            s_out = sym_stack.pop()
            if s_out >= 0:
                circuit.append(s_out)

    circuit.reverse()
    cycle = np.asarray(circuit, dtype=np.uint8)
    if len(cycle) != q**order:
        raise RuntimeError(f"Eulerian cycle length {len(cycle)} != q^order {q**order}.")
    return cycle


def universal_probes_per_cycle(q: int, order: int, var_len: int) -> int:
    """Return the exact number of probes required to cover one full base-``q`` de Bruijn cycle."""
    if int(q) < 2 or int(order) < 2:
        raise ValueError(f"Require q >= 2 and order >= 2, got q={q}, order={order}.")
    stride = int(var_len) - (int(order) - 1)
    if stride <= 0:
        raise ValueError(f"var_len={var_len} must be >= order={order}.")
    return math.ceil((int(q) ** int(order)) / stride)


def _validate_flanks_in_alphabet(alphabet: str, **flanks: str) -> None:
    alpha_u = alphabet.upper()
    alpha_set = set(alpha_u)
    for name, val in flanks.items():
        if not val:
            continue
        bad = sorted({ch for ch in val.upper() if ch not in alpha_set})
        if bad:
            raise ValueError(
                f"{name}={val!r} contains symbol(s) {bad} outside alphabet {alpha_u!r}. "
                "For custom alphabets without those bases, pass clamp_5p='', clamp_3p=''."
            )


def _validate_hazard_thresholds(
    max_homopolymer: int | None,
    stem_len: int | None,
    min_loop: int = 3,
) -> tuple[int | None, int | None, int]:
    if max_homopolymer is not None:
        max_hp = int(max_homopolymer)
        if max_hp < 1:
            raise ValueError(
                f"Expected max_homopolymer >= 1 or None (to disable), got {max_homopolymer!r}."
            )
    else:
        max_hp = None
    if stem_len is not None:
        st_len = int(stem_len)
        if st_len < 1:
            raise ValueError(
                f"Expected stem_len >= 1 or None (to disable), got {stem_len!r}."
            )
        ml = int(min_loop)
        if ml < 0:
            raise ValueError(f"Expected min_loop >= 0, got {min_loop!r}.")
    else:
        st_len = None
        ml = int(min_loop)
    return max_hp, st_len, ml


def _has_fixed_flank_stem(
    n_full: int,
    l_5p: int,
    l_var_end: int,
    clamp_5p: str,
    right_flank: str,
    alphabet: str,
    comp_t: tuple[int, ...],
    chem: ChemIdentity | None,
    stem_len: int,
    min_loop: int,
) -> bool:
    """Return True if fixed flanks alone already contain a reverse-complement stem >= stem_len."""
    pair_a, pair_b = _build_stem_pairs(n_full, stem_len, min_loop)
    if len(pair_a) == 0:
        return False
    a_fixed = (pair_a + stem_len <= l_5p) | (pair_a >= l_var_end)
    b_fixed = (pair_b + stem_len <= l_5p) | (pair_b >= l_var_end)
    both = a_fixed & b_fixed
    if not bool(both.any()):
        return False
    q_h = len(alphabet) if chem is None else chem.q
    comp_h = comp_t if chem is None else chem.comp
    rc_stem = rc_qary_lmer_table(q_h, stem_len, comp_h, device="cpu").numpy()
    dummy_var = alphabet[0] * (l_var_end - l_5p)
    arr = encode_qary_seqs([f"{clamp_5p}{dummy_var}{right_flank}"], alphabet=alphabet)[0]
    arr_h = arr if chem is None else chem.lut[arr]
    for a, b in zip(pair_a[both], pair_b[both]):
        ca = 0
        cb = 0
        for p in range(stem_len):
            ca = ca * q_h + int(arr_h[int(a) + p])
            cb = cb * q_h + int(arr_h[int(b) + p])
        if ca == int(rc_stem[cb]):
            return True
    return False


def slice_debruijn_to_probes(
    cycle: np.ndarray,
    order: int,
    var_len: int = 25,
    alphabet: str = MOD_5MC_ALPHABET,
    clamp_5p: str = "GCG",
    clamp_3p: str = "GCG",
) -> list[str]:
    """Slice a circular length-(q^order) de Bruijn cycle into overlapping clamped PBM probes."""
    if int(order) < 2:
        raise ValueError(f"Require order >= 2, got order={order}.")
    stride = var_len - (order - 1)
    if stride <= 0:
        raise ValueError(f"var_len={var_len} must be >= order={order}.")
    _validate_flanks_in_alphabet(alphabet, clamp_5p=clamp_5p, clamp_3p=clamp_3p)
    n_tot = len(cycle)
    ext = np.concatenate([cycle, cycle[:var_len]])
    alpha_arr = np.frombuffer(alphabet.upper().encode("ascii"), dtype=np.uint8)
    probes: list[str] = []
    for start in range(0, n_tot, stride):
        var_str = alpha_arr[ext[start : start + var_len]].tobytes().decode("ascii")
        probes.append(f"{clamp_5p}{var_str}{clamp_3p}")
    return probes


# Chemical identity of every symbol on the synthesised (read) strand, per built-in alphabet.
# In ACMWGT, M is 5-methylcytosine (a cytosine for base pairing) and W is a guanine whose partner on
# the opposite strand is 5mC (an ordinary guanine on the read strand).
DEFAULT_CHEM_MAPS: dict[str, str] = {DNA4_ALPHABET: "ACGT", MOD_5MC_ALPHABET: "ACCGGT"}
HAZARD_IDENTITIES = ("symbol", "chemical")


class ChemIdentity:
    """Projection of an alphabet onto chemical bases, used to judge synthesis and folding hazards.

    Attributes:
        lut: ``(q,)`` int64 array mapping each symbol index to its chemical-base index.
        symbols: The distinct chemical bases, in index order (e.g. ``"ACGT"``).
        q: Number of distinct chemical bases.
        comp: Complement involution on the chemical bases, induced by the alphabet's own ``comp``.
        chem_map: The per-symbol chemical base string (e.g. ``"ACCGGT"`` for ``"ACMWGT"``).
    """

    def __init__(self, alphabet: str, comp: Sequence[int], chem_map: str | dict[str, str]) -> None:
        alpha_u = alphabet.upper()
        q = len(alpha_u)
        if isinstance(chem_map, dict):
            missing = [c for c in alpha_u if c not in chem_map and c.lower() not in chem_map]
            if missing:
                raise ValueError(f"chem_map is missing symbols {missing} of alphabet {alpha_u!r}.")
            mapped = [str(chem_map.get(c, chem_map.get(c.lower()))).upper() for c in alpha_u]
            if any(len(v) != 1 for v in mapped):
                raise ValueError(f"chem_map values must be single chemical-base characters, got {chem_map!r}.")
            chem_str = "".join(mapped)
        else:
            chem_str = str(chem_map).upper()
        if len(chem_str) != q:
            raise ValueError(
                f"chem_map must give one chemical base per symbol of {alpha_u!r} ({q} characters), got {chem_str!r}."
            )
        self.chem_map = chem_str
        self.symbols = "".join(sorted(set(chem_str)))
        self.q = len(self.symbols)
        self.lut = np.array([self.symbols.index(c) for c in chem_str], dtype=np.int64)
        comp_t = tuple(int(c) for c in comp)
        comp_chem = [-1] * self.q
        for s_idx in range(q):
            c_idx = int(self.lut[s_idx])
            partner = int(self.lut[comp_t[s_idx]])
            if comp_chem[c_idx] not in (-1, partner):
                raise ValueError(
                    f"chem_map {chem_str!r} is inconsistent with the complement of alphabet {alpha_u!r}: symbols "
                    f"sharing chemical base {self.symbols[c_idx]!r} pair with different chemical bases."
                )
            comp_chem[c_idx] = partner
        if any(comp_chem[comp_chem[i]] != i for i in range(self.q)):
            raise ValueError(f"chem_map {chem_str!r} does not induce a valid complement on {self.symbols!r}.")
        self.comp = tuple(comp_chem)
        self.is_identity = bool(np.array_equal(self.lut, np.arange(q))) and self.symbols == alpha_u

    def classes(self) -> list[list[int]]:
        """Symbol indices grouped by chemical base."""
        return [[int(i) for i in np.flatnonzero(self.lut == c)] for c in range(self.q)]


def resolve_chem_identity(
    alphabet: str,
    comp: Sequence[int],
    chem_map: str | dict[str, str] | None = None,
) -> ChemIdentity | None:
    """Return the chemical identity of ``alphabet`` (built-in default when ``chem_map`` is None), or
    None for a custom alphabet without a ``chem_map``."""
    if chem_map is None:
        chem_map = DEFAULT_CHEM_MAPS.get(alphabet.upper())
        if chem_map is None:
            return None
    return ChemIdentity(alphabet, comp, chem_map)


def resolve_mod_symbols(
    alphabet: str,
    comp: Sequence[int],
    chem_map: str | dict[str, str] | None = None,
    mod_symbols: str | Sequence[str] | None = None,
) -> str:
    """Return the symbols of ``alphabet`` that count as modified bases, in alphabet order.

    With ``mod_symbols=None`` these are the symbols whose letter differs from their chemical base in
    ``chem_map`` (the built-in map when ``chem_map`` is None): ``"MW"`` for ``"ACMWGT"`` (``M`` is
    5mC on the read strand, ``W`` is a guanine paired with 5mC on the other strand), ``"YZ"`` for
    ``"ACGTYZ"`` with ``chem_map="ACGTAT"``, and ``""`` for plain ``"ACGT"``. Counting both members
    of a modified pair measures the share of duplex positions that carry a modification on either
    strand; pass ``mod_symbols="M"`` to count only modified bases on the synthesised strand.
    """
    alpha_u = alphabet.upper()
    if mod_symbols is not None:
        want = {str(s).upper() for s in mod_symbols}
        bad = sorted(s for s in want if len(s) != 1 or s not in alpha_u)
        if bad:
            raise ValueError(f"mod_symbols {bad} are not single symbols of alphabet {alpha_u!r}.")
        return "".join(ch for ch in alpha_u if ch in want)
    chem = resolve_chem_identity(alpha_u, comp, chem_map)
    if chem is None:
        raise ValueError(
            f"The modified symbols of the custom alphabet {alpha_u!r} are unknown: pass mod_symbols=... "
            "(e.g. 'MW') or chem_map=... (one chemical base per symbol)."
        )
    return "".join(ch for ch, base in zip(alpha_u, chem.chem_map) if ch != base)


def _composition_features(
    alphabet: str,
    comp: Sequence[int],
    chem_map: str | dict[str, str] | None,
    target_gc: float | None,
    target_mod_frac: float | None,
    mod_symbols: str | Sequence[str] | None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-symbol 0/1 indicator rows and targets for the requested composition controls.

    Returns ``(names, features (J, q), targets (J,))`` with names drawn from ``'gc'`` (chemical G+C)
    and ``'mod'`` (modified symbols), in that order.
    """
    alpha_u = alphabet.upper()
    names: list[str] = []
    rows: list[np.ndarray] = []
    targets: list[float] = []
    if target_gc is not None:
        t_gc = float(target_gc)
        if not (0.0 < t_gc < 1.0):
            raise ValueError(f"Expected target_gc in (0, 1), got {target_gc}.")
        chem = resolve_chem_identity(alpha_u, comp, chem_map)
        if chem is None or "G" not in chem.symbols or "C" not in chem.symbols:
            raise ValueError(
                f"target_gc on alphabet {alpha_u!r} needs chem_map=... naming the chemical base of every "
                "symbol (with both G and C present), e.g. 'ACCGGT' for 'ACMWGT'."
            )
        names.append("gc")
        rows.append(np.array([1.0 if base in "GC" else 0.0 for base in chem.chem_map]))
        targets.append(t_gc)
    if target_mod_frac is not None:
        t_mod = float(target_mod_frac)
        if not (0.0 < t_mod < 1.0):
            raise ValueError(
                f"Expected target_mod_frac in (0, 1), got {target_mod_frac}. For a design without any "
                "modified base, design on the unmodified alphabet instead."
            )
        mods = resolve_mod_symbols(alpha_u, comp, chem_map, mod_symbols)
        if not mods:
            raise ValueError(f"target_mod_frac needs a modified-base alphabet; {alpha_u!r} has no modified symbols.")
        names.append("mod")
        rows.append(np.array([1.0 if ch in mods else 0.0 for ch in alpha_u]))
        targets.append(t_mod)
    q = len(alpha_u)
    feats = np.stack(rows) if rows else np.zeros((0, q))
    return names, feats, np.asarray(targets, dtype=np.float64)


def _check_sym_targets(feats: np.ndarray, targets: np.ndarray, names: Sequence[str]) -> None:
    """Raise unless some strictly positive symbol mix meets all composition targets at once."""
    if not (np.all(np.isfinite(feats)) and np.all(np.isfinite(targets))):
        raise ValueError("Composition features and targets must be finite numbers.")
    n_f, q = feats.shape
    aug = np.vstack([np.ones((1, q)), feats])
    if int(np.linalg.matrix_rank(aug)) < n_f + 1:
        raise ValueError(
            f"The composition controls {list(names)} are redundant on this alphabet (one is fixed by the "
            "others, or is the same for every symbol); drop one of them."
        )
    from scipy.optimize import linprog

    # Open-simplex margin LP: maximize t s.t. aug @ p == [1, targets], p_i >= t, t >= 0
    c_lp = np.zeros(q + 1, dtype=np.float64)
    c_lp[-1] = -1.0
    a_eq = np.hstack([aug, np.zeros((n_f + 1, 1), dtype=np.float64)])
    b_eq = np.concatenate([[1.0], targets])
    a_ub = np.hstack([-np.eye(q, dtype=np.float64), np.ones((q, 1), dtype=np.float64)])
    b_ub = np.zeros(q, dtype=np.float64)
    res = linprog(
        c=c_lp,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0.0, 1.0)] * (q + 1),
        method="highs",
    )
    if not bool(res.success) or float(res.x[-1]) <= 1e-12:
        asked = ", ".join(f"{n}={t:g}" for n, t in zip(names, targets))
        spans = ", ".join(f"{n} in ({feats[j].min():g}, {feats[j].max():g})" for j, n in enumerate(names))
        raise ValueError(
            f"The composition targets ({asked}) cannot be met together by any mix of the alphabet's symbols "
            f"(each must lie strictly inside its range: {spans}; and jointly, e.g. modified symbols that are "
            "all G/C cannot exceed the G+C target)."
        )


def _resolve_hazard_identity(
    alphabet: str,
    comp: Sequence[int],
    hazard_identity: str,
    chem_map: str | dict[str, str] | None,
) -> ChemIdentity | None:
    """Return the ChemIdentity to judge hazards with, or None to judge them on the symbols themselves."""
    if hazard_identity not in HAZARD_IDENTITIES:
        raise ValueError(f"hazard_identity must be one of {HAZARD_IDENTITIES}, got {hazard_identity!r}.")
    if hazard_identity == "symbol":
        return None
    chem = resolve_chem_identity(alphabet, comp, chem_map)
    if chem is None:
        raise ValueError(
            f"hazard_identity='chemical' needs chem_map=... for the custom alphabet {alphabet.upper()!r} "
            "(one chemical base per symbol, e.g. 'ACCGGT' for 'ACMWGT')."
        )
    return chem


def _build_stem_pairs(n_full: int, stem_len: int, min_loop: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute all (a, b) window pairs with b >= a + stem_len + min_loop inside length n_full."""
    max_a = n_full - 2 * stem_len - min_loop
    if max_a < 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pa: list[int] = []
    pb: list[int] = []
    for a in range(max_a + 1):
        for b in range(a + stem_len + min_loop, n_full - stem_len + 1):
            pa.append(a)
            pb.append(b)
    return np.asarray(pa, dtype=np.int64), np.asarray(pb, dtype=np.int64)


def _batch_violation_counts(
    arr_batch: np.ndarray,
    q: int,
    rc_stem: np.ndarray | None,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    max_homopolymer: int | None = 3,
    stem_len: int | None = 6,
    *,
    homo_lo: int = 0,
    homo_hi: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized count of homopolymer (> max_homopolymer) and internal stem (>= stem_len) violations."""
    n_seq, n_full = arr_batch.shape
    if max_homopolymer is not None and n_full > max_homopolymer:
        h_hi = (n_full - max_homopolymer) if homo_hi is None else min(n_full - max_homopolymer, int(homo_hi))
        h_lo = max(0, int(homo_lo))
        if h_lo < h_hi:
            eq_adj = arr_batch[:, 1:] == arr_batch[:, :-1]
            n_hw = h_hi - h_lo
            homo_win = np.ones((n_seq, n_hw), dtype=bool)
            for off in range(max_homopolymer):
                homo_win &= eq_adj[:, h_lo + off : h_hi + off]
            n_homo = homo_win.sum(axis=1)
        else:
            n_homo = np.zeros(n_seq, dtype=np.int64)
    else:
        n_homo = np.zeros(n_seq, dtype=np.int64)

    if stem_len is not None and rc_stem is not None and len(pair_a) > 0:
        n_sw = n_full - stem_len + 1
        s_codes = np.zeros((n_seq, n_sw), dtype=np.int64)
        for p in range(stem_len):
            s_codes = s_codes * q + arr_batch[:, p : p + n_sw]
        rc_s = rc_stem[s_codes]
        # Compare window pairs in row chunks: the (rows, pairs) table is never held for all rows at once
        n_stem = np.empty(n_seq, dtype=np.int64)
        rows = max(1, (1 << 23) // max(len(pair_a), 1))
        for r0 in range(0, n_seq, rows):
            r1 = min(n_seq, r0 + rows)
            n_stem[r0:r1] = (s_codes[r0:r1][:, pair_a] == rc_s[r0:r1][:, pair_b]).sum(axis=1)
    else:
        n_stem = np.zeros(n_seq, dtype=np.int64)

    return n_homo, n_stem


def _find_first_violation(
    arr: np.ndarray,
    comp: Sequence[int],
    max_homopolymer: int | None = 3,
    stem_len: int | None = 6,
    min_loop: int = 3,
    *,
    q: int | None = None,
    rc_stem: np.ndarray | None = None,
    pair_a: np.ndarray | None = None,
    pair_b: np.ndarray | None = None,
    homo_lo: int = 0,
    homo_hi: int | None = None,
) -> tuple[str, int, int] | None:
    """Return ('homopolymer', start, end) or ('stem', i, j) for the first violation, or None."""
    n = len(arr)
    # 1. Homopolymer run > max_homopolymer
    if max_homopolymer is not None and n > max_homopolymer:
        h_hi = (n - max_homopolymer) if homo_hi is None else min(n - max_homopolymer, int(homo_hi))
        h_lo = max(0, int(homo_lo))
        if h_lo < h_hi:
            eq_adj = arr[1:] == arr[:-1]
            n_hw = h_hi - h_lo
            homo_win = np.ones(n_hw, dtype=bool)
            for off in range(max_homopolymer):
                homo_win &= eq_adj[h_lo + off : h_hi + off]
            hits_h = np.flatnonzero(homo_win)
            if len(hits_h) > 0:
                st = h_lo + int(hits_h[0])
                en = st + max_homopolymer + 1
                while en < n and arr[en] == arr[st]:
                    en += 1
                return ("homopolymer", st, en)

    # 2. Internal self-complementary reverse-complement stem of length >= stem_len with loop >= min_loop
    if stem_len is None:
        return None
    q_val = len(comp) if q is None else int(q)
    if pair_a is None or pair_b is None:
        pair_a, pair_b = _build_stem_pairs(n, stem_len, min_loop)
    if len(pair_a) > 0:
        if rc_stem is None:
            rc_stem = rc_qary_lmer_table(q_val, stem_len, comp, device="cpu").numpy()
        n_sw = n - stem_len + 1
        s_codes = np.zeros(n_sw, dtype=np.int64)
        for p in range(stem_len):
            s_codes = s_codes * q_val + arr[p : p + n_sw]
        hits_s = np.flatnonzero(s_codes[pair_a] == rc_stem[s_codes[pair_b]])
        if len(hits_s) > 0:
            idx0 = int(hits_s[0])
            return ("stem", int(pair_a[idx0]), int(pair_b[idx0]))
    return None


def design_constrained_mod_upbm_probes(
    n_probes: int = 47061,
    var_len: int = 25,
    order: int = 7,
    alphabet: str = MOD_5MC_ALPHABET,
    comp: Sequence[int] = MOD_5MC_COMP,
    max_homopolymer: int | None = 3,
    stem_len: int | None = 6,
    min_loop: int = 3,
    clamp_5p: str = "GCG",
    clamp_3p: str = "GCG",
    seed: int = 42,
    hazard_identity: str = "symbol",
    chem_map: str | dict[str, str] | None = None,
    max_repair_iters: int = 12,
    return_report: bool = False,
    primer_3p: str = "",
    require_full_cycle: bool = False,
) -> list[str] | tuple[list[str], dict[str, float | int | bool | str | None]]:
    """Design a hazard-repaired native base-q universal probe library.

    Packs several independently seeded Eulerian de Bruijn cycles up to `n_probes`, then repairs
    homopolymers (> max_homopolymer) and internal hairpin stems (>= stem_len bp) by single-base
    substitutions in the variable region, preferring edits that keep (order-1)-mer coverage even.

    Pass ``max_homopolymer=None`` or ``stem_len=None`` to disable either check.

    Repair trades coverage for hazard removal: every substitution replaces up to `order` of the
    order-mers that the de Bruijn cycle had placed there, so a few valid order-mers end up on no
    probe. The function checks its own result: if any probe still violates a rule after
    `max_repair_iters` attempts a RuntimeWarning is raised, and `return_report=True` returns
    `(probes, report)` where the report holds the remaining violation counts, ``cycle_probes_1x``,
    ``truncated_below_1x_cycle``, and the audit of the final array.

    Args:
        hazard_identity: ``'symbol'`` (default) judges runs and stems on the alphabet symbols, so
            ``GWGW`` is not a run and ``C`` pairs only with ``G``. ``'chemical'`` judges them on the
            chemical bases of the synthesised strand given by ``chem_map`` (for ``ACMWGT``: M is a
            cytosine and W is a guanine), so ``GWGW`` is a G-run and C/M pair with G/W.
        chem_map: One chemical base per alphabet symbol (default ``'ACCGGT'`` for ``'ACMWGT'``).
        max_repair_iters: Substitution attempts per violating probe.
        return_report: Also return the post-repair report dict.
        primer_3p: Optional constant 3' primer appended after ``clamp_3p`` before repair so
            junction runs and stems pairing the variable region with the primer are repaired too.
            Hazards wholly inside fixed flanks/primer cannot be edited away and are reported by
            the post-repair check.
        require_full_cycle: If True, raise ``ValueError`` when ``n_probes`` is smaller than one
            complete Eulerian de Bruijn cycle (``universal_probes_per_cycle``).
    """
    if n_probes <= 0:
        raise ValueError(f"Expected n_probes > 0, got {n_probes}.")
    q = len(alphabet)
    comp_t = tuple(int(c) for c in comp)
    max_hp, st_len, ml = _validate_hazard_thresholds(max_homopolymer, stem_len, min_loop)
    per_cycle = universal_probes_per_cycle(q=q, order=order, var_len=var_len)
    if require_full_cycle and n_probes < per_cycle:
        raise ValueError(
            f"n_probes={n_probes:,} is smaller than one full base-{q} order-{order} cycle "
            f"({per_cycle:,} probes for var_len={var_len}). Increase n_probes or pass require_full_cycle=False."
        )
    _validate_flanks_in_alphabet(alphabet, clamp_5p=clamp_5p, clamp_3p=clamp_3p, primer_3p=primer_3p)
    chem = _resolve_hazard_identity(alphabet, comp_t, hazard_identity, chem_map)
    # Hazards are counted on `haz(arr)`: the symbols themselves, or their chemical bases.
    if chem is None:
        q_h, comp_h = q, comp_t

        def haz(a: np.ndarray) -> np.ndarray:
            return a
    else:
        q_h, comp_h, haz_lut = chem.q, chem.comp, chem.lut.astype(np.uint8)

        def haz(a: np.ndarray) -> np.ndarray:
            return haz_lut[a]
    n_cycles = math.ceil(n_probes / per_cycle)
    flank_3p = f"{clamp_3p}{primer_3p}"

    raw_probes: list[str] = []
    for c_i in range(n_cycles):
        cyc = generate_qary_eulerian_debruijn(q=q, order=order, seed=seed + 1009 * c_i)
        raw_probes.extend(
            slice_debruijn_to_probes(
                cyc, order=order, var_len=var_len, alphabet=alphabet, clamp_5p=clamp_5p, clamp_3p=flank_3p
            )
        )
    raw_probes = raw_probes[:n_probes]
    arr_all = encode_qary_seqs(raw_probes, alphabet=alphabet)  # (N, L_full)
    l_5p = len(clamp_5p)
    l_var_end = l_5p + var_len
    n_full = int(arr_all.shape[1])

    # Track global canonical (order-1)-mer counts across the variable region to guide deficit-aware repairs
    k_cov = order - 1
    rc6 = rc_qary_lmer_table(q, k_cov, comp_t, device="cpu").numpy()
    canon6 = np.minimum(np.arange(q**k_cov, dtype=np.int64), rc6)

    if st_len is not None:
        rc_stem: np.ndarray | None = rc_qary_lmer_table(q_h, st_len, comp_h, device="cpu").numpy()
        pair_a, pair_b = _build_stem_pairs(n_full, st_len, ml)
    else:
        rc_stem = None
        pair_a = np.empty(0, dtype=np.int64)
        pair_b = np.empty(0, dtype=np.int64)

    # Repair targets only hazards that touch the editable variable region; hazards wholly inside
    # fixed clamps/primer cannot be fixed by editing the variable region and are checked afterwards.
    if max_hp is not None:
        homo_lo = max(0, l_5p - max_hp)
        homo_hi = min(max(0, n_full - max_hp), l_var_end)
    else:
        homo_lo, homo_hi = 0, 0
    if st_len is not None and len(pair_a) > 0:
        touch_var = ((pair_a < l_var_end) & (pair_a + st_len > l_5p)) | (
            (pair_b < l_var_end) & (pair_b + st_len > l_5p)
        )
        pair_a_rep, pair_b_rep = pair_a[touch_var], pair_b[touch_var]
    else:
        pair_a_rep, pair_b_rep = pair_a, pair_b

    var_all = arr_all[:, l_5p:l_var_end]
    k6_codes = np.zeros((n_probes, var_len - k_cov + 1), dtype=np.int64)
    for p in range(k_cov):
        k6_codes = k6_codes * q + var_all[:, p : p + var_len - k_cov + 1]
    k6_counts = np.bincount(canon6[k6_codes.reshape(-1)], minlength=q**k_cov).astype(np.int64)

    init_full_h, init_full_s = _batch_violation_counts(
        haz(arr_all), q_h, rc_stem, pair_a, pair_b, max_homopolymer=max_hp, stem_len=st_len
    )
    n_before_full = int(((init_full_h > 0) | (init_full_s > 0)).sum())
    init_h, init_s = _batch_violation_counts(
        haz(arr_all),
        q_h,
        rc_stem,
        pair_a_rep,
        pair_b_rep,
        max_homopolymer=max_hp,
        stem_len=st_len,
        homo_lo=homo_lo,
        homo_hi=homo_hi,
    )
    viol_indices = np.flatnonzero((init_h > 0) | (init_s > 0))
    rng = np.random.default_rng(seed + 777)

    def _window_canon6(row_var: np.ndarray, pos_v: int) -> np.ndarray:
        lo = max(0, pos_v - k_cov + 1)
        hi = min(var_len - k_cov, pos_v)
        n_w = hi - lo + 1
        codes = np.zeros(n_w, dtype=np.int64)
        for p in range(k_cov):
            codes = codes * q + row_var[lo + p : lo + p + n_w]
        return canon6[codes]

    for i in viol_indices:
        row = arr_all[i]
        row_var = row[l_5p:l_var_end]
        cur_tot = int(init_h[i] + init_s[i])

        for _ in range(int(max_repair_iters)):
            viol = _find_first_violation(
                haz(row),
                comp_h,
                max_homopolymer=max_hp,
                stem_len=st_len,
                min_loop=ml,
                q=q_h,
                rc_stem=rc_stem,
                pair_a=pair_a_rep,
                pair_b=pair_b_rep,
                homo_lo=homo_lo,
                homo_hi=homo_hi,
            )
            if viol is None:
                break

            vkind, a, b = viol
            if vkind == "homopolymer":
                cand_pos = [p for p in range(max(a, l_5p), min(b, l_var_end))]
            else:
                assert st_len is not None
                cand_pos = [p for p in range(max(a, l_5p), min(a + st_len, l_var_end))] + [
                    p for p in range(max(b, l_5p), min(b + st_len, l_var_end))
                ]
            if not cand_pos:
                cand_pos = list(range(l_5p, l_var_end))

            # Evaluate all single-base substitutions across cand_pos in ONE vectorized NumPy batch
            edits: list[tuple[int, int]] = []
            for p_full in cand_pos:
                orig_b = int(row[p_full])
                for nb in range(q):
                    if nb != orig_b:
                        edits.append((p_full, nb))
            n_cands = len(edits)
            cands = np.repeat(row[None, :], n_cands, axis=0)
            for idx_e, (p_full, nb) in enumerate(edits):
                cands[idx_e, p_full] = nb

            c_h, c_s = _batch_violation_counts(
                haz(cands),
                q_h,
                rc_stem,
                pair_a_rep,
                pair_b_rep,
                max_homopolymer=max_hp,
                stem_len=st_len,
                homo_lo=homo_lo,
                homo_hi=homo_hi,
            )
            c_tot = c_h + c_s
            min_tot = int(c_tot.min())
            if min_tot == 0:
                best_idxs = np.flatnonzero(c_tot == 0)
            elif min_tot < cur_tot:
                best_idxs = np.flatnonzero(c_tot == min_tot)
            else:
                # Fallback: pick any random base change inside variable region
                p_r = int(cand_pos[int(rng.integers(0, len(cand_pos)))])
                orig_b = int(row[p_r])
                nb = (orig_b + int(rng.integers(1, q))) % q
                old_c6 = _window_canon6(row_var, p_r - l_5p)
                row[p_r] = nb
                new_c6 = _window_canon6(row_var, p_r - l_5p)
                np.add.at(k6_counts, old_c6, -1)
                np.add.at(k6_counts, new_c6, 1)
                cur_h, cur_s = _batch_violation_counts(
                    haz(row[None, :]),
                    q_h,
                    rc_stem,
                    pair_a_rep,
                    pair_b_rep,
                    max_homopolymer=max_hp,
                    stem_len=st_len,
                    homo_lo=homo_lo,
                    homo_hi=homo_hi,
                )
                cur_tot = int(cur_h[0] + cur_s[0])
                continue

            # Among minimal-violation candidates, choose the edit maximizing (order-1)-mer coverage balance
            best_score = -1e18
            chosen = None
            old_cache: dict[int, np.ndarray] = {}
            for idx_e in best_idxs:
                p_full, nb = edits[int(idx_e)]
                pos_v = p_full - l_5p
                if pos_v not in old_cache:
                    old_cache[pos_v] = _window_canon6(row_var, pos_v)
                old_c6 = old_cache[pos_v]
                new_c6 = _window_canon6(cands[int(idx_e), l_5p:l_var_end], pos_v)
                score = float(k6_counts[old_c6].min()) - float(k6_counts[new_c6].min())
                if score > best_score:
                    best_score = score
                    chosen = (p_full, nb, old_c6, new_c6)

            assert chosen is not None
            p_full, nb, old_c6, new_c6 = chosen
            row[p_full] = nb
            np.add.at(k6_counts, old_c6, -1)
            np.add.at(k6_counts, new_c6, 1)
            cur_tot = min_tot
            if cur_tot == 0:
                break

    alpha_arr = np.frombuffer(alphabet.upper().encode("ascii"), dtype=np.uint8)
    probes = [alpha_arr[arr_all[i]].tobytes().decode("ascii") for i in range(n_probes)]

    # Post-condition: re-count hazards on the finished array instead of trusting the repair loop
    fin_h, fin_s = _batch_violation_counts(
        haz(arr_all), q_h, rc_stem, pair_a, pair_b, max_homopolymer=max_hp, stem_len=st_len
    )
    n_left = int(((fin_h > 0) | (fin_s > 0)).sum())
    if n_left > 0:
        parts = []
        if max_hp is not None:
            parts.append(f"{int((fin_h > 0).sum())} with a run > {max_hp}")
        if st_len is not None:
            parts.append(f"{int((fin_s > 0).sum())} with a stem >= {st_len} bp")
        warnings.warn(
            f"{n_left} of {n_probes} probes still violate the {hazard_identity}-level hazard rules after "
            f"{int(max_repair_iters)} repair attempts each ({', '.join(parts)}). Raise "
            "max_repair_iters, relax the rules, or drop those probes.",
            RuntimeWarning,
            stacklevel=2,
        )
    if not return_report:
        return probes
    report: dict[str, float | int | bool | str | None] = {
        "hazard_identity": hazard_identity,
        "cycle_probes_1x": per_cycle,
        "truncated_below_1x_cycle": bool(n_probes < per_cycle),
        "n_probes_violating_before_repair": n_before_full,
        "n_probes_violating_after_repair": n_left,
    }
    report.update(
        audit_pbm_probes(
            probes,
            alphabet=alphabet,
            comp=comp_t,
            var_start=l_5p,
            var_end=l_var_end,
            max_homopolymer=max_hp,
            stem_len=st_len,
            min_loop=ml,
            kmer_sizes=(order - 1, order),
            chem_map=chem_map,
        )
    )
    return probes, report


def _max_run_per_row(arr: np.ndarray) -> np.ndarray:
    """Length of the longest run of identical codes in every row."""
    n_seq, n_full = arr.shape
    best = np.full(n_seq, 1 if n_full > 0 else 0, dtype=np.int32)
    run = np.ones(n_seq, dtype=np.int32)
    for j in range(1, n_full):
        run = np.where(arr[:, j] == arr[:, j - 1], run + 1, 1).astype(np.int32)
        np.maximum(best, run, out=best)
    return best


def _rows_with_run_of(arr: np.ndarray, value: int, run_len: int) -> np.ndarray:
    """Boolean per row: does it contain `run_len` or more consecutive copies of `value`?"""
    n_seq, n_full = arr.shape
    if n_full < run_len:
        return np.zeros(n_seq, dtype=bool)
    is_v = arr == value
    n_win = n_full - run_len + 1
    win = np.ones((n_seq, n_win), dtype=bool)
    for off in range(run_len):
        win &= is_v[:, off : off + n_win]
    return win.any(axis=1)


def _kmers_without_runs(digits: np.ndarray, max_homopolymer: int) -> np.ndarray:
    """Boolean per k-mer (rows of digits): no run longer than `max_homopolymer`."""
    n, k_sz = digits.shape
    if k_sz <= max_homopolymer:
        return np.ones(n, dtype=bool)
    eq_d = digits[:, 1:] == digits[:, :-1]
    h_win = np.ones((n, k_sz - max_homopolymer), dtype=bool)
    for off in range(max_homopolymer):
        h_win &= eq_d[:, off : k_sz - max_homopolymer + off]
    return ~h_win.any(axis=1)


def audit_pbm_probes(
    probes: Sequence[str],
    alphabet: str = MOD_5MC_ALPHABET,
    comp: Sequence[int] = MOD_5MC_COMP,
    var_start: int = 3,
    var_end: int = 28,
    max_homopolymer: int | None = 3,
    stem_len: int | None = 6,
    min_loop: int = 3,
    kmer_sizes: Sequence[int] = (6, 7),
    chem_map: str | dict[str, str] | None = None,
    forbidden_patterns: Sequence[str] = (),
    mod_symbols: str | Sequence[str] | None = None,
) -> dict[str, float | int | str | None]:
    """Audit double-stranded k-mer coverage, uniqueness, and synthesis/hairpin hazards of a probe set.

    Coverage is computed on the variable region ``[var_start, var_end)`` for every k in
    ``kmer_sizes``; hazards are computed on the full probe (clamps and primer included).
    Pass ``max_homopolymer=None`` or ``stem_len=None`` to skip either check.

    Always reports ``n_unique_probes``, ``unique_probe_frac``, ``duplicate_probe_rate``, and
    ``n_unique_var_ds`` (canonical double-stranded variable-region uniqueness). When
    ``forbidden_patterns`` is non-empty, expands literal motifs plus reverse complements and
    reports ``forbidden_pattern_violation_rate``.

    Hazards are reported twice, so the two readings can be compared and judged:

    * ``symbol_*`` (and the unprefixed legacy keys): runs and stems of the alphabet symbols
      themselves. In ``ACMWGT`` this treats ``GWGW`` as no run and pairs ``C`` only with ``G``.
    * ``chem_*``: the same rules after mapping every symbol to its chemical base on the
      synthesised strand (``chem_map``; default ``ACCGGT`` for ``ACMWGT``: M is a cytosine, W is
      a guanine). ``GWGW`` is then a G-run of four, and C/M pair with G/W. Per-base run rates
      (``chem_G_run_ge4_rate`` ...), ``chem_gc_frac`` (full probe) and ``chem_gc_frac_var``
      (variable region only) are included.

    On a modified-base alphabet ``mod_frac`` (full probe) and ``mod_frac_var`` (variable region)
    give the share of positions holding a modified symbol, as listed in ``mod_symbols`` (default:
    every symbol whose letter differs from its chemical base, e.g. ``"MW"`` for ``ACMWGT``).

    ``k{K}_valid_*`` counts the non-palindromic k-mers that contain no symbol-level run longer
    than ``max_homopolymer``; ``k{K}_chem_valid_*`` does the same at the chemical level, i.e. the
    k-mers that remain designable if the chemical rule is enforced.
    """
    alpha_u = alphabet.upper()
    q = len(alpha_u)
    comp_t = tuple(int(c) for c in comp)
    max_hp, st_len, ml = _validate_hazard_thresholds(max_homopolymer, stem_len, min_loop)
    arr_full = encode_qary_seqs(probes, alphabet=alpha_u)
    n_probes = int(arr_full.shape[0])
    n_full = int(arr_full.shape[1])
    arr_var = arr_full[:, var_start:var_end]
    v_len = int(arr_var.shape[1])
    chem = resolve_chem_identity(alpha_u, comp_t, chem_map)

    n_uniq = len({s.upper() for s in probes})
    if n_probes == 0:
        n_uniq_var_ds = 0
    elif v_len == 0:
        n_uniq_var_ds = 1
    else:
        alpha_bytes = np.frombuffer(alpha_u.encode("ascii"), dtype=np.uint8)
        comp_u8 = np.asarray(comp_t, dtype=np.uint8)
        var_asc = np.ascontiguousarray(alpha_bytes[arr_var])
        rc_asc = np.ascontiguousarray(alpha_bytes[comp_u8[arr_var[:, ::-1]]])
        s_dt = f"|S{v_len}"
        v_str = var_asc.view(s_dt).ravel()
        r_str = rc_asc.view(s_dt).ravel()
        n_uniq_var_ds = int(np.unique(np.where(v_str <= r_str, v_str, r_str)).size)

    out: dict[str, float | int | str | None] = {
        "n_probes": n_probes,
        "n_unique_probes": n_uniq,
        "unique_probe_frac": float(n_uniq / n_probes) if n_probes > 0 else 1.0,
        "duplicate_probe_rate": float(1.0 - n_uniq / n_probes) if n_probes > 0 else 0.0,
        "n_unique_var_ds": n_uniq_var_ds,
    }

    if forbidden_patterns:
        expanded_fp: set[str] = set()
        alpha_set = set(alpha_u)
        for pat in forbidden_patterns:
            pu = pat.upper()
            if not pu:
                raise ValueError("forbidden_patterns entries must be non-empty strings.")
            bad = sorted({ch for ch in pu if ch not in alpha_set})
            if bad:
                raise ValueError(
                    f"forbidden_patterns entry {pat!r} contains symbol(s) {bad} outside alphabet {alpha_u!r}."
                )
            expanded_fp.add(pu)
            expanded_fp.add(reverse_complement_qary_str(pu, alphabet=alpha_u, comp=comp_t))
        fp_sorted = sorted(expanded_fp)
        hits_fp = sum(1 for s in probes if any(p in s.upper() for p in fp_sorted))
        out["forbidden_pattern_violation_rate"] = float(hits_fp / n_probes) if n_probes > 0 else 0.0

    # Exact double-stranded probe counts (number of unique probes containing k-mer OR RC(k-mer))
    for k_sz in tuple(int(k) for k in kmer_sizes):
        if k_sz < 1 or k_sz > v_len:
            raise ValueError(f"kmer_sizes entry {k_sz} must be in [1, {v_len}] (variable-region length).")
        n_all = q**k_sz
        if n_all > (1 << 28):
            raise ValueError(f"{q}^{k_sz} k-mers is too many to tabulate; use a smaller k in kmer_sizes.")
        rc_tbl = rc_qary_lmer_table(q, k_sz, comp_t, device="cpu").numpy()
        u_idx = np.arange(n_all, dtype=np.int64)
        canon = np.minimum(u_idx, rc_tbl)
        nonpal_canon = u_idx[u_idx < rc_tbl]  # canonical representatives of non-palindromic pairs

        n_win = v_len - k_sz + 1
        codes = np.zeros((n_probes, n_win), dtype=np.int64)
        for p in range(k_sz):
            codes = codes * q + arr_var[:, p : p + n_win]
        c_codes = canon[codes]
        # Deduplicate canonical k-mers within each probe (exact match to Afek Table 1!)
        c_sorted = np.sort(c_codes, axis=1)
        keep = np.ones_like(c_sorted, dtype=bool)
        if n_win > 1:
            keep[:, 1:] = c_sorted[:, 1:] != c_sorted[:, :-1]
        probe_counts = np.bincount(c_sorted[keep], minlength=n_all)
        np_counts = probe_counts[nonpal_canon]

        has_np = len(np_counts) > 0
        mean_c = float(np_counts.mean()) if has_np else 0.0
        std_c = float(np_counts.std()) if has_np else 0.0
        out[f"k{k_sz}_total_nonpal"] = int(len(nonpal_canon))
        out[f"k{k_sz}_covered_nonpal"] = int((np_counts > 0).sum())
        out[f"k{k_sz}_coverage_frac"] = float((np_counts > 0).mean()) if has_np else 1.0
        out[f"k{k_sz}_nonpal_min"] = int(np_counts.min()) if has_np else 0
        out[f"k{k_sz}_nonpal_q05"] = float(np.percentile(np_counts, 5)) if has_np else 0.0
        out[f"k{k_sz}_nonpal_median"] = float(np.median(np_counts)) if has_np else 0.0
        out[f"k{k_sz}_nonpal_mean"] = mean_c
        out[f"k{k_sz}_nonpal_max"] = int(np_counts.max()) if has_np else 0
        out[f"k{k_sz}_nonpal_cv"] = float(std_c / max(mean_c, 1e-12))

        if max_hp is not None:
            # k-mers that survive the homopolymer rule, judged on symbols and on chemical bases
            digs = np.empty((len(nonpal_canon), k_sz), dtype=np.int64)
            tmp_u = nonpal_canon.copy()
            for p in range(k_sz - 1, -1, -1):
                digs[:, p] = tmp_u % q
                tmp_u //= q
            levels = [("valid", digs)]
            if chem is not None:
                levels.append(("chem_valid", digs if chem.is_identity else chem.lut[digs]))
            for tag, d_lvl in levels:
                valid_counts = np_counts[_kmers_without_runs(d_lvl, max_hp)]
                n_valid = int(len(valid_counts))
                n_cov = int((valid_counts > 0).sum())
                out[f"k{k_sz}_{tag}_total_nonpal"] = n_valid
                out[f"k{k_sz}_{tag}_covered_nonpal"] = n_cov
                out[f"k{k_sz}_{tag}_uncovered_nonpal"] = n_valid - n_cov
                out[f"k{k_sz}_{tag}_coverage_frac"] = float(n_cov / n_valid) if n_valid > 0 else 1.0
                out[f"k{k_sz}_{tag}_nonpal_min"] = int(valid_counts.min()) if n_valid > 0 else 0

    # Hazards on the full probe: homopolymer runs (> max_hp) and internal stems (>= st_len)
    pair_a, pair_b = (
        _build_stem_pairs(n_full, st_len, ml)
        if st_len is not None
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    )

    def _hazards(arr_lvl: np.ndarray, q_lvl: int, comp_lvl: Sequence[int]) -> tuple[np.ndarray, np.ndarray, int]:
        rc_stem = (
            rc_qary_lmer_table(q_lvl, st_len, tuple(comp_lvl), device="cpu").numpy()
            if st_len is not None
            else None
        )
        n_h, n_s = _batch_violation_counts(
            arr_lvl, q_lvl, rc_stem, pair_a, pair_b, max_homopolymer=max_hp, stem_len=st_len
        )
        longest = int(_max_run_per_row(arr_lvl).max()) if n_probes > 0 and n_full > 0 else 0
        return n_h > 0, n_s > 0, longest

    def _rate(mask: np.ndarray) -> float:
        return float(mask.mean()) if n_probes > 0 else 0.0

    sym_h, sym_s, sym_run = _hazards(arr_full, q, comp_t)
    out["max_homopolymer_allowed"] = max_hp
    out["stem_len_checked"] = st_len
    out["min_loop_checked"] = ml
    out["homopolymer_violation_rate"] = _rate(sym_h)
    out["internal_stem_violation_rate"] = _rate(sym_s)
    out["any_violation_rate"] = _rate(sym_h | sym_s)
    if max_hp is not None:
        out[f"homopolymer_ge{max_hp + 1}_rate"] = _rate(sym_h)
    if st_len is not None:
        out[f"internal_stem_ge{st_len}bp_rate"] = _rate(sym_s)
    out["symbol_homopolymer_violation_rate"] = _rate(sym_h)
    out["symbol_internal_stem_violation_rate"] = _rate(sym_s)
    out["symbol_any_violation_rate"] = _rate(sym_h | sym_s)
    out["symbol_max_run"] = sym_run

    if chem is not None:
        arr_chem = arr_full if chem.is_identity else chem.lut[arr_full]
        if chem.is_identity:
            ch_h, ch_s, ch_run = sym_h, sym_s, sym_run
        else:
            ch_h, ch_s, ch_run = _hazards(arr_chem, chem.q, chem.comp)
        out["chem_map"] = chem.chem_map
        out["chem_homopolymer_violation_rate"] = _rate(ch_h)
        out["chem_internal_stem_violation_rate"] = _rate(ch_s)
        out["chem_any_violation_rate"] = _rate(ch_h | ch_s)
        out["chem_max_run"] = ch_run
        if max_hp is not None:
            for c_idx, base in enumerate(chem.symbols):
                out[f"chem_{base}_run_ge{max_hp + 1}_rate"] = _rate(
                    _rows_with_run_of(arr_chem, c_idx, max_hp + 1)
                )
        if "G" in chem.symbols and "C" in chem.symbols and arr_chem.size > 0:
            is_gc = (arr_chem == chem.symbols.index("G")) | (arr_chem == chem.symbols.index("C"))
            out["chem_gc_frac"] = float(is_gc.mean())  # full probe, clamps and primer included
            if v_len > 0:
                out["chem_gc_frac_var"] = float(is_gc[:, var_start:var_end].mean())  # variable region only

    # Share of positions holding a modified symbol (a modification on either strand of the duplex)
    if mod_symbols is not None or chem is not None:
        mods = resolve_mod_symbols(alpha_u, comp_t, chem_map, mod_symbols)
        if mods and arr_full.size > 0:
            is_mod = np.isin(arr_full, [alpha_u.index(c) for c in mods])
            out["mod_symbols"] = mods
            out["mod_frac"] = float(is_mod.mean())  # full probe
            if v_len > 0:
                out["mod_frac_var"] = float(is_mod[:, var_start:var_end].mean())  # variable region only
    return out


# ---------------------------------------------------------------------------
# 6. Double-Stranded Empirical k-mer Medians & Pilot-to-Focused Array Design
# ---------------------------------------------------------------------------


def compute_ds_kmer_medians(
    seqs: Sequence[str],
    y: np.ndarray | Sequence[float],
    k: int,
    alphabet: str = DNA4_ALPHABET,
    comp: Sequence[int] = DNA4_COMP,
    target_kmers: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact double-stranded probe-deduplicated median intensity per canonical k-mer.

    Returns (canon_codes, medians, counts) for either all non-palindromic canonical k-mers
    (when target_kmers is None) or aligned 1-to-1 with `target_kmers`.
    """
    q = len(alphabet)
    arr = encode_qary_seqs(seqs, alphabet=alphabet)
    n_seq, seq_len = arr.shape
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.shape[0] != n_seq:
        raise ValueError(f"y length {y_arr.shape[0]} != n_seq {n_seq}.")
    if k < 1 or seq_len < k:
        raise ValueError(f"Expected 1 <= k <= seq_len={seq_len}, got k={k}.")
    n_win = seq_len - k + 1
    rc_tbl = rc_qary_lmer_table(q, k, comp, device="cpu").numpy()
    u_all = np.arange(q**k, dtype=np.int64)
    canon_tbl = np.minimum(u_all, rc_tbl)

    codes = np.zeros((n_seq, n_win), dtype=np.int64)
    for p in range(k):
        codes = codes * q + arr[:, p : p + n_win]
    c_codes = canon_tbl[codes]

    c_sorted = np.sort(c_codes, axis=1)
    keep = np.ones_like(c_sorted, dtype=bool)
    if n_win > 1:
        keep[:, 1:] = c_sorted[:, 1:] != c_sorted[:, :-1]
    row_idx = np.broadcast_to(np.arange(n_seq, dtype=np.int32)[:, None], c_sorted.shape)[keep]
    flat_c = c_sorted[keep]
    flat_y = y_arr[row_idx]

    if target_kmers is not None:
        if len(target_kmers) == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int64),
            )
        t_arr = encode_qary_seqs(target_kmers, alphabet=alphabet)
        t_codes = np.zeros(len(target_kmers), dtype=np.int64)
        for p in range(k):
            t_codes = t_codes * q + t_arr[:, p]
        t_canon = canon_tbl[t_codes]
        wanted_set = np.unique(t_canon)
        mask = np.isin(flat_c, wanted_set)
        fc_sub = flat_c[mask]
        fy_sub = flat_y[mask]
        order = np.argsort(fc_sub, kind="mergesort")
        fc_s = fc_sub[order]
        fy_s = fy_sub[order]
        uniq_c, starts, counts = np.unique(fc_s, return_index=True, return_counts=True)
        med_map: dict[int, tuple[float, int]] = {}
        for uc, st, cnt in zip(uniq_c, starts, counts):
            med_map[int(uc)] = (float(np.median(fy_s[st : st + cnt])), int(cnt))
        meds = np.array([med_map.get(int(tc), (np.nan, 0))[0] for tc in t_canon], dtype=np.float64)
        cnts = np.array([med_map.get(int(tc), (np.nan, 0))[1] for tc in t_canon], dtype=np.int64)
        return t_canon, meds, cnts

    order = np.argsort(flat_c, kind="mergesort")
    fc_s = flat_c[order]
    fy_s = flat_y[order]
    uniq_c, starts, counts = np.unique(fc_s, return_index=True, return_counts=True)
    meds_all = np.full(q**k, np.nan, dtype=np.float64)
    cnts_all = np.zeros(q**k, dtype=np.int64)
    for uc, st, cnt in zip(uniq_c, starts, counts):
        meds_all[int(uc)] = float(np.median(fy_s[st : st + cnt]))
        cnts_all[int(uc)] = int(cnt)
    nonpal = u_all[u_all < rc_tbl]
    return nonpal, meds_all[nonpal], cnts_all[nonpal]


def _permute_acgt_table_to_agct(v_acgt: torch.Tensor, l: int) -> torch.Tensor:
    """Reorder a 4^l lookup table indexed in ACGT order to internal AGCT order."""
    n_lmers = 1 << (2 * l)
    u_agct = torch.arange(n_lmers, dtype=torch.int64, device=v_acgt.device)
    u_acgt = torch.zeros_like(u_agct)
    perm = torch.tensor(ACGT_TO_AGCT, dtype=torch.int64, device=v_acgt.device)
    for pos in range(l):
        shift = 2 * (l - 1 - pos)
        b_agct = (u_agct >> shift) & 3
        u_acgt = (u_acgt << 2) | perm[b_agct]
    return v_acgt[u_acgt].contiguous()


def build_qary_forbidden_mask(
    q: int,
    l: int,
    alphabet: str,
    comp: Sequence[int],
    max_homopolymer: int | None = 3,
    patterns: Sequence[str] = (),
    include_rc: bool = True,
    left_flank: str = "",
    right_flank: str = "",
    hazard_identity: str = "symbol",
    chem_map: str | dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (forb_lmer, forb_init, forb_term) boolean masks, including optional flank junctions.

    ``forb_lmer`` marks l-mers containing a forbidden pattern; ``forb_init`` / ``forb_term`` mark the
    first / last (l-1)-mers of the variable region that would complete a forbidden pattern across the
    junction with ``left_flank`` / ``right_flank``.

    With ``hazard_identity='chemical'`` the homopolymer rule is applied to chemical bases
    (``chem_map``; ``ACCGGT`` for ``ACMWGT``), so every mix of G and W (or of C and M) longer than
    ``max_homopolymer`` is forbidden, not just ``GGGG`` and ``WWWW``. Explicit ``patterns`` are
    always matched literally. A run longer than l cannot be expressed on l-mers and is not enforced.
    """
    alpha_u = alphabet.upper()
    comp_t = tuple(int(c) for c in comp)
    chem = _resolve_hazard_identity(alpha_u, comp_t, hazard_identity, chem_map)
    all_pats: list[str] = [p.upper() for p in patterns]
    if max_homopolymer is not None:
        run_len = int(max_homopolymer) + 1
        if run_len <= l:
            if chem is None:
                all_pats.extend(ch * run_len for ch in alpha_u)
            else:
                classes = chem.classes()
                n_words = sum(len(c) ** run_len for c in classes)
                if n_words > 200_000:
                    raise ValueError(
                        f"The chemical homopolymer rule expands to {n_words} forbidden words; "
                        "lower max_homopolymer or use hazard_identity='symbol'."
                    )
                for members in classes:
                    for word in itertools.product(members, repeat=run_len):
                        all_pats.append("".join(alpha_u[i] for i in word))

    expanded: set[str] = set()
    for pat in all_pats:
        if len(pat) == 0 or len(pat) > l:
            raise ValueError(f"Forbidden pattern {pat!r} must have 1 <= len <= l={l}.")
        expanded.add(pat)
        if include_rc:
            expanded.add(reverse_complement_qary_str(pat, alphabet=alpha_u, comp=comp_t))

    forb_nd = np.zeros((q,) * l, dtype=bool)
    init_nd = np.zeros((q,) * (l - 1), dtype=bool)
    term_nd = np.zeros((q,) * (l - 1), dtype=bool)
    lf_u = left_flank.upper()
    rf_u = right_flank.upper()
    alpha_set = set(alpha_u)
    lf_cand = lf_u[-(l - 1) :] if l > 1 else ""
    i_lf = len(lf_cand)
    while i_lf > 0 and lf_cand[i_lf - 1] in alpha_set:
        i_lf -= 1
    lf_tail = lf_cand[i_lf:]

    rf_cand = rf_u[: (l - 1)] if l > 1 else ""
    i_rf = 0
    while i_rf < len(rf_cand) and rf_cand[i_rf] in alpha_set:
        i_rf += 1
    rf_head = rf_cand[:i_rf]
    lf_arr = encode_qary_seqs([lf_tail], alphabet=alpha_u)[0] if lf_tail else None
    rf_arr = encode_qary_seqs([rf_head], alphabet=alpha_u)[0] if rf_head else None
    m_lf = len(lf_tail)
    m_rf = len(rf_head)

    for pat in sorted(expanded):
        p_arr = encode_qary_seqs([pat], alphabet=alpha_u)[0]
        plen = len(pat)
        for off in range(l - plen + 1):
            sl = [slice(None)] * l
            for j in range(plen):
                sl[off + j] = int(p_arr[j])
            forb_nd[tuple(sl)] = True
        if plen <= l - 1:
            for off in range((l - 1) - plen + 1):
                sl_i = [slice(None)] * (l - 1)
                for j in range(plen):
                    sl_i[off + j] = int(p_arr[j])
                init_nd[tuple(sl_i)] = True

        # Ban initial (l-1)-mers creating a forbidden pattern across left_flank + var junction
        if lf_arr is not None:
            for off in range(m_lf):
                if off + plen > m_lf and off + plen <= m_lf + (l - 1):
                    n_lf = m_lf - off
                    if np.array_equal(lf_arr[off:m_lf], p_arr[:n_lf]):
                        sl_l = [slice(None)] * (l - 1)
                        for j in range(plen - n_lf):
                            sl_l[j] = int(p_arr[n_lf + j])
                        init_nd[tuple(sl_l)] = True

        # Ban terminal (l-1)-mers creating a forbidden pattern across var + right_flank junction
        if rf_arr is not None:
            for off in range(l - 1):
                if off + plen > (l - 1) and off + plen <= (l - 1) + m_rf:
                    n_var = (l - 1) - off
                    n_rf = plen - n_var
                    if np.array_equal(rf_arr[:n_rf], p_arr[n_var:]):
                        sl_r = [slice(None)] * (l - 1)
                        for j in range(n_var):
                            sl_r[off + j] = int(p_arr[j])
                        term_nd[tuple(sl_r)] = True

    return forb_nd.reshape(-1), init_nd.reshape(-1), term_nd.reshape(-1)


@torch.no_grad()
def qary_debruijn_moments(
    v: torch.Tensor | np.ndarray,
    var_len: int,
    q: int,
    l: int,
    forb_lmer: np.ndarray | torch.Tensor | None = None,
    forb_init: np.ndarray | torch.Tensor | None = None,
    forb_term: np.ndarray | torch.Tensor | None = None,
    beta: float = 0.0,
    device: torch.device | str | None = None,
    sym_bias: torch.Tensor | np.ndarray | Sequence[float] | None = None,
) -> dict[str, float | torch.Tensor]:
    """Exact flat q^(l-1) de Bruijn forward-backward log Z, E[S], and backward table in float64.

    ``sym_bias`` is an optional ``(q,)`` log-weight added once for every symbol of the variable
    region (a composition tilt: ``exp(sum_pos sym_bias[s_pos])``). The result always includes
    ``sym_counts``, the expected number of occurrences of every symbol in the variable region
    (a ``(q,)`` float64 tensor summing to ``var_len``).
    """
    if l < 2 or var_len < l:
        raise ValueError(f"Require l >= 2 and var_len >= l, got l={l}, var_len={var_len}.")
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    n_states = q ** (l - 1)
    s_suf = q ** (l - 2)
    n_steps = int(var_len) - (l - 1)

    v_t = torch.as_tensor(v, dtype=torch.float64, device=dev).reshape(n_states, q)
    log_q = math.log(float(q))
    edge_w = float(beta) * v_t - log_q
    h_t: torch.Tensor | None = None
    if sym_bias is not None:
        h_t = torch.as_tensor(sym_bias, dtype=torch.float64, device=dev).reshape(-1)
        if int(h_t.numel()) != q:
            raise ValueError(f"sym_bias must have q={q} entries, got {int(h_t.numel())}.")
        edge_w = edge_w + h_t.unsqueeze(0)
    if forb_lmer is not None:
        fl_t = torch.as_tensor(forb_lmer, dtype=torch.bool, device=dev).reshape(n_states, q)
        edge_w = torch.where(fl_t, torch.full_like(edge_w, float("-inf")), edge_w)

    if forb_init is not None:
        fi_t = torch.as_tensor(forb_init, dtype=torch.bool, device=dev).reshape(n_states)
        n_ok = int((~fi_t).sum().item())
        if n_ok == 0:
            raise ValueError("All initial (l-1)-mers are forbidden; relax max_homopolymer or patterns.")
        log_p0_init = torch.where(
            fi_t,
            torch.full((n_states,), float("-inf"), dtype=torch.float64, device=dev),
            torch.full((n_states,), -math.log(float(n_ok)), dtype=torch.float64, device=dev),
        )
    else:
        log_p0_init = torch.full((n_states,), -(l - 1) * log_q, dtype=torch.float64, device=dev)
    if h_t is not None:
        # the first l-1 symbols are emitted by the initial state: add their bias there
        init_bias = torch.zeros(1, dtype=torch.float64, device=dev)
        for _ in range(l - 1):
            init_bias = (init_bias.unsqueeze(1) + h_t.unsqueeze(0)).reshape(-1)
        log_p0_init = log_p0_init + init_bias

    if forb_term is not None:
        ft_t = torch.as_tensor(forb_term, dtype=torch.bool, device=dev).reshape(n_states)
        term_pot = torch.where(
            ft_t,
            torch.full((n_states,), float("-inf"), dtype=torch.float64, device=dev),
            torch.zeros((n_states,), dtype=torch.float64, device=dev),
        )
    else:
        term_pot = torch.zeros((n_states,), dtype=torch.float64, device=dev)

    edge_3d = edge_w.view(q, s_suf, q)
    alpha = log_p0_init
    alpha_hist = [alpha]
    for _ in range(n_steps):
        alpha = _safe_logsumexp(alpha.view(q, s_suf, 1) + edge_3d, dim=0).reshape(n_states)
        alpha_hist.append(alpha)

    log_z_t = _safe_logsumexp(alpha + term_pot, dim=0)
    log_z = float(log_z_t.item())
    if not math.isfinite(log_z):
        raise ValueError("No valid sequences exist under the requested forbidden constraints.")

    bwd_hist: list[torch.Tensor] = [term_pot] * (n_steps + 1)
    v_3d = v_t.view(q, s_suf, q)
    mean_score = 0.0
    sym_counts = torch.zeros((q,), dtype=torch.float64, device=dev)
    for t in range(n_steps - 1, -1, -1):
        bwd_nxt = bwd_hist[t + 1]
        log_marg = alpha_hist[t].view(q, s_suf, 1) + edge_3d + bwd_nxt.view(1, s_suf, q) - log_z_t
        prob = torch.where(torch.isfinite(log_marg), torch.exp(log_marg), torch.zeros_like(log_marg))
        mean_score += float((prob * v_3d).sum().item())
        sym_counts += prob.sum(dim=(0, 1))
        bwd_cur = _safe_logsumexp(edge_3d + bwd_nxt.view(1, s_suf, q), dim=2).reshape(n_states)
        bwd_hist[t] = bwd_cur

    # Symbols emitted by the initial (l-1)-mer state
    log_init_post = log_p0_init + bwd_hist[0] - log_z_t
    p_init = torch.where(
        torch.isfinite(log_init_post), torch.exp(log_init_post), torch.zeros_like(log_init_post)
    ).reshape((q,) * (l - 1))
    for ax in range(l - 1):
        other = tuple(a for a in range(l - 1) if a != ax)
        sym_counts += p_init.sum(dim=other) if other else p_init

    return {
        "log_z": log_z,
        "mean_score": mean_score,
        "bwd": bwd_hist,
        "edge_w": edge_w,
        "log_p0_init": log_p0_init,
        "sym_counts": sym_counts,
    }


@torch.no_grad()
def calibrate_qary_boltzmann_tilt(
    v: torch.Tensor | np.ndarray,
    var_len: int,
    q: int,
    l: int,
    target_excess_kl_nats: float = 4.0,
    forb_lmer: np.ndarray | torch.Tensor | None = None,
    forb_init: np.ndarray | torch.Tensor | None = None,
    forb_term: np.ndarray | torch.Tensor | None = None,
    tol: float = 3e-3,
    max_iter: int = 30,
    device: torch.device | str | None = None,
    *,
    sym_features: np.ndarray | torch.Tensor | Sequence[Sequence[float]] | None = None,
    sym_targets: Sequence[float] | np.ndarray | None = None,
    sym_names: Sequence[str] | None = None,
    sym_tol: float = 1e-3,
) -> dict[str, float | bool | list[float]]:
    """Solve for inverse temperature beta achieving exact excess KL (nats) on flat q^(l-1) graph.

    Composition control (optional). ``sym_features`` is a ``(J, q)`` array of per-symbol feature
    values (e.g. one 0/1 row marking chemical G/C symbols and one marking modified symbols) and
    ``sym_targets`` the ``J`` wanted mean feature values per variable-region position (e.g. 0.50
    and 0.15). One Lagrange multiplier per feature is then solved together with ``beta``:

        P(s)  propto  I_safe(s) * exp(beta * S(s) + sum_j mu_j * N_j(s)),   N_j(s) = sum_pos F[j, s_pos]

    so that ``E[N_j] / var_len`` equals its target to within ``sym_tol`` at every ``beta``. The
    excess KL is then measured from the composition-matched background (``beta = 0`` with its own
    multipliers), so ``target_excess_kl_nats`` keeps its meaning: nats spent on the score alone.
    The result gains ``sym_mu`` (the multipliers), ``sym_bias`` (the ``(q,)`` per-symbol log-weight
    ``mu @ F`` to pass to :func:`qary_debruijn_boltzmann_sample`), ``sym_expected`` (achieved mean
    feature values), ``reached_sym_targets`` and ``composition_kl_nats`` (what the composition
    constraint alone costs relative to the uniform background over allowed sequences).
    """
    target_kl = float(target_excess_kl_nats)
    if not math.isfinite(target_kl) or target_kl < 0.0:
        raise ValueError(f"Expected finite target_excess_kl_nats >= 0, got {target_excess_kl_nats}.")
    if not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"Expected finite tol > 0, got {tol}.")
    if not math.isfinite(float(sym_tol)) or float(sym_tol) <= 0.0:
        raise ValueError(f"Expected finite sym_tol > 0, got {sym_tol}.")
    if sym_features is not None or sym_targets is not None:
        if sym_features is None or sym_targets is None:
            raise ValueError("Pass sym_features and sym_targets together.")
        return _calibrate_qary_tilt_with_composition(
            v,
            var_len,
            q,
            l,
            target_excess_kl_nats=target_kl,
            forb_lmer=forb_lmer,
            forb_init=forb_init,
            forb_term=forb_term,
            tol=tol,
            max_iter=max_iter,
            device=device,
            sym_features=sym_features,
            sym_targets=sym_targets,
            sym_names=sym_names,
            sym_tol=sym_tol,
        )
    m0 = qary_debruijn_moments(
        v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term, beta=0.0, device=device
    )
    log_z0 = float(m0["log_z"])
    if target_kl <= 1e-12:
        return {
            "beta": 0.0,
            "excess_kl_nats": 0.0,
            "mean_score": float(m0["mean_score"]),
            "log_z": log_z0,
            "log_z0": log_z0,
            "reached_target": True,
        }

    def _eval(b: float) -> tuple[float, float, float]:
        mm = qary_debruijn_moments(
            v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term, beta=b, device=device
        )
        ms = float(mm["mean_score"])
        lz = float(mm["log_z"])
        kl = max(0.0, b * ms - (lz - log_z0))
        return kl, ms, lz

    v_sd = float(torch.as_tensor(v, dtype=torch.float64).std().item())
    scale = 1.0 / max(v_sd, 1e-12)
    b_max = 1e5 * scale
    kl_tol = float(tol) * max(1.0, target_kl)

    lo, kl_lo, ms_lo, lz_lo = 0.0, 0.0, float(m0["mean_score"]), log_z0
    hi = scale
    kl_hi, ms_hi, lz_hi = _eval(hi)
    # Halve downward if scale-based initial guess already overshot target_kl (e.g. very large v)
    for _ in range(40):
        if kl_hi <= target_kl or hi <= 1e-30:
            break
        lo, kl_lo, ms_lo, lz_lo = 0.0, 0.0, float(m0["mean_score"]), log_z0
        if kl_hi > 1.5 * target_kl:
            b_try = hi * 0.25
            kl_try, ms_try, lz_try = _eval(b_try)
            if kl_try >= target_kl:
                hi, kl_hi, ms_hi, lz_hi = b_try, kl_try, ms_try, lz_try
                continue
            lo, kl_lo, ms_lo, lz_lo = b_try, kl_try, ms_try, lz_try
        break
    while kl_hi < target_kl and hi < b_max:
        lo, kl_lo, ms_lo, lz_lo = hi, kl_hi, ms_hi, lz_hi
        hi = min(b_max, hi * 2.0)
        kl_hi, ms_hi, lz_hi = _eval(hi)

    best_b, best_kl, best_ms, best_lz = (
        (lo, kl_lo, ms_lo, lz_lo)
        if abs(kl_lo - target_kl) < abs(kl_hi - target_kl)
        else (hi, kl_hi, ms_hi, lz_hi)
    )
    if kl_hi >= target_kl:
        for _ in range(max_iter):
            width = hi - lo
            if abs(best_kl - target_kl) <= kl_tol or width <= 1e-12 * max(abs(lo), abs(hi), 1e-30):
                break
            k_lo, k_hi = kl_lo - target_kl, kl_hi - target_kl
            mid = 0.5 * (lo + hi)
            if k_hi > k_lo + 1e-12:
                sec = lo - k_lo * width / (k_hi - k_lo)
                cand = sec if (lo + 0.15 * width <= sec <= hi - 0.15 * width) else mid
            else:
                cand = mid
            kl_m, ms_m, lz_m = _eval(cand)
            if abs(kl_m - target_kl) < abs(best_kl - target_kl):
                best_b, best_kl, best_ms, best_lz = cand, kl_m, ms_m, lz_m
            if kl_m < target_kl:
                lo, kl_lo, ms_lo, lz_lo = cand, kl_m, ms_m, lz_m
            else:
                hi, kl_hi, ms_hi, lz_hi = cand, kl_m, ms_m, lz_m

    reached = bool(kl_hi >= target_kl - kl_tol and abs(best_kl - target_kl) <= max(kl_tol, 2e-2 * max(1.0, target_kl)))
    if not reached:
        warnings.warn(
            f"target_excess_kl_nats={target_kl:g} is not reachable for this table, length and constraints: "
            f"the tilt saturated at beta={best_b:g} with {best_kl:.4g} nats (the distribution has collapsed "
            "onto the highest-scoring allowed sequences). Returning that saturated solution; lower the target.",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "beta": float(best_b),
        "excess_kl_nats": float(best_kl),
        "mean_score": float(best_ms),
        "log_z": float(best_lz),
        "log_z0": float(log_z0),
        "reached_target": reached,
    }


@torch.no_grad()
def _calibrate_qary_tilt_with_composition(
    v: torch.Tensor | np.ndarray,
    var_len: int,
    q: int,
    l: int,
    *,
    target_excess_kl_nats: float,
    forb_lmer: np.ndarray | torch.Tensor | None,
    forb_init: np.ndarray | torch.Tensor | None,
    forb_term: np.ndarray | torch.Tensor | None,
    tol: float,
    max_iter: int,
    device: torch.device | str | None,
    sym_features: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
    sym_targets: Sequence[float] | np.ndarray,
    sym_names: Sequence[str] | None,
    sym_tol: float,
) -> dict[str, float | bool | list[float]]:
    """Nested solve behind :func:`calibrate_qary_boltzmann_tilt` when composition targets are set.

    Inner problem (fixed beta): the multipliers ``mu`` minimise the convex dual
    ``phi(mu) = log Z(beta, mu) - var_len * mu . targets`` whose gradient is the composition
    residual, by Newton steps with a finite-difference Hessian that is reused between calls and an
    Armijo line search on ``phi``. Outer problem: a bracketed secant/bisection search on ``beta``.
    """
    feats_in = sym_features.detach().cpu().numpy() if isinstance(sym_features, torch.Tensor) else sym_features
    feats = np.asarray(feats_in, dtype=np.float64)
    if feats.ndim == 1:
        feats = feats[None, :]
    if feats.ndim != 2 or feats.shape[1] != q or feats.shape[0] == 0:
        raise ValueError(f"sym_features must have shape (J, q={q}) with J >= 1, got {feats.shape}.")
    targets = np.asarray(sym_targets, dtype=np.float64).reshape(-1)
    n_f = int(feats.shape[0])
    if targets.shape[0] != n_f:
        raise ValueError(f"sym_targets has {targets.shape[0]} entries for {n_f} feature rows.")
    names = [f"feature{j}" for j in range(n_f)] if sym_names is None else [str(n) for n in sym_names]
    if len(names) != n_f:
        raise ValueError(f"sym_names has {len(names)} entries for {n_f} feature rows.")
    _check_sym_targets(feats, targets, names)
    n_pos = float(var_len)
    mu_lim = 40.0
    fd_eps = 1e-4
    target_kl = float(target_excess_kl_nats)
    kl_tol = float(tol) * max(1.0, target_kl)
    use_sym_tol_ref = [float(sym_tol)]

    def _eval(b: float, mu: np.ndarray) -> dict[str, float | np.ndarray]:
        mm = qary_debruijn_moments(
            v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term,
            beta=b, device=device, sym_bias=mu @ feats,
        )
        tot = feats @ mm["sym_counts"].detach().cpu().numpy()  # E[N_j], j = 1..J
        return {"ms": float(mm["mean_score"]), "lz": float(mm["log_z"]), "tot": tot, "resid": tot / n_pos - targets}

    def _err(ev: dict[str, float | np.ndarray]) -> float:
        return float(np.max(np.abs(ev["resid"])))

    def _solve_mu(
        b: float, mu: np.ndarray, jac: np.ndarray | None, ev: dict[str, float | np.ndarray] | None = None
    ) -> tuple[np.ndarray, dict[str, float | np.ndarray], np.ndarray | None, bool]:
        ev = _eval(b, mu) if ev is None else ev
        mu = np.clip(np.asarray(mu, dtype=np.float64), -mu_lim, mu_lim)
        fresh = False
        active_tol = use_sym_tol_ref[0]
        for _ in range(80):
            if _err(ev) <= active_tol:
                return mu, ev, jac, True
            r = np.asarray(ev["resid"], dtype=np.float64)
            # Active-set projected Newton: exclude coordinates pinned at +-mu_lim whose descent step pushes outward
            clamped = ((mu >= mu_lim - 1e-12) & (r < 0.0)) | ((mu <= -mu_lim + 1e-12) & (r > 0.0))
            free = np.flatnonzero(~clamped)
            if free.size == 0 or float(np.max(np.abs(r[free]))) <= active_tol:
                return mu, ev, jac, _err(ev) <= sym_tol
            if jac is None:
                jac = np.empty((n_f, n_f), dtype=np.float64)
                for j in range(n_f):
                    mu_p = mu.copy()
                    mu_m = mu.copy()
                    mu_p[j] += fd_eps
                    mu_m[j] -= fd_eps
                    jac[:, j] = (np.asarray(_eval(b, mu_p)["resid"]) - np.asarray(_eval(b, mu_m)["resid"])) / (2.0 * fd_eps)
                jac = 0.5 * (jac + jac.T)  # = Cov(N) / var_len: symmetric positive semi-definite
                fresh = True
            j_ff = jac[np.ix_(free, free)]
            r_f = r[free]
            try:
                step_f = np.linalg.solve(j_ff + 1e-10 * np.eye(free.size), -r_f)
            except np.linalg.LinAlgError:
                step_f = -r_f
            if float(r_f @ step_f) >= 0.0:
                step_f = -r_f
            # Coordinate-wise clip so a saturated coordinate cannot crush free coordinates
            step = np.zeros(n_f, dtype=np.float64)
            step[free] = np.clip(step_f, -6.0, 6.0)
            phi0 = float(ev["lz"]) - n_pos * float(mu @ targets)
            taken = None
            cand_dirs = [step]
            sd_step = np.zeros(n_f, dtype=np.float64)
            sd_step[free] = np.clip(-r_f, -6.0, 6.0)
            if fresh and float(np.linalg.norm(sd_step - step)) > 1e-12:
                cand_dirs.append(sd_step)
            for d_vec in cand_dirs:
                frac = 1.0
                for _ in range(16):
                    mu_new = np.clip(mu + frac * d_vec, -mu_lim, mu_lim)
                    disp = mu_new - mu
                    if float(np.max(np.abs(disp))) == 0.0:
                        break
                    ev_new = _eval(b, mu_new)
                    d_phi = (float(ev_new["lz"]) - float(ev["lz"])) - n_pos * float(disp @ targets)
                    actual_slope = n_pos * float(r @ disp)
                    if actual_slope < 0.0 and d_phi <= 1e-4 * actual_slope:
                        taken = (mu_new, ev_new)
                        break
                    frac *= 0.5
                if taken is not None:
                    break
            if taken is None:
                if fresh:
                    return mu, ev, jac, _err(ev) <= sym_tol
                jac = None
                continue
            free_prev = float(np.max(np.abs(r[free])))
            free_next = float(np.max(np.abs(np.asarray(taken[1]["resid"])[free])))
            slow = free_next > 0.5 * free_prev
            mu, ev = taken
            fresh = False
            if slow:
                jac = None
        return mu, ev, jac, _err(ev) <= sym_tol

    mu_zero = np.zeros(n_f)
    ev_flat = _eval(0.0, mu_zero)  # uniform over the allowed sequences
    mu0, ev0, jac0, ok0 = _solve_mu(0.0, mu_zero, None, ev_flat)
    comp_kl = max(0.0, float(mu0 @ np.asarray(ev0["tot"])) - (float(ev0["lz"]) - float(ev_flat["lz"])))
    use_sym_tol_ref[0] = min(
        float(sym_tol), max(1e-6, 0.2 * kl_tol / max(n_pos * max(1.0, float(np.max(np.abs(mu0)))), 1.0))
    )
    if ok0 and _err(ev0) > use_sym_tol_ref[0]:
        mu0, ev0, jac0, ok0 = _solve_mu(0.0, mu0, jac0, ev0)
        comp_kl = max(0.0, float(mu0 @ np.asarray(ev0["tot"])) - (float(ev0["lz"]) - float(ev_flat["lz"])))

    def _excess(b: float, mu: np.ndarray, ev: dict[str, float | np.ndarray]) -> float:
        # exact KL(P_{b, mu} || P_{0, mu0}), whatever is left of the composition residuals
        return max(
            0.0,
            b * float(ev["ms"]) + float((mu - mu0) @ np.asarray(ev["tot"])) - (float(ev["lz"]) - float(ev0["lz"])),
        )

    def _pack(b: float, mu: np.ndarray, ev: dict, kl: float, reached: bool, ok: bool) -> dict:
        return {
            "beta": float(b),
            "excess_kl_nats": float(kl),
            "mean_score": float(ev["ms"]),
            "log_z": float(ev["lz"]),
            "log_z0": float(ev0["lz"]),
            "reached_target": bool(reached),
            "composition_kl_nats": float(comp_kl),
            "sym_mu": [float(x) for x in mu],
            "sym_bias": [float(x) for x in mu @ feats],
            "sym_expected": [float(x) for x in np.asarray(ev["tot"]) / n_pos],
            "sym_targets": [float(x) for x in targets],
            "reached_sym_targets": bool(ok),
        }

    def _warn_composition(ev: dict) -> None:
        got = ", ".join(f"{n}={x:.4f}" for n, x in zip(names, np.asarray(ev["tot"]) / n_pos))
        asked = ", ".join(f"{n}={t:g}" for n, t in zip(names, targets))
        warnings.warn(
            f"The composition targets ({asked}) are not reachable under these constraints: the multipliers "
            f"saturated at {got}. Returning that solution; relax the targets or the hazard rules.",
            RuntimeWarning,
            stacklevel=4,
        )

    if target_kl <= 1e-12:
        if not ok0:
            _warn_composition(ev0)
        return _pack(0.0, mu0, ev0, 0.0, True, ok0)

    def _at(b: float, seed_mu: np.ndarray, seed_jac: np.ndarray | None) -> tuple[float, np.ndarray, dict, float, bool, np.ndarray | None]:
        mu, ev, jac, ok = _solve_mu(b, seed_mu, seed_jac)
        return (b, mu, ev, _excess(b, mu, ev), ok, jac)

    v_sd = float(torch.as_tensor(v, dtype=torch.float64).std().item())
    scale = 1.0 / max(v_sd, 1e-12)
    b_max = 1e5 * scale

    lo = (0.0, mu0, ev0, 0.0, ok0, jac0)
    hi = _at(scale, mu0, jac0)
    for _ in range(40):
        if hi[3] <= target_kl or hi[0] <= 1e-30:
            break
        if hi[3] > 1.5 * target_kl:
            b_try = hi[0] * 0.25
            cur_try = _at(b_try, lo[1], lo[5])
            if cur_try[3] >= target_kl:
                hi = cur_try
                continue
            lo = cur_try
        break
    while hi[3] < target_kl and hi[0] < b_max:
        lo = hi
        hi = _at(min(b_max, hi[0] * 2.0), hi[1], hi[5])
    best = hi
    if hi[3] >= target_kl:
        if abs(lo[3] - target_kl) < abs(hi[3] - target_kl):
            best = lo
        for _ in range(max_iter):
            width = hi[0] - lo[0]
            if abs(best[3] - target_kl) <= kl_tol or width <= 1e-12 * max(abs(lo[0]), abs(hi[0]), 1e-30):
                break
            k_lo, k_hi = lo[3] - target_kl, hi[3] - target_kl
            mid = 0.5 * (lo[0] + hi[0])
            if k_hi > k_lo + 1e-12:
                sec = lo[0] - k_lo * width / (k_hi - k_lo)
                cand = sec if (lo[0] + 0.15 * width <= sec <= hi[0] - 0.15 * width) else mid
            else:
                cand = mid
            ref = lo if abs(cand - lo[0]) <= abs(hi[0] - cand) else hi
            cur = _at(cand, ref[1], ref[5])
            if abs(cur[3] - target_kl) < abs(best[3] - target_kl):
                best = cur
            if cur[3] < target_kl:
                lo = cur
            else:
                hi = cur

    reached = bool(hi[3] >= target_kl - kl_tol and abs(best[3] - target_kl) <= max(kl_tol, 2e-2 * max(1.0, target_kl)))
    ok_all = bool(ok0 and best[4])
    if not reached:
        warnings.warn(
            f"target_excess_kl_nats={target_kl:g} is not reachable for this table, length and constraints: "
            f"the tilt saturated at beta={best[0]:g} with {best[3]:.4g} nats (the distribution has collapsed "
            "onto the highest-scoring allowed sequences). Returning that saturated solution; lower the target.",
            RuntimeWarning,
            stacklevel=3,
        )
    if not ok0:
        _warn_composition(ev0)
    elif not best[4]:
        _warn_composition(best[2])
    return _pack(best[0], best[1], best[2], best[3], reached, ok_all)


@torch.no_grad()
def qary_debruijn_boltzmann_sample(
    v: torch.Tensor | np.ndarray,
    var_len: int,
    n_probes: int,
    q: int,
    l: int,
    alphabet: str,
    beta: float,
    forb_lmer: np.ndarray | torch.Tensor | None = None,
    forb_init: np.ndarray | torch.Tensor | None = None,
    forb_term: np.ndarray | torch.Tensor | None = None,
    seed: int = 42,
    device: torch.device | str | None = None,
    sym_bias: torch.Tensor | np.ndarray | Sequence[float] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Draw exact i.i.d. probes from the tilted flat q^(l-1) de Bruijn Boltzmann distribution.

    ``sym_bias`` is the optional ``(q,)`` per-symbol composition log-weight returned as
    ``sym_bias`` by :func:`calibrate_qary_boltzmann_tilt`.
    """
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    mm = qary_debruijn_moments(
        v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term, beta=beta, device=dev,
        sym_bias=sym_bias,
    )
    bwd_hist: list[torch.Tensor] = mm["bwd"]  # type: ignore[assignment]
    edge_w: torch.Tensor = mm["edge_w"]       # type: ignore[assignment]
    log_p0_init: torch.Tensor = mm["log_p0_init"]  # type: ignore[assignment]

    s_suf = q ** (l - 2)
    n_steps = int(var_len) - (l - 1)
    gen = torch.Generator(device=dev).manual_seed(seed)

    log_init = log_p0_init + bwd_hist[0]
    init_max = log_init.max()
    init_p = torch.where(torch.isfinite(log_init), torch.exp(log_init - init_max), torch.zeros_like(log_init))
    init_p = init_p / init_p.sum().clamp(min=1e-300)
    m = torch.multinomial(init_p, num_samples=int(n_probes), replacement=True, generator=gen)  # (N,)

    seq_codes = np.empty((int(n_probes), int(var_len)), dtype=np.uint8)
    m_cpu = m.detach().cpu().numpy()
    tmp = m_cpu.copy()
    for p in range(l - 2, -1, -1):
        seq_codes[:, p] = (tmp % q).astype(np.uint8)
        tmp //= q

    syms = torch.arange(q, dtype=torch.long, device=dev).unsqueeze(0)  # (1, q)
    for t in range(n_steps):
        nxt_m = ((m % s_suf) * q).unsqueeze(1) + syms  # (N, q)
        log_w = edge_w[m] + bwd_hist[t + 1][nxt_m]     # (N, q)
        lw_max = log_w.max(dim=1, keepdim=True).values
        finite_row = torch.isfinite(lw_max)
        safe_max = torch.where(finite_row, lw_max, torch.zeros_like(lw_max))
        probs = torch.where(torch.isfinite(log_w), torch.exp(log_w - safe_max), torch.zeros_like(log_w))
        probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-300)
        b_new = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)
        seq_codes[:, (l - 1) + t] = b_new.detach().cpu().numpy().astype(np.uint8)
        m = ((m % s_suf) * q) + b_new

    alpha_arr = np.frombuffer(alphabet.upper().encode("ascii"), dtype=np.uint8)
    seqs = [alpha_arr[seq_codes[i]].tobytes().decode("ascii") for i in range(int(n_probes))]
    return seqs, {"log_z": float(mm["log_z"]), "mean_score": float(mm["mean_score"])}


def design_focused_pbm_probes(
    pilot: OccupancyGkmModel | QaryPrimalGkmModel | PrimalGkmModel | torch.Tensor | np.ndarray,
    *,
    n_probes: int = 10_000,
    var_len: int = 36,
    target_excess_kl_nats: float = 5.0,
    target_gc: float | str | None = "auto",
    max_homopolymer: int | None = 4,
    forbidden_patterns: Sequence[str] = (),
    clamp_5p: str = "",
    clamp_3p: str = "",
    primer_3p: str = "",
    sharpen_sigma_mult: float = 2.0,
    sharpen_cap_mult: float = 4.0,
    p0: BackgroundMarkovModel | None = None,
    alphabet: str | None = None,
    comp: Sequence[int] | None = None,
    seed: int = 42,
    device: torch.device | str | None = None,
    hazard_identity: str = "symbol",
    chem_map: str | dict[str, str] | None = None,
    stem_len: int | None = None,
    min_loop: int = 3,
    unique: bool = False,
    max_resample_rounds: int = 16,
    target_mod_frac: float | None = None,
    mod_symbols: str | Sequence[str] | None = None,
) -> tuple[list[str], dict[str, float | bool | int | str | None]]:
    """Design a Pilot-to-Focused DNA (q=4) or modified-base (e.g. q=6 5mC) PBM library.

    Homopolymer runs longer than `max_homopolymer` and `forbidden_patterns` (+ RC) are excluded from
    the variable region and from its junctions with `clamp_5p` and `clamp_3p + primer_3p`, on both the
    DNA and the general-alphabet path. Optionally pass ``stem_len`` (e.g. ``6``) to reject internal
    reverse-complement stems via calibrated batch rejection sampling, and ``unique=True`` to
    deduplicate exact probes.

    Args:
        pilot: Fitted OccupancyGkmModel, QaryPrimalGkmModel, PrimalGkmModel, or raw 1D (q^l,) table v.
            A raw 4^l table passed without `alphabet` is read in the internal 2-bit AGCT order (as
            stored in `PrimalGkmModel.v` and DNA `OccupancyGkmModel.v`); pass `alphabet="ACGT"` for a
            table indexed in ACGT base-4 order.
        n_probes: Number of synthetic probes to draw i.i.d. from the calibrated Boltzmann law.
        var_len: Length of the variable region to design.
        target_excess_kl_nats: Information budget (nats) above neutral background (typical: 2-8).
            If it cannot be reached a RuntimeWarning is raised and `reached_target` is False.
        target_gc: Target G+C fraction of the variable region. `"auto"` (default) is 0.5 for
            4-letter ACGT DNA and no GC target otherwise. On any other alphabet a number targets the
            *chemical* G+C content (`chem_map`: in ``ACMWGT`` the symbols C, M, W and G all count),
            solved exactly by a Lagrange multiplier on the base-q graph; a custom alphabet without a
            `chem_map` raises a ValueError.
        max_homopolymer: Max allowed homopolymer run length (e.g., 4 bans 5-mers, 3 bans 4-mers).
            Set None to disable homopolymer banning.
        forbidden_patterns: Extra motifs/primer seeds (+ RC) to ban; matched literally.
        clamp_5p, clamp_3p, primer_3p: Optional flanking sequences attached to each designed probe.
        sharpen_sigma_mult, sharpen_cap_mult: Soft-threshold & cap parameters for `sharpen_lmer_table`.
            Set `sharpen_sigma_mult <= 0` to skip sharpening.
        p0: Optional custom order-(l-1) BackgroundMarkovModel (4-letter ACGT DNA only; a ValueError
            is raised for other alphabets).
        alphabet, comp: Required only when passing a raw non-DNA4 (q != 4) table v.
        seed: Random seed for exact ancestral Boltzmann sampling.
        device: Torch device (auto CUDA if available else CPU).
        hazard_identity: ``'symbol'`` (default) applies the homopolymer and stem rules to alphabet
            symbols; ``'chemical'`` applies them to the chemical bases of the synthesised strand
            (`chem_map`), so mixed G/W and C/M runs and stems in ``ACMWGT`` are excluded too.
        chem_map: One chemical base per alphabet symbol (default ``'ACCGGT'`` for ``'ACMWGT'``).
        stem_len: Optional minimum reverse-complement stem length (e.g. ``6``) to filter out via
            calibrated oversampling and rejection. ``None`` (default) leaves stems unfiltered.
        min_loop: Minimum hairpin loop length when ``stem_len`` is set (default ``3``).
        unique: If True, reject exact duplicate probes during sampling so all ``n_probes`` are unique.
        max_resample_rounds: Maximum batch rejection-sampling rounds when ``stem_len`` or ``unique`` is active.
        target_mod_frac: Target share of variable-region positions that hold a modified symbol
            (modified-base alphabets only), e.g. ``0.15``. A uniform ``ACMWGT`` design sits at 1/3.
            Solved exactly, alone or together with ``target_gc``.
        mod_symbols: The symbols counted as modified for ``target_mod_frac``. Default: every symbol
            whose letter differs from its chemical base (``"MW"`` for ``ACMWGT``, i.e. a methyl on
            either strand); pass ``"M"`` to count only modified bases on the synthesised strand.

    Returns:
        (probes, calibration_info). `calibration_info` includes `reached_target`, `hazard_identity`
        and `full_probe_run_violation_rate` (probes whose full sequence, flanks included, still has
        a run longer than `max_homopolymer` at the chosen identity, e.g. one inside a fixed flank).
        With composition targets on a base-q alphabet it also holds, per control (`gc`, `mod`):
        the multiplier (`mu_gc`, `mu_mod`), the exact expectation under the sampling law
        (`expected_gc`, `expected_mod_frac`), the fraction realised in the drawn probes
        (`realized_gc_frac`, `realized_mod_frac`), `reached_composition_targets`, and
        `composition_kl_nats` (what the composition constraint alone costs, in nats).
    """
    if int(n_probes) <= 0:
        raise ValueError(f"Expected n_probes > 0, got {n_probes}.")
    max_hp, st_len, ml = _validate_hazard_thresholds(max_homopolymer, stem_len, min_loop)
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    if isinstance(target_gc, str) and target_gc != "auto":
        raise ValueError(f"target_gc must be a number, None or 'auto', got {target_gc!r}.")

    use_dna4_fast = False
    alpha_u = DNA4_ALPHABET
    comp_t = DNA4_COMP

    if isinstance(pilot, OccupancyGkmModel):
        if pilot.v is None:
            raise ValueError("Pilot OccupancyGkmModel has not been fitted yet.")
        q_val = pilot.q
        l = pilot.l
        alpha_u = pilot.alphabet
        comp_t = pilot.comp
        v_raw = pilot.v.to(device=dev, dtype=torch.float32)
        if q_val == 4 and alpha_u == DNA4_ALPHABET and comp_t == DNA4_COMP:
            use_dna4_fast = True
            if not pilot.use_fast_dna4:
                v_raw = _permute_acgt_table_to_agct(v_raw, l)
    elif isinstance(pilot, QaryPrimalGkmModel):
        if pilot.v is None:
            raise ValueError("Pilot QaryPrimalGkmModel has not been fitted yet.")
        q_val = pilot.q
        l = pilot.l
        alpha_u = pilot.alphabet
        comp_t = pilot.comp
        v_raw = pilot.v.to(device=dev, dtype=torch.float32)
        if q_val == 4 and alpha_u == DNA4_ALPHABET and comp_t == DNA4_COMP:
            use_dna4_fast = True
            v_raw = _permute_acgt_table_to_agct(v_raw, l)
    elif isinstance(pilot, PrimalGkmModel):
        if pilot.v is None:
            raise RuntimeError("Pilot PrimalGkmModel has not been fitted yet.")
        q_val = 4
        l = pilot.l
        use_dna4_fast = True
        v_raw = pilot.v.to(device=dev, dtype=torch.float32)
    else:
        v_raw = torch.as_tensor(pilot, dtype=torch.float32, device=dev).reshape(-1)
        n_lmers = int(v_raw.numel())
        if alphabet is None:
            q_val = 4
            l = int(round(math.log(n_lmers, 4)))
            if (1 << (2 * l)) != n_lmers or l < 2:
                raise ValueError(
                    f"Raw table length {n_lmers} is not 4^l; pass alphabet=... and comp=... for q != 4."
                )
            use_dna4_fast = True
        else:
            q_val, alpha_u, comp_t = _resolve_q_alphabet_comp(None, alphabet, comp, default_q=4)
            l = int(round(math.log(n_lmers, q_val)))
            if (q_val**l) != n_lmers or l < 2:
                raise ValueError(
                    f"Raw table length {n_lmers} != {q_val}^{l} for alphabet {alpha_u!r}."
                )
            if q_val == 4 and alpha_u == DNA4_ALPHABET and comp_t == DNA4_COMP:
                # An explicit alphabet means the table is indexed in that alphabet's base-q order
                use_dna4_fast = True
                v_raw = _permute_acgt_table_to_agct(v_raw, l)

    chem = _resolve_hazard_identity(alpha_u, comp_t, hazard_identity, chem_map)
    if mod_symbols is not None:
        resolve_mod_symbols(alpha_u, comp_t, chem_map, mod_symbols)
    if not use_dna4_fast:
        if p0 is not None:
            raise ValueError(
                f"p0 (a Markov background) is implemented for 4-letter ACGT DNA only, not {alpha_u!r}; pass p0=None."
            )
        gc_target: float | None = None
        comp_names, comp_feats, comp_targets = _composition_features(
            alpha_u,
            comp_t,
            chem_map,
            None if (target_gc is None or target_gc == "auto") else float(target_gc),
            target_mod_frac,
            mod_symbols,
        )
    else:
        gc_target = 0.5 if target_gc == "auto" else (None if target_gc is None else float(target_gc))
        has_non_default_gc_map = (
            chem is not None and not chem.is_identity and any(b in "ACGT" for b in chem.chem_map)
        )
        route_mod_acgt = target_mod_frac is not None and mod_symbols is not None
        if target_mod_frac is not None and mod_symbols is None:
            raise ValueError(
                "target_mod_frac needs a modified-base alphabet (e.g. 'ACMWGT'); 4-letter ACGT DNA has no "
                "modified symbols."
            )
        right_flank_tmp = f"{clamp_3p}{primer_3p}"
        has_rules_tmp = max_hp is not None or len(forbidden_patterns) > 0
        if p0 is None and (has_non_default_gc_map or route_mod_acgt or (has_rules_tmp and l < 3)):
            use_dna4_fast = False
            v_raw = _permute_acgt_table_to_agct(v_raw, l)
            comp_names, comp_feats, comp_targets = _composition_features(
                alpha_u,
                comp_t,
                chem_map,
                gc_target,
                target_mod_frac,
                mod_symbols,
            )
            gc_target = None
        else:
            comp_names, comp_feats, comp_targets = [], np.zeros((0, 4)), np.zeros(0)
    right_flank_full = f"{clamp_3p}{primer_3p}"
    has_rules = max_hp is not None or len(forbidden_patterns) > 0
    if st_len is not None:
        _validate_flanks_in_alphabet(alpha_u, clamp_5p=clamp_5p, clamp_3p=clamp_3p, primer_3p=primer_3p)
        n_full_len = len(clamp_5p) + int(var_len) + len(right_flank_full)
        if _has_fixed_flank_stem(
            n_full_len,
            len(clamp_5p),
            len(clamp_5p) + int(var_len),
            clamp_5p,
            right_flank_full,
            alpha_u,
            comp_t,
            chem,
            st_len,
            ml,
        ):
            raise ValueError(
                f"Fixed flanks alone form a {hazard_identity}-level stem >= {st_len} bp, "
                f"so no probe can satisfy stem_len={st_len}."
            )

    if sharpen_sigma_mult > 0.0:
        v_use = sharpen_lmer_table(
            v_raw,
            sigma_mult=float(sharpen_sigma_mult),
            cap_mult=float(sharpen_cap_mult) if sharpen_cap_mult > 0.0 else None,
        )
    else:
        v_use = v_raw

    custom_dna_chem = use_dna4_fast and has_rules and chem is not None and not chem.is_identity

    if use_dna4_fast:
        n_states = 1 << (2 * (l - 1))
        if p0 is None:
            p0_use = BackgroundMarkovModel(
                l=l,
                log_p0_init=torch.full((n_states,), -(l - 1) * math.log(4.0), dtype=torch.float64, device=dev),
                log_p0_trans=torch.full((n_states, 4), -math.log(4.0), dtype=torch.float64, device=dev),
            )
        else:
            p0_use = p0.to(dev)

        init_forb_t = term_forb_t = None
        if custom_dna_chem:
            forb_l_acgt, forb_i_acgt, forb_t_acgt = build_qary_forbidden_mask(
                q=4,
                l=l,
                alphabet=DNA4_ALPHABET,
                comp=DNA4_COMP,
                max_homopolymer=max_hp,
                patterns=forbidden_patterns,
                include_rc=True,
                left_flank=clamp_5p,
                right_flank=right_flank_full,
                hazard_identity=hazard_identity,
                chem_map=chem_map,
            )
            forb_bs = pack_forbidden_mask(
                _permute_acgt_table_to_agct(torch.as_tensor(forb_l_acgt), l),
                l=l,
                device=dev,
            )
            if clamp_5p:
                init_forb_t = _permute_acgt_table_to_agct(torch.as_tensor(forb_i_acgt, device=dev), l - 1)
            if right_flank_full:
                term_forb_t = _permute_acgt_table_to_agct(torch.as_tensor(forb_t_acgt, device=dev), l - 1)
        else:
            if has_rules:
                forb_bs = build_forbidden_lmer_bitset(
                    patterns=forbidden_patterns,
                    max_homopolymer=max_hp,
                    l=l,
                    include_rc=True,
                    device=dev,
                )
            else:
                forb_bs = None

            # Hazards that only form across the junction with a fixed flank: exclude the first / last
            # (l-1)-mers of the variable region that would complete them (no change when there is none).
            if has_rules and (clamp_5p or right_flank_full):
                _, forb_i_acgt, forb_t_acgt = build_qary_forbidden_mask(
                    q=4,
                    l=l,
                    alphabet=DNA4_ALPHABET,
                    comp=DNA4_COMP,
                    max_homopolymer=max_hp,
                    patterns=forbidden_patterns,
                    include_rc=True,
                    left_flank=clamp_5p,
                    right_flank=right_flank_full,
                    hazard_identity=hazard_identity,
                    chem_map=chem_map,
                )
                if clamp_5p:
                    init_forb_t = _permute_acgt_table_to_agct(torch.as_tensor(forb_i_acgt, device=dev), l - 1)
                if right_flank_full:
                    term_forb_t = _permute_acgt_table_to_agct(torch.as_tensor(forb_t_acgt, device=dev), l - 1)

        cal = calibrate_boltzmann_tilt(
            v_use,
            var_len,
            p0=p0_use,
            target_excess_kl_nats=float(target_excess_kl_nats),
            target_gc=gc_target,
            forbidden_bitset=forb_bs,
            forbidden_init_states=init_forb_t,
            forbidden_term_states=term_forb_t,
            tol=5e-3,
            device=dev,
        )

        def _draw_var_seqs(n_draw: int, cur_seed: int) -> list[str]:
            samples_t, _ = flat_debruijn_boltzmann_sample(
                v_use,
                var_len,
                n_draw,
                p0=p0_use,
                beta=cal["beta"],
                mu_gc=cal["mu_gc"],
                forbidden_bitset=forb_bs,
                forbidden_init_states=init_forb_t,
                forbidden_term_states=term_forb_t,
                seed=cur_seed,
                device=dev,
            )
            return [decode_seq(samples_t[i]) for i in range(int(samples_t.shape[0]))]
    else:
        if has_rules:
            forb_l, forb_i, forb_t = build_qary_forbidden_mask(
                q=q_val,
                l=l,
                alphabet=alpha_u,
                comp=comp_t,
                max_homopolymer=max_hp,
                patterns=forbidden_patterns,
                include_rc=True,
                left_flank=clamp_5p,
                right_flank=right_flank_full,
                hazard_identity=hazard_identity,
                chem_map=chem_map,
            )
        else:
            forb_l, forb_i, forb_t = None, None, None

        cal = calibrate_qary_boltzmann_tilt(
            v_use,
            var_len,
            q=q_val,
            l=l,
            target_excess_kl_nats=float(target_excess_kl_nats),
            forb_lmer=forb_l,
            forb_init=forb_i,
            forb_term=forb_t,
            tol=5e-3,
            device=dev,
            sym_features=comp_feats if comp_names else None,
            sym_targets=comp_targets if comp_names else None,
            sym_names=comp_names if comp_names else None,
        )
        sym_bias_use = cal.get("sym_bias") if comp_names else None

        def _draw_var_seqs(n_draw: int, cur_seed: int) -> list[str]:
            drawn_s, _ = qary_debruijn_boltzmann_sample(
                v_use,
                var_len,
                n_draw,
                q=q_val,
                l=l,
                alphabet=alpha_u,
                beta=cal["beta"],
                forb_lmer=forb_l,
                forb_init=forb_i,
                forb_term=forb_t,
                seed=cur_seed,
                device=dev,
                sym_bias=sym_bias_use,
            )
            return drawn_s

    cal_out: dict[str, float | bool | int | str | None] = {
        k: (bool(val) if isinstance(val, bool) else float(val))
        for k, val in cal.items()
        if not isinstance(val, (list, tuple))
    }
    cal_out["hazard_identity"] = hazard_identity
    _comp_keys = {"gc": ("mu_gc", "expected_gc", "target_gc"), "mod": ("mu_mod", "expected_mod_frac", "target_mod_frac")}
    if use_dna4_fast and gc_target is not None:
        cal_out["target_gc"] = float(gc_target)
        cal_out["composition_kl_nats"] = float(cal.get("base_kl_p0_nats", 0.0))
        cal_out["reached_composition_targets"] = bool(cal.get("reached_gc", True))
    elif not use_dna4_fast and comp_names:
        for j, name in enumerate(comp_names):
            k_mu, k_exp, k_tgt = _comp_keys[name]
            cal_out[k_mu] = float(cal["sym_mu"][j])          # type: ignore[index]
            cal_out[k_exp] = float(cal["sym_expected"][j])   # type: ignore[index]
            cal_out[k_tgt] = float(comp_targets[j])
        cal_out["reached_composition_targets"] = bool(cal_out.pop("reached_sym_targets"))
        if "mod" in comp_names:
            cal_out["mod_symbols"] = resolve_mod_symbols(alpha_u, comp_t, chem_map, mod_symbols)

    has_flanks = bool(clamp_5p or clamp_3p or primer_3p)
    if st_len is None and not unique:
        var_seqs = _draw_var_seqs(int(n_probes), int(seed))
        probes = [f"{clamp_5p}{s}{right_flank_full}" for s in var_seqs] if has_flanks else var_seqs
    else:
        n_target = int(n_probes)
        probes = []
        seen_set: set[str] | None = set() if unique else None
        total_drawn = 0
        total_accepted = 0
        if st_len is not None:
            q_h = len(alpha_u) if chem is None else chem.q
            comp_h = comp_t if chem is None else chem.comp
            n_full_len = len(clamp_5p) + int(var_len) + len(right_flank_full)
            rc_stem_f = rc_qary_lmer_table(q_h, st_len, comp_h, device="cpu").numpy()
            pair_a_f, pair_b_f = _build_stem_pairs(n_full_len, st_len, ml)
        else:
            q_h, rc_stem_f = 0, None
            pair_a_f = pair_b_f = np.empty(0, dtype=np.int64)

        oversample = 1.35 if st_len is not None else 1.0
        for round_idx in range(max(int(max_resample_rounds), 1)):
            need = n_target - len(probes)
            if need <= 0:
                break
            n_draw = max(need, math.ceil(oversample * need))
            if round_idx > 0:
                n_draw = min(n_draw, max(need, 2_000_000))
            var_batch = _draw_var_seqs(n_draw, int(seed) + 10007 * round_idx)
            full_batch = (
                [f"{clamp_5p}{s}{right_flank_full}" for s in var_batch] if has_flanks else var_batch
            )
            total_drawn += len(full_batch)
            if seen_set is not None:
                cand_batch = []
                for p in full_batch:
                    if p not in seen_set:
                        seen_set.add(p)
                        cand_batch.append(p)
            else:
                cand_batch = full_batch

            if st_len is not None and cand_batch:
                arr_b = encode_qary_seqs(cand_batch, alphabet=alpha_u)
                arr_h = arr_b if chem is None else chem.lut[arr_b]
                _, n_s = _batch_violation_counts(
                    arr_h, q_h, rc_stem_f, pair_a_f, pair_b_f, max_homopolymer=None, stem_len=st_len
                )
                keep_batch = [p for p, cnt in zip(cand_batch, n_s) if cnt == 0]
            else:
                keep_batch = cand_batch

            total_accepted += len(keep_batch)
            if len(keep_batch) >= need:
                probes.extend(keep_batch[:need])
            else:
                probes.extend(keep_batch)
            acc_rate = total_accepted / max(total_drawn, 1)
            oversample = min(16.0, max(1.25, 1.25 / max(acc_rate, 1e-4)))

        if len(probes) < n_target:
            acc_rate = total_accepted / max(total_drawn, 1)
            raise RuntimeError(
                f"Collected only {len(probes):,} of {n_target:,} probes after {max(int(max_resample_rounds), 1)} "
                f"sampling rounds (acceptance rate {100.0 * acc_rate:.2f}% over {total_drawn:,} draws). "
                "Relax stem_len, lower target_excess_kl_nats, disable unique, or raise max_resample_rounds."
            )
        if st_len is not None:
            cal_out["stem_len"] = st_len
            cal_out["full_probe_stem_violation_rate"] = 0.0
            cal_out["resample_acceptance_rate"] = float(total_accepted / max(total_drawn, 1))
        if unique:
            cal_out["unique"] = True
            cal_out["n_unique_probes"] = len(probes)

    if len(probes) > 0:
        v0 = len(clamp_5p)
        if use_dna4_fast and gc_target is not None:
            var_arr = encode_qary_seqs([p[v0 : v0 + int(var_len)] for p in probes], alphabet=DNA4_ALPHABET)
            realized_gc = float(((var_arr == 1) | (var_arr == 2)).mean())
            cal_out["realized_gc_frac"] = realized_gc
            if st_len is not None or unique:
                exp_gc = float(cal_out.get("expected_gc", gc_target))
                drift_lim = max(0.03, 5.0 * math.sqrt(0.25 / max(1, len(probes) * int(var_len))))
                if abs(realized_gc - exp_gc) > drift_lim:
                    warnings.warn(
                        f"Rejection sampling (stem_len={st_len}, unique={unique}) shifted variable-region GC "
                        f"from expected {exp_gc:.3f} to realized {realized_gc:.3f}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        elif not use_dna4_fast and comp_names:
            var_arr = encode_qary_seqs([p[v0 : v0 + int(var_len)] for p in probes], alphabet=alpha_u)
            drift_lim = max(0.03, 5.0 * math.sqrt(0.25 / max(1, len(probes) * int(var_len))))
            for j, name in enumerate(comp_names):
                real_v = float(comp_feats[j][var_arr].mean())
                cal_out[f"realized_{name}_frac"] = real_v
                if st_len is not None or unique:
                    k_exp = _comp_keys[name][1]
                    exp_v = float(cal_out.get(k_exp, comp_targets[j]))
                    if abs(real_v - exp_v) > drift_lim:
                        warnings.warn(
                            f"Rejection sampling (stem_len={st_len}, unique={unique}) shifted variable-region "
                            f"{name} fraction from expected {exp_v:.3f} to realized {real_v:.3f}.",
                            RuntimeWarning,
                            stacklevel=2,
                        )

    # Post-condition on the finished probes (flanks included), judged at the chosen identity
    if max_hp is not None and len(probes) > 0:
        try:
            arr_full = encode_qary_seqs(probes, alphabet=alpha_u)
        except (ValueError, KeyError):
            arr_full = None  # flanks use symbols outside the alphabet: nothing to check them against
        if arr_full is not None:
            arr_h = arr_full if chem is None else chem.lut[arr_full]
            bad = _max_run_per_row(arr_h) > max_hp
            cal_out["full_probe_run_violation_rate"] = float(bad.mean())
            if bool(bad.any()):
                warnings.warn(
                    f"{int(bad.sum())} of {len(probes)} probes contain a {hazard_identity}-level run longer than "
                    f"max_homopolymer={max_hp} once flanks are attached (a run inside a fixed "
                    "flank, or one longer than l, cannot be removed by the design).",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return probes, cal_out

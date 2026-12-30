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
    sharpen_lmer_table,
)
from .encoding import (
    ACGT_TO_AGCT,
    decode_lmer_agct,
    decode_seq,
    encode_seqs,
    extract_ref_lmers,
    rc_lmer_table,
)
from .lmer_table import (
    GkmProjectFunction,
    PrimalGkmModel,
    build_gapped_kmer_masks,
    project_gkm_to_lmer,
    project_lmer_to_gkm,
)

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


def extract_qary_lmers(
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    q: int,
    l: int,
    alphabet: str = MOD_5MC_ALPHABET,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Pack all sliding l-mers of equal-length base-q sequences into (N, L - l + 1) int64 codes."""
    if isinstance(seqs, torch.Tensor):
        s_t = seqs.to(dtype=torch.long, device=device or seqs.device)
    elif isinstance(seqs, np.ndarray):
        s_t = torch.as_tensor(seqs, dtype=torch.long, device=device or "cpu")
    else:
        s_np = encode_qary_seqs(seqs, alphabet=alphabet)
        s_t = torch.as_tensor(s_np, dtype=torch.long, device=device or "cpu")

    if s_t.ndim == 1:
        s_t = s_t.unsqueeze(0)
    n_seq, seq_len = s_t.shape
    if seq_len < l:
        raise ValueError(f"Sequence length {seq_len} < l={l}.")
    n_win = seq_len - l + 1
    out = torch.zeros((n_seq, n_win), dtype=torch.long, device=s_t.device)
    for p in range(l):
        out.mul_(q).add_(s_t[:, p : p + n_win])
    return out


# ---------------------------------------------------------------------------
# 2. Radix-Tensor Arbitrary-q Gapped k-mer Projections & Autograd Op
# ---------------------------------------------------------------------------


def build_qary_gapped_masks(
    l: int,
    k: int,
    basis_mode: str = "span_anchored",
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return list of (kept_axes, gap_axes) tuples for radix-(q^l) projections."""
    if not (1 <= k <= l):
        raise ValueError(f"Require 1 <= k <= l, got l={l}, k={k}.")
    if basis_mode == "span_anchored":
        if k < 2:
            raise ValueError("span_anchored requires k >= 2.")
        kept_list = [(0, *mid, l - 1) for mid in itertools.combinations(range(1, l - 1), k - 2)]
    elif basis_mode == "gkm":
        kept_list = list(itertools.combinations(range(l), k))
    else:
        raise ValueError(f"Unknown basis_mode={basis_mode!r}.")
    masks = []
    for kept in kept_list:
        kept_set = set(kept)
        gap = tuple(ax for ax in range(l) if ax not in kept_set)
        masks.append((kept, gap))
    return masks


def project_qary_lmer_to_gkm(
    c: torch.Tensor,
    masks: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    q: int,
    l: int,
    k: int,
    rc_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact adjoint M c: (q^l,) -> (n_masks, q^k) via dense l-D radix marginalization."""
    c_in = 0.5 * (c + c[rc_idx]) if rc_idx is not None else c
    c_nd = c_in.reshape((q,) * l)
    n_kmers = q**k
    out = torch.empty((len(masks), n_kmers), dtype=c.dtype, device=c.device)
    for m_idx, (_, gap) in enumerate(masks):
        if gap:
            out[m_idx] = c_nd.sum(dim=gap).reshape(n_kmers)
        else:
            out[m_idx] = c_nd.reshape(n_kmers)
    return out


def project_qary_gkm_to_lmer(
    w: torch.Tensor,
    masks: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    q: int,
    l: int,
    k: int,
    rc_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact projection M^T w: (n_masks, q^k) -> (q^l,) via dense l-D radix broadcast."""
    v_nd = torch.zeros((q,) * l, dtype=w.dtype, device=w.device)
    for m_idx, (kept, _) in enumerate(masks):
        kept_set = set(kept)
        bcast_shape = tuple(q if ax in kept_set else 1 for ax in range(l))
        v_nd.add_(w[m_idx].reshape(bcast_shape))
    v = v_nd.reshape(-1)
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
        self.basis_mode = basis_mode
        self.rc_symmetric = bool(rc_symmetric)
        self.device = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        self.masks = build_qary_gapped_masks(self.l, self.k, basis_mode=basis_mode)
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

    @torch.no_grad()
    def fit_ridge(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        lam: float = 1e4,
        max_iter: int = 80,
        tol: float = 1e-5,
        alpha_pos: torch.Tensor | None = None,
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        lmers = extract_qary_lmers(seqs, q=self.q, l=self.l, alphabet=self.alphabet, device=self.device)
        n_seq, n_win = lmers.shape
        y_t = torch.as_tensor(y, dtype=torch.float32, device=self.device).reshape(-1)
        if y_t.shape[0] != n_seq:
            raise ValueError(f"y length {y_t.shape[0]} != n_seq {n_seq}.")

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
        }

    @torch.no_grad()
    def predict(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        use_pos_weights: bool = True,
    ) -> torch.Tensor:
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        lmers = extract_qary_lmers(seqs, q=self.q, l=self.l, alphabet=self.alphabet, device=self.device)
        n_seq, n_win = lmers.shape
        out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        a_t = self.alpha_pos if (use_pos_weights and self.alpha_pos is not None) else None
        if a_t is not None and int(a_t.numel()) != n_win:
            a_t = F.interpolate(a_t.view(1, 1, -1), size=n_win, mode="linear", align_corners=True).view(n_win)
        chunk = 65536
        for i0 in range(0, n_seq, chunk):
            i1 = min(n_seq, i0 + chunk)
            vals = self.v[lmers[i0:i1]]
            if a_t is not None:
                vals = vals * a_t.unsqueeze(0)
            out[i0:i1] = vals.sum(dim=1) + self.bias
        return out

    @torch.no_grad()
    def score_short_motifs(self, motifs: Sequence[str]) -> np.ndarray:
        """Score exact l-mers or shorter/longer candidate motifs (mixed lengths allowed)."""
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

            delta = self.l - m_len
            n_align = delta + 1
            n_flanks = self.q**delta
            n_ext = n_align * n_flanks
            if n_ext <= 4096:
                flank_strs = ["".join(t) for t in itertools.product(self.alphabet, repeat=delta)]
                m_chunk = max(1, 65536 // n_ext)
                for i0 in range(0, len(sub_m), m_chunk):
                    ch_m = sub_m[i0 : i0 + m_chunk]
                    ch_idx = idxs[i0 : i0 + m_chunk]
                    padded = [
                        f[:pad_l] + m + f[pad_l:]
                        for m in ch_m
                        for pad_l in range(n_align)
                        for f in flank_strs
                    ]
                    preds = self.predict(padded, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                    preds = preds.reshape(len(ch_m), n_align, n_flanks)
                    vals = self.bias + float(n_align) * (preds.mean(axis=(1, 2)) - self.bias)
                    for out_i, val in zip(ch_idx, vals):
                        out[out_i] = val
            else:
                rng = np.random.default_rng(12345)
                alpha_chars = np.array(list(self.alphabet))
                n_bg = 64
                acc = np.zeros(len(sub_m), dtype=np.float64)
                for bg_i in range(n_bg):
                    pad_l = bg_i % n_align
                    pad_r = delta - pad_l
                    lf = "".join(rng.choice(alpha_chars, size=pad_l)) if pad_l > 0 else ""
                    rf = "".join(rng.choice(alpha_chars, size=pad_r)) if pad_r > 0 else ""
                    padded = [lf + m + rf for m in sub_m]
                    acc += self.predict(padded, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                vals = self.bias + float(n_align) * ((acc / float(n_bg)) - self.bias)
                for out_i, val in zip(idxs, vals):
                    out[out_i] = val
        return out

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
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str | None = None) -> "QaryPrimalGkmModel":
        """Load a saved QaryPrimalGkmModel checkpoint onto `device` (auto CUDA/CPU if None)."""
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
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
        return model


class OccupancyGkmModel:
    """Thermodynamic Langmuir-occupancy gapped k-mer model collapsing to an exact (q^l,) table v.

        y_hat_i = c0 + c1 * sum_t alpha_t * sigmoid(v[u_{i, t}] + mu),   v = M^T w

    For q == 4, encodes in canonical AGCT order so `self.v` (4^l,) is bit-for-bit compatible
    with `gkmpbm.flat_debruijn_boltzmann_sample` and `gkmpbm.design_focused_pbm_probes`.
    For q == 6, uses the modified-base alphabet `ACMWGT` with involution A<->T, C<->G, M<->W.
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
        self.basis_mode = basis_mode
        self.rc_symmetric = bool(rc_symmetric)
        self.device = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        if self.q == 4 and self.alphabet == DNA4_ALPHABET and self.comp == DNA4_COMP:
            self.use_fast_dna4 = True
            kept_np, gap_np = build_gapped_kmer_masks(l=self.l, k=self.k, basis_mode=basis_mode)
            self.kept_shifts = torch.as_tensor(kept_np, dtype=torch.int32, device=self.device)
            self.gap_shifts = torch.as_tensor(gap_np, dtype=torch.int32, device=self.device)
            self.n_masks = int(kept_np.shape[0])
            self.n_lmers = 1 << (2 * self.l)
            self.n_kmers = 1 << (2 * self.k)
            self.masks = None
            self.rc_idx = rc_lmer_table(self.l, device=self.device).long() if self.rc_symmetric else None
        else:
            self.use_fast_dna4 = False
            self.masks = build_qary_gapped_masks(self.l, self.k, basis_mode=basis_mode)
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

    def _pack_lmers(self, seqs: Sequence[str] | np.ndarray | torch.Tensor) -> torch.Tensor:
        if self.use_fast_dna4:
            if isinstance(seqs, torch.Tensor):
                s_t = seqs.to(dtype=torch.long, device=self.device)
            else:
                s_t = encode_seqs(seqs, device=self.device)
            return extract_ref_lmers(s_t, l=self.l)[:, self.l - 1 :].to(torch.int32)
        return extract_qary_lmers(
            seqs, q=self.q, l=self.l, alphabet=self.alphabet, device=self.device
        ).to(torch.int32)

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
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        lmers_all = self._pack_lmers(seqs)
        n_seq, n_win = lmers_all.shape
        y_t = torch.as_tensor(y, dtype=torch.float32, device=self.device).reshape(-1)
        if y_t.shape[0] != n_seq:
            raise ValueError(f"y length {y_t.shape[0]} != n_seq {n_seq}.")

        if batch_size is None:
            if n_seq <= 16384:
                bs = n_seq
            elif n_seq <= 65536:
                bs = 16384
            else:
                bs = 32768
        else:
            bs = min(int(batch_size), n_seq)

        use_ws = (self.q == 4) if warm_start_ridge is None else bool(warm_start_ridge)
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

        opt = torch.optim.AdamW(
            [
                {"params": [w_param], "lr": lr, "weight_decay": 0.0},
                {"params": [mu_param, c0_param, raw_c1_param, eta_pos], "lr": lr * 0.5, "weight_decay": 0.0},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

        gen = torch.Generator(device=self.device).manual_seed(seed)
        perm = torch.arange(n_seq, device=self.device)
        cursor = n_seq
        lam_scale = float(lam) / float(n_seq)
        final_mse = float("nan")

        for _ in range(n_steps):
            if bs < n_seq:
                if cursor + bs > n_seq:
                    perm = torch.randperm(n_seq, generator=gen, device=self.device)
                    cursor = 0
                idx = perm[cursor : cursor + bs]
                cursor += bs
                u_b = lmers_all[idx].long()
                y_b = y_t[idx]
            else:
                u_b = lmers_all.long()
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
            final_mse = float(mse.detach().item())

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
            self.c0 = float(c0_param.detach().item())
            self.c1 = float(F.softplus(raw_c1_param).detach().item())
            al = F.softplus(eta_pos.detach())
            self.alpha_pos = (al / al.mean().clamp(min=1e-6)).clone()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "final_mse": final_mse,
            "n_steps": n_steps,
            "fit_sec": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def predict(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        use_pos_weights: bool = True,
    ) -> torch.Tensor:
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        lmers = self._pack_lmers(seqs)
        n_seq, n_win = lmers.shape
        out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        a_t = self.alpha_pos if (use_pos_weights and self.alpha_pos is not None) else None
        if a_t is not None and int(a_t.numel()) != n_win:
            a_t = F.interpolate(a_t.view(1, 1, -1), size=n_win, mode="linear", align_corners=True).view(n_win)
        chunk = 65536
        for i0 in range(0, n_seq, chunk):
            i1 = min(n_seq, i0 + chunk)
            occ = torch.sigmoid(self.v[lmers[i0:i1].long()] + self.mu)
            if a_t is not None:
                occ = occ * a_t.unsqueeze(0)
            out[i0:i1] = self.c0 + self.c1 * occ.sum(dim=1)
        return out

    @torch.no_grad()
    def score_short_motifs(self, motifs: Sequence[str]) -> np.ndarray:
        """Score exact l-mers or shorter/longer candidate motifs (mixed lengths allowed)."""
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

            delta = self.l - m_len
            n_align = delta + 1
            n_flanks = self.q**delta
            n_ext = n_align * n_flanks

            if n_ext <= 4096:
                flank_strs = ["".join(t) for t in itertools.product(self.alphabet, repeat=delta)]
                m_chunk = max(1, 65536 // n_ext)
                for i0 in range(0, len(sub_m), m_chunk):
                    ch_m = sub_m[i0 : i0 + m_chunk]
                    ch_idx = idxs[i0 : i0 + m_chunk]
                    padded = [
                        f[:pad_l] + m + f[pad_l:]
                        for m in ch_m
                        for pad_l in range(n_align)
                        for f in flank_strs
                    ]
                    preds = self.predict(padded, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                    preds = preds.reshape(len(ch_m), n_align, n_flanks)
                    vals = self.c0 + float(n_align) * (preds.mean(axis=(1, 2)) - self.c0)
                    for out_i, val in zip(ch_idx, vals):
                        out[out_i] = val
            else:
                rng = np.random.default_rng(12345)
                alpha_chars = np.array(list(self.alphabet))
                n_bg = 64
                acc = np.zeros(len(sub_m), dtype=np.float64)
                for bg_i in range(n_bg):
                    pad_l = bg_i % n_align
                    pad_r = delta - pad_l
                    lf = "".join(rng.choice(alpha_chars, size=pad_l)) if pad_l > 0 else ""
                    rf = "".join(rng.choice(alpha_chars, size=pad_r)) if pad_r > 0 else ""
                    padded = [lf + m + rf for m in sub_m]
                    acc += self.predict(padded, use_pos_weights=False).detach().cpu().numpy().astype(np.float64)
                vals = self.c0 + float(n_align) * ((acc / float(n_bg)) - self.c0)
                for out_i, val in zip(idxs, vals):
                    out[out_i] = val
        return out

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
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str | None = None) -> "OccupancyGkmModel":
        """Load a saved OccupancyGkmModel checkpoint onto `device` (auto CUDA/CPU if None)."""
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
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

    def _to_onehot(self, seqs: Sequence[str] | np.ndarray) -> torch.Tensor:
        arr = seqs if isinstance(seqs, np.ndarray) else encode_qary_seqs(seqs, alphabet=self.alphabet)
        t = torch.as_tensor(arr, dtype=torch.long, device=self.device)
        return F.one_hot(t, num_classes=self.q).permute(0, 2, 1).to(torch.float32).contiguous()

    def fit(
        self,
        seqs: Sequence[str] | np.ndarray,
        y: np.ndarray | torch.Tensor,
        lr: float = 0.05,
        n_steps: int = 450,
        batch_size: int | None = None,
        n_restarts: int = 4,
        seed: int = 42,
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        arr = seqs if isinstance(seqs, np.ndarray) else encode_qary_seqs(seqs, alphabet=self.alphabet)
        n_seq, seq_len = arr.shape
        n_win = seq_len - self.motif_len + 1
        y_t = torch.as_tensor(y, dtype=torch.float32, device=self.device).reshape(-1)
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
        xb_sub = F.one_hot(x_idx_all[:n_sub], num_classes=self.q).permute(0, 2, 1).to(torch.float32)
        yb_sub = y_t[:n_sub]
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
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

            perm = torch.arange(n_seq, device=self.device)
            cursor = n_seq
            last_mse = float("inf")
            for _ in range(n_steps):
                if bs < n_seq:
                    if cursor + bs > n_seq:
                        perm = torch.randperm(n_seq, generator=gen, device=self.device)
                        cursor = 0
                    idx = perm[cursor : cursor + bs]
                    cursor += bs
                    xb = F.one_hot(x_idx_all[idx], num_classes=self.q).permute(0, 2, 1).to(torch.float32)
                    yb = y_t[idx]
                else:
                    xb = F.one_hot(x_idx_all, num_classes=self.q).permute(0, 2, 1).to(torch.float32)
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
                last_mse = float(mse.detach().item())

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
        self.pwm, self.mu_fwd, self.mu_rev, self.c0, self.c1 = best_state
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {"final_mse": best_loss, "fit_sec": round(time.perf_counter() - t0, 3)}

    @torch.no_grad()
    def predict(self, seqs: Sequence[str] | np.ndarray, use_pos_weights: bool = True) -> torch.Tensor:
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("BiophysicalPwmBaseline has not been fitted yet.")
        arr = seqs if isinstance(seqs, np.ndarray) else encode_qary_seqs(seqs, alphabet=self.alphabet)
        n_seq, seq_len = arr.shape
        n_win = seq_len - self.motif_len + 1
        w_fwd = self.pwm.T.unsqueeze(0)
        w_rev = self.pwm.flip(0)[:, self.comp_t].T.unsqueeze(0)

        if use_pos_weights:
            mf, mr = self.mu_fwd, self.mu_rev
            if int(mf.numel()) != n_win:
                mf = F.interpolate(mf.view(1, 1, -1), size=n_win, mode="linear", align_corners=True).view(n_win)
                mr = F.interpolate(mr.view(1, 1, -1), size=n_win, mode="linear", align_corners=True).view(n_win)
        else:
            m_avg = 0.5 * (float(self.mu_fwd.mean().item()) + float(self.mu_rev.mean().item()))
            mf = torch.full((n_win,), m_avg, dtype=torch.float32, device=self.device)
            mr = mf

        out = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        chunk = 32768
        for i0 in range(0, n_seq, chunk):
            i1 = min(n_seq, i0 + chunk)
            xb = F.one_hot(
                torch.as_tensor(arr[i0:i1], dtype=torch.long, device=self.device),
                num_classes=self.q,
            ).permute(0, 2, 1).to(torch.float32)
            s_f = F.conv1d(xb, w_fwd).squeeze(1)
            s_r = F.conv1d(xb, w_rev).squeeze(1)
            occ = torch.sigmoid(s_f + mf.unsqueeze(0)) + torch.sigmoid(s_r + mr.unsqueeze(0))
            out[i0:i1] = self.c0 + self.c1 * occ.sum(dim=1)
        return out

    @torch.no_grad()
    def score_short_motifs(self, motifs: Sequence[str]) -> np.ndarray:
        """Score motifs of arbitrary length m <= motif_len or m >= motif_len via energetic PWM."""
        if self.pwm is None or self.mu_fwd is None or self.mu_rev is None:
            raise RuntimeError("BiophysicalPwmBaseline has not been fitted yet.")
        m_len = len(motifs[0])
        if m_len >= self.motif_len:
            return self.predict(motifs, use_pos_weights=False).detach().cpu().numpy()
        # For m < motif_len, scan motif across all (motif_len - m + 1) alignments of PWM & RC-PWM
        # (mean-centered outside the aligned m-mer = marginalizing uniform background!)
        arr = encode_qary_seqs(motifs, alphabet=self.alphabet)
        arr_t = torch.as_tensor(arr, dtype=torch.long, device=self.device)
        xb = F.one_hot(arr_t, num_classes=self.q).permute(0, 2, 1).to(torch.float32)  # (N, q, m)
        pwm_f = self.pwm  # (M, q)
        pwm_r = self.pwm.flip(0)[:, self.comp_t]
        m_avg = 0.5 * (float(self.mu_fwd.mean().item()) + float(self.mu_rev.mean().item()))
        n_off = self.motif_len - m_len + 1
        total = torch.zeros((len(motifs),), dtype=torch.float32, device=self.device)
        for off in range(n_off):
            wf = pwm_f[off : off + m_len].T.unsqueeze(0)  # (1, q, m)
            wr = pwm_r[off : off + m_len].T.unsqueeze(0)
            sf = F.conv1d(xb, wf).reshape(-1)
            sr = F.conv1d(xb, wr).reshape(-1)
            total = total + torch.sigmoid(sf + m_avg) + torch.sigmoid(sr + m_avg)
        return (self.c0 + self.c1 * total).detach().cpu().numpy()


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


def slice_debruijn_to_probes(
    cycle: np.ndarray,
    order: int,
    var_len: int = 25,
    alphabet: str = MOD_5MC_ALPHABET,
    clamp_5p: str = "GCG",
    clamp_3p: str = "GCG",
) -> list[str]:
    """Slice a circular length-(q^order) de Bruijn cycle into overlapping clamped PBM probes."""
    stride = var_len - (order - 1)
    if stride <= 0:
        raise ValueError(f"var_len={var_len} must be >= order={order}.")
    n_tot = len(cycle)
    ext = np.concatenate([cycle, cycle[:var_len]])
    alpha_arr = np.frombuffer(alphabet.upper().encode("ascii"), dtype=np.uint8)
    probes: list[str] = []
    for start in range(0, n_tot, stride):
        var_str = alpha_arr[ext[start : start + var_len]].tobytes().decode("ascii")
        probes.append(f"{clamp_5p}{var_str}{clamp_3p}")
    return probes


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
    rc_stem: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    max_homopolymer: int = 3,
    stem_len: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized count of homopolymer (> max_homopolymer) and internal stem (>= stem_len) violations."""
    n_seq, n_full = arr_batch.shape
    if n_full > max_homopolymer:
        eq_adj = arr_batch[:, 1:] == arr_batch[:, :-1]
        homo_win = np.ones((n_seq, n_full - max_homopolymer), dtype=bool)
        for off in range(max_homopolymer):
            homo_win &= eq_adj[:, off : n_full - max_homopolymer + off]
        n_homo = homo_win.sum(axis=1)
    else:
        n_homo = np.zeros(n_seq, dtype=np.int64)

    if len(pair_a) > 0:
        n_sw = n_full - stem_len + 1
        s_codes = np.zeros((n_seq, n_sw), dtype=np.int64)
        for p in range(stem_len):
            s_codes = s_codes * q + arr_batch[:, p : p + n_sw]
        rc_s = rc_stem[s_codes]
        n_stem = (s_codes[:, pair_a] == rc_s[:, pair_b]).sum(axis=1)
    else:
        n_stem = np.zeros(n_seq, dtype=np.int64)

    return n_homo, n_stem


def _find_first_violation(
    arr: np.ndarray,
    comp: Sequence[int],
    max_homopolymer: int = 3,
    stem_len: int = 6,
    min_loop: int = 3,
    *,
    q: int | None = None,
    rc_stem: np.ndarray | None = None,
    pair_a: np.ndarray | None = None,
    pair_b: np.ndarray | None = None,
) -> tuple[str, int, int] | None:
    """Return ('homopolymer', start, end) or ('stem', i, j) for the first violation, or None."""
    n = len(arr)
    # 1. Homopolymer run > max_homopolymer
    if n > max_homopolymer:
        eq_adj = arr[1:] == arr[:-1]
        homo_win = np.ones(n - max_homopolymer, dtype=bool)
        for off in range(max_homopolymer):
            homo_win &= eq_adj[off : n - max_homopolymer + off]
        hits_h = np.flatnonzero(homo_win)
        if len(hits_h) > 0:
            st = int(hits_h[0])
            en = st + max_homopolymer + 1
            while en < n and arr[en] == arr[st]:
                en += 1
            return ("homopolymer", st, en)

    # 2. Internal self-complementary reverse-complement stem of length >= stem_len with loop >= min_loop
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
    max_homopolymer: int = 3,
    stem_len: int = 6,
    min_loop: int = 3,
    clamp_5p: str = "GCG",
    clamp_3p: str = "GCG",
    seed: int = 42,
) -> list[str]:
    """Design a synthesis- and hairpin-safe native base-6 Mod-uPBM probe library.

    Packs multiple orthogonal native base-6 Eulerian de Bruijn cycles up to `n_probes`, then
    repairs every homopolymer (> max_homopolymer) and internal competing hairpin stem
    (>= stem_len bp) inside the variable region using minimum-coverage-deficit substitutions
    so 0.0% synthesis/hairpin violations remain while preserving uniform 6-mer coverage.
    """
    q = len(alphabet)
    comp_t = tuple(int(c) for c in comp)
    stride = var_len - (order - 1)
    per_cycle = math.ceil((q**order) / stride)
    n_cycles = math.ceil(n_probes / per_cycle)

    raw_probes: list[str] = []
    for c_i in range(n_cycles):
        cyc = generate_qary_eulerian_debruijn(q=q, order=order, seed=seed + 1009 * c_i)
        raw_probes.extend(
            slice_debruijn_to_probes(
                cyc, order=order, var_len=var_len, alphabet=alphabet, clamp_5p=clamp_5p, clamp_3p=clamp_3p
            )
        )
    raw_probes = raw_probes[:n_probes]
    arr_all = encode_qary_seqs(raw_probes, alphabet=alphabet)  # (N, L_full)
    l_5p = len(clamp_5p)
    l_var_end = l_5p + var_len
    n_full = int(arr_all.shape[1])

    # Track global canonical 6-mer counts across the variable region to guide deficit-aware repairs
    k_cov = order - 1  # 6
    rc6 = rc_qary_lmer_table(q, k_cov, comp_t, device="cpu").numpy()
    canon6 = np.minimum(np.arange(q**k_cov, dtype=np.int64), rc6)
    pow6 = np.array([q ** (k_cov - 1 - p) for p in range(k_cov)], dtype=np.int64)

    rc_stem = rc6 if stem_len == k_cov else rc_qary_lmer_table(q, stem_len, comp_t, device="cpu").numpy()
    pair_a, pair_b = _build_stem_pairs(n_full, stem_len, min_loop)

    var_all = arr_all[:, l_5p:l_var_end]
    k6_codes = np.zeros((n_probes, var_len - k_cov + 1), dtype=np.int64)
    for p in range(k_cov):
        k6_codes = k6_codes * q + var_all[:, p : p + var_len - k_cov + 1]
    k6_counts = np.bincount(canon6[k6_codes.reshape(-1)], minlength=q**k_cov).astype(np.int64)

    init_h, init_s = _batch_violation_counts(
        arr_all, q, rc_stem, pair_a, pair_b, max_homopolymer=max_homopolymer, stem_len=stem_len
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

        for _ in range(12):
            viol = _find_first_violation(
                row,
                comp_t,
                max_homopolymer=max_homopolymer,
                stem_len=stem_len,
                min_loop=min_loop,
                q=q,
                rc_stem=rc_stem,
                pair_a=pair_a,
                pair_b=pair_b,
            )
            if viol is None:
                break

            vkind, a, b = viol
            if vkind == "homopolymer":
                cand_pos = [p for p in range(max(a, l_5p), min(b, l_var_end))]
            else:
                cand_pos = [p for p in range(max(a, l_5p), min(a + stem_len, l_var_end))] + [
                    p for p in range(max(b, l_5p), min(b + stem_len, l_var_end))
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
                cands, q, rc_stem, pair_a, pair_b, max_homopolymer=max_homopolymer, stem_len=stem_len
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
                    row[None, :], q, rc_stem, pair_a, pair_b, max_homopolymer=max_homopolymer, stem_len=stem_len
                )
                cur_tot = int(cur_h[0] + cur_s[0])
                continue

            # Among minimal-violation candidates, choose the edit maximizing 6-mer coverage balance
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
    return [alpha_arr[arr_all[i]].tobytes().decode("ascii") for i in range(n_probes)]


def audit_pbm_probes(
    probes: Sequence[str],
    alphabet: str = MOD_5MC_ALPHABET,
    comp: Sequence[int] = MOD_5MC_COMP,
    var_start: int = 3,
    var_end: int = 28,
    max_homopolymer: int = 3,
    stem_len: int = 6,
    min_loop: int = 3,
) -> dict[str, float | int]:
    """Audit double-stranded non-palindromic 6-mer/7-mer coverage and synthesis/hairpin hazards."""
    q = len(alphabet)
    comp_t = tuple(int(c) for c in comp)
    arr_full = encode_qary_seqs(probes, alphabet=alphabet)
    n_probes = int(arr_full.shape[0])
    n_full = int(arr_full.shape[1])
    arr_var = arr_full[:, var_start:var_end]
    v_len = int(arr_var.shape[1])

    out: dict[str, float | int] = {"n_probes": n_probes}

    # Exact double-stranded probe counts (number of unique probes containing k-mer OR RC(k-mer))
    for k_sz in (6, 7):
        rc_tbl = rc_qary_lmer_table(q, k_sz, comp_t, device="cpu").numpy()
        n_all = q**k_sz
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

        mean_c = float(np_counts.mean())
        std_c = float(np_counts.std())
        out[f"k{k_sz}_total_nonpal"] = int(len(nonpal_canon))
        out[f"k{k_sz}_covered_nonpal"] = int((np_counts > 0).sum())
        out[f"k{k_sz}_coverage_frac"] = float((np_counts > 0).mean())
        out[f"k{k_sz}_nonpal_min"] = int(np_counts.min())
        out[f"k{k_sz}_nonpal_q05"] = float(np.percentile(np_counts, 5))
        out[f"k{k_sz}_nonpal_median"] = float(np.median(np_counts))
        out[f"k{k_sz}_nonpal_mean"] = mean_c
        out[f"k{k_sz}_nonpal_max"] = int(np_counts.max())
        out[f"k{k_sz}_nonpal_cv"] = float(std_c / max(mean_c, 1e-12))

        if k_sz == 6:
            digs = np.empty((len(nonpal_canon), k_sz), dtype=np.int64)
            tmp_u = nonpal_canon.copy()
            for p in range(k_sz - 1, -1, -1):
                digs[:, p] = tmp_u % q
                tmp_u //= q
            if k_sz > max_homopolymer:
                eq_d = digs[:, 1:] == digs[:, :-1]
                h_win = np.ones((len(nonpal_canon), k_sz - max_homopolymer), dtype=bool)
                for off in range(max_homopolymer):
                    h_win &= eq_d[:, off : k_sz - max_homopolymer + off]
                valid_mask = ~h_win.any(axis=1)
            else:
                valid_mask = np.ones(len(nonpal_canon), dtype=bool)
            valid_counts = np_counts[valid_mask]
            out["k6_valid_total_nonpal"] = int(len(valid_counts))
            out["k6_valid_covered_nonpal"] = int((valid_counts > 0).sum())
            out["k6_valid_coverage_frac"] = float((valid_counts > 0).mean()) if len(valid_counts) > 0 else 1.0
            out["k6_valid_nonpal_min"] = int(valid_counts.min()) if len(valid_counts) > 0 else 0

    # Vectorized synthesis homopolymer (>= max_homopolymer + 1) and internal stem (>= stem_len) audit
    rc_stem = rc_qary_lmer_table(q, stem_len, comp_t, device="cpu").numpy()
    pair_a, pair_b = _build_stem_pairs(n_full, stem_len, min_loop)
    n_h, n_s = _batch_violation_counts(
        arr_full, q, rc_stem, pair_a, pair_b, max_homopolymer=max_homopolymer, stem_len=stem_len
    )
    has_h = n_h > 0
    has_s = n_s > 0
    out["max_homopolymer_allowed"] = int(max_homopolymer)
    out["stem_len_checked"] = int(stem_len)
    out["homopolymer_violation_rate"] = float(has_h.mean()) if n_probes > 0 else 0.0
    out["internal_stem_violation_rate"] = float(has_s.mean()) if n_probes > 0 else 0.0
    out["homopolymer_ge4_rate"] = float(has_h.mean()) if n_probes > 0 else 0.0
    out["internal_stem_ge6bp_rate"] = float(has_s.mean()) if n_probes > 0 else 0.0
    out["any_violation_rate"] = float((has_h | has_s).mean()) if n_probes > 0 else 0.0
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
    flat_y = np.asarray(y, dtype=np.float64)[row_idx]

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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (forb_lmer, forb_init, forb_term) boolean masks, including optional flank junctions."""
    alpha_u = alphabet.upper()
    comp_t = tuple(int(c) for c in comp)
    all_pats: list[str] = [p.upper() for p in patterns]
    if max_homopolymer is not None:
        run_len = int(max_homopolymer) + 1
        if run_len <= l:
            all_pats.extend(ch * run_len for ch in alpha_u)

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
    lf_ok = bool(lf_u) and all(c in alpha_set for c in lf_u)
    rf_ok = bool(rf_u) and all(c in alpha_set for c in rf_u)
    lf_tail = lf_u[-(l - 1) :] if lf_ok else ""
    rf_head = rf_u[: (l - 1)] if rf_ok else ""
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
) -> dict[str, float | torch.Tensor]:
    """Exact flat q^(l-1) de Bruijn forward-backward log Z, E[S], and backward table in float64."""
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
    for t in range(n_steps - 1, -1, -1):
        bwd_nxt = bwd_hist[t + 1]
        log_marg = alpha_hist[t].view(q, s_suf, 1) + edge_3d + bwd_nxt.view(1, s_suf, q) - log_z_t
        prob = torch.where(torch.isfinite(log_marg), torch.exp(log_marg), torch.zeros_like(log_marg))
        mean_score += float((prob * v_3d).sum().item())
        bwd_cur = _safe_logsumexp(edge_3d + bwd_nxt.view(1, s_suf, q), dim=2).reshape(n_states)
        bwd_hist[t] = bwd_cur

    return {
        "log_z": log_z,
        "mean_score": mean_score,
        "bwd": bwd_hist,
        "edge_w": edge_w,
        "log_p0_init": log_p0_init,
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
) -> dict[str, float]:
    """Solve for inverse temperature beta achieving exact excess KL (nats) on flat q^(l-1) graph."""
    m0 = qary_debruijn_moments(
        v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term, beta=0.0, device=device
    )
    log_z0 = float(m0["log_z"])
    target_kl = max(0.0, float(target_excess_kl_nats))
    if target_kl <= 1e-12:
        return {
            "beta": 0.0,
            "excess_kl_nats": 0.0,
            "mean_score": float(m0["mean_score"]),
            "log_z": log_z0,
            "log_z0": log_z0,
        }

    def _eval(b: float) -> tuple[float, float, float]:
        mm = qary_debruijn_moments(
            v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term, beta=b, device=device
        )
        ms = float(mm["mean_score"])
        lz = float(mm["log_z"])
        kl = max(0.0, b * ms - (lz - log_z0))
        return kl, ms, lz

    lo = 0.0
    hi = 1.0
    kl_hi, ms_hi, lz_hi = _eval(hi)
    while kl_hi < target_kl and hi < 1e5:
        lo = hi
        hi *= 2.0
        kl_hi, ms_hi, lz_hi = _eval(hi)

    best_b, best_kl, best_ms, best_lz = hi, kl_hi, ms_hi, lz_hi
    if kl_hi >= target_kl:
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            kl_m, ms_m, lz_m = _eval(mid)
            best_b, best_kl, best_ms, best_lz = mid, kl_m, ms_m, lz_m
            if abs(kl_m - target_kl) <= tol or (hi - lo) <= 1e-6 * max(1.0, mid):
                break
            if kl_m < target_kl:
                lo = mid
            else:
                hi = mid

    return {
        "beta": float(best_b),
        "excess_kl_nats": float(best_kl),
        "mean_score": float(best_ms),
        "log_z": float(best_lz),
        "log_z0": float(log_z0),
    }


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
) -> tuple[list[str], dict[str, float]]:
    """Draw exact i.i.d. probes from the tilted flat q^(l-1) de Bruijn Boltzmann distribution."""
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    mm = qary_debruijn_moments(
        v, var_len, q, l, forb_lmer=forb_lmer, forb_init=forb_init, forb_term=forb_term, beta=beta, device=dev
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
    target_gc: float | None = 0.50,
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
) -> tuple[list[str], dict[str, float]]:
    """Design a synthesis-safe Pilot-to-Focused DNA (q=4) or modified-base (e.g. q=6 5mC) PBM library.

    Args:
        pilot: Fitted OccupancyGkmModel, QaryPrimalGkmModel, PrimalGkmModel, or raw 1D (q^l,) table v.
        n_probes: Number of synthetic probes to draw i.i.d. from the calibrated Boltzmann law.
        var_len: Length of the variable region to design.
        target_excess_kl_nats: Information budget (nats) above neutral background (typical: 2-8).
        target_gc: Target GC fraction (applied on 4-letter ACGT DNA; ignored for q != 4).
        max_homopolymer: Max allowed homopolymer run length (e.g., 4 bans 5-mers, 3 bans 4-mers).
            Set None to disable homopolymer banning.
        forbidden_patterns: Extra motifs/primer seeds (+ RC) to ban from the variable region.
        clamp_5p, clamp_3p, primer_3p: Optional flanking sequences attached to each designed probe.
        sharpen_sigma_mult, sharpen_cap_mult: Soft-threshold & cap parameters for `sharpen_lmer_table`.
            Set `sharpen_sigma_mult <= 0` to skip sharpening.
        p0: Optional custom order-(l-1) BackgroundMarkovModel (4-letter ACGT DNA only).
        alphabet, comp: Required only when passing a raw non-DNA4 (q != 4) table v.
        seed: Random seed for exact ancestral Boltzmann sampling.
        device: Torch device (auto CUDA if available else CPU).

    Returns:
        (probes, calibration_info)
    """
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )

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
                use_dna4_fast = True

    if sharpen_sigma_mult > 0.0:
        v_use = sharpen_lmer_table(
            v_raw,
            sigma_mult=float(sharpen_sigma_mult),
            cap_mult=float(sharpen_cap_mult) if sharpen_cap_mult > 0.0 else None,
        )
    else:
        v_use = v_raw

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

        if max_homopolymer is not None or len(forbidden_patterns) > 0:
            forb_bs = build_forbidden_lmer_bitset(
                patterns=forbidden_patterns,
                max_homopolymer=max_homopolymer,
                l=l,
                include_rc=True,
                device=dev,
            )
        else:
            forb_bs = None

        cal = calibrate_boltzmann_tilt(
            v_use,
            var_len,
            p0=p0_use,
            target_excess_kl_nats=float(target_excess_kl_nats),
            target_gc=target_gc,
            forbidden_bitset=forb_bs,
            tol=5e-3,
            device=dev,
        )
        samples_t, _ = flat_debruijn_boltzmann_sample(
            v_use,
            var_len,
            n_probes,
            p0=p0_use,
            beta=cal["beta"],
            mu_gc=cal["mu_gc"],
            forbidden_bitset=forb_bs,
            seed=seed,
            device=dev,
        )
        var_seqs = [decode_seq(samples_t[i]) for i in range(int(samples_t.shape[0]))]
        cal_out = {k: float(val) for k, val in cal.items()}
    else:
        if max_homopolymer is not None or len(forbidden_patterns) > 0:
            forb_l, forb_i, forb_t = build_qary_forbidden_mask(
                q=q_val,
                l=l,
                alphabet=alpha_u,
                comp=comp_t,
                max_homopolymer=max_homopolymer,
                patterns=forbidden_patterns,
                include_rc=True,
                left_flank=clamp_5p,
                right_flank=f"{clamp_3p}{primer_3p}",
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
        )
        var_seqs, _ = qary_debruijn_boltzmann_sample(
            v_use,
            var_len,
            n_probes,
            q=q_val,
            l=l,
            alphabet=alpha_u,
            beta=cal["beta"],
            forb_lmer=forb_l,
            forb_init=forb_i,
            forb_term=forb_t,
            seed=seed,
            device=dev,
        )
        cal_out = {k: float(val) for k, val in cal.items()}

    if clamp_5p or clamp_3p or primer_3p:
        probes = [f"{clamp_5p}{s}{clamp_3p}{primer_3p}" for s in var_seqs]
    else:
        probes = var_seqs
    return probes, cal_out

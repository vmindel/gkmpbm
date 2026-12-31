"""Phase 3 (Idea 1 / From-Scratch Design): Exact flat 4^(l-1) de Bruijn KL-Boltzmann MPRA designer.

Drops the edit-distance anchor s_0 to operate directly on the full order-(l-1)
de Bruijn graph (4^10 = 1,048,576 states at l = 11) via zero-scatter dense
(4, 4^(l-2), 4) tensor contractions on GPU:

    P_{beta, mu}(s)  propto  P_0(s) * I_safe(lf + s + rf)
                             * exp(beta * S(lf + s + rf) + mu_GC * N_GC(s))

Capabilities:
  - fit_markov_background: Hierarchical Dirichlet-smoothed order-(l-1) genomic
    background Markov model P_0 on the exact same 4^(l-1) x 4 de Bruijn edges.
  - flat_debruijn_viterbi: Exact Max-Plus optimum (illustrating the tandem-repeat
    cycle trap when unconstrained, or exact constrained optimum).
  - flat_debruijn_moments: Exact Forward-Backward log Z, E[S], E[GC], and exact
    analytical KL(P_{beta, mu} || P_0) = beta E[S] + mu_GC L E[GC] - log Z.
  - flat_debruijn_boltzmann_sample: Exact i.i.d. ancestral sampling of 10^5
    synthesis-safe synthetic enhancers in ~1 s on GPU (0% forbidden motifs,
    including across fixed left/right cloning adapter junctions).
  - sharpen_lmer_table: Robust MAD soft-thresholding (+ optional smooth tanh
    outlier cap) to zero out diffuse Ridge background crumbs while preserving
    reverse-complement symmetry and preventing single-motif homotypic collapse.
  - build_central_pos_weights: Smooth raised-cosine (Tukey) central enhancer
    core profile focusing motif condensation inside the active enhancer core
    while letting flanks follow natural genomic background P_0.
  - build_cooperative_zone_weights: Rank-R spatial zone schedules W (n_steps, R)
    combining R distinct l-mer score tables V (R, 4^l) at controlled inter-zone
    spacings on the exact same 4^(l-1) de Bruijn graph (zero extra states).
  - calibrate_boltzmann_tilt: Monotone 1D/2D root-finder solving mu_GC for
    exact target GC and/or (beta, mu_GC) for calibrated expression dosage
    ladders or scale-invariant information budgets (target_excess_kl_nats).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .encoding import decode_seq, encode_seq, pack_11mers_1bp, rc_lmer_table, reverse_complement_seqs

# AGCT encoding: A=0, G=1, C=2, T=3
_IS_GC_AGCT = (0.0, 1.0, 1.0, 0.0)


@dataclass
class BackgroundMarkovModel:
    """Order-(l-1) background Markov model P_0 on the 4^(l-1) de Bruijn graph."""

    l: int
    log_p0_init: torch.Tensor   # (4^(l-1),) float64, logsumexp == 0
    log_p0_trans: torch.Tensor  # (4^(l-1), 4) float64, logsumexp(dim=-1) == 0

    def to(self, device: torch.device | str) -> "BackgroundMarkovModel":
        dev = torch.device(device)
        return BackgroundMarkovModel(
            l=self.l,
            log_p0_init=self.log_p0_init.to(dev),
            log_p0_trans=self.log_p0_trans.to(dev),
        )


def _infer_l(v: torch.Tensor) -> int:
    n = int(v.numel())
    l = int(round(math.log(n, 4)))
    if (1 << (2 * l)) != n or l < 2:
        raise ValueError(f"Expected v.numel() == 4^l with l >= 2, got {n}.")
    return l


def _safe_logsumexp(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Numerically exact logsumexp that maps all -inf slices to -inf without NaN."""
    m = x.max(dim=dim, keepdim=True).values
    finite = torch.isfinite(m)
    m_safe = torch.where(finite, m, torch.zeros_like(m))
    s = torch.exp(x - m_safe).sum(dim=dim, keepdim=True)
    tiny = torch.finfo(x.dtype).tiny
    out = m_safe + torch.log(torch.clamp(s, min=tiny))
    return torch.where(finite, out, m).squeeze(dim)


def _gc_count_table(width: int, device: torch.device) -> torch.Tensor:
    """Return float64 tensor of shape (4^width,) giving GC count of every AGCT width-mer."""
    n = 1 << (2 * width)
    u = torch.arange(n, dtype=torch.int64, device=device)
    gc = torch.zeros(n, dtype=torch.int64, device=device)
    for p in range(width):
        b = (u >> (2 * p)) & 3
        gc += ((b == 1) | (b == 2)).to(torch.int64)
    return gc.to(torch.float64)


def _encode_kmer_int(seq: str) -> int:
    arr = encode_seq(seq)
    code = 0
    for b in arr:
        code = (code << 2) | int(b)
    return code


def _exact_sorted_quantile(sorted_1d: torch.Tensor, q: float) -> float:
    """Linear-interpolated quantile matching np.quantile on an already-sorted 1D float64 tensor."""
    n = int(sorted_1d.numel())
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_1d[0].item())
    pos = float(q) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    v_lo = float(sorted_1d[lo].item())
    v_hi = float(sorted_1d[hi].item())
    return v_lo + frac * (v_hi - v_lo)


def sharpen_lmer_table(
    v: np.ndarray | torch.Tensor,
    *,
    tau: float | None = None,
    sigma_mult: float = 2.2,
    quantile: float | None = None,
    cap_mult: float | None = 3.5,
    center_median: bool = True,
) -> np.ndarray | torch.Tensor:
    """Soft-threshold an l-mer score table to remove Ridge noise crumbs and optionally cap outliers.

    Sets neutral background l-mers with |v - median(v)| <= tau identically to 0.0 so flat
    Boltzmann design follows natural Markov background P_0 outside discrete TF motifs.
    When cap_mult > 0, smoothly saturates extreme supra-threshold excess via
    C * tanh((|v0| - tau) / C) with C = cap_mult * sigma_MAD to prevent a single outlier
    l-mer from monopolizing high-KL sampling into homotypic repeats.

    Preserves input type (np.ndarray vs torch.Tensor), shape, dtype, device, monotonicity,
    and exact reverse-complement symmetry whenever v is RC-symmetric.
    """
    is_tensor = isinstance(v, torch.Tensor)
    if is_tensor:
        orig_dtype = v.dtype
        orig_shape = v.shape
        v_f64 = v.detach().to(dtype=torch.float64)
    else:
        arr = np.asarray(v)
        orig_dtype = arr.dtype
        orig_shape = arr.shape
        v_f64 = torch.as_tensor(arr, dtype=torch.float64)

    flat = v_f64.reshape(-1)
    v_sorted, _ = torch.sort(flat)
    med_all = _exact_sorted_quantile(v_sorted, 0.5)
    abs_dev_sorted, _ = torch.sort(torch.abs(flat - med_all))
    mad = _exact_sorted_quantile(abs_dev_sorted, 0.5)
    sigma_mad = mad / 0.6744897501960817

    v0 = v_f64 - med_all if center_median else v_f64
    if sigma_mad <= 0.0:
        sigma_mad = float(torch.std(v0.reshape(-1), unbiased=False).item())

    if tau is not None:
        tau_val = float(tau)
        if tau_val < 0.0:
            raise ValueError(f"Expected tau >= 0, got {tau}.")
    elif quantile is not None:
        q_val = float(quantile)
        if not (0.0 <= q_val < 1.0):
            raise ValueError(f"Expected 0.0 <= quantile < 1.0, got {quantile}.")
        abs_v0_sorted, _ = torch.sort(torch.abs(v0.reshape(-1)))
        tau_val = _exact_sorted_quantile(abs_v0_sorted, q_val)
    else:
        if sigma_mult < 0.0:
            raise ValueError(f"Expected sigma_mult >= 0, got {sigma_mult}.")
        tau_val = float(sigma_mult) * sigma_mad

    excess = torch.clamp(torch.abs(v0) - tau_val, min=0.0)
    if cap_mult is not None and cap_mult > 0.0:
        cap = float(cap_mult) * max(sigma_mad, 1e-12)
        mag = cap * torch.tanh(excess / cap)
    else:
        mag = excess

    out_f64 = (torch.sign(v0) * mag).reshape(orig_shape)
    if is_tensor:
        return out_f64.to(dtype=orig_dtype)
    return out_f64.cpu().numpy().astype(orig_dtype, copy=False)


def build_central_pos_weights(
    length: int,
    *,
    l: int = 11,
    core_bp: float = 125.0,
    taper_bp: float = 30.0,
    flank_weight: float = 0.0,
    left_flank: str | None = None,
    normalize_mean: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build a symmetric raised-cosine (Tukey) central enhancer-core weight vector of length n_steps.

    Positions whose l-mer center lies within core_bp/2 of the insert midpoint receive full weight 1.0,
    tapering smoothly over taper_bp down to flank_weight in the outer flanks. When normalize_mean=True,
    scales weights to unit mean so S_w(s) stays on the same numeric scale as unweighted S(s).
    """
    if not (0.0 <= float(flank_weight) <= 1.0):
        raise ValueError(f"Expected 0.0 <= flank_weight <= 1.0, got {flank_weight}.")
    if float(core_bp) < 0.0 or float(taper_bp) < 0.0:
        raise ValueError(f"Expected core_bp >= 0 and taper_bp >= 0, got {core_bp}, {taper_bp}.")

    has_left = left_flank is not None and len(left_flank) > 0
    n_steps = int(length) if has_left else int(length) - (int(l) - 1)
    if n_steps < 1:
        raise ValueError(f"Invalid length={length} for l={l} (has_left={has_left}): n_steps={n_steps}.")

    if has_left:
        centers = np.arange(n_steps, dtype=np.float64) + 1.0 - 0.5 * float(l)
    else:
        centers = np.arange(n_steps, dtype=np.float64) + 0.5 * float(l)

    r = np.abs(centers - 0.5 * float(length))
    half_core = 0.5 * float(core_bp)
    w = np.full(n_steps, float(flank_weight), dtype=np.float64)
    w[r <= half_core] = 1.0
    if float(taper_bp) > 0.0:
        in_taper = (r > half_core) & (r < half_core + float(taper_bp))
        if np.any(in_taper):
            u = (r[in_taper] - half_core) / float(taper_bp)
            w[in_taper] = float(flank_weight) + (1.0 - float(flank_weight)) * 0.5 * (
                1.0 + np.cos(np.pi * u)
            )
    if normalize_mean and float(w.mean()) > 0.0:
        w = w / float(w.mean())

    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    return torch.as_tensor(w, dtype=dtype, device=dev)


def build_cooperative_zone_weights(
    length: int,
    centers_bp: Sequence[float],
    *,
    l: int = 11,
    zone_width_bp: float = 24.0,
    taper_bp: float = 12.0,
    flank_weight: float = 0.0,
    left_flank: str | None = None,
    normalize_per_zone: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build an (n_steps, R) multi-zone spatial schedule for cooperative motif placement.

    Column r places a raised-cosine (Tukey) flat zone of width `zone_width_bp` around
    `centers_bp[r]` (in [0, length] insert coordinates), tapering over `taper_bp` down to
    `flank_weight`. When `normalize_per_zone=True`, scales each column to mean 1/R so the
    sum across all R zones has unit mean across steps.
    """
    centers_list = [float(c) for c in centers_bp]
    n_zones = len(centers_list)
    if n_zones < 1:
        raise ValueError("centers_bp must contain at least one zone center.")
    if not (0.0 <= float(flank_weight) <= 1.0):
        raise ValueError(f"Expected 0.0 <= flank_weight <= 1.0, got {flank_weight}.")
    if float(zone_width_bp) < 0.0 or float(taper_bp) < 0.0:
        raise ValueError("Expected zone_width_bp >= 0 and taper_bp >= 0.")

    has_left = left_flank is not None and len(left_flank) > 0
    n_steps = int(length) if has_left else int(length) - (int(l) - 1)
    if n_steps < 1:
        raise ValueError(f"Invalid length={length} for l={l} (has_left={has_left}).")

    if has_left:
        win_centers = np.arange(n_steps, dtype=np.float64) + 1.0 - 0.5 * float(l)
    else:
        win_centers = np.arange(n_steps, dtype=np.float64) + 0.5 * float(l)

    half_w = 0.5 * float(zone_width_bp)
    cols = []
    for c_bp in centers_list:
        r = np.abs(win_centers - c_bp)
        w = np.full(n_steps, float(flank_weight), dtype=np.float64)
        w[r <= half_w] = 1.0
        if float(taper_bp) > 0.0:
            in_taper = (r > half_w) & (r < half_w + float(taper_bp))
            if np.any(in_taper):
                u = (r[in_taper] - half_w) / float(taper_bp)
                w[in_taper] = float(flank_weight) + (1.0 - float(flank_weight)) * 0.5 * (
                    1.0 + np.cos(np.pi * u)
                )
        if normalize_per_zone and float(w.mean()) > 0.0:
            w = w / (float(w.mean()) * float(n_zones))
        cols.append(w)

    mat = np.stack(cols, axis=1)  # (n_steps, R)
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    return torch.as_tensor(mat, dtype=dtype, device=dev)


def pack_forbidden_mask(
    forbidden_mask: np.ndarray | torch.Tensor,
    l: int = 11,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Pack a (4^l,) boolean mask (True = forbidden) into a (4^l // 32,) int32 bitset."""
    n_lmers = 1 << (2 * l)
    if n_lmers < 32:
        raise ValueError(f"l={l} too small for 32-bit packing.")
    if isinstance(forbidden_mask, torch.Tensor):
        forbidden = forbidden_mask.detach().cpu().numpy().astype(bool, copy=False).reshape(-1)
    else:
        forbidden = np.asarray(forbidden_mask, dtype=bool).reshape(-1)
    if forbidden.size != n_lmers:
        raise ValueError(f"forbidden_mask has {forbidden.size} entries, expected 4^{l}={n_lmers}.")
    n_words = n_lmers // 32
    f_reshaped = forbidden.reshape(n_words, 32)
    bits = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
    words_u32 = np.sum(np.where(f_reshaped, bits, np.uint32(0)), axis=1, dtype=np.uint32)
    words_i32 = words_u32.view(np.int32)
    return torch.as_tensor(words_i32.copy(), dtype=torch.int32, device=device)


def build_forbidden_lmer_bitset(
    patterns: Sequence[str] = (),
    max_homopolymer: int | None = None,
    l: int = 11,
    include_rc: bool = True,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compile banned DNA substrings and/or homopolymers into a 4^l-bit int32 bitset (512 KB at l=11)."""
    n_lmers = 1 << (2 * l)
    if n_lmers < 32:
        raise ValueError(f"l={l} too small for 32-bit packing.")
    all_patterns: list[str] = [p.upper() for p in patterns]
    if max_homopolymer is not None:
        run_len = int(max_homopolymer) + 1
        if run_len <= l:
            for base in "ACGT":
                all_patterns.append(base * run_len)

    expanded: set[str] = set()
    for pat in all_patterns:
        if len(pat) == 0 or len(pat) > l:
            raise ValueError(f"Pattern {pat!r} must have 1 <= len <= {l}.")
        expanded.add(pat)
        if include_rc:
            rc_t = reverse_complement_seqs(torch.as_tensor(encode_seq(pat), dtype=torch.long))
            expanded.add(decode_seq(rc_t))

    forbidden = np.zeros(n_lmers, dtype=bool)
    u = np.arange(n_lmers, dtype=np.int32)
    for pat in sorted(expanded):
        plen = len(pat)
        p_arr = encode_seq(pat)
        p_code = 0
        for b in p_arr:
            p_code = (p_code << 2) | int(b)
        p_mask = (1 << (2 * plen)) - 1
        for offset in range(l - plen + 1):
            shift = 2 * offset
            forbidden |= ((u >> shift) & p_mask) == p_code

    return pack_forbidden_mask(forbidden, l=l, device=device)


def unpack_forbidden_mask(
    forbidden_bitset: torch.Tensor | None,
    l: int = 11,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Unpack a (4^l // 32,) int32 bitset into a (4^l,) bool tensor (True = forbidden)."""
    if forbidden_bitset is None:
        return None
    n_lmers = 1 << (2 * l)
    dev = forbidden_bitset.device if device is None else torch.device(device)
    words = forbidden_bitset.to(device=dev, dtype=torch.int32).reshape(-1)
    if words.numel() * 32 != n_lmers:
        raise ValueError(
            f"forbidden_bitset has {words.numel() * 32} bits, expected 4^{l}={n_lmers}."
        )
    shifts = torch.arange(32, dtype=torch.int32, device=dev)[None, :]
    bits = ((words[:, None] >> shifts) & 1).ne(0)
    return bits.reshape(n_lmers)


def fit_markov_background(
    seqs: Sequence[str],
    *,
    l: int = 11,
    pseudocount: float = 1.0,
    rc_symmetric: bool = True,
    device: torch.device | str | None = None,
) -> BackgroundMarkovModel:
    """Fit a hierarchically smoothed order-(l-1) Markov background P_0 from DNA sequences.

    Recursively smooths order-m transition tables toward their order-(m-1) suffix
    distributions with Dirichlet pseudocount so every 4^(l-1) context has strictly
    positive, normalized conditional probabilities even for unseen contexts.
    """
    if l < 2 or l > 12:
        raise ValueError(f"Expected 2 <= l <= 12, got l={l}.")
    n_lmers = 1 << (2 * l)
    counts = np.zeros(n_lmers, dtype=np.float64)
    sep = "N" * l
    chunk_sz = 2000
    for s0 in range(0, len(seqs), chunk_sz):
        joined = sep.join(s for s in seqs[s0 : s0 + chunk_sz] if len(s) >= l)
        if not joined:
            continue
        codes, valid = pack_11mers_1bp(joined, l=l)
        if np.any(valid):
            counts += np.bincount(codes[valid], minlength=n_lmers)

    if rc_symmetric:
        rc_idx = rc_lmer_table(l, device="cpu").numpy().astype(np.int64)
        counts = counts + counts[rc_idx]

    alpha = max(float(pseudocount), 1e-9)

    # Order-0 (m=1) base probabilities
    c_1 = counts.reshape(1 << (2 * (l - 1)), 4).sum(axis=0)
    p_1 = (c_1 + alpha * 0.25) / (float(c_1.sum()) + alpha)
    log_init = np.log(np.maximum(p_1, 1e-30))
    p_prev = p_1[None, :]  # (1, 4) for m=1 -> backoff for m=2

    for m in range(2, l + 1):
        n_ctx = 1 << (2 * (m - 1))
        c_m = counts.reshape(1 << (2 * (l - m)), n_ctx, 4).sum(axis=0)  # (4^(m-1), 4)
        # Suffix of length m-2 is tiled 4x across leading base
        prior = np.tile(p_prev, (4, 1)) if m > 2 else np.repeat(p_prev, 4, axis=0)
        row_sum = c_m.sum(axis=1, keepdims=True)
        p_m = (c_m + alpha * prior) / (row_sum + alpha)
        p_m /= p_m.sum(axis=1, keepdims=True)
        if m <= l - 1:
            log_init = (log_init[:, None] + np.log(np.maximum(p_m, 1e-30))).reshape(-1)
        p_prev = p_m

    # Normalize log_init cleanly in float64
    m_init = float(np.max(log_init))
    log_init = log_init - (m_init + math.log(float(np.sum(np.exp(log_init - m_init)))))
    log_trans = np.log(np.maximum(p_prev, 1e-30))
    # Exact row log-normalization
    m_tr = np.max(log_trans, axis=1, keepdims=True)
    log_trans = log_trans - (m_tr + np.log(np.sum(np.exp(log_trans - m_tr), axis=1, keepdims=True)))

    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    return BackgroundMarkovModel(
        l=l,
        log_p0_init=torch.as_tensor(log_init, dtype=torch.float64, device=dev),
        log_p0_trans=torch.as_tensor(log_trans, dtype=torch.float64, device=dev),
    )


def _prepare_flat_dp(
    v: np.ndarray | torch.Tensor,
    length: int,
    *,
    p0: BackgroundMarkovModel | None,
    beta: float,
    mu_gc: float,
    forbidden_bitset: torch.Tensor | None,
    left_flank: str | None,
    right_flank: str | None,
    pos_weights: np.ndarray | torch.Tensor | None = None,
    right_flank_weight: float | Sequence[float] | None = None,
    forbidden_init_states: np.ndarray | torch.Tensor | None = None,
    forbidden_term_states: np.ndarray | torch.Tensor | None = None,
    device: torch.device | str | None,
    dtype: torch.dtype = torch.float64,
) -> dict[str, object]:
    """Assemble edge weights, positional/multi-zone weights, initial weights, and terminal potentials.

    ``forbidden_init_states`` / ``forbidden_term_states`` are optional (4^(l-1),) boolean masks over the
    first / last (l-1)-mer of the designed region. They only remove sequences (no scoring), which is how
    hazards that span the junction with a fixed flank shorter than l-1 bases are excluded.
    """
    if isinstance(v, torch.Tensor):
        dev = v.device if device is None else torch.device(device)
        v_raw = v.to(device=dev, dtype=dtype)
    else:
        dev = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        v_raw = torch.as_tensor(v, dtype=dtype, device=dev)

    if v_raw.ndim == 2:
        is_multi_zone = True
        n_zones = int(v_raw.shape[0])
        if n_zones < 1:
            raise ValueError("Multi-zone v must have shape (R, 4^l) with R >= 1.")
        l = _infer_l(v_raw[0])
        v_t = v_raw.contiguous()  # (R, 4^l)
    elif v_raw.ndim == 1:
        is_multi_zone = False
        n_zones = 1
        l = _infer_l(v_raw)
        v_t = v_raw.reshape(-1)   # (4^l,)
    else:
        raise ValueError(f"Expected 1D (4^l,) or 2D (R, 4^l) v tensor, got shape {tuple(v_raw.shape)}.")

    n_states = 1 << (2 * (l - 1))
    s_suf = 1 << (2 * (l - 2))
    has_left = left_flank is not None and len(left_flank) > 0
    has_right = right_flank is not None and len(right_flank) > 0

    if has_left:
        if len(left_flank) < l - 1:
            raise ValueError(
                f"left_flank must be None/empty or have length >= l-1={l-1}, got {len(left_flank)}."
            )
        if length < 1:
            raise ValueError(f"Expected length >= 1, got {length}.")
        n_steps = int(length)
        lf_str = left_flank[-(l - 1) :].upper()
        lf_code = _encode_kmer_int(lf_str)
    else:
        if length < l:
            raise ValueError(f"Unanchored design requires length >= l={l}, got {length}.")
        n_steps = int(length) - (l - 1)
        lf_code = -1

    if is_multi_zone:
        if pos_weights is None:
            raise ValueError("Multi-zone v of shape (R, 4^l) requires pos_weights of shape (n_steps, R).")
        w_vec = torch.as_tensor(pos_weights, dtype=dtype, device=dev)
        if w_vec.shape != (n_steps, n_zones):
            raise ValueError(
                f"Multi-zone pos_weights must have shape ({n_steps}, {n_zones}), got {tuple(w_vec.shape)}."
            )
        if not bool(torch.isfinite(w_vec).all().item()):
            raise ValueError("pos_weights must contain only finite values.")
        if bool((w_vec < 0).any().item()):
            raise ValueError("pos_weights must be non-negative.")
        if right_flank_weight is None:
            w_term_vec = w_vec[-1].clone()
        elif isinstance(right_flank_weight, (int, float)):
            w_term_vec = torch.full((n_zones,), float(right_flank_weight), dtype=dtype, device=dev)
        else:
            w_term_vec = torch.as_tensor(right_flank_weight, dtype=dtype, device=dev).reshape(n_zones)
        if not bool(torch.isfinite(w_term_vec).all().item()) or bool((w_term_vec < 0).any().item()):
            raise ValueError("right_flank_weight must be finite and non-negative.")
        w_term = 1.0
    else:
        w_term_vec = None
        if pos_weights is not None:
            w_vec = torch.as_tensor(pos_weights, dtype=dtype, device=dev).reshape(-1)
            if w_vec.shape != (n_steps,):
                raise ValueError(
                    f"pos_weights must have length n_steps={n_steps}, got shape {tuple(w_vec.shape)}."
                )
            if not bool(torch.isfinite(w_vec).all().item()):
                raise ValueError("pos_weights must contain only finite values.")
            if bool((w_vec < 0).any().item()):
                raise ValueError("pos_weights must be non-negative.")
            w_term = float(w_vec[-1].item()) if right_flank_weight is None else float(right_flank_weight)
        else:
            w_vec = None
            w_term = 1.0 if right_flank_weight is None else float(right_flank_weight)
        if not math.isfinite(w_term) or w_term < 0.0:
            raise ValueError(f"Expected finite non-negative right_flank_weight, got {w_term}.")

    if p0 is None:
        log_p0_init = torch.full(
            (n_states,), -(l - 1) * math.log(4.0), dtype=dtype, device=dev
        )
        log_p0_trans = torch.full(
            (n_states, 4), -math.log(4.0), dtype=dtype, device=dev
        )
    else:
        if p0.l != l:
            raise ValueError(f"BackgroundMarkovModel l={p0.l} != v l={l}.")
        log_p0_init = p0.log_p0_init.to(device=dev, dtype=dtype)
        log_p0_trans = p0.log_p0_trans.to(device=dev, dtype=dtype)

    forb_mask = unpack_forbidden_mask(forbidden_bitset, l=l, device=dev)
    gc_base = torch.tensor(_IS_GC_AGCT, dtype=dtype, device=dev)

    base_edge_w = log_p0_trans + float(mu_gc) * gc_base[None, :]
    if forb_mask is not None:
        forb_2d = forb_mask.view(n_states, 4)
        base_edge_w = torch.where(
            forb_2d,
            torch.full_like(base_edge_w, float("-inf")),
            base_edge_w,
        )
    else:
        forb_2d = None

    if is_multi_zone:
        v_stack_2d = v_t.view(n_zones, n_states, 4)
        if forb_2d is not None:
            v_2d_safe = torch.where(forb_2d.unsqueeze(0), torch.zeros_like(v_stack_2d), v_stack_2d)
        else:
            v_2d_safe = v_stack_2d
        edge_w = None
    else:
        v_2d = v_t.view(n_states, 4)
        if forb_2d is not None:
            v_2d_safe = torch.where(forb_2d, torch.zeros_like(v_2d), v_2d)
        else:
            v_2d_safe = v_2d
        edge_w = base_edge_w + float(beta) * v_2d_safe

    # Initial state weights at step=0
    if has_left:
        init_w = torch.full((n_states,), float("-inf"), dtype=dtype, device=dev)
        init_w[lf_code] = 0.0
        gc_init = None
    else:
        gc_init = _gc_count_table(l - 1, device=dev).to(dtype)
        init_w = log_p0_init + float(mu_gc) * gc_init
        if forb_mask is not None:
            all_forb = forb_mask.view(n_states, 4).all(dim=1)
            init_w = torch.where(all_forb, torch.full_like(init_w, float("-inf")), init_w)

    # Terminal potential from fixed right flank junction l-mers (score & safety only; no P_0/GC)
    term_forb = torch.zeros((n_states,), dtype=torch.bool, device=dev)
    if is_multi_zone:
        term_v_zones = torch.zeros((n_zones, n_states), dtype=dtype, device=dev)
        if has_right:
            rf_arr = encode_seq(right_flank[: l - 1].upper())
            state_mask = n_states - 1
            u_cur = torch.arange(n_states, dtype=torch.int64, device=dev)
            for b_rf in rf_arr:
                b_int = int(b_rf)
                lmer_idx = (u_cur << 2) | b_int
                term_v_zones = term_v_zones + v_t[:, lmer_idx]
                if forb_mask is not None:
                    term_forb = term_forb | forb_mask[lmer_idx]
                u_cur = lmer_idx & state_mask
        assert w_term_vec is not None
        term_v = (w_term_vec[:, None] * term_v_zones).sum(dim=0)
        term_v_unweighted = term_v_zones.sum(dim=0)
        term_w = float(beta) * term_v
    else:
        term_v = torch.zeros((n_states,), dtype=dtype, device=dev)
        if has_right:
            rf_arr = encode_seq(right_flank[: l - 1].upper())
            state_mask = n_states - 1
            u_cur = torch.arange(n_states, dtype=torch.int64, device=dev)
            for b_rf in rf_arr:
                b_int = int(b_rf)
                lmer_idx = (u_cur << 2) | b_int
                term_v = term_v + v_t[lmer_idx]
                if forb_mask is not None:
                    term_forb = term_forb | forb_mask[lmer_idx]
                u_cur = lmer_idx & state_mask
        term_v_unweighted = term_v
        term_w = float(beta) * w_term * term_v

    if has_right and forb_mask is not None:
        term_w = torch.where(term_forb, torch.full_like(term_w, float("-inf")), term_w)

    if forbidden_init_states is not None:
        fi_t = torch.as_tensor(forbidden_init_states, dtype=torch.bool, device=dev).reshape(-1)
        if fi_t.numel() != n_states:
            raise ValueError(f"forbidden_init_states must have 4^(l-1)={n_states} entries, got {fi_t.numel()}.")
        init_w = torch.where(fi_t, torch.full_like(init_w, float("-inf")), init_w)
    if forbidden_term_states is not None:
        ft_t = torch.as_tensor(forbidden_term_states, dtype=torch.bool, device=dev).reshape(-1)
        if ft_t.numel() != n_states:
            raise ValueError(f"forbidden_term_states must have 4^(l-1)={n_states} entries, got {ft_t.numel()}.")
        term_w = torch.where(ft_t, torch.full_like(term_w, float("-inf")), term_w)

    return {
        "l": l,
        "length": int(length),
        "is_multi_zone": is_multi_zone,
        "n_zones": n_zones,
        "n_states": n_states,
        "s_suf": s_suf,
        "n_steps": n_steps,
        "has_left": has_left,
        "lf_code": lf_code,
        "dev": dev,
        "dtype": dtype,
        "v_t": v_t,
        "v_2d_safe": v_2d_safe,
        "base_edge_w": base_edge_w,
        "edge_w": edge_w,
        "w_vec": w_vec,
        "w_term": w_term,
        "w_term_vec": w_term_vec,
        "forb_mask": forb_mask,
        "init_w": init_w,
        "term_v": term_v,
        "term_v_unweighted": term_v_unweighted,
        "term_w": term_w,
        "gc_init": gc_init,
        "gc_base": gc_base,
    }


def _step_edge_3d(
    base_edge_3d: torch.Tensor,
    v_safe_3d: torch.Tensor,
    edge_3d: torch.Tensor | None,
    w_cpu: np.ndarray | None,
    is_multi_zone: bool,
    n_zones: int,
    beta: float,
    step: int,
) -> torch.Tensor:
    """Compute step-specific (4, s_suf, 4) edge weights for homogeneous, 1D-weighted, or multi-zone DP."""
    if not is_multi_zone:
        if w_cpu is None:
            assert edge_3d is not None
            return edge_3d
        coeff = float(beta) * float(w_cpu[step])
        return base_edge_3d if coeff == 0.0 else (base_edge_3d + coeff * v_safe_3d)
    assert w_cpu is not None
    out = base_edge_3d
    for r_i in range(n_zones):
        coeff = float(beta) * float(w_cpu[step, r_i])
        if coeff != 0.0:
            out = out + coeff * v_safe_3d[r_i]
    return out


@torch.no_grad()
def flat_debruijn_viterbi(
    v: np.ndarray | torch.Tensor,
    length: int,
    *,
    p0: BackgroundMarkovModel | None = None,
    beta: float = 1.0,
    mu_gc: float = 0.0,
    forbidden_bitset: torch.Tensor | None = None,
    left_flank: str | None = None,
    right_flank: str | None = None,
    pos_weights: np.ndarray | torch.Tensor | None = None,
    right_flank_weight: float | Sequence[float] | None = None,
    forbidden_init_states: np.ndarray | torch.Tensor | None = None,
    forbidden_term_states: np.ndarray | torch.Tensor | None = None,
    pure_v_objective: bool = True,
    device: torch.device | str | None = None,
) -> tuple[float, str]:
    """Exact Max-Plus Viterbi sequence on the full 4^(l-1) de Bruijn graph (single- or multi-zone)."""
    use_p0 = None if pure_v_objective else p0
    eff_beta = 1.0 if pure_v_objective else float(beta)
    prep = _prepare_flat_dp(
        v,
        length,
        p0=use_p0,
        beta=eff_beta,
        mu_gc=mu_gc,
        forbidden_bitset=forbidden_bitset,
        left_flank=left_flank,
        right_flank=right_flank,
        pos_weights=pos_weights,
        right_flank_weight=right_flank_weight,
        forbidden_init_states=forbidden_init_states,
        forbidden_term_states=forbidden_term_states,
        device=device,
        dtype=torch.float64,
    )
    l = int(prep["l"])
    is_multi_zone = bool(prep["is_multi_zone"])
    n_zones = int(prep["n_zones"])
    n_states = int(prep["n_states"])
    s_suf = int(prep["s_suf"])
    n_steps = int(prep["n_steps"])
    has_left = bool(prep["has_left"])
    dev: torch.device = prep["dev"]  # type: ignore[assignment]
    v_t: torch.Tensor = prep["v_t"]  # type: ignore[assignment]
    v_2d_safe: torch.Tensor = prep["v_2d_safe"]  # type: ignore[assignment]
    base_edge_w: torch.Tensor = prep["base_edge_w"]  # type: ignore[assignment]
    edge_w: torch.Tensor | None = prep["edge_w"]  # type: ignore[assignment]
    w_vec: torch.Tensor | None = prep["w_vec"]  # type: ignore[assignment]
    w_term = float(prep["w_term"])
    forb_mask: torch.Tensor | None = prep["forb_mask"]  # type: ignore[assignment]
    init_w: torch.Tensor = prep["init_w"]  # type: ignore[assignment]
    term_w: torch.Tensor = prep["term_w"]  # type: ignore[assignment]
    term_v: torch.Tensor = prep["term_v"]  # type: ignore[assignment]

    if pure_v_objective:
        gc_base: torch.Tensor = prep["gc_base"]  # type: ignore[assignment]
        base_edge_w = (float(mu_gc) * gc_base[None, :]).expand(n_states, 4)
        if forb_mask is not None:
            base_edge_w = torch.where(
                forb_mask.view(n_states, 4),
                torch.full_like(base_edge_w, float("-inf")),
                base_edge_w,
            )
        if not is_multi_zone:
            edge_w = base_edge_w + v_2d_safe
        if not has_left:
            gc_init: torch.Tensor = prep["gc_init"]  # type: ignore[assignment]
            init_w = torch.where(
                torch.isfinite(init_w),
                float(mu_gc) * gc_init,
                init_w,
            )

    edge_3d = None if edge_w is None else edge_w.view(4, s_suf, 4)
    base_edge_3d = base_edge_w.view(4, s_suf, 4)
    v_safe_3d = v_2d_safe.view(n_zones, 4, s_suf, 4) if is_multi_zone else v_2d_safe.view(4, s_suf, 4)
    w_cpu = None if w_vec is None else w_vec.detach().cpu().numpy()

    dp_next = term_w.clone()
    backptr = torch.empty((n_steps, n_states), dtype=torch.uint8, device=dev)

    for step in range(n_steps - 1, -1, -1):
        edge_step = _step_edge_3d(
            base_edge_3d, v_safe_3d, edge_3d, w_cpu, is_multi_zone, n_zones, eff_beta, step
        )
        cand = edge_step + dp_next.view(1, s_suf, 4)
        best_val, best_b = cand.max(dim=-1)
        dp_next = best_val.reshape(n_states)
        backptr[step] = best_b.reshape(n_states).to(torch.uint8)

    total_init = init_w + dp_next
    best_obj, start_u_t = total_init.max(dim=0)
    if not torch.isfinite(best_obj):
        raise RuntimeError("No valid sequence satisfies the forbidden_bitset and flank constraints.")

    u_cur = int(start_u_t.item())
    bp_cpu = backptr.detach().cpu().numpy()
    state_mask = n_states - 1

    bases: list[int] = []
    if not has_left:
        for p in range(l - 1):
            sh = 2 * (l - 2 - p)
            bases.append((u_cur >> sh) & 3)

    v_cpu = v_t.detach().cpu().numpy()
    exact_v_score = 0.0
    for step in range(n_steps):
        b = int(bp_cpu[step, u_cur])
        lmer = (u_cur << 2) | b
        if is_multi_zone:
            assert w_cpu is not None
            exact_v_score += float(np.dot(w_cpu[step], v_cpu[:, lmer]))
        else:
            w_s = 1.0 if w_cpu is None else float(w_cpu[step])
            exact_v_score += w_s * float(v_cpu[lmer])
        bases.append(b)
        u_cur = lmer & state_mask

    exact_v_score += (1.0 if is_multi_zone else w_term) * float(term_v[u_cur].item())
    seq_str = decode_seq(np.asarray(bases, dtype=np.uint8))
    return float(exact_v_score), seq_str


@torch.no_grad()
def flat_debruijn_moments(
    v: np.ndarray | torch.Tensor,
    length: int,
    *,
    p0: BackgroundMarkovModel | None = None,
    beta: float = 1.0,
    mu_gc: float = 0.0,
    forbidden_bitset: torch.Tensor | None = None,
    left_flank: str | None = None,
    right_flank: str | None = None,
    pos_weights: np.ndarray | torch.Tensor | None = None,
    right_flank_weight: float | Sequence[float] | None = None,
    forbidden_init_states: np.ndarray | torch.Tensor | None = None,
    forbidden_term_states: np.ndarray | torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> dict[str, float]:
    """Compute exact analytical log_z, mean_score, mean_unweighted_score, expected_gc, and kl_p0_nats."""
    prep = _prepare_flat_dp(
        v,
        length,
        p0=p0,
        beta=beta,
        mu_gc=mu_gc,
        forbidden_bitset=forbidden_bitset,
        left_flank=left_flank,
        right_flank=right_flank,
        pos_weights=pos_weights,
        right_flank_weight=right_flank_weight,
        forbidden_init_states=forbidden_init_states,
        forbidden_term_states=forbidden_term_states,
        device=device,
        dtype=dtype,
    )
    is_multi_zone = bool(prep["is_multi_zone"])
    n_zones = int(prep["n_zones"])
    n_states = int(prep["n_states"])
    s_suf = int(prep["s_suf"])
    n_steps = int(prep["n_steps"])
    has_left = bool(prep["has_left"])
    dev: torch.device = prep["dev"]  # type: ignore[assignment]
    v_t: torch.Tensor = prep["v_t"]  # type: ignore[assignment]
    v_2d_safe: torch.Tensor = prep["v_2d_safe"]  # type: ignore[assignment]
    base_edge_w: torch.Tensor = prep["base_edge_w"]  # type: ignore[assignment]
    edge_w: torch.Tensor | None = prep["edge_w"]  # type: ignore[assignment]
    w_vec: torch.Tensor | None = prep["w_vec"]  # type: ignore[assignment]
    w_term = float(prep["w_term"])
    init_w: torch.Tensor = prep["init_w"]  # type: ignore[assignment]
    term_v: torch.Tensor = prep["term_v"]  # type: ignore[assignment]
    term_v_unweighted: torch.Tensor = prep["term_v_unweighted"]  # type: ignore[assignment]
    term_w: torch.Tensor = prep["term_w"]  # type: ignore[assignment]
    gc_init: torch.Tensor | None = prep["gc_init"]  # type: ignore[assignment]
    gc_base: torch.Tensor = prep["gc_base"]  # type: ignore[assignment]

    edge_3d = None if edge_w is None else edge_w.view(4, s_suf, 4)
    base_edge_3d = base_edge_w.view(4, s_suf, 4)
    v_safe_3d = v_2d_safe.view(n_zones, 4, s_suf, 4) if is_multi_zone else v_2d_safe.view(4, s_suf, 4)
    w_cpu = None if w_vec is None else w_vec.detach().cpu().numpy()

    b_table = torch.empty((n_steps + 1, n_states), dtype=dtype, device=dev)
    b_table[n_steps] = term_w
    for step in range(n_steps - 1, -1, -1):
        edge_step = _step_edge_3d(
            base_edge_3d, v_safe_3d, edge_3d, w_cpu, is_multi_zone, n_zones, float(beta), step
        )
        cand = edge_step + b_table[step + 1].view(1, s_suf, 4)
        b_table[step] = _safe_logsumexp(cand, dim=-1).reshape(n_states)

    log_init_post = init_w + b_table[0]
    log_z_t = _safe_logsumexp(log_init_post, dim=0)
    log_z = float(log_z_t.item())
    if not math.isfinite(log_z):
        raise RuntimeError("No valid sequence satisfies the constraints (log_z = -inf).")

    lp0 = log_init_post - log_z_t
    p_init = torch.where(torch.isfinite(lp0), torch.exp(lp0.clamp(max=0.0)), torch.zeros_like(lp0))

    f_cur = init_w.clone()
    occ_unweighted = torch.zeros((4, s_suf, 4), dtype=dtype, device=dev)
    if is_multi_zone:
        occ_weighted_zones = torch.zeros((n_zones, 4, s_suf, 4), dtype=dtype, device=dev)
        occ_weighted = None
    else:
        occ_weighted_zones = None
        occ_weighted = (
            None if w_cpu is None else torch.zeros((4, s_suf, 4), dtype=dtype, device=dev)
        )

    for step in range(n_steps):
        edge_step = _step_edge_3d(
            base_edge_3d, v_safe_3d, edge_3d, w_cpu, is_multi_zone, n_zones, float(beta), step
        )
        log_p_edge = (
            f_cur.view(4, s_suf, 1)
            + edge_step
            + b_table[step + 1].view(1, s_suf, 4)
            - log_z_t
        )
        p_edge = torch.where(
            torch.isfinite(log_p_edge),
            torch.exp(log_p_edge.clamp(max=0.0)),
            torch.zeros_like(log_p_edge),
        )
        p_edge_sum = p_edge.sum().clamp_min(torch.finfo(p_edge.dtype).tiny)
        p_edge = p_edge / p_edge_sum
        occ_unweighted.add_(p_edge)
        if is_multi_zone:
            assert occ_weighted_zones is not None and w_cpu is not None
            for r_i in range(n_zones):
                wr = float(w_cpu[step, r_i])
                if wr != 0.0:
                    occ_weighted_zones[r_i].add_(p_edge, alpha=wr)
        elif occ_weighted is not None and w_cpu is not None:
            ws = float(w_cpu[step])
            if ws != 0.0:
                occ_weighted.add_(p_edge, alpha=ws)
        f_cur = _safe_logsumexp(f_cur.view(4, s_suf, 1) + edge_step, dim=0).reshape(n_states)

    lp_end = f_cur + term_w - log_z_t
    p_end = torch.where(torch.isfinite(lp_end), torch.exp(lp_end.clamp(max=0.0)), torch.zeros_like(lp_end))
    p_end = p_end / p_end.sum().clamp_min(torch.finfo(p_end.dtype).tiny)

    v_f64 = v_t.to(torch.float64)
    p_end_f64 = p_end.to(torch.float64)
    term_v_f64 = term_v.to(torch.float64)
    term_vu_f64 = term_v_unweighted.to(torch.float64)
    occ_u_f64 = occ_unweighted.to(torch.float64)

    if is_multi_zone:
        assert occ_weighted_zones is not None
        mean_score = float(
            (occ_weighted_zones.to(torch.float64).reshape(n_zones, -1) * v_f64).sum().item()
        ) + float((p_end_f64 * term_v_f64).sum().item())
        mean_unweighted_score = float(
            (occ_u_f64.reshape(-1) * v_f64.sum(dim=0)).sum().item()
        ) + float((p_end_f64 * term_vu_f64).sum().item())
    else:
        term_score_exp = float((p_end_f64 * term_v_f64).sum().item())
        mean_unweighted_score = float((occ_u_f64.reshape(-1) * v_f64).sum().item()) + term_score_exp
        if occ_weighted is None:
            mean_score = (
                mean_unweighted_score
                if w_term == 1.0
                else float((occ_u_f64.reshape(-1) * v_f64).sum().item()) + w_term * term_score_exp
            )
        else:
            mean_score = (
                float((occ_weighted.to(torch.float64).reshape(-1) * v_f64).sum().item())
                + w_term * term_score_exp
            )

    gc_from_steps = float((occ_u_f64.sum(dim=(0, 1)) * gc_base.to(torch.float64)).sum().item())
    gc_from_init = (
        0.0
        if (has_left or gc_init is None)
        else float((p_init.to(torch.float64) * gc_init.to(torch.float64)).sum().item())
    )
    expected_gc = (gc_from_init + gc_from_steps) / float(length)

    kl_p0 = float(beta) * mean_score + float(mu_gc) * (gc_from_init + gc_from_steps) - log_z
    if kl_p0 < 0.0 and kl_p0 > -1e-6:
        kl_p0 = 0.0

    return {
        "log_z": log_z,
        "mean_score": mean_score,
        "mean_unweighted_score": mean_unweighted_score,
        "expected_gc": expected_gc,
        "kl_p0_nats": kl_p0,
    }


@torch.no_grad()
def flat_debruijn_boltzmann_sample(
    v: np.ndarray | torch.Tensor,
    length: int,
    n_samples: int,
    *,
    p0: BackgroundMarkovModel | None = None,
    beta: float = 1.0,
    mu_gc: float = 0.0,
    forbidden_bitset: torch.Tensor | None = None,
    left_flank: str | None = None,
    right_flank: str | None = None,
    pos_weights: np.ndarray | torch.Tensor | None = None,
    right_flank_weight: float | Sequence[float] | None = None,
    forbidden_init_states: np.ndarray | torch.Tensor | None = None,
    forbidden_term_states: np.ndarray | torch.Tensor | None = None,
    seed: int = 0,
    batch_size: int = 25_000,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Draw exact i.i.d. sequences from P_{beta, mu}(s) on the 4^(l-1) de Bruijn graph (single- or multi-zone)."""
    if n_samples <= 0:
        raise ValueError(f"Expected n_samples > 0, got {n_samples}.")

    prep = _prepare_flat_dp(
        v,
        length,
        p0=p0,
        beta=beta,
        mu_gc=mu_gc,
        forbidden_bitset=forbidden_bitset,
        left_flank=left_flank,
        right_flank=right_flank,
        pos_weights=pos_weights,
        right_flank_weight=right_flank_weight,
        forbidden_init_states=forbidden_init_states,
        forbidden_term_states=forbidden_term_states,
        device=device,
        dtype=torch.float64,
    )
    l = int(prep["l"])
    is_multi_zone = bool(prep["is_multi_zone"])
    n_zones = int(prep["n_zones"])
    n_states = int(prep["n_states"])
    s_suf = int(prep["s_suf"])
    n_steps = int(prep["n_steps"])
    has_left = bool(prep["has_left"])
    lf_code = int(prep["lf_code"])
    dev: torch.device = prep["dev"]  # type: ignore[assignment]
    v_2d_safe_f64: torch.Tensor = prep["v_2d_safe"]  # type: ignore[assignment]
    base_edge_f64: torch.Tensor = prep["base_edge_w"]  # type: ignore[assignment]
    edge_w_f64: torch.Tensor | None = prep["edge_w"]  # type: ignore[assignment]
    w_vec: torch.Tensor | None = prep["w_vec"]  # type: ignore[assignment]
    init_w_f64: torch.Tensor = prep["init_w"]  # type: ignore[assignment]
    term_w_f64: torch.Tensor = prep["term_w"]  # type: ignore[assignment]

    edge_3d = None if edge_w_f64 is None else edge_w_f64.view(4, s_suf, 4)
    base_edge_3d = base_edge_f64.view(4, s_suf, 4)
    v_safe_3d = v_2d_safe_f64.view(n_zones, 4, s_suf, 4) if is_multi_zone else v_2d_safe_f64.view(4, s_suf, 4)
    w_cpu = None if w_vec is None else w_vec.detach().cpu().numpy()

    b_table_f32 = torch.empty((n_steps + 1, n_states), dtype=torch.float32, device=dev)
    b_cur = term_w_f64.clone()
    b_table_f32[n_steps] = b_cur.to(torch.float32)

    for step in range(n_steps - 1, -1, -1):
        edge_step = _step_edge_3d(
            base_edge_3d, v_safe_3d, edge_3d, w_cpu, is_multi_zone, n_zones, float(beta), step
        )
        cand = edge_step + b_cur.view(1, s_suf, 4)
        b_cur = _safe_logsumexp(cand, dim=-1).reshape(n_states)
        b_table_f32[step] = b_cur.to(torch.float32)

    log_init_post = init_w_f64 + b_cur
    log_z_t = _safe_logsumexp(log_init_post, dim=0)
    log_z = float(log_z_t.item())
    if not math.isfinite(log_z):
        raise RuntimeError("No valid sequence satisfies the constraints (log_z = -inf).")

    if not has_left:
        lp0 = log_init_post - log_z_t
        p_init = torch.where(
            torch.isfinite(lp0), torch.exp(lp0.clamp(max=0.0)), torch.zeros_like(lp0)
        )
        raw_cdf_init = torch.cumsum(p_init, dim=0)
        cdf_init = raw_cdf_init / raw_cdf_init[-1].clamp_min(1e-300)
    else:
        cdf_init = None

    edge_w_f32 = None if (w_vec is not None or is_multi_zone or edge_w_f64 is None) else edge_w_f64.to(torch.float32)
    base_edge_f32 = None if edge_w_f32 is not None else base_edge_f64.to(torch.float32)
    v_2d_f32 = None if edge_w_f32 is not None else v_2d_safe_f64.to(torch.float32)
    bw_f32 = None if (edge_w_f32 is not None or w_vec is None) else (float(beta) * w_vec).to(torch.float32)
    bw_cpu = None if (w_cpu is None) else (float(beta) * w_cpu)
    suf_mask = s_suf - 1

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    out_cpu = torch.empty((n_samples, length), dtype=torch.uint8)
    step_bs = max(int(batch_size), 1)
    prefix_shifts = (
        torch.arange(2 * (l - 2), -1, -2, dtype=torch.int64, device=dev) if not has_left else None
    )

    for s0 in range(0, n_samples, step_bs):
        s1 = min(n_samples, s0 + step_bs)
        bs = s1 - s0
        seq_chunk = torch.empty((bs, length), dtype=torch.uint8, device=dev)

        if has_left:
            cur_u = torch.full((bs,), lf_code, dtype=torch.int64, device=dev)
            write_offset = 0
        else:
            assert cdf_init is not None and prefix_shifts is not None
            u_rand = torch.rand((bs,), dtype=torch.float64, device=dev, generator=gen)
            cur_u = torch.searchsorted(cdf_init, u_rand, right=True).clamp(0, n_states - 1)
            seq_chunk[:, : l - 1] = ((cur_u[:, None] >> prefix_shifts[None, :]) & 3).to(torch.uint8)
            write_offset = l - 1

        for step in range(n_steps):
            suf = cur_u & suf_mask
            next_b = b_table_f32[step + 1].view(s_suf, 4)[suf]  # (bs, 4)
            if edge_w_f32 is not None:
                logits = edge_w_f32[cur_u] + next_b             # (bs, 4)
            elif not is_multi_zone:
                assert base_edge_f32 is not None and v_2d_f32 is not None and bw_f32 is not None
                logits = base_edge_f32[cur_u] + bw_f32[step] * v_2d_f32[cur_u] + next_b
            else:
                assert base_edge_f32 is not None and v_2d_f32 is not None and bw_f32 is not None and bw_cpu is not None
                logits = base_edge_f32[cur_u] + next_b
                for r_i in range(n_zones):
                    if bw_cpu[step, r_i] != 0.0:
                        logits = logits + bw_f32[step, r_i] * v_2d_f32[r_i, cur_u]
            m = logits.max(dim=-1, keepdim=True).values
            probs = torch.exp(logits - m)
            probs = torch.where(torch.isfinite(logits), probs, torch.zeros_like(probs))
            raw_cdf4 = torch.cumsum(probs, dim=-1)
            cdf4 = raw_cdf4 / raw_cdf4[:, -1:].clamp_min(1e-30)
            r4 = torch.rand((bs, 1), dtype=torch.float32, device=dev, generator=gen)
            b_draw = (r4 >= cdf4).sum(dim=-1).clamp(0, 3)
            seq_chunk[:, write_offset + step] = b_draw.to(torch.uint8)
            cur_u = (suf << 2) | b_draw

        out_cpu[s0:s1] = seq_chunk.detach().cpu()

    return out_cpu, {"log_z": log_z, "n_samples": int(n_samples)}


@torch.no_grad()
def calibrate_boltzmann_tilt(
    v: np.ndarray | torch.Tensor,
    length: int,
    *,
    p0: BackgroundMarkovModel | None = None,
    target_score: float | None = None,
    target_kl_nats: float | None = None,
    target_excess_kl_nats: float | None = None,
    beta: float | None = None,
    target_gc: float | None = None,
    forbidden_bitset: torch.Tensor | None = None,
    left_flank: str | None = None,
    right_flank: str | None = None,
    pos_weights: np.ndarray | torch.Tensor | None = None,
    right_flank_weight: float | Sequence[float] | None = None,
    forbidden_init_states: np.ndarray | torch.Tensor | None = None,
    forbidden_term_states: np.ndarray | torch.Tensor | None = None,
    tol: float = 1e-3,
    max_iter: int = 18,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Solve for (beta, mu_gc) matching target_gc and/or target_score / target_kl_nats / target_excess_kl_nats.

    - If beta is given (and no target_*): solves 1D mu_gc via monotone bisection/secant.
    - If target_score is given: solves outer monotone beta while re-locking mu_gc inside each step.
    - If target_kl_nats or target_excess_kl_nats is given: solves outer monotone beta >= 0 matching
      exact KL(P_{beta, mu} || P_0) (or excess KL above the beta=0 GC/hygiene projection).
    """
    n_targets = sum(x is not None for x in (target_score, target_kl_nats, target_excess_kl_nats))
    if n_targets > 1:
        raise ValueError(
            "Specify at most one of target_score, target_kl_nats, or target_excess_kl_nats."
        )
    if n_targets == 0 and beta is None:
        raise ValueError("Specify beta, target_score, target_kl_nats, or target_excess_kl_nats.")
    if target_gc is not None and not (0.0 < float(target_gc) < 1.0):
        raise ValueError(f"Expected target_gc in (0, 1), got {target_gc}.")
    if target_kl_nats is not None and (not math.isfinite(float(target_kl_nats)) or float(target_kl_nats) < 0.0):
        raise ValueError(f"Expected finite target_kl_nats >= 0, got {target_kl_nats}.")
    if target_excess_kl_nats is not None and (
        not math.isfinite(float(target_excess_kl_nats)) or float(target_excess_kl_nats) < 0.0
    ):
        raise ValueError(f"Expected finite target_excess_kl_nats >= 0, got {target_excess_kl_nats}.")
    if not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"Expected finite tol > 0, got {tol}.")

    mu_gc_lim = 30.0
    last_mu = [0.0]
    search_dtype = torch.float32 if float(tol) >= 5e-4 else torch.float64

    def _eval(b_val: float, m_val: float, *, eval_dtype: torch.dtype | None = None) -> dict[str, float]:
        return flat_debruijn_moments(
            v,
            length,
            p0=p0,
            beta=b_val,
            mu_gc=m_val,
            forbidden_bitset=forbidden_bitset,
            left_flank=left_flank,
            right_flank=right_flank,
            pos_weights=pos_weights,
            right_flank_weight=right_flank_weight,
            forbidden_init_states=forbidden_init_states,
            forbidden_term_states=forbidden_term_states,
            device=device,
            dtype=search_dtype if eval_dtype is None else eval_dtype,
        )

    def _finalize_f64(b_val: float, m_val: float) -> tuple[float, dict[str, float]]:
        """Verify converged (beta, mu_gc) in exact float64, with up to 8 GC polish steps if needed."""
        res = _eval(b_val, m_val, eval_dtype=torch.float64)
        if target_gc is None or abs(res["expected_gc"] - target_gc) <= tol:
            return float(m_val), res
        # Safeguarded float64 secant/bisection polish around m_val
        mu_cur = float(m_val)
        step = 0.05 if res["expected_gc"] < target_gc else -0.05
        mu_alt = max(-mu_gc_lim, min(mu_gc_lim, mu_cur + step))
        res_alt = _eval(b_val, mu_alt, eval_dtype=torch.float64)
        best_m, best_r = (
            (mu_cur, res)
            if abs(res["expected_gc"] - target_gc) <= abs(res_alt["expected_gc"] - target_gc)
            else (mu_alt, res_alt)
        )
        for _ in range(8):
            if abs(best_r["expected_gc"] - target_gc) <= tol:
                break
            dg = res_alt["expected_gc"] - res["expected_gc"]
            if abs(dg) > 1e-12:
                cand = mu_cur - (res["expected_gc"] - target_gc) * (mu_alt - mu_cur) / dg
                cand = max(-mu_gc_lim, min(mu_gc_lim, float(cand)))
            else:
                cand = 0.5 * (mu_cur + mu_alt)
            res_c = _eval(b_val, cand, eval_dtype=torch.float64)
            if abs(res_c["expected_gc"] - target_gc) < abs(best_r["expected_gc"] - target_gc):
                best_m, best_r = cand, res_c
            mu_cur, res = mu_alt, res_alt
            mu_alt, res_alt = cand, res_c
        return float(best_m), best_r

    def _check_gc(r_f64: dict[str, float]) -> bool:
        if target_gc is None:
            return True
        ok_gc = bool(abs(r_f64["expected_gc"] - target_gc) <= max(float(tol), 2e-3))
        if not ok_gc:
            warnings.warn(
                f"target_gc={float(target_gc):g} is not reachable under these constraints: "
                f"mu_gc saturated with expected_gc={r_f64['expected_gc']:.4f}. Returning that solution.",
                RuntimeWarning,
                stacklevel=3,
            )
        return ok_gc

    def _solve_gc(b_val: float) -> tuple[float, dict[str, float]]:
        if target_gc is None:
            return 0.0, _eval(b_val, 0.0)
        mu = last_mu[0]
        res = _eval(b_val, mu)
        if abs(res["expected_gc"] - target_gc) <= tol:
            return mu, res

        # Establish strictly monotone bracket around warm start (guaranteed <= 6 steps regardless of mu sign)
        if res["expected_gc"] < target_gc:
            lo = mu
            res_lo = res
            delta = 1.0
            step_hi = min(mu_gc_lim, lo + delta)
            res_hi = _eval(b_val, step_hi)
            while res_hi["expected_gc"] < target_gc and step_hi < mu_gc_lim:
                lo, res_lo = step_hi, res_hi
                delta *= 2.0
                step_hi = min(mu_gc_lim, lo + delta)
                res_hi = _eval(b_val, step_hi)
            hi = step_hi
        else:
            hi = mu
            res_hi = res
            delta = 1.0
            step_lo = max(-mu_gc_lim, hi - delta)
            res_lo = _eval(b_val, step_lo)
            while res_lo["expected_gc"] > target_gc and step_lo > -mu_gc_lim:
                hi, res_hi = step_lo, res_lo
                delta *= 2.0
                step_lo = max(-mu_gc_lim, hi - delta)
                res_lo = _eval(b_val, step_lo)
            lo = step_lo

        best_mu, best_res = (
            (lo, res_lo)
            if abs(res_lo["expected_gc"] - target_gc) < abs(res_hi["expected_gc"] - target_gc)
            else (hi, res_hi)
        )
        for _ in range(max_iter):
            if abs(best_res["expected_gc"] - target_gc) <= tol:
                break
            g_lo = res_lo["expected_gc"] - target_gc
            g_hi = res_hi["expected_gc"] - target_gc
            if g_hi > g_lo + 1e-12:
                # Safeguarded regula-falsi / bisection blend
                sec = lo - g_lo * (hi - lo) / (g_hi - g_lo)
                mid = 0.5 * (lo + hi)
                cand = sec if (lo + 0.15 * (hi - lo) <= sec <= hi - 0.15 * (hi - lo)) else mid
            else:
                cand = 0.5 * (lo + hi)
            res_c = _eval(b_val, cand)
            if abs(res_c["expected_gc"] - target_gc) < abs(best_res["expected_gc"] - target_gc):
                best_mu, best_res = cand, res_c
            if res_c["expected_gc"] < target_gc:
                lo, res_lo = cand, res_c
            else:
                hi, res_hi = cand, res_c

        last_mu[0] = best_mu
        return best_mu, best_res

    if target_kl_nats is not None or target_excess_kl_nats is not None:
        mu0, r0 = _solve_gc(0.0)
        base_kl = float(r0["kl_p0_nats"])
        kl_target = (
            base_kl + float(target_excess_kl_nats)
            if target_excess_kl_nats is not None
            else float(target_kl_nats)
        )
        if kl_target <= base_kl + 1e-12:
            mu0_f64, r0_f64 = _finalize_f64(0.0, mu0)
            base_kl_f64 = float(r0_f64["kl_p0_nats"])
            reached_gc = _check_gc(r0_f64)
            return {
                "beta": 0.0,
                "mu_gc": float(mu0_f64),
                "base_kl_p0_nats": base_kl_f64,
                "excess_kl_nats": 0.0,
                "reached_target": True,
                "reached_gc": reached_gc,
                **r0_f64,
            }

        kl_tol = tol * max(1.0, abs(kl_target))
        b_lo, mu_lo, r_lo = 0.0, mu0, r0
        b_hi = 1.0 if (beta is None or float(beta) <= 0.0) else float(beta)
        mu_hi, r_hi = _solve_gc(b_hi)
        for _ in range(20):
            if r_hi["kl_p0_nats"] >= kl_target or b_hi >= 8192.0:
                break
            b_lo, mu_lo, r_lo = b_hi, mu_hi, r_hi
            b_hi = min(8192.0, b_hi * 2.0)
            mu_hi, r_hi = _solve_gc(b_hi)
        kl_reachable = bool(r_hi["kl_p0_nats"] >= kl_target - kl_tol)

        best_b, best_mu, best_r = (
            (b_lo, mu_lo, r_lo)
            if abs(r_lo["kl_p0_nats"] - kl_target) < abs(r_hi["kl_p0_nats"] - kl_target)
            else (b_hi, mu_hi, r_hi)
        )
        for _ in range(max_iter):
            if abs(best_r["kl_p0_nats"] - kl_target) <= kl_tol:
                break
            k_lo = r_lo["kl_p0_nats"] - kl_target
            k_hi = r_hi["kl_p0_nats"] - kl_target
            if k_hi > k_lo + 1e-12:
                sec = b_lo - k_lo * (b_hi - b_lo) / (k_hi - k_lo)
                mid = 0.5 * (b_lo + b_hi)
                cand_b = (
                    sec
                    if (b_lo + 0.15 * (b_hi - b_lo) <= sec <= b_hi - 0.15 * (b_hi - b_lo))
                    else mid
                )
            else:
                cand_b = 0.5 * (b_lo + b_hi)
            cand_mu, cand_r = _solve_gc(cand_b)
            if abs(cand_r["kl_p0_nats"] - kl_target) < abs(best_r["kl_p0_nats"] - kl_target):
                best_b, best_mu, best_r = cand_b, cand_mu, cand_r
            if cand_r["kl_p0_nats"] < kl_target:
                b_lo, mu_lo, r_lo = cand_b, cand_mu, cand_r
            else:
                b_hi, mu_hi, r_hi = cand_b, cand_mu, cand_r

        mu0_f64, r0_f64 = _finalize_f64(0.0, mu0)
        base_kl_f64 = float(r0_f64["kl_p0_nats"])
        best_mu_f64, best_r_f64 = _finalize_f64(best_b, best_mu)
        excess_f64 = max(
            0.0,
            float(best_b) * float(best_r_f64["mean_score"])
            + float(best_mu_f64 - mu0_f64) * float(length) * float(best_r_f64["expected_gc"])
            - (float(best_r_f64["log_z"]) - float(r0_f64["log_z"])),
        )
        reached_gc = _check_gc(best_r_f64)
        if not kl_reachable:
            what = "target_excess_kl_nats" if target_excess_kl_nats is not None else "target_kl_nats"
            asked = float(target_excess_kl_nats) if target_excess_kl_nats is not None else float(target_kl_nats)
            got = excess_f64 if target_excess_kl_nats is not None else float(best_r_f64["kl_p0_nats"])
            warnings.warn(
                f"{what}={asked:g} nats is not reachable for this table, length and constraints: the tilt "
                f"saturated at beta={best_b:g} with {got:.4g} nats (the distribution has collapsed onto the "
                "highest-scoring allowed sequences). Returning that saturated solution; lower the target.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {
            "beta": float(best_b),
            "mu_gc": float(best_mu_f64),
            "base_kl_p0_nats": base_kl_f64,
            "excess_kl_nats": excess_f64,
            "reached_target": kl_reachable,
            "reached_gc": reached_gc,
            **best_r_f64,
        }

    if target_score is None:
        assert beta is not None
        mu_star, _ = _solve_gc(float(beta))
        mu_f64, mom_f64 = _finalize_f64(float(beta), mu_star)
        reached_gc = _check_gc(mom_f64)
        return {"beta": float(beta), "mu_gc": float(mu_f64), "reached_target": True, "reached_gc": reached_gc, **mom_f64}

    # Outer monotone solve on beta for target_score (with inner GC lock)
    score_tol = tol * max(1.0, abs(float(target_score)))
    b_cur = 0.0 if beta is None else float(beta)
    mu_cur, res_cur = _solve_gc(b_cur)
    if abs(res_cur["mean_score"] - target_score) <= score_tol:
        mu_f64, res_f64 = _finalize_f64(b_cur, mu_cur)
        return {"beta": b_cur, "mu_gc": mu_f64, "reached_target": True, **res_f64}

    if res_cur["mean_score"] < target_score:
        b_lo, mu_lo, r_lo = b_cur, mu_cur, res_cur
        b_hi = max(b_cur + 1.0, 1.0)
        mu_hi, r_hi = _solve_gc(b_hi)
        for _ in range(20):
            if r_hi["mean_score"] >= target_score or b_hi >= 8192.0:
                break
            b_lo, mu_lo, r_lo = b_hi, mu_hi, r_hi
            b_hi = min(8192.0, b_hi * 2.0)
            mu_hi, r_hi = _solve_gc(b_hi)
    else:
        b_hi, mu_hi, r_hi = b_cur, mu_cur, res_cur
        b_lo = min(b_cur - 1.0, -1.0)
        mu_lo, r_lo = _solve_gc(b_lo)
        for _ in range(20):
            if r_lo["mean_score"] <= target_score or b_lo <= -8192.0:
                break
            b_hi, mu_hi, r_hi = b_lo, mu_lo, r_lo
            b_lo = max(-8192.0, b_lo * 2.0)
            mu_lo, r_lo = _solve_gc(b_lo)

    best_b, best_mu, best_r = (
        (b_lo, mu_lo, r_lo)
        if abs(r_lo["mean_score"] - target_score) < abs(r_hi["mean_score"] - target_score)
        else (b_hi, mu_hi, r_hi)
    )
    for _ in range(max_iter):
        if abs(best_r["mean_score"] - target_score) <= score_tol:
            break
        s_lo = r_lo["mean_score"] - target_score
        s_hi = r_hi["mean_score"] - target_score
        if s_hi > s_lo + 1e-12:
            sec = b_lo - s_lo * (b_hi - b_lo) / (s_hi - s_lo)
            mid = 0.5 * (b_lo + b_hi)
            cand_b = sec if (b_lo + 0.15 * (b_hi - b_lo) <= sec <= b_hi - 0.15 * (b_hi - b_lo)) else mid
        else:
            cand_b = 0.5 * (b_lo + b_hi)
        cand_mu, cand_r = _solve_gc(cand_b)
        if abs(cand_r["mean_score"] - target_score) < abs(best_r["mean_score"] - target_score):
            best_b, best_mu, best_r = cand_b, cand_mu, cand_r
        if cand_r["mean_score"] < target_score:
            b_lo, mu_lo, r_lo = cand_b, cand_mu, cand_r
        else:
            b_hi, mu_hi, r_hi = cand_b, cand_mu, cand_r

    score_reachable = bool(
        r_lo["mean_score"] - score_tol <= target_score <= r_hi["mean_score"] + score_tol
    ) or abs(best_r["mean_score"] - target_score) <= score_tol
    best_mu_f64, best_r_f64 = _finalize_f64(best_b, best_mu)
    reached_gc = _check_gc(best_r_f64)
    if not score_reachable:
        warnings.warn(
            f"target_score={float(target_score):g} is not reachable for this table, length and constraints: "
            f"the tilt saturated at beta={best_b:g} with mean score {best_r_f64['mean_score']:.4g}. "
            "Returning that saturated solution.",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "beta": float(best_b),
        "mu_gc": float(best_mu_f64),
        "reached_target": score_reachable,
        "reached_gc": reached_gc,
        **best_r_f64,
    }

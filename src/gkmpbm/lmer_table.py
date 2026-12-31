"""Phase 0: Primal gapped k-mer trainer, M^T w -> 4^l projector, lsgkm importer, and differentiable oracle."""

from __future__ import annotations

import itertools
import math
import weakref
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .encoding import (
    AGCT_TO_ACGT,
    acgt_onehot_to_seqs,
    decode_lmer_agct,
    encode_seq,
    encode_seqs,
    extract_ref_lmers,
    pack_lmers_rolling,
    rc_lmer_table,
    rc_lmer_table_long,
)
from .projection import SubsetSumProjector, get_projector, motif_codes, short_motif_marginals

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only fallback
    triton = None
    tl = None
    _HAS_TRITON = False


def load_checkpoint(path: str | Path) -> dict:
    """Load a gkmpbm checkpoint without executing pickled code.

    Checkpoints written by this package hold only tensors and plain Python values, so they load with
    ``torch.load(..., weights_only=True)``; arbitrary pickles are rejected.
    """
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError(f"{path} is not a gkmpbm checkpoint (expected a dict, got {type(ck).__name__}).")
    return ck


RESPONSE_TRANSFORMS = (
    "none",
    "asinh",
    "log1p",
    "log",
    "log2",
    "shifted_log",
    "sqrt",
    "rank_normal",
)


def _normalize_response_transform(method: str | None) -> str:
    m = "none" if method is None else str(method).strip().lower()
    if m not in RESPONSE_TRANSFORMS:
        raise ValueError(
            f"Unknown y_transform {method!r}; choose one of {RESPONSE_TRANSFORMS}."
        )
    return m


def _fallback_scale(y64: np.ndarray, center: float) -> float:
    mad_sd = float(np.median(np.abs(y64 - center))) / 0.6744897501960817
    if math.isfinite(mad_sd) and mad_sd > 1e-12:
        return mad_sd
    std = float(np.std(y64))
    if math.isfinite(std) and std > 1e-12:
        return std
    return 1.0


def transform_response(
    y: np.ndarray | torch.Tensor | Sequence[float],
    method: str | None = "none",
    *,
    clip_quantiles: tuple[float, float] | None = None,
    asinh_cofactor: float | None = None,
    meta: dict[str, object] | None = None,
    return_meta: bool = False,
) -> (
    np.ndarray
    | torch.Tensor
    | tuple[np.ndarray | torch.Tensor, dict[str, object]]
):
    """Apply an optional pre-fit response transformation and/or quantile clip.

    Preserves container family (``torch.Tensor`` on its original device vs ``np.ndarray``)
    and shape, computing internally in float64. Returned metadata dictionaries hold only
    plain Python values (``str``, ``float``, ``None``, ``list[float]``) so checkpoints stay
    loadable with ``torch.load(..., weights_only=True)``.
    """
    is_torch = isinstance(y, torch.Tensor)
    if is_torch:
        dev = y.device
        out_tdtype = torch.float64 if y.dtype == torch.float64 else torch.float32
        orig_shape = y.shape
        y64 = y.detach().cpu().to(torch.float64).numpy().reshape(-1)
    else:
        arr = np.asarray(y)
        out_ndtype = np.float32 if arr.dtype == np.float32 else np.float64
        orig_shape = arr.shape
        y64 = arr.astype(np.float64, copy=False).reshape(-1)

    if y64.size > 0 and not bool(np.all(np.isfinite(y64))):
        raise ValueError("y contains NaN or infinite values.")

    if meta is not None:
        m = _normalize_response_transform(str(meta.get("method", "none")))
        clip_bounds = meta.get("clip_bounds")
        if clip_bounds is not None and y64.size > 0:
            lo_v, hi_v = float(clip_bounds[0]), float(clip_bounds[1])  # type: ignore[index]
            y_work = np.clip(y64, lo_v, hi_v)
        else:
            y_work = y64

        if m == "none":
            z64 = y_work.copy()
        elif m == "asinh":
            center = float(meta["center"])
            cof = float(meta["cofactor"])
            z64 = np.arcsinh((y_work - center) / cof)
        elif m == "log1p":
            if y_work.size > 0 and float(y_work.min()) <= -1.0:
                raise ValueError(
                    "y_transform='log1p' requires all values > -1.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.log1p(y_work)
        elif m == "log":
            if y_work.size > 0 and float(y_work.min()) <= 0.0:
                raise ValueError(
                    "y_transform='log' requires all values > 0.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.log(y_work)
        elif m == "log2":
            if y_work.size > 0 and float(y_work.min()) <= 0.0:
                raise ValueError(
                    "y_transform='log2' requires all values > 0.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.log2(y_work)
        elif m == "shifted_log":
            shift = float(meta["shift"])
            floor = max(1e-12, 0.1 * float(meta.get("min_gap", 1.0)))
            z64 = np.log(np.maximum(y_work - shift, floor))
        elif m == "sqrt":
            if y_work.size > 0 and float(y_work.min()) < 0.0:
                raise ValueError(
                    "y_transform='sqrt' requires all values >= 0.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.sqrt(y_work)
        else:  # rank_normal
            if y_work.size == 0:
                z64 = np.empty(0, dtype=np.float64)
            else:
                y_knots = np.asarray(meta["y_knots"], dtype=np.float64)
                z_knots = np.asarray(meta["z_knots"], dtype=np.float64)
                z64 = np.interp(y_work, y_knots, z_knots)
        fit_meta = dict(meta)
    else:
        m = _normalize_response_transform(method)
        fit_meta = {"method": m, "clip_quantiles": None, "clip_bounds": None}
        if clip_quantiles is not None:
            if len(clip_quantiles) != 2:
                raise ValueError(
                    f"clip_quantiles must be a (lo, hi) pair, got {clip_quantiles!r}."
                )
            q_lo, q_hi = float(clip_quantiles[0]), float(clip_quantiles[1])
            if not (0.0 <= q_lo < q_hi <= 1.0):
                raise ValueError(
                    f"Expected 0.0 <= clip_quantiles[0] < clip_quantiles[1] <= 1.0, got {clip_quantiles!r}."
                )
            fit_meta["clip_quantiles"] = [q_lo, q_hi]
            if y64.size > 0:
                lo_v, hi_v = (float(v) for v in np.quantile(y64, [q_lo, q_hi]))
                fit_meta["clip_bounds"] = [lo_v, hi_v]
                y_work = np.clip(y64, lo_v, hi_v)
            else:
                y_work = y64
        else:
            y_work = y64

        if m == "none":
            z64 = y_work.copy()
        elif m == "asinh":
            center = float(np.median(y_work)) if y_work.size > 0 else 0.0
            if asinh_cofactor is not None:
                cof = float(asinh_cofactor)
                if not math.isfinite(cof) or cof <= 0.0:
                    raise ValueError(f"Expected finite asinh_cofactor > 0, got {asinh_cofactor!r}.")
            else:
                cof = _fallback_scale(y_work, center) if y_work.size > 0 else 1.0
            fit_meta["center"] = center
            fit_meta["cofactor"] = cof
            z64 = np.arcsinh((y_work - center) / cof)
        elif m == "log1p":
            if y_work.size > 0 and float(y_work.min()) <= -1.0:
                raise ValueError(
                    "y_transform='log1p' requires all values > -1.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.log1p(y_work)
        elif m == "log":
            if y_work.size > 0 and float(y_work.min()) <= 0.0:
                raise ValueError(
                    "y_transform='log' requires all values > 0.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.log(y_work)
        elif m == "log2":
            if y_work.size > 0 and float(y_work.min()) <= 0.0:
                raise ValueError(
                    "y_transform='log2' requires all values > 0.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.log2(y_work)
        elif m == "shifted_log":
            if y_work.size > 0:
                med = float(np.median(y_work))
                gap = _fallback_scale(y_work, med)
                shift = float(y_work.min()) - gap
                z64 = np.log(y_work - shift)
            else:
                gap = 1.0
                shift = -1.0
                z64 = np.empty(0, dtype=np.float64)
            fit_meta["shift"] = shift
            fit_meta["min_gap"] = gap
        elif m == "sqrt":
            if y_work.size > 0 and float(y_work.min()) < 0.0:
                raise ValueError(
                    "y_transform='sqrt' requires all values >= 0.0; use 'asinh' or 'shifted_log'."
                )
            z64 = np.sqrt(y_work)
        else:  # rank_normal
            from scipy.special import ndtri
            from scipy.stats import rankdata

            n = int(y_work.size)
            if n == 0:
                z64 = np.empty(0, dtype=np.float64)
                y_knots_list: list[float] = []
                z_knots_list: list[float] = []
            elif n == 1:
                z64 = np.zeros(1, dtype=np.float64)
                y_knots_list = [float(y_work[0])]
                z_knots_list = [0.0]
            else:
                ranks = rankdata(y_work, method="average")
                z64 = ndtri((ranks - 0.375) / (float(n) + 0.25))
                uniq_y, first_idx = np.unique(y_work, return_index=True)
                uniq_z = z64[first_idx]
                if uniq_y.size > 2048:
                    sel = np.unique(np.linspace(0, uniq_y.size - 1, 2048, dtype=np.int64))
                    uniq_y = uniq_y[sel]
                    uniq_z = uniq_z[sel]
                y_knots_list = [float(v) for v in uniq_y.tolist()]
                z_knots_list = [float(v) for v in uniq_z.tolist()]
            fit_meta["y_knots"] = y_knots_list
            fit_meta["z_knots"] = z_knots_list

    if is_torch:
        out: np.ndarray | torch.Tensor = torch.as_tensor(
            z64.reshape(orig_shape), dtype=out_tdtype, device=dev
        )
    else:
        out = z64.reshape(orig_shape).astype(out_ndtype, copy=False)
    return (out, fit_meta) if return_meta else out


def inverse_transform_response(
    z: np.ndarray | torch.Tensor | Sequence[float],
    meta: dict[str, object] | None,
) -> np.ndarray | torch.Tensor:
    """Invert a transformation recorded by :func:`transform_response`."""
    if meta is None or _normalize_response_transform(str(meta.get("method", "none"))) == "none":
        return z if isinstance(z, (torch.Tensor, np.ndarray)) else np.asarray(z)
    m = _normalize_response_transform(str(meta.get("method", "none")))
    is_torch = isinstance(z, torch.Tensor)
    if is_torch:
        dev = z.device
        out_tdtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        orig_shape = z.shape
        z64 = z.detach().cpu().to(torch.float64).numpy().reshape(-1)
    else:
        arr = np.asarray(z)
        out_ndtype = np.float32 if arr.dtype == np.float32 else np.float64
        orig_shape = arr.shape
        z64 = arr.astype(np.float64, copy=False).reshape(-1)

    if m == "asinh":
        y64 = float(meta["center"]) + float(meta["cofactor"]) * np.sinh(np.clip(z64, -50.0, 50.0))
    elif m == "log1p":
        y64 = np.expm1(np.clip(z64, -50.0, 50.0))
    elif m == "log":
        y64 = np.exp(np.clip(z64, -50.0, 50.0))
    elif m == "log2":
        y64 = np.exp2(np.clip(z64, -70.0, 70.0))
    elif m == "shifted_log":
        y64 = float(meta["shift"]) + np.exp(np.clip(z64, -50.0, 50.0))
    elif m == "sqrt":
        y64 = np.square(np.maximum(z64, 0.0))
    else:  # rank_normal
        z_knots = np.asarray(meta.get("z_knots", []), dtype=np.float64)
        y_knots = np.asarray(meta.get("y_knots", []), dtype=np.float64)
        if z_knots.size == 0:
            y64 = z64.copy()
        else:
            y64 = np.interp(z64, z_knots, y_knots)

    if is_torch:
        return torch.as_tensor(y64.reshape(orig_shape), dtype=out_tdtype, device=dev)
    return y64.reshape(orig_shape).astype(out_ndtype, copy=False)


def _prepare_response_fit(
    y: np.ndarray | torch.Tensor | Sequence[float],
    y_transform: str | None = "none",
    y_clip_quantiles: tuple[float, float] | None = None,
    asinh_cofactor: float | None = None,
) -> tuple[np.ndarray | torch.Tensor | Sequence[float], str, dict[str, object] | None]:
    """Validate transform args; return ``y`` untouched when no transform or clip is requested."""
    m_name = _normalize_response_transform(y_transform)
    if m_name == "none" and y_clip_quantiles is None:
        return y, m_name, None
    y_raw = (
        y.detach().cpu().to(torch.float64).numpy().reshape(-1)
        if isinstance(y, torch.Tensor)
        else np.asarray(y, dtype=np.float64).reshape(-1)
    )
    y_tr, meta = transform_response(
        y_raw,
        method=m_name,
        clip_quantiles=y_clip_quantiles,
        asinh_cofactor=asinh_cofactor,
        return_meta=True,
    )
    return y_tr, m_name, meta


BASIS_MODES = ("gkm", "left_anchored", "full_span")


def resolve_basis_mode(basis_mode: str, legacy_span_anchored: str) -> str:
    """Map a user-facing ``basis_mode`` to one of the explicit names in :data:`BASIS_MODES`.

    - ``'gkm'``: all ``C(l, k)`` templates.
    - ``'left_anchored'``: position 0 is always kept -> ``C(l-1, k-1)`` templates. This keeps exactly
      one copy of every template shape (shifted copies removed), including compact shapes that are
      narrower than the window, e.g. ``XXXXX...``.
    - ``'full_span'``: positions 0 and ``l-1`` are both kept -> ``C(l-2, k-2)`` templates. Only shapes
      that stretch across the whole window; a subset of ``'left_anchored'``.
    - ``'span_anchored'`` (legacy name): historically meant ``'left_anchored'`` on the 2-bit DNA path
      and ``'full_span'`` on the general base-q path. It keeps that per-path meaning, passed in as
      ``legacy_span_anchored``, so existing fits and checkpoints are unchanged.
    """
    if basis_mode == "span_anchored":
        return legacy_span_anchored
    if basis_mode in BASIS_MODES:
        return basis_mode
    raise ValueError(
        f"Unknown basis_mode={basis_mode!r}; use one of {BASIS_MODES} (or the legacy 'span_anchored')."
    )


def gapped_kmer_templates(l: int, k: int, basis_mode: str) -> list[tuple[int, ...]]:
    """Return the kept-position tuples (ascending, 0 = first base) for an explicit ``basis_mode``."""
    if not (1 <= k <= l):
        raise ValueError(f"Expected 1 <= k <= l, got l={l}, k={k}.")
    if basis_mode == "gkm":
        return list(itertools.combinations(range(l), k))
    if basis_mode == "left_anchored":
        return [(0,) + rest for rest in itertools.combinations(range(1, l), k - 1)]
    if basis_mode == "full_span":
        if k == l:
            return [tuple(range(l))]
        if k < 2:
            raise ValueError("basis_mode='full_span' requires k >= 2.")
        return [(0, *mid, l - 1) for mid in itertools.combinations(range(1, l - 1), k - 2)]
    raise ValueError(f"Unknown explicit basis_mode={basis_mode!r}; use one of {BASIS_MODES}.")


def build_gapped_kmer_masks(
    l: int = 11,
    k: int = 7,
    basis_mode: str = "span_anchored",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (kept_shifts, gap_shifts) int32 arrays for gapped k-mer projections.

    Positions are indexed 0..l-1 from MSB (shift 2*(l-1)) to LSB (shift 0).
    - basis_mode='gkm': all C(l, k) masks (330 at l=11, k=7).
    - basis_mode='left_anchored': all C(l-1, k-1) masks anchored at pos 0 (210 at l=11, k=7).
    - basis_mode='full_span': all C(l-2, k-2) masks anchored at pos 0 and l-1 (126 at l=11, k=7).
    - basis_mode='span_anchored': legacy name; on this 2-bit DNA path it means 'left_anchored'.
    """
    if not (1 <= k <= l):
        raise ValueError(f"Expected 1 <= k <= l, got l={l}, k={k}.")
    combos = gapped_kmer_templates(l, k, resolve_basis_mode(basis_mode, "left_anchored"))

    n_masks = len(combos)
    n_gaps = l - k
    kept_shifts = np.empty((n_masks, k), dtype=np.int32)
    gap_shifts = np.empty((n_masks, n_gaps), dtype=np.int32)
    for m, kept in enumerate(combos):
        kept_set = set(kept)
        gaps = [p for p in range(l) if p not in kept_set]
        for j, p in enumerate(kept):
            kept_shifts[m, j] = 2 * (l - 1 - p)
        for j, p in enumerate(gaps):
            gap_shifts[m, j] = 2 * (l - 1 - p)
    return kept_shifts, gap_shifts


# Both Triton kernels visit every (template, l-mer) pair, so their cost grows as n_masks * 4**l; the
# shared-partial-sum projector grows more slowly. Routing thresholds measured on an NVIDIA A40
# (float32): the Triton adjoint wins up to l=10 (0.6 vs 4.1 ms at l=10, k=6) and loses from the
# default l=11, k=7 upward (9-26 vs 3-7 ms; 76 vs 10 ms at l=12, k=8); the Triton forward wins up
# to l=11 (2.1 vs 7.0 ms) and loses at l=12 (13.7 vs 9.8 ms).
_ADJOINT_TRITON_MAX_WORK = 1 << 28
_FORWARD_TRITON_MAX_WORK = 1 << 31

# kept_shifts tensor identity -> (weakref so tensors can be freed, l, projector)
_SHIFT_PROJECTORS: dict[int, tuple[weakref.ref[torch.Tensor], int, SubsetSumProjector]] = {}


def _projector_for_shifts(kept_shifts: torch.Tensor, l: int) -> SubsetSumProjector:
    """Return the cached pure-torch projector matching a ``kept_shifts`` tensor of the 2-bit DNA path."""
    key = id(kept_shifts)
    hit = _SHIFT_PROJECTORS.get(key)
    if hit is not None and hit[0]() is kept_shifts and hit[1] == l:
        return hit[2]
    shifts = kept_shifts.detach().cpu().numpy()
    kept_list = [tuple(int(l - 1 - (sh // 2)) for sh in row) for row in shifts]
    proj = get_projector(4, l, kept_list)
    ref = weakref.ref(kept_shifts, lambda _r, k=key: _SHIFT_PROJECTORS.pop(k, None))
    _SHIFT_PROJECTORS[key] = (ref, int(l), proj)
    return proj


if _HAS_TRITON:

    @triton.jit
    def _gkm_to_lmer_kernel(
        w_ptr,
        kept_shifts_ptr,
        out_ptr,
        N_LMERS: tl.constexpr,
        N_MASKS: tl.constexpr,
        K: tl.constexpr,
        KMER_STRIDE: tl.constexpr,
        BLOCK_U: tl.constexpr,
    ):
        pid = tl.program_id(0)
        u = pid * BLOCK_U + tl.arange(0, BLOCK_U)
        mask_u = u < N_LMERS
        acc = tl.zeros((BLOCK_U,), dtype=tl.float32)
        for m in range(N_MASKS):
            code = tl.zeros((BLOCK_U,), dtype=tl.int32)
            base_shift = m * K
            for j in tl.static_range(K):
                sh = tl.load(kept_shifts_ptr + base_shift + j)
                code = (code << 2) | ((u >> sh) & 3)
            val = tl.load(w_ptr + m * KMER_STRIDE + code, mask=mask_u, other=0.0)
            acc += val.to(tl.float32)
        tl.store(out_ptr + u, acc, mask=mask_u)

    @triton.jit
    def _lmer_to_gkm_kernel(
        c_ptr,
        kept_shifts_ptr,
        gap_shifts_ptr,
        out_ptr,
        N_KMERS: tl.constexpr,
        K: tl.constexpr,
        N_GAPS: tl.constexpr,
        N_GAP_COMBOS: tl.constexpr,
        BLOCK_A: tl.constexpr,
    ):
        pid_a = tl.program_id(0)
        m = tl.program_id(1)
        a = pid_a * BLOCK_A + tl.arange(0, BLOCK_A)
        mask_a = a < N_KMERS

        base_u = tl.zeros((BLOCK_A,), dtype=tl.int32)
        base_k = m * K
        for j in tl.static_range(K):
            sh = tl.load(kept_shifts_ptr + base_k + j)
            a_shift = 2 * (K - 1 - j)
            base_u = base_u | (((a >> a_shift) & 3) << sh)

        acc = tl.zeros((BLOCK_A,), dtype=tl.float32)
        base_g = m * N_GAPS
        for g_idx in range(N_GAP_COMBOS):
            gap_u = 0
            for j in tl.static_range(N_GAPS):
                sh = tl.load(gap_shifts_ptr + base_g + j)
                g_shift = 2 * (N_GAPS - 1 - j)
                gap_u = gap_u | (((g_idx >> g_shift) & 3) << sh)
            val = tl.load(c_ptr + (base_u | gap_u), mask=mask_a, other=0.0)
            acc += val.to(tl.float32)

        tl.store(out_ptr + m * N_KMERS + a, acc, mask=mask_a)

    @triton.jit
    def _lsgkm_eval_kernel(
        sv_lmers_ptr,
        sv_weights_ptr,
        h_ptr,
        out_ptr,
        N_LMERS: tl.constexpr,
        N_SV: tl.constexpr,
        MAX_D: tl.constexpr,
        MASK_LOWBITS: tl.constexpr,
        BLOCK_U: tl.constexpr,
        BLOCK_SV: tl.constexpr,
    ):
        pid = tl.program_id(0)
        u = pid * BLOCK_U + tl.arange(0, BLOCK_U)
        mask_u = u < N_LMERS
        acc = tl.zeros((BLOCK_U,), dtype=tl.float32)

        for sv_start in range(0, N_SV, BLOCK_SV):
            sv_offs = sv_start + tl.arange(0, BLOCK_SV)
            mask_sv = sv_offs < N_SV
            sv_codes = tl.load(sv_lmers_ptr + sv_offs, mask=mask_sv, other=0)
            sv_w = tl.load(sv_weights_ptr + sv_offs, mask=mask_sv, other=0.0)

            diff = u[:, None] ^ sv_codes[None, :]
            neq = (diff | (diff >> 1)) & MASK_LOWBITS
            # Parallel SWAR popcount on up to 30 bits (l <= 15)
            neq = neq - ((neq >> 1) & 0x55555555)
            neq = (neq & 0x33333333) + ((neq >> 2) & 0x33333333)
            mm = (((neq + (neq >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24
            valid = (mm <= MAX_D) & mask_sv[None, :]
            h_val = tl.load(h_ptr + tl.where(valid, mm, 0), mask=valid, other=0.0)
            acc += tl.sum(h_val * sv_w[None, :], axis=1)

        tl.store(out_ptr + u, acc, mask=mask_u)


def _triton_ok(t: torch.Tensor) -> bool:
    return _HAS_TRITON and t.is_cuda and t.dtype == torch.float32


def project_gkm_to_lmer(
    w: torch.Tensor,
    kept_shifts: torch.Tensor,
    l: int = 11,
    k: int = 7,
    rc_symmetric: bool = True,
    projector: SubsetSumProjector | None = None,
) -> torch.Tensor:
    """Compute v = S_rc M^T w in R^{4^l} from gapped k-mer weights w of shape (n_masks, 4^k).

    Uses the Triton kernel for float32 CUDA tensors up to `_FORWARD_TRITON_MAX_WORK` element
    operations, and the pure-torch shared-partial-sum projector otherwise (larger problems, CPU,
    float64, or Triton not installed).
    """
    n_masks, n_kmers = w.shape
    if n_kmers != (1 << (2 * k)):
        raise ValueError(f"Expected w.shape[1] == 4**k == {1 << (2*k)}, got {n_kmers}.")
    n_lmers = 1 << (2 * l)

    if _triton_ok(w) and n_masks * n_lmers <= _FORWARD_TRITON_MAX_WORK:
        out = torch.empty((n_lmers,), dtype=torch.float32, device=w.device)
        block_u = 1024
        grid = (triton.cdiv(n_lmers, block_u),)
        # Triton launches on torch's *current* CUDA device, not on the tensors' device.
        with torch.cuda.device(w.device):
            _gkm_to_lmer_kernel[grid](
                w.contiguous(),
                kept_shifts.contiguous(),
                out,
                N_LMERS=n_lmers,
                N_MASKS=n_masks,
                K=k,
                KMER_STRIDE=n_kmers,
                BLOCK_U=block_u,
            )
    else:
        proj = projector if projector is not None else _projector_for_shifts(kept_shifts, l)
        out = proj.forward(w)

    if rc_symmetric:
        out = 0.5 * (out + out[rc_lmer_table_long(l, device=w.device)])
    return out


def project_lmer_to_gkm(
    c: torch.Tensor,
    kept_shifts: torch.Tensor,
    gap_shifts: torch.Tensor,
    l: int = 11,
    k: int = 7,
    rc_symmetric: bool = True,
    projector: SubsetSumProjector | None = None,
) -> torch.Tensor:
    """Exact adjoint g = M (S_rc c) of shape (n_masks, 4^k) for c in R^{4^l}.

    Small problems on CUDA use the Triton kernel; large ones (and CPU / float64 / no Triton) use the
    pure-torch shared-partial-sum projector, which is several times faster at l >= 10.
    """
    n_lmers = 1 << (2 * l)
    if c.numel() != n_lmers:
        raise ValueError(f"Expected c.numel() == {n_lmers}, got {c.numel()}.")
    n_masks = kept_shifts.shape[0]
    n_kmers = 1 << (2 * k)
    n_gaps = l - k

    c_eff = c
    if rc_symmetric:
        c_eff = 0.5 * (c + c[rc_lmer_table_long(l, device=c.device)])

    if _triton_ok(c_eff) and n_gaps <= 6 and n_masks * n_lmers <= _ADJOINT_TRITON_MAX_WORK:
        out = torch.empty((n_masks, n_kmers), dtype=torch.float32, device=c_eff.device)
        block_a = 256
        grid = (triton.cdiv(n_kmers, block_a), n_masks)
        with torch.cuda.device(c_eff.device):
            _lmer_to_gkm_kernel[grid](
                c_eff.contiguous(),
                kept_shifts.contiguous(),
                gap_shifts.contiguous(),
                out,
                N_KMERS=n_kmers,
                K=k,
                N_GAPS=n_gaps,
                N_GAP_COMBOS=1 << (2 * n_gaps),
                BLOCK_A=block_a,
            )
        return out

    proj = projector if projector is not None else _projector_for_shifts(kept_shifts, l)
    return proj.adjoint(c_eff.reshape(-1))


class GkmProjectFunction(torch.autograd.Function):
    """Differentiable projection w (n_masks, 4^k) -> v (4^l)."""

    @staticmethod
    def forward(ctx, w, kept_shifts, gap_shifts, l: int, k: int, rc_symmetric: bool):
        ctx.save_for_backward(kept_shifts, gap_shifts)
        ctx.l = l
        ctx.k = k
        ctx.rc_symmetric = rc_symmetric
        ctx.projector = _projector_for_shifts(kept_shifts, l)
        return project_gkm_to_lmer(
            w, kept_shifts, l=l, k=k, rc_symmetric=rc_symmetric, projector=ctx.projector
        )

    @staticmethod
    def backward(ctx, grad_v):
        kept_shifts, gap_shifts = ctx.saved_tensors
        grad_w = project_lmer_to_gkm(
            grad_v,
            kept_shifts,
            gap_shifts,
            l=ctx.l,
            k=ctx.k,
            rc_symmetric=ctx.rc_symmetric,
            projector=ctx.projector,
        )
        return grad_w, None, None, None, None, None


def _pack_lmers_for_sequences(
    seqs_agct: torch.Tensor,
    l: int,
    left_flank: torch.Tensor | None = None,
    right_flank: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return (N, W) int32 tensor of all valid l-mer codes per sequence."""
    s = seqs_agct
    if s.ndim == 1:
        s = s.unsqueeze(0)
    parts = []
    if left_flank is not None and left_flank.numel() > 0:
        lf = left_flank.to(device=s.device, dtype=s.dtype)
        if lf.ndim == 1:
            lf = lf.unsqueeze(0).expand(s.shape[0], -1)
        if lf.shape[1] > l - 1:
            lf = lf[:, -(l - 1) :]
        parts.append(lf)
    parts.append(s)
    if right_flank is not None and right_flank.numel() > 0:
        rf = right_flank.to(device=s.device, dtype=s.dtype)
        if rf.ndim == 1:
            rf = rf.unsqueeze(0).expand(s.shape[0], -1)
        if rf.shape[1] > l - 1:
            rf = rf[:, : l - 1]
        parts.append(rf)
    full = torch.cat(parts, dim=1) if len(parts) > 1 else s
    return pack_lmers_rolling(full, q=4, l=l)


def _acgt_digits_to_agct(
    seqs: np.ndarray | torch.Tensor,
    device: torch.device | str | None,
    *,
    expect_1d: bool = False,
) -> torch.Tensor:
    """Validate ACGT digit codes (0,1,2,3 = A,C,G,T) and convert to internal 2-bit AGCT codes."""
    if isinstance(seqs, torch.Tensor):
        s_t = seqs.to(device=device or seqs.device)
    else:
        arr = np.asarray(seqs)
        if arr.dtype.kind not in "iu":
            raise TypeError(f"Integer digit codes expected, got a NumPy array of dtype {arr.dtype}.")
        if arr.dtype.kind == "u" and arr.dtype.itemsize > 1:
            arr = arr.astype(np.int64)
        s_t = torch.as_tensor(np.ascontiguousarray(arr), device=device or "cpu")
    if s_t.dtype == torch.bool or s_t.is_floating_point() or torch.is_complex(s_t):
        raise TypeError(f"Integer digit codes expected, got a tensor of dtype {s_t.dtype}.")
    if expect_1d:
        if s_t.ndim != 1:
            raise ValueError(f"Expected 1D flank digit codes, got shape {tuple(s_t.shape)}.")
    else:
        if s_t.ndim == 1:
            s_t = s_t.unsqueeze(0)
        if s_t.ndim != 2:
            raise ValueError(f"Expected 1D or 2D sequence digit codes, got shape {tuple(s_t.shape)}.")
    if s_t.numel() > 0 and (int(s_t.min()) < 0 or int(s_t.max()) >= 4):
        raise ValueError("Integer sequence codes must lie in [0, 4) (code i = 'ACGT'[i]).")
    d = s_t.to(dtype=torch.long)
    return torch.where((d == 1) | (d == 2), 3 - d, d)


class PrimalGkmModel:
    """Primal gapped k-mer linear/logistic model collapsed to an exact 4^l lookup table v."""

    def __init__(
        self,
        l: int = 11,
        k: int = 7,
        basis_mode: str = "span_anchored",
        rc_symmetric: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.l = l
        self.k = k
        # Explicit basis name ('gkm' | 'left_anchored' | 'full_span'); legacy 'span_anchored' resolves here.
        self.basis_mode = resolve_basis_mode(basis_mode, "left_anchored")
        self.rc_symmetric = rc_symmetric
        self.device = torch.device(
            "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
        )
        self.dtype = dtype

        kept_np, gap_np = build_gapped_kmer_masks(l=l, k=k, basis_mode=self.basis_mode)
        self.kept_shifts = torch.as_tensor(kept_np, dtype=torch.int32, device=self.device)
        self.gap_shifts = torch.as_tensor(gap_np, dtype=torch.int32, device=self.device)
        self.n_masks = int(kept_np.shape[0])
        self.w: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.bias: float = 0.0
        self.y_transform_meta: dict[str, object] | None = None

    def _to_agct_tensor(self, seqs: str | Sequence[str] | np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(seqs, (torch.Tensor, np.ndarray)):
            return _acgt_digits_to_agct(seqs, self.device)
        if isinstance(seqs, str):
            return torch.as_tensor(encode_seq(seqs), dtype=torch.long, device=self.device).unsqueeze(0)
        return encode_seqs(seqs, device=self.device, dtype=torch.long)

    def _to_flank(self, flank: str | np.ndarray | torch.Tensor | None) -> torch.Tensor | None:
        if flank is None:
            return None
        if isinstance(flank, str):
            if len(flank) == 0:
                return None
            return torch.as_tensor(encode_seq(flank), dtype=torch.long, device=self.device)
        if isinstance(flank, torch.Tensor):
            return None if flank.numel() == 0 else _acgt_digits_to_agct(flank, self.device, expect_1d=True)
        return None if flank.size == 0 else _acgt_digits_to_agct(flank, self.device, expect_1d=True)

    def fit_ridge(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        lam: float = 1e4,
        max_iter: int = 150,
        tol: float = 1e-6,
        left_flank: str | np.ndarray | torch.Tensor | None = None,
        right_flank: str | np.ndarray | torch.Tensor | None = None,
        sample_weight: np.ndarray | torch.Tensor | None = None,
        y_transform: str | None = "none",
        y_clip_quantiles: tuple[float, float] | None = None,
        asinh_cofactor: float | None = None,
        val_frac: float | None = None,
        val_seed: int = 0,
    ) -> dict[str, float | str]:
        """Solve exact primal gkm Ridge regression via matrix-free Conjugate Gradient.

        With ``val_frac`` (e.g. ``0.2``) that share of probes is held out at random
        (``val_seed``; identical/RC-twin sequences stay together), the model is fitted on the rest,
        and the returned dict gains held-out metrics (``val_r``, ``val_rho``, ``val_top_precision``,
        ``val_kmer_median_r``, ``val_kmer_median_rho``, ``val_mse``, ``n_train``, ``n_val``). The
        model then holds the training-part fit; use :func:`gkmpbm.fit_cv` to choose ``lam`` and
        refit on every probe.
        """
        if val_frac is not None:
            from .validation import _fit_with_holdout

            return _fit_with_holdout(
                self,
                self.fit_ridge,
                seqs,
                y,
                val_frac,
                val_seed,
                dict(
                    lam=lam,
                    max_iter=max_iter,
                    tol=tol,
                    left_flank=left_flank,
                    right_flank=right_flank,
                    sample_weight=sample_weight,
                    y_transform=y_transform,
                    y_clip_quantiles=y_clip_quantiles,
                    asinh_cofactor=asinh_cofactor,
                ),
            )
        seqs_t = self._to_agct_tensor(seqs)
        lf = self._to_flank(left_flank)
        rf = self._to_flank(right_flank)
        lmers = _pack_lmers_for_sequences(seqs_t, self.l, lf, rf)  # (N, W) int32
        n_seq, n_win = lmers.shape
        n_lmers = 1 << (2 * self.l)
        chunk = 65536

        y_use, m_name, tr_meta = _prepare_response_fit(
            y, y_transform=y_transform, y_clip_quantiles=y_clip_quantiles, asinh_cofactor=asinh_cofactor
        )
        y_t = torch.as_tensor(y_use, dtype=self.dtype, device=self.device).reshape(-1)
        if y_t.shape[0] != n_seq:
            raise ValueError(f"len(y)={y_t.shape[0]} != N={n_seq}.")
        self.y_transform_meta = tr_meta

        if sample_weight is not None:
            sw = torch.as_tensor(sample_weight, dtype=self.dtype, device=self.device).reshape(-1)
            sw_sum = sw.sum()
            y_mean = (sw * y_t).sum() / sw_sum
        else:
            sw = None
            sw_sum = torch.tensor(float(n_seq), dtype=self.dtype, device=self.device)
            y_mean = y_t.mean()

        y_cent = y_t - y_mean

        def apply_x_raw(v_vec: torch.Tensor) -> torch.Tensor:
            pred = torch.empty((n_seq,), dtype=self.dtype, device=self.device)
            for s0 in range(0, n_seq, chunk):
                s1 = min(n_seq, s0 + chunk)
                pred[s0:s1] = v_vec[lmers[s0:s1].long()].sum(dim=1)
            return pred

        def apply_x_cent(v_vec: torch.Tensor) -> torch.Tensor:
            pred = apply_x_raw(v_vec)
            if sw is not None:
                return pred - (sw * pred).sum() / sw_sum
            return pred - pred.mean()

        def apply_xt_cent(z: torch.Tensor) -> torch.Tensor:
            if sw is not None:
                wz = sw * z
                z_eff = wz - sw * (wz.sum() / sw_sum)
            else:
                z_eff = z - z.mean()
            c = torch.zeros((n_lmers,), dtype=self.dtype, device=self.device)
            for s0 in range(0, n_seq, chunk):
                s1 = min(n_seq, s0 + chunk)
                z_exp = z_eff[s0:s1].unsqueeze(1).expand(s1 - s0, n_win).reshape(-1)
                c.index_add_(0, lmers[s0:s1].reshape(-1).long(), z_exp)
            return c

        def apply_a(w_vec: torch.Tensor) -> torch.Tensor:
            v_p = project_gkm_to_lmer(
                w_vec, self.kept_shifts, l=self.l, k=self.k, rc_symmetric=self.rc_symmetric
            )
            z = apply_x_cent(v_p)
            c = apply_xt_cent(z)
            g = project_lmer_to_gkm(
                c,
                self.kept_shifts,
                self.gap_shifts,
                l=self.l,
                k=self.k,
                rc_symmetric=self.rc_symmetric,
            )
            return g + float(lam) * w_vec

        # Right-hand side b = M S_rc X^T P y
        c_rhs = apply_xt_cent(y_cent)
        b = project_lmer_to_gkm(
            c_rhs,
            self.kept_shifts,
            self.gap_shifts,
            l=self.l,
            k=self.k,
            rc_symmetric=self.rc_symmetric,
        )
        b_norm = float(torch.linalg.vector_norm(b.double()).item())
        w = torch.zeros_like(b)
        if b_norm == 0.0:
            self.w = w
            self.v = torch.zeros((n_lmers,), dtype=torch.float32, device=self.device)
            self.bias = float(y_mean.item())
            return {"iters": 0, "rel_resid": 0.0, "y_transform": m_name}

        r = b.clone()
        p = r.clone()
        rsold = float((r.double() * r.double()).sum().item())
        iters = 0
        rel_resid = 1.0

        for it in range(1, max_iter + 1):
            iters = it
            ap = apply_a(p)
            pap = float((p.double() * ap.double()).sum().item())
            if pap <= 0.0:
                break
            alpha = rsold / pap
            w.add_(p, alpha=alpha)
            if it % 25 == 0:
                r = b - apply_a(w)
            else:
                r.sub_(ap, alpha=alpha)
            rsnew = float((r.double() * r.double()).sum().item())
            rel_resid = math.sqrt(max(rsnew, 0.0)) / b_norm
            if rel_resid < tol:
                break
            beta = rsnew / max(rsold, 1e-30)
            p.mul_(beta).add_(r)
            rsold = rsnew

        self.w = w.detach()
        v_raw = project_gkm_to_lmer(
            self.w, self.kept_shifts, l=self.l, k=self.k, rc_symmetric=self.rc_symmetric
        )
        raw_preds = apply_x_raw(v_raw)
        if sw is not None:
            pred_mean = float(((sw * raw_preds).sum() / sw_sum).item())
        else:
            pred_mean = float(raw_preds.mean().item())
        self.v = v_raw.to(torch.float32).detach()
        self.bias = float(y_mean.item()) - pred_mean
        return {"iters": iters, "rel_resid": rel_resid, "y_transform": m_name}

    def fit_logistic(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        y_bin: np.ndarray | torch.Tensor,
        lam: float = 1e2,
        max_iter: int = 80,
        lr: float = 1.0,
        left_flank: str | np.ndarray | torch.Tensor | None = None,
        right_flank: str | np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Fit binary logistic primal gkm classifier via L-BFGS."""
        self.y_transform_meta = None
        seqs_t = self._to_agct_tensor(seqs)
        lf = self._to_flank(left_flank)
        rf = self._to_flank(right_flank)
        lmers = _pack_lmers_for_sequences(seqs_t, self.l, lf, rf)
        y_t = torch.as_tensor(y_bin, dtype=self.dtype, device=self.device).reshape(-1)
        if y_t.shape[0] != lmers.shape[0]:
            raise ValueError(f"len(y_bin)={y_t.shape[0]} != N={lmers.shape[0]}.")
        n_kmers = 1 << (2 * self.k)

        w_param = nn.Parameter(
            torch.zeros((self.n_masks, n_kmers), dtype=self.dtype, device=self.device)
        )
        p_pos = float(y_t.mean().clamp(1e-5, 1.0 - 1e-5).item())
        b_param = nn.Parameter(
            torch.tensor(math.log(p_pos / (1.0 - p_pos)), dtype=self.dtype, device=self.device)
        )
        opt = torch.optim.LBFGS(
            [w_param, b_param],
            lr=lr,
            max_iter=max_iter,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        bce = nn.BCEWithLogitsLoss(reduction="sum")
        last_loss = {"val": float("nan")}

        def closure():
            opt.zero_grad()
            v_cur = GkmProjectFunction.apply(
                w_param, self.kept_shifts, self.gap_shifts, self.l, self.k, self.rc_symmetric
            )
            logits = v_cur[lmers.long()].sum(dim=1) + b_param
            loss = bce(logits, y_t) + 0.5 * float(lam) * (w_param * w_param).sum()
            loss.backward()
            last_loss["val"] = float(loss.item())
            return loss

        opt.step(closure)
        self.w = w_param.detach()
        self.v = project_gkm_to_lmer(
            self.w, self.kept_shifts, l=self.l, k=self.k, rc_symmetric=self.rc_symmetric
        ).to(torch.float32).detach()
        self.bias = float(b_param.detach().item())
        return {"loss": last_loss["val"]}

    @torch.no_grad()
    def predict(
        self,
        seqs: Sequence[str] | np.ndarray | torch.Tensor,
        left_flank: str | np.ndarray | torch.Tensor | None = None,
        right_flank: str | np.ndarray | torch.Tensor | None = None,
        inverse_transform: bool = False,
    ) -> torch.Tensor:
        """Predict S(s) + bias for each sequence (optionally mapped back to raw y units)."""
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        seqs_t = self._to_agct_tensor(seqs)
        lf = self._to_flank(left_flank)
        rf = self._to_flank(right_flank)
        lmers = _pack_lmers_for_sequences(seqs_t, self.l, lf, rf)
        n_seq = lmers.shape[0]
        preds = torch.empty((n_seq,), dtype=torch.float32, device=self.device)
        chunk = 65536
        for s0 in range(0, n_seq, chunk):
            s1 = min(n_seq, s0 + chunk)
            preds[s0:s1] = self.v[lmers[s0:s1].long()].sum(dim=1) + self.bias
        if inverse_transform and self.y_transform_meta is not None:
            return inverse_transform_response(preds, self.y_transform_meta).to(
                device=self.device, dtype=torch.float32
            )
        return preds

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
                preds = self.predict(sub_m).detach().cpu().numpy().astype(np.float64)
                for out_i, val in zip(idxs, preds):
                    out[out_i] = val
                continue

            # Exact marginalisation over all flanking contexts and alignments (no sampling).
            marg = short_motif_marginals(self.v, q=4, l=self.l, m=m_len)
            codes = motif_codes(encode_seqs(sub_m, device=self.v.device), q=4)
            vals = (self.bias + marg[codes]).cpu().numpy().astype(np.float64)
            for out_i, val in zip(idxs, vals):
                out[out_i] = val
        return out

    @torch.no_grad()
    def top_lmers(self, top_n: int = 50, canonical_ds: bool = True) -> pd.DataFrame:
        """Return top-scoring l-mers from the collapsed 4^l lookup table v."""
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        v_np = self.v.detach().cpu().numpy().astype(np.float64)
        rc_np = rc_lmer_table(self.l, device="cpu").numpy().astype(np.int64)
        u_all = np.arange(v_np.size, dtype=np.int64)
        if canonical_ds and self.rc_symmetric:
            cand = u_all[u_all <= rc_np]
        else:
            cand = u_all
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
                    "lmer": decode_lmer_agct(ui, l=self.l),
                    "rc_lmer": decode_lmer_agct(ri, l=self.l),
                    "weight_v": float(v_np[ui]),
                }
            )
        return pd.DataFrame(rows)

    def to_oracle(
        self,
        left_flank: str | torch.Tensor | None = None,
        right_flank: str | torch.Tensor | None = None,
    ) -> "AdditiveLmerOracle":
        """Wrap the collapsed lookup table v as a differentiable tangermeme/ledidi oracle."""
        if self.v is None:
            raise RuntimeError("Model has not been fitted yet.")
        return AdditiveLmerOracle(
            v=self.v,
            bias=self.bias,
            l=self.l,
            left_flank=left_flank,
            right_flank=right_flank,
        )

    def save(self, path: str | Path) -> None:
        """Save fitted PrimalGkmModel checkpoint portably (CPU tensors)."""
        if self.v is None or self.w is None:
            raise RuntimeError("Cannot save an unfitted PrimalGkmModel.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "PrimalGkmModel",
                "q": 4,
                "l": self.l,
                "k": self.k,
                "basis_mode": self.basis_mode,
                "rc_symmetric": self.rc_symmetric,
                "w": self.w.detach().cpu(),
                "v": self.v.detach().cpu(),
                "bias": float(self.bias),
                "y_transform_meta": self.y_transform_meta,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path | dict, device: torch.device | str | None = None) -> "PrimalGkmModel":
        """Load a saved PrimalGkmModel checkpoint (a path, or a dict from `load_checkpoint`) onto `device`."""
        ck = path if isinstance(path, dict) else load_checkpoint(path)
        model = cls(
            l=int(ck["l"]),
            k=int(ck["k"]),
            basis_mode=str(ck.get("basis_mode", "span_anchored")),
            rc_symmetric=bool(ck.get("rc_symmetric", True)),
            device=device,
        )
        model.w = ck["w"].to(device=model.device, dtype=model.dtype)
        model.v = ck["v"].to(device=model.device, dtype=torch.float32)
        model.bias = float(ck["bias"])
        model.y_transform_meta = ck.get("y_transform_meta")
        return model


def _gkm_mismatch_weights(l: int, k: int, d: int) -> np.ndarray:
    """Exact gapped k-mer mismatch polynomial h_m = C(l - m, k) for 0 <= m <= d."""
    h = np.zeros(l + 1, dtype=np.float32)
    for m in range(min(d, l - k) + 1):
        h[m] = float(math.comb(l - m, k))
    return h


def load_lsgkm_model(
    path: str | Path,
    device: torch.device | str | None = None,
    normalize_sv: bool = False,
) -> tuple[torch.Tensor, float, dict]:
    """Parse an lsgkm .model.txt file and collapse it into an exact (4^l,) float32 table v.

    Supports unweighted linear gapped k-mer kernels ('gkm', 'est_gkm'). Position-weighted ('wgkm')
    and RBF kernels raise a ValueError: they do not collapse to a position-invariant 4^l table.
    Returns (v, bias=-rho, metadata_dict).
    """
    dev = torch.device(
        "cuda" if (device is None and torch.cuda.is_available()) else (device or "cpu")
    )
    meta: dict[str, object] = {}
    sv_alphas: list[float] = []
    sv_seqs: list[str] = []

    with open(path, "r", encoding="ascii") as fh:
        in_sv = False
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if not in_sv:
                if line == "SV":
                    in_sv = True
                    continue
                parts = line.split()
                key = parts[0]
                if key in ("L", "k", "d", "nr_class", "total_sv"):
                    meta[key] = int(parts[1])
                elif key in ("rho", "gamma"):
                    meta[key] = float(parts[1])
                else:
                    meta[key] = " ".join(parts[1:])
            else:
                parts = line.split()
                alpha = float(parts[0])
                seq = parts[1].split("#")[0].upper()
                sv_alphas.append(alpha)
                sv_seqs.append(seq)

    kernel_type = str(meta.get("kernel_type", "gkm")).lower()
    if "rbf" in kernel_type or "wgkm" in kernel_type:
        raise ValueError(
            f"lsgkm kernel_type={kernel_type!r} cannot collapse exactly to a position-invariant 4^l table; "
            "only unweighted linear gkm models are supported."
        )
    l = int(meta["L"])
    k = int(meta["k"])
    d = int(meta.get("d", l - k))
    rho = float(meta.get("rho", 0.0))
    label_parts = str(meta.get("label", "1 -1")).split()
    label_sign = -1.0 if (label_parts and label_parts[0] == "-1") else 1.0
    rho *= label_sign
    if label_sign < 0.0:
        sv_alphas = [-a for a in sv_alphas]

    h_np = _gkm_mismatch_weights(l=l, k=k, d=d)
    rc_idx = rc_lmer_table(l=l, device="cpu").numpy()

    # Aggregate support vector l-mer counts (+ RC) into a compact dict of unique SV l-mers
    lmer_weights: dict[int, float] = {}
    for alpha, seq in zip(sv_alphas, sv_seqs):
        if len(seq) < l:
            continue
        arr = encode_seq(seq)
        codes = extract_ref_lmers(torch.as_tensor(arr, dtype=torch.long).unsqueeze(0), l=l)[
            0, l - 1 :
        ].numpy()
        scale = 1.0
        if normalize_sv:
            # Self-kernel K_raw(x, x) over both strands
            both = np.concatenate([codes, rc_idx[codes]])
            diff = both[:, None] ^ both[None, :]
            neq = (diff | (diff >> 1)) & sum(1 << (2 * i) for i in range(l))
            mm = np.zeros_like(neq, dtype=np.int32)
            for bit in range(l):
                mm += (neq >> (2 * bit)) & 1
            k_self = float(np.sum(h_np[np.minimum(mm, l)]))
            if k_self > 0.0:
                scale = 1.0 / math.sqrt(k_self)
        eff_alpha = alpha * scale
        for u in codes:
            ui = int(u)
            ru = int(rc_idx[ui])
            lmer_weights[ui] = lmer_weights.get(ui, 0.0) + eff_alpha
            lmer_weights[ru] = lmer_weights.get(ru, 0.0) + eff_alpha

    n_lmers = 1 << (2 * l)
    if not lmer_weights:
        return torch.zeros((n_lmers,), dtype=torch.float32, device=dev), -rho, meta

    sv_codes_t = torch.tensor(list(lmer_weights.keys()), dtype=torch.int32, device=dev)
    sv_w_t = torch.tensor(list(lmer_weights.values()), dtype=torch.float32, device=dev)
    h_t = torch.as_tensor(h_np, dtype=torch.float32, device=dev)
    mask_lowbits = sum(1 << (2 * i) for i in range(l))

    if _HAS_TRITON and dev.type == "cuda":
        v = torch.empty((n_lmers,), dtype=torch.float32, device=dev)
        block_u = 256
        grid = (triton.cdiv(n_lmers, block_u),)
        # Triton launches on torch's *current* CUDA device, not on the tensors' device.
        with torch.cuda.device(dev):
            _lsgkm_eval_kernel[grid](
                sv_codes_t,
                sv_w_t,
                h_t,
                v,
                N_LMERS=n_lmers,
                N_SV=int(sv_codes_t.numel()),
                MAX_D=min(d, l - k),
                MASK_LOWBITS=mask_lowbits,
                BLOCK_U=block_u,
                BLOCK_SV=64,
            )
    else:
        u_all = torch.arange(n_lmers, dtype=torch.int32, device=dev)
        v = torch.zeros((n_lmers,), dtype=torch.float32, device=dev)
        chunk = 4096
        for start in range(0, n_lmers, chunk):
            u_c = u_all[start : start + chunk]
            diff = u_c[:, None] ^ sv_codes_t[None, :]
            neq = (diff | (diff >> 1)) & mask_lowbits
            # SWAR bitcount in int64
            x = neq.to(torch.int64)
            mm = torch.zeros_like(x)
            for bit in range(l):
                mm = mm + ((x >> (2 * bit)) & 1)
            valid = mm <= min(d, l - k)
            h_vals = torch.where(valid, h_t[mm.clamp(max=l)], torch.zeros_like(sv_w_t[0]))
            v[start : start + chunk] = (h_vals * sv_w_t[None, :]).sum(dim=1)

    return v, -rho, meta


class _AdditiveLmerFn(torch.autograd.Function):
    """Exact multilinear forward/backward of S(X) at discrete straight-through one-hot inputs."""

    @staticmethod
    def forward(
        ctx,
        x_acgt: torch.Tensor,
        v: torch.Tensor,
        bias: torch.Tensor,
        l: int,
        left_flank: torch.Tensor,
        right_flank: torch.Tensor,
    ) -> torch.Tensor:
        if x_acgt.ndim != 3 or x_acgt.shape[1] != 4:
            raise ValueError(f"Expected (B, 4, L) tensor, got {tuple(x_acgt.shape)}.")
        bsz, _, seq_len = x_acgt.shape
        seqs_agct = acgt_onehot_to_seqs(x_acgt)  # (B, L)

        l_left = int(left_flank.numel())
        l_right = int(right_flank.numel())
        parts = []
        if l_left > 0:
            parts.append(left_flank.unsqueeze(0).expand(bsz, -1))
        parts.append(seqs_agct)
        if l_right > 0:
            parts.append(right_flank.unsqueeze(0).expand(bsz, -1))
        full_seqs = torch.cat(parts, dim=1) if len(parts) > 1 else seqs_agct

        ref_lmers = extract_ref_lmers(full_seqs, l=l)  # (B, L_tot) int32
        scores = v[ref_lmers[:, l - 1 :].long()].sum(dim=1, keepdim=True) + bias

        ctx.save_for_backward(ref_lmers, v)
        ctx.l = l
        ctx.seq_len = seq_len
        ctx.l_left = l_left
        return scores

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ref_lmers, v = ctx.saved_tensors
        l = ctx.l
        seq_len = ctx.seq_len
        l_left = ctx.l_left
        bsz, l_tot = ref_lmers.shape

        # Accumulate dS / dX in AGCT channel order: (B, 4, L)
        grad_agct = torch.zeros((bsz, 4, seq_len), dtype=v.dtype, device=v.device)
        cand = torch.arange(4, dtype=torch.int32, device=v.device)  # (4,)

        for j in range(l):
            # Mutable pos p maps to window end t = l_left + p + j
            # Valid when l - 1 <= l_left + p + j <= l_tot - 1
            p_start = max(0, (l - 1) - l_left - j)
            p_end = min(seq_len, l_tot - l_left - j)
            if p_start >= p_end:
                continue
            t_start = l_left + p_start + j
            t_end = l_left + p_end + j
            win = ref_lmers[:, t_start:t_end]  # (B, P)
            shift = 2 * j
            clear_mask = ~(3 << shift)
            cleared = win & clear_mask  # (B, P)
            mut_codes = cleared.unsqueeze(1) | (cand.view(1, 4, 1) << shift)  # (B, 4, P)
            grad_agct[:, :, p_start:p_end] += v[mut_codes.long()]

        # Convert channel order AGCT -> ACGT via involution [0, 2, 1, 3]
        perm = torch.tensor(AGCT_TO_ACGT, dtype=torch.long, device=v.device)
        grad_acgt = grad_agct[:, perm, :] * grad_output.to(v.dtype).unsqueeze(-1)
        return grad_acgt.to(grad_output.dtype), None, None, None, None, None


class AdditiveLmerOracle(nn.Module):
    """Differentiable tangermeme/ledidi-compatible wrapper around an l-mer lookup table v."""

    def __init__(
        self,
        v: torch.Tensor | np.ndarray,
        bias: float = 0.0,
        l: int = 11,
        left_flank: str | np.ndarray | torch.Tensor | None = None,
        right_flank: str | np.ndarray | torch.Tensor | None = None,
    ):
        super().__init__()
        v_t = torch.as_tensor(v, dtype=torch.float32).clone()
        if v_t.numel() != (1 << (2 * l)):
            raise ValueError(f"Expected v.numel() == {1 << (2*l)}, got {v_t.numel()}.")
        self.l = l
        self.register_buffer("v", v_t)
        self.register_buffer("bias", torch.tensor(float(bias), dtype=torch.float32))

        lf = self._encode_flank(left_flank)
        rf = self._encode_flank(right_flank)
        if lf.numel() > l - 1:
            lf = lf[-(l - 1) :].contiguous()
        if rf.numel() > l - 1:
            rf = rf[: l - 1].contiguous()
        self.register_buffer("left_flank", lf)
        self.register_buffer("right_flank", rf)

    @staticmethod
    def _encode_flank(flank: str | np.ndarray | torch.Tensor | None) -> torch.Tensor:
        if flank is None:
            return torch.empty((0,), dtype=torch.long)
        if isinstance(flank, str):
            if len(flank) == 0:
                return torch.empty((0,), dtype=torch.long)
            return torch.as_tensor(encode_seq(flank), dtype=torch.long)
        if isinstance(flank, torch.Tensor):
            if flank.numel() == 0:
                return torch.empty((0,), dtype=torch.long)
        elif flank.size == 0:
            return torch.empty((0,), dtype=torch.long)
        return _acgt_digits_to_agct(flank, "cpu", expect_1d=True).clone()

    def forward(self, x_acgt: torch.Tensor) -> torch.Tensor:
        return _AdditiveLmerFn.apply(
            x_acgt, self.v, self.bias, self.l, self.left_flank, self.right_flank
        )

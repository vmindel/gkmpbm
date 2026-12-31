"""Held-out validation, fit-quality metrics and penalty selection for PBM models.

Three layers, each usable on its own:

* :func:`pbm_fit_metrics` — metrics for any pair of observed / predicted probe intensities:
  Pearson r, Spearman rho, precision among the top-scoring probes, and agreement of the
  double-stranded k-mer medians.
* :func:`evaluate_pbm_model` — the same metrics for a fitted model on a set of probes, in the units
  the model was fitted in (its response transform is applied to ``y`` first).
* :func:`fit_cv` — fit on a random training part, score the held-out part (one split or K folds),
  optionally over a grid of penalties, pick the best penalty and refit on all probes.

``OccupancyGkmModel.fit(..., val_frac=0.2)`` and ``QaryPrimalGkmModel.fit_ridge(..., val_frac=0.2)``
are shortcuts for the single-split case without a grid and without a refit.

Probes with identical sequences (technical replicates) are always kept on the same side of a split,
so replicate spots cannot leak from the training part into the held-out part.
"""

from __future__ import annotations

import inspect
import math
import numbers
import time
import warnings
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from .lmer_table import PrimalGkmModel, transform_response
from .pbm import DNA4_ALPHABET, DNA4_COMP, _as_digit_tensor, encode_qary_seqs, rc_qary_lmer_table

__all__ = [
    "DEFAULT_LAM_GRIDS",
    "FIT_SELECT_METRICS",
    "evaluate_pbm_model",
    "fit_cv",
    "kmer_median_table",
    "pbm_fit_metrics",
]

# Metrics `fit_cv(select_by=...)` can optimise ("mse" is minimised, the others are maximised).
FIT_SELECT_METRICS = ("r", "rho", "top_precision", "kmer_median_r", "kmer_median_rho", "mse")

# Penalty grids tried by `fit_cv(lam="auto")`, around each model type's default.
DEFAULT_LAM_GRIDS: dict[str, tuple[float, ...]] = {
    "occupancy": (50.0, 100.0, 200.0, 400.0, 800.0),
    "ridge": (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5),
}

_STATE_ATTRS = ("w", "v", "mu", "c0", "c1", "alpha_pos", "bias", "y_transform_meta", "pwm", "mu_fwd", "mu_rev")


# --------------------------------------------------------------------------- small helpers


def _model_alphabet(model: object) -> tuple[int, str, tuple[int, ...]]:
    if isinstance(model, PrimalGkmModel):
        return 4, DNA4_ALPHABET, DNA4_COMP
    return int(model.q), str(model.alphabet), tuple(int(c) for c in model.comp)  # type: ignore[attr-defined]


def _public_digits(seqs: Sequence[str] | np.ndarray | torch.Tensor, alphabet: str) -> np.ndarray:
    """(N, L) uint8 digit codes in alphabet order for strings or integer arrays / tensors."""
    if isinstance(seqs, (np.ndarray, torch.Tensor)):
        d = _as_digit_tensor(seqs, q=len(alphabet), alphabet=alphabet, device="cpu")
        return np.ascontiguousarray(d.cpu().numpy().astype(np.uint8))
    return np.ascontiguousarray(encode_qary_seqs(seqs, alphabet=alphabet))


def _take(seqs: Sequence[str] | np.ndarray | torch.Tensor, idx: np.ndarray):
    """Rows ``idx`` of a probe container, in the container's own type."""
    if isinstance(seqs, torch.Tensor):
        return seqs[torch.as_tensor(idx, dtype=torch.long, device=seqs.device)]
    if isinstance(seqs, np.ndarray):
        return seqs[idx]
    return [seqs[int(i)] for i in idx]


def _as_y(y: np.ndarray | torch.Tensor | Sequence[float]) -> np.ndarray:
    if isinstance(y, torch.Tensor):
        return y.detach().cpu().to(torch.float64).numpy().reshape(-1)
    return np.asarray(y, dtype=np.float64).reshape(-1)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    a0 = a - a.mean()
    b0 = b - b.mean()
    den = math.sqrt(float(a0 @ a0) * float(b0 @ b0))
    return float(a0 @ b0) / den if den > 0.0 else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    return _pearson(rankdata(a), rankdata(b))


def _assert_finite_y(y_arr: np.ndarray, name: str = "y") -> None:
    if y_arr.size > 0 and not np.all(np.isfinite(y_arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")


def _precheck_response_domain(y_all: np.ndarray, fit_kwargs: dict[str, object]) -> None:
    yt = fit_kwargs.get("y_transform", "none")
    if yt is None:
        return
    m = str(yt).strip().lower()
    if fit_kwargs.get("y_clip_quantiles") is None and m in ("log", "log1p", "log2", "sqrt"):
        transform_response(y_all, method=m)


def _duplicate_groups(
    digits: np.ndarray,
    comp: Sequence[int] | None = None,
    rc_symmetric: bool = True,
) -> np.ndarray:
    """Group id per probe; identical probes (and reverse-complement twins when ``rc_symmetric``) share one id."""
    n, seq_len = digits.shape
    if n == 0 or seq_len == 0:
        return np.zeros(n, dtype=np.int64)
    canon = np.ascontiguousarray(digits, dtype=np.uint8)
    if rc_symmetric and comp is not None:
        rc_digits = np.asarray(comp, dtype=np.uint8)[canon[:, ::-1]]
        diff = canon != rc_digits
        has_diff = diff.any(axis=1)
        first_diff = np.argmax(diff, axis=1)
        ar = np.arange(n)
        use_rc = has_diff & (rc_digits[ar, first_diff] < canon[ar, first_diff])
        canon = np.ascontiguousarray(np.where(use_rc[:, None], rc_digits, canon), dtype=np.uint8)
    rows = canon.view(np.dtype((np.void, seq_len))).reshape(-1)
    _, inv = np.unique(rows, return_inverse=True)
    return inv.astype(np.int64).reshape(-1)


def _holdout_split(groups: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random (train_idx, val_idx) with about ``val_frac`` of the probes held out, whole groups at a time."""
    n = int(groups.shape[0])
    if not (0.0 < float(val_frac) < 1.0):
        raise ValueError(f"Expected 0 < val_frac < 1, got {val_frac}.")
    n_groups = int(groups.max()) + 1 if n > 0 else 0
    if n_groups < 2:
        raise ValueError("A held-out split needs at least two distinct probe sequences.")
    sizes = np.bincount(groups, minlength=n_groups)
    order = np.random.default_rng(seed).permutation(n_groups)
    filled = np.cumsum(sizes[order])
    target = float(val_frac) * n
    idx = int(np.searchsorted(filled, target, side="left"))
    cand = [c for c in (idx, idx + 1) if 1 <= c <= n_groups - 1]
    n_val_groups = min(cand, key=lambda c: abs(float(filled[c - 1]) - target)) if cand else 1
    in_val = np.zeros(n_groups, dtype=bool)
    in_val[order[:n_val_groups]] = True
    is_val = in_val[groups]
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def _kfold_splits(groups: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_groups = int(groups.max()) + 1 if groups.size > 0 else 0
    if isinstance(n_folds, bool) or not isinstance(n_folds, numbers.Integral) or int(n_folds) < 2:
        raise ValueError(f"Expected integer n_folds >= 2, got {n_folds!r}.")
    nf = int(n_folds)
    if n_groups < nf:
        raise ValueError(f"n_folds={nf} needs at least that many distinct probe sequences, got {n_groups}.")
    fold_of_group = np.empty(n_groups, dtype=np.int64)
    fold_of_group[np.random.default_rng(seed).permutation(n_groups)] = np.arange(n_groups) % nf
    fold = fold_of_group[groups]
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(nf)]


# --------------------------------------------------------------------------- metrics


def _kmer_occurrences(
    digits: np.ndarray,
    k: int,
    q: int,
    comp: Sequence[int],
    rc_symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """(k-mer code, probe row) pairs, each k-mer counted once per probe (canonical DS when ``rc_symmetric``)."""
    n, seq_len = digits.shape
    n_win = seq_len - k + 1
    codes = np.zeros((n, n_win), dtype=np.int64)
    for p in range(k):
        codes = codes * q + digits[:, p : p + n_win]
    if rc_symmetric:
        rc_tbl = rc_qary_lmer_table(q, k, comp, device="cpu").numpy()
        canon_tbl = np.minimum(np.arange(q**k, dtype=np.int64), rc_tbl)
        mapped = canon_tbl[codes]
    else:
        mapped = codes
    c_sorted = np.sort(mapped, axis=1)
    keep = np.ones_like(c_sorted, dtype=bool)
    if n_win > 1:
        keep[:, 1:] = c_sorted[:, 1:] != c_sorted[:, :-1]
    rows = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], c_sorted.shape)[keep]
    return c_sorted[keep], rows


def _group_medians(codes: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unique codes ascending, median of vals per code, count per code)."""
    order = np.lexsort((vals, codes))
    c = codes[order]
    v = vals[order]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]) if c.size else np.empty(0, dtype=np.int64)
    counts = np.diff(np.r_[starts, c.size])
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    return c[starts], 0.5 * (v[lo] + v[hi]), counts


def _auto_kmer_k(
    n_probes: int, seq_len: int, q: int, l_model: int | None, rc_symmetric: bool = True
) -> int | None:
    """Largest k (at most 8 and the model's l) whose k-mers each sit on about 8+ probes."""
    k_max = min(8, seq_len, int(l_model) if l_model else 8)
    strand_mult = 2.0 if rc_symmetric else 1.0
    for k in range(k_max, 1, -1):
        if n_probes * (seq_len - k + 1) * strand_mult / float(q**k) >= 8.0:
            return k
    return None


def kmer_median_table(
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    y_true: np.ndarray | torch.Tensor | Sequence[float],
    y_pred: np.ndarray | torch.Tensor | Sequence[float] | None = None,
    *,
    k: int,
    alphabet: str = DNA4_ALPHABET,
    comp: Sequence[int] = DNA4_COMP,
    min_count: int = 5,
    rc_symmetric: bool = True,
) -> pd.DataFrame:
    """Median intensity of the probes that contain each k-mer.

    When ``rc_symmetric=True`` (default), a k-mer and its reverse complement are one entry (named by
    the smaller of the two; palindromes are included), and a probe counts once per k-mer however
    often it holds it. Returns one row per k-mer found on at least ``min_count`` probes: ``kmer``,
    ``n_probes``, ``median_obs`` and, when ``y_pred`` is given, ``median_pred``.
    """
    alpha_u = alphabet.upper()
    q = len(alpha_u)
    digits = _public_digits(seqs, alpha_u)
    yt = _as_y(y_true)
    _assert_finite_y(yt, "y_true")
    if digits.shape[0] != yt.shape[0]:
        raise ValueError(f"seqs has {digits.shape[0]} probes and y_true has {yt.shape[0]}.")
    if int(k) < 1 or int(k) > digits.shape[1]:
        raise ValueError(f"Expected 1 <= k <= probe length {digits.shape[1]}, got {k}.")
    if int(min_count) < 1:
        raise ValueError(f"Expected min_count >= 1, got {min_count}.")
    codes, rows = _kmer_occurrences(digits, int(k), q, comp, rc_symmetric=rc_symmetric)
    uniq, med_true, counts = _group_medians(codes, yt[rows])
    use = counts >= int(min_count)
    place = q ** np.arange(int(k) - 1, -1, -1, dtype=np.int64)
    letters = np.frombuffer(alpha_u.encode("ascii"), dtype=np.uint8)[(uniq[use][:, None] // place[None, :]) % q]
    out = pd.DataFrame(
        {
            "kmer": [row.tobytes().decode("ascii") for row in letters],
            "n_probes": counts[use],
            "median_obs": med_true[use],
        }
    )
    if y_pred is not None:
        yp = _as_y(y_pred)
        _assert_finite_y(yp, "y_pred")
        if yp.shape[0] != yt.shape[0]:
            raise ValueError(f"y_true has {yt.shape[0]} entries and y_pred has {yp.shape[0]}.")
        out["median_pred"] = _group_medians(codes, yp[rows])[1][use]
    return out


def _top_k_weights(arr: np.ndarray, k: int) -> np.ndarray:
    """Exact tie-averaged membership probabilities for the top-k largest entries."""
    n_a = int(arr.size)
    thresh = float(np.partition(arr, n_a - k)[n_a - k])
    above = arr > thresh
    eq = arr == thresh
    n_above = int(above.sum())
    n_eq = int(eq.sum())
    w = np.zeros(n_a, dtype=np.float64)
    w[above] = 1.0
    if n_eq > 0 and k > n_above:
        w[eq] = float(k - n_above) / float(n_eq)
    return w


def pbm_fit_metrics(
    y_true: np.ndarray | torch.Tensor | Sequence[float],
    y_pred: np.ndarray | torch.Tensor | Sequence[float],
    *,
    seqs: Sequence[str] | np.ndarray | torch.Tensor | None = None,
    alphabet: str = DNA4_ALPHABET,
    comp: Sequence[int] = DNA4_COMP,
    kmer_k: int | None = None,
    top_frac: float = 0.01,
    min_kmer_count: int = 5,
    rc_symmetric: bool = True,
) -> dict[str, float | int | None]:
    """Agreement between observed and predicted probe intensities.

    Returns a flat dict:

    * ``n`` — number of probes; ``r`` — Pearson correlation; ``rho`` — Spearman rank correlation;
      ``mse`` — mean squared error.
    * ``top_frac``, ``top_precision`` — tie-averaged share of the ``ceil(top_frac * n)`` probes
      with the highest prediction that are also among the same number of brightest observed probes
      (``nan`` if either vector is constant or non-finite).
    * ``kmer_k``, ``n_kmers``, ``kmer_median_r``, ``kmer_median_rho`` (when ``seqs`` and ``kmer_k``
      are given) — for every k-mer (canonical double-stranded when ``rc_symmetric=True``) on at
      least ``min_kmer_count`` of these probes, the median observed intensity against the median
      prediction; Pearson and Spearman across k-mers.
    """
    yt = _as_y(y_true)
    yp = _as_y(y_pred)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true has {yt.shape[0]} entries and y_pred has {yp.shape[0]}.")
    if not (0.0 < float(top_frac) < 1.0):
        raise ValueError(f"Expected 0 < top_frac < 1, got {top_frac}.")
    n = int(yt.shape[0])
    finite_both = n > 0 and bool(np.all(np.isfinite(yt)) and np.all(np.isfinite(yp)))
    out: dict[str, float | int | None] = {
        "n": n,
        "r": _pearson(yt, yp) if finite_both else float("nan"),
        "rho": _spearman(yt, yp) if finite_both else float("nan"),
        "mse": float(np.mean((yt - yp) ** 2)) if finite_both else float("nan"),
        "top_frac": float(top_frac),
    }
    if finite_both and float(yp.max()) > float(yp.min()) and float(yt.max()) > float(yt.min()):
        n_top = max(1, int(math.ceil(float(top_frac) * n)))
        w_pred = _top_k_weights(yp, n_top)
        w_true = _top_k_weights(yt, n_top)
        out["top_precision"] = float((w_pred * w_true).sum() / float(n_top))
    else:
        out["top_precision"] = float("nan")

    if seqs is not None and kmer_k is not None:
        tab = kmer_median_table(
            seqs,
            yt,
            yp,
            k=int(kmer_k),
            alphabet=alphabet,
            comp=comp,
            min_count=min_kmer_count,
            rc_symmetric=rc_symmetric,
        )
        med_true = tab["median_obs"].to_numpy(dtype=np.float64)
        med_pred = tab["median_pred"].to_numpy(dtype=np.float64)
        out["kmer_k"] = int(kmer_k)
        out["n_kmers"] = int(len(tab))
        out["kmer_median_r"] = _pearson(med_true, med_pred)
        out["kmer_median_rho"] = _spearman(med_true, med_pred)
    return out


@torch.no_grad()
def evaluate_pbm_model(
    model: object,
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor | Sequence[float],
    *,
    kmer_k: int | str | None = "auto",
    top_frac: float = 0.01,
    min_kmer_count: int = 5,
    left_flank: str | None = None,
    right_flank: str | None = None,
    return_predictions: bool = False,
) -> dict[str, float | int | None] | tuple[dict[str, float | int | None], np.ndarray, np.ndarray]:
    """Score a fitted model on probes it may or may not have seen (see :func:`pbm_fit_metrics`).

    ``y`` is given in its original units. Metrics are computed in the units the model was fitted in:
    if it was fitted with a response transform or quantile clip, the same transform is applied to
    ``y`` first, and ``r_raw`` additionally reports the Pearson correlation between the
    inverse-transformed predictions and the original ``y``.

    ``kmer_k="auto"`` picks the largest k (at most 8 and the model's ``l`` / ``motif_len``) whose
    k-mers each sit on roughly eight or more of these probes; ``None`` skips the k-mer metrics.
    """
    q, alphabet, comp = _model_alphabet(model)
    rc_sym = bool(getattr(model, "rc_symmetric", True))
    y_raw = _as_y(y)
    _assert_finite_y(y_raw, "y")
    pred_sig = inspect.signature(model.predict).parameters  # type: ignore[attr-defined]
    pred_kw: dict[str, object] = {}
    if left_flank is not None and "left_flank" in pred_sig:
        pred_kw["left_flank"] = left_flank
    if right_flank is not None and "right_flank" in pred_sig:
        pred_kw["right_flank"] = right_flank
    pred_t = model.predict(seqs, **pred_kw)  # type: ignore[attr-defined]
    pred = pred_t.detach().cpu().to(torch.float64).numpy()
    if pred.shape[0] != y_raw.shape[0]:
        raise ValueError(f"y has {y_raw.shape[0]} entries for {pred.shape[0]} probes.")
    meta = getattr(model, "y_transform_meta", None)
    y_fit = np.asarray(transform_response(y_raw, meta=meta), dtype=np.float64) if meta is not None else y_raw
    digits = _public_digits(seqs, alphabet)
    if left_flank or right_flank:
        lf_s = left_flank.strip().upper() if isinstance(left_flank, str) else ""
        rf_s = right_flank.strip().upper() if isinstance(right_flank, str) else ""
        parts = []
        if lf_s:
            lf_d = encode_qary_seqs([lf_s], alphabet=alphabet)[0]
            parts.append(np.broadcast_to(lf_d, (digits.shape[0], lf_d.size)))
        parts.append(digits)
        if rf_s:
            rf_d = encode_qary_seqs([rf_s], alphabet=alphabet)[0]
            parts.append(np.broadcast_to(rf_d, (digits.shape[0], rf_d.size)))
        digits = np.concatenate(parts, axis=1)
    l_model = getattr(model, "l", getattr(model, "motif_len", None))
    if kmer_k == "auto":
        k_use = _auto_kmer_k(digits.shape[0], digits.shape[1], q, l_model, rc_symmetric=rc_sym)
    elif kmer_k is None:
        k_use = None
    else:
        k_use = int(kmer_k)
    out = pbm_fit_metrics(
        y_fit,
        pred,
        seqs=digits if k_use is not None else None,
        alphabet=alphabet,
        comp=comp,
        kmer_k=k_use,
        top_frac=top_frac,
        min_kmer_count=min_kmer_count,
        rc_symmetric=rc_sym,
    )
    if meta is not None:
        from .lmer_table import inverse_transform_response

        pred_raw = np.asarray(inverse_transform_response(pred, meta), dtype=np.float64)
        out["r_raw"] = _pearson(y_raw, pred_raw)
    if return_predictions:
        return out, y_fit, pred
    return out


# --------------------------------------------------------------------------- fitting with held-out probes


def _fit_method(model: object):
    """(bound fit function, kind) where kind is 'ridge' for the linear models and 'occupancy' otherwise."""
    if hasattr(model, "fit_ridge"):
        return model.fit_ridge, "ridge"  # type: ignore[attr-defined]
    if hasattr(model, "fit"):
        return model.fit, "occupancy"  # type: ignore[attr-defined]
    raise TypeError(f"{type(model).__name__} has neither fit nor fit_ridge.")


def _snapshot(model: object) -> dict[str, object]:
    state: dict[str, object] = {}
    for name in _STATE_ATTRS:
        if hasattr(model, name):
            val = getattr(model, name)
            state[name] = val.detach().clone() if isinstance(val, torch.Tensor) else (
                dict(val) if isinstance(val, dict) else val
            )
    return state


def _restore(model: object, state: dict[str, object]) -> None:
    for name, val in state.items():
        setattr(model, name, val)


def _prefixed(metrics: dict[str, float | int | None], prefix: str) -> dict[str, float | int | None]:
    skip = {"top_frac", "kmer_k", "n_kmers", "n"}
    out = {f"{prefix}{k}": v for k, v in metrics.items() if k not in skip}
    for k in ("top_frac", "kmer_k", "n_kmers"):
        if k in metrics:
            out[k] = metrics[k]
    return out


def _fit_with_holdout(
    model: object,
    fit_fn,
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor | Sequence[float],
    val_frac: float,
    val_seed: int,
    fit_kwargs: dict[str, object],
) -> dict[str, object]:
    """Back end of ``fit(..., val_frac=...)``: fit on the training part, add ``val_*`` metrics."""
    _, alphabet, comp = _model_alphabet(model)
    rc_sym = bool(getattr(model, "rc_symmetric", True))
    y_all = _as_y(y)
    _assert_finite_y(y_all, "y")
    _precheck_response_domain(y_all, fit_kwargs)
    digits = _public_digits(seqs, alphabet)
    if digits.shape[0] != y_all.shape[0]:
        raise ValueError(f"y length {y_all.shape[0]} != n_seq {digits.shape[0]}.")
    tr_idx, va_idx = _holdout_split(_duplicate_groups(digits, comp=comp, rc_symmetric=rc_sym), val_frac, val_seed)
    info = dict(fit_fn(_take(seqs, tr_idx), y_all[tr_idx], **fit_kwargs))
    lf = fit_kwargs.get("left_flank")
    rf = fit_kwargs.get("right_flank")
    eval_m = evaluate_pbm_model(
        model,
        _take(seqs, va_idx),
        y_all[va_idx],
        left_flank=lf if isinstance(lf, str) else None,
        right_flank=rf if isinstance(rf, str) else None,
    )
    info.update(_prefixed(eval_m, "val_"))
    info["n_train"] = int(tr_idx.size)
    info["n_val"] = int(va_idx.size)
    info["val_frac"] = float(val_frac)
    info["val_seed"] = int(val_seed)
    return info


def fit_cv(
    model: object,
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor | Sequence[float],
    *,
    lam: float | Sequence[float] | str | None = "auto",
    val_frac: float = 0.2,
    n_folds: int | None = None,
    seed: int = 0,
    fit_seed: int | None = None,
    select_by: str = "r",
    refit: bool = True,
    kmer_k: int | str | None = "auto",
    top_frac: float = 0.01,
    min_kmer_count: int = 5,
    return_predictions: bool = False,
    **fit_kwargs: object,
) -> dict[str, object]:
    """Fit with held-out validation, choose the penalty, and (by default) refit on every probe.

    Args:
        model: An ``OccupancyGkmModel``, ``QaryPrimalGkmModel`` or ``PrimalGkmModel`` (penalty
            ``lam``), or a ``BiophysicalPwmBaseline`` (no penalty: validation only). It is refitted
            in place, so it can be new or already fitted.
        seqs, y: Probes and responses, exactly as for the model's own ``fit`` / ``fit_ridge``.
        lam: One value (validate only), a sequence of values (pick the best), or ``"auto"`` for the
            grid in :data:`DEFAULT_LAM_GRIDS` around the model type's default. ``None`` for models
            without a penalty.
        val_frac: Share of probes held out in the single-split mode (``n_folds=None``).
        n_folds: If set (>= 2), K-fold cross-validation instead of one split: every probe is held
            out once and metrics are averaged over folds (``*_sd`` gives their spread).
        seed: Seed of the random train/validation split.
        fit_seed: Optional optimizer/initialization seed forwarded as ``seed=fit_seed`` to models
            whose ``fit`` accepts ``seed``.
        select_by: Held-out metric that picks ``lam``: one of :data:`FIT_SELECT_METRICS`
            (``"mse"`` is minimised, the others maximised).
        refit: Refit on all probes with the chosen ``lam`` (default). With ``refit=False`` (single
            split only) the model is left as fitted on the training part with the chosen ``lam``.
        kmer_k, top_frac, min_kmer_count: Passed to :func:`evaluate_pbm_model`.
        return_predictions: Also return the held-out predictions at ``best_lam``: ``val_index``,
            ``val_pred`` and ``val_y`` (in a common transformed scale when K-fold + response
            transform + ``refit=True``, plus ``val_y_raw`` / ``val_pred_raw`` in original units).
        **fit_kwargs: Any other argument of the model's ``fit`` / ``fit_ridge`` (``n_steps``,
            ``y_transform``, ``left_flank``, ``right_flank`` ...), used for every fit.

    Returns a dict with ``best_lam``, held-out metrics, ``train_r``, ``overfit_gap``, ``path``,
    ``split`` and ``final_fit``. Identical sequences (and reverse-complement twins on
    double-stranded models) always stay on the same side of a split.
    """
    if select_by not in FIT_SELECT_METRICS:
        raise ValueError(f"select_by must be one of {FIT_SELECT_METRICS}, got {select_by!r}.")
    for name in ("val_frac", "val_seed", "sample_weight"):
        if name in fit_kwargs:
            raise ValueError(f"fit_cv does not accept {name!r} among the fit arguments.")
    if n_folds is not None and not refit:
        raise ValueError("refit=False needs a single split (n_folds=None): K folds leave no single model to keep.")

    fit_fn, kind = _fit_method(model)
    fit_params = inspect.signature(fit_fn).parameters
    takes_lam = "lam" in fit_params
    if not takes_lam:
        if lam not in (None, "auto") and not (isinstance(lam, str) and lam.strip().lower() == "auto"):
            raise ValueError(f"{type(model).__name__} has no penalty: pass lam=None.")
        lam_grid: list[float | None] = [None]
    elif lam is None:
        raise ValueError(f"{type(model).__name__} needs lam: a number, a sequence of numbers or 'auto'.")
    elif isinstance(lam, bool):
        raise ValueError(f"lam must be a real number, a sequence of numbers or 'auto', got bool {lam!r}.")
    elif isinstance(lam, str):
        if lam.strip().lower() != "auto":
            raise ValueError(f"lam must be a number, a sequence of numbers or 'auto', got {lam!r}.")
        lam_grid = list(DEFAULT_LAM_GRIDS[kind])
    elif isinstance(lam, numbers.Real):
        lam_grid = [float(lam)]
    else:
        raw_grid = list(lam)
        if any(isinstance(x, bool) or not isinstance(x, numbers.Real) for x in raw_grid):
            raise ValueError(f"lam sequence must contain real numbers only, got {raw_grid!r}.")
        lam_grid = [float(x) for x in raw_grid]
        if len(lam_grid) == 0:
            raise ValueError("lam is an empty sequence.")
    if any(v is not None and (not math.isfinite(v) or v < 0.0) for v in lam_grid):
        raise ValueError(f"lam values must be finite and non-negative, got {lam_grid}.")

    _, alphabet, comp = _model_alphabet(model)
    rc_sym = bool(getattr(model, "rc_symmetric", True))
    y_all = _as_y(y)
    _assert_finite_y(y_all, "y")
    _precheck_response_domain(y_all, fit_kwargs)
    digits = _public_digits(seqs, alphabet)
    n = int(digits.shape[0])
    if y_all.shape[0] != n:
        raise ValueError(f"y length {y_all.shape[0]} != n_seq {n}.")
    groups = _duplicate_groups(digits, comp=comp, rc_symmetric=rc_sym)
    if n_folds is None:
        splits = [_holdout_split(groups, val_frac, seed)]
        split_info: dict[str, object] = {"mode": "holdout", "val_frac": float(val_frac)}
    else:
        splits = _kfold_splits(groups, n_folds, seed)
        split_info = {"mode": "kfold", "n_folds": int(n_folds)}
    split_info.update(
        {
            "seed": int(seed),
            "n_probes": n,
            "n_distinct_sequences": int(groups.max()) + 1 if n > 0 else 0,
            "n_train": int(splits[0][0].size),
            "n_val": int(splits[0][1].size),
        }
    )

    lf = fit_kwargs.get("left_flank")
    rf = fit_kwargs.get("right_flank")
    flank_eval_kw = {
        "left_flank": lf if isinstance(lf, str) else None,
        "right_flank": rf if isinstance(rf, str) else None,
    }

    def _fit(s_part, y_part, lam_val: float | None) -> dict[str, object]:
        kw = dict(fit_kwargs)
        if lam_val is not None:
            kw["lam"] = lam_val
        if fit_seed is not None and "seed" in fit_params:
            kw["seed"] = int(fit_seed)
        return dict(fit_fn(s_part, y_part, **kw))

    eval_kw = dict(kmer_k=kmer_k, top_frac=top_frac, min_kmer_count=min_kmer_count, **flank_eval_kw)
    metric_keys = ("r", "rho", "top_precision", "kmer_median_r", "kmer_median_rho", "mse", "r_raw")
    path: list[dict[str, object]] = []
    kept_state: dict[str, object] | None = None
    kept_info: dict[str, object] | None = None
    kept_preds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None] | None = None
    best_i = -1
    best_score = -math.inf
    for i, lam_val in enumerate(lam_grid):
        t0 = time.perf_counter()
        per_fold: list[dict[str, float | int | None]] = []
        train_rs: list[float] = []
        fit_info: dict[str, object] = {}
        fold_y: list[np.ndarray] = []
        fold_pred: list[np.ndarray] = []
        fold_y_raw: list[np.ndarray] = []
        fold_pred_raw: list[np.ndarray] = []
        has_any_meta = False
        for tr_idx, va_idx in splits:
            s_tr = _take(seqs, tr_idx)
            fit_info = _fit(s_tr, y_all[tr_idx], lam_val)
            m_val, y_val, p_val = evaluate_pbm_model(
                model, _take(seqs, va_idx), y_all[va_idx], return_predictions=True, **eval_kw
            )
            per_fold.append(m_val)
            fold_y.append(y_val)
            fold_pred.append(p_val)
            f_meta = getattr(model, "y_transform_meta", None)
            if f_meta is not None:
                from .lmer_table import inverse_transform_response

                has_any_meta = True
                fold_y_raw.append(y_all[va_idx].copy())
                fold_pred_raw.append(np.asarray(inverse_transform_response(p_val, f_meta), dtype=np.float64))
            else:
                fold_y_raw.append(y_all[va_idx].copy())
                fold_pred_raw.append(p_val.copy())
            train_rs.append(
                float(evaluate_pbm_model(model, s_tr, y_all[tr_idx], kmer_k=None, **flank_eval_kw)["r"])
            )
        row: dict[str, object] = {"lam": lam_val}
        for key in metric_keys:
            vals = np.array([float(m[key]) for m in per_fold if m.get(key) is not None], dtype=np.float64)
            if vals.size == 0:
                continue
            fin = vals[np.isfinite(vals)]
            if fin.size == 0:
                row[f"val_{key}"] = float("nan")
                if len(splits) > 1:
                    row[f"val_{key}_sd"] = float("nan")
            else:
                if fin.size < vals.size:
                    warnings.warn(
                        f"lam={lam_val}: {vals.size - fin.size}/{vals.size} fold(s) produced NaN for val_{key}; "
                        "averaging finite folds only.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                row[f"val_{key}"] = float(np.mean(fin))
                if len(splits) > 1:
                    row[f"val_{key}_sd"] = float(np.std(fin))
        row["train_r"] = float(np.mean(train_rs))
        for key in ("top_frac", "kmer_k", "n_kmers"):
            if key in per_fold[0]:
                row[key] = per_fold[0][key]
        row["fit_sec"] = round(time.perf_counter() - t0, 3)
        path.append(row)
        raw = row.get(f"val_{select_by}")
        score = -math.inf if raw is None or not math.isfinite(float(raw)) else float(raw)
        if select_by == "mse":
            score = -score if math.isfinite(score) else -math.inf
        if score > best_score or best_i < 0:
            best_score, best_i = score, i
            if not refit:
                kept_state, kept_info = _snapshot(model), fit_info
            if return_predictions:
                kept_preds = (
                    np.concatenate([va for _, va in splits]),
                    np.concatenate(fold_y),
                    np.concatenate(fold_pred),
                    np.concatenate(fold_y_raw) if has_any_meta else None,
                    np.concatenate(fold_pred_raw) if has_any_meta else None,
                )

    best = path[best_i]
    if not math.isfinite(best_score):
        if select_by in ("kmer_median_r", "kmer_median_rho"):
            raise ValueError(
                f"select_by={select_by!r} could not be computed (no usable k-mers met min_kmer_count={min_kmer_count}); "
                "lower min_kmer_count, pass kmer_k explicitly, or select by another metric."
            )
        warnings.warn(
            f"All candidate penalties produced non-finite val_{select_by}; keeping lam={lam_grid[best_i]}.",
            RuntimeWarning,
            stacklevel=2,
        )
    if refit:
        final_info = _fit(seqs, y_all, lam_grid[best_i])
    else:
        assert kept_state is not None and kept_info is not None
        _restore(model, kept_state)
        final_info = kept_info

    out: dict[str, object] = {
        "model_class": type(model).__name__,
        "select_by": select_by,
        "best_lam": lam_grid[best_i],
        "lam_grid": list(lam_grid),
        "split": split_info,
        "refit": bool(refit),
    }
    out.update({k: v for k, v in best.items() if k not in ("lam", "fit_sec")})
    if "val_r" in best:
        out["overfit_gap"] = float(best["train_r"]) - float(best["val_r"])  # type: ignore[arg-type]
    out["path"] = path
    out["final_fit"] = final_info
    if return_predictions and kept_preds is not None:
        val_idx, val_y_cat, val_pred_cat, val_y_raw, val_pred_raw = kept_preds
        out["val_index"] = val_idx
        common_meta = getattr(model, "y_transform_meta", None) if refit else None
        is_fold_dep = common_meta is not None and (
            common_meta.get("method") in ("asinh", "shifted_log", "rank_normal")
            or common_meta.get("clip_bounds") is not None
        )
        if len(splits) > 1 and is_fold_dep and val_y_raw is not None and val_pred_raw is not None:
            out["val_y"] = np.asarray(transform_response(val_y_raw, meta=common_meta), dtype=np.float64)
            out["val_pred"] = np.asarray(transform_response(val_pred_raw, meta=common_meta), dtype=np.float64)
        else:
            out["val_y"] = val_y_cat
            out["val_pred"] = val_pred_cat
        if val_y_raw is not None and val_pred_raw is not None:
            out["val_y_raw"] = val_y_raw
            out["val_pred_raw"] = val_pred_raw
    return out

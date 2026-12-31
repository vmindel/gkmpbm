"""Figures for papers and QC: energy logos, mutagenesis heatmaps and a fit-diagnostics panel.

Needs matplotlib, which is an optional dependency: ``pip install "gkmpbm[plot]"``. Nothing here
selects a backend or calls ``plt.show()``; every function draws on the axes it is given (or makes a
figure) and returns it, so it works the same in a notebook and in a batch job.

Colour is used for one job per figure. Logos colour a letter by its chemical base (A green, C blue,
G yellow, T red, a set that stays distinguishable under red-green colour blindness); a modified
symbol takes the colour of its base and is told apart by the letter itself (``M`` is drawn in C's
blue, ``W`` in G's yellow). Heatmaps use one diverging scale with a grey midpoint in which red
always means stronger binding than the reference and blue weaker.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from .interpret import energy_matrix
from .pbm import DEFAULT_CHEM_MAPS

__all__ = [
    "plot_energy_logo",
    "plot_fit_diagnostics",
    "plot_ism_heatmap",
    "plot_modification_scan",
    "symbol_colors",
]

_SURFACE = "#ffffff"
_INK = "#191919"        # titles, annotations
_INK2 = "#666666"       # axis text, reference lines
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"
_BLUE = "#257de0"
_ORANGE = "#f47230"
_BASE_COLORS = {"A": "#008a17", "C": "#257de0", "G": "#f2a600", "T": "#ec4647"}
_SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # one hue, light -> dark
_DIVERGING = ["#257de0", "#efefef", "#ec4647"]                          # blue <- grey -> red
_META_COLS = ("pos", "ref", "site", "current")


def _mpl():
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Plotting needs matplotlib: pip install 'gkmpbm[plot]' (or pip install matplotlib).") from exc
    return matplotlib, plt


def _style(ax, grid: bool = False) -> None:
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=_INK2, labelsize=9, width=1.0)
    ax.tick_params(color=_AXIS)
    ax.xaxis.label.set_color(_INK2)
    ax.yaxis.label.set_color(_INK2)
    ax.title.set_color(_INK)
    ax.title.set_fontsize(11)
    if grid:
        ax.grid(True, color=_GRID, linewidth=1.0)
        ax.set_axisbelow(True)


def _cmap(name: str, colors: Sequence[str]):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, list(colors))


def symbol_colors(alphabet: str, chem_map: str | dict[str, str] | None = None) -> dict[str, str]:
    """Colour of every symbol in a logo: the colour of its chemical base (grey if that is unknown)."""
    alpha_u = alphabet.upper()
    if isinstance(chem_map, dict):
        bases = [str(chem_map.get(c, chem_map.get(c.lower(), c))).upper() for c in alpha_u]
    elif chem_map is not None:
        if len(chem_map) != len(alpha_u):
            raise ValueError(f"chem_map must give one base per symbol of {alpha_u!r}.")
        bases = list(str(chem_map).upper())
    else:
        bases = list(DEFAULT_CHEM_MAPS.get(alpha_u, alpha_u))
    return {sym: _BASE_COLORS.get(base, _INK2) for sym, base in zip(alpha_u, bases)}


def _symbol_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _META_COLS]


# --------------------------------------------------------------------------- energy logo


def _resolve_plot_output(df: pd.DataFrame, output: str | None) -> str:
    if output is not None:
        if output not in ("ddg", "pred"):
            raise ValueError(f"output must be 'ddg', 'pred', or None, got {output!r}.")
        return output
    if "output" in df.attrs:
        return str(df.attrs["output"])
    warnings.warn(
        "Table has no attrs['output'] metadata (e.g. reloaded from CSV); assuming output='ddg'. "
        "Pass output='pred' explicitly for linear-model tables so signs and labels are not inverted.",
        RuntimeWarning,
        stacklevel=3,
    )
    return "ddg"


def plot_energy_logo(
    matrix: pd.DataFrame | object,
    ax=None,
    *,
    center: bool = True,
    chem_map: str | dict[str, str] | None = None,
    output: str | None = None,
    title: str | None = None,
):
    """Energy logo of a binding site.

    ``matrix`` is the table from :func:`gkmpbm.energy_matrix` or :func:`gkmpbm.ism`, or a fitted
    model (its energy matrix around the best site is then computed). At every position the letters
    are stacked by their contribution to binding, ``-ddG`` in kT: letters above the axis favour
    binding, letters below disfavour it, and the height is the size of the effect. With ``center``
    (default) each position is centred on the average over symbols, so a position where the choice
    of base does not matter is flat. Returns the axes.
    """
    _, plt = _mpl()
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    df = matrix if isinstance(matrix, pd.DataFrame) else energy_matrix(matrix)
    symbols = _symbol_columns(df)
    vals = df[symbols].to_numpy(dtype=np.float64)
    if vals.size == 0:
        raise ValueError("Cannot plot an empty logo matrix.")
    vals = np.where(np.isfinite(vals), vals, np.nan)
    out_kind = _resolve_plot_output(df, output)
    heights = -vals if out_kind == "ddg" else vals.copy()
    if center:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row_mean = np.nanmean(heights, axis=1, keepdims=True)
        row_mean = np.where(np.isfinite(row_mean), row_mean, 0.0)
        heights = heights - row_mean
    heights = np.where(np.isfinite(heights), heights, 0.0)
    n_pos = heights.shape[0]
    alpha_for_colors = "".join(symbols) if (isinstance(chem_map, str) and len(chem_map) == len(symbols)) else df.attrs.get("alphabet", "".join(symbols))
    colors = symbol_colors(alpha_for_colors, chem_map)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4.0, 0.55 * n_pos + 1.4), 3.0), constrained_layout=True)

    font = FontProperties(family="DejaVu Sans", weight="bold")
    glyphs = {}
    for sym in symbols:
        path = TextPath((0, 0), sym, size=1, prop=font)
        glyphs[sym] = (path, path.get_extents())

    span = float(np.max(np.abs(heights))) if heights.size else 1.0
    span = span if (math.isfinite(span) and span > 0) else 1.0
    gap = 0.012 * span
    width = 0.86
    top, bottom = 0.0, 0.0
    for i in range(n_pos):
        order = np.argsort(heights[i])
        up = [j for j in order if heights[i, j] > 0]            # smallest next to the axis, largest on top
        down = [j for j in order[::-1] if heights[i, j] < 0]    # smallest next to the axis, largest at the bottom
        for stack, sign in ((up, 1.0), (down, -1.0)):
            y = 0.0
            for j in stack:
                h = abs(float(heights[i, j]))
                draw_h = h - gap
                if draw_h > 0.004 * span:
                    path, box = glyphs[symbols[j]]
                    if box.width > 0 and box.height > 0:
                        y0 = y + 0.5 * gap if sign > 0 else y - h + 0.5 * gap
                        tr = (
                            Affine2D()
                            .translate(-box.x0, -box.y0)
                            .scale(width / box.width, draw_h / box.height)
                            .translate(i + 1 - 0.5 * width, y0)
                        )
                        ax.add_patch(
                            PathPatch(
                                tr.transform_path(path),
                                facecolor=colors.get(symbols[j].upper(), _INK2),
                                edgecolor="none",
                                linewidth=0,
                            )
                        )
                y += sign * h
            top, bottom = max(top, y), min(bottom, y)
    pad = 0.06 * max(top - bottom, 1e-9)
    ax.set_xlim(0.4, n_pos + 0.6)
    ax.set_ylim(bottom - pad, top + pad)
    ax.axhline(0.0, color=_AXIS, linewidth=1.0, zorder=0)
    step = 1 if n_pos <= 24 else 5
    ax.set_xticks(np.arange(1, n_pos + 1, step))
    ax.set_xlabel("Position in site")
    what = "−ΔΔG (kT)" if out_kind == "ddg" else "Δ predicted signal"
    ax.set_ylabel(f"{what}, centred per position" if center else what)
    if title is not None:
        ax.set_title(title, loc="left")
    _style(ax)
    return ax


# --------------------------------------------------------------------------- heatmaps


def _heatmap(ax, mat: np.ndarray, out_kind: str, vmax: float | None, colorbar: bool, label: str):
    if mat.size == 0:
        raise ValueError("Cannot plot an empty heatmap matrix.")
    if vmax is not None:
        lim = float(vmax)
        if not math.isfinite(lim) or lim <= 0.0:
            raise ValueError(f"Expected finite vmax > 0, got {vmax!r}.")
    else:
        fin = np.abs(mat[np.isfinite(mat)])
        lim = float(fin.max()) if (fin.size > 0 and float(fin.max()) > 0.0) else 1.0
    # red = binds better than the reference, blue = worse, whatever the sign convention of the quantity
    cmap = _cmap("gkmpbm_div", _DIVERGING[::-1] if out_kind == "ddg" else _DIVERGING)
    cmap = cmap.with_extremes(bad="#f4f4f4") if hasattr(cmap, "with_extremes") else cmap
    if not hasattr(cmap, "with_extremes"):
        cmap.set_bad(color="#f4f4f4")
    mat_plot = np.where(np.isfinite(mat), mat, np.nan)
    n_rows, n_cols = mat_plot.shape
    mesh = ax.pcolormesh(
        np.arange(n_cols + 1), np.arange(n_rows + 1), mat_plot, cmap=cmap, vmin=-lim, vmax=lim,
        edgecolors=_SURFACE, linewidth=1.5 if max(n_rows, n_cols) <= 80 else 0.0,
    )
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=_INK2, labelsize=9, length=0)
    ax.xaxis.label.set_color(_INK2)
    ax.yaxis.label.set_color(_INK2)
    ax.title.set_color(_INK)
    ax.title.set_fontsize(11)
    if colorbar:
        bar = ax.figure.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05, aspect=min(18.0, max(6.0, 2.2 * n_rows + 4.0)))
        bar.set_label(label, color=_INK2, fontsize=9)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=_INK2, labelsize=8, length=0)
        top_word, bottom_word = ("weaker", "stronger") if out_kind == "ddg" else ("higher", "lower")
        bar.ax.set_title(top_word, fontsize=8, color=_INK2, pad=4)
        bar.ax.set_xlabel(bottom_word, fontsize=8, color=_INK2, labelpad=4)
    return mesh, cmap, lim


def _value_label(out_kind: str) -> str:
    return "ΔΔG (kT)" if out_kind == "ddg" else "Δ predicted signal"


def plot_ism_heatmap(
    ism_table: pd.DataFrame,
    ax=None,
    *,
    vmax: float | None = None,
    colorbar: bool = True,
    output: str | None = None,
    title: str | None = None,
):
    """Heatmap of an :func:`gkmpbm.ism` table: one column per position, one row per symbol.

    The colour scale is symmetric around the reference (grey); red marks substitutions that bind
    better than the sequence given and blue those that bind worse. A dot marks the reference symbol
    of every position. Returns the axes.
    """
    _, plt = _mpl()
    symbols = _symbol_columns(ism_table)
    mat = ism_table[symbols].to_numpy(dtype=np.float64).T
    n_sym, n_pos = mat.shape
    out_kind = _resolve_plot_output(ism_table, output)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4.5, 0.27 * n_pos + 2.2), 0.36 * n_sym + 1.5), constrained_layout=True)
    _heatmap(ax, mat, out_kind, vmax, colorbar, _value_label(out_kind))
    ref = ism_table["ref"].tolist() if "ref" in ism_table.columns else None
    ax.set_yticks(np.arange(n_sym) + 0.5)
    ax.set_yticklabels(symbols)
    if ref is not None and n_pos <= 90:
        ax.set_xticks(np.arange(n_pos) + 0.5)
        ax.set_xticklabels(ref, fontfamily="monospace")
        ax.set_xlabel("Reference sequence (5′ → 3′)")
        rows = [symbols.index(r) for r in ref if r in symbols]
        xs = [i + 0.5 for i, r in enumerate(ref) if r in symbols]
        if rows:
            ax.scatter(xs, np.array(rows) + 0.5, s=9, color=_INK2, linewidths=0, zorder=3)
    else:
        ax.set_xlabel("Position")
    ax.set_ylabel("Substituted symbol")
    if title is not None:
        ax.set_title(title, loc="left")
    return ax


def plot_modification_scan(
    scan_table: pd.DataFrame,
    ax=None,
    *,
    vmax: float | None = None,
    annotate: bool | None = None,
    colorbar: bool = True,
    output: str | None = None,
    title: str | None = None,
):
    """Heatmap of a :func:`gkmpbm.modification_scan` table: one row per site, one column per state.

    For ``CG`` sites on ``ACMWGT`` the columns are ``CG`` (the reference, grey), ``MG``, ``CW`` and
    ``MW``; the last row switches every site together. Values are written in the cells when the
    table is small (``annotate=None``). Returns the axes.
    """
    _, plt = _mpl()
    from matplotlib.colors import to_rgb

    states = list(scan_table.attrs.get("states") or _symbol_columns(scan_table))
    mat = scan_table[states].to_numpy(dtype=np.float64)
    n_sites, n_states = mat.shape
    out_kind = _resolve_plot_output(scan_table, output)
    if ax is None:
        _, ax = plt.subplots(figsize=(1.05 * n_states + 2.6, 0.42 * n_sites + 1.5), constrained_layout=True)
    _, cmap, lim = _heatmap(ax, mat, out_kind, vmax, colorbar, _value_label(out_kind))
    ax.set_xticks(np.arange(n_states) + 0.5)
    ax.set_xticklabels(states, fontfamily="monospace")
    labels = ["all sites" if str(s) == "all" else f"pos {s}" for s in scan_table["site"]]
    ax.set_yticks(np.arange(n_sites) + 0.5)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"State of the {scan_table.attrs.get('context', '')} site".replace("  ", " "))
    if (mat.size <= 60) if annotate is None else annotate:
        for i in range(n_sites):
            for j in range(n_states):
                val = mat[i, j]
                if not np.isfinite(val):
                    ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=8, color=_INK2)
                    continue
                r, g, b = to_rgb(cmap(0.5 + 0.5 * val / lim))
                dark_fill = (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.45
                txt = f"{val:+.2f}".replace("-", "−")
                if txt == "−0.00":
                    txt = "+0.00"
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=8,
                        color="#ffffff" if dark_fill else "#0b0b0b")
    if title is not None:
        ax.set_title(title, loc="left")
    return ax


# --------------------------------------------------------------------------- fit diagnostics


def _points(ax, x: np.ndarray, y: np.ndarray, count_label: str) -> None:
    """Scatter for few points, a hexagonal density map (one hue, light to dark) for many."""
    if x.size > 4000:
        hb = ax.hexbin(x, y, gridsize=55, bins="log", cmap=_cmap("gkmpbm_seq", _SEQUENTIAL), mincnt=1, linewidths=0)
        bar = ax.figure.colorbar(hb, ax=ax, pad=0.02, fraction=0.05, aspect=22)
        bar.set_label(count_label, color=_INK2, fontsize=9)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=_INK2, labelsize=8, length=0)
    else:
        ax.scatter(x, y, s=12, color=_BLUE, alpha=0.45, linewidths=0)


def _identity_line(ax, x: np.ndarray, y: np.ndarray) -> None:
    fin = np.isfinite(x) & np.isfinite(y)
    if not bool(fin.any()):
        return
    lo, hi = float(min(x[fin].min(), y[fin].min())), float(max(x[fin].max(), y[fin].max()))
    ax.plot([lo, hi], [lo, hi], color=_INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=4)


def _note(ax, lines: Sequence[str], sub: str | None = None) -> None:
    """Statistics in the top-left corner; ``sub`` is a line below them in the secondary ink."""
    ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", color=_INK, fontsize=9,
            linespacing=1.35)
    if sub is not None:
        ax.annotate(sub, xy=(0.04, 0.96), xycoords="axes fraction", xytext=(0, -(len(lines) * 9 * 1.35 + 5)),
                    textcoords="offset points", ha="left", va="top", color=_INK2, fontsize=8)


def plot_fit_diagnostics(
    model: object,
    seqs: Sequence[str] | np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor | Sequence[float],
    *,
    pred: np.ndarray | torch.Tensor | Sequence[float] | None = None,
    kmer_k: int | str | None = "auto",
    min_kmer_count: int = 5,
    top_frac: float = 0.01,
    title: str | None = None,
    transformed: bool | None = None,
    path: str | Path | None = None,
    dpi: int = 200,
):
    """One figure that says whether a fit can be trusted.

    Panels: (1) predicted against observed signal for every probe; (2) predicted against observed
    median signal of every k-mer, the motif-level view; (3) the positional profile along the probe,
    5′ to 3′ (``alpha_pos`` of the occupancy model: the relative signal a site gives at each
    position, i.e. how accessible it is at that distance from the surface; for the PWM baseline the
    two strands' positional chemical potentials). The third panel is left out for models without a
    positional profile.

    Pass held-out probes to see generalisation rather than fit. ``y`` is in its original units and
    is transformed the way the model was fitted. To plot predictions made elsewhere, such as the
    out-of-fold predictions of :func:`gkmpbm.fit_cv` (``val_pred`` with ``val_y`` and the probes
    ``val_index``), pass them as ``pred``; ``y`` is then taken to be in the same units as ``pred``
    and the model only supplies the alphabet and the positional profile.

    Returns ``(figure, metrics)`` where ``metrics`` is :func:`gkmpbm.evaluate_pbm_model` (or
    :func:`gkmpbm.pbm_fit_metrics` for given predictions); with ``path`` the figure is also saved.
    """
    _, plt = _mpl()
    from .validation import (
        _as_y,
        _auto_kmer_k,
        _model_alphabet,
        _public_digits,
        evaluate_pbm_model,
        kmer_median_table,
        pbm_fit_metrics,
    )

    q, alphabet, comp = _model_alphabet(model)
    rc_sym = bool(getattr(model, "rc_symmetric", True))
    meta = getattr(model, "y_transform_meta", None)
    digits = _public_digits(seqs, alphabet)
    l_model = getattr(model, "l", getattr(model, "motif_len", None))
    if pred is None:
        metrics, y_fit, pred_np = evaluate_pbm_model(
            model, seqs, y, kmer_k=kmer_k, top_frac=top_frac, min_kmer_count=min_kmer_count, return_predictions=True
        )
        k_use = metrics.get("kmer_k")
        tab = (
            kmer_median_table(digits, y_fit, pred_np, k=int(k_use), alphabet=alphabet, comp=comp,
                              min_count=min_kmer_count, rc_symmetric=rc_sym)
            if k_use is not None
            else None
        )
    else:
        y_fit, pred_np = _as_y(y), _as_y(pred)
        if digits.shape[0] != y_fit.shape[0] or pred_np.shape[0] != y_fit.shape[0]:
            raise ValueError(
                f"Mismatched lengths: seqs={digits.shape[0]}, y={y_fit.shape[0]}, pred={pred_np.shape[0]}."
            )
        k_auto = _auto_kmer_k(digits.shape[0], digits.shape[1], q, l_model, rc_symmetric=rc_sym) if kmer_k == "auto" else kmer_k
        k_use = None if k_auto is None else int(k_auto)
        tab = (
            kmer_median_table(digits, y_fit, pred_np, k=k_use, alphabet=alphabet, comp=comp,
                              min_count=min_kmer_count, rc_symmetric=rc_sym)
            if k_use is not None
            else None
        )
        metrics = pbm_fit_metrics(y_fit, pred_np, top_frac=top_frac)
        if tab is not None:
            from .validation import _pearson, _spearman

            mt = tab["median_obs"].to_numpy(dtype=np.float64)
            mp = tab["median_pred"].to_numpy(dtype=np.float64)
            metrics["kmer_k"] = k_use
            metrics["n_kmers"] = int(len(tab))
            metrics["kmer_median_r"] = _pearson(mt, mp)
            metrics["kmer_median_rho"] = _spearman(mt, mp)
    pred = pred_np
    is_transformed = (
        bool(transformed)
        if transformed is not None
        else (meta is not None and str(meta.get("method", "none")) != "none")
    )
    unit = " (transformed)" if is_transformed else ""

    profiles: list[tuple[str, np.ndarray]] = []
    profile_label = ""
    if getattr(model, "alpha_pos", None) is not None:
        profiles = [("", model.alpha_pos.detach().cpu().numpy().astype(np.float64))]  # type: ignore[attr-defined]
        profile_label = "Relative weight of a site (α)"
    elif getattr(model, "mu_fwd", None) is not None and getattr(model, "mu_rev", None) is not None:
        profiles = [
            ("forward strand", model.mu_fwd.detach().cpu().numpy().astype(np.float64)),  # type: ignore[attr-defined]
            ("reverse strand", model.mu_rev.detach().cpu().numpy().astype(np.float64)),  # type: ignore[attr-defined]
        ]
        profile_label = "Positional chemical potential (kT)"

    n_panels = 1 + (k_use is not None) + (len(profiles) > 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.7 * n_panels, 4.2), constrained_layout=True, squeeze=False)
    fig.patch.set_facecolor(_SURFACE)
    panel = iter(axes[0])

    ax = next(panel)
    fin_p = np.isfinite(pred) & np.isfinite(y_fit)
    if bool(fin_p.any()):
        _points(ax, pred[fin_p], y_fit[fin_p], "Probes per bin")
        _identity_line(ax, pred[fin_p], y_fit[fin_p])
        _note(ax, [f"r = {metrics['r']:.3f}", f"ρ = {metrics['rho']:.3f}", f"n = {int(metrics['n']):,} probes"],
              sub="dashed: y = x")
    else:
        ax.text(0.5, 0.5, "No finite probe values", transform=ax.transAxes, ha="center", va="center", color=_INK2)
    ax.set_xlabel(f"Predicted signal{unit}")
    ax.set_ylabel(f"Observed signal{unit}")
    ax.set_title("Probes: predicted vs observed", loc="left")
    _style(ax, grid=True)

    if k_use is not None:
        ax = next(panel)
        if tab is not None and len(tab) > 0:
            xk, yk = tab["median_pred"].to_numpy(dtype=np.float64), tab["median_obs"].to_numpy(dtype=np.float64)
            _points(ax, xk, yk, "k-mers per bin")
            _identity_line(ax, xk, yk)
            _note(ax, [f"r = {metrics['kmer_median_r']:.3f}", f"ρ = {metrics['kmer_median_rho']:.3f}", f"n = {len(tab):,} {k_use}-mers"],
                  sub="dashed: y = x")
        else:
            ax.text(
                0.5, 0.5, f"No {k_use}-mers with ≥ {min_kmer_count} probes",
                transform=ax.transAxes, ha="center", va="center", color=_INK2, fontsize=9,
            )
        ax.set_xlabel(f"Median predicted signal{unit}")
        ax.set_ylabel(f"Median observed signal{unit}")
        ax.set_title(f"{k_use}-mer medians: predicted vs observed", loc="left")
        _style(ax, grid=True)

    if profiles:
        ax = next(panel)
        for (name, vals), color in zip(profiles, (_BLUE, _ORANGE)):
            xs = np.arange(1, vals.size + 1)
            marker = dict(marker="o", markersize=6, markeredgecolor=_SURFACE, markeredgewidth=1.5) if vals.size <= 40 else {}
            ax.plot(xs, vals, color=color, linewidth=2.0, solid_joinstyle="round", solid_capstyle="round",
                    label=name or None, **marker)
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        if len(profiles) == 1:
            ax.axhline(1.0, color=_INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
            ax.annotate("uniform", xy=(1.0, 1.0), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                        textcoords="offset points", ha="right", va="bottom", color=_INK2, fontsize=8)
            lo_p = min(0.0, float(profiles[0][1].min()) * 1.08)
            hi_p = 1.08 * max(1.0, float(profiles[0][1].max()))
            ax.set_ylim(lo_p, hi_p)
        else:
            legend = ax.legend(frameon=False, fontsize=9, loc="best")
            for text in legend.get_texts():
                text.set_color(_INK2)
        ax.set_xlabel("Site start in probe (5′ → 3′)")
        ax.set_ylabel(profile_label)
        ax.set_title("Positional profile", loc="left")
        _style(ax, grid=True)

    if title is not None:
        fig.suptitle(title, color=_INK, fontsize=12, x=0.01, ha="left")
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, facecolor=_SURFACE)
    return fig, metrics

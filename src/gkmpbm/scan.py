"""From raw scanner output to a ``(seq, y)`` table.

* :func:`read_gpr` reads a GenePix Results file (``.gpr``); :func:`read_agilent_fe` reads an Agilent
  Feature Extraction text file; :func:`read_scan` picks the reader from the file's first line.
* :func:`normalize_pbm_slide` turns one or two scans of a slide into normalised probe intensities:
  local-background subtraction, removal of flagged spots, normalisation of the protein signal by
  the amount of double-stranded DNA on each spot (the Cy3-dUTP channel), spatial detrending, the
  join from feature IDs to probe sequences, and the median over replicate spots.

The steps are modelled on the universal-PBM analysis described by Berger et al. (Nat. Biotechnol.
2006) and Berger & Bulyk (Nat. Protoc. 2009): the DNA signal expected from a probe's sequence is
fitted by linear regression on its trinucleotide counts, the protein signal is divided by
observed / expected DNA, spots whose ratio leaves ``(0.5, 2)`` are discarded, and each spot is then
divided by the ratio of the median of its 15 x 15 neighbourhood to the median of the whole array.

This is an independent implementation, not a port of the Universal PBM Analysis Suite, and it has
not been compared with that software on the same scans: expect the same kind of correction, not
the same numbers. The regression features, the ratio range and the window are parameters.
"""

from __future__ import annotations

import csv
import io
import math
import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .pbm import DNA4_ALPHABET, encode_qary_seqs

__all__ = ["normalize_pbm_slide", "read_agilent_fe", "read_gpr", "read_scan"]

_GPR_F = re.compile(r"^F(\d+)\s+(Median|Mean)$")
# GenePix flags: -100 bad, -75 absent, -50 not found, 0 unflagged, 100 good
_PROTEIN_WAVELENGTHS = (488, 635, 647, 594, 640, 633)
_DNA_WAVELENGTHS = (532, 543, 550)


# --------------------------------------------------------------------------- readers


def read_gpr(path: str | Path) -> pd.DataFrame:
    """Read a GenePix Results (``.gpr``, Axon Text File) table.

    Returns the feature table with the file's own column names (``Block``, ``Column``, ``Row``,
    ``Name``, ``ID``, ``F635 Median``, ``B635 Median``, ``Flags`` ...). The header records are in
    ``df.attrs["header"]`` and the scanned wavelengths, when listed, in ``df.attrs["wavelengths"]``.
    """
    path = Path(path)
    header: dict[str, str] = {}
    col_line: int | None = None
    hdr_cols: list[str] = []
    with open(path, "r", encoding="latin-1", newline="") as fh:
        lines = fh.readlines()
    if not lines or not lines[0].lstrip("\ufeff\"").upper().startswith("ATF"):
        raise ValueError(f"{path} is not a GenePix Results file: the first line does not start with 'ATF'.")
    counts = lines[1].replace('"', "").split() if len(lines) > 1 else []
    n_header = int(counts[0]) if counts and counts[0].lstrip("-").isdigit() else 0
    if n_header > 0 and 2 + n_header < len(lines):
        cand_fields = [f.strip().strip('"') for f in lines[2 + n_header].rstrip("\r\n").split("\t")]
        cand_lower = {f.lower() for f in cand_fields}
        if cand_lower & {"block", "row", "column", "id"}:
            col_line = 2 + n_header
            hdr_cols = cand_fields
            for line in lines[2:col_line]:
                record = line.strip().strip('"')
                if "=" in record:
                    key, val = record.split("=", 1)
                    header[key.strip()] = val.strip().strip('"')
    if col_line is None:
        header = {}
        limit = min(len(lines), max(n_header, 0) + 402)
        for i in range(2, limit):
            fields = [f.strip().strip('"') for f in lines[i].rstrip("\r\n").split("\t")]
            first_field = fields[0].lower() if fields else ""
            if first_field in ("block", "row"):
                col_line = i
                hdr_cols = fields
                break
            record = lines[i].strip().strip('"')
            if "=" in record:
                key, val = record.split("=", 1)
                header[key.strip()] = val.strip().strip('"')
    if col_line is None:
        raise ValueError(f"{path}: no column header line starting with 'Block' or 'Row' was found.")
    while hdr_cols and hdr_cols[-1] == "":
        hdr_cols.pop()
    str_cols = {c: str for c in ("ID", "Name") if c in hdr_cols}
    data_lines = [lines[col_line].rstrip("\r\n")]
    n_cols = len(hdr_cols)
    for ln in lines[col_line + 1 :]:
        if not ln.strip():
            continue
        fields = ln.rstrip("\r\n").split("\t")
        while len(fields) > n_cols and fields[-1] == "":
            fields.pop()
        data_lines.append("\t".join(fields))
    df = pd.read_csv(
        io.StringIO("\n".join(data_lines)),
        sep="\t",
        index_col=False,
        quotechar='"',
        dtype=str_cols or None,
        low_memory=False,
    )
    df.columns = [str(c).strip() for c in df.columns]
    df.attrs["header"] = header
    df.attrs["format"] = "gpr"
    if "Wavelengths" in header:
        df.attrs["wavelengths"] = [int(w) for w in re.findall(r"\d+", header["Wavelengths"])]
    return df


def read_agilent_fe(path: str | Path) -> pd.DataFrame:
    """Read the FEATURES table of an Agilent Feature Extraction text file.

    Returns one row per feature (``FeatureNum``, ``Row``, ``Col``, ``ControlType``, ``ProbeName``,
    ``gMedianSignal``, ``gBGMedianSignal``, ``gIsSaturated`` ... and the ``r*`` columns of a
    two-colour scan). The FEPARAMS and STATS sections are in ``df.attrs["feparams"]`` and
    ``df.attrs["stats"]``.
    """
    path = Path(path)
    sections: dict[str, dict[str, str]] = {}
    cols: list[str] | None = None
    data_rows: list[str] = []
    pending: tuple[str, list[str]] | None = None
    with open(path, "r", encoding="latin-1", newline="") as fh:
        for line in fh:
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            fields = raw.split("\t")
            tag = fields[0].strip()
            if cols is None:
                if tag == "FEATURES":
                    cols = [f.strip() for f in fields[1:]]
                    while cols and cols[-1] == "":
                        cols.pop()
                elif tag in ("FEPARAMS", "STATS"):
                    pending = (tag.lower(), [f.strip() for f in fields[1:]])
                elif tag == "DATA" and pending is not None:
                    sections[pending[0]] = dict(zip(pending[1], [f.strip() for f in fields[1:]]))
                    pending = None
            else:
                if tag == "*":
                    break
                if tag == "DATA":
                    vals = fields[1:]
                    while len(vals) > len(cols) and vals[-1] == "":
                        vals.pop()
                    if len(vals) != len(cols):
                        raise ValueError(
                            f"{path}: FEATURES DATA row has {len(vals)} fields, expected {len(cols)}."
                        )
                    data_rows.append("\t".join(vals))
                elif tag == "TYPE":
                    continue
                else:
                    break
    if cols is None:
        raise ValueError(f"{path} is not an Agilent Feature Extraction text file: no FEATURES section was found.")
    str_cols = {c: str for c in ("ProbeName", "SystematicName", "Sequence") if c in cols}
    payload = "\t".join(cols) + ("\n" + "\n".join(data_rows) if data_rows else "\n")
    df = pd.read_csv(
        io.StringIO(payload),
        sep="\t",
        index_col=False,
        quoting=csv.QUOTE_NONE,
        dtype=str_cols or None,
        low_memory=False,
    )
    df.columns = [str(c).strip() for c in df.columns]
    df.attrs["feparams"] = sections.get("feparams", {})
    df.attrs["stats"] = sections.get("stats", {})
    df.attrs["format"] = "agilent_fe"
    return df


def read_scan(path: str | Path, fmt: str = "auto") -> pd.DataFrame:
    """Read a scanner file: ``fmt`` is ``"gpr"``, ``"agilent"`` or ``"auto"`` (decided by its first line)."""
    if fmt not in ("auto", "gpr", "agilent"):
        raise ValueError(f"fmt must be 'auto', 'gpr' or 'agilent', got {fmt!r}.")
    if fmt == "auto":
        with open(path, "r", encoding="latin-1") as fh:
            first = fh.readline()
        fmt = "gpr" if first.lstrip("\ufeff\"").upper().startswith("ATF") else "agilent"
    return read_gpr(path) if fmt == "gpr" else read_agilent_fe(path)


# --------------------------------------------------------------------------- column resolution


def _scan_kind(df: pd.DataFrame) -> str:
    if any(_GPR_F.match(str(c)) for c in df.columns):
        return "gpr"
    if "gMedianSignal" in df.columns or "rMedianSignal" in df.columns:
        return "agilent"
    return "table"


def _channel_columns(
    df: pd.DataFrame, kind: str, signal: str | int | None, background: str | None, role: str
) -> dict[str, object]:
    """Columns of one channel: signal, background, flags marking a bad spot, saturation."""
    cols = list(df.columns)
    out: dict[str, object] = {
        "kind": kind,
        "signal": None,
        "background": None,
        "bad": [],
        "saturated": None,
        "pct_sat": None,
    }
    if kind == "gpr":
        f_cols: dict[int, str] = {}
        for c in cols:
            mc = _GPR_F.match(str(c))
            if mc is None:
                continue
            wl_i = int(mc.group(1))
            if wl_i not in f_cols or mc.group(2) == "Median":
                f_cols[wl_i] = c
        if isinstance(signal, (int, np.integer)):
            if int(signal) not in f_cols:
                raise ValueError(
                    f"No 'F{int(signal)} Median'/'Mean' column; wavelengths in this file: {sorted(f_cols)}."
                )
            sig = f_cols[int(signal)]
        elif signal is not None:
            sig = str(signal)
        else:
            prefer = _PROTEIN_WAVELENGTHS if role == "protein" else _DNA_WAVELENGTHS
            hit = [w for w in prefer if w in f_cols]
            if hit:
                sig = f_cols[hit[0]]
            elif len(f_cols) == 1:
                sig = next(iter(f_cols.values()))
            elif role == "dna":
                return out
            else:
                raise ValueError(
                    f"Cannot tell which channel holds the protein signal (wavelengths {sorted(f_cols)}); pass signal=..."
                )
        if sig not in cols:
            raise ValueError(f"Column {sig!r} is not in the scan table.")
        out["signal"] = sig
        m = _GPR_F.match(sig)
        if m is not None:
            wl, stat_kind = m.group(1), m.group(2)
            if background == "auto":
                for bg_cand in (f"B{wl} {stat_kind}", f"B{wl} Median", f"B{wl}"):
                    if bg_cand in cols:
                        out["background"] = bg_cand
                        break
            for sat_cand in (f"F{wl} % Sat.", f"F{wl} %Sat."):
                if sat_cand in cols:
                    out["pct_sat"] = sat_cand
                    break
    elif kind == "agilent":
        if signal is not None:
            sig = str(signal)
        elif role == "protein":
            sig = "rMedianSignal" if "rMedianSignal" in cols else "gMedianSignal"
        else:
            sig = "gMedianSignal" if "gMedianSignal" in cols else None  # type: ignore[assignment]
        if sig is None:
            return out
        if sig not in cols:
            raise ValueError(f"Column {sig!r} is not in the scan table.")
        out["signal"] = sig
        ch = sig[0] if sig[:1] in ("g", "r") else None
        if ch is not None:
            if background == "auto" and f"{ch}BGMedianSignal" in cols:
                out["background"] = f"{ch}BGMedianSignal"
            out["bad"] = [c for c in (f"{ch}IsFeatNonUnifOL", f"{ch}IsBGNonUnifOL") if c in cols]
            if f"{ch}IsSaturated" in cols:
                out["saturated"] = f"{ch}IsSaturated"
    else:
        if signal is None:
            if role == "dna":
                return out
            raise ValueError("For a plain table pass signal=<column name>.")
        if str(signal) not in cols:
            raise ValueError(f"Column {signal!r} is not in the scan table.")
        out["signal"] = str(signal)
    if background not in (None, "auto"):
        if str(background) not in cols:
            raise ValueError(f"Background column {background!r} is not in the scan table.")
        out["background"] = str(background)
    return out


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)


def _channel_values(df: pd.DataFrame, ch: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(background-subtracted signal, bad-spot mask, saturated mask) of one channel."""
    raw = _num(df, str(ch["signal"]))
    val = raw - _num(df, str(ch["background"])) if ch["background"] is not None else raw.copy()
    bad = ~np.isfinite(val)
    for col in ch["bad"]:  # type: ignore[union-attr]
        bad |= _num(df, str(col)) > 0
    sat = np.zeros(len(df), dtype=bool)
    if ch["saturated"] is not None:
        sat |= _num(df, str(ch["saturated"])) > 0
    if ch["pct_sat"] is not None:
        sat |= _num(df, str(ch["pct_sat"])) >= 50.0  # the median pixel is saturated
    if ch.get("kind") != "agilent":
        sat |= raw >= 65535.0  # 16-bit GenePix/generic fallback (Agilent scanners are 20-bit)
    return val, bad, sat


# --------------------------------------------------------------------------- numeric pieces


def _sliding_nanmedian(grid: np.ndarray, window: int) -> np.ndarray:
    """Median of the finite values in the ``window x window`` neighbourhood of every cell."""
    half = window // 2
    padded = np.pad(grid.astype(np.float64, copy=False), half, constant_values=np.nan)
    n_rows, n_cols = grid.shape
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    rows_per_chunk = max(1, int(16_000_000 // max(1, n_cols * window * window)))
    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(n_rows, r0 + rows_per_chunk)
        win = np.lib.stride_tricks.sliding_window_view(padded[r0 : r1 + 2 * half], (window, window))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # neighbourhoods without any finite value
            out[r0:r1] = np.nanmedian(win.reshape(r1 - r0, n_cols, -1), axis=2)
    return out


def _kmer_counts(digits: np.ndarray, q: int, k: int) -> np.ndarray:
    """(N, q**k) float64 counts of every k-mer in every row."""
    n, seq_len = digits.shape
    n_win = seq_len - k + 1
    if n_win <= 0:
        raise ValueError(f"Sequence length {seq_len} must be >= k={k} for DNA k-mer regression.")
    codes = np.zeros((n, n_win), dtype=np.int64)
    for p in range(k):
        codes = codes * q + digits[:, p : p + n_win]
    flat = (np.arange(n, dtype=np.int64)[:, None] * (q**k) + codes).reshape(-1)
    return np.bincount(flat, minlength=n * q**k).reshape(n, q**k).astype(np.float64)


def _fit_dna_expected(
    digits: np.ndarray, dna: np.ndarray, fit_mask: np.ndarray, q: int, k: int = 3
) -> tuple[np.ndarray, float]:
    """Expected DNA signal of every probe from a linear model on its k-mer counts; also R^2."""
    n = digits.shape[0]
    n_feat = q**k + 1
    xtx = np.zeros((n_feat, n_feat), dtype=np.float64)
    xty = np.zeros(n_feat, dtype=np.float64)
    chunk = 100_000
    for i0 in range(0, n, chunk):
        sel = np.flatnonzero(fit_mask[i0 : i0 + chunk]) + i0
        if sel.size == 0:
            continue
        x = np.concatenate([np.ones((sel.size, 1)), _kmer_counts(digits[sel], q, k)], axis=1)
        xtx += x.T @ x
        xty += x.T @ dna[sel]
    # Small ridge on count features (not intercept) stabilizes collinear trinucleotide counts
    reg = np.full(n_feat, 1e-6, dtype=np.float64)
    reg[0] = 0.0
    xtx[np.diag_indices(n_feat)] += reg
    beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    expected = np.empty(n, dtype=np.float64)
    for i0 in range(0, n, chunk):
        x = np.concatenate(
            [np.ones((min(chunk, n - i0), 1)), _kmer_counts(digits[i0 : i0 + chunk], q, k)], axis=1
        )
        expected[i0 : i0 + chunk] = x @ beta
    resid = dna[fit_mask] - expected[fit_mask]
    tot = dna[fit_mask] - dna[fit_mask].mean()
    r2 = 1.0 - float(resid @ resid) / float(tot @ tot) if float(tot @ tot) > 0 else float("nan")
    return expected, r2


def _clean_id_series(series: pd.Series) -> np.ndarray:
    """Convert probe IDs to stripped strings without turning integral floats into '1.0'."""
    is_float = pd.api.types.is_float_dtype(series.dtype)
    out = np.empty(len(series), dtype=object)
    for i, val in enumerate(series.tolist()):
        if pd.isna(val):
            out[i] = ""
        elif is_float and isinstance(val, (float, np.floating)) and math.isfinite(float(val)) and float(val).is_integer():
            out[i] = str(int(val))
        else:
            out[i] = str(val).strip()
    return out


# --------------------------------------------------------------------------- normalisation


def normalize_pbm_slide(
    scan: pd.DataFrame,
    *,
    dna_scan: pd.DataFrame | None = None,
    probe_map: pd.DataFrame | dict[str, str] | None = None,
    signal: str | int | None = None,
    background: str | None = "auto",
    dna_signal: str | int | None = None,
    dna_background: str | None = "auto",
    id_col: str | None = None,
    seq_col: str | None = None,
    alphabet: str = DNA4_ALPHABET,
    block: int | None = None,
    dna_method: str = "auto",
    dna_ratio_range: tuple[float, float] | None = (0.5, 2.0),
    detrend: str | None = "ratio",
    detrend_window: int = 15,
    drop_flagged: bool = True,
    drop_saturated: bool = False,
    drop_controls: bool = True,
    aggregate: str | None = "median",
    min_spots: int = 1,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Normalise one PBM array and return probe intensities ready for ``fit``.

    Args:
        scan: The protein-channel scan, from :func:`read_gpr` / :func:`read_agilent_fe` (or any
            table, with ``signal`` naming the intensity column).
        dna_scan: A second scan of the same slide holding the DNA (Cy3-dUTP) channel, when it was
            scanned into its own file. If ``scan`` itself has a DNA channel (a 532 nm column next to
            the protein wavelength, or the green channel of a two-colour Agilent file) it is found
            without this.
        probe_map: Feature ID -> sequence: the table returned by :func:`gkmpbm.assemble_chip`
            (columns ``probe_id``, ``seq``; ``role`` and ``base_id`` are carried along), any table
            with those two columns, or a dict. Not needed if the scan has a sequence column
            (``seq_col``, or Agilent's ``Sequence``).
        signal, background: Protein-channel column (or a wavelength such as ``488``) and its local
            background column. Defaults: 488 nm, else 635 nm, in a GPR; the red, else green, channel
            of an Agilent file. ``background=None`` skips the subtraction.
        dna_signal, dna_background: The same for the DNA channel.
        id_col, seq_col: Columns holding the feature ID and (optionally) the sequence, if not the
            format's own (``ID`` / ``ProbeName``).
        alphabet: Alphabet of the probe sequences (used for the DNA regression).
        block: Analyse only this GPR block (one array of a multi-array slide). By default every
            block is normalised on its own and reported separately.
        dna_method: ``"regression"`` (expected DNA signal from the trinucleotide content, then
            protein / (observed / expected)), ``"ratio"`` (protein divided by the DNA signal relative
            to its median; no sequences needed), ``"none"``, or ``"auto"`` (the best the inputs allow).
        dna_ratio_range: Spots whose observed / expected DNA ratio is outside this range are
            discarded; ``None`` keeps them.
        detrend: ``"ratio"`` divides each spot by (median of its ``detrend_window`` x
            ``detrend_window`` neighbourhood / median of the array); ``"subtract"`` subtracts the
            difference instead (for signals near zero); ``None`` skips it.
        drop_flagged: Discard spots the image analysis flagged (GenePix ``Flags < 0``; Agilent
            non-uniformity outliers and manual flags).
        drop_saturated: Discard saturated spots. Off by default, because they are the strongest
            binders; their value is a lower bound and the summary counts them.
        drop_controls: Discard the vendor's own control features (Agilent ``ControlType != 0``).
        aggregate: ``"median"`` (default) or ``"mean"`` over the spots of each sequence, or ``None``
            for one row per feature with every intermediate column.
        min_spots: Drop sequences left with fewer good spots than this.

    Returns:
        ``(table, summary)``. Aggregated: ``seq``, ``y``, ``n_spots``, ``y_sd`` (plus ``role`` /
        ``base_id`` from the probe map and ``block`` when there are several). ``summary`` reports the
        columns used and how many spots were flagged, saturated, off-range in DNA, unmapped and kept.
    """
    if dna_method not in ("auto", "regression", "ratio", "none"):
        raise ValueError(f"dna_method must be 'auto', 'regression', 'ratio' or 'none', got {dna_method!r}.")
    if detrend not in (None, "ratio", "subtract"):
        raise ValueError(f"detrend must be 'ratio', 'subtract' or None, got {detrend!r}.")
    if aggregate not in (None, "median", "mean"):
        raise ValueError(f"aggregate must be 'median', 'mean' or None, got {aggregate!r}.")
    if int(detrend_window) < 3 or int(detrend_window) % 2 == 0:
        raise ValueError(f"detrend_window must be an odd number >= 3, got {detrend_window}.")
    n = len(scan)
    if n == 0:
        raise ValueError("The scan table is empty.")
    kind = _scan_kind(scan)
    cols = set(scan.columns)

    # ---- protein channel
    p_ch = _channel_columns(scan, kind, signal, background, "protein")
    y_raw, bad, sat = _channel_values(scan, p_ch)
    if kind == "gpr" and "Flags" in cols:
        bad |= _num(scan, "Flags") < 0
    if kind == "agilent" and "IsManualFlag" in cols:
        bad |= _num(scan, "IsManualFlag") > 0

    # ---- layout
    def _safe_int_coord(col_name: str, fill_missing: int = -1) -> tuple[np.ndarray, np.ndarray]:
        vals = _num(scan, col_name)
        fin = np.isfinite(vals)
        arr_i = np.where(fin, vals, fill_missing).astype(np.int64)
        return arr_i, fin

    if kind == "gpr":
        if "Block" in cols:
            blk, blk_fin = _safe_int_coord("Block", -1)
            bad |= ~blk_fin
        else:
            blk = np.ones(n, dtype=np.int64)
        row_c, col_c, key_cols = "Row", "Column", [c for c in ("Block", "Row", "Column") if c in cols]
    elif kind == "agilent":
        blk = np.ones(n, dtype=np.int64)
        row_c, col_c = "Row", "Col"
        key_cols = ["FeatureNum"] if "FeatureNum" in cols else [c for c in ("Row", "Col") if c in cols]
    else:
        if "block" in cols:
            blk, blk_fin = _safe_int_coord("block", -1)
            bad |= ~blk_fin
        else:
            blk = np.ones(n, dtype=np.int64)
        row_c, col_c = "row", "col"
        key_cols = [c for c in ("block", "row", "col") if c in cols]
    has_xy = row_c in cols and col_c in cols
    if has_xy:
        rows_i, r_fin = _safe_int_coord(row_c, -1)
        cols_i, c_fin = _safe_int_coord(col_c, -1)
        bad |= (~r_fin) | (~c_fin)
    else:
        rows_i = np.zeros(n, dtype=np.int64)
        cols_i = np.zeros(n, dtype=np.int64)

    # ---- feature IDs
    if id_col is not None:
        if id_col not in cols:
            raise ValueError(f"id_col {id_col!r} is not in the scan table.")
        id_use = id_col
    else:
        id_use = next((c for c in (("ID", "Name") if kind == "gpr" else ("ProbeName", "probe_id", "id")) if c in cols), None)
    ids = _clean_id_series(scan[id_use]) if id_use is not None else np.array([""] * n, dtype=object)

    # ---- DNA channel
    dna: np.ndarray | None = None
    d_sat = np.zeros(n, dtype=bool)
    dna_col_used: str | None = None
    if dna_method != "none":
        if dna_scan is not None:
            d_kind = _scan_kind(dna_scan)
            d_ch = _channel_columns(dna_scan, d_kind, dna_signal, dna_background, "dna")
            if d_ch["signal"] is None:
                raise ValueError("No DNA channel was found in dna_scan; pass dna_signal=...")
            if len(dna_scan) != n or not key_cols or any(c not in dna_scan.columns for c in key_cols):
                raise ValueError("dna_scan does not describe the same features as scan (different size or layout columns).")
            if any(scan[c].isna().any() or dna_scan[c].isna().any() for c in key_cols):
                raise ValueError(f"dna_scan alignment keys {key_cols} contain NaN values.")
            if not all(np.array_equal(scan[c].to_numpy(), dna_scan[c].to_numpy()) for c in key_cols):
                # same features in another order: line the DNA scan up with the protein scan
                right = dna_scan[key_cols].reset_index(drop=True).assign(_pos=np.arange(n))
                merged = scan[key_cols].reset_index(drop=True).merge(right, on=key_cols, how="left")
                if len(merged) != n or merged["_pos"].isna().any():
                    raise ValueError("dna_scan does not contain every feature of scan exactly once.")
                dna_scan = dna_scan.iloc[merged["_pos"].to_numpy(dtype=np.int64)].reset_index(drop=True)
            if id_use is not None and id_use in dna_scan.columns:
                d_ids = _clean_id_series(dna_scan[id_use])
                both_nonempty = (ids != "") & (d_ids != "")
                if np.any(both_nonempty) and not np.array_equal(ids[both_nonempty], d_ids[both_nonempty]):
                    raise ValueError(f"dna_scan feature IDs in {id_use!r} do not match scan after aligning on {key_cols}.")
            dna, d_bad, d_sat = _channel_values(dna_scan, d_ch)
            if d_kind == "gpr" and "Flags" in dna_scan.columns:
                d_bad |= _num(dna_scan, "Flags") < 0
            if d_kind == "agilent" and "IsManualFlag" in dna_scan.columns:
                d_bad |= _num(dna_scan, "IsManualFlag") > 0
            bad |= d_bad
            dna_col_used = f"dna_scan:{d_ch['signal']}"
        else:
            d_ch = _channel_columns(scan, kind, dna_signal, dna_background, "dna")
            if d_ch["signal"] is not None and d_ch["signal"] != p_ch["signal"]:
                dna, d_bad, d_sat = _channel_values(scan, d_ch)
                bad |= d_bad
                dna_col_used = str(d_ch["signal"])
    if dna is None and dna_method in ("regression", "ratio"):
        raise ValueError(f"dna_method={dna_method!r} needs a DNA channel: pass dna_scan or dna_signal.")

    # ---- sequences
    seqs = np.array([None] * n, dtype=object)
    extra: dict[str, np.ndarray] = {}
    if probe_map is not None:
        if isinstance(probe_map, dict):
            lut = {
                str(k).strip(): str(v).strip().upper()
                for k, v in probe_map.items()
                if not pd.isna(k) and not pd.isna(v) and str(v).strip()
            }
            pm = None
        else:
            if not {"probe_id", "seq"} <= set(probe_map.columns):
                raise ValueError("probe_map needs the columns 'probe_id' and 'seq'.")
            pm = probe_map.copy()
            pm["_pid_clean"] = _clean_id_series(pm["probe_id"])
            pm = pm[pm["_pid_clean"] != ""].drop_duplicates("_pid_clean").set_index("_pid_clean")
            lut = {
                str(k): str(v).strip().upper()
                for k, v in pm["seq"].items()
                if not pd.isna(v) and str(v).strip()
            }
        seqs = np.array([lut.get(i) for i in ids], dtype=object)
        if pm is not None:
            for c in ("role", "base_id"):
                if c in pm.columns:
                    cmap = pm[c].to_dict()
                    extra[c] = np.array([cmap.get(i) for i in ids], dtype=object)
    else:
        s_col = seq_col if seq_col is not None else ("Sequence" if "Sequence" in cols else None)
        if s_col is not None:
            if s_col not in cols:
                raise ValueError(f"seq_col {s_col!r} is not in the scan table.")
            seqs = np.array(
                [None if pd.isna(v) else (str(v).strip().upper() or None) for v in scan[s_col].tolist()],
                dtype=object,
            )

    # ---- which spots are in play (filter controls/flagged BEFORE sequence validation)
    in_block = (blk >= 0) if block is None else (blk == int(block))
    if block is not None and not in_block.any():
        valid_blocks = sorted(set(blk[blk >= 0].tolist()))
        raise ValueError(f"Block {block} is not in the scan (blocks: {valid_blocks}).")
    control = np.zeros(n, dtype=bool)
    if kind == "agilent" and "ControlType" in cols:
        control = _num(scan, "ControlType") != 0
    pre_keep = in_block & np.isfinite(y_raw)
    if drop_flagged:
        pre_keep &= ~bad
    if drop_saturated:
        pre_keep &= ~sat & ~d_sat
    if drop_controls:
        pre_keep &= ~control

    alpha_u = alphabet.upper()
    alpha_set = set(alpha_u)
    has_seq = np.array([s is not None for s in seqs], dtype=bool)
    # Clear non-eligible rows (controls/flagged/other blocks) whose sequences aren't valid library probes
    if (~pre_keep & has_seq).any():
        for idx in np.flatnonzero(~pre_keep & has_seq):
            sv = seqs[idx]
            if sv is None or any(ch not in alpha_set for ch in sv):
                seqs[idx] = None
                has_seq[idx] = False
    elig_seq = pre_keep & has_seq
    if elig_seq.any():
        lens = {len(s) for s in seqs[elig_seq]}
        if len(lens) != 1:
            raise ValueError(f"Probe sequences have different lengths ({sorted(lens)}); a PBM array needs one length.")
        probe_len_use = next(iter(lens))
        # Clear out-of-length sequences on non-eligible rows (e.g. Agilent control probes)
        if (~pre_keep & has_seq).any():
            for idx in np.flatnonzero(~pre_keep & has_seq):
                if len(seqs[idx]) != probe_len_use:
                    seqs[idx] = None
                    has_seq[idx] = False
    elif has_seq.any():
        lens = {len(s) for s in seqs[has_seq]}
        if len(lens) != 1:
            raise ValueError(f"Probe sequences have different lengths ({sorted(lens)}); a PBM array needs one length.")
        probe_len_use = next(iter(lens))
    else:
        probe_len_use = 0

    if probe_map is not None or has_seq.any():
        unmapped = ~has_seq
    else:  # no sequences anywhere: features are keyed by their ID, and blank spots are dropped
        unmapped = np.isin(np.char.lower(ids.astype(str)), ["", "nan", "none", "empty", "blank"])
    pre_dna_keep = pre_keep & ~unmapped
    keep = pre_dna_keep.copy()

    # ---- DNA normalisation
    method = dna_method
    if method == "auto":
        method = "none" if dna is None else ("regression" if elig_seq.any() else "ratio")
    if method == "regression" and not elig_seq.any():
        raise ValueError("dna_method='regression' needs probe sequences: pass probe_map or seq_col.")
    y = y_raw.copy()
    dna_expected = np.full(n, np.nan, dtype=np.float64)
    dna_ratio = np.full(n, np.nan, dtype=np.float64)
    dna_outlier = np.zeros(n, dtype=bool)
    dna_r2: dict[int, float] = {}
    blocks = sorted(set(blk[in_block].tolist()))
    k_dna = min(3, probe_len_use) if probe_len_use >= 1 else 3
    if method != "none":
        assert dna is not None
        digits = None
        if method == "regression":
            digits = np.zeros((n, probe_len_use), dtype=np.uint8)
            valid_enc = elig_seq if block is not None else has_seq
            if valid_enc.any():
                digits[valid_enc] = encode_qary_seqs(list(seqs[valid_enc]), alphabet=alpha_u)
        n_feat_dna = len(alpha_u) ** k_dna + 1
        for b in blocks:
            in_b = blk == b
            fit_mask = keep & in_b & np.isfinite(dna) & (dna > 0) & (~d_sat)
            if int(fit_mask.sum()) == 0 and block is None and len(blocks) > 1:
                warnings.warn(f"Block {b} has no usable spots with positive DNA signal; skipping.", RuntimeWarning, stacklevel=2)
                continue
            if int(fit_mask.sum()) < 10:
                if block is None and len(blocks) > 1:
                    warnings.warn(
                        f"Block {b}: fewer than 10 usable spots with a positive DNA signal; skipping DNA regression.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    keep[in_b] = False
                    continue
                raise ValueError(f"Block {b}: fewer than 10 usable spots with a positive DNA signal.")
            use_reg = method == "regression"
            if use_reg and int(fit_mask.sum()) < max(10, n_feat_dna + 1):
                if dna_method == "auto":
                    warnings.warn(
                        f"Block {b}: only {int(fit_mask.sum())} spots (< {n_feat_dna + 1} needed for "
                        f"{k_dna}-mer DNA regression); falling back to dna_method='ratio' for this block.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    use_reg = False
            if use_reg:
                assert digits is not None
                exp_b, r2 = _fit_dna_expected(digits[in_b], dna[in_b], fit_mask[in_b], len(alpha_u), k=k_dna)
                mask_valid = has_seq[in_b]
                dna_expected[in_b] = np.where(mask_valid, exp_b, np.nan)
                dna_r2[int(b)] = r2
            else:
                med_b = float(np.median(dna[fit_mask]))
                mask_valid = np.ones(int(in_b.sum()), dtype=bool) if method != "regression" else has_seq[in_b]
                dna_expected[in_b] = np.where(mask_valid, med_b, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            dna_ratio = np.where(np.isfinite(dna_expected) & (dna_expected > 0), dna / dna_expected, np.nan)
        eval_mask = has_seq if method == "regression" else np.ones(n, dtype=bool)
        dna_outlier = eval_mask & (~np.isfinite(dna_ratio) | (dna_ratio <= 0))
        if dna_ratio_range is not None:
            lo, hi = float(dna_ratio_range[0]), float(dna_ratio_range[1])
            dna_outlier |= eval_mask & ((dna_ratio < lo) | (dna_ratio > hi))
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(dna_outlier | ~eval_mask, np.nan, y_raw / dna_ratio)
        keep &= ~dna_outlier

    # ---- spatial detrending, one block at a time
    n_not_detrended = 0
    did_detrend = False
    if detrend is not None and has_xy:
        for b in blocks:
            sel = np.flatnonzero(keep & (blk == b))
            if sel.size < 10:
                continue
            r = rows_i[sel] - rows_i[sel].min()
            c = cols_i[sel] - cols_i[sel].min()
            n_grid_cells = (int(r.max()) + 1) * (int(c.max()) + 1)
            if n_grid_cells > 25_000_000:
                raise ValueError(
                    f"Block {b}: spatial grid ({int(r.max()) + 1} x {int(c.max()) + 1}) exceeds 25M cells; "
                    "pass detrend=None for sparse or pixel-coordinate tables."
                )
            grid = np.full((int(r.max()) + 1, int(c.max()) + 1), np.nan, dtype=np.float64)
            grid[r, c] = y[sel]
            local = _sliding_nanmedian(grid, int(detrend_window))[r, c]
            glob = float(np.median(y[sel]))
            if detrend == "ratio":
                ok = np.isfinite(local) & (local > 0) & (glob > 0)
                if bool(ok.any()):
                    local_eff = np.maximum(local[ok], 0.05 * glob)
                    y[sel[ok]] = y[sel[ok]] / (local_eff / glob)
                elif glob <= 0:
                    warnings.warn(
                        f"Block {b}: global median intensity ({glob:.3g}) <= 0; skipping detrend='ratio'. "
                        "Use detrend='subtract' for background-subtracted signals centered near zero.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                ok = np.isfinite(local)
                if bool(ok.any()):
                    y[sel[ok]] = y[sel[ok]] - local[ok] + glob
            n_not_detrended += int((~ok).sum())
            did_detrend = did_detrend or bool(ok.any())

    n_dna_sat = int((d_sat & in_block).sum()) if dna is not None else 0
    summary: dict[str, object] = {
        "format": kind,
        "n_features": int(in_block.sum()),
        "blocks": [int(b) for b in blocks],
        "signal_column": p_ch["signal"],
        "background_column": p_ch["background"],
        "dna_column": dna_col_used,
        "dna_method": method,
        "detrend": detrend if did_detrend else None,
        "detrend_window": int(detrend_window) if did_detrend else None,
        "n_flagged": int((bad & in_block).sum()),
        "n_saturated": int((sat & in_block).sum()),
        "n_dna_saturated": n_dna_sat,
        "n_vendor_controls": int((control & in_block).sum()),
        "n_unmapped": int((unmapped & in_block & ~control).sum()),
        "n_dna_outliers": int((pre_dna_keep & dna_outlier & in_block).sum()),
        "n_spots_used": int(keep.sum()),
    }
    if dna_r2:
        summary["dna_regression_r2"] = {str(k): round(v, 4) for k, v in dna_r2.items()}
    if n_not_detrended:
        summary["n_spots_not_detrended"] = n_not_detrended
    if summary["n_saturated"] and not drop_saturated:
        warnings.warn(
            f"{summary['n_saturated']} spot(s) are saturated; they are kept and their intensity is a lower bound. "
            "Rescan at a lower gain if they are many, or pass drop_saturated=True.",
            RuntimeWarning,
            stacklevel=2,
        )
    if n_dna_sat and not drop_saturated:
        warnings.warn(
            f"{n_dna_sat} spot(s) have a saturated DNA channel; they are excluded from the regression fit, "
            "and their DNA ratio may be underestimated. Pass drop_saturated=True to drop them.",
            RuntimeWarning,
            stacklevel=2,
        )
    if int(keep.sum()) == 0:
        raise ValueError(f"No usable spot is left after filtering: {summary}.")

    feat = pd.DataFrame(
        {
            "probe_id": ids,
            "seq": seqs,
            "block": blk,
            "row": rows_i,
            "col": cols_i,
            "signal": y_raw,
            "y": np.where(keep, y, np.nan),
            "flagged": bad,
            "saturated": sat,
            "kept": keep,
        }
    )
    if dna is not None:
        feat.insert(6, "dna", dna)
        feat.insert(7, "dna_expected", dna_expected)
        feat.insert(8, "dna_ratio", dna_ratio)
    for c, vals in extra.items():
        feat[c] = vals
    feat = feat[in_block].reset_index(drop=True)
    if aggregate is None:
        return feat, summary

    good = feat[feat["kept"]]
    key = "seq" if has_seq.any() else "probe_id"
    by = [key] if len(blocks) == 1 else ["block", key]
    grp = good.groupby(by, sort=False)["y"]
    table = (grp.median() if aggregate == "median" else grp.mean()).rename("y").to_frame()
    table["n_spots"] = grp.size()
    table["y_sd"] = grp.std(ddof=1)
    for c in extra:
        table[c] = good.groupby(by, sort=False)[c].first()
    table = table[table["n_spots"] >= int(min_spots)].reset_index()
    lead = [key, "y", "n_spots", "y_sd"]
    table = table[lead + [c for c in table.columns if c not in lead]]
    summary["n_sequences"] = int(len(table))
    summary["aggregate"] = aggregate
    summary["median_spots_per_sequence"] = float(table["n_spots"].median()) if len(table) else 0.0
    return table, summary

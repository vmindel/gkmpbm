"""From a designed probe list to something that can be ordered.

* :func:`assemble_chip` turns designed probes into the complete feature list of one array:
  ``n_replicates`` copies of every probe under unique IDs, negative (background) and positive
  (consensus-site) controls, padding to the exact feature count of the array format, and a shuffled
  order.
* :func:`export_order` writes that list in the form a vendor takes: an Agilent eArray / SureDesign
  probe upload, an IDT sheet with modification codes (``/iMe-dC/`` ...) for chemically synthesised
  modified oligos, duplexes or hairpins, a plain name + sequence table for oligo pools, or a generic
  CSV.

What is checked against vendor documentation and what is not is stated on each constant below;
array capacities in particular should be compared with the number the vendor's design tool shows.
"""

from __future__ import annotations

import csv
import math
import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .pbm import (
    DEFAULT_CHEM_MAPS,
    DNA4_ALPHABET,
    MOD_5MC_ALPHABET,
    _batch_violation_counts,
    _build_stem_pairs,
    _max_run_per_row,
    _resolve_q_alphabet_comp,
    _validate_hazard_thresholds,
    encode_qary_seqs,
    rc_qary_lmer_table,
    resolve_chem_identity,
    reverse_complement_qary_str,
)

__all__ = [
    "AGILENT_FORMATS",
    "IDT_MOD_CODES",
    "ORDER_VENDORS",
    "assemble_chip",
    "export_order",
    "to_vendor_sequence",
]

# Agilent SurePrint custom formats. ``total_features`` is the size of the feature grid of one array;
# ``user_features`` is what is left for your own probes once Agilent's control grid is placed, as
# listed for custom gene-expression designs. The control grid differs between application types
# (CGH designs leave fewer), so treat ``user_features`` as a default and compare it with the count
# eArray / SureDesign reports for your design; ``assemble_chip(n_features=...)`` overrides it.
AGILENT_FORMATS: dict[str, dict[str, int]] = {
    "8x15K": {"arrays_per_slide": 8, "total_features": 15744, "user_features": 15208},
    "4x44K": {"arrays_per_slide": 4, "total_features": 45220, "user_features": 43843},
    "2x105K": {"arrays_per_slide": 2, "total_features": 105072, "user_features": 103747},
    "1x244K": {"arrays_per_slide": 1, "total_features": 243504, "user_features": 241399},
    "8x60K": {"arrays_per_slide": 8, "total_features": 62976, "user_features": 61657},
    "4x180K": {"arrays_per_slide": 4, "total_features": 180880, "user_features": 176032},
    "2x400K": {"arrays_per_slide": 2, "total_features": 420288, "user_features": 416505},
    "1x1M": {"arrays_per_slide": 1, "total_features": 974016, "user_features": 973022},
}

# Agilent eArray probe-upload rules (eArray help, "Probe file formats and requirements for uploading").
_AGILENT_MAX_ID_LEN = 15
_AGILENT_MIN_LEN = 20
_AGILENT_MAX_LEN = 60
_AGILENT_MAX_ROWS = 200_000
_AGILENT_BAD_ID_CHARS = set("\"'<>/\\ \t")

# IDT modification codes as (5' end, internal, 3' end).
IDT_MOD_CODES: dict[str, tuple[str, str, str]] = {
    "5mC": ("/5Me-dC/", "/iMe-dC/", "/3Me-dC/"),
    "5hmC": ("/55HydMe-dC/", "/i5HydMe-dC/", "/35HydMe-dC/"),
}

# Per-symbol vendor codes for the built-in alphabets. In ACMWGT, M is 5mC on the strand being
# written, and W is an ordinary G whose partner on the other strand is 5mC.
_DEFAULT_IDT_SYMBOL_CODES: dict[str, dict[str, str | tuple[str, str, str]]] = {
    DNA4_ALPHABET: {},
    MOD_5MC_ALPHABET: {"M": IDT_MOD_CODES["5mC"], "W": "G"},
}

ORDER_VENDORS = ("agilent", "idt", "pool", "generic")
_STRANDS = ("top", "both", "hairpin")
_ROLE_CODE = {"library": "L", "negative": "N", "positive": "P"}


# --------------------------------------------------------------------------- helpers


def _resolve_capacity(chip_format: str | None, n_features: int | None) -> tuple[int | None, dict[str, object]]:
    info: dict[str, object] = {"chip_format": None}
    cap: int | None = None
    if chip_format is not None:
        key = {k.upper(): k for k in AGILENT_FORMATS}.get(str(chip_format).upper())
        if key is None:
            raise ValueError(
                f"Unknown chip_format {chip_format!r}; known Agilent formats: {', '.join(AGILENT_FORMATS)}. "
                "For any other array pass n_features=... instead."
            )
        fmt = AGILENT_FORMATS[key]
        info.update({"chip_format": key, **fmt})
        cap = int(fmt["user_features"])
    if n_features is not None:
        cap = int(n_features)
        if cap < 1:
            raise ValueError(f"Expected n_features >= 1, got {n_features}.")
        if "total_features" in info and cap > int(info["total_features"]):  # type: ignore[call-overload]
            raise ValueError(
                f"n_features={cap} exceeds the {info['total_features']} features of one {info['chip_format']} array."
            )
    return cap, info


def _common_flanks(arr: np.ndarray) -> tuple[int, int]:
    """Lengths of the prefix and suffix that are identical in every row."""
    const = (arr == arr[:1]).all(axis=0)
    n = int(const.size)
    pre = 0
    while pre < n and const[pre]:
        pre += 1
    suf = 0
    while suf < n - pre and const[n - 1 - suf]:
        suf += 1
    return pre, suf


def _decode_rows(arr: np.ndarray, alphabet: str) -> list[str]:
    lut = np.frombuffer(alphabet.encode("ascii"), dtype=np.uint8)
    return [row.tobytes().decode("ascii") for row in lut[arr]]


def _parse_probe_input(probes: Sequence[str] | pd.DataFrame) -> tuple[list[str], list[str]]:
    if isinstance(probes, pd.DataFrame):
        seq_col = next((c for c in ("seq", "sequence", "Sequence", "probe") if c in probes.columns), None)
        if seq_col is None:
            raise ValueError("A probe table needs a 'seq' column.")
        raw_seqs = probes[seq_col].tolist()
        if any(pd.isna(s) or not str(s).strip() for s in raw_seqs):
            raise ValueError("Probe sequences contain missing or empty values.")
        seqs = [str(s).strip().upper() for s in raw_seqs]
        id_col = next((c for c in ("id", "probe_id", "name", "ProbeID") if c in probes.columns), None)
        ids = [str(x).strip() for x in probes[id_col].tolist()] if id_col else [f"probe_{i + 1}" for i in range(len(seqs))]
    else:
        if isinstance(probes, (str, bytes)):
            raise TypeError("probes must be a sequence of strings or a DataFrame, not a bare string.")
        raw_seqs = list(probes)
        if any(s is None or (isinstance(s, (float, np.floating)) and math.isnan(float(s))) or not str(s).strip() for s in raw_seqs):
            raise ValueError("Probe sequences contain missing or empty values.")
        seqs = [str(s).strip().upper() for s in raw_seqs]
        ids = [f"probe_{i + 1}" for i in range(len(seqs))]
    if len(seqs) == 0:
        raise ValueError("No probes given.")
    return seqs, ids


# --------------------------------------------------------------------------- assembly


def assemble_chip(
    probes: Sequence[str] | pd.DataFrame,
    *,
    chip_format: str | None = None,
    n_features: int | None = None,
    n_replicates: int = 1,
    alphabet: str = DNA4_ALPHABET,
    comp: Sequence[int] | None = None,
    chem_map: str | dict[str, str] | None = None,
    var_start: int | None = None,
    var_end: int | None = None,
    n_negative: int | str = "auto",
    negative_controls: Sequence[str] | None = None,
    positive_sites: Sequence[str] | None = None,
    positive_controls: Sequence[str] | None = None,
    positive_positions: int = 5,
    both_orientations: bool = True,
    control_replicates: int | None = None,
    model: object | None = None,
    model_input: str = "probe",
    max_homopolymer: int | None = 3,
    stem_len: int | None = None,
    min_loop: int = 3,
    forbidden_patterns: Sequence[str] = (),
    fill: str = "replicates",
    layout: str = "random",
    seed: int = 0,
    id_prefix: str = "",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build the complete feature list of one array from designed probes.

    Args:
        probes: Full-length probes (flanks included), as strings or as a table with a ``seq`` column
            (and optionally ``id``).
        chip_format: An Agilent format from :data:`AGILENT_FORMATS` (``"8x15K"`` ... ``"1x1M"``): the
            list is then sized to that format's user-available features. ``None`` together with
            ``n_features=None`` means no fixed size: replicates and controls only, no padding.
        n_features: Exact number of features to produce; overrides the format's default capacity.
        n_replicates: Copies of every library probe. Each copy has its own ID, so the vendor's
            layout randomisation places copies independently.
        alphabet, comp, chem_map: Alphabet of the probes (default ``ACGT``); ``chem_map`` only
            matters for the homopolymer rule on custom modified alphabets.
        var_start, var_end: Variable region ``[var_start, var_end)`` inside the probe. By default
            the constant prefix and suffix shared by all probes are detected and used as flanks.
        n_negative: Number of distinct negative controls to generate: random variable regions
            between the library's flanks, free of homopolymer runs and of every positive site.
            ``"auto"`` is about 1% of the array (8 to 500), shrunk if the array is too full. With
            ``model`` the candidates the model predicts lowest are kept.
        negative_controls: Your own negative controls instead (full probes, or variable regions that
            are then given the library's flanks).
        positive_sites: Consensus sites (e.g. ``["TGACTCA"]``). Each is embedded in a negative
            background at ``positive_positions`` offsets spread along the variable region, on both
            strands when ``both_orientations`` (which also reads out the position and orientation
            dependence of the signal). ``None`` with a ``model`` uses the model's top l-mer.
        positive_controls: Your own positive-control probes or variable regions, added as given.
        control_replicates: Copies of every control (default: ``max(n_replicates, 4)``).
        model: Optional fitted model used to rank negative candidates and to pick a default
            positive site. ``model_input`` says what it was fitted on: ``"probe"`` (full probes,
            default) or ``"variable"`` (variable regions only).
        max_homopolymer: Longest run allowed in generated controls (chemical bases when the
            alphabet has a chemical identity); ``None`` disables the rule.
        fill: What to do with features left over on a fixed-size array: ``"replicates"`` (extra
            copies of randomly chosen library probes, default), ``"negative"`` (extra copies of
            negative controls) or ``"none"`` (leave them unused).
        layout: ``"random"`` shuffles all features together; ``"blocked"`` puts replicate ``r`` of
            every probe in the ``r``-th consecutive block (shuffled inside), which keeps copies of
            a probe apart on platforms that print in file order.
        seed: Seed for control generation, fill and shuffling.
        id_prefix: Optional prefix of the generated IDs (keep it short: Agilent allows 15 characters).

    Returns:
        ``(chip, summary)``. ``chip`` has one row per feature: ``feature`` (1-based order),
        ``probe_id`` (unique), ``base_id`` (shared by the copies of one sequence), ``seq``, ``role``
        (``library`` / ``negative`` / ``positive``), ``source`` (the input ID, or a description of
        the control) and ``replicate``. Keep it: it is what maps scanner output back to sequences.
    """
    if fill not in ("replicates", "negative", "none"):
        raise ValueError(f"fill must be 'replicates', 'negative' or 'none', got {fill!r}.")
    if layout not in ("random", "blocked"):
        raise ValueError(f"layout must be 'random' or 'blocked', got {layout!r}.")
    if model_input not in ("probe", "variable"):
        raise ValueError(f"model_input must be 'probe' or 'variable', got {model_input!r}.")
    n_rep = int(n_replicates)
    if n_rep < 1:
        raise ValueError(f"Expected n_replicates >= 1, got {n_replicates}.")
    max_hp, st_len, ml = _validate_hazard_thresholds(max_homopolymer, stem_len, min_loop)
    if int(positive_positions) < 1:
        raise ValueError(f"Expected positive_positions >= 1, got {positive_positions}.")

    q, alpha_u, comp_t = _resolve_q_alphabet_comp(None, alphabet, comp, 4)
    if model is not None:
        m_alpha = str(getattr(model, "alphabet", DNA4_ALPHABET)).upper()
        if m_alpha != alpha_u:
            raise ValueError(
                f"model alphabet {m_alpha!r} does not match chip alphabet {alpha_u!r}."
            )
    lib_seqs, lib_src = _parse_probe_input(probes)
    arr = encode_qary_seqs(lib_seqs, alphabet=alpha_u)
    n_lib, probe_len = int(arr.shape[0]), int(arr.shape[1])
    pre, suf = _common_flanks(arr)
    vs = pre if var_start is None else int(var_start)
    ve = probe_len - suf if var_end is None else int(var_end)
    if not (0 <= vs <= ve <= probe_len):
        raise ValueError(f"Expected 0 <= var_start <= var_end <= probe length {probe_len}, got {vs}, {ve}.")
    var_len = ve - vs
    left, right = lib_seqs[0][:vs], lib_seqs[0][ve:]
    flanks_constant = bool((arr[:, :vs] == arr[:1, :vs]).all() and (arr[:, ve:] == arr[:1, ve:]).all())

    cap, fmt_info = _resolve_capacity(chip_format, n_features)
    n_lib_feat = n_lib * n_rep
    if cap is not None and n_lib_feat > cap:
        raise ValueError(
            f"{n_lib} probes x {n_rep} replicates = {n_lib_feat} features do not fit the {cap} available; "
            f"at most {cap // n_lib} replicate(s) fit, or {cap // n_rep} probes at {n_rep} replicates."
        )
    ctrl_rep = max(n_rep, 4) if control_replicates is None else int(control_replicates)
    if ctrl_rep < 1:
        raise ValueError(f"Expected control_replicates >= 1, got {control_replicates}.")

    rng = np.random.default_rng(seed)
    chem = resolve_chem_identity(alpha_u, comp_t, chem_map if chem_map is not None else DEFAULT_CHEM_MAPS.get(alpha_u))
    lib_set = set(lib_seqs)

    def _full(var_or_probe: str, what: str) -> str:
        s = str(var_or_probe).strip().upper()
        if len(s) == probe_len:
            out = s
        elif len(s) == var_len and flanks_constant:
            out = f"{left}{s}{right}"
        else:
            raise ValueError(
                f"{what} {s!r} has length {len(s)}; expected a full probe ({probe_len}) or a variable region "
                f"({var_len}) to place between the library's constant flanks."
            )
        encode_qary_seqs([out], alphabet=alpha_u)  # raises on symbols outside the alphabet
        return out

    # ---- positive sites
    if positive_sites is not None:
        sites = list(dict.fromkeys(str(s).strip().upper() for s in positive_sites))
    else:
        sites = []
        if model is not None:
            if hasattr(model, "top_lmers"):
                top = model.top_lmers(1)  # type: ignore[attr-defined]
                if len(top) > 0:
                    sites = [str(top["lmer"].iloc[0]).upper()]
            elif getattr(model, "pwm", None) is not None:
                best_idx = model.pwm.argmax(dim=1).detach().cpu().numpy()  # type: ignore[attr-defined]
                sites = ["".join(alpha_u[int(i)] for i in best_idx)]
    for s in sites:
        encode_qary_seqs([s], alphabet=alpha_u)
        if len(s) == 0 or len(s) > var_len:
            raise ValueError(f"Positive site {s!r} does not fit a variable region of {var_len} positions.")
    forb_pats: list[str] = []
    for pat in forbidden_patterns:
        pu = str(pat).strip().upper()
        if not pu:
            continue
        encode_qary_seqs([pu], alphabet=alpha_u)
        forb_pats.append(pu)
        forb_pats.append(reverse_complement_qary_str(pu, alphabet=alpha_u, comp=comp_t))
    forb_pats = sorted(set(forb_pats))
    oriented: list[tuple[str, str]] = []  # (sequence to embed, label)
    seen_oriented: set[str] = set()
    for s in sites:
        if s not in seen_oriented:
            oriented.append((s, f"site {s} fwd"))
            seen_oriented.add(s)
        rc = reverse_complement_qary_str(s, alphabet=alpha_u, comp=comp_t)
        if both_orientations and rc not in seen_oriented:
            oriented.append((rc, f"site {s} rev"))
            seen_oriented.add(rc)
    avoid = sorted({s for s, _ in oriented} | {reverse_complement_qary_str(s, alphabet=alpha_u, comp=comp_t) for s in sites})

    def _offsets(site_len: int) -> list[int]:
        span = var_len - site_len
        n_off = min(int(positive_positions), span + 1)
        return sorted({int(round(x)) for x in np.linspace(0, span, n_off)}) if n_off > 1 else [span // 2]

    n_pos_generated = sum(len(_offsets(len(s))) for s, _ in oriented)
    explicit_pos = [_full(s, "Positive control") for s in positive_controls] if positive_controls is not None else []
    n_pos = n_pos_generated + len(explicit_pos)
    needs_generation = (negative_controls is None and n_negative != 0) or n_pos_generated > 0
    if needs_generation and (var_len < 1 or not flanks_constant):
        raise ValueError(
            "Controls can only be generated between constant flanks: the probes' flanks differ, or no variable "
            "region was found. Pass var_start/var_end, or supply negative_controls / positive_controls yourself "
            "(with n_negative=0)."
        )

    # ---- how many negatives
    explicit_neg = [_full(s, "Negative control") for s in negative_controls] if negative_controls is not None else None
    auto_neg = False
    if explicit_neg is not None:
        n_neg = len(explicit_neg)
    elif isinstance(n_negative, str):
        if n_negative != "auto":
            raise ValueError(f"n_negative must be an integer or 'auto', got {n_negative!r}.")
        auto_neg = True
        n_neg = int(min(500, max(8, round(0.01 * (cap if cap is not None else n_lib_feat)))))
    else:
        n_neg = int(n_negative)
        if n_neg < 0:
            raise ValueError(f"Expected n_negative >= 0, got {n_negative}.")
    if cap is not None:
        room = cap - n_lib_feat
        if (n_neg + n_pos) * ctrl_rep > room:
            fit_neg = room // ctrl_rep - n_pos
            if auto_neg and fit_neg >= 0:
                warnings.warn(
                    f"Only {room} features are left after {n_lib} probes x {n_rep} replicates: the automatic "
                    f"negative controls were cut from {n_neg} to {fit_neg} sequences x {ctrl_rep} copies. "
                    "Lower n_replicates or design fewer probes to keep more controls.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                n_neg = fit_neg
            else:
                raise ValueError(
                    f"Controls do not fit: ({n_neg} negative + {n_pos} positive) x {ctrl_rep} copies = "
                    f"{(n_neg + n_pos) * ctrl_rep} features, but only {room} are left after {n_lib} probes x "
                    f"{n_rep} replicates on {cap} features. Lower n_replicates, control_replicates or the "
                    "number of controls."
                )

    # ---- generate backgrounds (negative controls double as the backgrounds of positive controls)
    left_d = encode_qary_seqs([left], alphabet=alpha_u)[0] if vs > 0 else np.empty(0, dtype=np.uint8)
    right_d = encode_qary_seqs([right], alphabet=alpha_u)[0] if ve < probe_len else np.empty(0, dtype=np.uint8)

    def _level(x: np.ndarray) -> np.ndarray:
        return chem.lut[x] if chem is not None else x

    q_h = chem.q if chem is not None else q
    comp_h = chem.comp if chem is not None else comp_t
    rc_stem_c = rc_qary_lmer_table(q_h, st_len, comp_h, device="cpu").numpy() if st_len is not None else None
    pair_a_c, pair_b_c = _build_stem_pairs(probe_len, st_len, ml) if st_len is not None else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))

    def _hazard_ok(full_rows: np.ndarray) -> np.ndarray:
        ok = np.ones(full_rows.shape[0], dtype=bool)
        lvl = _level(full_rows)
        if max_hp is not None:
            # Check only runs touching/inside [vs, ve) so a long run strictly inside a fixed primer
            # does not relax max_homopolymer inside the variable region.
            sl0 = max(0, vs - max_hp)
            sl1 = min(probe_len, ve + max_hp)
            ok &= _max_run_per_row(lvl[:, sl0:sl1]) <= max_hp
        if st_len is not None and ok.any():
            idx_ok = np.flatnonzero(ok)
            _, n_s = _batch_violation_counts(
                lvl[idx_ok], q_h, rc_stem_c, pair_a_c, pair_b_c, max_homopolymer=None, stem_len=st_len
            )
            ok[idx_ok] = n_s == 0
        return ok

    def _pattern_ok(full_s: str, pats: Sequence[str]) -> bool:
        for pat in pats:
            p_len = len(pat)
            w0 = max(0, vs - p_len + 1)
            w1 = min(probe_len, ve + p_len - 1)
            if pat in full_s[w0:w1]:
                return False
        return True

    def _draw_backgrounds(n_want: int, *, exclude: set[str] | None = None, strict: bool = True) -> list[str]:
        """Random variable regions that pass the run/stem/pattern rules, avoid positive sites, and are new."""
        out: list[str] = []
        seen: set[str] = set() if exclude is None else set(exclude)
        all_avoid = list(dict.fromkeys(list(avoid) + forb_pats))
        for _ in range(400):
            if len(out) >= n_want:
                break
            cand = rng.integers(0, q, size=(max(64, 2 * (n_want - len(out))), var_len), dtype=np.uint8)
            full_rows = np.concatenate(
                [np.broadcast_to(left_d, (cand.shape[0], left_d.size)), cand,
                 np.broadcast_to(right_d, (cand.shape[0], right_d.size))], axis=1,
            )
            ok = _hazard_ok(full_rows)
            for row_ok, var_s in zip(ok, _decode_rows(cand, alpha_u)):
                if not row_ok or var_s in seen:
                    continue
                full_s = f"{left}{var_s}{right}"
                if full_s in lib_set:
                    continue
                if all_avoid and not _pattern_ok(full_s, all_avoid):
                    continue
                seen.add(var_s)
                out.append(var_s)
                if len(out) >= n_want:
                    break
        if strict and len(out) < n_want:
            raise RuntimeError(
                f"Could not draw {n_want} control sequences of length {var_len} under max_homopolymer="
                f"{max_homopolymer}, stem_len={st_len}; relax the rules or supply the controls yourself."
            )
        return out

    neg_vars: list[str] = []
    if explicit_neg is None and n_neg > 0:
        if model is not None:
            space_est = q ** min(var_len, 10)
            n_cand = min(max(20 * n_neg, 2000), max(n_neg, int(0.5 * space_est)))
            cand_vars = _draw_backgrounds(n_cand, strict=False)
            if len(cand_vars) < n_neg:
                raise RuntimeError(
                    f"Could not draw {n_neg} negative control candidates of length {var_len} under "
                    f"max_homopolymer={max_homopolymer}, stem_len={st_len}."
                )
            cand_in = [f"{left}{v}{right}" for v in cand_vars] if model_input == "probe" else cand_vars
            preds = np.asarray(model.predict(cand_in).detach().cpu().numpy(), dtype=np.float64)  # type: ignore[attr-defined]
            neg_vars = [cand_vars[int(i)] for i in np.argsort(preds, kind="stable")[:n_neg]]
        else:
            neg_vars = _draw_backgrounds(n_neg)
    neg_full = explicit_neg if explicit_neg is not None else [f"{left}{v}{right}" for v in neg_vars]

    # ---- positive controls: every (oriented site, offset) inside a background
    pos_full: list[str] = []
    pos_src: list[str] = []
    n_pos_with_run = 0
    if n_pos_generated > 0:
        bg_pool = list(neg_vars) if len(neg_vars) > 0 else _draw_backgrounds(min(16, max(3, q ** min(var_len, 4))), strict=False)
        if not bg_pool:
            bg_pool = _draw_backgrounds(1)
        bg_i = 0
        for site, label in oriented:
            for off in _offsets(len(site)):
                chosen = None
                found_clean = False
                for attempt in range(len(bg_pool)):
                    bg = bg_pool[(bg_i + attempt) % len(bg_pool)]
                    var_s = f"{bg[:off]}{site}{bg[off + len(site):]}"
                    full = f"{left}{var_s}{right}"
                    chosen = full
                    if bool(_hazard_ok(encode_qary_seqs([full], alphabet=alpha_u))[0]) and _pattern_ok(full, forb_pats):
                        found_clean = True
                        break
                if not found_clean:
                    for bg in _draw_backgrounds(32, strict=False):
                        var_s = f"{bg[:off]}{site}{bg[off + len(site):]}"
                        full = f"{left}{var_s}{right}"
                        if bool(_hazard_ok(encode_qary_seqs([full], alphabet=alpha_u))[0]) and _pattern_ok(full, forb_pats):
                            chosen = full
                            found_clean = True
                            break
                if not found_clean:
                    n_pos_with_run += 1
                bg_i += 1
                assert chosen is not None
                pos_full.append(chosen)
                pos_src.append(f"{label} @{off}")
        if n_pos_with_run > 0:
            warnings.warn(
                f"{n_pos_with_run} positive control probe(s) could not satisfy max_homopolymer={max_homopolymer}"
                + (f" / stem_len={st_len}" if st_len is not None else "")
                + " with the requested positive site(s).",
                RuntimeWarning,
                stacklevel=2,
            )
    pos_full.extend(explicit_pos)
    pos_src.extend(f"user positive {i + 1}" for i in range(len(explicit_pos)))

    # ---- entries: (base_id, seq, role, source, copies)
    def _ids(role: str, n: int) -> list[str]:
        width = max(1, len(str(max(n, 1))))
        return [f"{id_prefix}{_ROLE_CODE[role]}{i + 1:0{width}d}" for i in range(n)]

    base_ids = _ids("library", n_lib) + _ids("negative", len(neg_full)) + _ids("positive", len(pos_full))
    seqs_all = lib_seqs + list(neg_full) + pos_full
    roles = ["library"] * n_lib + ["negative"] * len(neg_full) + ["positive"] * len(pos_full)
    neg_src = (
        [f"user negative {i + 1}" for i in range(len(neg_full))]
        if explicit_neg is not None
        else [("model-ranked background" if model is not None else "random background")] * len(neg_full)
    )
    sources = lib_src + neg_src + pos_src
    copies = np.array([n_rep] * n_lib + [ctrl_rep] * (len(neg_full) + len(pos_full)), dtype=np.int64)

    # ---- fill a fixed-size array
    n_fill = 0
    if cap is not None and fill != "none":
        spare = cap - int(copies.sum())
        pool = np.arange(n_lib) if fill == "replicates" else n_lib + np.arange(len(neg_full))
        if spare > 0 and pool.size == 0:
            raise ValueError("fill='negative' needs negative controls (n_negative > 0 or negative_controls).")
        if spare > 0:
            copies[pool] += spare // pool.size
            extra = rng.permutation(pool)[: spare % pool.size]
            copies[extra] += 1
            n_fill = spare

    # ---- expand to features and order them
    entry = np.repeat(np.arange(len(seqs_all)), copies)
    replicate = np.concatenate([np.arange(1, c + 1) for c in copies]) if len(copies) else np.empty(0, dtype=np.int64)
    n_feat = int(entry.size)
    if layout == "blocked" and n_rep > 1:
        block = (replicate - 1) % n_rep
        order = np.lexsort((rng.random(n_feat), block))
    else:
        order = rng.permutation(n_feat)
    entry, replicate = entry[order], replicate[order]
    rep_width = max(1, len(str(int(copies.max()) if len(copies) else 1)))
    chip = pd.DataFrame(
        {
            "feature": np.arange(1, n_feat + 1),
            "probe_id": [f"{base_ids[e]}r{r:0{rep_width}d}" for e, r in zip(entry, replicate)],
            "base_id": [base_ids[e] for e in entry],
            "seq": [seqs_all[e] for e in entry],
            "role": [roles[e] for e in entry],
            "source": [sources[e] for e in entry],
            "replicate": replicate,
        }
    )

    lib_copies = copies[:n_lib]
    summary: dict[str, object] = {
        **fmt_info,
        "n_features_available": cap,
        "n_features": n_feat,
        "n_unused_features": None if cap is None else int(cap - n_feat),
        "n_library": n_lib,
        "n_replicates": n_rep,
        "library_copies_min": int(lib_copies.min()),
        "library_copies_max": int(lib_copies.max()),
        "n_duplicate_library_sequences": int(n_lib - len(lib_set)),
        "n_negative": len(neg_full),
        "n_positive": len(pos_full),
        "positive_sites": sites,
        "n_positive_with_run": n_pos_with_run,
        "control_replicates": ctrl_rep,
        "n_fill_features": n_fill,
        "fill": fill,
        "layout": layout,
        "seed": int(seed),
        "alphabet": alpha_u,
        "probe_len": probe_len,
        "var_start": vs,
        "var_end": ve,
        "max_probe_id_len": int(chip["probe_id"].str.len().max()) if n_feat else 0,
    }
    return chip, summary


# --------------------------------------------------------------------------- export


def to_vendor_sequence(seq: str, symbol_codes: dict[str, str | Sequence[str]]) -> str:
    """Rewrite a probe with vendor codes.

    ``symbol_codes`` maps a symbol either to one string used wherever it occurs (a plain base such
    as ``"G"``, or a code) or to three codes ``(5' end, internal, 3' end)``; symbols that are not
    listed are written as they are.

    >>> to_vendor_sequence("AMGW", {"M": IDT_MOD_CODES["5mC"], "W": "G"})
    'A/iMe-dC/GG'
    """
    out: list[str] = []
    s = str(seq).strip().upper()
    last = len(s) - 1
    for i, ch in enumerate(s):
        code = symbol_codes.get(ch)
        if code is None:
            out.append(ch)
        elif isinstance(code, str):
            out.append(code)
        else:
            five, internal, three = code
            out.append(five if i == 0 else (three if i == last else internal))
    return "".join(out)


def _resolve_symbol_codes(
    alphabet: str, mod_codes: dict[str, str | Sequence[str]] | None
) -> dict[str, str | tuple[str, str, str]]:
    codes: dict[str, str | tuple[str, str, str]] = dict(_DEFAULT_IDT_SYMBOL_CODES.get(alphabet, {}))
    for sym, code in (mod_codes or {}).items():
        s = str(sym).upper()
        if len(s) != 1 or s not in alphabet:
            raise ValueError(f"mod_codes key {sym!r} is not a symbol of alphabet {alphabet!r}.")
        if isinstance(code, str):
            codes[s] = code
        else:
            triple = tuple(str(c) for c in code)
            if len(triple) != 3:
                raise ValueError(f"mod_codes[{sym!r}] must be one string or three (5' end, internal, 3' end).")
            codes[s] = triple  # type: ignore[assignment]
    missing = [c for c in alphabet if c not in "ACGT" and c not in codes]
    if missing:
        raise ValueError(
            f"No vendor code is known for symbols {missing} of alphabet {alphabet!r}. Pass mod_codes, e.g. "
            "{'H': gkmpbm.IDT_MOD_CODES['5hmC'], 'J': 'G'} (a modified base on the written strand gets the "
            "vendor's codes; a base that only pairs with a modified one gets its plain letter)."
        )
    return codes


def export_order(
    chip: pd.DataFrame | Sequence[str],
    out_path: str | Path,
    *,
    vendor: str = "agilent",
    alphabet: str = DNA4_ALPHABET,
    comp: Sequence[int] | None = None,
    chem_map: str | dict[str, str] | None = None,
    strands: str = "top",
    hairpin_loop: str = "GAAA",
    mod_codes: dict[str, str | Sequence[str]] | None = None,
    project_modified: bool = False,
    dedupe: bool | None = None,
    scale: str | None = None,
    purification: str | None = None,
    max_rows_per_file: int | None = None,
) -> dict[str, object]:
    """Write a feature list (from :func:`assemble_chip`) or a plain probe list as a vendor order file.

    Vendors:

    * ``"agilent"`` — eArray / SureDesign probe upload: tab-delimited ``ProbeID``, ``Sequence``, one
      row per feature. Checked: IDs unique, at most 15 characters, free of quotes, slashes and angle
      brackets; sequences 20–60 nt of ``ACGT``; at most 200,000 rows per file (larger lists are
      split into ``*_part1``, ``*_part2`` ...). In-situ synthesis has no modified bases, so a
      modified alphabet is refused unless ``project_modified=True`` writes the chemical bases (M->C,
      W->G) for a workflow that adds the modification enzymatically.
    * ``"idt"`` — tab-delimited ``Name``, ``Sequence`` (plus ``Scale``, ``Purification`` when
      given) with IDT modification codes, for chemically synthesised oligos. ``M`` becomes
      ``/5Me-dC/``, ``/iMe-dC/`` or ``/3Me-dC/`` by position and ``W`` a plain ``G``; other modified
      alphabets need ``mod_codes``. Each distinct sequence is listed once.
    * ``"pool"`` — ``name,sequence`` CSV of distinct unmodified sequences, the two fields every
      oligo-pool service asks for; copy them into the vendor's current template.
    * ``"generic"`` — CSV with every column of the feature list plus ``order_sequence``.

    ``strands``: ``"top"`` writes the probe as designed; ``"both"`` adds the complementary strand
    as a second oligo (``<id>_b``; ``<id>_t`` is the top) for annealed duplexes; ``"hairpin"`` writes
    one self-complementary oligo ``probe + hairpin_loop + reverse complement``. A modification that
    sits on the complementary strand (``W`` in ``ACMWGT``) is only ordered with ``"both"`` or
    ``"hairpin"``; with ``"top"`` a warning says so.

    Returns a summary dict (``files``, ``n_rows``, ``n_sequences``, ``min_len``, ``max_len`` ...).
    """
    if vendor not in ORDER_VENDORS:
        raise ValueError(f"vendor must be one of {ORDER_VENDORS}, got {vendor!r}.")
    if strands not in _STRANDS:
        raise ValueError(f"strands must be one of {_STRANDS}, got {strands!r}.")
    if max_rows_per_file is not None and int(max_rows_per_file) < 1:
        raise ValueError(f"Expected max_rows_per_file >= 1 or None, got {max_rows_per_file}.")
    if vendor in ("agilent", "pool") and mod_codes:
        raise ValueError(f"vendor={vendor!r} does not accept mod_codes (use vendor='idt' or 'generic').")
    q, alpha_u, comp_t = _resolve_q_alphabet_comp(None, alphabet, comp, 4)

    from_chip = isinstance(chip, pd.DataFrame) and {"probe_id", "seq", "base_id"} <= set(chip.columns)
    if isinstance(chip, pd.DataFrame) and {"probe_id", "seq"} <= set(chip.columns):
        df = chip.copy()
        if "base_id" not in df.columns:
            df["base_id"] = df["probe_id"]
        if df["seq"].isna().any() or (df["seq"].astype(str).str.strip() == "").any():
            raise ValueError("Probe sequences contain missing or empty values.")
        df["seq"] = df["seq"].astype(str).str.strip().str.upper()
    else:
        seqs, ids = _parse_probe_input(chip)
        df = pd.DataFrame({"probe_id": ids, "base_id": ids, "seq": seqs})
    if len(df) == 0:
        raise ValueError("Nothing to export.")
    for s in df["seq"].unique():
        if any(c not in alpha_u for c in s):
            raise ValueError(f"Sequence {s!r} has symbols outside alphabet {alpha_u!r}.")

    modified = set(alpha_u) != set(DNA4_ALPHABET)
    notes: list[str] = []
    n_collapsed = 0
    if vendor in ("agilent", "pool") and modified:
        if not project_modified:
            raise ValueError(
                f"vendor={vendor!r} synthesises unmodified A/C/G/T only, but the probes use alphabet {alpha_u!r}. "
                "Use vendor='idt' for chemically synthesised modified oligos, or project_modified=True to write "
                "the chemical bases for a workflow that adds the modification enzymatically."
            )
        chem = resolve_chem_identity(alpha_u, comp_t, chem_map)
        if chem is None or set(chem.chem_map) - set("ACGT"):
            raise ValueError(f"project_modified needs chem_map giving A/C/G/T for every symbol of {alpha_u!r}.")
        table = str.maketrans(alpha_u, chem.chem_map)
        n_before = df["seq"].nunique()
        df["seq"] = df["seq"].str.translate(table)
        n_collapsed = int(n_before - df["seq"].nunique())
        notes.append(
            "Modified symbols were written as their chemical bases; the modification must be added after "
            f"synthesis. {n_collapsed} distinct probe(s) became identical to another one."
        )
        work_alpha, work_comp = DNA4_ALPHABET, (3, 2, 1, 0)
        modified = False
    else:
        work_alpha, work_comp = alpha_u, comp_t

    if vendor == "agilent" and strands != "top":
        raise ValueError("Agilent arrays are synthesised single-stranded: use strands='top'.")
    loop_u = hairpin_loop.strip().upper()
    if strands == "hairpin":
        if not loop_u:
            raise ValueError("hairpin_loop must be non-empty when strands='hairpin'.")
        if any(c not in work_alpha for c in loop_u):
            raise ValueError(f"hairpin_loop {hairpin_loop!r} has symbols outside alphabet {work_alpha!r}.")

    do_dedupe = (vendor in ("idt", "pool")) if dedupe is None else bool(dedupe)
    symbol_codes = _resolve_symbol_codes(work_alpha, mod_codes) if vendor == "idt" or mod_codes else {}
    warn_codes = symbol_codes or (_DEFAULT_IDT_SYMBOL_CODES.get(work_alpha, {}) if vendor == "generic" else {})
    if modified and strands == "top" and vendor in ("idt", "generic"):
        # a symbol written as a plain base letter carries its modification on the other strand
        partner = sorted(c for c, code in warn_codes.items() if isinstance(code, str) and len(code) == 1)
        if partner and df["seq"].str.contains("|".join(re.escape(c) for c in partner)).any():
            msg = (
                f"Symbols {partner} mark a modification on the complementary strand; with strands='top' it is not "
                "part of the order. Use strands='both' or 'hairpin' to order it."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            notes.append(msg)

    def _rc(s: str) -> str:
        return reverse_complement_qary_str(s, alphabet=work_alpha, comp=work_comp)

    n_unique_raw_top = int(df["seq"].nunique())
    if do_dedupe:
        if strands == "top" and symbol_codes:
            df["_dedupe_key"] = [to_vendor_sequence(s, symbol_codes) for s in df["seq"]]
        else:
            df["_dedupe_key"] = df["seq"]
        df = df.drop_duplicates("_dedupe_key", keep="first").drop(columns=["_dedupe_key"])
        if from_chip:  # a chip is shuffled; list each sequence once in the order of the design
            df = df.sort_values("base_id", kind="stable")
        df = df.reset_index(drop=True)
        df["order_name"] = df["base_id"]
    else:
        df["order_name"] = df["probe_id"]

    names: list[str] = []
    raw: list[str] = []
    if strands == "top":
        names, raw = df["order_name"].tolist(), df["seq"].tolist()
    elif strands == "both":
        for name, s in zip(df["order_name"], df["seq"]):
            names += [f"{name}_t", f"{name}_b"]
            raw += [s, _rc(s)]
    else:
        names = df["order_name"].tolist()
        raw = [f"{s}{loop_u}{_rc(s)}" for s in df["seq"]]
    order_seqs = [to_vendor_sequence(s, symbol_codes) for s in raw] if symbol_codes else list(raw)
    lengths = np.array([len(s) for s in raw], dtype=np.int64)
    n_collapsed_top = int(n_unique_raw_top - len(set(order_seqs))) if (strands == "top" and symbol_codes) else 0
    if n_collapsed_top > 0:
        notes.append(
            f"{n_collapsed_top} distinct probe(s) collapsed onto an identical vendor oligo sequence under strands='top'."
        )

    if len(set(names)) != len(names):
        raise ValueError("Order names are not unique; pass dedupe=False or give the probes distinct IDs.")

    out_path = Path(out_path)
    if vendor == "agilent":
        bad_len = int(((lengths < _AGILENT_MIN_LEN) | (lengths > _AGILENT_MAX_LEN)).sum())
        if bad_len:
            raise ValueError(
                f"{bad_len} probe(s) are outside Agilent's {_AGILENT_MIN_LEN}-{_AGILENT_MAX_LEN} nt range "
                f"(lengths here: {int(lengths.min())}-{int(lengths.max())})."
            )
        long_ids = [n for n in names if len(n) > _AGILENT_MAX_ID_LEN]
        if long_ids:
            raise ValueError(
                f"{len(long_ids)} ProbeID(s) exceed Agilent's {_AGILENT_MAX_ID_LEN} characters (e.g. {long_ids[0]!r}); "
                "use a shorter id_prefix in assemble_chip."
            )
        bad_ids = [n for n in names if not n or (set(n) & _AGILENT_BAD_ID_CHARS)]
        if bad_ids:
            raise ValueError(f"ProbeID {bad_ids[0]!r} is blank or holds a quote, slash, angle bracket or space.")
        table = pd.DataFrame({"ProbeID": names, "Sequence": order_seqs})
        sep = "\t"
        max_rows = _AGILENT_MAX_ROWS if max_rows_per_file is None else int(max_rows_per_file)
    elif vendor == "idt":
        table = pd.DataFrame({"Name": names, "Sequence": order_seqs})
        if scale is not None:
            table["Scale"] = scale
        if purification is not None:
            table["Purification"] = purification
        sep = "\t"
        max_rows = max_rows_per_file
    elif vendor == "pool":
        table = pd.DataFrame({"name": names, "sequence": order_seqs})
        sep = ","
        max_rows = max_rows_per_file
    else:
        if strands == "top":
            table = df.drop(columns=["order_name"]).copy()
            table["order_sequence"] = order_seqs
        else:
            table = pd.DataFrame({"name": names, "order_sequence": order_seqs})
        sep = ","
        max_rows = max_rows_per_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    n_rows = len(table)
    if max_rows is not None and n_rows > int(max_rows):
        n_parts = int(math.ceil(n_rows / int(max_rows)))
        for i in range(n_parts):
            part = out_path.with_name(f"{out_path.stem}_part{i + 1}{out_path.suffix}")
            table.iloc[i * int(max_rows) : (i + 1) * int(max_rows)].to_csv(
                part, sep=sep, index=False, quoting=csv.QUOTE_MINIMAL
            )
            files.append(str(part))
    else:
        table.to_csv(out_path, sep=sep, index=False, quoting=csv.QUOTE_MINIMAL)
        files.append(str(out_path))

    summary: dict[str, object] = {
        "vendor": vendor,
        "files": files,
        "n_rows": int(n_rows),
        "n_sequences": int(len(set(order_seqs))),
        "strands": strands,
        "deduplicated": bool(do_dedupe),
        "min_len": int(lengths.min()),
        "max_len": int(lengths.max()),
        "alphabet": alpha_u,
    }
    if symbol_codes:
        mod_syms = {
            k for k, code in symbol_codes.items() if not (isinstance(code, str) and len(code) == 1 and code in "ACGT")
        }
        counts = [sum(ch in mod_syms for ch in s) for s in raw]
        summary["n_modified_bases"] = int(sum(counts))
        summary["max_modified_per_oligo"] = int(max(counts, default=0))
    if strands == "top" and symbol_codes and n_collapsed_top > 0:
        summary["n_collapsed_by_top_strand"] = n_collapsed_top
    if project_modified and set(alpha_u) != set(DNA4_ALPHABET):
        summary["n_collapsed_by_projection"] = n_collapsed
        summary["order_alphabet"] = DNA4_ALPHABET
    if notes:
        summary["notes"] = notes
    return summary

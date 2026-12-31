"""Reading a fitted model: in-silico mutagenesis, modification scans and energy matrices.

* :func:`ism` — every single-symbol substitution of a probe or a motif, as a ``length x q`` table of
  changes relative to the sequence given.
* :func:`modification_scan` — every modification state of every CpG (or other context) in a
  sequence over a modified alphabet, e.g. ``CG -> MG / CW / MW`` (top-strand, bottom-strand and
  full methylation).
* :func:`energy_matrix` — the single-substitution energies around a model's best site: a
  position-specific energy matrix distilled from the l-mer table, the input of an energy logo.

Two quantities can be reported (``output``):

* ``"ddg"`` — binding free-energy change in units of kT, positive = weaker binding. The effective
  affinity of a sequence is the sum of the Boltzmann weights of its sites,
  ``K(s) = sum_t exp(v[s_t])``, and ``ddG = -(log K(mutant) - log K(reference))``. This is what the
  occupancy model's table ``v`` and the energetic PWM mean physically; it does not depend on
  protein concentration, saturation or position on the probe. For a sequence shorter than the
  model's ``l`` the Boltzmann weight is averaged over all flanking contexts, exactly.
* ``"pred"`` — change of the predicted signal, in the units the model was fitted in.

``"auto"`` is ``"ddg"`` for :class:`~gkmpbm.OccupancyGkmModel` and
:class:`~gkmpbm.BiophysicalPwmBaseline` and ``"pred"`` for the linear models, whose table is a
signal contribution, not an energy.
"""

from __future__ import annotations

import inspect
import itertools
import math

import numpy as np
import pandas as pd
import torch

from .lmer_table import PrimalGkmModel, _pack_lmers_for_sequences
from .pbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    QaryPrimalGkmModel,
    encode_qary_seqs,
    extract_qary_lmers,
    resolve_chem_identity,
)
from .projection import motif_codes, short_motif_marginals

__all__ = ["INTERPRET_OUTPUTS", "energy_matrix", "ism", "modification_scan"]

INTERPRET_OUTPUTS = ("auto", "ddg", "pred")
_UNITS = {"ddg": "kT", "pred": "fitted response units"}


# --------------------------------------------------------------------------- model adapters


def _model_info(model: object) -> dict[str, object]:
    if isinstance(model, OccupancyGkmModel):
        kind, l_site = "occupancy", int(model.l)
        fitted = model.v is not None
    elif isinstance(model, BiophysicalPwmBaseline):
        kind, l_site = "pwm", int(model.motif_len)
        fitted = model.pwm is not None and model.mu_fwd is not None and model.mu_rev is not None
    elif isinstance(model, QaryPrimalGkmModel):
        kind, l_site = "linear", int(model.l)
        fitted = model.v is not None
    elif isinstance(model, PrimalGkmModel):
        kind, l_site = "linear", int(model.l)
        fitted = model.v is not None
    else:
        raise TypeError(f"Unsupported model type {type(model).__name__}.")
    if not fitted:
        raise RuntimeError("Model has not been fitted yet.")
    if isinstance(model, PrimalGkmModel):
        alphabet, comp = DNA4_ALPHABET, DNA4_COMP
    else:
        alphabet, comp = str(model.alphabet), tuple(int(c) for c in model.comp)  # type: ignore[attr-defined]
    return {"kind": kind, "l": l_site, "alphabet": alphabet, "comp": comp, "q": len(alphabet)}


def _resolve_output(output: str, kind: str) -> str:
    if output not in INTERPRET_OUTPUTS:
        raise ValueError(f"output must be one of {INTERPRET_OUTPUTS}, got {output!r}.")
    if output == "auto":
        return "pred" if kind == "linear" else "ddg"
    if output == "ddg" and kind == "linear":
        raise ValueError(
            "output='ddg' needs an energy model (OccupancyGkmModel or BiophysicalPwmBaseline); the table of a "
            "linear model is a signal contribution. Use output='pred'."
        )
    return output


def _agct_table(model: object) -> bool:
    """True when the model's table is indexed in the internal 2-bit AGCT order."""
    return isinstance(model, PrimalGkmModel) or bool(getattr(model, "use_fast_dna4", False))


@torch.no_grad()
def _window_scores(model: object, digits: np.ndarray) -> torch.Tensor:
    """(N, W) float64 log-affinity of every site of every sequence (both strands for the PWM)."""
    if isinstance(model, OccupancyGkmModel):
        return model.v[model._pack_lmers(digits).long()].double()  # type: ignore[index]
    if isinstance(model, QaryPrimalGkmModel):
        lm = extract_qary_lmers(digits, q=model.q, l=model.l, alphabet=model.alphabet, device=model.device)
        return model.v[lm.long()].double()  # type: ignore[index]
    if isinstance(model, PrimalGkmModel):
        lm = _pack_lmers_for_sequences(model._to_agct_tensor(digits), model.l)
        return model.v[lm.long()].double()  # type: ignore[index]
    assert isinstance(model, BiophysicalPwmBaseline) and model.pwm is not None
    assert model.mu_fwd is not None and model.mu_rev is not None
    d = torch.as_tensor(digits, device=model.device).long()
    m = model.motif_len
    idx = d.unfold(1, m, 1)  # (N, W, m)
    pos = torch.arange(m, device=model.device)
    pwm = model.pwm.double()
    w_rev = pwm.flip(0)[:, model.comp_t]
    mf_m = float(model.mu_fwd.double().mean().item())
    mr_m = float(model.mu_rev.double().mean().item())
    m_avg = 0.5 * (mf_m + mr_m)
    return torch.cat(
        [pwm[pos, idx].sum(-1) + (mf_m - m_avg), w_rev[pos, idx].sum(-1) + (mr_m - m_avg)], dim=1
    )


@torch.no_grad()
def _sequence_values(
    model: object, info: dict[str, object], digits: np.ndarray, output: str, use_pos_weights: bool
) -> np.ndarray:
    """One value per row of ``digits``: ``-log K`` for ``output='ddg'``, the prediction for ``'pred'``."""
    q, l_site, alphabet = int(info["q"]), int(info["l"]), str(info["alphabet"])  # type: ignore[call-overload]
    n, seq_len = digits.shape
    if seq_len >= l_site:
        if output == "ddg":
            chunk = 32768
            out = np.empty(n, dtype=np.float64)
            for i0 in range(0, n, chunk):
                i1 = min(n, i0 + chunk)
                out[i0:i1] = (-torch.logsumexp(_window_scores(model, digits[i0:i1]), dim=1)).cpu().numpy()
            return out
        kw = {}
        if "use_pos_weights" in inspect.signature(model.predict).parameters:  # type: ignore[attr-defined]
            kw["use_pos_weights"] = bool(use_pos_weights)
        return model.predict(digits, **kw).detach().cpu().numpy().astype(np.float64)  # type: ignore[attr-defined]

    # shorter than a site: average over every flanking context, exactly in log-space
    if output == "pred":
        lut = np.frombuffer(alphabet.encode("ascii"), dtype=np.uint8)
        strs = [row.tobytes().decode("ascii") for row in lut[digits]]
        return np.asarray(model.score_short_motifs(strs), dtype=np.float64)  # type: ignore[attr-defined]
    if info["kind"] == "pwm":
        assert isinstance(model, BiophysicalPwmBaseline) and model.pwm is not None
        assert model.mu_fwd is not None and model.mu_rev is not None
        pwm_f = model.pwm.double()
        pwm_r = pwm_f.flip(0)[:, model.comp_t]
        mf_m = float(model.mu_fwd.double().mean().item())
        mr_m = float(model.mu_rev.double().mean().item())
        m_avg = 0.5 * (mf_m + mr_m)
        d_t = torch.as_tensor(digits, device=pwm_f.device).long()
        pos_m = torch.arange(seq_len, device=pwm_f.device)
        log_q = math.log(float(q))
        terms = []
        for off in range(l_site - seq_len + 1):
            uncov = [p for p in range(l_site) if not (off <= p < off + seq_len)]
            for pwm_s, mu_off in ((pwm_f, mf_m - m_avg), (pwm_r, mr_m - m_avg)):
                fl_log = sum(float(torch.logsumexp(pwm_s[p], dim=0).item()) - log_q for p in uncov)
                core = pwm_s[off + pos_m, d_t].sum(dim=1)
                terms.append(core + (fl_log + mu_off))
        return (-torch.logsumexp(torch.stack(terms, dim=1), dim=1)).cpu().numpy()

    v = model.v.detach().double()  # type: ignore[attr-defined]
    v_cube = v.reshape((q,) * l_site)
    n_flank = l_site - seq_len
    flank_log_denom = float(n_flank) * math.log(float(q))
    d = torch.as_tensor(digits, device=v.device).long()
    if _agct_table(model):
        d = torch.where((d == 1) | (d == 2), 3 - d, d)  # public ACGT digits -> table's AGCT digits
    codes = motif_codes(d, q)
    terms = []
    for off in range(n_flank + 1):
        axes = tuple(p for p in range(l_site) if not (off <= p < off + seq_len))
        log_m = (torch.logsumexp(v_cube, dim=axes) - flank_log_denom).reshape(-1) if axes else v_cube.reshape(-1)
        terms.append(log_m[codes])
    return (-torch.logsumexp(torch.stack(terms, dim=1), dim=1)).cpu().numpy()


def _encode_one(seq: str, alphabet: str) -> tuple[str, np.ndarray]:
    if not isinstance(seq, str):
        raise ValueError("Expected a non-empty sequence string.")
    s = seq.strip().upper()
    if len(s) == 0:
        raise ValueError("Expected a non-empty sequence string.")
    return s, encode_qary_seqs([s], alphabet=alphabet)[0]


# --------------------------------------------------------------------------- public functions


def ism(
    model: object,
    seq: str,
    *,
    output: str = "auto",
    use_pos_weights: bool = True,
) -> pd.DataFrame:
    """In-silico saturation mutagenesis: the effect of every single-symbol substitution of ``seq``.

    Args:
        model: A fitted :class:`~gkmpbm.OccupancyGkmModel`, :class:`~gkmpbm.QaryPrimalGkmModel`,
            :class:`~gkmpbm.PrimalGkmModel` or :class:`~gkmpbm.BiophysicalPwmBaseline`.
        seq: A probe, a genomic sequence or a short motif over the model's alphabet (any length).
        output: ``"ddg"`` (free-energy change in kT, positive = weaker binding), ``"pred"``
            (change of the predicted signal) or ``"auto"``; see the module docstring.
        use_pos_weights: For ``output="pred"``: apply the model's positional profile (default).

    Returns:
        A table with one row per position: ``pos`` (0-based), ``ref`` (the symbol in ``seq``) and
        one column per alphabet symbol holding the change caused by putting that symbol there (0 in
        the reference column). ``df.attrs`` holds ``output``, ``units``, ``seq`` and ``ref_value``.
        On a modified alphabet the columns include the modified symbols, so the table also answers
        what methylating any single position does.
    """
    info = _model_info(model)
    out_kind = _resolve_output(output, str(info["kind"]))
    alphabet, q = str(info["alphabet"]), int(info["q"])  # type: ignore[call-overload]
    s, digits = _encode_one(seq, alphabet)
    seq_len = digits.shape[0]
    mut = np.repeat(digits[None, :], seq_len * q, axis=0)
    mut[np.arange(seq_len * q), np.repeat(np.arange(seq_len), q)] = np.tile(np.arange(q, dtype=np.uint8), seq_len)
    vals = _sequence_values(model, info, np.concatenate([digits[None, :], mut]), out_kind, use_pos_weights)
    delta = (vals[1:] - vals[0]).reshape(seq_len, q)
    delta[np.arange(seq_len), digits] = 0.0
    df = pd.DataFrame(delta, columns=list(alphabet))
    df.insert(0, "pos", np.arange(seq_len))
    df.insert(1, "ref", list(s))
    df.attrs.update(
        {"output": out_kind, "units": _UNITS[out_kind], "seq": s, "ref_value": float(vals[0]), "alphabet": alphabet}
    )
    return df


def modification_scan(
    model: object,
    seq: str,
    *,
    context: str = "CG",
    output: str = "auto",
    chem_map: str | dict[str, str] | None = None,
    use_pos_weights: bool = True,
) -> pd.DataFrame:
    """Effect of every modification state at every ``context`` site of ``seq``.

    For a model on a modified alphabet. With the default ``context="CG"`` on ``ACMWGT`` each CpG
    is tried in its four states: ``CG`` (unmodified), ``MG`` (5mC on the strand as written),
    ``CW`` (5mC on the opposite strand) and ``MW`` (both), with the rest of ``seq`` left as given.
    ``context`` is written in chemical bases; any length works (``"C"`` scans every cytosine).

    Returns one row per site plus a last row ``site == "all"`` in which every site is switched
    together: ``site``, ``pos`` (0-based, ``-1`` for the joint row), ``current`` (the state in
    ``seq``) and one column per state holding the change relative to the unmodified state.
    ``df.attrs["states"]`` lists the state columns; ``output`` / ``units`` are as in :func:`ism`.
    """
    info = _model_info(model)
    out_kind = _resolve_output(output, str(info["kind"]))
    alphabet, comp = str(info["alphabet"]), info["comp"]
    chem = resolve_chem_identity(alphabet, comp, chem_map)  # type: ignore[arg-type]
    if chem is None:
        raise ValueError(f"The chemical bases of alphabet {alphabet!r} are unknown: pass chem_map=...")
    ctx = context.strip().upper()
    if len(ctx) == 0 or any(c not in chem.symbols for c in ctx):
        raise ValueError(f"context must be written in the chemical bases {chem.symbols!r}, got {context!r}.")
    classes = chem.classes()
    options: list[list[int]] = []
    for c in ctx:
        members = classes[chem.symbols.index(c)]
        plain = [m for m in members if alphabet[m] == c]
        options.append(plain + [m for m in members if m not in plain])
    if all(len(o) == 1 for o in options):
        raise ValueError(
            f"Alphabet {alphabet!r} has no modified form of {ctx!r}; a modification scan needs a model fitted on a "
            "modified-base alphabet such as 'ACMWGT'."
        )

    def _n_mod(state: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        where = tuple(j for j, (sym, opt) in enumerate(zip(state, options)) if sym != opt[0])
        return len(where), where

    states = sorted(itertools.product(*options), key=_n_mod)  # unmodified first, then by strand
    names = ["".join(alphabet[i] for i in st) for st in states]

    s, digits = _encode_one(seq, alphabet)
    chem_digits = chem.lut[digits]
    ctx_digits = np.array([chem.symbols.index(c) for c in ctx], dtype=np.int64)
    n_ctx = len(ctx)
    sites = [i for i in range(len(s) - n_ctx + 1) if np.array_equal(chem_digits[i : i + n_ctx], ctx_digits)]
    if not sites:
        raise ValueError(f"No {ctx!r} site in the sequence.")

    overlapping = any(b < a + n_ctx for a, b in zip(sites, sites[1:]))
    rows = np.repeat(digits[None, :], (len(sites) + 1) * len(states), axis=0)
    for si, pos in enumerate(sites):
        for ki, st in enumerate(states):
            rows[si * len(states) + ki, pos : pos + n_ctx] = st
    consistent_joint = np.ones(len(states), dtype=bool)
    for ki, st in enumerate(states):  # the joint row: every site in the same state (NaN where sites conflict)
        written: dict[int, int] = {}
        ok_state = True
        for pos in sites:
            for off, sym_id in enumerate(st):
                idx_p = pos + off
                prev = written.get(idx_p)
                if prev is not None and prev != sym_id:
                    ok_state = False
                    break
                written[idx_p] = sym_id
            if not ok_state:
                break
        consistent_joint[ki] = ok_state
        if ok_state:
            for pos in sites:
                rows[len(sites) * len(states) + ki, pos : pos + n_ctx] = st
    vals = _sequence_values(model, info, rows, out_kind, use_pos_weights).reshape(len(sites) + 1, len(states))
    delta = vals - vals[:, :1]
    if overlapping:
        for ki, ok_state in enumerate(consistent_joint):
            if not ok_state:
                delta[len(sites), ki] = np.nan
    df = pd.DataFrame(delta, columns=names)
    df.insert(0, "site", [str(p) for p in sites] + ["all"])
    df.insert(1, "pos", sites + [-1])
    df.insert(2, "current", [s[p : p + n_ctx] for p in sites] + [""])
    df.attrs.update(
        {
            "output": out_kind,
            "units": _UNITS[out_kind],
            "seq": s,
            "context": ctx,
            "states": names,
            "alphabet": alphabet,
            "overlapping_sites": overlapping,
        }
    )
    return df


def _default_site(model: object, info: dict[str, object]) -> str:
    if isinstance(model, BiophysicalPwmBaseline):
        assert model.pwm is not None
        best = model.pwm.argmax(dim=1).cpu().numpy()
        return "".join(str(info["alphabet"])[int(i)] for i in best)
    top = model.top_lmers(1)  # type: ignore[attr-defined]
    if len(top) == 0:
        raise RuntimeError("The model has no l-mer to centre the energy matrix on.")
    return str(top["lmer"].iloc[0]).upper()


def energy_matrix(
    model: object,
    site: str | None = None,
    *,
    output: str = "auto",
    single_strand: bool = False,
) -> pd.DataFrame:
    """Single-substitution energies around a binding site: a position-specific energy matrix.

    ``site`` defaults to the model's highest-scoring l-mer (the consensus of the PWM baseline). The
    result is :func:`ism` of that site scored on its own (or directly ``-(pwm - pwm_ref)`` when
    ``single_strand=True`` on a :class:`~gkmpbm.BiophysicalPwmBaseline`).
    """
    info = _model_info(model)
    ref = _default_site(model, info) if site is None else site
    if single_strand and isinstance(model, BiophysicalPwmBaseline):
        out_kind = _resolve_output(output, "pwm")
        if out_kind != "ddg":
            raise ValueError("single_strand=True is supported with output='ddg' on BiophysicalPwmBaseline.")
        alphabet = str(info["alphabet"])
        s, digits = _encode_one(ref, alphabet)
        assert model.pwm is not None
        if len(s) != model.motif_len:
            raise ValueError(f"single_strand energy_matrix needs site length == motif_len ({model.motif_len}), got {len(s)}.")
        pwm = model.pwm.detach().cpu().numpy().astype(np.float64)
        ref_vals = pwm[np.arange(model.motif_len), digits]
        delta = -(pwm - ref_vals[:, None])
        delta[np.arange(model.motif_len), digits] = 0.0
        df = pd.DataFrame(delta, columns=list(alphabet))
        df.insert(0, "pos", np.arange(model.motif_len))
        df.insert(1, "ref", list(s))
        df.attrs.update(
            {
                "output": "ddg",
                "units": _UNITS["ddg"],
                "seq": s,
                "site": s,
                "ref_value": float(-ref_vals.sum()),
                "alphabet": alphabet,
                "single_strand": True,
            }
        )
        return df
    df = ism(model, ref, output=output, use_pos_weights=False)
    df.attrs["site"] = df.attrs["seq"]
    return df


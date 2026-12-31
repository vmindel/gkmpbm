"""Array design: exact DP and sampler against brute force, hazards across flank junctions, the
symbol-level versus chemical-level hazard rules, and the designers' post-conditions."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from gkmpbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    BackgroundMarkovModel,
    audit_pbm_probes,
    build_forbidden_lmer_bitset,
    build_qary_forbidden_mask,
    calibrate_qary_boltzmann_tilt,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    encode_qary_seqs,
    flat_debruijn_boltzmann_sample,
    qary_debruijn_boltzmann_sample,
)
from gkmpbm.cli import main as cli_main
from gkmpbm.design import calibrate_boltzmann_tilt, flat_debruijn_moments
from gkmpbm.encoding import decode_seq, encode_seq
from gkmpbm.pbm import (
    ChemIdentity,
    _permute_acgt_table_to_agct,
    qary_debruijn_moments,
    resolve_chem_identity,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _max_run(s: str) -> int:
    return max(len(list(g)) for _, g in itertools.groupby(s))


def _chem(s: str) -> str:
    return s.translate(str.maketrans("MW", "CG"))


# Small exhaustive setting shared by the two DP tests: l = 3, variable region of 6, fixed flanks.
_L, _VAR = 3, 6
_LEFT, _RIGHT = "CA", "GT"
_PATTERNS = ("AAA", "CCC", "GGG", "TTT", "ACG", "CGT")  # runs > 2, plus ACG and its reverse complement


def _allowed(var: str, junction_aware: bool) -> bool:
    full = f"{_LEFT}{var}{_RIGHT}" if junction_aware else var
    return not any(p in full for p in _PATTERNS)


def _all_var() -> list[str]:
    return ["".join(t) for t in itertools.product("ACGT", repeat=_VAR)]


def test_base_q_dp_and_sampler_match_brute_force_including_flank_junctions():
    rng = np.random.default_rng(0)
    q, beta = 4, 0.7
    v = rng.normal(size=q**_L)  # indexed by ACGT base-4 l-mer codes
    forb_l, forb_i, forb_t = build_qary_forbidden_mask(
        q=q, l=_L, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, max_homopolymer=2, patterns=["ACG"],
        include_rc=True, left_flank=_LEFT, right_flank=_RIGHT,
    )
    seqs = _all_var()
    ok = np.array([_allowed(s, True) for s in seqs])
    ok_inner = np.array([_allowed(s, False) for s in seqs])
    assert ok.sum() < ok_inner.sum()  # the flanks really do create extra hazards in this setting

    digits = encode_qary_seqs(seqs, alphabet=DNA4_ALPHABET).astype(np.int64)
    codes = np.zeros((len(seqs), _VAR - _L + 1), dtype=np.int64)
    for p in range(_L):
        codes = codes * q + digits[:, p : p + _VAR - _L + 1]
    score = v[codes].sum(axis=1)

    # Base measure of the DP: uniform over the allowed first (l-1)-mers, then 1/q per step
    n_ok_init = int((~forb_i).sum())
    log_base = -math.log(n_ok_init) - (_VAR - (_L - 1)) * math.log(q)
    weights = np.where(ok, np.exp(beta * score + log_base), 0.0)
    mm = qary_debruijn_moments(
        v, _VAR, q, _L, forb_lmer=forb_l, forb_init=forb_i, forb_term=forb_t, beta=beta, device="cpu"
    )
    assert float(mm["log_z"]) == pytest.approx(math.log(weights.sum()), abs=1e-10)
    assert float(mm["mean_score"]) == pytest.approx(float((weights * score).sum() / weights.sum()), abs=1e-10)

    drawn, _ = qary_debruijn_boltzmann_sample(
        v, _VAR, 20_000, q=q, l=_L, alphabet=DNA4_ALPHABET, beta=beta,
        forb_lmer=forb_l, forb_init=forb_i, forb_term=forb_t, seed=1, device="cpu",
    )
    assert all(_allowed(s, True) for s in drawn)
    index = {s: i for i, s in enumerate(seqs)}
    counts = np.bincount([index[s] for s in drawn], minlength=len(seqs))
    prob = weights / weights.sum()
    assert counts[~ok].sum() == 0
    # Every allowed sequence is reachable, and the empirical law tracks the exact one
    expected = prob * len(drawn)
    big = expected > 5
    chi2 = float((((counts - expected) ** 2) / np.maximum(expected, 1e-12))[big].sum())
    dof = int(big.sum()) - 1
    assert chi2 < dof + 6 * math.sqrt(2 * dof)


def test_dna_dp_and_sampler_match_brute_force_including_flank_junctions():
    rng = np.random.default_rng(1)
    beta = 0.6
    v = rng.normal(size=4**_L)  # indexed by the internal 2-bit AGCT l-mer codes
    bitset = build_forbidden_lmer_bitset(patterns=["ACG"], max_homopolymer=2, l=_L, include_rc=True, device="cpu")
    _, forb_i, forb_t = build_qary_forbidden_mask(
        q=4, l=_L, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, max_homopolymer=2, patterns=["ACG"],
        include_rc=True, left_flank=_LEFT, right_flank=_RIGHT,
    )
    init_t = _permute_acgt_table_to_agct(torch.as_tensor(forb_i), _L - 1)
    term_t = _permute_acgt_table_to_agct(torch.as_tensor(forb_t), _L - 1)

    seqs = _all_var()
    digits = np.stack([encode_seq(s) for s in seqs]).astype(np.int64)
    codes = np.zeros((len(seqs), _VAR - _L + 1), dtype=np.int64)
    for p in range(_L):
        codes = codes * 4 + digits[:, p : p + _VAR - _L + 1]
    score = v[codes].sum(axis=1)
    log_base = -_VAR * math.log(4.0)

    for junction_aware in (False, True):
        ok = np.array([_allowed(s, junction_aware) for s in seqs])
        weights = np.where(ok, np.exp(beta * score + log_base), 0.0)
        kw = dict(forbidden_init_states=init_t, forbidden_term_states=term_t) if junction_aware else {}
        mom = flat_debruijn_moments(v, _VAR, beta=beta, forbidden_bitset=bitset, device="cpu", **kw)
        assert mom["log_z"] == pytest.approx(math.log(weights.sum()), abs=1e-10)
        assert mom["mean_score"] == pytest.approx(float((weights * score).sum() / weights.sum()), abs=1e-9)

        drawn_t, _ = flat_debruijn_boltzmann_sample(
            v, _VAR, 20_000, beta=beta, forbidden_bitset=bitset, seed=2, device="cpu", **kw
        )
        drawn = [decode_seq(drawn_t[i]) for i in range(drawn_t.shape[0])]
        assert all(_allowed(s, junction_aware) for s in drawn)
        mean_drawn = float(np.mean([score[seqs.index(s)] for s in drawn[:4000]]))
        exact_mean = float((weights * score).sum() / weights.sum())
        sd = math.sqrt(float((weights * (score - exact_mean) ** 2).sum() / weights.sum()))
        assert abs(mean_drawn - exact_mean) < 6 * sd / math.sqrt(4000)


def test_focused_dna_design_excludes_hazards_across_flank_junctions():
    dev = _device()
    rng = np.random.default_rng(2)
    v = rng.normal(size=4**6).astype(np.float32)
    probes, cal = design_focused_pbm_probes(
        v, n_probes=3000, var_len=20, target_excess_kl_nats=0.0, target_gc=None, max_homopolymer=3,
        forbidden_patterns=["AAGTC"], clamp_5p="CGC", primer_3p="GTCTTGA", sharpen_sigma_mult=0.0,
        seed=1, device=dev,
    )
    assert len(probes) == 3000 and all(p.startswith("CGC") and p.endswith("GTCTTGA") for p in probes)
    # Without junction handling roughly 6% of probes end in AA and complete AAGTC with the primer
    assert not any("AAGTC" in p or "GACTT" in p for p in probes)
    assert max(_max_run(p) for p in probes) <= 3
    assert cal["full_probe_run_violation_rate"] == 0.0
    assert cal["reached_target"] is True and cal["hazard_identity"] == "symbol"

    # No flanks: the junction handling is inert and sequences stay inside the plain rules
    bare, _ = design_focused_pbm_probes(
        v, n_probes=500, var_len=20, target_excess_kl_nats=0.0, target_gc=None, max_homopolymer=3,
        sharpen_sigma_mult=0.0, seed=1, device=dev,
    )
    assert max(_max_run(p) for p in bare) <= 3


def test_raw_table_with_explicit_acgt_alphabet_is_read_in_acgt_order():
    dev = _device()
    l = 5
    v_acgt = np.zeros(4**l, dtype=np.float32)
    for site in ("CCGTA", "TACGG"):  # the site and its reverse complement
        code = 0
        for ch in site:
            code = code * 4 + "ACGT".index(ch)
        v_acgt[code] = 6.0
    kw = dict(n_probes=400, var_len=20, target_excess_kl_nats=4.0, target_gc=None, max_homopolymer=4,
              sharpen_sigma_mult=0.0, seed=3, device=dev)
    probes, _ = design_focused_pbm_probes(v_acgt, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, **kw)
    hits = sum(("CCGTA" in p or "TACGG" in p) for p in probes)
    swapped = sum(("GGCTA" in p or "TAGCC" in p) for p in probes)  # what a C<->G misreading would enrich
    assert hits > 200 and swapped < 60

    # Same table handed over already in the internal order, without an alphabet: identical probes
    v_agct = _permute_acgt_table_to_agct(torch.as_tensor(v_acgt), l)
    probes_internal, _ = design_focused_pbm_probes(v_agct, **kw)
    assert probes_internal == probes


def test_unreachable_information_budget_warns_on_both_paths():
    dev = _device()
    rng = np.random.default_rng(4)
    v4 = rng.normal(size=4**5).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="not reachable"):
        _, cal4 = design_focused_pbm_probes(
            v4, n_probes=50, var_len=16, target_excess_kl_nats=1e4, target_gc=None, sharpen_sigma_mult=0.0, device=dev
        )
    assert cal4["reached_target"] is False and cal4["excess_kl_nats"] < 16 * math.log(4.0) + 1e-6

    v6 = rng.normal(size=6**4).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="not reachable"):
        _, cal6 = design_focused_pbm_probes(
            v6, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, n_probes=50, var_len=14,
            target_excess_kl_nats=1e4, max_homopolymer=3, sharpen_sigma_mult=0.0, device=dev,
        )
    assert cal6["reached_target"] is False

    # Reachable targets say so, on the calibration functions themselves as well
    assert calibrate_qary_boltzmann_tilt(v6, 14, q=6, l=4, target_excess_kl_nats=2.0, device="cpu")["reached_target"] is True
    cal_dna = calibrate_boltzmann_tilt(torch.as_tensor(v4), 16, target_excess_kl_nats=2.0, device="cpu")
    assert cal_dna["reached_target"] is True and cal_dna["excess_kl_nats"] == pytest.approx(2.0, abs=0.05)


def test_gc_target_on_other_alphabets_and_markov_background_refusal():
    rng = np.random.default_rng(5)
    v6 = rng.normal(size=6**4).astype(np.float32)
    kw = dict(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, n_probes=20, var_len=12, target_excess_kl_nats=0.0,
              max_homopolymer=3, sharpen_sigma_mult=0.0, device="cpu")
    # since 0.3.0 a number targets the chemical G+C content (C, M, W, G) on a modified-base alphabet
    probes, cal = design_focused_pbm_probes(v6, target_gc=0.5, **kw)
    assert len(probes) == 20 and cal["expected_gc"] == pytest.approx(0.5, abs=2e-3)
    with pytest.raises(ValueError, match="chem_map"):  # an alphabet with unknown chemistry still cannot be GC-targeted
        design_focused_pbm_probes(
            rng.normal(size=6**4).astype(np.float32), target_gc=0.5, **{**kw, "alphabet": "ACGTYZ", "comp": (3, 2, 1, 0, 5, 4)}
        )
    p0 = BackgroundMarkovModel(
        l=4,
        log_p0_init=torch.zeros(4**3, dtype=torch.float64),
        log_p0_trans=torch.zeros((4**3, 4), dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="p0"):
        design_focused_pbm_probes(v6, p0=p0, **kw)
    with pytest.raises(ValueError):
        design_focused_pbm_probes(v6, target_gc="half", **kw)
    # The default ("auto") and an explicit None both mean "no GC target" here
    assert len(design_focused_pbm_probes(v6, **kw)[0]) == 20
    assert len(design_focused_pbm_probes(v6, target_gc=None, **kw)[0]) == 20


# --------------------------------------------------------------------------- chemical identity


def test_chemical_identity_mapping_and_validation():
    chem = resolve_chem_identity(MOD_5MC_ALPHABET, MOD_5MC_COMP)
    assert chem is not None and chem.chem_map == "ACCGGT" and chem.symbols == "ACGT"
    assert chem.lut.tolist() == [0, 1, 1, 2, 2, 3] and chem.comp == (3, 2, 1, 0)
    assert chem.classes() == [[0], [1, 2], [3, 4], [5]] and not chem.is_identity
    assert resolve_chem_identity(DNA4_ALPHABET, DNA4_COMP).is_identity

    # 6mA written as Y (an adenine) opposite Z (a thymine)
    six_ma = ChemIdentity("ACGTYZ", (3, 2, 1, 0, 5, 4), {"A": "A", "C": "C", "G": "G", "T": "T", "Y": "A", "Z": "T"})
    assert six_ma.chem_map == "ACGTAT" and six_ma.comp == (3, 2, 1, 0)
    assert resolve_chem_identity("ACGTYZ", (3, 2, 1, 0, 5, 4)) is None  # unknown alphabet, no map given

    with pytest.raises(ValueError):
        ChemIdentity(MOD_5MC_ALPHABET, MOD_5MC_COMP, "ACCGG")          # wrong length
    with pytest.raises(ValueError):
        ChemIdentity(MOD_5MC_ALPHABET, MOD_5MC_COMP, "AACGGT")         # A and C merged: pairs with T and G
    with pytest.raises(ValueError, match="chem_map"):
        build_qary_forbidden_mask(6, 4, "ACGTYZ", (3, 2, 1, 0, 5, 4), hazard_identity="chemical")
    with pytest.raises(ValueError):
        build_qary_forbidden_mask(6, 4, MOD_5MC_ALPHABET, MOD_5MC_COMP, hazard_identity="atoms")


def test_audit_reports_symbol_and_chemical_hazards_side_by_side():
    # GWGW is four guanines on the synthesised strand; ACMCGT...ACGGGT folds although the symbols differ
    probes = [
        "AGWGWTCATCATCATCA",   # chemical G-run of 4, no symbol run
        "ATCATCATCATCATCAT",   # clean
        "ACMCGTTTATTACGGGT",   # chemical 6-bp stem (ACCCGT / ACGGGT), no symbol-level stem
        "AAAATCATCATCATCAT",   # plain run of 4: a hazard under both readings
    ]
    aud = audit_pbm_probes(probes, var_start=0, var_end=17, max_homopolymer=3, stem_len=6, min_loop=3, kmer_sizes=(3,))
    assert aud["chem_map"] == "ACCGGT"
    assert aud["symbol_homopolymer_violation_rate"] == 0.25 == aud["homopolymer_violation_rate"]
    assert aud["chem_homopolymer_violation_rate"] == 0.5
    assert aud["symbol_internal_stem_violation_rate"] == 0.0 == aud["internal_stem_violation_rate"]
    assert aud["chem_internal_stem_violation_rate"] == 0.25
    assert aud["symbol_any_violation_rate"] == 0.25 and aud["chem_any_violation_rate"] == 0.75
    assert aud["chem_G_run_ge4_rate"] == 0.25 and aud["chem_A_run_ge4_rate"] == 0.25
    assert aud["chem_C_run_ge4_rate"] == 0.0 and aud["chem_T_run_ge4_rate"] == 0.0
    assert aud["symbol_max_run"] == 4 and aud["chem_max_run"] == 4
    assert aud["chem_gc_frac"] == pytest.approx(np.mean([c in "GC" for p in probes for c in _chem(p)]))

    # Threshold-named keys carry the thresholds actually used; the historical names are the defaults
    assert "homopolymer_ge4_rate" in aud and "internal_stem_ge6bp_rate" in aud
    aud5 = audit_pbm_probes(probes, var_start=0, var_end=17, max_homopolymer=4, stem_len=5, kmer_sizes=(3, 4))
    assert "homopolymer_ge5_rate" in aud5 and "homopolymer_ge4_rate" not in aud5
    assert "internal_stem_ge5bp_rate" in aud5 and "internal_stem_ge6bp_rate" not in aud5
    assert aud5["homopolymer_ge5_rate"] == 0.0 and aud5["chem_G_run_ge5_rate"] == 0.0
    assert {"k3_coverage_frac", "k4_coverage_frac", "k4_valid_total_nonpal", "k4_chem_valid_total_nonpal"} <= set(aud5)
    assert not any(key.startswith("k6_") for key in aud5)
    # fewer 4-mers survive the chemical run rule than the symbol one
    assert aud["k3_valid_total_nonpal"] == aud["k3_total_nonpal"]

    # Plain DNA: the two readings coincide
    dna = audit_pbm_probes(["ACGTGGGGACGTAC", "ACGTACGTACGTAC"], alphabet=DNA4_ALPHABET, comp=DNA4_COMP,
                           var_start=0, var_end=14, kmer_sizes=(3,))
    assert dna["chem_homopolymer_violation_rate"] == dna["symbol_homopolymer_violation_rate"] == 0.5
    # A custom alphabet without a chem_map gets the symbol-level report only; with one, both
    custom = audit_pbm_probes(["ACGTYZACGTYZ"], alphabet="ACGTYZ", comp=(3, 2, 1, 0, 5, 4), var_start=0, var_end=12, kmer_sizes=(3,))
    assert "chem_homopolymer_violation_rate" not in custom and "symbol_homopolymer_violation_rate" in custom
    custom_c = audit_pbm_probes(["ACGAYAYTACGT"], alphabet="ACGTYZ", comp=(3, 2, 1, 0, 5, 4), var_start=0, var_end=12,
                                kmer_sizes=(3,), chem_map="ACGTAT")
    assert custom_c["symbol_homopolymer_violation_rate"] == 0.0 and custom_c["chem_A_run_ge4_rate"] == 1.0

    q6 = audit_pbm_probes(probes, var_start=0, var_end=17, kmer_sizes=(4,))
    assert q6["k4_chem_valid_total_nonpal"] < q6["k4_valid_total_nonpal"] < q6["k4_total_nonpal"]


def test_forbidden_mask_chemical_rule_covers_mixed_runs_and_junctions():
    q, l = 6, 5

    def code(s: str) -> int:
        c = 0
        for ch in s:
            c = c * q + MOD_5MC_ALPHABET.index(ch)
        return c

    sym, _, _ = build_qary_forbidden_mask(q, l, MOD_5MC_ALPHABET, MOD_5MC_COMP, max_homopolymer=3)
    chem, chem_i, chem_t = build_qary_forbidden_mask(
        q, l, MOD_5MC_ALPHABET, MOD_5MC_COMP, max_homopolymer=3, hazard_identity="chemical",
        left_flank="GCG", right_flank="GCG",
    )
    assert sym[code("AGGGG")] and chem[code("AGGGG")]
    assert not sym[code("AGWGW")] and chem[code("AGWGW")]
    assert not sym[code("CMCMT")] and chem[code("CMCMT")]
    assert not chem[code("AGWGA")] and not chem[code("ACGTA")]
    assert chem.sum() > sym.sum()
    # every chemically forbidden l-mer contains a chemical run of 4, and vice versa
    for word in itertools.product(MOD_5MC_ALPHABET, repeat=l):
        s = "".join(word)
        assert bool(chem[code(s)]) == (_max_run(_chem(s)) >= 4)
    # junction with the GCG clamps: a first 4-mer starting GWG completes G+GWG, a last one ending WGG completes WGG+G
    code4 = lambda s: sum(MOD_5MC_ALPHABET.index(ch) * q ** (3 - i) for i, ch in enumerate(s))  # noqa: E731
    assert chem_i[code4("GWGA")] and not chem_i[code4("AGWG")]
    assert chem_t[code4("AWGG")] and not chem_t[code4("WGGA")]


def test_focused_modified_base_design_can_enforce_the_chemical_rule():
    dev = _device()
    rng = np.random.default_rng(6)
    v6 = rng.normal(size=6**5).astype(np.float32)
    kw = dict(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, n_probes=1500, var_len=20, target_excess_kl_nats=0.0,
              max_homopolymer=3, clamp_5p="GCG", clamp_3p="GCG", sharpen_sigma_mult=0.0, seed=2, device=dev)
    audit_kw = dict(var_start=3, var_end=23, max_homopolymer=3, kmer_sizes=(4,))

    by_symbol, cal_s = design_focused_pbm_probes(v6, **kw)
    aud_s = audit_pbm_probes(by_symbol, **audit_kw)
    assert cal_s["hazard_identity"] == "symbol" and cal_s["full_probe_run_violation_rate"] == 0.0
    assert aud_s["symbol_homopolymer_violation_rate"] == 0.0     # includes the clamp junctions
    assert aud_s["chem_homopolymer_violation_rate"] > 0.05       # the default leaves mixed G/W and C/M runs

    by_chem, cal_c = design_focused_pbm_probes(v6, hazard_identity="chemical", **kw)
    aud_c = audit_pbm_probes(by_chem, **audit_kw)
    assert cal_c["hazard_identity"] == "chemical" and cal_c["full_probe_run_violation_rate"] == 0.0
    assert aud_c["chem_homopolymer_violation_rate"] == 0.0 and aud_c["symbol_homopolymer_violation_rate"] == 0.0
    assert max(_max_run(_chem(p)) for p in by_chem) <= 3


def test_constrained_design_checks_its_result_and_can_enforce_the_chemical_rule():
    default = design_constrained_mod_upbm_probes(n_probes=400, var_len=25, order=7, seed=99)
    assert isinstance(default, list) and len(default) == 400

    probes, report = design_constrained_mod_upbm_probes(n_probes=400, var_len=25, order=7, seed=99, return_report=True)
    assert probes == default  # asking for the report does not change the design
    assert report["hazard_identity"] == "symbol" and report["n_probes_violating_after_repair"] == 0
    assert report["n_probes_violating_before_repair"] > 0
    assert report["symbol_any_violation_rate"] == 0.0 and report["chem_any_violation_rate"] > 0.1
    assert report["k7_valid_uncovered_nonpal"] == report["k7_valid_total_nonpal"] - report["k7_valid_covered_nonpal"]

    chem_probes, chem_report = design_constrained_mod_upbm_probes(
        n_probes=400, var_len=25, order=7, seed=99, hazard_identity="chemical", max_repair_iters=60, return_report=True
    )
    assert chem_report["hazard_identity"] == "chemical"
    assert chem_report["n_probes_violating_before_repair"] > report["n_probes_violating_before_repair"]
    assert chem_report["n_probes_violating_after_repair"] == 0
    aud = audit_pbm_probes(chem_probes, var_start=3, var_end=28)
    assert aud["chem_any_violation_rate"] == 0.0 and aud["symbol_any_violation_rate"] == 0.0
    assert all(p.startswith("GCG") and p.endswith("GCG") for p in chem_probes)

    # A repair budget that is too small is reported, not hidden
    with pytest.warns(RuntimeWarning, match="still violate"):
        _, short = design_constrained_mod_upbm_probes(
            n_probes=400, var_len=25, order=7, seed=99, hazard_identity="chemical", max_repair_iters=0, return_report=True
        )
    assert short["n_probes_violating_after_repair"] == short["n_probes_violating_before_repair"] > 0


def test_cli_exposes_the_hazard_identity_and_reports_both_rates(tmp_path, capsys):
    out_csv = tmp_path / "universal_chem.csv"
    cli_main([
        "design-universal", "--mode", "constrained", "--order", "5", "--n-probes", "200",
        "--hazard-identity", "chemical", "--max-repair-iters", "60", "--out", str(out_csv),
    ])
    printed = capsys.readouterr().out
    stats = json.loads(printed[printed.index("{") :])
    assert stats["chem_map"] == "ACCGGT" and "chem_any_violation_rate" in stats and "symbol_any_violation_rate" in stats
    assert stats["chem_homopolymer_violation_rate"] == 0.0
    assert "k5_coverage_frac" in stats and "k4_coverage_frac" in stats  # coverage follows --order

    cli_main(["audit", "--input", str(out_csv), "--var-start", "3", "--var-end", "28", "--kmer-sizes", "3,4"])
    audit_stats = json.loads(capsys.readouterr().out)
    assert audit_stats["n_probes"] == 200 and "k3_coverage_frac" in audit_stats and "k6_coverage_frac" not in audit_stats
    assert audit_stats["chem_homopolymer_violation_rate"] == 0.0

    # fit: --lam defaults per model type, the basis can be named, and standardisation can be switched off
    rng = np.random.default_rng(7)
    seqs = ["".join(rng.choice(list("ACGT"), size=24)) for _ in range(300)]
    y = np.array([3.0 * ("TTCCGG" in s or "CCGGAA" in s) for s in seqs]) + rng.normal(0, 0.2, size=300)
    fit_csv = tmp_path / "fit.csv"
    pd.DataFrame({"seq": seqs, "y": y}).to_csv(fit_csv, index=False)
    for extra in (["--linear"], ["--steps", "20", "--basis-mode", "full_span"], ["--steps", "20", "--no-standardize-y"]):
        model_pt = tmp_path / "m.pt"
        cli_main(["fit", "--csv", str(fit_csv), "--l", "6", "--k", "4", "--top-lmers", "0", "--device", "cpu",
                  "--save-model", str(model_pt), *extra])
        assert model_pt.exists()
        capsys.readouterr()

    # design-focused: an explicit --gc with a modified-base model targets the chemical G+C content
    seqs6 = ["".join(rng.choice(list(MOD_5MC_ALPHABET), size=20)) for _ in range(300)]
    y6 = np.array([2.0 * ("CTTCMG" in s) for s in seqs6]) + rng.normal(0, 0.2, size=300)
    fit6_csv = tmp_path / "fit6.csv"
    pd.DataFrame({"seq": seqs6, "y": y6}).to_csv(fit6_csv, index=False)
    mod_pt = tmp_path / "mod.pt"
    cli_main(["fit", "--csv", str(fit6_csv), "--alphabet", MOD_5MC_ALPHABET, "--l", "5", "--k", "3", "--linear",
              "--top-lmers", "0", "--device", "cpu", "--save-model", str(mod_pt)])
    foc_csv = tmp_path / "foc.csv"
    capsys.readouterr()
    cli_main(["design-focused", "--model", str(mod_pt), "--n-probes", "30", "--var-len", "14", "--gc", "0.5",
              "--kl-nats", "1.0", "--device", "cpu", "--out", str(foc_csv)])
    printed = capsys.readouterr().out
    gc_cal = json.loads(printed[printed.index("{") :])
    assert gc_cal["expected_gc"] == pytest.approx(0.5, abs=2e-3) and gc_cal["reached_composition_targets"] is True
    cli_main(["design-focused", "--model", str(mod_pt), "--n-probes", "30", "--var-len", "14", "--kl-nats", "1.0",
              "--hazard-identity", "chemical", "--clamp-5p", "GCG", "--clamp-3p", "GCG", "--device", "cpu",
              "--out", str(foc_csv)])
    designed = pd.read_csv(foc_csv)["seq"].tolist()
    assert len(designed) == 30 and max(_max_run(_chem(p)) for p in designed) <= 3


def test_chemical_rule_on_custom_alphabets_with_a_chem_map():
    """The docs' examples: 5mC + 5hmC (8 letters) and 6mA (6 letters) with a user-supplied map."""
    alpha8, comp8, chem8 = "ACMHJWGT", (7, 6, 5, 4, 3, 2, 1, 0), "ACCCGGGT"
    kw = dict(n_probes=150, var_len=20, order=4, alphabet=alpha8, comp=comp8, seed=5, return_report=True, chem_map=chem8)
    sym, rep_sym = design_constrained_mod_upbm_probes(**kw)
    assert rep_sym["symbol_any_violation_rate"] == 0.0
    assert rep_sym["chem_map"] == chem8
    assert rep_sym["chem_any_violation_rate"] > 0.0  # JWJG-like runs survive the symbol rule
    chem, rep_chem = design_constrained_mod_upbm_probes(hazard_identity="chemical", max_repair_iters=80, **kw)
    assert rep_chem["chem_any_violation_rate"] == 0.0 and rep_chem["symbol_any_violation_rate"] == 0.0
    assert all(set(p) <= set(alpha8) for p in chem)
    projected = ["".join(chem8[alpha8.index(c)] for c in p) for p in chem]
    assert not any(b * 4 in p for p in projected for b in "ACGT")

    # an unknown alphabet needs the map for the chemical rule, and the audit says which level it reports
    with pytest.raises(ValueError, match="chem_map"):
        design_constrained_mod_upbm_probes(n_probes=50, var_len=20, order=4, alphabet=alpha8, comp=comp8, hazard_identity="chemical")
    plain = audit_pbm_probes(sym, alphabet=alpha8, comp=comp8, var_start=3, var_end=23, kmer_sizes=(3,))
    assert "chem_any_violation_rate" not in plain and "symbol_any_violation_rate" in plain

    alpha6, comp6 = "ACGTYZ", (3, 2, 1, 0, 5, 4)  # Y = 6mA, Z = T opposite 6mA
    probes = ["GCGACGAYAYACGTCAGTCAGCG", "GCGACGTZTTACGTCAGTCAGCG", "GCGACGTCAGTCAGTCAGTCGCG"]
    aud = audit_pbm_probes(probes, alphabet=alpha6, comp=comp6, var_start=3, var_end=20, kmer_sizes=(3,), chem_map="ACGTAT")
    assert aud["symbol_homopolymer_violation_rate"] == 0.0
    assert aud["chem_homopolymer_violation_rate"] == pytest.approx(2 / 3)  # AYAYA and TZTT are runs of one base
    assert aud["chem_A_run_ge4_rate"] == pytest.approx(1 / 3) and aud["chem_T_run_ge4_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        audit_pbm_probes(probes, alphabet=alpha6, comp=comp6, var_start=3, var_end=20, kmer_sizes=(3,), chem_map="ACGTAC")


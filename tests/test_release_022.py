"""Regression and feature tests for gkmpbm 0.2.2."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import spearmanr

from gkmpbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    RESPONSE_TRANSFORMS,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    PrimalGkmModel,
    QaryPrimalGkmModel,
    audit_pbm_probes,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    generate_qary_eulerian_debruijn,
    inverse_transform_response,
    load_checkpoint,
    reverse_complement_qary_str,
    slice_debruijn_to_probes,
    transform_response,
    universal_probes_per_cycle,
)
from gkmpbm.cli import main as cli_main


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _synth_dna(n: int = 600, length: int = 24, seed: int = 41) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    bases = np.array(list(DNA4_ALPHABET))
    seqs, y = [], np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = list(rng.choice(bases, size=length))
        if i % 3 == 0:
            mot = "TTCCGGT" if rng.random() < 0.5 else "ACCGGAA"
            pos = int(rng.integers(0, length - 7 + 1))
            s[pos : pos + 7] = list(mot)
            y[i] = 3.0
        y[i] += float(rng.normal(0.0, 0.2))
        seqs.append("".join(s))
    return seqs, y


def _synth_mod(n: int = 600, length: int = 25, seed: int = 53) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    chars = np.array(list(MOD_5MC_ALPHABET))
    seqs, y = [], np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = list(rng.choice(chars, size=length))
        if i % 3 == 0:
            mot = "CTTCMG" if rng.random() < 0.5 else reverse_complement_qary_str("CTTCMG", MOD_5MC_ALPHABET, MOD_5MC_COMP)
            pos = int(rng.integers(1, length - 6))
            s[pos : pos + 6] = list(mot)
            y[i] = 3.0
        y[i] += float(rng.normal(0.0, 0.2))
        seqs.append("".join(s))
    return seqs, y


def test_transform_and_inverse_all_methods_roundtrip_and_meta():
    rng = np.random.default_rng(7)
    y_pos = np.exp(rng.normal(1.5, 0.8, size=500))
    y_real = rng.normal(0.0, 2.0, size=500)

    for method in RESPONSE_TRANSFORMS:
        src = y_real if method in ("none", "asinh", "shifted_log", "rank_normal") else y_pos
        z, meta = transform_response(src, method=method, return_meta=True)
        assert isinstance(z, np.ndarray) and z.shape == src.shape
        assert np.all(np.isfinite(z))
        # Out-of-sample re-application matches training transform on identical inputs
        z_re = transform_response(src, meta=meta)
        np.testing.assert_allclose(z_re, z, atol=1e-10)
        # Round-trip inverse
        rec = inverse_transform_response(z, meta)
        tol = 1e-3 if method == "rank_normal" else 1e-8
        np.testing.assert_allclose(rec, src, rtol=tol, atol=tol)
        # JSON / weights_only friendly plain Python types
        json.dumps(meta)

    # Torch tensor device & dtype preservation
    dev = _device()
    y_t = torch.as_tensor(y_pos, dtype=torch.float32, device=dev)
    z_t, meta_t = transform_response(y_t, method="asinh", clip_quantiles=(0.01, 0.99), return_meta=True)
    assert isinstance(z_t, torch.Tensor) and z_t.device == y_t.device and z_t.dtype == torch.float32
    y_back = inverse_transform_response(z_t, meta_t)
    assert isinstance(y_back, torch.Tensor) and y_back.device == y_t.device and y_back.dtype == torch.float32
    expected_clip = np.clip(y_pos, meta_t["clip_bounds"][0], meta_t["clip_bounds"][1])
    np.testing.assert_allclose(y_back.cpu().numpy(), expected_clip, rtol=1e-4, atol=1e-4)

    # Shifted log safely handles unseen values below training min
    _, meta_sl = transform_response(np.array([0.0, 1.0, 2.0, 3.0]), method="shifted_log", return_meta=True)
    z_low = transform_response(np.array([-100.0]), meta=meta_sl)
    assert np.all(np.isfinite(z_low))


def test_transform_validation_errors():
    with pytest.raises(ValueError, match="Unknown y_transform"):
        transform_response(np.array([1.0, 2.0]), method="bogus")
    with pytest.raises(ValueError, match="NaN or infinite"):
        transform_response(np.array([1.0, np.nan]), method="asinh")
    with pytest.raises(ValueError, match="clip_quantiles"):
        transform_response(np.array([1.0, 2.0, 3.0]), method="none", clip_quantiles=(0.9, 0.5))
    with pytest.raises(ValueError, match="log1p"):
        transform_response(np.array([-2.0, 1.0]), method="log1p")
    with pytest.raises(ValueError, match="log"):
        transform_response(np.array([0.0, 1.0]), method="log")
    with pytest.raises(ValueError, match="log2"):
        transform_response(np.array([-1.0, 1.0]), method="log2")
    with pytest.raises(ValueError, match="sqrt"):
        transform_response(np.array([-0.1, 1.0]), method="sqrt")
    with pytest.raises(ValueError, match="asinh_cofactor"):
        transform_response(np.array([1.0, 2.0]), method="asinh", asinh_cofactor=0.0)


def test_models_y_transform_scale_invariance_and_checkpoint_roundtrip(tmp_path):
    dev = _device()
    seqs, y = _synth_dna(n=450, length=22, seed=19)
    tr_s, te_s = seqs[:360], seqs[360:]
    tr_y, te_y = y[:360].astype(np.float64), y[360:].astype(np.float64)

    # Default y_transform="none" keeps y_transform_meta=None
    m_def = OccupancyGkmModel(q=4, l=6, k=4, device=dev)
    info_def = m_def.fit(tr_s, tr_y, lam=50.0, n_steps=40, seed=5)
    assert info_def["y_transform"] == "none" and m_def.y_transform_meta is None

    # Affine invariance under asinh, shifted_log, and rank_normal
    for method in ("asinh", "shifted_log", "rank_normal"):
        m1 = OccupancyGkmModel(q=4, l=6, k=4, device=dev)
        i1 = m1.fit(tr_s, tr_y, lam=50.0, n_steps=60, seed=5, y_transform=method)
        m2 = OccupancyGkmModel(q=4, l=6, k=4, device=dev)
        m2.fit(tr_s, 1000.0 * tr_y + 500.0, lam=50.0, n_steps=60, seed=5, y_transform=method)
        assert i1["y_transform"] == method and m1.y_transform_meta is not None
        p1 = m1.predict(te_s).cpu().numpy()
        p2 = m2.predict(te_s).cpu().numpy()
        assert float(np.corrcoef(p1, p2)[0, 1]) > 0.9999

        # Save/load preserves y_transform_meta under weights_only=True
        ck_path = tmp_path / f"occ_{method}.pt"
        m1.save(ck_path)
        ck = load_checkpoint(ck_path)
        assert ck["y_transform_meta"]["method"] == method
        m_re = OccupancyGkmModel.load(ck_path, device="cpu")
        p_raw_1 = m1.predict(te_s, inverse_transform=True).cpu().numpy()
        p_raw_2 = m_re.predict(te_s, inverse_transform=True).numpy()
        np.testing.assert_allclose(p_raw_1, p_raw_2, rtol=1e-4, atol=1e-4)

    # All other model classes wire y_transform cleanly
    qlin = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, device=dev)
    qinfo = qlin.fit_ridge(tr_s, tr_y, lam=50.0, y_transform="asinh")
    assert qinfo["y_transform"] == "asinh"
    qlin_pt = tmp_path / "qlin.pt"
    qlin.save(qlin_pt)
    qlin_re = QaryPrimalGkmModel.load(qlin_pt, device="cpu")
    assert qlin_re.y_transform_meta["method"] == "asinh"
    np.testing.assert_allclose(
        qlin.predict(te_s[:10], inverse_transform=True).cpu().numpy(),
        qlin_re.predict(te_s[:10], inverse_transform=True).numpy(),
        rtol=1e-4,
        atol=1e-4,
    )

    pgm = PrimalGkmModel(l=6, k=4, device=dev)
    pinfo = pgm.fit_ridge(tr_s, tr_y, lam=50.0, y_transform="shifted_log")
    assert pinfo["y_transform"] == "shifted_log"
    pgm_pt = tmp_path / "pgm.pt"
    pgm.save(pgm_pt)
    pgm_re = PrimalGkmModel.load(pgm_pt, device="cpu")
    assert pgm_re.y_transform_meta["method"] == "shifted_log"
    assert np.all(np.isfinite(pgm_re.predict(te_s[:10], inverse_transform=True).numpy()))

    pwm = BiophysicalPwmBaseline(q=4, motif_len=7, device=dev)
    w_info = pwm.fit(tr_s, tr_y, n_steps=40, n_restarts=1, seed=3, y_transform="asinh")
    assert w_info["y_transform"] == "asinh"
    assert np.all(np.isfinite(pwm.predict(te_s[:10], inverse_transform=True).cpu().numpy()))


def test_asinh_handles_heavy_tailed_outliers_better_than_none():
    dev = _device()
    seqs, y = _synth_dna(n=900, length=24, seed=71)
    tr_s, te_s = seqs[:700], seqs[700:]
    tr_y, te_y = y[:700].copy(), y[700:].copy()
    # Corrupt 12 background training probes with extreme fluorescence spikes
    rng = np.random.default_rng(72)
    neg_idx = np.flatnonzero(tr_y < 0.5)
    spike_idx = rng.choice(neg_idx, size=12, replace=False)
    tr_y[spike_idx] = 500.0

    m_raw = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    m_raw.fit(tr_s, tr_y, lam=100.0, n_steps=160, seed=7, y_transform="none")
    rho_raw = float(spearmanr(m_raw.predict(te_s).cpu().numpy(), te_y).statistic)

    m_asinh = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    m_asinh.fit(tr_s, tr_y, lam=100.0, n_steps=160, seed=7, y_transform="asinh")
    rho_asinh = float(spearmanr(m_asinh.predict(te_s).cpu().numpy(), te_y).statistic)

    assert rho_asinh > rho_raw + 0.15, f"Expected asinh ({rho_asinh:.3f}) >> none ({rho_raw:.3f})"


def test_focused_design_stem_filter_and_unique_on_dna_and_5mc():
    dev = _device()
    s4, y4 = _synth_dna(n=400, length=28, seed=17)
    m4 = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    m4.fit(s4, y4, lam=80.0, n_steps=100, seed=5)

    p4, cal4 = design_focused_pbm_probes(
        m4,
        n_probes=800,
        var_len=28,
        target_excess_kl_nats=4.0,
        max_homopolymer=4,
        primer_3p="GTCTTGATTCGCTTGACGCTGCTG",
        stem_len=6,
        min_loop=3,
        unique=True,
        seed=42,
        device=dev,
    )
    assert len(p4) == 800
    assert cal4["full_probe_stem_violation_rate"] == 0.0
    assert cal4["unique"] is True and cal4["n_unique_probes"] == 800
    assert 0.0 < float(cal4["resample_acceptance_rate"]) <= 1.0
    aud4 = audit_pbm_probes(
        p4, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, var_start=0, var_end=28, max_homopolymer=4, stem_len=6
    )
    assert aud4["chem_any_violation_rate"] == 0.0
    assert aud4["n_unique_probes"] == 800 and aud4["duplicate_probe_rate"] == 0.0

    # 6-letter 5mC with chemical stem filtering
    s6, y6 = _synth_mod(n=400, length=25, seed=23)
    m6 = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)
    m6.fit(s6, y6, lam=60.0, n_steps=100, seed=5)

    p6, cal6 = design_focused_pbm_probes(
        m6,
        n_probes=600,
        var_len=25,
        target_excess_kl_nats=3.0,
        max_homopolymer=3,
        clamp_5p="GCG",
        clamp_3p="GCG",
        hazard_identity="chemical",
        stem_len=6,
        min_loop=3,
        unique=True,
        seed=11,
        device=dev,
    )
    assert len(p6) == 600 and cal6["full_probe_stem_violation_rate"] == 0.0
    aud6 = audit_pbm_probes(p6, var_start=3, var_end=28, max_homopolymer=3, stem_len=6)
    assert aud6["chem_any_violation_rate"] == 0.0 and aud6["symbol_any_violation_rate"] == 0.0
    assert aud6["n_unique_probes"] == 600

    # Fixed flanks containing an unavoidable reverse-complement stem fail fast
    with pytest.raises(ValueError, match="Fixed flanks alone"):
        design_focused_pbm_probes(
            m4,
            n_probes=10,
            var_len=20,
            clamp_5p="ACGTAC",
            clamp_3p="GTACGT",
            stem_len=6,
            min_loop=3,
            device=dev,
        )
    with pytest.raises(ValueError, match="n_probes"):
        design_focused_pbm_probes(m4, n_probes=0, var_len=20, device=dev)


def test_audit_uniqueness_forbidden_patterns_and_none_thresholds():
    # Exact duplicates + RC duplicates in variable region (all length 31 = 3 + 25 + 3)
    var1 = "ACGTACGTACMWGTACGTACGTAGC"
    var2 = "ATMGCMGWTACGATMGCMGWTAGGC"
    assert len(var1) == 25 and len(var2) == 25
    p_fwd = f"GCG{var1}GCG"
    p_rc = f"GCG{reverse_complement_qary_str(var1, MOD_5MC_ALPHABET, MOD_5MC_COMP)}GCG"
    p_other = f"GCG{var2}GCG"
    probes = [p_fwd, p_fwd, p_rc, p_other]
    aud = audit_pbm_probes(
        probes,
        var_start=3,
        var_end=28,
        max_homopolymer=None,
        stem_len=None,
        kmer_sizes=(5,),
        forbidden_patterns=["CMGWT"],
    )
    assert aud["n_probes"] == 4
    assert aud["n_unique_probes"] == 3
    assert aud["unique_probe_frac"] == pytest.approx(0.75)
    assert aud["duplicate_probe_rate"] == pytest.approx(0.25)
    assert aud["n_unique_var_ds"] == 2
    assert aud["max_homopolymer_allowed"] is None and aud["stem_len_checked"] is None
    assert aud["symbol_homopolymer_violation_rate"] == 0.0
    assert aud["symbol_internal_stem_violation_rate"] == 0.0
    assert not any(k.startswith("homopolymer_ge") or k.startswith("internal_stem_ge") for k in aud)
    assert aud["forbidden_pattern_violation_rate"] == pytest.approx(0.25)


def test_universal_guards_none_disable_and_cycle_metadata():
    assert universal_probes_per_cycle(6, 7, 25) == 14_734
    with pytest.raises(ValueError, match="var_len"):
        design_constrained_mod_upbm_probes(n_probes=100, var_len=6, order=7)
    with pytest.raises(ValueError, match="var_len"):
        design_constrained_mod_upbm_probes(n_probes=100, var_len=5, order=7)
    with pytest.raises(ValueError, match="outside alphabet"):
        slice_debruijn_to_probes(generate_qary_eulerian_debruijn(4, 3, seed=1), 3, 12, alphabet="XYZW")
    with pytest.raises(ValueError, match="outside alphabet"):
        design_constrained_mod_upbm_probes(n_probes=50, var_len=12, order=3, alphabet="XYZW", comp=(3, 2, 1, 0))
    with pytest.raises(ValueError, match="max_homopolymer"):
        design_constrained_mod_upbm_probes(n_probes=50, var_len=12, order=3, max_homopolymer=0)
    with pytest.raises(ValueError, match="stem_len"):
        design_constrained_mod_upbm_probes(n_probes=50, var_len=12, order=3, stem_len=0)
    with pytest.raises(ValueError, match="smaller than one full"):
        design_constrained_mod_upbm_probes(n_probes=8000, var_len=25, order=7, require_full_cycle=True)

    # Disabling homopolymers & stems works cleanly and reports truncation metadata
    probes, rep = design_constrained_mod_upbm_probes(
        n_probes=200,
        var_len=25,
        order=7,
        max_homopolymer=None,
        stem_len=None,
        return_report=True,
        seed=9,
    )
    assert len(probes) == 200
    assert rep["cycle_probes_1x"] == 14_734
    assert rep["truncated_below_1x_cycle"] is True
    assert rep["symbol_any_violation_rate"] == 0.0

    # Homopolymer-only repair (stem_len=None)
    _, rep_hp = design_constrained_mod_upbm_probes(
        n_probes=200, var_len=25, order=5, max_homopolymer=3, stem_len=None, return_report=True, seed=9
    )
    assert rep_hp["symbol_homopolymer_violation_rate"] == 0.0
    assert rep_hp["stem_len_checked"] is None


def test_cli_022_flags(tmp_path, capsys):
    seqs, y = _synth_dna(n=240, length=24, seed=31)
    fit_csv = tmp_path / "dna.csv"
    pd.DataFrame({"seq": seqs, "y": y}).to_csv(fit_csv, index=False)
    model_pt = tmp_path / "m_asinh.pt"
    preds_csv = tmp_path / "preds.csv"
    cli_main([
        "fit", "--csv", str(fit_csv), "--l", "6", "--k", "4", "--steps", "30",
        "--y-transform", "asinh", "--y-clip-quantiles", "0.0,0.99",
        "--top-lmers", "0", "--device", "cpu",
        "--save-model", str(model_pt), "--out-preds", str(preds_csv),
    ])
    capsys.readouterr()
    pred_df = pd.read_csv(preds_csv)
    assert {"seq", "y", "y_transformed", "pred", "pred_raw"} <= set(pred_df.columns)

    foc_csv = tmp_path / "foc_clean.csv"
    cli_main([
        "design-focused", "--model", str(model_pt), "--n-probes", "150", "--var-len", "24",
        "--kl-nats", "2.0", "--stem-len", "6", "--min-loop", "3", "--unique",
        "--device", "cpu", "--out", str(foc_csv),
    ])
    cal_txt = capsys.readouterr().out
    cal = json.loads(cal_txt[cal_txt.index("{") :])
    assert cal["full_probe_stem_violation_rate"] == 0.0 and cal["unique"] is True

    cli_main([
        "audit", "--input", str(foc_csv), "--alphabet", "ACGT", "--var-start", "0", "--var-end", "24",
        "--kmer-sizes", "4", "--max-homopolymer", "-1", "--stem-len", "6", "--forbid-pattern", "GGGGGG",
    ])
    aud = json.loads(capsys.readouterr().out)
    assert aud["n_unique_probes"] == 150 and aud["duplicate_probe_rate"] == 0.0
    assert aud["chem_internal_stem_violation_rate"] == 0.0
    assert aud["forbidden_pattern_violation_rate"] == 0.0

    uni_csv = tmp_path / "uni_trunc.csv"
    with pytest.raises(ValueError, match="smaller than one full"):
        cli_main([
            "design-universal", "--mode", "constrained", "--order", "7", "--n-probes", "200",
            "--require-full-cycle", "--out", str(uni_csv),
        ])
    cli_main([
        "design-universal", "--mode", "constrained", "--order", "5", "--n-probes", "100",
        "--max-homopolymer", "-1", "--stem-len", "0", "--out", str(uni_csv),
    ])
    uni_txt = capsys.readouterr().out
    uni_stats = json.loads(uni_txt[uni_txt.index("{") :])
    assert uni_stats["truncated_below_1x_cycle"] is True
    assert uni_stats["max_homopolymer_allowed"] is None and uni_stats["stem_len_checked"] is None

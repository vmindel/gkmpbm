"""Comprehensive standalone tests for gkmpbm (runs identically on GPU and CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from gkmpbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    PrimalGkmModel,
    QaryPrimalGkmModel,
    audit_pbm_probes,
    build_qary_gapped_masks,
    compute_ds_kmer_medians,
    decode_lmer_agct,
    decode_qary_seq,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    encode_qary_seqs,
    extract_qary_lmers,
    generate_qary_eulerian_debruijn,
    project_qary_gkm_to_lmer,
    project_qary_lmer_to_gkm,
    rc_qary_lmer_table,
    reverse_complement_qary_str,
    slice_debruijn_to_probes,
)
from gkmpbm.cli import main as cli_main


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_mod_5mc_alphabet_rc_involution_and_custom_6ma():
    """Verify exact reverse-complement involution for 5mC (ACMWGT) and custom 6mA (ACGTYZ)."""
    assert reverse_complement_qary_str("CG") == "CG"
    assert reverse_complement_qary_str("MW") == "MW"
    assert reverse_complement_qary_str("MG") == "CW"
    assert reverse_complement_qary_str("CTTCMG") == "CWGAAG"
    assert reverse_complement_qary_str("CTTCCW") == "MGGAAG"
    assert reverse_complement_qary_str("CTTCMW") == "MWGAAG"

    # Custom 6-letter 6mA alphabet: A(0)<->T(3), C(1)<->G(2), Y(4)<->Z(5)
    alpha_6ma = "ACGTYZ"
    comp_6ma = (3, 2, 1, 0, 5, 4)
    assert reverse_complement_qary_str("GYAT", alpha_6ma, comp_6ma) == "ATZC"
    rc_6ma = rc_qary_lmer_table(6, 5, comp_6ma, device="cpu")
    assert torch.equal(rc_6ma[rc_6ma], torch.arange(6**5, dtype=torch.long))

    with pytest.raises(TypeError):
        encode_qary_seqs("ACMWGT")  # type: ignore[arg-type]

    # Alphabet validation, auto-q inference, and fast DNA4 routing check
    m_dna4_explicit = OccupancyGkmModel(q=4, alphabet="ACGT", comp=DNA4_COMP, l=7, k=5, device="cpu")
    assert m_dna4_explicit.use_fast_dna4 is True
    assert m_dna4_explicit.comp == DNA4_COMP

    m_mod_autoq = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, l=6, k=4, device="cpu")
    assert m_mod_autoq.q == 6
    assert m_mod_autoq.comp == MOD_5MC_COMP

    with pytest.raises(ValueError, match="involution"):
        OccupancyGkmModel(alphabet="ACGTYZ", comp=(3, 2, 1, 0, 4, 4), l=6, k=4, device="cpu")
    with pytest.raises(ValueError, match="involution"):
        QaryPrimalGkmModel(alphabet="ACGTYZ", comp=(1, 2, 3, 0, 5, 4), l=6, k=4, device="cpu")
    with pytest.raises(ValueError, match="duplicate"):
        OccupancyGkmModel(alphabet="AACGT", comp=(4, 3, 2, 1, 0), l=6, k=4, device="cpu")

    rng = np.random.default_rng(101)
    chars = np.array(list(MOD_5MC_ALPHABET))
    for l in (6, 7):
        rc_tbl = rc_qary_lmer_table(6, l, MOD_5MC_COMP, device="cpu")
        assert torch.equal(rc_tbl[rc_tbl], torch.arange(6**l, dtype=torch.long))
        rc_np = rc_tbl.numpy()
        for _ in range(25):
            s = "".join(rng.choice(chars, size=l))
            u = int(extract_qary_lmers([s], q=6, l=l, alphabet=MOD_5MC_ALPHABET)[0, 0].item())
            u_rc = int(
                extract_qary_lmers(
                    [reverse_complement_qary_str(s)], q=6, l=l, alphabet=MOD_5MC_ALPHABET
                )[0, 0].item()
            )
            assert int(rc_np[u]) == u_rc
            assert decode_qary_seq(encode_qary_seqs([s])[0]) == s


def test_qary_gkm_radix_adjoint_models_and_save_load(tmp_path):
    """Verify adjoint parity, methylated-motif recovery, and portable save/load round-trip."""
    dev = _device()
    torch.manual_seed(77)
    q, l, k = 6, 7, 5
    masks = build_qary_gapped_masks(l=l, k=k, basis_mode="span_anchored")
    rc_idx = rc_qary_lmer_table(q=q, l=l, comp=MOD_5MC_COMP, device=dev)

    w = torch.randn((len(masks), q**k), dtype=torch.float32, device=dev)
    c = torch.randn((q**l,), dtype=torch.float32, device=dev)
    v = project_qary_gkm_to_lmer(w, masks, q=q, l=l, k=k, rc_idx=rc_idx)
    g = project_qary_lmer_to_gkm(c, masks, q=q, l=l, k=k, rc_idx=rc_idx)

    assert float((v - v[rc_idx]).abs().max().item()) < 1e-6
    lhs = float((v.double() * c.double()).sum().item())
    rhs = float((w.double() * g.double()).sum().item())
    assert abs(lhs - rhs) / max(1.0, abs(lhs)) < 1e-5

    rng = np.random.default_rng(2026)
    chars = np.array(list(MOD_5MC_ALPHABET))
    n_tot = 1800
    seqs = []
    y = np.zeros(n_tot, dtype=np.float32)
    motifs = [("CTTCMG", 4.0), ("CTTCCG", 2.0), ("CTTCCW", 0.2)]
    for i in range(n_tot):
        s_list = list(rng.choice(chars, size=25))
        if i % 4 != 0:
            mot, eff = motifs[i % len(motifs)]
            if rng.random() < 0.5:
                mot = reverse_complement_qary_str(mot)
            pos = int(rng.integers(2, 17))
            s_list[pos : pos + len(mot)] = list(mot)
            y[i] = eff + 0.1 * float(rng.normal())
        else:
            y[i] = 0.1 * float(rng.normal())
        seqs.append("".join(s_list))

    tr_s, te_s = seqs[:1400], seqs[1400:]
    tr_y, te_y = y[:1400], y[1400:]

    m_lin = QaryPrimalGkmModel(q=6, l=7, k=5, device=dev)
    info_lin = m_lin.fit_ridge(tr_s, tr_y, lam=200.0, max_iter=80)
    assert info_lin["rel_resid"] < 1e-4
    p_lin = m_lin.predict(te_s).cpu().numpy()
    assert float(np.corrcoef(p_lin, te_y)[0, 1]) > 0.88
    # Mixed-length scoring & top_lmers on QaryPrimalGkmModel
    mixed_lin = m_lin.score_short_motifs(["CTTCMG", "ACTTCMGGT", "CTTCCW"])
    assert mixed_lin.shape == (3,) and mixed_lin[0] > mixed_lin[2]
    top_lin_df = m_lin.top_lmers(10)
    assert list(top_lin_df.columns) == ["lmer", "rc_lmer", "weight_v"] and len(top_lin_df) == 10

    lin_pt = tmp_path / "qary_lin.pt"
    m_lin.save(lin_pt)
    m_lin2 = QaryPrimalGkmModel.load(lin_pt, device="cpu")
    assert float(np.max(np.abs(m_lin2.predict(te_s[:50]).numpy() - p_lin[:50]))) < 1e-5

    m_occ = OccupancyGkmModel(q=6, l=7, k=5, device=dev)
    m_occ.fit(tr_s, tr_y, lam=20.0, n_steps=160, batch_size=1400, seed=7)
    p_occ = m_occ.predict(te_s).cpu().numpy()
    assert float(np.corrcoef(p_occ, te_y)[0, 1]) > 0.92
    sc_m = m_occ.score_short_motifs(["CTTCMG", "CTTCCG", "CTTCCW"])
    assert sc_m[0] > sc_m[1] > sc_m[2]
    mixed_occ = m_occ.score_short_motifs(["CTTCMG", "ACTTCMGGT", "CTTCCW"])
    assert mixed_occ.shape == (3,) and mixed_occ[0] > mixed_occ[2]
    top_occ_df = m_occ.top_lmers(10)
    assert list(top_occ_df.columns) == ["lmer", "rc_lmer", "energy_v", "site_occupancy", "single_site_pred"]
    assert len(top_occ_df) == 10 and bool(np.all(top_occ_df["site_occupancy"].between(0.0, 1.0)))

    occ_pt = tmp_path / "occ_q6.pt"
    m_occ.save(occ_pt)
    m_occ2 = OccupancyGkmModel.load(occ_pt, device="cpu")
    assert float(np.max(np.abs(m_occ2.predict(te_s[:50]).numpy() - p_occ[:50]))) < 1e-5

    m_pwm = BiophysicalPwmBaseline(
        q=6, motif_len=8, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, device=dev
    )
    m_pwm.fit(tr_s, tr_y, n_steps=180, n_restarts=2, seed=7)
    assert float(np.corrcoef(m_pwm.predict(te_s).cpu().numpy(), te_y)[0, 1]) > 0.85


def test_ds_kmer_medians_and_focused_pbm_design(tmp_path):
    """Verify probe-deduplicated DS k-mer medians, ACGT->AGCT focused design, and PrimalGkm save/load."""
    seqs = ["AAAACGTAA", "TTTTACGTT", "CGTACGTAA", "GGGGGGGGG"]
    y = np.array([10.0, 2.0, 6.0, 0.0], dtype=np.float32)
    # Palindromic ACGT occurs in seqs 0, 1, and 2 (once after dedup); AAAA/TTTT occurs in seqs 0 and 1
    _, meds, cnts = compute_ds_kmer_medians(seqs, y, k=4, target_kmers=["ACGT", "AAAA"])
    assert int(cnts[0]) == 3
    assert abs(float(meds[0]) - 6.0) < 1e-6
    assert int(cnts[1]) == 2  # seqs 0 (AAAA) and 1 (TTTT)
    assert abs(float(meds[1]) - 6.0) < 1e-6

    # Focused DNA PBM design from q=4 OccupancyGkmModel (l=7, k=5 for fast GPU/CPU test)
    dev = _device()
    rng = np.random.default_rng(19)
    bases = np.array(list(DNA4_ALPHABET))
    p_seqs, p_y = [], np.zeros(800, dtype=np.float32)
    for i in range(800):
        s = list(rng.choice(bases, size=28))
        if i % 3 == 0:
            mot = "TTCCGGT" if rng.random() < 0.5 else reverse_complement_qary_str("TTCCGGT", DNA4_ALPHABET, DNA4_COMP)
            pos = int(rng.integers(1, 20))
            s[pos : pos + 7] = list(mot)
            p_y[i] = 3.5 + float(rng.normal(0.0, 0.15))
        else:
            p_y[i] = float(rng.normal(0.0, 0.15))
        p_seqs.append("".join(s))

    occ4 = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    occ4.fit(p_seqs, p_y, lam=80.0, n_steps=140, batch_size=800, seed=5)
    p4_ref = occ4.predict(p_seqs[:40]).cpu().numpy()
    occ4_pt = tmp_path / "occ_q4.pt"
    occ4.save(occ4_pt)
    occ4_cpu = OccupancyGkmModel.load(occ4_pt, device="cpu")
    assert float(np.max(np.abs(occ4_cpu.predict(p_seqs[:40]).numpy() - p4_ref))) < 1e-5

    # Focused probes at dKL=4 nats must strongly enrich TTCCGGT vs dKL=0 and have 0% homopolymer>=5
    probes_bg, _ = design_focused_pbm_probes(
        occ4, n_probes=400, var_len=28, target_excess_kl_nats=0.0, max_homopolymer=4,
        primer_3p="ACGTAC", seed=1, device=dev,
    )
    probes_foc, cal = design_focused_pbm_probes(
        occ4, n_probes=400, var_len=28, target_excess_kl_nats=4.0, max_homopolymer=4,
        primer_3p="ACGTAC", seed=1, device=dev,
    )
    assert len(probes_foc) == 400
    assert all(len(p) == 34 and p.endswith("ACGTAC") for p in probes_foc)
    assert cal["excess_kl_nats"] > 3.5
    aud = audit_pbm_probes([p[:28] for p in probes_foc], alphabet=DNA4_ALPHABET, comp=DNA4_COMP, var_start=0, var_end=28, max_homopolymer=4)
    assert aud["homopolymer_ge5_rate"] == 0.0  # max_homopolymer=4: the key names the threshold used
    hits_bg = sum(("TTCCGGT" in p[:28] or "ACCGGAA" in p[:28]) for p in probes_bg)
    hits_foc = sum(("TTCCGGT" in p[:28] or "ACCGGAA" in p[:28]) for p in probes_foc)
    assert hits_foc > hits_bg + 20, f"Expected strong motif enrichment, got focused={hits_foc} vs bg={hits_bg}"

    # Verify ACGT QaryPrimalGkmModel permutation to AGCT order works cleanly too
    qlin4 = QaryPrimalGkmModel(q=4, l=7, k=5, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, device=dev)
    qlin4.fit_ridge(p_seqs, p_y, lam=200.0, max_iter=60)
    probes_qlin, _ = design_focused_pbm_probes(
        qlin4, n_probes=200, var_len=28, target_excess_kl_nats=3.0, max_homopolymer=4, seed=2, device=dev,
    )
    hits_qlin = sum(("TTCCGGT" in p or "ACCGGAA" in p) for p in probes_qlin)
    assert hits_qlin > 20, f"ACGT->AGCT permutation check failed: hits={hits_qlin}"

    # Verify PrimalGkmModel save/load round-trip, short motifs, top_lmers, and decode_lmer_agct
    pgm = PrimalGkmModel(l=7, k=5, device=dev)
    pgm.fit_ridge(p_seqs, p_y, lam=200.0, max_iter=60)
    pgm_ref = pgm.predict(p_seqs[:40]).cpu().numpy()
    pgm_pt = tmp_path / "primal4.pt"
    pgm.save(pgm_pt)
    pgm_re = PrimalGkmModel.load(pgm_pt, device="cpu")
    assert float(np.max(np.abs(pgm_re.predict(p_seqs[:40]).numpy() - pgm_ref))) < 1e-5
    top4_df = occ4.top_lmers(10)
    assert len(top4_df) == 10 and (("TTCCGGT" in top4_df["lmer"].tolist()) or ("ACCGGAA" in top4_df["lmer"].tolist()))
    top_pgm_df = pgm.top_lmers(10)
    assert list(top_pgm_df.columns) == ["lmer", "rc_lmer", "weight_v"] and len(top_pgm_df) == 10
    sc_pgm = pgm.score_short_motifs(["TTCCG", "TTCCGGT", "GGGGGG"])
    assert sc_pgm.shape == (3,) and sc_pgm[1] > sc_pgm[2]
    assert decode_lmer_agct(0, l=5) == "AAAAA"


def test_base6_focused_mod_upbm_design_and_cli(tmp_path):
    """Verify native base-6 5mC KL-Boltzmann focused array design and CLI support."""
    dev = _device()
    rng = np.random.default_rng(31)
    chars6 = np.array(list(MOD_5MC_ALPHABET))
    seqs, y = [], np.zeros(900, dtype=np.float32)
    for i in range(900):
        s = list(rng.choice(chars6, size=25))
        if i % 3 == 0:
            mot = "CTTCMG" if rng.random() < 0.5 else reverse_complement_qary_str("CTTCMG", MOD_5MC_ALPHABET, MOD_5MC_COMP)
            pos = int(rng.integers(1, 18))
            s[pos : pos + 6] = list(mot)
            y[i] = 3.5 + float(rng.normal(0.0, 0.15))
        else:
            y[i] = float(rng.normal(0.0, 0.15))
        seqs.append("".join(s))

    mod_pilot = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)
    mod_pilot.fit(seqs, y, lam=60.0, n_steps=120, batch_size=900, seed=11)

    bg_probes, _ = design_focused_pbm_probes(
        mod_pilot, n_probes=300, var_len=25, target_excess_kl_nats=0.0, max_homopolymer=3,
        clamp_5p="GCG", clamp_3p="GCG", seed=3, device=dev,
    )
    foc_probes, cal_foc = design_focused_pbm_probes(
        mod_pilot, n_probes=300, var_len=25, target_excess_kl_nats=3.0, max_homopolymer=3,
        clamp_5p="GCG", clamp_3p="GCG", seed=3, device=dev,
    )
    assert len(foc_probes) == 300
    assert all(p.startswith("GCG") and p.endswith("GCG") and len(p) == 31 for p in foc_probes)
    assert cal_foc["excess_kl_nats"] > 2.5
    aud_foc = audit_pbm_probes(
        foc_probes, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28, max_homopolymer=3
    )
    assert aud_foc["homopolymer_violation_rate"] == 0.0
    assert aud_foc["max_homopolymer_allowed"] == 3
    hits_bg = sum(("CTTCMG" in p[3:28] or "CWGAAG" in p[3:28]) for p in bg_probes)
    hits_foc = sum(("CTTCMG" in p[3:28] or "CWGAAG" in p[3:28]) for p in foc_probes)
    assert hits_foc > hits_bg + 25, f"Expected 5mC motif enrichment, got foc={hits_foc} vs bg={hits_bg}"

    # CLI design-focused on saved q=6 checkpoint (auto-selects max_homopolymer=3)
    mod_pt = tmp_path / "mod6.pt"
    mod_pilot.save(mod_pt)
    foc_csv = tmp_path / "foc_mod6.csv"
    cli_main([
        "design-focused", "--model", str(mod_pt), "--n-probes", "120", "--var-len", "25",
        "--kl-nats", "2.5", "--clamp-5p", "GCG", "--clamp-3p", "GCG", "--out", str(foc_csv),
    ])
    df_out = pd.read_csv(foc_csv)
    assert len(df_out) == 120
    aud_cli = audit_pbm_probes(
        df_out["seq"].tolist(), alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28, max_homopolymer=3
    )
    assert aud_cli["homopolymer_violation_rate"] == 0.0


def test_native_base6_eulerian_constrained_design_and_cli(tmp_path):
    """Verify exact order-5/order-7 base-6 Eulerian cycles, 0%-violation repair, and CLI subcommands."""
    cyc5 = generate_qary_eulerian_debruijn(q=6, order=5, seed=11)
    assert len(cyc5) == 6**5
    ext5 = np.concatenate([cyc5, cyc5[:4]])
    codes5 = np.zeros(6**5, dtype=np.int64)
    for p in range(5):
        codes5 = codes5 * 6 + ext5[p : p + 6**5]
    assert int(np.unique(codes5).size) == 6**5

    cyc7 = generate_qary_eulerian_debruijn(q=6, order=7, seed=42)
    probes_15k = slice_debruijn_to_probes(cyc7, order=7, var_len=25)
    assert len(probes_15k) == 14_734
    aud_15k = audit_pbm_probes(probes_15k, var_start=3, var_end=28)
    assert aud_15k["k7_coverage_frac"] == 1.0
    assert aud_15k["k6_coverage_frac"] == 1.0

    probes_safe = design_constrained_mod_upbm_probes(n_probes=600, var_len=25, order=7, seed=99)
    aud_safe = audit_pbm_probes(probes_safe, var_start=3, var_end=28)
    assert aud_safe["homopolymer_ge4_rate"] == 0.0
    assert aud_safe["internal_stem_ge6bp_rate"] == 0.0

    # CLI end-to-end smoke test
    du_csv = tmp_path / "uni_safe.csv"
    cli_main(["design-universal", "--mode", "constrained", "--order", "5", "--n-probes", "200", "--out", str(du_csv)])
    assert du_csv.exists() and len(pd.read_csv(du_csv)) == 200
    cli_main(["audit", "--input", str(du_csv), "--alphabet", MOD_5MC_ALPHABET, "--var-start", "3", "--var-end", "28"])

    # CLI fit + design-focused on tiny synthetic q=4 CSV
    rng = np.random.default_rng(7)
    bases = np.array(list(DNA4_ALPHABET))
    rows = []
    for i in range(250):
        s = list(rng.choice(bases, size=24))
        yv = 0.0
        if i % 3 == 0:
            s[6:13] = list("TTCCGGT")
            yv = 2.5
        rows.append({"seq": "".join(s), "y": yv + float(rng.normal(0.0, 0.1))})
    fit_csv = tmp_path / "toy_pbm.csv"
    pd.DataFrame(rows).to_csv(fit_csv, index=False)
    model_pt = tmp_path / "toy_model.pt"
    cli_main([
        "fit", "--csv", str(fit_csv), "--alphabet", "ACGT", "--l", "7", "--k", "5",
        "--steps", "40", "--save-model", str(model_pt),
    ])
    foc_csv = tmp_path / "toy_focused.csv"
    cli_main([
        "design-focused", "--model", str(model_pt), "--n-probes", "100", "--var-len", "24",
        "--kl-nats", "2.0", "--out", str(foc_csv),
    ])
    assert foc_csv.exists() and len(pd.read_csv(foc_csv)) == 100

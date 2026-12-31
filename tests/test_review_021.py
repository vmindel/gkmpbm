"""Regression and coverage tests introduced for gkmpbm 0.2.1."""

from __future__ import annotations

import gc
import itertools
import json

import numpy as np
import pytest
import torch

import gkmpbm.lmer_table as LT
from gkmpbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    PrimalGkmModel,
    audit_pbm_probes,
    build_qary_forbidden_mask,
    compute_ds_kmer_medians,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    encode_qary_seqs,
    fit_markov_background,
    flat_debruijn_boltzmann_sample,
    project_qary_gkm_to_lmer,
    rc_qary_lmer_table,
)
from gkmpbm.cli import main as cli_main
from gkmpbm.design import (
    build_central_pos_weights,
    build_cooperative_zone_weights,
    flat_debruijn_moments,
    flat_debruijn_viterbi,
)
from gkmpbm.encoding import encode_seqs, seqs_to_acgt_onehot
from gkmpbm.lmer_table import AdditiveLmerOracle, load_lsgkm_model
from gkmpbm.pbm import ChemIdentity, _as_digit_tensor, build_qary_gapped_masks


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _max_run(s: str) -> int:
    return max((len(list(g)) for _, g in itertools.groupby(s)), default=0)


def _synth_dna(n: int = 400, length: int = 24, seed: int = 17) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    seqs, y = [], np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = list(rng.choice(bases, size=length))
        if i % 3 != 0:
            mot = "TTCCGGT" if rng.random() < 0.5 else "ACCGGAA"
            p = int(rng.integers(0, length - 7 + 1))
            s[p : p + 7] = list(mot)
            y[i] = 3.0
        y[i] += float(rng.normal(0.0, 0.2))
        seqs.append("".join(s))
    return seqs, y


def test_chem_identity_bijection_vs_identity_in_audit():
    ci_perm = ChemIdentity("ATCG", (1, 0, 3, 2), "ATCG")
    assert ci_perm.lut.tolist() == [0, 3, 1, 2]
    assert ci_perm.symbols == "ACGT"
    assert ci_perm.is_identity is False

    ci_id = ChemIdentity("ACGT", DNA4_COMP, "ACGT")
    assert ci_id.is_identity is True

    ci_tgca = ChemIdentity("TGCA", (3, 2, 1, 0), "TGCA")
    assert ci_tgca.is_identity is False
    aud = audit_pbm_probes(
        ["ATTTTATCGATCG", "ATTTTATCGATCG"],
        alphabet="ATCG",
        comp=(1, 0, 3, 2),
        var_start=0,
        var_end=13,
        max_homopolymer=3,
        kmer_sizes=(3,),
        chem_map="ATCG",
    )
    assert aud["chem_T_run_ge4_rate"] == 1.0
    assert aud["chem_C_run_ge4_rate"] == 0.0
    assert aud["chem_gc_frac"] == pytest.approx(4 / 13)

    ci_rename = ChemIdentity("XYZW", (3, 2, 1, 0), "ACGT")
    assert ci_rename.is_identity is False
    aud_r = audit_pbm_probes(
        ["XWWWWXZWYXZWY"],
        alphabet="XYZW",
        comp=(3, 2, 1, 0),
        var_start=0,
        var_end=13,
        max_homopolymer=3,
        kmer_sizes=(3,),
        chem_map="ACGT",
    )
    assert aud_r["chem_T_run_ge4_rate"] == 1.0
    assert aud_r["chem_gc_frac"] == pytest.approx(4 / 13)

    with pytest.raises(ValueError, match="single chemical-base"):
        ChemIdentity("ACGT", DNA4_COMP, {"A": "AA", "C": "C", "G": "G", "T": "T"})


def test_focused_dna_design_enforces_custom_chem_map_with_gc_target():
    import warnings

    dev = _device()
    v4 = np.zeros(4**5, dtype=np.float32)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        probes, cal = design_focused_pbm_probes(
            v4,
            alphabet="ACGT",
            comp=DNA4_COMP,
            n_probes=300,
            var_len=20,
            target_excess_kl_nats=0.0,
            target_gc=0.5,
            max_homopolymer=3,
            clamp_5p="CGC",
            primer_3p="GAG",
            sharpen_sigma_mult=0.0,
            hazard_identity="chemical",
            chem_map="RYRY",
            seed=1,
            device=dev,
        )
    assert not ws, f"Unexpected warnings: {[str(w.message) for w in ws]}"
    assert cal["full_probe_run_violation_rate"] == 0.0
    ry_trans = str.maketrans("ACGT", "RYRY")
    assert max(_max_run(p.translate(ry_trans)) for p in probes) <= 3
    var_gc = float(np.mean([ch in "GC" for p in probes for ch in p[3:23]]))
    assert 0.44 <= var_gc <= 0.56


def test_constrained_design_and_cli_repair_against_primer_3p(tmp_path, capsys):
    primer = "GTCTTGATTCGCTTGACGCTGCTG"
    probes, rep = design_constrained_mod_upbm_probes(
        n_probes=300,
        var_len=25,
        order=5,
        max_homopolymer=3,
        stem_len=6,
        min_loop=3,
        clamp_5p="GCG",
        clamp_3p="GCG",
        primer_3p=primer,
        hazard_identity="chemical",
        max_repair_iters=60,
        return_report=True,
        seed=42,
    )
    assert all(p.endswith(f"GCG{primer}") for p in probes)
    assert rep["symbol_any_violation_rate"] == 0.0
    assert rep["chem_any_violation_rate"] == 0.0
    assert rep["n_probes_violating_after_repair"] == 0

    with pytest.raises(ValueError, match="n_probes"):
        design_constrained_mod_upbm_probes(n_probes=0, var_len=25, order=5)

    out_csv = tmp_path / "uni_primer.csv"
    cli_main(
        [
            "design-universal",
            "--mode",
            "constrained",
            "--order",
            "5",
            "--n-probes",
            "300",
            "--primer-3p",
            primer,
            "--hazard-identity",
            "chemical",
            "--max-repair-iters",
            "60",
            "--out",
            str(out_csv),
        ]
    )
    out = capsys.readouterr().out
    stats = json.loads(out[out.index("{") :])
    assert stats["symbol_any_violation_rate"] == 0.0
    assert stats["chem_any_violation_rate"] == 0.0

    # A hazard wholly inside fixed primer_3p cannot be edited away: warn and do not scramble variable region
    bad_primer = "AAAAACGTCG"
    with pytest.warns(RuntimeWarning, match="still violate"):
        p_bad, r_bad = design_constrained_mod_upbm_probes(
            n_probes=20,
            var_len=16,
            order=4,
            max_homopolymer=3,
            stem_len=6,
            primer_3p=bad_primer,
            return_report=True,
            seed=7,
        )
    assert r_bad["n_probes_violating_before_repair"] == 20
    assert r_bad["n_probes_violating_after_repair"] == 20
    assert all(p.endswith(f"GCG{bad_primer}") for p in p_bad)


def test_viterbi_respects_forbidden_init_and_term_states():
    l, length = 3, 6
    v_vit = np.zeros(4**l, dtype=np.float64)
    # In AGCT encoding A=0, G=1, C=2, T=3: give state AA (0) and suffix TT (15) huge scores
    for b in range(4):
        v_vit[(0 << 2) | b] = 100.0
    for a in range(4):
        v_vit[(a << 4) | 15] = 100.0
    forb_init = np.zeros(4 ** (l - 1), dtype=bool)
    forb_init[0] = True  # AA
    forb_term = np.zeros(4 ** (l - 1), dtype=bool)
    forb_term[15] = True  # TT

    for pure in (True, False):
        _, seq = flat_debruijn_viterbi(
            v_vit,
            length,
            forbidden_init_states=forb_init,
            forbidden_term_states=forb_term,
            pure_v_objective=pure,
            device="cpu",
        )
        assert not seq.startswith("AA"), f"pure={pure} returned {seq}"
        assert not seq.endswith("TT"), f"pure={pure} returned {seq}"


def test_primal_gkm_integer_inputs_and_flanks_use_acgt_order():
    dev = _device()
    seqs, y = _synth_dna(n=320, length=24, seed=13)
    y_bin = (y > 1.5).astype(np.float32)
    arr_acgt = encode_qary_seqs(seqs, alphabet=DNA4_ALPHABET)
    lf_str, rf_str = "CCG", "GTA"
    lf_arr = encode_qary_seqs([lf_str], alphabet=DNA4_ALPHABET)[0]
    rf_arr = encode_qary_seqs([rf_str], alphabet=DNA4_ALPHABET)[0]

    pgm = PrimalGkmModel(l=6, k=4, device=dev)
    pgm.fit_ridge(seqs, y, lam=50.0, left_flank=lf_str, right_flank=rf_str)
    p_str = pgm.predict(seqs[:80], left_flank=lf_str, right_flank=rf_str).cpu().numpy()
    p_np = pgm.predict(arr_acgt[:80], left_flank=lf_arr, right_flank=rf_arr).cpu().numpy()
    p_t = pgm.predict(
        torch.as_tensor(arr_acgt[:80], device=dev),
        left_flank=torch.as_tensor(lf_arr, device=dev),
        right_flank=torch.as_tensor(rf_arr, device=dev),
    ).cpu().numpy()
    assert np.array_equal(p_np, p_str)
    assert np.array_equal(p_t, p_str)
    assert np.array_equal(pgm.predict(arr_acgt[0]).cpu().numpy(), pgm.predict(seqs[0]).cpu().numpy())

    pgm_np = PrimalGkmModel(l=6, k=4, device=dev)
    pgm_np.fit_ridge(arr_acgt, y, lam=50.0, left_flank=lf_arr, right_flank=rf_arr)
    assert np.allclose(pgm_np.predict(seqs[:80], left_flank=lf_str, right_flank=rf_str).cpu().numpy(), p_str, atol=1e-5)

    pgm_log = PrimalGkmModel(l=6, k=4, device=dev)
    info = pgm_log.fit_logistic(arr_acgt[:260], y_bin[:260], lam=10.0, max_iter=30)
    assert np.isfinite(info["loss"])
    acc = float(np.mean((pgm_log.predict(seqs[260:]).cpu().numpy() > 0) == (y_bin[260:] > 0.5)))
    assert acc > 0.90

    oracle = AdditiveLmerOracle(pgm.v, bias=pgm.bias, l=pgm.l, left_flank=lf_arr, right_flank=torch.as_tensor(rf_arr)).to(dev)
    x_oh = seqs_to_acgt_onehot(encode_seqs(seqs[:8], device=dev))
    assert float((oracle(x_oh).squeeze(1) - pgm.predict(seqs[:8], left_flank=lf_str, right_flank=rf_str)).abs().max()) < 1e-5

    with pytest.raises(TypeError):
        pgm.predict(torch.zeros((2, 24), dtype=torch.float32))
    with pytest.raises(TypeError):
        pgm.predict(torch.zeros((2, 24), dtype=torch.bool))
    with pytest.raises(TypeError):
        pgm.predict(torch.zeros((2, 24), dtype=torch.complex64))
    with pytest.raises(ValueError, match="1D or 2D"):
        pgm.predict(torch.zeros((1, 2, 24), dtype=torch.long))
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        pgm.predict(np.full((2, 24), 4, dtype=np.int64))
    with pytest.raises(ValueError, match="len\\(y_bin\\)"):
        pgm_log.fit_logistic(seqs[:20], y_bin[:10])


def test_pwm_baseline_and_kmer_medians_inputs_and_length_checks():
    dev = _device()
    seqs, y = _synth_dna(n=260, length=20, seed=19)
    arr = encode_qary_seqs(seqs, alphabet=DNA4_ALPHABET)
    t_seqs = torch.as_tensor(arr, device=dev)

    pwm = BiophysicalPwmBaseline(q=4, motif_len=7, device=dev)
    pwm.fit(t_seqs, y, n_steps=40, n_restarts=1, seed=3)
    p_str = pwm.predict(seqs[:40]).cpu().numpy()
    p_t = pwm.predict(t_seqs[:40]).cpu().numpy()
    p_np = pwm.predict(arr[:40]).cpu().numpy()
    assert np.array_equal(p_t, p_str)
    assert np.array_equal(p_np, p_str)

    with pytest.raises(TypeError):
        pwm.predict(torch.zeros((2, 20), dtype=torch.float32))
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        pwm.predict(np.full((2, 20), 4, dtype=np.int64))
    with pytest.raises(ValueError, match="y length"):
        pwm.fit(seqs[:50], y[:100], n_steps=5, n_restarts=1)
    with pytest.raises(ValueError, match="motif_len"):
        pwm.fit(["ACGT", "TGCA"], np.array([0.0, 1.0]), n_steps=5, n_restarts=1)
    with pytest.raises(ValueError, match="motif_len"):
        pwm.predict(["ACGT"])
    with pytest.raises(ValueError, match="n_restarts"):
        pwm.fit(seqs[:20], y[:20], n_steps=5, n_restarts=0)
    with pytest.raises(TypeError):
        _as_digit_tensor(torch.zeros((2, 5), dtype=torch.complex64), q=4, alphabet="ACGT", device="cpu")
    with pytest.raises(ValueError, match="1D or 2D"):
        _as_digit_tensor(torch.zeros((2, 2, 5), dtype=torch.long), q=4, alphabet="ACGT", device="cpu")

    # n_steps=0 must not fail on CosineAnnealingLR in either model
    occ = OccupancyGkmModel(q=4, l=6, k=4, device=dev)
    occ.fit(seqs[:40], y[:40], n_steps=0)
    pwm.fit(seqs[:40], y[:40], n_steps=0, n_restarts=1)

    with pytest.raises(ValueError, match="y length"):
        compute_ds_kmer_medians(seqs[:50], y[:100], k=4, target_kmers=["ACGT"])
    with pytest.raises(ValueError, match="y length"):
        compute_ds_kmer_medians(seqs[:50], y[:20], k=4, target_kmers=["ACGT"])
    with pytest.raises(ValueError, match="seq_len"):
        compute_ds_kmer_medians(["ACGT", "TGCA"], np.array([0.0, 1.0]), k=5)


def test_forbidden_mask_junction_with_distal_non_alphabet_linker():
    # Junction bases adjacent to var are CGC (left) and GTCTTGA (right); distal tags must not disable checks
    _, forb_i, forb_t = build_qary_forbidden_mask(
        q=4,
        l=5,
        alphabet=DNA4_ALPHABET,
        comp=DNA4_COMP,
        max_homopolymer=3,
        patterns=["AAGTC"],
        include_rc=True,
        left_flank="5BIO_CGC",
        right_flank="GTCTTGA_3BIO",
    )
    code4 = lambda s: sum("ACGT".index(c) * 4 ** (3 - i) for i, c in enumerate(s))  # noqa: E731
    assert forb_i[code4("CCCA")]  # C + CCC run of 4 across left junction
    assert forb_t[code4("CGAA")]  # AA + GTC forms AAGTC across right junction
    assert not forb_t[code4("CGAT")]


def test_projector_caches_release_tensors_and_handle_in_place_mask_edits():
    kept_np, _ = LT.build_gapped_kmer_masks(l=5, k=3, basis_mode="left_anchored")
    kept_t = torch.as_tensor(kept_np, dtype=torch.int32)
    key = id(kept_t)
    LT._projector_for_shifts(kept_t, 5)
    assert key in LT._SHIFT_PROJECTORS
    del kept_t
    gc.collect()
    assert key not in LT._SHIFT_PROJECTORS

    # Mutating a masks list in-place must reflect immediately in project_qary_gkm_to_lmer
    q, l, k = 4, 4, 2
    masks_a = build_qary_gapped_masks(l, k, basis_mode="full_span")
    masks_b = build_qary_gapped_masks(l, k, basis_mode="left_anchored")
    assert len(masks_a) != len(masks_b)
    rng = np.random.default_rng(3)
    w = torch.as_tensor(rng.normal(size=(len(masks_a), q**k)), dtype=torch.float64)
    v_a = project_qary_gkm_to_lmer(w, masks_a, q=q, l=l, k=k)
    # Replace elements while keeping same list length
    alt = [masks_b[0]] + masks_a[1:]
    if alt[0] == masks_a[0]:
        alt[0] = masks_b[1]
    assert alt[0] != masks_a[0]
    v_alt_ref = project_qary_gkm_to_lmer(w, list(alt), q=q, l=l, k=k)
    masks_a[0] = alt[0]
    v_mut = project_qary_gkm_to_lmer(w, masks_a, q=q, l=l, k=k)
    assert torch.allclose(v_mut, v_alt_ref)
    assert not torch.allclose(v_mut, v_a)


def test_lsgkm_loader_and_additive_lmer_oracle_autograd(tmp_path):
    dev = _device()
    valid_path = tmp_path / "valid.model.txt"
    valid_path.write_text(
        "\n".join(
            [
                "kernel_type gkm",
                "L 5",
                "k 3",
                "d 1",
                "nr_class 2",
                "total_sv 2",
                "rho -0.25",
                "label 1 -1",
                "SV",
                "1.5 ACGTAAC#1",
                "-0.8 TTTTGGGC#2",
            ]
        )
        + "\n",
        encoding="ascii",
    )
    v_cpu, b_cpu, meta = load_lsgkm_model(valid_path, device="cpu")
    assert b_cpu == pytest.approx(0.25) and meta["L"] == 5 and v_cpu.shape == (4**5,)
    v_norm, _, _ = load_lsgkm_model(valid_path, device="cpu", normalize_sv=True)
    assert bool(torch.isfinite(v_norm).all()) and float(v_norm.norm()) > 0.0
    if dev.type == "cuda":
        v_gpu, b_gpu, _ = load_lsgkm_model(valid_path, device=dev)
        assert float((v_gpu.cpu() - v_cpu).abs().max()) < 1e-5
        assert b_gpu == b_cpu

    for bad_kt in ("wgkm", "gkmrbf"):
        bp = tmp_path / f"{bad_kt}.model.txt"
        bp.write_text(f"kernel_type {bad_kt}\nL 5\nk 3\nd 1\nrho 0.0\nSV\n1.0 ACGTA#1\n", encoding="ascii")
        with pytest.raises(ValueError, match="unweighted linear gkm"):
            load_lsgkm_model(bp, device="cpu")

    seqs, y = _synth_dna(n=200, length=18, seed=29)
    pgm = PrimalGkmModel(l=6, k=4, device=dev)
    pgm.fit_ridge(seqs, y, lam=50.0)
    lf, rf = "CGC", "GTA"
    oracle = pgm.to_oracle(left_flank=lf, right_flank=rf).to(dev)
    test_s = seqs[:6]
    x_oh = seqs_to_acgt_onehot(encode_seqs(test_s, device=dev)).detach().requires_grad_(True)
    out = oracle(x_oh)
    ref = pgm.predict(test_s, left_flank=lf, right_flank=rf).unsqueeze(1)
    assert float((out.detach() - ref).abs().max()) < 1e-5
    out.sum().backward()
    grad = x_oh.grad.detach().cpu().numpy()
    for b_i, s in enumerate(test_s[:3]):
        for p in range(0, len(s), 4):
            muts = [s[:p] + ch + s[p + 1 :] for ch in "ACGT"]
            sc_mut = pgm.predict(muts, left_flank=lf, right_flank=rf).cpu().numpy()
            np.testing.assert_allclose(grad[b_i, :, p] - grad[b_i, 0, p], sc_mut - sc_mut[0], atol=1e-4)


def test_markov_background_and_spatial_zone_weights():
    dev = _device()
    seqs, _ = _synth_dna(n=200, length=20, seed=31)
    p0 = fit_markov_background(seqs, l=5, pseudocount=1.0, device=dev)
    assert abs(float(torch.logsumexp(p0.log_p0_init, dim=0).item())) < 1e-10
    assert float(torch.logsumexp(p0.log_p0_trans, dim=-1).abs().max().item()) < 1e-10

    w_cent = build_central_pos_weights(16, l=5, core_bp=6, taper_bp=3, device=dev)
    assert abs(float(w_cent.mean()) - 1.0) < 1e-6
    w_coop = build_cooperative_zone_weights(16, [5, 11], l=5, zone_width_bp=4, taper_bp=2, device=dev)
    assert w_coop.shape == (12, 2)
    assert abs(float(w_coop.sum(dim=1).mean()) - 1.0) < 1e-6

    v_zones = torch.randn((2, 4**5), dtype=torch.float64, device=dev)
    mom = flat_debruijn_moments(v_zones, 16, p0=p0, beta=0.3, pos_weights=w_coop, device=dev)
    assert np.isfinite(mom["log_z"]) and mom["kl_p0_nats"] >= 0.0
    v_sc, v_seq = flat_debruijn_viterbi(v_zones, 16, p0=p0, pos_weights=w_coop, device=dev)
    assert len(v_seq) == 16 and np.isfinite(v_sc)
    samp_t, info = flat_debruijn_boltzmann_sample(
        v_zones, 16, 128, p0=p0, beta=0.3, pos_weights=w_coop, seed=5, device=dev
    )
    assert samp_t.shape == (128, 16) and info["log_z"] == pytest.approx(mom["log_z"], abs=1e-5)

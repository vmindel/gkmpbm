"""Feature tests for gkmpbm 0.3.0: composition control on base-q alphabets, held-out validation,
chip assembly and order export, scanner readers and slide normalisation, and interpretation."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from gkmpbm import (
    AGILENT_FORMATS,
    DNA4_ALPHABET,
    IDT_MOD_CODES,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    PrimalGkmModel,
    QaryPrimalGkmModel,
    assemble_chip,
    audit_pbm_probes,
    calibrate_qary_boltzmann_tilt,
    compute_ds_kmer_medians,
    design_focused_pbm_probes,
    encode_qary_seqs,
    energy_matrix,
    evaluate_pbm_model,
    export_order,
    fit_cv,
    ism,
    kmer_median_table,
    modification_scan,
    normalize_pbm_slide,
    pbm_fit_metrics,
    qary_debruijn_boltzmann_sample,
    read_agilent_fe,
    read_gpr,
    read_scan,
    resolve_mod_symbols,
    reverse_complement_qary_str,
    to_vendor_sequence,
)
from gkmpbm.cli import main as cli_main
from gkmpbm.pbm import qary_debruijn_moments

GC_ROW = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]   # chemical G/C symbols of ACMWGT: C, M, W, G
MOD_ROW = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]  # modified symbols of ACMWGT: M, W


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _synth_dna(n: int = 900, length: int = 24, seed: int = 41) -> tuple[list[str], np.ndarray]:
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


def _synth_mod(n: int = 2400, length: int = 20, seed: int = 53) -> tuple[list[str], np.ndarray]:
    """A reader of top-strand methylation: CTTCMG binds, the unmethylated CTTCCG does not."""
    rng = np.random.default_rng(seed)
    chars = np.array(list(MOD_5MC_ALPHABET))
    seqs, y = [], np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = list(rng.choice(chars, size=length))
        if i % 3 == 0:
            pos = int(rng.integers(0, length - 6 + 1))
            s[pos : pos + 6] = list("CTTCMG")
        elif i % 3 == 1:
            pos = int(rng.integers(0, length - 6 + 1))
            s[pos : pos + 6] = list("CTTCCG")
        seq = "".join(s)
        y[i] = (3.0 if ("CTTCMG" in seq or "CWGAAG" in seq) else 0.0) + float(rng.normal(0.0, 0.2))
        seqs.append(seq)
    return seqs, y


@pytest.fixture(scope="module")
def dna_occ():
    seqs, y = _synth_dna()
    model = OccupancyGkmModel(l=6, k=4, device=_device())
    info = model.fit(seqs, y, n_steps=160, seed=1)
    assert info["train_r"] > 0.9
    return model, seqs, y


@pytest.fixture(scope="module")
def mod_occ():
    seqs, y = _synth_mod()
    model = OccupancyGkmModel(q=6, l=6, k=4, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, device=_device())
    info = model.fit(seqs, y, n_steps=200, seed=1)
    assert info["train_r"] > 0.85
    return model, seqs, y


# =========================================================================== 1. composition control


def test_symbol_bias_moments_match_brute_force():
    rng = np.random.default_rng(0)
    q, l, var_len, beta = 3, 3, 6, 0.8
    v = rng.normal(size=q**l)
    h = rng.normal(scale=0.7, size=q)
    forb = rng.random(q**l) < 0.12
    place = q ** np.arange(l - 1, -1, -1)
    log_w, score, counts = [], [], []
    for s in itertools.product(range(q), repeat=var_len):
        d = np.array(s)
        codes = [int(d[t : t + l] @ place) for t in range(var_len - l + 1)]
        if any(forb[c] for c in codes):
            continue
        sc = float(v[codes].sum())
        log_w.append(beta * sc + float(h[d].sum()) - var_len * math.log(q))
        score.append(sc)
        counts.append(np.bincount(d, minlength=q))
    log_w = np.array(log_w)
    p = np.exp(log_w - log_w.max())
    p /= p.sum()
    mm = qary_debruijn_moments(v, var_len, q, l, forb_lmer=forb, beta=beta, device="cpu", sym_bias=h)
    assert mm["log_z"] == pytest.approx(float(np.log(np.exp(log_w - log_w.max()).sum()) + log_w.max()), abs=1e-9)
    assert mm["mean_score"] == pytest.approx(float(p @ np.array(score)), abs=1e-9)
    np.testing.assert_allclose(mm["sym_counts"].numpy(), p @ np.array(counts), atol=1e-9)

    # without a bias the result is what it was, and the symbol counts add up to the length
    plain = qary_debruijn_moments(v, var_len, q, l, forb_lmer=forb, beta=beta, device="cpu")
    zero = qary_debruijn_moments(v, var_len, q, l, forb_lmer=forb, beta=beta, device="cpu", sym_bias=np.zeros(q))
    assert plain["log_z"] == zero["log_z"] and plain["mean_score"] == zero["mean_score"]
    assert float(plain["sym_counts"].sum()) == pytest.approx(var_len, abs=1e-9)


def test_composition_calibration_solves_gc_and_methylation_with_the_tilt():
    rng = np.random.default_rng(3)
    v6 = rng.normal(size=6**4)
    feats = np.array([GC_ROW, MOD_ROW])
    cal = calibrate_qary_boltzmann_tilt(
        v6, 14, q=6, l=4, target_excess_kl_nats=1.5, device="cpu",
        sym_features=feats, sym_targets=[0.50, 0.15], sym_names=["gc", "mod"],
    )
    assert cal["reached_target"] is True and cal["reached_sym_targets"] is True
    assert cal["excess_kl_nats"] == pytest.approx(1.5, abs=0.01)
    np.testing.assert_allclose(cal["sym_expected"], [0.50, 0.15], atol=1e-3)
    assert cal["composition_kl_nats"] > 0.0 and len(cal["sym_bias"]) == 6

    # an independent pass over the same law reproduces the composition and the KL
    mm = qary_debruijn_moments(v6, 14, 6, 4, beta=cal["beta"], device="cpu", sym_bias=cal["sym_bias"])
    np.testing.assert_allclose(feats @ mm["sym_counts"].numpy() / 14, [0.50, 0.15], atol=1e-3)
    flat = calibrate_qary_boltzmann_tilt(
        v6, 14, q=6, l=4, target_excess_kl_nats=0.0, device="cpu", sym_features=feats, sym_targets=[0.50, 0.15]
    )
    m0 = qary_debruijn_moments(v6, 14, 6, 4, beta=0.0, device="cpu", sym_bias=flat["sym_bias"])
    mu, mu0 = np.array(cal["sym_mu"]), np.array(flat["sym_mu"])
    kl = cal["beta"] * mm["mean_score"] + float((mu - mu0) @ (feats @ mm["sym_counts"].numpy())) - (mm["log_z"] - m0["log_z"])
    assert kl == pytest.approx(cal["excess_kl_nats"], abs=1e-6)
    assert flat["beta"] == 0.0 and flat["excess_kl_nats"] == 0.0

    # the sampler draws from that law
    probes, _ = qary_debruijn_boltzmann_sample(
        v6, 14, 6000, q=6, l=4, alphabet=MOD_5MC_ALPHABET, beta=cal["beta"], seed=1, device="cpu", sym_bias=cal["sym_bias"]
    )
    arr = encode_qary_seqs(probes, alphabet=MOD_5MC_ALPHABET)
    assert float(np.array(GC_ROW)[arr].mean()) == pytest.approx(0.50, abs=0.01)
    assert float(np.array(MOD_ROW)[arr].mean()) == pytest.approx(0.15, abs=0.01)

    # no composition arguments: the original result, with the original keys
    base = calibrate_qary_boltzmann_tilt(v6, 14, q=6, l=4, target_excess_kl_nats=1.5, device="cpu")
    assert set(base) == {"beta", "excess_kl_nats", "mean_score", "log_z", "log_z0", "reached_target"}

    # targets no symbol mix can meet are refused before any solve
    with pytest.raises(ValueError, match="cannot be met"):
        calibrate_qary_boltzmann_tilt(v6, 14, q=6, l=4, device="cpu", sym_features=feats, sym_targets=[0.10, 0.50])
    with pytest.raises(ValueError, match="redundant"):
        calibrate_qary_boltzmann_tilt(v6, 14, q=6, l=4, device="cpu", sym_features=[GC_ROW, GC_ROW], sym_targets=[0.5, 0.5])


def test_focused_design_dials_chemical_gc_and_methylation_density():
    rng = np.random.default_rng(11)
    v6 = rng.normal(size=6**4).astype(np.float32)
    kw = dict(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, n_probes=4000, var_len=20, target_excess_kl_nats=1.0,
              max_homopolymer=3, sharpen_sigma_mult=0.0, device="cpu", seed=3)
    plain, cal0 = design_focused_pbm_probes(v6, **kw)
    aud0 = audit_pbm_probes(plain, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=0, var_end=20, kmer_sizes=(3,))
    assert aud0["chem_gc_frac_var"] > 0.6 and aud0["mod_frac_var"] > 0.28 and aud0["mod_symbols"] == "MW"
    assert "expected_gc" not in cal0 and "mu_mod" not in cal0

    probes, cal = design_focused_pbm_probes(v6, target_gc=0.50, target_mod_frac=0.15, **kw)
    assert cal["reached_target"] is True and cal["reached_composition_targets"] is True
    assert cal["expected_gc"] == pytest.approx(0.50, abs=2e-3) and cal["expected_mod_frac"] == pytest.approx(0.15, abs=2e-3)
    assert cal["excess_kl_nats"] == pytest.approx(1.0, abs=0.02)
    assert cal["realized_gc_frac"] == pytest.approx(0.50, abs=0.012)
    assert cal["realized_mod_frac"] == pytest.approx(0.15, abs=0.012)
    assert cal["mu_gc"] < 0.0 and cal["mu_mod"] < 0.0 and cal["mod_symbols"] == "MW"
    aud = audit_pbm_probes(probes, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=0, var_end=20, kmer_sizes=(3,))
    assert aud["chem_gc_frac_var"] == pytest.approx(cal["realized_gc_frac"], abs=1e-9)
    assert aud["mod_frac_var"] == pytest.approx(cal["realized_mod_frac"], abs=1e-9)

    # only the written strand's 5mC, with flanks: the targets apply to the variable region
    one, cal_m = design_focused_pbm_probes(v6, target_mod_frac=0.10, mod_symbols="M", clamp_5p="GCG", clamp_3p="GCG", **kw)
    arr = encode_qary_seqs([p[3:23] for p in one], alphabet=MOD_5MC_ALPHABET)
    assert float((arr == 2).mean()) == pytest.approx(0.10, abs=0.012) and cal_m["mod_symbols"] == "M"
    assert "expected_gc" not in cal_m

    with pytest.raises(ValueError, match="cannot be met"):
        design_focused_pbm_probes(v6, target_gc=0.10, target_mod_frac=0.50, **kw)
    with pytest.raises(ValueError, match="target_mod_frac"):
        design_focused_pbm_probes(v6, target_mod_frac=1.0, **kw)
    with pytest.raises(ValueError, match="modified"):
        design_focused_pbm_probes(rng.normal(size=4**4).astype(np.float32), alphabet=DNA4_ALPHABET, n_probes=10,
                                  var_len=12, target_mod_frac=0.1, device="cpu")
    assert resolve_mod_symbols(MOD_5MC_ALPHABET, MOD_5MC_COMP) == "MW"
    assert resolve_mod_symbols(DNA4_ALPHABET, (3, 2, 1, 0)) == ""
    assert resolve_mod_symbols("ACGTYZ", (3, 2, 1, 0, 5, 4), chem_map="ACGTAT") == "YZ"


# =========================================================================== 2. held-out validation


def test_fit_metrics_on_known_answers():
    y = np.arange(200, dtype=np.float64)
    assert pbm_fit_metrics(y, y)["top_precision"] == 1.0 and pbm_fit_metrics(y, y)["r"] == pytest.approx(1.0)
    worst = pbm_fit_metrics(y, -y)
    assert worst["top_precision"] == 0.0 and worst["rho"] == pytest.approx(-1.0) and worst["top_frac"] == 0.01
    half = pbm_fit_metrics(y, np.r_[y[:198], [0.0, 500.0]], top_frac=0.01)  # top 2 predicted: 199 and 197
    assert half["top_precision"] == 0.5

    rng = np.random.default_rng(2)
    seqs = ["".join(rng.choice(list("ACGT"), size=12)) for _ in range(300)]
    obs = rng.normal(size=300)
    tab = kmer_median_table(seqs, obs, obs * 2.0, k=3, min_count=1)
    codes, meds, counts = compute_ds_kmer_medians(seqs, obs, k=3)   # independent implementation
    place = 4 ** np.arange(2, -1, -1)
    by_code = {int(encode_qary_seqs([k], alphabet="ACGT")[0] @ place): i for i, k in enumerate(tab["kmer"])}
    for c, m, n in zip(codes, meds, counts):
        if n > 0:
            row = tab.iloc[by_code[int(c)]]
            assert row["median_obs"] == pytest.approx(m) and row["n_probes"] == n
            assert row["median_pred"] == pytest.approx(2.0 * m)
    full = pbm_fit_metrics(obs, obs * 2.0, seqs=seqs, kmer_k=3)
    assert full["kmer_median_r"] == pytest.approx(1.0) and full["n_kmers"] == int((tab["n_probes"] >= 5).sum())


def test_fit_with_val_frac_reports_held_out_metrics_and_keeps_replicates_together():
    seqs, y = _synth_dna(n=900)
    model = OccupancyGkmModel(l=6, k=4, device=_device())
    info = model.fit(seqs, y, n_steps=120, val_frac=0.25, val_seed=1)
    for key in ("val_r", "val_rho", "val_top_precision", "val_mse", "val_kmer_median_r", "val_kmer_median_rho",
                "train_r", "n_train", "n_val", "kmer_k"):
        assert key in info, key
    assert info["n_train"] + info["n_val"] == 900 and 200 <= info["n_val"] <= 250
    assert info["val_r"] > 0.7 and info["train_r"] >= info["val_r"] - 0.05

    lin = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), device=_device())
    assert lin.fit_ridge(seqs, y, lam=10.0, val_frac=0.2)["val_r"] > 0.7

    # replicate spots: both copies of a sequence end on the same side of the split, in every fold
    seqs2, y2 = seqs + seqs, np.r_[y, y + 0.05]
    cv = fit_cv(lin, seqs2, y2, lam=10.0, n_folds=4, seed=3, return_predictions=True)
    assert sorted(cv["val_index"].tolist()) == list(range(1800))
    assert cv["split"]["n_distinct_sequences"] == len(set(seqs))
    held = set(cv["val_index"][: cv["split"]["n_val"]].tolist())   # the first fold's held-out probes
    assert all(((i in held) == ((i + 900) in held)) for i in range(900))
    assert "val_r_sd" in cv and cv["split"]["mode"] == "kfold"


def test_fit_cv_picks_the_penalty_on_held_out_probes_and_refits():
    seqs, y = _synth_dna(n=900)
    lin = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), device=_device())
    cv = fit_cv(lin, seqs, y, lam=[1.0, 30.0, 1e7], val_frac=0.25, seed=5, select_by="mse", return_predictions=True)
    assert [row["lam"] for row in cv["path"]] == [1.0, 30.0, 1e7] and cv["best_lam"] in (1.0, 30.0)
    by_lam = {row["lam"]: row for row in cv["path"]}
    assert by_lam[1e7]["val_mse"] > by_lam[cv["best_lam"]]["val_mse"]      # the over-shrunk model loses
    assert cv["val_mse"] == by_lam[cv["best_lam"]]["val_mse"] and cv["refit"] is True
    assert cv["overfit_gap"] == pytest.approx(cv["train_r"] - cv["val_r"])
    # refitted on everything: same as fitting all probes with the chosen penalty
    ref = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), device=_device())
    ref.fit_ridge(seqs, y, lam=cv["best_lam"])
    torch.testing.assert_close(lin.predict(seqs[:50]), ref.predict(seqs[:50]), atol=1e-4, rtol=1e-4)

    # refit=False keeps the training-part model: it reproduces the held-out predictions
    kept = fit_cv(lin, seqs, y, lam=[1e7, 30.0], val_frac=0.25, seed=5, refit=False, select_by="mse",
                  return_predictions=True)
    assert kept["best_lam"] == 30.0 and kept["refit"] is False
    again = lin.predict([seqs[int(i)] for i in kept["val_index"]]).cpu().numpy()
    np.testing.assert_allclose(again, kept["val_pred"], atol=1e-4)
    assert len(kept["val_index"]) == kept["split"]["n_val"] == len(kept["val_y"])

    # the occupancy model, "auto" grid cut short for the test, with a response transform
    occ = OccupancyGkmModel(l=6, k=4, device=_device())
    y_pos = np.exp(y.astype(np.float64))
    res = fit_cv(occ, seqs, y_pos, lam=[50.0, 800.0], val_frac=0.25, n_steps=60, y_transform="log")
    assert res["best_lam"] in (50.0, 800.0) and "val_r_raw" in res and res["final_fit"]["y_transform"] == "log"
    assert "r_raw" in evaluate_pbm_model(occ, seqs, y_pos)

    # the other model types go through the same door
    dna = PrimalGkmModel(l=6, k=4, device=_device())
    assert fit_cv(dna, seqs, y, lam=[10.0, 1e3], n_folds=3)["val_r"] > 0.7
    pwm = BiophysicalPwmBaseline(motif_len=7, device=_device())
    assert fit_cv(pwm, seqs, y, lam=None, val_frac=0.3, n_steps=60, n_restarts=1)["best_lam"] is None

    with pytest.raises(ValueError, match="select_by"):
        fit_cv(lin, seqs, y, lam=1.0, select_by="accuracy")
    with pytest.raises(ValueError, match="n_folds"):
        fit_cv(lin, seqs, y, lam=1.0, n_folds=3, refit=False)
    with pytest.raises(ValueError, match="lam"):
        fit_cv(pwm, seqs, y, lam=5.0)
    with pytest.raises(ValueError, match="val_frac"):
        fit_cv(lin, seqs, y, lam=1.0, val_frac=1.5)


def test_cli_fit_validation_flags(tmp_path, capsys):
    seqs, y = _synth_dna(n=600)
    csv = tmp_path / "pbm.csv"
    pd.DataFrame({"seq": seqs, "y": y}).to_csv(csv, index=False)
    base = ["fit", "--csv", str(csv), "--l", "6", "--k", "4", "--top-lmers", "0", "--device", "cpu"]

    def cv_block(text: str) -> dict:
        block = text[text.index("{") : text.index("Fit complete")]
        return json.loads(block[: block.rindex("}") + 1])

    cli_main([*base, "--steps", "40", "--val-frac", "0.2"])
    cv = cv_block(capsys.readouterr().out)
    assert cv["split"]["mode"] == "holdout" and cv["val_r"] > 0.5 and cv["best_lam"] == 200.0 and "val_top_precision" in cv

    model_pt = tmp_path / "lin.pt"
    cli_main([*base, "--linear", "--lam", "auto", "--cv-folds", "3", "--save-model", str(model_pt)])
    cv = cv_block(capsys.readouterr().out)
    assert cv["split"]["mode"] == "kfold" and len(cv["path"]) == 7 and model_pt.exists()

    cli_main([*base, "--linear", "--lam-grid", "1,100", "--select-by", "rho", "--no-refit"])
    out = capsys.readouterr().out
    assert '"select_by": "rho"' in out and '"refit": false' in out
    with pytest.raises(ValueError, match="either"):
        cli_main([*base, "--val-frac", "0.2", "--cv-folds", "3"])

    pytest.importorskip("matplotlib")
    for extra, fig in ((["--val-frac", "0.25"], "held.png"), ([], "train.png")):
        cli_main([*base, "--linear", "--lam", "30", *extra, "--diagnostics-plot", str(tmp_path / fig)])
        assert (tmp_path / fig).stat().st_size > 5000
        assert "Wrote diagnostics figure" in capsys.readouterr().out


# =========================================================================== 3. chip assembly & order export

LEFT, PRIMER = "GCG", "GTCTGTGTTCCGTTGTCCGTGCTG"   # 3 + 33 + 24 = 60 nt probes


def _library(n: int, seed: int = 0, alphabet: str = DNA4_ALPHABET, var_len: int = 33, left: str = LEFT,
             right: str = PRIMER) -> list[str]:
    rng = np.random.default_rng(seed)
    out: set[str] = set()
    while len(out) < n:
        var = "".join(rng.choice(list(alphabet), size=var_len))
        if not any(ch * 4 in var for ch in alphabet):
            out.add(f"{left}{var}{right}")
    return sorted(out)


def test_assemble_chip_fills_an_agilent_8x15k_exactly():
    lib = _library(3000)
    chip, info = assemble_chip(lib, chip_format="8x15k", n_replicates=4, positive_sites=["TGACTCA"], seed=7)
    cap = AGILENT_FORMATS["8x15K"]["user_features"]
    assert len(chip) == cap == info["n_features"] == 15208 and info["n_unused_features"] == 0
    assert info["chip_format"] == "8x15K" and info["total_features"] == 15744 and info["arrays_per_slide"] == 8
    assert (info["var_start"], info["var_end"], info["probe_len"]) == (3, 36, 60)
    assert chip["probe_id"].is_unique and info["max_probe_id_len"] <= 15
    assert list(chip["feature"]) == list(range(1, cap + 1))
    assert set(chip["role"]) == {"library", "negative", "positive"}

    lib_rows = chip[chip["role"] == "library"]
    copies = lib_rows.groupby("seq").size()
    assert set(copies.index) == set(lib) and copies.min() == 4 == info["library_copies_min"]
    assert copies.max() == info["library_copies_max"] <= 5
    assert info["n_fill_features"] == cap - 3000 * 4 - (info["n_negative"] + info["n_positive"]) * info["control_replicates"]
    assert info["n_negative"] == 152 and info["n_positive"] == 10 and info["control_replicates"] == 4

    neg = chip[chip["role"] == "negative"]["seq"].unique()
    pos = chip[chip["role"] == "positive"]
    assert all(s[:3] == LEFT and s[36:] == PRIMER and len(s) == 60 for s in list(neg) + list(pos["seq"]))
    assert not any("TGACTCA" in s[3:36] or "TGAGTCA" in s[3:36] for s in neg)
    assert not any(b * 4 in s[3:36] for s in neg for b in "ACGT")
    fwd = pos[pos["source"].str.contains("fwd")]
    assert all("TGACTCA" in s[3:36] for s in fwd["seq"])
    offs = sorted({int(src.split("@")[1]) for src in fwd["source"]})
    assert offs == [0, 6, 13, 20, 26] and all(s[3 + o : 3 + o + 7] == "TGACTCA" for s, o in
                                               ((r.seq, int(r.source.split("@")[1])) for r in fwd.itertuples()))
    assert all("TGAGTCA" in s[3:36] for s in pos[pos["source"].str.contains("rev")]["seq"])
    assert (chip.groupby("base_id")["seq"].nunique() == 1).all()

    # the order is shuffled, and the same seed gives the same chip
    first = chip["role"].iloc[:3000]
    assert first.nunique() > 1 and not chip["base_id"].iloc[:50].is_monotonic_increasing
    again, _ = assemble_chip(lib, chip_format="8x15K", n_replicates=4, positive_sites=["TGACTCA"], seed=7)
    pd.testing.assert_frame_equal(chip, again)


def test_assemble_chip_options_and_refusals():
    lib = _library(200, seed=1)
    with pytest.raises(ValueError, match="do not fit"):
        assemble_chip(lib, n_features=700, n_replicates=4)
    with pytest.raises(ValueError, match="Controls do not fit"):
        assemble_chip(lib, n_features=810, n_replicates=4, n_negative=10)
    with pytest.warns(RuntimeWarning, match="cut from"):
        chip, info = assemble_chip(lib, n_features=810, n_replicates=4)       # auto controls shrink to fit
    assert info["n_negative"] == 2 and len(chip) == 810
    with pytest.raises(ValueError, match="Unknown chip_format"):
        assemble_chip(lib, chip_format="8x16K")

    # no fixed size: replicates and controls only; fill='none' leaves features unused
    chip, info = assemble_chip(lib, n_replicates=2, n_negative=5, control_replicates=3)
    assert len(chip) == 200 * 2 + 5 * 3 and info["n_features_available"] is None and info["n_fill_features"] == 0
    chip, info = assemble_chip(lib, n_features=1000, n_replicates=2, n_negative=5, fill="none")
    assert len(chip) == 420 and info["n_unused_features"] == 580
    chip, info = assemble_chip(lib, n_features=1000, n_replicates=2, n_negative=5, fill="negative")
    assert len(chip) == 1000 and (chip["role"] == "negative").sum() == 600 and info["library_copies_max"] == 2

    # blocked layout: replicate r of every probe sits in the r-th block
    chip, _ = assemble_chip(lib, n_replicates=3, n_negative=0, layout="blocked", seed=2)
    assert len(chip) == 600
    for r in (1, 2, 3):
        block = chip.iloc[(r - 1) * 200 : r * 200]
        assert (block["replicate"] == r).all() and block["base_id"].nunique() == 200
    assert chip.iloc[:200]["base_id"].tolist() != chip.iloc[200:400]["base_id"].tolist()

    # your own controls, as full probes or as variable regions; table input keeps its IDs
    table = pd.DataFrame({"id": [f"tf{i}" for i in range(200)], "seq": lib})
    own_neg = ["ACGTACGTACGTACGTACGTACGTACGTACGTA", LEFT + "T" + "ACGT" * 8 + PRIMER]
    chip, info = assemble_chip(table, n_negative=0, negative_controls=own_neg, positive_controls=[own_neg[0][::-1]],
                               control_replicates=2)
    assert info["n_negative"] == 2 and info["n_positive"] == 1 and len(chip) == 200 + 6
    assert set(chip[chip["role"] == "library"]["source"]) == set(table["id"])
    assert f"{LEFT}{own_neg[0]}{PRIMER}" in set(chip["seq"])
    with pytest.raises(ValueError, match="length"):
        assemble_chip(lib, negative_controls=["ACGT"])
    with pytest.raises(ValueError, match="does not fit"):
        assemble_chip(lib, n_negative=0, positive_sites=["A" * 40])

    # a pilot model ranks the negatives and supplies the positive site
    seqs, y = _synth_dna(n=600)
    model = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), device=_device())
    model.fit_ridge(seqs, y, lam=10.0)
    lib24 = _library(100, seed=4, var_len=24, left="", right="")
    lib24 = [f"GC{s}GC" for s in lib24]
    chip, info = assemble_chip(lib24, n_negative=20, model=model, positive_positions=3, seed=1)
    top = model.top_lmers(1)["lmer"].iloc[0]
    assert info["positive_sites"] == [top] and (chip["source"] == "model-ranked background").sum() == 20 * 4
    neg_pred = model.predict(sorted(set(chip[chip["role"] == "negative"]["seq"]))).cpu().numpy()
    assert neg_pred.mean() < model.predict(lib24).cpu().numpy().mean()


def test_export_order_agilent_rules(tmp_path):
    lib = _library(300, seed=2)
    chip, _ = assemble_chip(lib, n_features=1500, n_replicates=4, positive_sites=["TGACTCA"])
    out = tmp_path / "order.txt"
    res = export_order(chip, out, vendor="agilent")
    got = pd.read_csv(out, sep="\t")
    assert list(got.columns) == ["ProbeID", "Sequence"] and len(got) == 1500 == res["n_rows"]
    assert got["ProbeID"].is_unique and got["ProbeID"].str.len().max() <= 15
    assert got["Sequence"].str.fullmatch("[ACGT]{60}").all() and res["files"] == [str(out)]
    assert got["ProbeID"].tolist() == chip["probe_id"].tolist() and res["deduplicated"] is False
    assert '"' not in out.read_text()

    parts = export_order(chip, tmp_path / "split.txt", vendor="agilent", max_rows_per_file=400)
    assert [p.rsplit("_", 1)[1] for p in parts["files"]] == ["part1.txt", "part2.txt", "part3.txt", "part4.txt"]
    assert sum(len(pd.read_csv(p, sep="\t")) for p in parts["files"]) == 1500

    with pytest.raises(ValueError, match="20-60"):
        export_order([s + "A" for s in lib], tmp_path / "x.txt", vendor="agilent")
    long_ids, _ = assemble_chip(lib, n_negative=0, id_prefix="mytranscriptionfactor")
    with pytest.raises(ValueError, match="15 characters"):
        export_order(long_ids, tmp_path / "x.txt", vendor="agilent")
    with pytest.raises(ValueError, match="single-stranded"):
        export_order(chip, tmp_path / "x.txt", vendor="agilent", strands="both")

    # modified alphabets cannot be synthesised in situ: refused, or projected on request
    mod = ["GCGAMGTACWTAGCATCGATCG", "GCGACGTACGTAGCATCGATCG", "GCGAMGTAMWTAGCATCGATCG"]
    with pytest.raises(ValueError, match="unmodified"):
        export_order(mod, tmp_path / "x.txt", vendor="agilent", alphabet=MOD_5MC_ALPHABET)
    proj = export_order(mod, tmp_path / "proj.txt", vendor="agilent", alphabet=MOD_5MC_ALPHABET, project_modified=True,
                        dedupe=False)
    assert pd.read_csv(tmp_path / "proj.txt", sep="\t")["Sequence"].tolist() == [
        "GCGACGTACGTAGCATCGATCG", "GCGACGTACGTAGCATCGATCG", "GCGACGTACGTAGCATCGATCG"]
    assert proj["n_collapsed_by_projection"] == 2 and "after synthesis" in proj["notes"][0]


def test_export_order_idt_modification_codes_and_strands(tmp_path):
    codes = {"M": IDT_MOD_CODES["5mC"], "W": "G"}
    assert to_vendor_sequence("AMGW", codes) == "A/iMe-dC/GG"
    assert to_vendor_sequence("MGAM", codes) == "/5Me-dC/GA/3Me-dC/"
    assert IDT_MOD_CODES["5mC"] == ("/5Me-dC/", "/iMe-dC/", "/3Me-dC/")

    probes = ["AMGTACGT", "ACWTACGT", "AMWTACGT", "AMGTACGT"]   # top-, bottom-, fully methylated CpG; one duplicate
    top = tmp_path / "top.tsv"
    with pytest.warns(RuntimeWarning, match="complementary strand"):
        res = export_order(probes, top, vendor="idt", alphabet=MOD_5MC_ALPHABET)
    got = pd.read_csv(top, sep="\t")
    assert list(got.columns) == ["Name", "Sequence"] and res["deduplicated"] is True and len(got) == 2
    assert got["Sequence"].tolist() == ["A/iMe-dC/GTACGT", "ACGTACGT"]
    assert res["n_sequences"] == 2 and res["n_collapsed_by_top_strand"] == 1
    assert res["n_modified_bases"] == 1 and res["max_modified_per_oligo"] == 1

    # dedupe=False retains all rows while reporting the exact number of unique physical vendor oligos
    top_all = tmp_path / "top_all.tsv"
    with pytest.warns(RuntimeWarning, match="complementary strand"):
        res_all = export_order(probes, top_all, vendor="idt", alphabet=MOD_5MC_ALPHABET, dedupe=False)
    assert res_all["n_rows"] == 4 and res_all["n_sequences"] == 2 and res_all["n_collapsed_by_top_strand"] == 1

    both = tmp_path / "both.tsv"
    res = export_order(probes, both, vendor="idt", alphabet=MOD_5MC_ALPHABET, strands="both", scale="25nm",
                       purification="STD")
    got = pd.read_csv(both, sep="\t")
    assert list(got.columns) == ["Name", "Sequence", "Scale", "Purification"] and len(got) == 6
    assert got["Name"].tolist()[:2] == ["probe_1_t", "probe_1_b"]
    # the bottom strand carries the methyl that W stands for on the top strand
    assert got["Sequence"].tolist() == [
        "A/iMe-dC/GTACGT", "ACGTACGT",            # AMGT... : top methylated, bottom plain
        "ACGTACGT", "ACGTA/iMe-dC/GT",            # ACWT... : top plain, bottom methylated
        "A/iMe-dC/GTACGT", "ACGTA/iMe-dC/GT",     # AMWT... : both
    ]
    assert reverse_complement_qary_str("ACWTACGT", MOD_5MC_ALPHABET, MOD_5MC_COMP) == "ACGTAMGT"

    hp = tmp_path / "hp.tsv"
    res = export_order(probes[:1], hp, vendor="idt", alphabet=MOD_5MC_ALPHABET, strands="hairpin", hairpin_loop="GAAA")
    assert pd.read_csv(hp, sep="\t")["Sequence"].tolist() == ["A/iMe-dC/GTACGTGAAAACGTACGT"]
    assert res["max_len"] == 8 + 4 + 8

    # other modified alphabets need their codes spelled out
    alpha8, comp8 = "ACMHJWGT", (7, 6, 5, 4, 3, 2, 1, 0)
    with pytest.raises(ValueError, match="mod_codes"):
        export_order(["ACHGTACG"], tmp_path / "x.tsv", vendor="idt", alphabet=alpha8, comp=comp8)
    export_order(["AHGTACGM"], tmp_path / "h.tsv", vendor="idt", alphabet=alpha8, comp=comp8,
                 mod_codes={"M": IDT_MOD_CODES["5mC"], "H": IDT_MOD_CODES["5hmC"], "J": "G", "W": "G"})
    assert pd.read_csv(tmp_path / "h.tsv", sep="\t")["Sequence"].tolist() == ["A/i5HydMe-dC/GTACG/3Me-dC/"]

    # plain pool and generic tables
    lib = _library(50, seed=3)
    chip, _ = assemble_chip(lib, n_replicates=3, n_negative=4)
    res = export_order(chip, tmp_path / "pool.csv", vendor="pool")
    pool = pd.read_csv(tmp_path / "pool.csv")
    assert list(pool.columns) == ["name", "sequence"] and len(pool) == 54 == res["n_sequences"] and pool["name"].is_unique
    export_order(chip, tmp_path / "all.csv", vendor="generic")
    assert {"probe_id", "role", "replicate", "order_sequence"} <= set(pd.read_csv(tmp_path / "all.csv").columns)
    with pytest.raises(ValueError, match="vendor"):
        export_order(chip, tmp_path / "x.csv", vendor="acme")


def test_cli_export_order(tmp_path, capsys):
    lib = _library(400, seed=5)
    probes_csv = tmp_path / "probes.csv"
    pd.DataFrame({"probe_id": [f"focused_{i:06d}" for i in range(400)], "seq": lib}).to_csv(probes_csv, index=False)
    order, chip_csv = tmp_path / "order.txt", tmp_path / "chip.csv"
    cli_main(["export-order", "--input", str(probes_csv), "--out", str(order), "--out-chip", str(chip_csv),
              "--n-features", "2000", "--replicates", "4", "--positive-site", "TGACTCA", "--seed", "1"])
    printed = capsys.readouterr().out
    info = json.loads(printed[printed.index("{") :])
    assert info["chip"]["n_features"] == 2000 and info["order"]["vendor"] == "agilent" and info["chip"]["n_negative"] == 20
    assert len(pd.read_csv(order, sep="\t")) == 2000
    chip = pd.read_csv(chip_csv)
    assert {"probe_id", "base_id", "seq", "role", "source", "replicate"} <= set(chip.columns)
    assert set(chip[chip["role"] == "library"]["source"]) == {f"focused_{i:06d}" for i in range(400)}

    # a plain list for chemically synthesised hairpins: no controls unless asked for
    lines = tmp_path / "mod.txt"
    lines.write_text("AMGTACGTAC\nACWTACGTAC\n")
    cli_main(["export-order", "--input", str(lines), "--out", str(tmp_path / "idt.tsv"), "--vendor", "idt",
              "--alphabet", MOD_5MC_ALPHABET, "--strands", "hairpin", "--hairpin-loop", "TTTT"])
    got = pd.read_csv(tmp_path / "idt.tsv", sep="\t")
    assert got["Sequence"].tolist() == ["A/iMe-dC/GTACGTACTTTTGTACGTACGT", "ACGTACGTACTTTTGTACGTA/iMe-dC/GT"]


# =========================================================================== 4. scanner readers & normalisation


def _simulated_slide(seed: int = 0):
    """A 30 x 24 array with a known signal per sequence, uneven DNA per spot, a spatial gradient and bad spots."""
    rng = np.random.default_rng(seed)
    lib = _library(150, seed=seed + 10)
    chip, _ = assemble_chip(lib, n_features=720, n_replicates=4, n_negative=10, positive_sites=["TGACTCA"], seed=1)
    n = len(chip)
    uniq = sorted(set(chip["seq"]))
    truth = dict(zip(uniq, np.exp(rng.normal(6.0, 0.6, size=len(uniq)))))
    n_a = np.array([sum(d == 0 for d in (c // 16, (c // 4) % 4, c % 4)) for c in range(64)])
    w3 = 2.0 + 30.0 * n_a + rng.uniform(0.0, 5.0, size=64)   # Cy3-dUTP goes in opposite every template A
    digits = encode_qary_seqs(chip["seq"].tolist(), alphabet="ACGT").astype(np.int64)
    tri = digits[:, :-2] * 16 + digits[:, 1:-1] * 4 + digits[:, 2:]
    cy3_expected = w3[tri].sum(axis=1)
    row = np.arange(n) // 24 + 1
    col = np.arange(n) % 24 + 1
    dna_amount = np.exp(rng.normal(0.0, 0.25, size=n))
    low_dna = rng.choice(n, size=6, replace=False)
    dna_amount[low_dna] = 0.2
    gradient = 1.0 + 1.5 * row / 30.0
    s_true = np.array([truth[s] for s in chip["seq"]])
    protein = 100.0 + s_true * dna_amount * gradient * np.exp(rng.normal(0.0, 0.03, size=n))
    cy3 = 80.0 + cy3_expected * dna_amount * np.exp(rng.normal(0.0, 0.02, size=n))
    flags = np.zeros(n, dtype=int)
    junk = rng.choice(np.setdiff1d(np.arange(n), low_dna), size=8, replace=False)
    flags[junk] = -100
    protein[junk] = 60000.0
    table = pd.DataFrame(
        {
            "Block": 1, "Column": col, "Row": row, "Name": chip["probe_id"], "ID": chip["probe_id"],
            "X": col * 30, "Y": row * 30, "Dia.": 20,
            "F635 Median": np.round(protein, 1), "B635 Median": 100.0, "F635 % Sat.": 0,
            "F532 Median": np.round(cy3, 1), "B532 Median": 80.0, "F532 % Sat.": 0, "Flags": flags,
        }
    )
    return chip, table, truth, {"low_dna": low_dna, "junk": junk, "row": row, "col": col, "protein": protein, "cy3": cy3}


def _write_gpr(path, table: pd.DataFrame, wavelengths=(635, 532)) -> None:
    header = ['"Type=GenePix Results 3"', '"DateTime=2026/01/15 10:00:00"',
              '"Wavelengths=' + "\t".join(str(w) for w in wavelengths) + '"', '"Scanner=GenePix 4400 [1234]"']
    with open(path, "w", encoding="latin-1") as fh:
        fh.write("ATF\t1.0\n")
        fh.write(f"{len(header)}\t{table.shape[1]}\n")
        fh.write("\n".join(header) + "\n")
        fh.write("\t".join(f'"{c}"' for c in table.columns) + "\n")
        for rec in table.itertuples(index=False):
            fh.write("\t".join(f'"{v}"' if isinstance(v, str) else str(v) for v in rec) + "\n")


def _log_r(table: pd.DataFrame, truth: dict[str, float]) -> float:
    ok = table["y"] > 0
    return float(np.corrcoef(np.log(table.loc[ok, "y"]), np.log([truth[s] for s in table.loc[ok, "seq"]]))[0, 1])


def test_read_gpr_and_normalise_a_slide(tmp_path):
    chip, raw, truth, meta = _simulated_slide()
    gpr = tmp_path / "protein.gpr"
    _write_gpr(gpr, raw)
    scan = read_gpr(gpr)
    assert len(scan) == 720 and scan.attrs["wavelengths"] == [635, 532] and scan.attrs["format"] == "gpr"
    assert scan.attrs["header"]["Type"] == "GenePix Results 3" and list(scan.columns) == list(raw.columns)
    np.testing.assert_allclose(scan["F635 Median"], raw["F635 Median"])
    assert read_scan(gpr).equals(scan)

    table, info = normalize_pbm_slide(scan, probe_map=chip)
    assert list(table.columns[:4]) == ["seq", "y", "n_spots", "y_sd"] and {"role", "base_id"} <= set(table.columns)
    assert info["signal_column"] == "F635 Median" and info["background_column"] == "B635 Median"
    assert info["dna_column"] == "F532 Median" and info["dna_method"] == "regression" and info["detrend"] == "ratio"
    assert info["n_flagged"] == 8 and info["n_dna_outliers"] >= 6 and info["n_unmapped"] == 0
    assert info["dna_regression_r2"]["1"] > 0.15 and info["n_sequences"] == len(table) == 170
    assert info["n_spots_used"] == int(table["n_spots"].sum()) <= 720 - 8 - 6

    naive, _ = normalize_pbm_slide(scan, probe_map=chip, dna_method="none", detrend=None)
    assert _log_r(table, truth) > 0.985 and _log_r(table, truth) > _log_r(naive, truth) + 0.01

    # each correction removes its own artefact, spot by spot
    s_true = np.array([truth[s] for s in chip["seq"]])
    gradient = 1.0 + 1.5 * meta["row"] / 30.0

    def spread(**kw) -> tuple[float, float]:
        ft, _ = normalize_pbm_slide(scan, probe_map=chip, aggregate=None, **kw)
        ok = ft["kept"].to_numpy() & (ft["y"].to_numpy() > 0)
        log_y = np.log(ft["y"].to_numpy()[ok])
        return float(np.std(log_y - np.log(s_true[ok] * gradient[ok]))), float(np.std(log_y - np.log(s_true[ok])))

    sd_raw_local, _ = spread(dna_method="none", detrend=None, dna_ratio_range=None)
    sd_dna_local, sd_dna_global = spread(detrend=None)
    _, sd_full_global = spread()
    assert sd_dna_local < 0.6 * sd_raw_local        # uneven DNA per spot is divided out
    assert sd_full_global < 0.6 * sd_dna_global     # the gradient across the slide is divided out

    # per-feature view: flagged and DNA-poor spots are the ones left out
    feat, _ = normalize_pbm_slide(scan, probe_map=chip, aggregate=None)
    assert len(feat) == 720 and {"probe_id", "seq", "row", "col", "signal", "dna", "dna_expected", "dna_ratio", "y",
                                  "flagged", "kept"} <= set(feat.columns)
    assert not feat.loc[meta["junk"], "kept"].any() and not feat.loc[meta["low_dna"], "kept"].any()
    assert feat.loc[meta["junk"], "flagged"].all() and feat["kept"].sum() == info["n_spots_used"]
    np.testing.assert_allclose(feat["signal"], raw["F635 Median"] - 100.0)
    kept = feat[feat["kept"]]
    assert kept["dna_ratio"].between(0.5, 2.0).all() and np.isfinite(kept["y"]).all()
    np.testing.assert_allclose(feat.loc[meta["low_dna"], "dna_ratio"], 0.2, rtol=0.25)

    # the simple ratio needs no sequences; the regression does
    by_id, info_id = normalize_pbm_slide(scan, dna_method="ratio", dna_ratio_range=None)
    assert by_id.columns[0] == "probe_id" and len(by_id) == 712 and info_id["dna_method"] == "ratio"
    with pytest.raises(ValueError, match="sequences"):
        normalize_pbm_slide(scan, dna_method="regression")
    with pytest.raises(ValueError, match="odd"):
        normalize_pbm_slide(scan, probe_map=chip, detrend_window=14)
    with pytest.raises(ValueError, match="Block 3"):
        normalize_pbm_slide(scan, probe_map=chip, block=3)

    # the DNA channel scanned into its own file, rows in another order
    _write_gpr(tmp_path / "p_only.gpr", raw.drop(columns=["F532 Median", "B532 Median", "F532 % Sat."]), wavelengths=(635,))
    dna_raw = raw.drop(columns=["F635 Median", "B635 Median", "F635 % Sat."]).sample(frac=1.0, random_state=1)
    dna_raw = dna_raw.assign(Flags=0)
    _write_gpr(tmp_path / "cy3.gpr", dna_raw, wavelengths=(532,))
    p_only, cy3 = read_gpr(tmp_path / "p_only.gpr"), read_gpr(tmp_path / "cy3.gpr")
    two, info_two = normalize_pbm_slide(p_only, dna_scan=cy3, probe_map=chip)
    assert info_two["dna_column"] == "dna_scan:F532 Median"
    pd.testing.assert_frame_equal(two, table)
    no_dna, info_no = normalize_pbm_slide(p_only, probe_map=chip)
    assert info_no["dna_method"] == "none" and info_no["dna_column"] is None
    with pytest.raises(ValueError, match="DNA channel"):
        normalize_pbm_slide(p_only, probe_map=chip, dna_method="ratio")

    # saturated spots are kept and announced, or dropped on request
    sat = raw.copy()
    sat.loc[[3, 4], "F635 Median"] = 65535.0
    _write_gpr(tmp_path / "sat.gpr", sat)
    with pytest.warns(RuntimeWarning, match="saturated"):
        _, info_sat = normalize_pbm_slide(read_gpr(tmp_path / "sat.gpr"), probe_map=chip)
    assert info_sat["n_saturated"] == 2
    _, info_drop = normalize_pbm_slide(read_gpr(tmp_path / "sat.gpr"), probe_map=chip, drop_saturated=True)
    assert info_drop["n_spots_used"] <= info_sat["n_spots_used"]

    (tmp_path / "bad.gpr").write_text("Block\tRow\n1\t1\n")
    with pytest.raises(ValueError, match="ATF"):
        read_gpr(tmp_path / "bad.gpr")


def test_read_agilent_feature_extraction(tmp_path):
    chip, raw, truth, meta = _simulated_slide(seed=3)
    n = len(chip)
    feats = pd.DataFrame(
        {
            "FeatureNum": np.arange(1, n + 1), "Row": meta["row"], "Col": meta["col"], "ControlType": 0,
            "ProbeName": chip["probe_id"], "SystematicName": chip["probe_id"],
            "gMedianSignal": np.round(meta["cy3"], 1), "gBGMedianSignal": 80.0, "gIsSaturated": 0,
            "gIsFeatNonUnifOL": 0, "gIsBGNonUnifOL": 0, "gIsFeatPopnOL": 0,
            "rMedianSignal": np.round(meta["protein"], 1), "rBGMedianSignal": 100.0, "rIsSaturated": 0,
            "rIsFeatNonUnifOL": (raw["Flags"] < 0).astype(int), "rIsBGNonUnifOL": 0, "IsManualFlag": 0,
        }
    )
    ctrl = feats.iloc[:5].assign(FeatureNum=np.arange(n + 1, n + 6), Row=31, Col=np.arange(1, 6), ControlType=1,
                                 ProbeName="GE_BrightCorner", SystematicName="GE_BrightCorner", rIsFeatNonUnifOL=0)
    feats = pd.concat([feats, ctrl], ignore_index=True)
    fe = tmp_path / "US123_S01_GE2_107_Sep09_1_1.txt"
    with open(fe, "w", encoding="latin-1") as fh:
        fh.write("TYPE\ttext\ttext\tinteger\n")
        fh.write("FEPARAMS\tProtocol_Name\tScan_ScannerName\tGrid_NumRows\n")
        fh.write("DATA\tGE2_107_Sep09\tAgilent Technologies Scanner G2505C\t31\n*\n")
        fh.write("TYPE\tfloat\tfloat\nSTATS\tgDarkOffsetAverage\trDarkOffsetAverage\nDATA\t20.5\t21.25\n*\n")
        fh.write("TYPE\t" + "\t".join(["integer"] * feats.shape[1]) + "\n")
        fh.write("FEATURES\t" + "\t".join(feats.columns) + "\n")
        for rec in feats.itertuples(index=False):
            fh.write("DATA\t" + "\t".join(str(v) for v in rec) + "\n")

    scan = read_agilent_fe(fe)
    assert len(scan) == n + 5 and list(scan.columns) == list(feats.columns) and scan.attrs["format"] == "agilent_fe"
    assert scan.attrs["feparams"]["Protocol_Name"] == "GE2_107_Sep09" and scan.attrs["stats"]["rDarkOffsetAverage"] == "21.25"
    assert read_scan(fe).equals(scan)

    table, info = normalize_pbm_slide(scan, probe_map=chip)
    assert info["format"] == "agilent" and info["signal_column"] == "rMedianSignal" and info["dna_column"] == "gMedianSignal"
    assert info["background_column"] == "rBGMedianSignal" and info["n_vendor_controls"] == 5 and info["n_flagged"] == 8
    assert info["dna_method"] == "regression" and _log_r(table, truth) > 0.985
    green, info_g = normalize_pbm_slide(scan, probe_map=chip, signal="gMedianSignal")   # one-colour reading
    assert info_g["signal_column"] == "gMedianSignal" and info_g["dna_method"] == "none"
    (tmp_path / "no_features.txt").write_text("TYPE\ttext\nFEPARAMS\tProtocol_Name\nDATA\tx\n*\n")
    with pytest.raises(ValueError, match="FEATURES"):
        read_agilent_fe(tmp_path / "no_features.txt")


def test_cli_read_scan_feeds_fit(tmp_path, capsys):
    chip, raw, truth, _ = _simulated_slide(seed=5)
    gpr, chip_csv, out_csv = tmp_path / "s.gpr", tmp_path / "chip.csv", tmp_path / "pbm.csv"
    _write_gpr(gpr, raw)
    chip.to_csv(chip_csv, index=False)
    cli_main(["read-scan", "--scan", str(gpr), "--probe-map", str(chip_csv), "--out", str(out_csv)])
    printed = capsys.readouterr().out
    info = json.loads(printed[printed.index("{") :])
    assert info["dna_method"] == "regression" and info["n_sequences"] == 170
    got = pd.read_csv(out_csv)
    assert list(got.columns[:2]) == ["seq", "y"] and _log_r(got, truth) > 0.985
    feat_csv = tmp_path / "features.csv"
    cli_main(["read-scan", "--scan", str(gpr), "--probe-map", str(chip_csv), "--out", str(feat_csv), "--signal", "635",
              "--dna-method", "none", "--detrend", "none", "--aggregate", "none", "--keep-flagged"])
    assert len(pd.read_csv(feat_csv)) == 720
    capsys.readouterr()
    # straight into a fit
    cli_main(["fit", "--csv", str(out_csv), "--l", "6", "--k", "4", "--linear", "--top-lmers", "0", "--device", "cpu",
              "--y-transform", "log"])
    assert "Fit complete" in capsys.readouterr().out


# =========================================================================== 5. interpretation


def _neg_log_k(model, seq: str) -> float:
    lm = model._pack_lmers([seq]).long()
    return float(-torch.logsumexp(model.v[lm].double(), dim=1))


def test_ism_matches_direct_evaluation(dna_occ):
    model, _, _ = dna_occ
    probe = "ATAGCATA" + "TTCCGGT" + "ATAGCATAG"
    tab = ism(model, probe)
    assert tab.attrs["output"] == "ddg" and tab.attrs["units"] == "kT" and tab.attrs["seq"] == probe
    assert list(tab.columns) == ["pos", "ref", "A", "C", "G", "T"] and len(tab) == 24 and tab["ref"].tolist() == list(probe)
    assert tab.attrs["ref_value"] == pytest.approx(_neg_log_k(model, probe), abs=1e-6)
    for pos, sym in ((0, "C"), (10, "A"), (11, "T"), (23, "A")):
        mut = probe[:pos] + sym + probe[pos + 1 :]
        assert tab.loc[pos, sym] == pytest.approx(_neg_log_k(model, mut) - _neg_log_k(model, probe), abs=1e-5)
    assert all(tab.loc[i, probe[i]] == 0.0 for i in range(24))
    # breaking the planted site costs more than touching the flanks
    vals = tab[list("ACGT")].to_numpy()
    assert vals[8:15].sum() / 21 > vals[:6].sum() / 18 + 0.3 and vals[8:15].max() > 0.4

    pred = ism(model, probe, output="pred")
    base = float(model.predict([probe]))
    for pos, sym in ((10, "A"), (20, "C")):
        mut = probe[:pos] + sym + probe[pos + 1 :]
        assert pred.loc[pos, sym] == pytest.approx(float(model.predict([mut])) - base, abs=1e-4)
    assert pred.attrs["output"] == "pred" and pred.attrs["ref_value"] == pytest.approx(base, abs=1e-5)
    assert pred[list("ACGT")].to_numpy()[8:15].min() < -0.5       # the signal drops when the site is broken

    # a motif shorter than l: the Boltzmann weight averaged over every flank, summed over alignments
    def brute(motif: str) -> float:
        total = 0.0
        for off in range(model.l - len(motif) + 1):
            n_right = model.l - len(motif) - off
            ws = [math.exp(-_neg_log_k(model, "".join(lf) + motif + "".join(rt)))
                  for lf in itertools.product("ACGT", repeat=off) for rt in itertools.product("ACGT", repeat=n_right)]
            total += sum(ws) / len(ws)
        return -math.log(total)

    short = ism(model, "CCGG")
    assert short.attrs["ref_value"] == pytest.approx(brute("CCGG"), abs=1e-5)
    assert short.loc[1, "T"] == pytest.approx(brute("CTGG") - brute("CCGG"), abs=1e-5)
    short_pred = ism(model, "CCGG", output="pred")
    assert short_pred.loc[2, "A"] == pytest.approx(
        float(model.score_short_motifs(["CCAG"])[0] - model.score_short_motifs(["CCGG"])[0]), abs=1e-5)


def test_energy_matrix_and_model_kinds(dna_occ):
    model, seqs, y = dna_occ
    em = energy_matrix(model)
    top = model.top_lmers(1)["lmer"].iloc[0]
    assert em.attrs["site"] == top and em["ref"].tolist() == list(top) and em.shape == (6, 6)
    vals = em[list("ACGT")].to_numpy()
    assert vals.min() >= -1e-6 and vals.max() > 0.5            # nothing beats the best site
    assert energy_matrix(model, "TTCCGGT").attrs["site"] == "TTCCGGT"

    lin = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), device=_device())
    lin.fit_ridge(seqs, y, lam=10.0)
    tab = ism(lin, seqs[0])
    assert tab.attrs["output"] == "pred"
    mut = "A" + seqs[0][1:] if seqs[0][0] != "A" else "C" + seqs[0][1:]
    assert tab.loc[0, mut[0]] == pytest.approx(float(lin.predict([mut])) - float(lin.predict([seqs[0]])), abs=1e-4)
    with pytest.raises(ValueError, match="energy model"):
        ism(lin, seqs[0], output="ddg")
    dna = PrimalGkmModel(l=6, k=4, device=_device())
    dna.fit_ridge(seqs, y, lam=10.0)
    tab4 = ism(dna, seqs[0])
    assert tab4.loc[0, mut[0]] == pytest.approx(float(dna.predict([mut])) - float(dna.predict([seqs[0]])), abs=1e-4)
    assert energy_matrix(dna).shape == (6, 6)

    pwm = BiophysicalPwmBaseline(motif_len=7, device=_device())
    pwm.fit(seqs, y, n_steps=80, n_restarts=1)
    ep = energy_matrix(pwm)
    assert ep.attrs["output"] == "ddg" and len(ep) == 7 and np.isfinite(ep[list("ACGT")].to_numpy()).all()
    assert all(ep.loc[i, ep.loc[i, "ref"]] == 0.0 for i in range(7))
    short_pwm = ism(pwm, "ACGT")
    assert short_pwm.shape == (4, 6) and np.isfinite(short_pwm[list("ACGT")].to_numpy()).all()
    assert all(short_pwm.loc[i, short_pwm.loc[i, "ref"]] == 0.0 for i in range(4))
    with pytest.raises(ValueError, match="alphabet"):
        ism(model, "ACGU")
    with pytest.raises(RuntimeError, match="fitted"):
        ism(OccupancyGkmModel(l=6, k=4, device="cpu"), "ACGTACGT")


def test_modification_scan_reads_strand_specific_methylation(mod_occ, dna_occ):
    model, _, _ = mod_occ
    seq = "ATGACTTCCGATGACATGAT"                 # one CpG, at position 8, inside CTTCCG
    tab = modification_scan(model, seq)
    assert tab.attrs["states"] == ["CG", "MG", "CW", "MW"] and tab.attrs["context"] == "CG"
    assert list(tab.columns) == ["site", "pos", "current", "CG", "MG", "CW", "MW"]
    assert tab["site"].tolist() == ["8", "all"] and tab["pos"].tolist() == [8, -1] and tab.loc[0, "current"] == "CG"
    row = tab.iloc[0]
    assert row["CG"] == 0.0
    assert row["MG"] < -0.5 and row["MG"] < row["CW"] - 0.5     # only top-strand methylation creates the site
    np.testing.assert_allclose(tab.iloc[1][["CG", "MG", "CW", "MW"]].to_numpy(dtype=float),
                               row[["CG", "MG", "CW", "MW"]].to_numpy(dtype=float))
    top_meth = seq[:8] + "MG" + seq[10:]
    assert row["MG"] == pytest.approx(_neg_log_k(model, top_meth) - _neg_log_k(model, seq), abs=1e-5)

    # a sequence given already methylated is scanned against its unmethylated form
    again = modification_scan(model, top_meth)
    assert again.loc[0, "current"] == "MG" and again.loc[0, "MG"] == pytest.approx(row["MG"], abs=1e-6)
    # a bare site, shorter than l: averaged over every flank, consistent with the ISM table of the same motif
    bare = modification_scan(model, "TTCCG")
    assert bare.loc[0, "pos"] == 3 and bare.loc[0, "MG"] == pytest.approx(ism(model, "TTCCG").loc[3, "M"], abs=1e-9)
    assert bare.loc[0, "MG"] < 0.0 < bare.loc[0, "CW"] - bare.loc[0, "MG"]
    # single cytosines, and two sites switched together
    single = modification_scan(model, seq, context="C")
    assert single.attrs["states"] == ["C", "M"] and len(single) == seq.count("C") + 1
    two = modification_scan(model, "ATCGATTACGATGACATGAT")
    assert two["site"].tolist() == ["2", "8", "all"]
    full = "ATMWATTAMWATGACATGAT"
    assert two.loc[2, "MW"] == pytest.approx(_neg_log_k(model, full) - _neg_log_k(model, "ATCGATTACGATGACATGAT"), abs=1e-5)
    # the ISM table of a modified alphabet has the modified symbols as columns
    assert list(ism(model, seq).columns[2:]) == list(MOD_5MC_ALPHABET)
    assert ism(model, seq).loc[8, "M"] == pytest.approx(row["MG"], abs=1e-6)

    with pytest.raises(ValueError, match="No 'CG' site"):
        modification_scan(model, "ATATATATATAT")
    with pytest.raises(ValueError, match="modified"):
        modification_scan(dna_occ[0], "ACGTACGTACGT")
    with pytest.raises(ValueError, match="chemical bases"):
        modification_scan(model, seq, context="MG")


def test_figures(tmp_path, dna_occ, mod_occ):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gkmpbm import plot_energy_logo, plot_fit_diagnostics, plot_ism_heatmap, plot_modification_scan
    from gkmpbm.plotting import symbol_colors

    model, seqs, y = dna_occ
    mod, mseqs, my = mod_occ
    assert symbol_colors("ACGT")["A"] != symbol_colors("ACGT")["C"]
    cols = symbol_colors(MOD_5MC_ALPHABET)
    assert cols["M"] == cols["C"] and cols["W"] == cols["G"] and len({cols[b] for b in "ACGT"}) == 4

    ax = plot_energy_logo(model)
    assert len(ax.patches) >= 6 and ax.get_ylabel().startswith("−ΔΔG")
    ax.figure.savefig(tmp_path / "logo.png")
    ax6 = plot_energy_logo(energy_matrix(mod, "CTTCMG"), center=False, title="CTTCMG")
    assert len(ax6.patches) >= 6 and ax6.get_ylabel() == "−ΔΔG (kT)"

    probe = "ATAGCATA" + "TTCCGGT" + "ATAGCATAG"
    hm = plot_ism_heatmap(ism(model, probe))
    assert [t.get_text() for t in hm.get_xticklabels()] == list(probe) and [t.get_text() for t in hm.get_yticklabels()] == list("ACGT")
    hm.figure.savefig(tmp_path / "ism.png")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    assert plot_ism_heatmap(ism(model, probe, output="pred"), ax=axes[0], colorbar=False) is axes[0]
    ms = plot_modification_scan(modification_scan(mod, "ATCGATTACGATGACTTCCGAT"), ax=axes[1])
    assert [t.get_text() for t in ms.get_xticklabels()] == ["CG", "MG", "CW", "MW"]
    assert [t.get_text() for t in ms.get_yticklabels()] == ["pos 2", "pos 8", "pos 18", "all sites"]
    assert len(ms.texts) == 16                                   # a small table: every value is written in its cell

    fig, metrics = plot_fit_diagnostics(model, seqs, y, path=tmp_path / "diag.png", title="demo")
    assert len(fig.axes) >= 3 and (tmp_path / "diag.png").stat().st_size > 5000
    assert metrics["r"] == pytest.approx(evaluate_pbm_model(model, seqs, y)["r"]) and "kmer_median_r" in metrics
    titles = [a.get_title(loc="left") for a in fig.axes]
    assert "Probes: predicted vs observed" in titles and "Positional profile" in titles
    lin = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), device=_device())
    cv = fit_cv(lin, seqs, y, lam=10.0, n_folds=3, return_predictions=True)
    fig2, m2 = plot_fit_diagnostics(lin, [seqs[int(i)] for i in cv["val_index"]], cv["val_y"], pred=cv["val_pred"])
    assert "Positional profile" not in [a.get_title(loc="left") for a in fig2.axes]      # this model has none
    assert m2["r"] == pytest.approx(float(np.corrcoef(cv["val_y"], cv["val_pred"])[0, 1]), abs=1e-9)
    big_seqs, big_y = _synth_dna(n=4500, seed=9)
    fig3, _ = plot_fit_diagnostics(model, big_seqs, big_y)        # many probes: density map with a count scale
    assert len(fig3.axes) == len(fig.axes) + 1 and fig3.axes[-1].get_ylabel() == "Probes per bin"
    plt.close("all")


def test_cli_ism(tmp_path, capsys):
    seqs, y = _synth_mod(n=1500)
    csv, model_pt = tmp_path / "mod.csv", tmp_path / "mod.pt"
    pd.DataFrame({"seq": seqs, "y": y}).to_csv(csv, index=False)
    cli_main(["fit", "--csv", str(csv), "--alphabet", MOD_5MC_ALPHABET, "--l", "6", "--k", "4", "--steps", "120",
              "--top-lmers", "0", "--device", "cpu", "--save-model", str(model_pt)])
    capsys.readouterr()

    cli_main(["ism", "--model", str(model_pt), "--seq", "ATGACTTCCGATGACATGAT", "--out", str(tmp_path / "ism.csv"),
              "--device", "cpu"])
    assert "In-silico mutagenesis (ddg, kT)" in capsys.readouterr().out
    got = pd.read_csv(tmp_path / "ism.csv")
    assert list(got.columns) == ["pos", "ref", *MOD_5MC_ALPHABET] and len(got) == 20

    cli_main(["ism", "--model", str(model_pt), "--seq", "ATGACTTCCGATGACATGAT", "--mod-scan", "--device", "cpu",
              "--out", str(tmp_path / "scan.csv")])
    assert "Modification scan of CG sites" in capsys.readouterr().out
    scan = pd.read_csv(tmp_path / "scan.csv")
    assert list(scan.columns[3:]) == ["CG", "MG", "CW", "MW"] and scan.loc[0, "MG"] < scan.loc[0, "CW"]

    cli_main(["ism", "--model", str(model_pt), "--device", "cpu"])
    assert "Energy matrix around the top site" in capsys.readouterr().out
    with pytest.raises(ValueError, match="needs --seq"):
        cli_main(["ism", "--model", str(model_pt), "--mod-scan"])

    pytest.importorskip("matplotlib")
    cli_main(["ism", "--model", str(model_pt), "--device", "cpu", "--logo", str(tmp_path / "logo.png"),
              "--plot", str(tmp_path / "heat.png")])
    assert (tmp_path / "logo.png").stat().st_size > 2000 and (tmp_path / "heat.png").stat().st_size > 2000
    cli_main(["ism", "--model", str(model_pt), "--seq", "ATGACTTCCGATGACATGAT", "--mod-scan", "--device", "cpu",
              "--plot", str(tmp_path / "scan.png")])
    assert (tmp_path / "scan.png").stat().st_size > 2000


# =========================================================================== 6. 0.3.0 review regressions


def test_top_level_exports_030():
    import gkmpbm

    for name in ("ORDER_VENDORS", "qary_debruijn_moments", "INTERPRET_OUTPUTS", "symbol_colors"):
        assert hasattr(gkmpbm, name) and name in gkmpbm.__all__


def test_scanner_real_world_edge_cases(tmp_path):
    # (1) Agilent FE with shorter/N control Sequence, 20-bit intensity >65535 (rIsSaturated=0), trailing tabs,
    #     unmatched quote in description, and trailing section after '*'
    fe = tmp_path / "real_fe.txt"
    s60 = "ACGT" * 15
    with open(fe, "w", encoding="latin-1") as fh:
        fh.write("TYPE\ttext\nFEPARAMS\tProtocol_Name\nDATA\tGE2_107\n*\n")
        fh.write(
            "FEATURES\tFeatureNum\tRow\tCol\tControlType\tProbeName\tDescription\tSequence\t"
            "rMedianSignal\trBGMedianSignal\trIsSaturated\tIsManualFlag\n"
        )
        for i in range(25):
            sig = 120000.0 if i < 3 else 400.0 + 10.0 * i
            seq = s60[:-2] + "ACGT"[i % 4] + "ACGT"[(i // 4) % 4]
            fh.write(f"DATA\t{i+1}\t{i//5+1}\t{i%5+1}\t0\tp{i}\tgene\"desc\t{seq}\t{sig}\t50.0\t0\t0\t\n")
        fh.write("DATA\t26\t6\t1\t1\tGE_BrightCorner\tctrl\tACGTNN\t9000.0\t50.0\t0\t0\t\n")
        fh.write("*\nTYPE\ttext\ttext\ttext\ttext\ttext\nEXTRA\tA\tB\tC\tD\tE\nDATA\t1\t2\t3\t4\t5\n")
    df_fe = read_agilent_fe(fe)
    assert len(df_fe) == 26
    _, qc_fe = normalize_pbm_slide(df_fe, detrend=None, drop_controls=True)
    assert qc_fe["n_saturated"] == 0 and qc_fe["n_vendor_controls"] == 1 and qc_fe["n_spots_used"] == 25

    # (2) GPR with trailing tab, numeric IDs + blank row (must not coerce to '1.0'), NaN Row coord, and fg <= bg
    gpr = tmp_path / "edge.gpr"
    cols = ["Block", "Column", "Row", "Name", "ID", "F635 Median", "B635", "F532 Median", "B532", "Flags"]
    with open(gpr, "w", encoding="latin-1") as fh:
        fh.write("ATF\t1.0\n1\t10\n\"Type=GenePix Results 3\"\n")
        fh.write("\t".join(f'"{c}"' for c in cols) + "\n")
        for i in range(15):
            r_val = "" if i == 14 else str(i // 3 + 1)
            f635 = 50.0 if i < 10 else 300.0
            fh.write(f"1\t{i%3+1}\t{r_val}\t{i+1}\t{i+1}\t{f635}\t100.0\t500.0\t80.0\t0\t\n")
    df_gpr = read_gpr(gpr)
    assert len(df_gpr) == 15 and df_gpr["ID"].iloc[0] == "1"
    pmap = {str(i + 1): s60[i % 5 : i % 5 + 20] for i in range(15)}
    tab_g, qc_g = normalize_pbm_slide(df_gpr, probe_map=pmap, detrend="ratio", detrend_window=3, dna_method="ratio")
    assert qc_g["background_column"] == "B635" and qc_g["n_flagged"] == 1
    assert qc_g["detrend"] is None  # global median <= 0 skips ratio detrend instead of lying

    # (3) Saturated Cy3 DNA spot is counted and excluded from regression fit
    chip, raw, _, _ = _simulated_slide(seed=7)
    raw_sat = raw.copy()
    raw_sat.loc[0, "F532 % Sat."] = 80.0
    raw_sat.loc[0, "F532 Median"] = 65535.0
    with pytest.warns(RuntimeWarning, match="saturated DNA channel"):
        _, qc_ds = normalize_pbm_slide(raw_sat, probe_map=chip)
    assert qc_ds["n_dna_saturated"] == 1


def test_chip_controls_hazards_pwm_persistence_and_permuted_dna(tmp_path):
    rng = np.random.default_rng(12)
    lib = ["GCG" + "".join(rng.choice(list("ACGT"), size=20)) + "AAAAAGTCGTCT" for _ in range(50)]
    chip, _ = assemble_chip(lib, n_negative=30, max_homopolymer=3, stem_len=6, seed=1)
    negs = chip[chip["role"] == "negative"]["seq"].unique()
    assert not any(b * 4 in s[3:23] for s in negs for b in "ACGT")
    # Also verify positive controls check junction avoidance & stem_len cleanly
    chip_p, _ = assemble_chip(lib, n_negative=10, positive_sites=["TGACTCA"], max_homopolymer=3, stem_len=6, seed=2)
    assert (chip_p["role"] == "positive").sum() > 0

    # Permuted unmodified 4-letter DNA ('AGCT') is allowed on vendor='agilent'
    agct_lib = ["".join(rng.choice(list("AGCT"), size=24)) for _ in range(5)]
    res_agct = export_order(agct_lib, tmp_path / "agct.txt", vendor="agilent", alphabet="AGCT", comp=(3, 2, 1, 0))
    assert res_agct["n_rows"] == 5

    # BiophysicalPwmBaseline save/load round-trip + default positive site in assemble_chip + val_frac
    seqs, y = _synth_dna(n=240, length=20, seed=3)
    pwm = BiophysicalPwmBaseline(motif_len=6, device="cpu")
    info_pwm = pwm.fit(seqs, y, n_steps=40, n_restarts=1, val_frac=0.25, val_seed=2)
    assert "val_r" in info_pwm and info_pwm["n_train"] + info_pwm["n_val"] == 240
    ckpt = tmp_path / "pwm.pt"
    pwm.save(ckpt)
    pwm2 = BiophysicalPwmBaseline.load(ckpt, device="cpu")
    torch.testing.assert_close(pwm.predict(seqs[:10]), pwm2.predict(seqs[:10]))
    lib20 = ["".join(rng.choice(list("ACGT"), size=20)) for _ in range(40)]
    chip_m, info_m = assemble_chip(lib20, n_negative=5, model=pwm2, positive_positions=2, seed=1)
    assert len(info_m["positive_sites"]) == 1 and (chip_m["role"] == "positive").sum() > 0

    # to_vendor_sequence handles lowercase
    assert to_vendor_sequence("amgw", {"M": IDT_MOD_CODES["5mC"], "W": "G"}) == "A/iMe-dC/GG"


def test_boltzmann_composition_solver_hard_regimes():
    # (1) Saturated unreachable mod coordinate must NOT freeze reachable GC target
    v6 = np.zeros(6**4, dtype=np.float32)
    with pytest.warns(RuntimeWarning, match="not reachable"):
        _, cal = design_focused_pbm_probes(
            v6, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, n_probes=40, var_len=16,
            target_excess_kl_nats=0.0, target_gc=0.35, target_mod_frac=0.15,
            forbidden_patterns=["M", "W"], max_homopolymer=None, sharpen_sigma_mult=0.0, device="cpu",
        )
    assert cal["expected_gc"] == pytest.approx(0.35, abs=2e-3)
    assert cal["reached_composition_targets"] is False

    # (2) Scale-invariant beta bracketing on v * 1e8, and rejecting NaN / negative KL targets
    rng = np.random.default_rng(1)
    v_big = rng.normal(size=6**3) * 1e8
    cal_big = calibrate_qary_boltzmann_tilt(v_big, 10, q=6, l=3, target_excess_kl_nats=2.0, device="cpu")
    assert cal_big["reached_target"] is True and cal_big["excess_kl_nats"] == pytest.approx(2.0, abs=0.05)
    for bad_kl in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="target_excess_kl_nats"):
            calibrate_qary_boltzmann_tilt(rng.normal(size=6**3), 10, q=6, l=3, target_excess_kl_nats=bad_kl, device="cpu")

    # (3) Open-simplex feasibility accepts near-boundary target_mod_frac=1e-4
    cal_tiny = calibrate_qary_boltzmann_tilt(
        rng.normal(size=6**3), 10, q=6, l=3, target_excess_kl_nats=0.0, device="cpu",
        sym_features=np.array([GC_ROW, MOD_ROW]), sym_targets=[0.50, 1e-4], sym_names=["gc", "mod"],
    )
    assert cal_tiny["reached_sym_targets"] is True

    # (4) DNA4 parity keys populated on default ACGT path, redundant chem_map='CCGG' refused,
    #     and involution-valid chem_map='CATG' (A/T chemically G/C) honored
    v4 = rng.normal(size=4**4).astype(np.float32)
    _, cal4 = design_focused_pbm_probes(
        v4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), n_probes=200, var_len=16,
        target_excess_kl_nats=1.0, target_gc=0.5, max_homopolymer=3, sharpen_sigma_mult=0.0, device="cpu", seed=1,
    )
    for key in ("target_gc", "realized_gc_frac", "composition_kl_nats", "reached_composition_targets"):
        assert key in cal4
    with pytest.raises(ValueError, match="redundant"):
        design_focused_pbm_probes(
            v4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), n_probes=50, var_len=16,
            target_excess_kl_nats=0.0, target_gc=0.5, chem_map="CCGG", hazard_identity="chemical",
            sharpen_sigma_mult=0.0, device="cpu", seed=1,
        )
    probes_catg, cal_catg = design_focused_pbm_probes(
        v4, alphabet=DNA4_ALPHABET, comp=(3, 2, 1, 0), n_probes=500, var_len=16,
        target_excess_kl_nats=0.0, target_gc=0.5, chem_map="CATG", hazard_identity="chemical",
        sharpen_sigma_mult=0.0, device="cpu", seed=1,
    )
    assert cal_catg["expected_gc"] == pytest.approx(0.5, abs=2e-3)
    assert cal_catg["realized_gc_frac"] == pytest.approx(0.5, abs=0.03)
    assert len(probes_catg) == 500


def test_validation_rc_grouping_flanks_transforms_and_metrics():
    rng = np.random.default_rng(9)
    seqs = ["".join(rng.choice(list("ACGT"), size=16)) for _ in range(300)]
    rc_seqs = [reverse_complement_qary_str(s, "ACGT", (3, 2, 1, 0)) for s in seqs]
    y_noise = rng.normal(size=300).astype(np.float32)

    # (1) RC twin probes never straddle folds on double-stranded models
    lin = QaryPrimalGkmModel(q=4, l=7, k=5, alphabet="ACGT", comp=(3, 2, 1, 0), device="cpu")
    cv_rc = fit_cv(lin, seqs + rc_seqs, np.r_[y_noise, y_noise], lam=1.0, n_folds=5, seed=0)
    assert cv_rc["split"]["n_distinct_sequences"] == 300
    assert abs(cv_rc["val_r"]) < 0.25

    # (2) PrimalGkmModel left_flank/right_flank forwarded to evaluation + val_frac support
    short = [s[:8] for s in seqs[:120]]
    p_m = PrimalGkmModel(l=10, k=6, device="cpu")
    cv_fl = fit_cv(p_m, short, y_noise[:120], lam=[10.0, 100.0], n_folds=3, left_flank="GCG", right_flank="GCG")
    assert np.isfinite(cv_fl["val_r"])
    info_pv = p_m.fit_ridge(short, y_noise[:120], lam=10.0, left_flank="GCG", right_flank="GCG", val_frac=0.25)
    assert "val_r" in info_pv

    # (3) K-fold + data-dependent shifted_log aligns val_y / val_pred onto refit's single common scale
    y_pos = np.exp(y_noise[:240].astype(np.float64))
    y_pos[0] = -10.0  # force fold-dependent shift difference across folds
    cv_tr = fit_cv(
        QaryPrimalGkmModel(q=4, l=5, k=3, alphabet="ACGT", comp=(3, 2, 1, 0), device="cpu"),
        seqs[:240], y_pos, lam=10.0, n_folds=4, y_transform="shifted_log", return_predictions=True,
    )
    assert {"val_y_raw", "val_pred_raw"} <= set(cv_tr)
    np.testing.assert_allclose(cv_tr["val_y_raw"], y_pos[cv_tr["val_index"]], rtol=1e-12)

    # (4) Constant-zero prediction top_precision is NaN; all-NaN kmer_median_r raises ValueError; np.float32 lam works
    y_desc = np.arange(120, dtype=np.float32)[::-1]
    assert math.isnan(pbm_fit_metrics(y_desc, np.zeros(120))["top_precision"])
    with pytest.raises(ValueError, match="kmer_median_r"):
        fit_cv(lin, seqs[:120], y_desc, lam=[1e9, 1.0], val_frac=0.2, kmer_k=6, min_kmer_count=999, select_by="kmer_median_r")
    assert np.isfinite(fit_cv(lin, seqs[:120], y_desc, lam=np.float32(10.0), val_frac=0.2)["val_r"])
    with pytest.raises(ValueError, match="bool"):
        fit_cv(lin, seqs[:120], y_desc, lam=True, val_frac=0.2)

    # (5) rc_symmetric=False keeps k-mer and RC separate
    tab_ss = kmer_median_table(["AAAACG", "AAAACG", "CGTTTT"], [1.0, 1.0, 9.0], k=6, min_count=1, rc_symmetric=False)
    assert len(tab_ss) == 2 and set(tab_ss["kmer"]) == {"AAAACG", "CGTTTT"}


def test_interpret_plotting_and_cli_regressions(tmp_path, capsys):
    rng = np.random.default_rng(5)
    seqs, y = _synth_dna(n=240, length=16, seed=5)
    lin = QaryPrimalGkmModel(q=4, l=6, k=4, alphabet="ACGT", comp=(3, 2, 1, 0), device="cpu")
    lin.fit_ridge(seqs, y, lam=5.0)
    em = energy_matrix(lin, "TTCCGG")
    em_path = tmp_path / "em.csv"
    em.to_csv(em_path, index=False)
    em_reloaded = pd.read_csv(em_path)

    # (1) CSV reload without attrs['output'] warns; explicit output='pred' preserves sign & label
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from gkmpbm import plot_energy_logo, plot_fit_diagnostics

    with pytest.warns(RuntimeWarning, match="attrs\\['output'\\]"):
        ax_w = plot_energy_logo(em_reloaded, center=False)
    ax_p = plot_energy_logo(em_reloaded, center=False, output="pred")
    assert ax_p.get_ylabel() == "Δ predicted signal"
    plt.close(ax_w.figure)
    plt.close(ax_p.figure)

    # (2) Empty k-mer panel in plot_fit_diagnostics does not crash
    fig_e, _ = plot_fit_diagnostics(lin, seqs[:30], y[:30], kmer_k=6, min_kmer_count=999)
    assert len(fig_e.axes) == 2
    plt.close(fig_e)

    # (3) Overlapping context in modification_scan sets conflicting joint states to NaN
    mod = OccupancyGkmModel(q=6, l=5, k=3, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, device="cpu")
    mseqs = ["".join(rng.choice(list(MOD_5MC_ALPHABET), size=12)) for _ in range(120)]
    mod.fit(mseqs, rng.normal(size=120).astype(np.float32), n_steps=10)
    ov = modification_scan(mod, "ATCCCGAT", context="CC")
    assert ov.attrs["overlapping_sites"] is True
    assert np.isfinite(ov.loc[ov["site"] == "all", "CC"].iloc[0])
    assert np.isfinite(ov.loc[ov["site"] == "all", "MM"].iloc[0])
    assert np.isnan(ov.loc[ov["site"] == "all", "MC"].iloc[0])
    assert np.isnan(ov.loc[ov["site"] == "all", "CM"].iloc[0])

    # (4) BiophysicalPwmBaseline single_strand energy_matrix & short-motif ddG
    pwm = BiophysicalPwmBaseline(motif_len=4, device="cpu")
    pwm.pwm = torch.tensor([[0.0, 4.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    pwm.mu_fwd = torch.zeros(1)
    pwm.mu_rev = torch.zeros(1)
    em_ss = energy_matrix(pwm, "CCGG", single_strand=True)
    assert em_ss.loc[0, "A"] == pytest.approx(4.0) and em_ss.loc[3, "T"] == pytest.approx(1.0)
    assert np.isfinite(ism(pwm, "CG")["C"].iloc[0])

    # (5) CLI audit works on export-order headered .txt, --gc -0.2 errors, --map-id-col drops colliding col
    ord_txt = tmp_path / "agilent_upload.txt"
    export_order(["A" * 10 + "CG" * 10 + "T" * 10], ord_txt, vendor="agilent")
    cli_main(["audit", "--input", str(ord_txt), "--alphabet", "ACGT", "--seq-col", "Sequence"])
    assert json.loads(capsys.readouterr().out)["n_probes"] == 1

    mod_pt = tmp_path / "mod.pt"
    mod.save(mod_pt)
    with pytest.raises(ValueError, match="--gc"):
        cli_main(["design-focused", "--model", str(mod_pt), "--gc", "-0.2", "--out", str(tmp_path / "x.csv")])
    cli_main(["design-focused", "--model", str(mod_pt), "--n-probes", "40", "--var-len", "12",
              "--kl-nats", "0.5", "--mod-frac", "0.15", "--mod-symbols", "M", "--device", "cpu",
              "--out", str(tmp_path / "foc_mod.csv")])
    printed = capsys.readouterr().out
    cal_cli = json.loads(printed[printed.index("{") :])
    assert cal_cli["expected_mod_frac"] == pytest.approx(0.15, abs=2e-3) and cal_cli["mod_symbols"] == "M"

    with pytest.raises(ValueError, match="--logo"):
        cli_main(["ism", "--model", str(mod_pt), "--seq", "ATGACTTCCGAT", "--mod-scan",
                  "--plot", str(tmp_path / "should_not_exist.png"), "--logo", str(tmp_path / "l.png")])
    assert not (tmp_path / "should_not_exist.png").exists()

    # CLI read-scan --map-id-col with pre-existing probe_id column does not duplicate
    chip_s, raw_s, _, _ = _simulated_slide(seed=11)
    gpr_s = tmp_path / "mapcol.gpr"
    _write_gpr(gpr_s, raw_s)
    pmap_dup = chip_s.copy()
    pmap_dup["alt_id"] = pmap_dup["probe_id"]
    pmap_dup["probe_id"] = "WRONG"
    pmap_csv = tmp_path / "pmap_dup.csv"
    pmap_dup.to_csv(pmap_csv, index=False)
    cli_main(["read-scan", "--scan", str(gpr_s), "--probe-map", str(pmap_csv),
              "--map-id-col", "alt_id", "--out", str(tmp_path / "mapped.csv")])
    assert len(pd.read_csv(tmp_path / "mapped.csv")) > 0
    capsys.readouterr()

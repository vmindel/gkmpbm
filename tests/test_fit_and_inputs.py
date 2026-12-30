"""Fitting robustness (units of y, warm start, reported metrics), input types, exact short-motif
scoring, and checkpoint loading."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from gkmpbm import (
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    PrimalGkmModel,
    QaryPrimalGkmModel,
    encode_qary_seqs,
    extract_qary_lmers,
    reverse_complement_qary_str,
)
from gkmpbm.encoding import decode_seq, encode_seq, encode_seqs, extract_ref_lmers, pack_lmers_rolling
from gkmpbm.lmer_table import load_checkpoint


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _synth_dna(n: int = 1400, length: int = 28, seed: int = 0) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    seqs, y = [], np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = list(rng.choice(bases, size=length))
        if i % 3 != 0:
            mot = "TTCCGGT" if rng.random() < 0.5 else "ACCGGAA"
            pos = int(rng.integers(0, length - 7 + 1))
            s[pos : pos + 7] = list(mot)
            y[i] = 3.0
        y[i] += float(rng.normal(0.0, 0.2))
        seqs.append("".join(s))
    return seqs, y


def _synth_mod(n: int = 1200, length: int = 22, seed: int = 1) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    chars = np.array(list(MOD_5MC_ALPHABET))
    effects = [("MTTCMG", 3.0), ("CTTCMG", 2.0), ("CTTCCW", 0.2)]
    seqs, y = [], np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = list(rng.choice(chars, size=length))
        if i % 4 != 0:
            mot, eff = effects[i % len(effects)]
            if rng.random() < 0.5:
                mot = reverse_complement_qary_str(mot, MOD_5MC_ALPHABET, MOD_5MC_COMP)
            pos = int(rng.integers(0, length - len(mot) + 1))
            s[pos : pos + len(mot)] = list(mot)
            y[i] = eff
        y[i] += float(rng.normal(0.0, 0.2))
        seqs.append("".join(s))
    return seqs, y


def _all_kmers(alphabet: str, k: int) -> list[str]:
    return ["".join(t) for t in itertools.product(alphabet, repeat=k)]


def _brute_short_scores(model, motifs, alphabet: str, intercept: float) -> np.ndarray:
    """Original exhaustive definition: every alignment in an l-mer window times every flank filling."""
    out = []
    for mot in motifs:
        delta = model.l - len(mot)
        flanks = _all_kmers(alphabet, delta)
        padded = [f[:p] + mot + f[p:] for p in range(delta + 1) for f in flanks]
        kw = {} if isinstance(model, PrimalGkmModel) else {"use_pos_weights": False}
        pr = model.predict(padded, **kw).double().cpu().numpy()
        out.append(intercept + (delta + 1) * (pr.mean() - intercept))
    return np.array(out)


# --------------------------------------------------------------------------- units of y


@pytest.mark.parametrize("which", ["dna", "mod"])
def test_fit_does_not_depend_on_the_units_of_y(which):
    dev = _device()
    if which == "dna":
        seqs, y = _synth_dna()
        make = lambda: OccupancyGkmModel(q=4, l=7, k=5, device=dev)  # noqa: E731
    else:
        seqs, y = _synth_mod()
        make = lambda: OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)  # noqa: E731
    tr, te = seqs[:1000], seqs[1000:]
    # float64 targets: rescaling in float32 would itself round away digits (e.g. 0.01 * y - 3 keeps
    # only ~5 significant digits of the variation), which is a property of the data, not of the fit
    y_tr = y[:1000].astype(np.float64)
    units = ((1.0, 0.0), (1000.0, 500.0), (0.01, -3.0))

    def fit_all(**kw):
        preds, infos, models = [], [], []
        for scale, shift in units:
            m = make()
            infos.append(m.fit(tr, scale * y_tr + shift, n_steps=80, seed=3, **kw))
            preds.append((m.predict(te).cpu().numpy().astype(np.float64) - shift) / scale)
            models.append(m)
        return preds, infos, models

    preds, infos, models = fit_all()
    sd = float(y_tr.std())
    # The three fits see the same standardised problem. They are not bit-identical (float32 rounding
    # of the rescaled response; on a GPU, sums accumulated in a different order on every run), but
    # they agree closely: measured 0.002% of the response sd on an A40 and on a CPU. Before Adam's
    # first step was protected against rounding noise in the gradients of c0 and c1, this was 2.6%.
    for p in preds[1:]:
        assert float(np.abs(p - preds[0]).max()) < 0.01 * sd
        assert float(np.sqrt(np.mean((p - preds[0]) ** 2))) < 0.005 * sd
        assert float(np.corrcoef(p, preds[0])[0, 1]) > 0.9999
    # c1 and the reported scale carry the units; the fit quality does not
    assert infos[1]["y_scale"] == pytest.approx(1000.0 * infos[0]["y_scale"], rel=1e-4)
    assert infos[2]["y_center"] == pytest.approx(0.01 * infos[0]["y_center"] - 3.0, rel=1e-4, abs=1e-6)
    assert models[1].c1 == pytest.approx(1000.0 * models[0].c1, rel=0.01)
    assert infos[1]["train_r"] == pytest.approx(infos[0]["train_r"], abs=1e-3)
    assert infos[0]["train_r"] > 0.9
    assert float(np.corrcoef(preds[0], y[1000:])[0, 1]) > 0.85

    # Control: without standardisation the same change of units moves the predictions by about one
    # response sd (rms), far outside those tolerances, so the assertions above do test the fix.
    legacy, _, _ = fit_all(standardize_y=False)
    worst = max(float(np.sqrt(np.mean((p - legacy[0]) ** 2))) for p in legacy[1:])
    assert worst > 0.5 * sd


def test_fit_reports_full_train_metrics_and_legacy_switch():
    dev = _device()
    seqs, y = _synth_dna(n=900)
    m = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    info = m.fit(seqs, y, n_steps=60, seed=1)
    for key in ("final_mse", "train_mse", "train_r", "n_steps", "fit_sec", "y_center", "y_scale"):
        assert key in info
    pred = m.predict(seqs).cpu().numpy().astype(np.float64)
    assert info["train_mse"] == pytest.approx(float(np.mean((pred - y) ** 2)), rel=1e-3)
    assert info["train_r"] == pytest.approx(float(np.corrcoef(pred, y)[0, 1]), abs=1e-4)
    assert info["y_center"] == pytest.approx(float(y.mean()), rel=1e-5)
    assert info["y_scale"] == pytest.approx(float(y.std()), rel=1e-5)

    legacy = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    info_legacy = legacy.fit(seqs, y, n_steps=60, seed=1, standardize_y=False)
    assert info_legacy["y_center"] == 0.0 and info_legacy["y_scale"] == 1.0


def test_warm_start_is_on_by_default_for_every_alphabet(monkeypatch):
    dev = _device()
    seqs, y = _synth_mod(n=900)
    kw = dict(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)
    calls = []
    original = OccupancyGkmModel._ridge_warm_start

    def spy(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(OccupancyGkmModel, "_ridge_warm_start", spy)
    default = OccupancyGkmModel(**kw)
    default.fit(seqs, y, n_steps=40, seed=2)
    assert len(calls) == 1  # default: warm start, also for a non-DNA alphabet
    explicit = OccupancyGkmModel(**kw)
    explicit.fit(seqs, y, n_steps=40, seed=2, warm_start_ridge=True)
    assert len(calls) == 2
    cold = OccupancyGkmModel(**kw)
    cold.fit(seqs, y, n_steps=40, seed=2, warm_start_ridge=False)
    assert len(calls) == 2  # switched off on request
    sd = float(np.std(y))
    p_default = default.predict(seqs[:200]).cpu().numpy()
    # two identical fits agree (bit-for-bit on a CPU, to rounding-level noise on a GPU) ...
    assert float(np.abs(p_default - explicit.predict(seqs[:200]).cpu().numpy()).max()) < 0.005 * sd
    # ... and the cold start is a different model
    assert float(np.abs(p_default - cold.predict(seqs[:200]).cpu().numpy()).max()) > 1e-3


def test_predict_warns_when_the_positional_profile_is_resampled():
    dev = _device()
    seqs, y = _synth_dna(n=600, length=28)
    m = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    m.fit(seqs, y, n_steps=30)
    longer, _ = _synth_dna(n=10, length=33, seed=5)
    with pytest.warns(RuntimeWarning, match="interpolat"):
        out = m.predict(longer)
    assert out.shape == (10,) and bool(torch.isfinite(out).all())


# --------------------------------------------------------------------------- input types


def test_integer_inputs_use_alphabet_order_on_both_paths():
    dev = _device()
    seqs, y = _synth_dna(n=700)
    m = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    m.fit(seqs, y, n_steps=30)
    p_str = m.predict(seqs[:100]).cpu().numpy()
    arr = encode_qary_seqs(seqs[:100], alphabet="ACGT")  # public convention: code i = "ACGT"[i]
    assert np.array_equal(m.predict(arr).cpu().numpy(), p_str)
    assert np.array_equal(m.predict(torch.as_tensor(arr)).cpu().numpy(), p_str)
    assert np.array_equal(m.predict(torch.as_tensor(arr.astype(np.int64), device=dev)).cpu().numpy(), p_str)
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        m.predict(np.full((2, 28), 4, dtype=np.int64))
    with pytest.raises(TypeError):
        m.predict(arr.astype(np.float32))

    # Fitting on integer codes is the same fit as fitting on the strings: both inputs are packed
    # into identical l-mer codes (exact), so the two fits agree (to rounding-level noise on a GPU).
    codes = encode_qary_seqs(seqs, alphabet="ACGT")
    assert torch.equal(m._pack_lmers(codes), m._pack_lmers(seqs))
    assert torch.equal(m._pack_lmers(torch.as_tensor(codes, device=dev)), m._pack_lmers(seqs))
    m2 = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    m2.fit(codes, y, n_steps=30)
    assert float(np.abs(m2.predict(seqs[:100]).cpu().numpy() - p_str).max()) < 0.005 * float(np.std(y))

    seqs6, y6 = _synth_mod(n=600)
    m6 = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)
    m6.fit(seqs6, y6, n_steps=30)
    arr6 = encode_qary_seqs(seqs6[:100], alphabet=MOD_5MC_ALPHABET)
    assert np.array_equal(m6.predict(arr6).cpu().numpy(), m6.predict(seqs6[:100]).cpu().numpy())
    with pytest.raises(ValueError):
        m6.predict(np.full((2, 22), 6, dtype=np.int64))


def test_vectorised_encoder_and_rolling_packer_match_naive():
    rng = np.random.default_rng(4)
    seqs = ["".join(rng.choice(list("ACGT"), size=17)) for _ in range(50)]
    enc = encode_seqs(seqs)
    assert enc.shape == (50, 17)
    for i, s in enumerate(seqs):
        assert np.array_equal(enc[i].numpy(), encode_seq(s))
        assert decode_seq(enc[i]) == s
    assert np.array_equal(encode_seqs([s.lower() for s in seqs]).numpy(), enc.numpy())
    with pytest.raises(ValueError):
        encode_seqs(["ACGT", "ACG"])
    with pytest.raises(ValueError):
        encode_seqs(["ACGT", "ACNT"])

    l = 5
    packed = pack_lmers_rolling(enc, q=4, l=l)
    naive = np.zeros((50, 17 - l + 1), dtype=np.int64)
    e = enc.numpy().astype(np.int64)
    for p in range(l):
        naive = naive * 4 + e[:, p : p + 17 - l + 1]
    assert np.array_equal(packed.numpy().astype(np.int64), naive)
    ref = extract_ref_lmers(enc, l=l).numpy().astype(np.int64)
    assert np.array_equal(ref[:, l - 1 :], naive) and not ref[:, : l - 1].any()

    seqs6 = ["".join(rng.choice(list(MOD_5MC_ALPHABET), size=12)) for _ in range(20)]
    d6 = encode_qary_seqs(seqs6, alphabet=MOD_5MC_ALPHABET).astype(np.int64)
    naive6 = np.zeros((20, 12 - 4 + 1), dtype=np.int64)
    for p in range(4):
        naive6 = naive6 * 6 + d6[:, p : p + 9]
    for dtype in (torch.long, torch.int32):
        got = extract_qary_lmers(seqs6, q=6, l=4, alphabet=MOD_5MC_ALPHABET, dtype=dtype)
        assert got.dtype == dtype and np.array_equal(got.numpy().astype(np.int64), naive6)
    assert np.array_equal(
        extract_qary_lmers(d6, q=6, l=4, alphabet=MOD_5MC_ALPHABET).numpy(), naive6
    )


# --------------------------------------------------------------------------- short motifs


def test_short_motif_scores_are_exact_for_every_model():
    dev = _device()
    seqs, y = _synth_dna(n=800)
    occ = OccupancyGkmModel(q=4, l=6, k=4, device=dev)
    occ.fit(seqs, y, n_steps=40)
    mots = ["TCCG", "CCGG", "TTCCG", "ACG"]
    got = occ.score_short_motifs(mots)
    np.testing.assert_allclose(got, _brute_short_scores(occ, mots, "ACGT", occ.c0), rtol=0, atol=2e-5 * (1 + abs(occ.c1)))
    # reverse-complement pairs score the same under an RC-symmetric model
    a, b = occ.score_short_motifs(["TTCCG", "CGGAA"])
    assert abs(a - b) < 1e-9
    # mixed lengths, including motifs of length >= l, are accepted in one call
    mixed = occ.score_short_motifs(["TCCG", "TTCCGG", "ATTCCGGT"])
    assert mixed.shape == (3,) and np.isfinite(mixed).all()
    assert mixed[0] == pytest.approx(got[0])

    lin = PrimalGkmModel(l=6, k=4, device=dev)
    lin.fit_ridge(seqs, y, lam=50.0)
    np.testing.assert_allclose(
        lin.score_short_motifs(mots), _brute_short_scores(lin, mots, "ACGT", lin.bias), rtol=0, atol=2e-5
    )

    seqs6, y6 = _synth_mod(n=700)
    mots6 = ["TTCM", "CWGAA", "CTT"]
    lin6 = QaryPrimalGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=5, k=3, device=dev)
    lin6.fit_ridge(seqs6, y6, lam=100.0)
    np.testing.assert_allclose(
        lin6.score_short_motifs(mots6),
        _brute_short_scores(lin6, mots6, MOD_5MC_ALPHABET, lin6.bias),
        rtol=0,
        atol=2e-5,
    )
    occ6 = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=5, k=3, device=dev)
    occ6.fit(seqs6, y6, n_steps=30)
    np.testing.assert_allclose(
        occ6.score_short_motifs(mots6),
        _brute_short_scores(occ6, mots6, MOD_5MC_ALPHABET, occ6.c0),
        rtol=0,
        atol=2e-5 * (1 + abs(occ6.c1)),
    )


def test_pwm_baseline_handles_row_order_units_and_mixed_motif_lengths():
    dev = _device()
    seqs, y = _synth_dna(n=900)
    order = np.argsort(y)  # worst case for a "first rows" calibration sample: all the weak probes first
    kw = dict(n_steps=120, n_restarts=2, seed=4)
    shuffled = BiophysicalPwmBaseline(q=4, motif_len=7, device=dev)
    shuffled.fit(seqs[:700], y[:700], **kw)
    by_y = BiophysicalPwmBaseline(q=4, motif_len=7, device=dev)
    by_y.fit([seqs[i] for i in order if i < 700], y[[i for i in order if i < 700]], **kw)
    scaled = BiophysicalPwmBaseline(q=4, motif_len=7, device=dev)
    info = scaled.fit(seqs[:700], 1000.0 * y[:700] + 500.0, **kw)
    assert "y_scale" in info and info["y_scale"] == pytest.approx(1000.0 * float(y[:700].std()), rel=1e-4)

    te, y_te = seqs[700:], y[700:]
    r_shuf = float(np.corrcoef(shuffled.predict(te).cpu().numpy(), y_te)[0, 1])
    r_by_y = float(np.corrcoef(by_y.predict(te).cpu().numpy(), y_te)[0, 1])
    r_scaled = float(np.corrcoef(scaled.predict(te).cpu().numpy(), y_te)[0, 1])
    assert r_shuf > 0.7
    assert r_by_y > r_shuf - 0.1
    assert r_scaled > r_shuf - 0.1

    scores = shuffled.score_short_motifs(["TTCCGGT", "TTCC", "ATTCCGGTA", "CC"])
    assert scores.shape == (4,) and np.isfinite(scores).all()


# --------------------------------------------------------------------------- checkpoints


def test_checkpoints_load_safely_and_keep_the_legacy_basis_meaning(tmp_path):
    dev = _device()
    seqs, y = _synth_dna(n=600)
    seqs6, y6 = _synth_mod(n=600)

    occ = OccupancyGkmModel(q=4, l=7, k=5, device=dev)
    occ.fit(seqs, y, n_steps=30)
    occ6 = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)
    occ6.fit(seqs6, y6, n_steps=30)
    lin6 = QaryPrimalGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=6, k=4, device=dev)
    lin6.fit_ridge(seqs6, y6, lam=100.0)
    lin4 = PrimalGkmModel(l=7, k=5, device=dev)
    lin4.fit_ridge(seqs, y, lam=50.0)

    for name, model, cls, probe in (
        ("occ4", occ, OccupancyGkmModel, seqs[:50]),
        ("occ6", occ6, OccupancyGkmModel, seqs6[:50]),
        ("lin6", lin6, QaryPrimalGkmModel, seqs6[:50]),
        ("lin4", lin4, PrimalGkmModel, seqs[:50]),
    ):
        path = tmp_path / f"{name}.pt"
        model.save(path)
        ref = model.predict(probe).cpu().numpy()

        # Only tensors and plain Python values are stored: the safe loader must be enough
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["basis_mode"] in ("gkm", "left_anchored", "full_span")
        assert ck["basis_mode"] == model.basis_mode
        assert load_checkpoint(path)["model_class"] == cls.__name__

        back = cls.load(path, device="cpu")
        assert back.basis_mode == model.basis_mode
        assert float(np.abs(back.predict(probe).numpy() - ref).max()) < 1e-5
        # a dict that was already read can be passed instead of the path
        assert float(np.abs(cls.load(ck, device="cpu").predict(probe).numpy() - ref).max()) < 1e-5

        # A checkpoint written before the explicit names existed says 'span_anchored': it must
        # resolve to what that name meant on this model's path, giving the same predictions.
        ck_old = dict(ck)
        ck_old["basis_mode"] = "span_anchored"
        old_path = tmp_path / f"{name}_legacy.pt"
        torch.save(ck_old, old_path)
        legacy = cls.load(old_path, device="cpu")
        assert legacy.basis_mode == model.basis_mode
        assert float(np.abs(legacy.predict(probe).numpy() - ref).max()) < 1e-5

    not_a_dict = tmp_path / "list.pt"
    torch.save([1, 2, 3], not_a_dict)
    with pytest.raises((ValueError, TypeError)):
        load_checkpoint(not_a_dict)

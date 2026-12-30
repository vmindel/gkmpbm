"""Gapped k-mer projections: parity with a brute-force reference, adjoint identities, basis names."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

import gkmpbm.lmer_table as LT
from gkmpbm import (
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    OccupancyGkmModel,
    PrimalGkmModel,
    QaryPrimalGkmModel,
    build_qary_gapped_masks,
    project_qary_gkm_to_lmer,
    project_qary_lmer_to_gkm,
    rc_qary_lmer_table,
)
from gkmpbm.lmer_table import (
    BASIS_MODES,
    GkmProjectFunction,
    build_gapped_kmer_masks,
    gapped_kmer_templates,
    project_gkm_to_lmer,
    project_lmer_to_gkm,
    resolve_basis_mode,
)
from gkmpbm.projection import SubsetSumProjector, motif_codes, short_motif_marginals


def _digits(q: int, l: int) -> np.ndarray:
    """(q^l, l) digits of every l-mer code, first base in column 0."""
    return np.array(list(itertools.product(range(q), repeat=l)), dtype=np.int64)


def _template_codes(kept: tuple[int, ...], q: int, l: int) -> np.ndarray:
    d = _digits(q, l)
    code = np.zeros(q**l, dtype=np.int64)
    for pos in kept:
        code = code * q + d[:, pos]
    return code


def _brute_forward(w: np.ndarray, kept_list, q: int, l: int) -> np.ndarray:
    out = np.zeros(q**l)
    for m, kept in enumerate(kept_list):
        out += w[m][_template_codes(kept, q, l)]
    return out


def _brute_adjoint(c: np.ndarray, kept_list, q: int, l: int, k: int) -> np.ndarray:
    out = np.zeros((len(kept_list), q**k))
    for m, kept in enumerate(kept_list):
        np.add.at(out[m], _template_codes(kept, q, l), c)
    return out


@pytest.mark.parametrize(
    "q,l,k,basis",
    [
        (4, 6, 4, "gkm"),
        (4, 6, 4, "left_anchored"),
        (4, 6, 4, "full_span"),
        (6, 5, 3, "left_anchored"),
        (6, 5, 3, "full_span"),
        (3, 5, 5, "gkm"),          # k == l: one template, no gaps
        (2, 7, 2, "full_span"),    # a single template keeping only the two ends
    ],
)
def test_projector_matches_brute_force_and_is_self_adjoint(q, l, k, basis):
    rng = np.random.default_rng(q * 100 + l * 10 + k)
    kept_list = gapped_kmer_templates(l, k, basis)
    proj = SubsetSumProjector(q, l, kept_list)
    w = rng.normal(size=(len(kept_list), q**k))
    c = rng.normal(size=q**l)

    v = proj.forward(torch.as_tensor(w)).numpy()
    g = proj.adjoint(torch.as_tensor(c)).numpy()
    assert v.shape == (q**l,) and g.shape == (len(kept_list), q**k)
    np.testing.assert_allclose(v, _brute_forward(w, kept_list, q, l), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g, _brute_adjoint(c, kept_list, q, l, k), rtol=1e-12, atol=1e-12)
    assert abs(float((v * c).sum()) - float((w * g).sum())) < 1e-9


@pytest.mark.parametrize("basis", ["gkm", "left_anchored", "full_span"])
def test_dna_projection_on_cpu_matches_brute_force(basis):
    l, k = 6, 4
    rng = np.random.default_rng(3)
    kept_np, gap_np = build_gapped_kmer_masks(l=l, k=k, basis_mode=basis)
    kept_list = gapped_kmer_templates(l, k, basis)
    kept = torch.as_tensor(kept_np)
    gap = torch.as_tensor(gap_np)
    w = rng.normal(size=(len(kept_list), 4**k))
    c = rng.normal(size=4**l)

    v = project_gkm_to_lmer(torch.as_tensor(w), kept, l=l, k=k, rc_symmetric=False)
    g = project_lmer_to_gkm(torch.as_tensor(c), kept, gap, l=l, k=k, rc_symmetric=False)
    assert v.dtype == torch.float64 and g.dtype == torch.float64
    np.testing.assert_allclose(v.numpy(), _brute_forward(w, kept_list, 4, l), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.numpy(), _brute_adjoint(c, kept_list, 4, l, k), rtol=1e-12, atol=1e-12)

    # The reverse-complement-symmetrised pair must still be mutually adjoint: <S M^T w, c> == <w, M S c>
    v_rc = project_gkm_to_lmer(torch.as_tensor(w), kept, l=l, k=k, rc_symmetric=True)
    g_rc = project_lmer_to_gkm(torch.as_tensor(c), kept, gap, l=l, k=k, rc_symmetric=True)
    assert abs(float((v_rc.numpy() * c).sum()) - float((w * g_rc.numpy()).sum())) < 1e-9


def test_dna_autograd_gradient_is_the_adjoint():
    l, k = 6, 4
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kept_np, gap_np = build_gapped_kmer_masks(l=l, k=k, basis_mode="left_anchored")
    kept = torch.as_tensor(kept_np, device=dev)
    gap = torch.as_tensor(gap_np, device=dev)
    gen = torch.Generator().manual_seed(0)
    w = torch.randn((kept_np.shape[0], 4**k), generator=gen).to(dev).requires_grad_(True)
    c = torch.randn((4**l,), generator=gen).to(dev)
    v = GkmProjectFunction.apply(w, kept, gap, l, k, True)
    (grad,) = torch.autograd.grad((v * c).sum(), w)
    expect = project_lmer_to_gkm(c, kept, gap, l=l, k=k, rc_symmetric=True)
    assert float((grad - expect).abs().max()) <= 1e-5 * float(expect.abs().max())


@pytest.mark.skipif(not (torch.cuda.is_available() and LT._HAS_TRITON), reason="needs CUDA and Triton")
@pytest.mark.parametrize("l,k,basis", [(8, 5, "left_anchored"), (8, 5, "full_span"), (9, 6, "gkm")])
def test_triton_kernels_match_the_projector(monkeypatch, l, k, basis):
    """Force both routes and compare: Triton (float32, CUDA) against the float64 pure-torch projector."""
    dev = torch.device("cuda")
    kept_np, gap_np = build_gapped_kmer_masks(l=l, k=k, basis_mode=basis)
    kept = torch.as_tensor(kept_np, device=dev)
    gap = torch.as_tensor(gap_np, device=dev)
    gen = torch.Generator().manual_seed(1)
    w = torch.randn((kept_np.shape[0], 4**k), generator=gen).to(dev)
    c = torch.randn((4**l,), generator=gen).to(dev)

    monkeypatch.setattr(LT, "_ADJOINT_TRITON_MAX_WORK", 1 << 62)
    monkeypatch.setattr(LT, "_FORWARD_TRITON_MAX_WORK", 1 << 62)
    v_tri = project_gkm_to_lmer(w, kept, l=l, k=k, rc_symmetric=False)
    g_tri = project_lmer_to_gkm(c, kept, gap, l=l, k=k, rc_symmetric=False)
    monkeypatch.setattr(LT, "_ADJOINT_TRITON_MAX_WORK", -1)
    monkeypatch.setattr(LT, "_FORWARD_TRITON_MAX_WORK", -1)
    v_proj32 = project_gkm_to_lmer(w, kept, l=l, k=k, rc_symmetric=False)
    g_proj32 = project_lmer_to_gkm(c, kept, gap, l=l, k=k, rc_symmetric=False)
    v_ref = project_gkm_to_lmer(w.double(), kept, l=l, k=k, rc_symmetric=False)
    g_ref = project_lmer_to_gkm(c.double(), kept, gap, l=l, k=k, rc_symmetric=False)

    assert v_tri.dtype == torch.float32 and v_ref.dtype == torch.float64
    for got, ref in ((v_tri, v_ref), (v_proj32, v_ref), (g_tri, g_ref), (g_proj32, g_ref)):
        assert float((got.double() - ref).abs().max()) <= 2e-5 * float(ref.abs().max())


def test_base_q_projection_matches_brute_force_with_rc():
    q, l, k = 6, 5, 3
    rng = np.random.default_rng(5)
    for basis in BASIS_MODES:
        masks = build_qary_gapped_masks(l, k, basis_mode=basis)
        kept_list = [kept for kept, _ in masks]
        assert kept_list == gapped_kmer_templates(l, k, basis)
        w = rng.normal(size=(len(masks), q**k))
        c = rng.normal(size=q**l)
        rc_idx = rc_qary_lmer_table(q, l, MOD_5MC_COMP)
        rc_np = rc_idx.numpy()

        v = project_qary_gkm_to_lmer(torch.as_tensor(w), masks, q=q, l=l, k=k, rc_idx=rc_idx).numpy()
        g = project_qary_lmer_to_gkm(torch.as_tensor(c), masks, q=q, l=l, k=k, rc_idx=rc_idx).numpy()
        v_ref = _brute_forward(w, kept_list, q, l)
        np.testing.assert_allclose(v, 0.5 * (v_ref + v_ref[rc_np]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            g, _brute_adjoint(0.5 * (c + c[rc_np]), kept_list, q, l, k), rtol=1e-12, atol=1e-12
        )


def test_basis_names_and_template_counts():
    assert len(gapped_kmer_templates(11, 7, "gkm")) == math.comb(11, 7) == 330
    assert len(gapped_kmer_templates(11, 7, "left_anchored")) == math.comb(10, 6) == 210
    assert len(gapped_kmer_templates(11, 7, "full_span")) == math.comb(9, 5) == 126
    assert all(t[0] == 0 for t in gapped_kmer_templates(8, 5, "left_anchored"))
    assert all(t[0] == 0 and t[-1] == 7 for t in gapped_kmer_templates(8, 5, "full_span"))
    # full_span is a subset of left_anchored
    assert set(gapped_kmer_templates(8, 5, "full_span")) <= set(gapped_kmer_templates(8, 5, "left_anchored"))

    assert resolve_basis_mode("span_anchored", "left_anchored") == "left_anchored"
    assert resolve_basis_mode("span_anchored", "full_span") == "full_span"
    with pytest.raises(ValueError):
        resolve_basis_mode("anchored", "full_span")

    # The legacy name keeps its historical per-path meaning; explicit names mean the same on both paths
    dna = OccupancyGkmModel(q=4, l=8, k=5, device="cpu")
    mod = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=8, k=5, device="cpu")
    assert (dna.basis_mode, dna.n_masks) == ("left_anchored", math.comb(7, 4))
    assert (mod.basis_mode, mod.n_masks) == ("full_span", math.comb(6, 3))
    for basis, n_expected in (("left_anchored", math.comb(7, 4)), ("full_span", math.comb(6, 3)), ("gkm", math.comb(8, 5))):
        assert OccupancyGkmModel(q=4, l=8, k=5, basis_mode=basis, device="cpu").n_masks == n_expected
        assert (
            OccupancyGkmModel(
                alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=8, k=5, basis_mode=basis, device="cpu"
            ).n_masks
            == n_expected
        )
        assert (
            QaryPrimalGkmModel(
                alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=8, k=5, basis_mode=basis, device="cpu"
            ).n_masks
            == n_expected
        )
        assert PrimalGkmModel(l=8, k=5, basis_mode=basis, device="cpu").n_masks == n_expected


def test_short_motif_marginals_match_brute_force():
    q, l, m = 3, 4, 2
    rng = np.random.default_rng(9)
    table = rng.normal(size=q**l)
    marg = short_motif_marginals(torch.as_tensor(table), q=q, l=l, m=m).numpy()
    d = _digits(q, l)
    for a in range(q):
        for b in range(q):
            expect = 0.0
            for off in range(l - m + 1):
                sel = (d[:, off] == a) & (d[:, off + 1] == b)
                expect += table[sel].mean()
            code = int(motif_codes(torch.tensor([[a, b]]), q)[0])
            assert code == a * q + b
            assert abs(marg[code] - expect) < 1e-12

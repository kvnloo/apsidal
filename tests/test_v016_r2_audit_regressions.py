"""Permanent regression tests for v0.16.0 smooth colocalization, multi-ancestry, and calibration invariants."""
from __future__ import annotations

import math

import typing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import apsidal
from apsidal._engine import Reference, _PyData


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def test_coloc_rho_continuity_no_1e6_cliff_or_h3_nonmonotonicity():
    """No discontinuous step at |rho| = 1e-6 and no H3 non-monotonicity or strong-H4 collapse."""
    # Multi-signal H4 straddle across rho = 0 -> 1.00e-6 -> 1.01e-6
    p = 200
    R = _ar1(p, 0.8)
    z1 = 10.0 * R[:, 30] + 5.5 * R[:, 120]
    z2 = 10.0 * R[:, 170] + 5.5 * R[:, 120]
    c0 = apsidal.coloc(z1, z2, R, rho_overlap=0.0, seed=1)
    c_lo = apsidal.coloc(z1, z2, R, rho_overlap=1.00e-6, seed=1)
    c_hi = apsidal.coloc(z1, z2, R, rho_overlap=1.01e-6, seed=1)
    assert abs(float(c0.pp_h4) - float(c_lo.pp_h4)) < 1e-5
    assert abs(float(c_lo.pp_h4) - float(c_hi.pp_h4)) < 1e-5
    assert abs(float(c0.pp_h3) - float(c_hi.pp_h3)) < 1e-5

    # Unlinked H3(5,5) & strong H4(6,6) rho probes
    p5 = 500
    R5 = _ar1(p5, 0.85)
    L5 = np.linalg.cholesky(R5)
    rng = np.random.default_rng(1234)
    e1, e2 = L5 @ rng.standard_normal(p5), L5 @ rng.standard_normal(p5)
    zh3_1 = 5.0 * R5[:, 100] + e1
    zh3_2 = 5.0 * R5[:, 350] + e2
    h3_0 = apsidal.coloc(zh3_1, zh3_2, R5, rho_overlap=0.0, seed=1)
    h3_hi = apsidal.coloc(zh3_1, zh3_2, R5, rho_overlap=1.1e-6, seed=1)
    assert abs(float(h3_0.pp_h3) - float(h3_hi.pp_h3)) < 1e-5
    assert abs(float(h3_0.pp_h1) - float(h3_hi.pp_h1)) < 1e-5

    zh4_1 = 6.0 * R5[:, 200] + e1
    zh4_2 = 6.0 * R5[:, 200] + 0.5 * e1 + np.sqrt(0.75) * e2
    h4_r05 = apsidal.coloc(zh4_1, zh4_2, R5, rho_overlap=0.5, seed=1)
    assert float(h4_r05.pp_h4) > 0.90


def test_coloc_sigma_continuity_no_125_cliff():
    """Smooth continuous log(sigma) EB shrinkage has no instantaneous cliff at sig = 1.25."""
    # Noise-scale straddle sc = 1.43947 -> 1.43997
    p = 200
    R = _ar1(p, 0.8)
    L = np.linalg.cholesky(R)
    rng = np.random.default_rng(7)
    e1, e2 = L @ rng.standard_normal(p), L @ rng.standard_normal(p)
    z2 = 6.0 * R[:, 60] + e2
    c_a = apsidal.coloc(5.2 * R[:, 60] + 1.43947 * e1, z2, R, rho_overlap=0.0, seed=1)
    c_b = apsidal.coloc(5.2 * R[:, 60] + 1.43997 * e1, z2, R, rho_overlap=0.0, seed=1)
    assert abs(float(c_a.pp_h4) - float(c_b.pp_h4)) < 0.05


def test_coloc_exact_perm_sign_flip_and_trait_swap_symmetry():
    """coloc() is exact to 0.0 (within 1e-12) under variant permutation, sign flip, and trait-order swap."""
    rng = np.random.default_rng(42)
    p = 80
    R = _ar1(p, 0.85)
    L = np.linalg.cholesky(R)
    z1 = 8.0 * R[:, 20] + 6.0 * R[:, 55] + L @ rng.standard_normal(p)
    z2 = 8.5 * R[:, 20] + 6.5 * R[:, 60] + L @ rng.standard_normal(p)

    base = apsidal.coloc(z1, z2, R, seed=1)
    swapped = apsidal.coloc(z2, z1, R, seed=1)
    assert abs(float(base.pp_h4) - float(swapped.pp_h4)) <= 1e-12
    assert abs(float(base.pp_h3) - float(swapped.pp_h3)) <= 1e-12
    assert abs(float(base.pp_h1) - float(swapped.pp_h2)) <= 1e-12

    perm = rng.permutation(p)
    sgn = rng.choice([-1.0, 1.0], size=p)
    c_perm = apsidal.coloc(z1[perm], z2[perm], R[np.ix_(perm, perm)], seed=1)
    c_sign = apsidal.coloc(z1 * sgn, z2 * sgn, (R * sgn[:, None]) * sgn[None, :], seed=1)
    assert abs(float(base.pp_h4) - float(c_perm.pp_h4)) <= 1e-12
    assert abs(float(base.pp_h4) - float(c_sign.pp_h4)) <= 1e-12


def test_coloc_multi_applies_continuous_inflation_scaling():
    """coloc_multi() applies the same continuous background-inflation scaling as coloc()."""
    p = 150
    R = _ar1(p, 0.7)
    L = np.linalg.cholesky(R)
    fps = 0
    for sd in range(10):
        rg = np.random.default_rng(500 + sd)
        e1 = L @ rg.standard_normal(p)
        e2 = 0.5 * e1 + np.sqrt(0.75) * (L @ rg.standard_normal(p))
        cm = apsidal.coloc_multi([np.sqrt(2.2) * e1, np.sqrt(2.2) * e2], R, trait_names=["A", "B"], seed=1)
        fps += int(float(cm["pairwise_pp_h4"][0, 1]) > 0.5)
    assert fps == 0


def test_finemap_multi_ancestry_all_masked_cohort_and_global_masked_variant_and_type_hints():
    """Co-occurring all-masked cohort + globally masked variant never crashes, and get_type_hints resolves."""
    hints = typing.get_type_hints(apsidal.finemap_multi_ancestry)
    assert "info_list" in hints

    p = 12
    R = _ar1(p, 0.7)
    z = 8.0 * R[:, 5]
    mk0 = np.ones(p, dtype=bool); mk0[0] = False
    mk1 = np.ones(p, dtype=bool); mk1[0] = False
    mk2 = np.zeros(p, dtype=bool)
    res = apsidal.finemap_multi_ancestry([z, z, z], [R, R, R], masks=[mk0, mk1, mk2], seed=1)
    assert res.pip.shape == (p,)
    assert res.pip[0] == 0.0
    assert res.diagnostics["pip_by_data"].shape == (3, p)
    assert np.all(res.diagnostics["pip_by_data"][2] == 0.0)
    assert res.outlier_prob.shape == (p,)

    # Single active cohort + info_list + globally masked variant
    info_ok = np.full(p, 0.9)
    res1 = apsidal.finemap_multi_ancestry(
        [z, z], [R, R], masks=[mk0, mk2], info_list=[info_ok, info_ok], seed=1
    )
    assert res1.pip.shape == (p,)
    assert res1.diagnostics["pip_by_data"].shape == (2, p)


def test_pydata_nest_positive_om2_and_pure_python_explicit_background():
    """_PyData(om2>0, nest=True) never raises AttributeError(self.ep) and honors explicit background > 0."""
    p = 20
    R = _ar1(p, 0.8)
    z = 7.0 * R[:, 8]
    n_vec = np.array([10000.0] * 10 + [2000.0] * 10)
    own = n_vec.max() / n_vec - 1.0
    ref = Reference(R)
    ord_ = np.arange(p, dtype=np.int32)
    sgn_ = np.ones(p, dtype=np.float64)
    pa, vis, re = ref.tree_python(ord_, sgn_, 0)
    kind = np.zeros(p, dtype=np.int8)
    A = np.array([0.0, 0.01])
    E = np.array([0.0, 0.01])
    U = np.array([0.0, 0.01])
    pd_obj = _PyData(
        ref, z, own, pa, vis, re, kind, ord_, sgn_,
        0.1, 0.05, 100.0, 0.01, 5.0, 1e-5, A, E, U,
        np.zeros((2, 2)), np.zeros(2),
    )
    lbf = pd_obj.single_signal_lbf()
    assert lbf.shape == (p,) and np.all(np.isfinite(lbf))

    # Explicit background > 0 in pure-Python backend runs cleanly and attenuates PIP vs background=0
    r0 = apsidal.finemap(z, R, n=n_vec, background=0.0, backend="numpy", seed=1)
    r_bg = apsidal.finemap(z, R, n=n_vec, background=0.5, backend="numpy", seed=1)
    assert np.all(np.isfinite(r_bg.pip))
    assert float(r_bg.pip.sum()) <= float(r0.pip.sum()) + 0.05


def test_single_locus_finemap_annotations_outlier_immunity():
    """Single-locus finemap(..., annotations=A) applies Blom standardization and resists 1e6 outliers."""
    p = 40
    R = _ar1(p, 0.85)
    z = 9.0 * R[:, 15]
    a_clean = np.linspace(-1.0, 1.0, p)
    a_clean[15] = 2.5
    a_out = a_clean.copy()
    a_out[0] = 1e6
    r_clean = apsidal.finemap(z, R, annotations=a_clean, seed=1)
    r_out = apsidal.finemap(z, R, annotations=a_out, seed=1)
    assert float(r_clean.pip[15]) > 0.7
    assert float(r_out.pip[15]) > 0.7


def test_link_genes_random_wrong_gene_chromatin_shrinkage_and_replicate_invariance():
    """Deduplicated two-sided v_cis * v_var shrinks random wrong-gene tables with 0 Top-1 flips."""
    pos = np.arange(0, 500_000, 1000, dtype=float)
    pip = np.zeros(len(pos))
    pip[100] = 0.90
    pip[101] = 0.08
    fm = SimpleNamespace(pip=pip, credible_sets=[{"indices": [100, 101], "coverage": 0.98}])
    genes = pd.DataFrame({
        "gene_id": [f"GENE{i}" for i in range(1, 11)],
        "start": [i * 50_000 for i in range(10)],
        "end": [i * 50_000 + 20_000 for i in range(10)],
        "tss": [i * 50_000 for i in range(10)],
    })
    base_top = apsidal.link_genes(fm, pos, genes)["gene_scores"][0]["gene_id"]
    kappas, flips = [], 0
    for sd in range(30):
        rng = np.random.default_rng(9000 + sd)
        starts = [99_500] + rng.integers(0, 490_000, size=19).tolist()
        ends = [s + 1000 for s in starts]
        gids = [f"GENE{int(rng.integers(1, 11))}" for _ in range(20)]
        chr_df = pd.DataFrame({"start": starts, "end": ends, "gene_id": gids, "p_link": np.full(20, 0.9)})
        r = apsidal.link_genes(fm, pos, genes, intaglio_links=chr_df)
        kappas.append(float(r["diagnostics"]["chromatin_eb_kappa"]))
        flips += int(r["gene_scores"][0]["gene_id"] != base_top)
    assert flips == 0
    assert float(np.median(kappas)) < 0.35


def test_coloc_high_sample_overlap_bivariate_h1_h2_h4() -> None:
    """Exact 2x2 bivariate H1/H2/H4 reconciliation preserves strong H4 at rho = 0.7..0.9 without H1/H2 leakage."""
    p = 60
    R = np.eye(p)
    for z_val in (6.0, 7.0):
        z1 = np.zeros(p)
        z2 = np.zeros(p)
        z1[20] = z_val
        z2[20] = z_val
        for rho in (0.5, 0.7, 0.8, 0.9):
            c = apsidal.coloc(z1, z2, R, rho_overlap=rho, seed=1)
            assert c.pp_h4 > 0.95, f"H4({z_val},{z_val})@rho={rho} collapsed to {c.pp_h4:.4f} (H1+H2={c.pp_h1+c.pp_h2:.4f})"
            assert (c.pp_h1 + c.pp_h2) < 0.05

    # Correlated H0(4.5, 4.2) at rho = 0.85 stays H0-dominant (not misrouted to H1+H2)
    z1_h0 = np.zeros(p)
    z2_h0 = np.zeros(p)
    z1_h0[20] = 4.5
    z2_h0[20] = 4.2
    c_h0 = apsidal.coloc(z1_h0, z2_h0, R, rho_overlap=0.85, seed=1)
    assert c_h0.pp_h0 > 0.50 and (c_h0.pp_h1 + c_h0.pp_h2) < 0.35, f"Correlated H0 leaked: {c_h0}"

    # Genuine H1 (beta1=6, beta2=0, +2-sigma correlated noise -> (8.0, 1.6)) at rho = 0.80 stays H1-dominant
    z1_h1 = np.zeros(p)
    z2_h1 = np.zeros(p)
    z1_h1[20] = 8.0
    z2_h1[20] = 1.6
    c_h1 = apsidal.coloc(z1_h1, z2_h1, R, rho_overlap=0.80, seed=1)
    assert c_h1.pp_h1 > 0.85 and c_h1.pp_h4 < 0.10, f"H1(8.0,1.6)@0.8 failed: {c_h1}"


def test_nested_near_duplicate_parent_h_below_1e4_parity() -> None:
    """Nested uneven-n (vary=2) with near-duplicate parent (h[k] < 1e-4, own[k] > 0) stays finite and consistent across backends."""
    p = 12
    r01 = math.sqrt(1.0 - 5e-5)
    R = np.eye(p)
    R[0, 1] = R[1, 0] = r01
    R[1, 2] = R[2, 1] = 0.85
    R[0, 2] = R[2, 0] = r01 * 0.85
    for j in range(3, p):
        R[j - 1, j] = R[j, j - 1] = 0.4
    w, V = np.linalg.eigh(R)
    R = (V * np.maximum(w, 1e-9)) @ V.T
    di = 1.0 / np.sqrt(np.diag(R))
    R = R * np.outer(di, di)
    R[0, 1] = R[1, 0] = r01
    np.fill_diagonal(R, 1.0)
    z = np.array([6.0, 5.95, 5.1, 0.8, -0.4, 0.3, -0.7, 0.2, 0.1, -0.2, 0.4, -0.3])
    n_vec = np.array([20000.0, 10000.0, 10000.0] + [15000.0] * (p - 3))
    res = apsidal.finemap(z, R, n=n_vec, seed=1)
    assert np.all(np.isfinite(res.pip))
    assert float(res.pip[0] + res.pip[1]) > 0.7


def test_coloc_backend_numpy_makes_zero_cpp_calls(monkeypatch) -> None:
    """apsidal.coloc(..., backend='numpy') must never call into libapsidal_core.so."""
    from apsidal import _engine, _native

    calls: list[str] = []

    def _forbid(*args, **kwargs):
        calls.append("cpp")
        raise AssertionError("backend='numpy' invoked native C++ library!")

    monkeypatch.setattr(_native, "get_library", _forbid)
    monkeypatch.setattr(_engine, "library", _forbid)

    rng = np.random.default_rng(2026)
    p = 50
    R = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    L = np.linalg.cholesky(R)
    z1 = 6.0 * R[:, 15] + L @ rng.standard_normal(p)
    z2 = 6.0 * R[:, 15] + L @ rng.standard_normal(p)
    res = apsidal.coloc(z1, z2, R, backend="numpy", seed=1)
    assert len(calls) == 0
    assert res.pp_h4 > 0.5

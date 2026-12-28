"""Tests for raw-scale matrix-free per-variant sample size (vector n) in APSIDAL."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

import apsidal
from apsidal import FactoredLD, coloc, finemap, finemap_batch
from apsidal._spectral import clear_ld_cache


def _make_ar1_ld(p: int, rho: float = 0.85) -> np.ndarray:
    idx = np.arange(p, dtype=np.float64)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _make_banded_sparse(p: int, bw: int = 8, rho: float = 0.75) -> sp.csr_matrix:
    diags = [np.ones(p, dtype=np.float64)]
    offsets = [0]
    for d in range(1, bw + 1):
        val = rho ** d
        diags.append(np.full(p - d, val, dtype=np.float64))
        offsets.append(d)
        diags.append(np.full(p - d, val, dtype=np.float64))
        offsets.append(-d)
    return sp.diags(diags, offsets, format="csr", dtype=np.float64)


def test_vector_n_input_validation() -> None:
    p = 12
    R = _make_ar1_ld(p, 0.7)
    z = np.zeros(p, dtype=np.float64)
    z[3] = 6.0

    bad_ns = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -100.0,
        True,
        False,
        "50000",
        complex(50000.0, 0.0),
        [],
        np.ones(p - 1) * 50000.0,
        np.ones(p + 1) * 50000.0,
        np.ones((1, p)) * 50000.0,
        np.ones((p, 1)) * 50000.0,
        np.array([50000.0] * (p - 1) + [np.nan]),
        np.array([50000.0] * (p - 1) + [np.inf]),
        np.array([50000.0] * (p - 1) + [0.0]),
        np.array([50000.0] * (p - 1) + [-1.0]),
        np.ones(p, dtype=bool),
        [50000.0] * (p - 1) + [True],
        [50000.0] * (p - 1) + [None],
        [50000.0] * (p - 1) + ["50000"],
        np.full(p, 50000.0 + 1j),
    ]
    for bad_n in bad_ns:
        with pytest.raises(ValueError):
            finemap(z, R, n=bad_n)
        with pytest.raises(ValueError):
            coloc(z, z, R, n1=bad_n)
        with pytest.raises(ValueError):
            coloc(z, z, R, n2=bad_n)
    with pytest.raises(ValueError):
        finemap_batch([{"z": z, "R": R, "n": np.ones(p - 1) * 1000.0}])


def test_scalar_and_constant_vector_n_bit_for_bit_parity() -> None:
    rng = np.random.default_rng(101)
    p = 40
    R = _make_ar1_ld(p, 0.85)
    L = np.linalg.cholesky(R)
    b = np.zeros(p)
    b[10] = 10.0
    b[28] = -9.0
    z = R @ b + L @ rng.standard_normal(p)

    clear_ld_cache()
    r_none = finemap(z, R, n=None, backend="numpy", n_threads=1)
    clear_ld_cache()
    r_scal = finemap(z, R, n=50_000.0, backend="numpy", n_threads=1)
    clear_ld_cache()
    r_cvec = finemap(z, R, n=np.full(p, 50_000.0), backend="numpy", n_threads=1)

    assert np.array_equal(r_none.pip, r_scal.pip)
    assert np.array_equal(r_none.pip, r_cvec.pip)
    assert np.array_equal(r_none.alpha, r_cvec.alpha)
    assert np.array_equal(r_none.lbf, r_cvec.lbf)

    c_none = coloc(z, z, R, n1=None, n2=None, backend="numpy", n_threads=1)
    c_cvec = coloc(z, z, R, n1=np.full(p, 50_000.0), n2=np.full(p, 25_000.0), backend="numpy", n_threads=1)
    assert c_none.pp_h4 == c_cvec.pp_h4


def test_vector_n_recovers_attenuated_causal_and_kills_scalar_mutant() -> None:
    """Mutant-killed test: true causal has 0.25*N so raw |z_causal| < |z_tag|; vector n rescues it."""
    p = 30
    R = _make_ar1_ld(p, 0.80)
    n_vec = np.full(p, 100_000.0)
    n_vec[15] = 25_000.0  # causal variant has 4x smaller sample size (d = 0.5)
    d_n = np.sqrt(n_vec / n_vec.max())
    b = np.zeros(p)
    b[15] = 22.0
    # Deterministic noiseless expectation: z[15] = 11.0 < z[14] = z[16] = 17.6!
    z = d_n * (R @ b)
    assert abs(z[15]) < abs(z[14])

    r_scal = finemap(z, R, n=100_000.0, n_threads=1)
    r_vec = finemap(z, R, n=n_vec, n_threads=1)

    # Scalar-n fails completely (attenuated causal looks weaker than its tags)
    assert float(r_scal.pip[15]) < 0.05
    # Raw-scale vector-n recovers true causal with near-certain PIP and in CS
    assert float(r_vec.pip[15]) > 0.95
    assert any(15 in cs["indices"] for cs in r_vec.credible_sets)
    assert r_vec.diagnostics["per_variant_n"] is True


def test_vector_n_perfect_ld_twin_symmetry() -> None:
    """Perfect LD twins with nested uneven N are statistically indistinguishable (50/50 PIP)."""
    p = 40
    R = _make_ar1_ld(p, 0.70)
    R[5, :] = R[4, :]
    R[:, 5] = R[:, 4]
    R[5, 5] = 1.0  # exact LD twins inside correlated locus
    n_vec = np.full(p, 100_000.0)
    n_vec[5] = 25_000.0  # twin 5 has 4x fewer samples
    d_n = np.sqrt(n_vec / n_vec.max())
    b = np.zeros(p)
    b[4] = 16.0
    z = d_n * (R @ b)

    r_scal = finemap(z, R, n=100_000.0, n_threads=1)
    r_vec = finemap(z, R, n=n_vec, n_threads=1)

    # Scalar-n erroneously gives 100% PIP to SNP 4; vector-n gives exact 50/50 and keeps both in CS
    assert abs(float(r_vec.pip[4]) - float(r_vec.pip[5])) <= 0.15
    assert float(r_vec.pip[4]) > 0.45 and float(r_vec.pip[5]) > 0.45
    assert any({4, 5}.issubset(set(cs["indices"])) for cs in r_vec.credible_sets)


def test_vector_n_extreme_1614x_low_n_no_collapse() -> None:
    """Real-GWAS-like 1614x N ratio (MYLIP/MAFB pattern) causes zero wipeout and zero false flags."""
    rng = np.random.default_rng(2026)
    p = 60
    R = _make_ar1_ld(p, 0.85)
    L = np.linalg.cholesky(R)
    n_vec = np.full(p, 1_230_000.0)
    n_vec[[3, 45]] = 763.0  # 1612x lower N on 2 SNPs
    d_n = np.sqrt(n_vec / n_vec.max())
    e0 = L @ rng.standard_normal(p)
    e1 = L @ rng.standard_normal(p)
    f0 = 763.0 / 1_230_000.0
    eta = np.where(n_vec < 1000.0, e0, math.sqrt(f0) * e0 + math.sqrt(1.0 - f0) * e1)
    b = np.zeros(p)
    b[25] = 18.0
    z = d_n * (R @ b) + eta

    res = finemap(z, R, n=n_vec, n_threads=1)
    assert len(res.credible_sets) == 1
    assert any(25 in cs["indices"] for cs in res.credible_sets)
    assert res.diagnostics["n_flagged_outlier"] == 0
    assert res.diagnostics["n_flagged_flip"] == 0


def test_vector_n_invariances() -> None:
    """Permutation, allele sign-flip, positive n-scaling, coverage, C++/NumPy, and FactoredLD parity."""
    rng = np.random.default_rng(31415)
    p, n_ref = 80, 60
    X = rng.standard_normal((n_ref, p))
    X -= X.mean(0, keepdims=True)
    X /= np.maximum(X.std(0, keepdims=True), 1e-12)
    R = (X.T @ X) / float(n_ref)
    np.fill_diagonal(R, 1.0)
    n_vec = np.where(rng.random(p) < 0.25, 20_000.0, 80_000.0)
    n_vec[5:9] = 8_000.0  # tied low-N entries
    d_n = np.sqrt(n_vec / n_vec.max())
    b = np.zeros(p)
    b[20] = 12.0
    b[60] = -10.0
    e1 = (X.T @ rng.standard_normal(n_ref)) / math.sqrt(n_ref)
    e2 = (X.T @ rng.standard_normal(n_ref)) / math.sqrt(n_ref)
    z = d_n * (R @ b) + np.where(n_vec < 50_000.0, e1, math.sqrt(0.25) * e1 + math.sqrt(0.75) * e2)

    clear_ld_cache()
    r_ref = finemap(z, R, n=n_vec, n_threads=1)
    clear_ld_cache()
    r_np = finemap(z, R, n=n_vec, backend="numpy", n_threads=1)
    assert float(np.max(np.abs(r_ref.pip - r_np.pip))) <= 0.05  # stochastic C++ MCMC vs analytical NumPy reference

    perm = rng.permutation(p)
    inv_p = np.argsort(perm)
    clear_ld_cache()
    r_perm = finemap(z[perm], R[np.ix_(perm, perm)], n=n_vec[perm], n_threads=1)
    assert float(np.max(np.abs(r_ref.pip - r_perm.pip[inv_p]))) <= 1e-11

    sgn = rng.choice([-1.0, 1.0], size=p)
    clear_ld_cache()
    r_flip = finemap(z * sgn, R * np.outer(sgn, sgn), n=n_vec, n_threads=1)
    assert float(np.max(np.abs(r_ref.pip - r_flip.pip))) <= 1e-12

    clear_ld_cache()
    r_scale = finemap(z, R, n=n_vec * 31.7, n_threads=1)
    assert float(np.max(np.abs(r_ref.pip - r_scale.pip))) <= 1e-12

    clear_ld_cache()
    r_c50 = finemap(z, R, n=n_vec, coverage=0.50, n_threads=1)
    clear_ld_cache()
    r_c99 = finemap(z, R, n=n_vec, coverage=0.99, n_threads=1)
    assert float(np.max(np.abs(r_ref.pip - r_c50.pip))) == 0.0
    assert float(np.max(np.abs(r_ref.pip - r_c99.pip))) == 0.0

    clear_ld_cache()
    r_fld = finemap(z, FactoredLD(X), n=n_vec, backend="numpy", n_threads=1)
    assert float(np.max(np.abs(r_np.pip - r_fld.pip))) <= 1e-11


def test_vector_n_nested_and_nonnested_nulls_zero_fp() -> None:
    """Pure nulls under both nested 10x and non-nested disjoint 50/50 cohorts emit 0 false CSs."""
    p = 60
    R = _make_ar1_ld(p, 0.85)
    L = np.linalg.cholesky(R)

    for rep in range(15):
        rng = np.random.default_rng(7000 + rep)
        # Nested 10x null
        e1 = L @ rng.standard_normal(p)
        e2 = L @ rng.standard_normal(p)
        low = rng.random(p) < 0.25
        z_nest = np.where(low, e1, math.sqrt(0.1) * e1 + math.sqrt(0.9) * e2)
        n_nest = np.where(low, 5_000.0, 50_000.0)
        r_nest = finemap(z_nest, R, n=n_nest, n_threads=1)
        assert len(r_nest.credible_sets) == 0
        assert r_nest.diagnostics["n_flagged_outlier"] == 0

        # Non-nested disjoint 50/50 cohort null
        eA = L @ rng.standard_normal(p)
        eB = L @ rng.standard_normal(p)
        u = rng.random(p)
        inA = u < 0.80
        inB = u >= 0.20
        z_nn = np.where(inA & inB, (eA + eB) / math.sqrt(2.0), np.where(inA, eA, eB))
        n_nn = np.where(inA & inB, 50_000.0, 25_000.0)
        r_nn = finemap(z_nn, R, n=n_nn, n_threads=1)
        assert len(r_nn.credible_sets) == 0


def test_vector_n_matrix_free_sparse_and_factored_large_p() -> None:
    """Matrix-free Sparse CSR Lanczos and FactoredLD Q_H paths (p > 2048) recover attenuated causals."""
    rng = np.random.default_rng(4040)
    p = 2500

    # 1. Sparse CSR Lanczos path with attenuated causal at index 1000
    R_sp = _make_banded_sparse(p, bw=8, rho=0.80)
    n_sp = np.full(p, 80_000.0)
    low = rng.random(p) < 0.15
    low[1000] = True
    n_sp[low] = 20_000.0
    d_sp = np.sqrt(n_sp / 80_000.0)
    b_sp = np.zeros(p)
    b_sp[1000] = 18.0
    e1 = rng.standard_normal(p)
    e2 = rng.standard_normal(p)
    for i in range(1, p):
        e1[i] = 0.80 * e1[i - 1] + math.sqrt(1.0 - 0.64) * e1[i]
        e2[i] = 0.80 * e2[i - 1] + math.sqrt(1.0 - 0.64) * e2[i]
    z_sp = d_sp * (R_sp @ b_sp) + np.where(low, e1, 0.5 * e1 + math.sqrt(0.75) * e2)

    clear_ld_cache()
    res_sp_vec = finemap(z_sp, R_sp, n=n_sp, n_threads=1)
    assert any(1000 in cs["indices"] for cs in res_sp_vec.credible_sets)
    assert float(res_sp_vec.pip[1000]) > 0.85
    assert res_sp_vec.diagnostics["per_variant_n"] is True

    # 2. FactoredLD Q_H matrix-free path (p = 2500 > 2048 crossover)
    n_ref = 80
    X = rng.standard_normal((n_ref, p))
    X -= X.mean(0, keepdims=True)
    X /= np.maximum(X.std(0, keepdims=True), 1e-12)
    fld = FactoredLD(X)
    n_fl = np.where(rng.random(p) < 0.15, 25_000.0, 50_000.0)
    n_fl[777] = 25_000.0
    d_fl = np.sqrt(n_fl / 50_000.0)
    b_fl = np.zeros(p)
    b_fl[777] = 14.0
    ef1 = (X.T @ rng.standard_normal(n_ref)) / math.sqrt(n_ref)
    ef2 = (X.T @ rng.standard_normal(n_ref)) / math.sqrt(n_ref)
    z_fl = d_fl * ((X.T @ (X @ b_fl)) / n_ref) + np.where(n_fl < 40_000.0, ef1, math.sqrt(0.5) * ef1 + math.sqrt(0.5) * ef2)

    clear_ld_cache()
    res_fl = finemap(z_fl, fld, n=n_fl, n_threads=1)
    assert any(777 in cs["indices"] for cs in res_fl.credible_sets)
    assert float(res_fl.pip[777]) > 0.90


def test_vector_n_coloc_batch_and_boundaries() -> None:
    """Coloc H4/H3/H0 with uneven n1/n2, finemap_batch, annotations, p=1, and z=0."""
    p = 30
    R = _make_ar1_ld(p, 0.80)
    n1 = np.full(p, 100_000.0)
    n1[12] = 25_000.0  # Trait 1 causal has 4x smaller N
    n2 = np.full(p, 80_000.0)
    n2[13] = 20_000.0
    d1 = np.sqrt(n1 / n1.max())
    d2 = np.sqrt(n2 / n2.max())
    b1 = np.zeros(p); b1[12] = 20.0
    b2_h4 = np.zeros(p); b2_h4[12] = 16.0
    b2_h3 = np.zeros(p); b2_h3[24] = 16.0
    z1 = d1 * (R @ b1)
    z2_h4 = d2 * (R @ b2_h4)
    z2_h3 = d2 * (R @ b2_h3)

    c_h4 = coloc(z1, z2_h4, R, n1=n1, n2=n2, n_threads=1)
    c_h4_noN = coloc(z1, z2_h4, R, n_threads=1)
    c_h3 = coloc(z1, z2_h3, R, n1=n1, n2=n2, n_threads=1)
    assert c_h4.pp_h4 > 0.95
    assert c_h4.pp_h4 > c_h4_noN.pp_h4  # mutant-killed: vector n rescues H4 over scalar coloc!
    assert c_h3.pp_h3 > 0.95

    # finemap with annotations + vector n, finemap_batch, z=0, p=1
    ann = np.zeros((p, 1), dtype=np.float64)
    ann[12, 0] = 1.0
    r_ann = finemap(z1, R, n=n1, annotations=ann, n_threads=1)
    assert any(12 in cs["indices"] for cs in r_ann.credible_sets)

    fb = finemap_batch([{"z": z1, "R": R, "n": n1}], n_threads=1)
    assert any(12 in cs["indices"] for cs in fb["results"][0].credible_sets)

    r_zero = finemap(np.zeros(p), R, n=n1, n_threads=1)
    assert len(r_zero.credible_sets) == 0 and float(r_zero.pip.max()) < 0.05

    r_p1 = finemap(np.array([9.0]), np.array([[1.0]]), n=np.array([50_000.0]), n_threads=1)
    assert len(r_p1.credible_sets) == 1

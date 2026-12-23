"""Regression tests for matrix-free squared-LD matmat and bounded coloc() memory."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from apsidal import FactoredLD, coloc, finemap
from apsidal._spectral import prepare_spectral_ld


def _standardized_panel(
    n_ref: int,
    p: int,
    *,
    seed: int,
    n_iso: int = 0,
    perturb: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_ref, p))
    X -= X.mean(axis=0, keepdims=True)
    X /= np.sqrt(np.mean(X * X, axis=0))
    if perturb > 0.0:
        X *= np.sqrt(1.0 + rng.uniform(-perturb, perturb, size=p))
    if n_iso > 0:
        X[:, :n_iso] = 0.0
    return X


def _banded_sparse_ld(p: int, bw: int, rho: float = 0.6) -> sp.csr_matrix:
    diags = (
        [np.ones(p, dtype=np.float64)]
        + [np.full(p - k, rho ** k, dtype=np.float64) for k in range(1, bw + 1)]
        + [np.full(p - k, rho ** k, dtype=np.float64) for k in range(1, bw + 1)]
    )
    offs = [0] + list(range(1, bw + 1)) + list(range(-1, -(bw + 1), -1))
    return sp.diags(diags, offs, shape=(p, p), format="csr")


@pytest.mark.parametrize(
    ("n_ref", "p", "n_iso", "perturb", "density"),
    [
        (40, 300, 0, 0.0, 1.0),     # Gram path, full dense V
        (40, 300, 15, 0.0, 1.0),    # Gram path, isolated zero columns
        (40, 300, 5, 8e-4, 1.0),    # Gram path, perturbed col_var within 1e-3
        (40, 300, 5, 0.0, 0.6),     # Gram path, partial non-zeros
        (40, 300, 5, 0.0, 0.05),    # Column-tiled path, sparse non-zeros
        (120, 80, 5, 0.0, 1.0),     # Column-tiled path, n_ref >= p
        (20, 50, 50, 0.0, 1.0),     # All-isolated identity panel
        (10, 1, 0, 0.0, 1.0),       # Single-variant boundary
    ],
)
def test_factored_r_sq_matmat_parity(
    n_ref: int,
    p: int,
    n_iso: int,
    perturb: float,
    density: float,
) -> None:
    rng = np.random.default_rng(101 + n_ref + p)
    X = _standardized_panel(n_ref, p, seed=17 + p, n_iso=n_iso, perturb=perturb)
    fld = FactoredLD(X)
    R_full = fld.columns(np.arange(p))

    V = rng.standard_normal((p, 3))
    if density < 1.0:
        V *= rng.random(V.shape) < density
    # Ensure Fortran-order (like am2.T in coloc) also matches identically.
    V_f = np.asfortranarray(V)

    ref = (R_full * R_full) @ V
    got = fld.r_sq_matmat(V_f)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    assert fld.r_sq_matmat(np.zeros((p, 0), dtype=np.float64)).shape == (p, 0)
    np.testing.assert_array_equal(fld.r_sq_matmat(np.zeros((p, 2), dtype=np.float64)), 0.0)


def test_spectral_r_sq_matmat_all_backends_and_readonly_linop() -> None:
    rng = np.random.default_rng(202)
    p = 180
    A_csr = _banded_sparse_ld(p, bw=6, rho=0.55)
    R_dense = A_csr.toarray()
    V = rng.standard_normal((p, 4))
    V[rng.random(V.shape) < 0.35] = 0.0
    ref = (R_dense * R_dense) @ V

    spec_dense = prepare_spectral_ld(R_dense)
    np.testing.assert_allclose(spec_dense.r_sq_matmat(V), ref, rtol=1e-13, atol=1e-13)

    for sparse_cls in (sp.csr_matrix, sp.csr_array, sp.csc_matrix, sp.coo_matrix):
        spec_sp = prepare_spectral_ld(sparse_cls(A_csr))
        np.testing.assert_allclose(spec_sp.r_sq_matmat(V), ref, rtol=1e-13, atol=1e-13)

    def ro_matvec(v: np.ndarray) -> np.ndarray:
        out = np.asarray(A_csr @ v, dtype=np.float64).ravel()
        out.setflags(write=False)
        return out

    lo = LinearOperator((p, p), matvec=ro_matvec, matmat=lambda M: A_csr @ M, dtype=np.float64)
    spec_lo = prepare_spectral_ld(lo)
    np.testing.assert_allclose(spec_lo.r_sq_matmat(V), ref, rtol=1e-13, atol=1e-13)

    with pytest.raises(ValueError, match="Expected V with shape"):
        spec_dense.r_sq_matmat(np.ones(p, dtype=np.float64))
    with pytest.raises(ValueError, match="Expected V with shape"):
        spec_dense.r_sq_matmat(np.ones((p + 1, 2), dtype=np.float64))


@pytest.mark.parametrize("rho_overlap", [0.0, 0.3])
def test_coloc_multisignal_matrix_free_dense_parity(rho_overlap: float) -> None:
    rng = np.random.default_rng(303)
    p = 240
    n_ref = 48
    X = _standardized_panel(n_ref, p, seed=31, n_iso=8)
    fld = FactoredLD(X)
    R_dense = fld.columns(np.arange(p))

    e1 = np.zeros(p, dtype=np.float64)
    e2 = np.zeros(p, dtype=np.float64)
    e1[40] = 7.5
    e1[140] = 7.0
    e2[40] = 7.2
    e2[200] = 6.8
    z1 = R_dense @ e1 + rng.normal(0.0, 0.3, size=p)
    z2 = R_dense @ e2 + rng.normal(0.0, 0.3, size=p)

    spec_d = prepare_spectral_ld(R_dense)
    spec_f = prepare_spectral_ld(fld)
    f1_d = finemap(z1, spec_d)
    f2_d = finemap(z2, spec_d)
    assert f1_d.alpha.shape[0] >= 2 and f2_d.alpha.shape[0] >= 2

    res_d = coloc(z1, z2, spec_d, fit1=f1_d, fit2=f2_d, rho_overlap=rho_overlap)
    res_f = coloc(z1, z2, spec_f, fit1=f1_d, fit2=f2_d, rho_overlap=rho_overlap)

    for attr in ("pp_h0", "pp_h1", "pp_h2", "pp_h3", "pp_h4"):
        assert abs(getattr(res_f, attr) - getattr(res_d, attr)) < 1e-11
    np.testing.assert_allclose(res_f.snp_pp_h4, res_d.snp_pp_h4, rtol=1e-11, atol=1e-11)

    # Sparse & LinearOperator parity on banded LD with L >= 2
    A_sp = _banded_sparse_ld(p, bw=8, rho=0.65)
    A_d = A_sp.toarray()
    z1_s = A_d @ e1 + rng.normal(0.0, 0.3, size=p)
    z2_s = A_d @ e2 + rng.normal(0.0, 0.3, size=p)
    spec_ad = prepare_spectral_ld(A_d)
    spec_as = prepare_spectral_ld(A_sp)
    spec_lo = prepare_spectral_ld(
        LinearOperator((p, p), matvec=lambda v: A_sp @ v, matmat=lambda M: A_sp @ M, dtype=np.float64)
    )
    f1_s = finemap(z1_s, spec_ad)
    f2_s = finemap(z2_s, spec_ad)
    assert f1_s.alpha.shape[0] >= 2 and f2_s.alpha.shape[0] >= 2

    res_ad = coloc(z1_s, z2_s, spec_ad, fit1=f1_s, fit2=f2_s, rho_overlap=rho_overlap)
    for res_mf in (
        coloc(z1_s, z2_s, spec_as, fit1=f1_s, fit2=f2_s, rho_overlap=rho_overlap),
        coloc(z1_s, z2_s, spec_lo, fit1=f1_s, fit2=f2_s, rho_overlap=rho_overlap),
    ):
        for attr in ("pp_h0", "pp_h1", "pp_h2", "pp_h3", "pp_h4"):
            assert abs(getattr(res_mf, attr) - getattr(res_ad, attr)) < 1e-11
        np.testing.assert_allclose(res_mf.snp_pp_h4, res_ad.snp_pp_h4, rtol=1e-11, atol=1e-11)


def test_coloc_factored_sign_and_permutation_invariance() -> None:
    rng = np.random.default_rng(404)
    p = 200
    X = _standardized_panel(40, p, seed=41, n_iso=6)
    fld = FactoredLD(X)
    spec = prepare_spectral_ld(fld)
    e1 = np.zeros(p); e1[30] = 7.5; e1[120] = 7.0
    e2 = np.zeros(p); e2[30] = 7.2; e2[160] = 6.8
    z1 = spec.rmatvec(e1) + rng.normal(0.0, 0.3, size=p)
    z2 = spec.rmatvec(e2) + rng.normal(0.0, 0.3, size=p)

    res_base = coloc(z1, z2, spec, rho_overlap=0.0)

    signs = rng.choice([-1.0, 1.0], size=p)
    res_flip = coloc(z1 * signs, z2 * signs, FactoredLD(X * signs[None, :]), rho_overlap=0.0)
    assert abs(res_flip.pp_h4 - res_base.pp_h4) < 1e-10
    np.testing.assert_allclose(res_flip.snp_pp_h4, res_base.snp_pp_h4, rtol=1e-10, atol=1e-10)

    perm = rng.permutation(p)
    inv_perm = np.argsort(perm)
    res_perm = coloc(z1[perm], z2[perm], FactoredLD(X[:, perm]), rho_overlap=0.0)
    assert abs(res_perm.pp_h4 - res_base.pp_h4) < 1e-10
    np.testing.assert_allclose(res_perm.snp_pp_h4[inv_perm], res_base.snp_pp_h4, rtol=1e-10, atol=1e-10)


def test_coloc_factored_bounded_peak_memory() -> None:
    """FactoredLD coloc() with L >= 2 must not materialize a dense p x p matrix."""
    rng = np.random.default_rng(505)
    p = 3000
    n_ref = 120
    X = _standardized_panel(n_ref, p, seed=51, n_iso=10)
    spec = prepare_spectral_ld(FactoredLD(X))

    e1 = np.zeros(p, dtype=np.float64)
    e2 = np.zeros(p, dtype=np.float64)
    e1[100] = 7.5
    e1[1500] = 7.2
    e2[100] = 7.4
    e2[2400] = 7.1
    z1 = spec.rmatvec(e1) + (X.T @ rng.standard_normal(n_ref)) / np.sqrt(float(n_ref))
    z2 = spec.rmatvec(e2) + (X.T @ rng.standard_normal(n_ref)) / np.sqrt(float(n_ref))

    f1 = finemap(z1, spec)
    f2 = finemap(z2, spec)
    assert f1.alpha.shape[0] >= 2 and f2.alpha.shape[0] >= 2
    # Confirm softmax support is dense (q_alpha > 1e-12 across nearly all p variants).
    assert max(int(np.sum(a > 1e-12)) for a in f1.alpha) > p // 2

    tracemalloc.start()
    try:
        res = coloc(z1, z2, spec, fit1=f1, fit2=f2, rho_overlap=0.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    dense_p2_bytes = 8 * p * p  # 72 MB for a single p x p copy (144 MB with cols * cols)
    assert res.pp_h4 > 0.5
    assert peak_bytes < dense_p2_bytes // 3, (
        f"FactoredLD coloc() peak allocation {peak_bytes / 1e6:.1f} MB approached dense "
        f"p x p ({dense_p2_bytes / 1e6:.1f} MB)"
    )


def test_coloc_sparse_bounded_peak_memory() -> None:
    """scipy.sparse coloc() with L >= 2 must not densify p x p columns."""
    rng = np.random.default_rng(606)
    p = 3000
    R_sp = _banded_sparse_ld(p, bw=15, rho=0.6)
    spec = prepare_spectral_ld(R_sp)

    e1 = np.zeros(p, dtype=np.float64)
    e2 = np.zeros(p, dtype=np.float64)
    e1[100] = 7.5
    e1[1500] = 7.0
    e2[100] = 7.2
    e2[2400] = 6.8
    z1 = spec.rmatvec(e1) + rng.normal(0.0, 0.5, size=p)
    z2 = spec.rmatvec(e2) + rng.normal(0.0, 0.5, size=p)

    f1 = finemap(z1, spec)
    f2 = finemap(z2, spec)
    assert f1.alpha.shape[0] >= 2 and f2.alpha.shape[0] >= 2
    assert int(np.sum(f1.alpha[0] > 1e-12)) > p // 2

    tracemalloc.start()
    try:
        res = coloc(z1, z2, spec, fit1=f1, fit2=f2, rho_overlap=0.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    dense_p2_bytes = 8 * p * p
    assert res.pp_h4 > 0.5
    assert peak_bytes < dense_p2_bytes // 3, (
        f"Sparse coloc() peak allocation {peak_bytes / 1e6:.1f} MB approached dense "
        f"p x p ({dense_p2_bytes / 1e6:.1f} MB)"
    )


def test_coloc_linop_bounded_peak_memory_and_dedup_matvec() -> None:
    """LinearOperator coloc() with L >= 2 streams columns without p x p buffers or duplicate matvecs."""
    rng = np.random.default_rng(707)
    p = 1000
    R_sp = _banded_sparse_ld(p, bw=6, rho=0.6)
    mv_calls = [0]

    def counting_mv(v: np.ndarray) -> np.ndarray:
        mv_calls[0] += 1
        return np.asarray(R_sp @ v, dtype=np.float64).ravel()

    lo = LinearOperator((p, p), matvec=counting_mv, matmat=lambda M: R_sp @ M, dtype=np.float64)
    spec = prepare_spectral_ld(lo)

    e1 = np.zeros(p, dtype=np.float64)
    e2 = np.zeros(p, dtype=np.float64)
    e1[80] = 7.5
    e1[500] = 7.0
    e2[80] = 7.2
    e2[850] = 6.8
    z1 = np.asarray(R_sp @ e1, dtype=np.float64) + rng.normal(0.0, 0.5, size=p)
    z2 = np.asarray(R_sp @ e2, dtype=np.float64) + rng.normal(0.0, 0.5, size=p)

    f1 = finemap(z1, spec)
    f2 = finemap(z2, spec)
    assert f1.alpha.shape[0] >= 2 and f2.alpha.shape[0] >= 2
    assert int(np.sum(f1.alpha[0] > 1e-12)) > p // 2

    mv_calls[0] = 0
    tracemalloc.start()
    try:
        res = coloc(z1, z2, spec, fit1=f1, fit2=f2, rho_overlap=0.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    dense_p2_bytes = 8 * p * p  # 8 MB for a single p x p copy (16 MB with cols * cols)
    assert res.pp_h4 > 0.5
    assert peak_bytes < dense_p2_bytes // 2, (
        f"LinearOperator coloc() peak allocation {peak_bytes / 1e6:.1f} MB approached dense "
        f"p x p ({dense_p2_bytes / 1e6:.1f} MB)"
    )
    # One pass over union(nz) per trait (<= 2 * p), whereas unpatched calls matvec L1*p + L2*p >= 4*p times.
    assert mv_calls[0] <= 2 * p + 64, (
        f"Expected deduplicated LinearOperator matvecs <= {2 * p + 64}, got {mv_calls[0]}"
    )

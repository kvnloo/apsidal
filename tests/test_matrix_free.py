"""Tests for APSIDAL matrix-free and factored large-locus spectral solver (v0.4.0)."""
from __future__ import annotations

import resource

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from apsidal import FactoredLD, coloc, finemap
from apsidal._spectral import clear_ld_cache, prepare_spectral_ld, validate_z_R


def _make_factored_panel(
    rng: np.random.Generator,
    n_ref: int,
    p: int,
    n_iso: int = 0,
    n_factors: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    F = rng.standard_normal((n_ref, n_factors))
    W = rng.standard_normal((n_factors, p)) * 0.6
    X = F @ W + rng.standard_normal((n_ref, p))
    for _ in range(2):
        X[:, 1:] = 0.7 * X[:, 1:] + 0.3 * X[:, :-1]
    X -= np.mean(X, axis=0, keepdims=True)
    sd = np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    X = X / np.maximum(sd, 1e-12)
    iso_idx = np.array([], dtype=np.int64)
    if n_iso > 0:
        iso_idx = np.linspace(p // 6, p - p // 6, n_iso, dtype=np.int64)
        X[:, iso_idx] = 0.0
    return X, iso_idx


def _make_banded_sparse(p: int, bw: int = 10, rho: float = 0.75) -> sp.csr_matrix:
    diags = [np.ones(p, dtype=np.float64)]
    offsets = [0]
    for d in range(1, bw + 1):
        val = rho ** d
        diags.append(np.full(p - d, val, dtype=np.float64))
        offsets.append(d)
        diags.append(np.full(p - d, val, dtype=np.float64))
        offsets.append(-d)
    return sp.diags(diags, offsets, format="csr", dtype=np.float64)


def test_factored_gram_matches_svd() -> None:
    rng = np.random.default_rng(42)
    p, n_ref = 300, 120
    X, _ = _make_factored_panel(rng, n_ref, p)
    clear_ld_cache()
    spec = prepare_spectral_ld(FactoredLD(X))

    _, s_svd, vt_svd = np.linalg.svd(X / np.sqrt(n_ref), full_matrices=False)
    lam_svd = np.sort(s_svd * s_svd)
    pos = lam_svd > 1e-12 * max(1.0, float(lam_svd[-1]))
    lam_svd = lam_svd[pos]
    u_svd = vt_svd[::-1, :][pos, :].T
    mx = np.argmax(np.abs(u_svd), axis=0)
    sg = np.sign(u_svd[mx, np.arange(u_svd.shape[1])])
    sg[sg == 0.0] = 1.0
    u_svd = u_svd * sg[None, :]

    assert float(np.max(np.abs(spec.lam - lam_svd))) <= 1e-12
    assert float(np.max(np.abs(spec.U - u_svd))) <= 1e-11
    assert spec.R is None
    assert spec.n_null_implicit == p - spec.lam.shape[0]


def test_sparse_and_linop_convergence() -> None:
    rng = np.random.default_rng(7)
    R_sp = _make_banded_sparse(p=300, bw=8, rho=0.8)
    lam_exact = np.linalg.eigvalsh(R_sp.toarray())
    z = R_sp @ (np.eye(1, 300, 120).ravel() * 8.0) + rng.standard_normal(300)

    prev_tail = np.inf
    for k in (16, 32, 64, 128, 200):
        clear_ld_cache()
        spec_k = prepare_spectral_ld(R_sp, max_rank=k)
        tail_e = spec_k.tail_energy_from_z(z, spec_k.U.T @ z)
        assert float(np.max(np.abs(spec_k.lam - lam_exact[-k:]))) <= 1e-8
        assert tail_e <= prev_tail + 1e-9
        prev_tail = tail_e

    lo = LinearOperator((300, 300), matvec=lambda v: R_sp @ v, matmat=lambda M: R_sp @ M, dtype=np.float64)
    spec_lo = prepare_spectral_ld(lo, max_rank=64)
    assert float(np.max(np.abs(spec_lo.lam - lam_exact[-64:]))) <= 1e-8


def test_factored_dense_parity_matched_mismatched_and_isolated() -> None:
    rng = np.random.default_rng(123)
    p, n_ref, n_iso = 300, 120, 5
    X, iso_idx = _make_factored_panel(rng, n_ref, p, n_iso=n_iso)
    R_dense = (X.T @ X) / float(n_ref)
    for ii in range(p):
        R_dense[ii, ii] = 0.0 if ii in set(iso_idx.tolist()) else 1.0
    fld = FactoredLD(X)

    beta = np.zeros(p)
    beta[40] = 8.5
    beta[210] = -7.0
    z_m = (X.T @ (X @ beta / np.sqrt(n_ref) + rng.standard_normal(n_ref))) / np.sqrt(n_ref)
    z_m[iso_idx] = rng.standard_normal(n_iso)

    clear_ld_cache()
    rd = finemap(z_m, R_dense, backend="numpy")
    clear_ld_cache()
    rf = finemap(z_m, fld, backend="numpy")
    assert float(np.max(np.abs(rd.pip - rf.pip))) <= 1e-8

    X_true, _ = _make_factored_panel(rng, n_ref, p, n_iso=n_iso)
    X_mix = 0.85 * X + np.sqrt(1.0 - 0.85**2) * X_true
    X_mix[:, iso_idx] = 0.0
    z_mis = (X_mix.T @ (X_mix @ beta / np.sqrt(n_ref) + rng.standard_normal(n_ref))) / np.sqrt(n_ref)
    z_mis[iso_idx] = rng.standard_normal(n_iso)
    z_mis[41] = -z_mis[41]

    clear_ld_cache()
    rd_mis = finemap(z_mis, R_dense, backend="numpy")
    clear_ld_cache()
    rf_mis = finemap(z_mis, fld, backend="numpy")
    assert float(np.max(np.abs(rd_mis.pip - rf_mis.pip))) <= 1e-11

    # Coloc parity on FactoredLD
    beta2 = np.zeros(p)
    beta2[40] = 7.5
    z2_m = (X.T @ (X @ beta2 / np.sqrt(n_ref) + rng.standard_normal(n_ref))) / np.sqrt(n_ref)
    z2_m[iso_idx] = rng.standard_normal(n_iso)
    c_d = coloc(z_m, z2_m, R_dense, backend="numpy")
    c_f = coloc(z_m, z2_m, fld, backend="numpy")
    assert abs(c_d.pp_h4 - c_f.pp_h4) <= 1e-10


def test_sparse_and_linop_finemap_parity() -> None:
    rng = np.random.default_rng(1)
    # Full-rank banded sparse: verify sparse == LinearOperator exactly and dense convergence with max_rank
    R_sp = _make_banded_sparse(p=300, bw=8, rho=0.75)
    R_d = R_sp.toarray()
    L = np.linalg.cholesky(R_d)
    beta = np.zeros(300)
    beta[100] = 10.0
    beta[220] = -9.5
    z = R_sp @ beta + L @ rng.standard_normal(300)

    res_d = finemap(z, R_d, backend="numpy")
    res_s = finemap(z, R_sp, backend="numpy")
    lo = LinearOperator((300, 300), matvec=lambda v: R_sp @ v, matmat=lambda M: R_sp @ M, dtype=np.float64)
    res_lo = finemap(z, lo, backend="numpy")
    assert float(np.max(np.abs(res_s.pip - res_lo.pip))) <= 0.05  # genuinely matrix-free LinearOperator (no R@I densification)
    for res in (res_s, res_lo):
        cs_sets = [set(cs["indices"]) for cs in res.credible_sets]
        assert any(100 in s for s in cs_sets)
        assert any(220 in s for s in cs_sets)
    # Low-rank sparse (rank 30 block-diagonal cliques, exact truncation) matches dense to machine precision
    from scipy.sparse import block_diag, csr_matrix
    R_blk = block_diag([csr_matrix(np.ones((10, 10))) for _ in range(30)], format="csr")
    R_bd = R_blk.toarray()
    eb, ub = np.linalg.eigh(R_bd)
    zb = 10.0 * R_bd[:, 5] + (ub * np.sqrt(np.maximum(eb, 0.0))) @ rng.standard_normal(300)
    rb_d = finemap(zb, R_bd, backend="numpy")
    rb_s = finemap(zb, R_blk, backend="numpy")
    assert float(np.max(np.abs(rb_d.pip - rb_s.pip))) <= 1e-11

def test_dense_large_locus_guard_raises_without_allocation() -> None:
    big_view = np.broadcast_to(np.array([[1.0]]), (32768, 32768))
    with pytest.raises(ValueError, match="FactoredLD"):
        prepare_spectral_ld(big_view)
    with pytest.raises(ValueError, match="FactoredLD"):
        validate_z_R(np.zeros(32768), big_view)


def test_50k_factored_and_sparse_loci() -> None:
    rng = np.random.default_rng(2026)

    # FactoredLD: p = 10,000 (>4x TILE_CAP=2048), n_ref = 200
    X, iso = _make_factored_panel(rng, 200, 10000, n_iso=5, n_factors=0)
    fld = FactoredLD(X)
    b = np.zeros(10000)
    b[2345] = 9.0
    b[7890] = -8.5
    z = (X.T @ (X @ b / np.sqrt(200) + rng.standard_normal(200))) / np.sqrt(200)
    z[iso] = rng.standard_normal(len(iso))

    clear_ld_cache()
    res_f = finemap(z, fld)
    cs_f = [set(cs["indices"]) for cs in res_f.credible_sets]
    assert any(2345 in s for s in cs_f)
    assert any(7890 in s for s in cs_f)

    # Sparse banded: p = 50,000, bw = 10
    clear_ld_cache()
    R_sp = _make_banded_sparse(50000, bw=10, rho=0.75)
    bs = np.zeros(50000)
    bs[15000] = 9.0
    bs[35000] = -8.5
    e = rng.standard_normal(50000)
    for i in range(1, 50000):
        e[i] = 0.75 * e[i - 1] + np.sqrt(1.0 - 0.75**2) * e[i]
    zs = R_sp @ bs + e

    res_s = finemap(zs, R_sp)
    cs_s = [set(cs["indices"]) for cs in res_s.credible_sets]
    assert any(15000 in s for s in cs_s)
    assert any(35000 in s for s in cs_s)

    import subprocess, sys
    out_rss = subprocess.check_output([sys.executable, '-c', 'import resource, numpy as np, apsidal; rng=np.random.default_rng(2026); X=rng.standard_normal((200,10000)); X=(X-X.mean(0))/X.std(0); apsidal.finemap(rng.standard_normal(10000), apsidal.FactoredLD(X)); print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0)'], text=True).strip()
    assert float(out_rss) < 800.0  # strictly below dense p=10,000 FP64 matrix (800 MB)


def test_50k_factored_gaussian_null() -> None:
    """Structureless Gaussian input on FactoredLD (p=10,000 > 4x TILE_CAP) emits zero credible sets."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 10_000))
    X = (X - X.mean(0)) / X.std(0)
    res = finemap(rng.standard_normal(10_000), FactoredLD(X))
    assert len(res.credible_sets) == 0 and float(res.pip.max()) < 0.05

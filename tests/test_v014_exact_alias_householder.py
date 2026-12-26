"""Regression tests for lossless exact-alias Householder spectral compression."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

import apsidal
from apsidal._spectral import _AliasSpectralLD, clear_ld_cache, prepare_spectral_ld


def test_v014_exact_alias_eigensystem_identities_and_matvecs():
    """Verify U diag(d) U^T == R, U^T U == I, and exact Householder matvec parity."""
    rng = np.random.default_rng(14301)
    n_ref, r_uniq = 180, 36
    ix = np.arange(r_uniq, dtype=np.float64)
    X0 = rng.standard_normal((n_ref, r_uniq)) @ np.linalg.cholesky(0.85 ** np.abs(ix[:, None] - ix[None, :])).T
    X0 -= X0.mean(axis=0, keepdims=True)
    X0 /= np.maximum(np.sqrt(np.mean(X0 * X0, axis=0, keepdims=True)), 1e-12)
    cols = [X0]
    for j, sgn in ((2, 1.0), (2, -1.0), (5, 1.0), (10, -1.0), (10, 1.0), (10, -1.0), (20, 1.0)):
        cols.append((sgn * X0[:, j])[:, None])
    X = np.hstack(cols)
    p0 = X.shape[1]
    R = np.eye(p0 + 4, dtype=np.float64)
    R_sub = (X.T @ X) / float(n_ref)
    np.fill_diagonal(R_sub, 1.0)
    R[:p0, :p0] = R_sub
    for dst, src, sgn in ((r_uniq, 2, 1.0), (r_uniq + 1, 2, -1.0), (r_uniq + 2, 5, 1.0),
                          (r_uniq + 3, 10, -1.0), (r_uniq + 4, 10, 1.0), (r_uniq + 5, 10, -1.0), (r_uniq + 6, 20, 1.0)):
        R[dst, :] = sgn * R[src, :]
        R[:, dst] = sgn * R[:, src]
        R[dst, dst] = 1.0

    clear_ld_cache()
    spec = prepare_spectral_ld(R)
    assert isinstance(spec, _AliasSpectralLD)
    p = R.shape[0]
    assert np.max(np.abs(spec.U.T @ spec.U - np.eye(p))) < 1e-12
    assert np.max(np.abs((spec.U * spec.lam[None, :]) @ spec.U.T - R)) < 1e-12

    v = rng.standard_normal(p)
    w = rng.uniform(0.1, 2.0, size=p)
    assert np.max(np.abs(spec.u_matvec(v) - (spec.U @ v))) < 1e-13
    assert np.max(np.abs(spec.u2_matvec(w) - (spec.U2 @ w))) < 1e-13
    assert np.max(np.abs(spec.ut_matvec(v) - (spec.U.T @ v))) < 1e-13
    assert np.max(np.abs(spec.u2_weighted_sum(w, w, 0.7) - (0.7 * (w * w) @ spec.U2))) < 1e-13

    w_e, v_e = eigh(R)
    L = v_e * np.sqrt(np.clip(w_e, 0.0, None))[None, :]
    z = 9.0 * R[:, 2] + 8.0 * R[:, 25] + L @ rng.standard_normal(p)
    clear_ld_cache()
    r0 = apsidal.finemap(z, R, n_threads=1)
    spec_live = prepare_spectral_ld(R)
    assert isinstance(spec_live, _AliasSpectralLD)
    assert 'U' not in vars(spec_live) and 'U2' not in vars(spec_live)
    for k in range(5):
        perm = np.random.default_rng(14400 + k).permutation(p)
        clear_ld_cache()
        rp = apsidal.finemap(z[perm], R[np.ix_(perm, perm)], n_threads=1)
        assert float(np.max(np.abs(rp.pip - r0.pip[perm]))) < 1e-11


def test_v014_exact_alias_all_isolated_and_nonunit_diag():
    """Verify all-isolated R = I_p and non-unit diagonal matrices stay safe without raising."""
    p = 24
    R_eye = np.eye(p, dtype=np.float64)
    clear_ld_cache()
    sp_eye = prepare_spectral_ld(R_eye)
    assert np.allclose(sp_eye.lam, 1.0)
    assert bool(np.all(sp_eye.is_isolated))

    from apsidal._spectral import _dense_eigensystem_exact_alias
    R_bad = np.eye(8, dtype=np.float64)
    R_bad[0, 0] = 0.0
    vals_b, vecs_b, iso_b, op_b = _dense_eigensystem_exact_alias(R_bad)
    assert op_b is None
    assert abs(float(vals_b[0])) < 1e-12
    assert not bool(iso_b[0])

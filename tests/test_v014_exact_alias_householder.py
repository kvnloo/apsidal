"""Regression tests for lossless exact-alias Householder spectral compression."""
from __future__ import annotations

from apsidal._spectral import SpectralLD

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


def test_v0141_corrcoef_and_gram_exact_duplicates_activate_and_match_dense():
    """Real float64 np.corrcoef(G.T) and X.T @ X / n with exact/flipped duplicate genotypes activate _AliasSpectralLD."""
    rng = np.random.default_rng(14101)
    n_samples, p_uniq = 400, 180
    G_base = rng.binomial(2, 0.3, size=(n_samples, p_uniq)).astype(np.float64)
    for flip_frac in (0.0, 0.3):
        dup_cols = rng.integers(0, p_uniq, size=140)
        G_dup = G_base[:, dup_cols].copy()
        flips = rng.random(140) < flip_frac
        G_dup[:, flips] = 2.0 - G_dup[:, flips]
        G = np.hstack([G_base, G_dup])
        p = G.shape[1]

        R_corr = np.corrcoef(G, rowvar=False)
        X = (G - G.mean(axis=0)) / np.maximum(G.std(axis=0), 1e-12)
        R_gram = (X.T @ X) / n_samples

        for tag, R in (("corrcoef", R_corr), ("gram", R_gram)):
            clear_ld_cache()
            spec = prepare_spectral_ld(R)
            assert isinstance(spec, _AliasSpectralLD), f"{tag} (flip={flip_frac}) failed to activate _AliasSpectralLD"
            assert "U" not in spec.__dict__ and "U2" not in spec.__dict__

            U_dense = spec.group_op.expand()
            recon = (U_dense * spec.lam[None, :]) @ U_dense.T
            assert float(np.max(np.abs(recon - 0.5 * (R + R.T)))) < 1e-11

            clear_ld_cache()
            spec_run = prepare_spectral_ld(R)
            z = 9.0 * R[:, 25] - 8.5 * R[:, 110] + rng.standard_normal(p)
            fit_alias = apsidal.finemap(z, spec_run, n_threads=1)
            assert "U" not in spec_run.__dict__ and "U2" not in spec_run.__dict__

            w_ref, v_ref = np.linalg.eigh(0.5 * (R + R.T))
            ord_r = np.argsort(w_ref, kind="mergesort")
            spec_dense = SpectralLD(
                R=0.5 * (R + R.T),
                U=v_ref[:, ord_r],
                U2=v_ref[:, ord_r] ** 2,
                lam=w_ref[ord_r],
                is_isolated=np.zeros(p, dtype=bool),
                lam_min_raw=float(w_ref[ord_r[0]]),
                m_eff=spec_run.m_eff,
                rank_pos=spec_run.rank_pos,
                p=p,
            )
            fit_dense = apsidal.finemap(z, spec_dense, n_threads=1)
            assert float(np.max(np.abs(fit_alias.pip - fit_dense.pip))) < 1e-11
            assert [c["indices"] for c in fit_alias.credible_sets] == [c["indices"] for c in fit_dense.credible_sets]


def test_v0141_corrcoef_permutation_sign_invariance_20():
    """20 random permutations + sign flips of float64 np.corrcoef(G.T) with flip=0.3 match PIPs to < 1e-11."""
    rng = np.random.default_rng(14102)
    G_base = rng.binomial(2, 0.35, size=(350, 90)).astype(np.float64)
    dup_idx = rng.integers(0, 90, size=70)
    G_dup = G_base[:, dup_idx].copy()
    flips = rng.random(70) < 0.3
    G_dup[:, flips] = 2.0 - G_dup[:, flips]
    G = np.hstack([G_base, G_dup])
    p = G.shape[1]
    R = np.corrcoef(G, rowvar=False)
    z = 9.5 * R[:, 12] + rng.standard_normal(p)

    clear_ld_cache()
    f0 = apsidal.finemap(z, R, n_threads=1)
    max_dpip = 0.0
    for _ in range(20):
        perm = rng.permutation(p)
        sgn = rng.choice([-1.0, 1.0], size=p)
        Rp = (sgn[:, None] * R[np.ix_(perm, perm)]) * sgn[None, :]
        zp = sgn * z[perm]
        clear_ld_cache()
        sp_p = prepare_spectral_ld(Rp)
        assert isinstance(sp_p, _AliasSpectralLD)
        fp = apsidal.finemap(zp, sp_p, n_threads=1)
        inv_p = np.argsort(perm)
        max_dpip = max(max_dpip, float(np.max(np.abs(fp.pip[inv_p] - f0.pip))))
    assert max_dpip < 1e-11, f"Permutation+sign drift too high: {max_dpip}"


def test_v0141_single_inconsistent_pair_does_not_abort_other_groups_and_rejects_near_dups():
    """One inconsistent pair leaves only that variant ungrouped; near-duplicates (1-1e-8, 1-1e-10) are rejected."""
    rng = np.random.default_rng(14103)
    G = rng.binomial(2, 0.3, size=(300, 60)).astype(np.float64)
    G_full = np.hstack([G, G[:, :20]])
    R = np.corrcoef(G_full, rowvar=False)
    R = 0.5 * (R + R.T)
    R[60, 5] = R[0, 5] + 1e-5
    R[5, 60] = R[60, 5]
    p0 = R.shape[0]
    R_ext = np.eye(p0 + 2, dtype=np.float64)
    R_ext[:p0, :p0] = R
    for offset, eps in ((0, 1e-8), (1, 1e-10)):
        c = (1.0 - eps) * R[:, 1]
        R_ext[:p0, p0 + offset] = c
        R_ext[p0 + offset, :p0] = c
        R_ext[p0 + offset, p0 + offset] = 1.0
    R_ext[p0, p0 + 1] = R_ext[p0 + 1, p0] = (1.0 - 1e-8) * (1.0 - 1e-10)

    clear_ld_cache()
    spec = prepare_spectral_ld(R_ext)
    assert isinstance(spec, _AliasSpectralLD)
    refl = spec.group_op
    assert refl is not None
    counts = np.bincount(refl.group)
    assert counts[refl.group[60]] == 1
    assert counts[refl.group[p0]] == 1
    assert counts[refl.group[p0 + 1]] == 1
    assert counts[refl.group[1]] == 2

    from apsidal._spectral import _partition_exact_aliases
    R_neg = np.eye(6, dtype=np.float64)
    R_neg[0, 0] = -1.0
    I_neg, _, _, _, solo_neg = _partition_exact_aliases(R_neg)
    assert I_neg.size == 6
    assert not bool(solo_neg[0]) and int(np.sum(solo_neg)) == 5


def test_v0141_monomorphic_l1_dust_isolation_inf_diag_and_tol_invariance():
    """Monomorphic rows with sub-tol float64 off-diagonal dust stay isolated (L1 <= 1e-12),
    hostile Inf diagonals emit zero RuntimeWarning, and 32x/64x/128x tolerance scaling is flat."""
    import apsidal._spectral as spm

    p = 550
    rng = np.random.default_rng(14188)
    G_base = rng.binomial(2, 0.3, size=(400, 300)).astype(np.float64)
    G_dup = G_base[:, rng.integers(0, 300, size=249)].copy()
    G = np.hstack([G_base, G_dup])
    R = np.eye(p, dtype=np.float64)
    R[:549, :549] = np.corrcoef(G, rowvar=False)
    # Variant 549 is monomorphic (diag=1) with tiny 1e-15 off-diagonal dust:
    # max|R_ij| = 1e-15 << tol(550) ~ 3.33e-13, while L1 sum = 5.49e-13 > tol(550) and <= 1e-12!
    R[549, :549] = 1e-15
    R[:549, 549] = 1e-15

    _, _, _, _, solo = spm._partition_exact_aliases(R)
    assert bool(solo[549]), "monomorphic variant with 1e-15 off-diag dust (L1=5.49e-13 <= 1e-12) must remain isolated"

    # Hostile Inf diagonal must not emit RuntimeWarning (Inf - Inf) under -W error
    R_inf = R.copy()
    R_inf[0, 0] = np.inf
    _, _, _, _, solo_inf = spm._partition_exact_aliases(R_inf)
    assert not bool(solo_inf[0])
    assert bool(solo_inf[549])

    # 32x / 64x / 128x Higham tolerance sensitivity must be strictly 0.0 on this locus
    z = 9.0 * R[:, 20] + rng.standard_normal(p)
    z[549] = 0.0
    orig_tol = spm._exact_alias_tol
    try:
        pips = {}
        for mult in (32.0, 64.0, 128.0):
            spm._exact_alias_tol = lambda n, m=mult: min(
                1e-12, m * float(np.finfo(np.float64).eps) * np.sqrt(max(int(n), 1))
            )
            clear_ld_cache()
            spec = prepare_spectral_ld(R)
            assert isinstance(spec, _AliasSpectralLD)
            assert int(spec.is_isolated.sum()) == 1
            pips[mult] = apsidal.finemap(z, spec, n_threads=1).pip
        assert float(np.max(np.abs(pips[32.0] - pips[64.0]))) == 0.0
        assert float(np.max(np.abs(pips[128.0] - pips[64.0]))) == 0.0
    finally:
        spm._exact_alias_tol = orig_tol
        clear_ld_cache()

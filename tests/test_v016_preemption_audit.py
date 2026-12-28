"""Permanent regression suite for all 9 preemption audit reproducers (P0-1..3, P1-1..5, P2-1..5).

Runs cleanly under BOTH native C++20 and pure-Python (APSIDAL_DISABLE_NATIVE=1) with `pytest -W error`.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import apsidal
from apsidal import (
    check_beta_scale,
    coloc,
    coloc_batch,
    coloc_multi,
    finemap,
    finemap_batch,
    finemap_multi_ancestry,
    link_genes,
)


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    np.fill_diagonal(R, 1.0)
    return R


def _block_diag(blocks: list[np.ndarray]) -> np.ndarray:
    p = sum(b.shape[0] for b in blocks)
    R = np.zeros((p, p), dtype=np.float64)
    off = 0
    for b in blocks:
        k = b.shape[0]
        R[off : off + k, off : off + k] = b
        off += k
    np.fill_diagonal(R, 1.0)
    return R


def _oos_ld(R_true: np.ndarray, n_ref: int, rng: np.random.Generator) -> np.ndarray:
    p = R_true.shape[0]
    L = np.linalg.cholesky(R_true + 1e-10 * np.eye(p))
    X = rng.standard_normal((n_ref, p)) @ L.T
    X -= X.mean(axis=0, keepdims=True)
    sd = np.sqrt(np.mean(X * X, axis=0))
    sd[sd < 1e-12] = 1.0
    X /= sd
    R_ref = (X.T @ X) / float(n_ref)
    R_ref = 0.5 * (R_ref + R_ref.T)
    np.fill_diagonal(R_ref, 1.0)
    np.clip(R_ref, -1.0, 1.0, out=R_ref)
    return R_ref


def test_p0_1_uneven_n_no_inversion_with_oos_block() -> None:
    """P0-1: Independent OOS block must NOT invert a low-N causal in an exact-LD block (10:1 & 20:1)."""
    rng = np.random.default_rng(8100)
    R1 = _ar1(80, 0.90)
    R2_t = _ar1(120, 0.90)
    R2_r = _oos_ld(R2_t, 300, rng)
    R_t = _block_diag([R1, R2_t])
    R_r = _block_diag([R1, R2_r])
    n_vec = np.full(200, 100_000.0)
    n_vec[40:80] = 10_000.0
    d_n = np.sqrt(n_vec / 100_000.0)
    M = np.minimum(d_n[:, None], d_n[None, :]) / np.maximum(d_n[:, None], d_n[None, :])
    L_s = np.linalg.cholesky(R_t * M + 1e-10 * np.eye(200))
    b = np.zeros(200)
    b[41] = 30.0
    b[140] = 10.0
    z = d_n * (R_t @ b) + L_s @ rng.standard_normal(200)
    res = finemap(z, R_r, n=n_vec, n_threads=1)
    assert res.pip[41] > res.pip[39], f"Low-N causal inverted: PIP[41]={res.pip[41]} vs PIP[39]={res.pip[39]}"
    assert any(41 in cs["indices"] for cs in res.credible_sets)


def test_p0_2_isolated_variant_not_wiped_out_by_strong_coupled_peak() -> None:
    """P0-2: Strong coupled peak (b_cpl=35) must NOT wipe out an independent isolated causal (b_iso=9) on matched or OOS LD."""
    rng = np.random.default_rng(2100)
    R_cpl_t = _ar1(120, 0.92)
    R_cpl_r = _oos_ld(R_cpl_t, 500, rng)
    R_t = _block_diag([R_cpl_t, np.eye(5)])
    R_r = _block_diag([R_cpl_r, np.eye(5)])
    b = np.zeros(125)
    b[60] = 35.0
    b[120] = 9.0
    L_t = np.linalg.cholesky(R_t + 1e-10 * np.eye(125))
    z = R_t @ b + L_t @ rng.standard_normal(125)
    rm = finemap(z, R_t, n_threads=1)
    ro = finemap(z, R_r, n_threads=1)
    assert rm.pip[120] > 0.90 and any(120 in cs["indices"] for cs in rm.credible_sets)
    assert ro.pip[120] > 0.90 and any(120 in cs["indices"] for cs in ro.credible_sets)


def test_p0_3_coloc_overlap_oos_no_h3_inversion() -> None:
    """P0-3: Overlapping OOS coloc must NOT invert pure H1 or opposite-sign H4 into false H3."""
    rng = np.random.default_rng(3100)
    p = 100
    R_t = _ar1(p, 0.90)
    R_r = _oos_ld(R_t, 200, rng)
    L_t = np.linalg.cholesky(R_t + 1e-10 * np.eye(p))
    e1 = L_t @ rng.standard_normal(p)
    e2 = 0.7 * e1 + np.sqrt(1.0 - 0.49) * (L_t @ rng.standard_normal(p))
    b1 = np.zeros(p); b1[50] = 25.0
    r_h1 = coloc(R_t @ b1 + e1, e2, R_r, n_threads=1)
    assert r_h1.pp_h3 < 0.25 and r_h1.pp_h1 > 0.70
    r_opp = coloc(R_t @ b1 + e1, -R_t @ b1 + e2, R_r, n_threads=1)
    assert r_opp.pp_h3 < 0.25 and r_opp.pp_h4 > 0.75


def test_p1_1_and_p1_2_heteroscedastic_ld_and_polygenic_coloc_no_h3_explosion() -> None:
    """P1-1 & P1-2: Adding an 80% clean block must not amplify false CSs in a 20% divergent block; polygenic null has 0 H3 blowup."""
    rng = np.random.default_rng(9100)
    R_div_t = _ar1(40, 0.92)
    R_div_r = _oos_ld(R_div_t, 120, rng)
    R_cln = _ar1(120, 0.85)
    R_full_t = _block_diag([R_cln, R_div_t])
    R_full_r = _block_diag([R_cln, R_div_r])
    L_full = np.linalg.cholesky(R_full_t + 1e-10 * np.eye(160))
    b = np.zeros(160); b[140] = 10.0
    z = R_full_t @ b + L_full @ rng.standard_normal(160)
    r_div = finemap(z[120:], R_div_r, n_threads=1)
    r_ful = finemap(z, R_full_r, n_threads=1)
    assert any(140 in cs["indices"] for cs in r_ful.credible_sets)
    assert len(r_ful.credible_sets) <= len(r_div.credible_sets) + 2

    # Polygenic null coloc (rg=0) must not dump into H3 or H4
    R80 = _ar1(80, 0.90)
    L80 = np.linalg.cholesky(R80 + 1e-10 * np.eye(80))
    z_p1 = R80 @ (rng.standard_normal(80) * np.sqrt(0.3 / 80.0)) + L80 @ rng.standard_normal(80)
    z_p2 = R80 @ (rng.standard_normal(80) * np.sqrt(0.3 / 80.0)) + L80 @ rng.standard_normal(80)
    rc_p = coloc(z_p1, z_p2, R80, n_threads=1)
    assert rc_p.pp_h3 < 0.5 and rc_p.pp_h4 < 0.5


def test_p1_3_coloc_multi_no_phantom_cluster_and_no_double_counting() -> None:
    """P1-3: Disjoint triangle A={20,130}, B={20,75}, C={75,130} produces 0 3-trait phantom clusters; K=10 tie not 1.0/0.0."""
    rng = np.random.default_rng(600)
    R = _ar1(150, 0.85)
    L = np.linalg.cholesky(R + 1e-10 * np.eye(150))
    bA = np.zeros(150); bA[20] = 10.0; bA[130] = 10.0
    bB = np.zeros(150); bB[20] = 10.0; bB[75] = 10.0
    bC = np.zeros(150); bC[75] = 10.0; bC[130] = 10.0
    cm = coloc_multi(
        [R @ bA + L @ rng.standard_normal(150), R @ bB + L @ rng.standard_normal(150), R @ bC + L @ rng.standard_normal(150)],
        R, trait_names=["A", "B", "C"], n_threads=1,
    )
    assert all(len(cl["traits"]) < 3 for cl in cm["clusters"]), f"Phantom 3-trait cluster fabricated: {cm['clusters']}"

    # Part B: K=10 near-tie must count each trait once (never 1.0000/0.0000)
    rng2 = np.random.default_rng(7300)
    R_tie = _ar1(60, 0.5)
    R_tie[31, :] = R_tie[30, :]; R_tie[:, 31] = R_tie[:, 30]
    R_tie[30, 31] = R_tie[31, 30] = 0.999
    R_tie[30, 30] = R_tie[31, 31] = 1.0
    L_tie = np.linalg.cholesky(R_tie + 1e-10 * np.eye(60))
    zs = []
    for _ in range(10):
        b = np.zeros(60); b[30] = 9.0
        z = R_tie @ b + L_tie @ rng2.standard_normal(60)
        z[30] = 9.05; z[31] = 9.00
        zs.append(z)
    cm10 = coloc_multi(zs, R_tie, n_threads=1)
    assert len(cm10["clusters"]) == 1
    assert cm10["clusters"][0]["snp_pp"][31] > 0.01, f"K*(K-1)/2 double-counting overconfidence: {cm10['clusters'][0]['snp_pp'][30:32]}"


def test_p1_4_coloc_batch_no_h3_collapse() -> None:
    """P1-4: Mixed batch (15 single-signal H4 + 5 K1=K2=5 true H3) must NOT snowball p4 or collapse H3 loci to PP.H4 > 0.5."""
    rng = np.random.default_rng(4100)
    R = _ar1(200, 0.85)
    L = np.linalg.cholesky(R + 1e-10 * np.eye(200))
    pairs = []
    for _ in range(15):
        b = np.zeros(200); b[100] = 8.0
        pairs.append({"z1": R @ b + L @ rng.standard_normal(200), "z2": R @ b + L @ rng.standard_normal(200), "R": R})
    for _ in range(5):
        b1 = np.zeros(200); b2 = np.zeros(200)
        for k in range(5):
            b1[15 + 35 * k] = 6.5
            b2[15 + 35 * k + 2] = 6.5
        pairs.append({"z1": R @ b1 + L @ rng.standard_normal(200), "z2": R @ b2 + L @ rng.standard_normal(200), "R": R})
    cb = coloc_batch(pairs, n_threads=1)
    assert cb["learned_priors"]["p4"] < 0.50
    assert all(r.pp_h4 > 0.90 for r in cb["results"][:15])
    assert sum(r.pp_h4 > 0.5 for r in cb["results"][15:]) == 0


def test_p1_5_link_genes_multi_tissue_invariance_and_distal_enhancers() -> None:
    """P1-5: Chromatin EB cov_sp is strictly invariant to replicating peaks across 1..10 tissues and preserves distal enhancers."""
    pos = np.linspace(0, 200_000, 200)
    genes = pd.DataFrame({
        "gene_id": [f"G{i}" for i in range(10)],
        "gene_name": [f"GENE{i}" for i in range(10)],
        "tss":   [10_000, 30_000, 50_000, 70_000, 88_000, 109_000, 114_000, 145_000, 165_000, 185_000],
        "start": [10_000, 30_000, 50_000, 70_000, 88_000, 109_000, 114_000, 145_000, 165_000, 185_000],
        "end":   [15_000, 35_000, 55_000, 75_000, 93_000, 114_000, 119_000, 150_000, 170_000, 190_000],
    })
    pip = np.zeros(200); pip[100] = 1.0
    fm = SimpleNamespace(pip=pip, alpha=pip[None, :], credible_sets=[{"component": 0, "indices": [100]}])

    rows_1t = [{"chrom": "1", "gene_name": "GENE6", "start": 99_500, "end": 101_500, "p_link": 0.95}]
    for i, tss in enumerate(genes["tss"]):
        rows_1t.append({"chrom": "1", "gene_name": f"GENE{i}", "start": tss - 1000, "end": tss + 1000, "p_link": 0.95})

    r1 = link_genes(fm, pos, genes, chrom="1", intaglio_links=pd.DataFrame(rows_1t))
    r10 = link_genes(fm, pos, genes, chrom="1", intaglio_links=pd.DataFrame(rows_1t * 10))
    assert abs(r1["diagnostics"]["chromatin_eb_kappa"] - r10["diagnostics"]["chromatin_eb_kappa"]) < 1e-12
    assert r1["gene_scores"][0]["gene_name"] == "GENE6"
    assert r10["gene_scores"][0]["gene_name"] == "GENE6"

    # Distal-only enhancer table must NOT crush v_cis or kappa!
    rows_dist = [{"chrom": "1", "gene_name": "GENE6", "start": 99_500, "end": 101_500, "p_link": 0.95}]
    for k in range(14):
        g_i = k % 10
        t_pos = int(genes["tss"].iloc[g_i])
        e_pos = (t_pos + 85_000) % 190_000 + 5_000
        rows_dist.append({"chrom": "1", "gene_name": f"GENE{g_i}", "start": e_pos - 1000, "end": e_pos + 1000, "p_link": 0.95})
    rd = link_genes(fm, pos, genes, chrom="1", intaglio_links=pd.DataFrame(rows_dist))
    assert rd["diagnostics"]["chromatin_v_cis"] > 0.65
    assert rd["diagnostics"]["chromatin_eb_kappa"] > 0.45


def test_p2_all_five_secondary_seams() -> None:
    """P2-1..P2-5: Rank-1 continuity, finemap_batch 1e6 outlier immunity, coloc n_vec smoothness, M=2 masked==M=1, SD(Y)-invariant check_beta_scale."""
    # P2-1: rank-1 continuity
    R_999 = np.full((30, 30), 0.999); np.fill_diagonal(R_999, 1.0)
    r999 = finemap(np.full(30, 10.0), R_999, n_threads=1)
    r100 = finemap(np.full(30, 10.0), np.ones((30, 30)), n_threads=1)
    assert len(r999.credible_sets) == 1 and len(r100.credible_sets) == 1
    assert np.sum(r100.pip) > 0.80

    # P2-2: finemap_batch single 1e6 outlier immunity
    rng = np.random.default_rng(5300)
    R_a = _ar1(120, 0.90)
    L_a = np.linalg.cholesky(R_a + 1e-10 * np.eye(120))
    loci_c, loci_o = [], []
    for i in range(6):
        A = rng.lognormal(0.0, 0.5, size=(120, 1))
        A[60, 0] = 10.0
        Ao = A.copy()
        if i == 0:
            Ao[5, 0] = 1e6
        b = np.zeros(120); b[60] = 6.5
        z = R_a @ b + L_a @ rng.standard_normal(120)
        loci_c.append({"z": z, "R": R_a, "annotations": A})
        loci_o.append({"z": z, "R": R_a, "annotations": Ao})
    fbc = finemap_batch(loci_c, n_threads=1)
    fbo = finemap_batch(loci_o, n_threads=1)
    assert fbc["annotation_weights"][0] > 0.5 and fbo["annotation_weights"][0] > 0.5
    assert abs(np.mean([r.pip[60] for r in fbc["results"]]) - np.mean([r.pip[60] for r in fbo["results"]])) < 0.05

    # P2-3: coloc 1-individual n_vec smoothness
    R2 = _ar1(80, 0.90); L2 = np.linalg.cholesky(R2 + 1e-10 * np.eye(80))
    e1 = L2 @ rng.standard_normal(80)
    e2 = 0.85 * e1 + np.sqrt(1.0 - 0.85**2) * (L2 @ rng.standard_normal(80))
    nc = np.full(80, 100_000.0); nv = nc.copy(); nv[0] = 99_999.0
    cs = coloc(e1, e2, R2, n1=nc, n2=nc, n_threads=1)
    cv = coloc(e1, e2, R2, n1=nv, n2=nc, n_threads=1)
    assert abs(cs.rho_overlap - cv.rho_overlap) < 0.01

    # P2-4: finemap_multi_ancestry M=2 all-masked == M=1 bit-exact
    R_t = _ar1(80, 0.92); R_r = _oos_ld(R_t, 120, rng)
    L_t = np.linalg.cholesky(R_t + 1e-10 * np.eye(80))
    b_m = np.zeros(80); b_m[30] = 10.0; b_m[60] = 10.0
    z_m = R_t @ b_m + L_t @ rng.standard_normal(80)
    m1 = finemap_multi_ancestry([z_m], [R_r], n_threads=1)
    m2 = finemap_multi_ancestry(
        [z_m, np.zeros(80)], [R_r, np.eye(80)],
        masks=[np.ones(80, dtype=bool), np.zeros(80, dtype=bool)], n_threads=1,
    )
    assert float(np.max(np.abs(m1.pip - m2.pip))) == 0.0

    # P2-5: check_beta_scale without af is SD(Y)-invariant
    af = rng.uniform(0.05, 0.5, size=200); N_bs = 50_000.0; z_bs = rng.standard_normal(200)
    se_gs = np.full(200, 20.0 / np.sqrt(N_bs))
    se_pa = 0.1 / np.sqrt(N_bs * 2.0 * af * (1.0 - af))
    assert check_beta_scale(z_bs * se_gs, N_bs, se=se_gs)["scale"] == "genotype_standardized"
    assert check_beta_scale(z_bs * se_pa, N_bs, se=se_pa)["scale"] == "per_allele"

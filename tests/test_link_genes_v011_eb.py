"""Regression & invariant tests for v0.11.0 V2G gene-body mixture and EB chromatin fusion."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

import apsidal


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def _by_name(out: dict) -> dict[str, float]:
    return {g["gene_name"]: float(g["posterior"]) for g in out["gene_scores"]}


def test_v011_iia_background_invariance_to_distant_irrelevant_genes():
    """Adding distant irrelevant genes at 500 kb must NOT inflate a nearby gene's posterior (fails on v0.10.0)."""
    fm = SimpleNamespace(pip=np.array([1.0]), credible_sets=[])
    pos = np.array([100_000.0])
    g_small = pd.DataFrame({
        "gene_id": ["G1", "G2"],
        "gene_name": ["G1", "G2"],
        "tss": [100_000.0, 120_000.0],
        "start": [99_000.0, 119_000.0],
        "end": [105_000.0, 125_000.0],
    })
    extra = pd.DataFrame({
        "gene_id": [f"FAR{i}" for i in range(25)],
        "gene_name": [f"FAR{i}" for i in range(25)],
        "tss": [600_000.0 + i * 20_000.0 for i in range(25)],
        "start": [599_000.0 + i * 20_000.0 for i in range(25)],
        "end": [605_000.0 + i * 20_000.0 for i in range(25)],
    })
    g_large = pd.concat([g_small, extra], ignore_index=True)
    p_small = _by_name(apsidal.link_genes(fm, pos, g_small))["G1"]
    p_large = _by_name(apsidal.link_genes(fm, pos, g_large))["G1"]
    # Adding competing genes can only keep or slightly reduce G1's posterior, never inflate it!
    assert p_large <= p_small + 1e-12
    assert p_small > 0.70


def test_v011_gene_body_strand_swapped_and_tss_fallback_and_continuity():
    """Gene-body distance handles swapped start>end, falls back cleanly to TSS-only, and is 1-bp continuous."""
    fm = SimpleNamespace(pip=np.array([1.0]), credible_sets=[])
    # Swapped start > end gives identical posteriors to start < end
    g_fwd = pd.DataFrame({
        "gene_id": ["A", "B"], "gene_name": ["A", "B"],
        "tss": [100_000.0, 130_000.0],
        "start": [100_000.0, 130_000.0], "end": [140_000.0, 145_000.0],
    })
    g_rev = g_fwd.copy()
    g_rev["start"], g_rev["end"] = g_fwd["end"].to_numpy(), g_fwd["start"].to_numpy()
    p_fwd = _by_name(apsidal.link_genes(fm, np.array([115_000.0]), g_fwd))
    p_rev = _by_name(apsidal.link_genes(fm, np.array([115_000.0]), g_rev))
    assert abs(p_fwd["A"] - p_rev["A"]) == 0.0
    assert abs(p_fwd["B"] - p_rev["B"]) == 0.0

    # TSS-only fallback matches explicit start=end=tss identically
    g_tss = pd.DataFrame({"gene_id": ["A", "B"], "gene_name": ["A", "B"], "tss": [100_000.0, 130_000.0]})
    g_pt = g_tss.assign(start=g_tss["tss"], end=g_tss["tss"])
    p_tss = _by_name(apsidal.link_genes(fm, np.array([112_000.0]), g_tss))
    p_pt = _by_name(apsidal.link_genes(fm, np.array([112_000.0]), g_pt))
    assert abs(p_tss["A"] - p_pt["A"]) == 0.0

    # 1-bp boundary continuity at gene start and end
    for boundary in (100_000.0, 140_000.0):
        vals = [
            _by_name(apsidal.link_genes(fm, np.array([boundary + dx]), g_fwd))["A"]
            for dx in (-1.0, 0.0, 1.0)
        ]
        assert abs(vals[1] - vals[0]) < 1e-3 and abs(vals[2] - vals[1]) < 1e-3


def test_v011_eb_chromatin_shrinks_noisy_shuffled_extreme_and_hub_links():
    """Adversarial extreme p_link=0.9999, hub peaks, and gene-shuffled noise must not flip causal gene (fails on v0.10.0)."""
    p = 120
    R = _ar1(p, 0.7)
    z = 12.0 * R[:, 30]
    fm = apsidal.finemap(z, R, backend="numpy", n_threads=1)
    pos = np.arange(100_000.0, 100_000.0 + p * 2_000.0, 2_000.0)
    # Causal gene G0 contains pos[30] = 160_000; 7 bystander genes spread across the locus
    genes = pd.DataFrame({
        "gene_id": [f"ENSG{i}" for i in range(8)],
        "gene_name": [f"G{i}" for i in range(8)],
        "tss": [158_000.0, 185_000.0, 210_000.0, 235_000.0, 260_000.0, 285_000.0, 310_000.0, 335_000.0],
        "start": [155_000.0, 184_000.0, 209_000.0, 234_000.0, 259_000.0, 284_000.0, 309_000.0, 334_000.0],
        "end": [172_000.0, 195_000.0, 220_000.0, 245_000.0, 270_000.0, 295_000.0, 320_000.0, 345_000.0],
    })
    base = _by_name(apsidal.link_genes(fm, pos, genes, chrom=1))
    assert max(base, key=base.get) == "G0"

    # 1. Sparse extreme p_link = 0.9999 on a faraway bystander gene + random background links
    rng = np.random.default_rng(17)
    rows_ext = [("chr1", 159_500.0, 160_500.0, "G4", 0.9999)]
    for _ in range(20):
        c = float(rng.uniform(100_000.0, 340_000.0))
        rows_ext.append(("chr1", c - 400.0, c + 400.0, f"G{int(rng.integers(8))}", 0.9999))
    idf_ext = pd.DataFrame(rows_ext, columns=["chrom", "start", "end", "gene_name", "p_link"])
    out_ext = apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_ext)
    json.dumps(out_ext, allow_nan=False)
    s_ext = _by_name(out_ext)
    assert max(s_ext, key=s_ext.get) == "G0"
    assert abs(s_ext["G0"] - base["G0"]) < 0.05

    # 2. Promiscuous hub peak at pos[30] linking to 6 bystander genes at p_link = 0.95
    rows_hub = [("chr1", 159_500.0, 160_500.0, f"G{i}", 0.95) for i in range(1, 7)]
    for i in range(1, 8):
        rows_hub.append(("chr1", float(genes["tss"].iloc[i]) - 500.0, float(genes["tss"].iloc[i]) + 500.0, f"G{i}", 0.8))
    idf_hub = pd.DataFrame(rows_hub, columns=["chrom", "start", "end", "gene_name", "p_link"])
    out_hub = apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_hub)
    s_hub = _by_name(out_hub)
    assert max(s_hub, key=s_hub.get) == "G0"
    assert abs(s_hub["G0"] - base["G0"]) < 0.08

    # 3. Tissue-mismatched chromatin (many wrong-tissue background hits, no PIP enrichment)
    rows_mis = []
    for jb in range(0, p, 4):
        if jb == 30:
            continue
        rows_mis.append(("chr1", pos[jb] - 300.0, pos[jb] + 300.0, "G1", 0.92))
    rows_mis.append(("chr1", pos[31] - 300.0, pos[31] + 300.0, "G1", 0.92))
    idf_mis = pd.DataFrame(rows_mis, columns=["chrom", "start", "end", "gene_name", "p_link"])
    out_mis = apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_mis)
    s_mis = _by_name(out_mis)
    assert max(s_mis, key=s_mis.get) == "G0"
    assert out_mis["diagnostics"]["chromatin_eb_kappa"] < 0.05
    assert abs(s_mis["G0"] - base["G0"]) < 0.005


def test_v011_eb_chromatin_lifts_matched_distal_enhancer_and_is_order_invariant():
    """Matched distal enhancer lifts target gene cleanly and is exact 0.0 gene/variant/row order invariant."""
    p = 100
    R = _ar1(p, 0.7)
    z = 12.0 * R[:, 20]
    fm = apsidal.finemap(z, R, backend="numpy", n_threads=1)
    pos = np.arange(100_000.0, 100_000.0 + p * 2_000.0, 2_000.0)
    # pos[20] = 140_000; G_NEAR at 144_000, G_DIST at 158_000
    genes = pd.DataFrame({
        "gene_id": ["ENSG0", "ENSG1", "ENSG2", "ENSG3", "ENSG4"],
        "gene_name": ["G_NEAR", "G_DIST", "G2", "G3", "G4"],
        "tss": [144_000.0, 158_000.0, 200_000.0, 240_000.0, 280_000.0],
        "start": [144_000.0, 158_000.0, 200_000.0, 240_000.0, 280_000.0],
        "end": [150_000.0, 165_000.0, 210_000.0, 250_000.0, 290_000.0],
    })
    # Matched cis-structured chromatin linking causal enhancer at 140_000 -> G_DIST plus cis-proximal peaks
    idf = pd.DataFrame({
        "chrom": ["chr1"] * 9,
        "start": [139_500.0, 143_500.0, 157_500.0, 199_500.0, 202_000.0, 239_500.0, 242_000.0, 279_500.0, 282_000.0],
        "end":   [140_500.0, 144_200.0, 158_200.0, 200_200.0, 202_700.0, 240_200.0, 242_700.0, 280_200.0, 282_700.0],
        "gene_name": ["G_DIST", "G_NEAR", "G_DIST", "G2", "G2", "G3", "G3", "G4", "G4"],
        "p_link": [0.90, 0.80, 0.85, 0.80, 0.75, 0.80, 0.75, 0.80, 0.75],
    })
    base = _by_name(apsidal.link_genes(fm, pos, genes, chrom=1))
    out = apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf)
    scores = _by_name(out)
    assert out["diagnostics"]["chromatin_v_cis"] > 0.8
    assert out["diagnostics"]["chromatin_eb_kappa"] > 0.3
    assert scores["G_DIST"] > base["G_DIST"] + 0.05

    # Exact 0.0 invariance to gene order, intaglio_links row order, and variant permutation
    genes_rev = genes.iloc[::-1].reset_index(drop=True)
    idf_rev = idf.iloc[::-1].reset_index(drop=True)
    perm = np.arange(p)[::-1]
    fm_perm = SimpleNamespace(pip=fm.pip[perm], credible_sets=[{**c, "indices": [int(p - 1 - i) for i in c["indices"]], "variants": [int(p - 1 - i) for i in c["variants"]]} for c in fm.credible_sets], alpha=fm.alpha[:, perm])
    out_shuf = apsidal.link_genes(fm_perm, pos[perm], genes_rev, chrom=1, intaglio_links=idf_rev)
    scores_shuf = _by_name(out_shuf)
    assert max(abs(scores[k] - scores_shuf[k]) for k in scores) < 1e-12

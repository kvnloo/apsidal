# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a single continuous spectral-Bayesian engine. It runs on CPU via NumPy, SciPy, and an optional portable C++20/OpenMP accelerator, with optional PyTorch CUDA eigendecomposition for large loci.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-cap solvers also miss dense multi-signal loci, and fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Basis-invariant Stieltjes spectral LD model:** Fits a four-component spectral noise model using the Stieltjes-derivative basis 4R(I + R)^(-2), continuous Matérn-3/2 pooling (`h = m^(-3/2)`), branch-free Fisher-orthogonal ridge shrinkage, exact Weyl bounds, and 1-pass marginalized LD-mismatch SER.
- **Exact dense & `FactoredLD` gated ELBO, posterior purity & repair:** Evaluates a strict Bernoulli-gated variational lower bound on dense and `FactoredLD` inputs (two-pass orthogonal residual projection), posterior-weighted off-diagonal coherence `rho_off >= 0.50`, and five-state LOO flip/outlier repair.
- **Basis-invariant OOS colocalization and V2G linking:** Uses ZCA-whitened Kent-Tyler bivariate `t_3` overlap estimation, non-saturating log-odds pair selection with exact symmetric tie averaging, closed-form flat-SD OOS cleaning, conjugate `v_alt` shrinkage, and exact total-probability V2G linking.
- **Fast matrix-free large-locus solver:** Accepts zero-copy `FactoredLD(X)` and `scipy.sparse` or `LinearOperator` inputs in `finemap()` and `coloc()` using exact `O(nnz)` connected components, full-spectrum C++20/Python local+global Lanczos, and 9 C++20/OpenMP kernels.

## Installation

```bash
pip install apsidal
```

Optional extras install PyTorch CUDA support, plotting dependencies, or the test toolchain. To install from source using the exact NumPy backend without compiling the C++20 accelerator, set `APSIDAL_PURE_PYTHON=1`.

```bash
pip install ".[cuda]"
pip install ".[dev]"
```

## Quick Start

```python
import apsidal

# Single-locus fine-mapping (optional scalar or per-variant 1D vector n for uneven-N meta-analysis)
res = apsidal.finemap(z, R, n=n_vec_or_scalar)
print(res.pip.shape, len(res.credible_sets), res.s_mismatch)

# Multi-ancestry fine-mapping (dense LD required; n_list is used, mixed None raises ValueError)
joint = apsidal.finemap_multi_ancestry([z_eur, z_eas, z_afr], [R_eur, R_eas, R_afr])

# Batch colocalization with empirical-Bayes prior estimation and overlap adjustment (scalar or per-variant vector n1/n2 supported)
batch = apsidal.coloc_batch([{"z1": z_gwas, "z2": z_eqtl, "R": R}])
print(batch["learned_priors"])

# Batch fine-mapping with scale-invariant empirical-Bayes functional annotations
ann = apsidal.finemap_batch([{"z": z, "R": R, "annotations": A_matrix}])
print(ann["annotation_enrichment"])

# Variant-to-gene linking (10 kb scale, 0.75 decay, 3.5 coding / 1.2 exon log-odds; INTAGLIO/nomos/Isocline)
v2g = apsidal.link_genes(res, variant_pos, genes_df, eqtl_coloc=eqtl_results)
```

Standalone `coloc()` exposes optional priors (`p1_per_snp`, `p12_frac`, `v_alt1`, `v_alt2`) and `rho_overlap`; `coloc_batch()` learns them by EM. `finemap_multi_ancestry()` and `coloc_multi()` require dense LD (`FactoredLD`/sparse work in `finemap()`/`coloc()`). Scalar `n` is echoed in `diagnostics` (0.0 change); a 1D per-variant `n` vector activates raw-scale nested-cohort meta-analysis in `finemap()` and `coloc()`. Use `apsidal.check_beta_scale()` to screen per-allele vs 1-SD beta/SE inputs.

## Benchmarks

All numbers below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded). Verify the JSON with `python3 benchmarks/verify_numbers.py`.

Evaluation spans eight disjoint splits (8,584 cases; `blind_v4` to `blind_v7` untouched during v0.10.0 development), an open-tier suite (scored once on the final candidate), CRISPRi K562 / Fulco / Open Targets L2G, plus 45 non-CAD real GWAS loci, 4 CAD loci, and 117 null blocks. Full contracts live in [CLAIM.md](CLAIM.md).

APSIDAL 0.14.1 refines v0.14.0's implicit lossless Householder spectral compression with Higham's float64 inner-product rounding bound (`min(1e-12, 64 * eps * sqrt(p))`) and per-variant inconsistency isolation, enabling automatic activation on standard `np.corrcoef` and `X.T @ X / n` correlation matrices (2.66x faster on p = 1,400 flipped-duplicate matrices with 0.0 max PIP drift), cutting full multi-suite peak memory a further 10.8% (778.0 MiB to 694.0 MiB, 36.3% below v0.11.0), and speeding up the 2,292-locus 4-split benchmark 1.09x with 100% identical accuracy across all seven families and all five null classes.

### v0.14.1 Highlights: Pure-Lossless Float64 Activation, Peak-RAM Drop & Exact Parity (3x Same-VM Interleaved)

| Benchmark | APSIDAL 0.14.0 | APSIDAL 0.14.1 | Delta |
|---|---:|---:|---:|
| Float64 `np.corrcoef` p=1,400 flipped-dup runtime (1t, 3x median) | 0.423 s | 0.159 s | 2.66x faster (-62.4%, max dPIP 0.0) |
| Float64 `np.corrcoef` p=1,400 flipped-dup peak RSS (1t, 3x median) | 235.2 MiB | 219.3 MiB | -15.9 MiB |
| Full multi-suite runtime (1t, 3x same-VM median) | 75.72 s | 71.59 s | -4.13 s (-5.5%, 0 primary diffs) |
| Full multi-suite peak RSS (1t, 3x same-VM median) | 778.0 MiB | 694.0 MiB | -84.0 MiB (-10.8% vs 0.14.0) |
| Pooled 4-split total runtime (4 threads, 2,292 loci) | 244.33 s | 224.25 s | 1.09x faster (all 7 families identical) |
| Sparse 50,000-variant runtime (4t, 3x median) | 3.298 s | 3.242 s | -0.056 s (parity) |
| Sparse 50,000-variant peak RSS (4t, 3x median) | 699.0 MiB | 698.7 MiB | -0.3 MiB (parity) |
| Single-signal high-LD OOS coloc (AUROC) | 0.9856 | 0.9856 | +0.0000 (0 diffs) |
| Coloc nulls (970 pairs: 120 H0-H2, 500 NullOv, 200 Spikes, 100 sim-LD + 50 real-LD swaps) | 1 / 970 (0/100 sim, 1/50 real-LD) | 1 / 970 (0/100 sim, 1/50 real-LD) | Identical (0 extra FPs) |

### Fine-Mapping Benchmarks (v0.14.0 == v0.11.0 Exact Lossless Parity Across 1,092 Signal + 1,200 Null Loci)

### Fine-Mapping vs Incumbents on v2 Validation Split (1,073 Cases, 41 Loci)

FINEMAP 1.4.2 was evaluated on the first 15 loci per suite due to runtime. All other methods ran on all 1,073 cases.

| Method | Matched AUPRC | Matched Cov | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Corrupt Cov | Null Mean FPR | Polygenic FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **APSIDAL 0.14.1** | 0.474 | 0.970 | 0.806 | 0.937 | 0.346 | 1.000 | 0.983 | 0.000 | 0.000 |
| APSIDAL 0.10.0 | 0.474 | 0.970 | 0.806 | 0.930 | 0.299 | 0.889 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.9.0 | 0.474 | 0.970 | 0.806 | 0.930 | 0.299 | 0.889 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.6.0 | 0.474 | 0.970 | 0.800 | 0.942 | 0.285 | 1.000 | 0.966 | 0.000 | 0.000 |
| APSIDAL 0.3.1 | 0.461 | 0.969 | 0.756 | 0.944 | 0.190 | 0.889 | 0.968 | 0.000 | 0.000 |
| SuSiE-RSS 0.14.2 (L=10) | 0.448 | 0.887 | 0.594 | 0.138 | 0.058 | 0.069 | 0.128 | 0.163 | 0.960 |
| SuSiE-RSS + estimate_s_rss | 0.448 | 0.887 | 0.611 | 0.210 | 0.113 | 0.083 | 0.102 | 0.167 | 0.960 |
| SuSiE-RSS + kriging QC + est_s | 0.448 | 0.887 | 0.611 | 0.212 | 0.115 | 0.085 | 0.181 | 0.160 | 0.960 |
| FINEMAP 1.4.2 (15/suite) | 0.453 | 0.944 | 0.667 | 0.268 | 0.113 | 0.107 | 0.095 | 0.389 | 0.800 |

### Paired Quality Breakthrough: APSIDAL 0.10.0 to 0.11.0 (4-Split Pooled & Mismatched Stress)

*(Historical 0.10.0 -> 0.11.0 release run; the fresh paired 0.11.0 vs 0.14.0 rerun in Figure 1 Panel B/C differs by 0.001-0.004 from BLAS/container rerun variance while matching 0.11.0 and 0.14.0 identically.)*

Measured fresh on all four open 1000G splits (`dev_odd` to `blind_v3`), mismatched-LD stress banks, uneven-N meta-analysis, V2G-EB, and all five null classes (206/206 native and 205+1 pure-Python tests pass).

| Regime / Metric | v0.10.0 | APSIDAL 0.11.0 | Notes |
|---|---:|---:|---|
| S1 matched AUPRC (Cov / Pow) | 0.493 (0.968 / 0.756) | 0.502 (0.978 / 0.765) | +0.009 AUPRC, +1.0 pp Cov |
| S1b dense K=12 AUPRC (Cov / Pow) | 0.628 (0.929 / 0.767) | 0.627 (0.926 / 0.765) | Hold within 0.0012 |
| S2a OOS split AUPRC (Cov / Pow) | 0.303 (0.961 / 0.614) | 0.341 (0.952 / 0.619) | +12.5% AUPRC; zero-PIP 3 to 0 |
| S2b OOS Finnish AUPRC (Cov / Pow) | 0.187 (0.930 / 0.408) | 0.233 (0.948 / 0.414) | +24.8% AUPRC, +1.9 pp Cov |
| S2c OOS high-N AUPRC (Cov / Pow) | 0.409 (0.923 / 0.806) | 0.477 (0.929 / 0.800) | +16.4% AUPRC, +0.6 pp Cov |
| S3 cross-ancestry AUPRC (Cov / Pow) | 0.134 (0.878 / 0.276) | 0.263 (0.924 / 0.276) | +96.8% AUPRC, +4.6 pp Cov; z0 41 to 2 |
| S4 allele flips/outliers AUPRC (Pow) | 0.442 (0.840) | 0.465 (0.847) | +0.023 AUPRC, Cov 0.927 |
| Finnish 200-locus OOS stress AUPRC (Cov) | 0.137 (0.902) | 0.225 (0.956) | +64.3% AUPRC; erased causals 31 to 18 |
| Low-n ref n=100 AUPRC (Cov) | 0.255 (0.971) | 0.316 (0.970) | +24.2% AUPRC (Pow 0.558 to 0.550) |
| Low-n ref n=251 AUPRC (Cov) | 0.403 (1.000) | 0.429 (0.989) | +6.4% AUPRC |
| Moderate-SNR K=1..4 AUPRC (Pow / Cov) | 0.254 (0.537 / 0.946) | 0.265 (0.543 / 0.952) | +4.2% AUPRC, +0.7 pp Pow, +0.6 pp Cov |
| Uneven-N meta dev/even matched AUPRC | 0.089 / 0.077 | 0.386 / 0.399 | 5-cohort nested (Cov 0.91/0.93; OOS split +113-203%, FIN even +12%) |
| Real GWAS 21-gold mean PIP (med CS) | 0.371 (4) | 0.465 (3) | +25% mean PIP (SORT1/TM6SF2->1.0; rec 18->17) |
| V2G-EB real-GWAS Top-1 (18 suites) | 0.745 | 0.766 | 17/18 suites up; 0/180 chromatin flips |
| Polygenic x mismatch stress (672 loci) | 36 | 35 | Paired blind_v3 bank (mis6 29 to 28); original 672 bank 50 to 49; t3 28/33 hold |
| Pure nulls S5a-e (1,000) / S5f (200) | 0 / 5 | 0 / 5 | Paired 0/500 NullOv, 0/100 role-swap, 0/5 50k |

On real 1000G odd-chromosome loci with injected z-score outliers, isolated null outliers stay at 0/60 (9 SD and 20 SD) and Finnish 1-outlier AUPRC rises 0.142 to 0.187 (Cov 0.916 to 0.917), while multi-outlier coverage trades off modestly (EUR 1-outlier Cov 0.949 to 0.920, EUR 3-outlier Cov 0.957 to 0.911 / AUPRC 0.392 to 0.338, Finnish 3-outlier Cov 0.923 to 0.865).

### Prior v0.10.0 Open-Tier Benchmark (Scored Once on Final v0.10.0 Candidate; Sealed Tier Held Out)

Development of v0.10.0 used only `dev_odd`, `blind_even`, `blind_v2`, `blind_v3`, and synthetic stress tests; this open-tier suite ran once on the final candidate (3x interleaved same-container: 134.66 s to 126.72 s, ratio 0.941x). True nulls stay 0/150; polygenic stress stays 7/50.

| Regime / Metric | v0.9.0 | APSIDAL 0.10.0 | Notes |
|---|---:|---:|---|
| Large matched p=1,400 AUPRC (Cov / Pow) | 0.279 (0.919 / 0.756) | 0.279 (0.919 / 0.756) | 15 loci, 45 causals (exact parity) |
| Disjoint reference n=251 AUPRC (Cov / Pow) | 0.229 (0.909 / 0.667) | 0.229 (0.909 / 0.667) | 10/11 covered (exact parity) |
| Disjoint reference n=100 AUPRC (Cov / Pow) | 0.277 (1.000 / 0.533) | 0.277 (1.000 / 0.533) | 8/8 covered (exact parity) |
| Finnish vs non-Finnish AUPRC (Cov / Pow) | 0.051 (1.000 / 0.467) | 0.051 (1.000 / 0.467) | 7/7 covered (delta -0.0003) |
| Out-of-sample AMR admixed AUPRC (Cov / Pow) | 0.186 (0.895 / 0.567) | 0.186 (0.895 / 0.567) | 17/19 covered (exact parity) |
| 1% allele flips AUPRC (Covered / Total CS) | 0.351 (12/14) | 0.351 (12/14) | 12/15 recalled (exact parity) |
| High-LD OOS coloc AUROC (False H4 > 0.8) | 0.987 (5) | 0.987 (5) | 30/30 H4 at 0.5 (exact parity) |
| Overlap OOS coloc AUROC (Suite 3, 60 pairs) | 0.891 | 0.891 | 0.940 coloc.abf (H3>0.5: 10/30) |
| Real GWAS gold recall (17 loci) | 0.824 (14/17) | 0.824 (14/17) | Top-1: 4; med CS 16 (exact parity) |
| Real GWAS median PIP Spearman | 0.530 | 0.530 | Cohort 1 vs Cohort 2 (delta -7.5e-8) |
| True-null false CSs (150 blocks) | 0 | 0 | 0/50 x 3 regimes |

### Eight-Split Consistency: APSIDAL 0.10.0 vs v0.9.0 (8,584 Cases)

Across all 8 splits (8,584 cases; baseline v0.9.0), total synthetic nulls hold at 20/2,400 (S5c 0/400), mean OOS AUPRC holds at 0.298 (untouched v4 to v7: 0.2897), and 8-split S2b power holds at 0.399.

| Split (Loci) | Matched AUPRC | K=12 Recall | OOS Cov | OOS AUPRC | Cross-Anc Cov | Outlier AUROC | Null Hits / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd dev (33) | 0.492 (v0.9.0: 0.492) | 0.794 (v0.9.0: 0.794) | 0.930 (v0.9.0: 0.930) | 0.320 (v0.9.0: 0.320) | 0.864 (v0.9.0: 0.864) | 1.000 (v0.9.0: 1.000) | 1 (v0.9.0: 1) |
| Even reg (33) | 0.542 (v0.9.0: 0.542) | 0.722 (v0.9.0: 0.722) | 0.941 (v0.9.0: 0.941) | 0.280 (v0.9.0: 0.280) | 0.905 (v0.9.0: 0.905) | 0.999 (v0.9.0: 0.999) | 1 (v0.9.0: 1) |
| Split v2 (41) | 0.474 (v0.9.0: 0.474) | 0.806 (v0.9.0: 0.806) | 0.930 (v0.9.0: 0.930) | 0.299 (v0.9.0: 0.299) | 0.889 (v0.9.0: 0.889) | 1.000 (v0.9.0: 1.000) | 0 (v0.9.0: 0) |
| Split v3 (48) | 0.468 (v0.9.0: 0.468) | 0.744 (v0.9.0: 0.744) | 0.947 (v0.9.0: 0.947) | 0.322 (v0.9.0: 0.322) | 0.857 (v0.9.0: 0.857) | 1.000 (v0.9.0: 1.000) | 4 (v0.9.0: 4) |
| Split v4 (48) | 0.439 (v0.9.0: 0.439) | 0.683 (v0.9.0: 0.683) | 0.919 (v0.9.0: 0.919) | 0.272 (v0.9.0: 0.272) | 0.813 (v0.9.0: 0.813) | 1.000 (v0.9.0: 1.000) | 3 (v0.9.0: 3) |
| Split v5 (48) | 0.450 (v0.9.0: 0.450) | 0.722 (v0.9.0: 0.722) | 0.941 (v0.9.0: 0.941) | 0.321 (v0.9.0: 0.321) | 0.667 (v0.9.0: 0.667) | 1.000 (v0.9.0: 1.000) | 1 (v0.9.0: 1) |
| Split v6 (47) | 0.491 (v0.9.0: 0.491) | 0.767 (v0.9.0: 0.767) | 0.918 (v0.9.0: 0.918) | 0.268 (v0.9.0: 0.268) | 0.920 (v0.9.0: 0.920) | 1.000 (v0.9.0: 1.000) | 6 (v0.9.0: 6) |
| Split v7 (48) | 0.459 (v0.9.0: 0.459) | 0.689 (v0.9.0: 0.689) | 0.878 (v0.9.0: 0.878) | 0.298 (v0.9.0: 0.298) | 0.750 (v0.9.0: 0.750) | 1.000 (v0.9.0: 1.000) | 4 (v0.9.0: 4) |

### Targeted Robustness, Invariance & Variational-Bound Benchmarks (v0.9.0 vs APSIDAL 0.10.0)

| Benchmark | v0.9.0 | APSIDAL 0.10.0 | Notes |
|---|---:|---:|---|
| Partial-activation ELBO excess (I4) | 0.000 | 0.000 | -0.235 below marginal; dense & FactoredLD |
| Low-rank FactoredLD near-span max dELBO | 0.000 | 0.000 | Exact 5.68e-14 (0/220 exceed > 1e-6) |
| Scaled-projector R2=cR perm max dPIP | 0.000 | 0.000 | Exact Fisher-orthogonal shrink |
| Real 1000G sparse p=3,300 vs dense dPIP | 0.000 | 0.000 | Exact 8.89e-13 (0/4 CS diffs, 20/20 TP) |
| Equicorrelated m=59 perm max dPIP | 0.000 | 0.000 | Exact O(m)-invariant Matérn-3/2 pool |
| Saturated PP.H4=1.0 role-swap dSNP | 0.000 | 0.000 | Non-saturating log-odds + tie avg |
| Annotation 1e5 scale max dPIP | 0.000 | 0.000 | Exact 7.98e-14 (unit-invariant EM) |
| Cross-ancestry null S5c FP (400 loci, 8 splits) | 0 | 0 | 0/50 on all 8 splits |
| Polygenic x mismatch FP (600 loci, Gate 9) | 32 | 32 | Held-out 672: 60 to 60 |
| Inflated-overlap coloc null FP (500 pairs) | 3 | 3 | -93% vs v0.4.1 (45/500) |
| Single-SNP coloc spike grid FP (380 loci) | 0 | 0 | 0/190 matched + 0/190 OOS n=300 |
| Near-identity LD C2c (eye / eps=1e-11) | 12 / 12 | 12 / 12 | 2,592 sweep: 2289 to 2289, 0 FP |
| Dense signal ceiling C2a k=12 z=6 recall | 0.417 | 0.417 | 1.000 coverage |
| Dense signal ceiling C2b k=25 recall (75) | 53 | 53 | Coverage 1.000 (sampled-LD locus) |
| Dense signal ceiling C2b k=50 recall (150) | 100 | 100 | Coverage 1.000 |
| Indefinite-LD null FP (300 loci, -0.02..-0.50) | 0 | 0 | Exact Weyl 1.0 bound; TP 273 to 273 |
| Mixed isolated-variant ECE (500 loci) | 0.126 | 0.126 | 0.1256 to 0.1256; 0/100 null FP |
| Both-orders paired-role coloc null FP (100 pairs) | 0 | 0 | Max swap diff 4.07e-19 |

![APSIDAL colocalization, real GWAS robustness, and V2G linking](figures/fig2_coloc_real_gwas.png)

### Colocalization, Multi-Ancestry, and External V2G (v2 Split & K562)

| Task / Metric | APSIDAL 0.10.0 | APSIDAL 0.9.0 | coloc.abf 5.2.3 | coloc.susie 5.2.3 |
|---|---:|---:|---:|---:|
| Balanced H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Multi-signal K=2 vs K=2 AUROC (H4 TPR) | 1.000 (1.000) | 1.000 (1.000) | 0.827 (0.267) | 1.000 (0.933) |
| Sample overlap rho=0.5 H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| Out-of-sample LD H3 vs H4 AUROC (FPR) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 0.804 (0.650) |
| 4-trait exact cluster accuracy | 1.000 | 1.000 | — | — |
| EB prior shift pi4 sparse to dense | 0.060 to 0.635 | 0.060 to 0.635 | — | — |

On `dev_odd`, OOS colocalization `S7d` holds 1.000 (`blind_even` 0.973, `blind_v2` 1.000); 3-vs-3 colocalization (40 seeds) gives 0/40 FP at r=0.44 and r=0.72. Open CRISPRi K562 holds 0.435 (distance-only), 0.519 (with chromatin), and 0.468 (all-genes chromatin; Fulco 2019: 0.472).

On v2 multi-ancestry loci (EUR, AFR, EAS), APSIDAL 0.10.0 achieves 0.978 coverage and 0.848 AUPRC; masked EAS/AFR recovery is 17/18 each. Informative annotations add +0.131 AUPRC while shuffled annotations correlate at 1.0000.

### Real Public GWAS and GTEx v8 Validation (1000G N=503 LD)

We evaluated GLGC lipids (N up to 1,320,016), rheumatoid arthritis (N=97,173), coronary artery disease (N=1,165,690), height (N=1,597,374), type 1 diabetes (N=457,695), and ulcerative colitis (N=417,932) paired with 1000 Genomes EUR LD (N=503) and GTEx v8 eQTLs (45 non-CAD loci plus 4 CAD loci).

| Split / Method | Median CS / Locus | Gold-Variant Recall | V2G Top-1 | V2G Top-3 | Real Null FPR |
|---|---:|---:|---:|---:|---:|
| v2 split (16 loci, 62 nulls) — **APSIDAL 0.10.0** | 1.0 | 0.667 | 0.813 | 1.000 | 0.000 |
| v2 split — APSIDAL 0.9.0 | 1.0 | 0.667 | 0.813 | 1.000 | 0.000 |
| v2 split — SuSiE-RSS 0.14.2 / + est_s | 5.5 / 5.5 | 0.500 / 0.667 | — | — | 0.000 |
| v2 split — Nearest TSS | — | — | 0.563 | 0.875 | — |
| Even reg (15 loci, 31 nulls) — **APSIDAL 0.10.0** | 1.0 | 0.818 | 0.800 | 1.000 | 0.000 |
| Even reg — APSIDAL 0.9.0 | 1.0 | 0.818 | 0.800 | 1.000 | 0.000 |
| Even reg — SuSiE-RSS 0.14.2 / + est_s | 8.0 / 9.0 | 0.455 / 0.545 | — | — | 0.000 |
| Even reg — Nearest TSS | — | — | 0.933 | 1.000 | — |
| Odd dev (14 loci, 24 nulls) — **APSIDAL 0.10.0** | 1.0 | 0.900 | 0.857 | 1.000 | 0.000 |
| Odd dev — APSIDAL 0.9.0 | 1.0 | 0.900 | 0.857 | 1.000 | 0.000 |
| Odd dev — SuSiE-RSS 0.14.2 / + est_s | 6.5 / 9.0 | 0.700 / 0.900 | — | — | 0.000 |
| Odd dev — Nearest TSS | — | — | 0.714 | 0.929 | — |

Across all 117 real GWAS null blocks, APSIDAL 0.10.0 flags 0 loci (0.000 FPR). Pooled Internal-27 gold recall holds at 22/27; live end-to-end V2G Top-1 holds at 37/45 (Top-3 stays 45/45; standalone Open Targets L2G holds 304/436 Top-1, 0.720 AUPRC).

Adding GLGC East Asian and African cohorts places 11/15 validated variants in a CS jointly (13/15 EUR alone), sharpening SORT1 (0.290 to 0.998, CS 4 to 1), HMGCR (0.923 to 0.999), and HNF1A (0.446 to 0.823).

### Cold-Cache Runtime Scaling (8 CPU Threads, Paired Same-Container)

Runs compare live v0.9.0 and v0.10.0 in fresh child subprocesses with cleared caches and no bytecode cache (`-B`). Real 1000G rows report 3x paired means and 50,000-variant matrix-free rows report 3x fresh paired means (all 3 runs retained). Peak RSS is read directly from `/proc/self/status` `VmHWM`.

| Benchmark Locus (Runs) | v0.9.0 | APSIDAL 0.10.0 | Ratio | Peak RSS (VmHWM) |
|---|---:|---:|---:|---:|
| Locus p=542 (3x mean) | 0.080 s | 0.081 s | 1.019x | — |
| Locus p=1500 (3x mean) | 0.438 s | 0.456 s | 1.042x | — |
| Locus p=3000 (3x mean) | 1.993 s | 1.951 s | 0.979x | 521.4 MiB |
| FactoredLD 50,000 n=250 (3x paired) | 0.965 s | 0.930 s | 0.964x | 726.7 MiB |
| FactoredLD 50,000 n=2,504 (3x paired) | 11.665 s | 11.860 s | 1.017x | 4188.0 MiB |
| Sparse banded 50,000 bw=10 (3x paired) | 12.067 s | 3.992 s | 0.331x | 523.2 MiB |

Peak RSS is 521.4 MiB (p=3,000), 1003.1 MiB (p=5,000 AR(1), 5.89 s cold, 1.16 s warm), and 523.2 MiB (-37.5%) at sparse p=50,000. Full 1,073-case suites (v3 to v7, 3x interleaved) run 0.990x to 1.014x vs v0.9.0 (mean 1.001x).

Order-invariant `link_genes()` (21x paired medians, 1 thread) runs 35.20 ms matrix GRN (vs 35.19 ms) and 34.16 ms DF GRN (vs 34.17 ms).

## Honest Limitations

- **2-SNP adjacent OOS spikes & coloc inflation:** Paired 1-SNP spikes stay 0/380, matched 2-SNP spikes hold at 30/240, and OOS same-sign 2-SNP hold at 94/120. Under 2.5x inflation, `s2_bg` trades z=5 power (4/24; z=7: 21/24) for 3/500 nulls; a 12-SD shared outlier mode gives rho 0.49 (0/20 H4).
- **ELBO scope & low-rank recall:** Strict gated ELBO holds on dense and `FactoredLD` inputs (truncated sparse s > 0 remains an approximation). Fisher-orthogonal shrink holds low-rank recall at 110/480 projectors and 21/200 few-haplotype 12-SNP loci; v0.9.0 removes the tau2=0 branch step.
- **Scope & limitations:** Debiased `R_eff` is single-locus only; multi-ancestry fine-mapping requires dense LD matrices; `link_genes()` with `eqtl_coloc` varies slightly with credible-set `coverage` (0.056 diff with eQTL coloc, 0.0 without).
- **Window-global noise covariance & isolated variants:** Joining two distinct-chromosome blocks shares one noise fit (G2 drops 18/47 CSs vs 14 in v0.8.0, G4 drops 7 vs 3; 0 false null sets). One-sided hidden-tag tests still report monomorphic tags as singletons under mismatched LD (39/40 C3a, 39/40 C3b).
- **Large-locus sparse & operator solver:** Connected blocks exact (1000G p=3,300 8.89e-13); Lanczos + repair matches 59/60 mismatched loci (p=3,600 0.037 dPIP, 4/4 CSs; 50k RAM -37.5%, LD-matched 1-sig 1.9–2.7x faster). Tradeoffs: white-noise 50k 1->0 CS; 6-sig 10.3->20.4 s (50k) & 2.26->8.28 s (10k); `LinearOperator` 3.6k 0.37->5.47 s (10k 68.3 s / 4.26 GB); wide-band 33k 6.36->46.0 s.
- **Open constant cliffs & V2G empirical weights:** 33 open sensitive-cliff rows (1.05 sparse rank cliff removed; 5 sparse bounds opened) plus 3 accepted declared priors on standalone `coloc()` — full inventory in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

See [METHOD.md](METHOD.md) for exact equations, [CHANGELOG.md](CHANGELOG.md) for the complete tradeoff list, and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.

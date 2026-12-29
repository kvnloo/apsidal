# APSIDAL

**Zero-tuning-knob statistical fine-mapping, empirical-Bayes multi-trait colocalization, and variant-to-gene linking built for mismatched LD.**

APSIDAL replaces brittle out-of-sample fine-mapping and fixed-prior colocalization pipelines with a unified causal-block Bayesian engine built on Chow-Liu spanning trees, three-state variant quality inference, multi-cohort effect sharing, and smooth Chow-Liu innovation multi-signal colocalization. It runs on CPU via NumPy, SciPy, and a portable ahead-of-time C++20/OpenMP accelerator with a pure-Python fallback.

![APSIDAL fine-mapping robustness, null calibration, and scaling](figures/fig1_finemap_robustness.png)

## Why APSIDAL

Out-of-sample LD references, allele flips, uneven per-variant sample sizes, and polygenic backgrounds routinely cause summary-statistic fine-mappers to emit spurious credible sets. Fixed-prior colocalization shifts posteriors whenever a guessed prior changes.

- **Unified Chow-Liu tree causal-block MCMC engine:** Learns local LD mismatch, allele flips, and isolated outliers jointly per locus using a spanning-tree conditional likelihood and multi-chain birth/death/swap sampling, with exact sign-aligned permutation and exchangeability symmetrization (0.0 drift).
- **Multi-cohort sharing & panel-unlinked calibration:** Supports up to 16 cohorts with analytic missing-variant LD projection, per-variant sample-size and imputation-info scaling, learned cross-cohort effect correlation, and a branchless zero-constant leave-one-out Bayes mixture separating genuinely isolated variants from monomorphic reference-panel variants.
- **Multi-signal colocalization & multi-trait clustering:** Combines causal-block fine-mapping with exact component-pair multiplicity normalization, smooth empirical-Bayes background-scale shrinkage on canonical Chow-Liu tree innovations, Kent-Tyler overlap correlation, continuous bivariate Gaussian overlap reconciliation, per-signal-pair empirical-Bayes batch priors, and once-per-trait joint multi-trait clustering.
- **Individual-level cis-eQTL & dense in-sample GWAS fine-mapping (v0.17.0):** `finemap_qtl(X, y)` and `finemap_insample(z, R)` integrate out causal effects and unknown noise scale under an exact Normal-Jeffreys likelihood with reversible-jump ISIR, exact slot-permutation detailed balance, parallel tempering, up to 127 signals per region, purity- and coverage-filtered credible sets, and Ledoit-Wolf (2020) analytical nonlinear shrinkage (`Panel(R)`) for same-population LD panels.
- **Matrix-free large-locus scaling & V2G linking:** Accepts dense arrays, `scipy.sparse` CSR matrices, `FactoredLD(X)` / `Genotypes(X)`, and `LinearOperator` inputs with tiled bounded-memory execution, outlier-resistant Blom rank-normal batch annotations, scale-free beta screening, and replicate-invariant empirical-Bayes variant-to-gene linking (`link_genes`).

## Installation

```bash
pip install apsidal
```

Optional extras install PyTorch CUDA support, plotting dependencies, or the test toolchain. To install from source using the pure-Python reference fallback without compiling the C++20 accelerator, set `APSIDAL_PURE_PYTHON=1`.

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

# Multi-ancestry fine-mapping (up to 16 cohorts; optional per-cohort n_list and info_list)
joint = apsidal.finemap_multi_ancestry([z_eur, z_eas, z_afr], [R_eur, R_eas, R_afr])

# Batch colocalization with overlap adjustment and per-signal-pair empirical-Bayes priors
batch = apsidal.coloc_batch([{"z1": z_gwas, "z2": z_eqtl, "R": R}])
print(batch["learned_priors"])

# Batch fine-mapping with outlier-resistant Blom rank-normal empirical-Bayes functional annotations
ann = apsidal.finemap_batch([{"z": z, "R": R, "annotations": A_matrix}])
print(ann["annotation_enrichment"])

# Individual-level cis-eQTL fine-mapping (zero O(p^2) LD matrix; apply Blom rank-INT to heavy-tailed traits)
qtl = apsidal.finemap_qtl(X_geno, y_expr, covariates=C_cov)

# Dense in-sample GWAS fine-mapping (up to 127 signals/region) or Ledoit-Wolf denoised same-population panel
ins = apsidal.finemap_insample(z_insample, R_insample)            # exact in-sample LD
pnl = apsidal.finemap_insample(z, R_same_pop, panel_n=1000)       # Ledoit-Wolf (2020) denoised same-pop LD

# Variant-to-gene linking (10 kb scale, 0.75 decay, 3.5 coding / 1.2 exon log-odds; replicate-invariant chromatin EB)
v2g = apsidal.link_genes(res, variant_pos, genes_df, eqtl_coloc=eqtl_results)
```

Standalone `coloc()` accepts an optional shared-causal prior (`share` or `p12_frac`, default 0.1) and `rho_overlap`; `coloc_batch()` returns pairwise colocalization results with per-signal-pair empirical-Bayes locus priors; `coloc_multi()` evaluates once-per-trait joint overlap clusters without double-counting pairwise ties. Dense, sparse CSR, and `FactoredLD` / `Genotypes` panels work across `finemap()`, `finemap_multi_ancestry()` (up to 16 cohorts, with optional `n_list`, `info_list`, and `masks`), `coloc()`, and `coloc_multi()`. A 1D per-variant `n` vector activates per-variant sample-size noise modeling in `finemap()`, `finemap_multi_ancestry()`, and `coloc()` (uniform scalar `n` leaves standardized z-scores invariant; mixed numeric and `None` entries in `n_list` raise `ValueError`). Use `apsidal.check_beta_scale()` to screen per-allele vs 1-SD beta/SE inputs even without allele frequencies.

## Benchmarks

All numbers below are read verbatim from [benchmarks/numbers.json](benchmarks/numbers.json) on real 1000 Genomes 30x GRCh38 unrelated LD blocks (2,504 individuals, 487 to 550 variants per locus, MHC excluded). Verify the JSON with `python3 benchmarks/verify_numbers.py`.

Evaluation spans eight disjoint splits (8,584 cases; `blind_v4` to `blind_v7` untouched during v0.10.0 development), an open-tier suite (scored once on the final candidate), CRISPRi K562 / Fulco / Open Targets L2G, plus 45 non-CAD real GWAS loci, 4 CAD loci, and 117 null blocks. Full contracts live in [CLAIM.md](CLAIM.md).

APSIDAL 0.17.0 adds a dedicated, ahead-of-time C++20/OpenMP (and exact pure-Python `backend="numpy"`) Normal-Jeffreys collapsed fine-mapping engine for individual-level molecular QTLs (`finemap_qtl(X, y)`) and dense in-sample or same-population GWAS (`finemap_insample(z, R)` with Ledoit-Wolf 2020 `Panel(R)`), while keeping every native v0.16.0 `finemap()`, `coloc()`, and `finemap_multi_ancestry()` output 100% bit-identical (0.0 drift across all open-suite metrics; 4x balanced 1-thread same-VM median open-suite runtime unchanged at 442.07 to 441.73 s and median peak RSS 486.07 to 485.03 MiB). Every credible set returned by `finemap_qtl` and `finemap_insample` belongs to a signal with posterior probability >= coverage (0.95) and has LD purity >= min_purity (0.50), the purity rule susieR 0.14.2 also applies (whereas v0.16.0 `finemap()` returns sets as emitted, including sets with purity < 0.50). On 50 genes (p = 2,000, n = 450, K = 1..4) with genotypes simulated from real 1000G EUR LD blocks, `finemap_qtl` beats real susieR 0.14.2 (`L = 10`) on AUPRC (0.3600 vs 0.3259, +3.41 pp), 95% CS recall (0.8780 vs 0.8374, 108/123 vs 103/123), and 95% CS coverage (0.9554 vs 0.9107, 107/112 vs 102/112), with 0/100 permuted-expression and 0/50 Blom rank-INT t3 null false credible sets (vs 1/150 for susieR 0.14.2), method-only runtime 0.586 s/gene on signal genes (susieR: 0.454) and 0.181 s/gene on nulls (susieR: 0.266), and matrix-free p = 5,000 scaling (0.803 s signal / 0.262 s null, 240.15 MiB peak RSS). On dense synthetic block-AR(1) exact-LD regions (p = 600, K = 12 to 50, 10 regions each), `finemap_insample` shatters v0.16.0's Kmax = 12 cap and reaches 0.8240 (412/500) purity-filtered 95% CS recall at K = 50 (0.9975 coverage, 0.9946 AUPRC, median CS size 1.0, 464 TP / 1 FP at PIP >= 0.9) versus 0.0080 (4/500) for v0.16.0, 0.1780 for susieR 0.14.2 (L = 10), and 0.3560 (173 TP at PIP >= 0.9) for susieR 0.14.2 (L = 50), with 0/100 false credible sets across real-1000G exact-LD nulls under 1.6x and 2.0x variance inflation (1.26x and 1.41x SE inflation, vs 6/100 for susieR 0.14.2). It also restores backward-compatible positional `n` in `finemap(z, R, n)` and closes a pure-Python `_PyData` multi-ancestry variance bug.

**Scope boundary & honest tradeoffs:** Use `finemap_qtl` for individual-level genotypes (`X, y`) and `finemap_insample` strictly for exact in-sample LD or un-regularized same-population reference panels (`panel_n=...`); route cross-ancestry, mismatched, or allele-flipped external LD panels to `apsidal.finemap()`, and apply a Blom rank inverse-normal transformation to heavy-tailed quantitative traits before calling `finemap_qtl`. On dense K = 50 regions, exact multi-chain MCMC takes 419.4 s/region (vs 2.04 s for susieR L = 50) to achieve 2.3x higher CS recall and 2.7x more PIP >= 0.9 causals. At K = 12, susieR with L = 50 finds slightly more (115 against 113 of 120). On finite same-population panels (25 signal + 25 null 1000G EUR loci), `Panel(R)` achieves the highest AUPRC at n' = 1,000 (0.2924 vs 0.2869 v0.16.0 and 0.2751 susieR 0.14.2) with higher coverage than susieR (0.9024 vs 0.8200) and 0/50 null FPs, while trailing v0.16.0 `finemap()` on CS recall at both n' = 500 (0.4918 vs 0.7049) and n' = 1,000 (0.6066 vs 0.7869) and AUPRC at n' = 500 (0.2647 vs 0.3135); susieR also finds more at both sizes (0.6393 and 0.6721) and has the higher AUPRC at n' = 500 (0.2729).

![Causal variants found, correct credible sets, AUPRC and runtime of APSIDAL 0.17.0 against 0.16.0 and susieR](figures/fig3_insample_qtl_benchmarks.png)

### v0.17.0 Highlights: Individual-Level Cis-eQTL, Dense In-Sample GWAS & Ledoit-Wolf Panel vs v0.16.0 & susieR 0.14.2 (Paired Single-Hardware)

| Benchmark | APSIDAL 0.16.0 / susieR 0.14.2 | APSIDAL 0.17.0 | Delta |
|---|---:|---:|---:|
| Open-suite full parity vs v0.16.0 (max metric drift) | 0.0000 | 0.0000 | Bit-exact 0.0 native parity |
| Open-suite full 1-thread runtime (4x balanced AB/BA median) | 442.07 s | 441.73 s | Unchanged (-0.08%, within noise) |
| Open-suite full peak RSS (4x balanced 1t median) | 486.07 MiB | 485.03 MiB | Unchanged (-0.21%, within noise) |
| Cis-eQTL p = 2,000, n = 450 AUPRC (50 1000G-LD genes) | 0.3259 (susieR 0.14.2 L=10) | 0.3600 (`finemap_qtl`) | +3.41 pp AUPRC |
| Cis-eQTL p = 2,000, n = 450 95% CS Recall (Cov / Med CS) | 0.8374 (0.9107 / 12.5) | 0.8780 (0.9554 / 13.0) | +4.07 pp Recall, +4.46 pp Cov |
| Cis-eQTL nulls (100 perm + 50 rank-INT t3 CS FP) | 1 / 150 (susieR 0.14.2 L=10) | 0 / 150 (`finemap_qtl`) | 0 FP, faster null call (0.181 vs 0.266 s) |
| Dense block-AR(1) K = 16 95% CS Recall (Cov / AUPRC) | 0.8438 (v0.16.0) / 0.9125 (susieR L=50) | 0.9500 (1.0000 / 1.0000) | +10.6 pp vs v0.16.0, +3.8 pp vs susieR L=50 |
| Dense block-AR(1) K = 30 95% CS Recall (Cov / AUPRC) | 0.6533 (v0.16.0) / 0.4733 (susieR L=50) | 0.8600 (1.0000 / 0.9940) | +20.7 pp vs v0.16.0, +38.7 pp vs susieR L=50 |
| Dense block-AR(1) K = 50 95% CS Recall (Cov / AUPRC / PIP>=0.9) | 0.0080 (v0.16.0) / 0.3560 (173 TP, susieR L=50) | 0.8240 (0.9975 / 0.9946 / 464 TP, 1 FP) | +81.6 pp vs v0.16.0, +46.8 pp vs susieR L=50 (419.4 s) |
| Inflated exact-LD nulls (100 1000G loci, 1.6x & 2.0x var) | 6 / 100 CS FP (susieR 0.14.2 L=10) | 0 / 100 CS FP (`finemap_insample`) | 0 FP under 1.26x-1.41x SE inflation |
| Same-pop `Panel(R)` n' = 500 AUPRC / Rec / Cov (Null25) | 0.3135 / 0.7049 / 0.9730 (v0.16.0); 0.2729 / 0.6393 / 0.7600 (susieR) | 0.2647 / 0.4918 / 0.8529 (0 / 25) | +9.3 pp Cov vs susieR; lowest AUPRC and recall |
| Same-pop `Panel(R)` n' = 1,000 AUPRC / Rec / Cov (Null25) | 0.2869 / 0.7869 / 0.9565 (v0.16.0); 0.2751 / 0.6721 / 0.8200 (susieR) | 0.2924 / 0.6066 / 0.9024 (0 / 25) | Highest AUPRC (+1.73 pp vs susieR), +8.2 pp Cov vs susieR; lowest recall |
| Pure-noise, invariance and halved-or-doubled-setting checks (new functions) | — | 0 / 65 structureless; 8/8 exact 0.0 (incl. 10-locus 1000G ins perm 0.0) | dAUPRC at most 0.0010; recall moves by 1 of 20 causals |

APSIDAL 0.16.0 replaces the legacy variational IBSS stack with a unified causal-block Bayesian engine (retiring over 9,100 lines across five legacy modules, reducing total package source lines from 17,307 to 13,122, cutting Python AST numeric literals from 5,695 to 3,960, and reducing open sensitive constants from 33 to 8 with zero sensitivity cliffs). On paired single-hardware benchmarks against APSIDAL 0.14.1, v0.16.0 raises causal recall across every fine-mapping regime (+6.0 to +51.5 percentage points across all seven 4-split families) and lifts AUPRC by +23% to +52% on admixed AMR, disjoint N=251, moderate-SNR, allele-flip, and Finnish panels. On real GWAS loci, gold recovery rises from 13/17 (76.5%) to 16/17 (94.1%) on the open benchmark (asthma, Crohn's disease, prostate cancer, and type 2 diabetes) and from 17/21 to 19/21 on a separate 21-locus panel (GLGC lipids, rheumatoid arthritis, and coronary artery disease; 19 to 21 of 21 across 6 independent seeds). On 360 multi-signal colocalization pairs, AUROC jumps +23.61 percentage points (0.6568 to 0.8929; paired bootstrap 95% CI +17.37 to +29.62 pp; 35 to 75 of 180 true calls at PP.H4 >= 0.50 with 1 false call, and 29 to 34 of 180 at PP.H4 >= 0.80 with 0 false calls) with 0/1,250 false H3 calls across all colocalization null banks (down from 30/1,250 in v0.14.1) and exact 0.0 trait-swap symmetry (max |delta PP.H4| = 1.4e-17). Full multi-suite peak RAM drops 23.9% by median (700.1 to 532.5 MiB; mean 692.1 to 532.9 MiB), while preserving 0/1,414 pure fine-mapping nulls, 0/1,250 colocalization H3 nulls, and 0.0 exact permutation and sign-flip drift.

### v0.16.0 Highlights: Unified Causal-Block Engine vs APSIDAL 0.14.1 (Paired Single-Hardware)

| Benchmark | APSIDAL 0.14.1 | APSIDAL 0.16.0 | Delta |
|---|---:|---:|---:|
| Open-suite OOS AMR AUPRC (Pow) | 0.2152 (0.5667) | 0.3267 (0.7333) | +51.8% AUPRC (+16.7 pp Pow) |
| Open-suite disjoint N=251 AUPRC (Pow) | 0.2991 (0.6667) | 0.4432 (0.9333) | +48.2% AUPRC (+26.7 pp Pow) |
| Open-suite 1% allele-flip AUPRC | 0.3470 | 0.4441 | +28.0% AUPRC |
| Open-suite large p=1,400 matched AUPRC (Cov / Pow) | 0.2759 (0.9189 / 0.7556) | 0.3102 (0.9750 / 0.8667) | Wins AUPRC (+12.4%), Cov (+5.6 pp), Pow (+11.1 pp) |
| Real GWAS gold recall (open 17 loci) | 0.7647 (13 / 17) | 0.9412 (16 / 17) | +17.65 pp (+3 gold loci) |
| Real GWAS gold recall (separate 21 loci) | 17 / 21 (81.0%) | 19 / 21 (90.5%) | +2 gold loci (19 to 21 across 6 seeds) |
| Mismatched Finnish 200-locus stress AUPRC (Cov / Pow) | 0.2294 (0.9557 / 0.3810) | 0.2912 (0.9908 / 0.6316) | +26.9% AUPRC, +3.5 pp Cov, +25.1 pp Pow |
| Moderate-SNR 120-locus AUPRC (Cov / Pow) | 0.2651 (0.9524 / 0.5433) | 0.3745 (0.9774 / 0.7600) | +41.3% AUPRC, +21.7 pp Pow |
| 1000G Finnish 1-outlier / 3-outlier AUPRC | 0.1953 / 0.1773 | 0.2886 / 0.2421 | +47.8% / +36.6% AUPRC (+6.4 pp 3-out Cov) |
| 4-split OOS Finnish S2b AUPRC (Cov / Pow) | 0.2340 (0.9484 / 0.4139) | 0.2868 (0.9731 / 0.5861) | +22.6% AUPRC, +17.2 pp Pow |
| 4-split cross-ancestry S3 Pow (AUPRC / Cov) | 0.2761 (0.2630 / 0.9241) | 0.7910 (0.2158 / 0.8952) | +51.5 pp Pow (-4.7 pp AUPRC, 0 zero-output) |
| 360-pair multi-signal colocalization AUROC | 0.6568 | 0.8929 | +23.61 pp (95% CI +17.4 to +29.6 pp; 34 TP, 0 FP at 0.80) |
| Single-signal high-LD OOS coloc AUROC (H3 FPR at 0.8) | 0.9856 (16.7%) | 0.9467 (10.0%) | -3.9 pp AUROC, -6.7 pp H3 FPR at 0.8 |
| Full multi-suite peak RSS (1t, 3x same-VM mean) | 692.1 MiB (median 700.1 MiB) | 532.9 MiB (median 532.5 MiB) | -23.9% median / -23.0% mean |
| Full multi-suite runtime (1t, 3x same-VM mean) | 80.53 s (median 83.03 s) | 403.28 s (median 399.99 s) | 4.82x median / 5.01x mean (MCMC trade for recall and RAM) |
| Pure nulls across all 5 null classes | 0 / 1,414 FM; 30 / 1,250 coloc H3 | 0 / 1,414 FM; 0 / 1,250 coloc H3 | 0 FP; 0.0 perm/sign/trait-swap drift; 6-seed: 0.0136% PIP flips on 1000G (1/30 CS), 0.0538% on real GWAS (8/21 CS) |

**Honest tradeoffs in v0.16.0:** Multi-chain causal-block MCMC with tiled spectral background inference is slower than single-pass variational IBSS (full multi-suite 1-thread median runtime 83.03 s to 399.99 s [4.82x]; 4-split 2,292-locus 4-thread runtime 229.80 s to 1100.83 s [4.79x]; sparse 50,000-variant 4-thread median runtime 8.48 s to 27.60 s [3.26x] with peak RAM 405.7 to 628.6 MiB; 10,000-variant genotype matrix 4-thread median runtime 1.57 s to 8.98 s [5.71x] with peak RAM 293.2 to 367.0 MiB), while lowering full multi-suite peak memory by 23.9% (median 700.1 to 532.5 MiB). Under extreme LD mismatch or high SNR, wider calibrated credible sets trade some single-SNP PIP concentration for substantially higher recall (S1_matched AUPRC 0.5021 to 0.4999 at +9.5 pp recall; S1b_k12 AUPRC 0.6274 to 0.5823 at +18.1 pp recall and +4.0 pp coverage; S2c high-N AUPRC 0.4807 to 0.4081 at +7.8 pp recall and +4.6 pp coverage; S3 cross-ancestry AUPRC 0.2630 to 0.2158 at +51.5 pp recall; S4 corrupt AUPRC 0.4657 to 0.4412 at +6.0 pp recall; EUR 3-outlier AUPRC 0.3592 to 0.3235; real GWAS median CS size 3 to 9 and cohort PIP rank correlation 0.5171 to 0.3662 for 13/17 to 16/17 open-suite and 17/21 to 19/21 on the separate 21-locus panel). On single-signal colocalization benchmarks, AUROC trades modestly (open-suite OOS 0.9856 to 0.9467 with H3 FPR at 0.80 lowered from 16.7% to 10.0%; synthetic suite3_60 0.8933 to 0.8111; sample-overlap rho=0.5 1.0000 to 0.9969) while 360-pair multi-signal colocalization rises +23.61 pp (0.6568 to 0.8929). Under dense high-heritability polygenic stress (not pure nulls, which remain 0/1,414 fine-mapping and 0/1,250 colocalization H3 pairs), false-positive counts rise modestly (S5f 5/200 to 18/200; polygenic-mismatch 672 bank 32/672 to 92/672; open-suite stress_4 7/50 to 12/50 with 0 PIP>0.9 vs 1 in v0.14.1; synthetic AR inflated overlap coloc 0/250 to 2/250 H4 with 0/250 H3, and 0/150 to 3/150 on inf150). By default, v0.16.0 searches up to 12 causal signals per region (Kmax = 12, versus unbounded IBSS in v0.14.1), so regions with more than 12 independent causal variants recover fewer signals than v0.14.1 (in a small simulation, none at 30 or more, where v0.14.1 finds 85 of 90). On open-suite high-LD OOS colocalization, wrong H4 calls at 0.80 drop from 5 to 3 while wrong calls at 0.50 rise from 10 to 12; under extreme 50:1 uneven sample sizes, 4 of 10 loci rank a high-N neighbor first while retaining 10/10 coverage and 0/20 inversions at 10:1 and 20:1.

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
- **Scope & limitations:** Debiased `R_eff` is single-locus only; `link_genes()` with `eqtl_coloc` varies slightly with credible-set `coverage` (0.056 diff with eQTL coloc, 0.0 without).
- **Window-global noise covariance & isolated variants:** Joining two distinct-chromosome blocks shares one noise fit (G2 drops 18/47 CSs vs 14 in v0.8.0, G4 drops 7 vs 3; 0 false null sets). One-sided hidden-tag tests still report monomorphic tags as singletons under mismatched LD (39/40 C3a, 39/40 C3b).
- **Large-locus sparse & operator solver:** Connected blocks exact (1000G p=3,300 8.89e-13); Lanczos + repair matches 59/60 mismatched loci (p=3,600 0.037 dPIP, 4/4 CSs; 50k RAM -37.5%, LD-matched 1-sig 1.9–2.7x faster). Tradeoffs: white-noise 50k 1->0 CS; 6-sig 10.3->20.4 s (50k) & 2.26->8.28 s (10k); `LinearOperator` 3.6k 0.37->5.47 s (10k 68.3 s / 4.26 GB); wide-band 33k 6.36->46.0 s.
- **Open sensitive constants & V2G empirical weights:** Reduced from 33 to 8 open sensitive constants in v0.16.0 (4 smooth causal-block priors/levels + 4 variant-to-gene biological priors) — full inventory and 0.5x/2x sweep in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

See [METHOD.md](METHOD.md) for exact equations, [CHANGELOG.md](CHANGELOG.md) for the complete tradeoff list, and [CLAIM.md](CLAIM.md) for verified contracts and split provenance.


## Single-Cell `.pbx` Ingestion

`finemap_qtl()` and `coloc()` directly ingest local or HTTP(S) Range `.pbx` v1 single-cell files with zero extra mandatory dependencies (automatically delegating to `panbiota-pbx` when installed):

```python
import apsidal

# Inspect a local or remote .pbx file
info = apsidal.pbx_summary("study.pbx")

# Direct donor-pseudobulk cis-eQTL fine-mapping from .pbx + genotypes
res = apsidal.finemap_qtl(
    X_geno, "study.pbx",
    gene="APOE", donor_col="donor", sample_ids=geno_donors,
    cell_type_col="cell_type", cell_type="Microglia",
    covariate_cols=["age", "batch"], rank_int=True,
)

# Direct single-cell eQTL -> GWAS colocalization
col = apsidal.coloc(
    z_gwas, "study.pbx", R_ld,
    X2=X_geno, gene2="APOE", donor_col2="donor", sample_ids2=geno_donors,
)
```

CLI entrypoints: `apsidal pbx-info study.pbx` and `apsidal finemap-qtl --genotypes X.npy --pbx study.pbx --gene APOE --donor-col donor`.

## License

Apache-2.0. Copyright 2026 Alexander Tarashansky, OpenEvidence.

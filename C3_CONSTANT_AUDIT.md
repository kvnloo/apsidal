# APSIDAL Constant Audit (v0.16.0)

## Executive Summary
- **Python AST Numeric Literals (`src/apsidal/*.py`):** Reduced **`5,695 -> 3960`** (`-30.5%`) by retiring the legacy variational IBSS stack (`_finemap.py`, `_multi.py`, `_meta_n.py`, `_pairs.py`, `_coloc.py`) and replacing it with the unified causal-block C++20/Python engine (`13,122` total `src/apsidal/` lines vs `17,307` in `v0.14.1`):
  - `_spectral.py`: `1779` (retained Householder exact-alias spectral eigensystem & validation utilities)
  - `_engine.py`: `1461` (unified causal-block engine, pure-Python fallback, and smooth $O(p)$ Chow-Liu colocalization)
  - `_reference.py`: `296` (exact reference parity twin)
  - `_api.py`: `238` (public API, batch annotation EM, multi-trait colocalization)
  - `_link.py`: `183` (variant-to-gene empirical-Bayes linking)
  - `_native.py`: `3`, `__init__.py`: `0`, `_types.py`: `0`
- **Primary Open Sensitive Fine-Mapping & V2G Constants:** **`8`** (`4` smooth causal-block priors/levels + `4` biological V2G priors in `_link.py`, down from `33` in `v0.14.1`). Across all `12` `0.5x / 2.0x` perturbations of the core fine-mapping constants on 30 real 1000G mismatched loci + 20 nulls, **`max |dAUPRC| <= 0.0112`** and **null FPs = `0 / 20` on every perturbation (`0` sensitivity cliffs)**.

## 1. Core Fine-Mapping `0.5x / 2.0x` Sensitivity Sweep (30 Real 1000G Mismatched Loci + 20 Nulls)

| Constant | File | Default | Sweep (`0.5x / 2x`) | Max `|dAUPRC|` | Max `|dRecall|` | Null FP (`0.5x / 2x`) | Classification |
|---|---|---:|---|---:|---:|---|---|
| `s2` (LD-error variance load) | `_engine.py` / `apsidal_core.cpp` | `5.0` | `2.5 / 10.0` | `0.0112` | `0.0334` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `v` (causal effect prior variance) | `_engine.py` / `apsidal_core.cpp` | `100.0` | `50.0 / 200.0` | `0.0057` | `0.0500` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `pu` (flip/outlier prior) | `_engine.py` / `apsidal_core.cpp` | `0.01` | `0.005 / 0.02` | `0.0057` | `0.0167` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `ratio` (LD-error/shrinkage coupling) | `_engine.py` | `(1.5, 1.0)` | `(0.75, 1.0) / (3.0, 1.0)` & `(1.5, 0.5) / (1.5, 2.0)` | `0.0106` | `0.0500` | `0/20` / `0/20` | `OPEN_SENSITIVE` |
| `Kmax` (max causal signals) | `_engine.py` | `12` | `6 / 24` | `0.0010` | `0.0166` | `0/20` / `0/20` | `HARMLESS_FLAT` (on 1–12 signal loci; denser regions return fewer sets, 8 at 16 and 20 signals and 0 at 30 or more, documented as an explicit v0.16.0 tradeoff in README.md and Figure 1 Panel A) |

## 2. Complete C++20 (`apsidal_core.cpp`), Colocalization (`_engine.py`), API (`_api.py`), and V2G (`_link.py`) Constant Inventory

| Constant / Grid | Location | Value | Classification & Provenance |
|---|---|---|---|
| `SQA` (quadratic shrinkage load) | `apsidal_core.cpp` | `6.0` | `EMPIRICAL_PRIOR` (measured across 30 1000G regions x 7 panel pairs, median 6.6) |
| `SQN` (quadratic variant-noise load) | `apsidal_core.cpp` | `2.0` | `DERIVED` (Gaussian 4th cumulant variance factor `2 sigma^4`) |
| `WMAX`, `w[10]` (background window cap/grid) | `apsidal_core.cpp` | `30`, log-spaced grid | `INFRA/GRID` (polygenic background quadrature grid) |
| `CORE = 16`, `HALO = 8`, `TILE_CAP = 2048` | `apsidal_core.cpp` | `16, 8, 2048` | `INFRA/TILE` (bounded-memory large-locus tiling; continuity verified across `2047->2049` & `4096->4097`) |
| `close(): q*q >= 0.1` | `apsidal_core.cpp` | `0.1` | `INFRA/PROPOSAL` (MCMC local swap candidate neighborhood; detailed balance preserved) |
| `DM = 16`, `KM = 32` | `apsidal_core.cpp` | `16, 32` | `INFRA/CAPACITY` (max 16 cohorts validated in Python+C++, max 32 tracked active signals) |
| Analytic `Gap` missing-variant projection | `apsidal_core.cpp` | `0` new constants | `DERIVED` (closed-form precision-weighted LD mean + conditional variance for unmeasured variants) |
| Multi-cohort shared-effect `agree`/`shared` | `apsidal_core.cpp` | `0` new constants | `DERIVED` (empirical-Bayes cross-cohort effect correlation & per-cohort information `know`/`pv`) |
| Branchless `UNSEEN` leave-one-out Bayes mixture | `apsidal_core.cpp` | `0` new constants | `DERIVED` (`w_sq = (a+f)^2 / ((a+f)^2 + r2bar^2)` prior + `q = r2bar` spike-and-slab posterior) |
| `share` (`p12_frac` prior) | `_engine.py`, `_api.py` | `0.1` | `DECLARED_PRIOR` (user-overridable coloc shared-causal prior) |
| Coloc background mask (`|mu|<1.0`, `|z|<3.5`, `pip<0.1`, `m_bg>=16`) | `_engine.py` | `1.0, 3.5, 0.1, 16` | `DERIVED/INFRA` (excludes active causal shadows before robust Student-$t_4$ scale & Kent-Tyler rho estimation) |
| Coloc continuous log-sigma James-Stein shrinkage (`v_eb = 1/(n_b - 1)`) | `_engine.py` | `0` tuning knobs | `DERIVED` (positive-part empirical-Bayes shrinkage; strictly C^0 continuous at sigma = 1.0, zero cliff) |
| Coloc bivariate Gaussian overlap (`rho` clip `0.98`, `v_eff = 100.0`) | `_engine.py` | `0.98, 100.0` | `INFRA/PRIOR` (numerical PSD guard & matching causal prior variance; exact 0.0 shift at rho = 0) |
| Multi-signal pair multiplicity `1 / (K1 * K2)` & per-pair EM | `_engine.py`, `_api.py` | `0` new constants | `DERIVED` (exact component-pair normalization preventing H3-to-H4 collapse in multi-signal loci) |
| Once-per-trait joint `coloc_multi()` posterior | `_api.py` | `0` new constants | `DERIVED` (`prod_t q_t(j)` with joint-overlap clustering; eliminates phantom triangles & tie squaring) |
| Blom rank-normal annotation transform (`3/8`) | `_api.py` | `0.375` | `DERIVED` (standard Blom normal-score continuity correction; immune to extreme outliers) |
| `check_beta_scale()` `SD(Y)`-invariant IQR rule | `_spectral.py` | `0.05` log-IQR | `DERIVED` (Hardy-Weinberg `log(1/sqrt(2p(1-p)))` IQR vs constant `genotype_standardized` scale) |
| 1D interval-union `cov_sp` & deduplicated two-sided `v_cis` | `_link.py` | `0` new constants | `DERIVED` (replicate-invariant genomic union integral + deduplicated Normal(0, 1) cis-structure BF) |
| `_link.py` biological priors (`d0=10kb`, `decay=0.75`, `coding=3.5/exon=1.2`, `cis_bg=0.10`) | `_link.py` | `4` rows | `OPEN_SENSITIVE` (empirical genomic distance & regulatory priors) |
| Higham alias tolerance `min(1e-12, 64*eps*sqrt(p))` | `_spectral.py` | `64.0` | `HARMLESS_FLAT` (verified `0.0` dPIP across `32x/64x/128x` on 45 real 1000G blocks) |

## 3. Retired Legacy Constants (`v0.14.1 -> v0.16.0`)
Retiring `_finemap.py`, `_multi.py`, `_meta_n.py`, `_pairs.py`, and `_coloc.py` eliminated **25 open sensitive / heuristic constants** (IBSS ELBO convergence gates, spectral ridge floors, Schur spike ceilings, the hard `|rho| > 1e-3` sample-overlap gate, and multi-tier `m1`/outlier guards) in favor of one unified probabilistic engine with `0` sensitivity cliffs.

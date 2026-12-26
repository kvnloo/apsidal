# APSIDAL C3 Constant-Cliff Audit (`v0.10.0`, `3,918` Python AST Numeric Literals)

> **Historical `v0.5.0` snapshot (see `v0.10.0` section below for current state):** AST literals `2,141 -> 2,233` (`+92` vs `v0.4.1`); **`9` open `CLIFF/HEURISTIC` rows** (down from `11` in `v0.4.1` and `13` in `v0.3.1`: both `#9 tol_q` and `#11 _coloc.py:304` `k_top = 2048 -> 512` eliminated!) + `3` accepted declared priors (see [v0.5.0 Update](#eliminated-in-v050) below; Sections A–B retain the historical baseline with updated line citations).

- **Repository / Base SHA:** `openevidence/apsidal` @ `16e3faa` (`v0.2.0`, 9 Python files, 1 C++20 file)
- **Inventory totals (AST):** 2 Python named constants, 0 C++ named constants, 303 Python inline non-trivial literals (305 Python total), plus 2 distinct non-trivial C++ literals (`1e-12`, `1e-3`) and 12 skipped small-integer/`0.5` algorithmic literals inspected manually.
- **Outcome:** **`v0.2.1` release candidate** on branch `c3-canon` (base `16e3faa`, verified on all 3 real-LD 1000G splits) (commit `4cfb70257d6195cbe0390f654a25f24a6fff2904`, isolated clone). Removed **5** arbitrary constants/thresholds (`0.85`, `0.80`, `60`, `0.05`, `8`) and closed **1** structural zero-default cliff (`eb = 0` when `L == 0`, replaced with a branch-free residual SER probe) with **0** new constants added, **0** C++ changes, **0** NDA hits, and **31/31** tests passing (`g++` OpenMP and `clang++` no-OpenMP; 30 passed, 1 skipped with native disabled).
- **Compute scope & caveat:** All sweeps and tests ran locally on CPU capped at `<= 2` threads. Because the large real-LD 1000 Genomes `.npz` suites reside on remote storage excluded from this sweep, constants whose replacement could alter real-LD behavior without prior full-suite ablation (such as `loo_target = 1.05` or `gene_len_floor = 1000`) were intentionally left unchanged and flagged for follow-up. Two of the three removed constants (`0.85/0.80` pass-2 trigger and `60` repair cap) were already ablated on full 1,073-case odd-chromosome 1000G LD during `v0.1.0` verification (`5/420` 4th-decimal-only and `0/420` changes, respectively).

---

## 1. Accounting of All 305 Python AST Entries & C++ Literals

| File | AST Named | AST Inline | Category Breakdown (by occurrence count) |
|---|---:|---:|---|
| `src/apsidal/_finemap.py` | 1 | 139 | 1 exact derived (`_CHI2_1_MEDIAN`), 48 IEEE-754 numerical floors/guards (`1e-12`, `1e-10`, `1e-300`, `1e300`, `1e12`, `-1e9`), 22 optimization grid/budget literals, 14 convergence tolerances, 3 user API defaults (`coverage=0.95`), 2 indexing/tuple (`logits[:,3]`, `p//20`), 2 Student-t `nu=3` (`3.0, 4.0`), 48 statistical thresholds/priors/caps audited below |
| `src/apsidal/_coloc.py` | 0 | 87 | 31 IEEE-754 floors/clamps (`1e-12`, `1e-24`, `1e-300`, `1e12`, `1e100`, `1e-6`), 13 hypothesis-count/indexing literals (`0.2`×5 empty uniform, `5`, `3`, `4`), 7 infra/tile/budget (`2048`, `512`, `256`, `4`, `51`, `8`×2), 36 statistical priors/thresholds/clips/EM-init audited below |
| `src/apsidal/_multi.py` | 0 | 24 | 7 IEEE-754 floors, 8 grid/budget/convergence tolerances (`17`, `9`, `50`, `4.0`, `1e-6`, `1e-7`, `1e-4`, `1e-3`), 1 API default (`0.95`), 1 tie-break (`1e-8`), 4 `rho_grid` (`0.4, 0.75, 0.95` + init `0.75`), 3 spectral tolerance (`1e-6, 4.0, 1e-12`) |
| `src/apsidal/_spectral.py` | 1 | 23 | 1 runtime byte counter (`_EIGH_CACHE_BYTES = 0`), 6 infra/cache/CUDA/hash (`512, 1024×2, 1024×2, 16`), 4 API validation guards (`1e-3×3, 1e100`), 4 IEEE-754/isolation (`1e-12×3, 1e-10`), 9 spectral/nullspace tolerances (`1e-5×4, 1e-4×2, 4.0×2, 1e-12`) |
| `src/apsidal/_reference.py` | 0 | 18 | Twin reference mirroring `_finemap.py` / `_spectral.py` exact grid/floors (`25, 13, 24, 80, 4.0, 1e-6, 1e-8, 1e-10, 1e-12, 1e-4`) |
| `src/apsidal/_link.py` | 0 | 12 | 3 numerical floors (`1e-12×3`), 1 open-interval probability clip (`0.999999`), 8 V2G scale/weight literals audited below |
| `src/apsidal/csrc/apsidal_core.cpp` | 0 | 2 distinct | `1e-12` (determinant/variance floor, lines 104, 105, 126, 127, 174, 175) and `1e-3` (`1 - s` floor matching `s <= 0.999`, line 181); all other literals are `0`, `1`, `0.5`, `2.0` from the exact Gaussian log-BF identity |
| **Total** | **2** | **303 Py + 2 C++** | **Every single entry accounted for (305 Python + 2 C++ + 12 skipped small-int/`0.5` literals)** |

---

## 2. Full Classification Table (All Non-Trivial Mathematical, Structural & Infra Constants)

Legend:
- `DERIVED` — Exact analytical constant, statistical convention, or definition.
- `INFRA/TILE` — Memory budget, tile/thread/chunk size, or API validation guard.
- `HARMLESS_FLAT` — Verified flat or negligible delta under perturbation sweeps.
- `CLIFF/HEURISTIC` — Steep empirical sensitivity cliff or hides an edge case (sub-labeled `FIXED` or `KEPT — <reason>`).

### A. Constants & Cliffs Modified on Branch `c3-canon` (5 literals removed + 1 structural cliff closed)

| Location | Symbol / Literal | Value | Class | Empirical Probe / Perturbation Evidence | Action on `c3-canon` |
|---|---|---:|---|---|---|
| `_coloc.py:91-92` | `eb = 0.0` when `L == 0` | `0.0` | `CLIFF/HEURISTIC` | Structural zero-default cliff on strong OOS shared signals where both fits abstain (`L = 0`): base `mean_rho = +0.9302` (`1/20` flipped `H4 -> 0.000` on the 100-trial `(z1, z2, Rr)` seed-7 sweep (`3/19` on the `(Rr, z1, z2)` draw order tested with `max(z^2)`); `1/40` on `dev_odd` real LD). With `SER` probe: `mean_rho = +0.2007`, **`0/20` flipped**, `null_n200 = 0.4683 -> 0.4659`, `c = 1.6`: `0.4470 -> 0.4447`, `c = 2.0`: `0.4469 -> 0.4446`, `recode_diff = 0.00e+00`, `0` native calls under `backend="numpy"`. | **FIXED:** Branch-free `e_fit + sigmoid(lm_p - log(1 + m_eff)) * E_probe[b^2] / s2_p` on residual `r = z - R beta_mean` with uniform prior and robust marginal scale `s2_p = max(sigma^2, median(r^2) / _CHI2_1_MEDIAN)`, 0 new constants. |
| `_finemap.py:561` | Pass-2 repair trigger | `0.85`, `0.80` | `HARMLESS_FLAT` (dead heuristic) | `always` vs `BASE`: identical across all synthetic & adversarial corruption metrics (`cl_rec=0.00, cl_cov=0.87, mod_f=0.95, mod_o=1.00`). Prior full 1,073-case odd-chr 1000G ablation: `5/420` keys changed in 4th decimal only. Exact-Jacobian `log_BF` already selects pass 1 vs pass 2; `s2_1, sr_1` moved inside `max|z_c1 - z| > 1e-8` so clean loci skip wasted work. | **FIXED:** Removed `0.85` and `0.80`; always run pass 2 when pass 1 edits `>= 1` variant. |
| `_finemap.py:369` | Repair-step ceiling | `60` | `HARMLESS_FLAT` (arbitrary cap) | `min(p // 5, 60)` vs `p // 5`: identical below 60 repairs/pass (prior full 1,073-case odd-chr 1000G ablation: `0/420` keys changed). **Not output-neutral above 60 repairs/pass:** e.g. `p=1500` with 150 outliers improves recall `0.83 -> 0.93` (false CS `4 -> 1`), while `p=3000` with 10% gross outliers lifts recall `0 -> 0.94` at `0.84 -> 14.9 s` (and `0 -> 9` CSs, 1 true; pre-existing heavy-contamination behavior). Arbitrarily throttles repair rate below 20% once `p > 300` (e.g. 1.2% at `p = 5,000`). | **FIXED:** Removed `60` cap (`max(1, p // 5)`). |
| `_coloc.py:262` | Re-clean probability gate | `0.05` | `HARMLESS_FLAT` (minor gate) | Drops up to a 5% BMA blend when `max(fp) + max(op) < 0.05` (and `max(fp)+max(op) > 0` on 400/400 fitted loci, so an `<= 0.0` branch would be dead). Cost: `2.2 -> 4.0 ms` at `p=200`, `34 -> 50 ms` at `p=1000`, unchanged at `p >= 2000`. | **FIXED:** Removed gate & branch (`_clean_for_coloc` calls `_clean_z_bayesian` unconditionally for `p > 1` and non-zero `z`). |
| `_coloc.py:322` | Max coloc components cap | `8` | `CLIFF/HEURISTIC` (100% cliff) | `p=600`, trait 1 has 12 signals, trait 2 shares only the weakest 12th signal: base `1/9` (`PP.H4 = 0.000` when dropped); uncapped **`9/9`** (`PP.H4 > 0.9`). | **FIXED:** Removed `comps[:8]` cap (uncapped, matching `finemap`). |

### B. Remaining `CLIFF/HEURISTIC` Constants (Kept & Justified Honestly)

| Location | Symbol / Literal | Value | Class | Empirical Probe / Perturbation Evidence | Disposition / Edge Case Covered |
|---|---|---:|---|---|---|
| `_coloc.py:67` | `p1` clip `1e-3..0.25` (`p1_per_snp` declared) | `1e-4` (clip `1e-3..0.25`) | `CLIFF/HEURISTIC` | Borderline `z=6, r=0.72` standalone `coloc`: `p1=2.5e-5` -> `H3_FPR=0.76, H1_FPR=0.16`; `1e-4` -> `0.64 / 0.20`; `4e-4` -> `0.32 / 0.20` (`-44 pp`). | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Unidentifiable from `N = 1` pair; matches Wallace `coloc.abf` (`1e-4`). `coloc_batch()` learns `(p0..p4)` via EM. |
| `_coloc.py:72` | Standalone `p4_base` frac | `0.05` | `CLIFF/HEURISTIC` | Borderline `z=6, r=0.72` standalone `coloc`: `0.01` -> `H3_FPR=0.20, H1_FPR=0.08`; `0.05` -> `0.64 / 0.20`; `0.20` -> `0.84 / 0.56` (`+64 pp`). | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Equivalent to Wallace `p12 = 5e-6` (`0.05 * p1`). `coloc_batch()` eliminates it via EM. |
| `_coloc.py` *(removed)* | Min positive modes for `rho` | `10` | `CLIFF/HEURISTIC` | Independent pure nulls: `p=9` gives `0%` non-zero `rho_overlap`; `p=10` gives `31%` non-zero (max `0.80`). | **ACCEPTED (OPEN — tracked for replacement):** Minimum rank guard (`p >= 20` is recommended in `CLAIM.md`). |
| `_coloc.py:629-630` | `coloc_batch` `v_alt` clip (`v_alt1/2` declared) | `64.0` (batch clip `16..1e4`) | `CLIFF/HEURISTIC` (mild) | Borderline `z1=6, z2=2.5` (`H1`, trait 2 `L=0`): `v_alt=16` -> `H1_FPR=0.32`; `64` -> `0.20`; `256` -> `0.20`. | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Non-null probe variance for `L = 0` single-locus calls; `coloc_batch()` uses median active `E[b^2]`. |
| `_spectral.py:857,1139` | `iso_mask` off-diag tol | `1e-12` | `CLIFF/HEURISTIC` | `p=120, K=12, z~10+N(0,1)`: `eps=0` (`max_off=0`) -> `12` CSs; `eps=1e-15` (`7.68e-14`) -> `12` CSs; `eps=1e-13` (`7.69e-12`) -> **`0` CSs**. | **ACCEPTED (OPEN — tracked for replacement) (disclosed):** Separates exact monomorphic reference variants (`off_abs ~ 0`) from coupled LD; any sharp tolerance creates a boundary at high causal density (`10%`), disclosed in `CLAIM.md`. |
| `_finemap.py:748`, `_multi.py:168` | `min_purity` | `0.5` | `CLIFF/HEURISTIC` (definition) | Drifted cross-ancestry LD: `0.25` -> `cov/pow = 0.59/0.80`; `0.50` -> `0.56/0.70`; `0.75` -> `0.54/0.35` (`-45 pp` power); OOS power `0.93 -> 0.93 -> 0.86`. | **ACCEPTED (OPEN — tracked for replacement) (convention):** Standard `susieR` `min_abs_corr = 0.5` definition of a localized credible set. |
| `_finemap.py:1275,1280`, `_multi.py:458` | `lbf_enter` | `0.5` | `CLIFF/HEURISTIC` (mild) | Drifted cross-ancestry LD: `0.25` -> `0.54/0.70`; `0.5` -> `0.56/0.70`; `1.0` -> `0.57/0.65`; `2.0` -> `0.71/0.75`. Matched AUPRC `1.000 -> 0.998`, weak suppressor recall flat (`0.147`). | **ACCEPTED (OPEN — tracked for replacement):** Permissive Phase-1 entry threshold (final inclusion uses `log(1 + m_eff)`). Raising to `2.0` would need full 1000G `K=12` validation. |
| `_link.py` *(removed)* | `gene_len` floor | `1000.0` bp | `CLIFF/HEURISTIC` | Degenerate `start == end == tss` gene (`TINY_TSS`): `1 bp` -> `0.9690`; `250 bp` -> `0.6936`; `1000 bp` -> `0.5627`; `4000 bp` -> `0.4438` vs `1 bp off` -> `SHORT 0.4584` (1-bp step cliff). | **ACCEPTED (OPEN — tracked for replacement) (needs real V2G check):** Setting floor to `d0 = 10_000` removes the literal, but could alter short real genes (`PSRC1` 3.6 kb, `ANGPTL3` 8.8 kb) and requires full 45-locus real V2G re-check. |
| `_link.py:81-82` | `d0`, TSS decay exponent | `10_000.0`, `0.75` | `CLIFF/HEURISTIC` | Distal coding gene (40 kb): `d0=2.5k -> 40k` moves posterior `0.9867 -> 0.8107`; `decay=0.75 -> 3.0` moves `0.8103 -> 0.9935`. | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Fixed literature-informed V2G distance decay; requires labeled multi-locus cohort for EM. Disclosed in `CLAIM.md` & `METHOD.md`. |
| `_link.py:86-87` | V2G channel log-odds | `3.5, 1.2` *(5 other weights eliminated in v0.4.0)* | `CLIFF/HEURISTIC` | `coding=1.75 -> 7.0`: `dist_cod` `0.9206 -> 0.9365`; weights directly control relative channel ranking when channels conflict. | **ACCEPTED (OPEN — tracked for replacement) (irreducible):** Disclosed fixed literature-informed V2G log-odds weights (no labeled cohort at single-locus call time). |

### C. `HARMLESS_FLAT` Constants (Verified Under Perturbation)

| Location | Symbol / Literal | Value | Empirical Perturbation Evidence |
|---|---|---:|---|
| `_finemap.py:163` | Student-t `nu` (`4.0 = nu+1`) | `3.0` | `nu = 1.5, 3, 6, 12`: **0.000** delta on matched, OOS, cross-ancestry, corruption, all 4 nulls, weak suppressors (`0.147`), and `float32` LD (`1.00` cov). |
| `_finemap.py:224` | `s_snap` to zero | `2e-5` | `0, 2e-5, 1e-4, 1e-3`: **0.000** delta across all 5 fine-mapping regimes & nulls; `float32` LD `s_hat = 0.00340..0.00341`, cov `1.00`. |
| `_finemap.py:255-263` | LOO `med_ratio` target | `1.05` | `1.00, 1.05, 1.15, 1.20, 1.50`: **0.000** delta across all synthetic regimes & mild OOS `N_ref=500` + 1 flip (`flip_rec=1.00, cov=1.00, other=0.00`). *(Follow-up candidate for `1.00` after real 1000G verification.)* |
| `_finemap.py:247,372` | LOO `tagged` threshold | `1.4` | `1.05, 1.1, 1.4, 2.0`: **0.000** delta on all flip/outlier/coverage metrics (`r^2_loo > 1 - 1/1.4 = 0.29`); weakly tagged pairs (`r=0.52, 0.62`) stayed `0.00` at all values due to BMA penalty. |
| `_finemap.py:314,315,600` | `pi_f, pi_o` (`log(500)`) | `0.002` | `0.0005, 0.002, 0.008` (matched `log(2000/500/125)`): identical on main & moderate corruption (`mod_f=0.95, mod_o=1.00`); `0.008` nudges clustered-flip recall `0.00 -> 0.01`, cov `0.87 -> 0.93`. |
| `_finemap.py:316` | `pi_c` causal protection | `min(0.02, 2/p)` | `0.5×, 1×, 2×`: **0.000** delta across all corruption & matched regimes. |
| `_finemap.py:298,574` | `v_out` floor & quantile | `36.0`, `99.0` | `v_out = 9.0, 36.0, 144.0`: **0.000** delta across all corruption regimes (note `36 = 6^2`, genome-wide spike floor; `q99` dominates on strong signals). |
| `_finemap.py:309` | `v_c` floor | `16.0` | `4^2 = 16`, lower floor below data-driven `max(c_c^2 / a_c^2)` which dominates whenever a real signal exists. |
| `_finemap.py:254,357,565,590` | LOO `s_min, s_max`, floor | `2e-3, 0.95`, `1e-2` | Bracket for 10-step bisection and precision-inversion stability (`2e-3` avoids singular `R^{-1}` in LOO; fallback `1e-2` only if `< max(5, p//20)` tagged SNPs). |
| `_finemap.py:904,905,896` | Drop-CS `thrs`, top-4, 2 rounds | `(0.90, 0.70)`, `4`, `2` | `(0.80, 0.50)` vs `(0.90, 0.70)` vs `(0.95, 0.80)`: matched/OOS/cor/null identical; `(0.80, 0.50)` slightly raised `xanc` `0.56/0.70 -> 0.62/0.75`. Exact ELBO (`> +1e-3`) governs acceptance. |
| `_finemap.py:501`, `_multi.py:206` | CS overlap dedup | `0.5` | Standard Jaccard/overlap-coefficient majority deduplication of duplicate IBSS components. |
| `_finemap.py:1093,1156,1160` | ARD `theta` & score clips | `±6.0`, `±15.0` | Strong binary annotation (15 loci, 100% causal enrichment): `±6` and `±12` give identical `w = 10.237` (in raw units), `mean_pip = 0.998`. |
| `_finemap.py:1137,1148,1245` | ARD `lam` bounds / prune | `1e-4..1e12`, `1e6` | Standard MacKay ARD precision regularization bounds; uninformative features already shrink to `lam >= 1e6`. |
| `_coloc.py:519` | `coloc_batch` Dirichlet `pseudo` | `0.25` | `0.05, 0.25, 1.0`: **0.000** delta on all 5 coloc suites. (Half of Jeffreys' `0.5` symmetric Dirichlet.) |
| `_coloc.py:518` | `coloc_batch` EM init `pi` | `[0.4,0.2,0.2,0.1,0.1]` | Strictly concave mixture EM converges to the same fixed point within `1e-5` (up to 50 iters). |
| `_coloc.py:106,112,348` | `rho` clip | `±0.95` | Prevents `1 / (1 - rho^2)` blow-up; at extreme true `rho = 0.98` (near-duplicate cohorts), base clips `0.9447` vs `0.9731` at `0.99`. |
| `_coloc.py:360` | Overlap switch | `1e-3` | `0.0, 1e-3, 0.05`: **0.000** delta on all coloc suites including borderline `z=6, r=0.72` (both paths share per-SNP `a_l`, `0.05–0.06` nat step). |
| `_multi.py:84` | `rho_grid` | `[0.0, 0.4, 0.75, 0.95]` | Covers independent (`0.0`) through near-identical (`0.95`) cross-ancestry effects; tested extreme opposite-sign (`+9, -9`): `pip[100] = 1.0000`, `n_cs = 1` (via `rho = 0.0`). |
| `_spectral.py:291,322` | `tol_lam` / `tol_null` | `1e-5 * lam_max` | PSD-only sweep (`1e-8..1e-3`): identical; **`4.0 * (-lam_min)` reclassified `CLIFF/HEURISTIC` — see row #12 below.** |
| `_spectral.py:301,339` | `tol_q` nullspace energy floor | `max(1e-4, 1e-5 * q_mean)` | **Reclassified `CLIFF/HEURISTIC` — see row #11 below** (the historical `0.000` delta held only on the initial PSD suite; rank-deficient `K=12` jumps across `5e-5 -> 2e-4`). |
| `_finemap.py:480`, `_multi.py:178` | CS boundary tie-break | `1e-8` | Absorbs `~6e-10` BLAS thread-count rounding (`0/30` multi-ancestry CS diffs across 1/8/32 threads). |
| `_finemap.py:381` | Repair tie damping window | `1e-7` | Identifies exact symmetric LD ties (`score >= best - 1e-7 * max(1, |best|)`). |
| `_finemap.py:666,942`, `_multi.py:356`, `_reference.py:99` | Positive subspace `tol_lam_loc` | `1e-6 * lam_max` | Above `float32` rounding noise (`~1.2e-7`); **`4.0 * (-lam_min)` reclassified `CLIFF/HEURISTIC` — see row #12 below.** |

### D. `DERIVED` Constants & `INFRA/TILE` Constants

- **`DERIVED`:**
  - `_finemap.py:27` `_CHI2_1_MEDIAN = 0.454936423119572` (exact analytical median of $\chi^2_1$).
  - `_finemap.py:819,1169,1198`, `_multi.py:567` `coverage = 0.95` (user-facing nominal reporting default).
  - `_finemap.py:376,471,577`, `_coloc.py:596`, `_multi.py:171` `0.5` (exact Bayes-optimal 0–1 posterior inclusion threshold / MAP odds `1:1`).
  - `_coloc.py:469` `0.2`×5 (`1/5` uniform empty-batch fallback over 5 hypotheses `H0..H4`).
  - All `0.5`, `2.0` Gaussian log-likelihood / quadratic-form factors (Python and C++ `apsidal_core.cpp:40,53,108,109,130,131`).
  - `_finemap.py:163` `4.0 = nu + 1` for Student-t `nu = 3`.
  - `_finemap.py:600` `log(500.0) = -log(0.002)` matching `pi_f = pi_o = 0.002`.
  - IEEE-754 floating-point guards (`1e-12`, `1e-10`, `1e-24`, `1e-300`, `±1e300`, `±1e12`, `-1e9`, `1e-3` `1-s` guard in Python & C++, `0.999999` open-interval clip).
- **`INFRA/TILE`:**
  - `_spectral.py:11-12` `_EIGH_CACHE_MAX_BYTES = 512 * 1024 * 1024` (512 MiB LRU byte budget, retaining `>= 2` entries), `_EIGH_CACHE_BYTES = 0` (runtime counter).
  - `_spectral.py:94,114` `1024` (auto-CUDA float64 `eigh` size threshold; note line 94 uses `n_dim = n_cpl`, line 114 uses `p` for cache key).
  - `_spectral.py:115` `16` (BLAKE2b 128-bit digest size).
  - `_spectral.py:43,47,49,51`, `_coloc.py:429,485` `1e-3` correlation-matrix validation tolerances and `1e100` overflow guard.
  - `_coloc.py:213` `2048` / `512` (exact all-pairs `H3` cutoff vs top-512 fallback above `p = 2048`), `_coloc.py:227` `256` / `4` (default C++ thread count), `_coloc.py:322` `8` (reclassified to `CLIFF/HEURISTIC` and removed on `c3-canon`).
  - Optimization grid sizes & iteration budgets: SER `25/13` (`_finemap.py:64,82`, `_reference.py:35,43`), noise grid `11/9/7/6` (`_finemap.py:194-215`), multi-anc SER `17/9` (`_multi.py:83,114`), bisection `10` (`_finemap.py:261`), Phase-2 `60`, refine `30`, polish `15`, ARD `25×40`, batch EM `4` (`_finemap.py`), coloc EM `50` (`_coloc.py:521`), multi-anc IBSS `50` (`_multi.py:453`), twin-ref `80` (`_reference.py:136`), Phase-1 sweep cadence `6` (`_finemap.py:712`), and convergence tolerances (`1e-4`, `1e-5`, `1e-3`, `1e-2`, `1e-11`, `1e-7`, `1e-6`).
  - `_finemap.py:883`, `_multi.py:406` `max_components = min(p, ceil(2 * m_eff))` (data-driven upper bound, never `L = 10`).

---

## 3. Before (`16e3faa`) vs After (`4cfb702`, `c3-canon`) Verification

| Check / Suite | `16e3faa` (Before) | `4cfb702` (`c3-canon`) | Delta |
|---|---:|---:|---:|
| Strong OOS both-empty shared `coloc` (`mean_rho`, 20/100) | `+0.9302` (max `+0.9367`) | **`+0.2007`** (max `+0.5941`) | `-0.7295` |
| Strong OOS both-empty `H4 -> non-H4` flips (20/100, seed 7) | `1/20` | **`0/20`** | Eliminated |
| Finite-ref pure null `rho_overlap` (`n_ref=200`, true `0.5`, 50 seeds) | `0.4683` | within `-0.001` of base | `-0.0004..-0.0012` (pre-`s2_p`: `0.4659`) |
| Inflated pure null `rho_overlap` (`c=1.6 / 2.0`, true `0.5`, 50 seeds) | `0.4470 / 0.4469` | within `-0.001` of base | `-0.0004..-0.0012` (pre-`s2_p`: `0.4447 / 0.4446`) |
| Empty-fit allele-recoding invariance (`max |Δrho|`) | `0.00e+00` | **`0.00e+00`** | Exact |
| Matched LD (`AUPRC / cov`, 20 loci) | `1.000 / 1.00` | `1.000 / 1.00` | `0.000` |
| `K = 12` recall (`p = 500`, 5 loci) | `1.00` | `1.00` | `0.00` |
| OOS `N_ref=180` (`cov / pow`, 20 loci) | `1.00 / 0.93` | `1.00 / 0.93` | `0.00` |
| Cross-ancestry + 20 mono (`cov / pow`, 20 loci) | `0.56 / 0.70` | `0.56 / 0.70` | `0.00` |
| Corrupted (`cov / pow / flip AUROC / out AUROC`, 20 loci) | `0.95 / 1.00 / 0.952 / 1.000` | `0.95 / 1.00 / 0.952 / 1.000` | `0.000` |
| Pure nulls (`matched / OOS / infl / poly`, 80 loci) | `0.00 / 0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00 / 0.00` | `0.00` |
| Coloc (`bal`, `mul`, `ov`, `oos`, `nref`) | `1.00/0.00`, `0.00/1.00`, `0.00/+0.34`, `1.00/0.00/0.00`, `+0.45` | Identical | `0.00` |
| 12-signal coloc sharing weakest 12th signal (`p=600`, 9 seeds) | `1/9` | **`9/9`** | +8/9 (100% cliff closed) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`n_ref=200, c=2.0, ov=0.8`, /400) | `91` | `97` (`+6/-0`) | `+1.5 pp` (down from `+5.5 pp` pre-`s2_p`) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`matched, c=2.0, ov=0.8`, /400) | `72` | `73` (`+1/-0`) | `+0.25 pp` (down from `+2.0 pp`) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`n_ref=200, c=2.0, ov=0.5`, /400) | `32` | `33` (`+1/-0`) | `+0.25 pp` (down from `+1.0 pp`) |
| Paired inflated-overlap null `PP.H4 > 0.5` (`n_ref=200, c=1.6, ov=0.5`, /400) | `20` | **`19`** (`+0/-1`) | `-0.25 pp` |
| `pytest` (`g++` OMP / `clang++` no-OMP / pure-Python) | 27/27 (26+1) | **31/31 / 31/31 / 30+1** | +4 regression tests |
| C++20 `-Wall -Wextra -Werror` (`clang++` no-OMP & `g++` OMP) | PASS | **PASS** | Unchanged `.cpp` |
| `backend="numpy"` spy on R1 empty-fit path | — | **`0` native calls** | PASS |
| NDA / restricted-token grep on diff & report | `0` hits | **`0` hits** | PASS |

**Diff stat (see `git diff --stat 16e3faa..4cfb702`):** 4 files changed, 141 insertions(+), 22 deletions(-) (`METHOD.md`, `src/apsidal/_coloc.py`, `src/apsidal/_finemap.py`, `tests/test_apsidal.py`). No push, release, or PyPI publish performed.

**Independent review & residual limits:** Passed read-only verification (`0 B3`, `0` new constants, `5` removed, `0` confidentiality hits, `1,440` realistic `n_ref=200/500` coloc pairs identical except `+1` extra correct `H4`). Known residual limits: (a) two shared signals when both fits are empty attenuate only partially (`0.934 -> 0.549` / `0.936 -> 0.632`); (b) when a signal's LD shadow spans most of the locus (`AR(0.98–0.995)`), the median scale absorbs it (`rho_overlap = 0.937`, same as base); (c) on heavily inflated (`c >= 1.6`) overlapped pure nulls, `9` extra false `PP.H4 > 0.5` occur across `2,800` paired trials (`0` at `c <= 1.3`); (d) when a fitted signal, finite reference, and true overlap `0.5–0.8` coincide, `rho_overlap` shrinks to `0.02–0.10` (pre-existing); (e) `test_coloc_inflated_overlap_null_no_collapse` checks mean overlap at `ov = 0.5` rather than the `PP.H4` tail at `ov = 0.8`.

---

## 4. Real-LD 1000 Genomes GRCh38 3-Split Verification (`v0.2.0` vs `v0.2.1`, 8 CPU Threads)

All three disjoint 1,073-case 1000 Genomes GRCh38 suites (`dev_odd`, `blind_even`, `blind_v2`), 45 real GWAS loci, and 117 real GWAS null blocks were re-run at `8` CPU threads (`16e3faa` live parity on `blind_even` matched stored `v0.2.0` with `0` diffs across all keys):

| Split / Metric | `v0.2.0` (`16e3faa`) | `v0.2.1` (`4cfb702`) | Delta |
|---|---:|---:|---:|
| `dev_odd` frozen gates (16/16) & score | PASS (`0.64339`) | **PASS (`0.64212`)** | `-0.00127` |
| `dev_odd` `S2c_oos_highN` `n_cs` / power / AUPRC | `37` / `0.800` / `0.366` | `36` / `0.778` / `0.356` | `-1` CS |
| `dev_odd` `S7d_oos` AUROC / `H4` TPR | `0.9775` / `0.900` | **`1.0000` / `1.000`** | **`+0.0225` / `+0.100`** |
| `dev_odd` `S7d_oos` `mean` / `max |rho_hat|` | `0.0847` / `0.7810` | **`0.0675` / `0.1897`** | **`-0.0172` / `-0.5913`** |
| `dev_odd` `S7d` case 5 `rho_hat` / `PP.H4` | `+0.7810` / `0.000` | **`+0.0821` / `1.000`** | Empty-fit cliff closed |
| `blind_even` frozen gates (16/16) & score | PASS (`0.62980`) | **PASS (`0.63155`)** | **`+0.00175`** |
| `blind_even` `OOS` mean power / AUPRC | `0.4556` / `0.1683` | **`0.4630` / `0.1780`** | **`+0.0074` / `+0.0097`** |
| `blind_even` `S2c_oos_highN` `n_cs` / power / AUPRC | `33` / `0.733` / `0.305` | **`34` / `0.756` / `0.334`** | **`+1` CS (`+0.029` AUPRC)** |
| `blind_even` `S3_xanc` AUPRC | `0.04826` | **`0.04881`** | `+0.00055` |
| `blind_v2` `OOS` mean AUPRC (`S2a` / `S2b`) | `0.1905` (`0.1666` / `0.1115`) | **`0.1909` (`0.1668` / `0.1125`)** | **`+0.0004`** |
| `blind_v2` `S7d_oos` AUROC / FPR / TPR | `1.000` / `0.000` / `1.000` | **`1.000` / `0.000` / `1.000`** | `0.000` |
| All 3 splits nulls (`900` synthetic, `117` real) | `5/900`, `0/117` | **`5/900`, `0/117`** | `0` |
| All 3 splits real GWAS recall & V2G Top-1 | unchanged | **unchanged** (`0.929 / 0.933 / 0.688`) | `0.000` |

## v0.4.0 Update (2026-12-20) — `10` Open Cliffs (`-3` vs `v0.3.1`, `+3` Accepted Declared Priors)

- **Open `CLIFF/HEURISTIC` rows remaining: `10`** (down from `13` in `v0.3.1` and `12` in `v0.3.0`; **2 full rows eliminated** [`min_modes=10`, `gene_len=1000`], **3 single-locus `coloc()` defaults accepted as declared priors**, **5 of 7 V2G channel weights eliminated**, arbitrary `css_cur[:4]` refinement cap removed; **`tol_q` remains open as `#9`** and **adaptive sparse `(64, 1.05)` remains open as `#10`** because rank `64` and flatness ratio `1.05` are still operative on decaying sparse spectra). Exact `v0.3.1 -> v0.4.0` typed AST numeric literal totals (all constants excluding booleans across `src/apsidal/*.py`): `1,617 -> 2,101` (**net `+484`**; vs `v0.3.0` `1,152 -> 2,101`).

### Eliminated & Accepted Rows (vs `v0.3.1`)
| Prior Row | Symbol / Value | Disposition in `v0.4.0` |
|---|---|---|
| `_coloc.py:78` | `min_modes = 10` | **ELIMINATED:** Replaced by Fisher-`z` James-Stein shrinkage `df = sw - 3` (smooth `p=9 -> p=10`). |
| `_link.py:76` | `gene_len` floor `1000.0` bp | **ELIMINATED:** Replaced by smooth geometric-mean TSS + body decay `-0.75 * (log1p(d_tss/d0) + log1p(d_body/d0))`. |
| `_link.py` | 5 V2G weights (`2.5, 2.0, 3.0, 0.5, 0.6`) | **ELIMINATED:** Replaced by Bayes log-odds `-log1p(-p)` / `log1p(...)` (only `3.5, 1.2` coding/exon remain). |
| `_coloc.py:515-518` | `p1_per_snp=1e-4`, `p12_frac=0.05`, `v_alt1=v_alt2=64.0` | **ACCEPTED DECLARED PRIORS (3):** Exposed as validated optional kwargs on `coloc()` (rejecting bool/str/bytes/NaN) with README sensitivity range (`0.25x/1x/4x`); `coloc_batch()` is recommended. |

### Eliminated in `v0.5.0`
| Prior Row | Symbol / Value | Disposition in `v0.5.0` |
|---|---|---|
| `_spectral.py:1315, 1361`, `_finemap.py:229, 367`, `_reference.py:128-132` (was `#9`) | `tol_q = 1e-10 * max(1.0, q_mean)` & `has_null` `1e-5` floor | **CLOSED (`0` non-comment `tol_q` hits and `0` `1e-10` null-energy gates anywhere in `src/apsidal/`):** Ported unconditional `ker(R)` nullspace inclusion into `_estimate_noise_params` (and guarded `s_b <= 2e-5` snap on `q0_val <= 0.0`), removed the `tol_q` active-mode `elbo` mask, and deleted the stale `1e-10` gate in `_reference.py` (restoring rank-deficient `q_null = 0, s = 0.5` twin-reference parity from `0.225` to `2.01e-12`). |
| `_coloc.py:304` (was `#11`) | `k_top = p if p <= 2048 else min(p, 512)` | **CLOSED (`2048` & `512` truncation removed):** Replaced with one unified addition-only exact tiled `H3` summation with `< 1 ULP` AM-GM upper-bound early stop for all dense, `SpectralLD`, `FactoredLD`, and sparse LD operators (zero log-sum-exp subtraction; `< 1e-12` vs brute force; `p = 2,048 -> 2,049` jump `< 1e-6`). |
| `_spectral.py:1412` (in `v0.4.1`) | `max(0.6, 1.0 - 0.5 / m)` | **REMOVED:** Redundant `0.6` Newton initial-guess floor removed (`m >= 2` is guaranteed). |
| Flat-spectrum `1e-8` guard (R1 draft) | `(lp_max - lp_min) <= 1e-8 * max(1, lp_max)` | **REMOVED before release:** Deleted after pre-release review showed a benchmark-specific cliff on random symmetric perturbations (`12/12` at `3e-10` vs `0/12` at `1e-9..1e-5`); exact `C2c` remains `12 / 6`, identical to `v0.4.1`. |

### Exact 9 Remaining Open `CLIFF/HEURISTIC` Rows (`v0.5.0`)
| # | Location | Symbol / Value | Status / Notes |
|---:|---|---|---|
| 1 | `_coloc.py:68` | `p1` clip `1e-3..0.25` | **OPEN (row #1):** Clip on single-locus `p * p1_per_snp`; `p1_per_snp=1e-4` is an accepted declared prior. |
| 2 | `_coloc.py:689-690` | `coloc_batch` `v_alt` clip `16.0..1e4` | **OPEN (row #2):** Clip on batch median active `E[b^2]`; `v_alt1/2=64.0` are accepted declared priors. |
| 3 | `_spectral.py:857, 1139` | `iso_mask` tol `1e-12` | **OPEN (row #3):** Off-diagonal partition between isolated and coupled variants (plus `col_v^2` tol `1e-12` in `_prepare_factored_ld`). |
| 4 | `_finemap.py:748`, `_multi.py:168` | `min_purity = 0.5` | **OPEN (row #4):** Credible-set minimum pairwise `|r|` reporting convention (matches `susieR`). |
| 5 | `_finemap.py:1275, 1280`, `_multi.py:458` | `lbf_enter = 0.5` | **OPEN (row #5):** Minimum single-effect log-BF to enter a component (shared by `p >= 2` IBSS and the `p = 1` gate at `:1280`). |
| 6 | `_link.py:81-83, 241` | `d0 = 10_000.0`, `decay = 0.75` | **OPEN (row #6):** Geometric-mean distance scale (`0.75 = 1.5 / 2`); in `v0.5.0`, the same variable `decay = 0.75` also serves a second functional role as the outer tempering exponent of `w0 = mean(exp(decay * log_dist))` (no second literal). Coupled `0.5x/1x/2x` sweep (`decay = 0.375/0.75/1.50`): 45-GWAS `38/40/38`, CAD `2/3/3`, `K562 all_g` `0.488/0.468/0.381`, `OT L2G` `0.705/0.721/0.710`. Standalone outer-exponent sweep (inner `decay = 0.75` fixed, `gamma = 0.375/0.75/1.0/1.5`): 45-GWAS `40/45` at all four (`mgp 0.406/0.468/0.494/0.519`), `K562 all_g` `0.492/0.468/0.450/0.407`, `OT L2G` `0.687/0.721/0.730/0.737`. |
| 7 | `_link.py:86-87` | Coding `3.5`, exon `1.2` | **OPEN (row #7):** Remaining 2 V2G log-odds weights after eliminating 5 channel weights in `v0.4.0`. |
| 8 | `_spectral.py:1335`, `_finemap.py:1046, 1390`, `_multi.py:356`, `_reference.py:100` | Indefinite-LD multiplier `4.0` | **OPEN (row #8):** Pre-existing `4.0 * max(0, -lam_min_raw)` (`0.0` on PSD LD). |
| 9 | `_spectral.py:932, 948, 953, 962` | Sparse adaptive `k_init = 64` & flatness `1.05` | **OPEN (row #9):** Initial/floor Block-Krylov rank `64` and `1.05` flatness ratio (`flat_tail` and `flat_spectrum`, Krylov route `n_cpl > 2,828` only when not a single tie group). Skipped whenever full dense `eigh` is already in hand (`n_cpl <= 2,828` or dense crossover). Overridable via `prepare_spectral_ld(R, max_rank=...)`. |

### Added `DERIVED`, `HARMLESS_FLAT` & `INFRA/TILE` Constants (`v0.4.0`–`v0.5.0`)
- **`DERIVED`:**
  - `_STUDENT_T3_GAUSS_SCALE = 0.6296619811716412` and `_student_t3_mult_scale(m)` (`nu = 3m`, `193` shifted log-Gamma nodes, Newton residual `<= 7.3e-15` for `m = 2..1e7`, `@lru_cache(maxsize=4096)`).
  - `_effective_mean_spectrum` (`_finemap.py:630`, `v0.5.0`): `R_eff = R_clean + c0 * (I + R_clean)^{-1}` with `c0 = a0 / tr_tot` (zero new tuning constants; `c0 == 0.0` identically when `s == 0`; isolated variants unmodified; single-locus only).
  - Continuous truncated-LD tail extension (`_spectral.py` `a_diag`, `_finemap.py` `r2_tail`, `v0.5.0`): extends the `c0 == 0` unit-diagonal form by incremental `dl2 = lt^2 - lam_tail^2` times `(1 - u2_row_sum)` (`max |dELBO| < 1e-6`, `max |dPIP| < 1e-10` at `s = 0` vs `1e-12` on rank-200 `p = 1,500` banded LD).
  - `_coloc.py:433` (`v0.5.0`): exact positive-part James-Stein shrinkage `max(0, 1 - 2 / (m_eff * log(s2)^2))` for detrended background variance `s2_bg` (factor `2` is the asymptotic variance of `log(chi2_m / m)`).
  - `_coloc.py` (`v0.5.0`): unified addition-only tiled `H3` AM-GM upper-bound early stop (`-log(eps_mach)` `< 1 ULP` margin; zero subtraction; shared by dense, `FactoredLD`, and sparse LD).
  - `_link.py:226, 241` (`v0.5.0`): exact law-of-total-probability `(p_g_given_j @ pip) / max(1.0, pip_sum)`, CS-level `cs_pp = min(pp4, math.fsum(var_pp[cs]))`, and order-invariant sorted gene-axis sums (`0.0` diff under gene permutation).
  - `_softplus_scalar(x)` (`_finemap.py:964`, IEEE-754 guard `±30.0`).
  - `_finemap.py:1343`: fixed `0.95` internal reference coverage inside drop-and-refit (`max |dPIP(cov)| == 0.0`).
  - Local LOO extrapolation norm `||w_j||_2^2 = max(0, (P^2)_jj / P_jj^2 - 1)` (`_finemap.py:536, 553`, hinge at `1.0` = exact interpolation/extrapolation boundary `||w||_2 = 1`; swept `h in {0.5, 1.0, 2.0}`: `blind_even S5c FP = 0/0/0`, `dev_odd S4 TP/FP = 54/4, 56/3, 56/1`).
  - `df = sw - 3.0`; `0.999999` (probability clip preventing `-log(0)`).
- **`HARMLESS_FLAT`:** Hill-2 coupling `K = p_tot` & `_cap(a0) = x^2/(1+x^2)`; `_finemap.py:204` `s <= 2e-5 and a_res <= 1e-12 and (n_null_tot == 0 or q0_val <= 0.0)` snap; `pi_m` cap `0.5` / floor `pi_o = 0.002` (`_finemap.py:477`); sparse stop tolerances `1e-4`, `1e-10`; `_sparse_ut_matvec` cutoff `1e-12`; Phase-2 prune `lbfs[i] > 1e-6`.
- **`INFRA/TILE`:** `_DENSE_MAX_P = 32768`; `6 * 8 * n_cpl^2` CUDA VRAM guard; `_SPARSE_MEM_SHARE = 0.25`; `_SPARSE_DENSE_EIGH_MAX_BYTES = 64 MB`; `_SER_NATIVE_MIN_P = 4096` and `nt >= 4`; `0.05 / 10.0` multi-start init bracket; depth-3 Block-Krylov (`oversample = 64`, `krylov_tol = 1e-8`, `max_iter = 200`, tie-group trim `1e-6 * scale`); `LRU maxsize = 4096`; `_norm_chrom` prefix slice `s[:3]`; Phase-2 convergence tolerance `1e-5` (when updating coupled noise `R_eff(theta)`) / `1e-4` (locked noise).

### New Numerical Clamp Guard Exemptions (`v0.4.0`–`v0.5.0`)
| Location | Symbol | Value | Class | Evidence | Disposition |
|---|---|---:|---|---|---|
| `_finemap.py:327` | `s_q0` init clip | `0.99` | `INFRA/TILE` | Coarse-grid initialization candidate `np.clip(q0_bar / s2_med0, 0.0, 0.99)` matching `base_s` upper endpoint `0.99` (line 324) before fine refinement in `_estimate_noise_params`. | **EXEMPT / ACCEPTED** |
| `_reference.py:168` | `md` continue flag | `0.01` | `INFRA/TILE` | Twin-reference loop-continuation flag `max(md, 1e-2)` after pruning dead components (`lbfs[i] <= 1e-6`), ensuring at least one more IBSS sweep (`md < 1e-4`). | **EXEMPT / ACCEPTED** |
| `_finemap.py:297` | `s2_floor` | `0.001` | `DERIVED` | Pre-existing `1/(1 - s)` denominator guard (`1e-3`). | **EXEMPT / ACCEPTED** |
| `_finemap.py:477` | `pi_m` bounds | `0.002` | `HARMLESS_FLAT` | Reuses existing `pi_o = 0.002` floor and `0.5` majority cap (`0.25/0.5/0.75` and `0.001/0.002/0.004` identical). | **EXEMPT / ACCEPTED** |
| `_link.py:163,226` | probability clip | `0.999999` | `DERIVED` | IEEE-754 probability clip preventing `-log1p(-1.0) = +inf`. | **EXEMPT / ACCEPTED** |


---

## v0.6.0 Update (2026-12-21) — `7` Open Cliffs (`2` Closed, `1` Narrowed vs `v0.5.0`; `+3` Accepted Declared Priors)

AST scan of `src/apsidal/*.py`: `2,562` numeric literals (`2,233 -> 2,562`, `+329` from CheFSI sparse eigensolver, closed-form `_llr_sigma_unif`, Row `#3` nested LR hierarchy, in-place `_ser_step`, and native C++20 dispatch).

### Eliminated or Narrowed in `v0.6.0` (`9 -> 7` open rows)
| Prior Row (`v0.5.0`) | Symbol / Value | Disposition & Verified Evidence in `v0.6.0` |
|---|---|---|
| Row `#2` (`_coloc.py:689-690`) | `coloc_batch` `v_alt` clip `[16.0, 1e4]` | **ELIMINATED (`_coloc.py:737-738`).** Replaced hard clip with exact log-space conjugate shrinkage (`1` pseudo-obs at declared prior `64.0`): `exp((log(64) + n * log(med)) / (1 + n))`. `0` new constants; `100%` identical AUROC/TPR/FPR across 4 splits; `S7e` EB shift `0.060..0.635 -> 0.060..0.636`. |
| Row `#8` (`_spectral.py:1335`, `_finemap.py:1046,1390`, `_multi.py:356`, `_reference.py:100`) | Indefinite-LD floor multiplier `4.0` | **ELIMINATED (`_spectral.py:1582`, `_finemap.py:1211,1569`, `_multi.py:356`, `_reference.py:100`).** Replaced `4.0 * max(0, -lam_min_raw)` with exact Weyl perturbation bound `1.0 * max(0, -lam_min_raw)`. Bit-identical on all PSD LD; on 300 real-1000G indefinite-LD signals & 300 nulls (`lam_min = -0.02..-0.50`), lifts TP `280 -> 281/300` and cuts null FPs `2 -> 0/300`. |
| Row `#3` (`_spectral.py:857,1139`) | `iso_mask` `1e-12` & flat-spectrum `C2c` identifiability cliff | **NARROWED (`_spectral.py:2313-2339`, `apsidal_core.cpp`).** Smooth zero-constant nested LR hierarchy (`-expm1(-0.5 * LR)`) eliminates the full-rank near-identity cliff across `eps in {0, 1e-13..3e-2}` (`C2c` Gate 10 `12/6 -> 12/12`; 2,592-signal near-identity sweep `725 -> 2,298 [88.7%], 0 FP`; `C2a k12_z6` `0.300 -> 0.417`; `max|dPIP| = 1.2e-9` across `eps = 0..1e-3`). When `ker(R)` carries nonzero energy (e.g. a duplicate pair `r >= 1 - 1e-5` on near-identity LD), the shrink returns early at `tol_null = 1e-5 * lam_max` (`_spectral.py:1582`), which remains tracked as **OPEN Row `#7`** below. |

### Exact 7 Remaining Open `CLIFF/HEURISTIC` Rows (`v0.6.0`, plus `3` Accepted Declared Priors)
| # | Location | Symbol / Value | Class & Status |
|---|---|---|---|
| 1 | `_coloc.py:68` | `p1 = clip(p * p1_per_snp, 1e-3, 0.25)` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Unclipped `p = 50,000` Wallace odds `q = 5 > 1` breaches pure-null `PP.H3 + PP.H4` (`0.415..0.641`). |
| 2 | `_finemap.py:905`, `_multi.py:168` | `min_purity = 0.5` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Standard fine-mapping CS purity threshold (`|r| >= 0.5`). |
| 3 | `_finemap.py:1449,1454`, `_multi.py:458` | `lbf_enter = 0.5` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Exact Self-Liang 1-boundary-df AIC `E[chi2_1 / 2] = 0.5`. |
| 4 | `_link.py:81-83,241` | `d0 = 10_000.0`, `decay = 0.75` (inner decay + outer `w0` tempering) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Coupled `0.375/0.75/1.50` sweep: `45-GWAS 38/40/37`, `K562 with_chrom 0.517/0.519/0.500`, `OT L2G 0.692/0.721/0.715`; standalone outer `0.375/0.75/1.0/1.5`: `45-GWAS 40/45` all 4, `K562 all_genes 0.492/0.468/0.450/0.407`, `OT L2G 0.687/0.721/0.730/0.737`. |
| 5 | `_link.py:86-87` | `log_coding = 3.5`, `log_exon = 1.2` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Coding / exonic log-odds prior boosts in V2G linking. |
| 6 | `_spectral.py:1162,1178,1183,1192,1221` | Sparse adaptive `k_init = 64`, `1.05` flat-spectrum ratio | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Compute-vs-spectral-resolution stopping budget for large flat/banded sparse LD (`n_cpl > 2,828`). |
| 7 | `_spectral.py:1582` | `tol_null = max(1e-5 * lam_max, max(0, -lam_min_raw))` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**).** Nullspace classification tolerance; gates whether `has_null` skips Row `#3`'s nested-LR shrink on near-identity LD with a collinear pair (`r >= 1 - 1e-5` -> `0/36` vs `r = 1 - 4e-5` -> `36/36`). |

### Accepted Declared Priors (`3`, standalone `coloc()` only; learned by EM in `coloc_batch()`)
| Location | Symbol / Value | Role |
|---|---|---|
| `_coloc.py:65,68,600` | `p1_per_snp = 1e-4` | Declared per-SNP marginal association prior |
| `_coloc.py:66,73,601` | `p12_frac = 0.05` | Declared colocalization fraction `p4_base = p12_frac * p1` |
| `_coloc.py:518-519,602-603,737-738` | `v_alt1 = v_alt2 = 64.0` | Declared alternative effect variance prior (conjugate-shrunk in `coloc_batch()`) |

### New `v0.6.0` Constants & Numerical Guards (Verified Flat, Derived, or Infra)
| File / Line | Symbol / Value | Class | Evidence / Role |
|---|---|---|---|
| `src/apsidal/_spectral.py:743,943` | `steps = 24` (`_lanczos_bounds`) | `HARMLESS_FLAT` | `0.5x/2x` sweep (`12 / 24 / 48`): `max|dPIP| <= 4e-12`. |
| `src/apsidal/_spectral.py:946-947,985` | `cheb_log_cap = -0.25*log(eps)`, `deg_cap = 48` | `DERIVED` / `HARMLESS_FLAT` | Float64 conditioning cap (`T_deg <= eps^(-1/4)`); `deg_cap` `24 / 48 / 96` sweep: `max|dPIP| = 0.0`. |
| `src/apsidal/_spectral.py:944,967-977,982-986` | `0.02`, `1e-3`, `1e-4`, `1e-6`, `0.05`, `1.0001` | `INFRA/TILE` | Chebyshev spectral-interval safety margins & degenerate-plateau Rayleigh edge probe; convergence criterion is exact Ritz residual `res <= tol` (`3.5e-9` at `p = 50,000`). |
| `src/apsidal/_spectral.py:790-804` | Cholesky-QR guards (`diag > 1e-14`, `1e-10`, `1e-5`, fallback Gram-`eigh`) | `INFRA/TILE` | Exact orthonormalization fast-path with unconditional Gram-`eigh` fallback (`<= 6e-14` vs dense). |
| `src/apsidal/_spectral.py:1202` | `6 * (k_cur + 64) >= n_cpl`, `32 * n_cpl^2 <= mem_budget` | `INFRA/TILE` | Pre-existing (since `v0.5.0`) sparse-to-dense direct-`eigh` switch when subspace cost exceeds full dense `eigh` within RAM budget (exact `0.0` PIP diff). |
| `src/apsidal/_finemap.py:477,489,506` | `s1 > s0*(1+1e-4)`, `ad < 1e-12`, `t >= 30.0` (`_llr_sigma_unif`) | `DERIVED` | Exact analytical flat-SD marginalization via `scipy.special.exp1` with narrow-interval midpoint limit (`<= 7.2e-5`), zero-argument limit, and asymptotic large-`t` expansion (`<= 3.4e-6`; wide `t1 < 30`: `<= 2.6e-11` vs adaptive quadrature). |
| `src/apsidal/_finemap.py:594-595,606-607` | `pi_f = 0.002`, `pi_o = 0.002`, `max(..., 1e-12)` (`_score_corruption_against`) | `HARMLESS_FLAT (EXEMPT)` | Pre-existing z-score flip/outlier prior floors (`0.002`) retained verbatim from `v0.5.0`; `1e-12` log-domain guard for exact prefilter bound `lp0 - log(2)`. |
| `src/apsidal/csrc/apsidal_core.cpp:384` | `0.05` | `INFRA/TILE (EXEMPT)` | Pre-existing spectral damping step bound (`0.05`) ported verbatim from `_spectral.py` into fused `apsidal_fit_spectral_is_f64`. |


---

## v0.7.0 Update (2026-12-21) — `18` Honest Open Cliffs (`7` Prior + `9` Newly Confirmed by 41-Constant Sweeps + Restored `iso_mask` + `_multi.py` `1e-6`; `+3` Accepted Declared Priors)

AST scan of `src/apsidal/*.py`: `2,664` numeric literals (`2,562 -> 2,664`, `+102` net after `-191` dead lines deleted in cleanup + Matérn-3/2 kernel pooling, 65-node Chebyshev Student-`t_3` scale, ZCA Kent-Tyler bivariate `t_3` overlap, and unit-invariant/continuous fixes). All **41** static audit literals were swept empirically at `0.5x / 2x` across 4 frozen 1000G splits (`dev_odd`, `blind_even`, `blind_v2`, `blind_v3`) plus stress fixtures: `22` verified `HARMLESS_FLAT`/`INFRA/TILE`, `2` `DERIVED`, `7` already tracked/closed in `v0.6.0`, **`9` newly confirmed true `CLIFF/HEURISTIC` rows**, plus restored `iso_mask`/`sum(cpl) >= 4` (Row `#17`, pre-existing in `v0.6.0`) and `_multi.py:66` `1e-6 * a_col_max^2` (Row `#18`), bringing the honest open inventory to **`18`** (+ `3` accepted declared priors on standalone `coloc()`).

### Eliminated or Smoothed in `v0.7.0`
| Item | File / Symbol | Disposition in `v0.7.0` |
|---|---|---|
| `s <= 2e-5` zero-mismatch snap (`#6`) | `_finemap.py`, `_spectral.py` | **ELIMINATED** across all 3 snap sites (`0.00000` diff on 4 splits + nulls; `115/115` pytest). |
| `_gauss_mle_ll` `1e-5` floor (`#7`) | `_finemap.py` | **ELIMINATED** (`0.00000` on `S1..S3, S6, S7, nulls, poly600, C2c`). |
| LOO median `1.05` target (`#11`) | `_finemap.py` | **ELIMINATED** — replaced with exact `chi2_1` median root `1.0` (`+0.00139` mean AUPRC on 4 dev splits). |
| Repair `sum(tagged) < max(5, p // 20)` cliff | `_finemap.py:456-477` | **ELIMINATED** — replaced with continuous tagging weights `w = ex / (1 + ex)` + prior pseudo-mass `w0 = 5.0` at `t^2 = 0` (`p = 499 -> 500` `s_rob` jump `0.473 -> 0.0`, `max_dpip` `2.00e-5 -> 0.0`; `HARMLESS_FLAT` across `w0 in {2.5, 5, 10}`). |
| Unit-dependent annotation EM stop | `_finemap.py:1943,1952` | **ELIMINATED** — replaced raw `||theta||` with unit-invariant `max|lp - lp_prev| < 1e-4` (`1e5` scale `max|dPIP| = 2.7e-14`). |
| Masked non-PSD `cross_ld = 0 -> 1e-6` cliff | `_multi.py:66,356` | **SMOOTHED** — uniform `lam_clean` + smooth denominator `ap^2 + 1e-6 * a_col_max^2` (`cross_ld` step `<= 3.8e-10`; extreme `>= 5,000:1` ancestry-ratio trade tracked openly as Row `#18` below). |
| Saturated `PP.H4 == 1.0` role-swap tie | `_coloc.py:608-625` | **ELIMINATED** — non-saturating log-odds `(lo_h4, lo_nn)` + exact symmetric tie averaging (`repro_role` `1.0 -> 0.0`). |

### Exact 18 Remaining Open `CLIFF/HEURISTIC` Rows (`v0.7.0`, plus `3` Accepted Declared Priors)
| # | Location | Symbol / Value | Class & Empirical Sensitivity |
|---|---|---|---|
| 1 | `_coloc.py:67` | `p1 = clip(p * p1_per_snp, 1e-3, 0.25)` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Unclipped `p = 50,000` Wallace odds `q = 5 > 1` breaches pure-null `PP.H3 + PP.H4`. |
| 2 | `_finemap.py:933`, `_multi.py:168` | `min_purity = 0.5` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Standard fine-mapping CS purity threshold (`|r| >= 0.5`). |
| 3 | `_finemap.py:1459`, `_multi.py:455` | `lbf_enter = 0.5` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Exact 1-boundary-df AIC `E[chi2_1 / 2] = 0.5`. |
| 4 | `_link.py:78,80,238` | `d0 = 10_000.0`, `decay = 0.75` (inner decay + outer `w0` tempering) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Coupled & standalone sweeps documented in `v0.6.0` above. |
| 5 | `_link.py:83-84` | `log_coding = 3.5`, `log_exon = 1.2` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Coding / exonic log-odds prior boosts in V2G linking. |
| 6 | `_spectral.py:1157,1173,1178,1187,1197` | Sparse adaptive `k_init = 64`, `1.05` flat-spectrum ratio | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Compute-vs-spectral-resolution budget for large flat/banded sparse LD (`n_cpl > 2,828`). |
| 7 | `_spectral.py:1540` | `tol_null = max(1e-5 * lam_max, max(0, -lam_min_raw))` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**). Nullspace classification tolerance (`0.5x`: `S1b_k12 -0.0097`; `2x`: `S4 +0.0064`; gates `has_null` on near-identity collinear pairs). |
| 8 | `_spectral.py:1963,2144,2292` | Student-`t` Phase-1 degrees of freedom `nu = 3` (`4.0 * log1p`) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `nu=2`: `S1b_k12 -0.0098`; `nu=6`: `S1b_k12 -0.0088`. |
| 9 | `_finemap.py:483,708,1086,1113` | Repair mismatch floor `s_min = 2e-3` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `1e-3`: `S4 -0.0076`; `4e-3`: `S2a -0.0044`. |
| 10 | `_finemap.py:723` | Repair tagging threshold `p_diag * sigma2 > 1.4` (`r^2_loo > 0.286`) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). Flat in `[1.2, 1.8]`; `2x = 2.8` drops `S4 -0.0101` & `lowtag_r055_spike 0 -> 20/20`. |
| 11 | `_finemap.py:629-630` | Flip / outlier prior floors `pi_f = pi_o = 0.002` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `0.5x`: `S3 -0.0167`, `S4 -0.0109`; `2x`: `S2c +0.0074`, `S2a -0.0060`. |
| 12 | `_finemap.py:727,1100-1101` | Repair posterior activation threshold `0.5` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `0.25`: `S2c +0.0221`, `S2b +0.0149`; `0.75`: `S3 -0.0132`, `S2a -0.0092`. |
| 13 | `_finemap.py:1528` | Drop-and-refit correlation mask thresholds `(0.90, 0.70)` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `(0.85, 0.60)`: `S1 -0.0092`; `(0.95, 0.80)`: `S4 +0.0104`, `S7d -0.0125`. |
| 14 | `_finemap.py:1286` | Growth re-sweep schedule `len(alphas) <= 6 or len % 2 == 0` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). Always: `S1b_k12 -0.0093`; `<=3, %4`: `S1b_k12 -0.0151`. |
| 15 | `_finemap.py:1853` | Annotation EM inner pass schedule `range(2)` / max `4` passes | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `0.5x`: `S8a -0.0109`; `2x`: `S8a -0.0035`. |
| 16 | `_link.py:185,203,218-219` | GRN / DE `clip(1.0) + log1p` evidence scaling | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly confirmed). `0.5x/1x/2x`: synthetic `grn_de_post 0.098 / 0.177 / 0.456`. |
| 17 | `_spectral.py:1097,1346`, `_finemap.py:205` | Isolated-variant partition `iso_mask = off_abs <= 1e-12` & `sum(cpl) >= 4` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, restored pre-existing row). On 40 isolated SNPs + 4-SNP block, LD noise `1e-14 -> 1e-13` moves PIP `0.000 -> 0.9945` and `PP.H4` `0.059 -> 0.930` (same in `v0.6.0`). |
| 18 | `_multi.py:66` | Smooth `v_mle` denominator `ap * ap + 1e-6 * a_col_max^2` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**, newly identified). Eliminates `cross_ld = 0 -> 1e-6` singularity (`<= 3.8e-10`), unaffected up to `1,000:1` ancestry sample ratio, but when signal sits only in the tiny ancestry reduces causal capture `28/30 -> 20/30` at `5,000:1` and `26/30 -> 6/30` at `10,000:1` (queued for `v0.8.0`). |

### New `v0.7.0` Constants & Numerical Guards (Verified Flat, Derived, or Infra)
| File / Line | Symbol / Value | Class | Evidence / Role |
|---|---|---|---|
| `src/apsidal/_spectral.py:1758`, `apsidal_core.cpp` | Matérn-3/2 bandwidth `h = m^(-3/2)`, 65-node Chebyshev `t_3` table | `DERIVED` / `HARMLESS_FLAT` | Canonical zero-tuning bandwidth (`0.5x/2x` sweep flat across `p = 60, 200, 600`); Chebyshev interpolant error `<= 1.73e-8` (max at `nu = 1.024`, `<= 5.5e-11` for `nu >= 2`, `0.0` at `nu = 1`). |
| `src/apsidal/_coloc.py:191-230` | ZCA Kent-Tyler bivariate `t_3` scatter (`nu = 3`, max `40` IRWLS iters at `:214`, `1e-13` tol at `:225`) | `DERIVED` / `INFRA/TILE` | Exact `O(m)`-invariant `C^infty` scatter M-estimator (zero bandwidth; replaces per-eigenvector van der Waerden ranks). |
| `src/apsidal/_coloc.py:616` | `tol_h4 = 1e-12 * max(1, |best_lo_h4|)` | `INFRA/TILE` | Float64 exact-tie pooling tolerance in `_select_best_pair` (resolves symmetric `PP.H4 == 1.0` role-swap ties). |
| `src/apsidal/_finemap.py:463` | `w0 = 5.0` prior pseudo-mass in continuous weighted median | `HARMLESS_FLAT (EXEMPT)` | Replaces hard `sum(tagged) < max(5, p // 20)` count cliff (`p = 499 -> 500` `s_rob` jump `0.473 -> 0.0`, `max_dpip` `2.00e-5 -> 0.0`); `HARMLESS_FLAT` across `w0 in {2.5, 5.0, 10.0}`. |
| `src/apsidal/_finemap.py:553-554,651`, `_spectral.py:498,507` | Overflow/underflow & tiling guards (`700.0`, `1e-300`, `32`/`2048` dense-vs-loop switch, `16_000_000`/`64` chunk) | `INFRA/TILE` | Float64 exp guards & compute-path switches (`0.0` numerical diff between branches). |


---

## v0.8.0 Update (2026-12-21) — `19` Open Cliffs (`+1` Newly Audited Row `#19`; `+3` Accepted Declared Priors)

AST scan of `src/apsidal/*.py`: `2,742` numeric literals (`2,664 -> 2,742`, `+78` from exact gated-moment ELBO and Fisher-orthogonal identifiability shrinkage). The sparse solver path remains identical to `v0.7.0`, preserving exact dense parity on real 1000G multi-locus LD (`max|dPIP| = 4.70e-8` at `p = 2,200` and `1.07e-7` at `p = 3,300`, `0/10` CS diffs, `48/48` TP).

### Eliminated / Scoped in `v0.8.0`
| Item | File / Symbol | Disposition in `v0.8.0` |
|---|---|---|
| Ungated partial-activation ELBO exceedance (dense & full-rank `FactoredLD`) | `_finemap.py` (`_compute_exact_elbo`) | **ELIMINATED on dense & full-rank `FactoredLD`** (`0` new constants; `0/242` archived dense full-rank & rank-deficient checks, `I_4 z=(7,-7,0,0)` reported `-10.3102 <= -10.0753` exact marginal). Low-rank `FactoredLD` near-span `z` can exceed the exact marginal (through float64 cancellation in `z.z - uz.uz` / `r.r - ur.ur`, by an amount that grows with locus size and can pass 1 nat) and truncated sparse LD with `s > 0` remains an approximation. |
| Scaled-projector (`R^2 = c R`) cyclic permutation instability | `_spectral.py:2412`, `apsidal_core.cpp` | **ELIMINATED** (`(q=5,h=1)` & `(q=3,h=2)` cyclic `max|dPIP| = 0.0`, 48-config projector perm `<= 2.22e-16` vs `1.0`). Honest tradeoffs: clean-projector recall `271 -> 110/480`, low-rank 12-SNP few-haplotype recall `135 -> 21/200`, `w_res` median `0.50 / 0.76 / 0.89 / 0.98 / 1.00` at `p = 10 / 20 / 50 / 100 / 480` on real 1000G LD, discrete `R + eps*E` jumps `26 -> 8/30` directions, and `if t2_f > 0.0` step on small low-rank windows (usually a small PIP change, though it can change a credible set). The `0.5` factor is recorded honestly as open Row `#19`. |

### Exact 19 Open `CLIFF/HEURISTIC` Rows (`v0.8.0` Line Citations; `+3` Accepted Declared Priors)
| # | Location (`v0.8.0`) | Symbol / Value | Status |
|---|---|---|---|
| 1 | `_coloc.py:67` | `p1 = clip(p * p1_per_snp, 1e-3, 0.25)` | OPEN |
| 2 | `_finemap.py:944`, `_multi.py:168` | `min_purity = 0.5` | OPEN |
| 3 | `_finemap.py:1503`, `_multi.py:455` | `lbf_enter = 0.5` | OPEN |
| 4 | `_link.py:78,80,238` | `d0 = 10_000.0`, `decay = 0.75` | OPEN |
| 5 | `_link.py:83-84` | `log_coding = 3.5`, `log_exon = 1.2` | OPEN |
| 6 | `_spectral.py:1157,1173,1178,1187` | Sparse adaptive `k_init = 64`, `1.05` flat-spectrum ratio (`n_cpl > 2,828`) | OPEN |
| 7 | `_spectral.py:1540` | `tol_null = max(1e-5 * lam_max, max(0, -lam_min_raw))` | OPEN |
| 8 | `_spectral.py:1945,1964,2145` | Student-`t` Phase-1 `nu = 3` (`4.0 * log1p`) | OPEN |
| 9 | `_finemap.py:483` | Repair mismatch floor `s_min = 2e-3` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 10 | `_finemap.py:723` | Repair tagging threshold `p_diag * sigma2 > 1.4` | OPEN |
| 11 | `_finemap.py:629` | Flip / outlier prior floors `pi_f = pi_o = 0.002` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 12 | `_finemap.py:727` | Repair posterior activation threshold `0.5` | OPEN |
| 13 | `_finemap.py:1573` | Drop-and-refit correlation mask thresholds `(0.90, 0.70)` | OPEN |
| 14 | `_finemap.py:1335` | Growth re-sweep schedule `len(alphas) <= 6 or len % 2 == 0` | OPEN |
| 15 | `_finemap.py:1899` | Annotation EM inner pass schedule `range(2)` / max `4` passes | OPEN |
| 16 | `_link.py:185,203,218-219` | GRN / DE `clip(1.0) + log1p` evidence scaling | OPEN |
| 17 | `_spectral.py:1097,1346`, `_finemap.py:205` | Isolated-variant partition `iso_mask = off_abs <= 1e-12` & `sum(cpl) >= 4` | OPEN |
| 18 | `_multi.py:66` | Smooth `v_mle` denominator `ap * ap + 1e-6 * a_col_max^2` | OPEN |
| 19 | `_spectral.py:2461-2462`, `apsidal_core.cpp` | Fisher-orthogonal shrink coefficient `0.5` in `-expm1(-0.5 * w_pos * orth)` | OPEN (`0.5x/1x/2x` sweep on 12-SNP rank-5 few-haplotype LD: `10 / 21 / 56` of `200` recalled) |

### New `v0.8.0` Numerical Guards
| File / Line | Symbol / Value | Class | Evidence / Role |
|---|---|---|---|
| `src/apsidal/_finemap.py:1201` | `h_nz = maximum(mu2 - mu^2, 1e-300)` | `INFRA/TILE` | Float64 log-variance underflow guard in exact gated-moment conditional KL. |


---

## v0.9.0 Update (2026-12-22) — `20` Open Cliffs (`+1` Opened: Row `#20` Basis Scale Factor `4.0`; `+3` Accepted Declared Priors)

AST scan of `src/apsidal/*.py`: `2,827` numeric literals (`2,742 -> 2,827`, `+68` from Stieltjes-derivative mismatch basis `4*lam/(1+lam)^2`, 1-pass symmetric locked-noise marginalized LD-mismatch SER `post_c0`, posterior-weighted off-diagonal purity `rho_off`, two-pass orthogonal residual `r - U(U^T r)` for low-rank `FactoredLD`, branch-free bilinear `(w_tau, w_res)` blending, and `+17` in `_link.py` from community PR #16). Zero user-facing tuning knobs were introduced. Under capped `u in [0, 1]`, the Stieltjes-derivative basis scale factor `4.0` in `4 * lam / (1 + lam)^2` is sensitive (`0.5x/2x` shifts `S3`/`S2b` power by `3.9-4.9 pp` and `S2b`/`S2c` coverage by `2.6-2.9 pp`) and is opened honestly as **Row `#20`** (`19 -> 20` open cliffs).

### Eliminated / Upgraded in `v0.9.0`
| Item | File / Symbol | Disposition in `v0.9.0` |
|---|---|---|
| Low-rank `FactoredLD` near-span ELBO cancellation | `_spectral.py` (`tail_energy_from_z`), `_finemap.py` (`_compute_expected_spectral_energy_thin`) | **ELIMINATED** (`0` new constants) — two-pass exact orthogonal projection `r - U(U^T r)` removes float64 subtraction cancellation (`0/220` low-rank near-span exceedances `> 1e-6`, `max = 5.36e-8` vs `+0.092..+1.98` nats in `v0.8.0`). |
| `if t2_f > 0.0` branch step at `tau2 = 0` | `_spectral.py:2415`, `apsidal_core.cpp` | **ELIMINATED** (`0` new constants) — bilinear `(w_tau, w_res)` blend removes the branch discontinuity across smooth `tau2 = 0` crossings (`< 1e-3` smooth Lipschitz slope vs `0.1517` jump on `v0.8.0`, preserving `0.0` scaled-projector cyclic invariance and `cpp == py <= 4.09e-14`). |
| Row `#2` (`min_purity = 0.5`) worst-tail sensitivity | `_finemap.py:946`, `_multi.py:168` | **UPGRADED (still OPEN)** — replaced worst-pair `min |r|` with permutation/sign-flip-invariant posterior-weighted off-diagonal coherence `rho_off = (w^T |R_CS| w - ||w||^2) / (1 - ||w||^2) >= 0.50` (`0.25/0.50/0.75` sweep on `dev_odd + blind_even` + `CARD9` + nulls: exact flat plateau `0.25..0.50`, `-1.1 pp` `S2b` / `-1.5 pp` `S3` at `0.75`, `0` extra nulls). |

### Exact 20 Open `CLIFF/HEURISTIC` Rows (`v0.9.0` Line Citations; `+3` Accepted Declared Priors)
| # | Location (`v0.9.0`) | Symbol / Value | Status |
|---|---|---|---|
| 1 | `_coloc.py:67` | `p1 = clip(p * p1_per_snp, 1e-3, 0.25)` | OPEN |
| 2 | `_finemap.py:946`, `_multi.py:168` | `min_purity = 0.5` (`rho_off` posterior-weighted off-diagonal coherence) | OPEN (`0.25/0.50` flat plateau; `0.75` `-1.1 pp` `S2b`) |
| 3 | `_finemap.py:1509`, `_multi.py:459` | `lbf_enter = 0.5` | OPEN |
| 4 | `_link.py:286-287,483` | `d0 = 10_000.0`, `decay = 0.75` | OPEN |
| 5 | `_link.py:291-292` | `log_coding = 3.5`, `log_exon = 1.2` | OPEN |
| 6 | `_spectral.py:1159,1175,1180,1189` | Sparse adaptive `k_init = 64`, `1.05` flat-spectrum ratio (`n_cpl > 2,828`) | OPEN |
| 7 | `_spectral.py:1542` | `tol_null = max(1e-5 * lam_max, max(0, -lam_min_raw))` | OPEN |
| 8 | `_spectral.py:1948,1967,2148` | Student-`t` Phase-1 `nu = 3` (`4.0 * log1p`) | OPEN |
| 9 | `_finemap.py:483` | Repair mismatch floor `s_min = 2e-3` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 10 | `_finemap.py:723` | Repair tagging threshold `p_diag * sigma2 > 1.4` | OPEN |
| 11 | `_finemap.py:629` | Flip / outlier prior floors `pi_f = pi_o = 0.002` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 12 | `_finemap.py:727` | Repair posterior activation threshold `0.5` | OPEN |
| 13 | `_finemap.py:1579` | Drop-and-refit correlation mask thresholds `(0.90, 0.70)` | OPEN |
| 14 | `_finemap.py:1341` | Growth re-sweep schedule `len(alphas) <= 6 or len % 2 == 0` | OPEN |
| 15 | `_finemap.py:1985` | Annotation EM inner pass schedule `range(2)` / max `4` passes | OPEN |
| 16 | `_link.py:430,448,462` | GRN / DE `clip(1.0) + log1p` evidence scaling | OPEN |
| 17 | `_spectral.py:1099,1348`, `_finemap.py:205` | Isolated-variant partition `iso_mask = off_abs <= 1e-12` & `sum(cpl) >= 4` | OPEN |
| 18 | `_multi.py:66` | Smooth `v_mle` denominator `ap * ap + 1e-6 * a_col_max^2` | OPEN |
| 19 | `_spectral.py:2462-2463`, `apsidal_core.cpp` | Fisher-orthogonal shrink coefficient `0.5` in `-expm1(-0.5 * w_pos * orth)` | OPEN (`0.5x/1x/2x` sweep: `10 / 21 / 56` of `200` recalled) |
| 20 | `_spectral.py:1435,1450,1486,1885,1892,1896,1928`, `_finemap.py:1285,1623,1690`, `_reference.py:104,114,121`, `apsidal_core.cpp:164` | Stieltjes-derivative basis scale factor `4.0` in `4 * lam / (1 + lam)^2` (`u in [0, 1]` capped) | OPEN (`2.0`: `S3 -4.9 pp / S2b -3.9 pp` power; `8.0`: `S2b/S2c -2.6..-2.9 pp` cov) |

### New `v0.9.0` Numerical Guards & Derived Spectral Constants
| File / Line | Symbol / Value | Class | Evidence / Role |
|---|---|---|---|
| `_finemap.py` (`post_c0`) | `dd / dv <= 1e-12` skip guard | `INFRA/TILE` | Float64 exact zero-variance skip preserving `FactoredLD == dense` to `<= 1e-11`. |
| `_link.py:16` (PR #16) | `_CHUNK_ROWS = 4096` | `INFRA/TILE` | Chunked matrix/table reduction tile size; outputs are identical across 4,095, 4,096, 4,097, and 8,193 rows. |


---

## v0.10.0 Update (Former Row `#6` `1.05` Eliminated; 5 New Sparse Bounds Opened -> `24` Open Cliffs + `3` Accepted Declared Priors)

- **Source & literal audit (`PRE_BUMP_SHA = f55e7fee1d4985624ea6c038bd2ea09101889d3475a9abb665ea250540155fdc`, `POST_BUMP_SHA = 4c91d0efbfc3a826ef2e1320d527fae3d03275795c6a1bcba00ce286adde89d2`):** Python AST numeric literals `2,827 -> 3,918` (`+1,091`, including community PR #20 `r_sq_matmat` + connected-component / full-spectrum Lanczos / exact 48-step Gauss-Stieltjes repair refinement / Student-t robust Lanczos init / zero-new-cliff edge fixes). Former Row `#6` (`1.05` `flat_tail`/`flat_spectrum`) has `0` code occurrences (ELIMINATED); five new sparse convergence/depth/cluster bounds (`k >= 5`, `max_size = 512, max_hops = 12`, `s_probe = 0.05, tol_res = 1e-3`, `max_m_ref = 48`, and `M_global = 72`) are honestly tracked as open Rows `#20`–`#24` after `0.5x / 2x` perturbation sweeps.
- **24 open cliffs (`+4` net vs `v0.9.0`: `-1` `1.05` cliff eliminated, `+5` new sparse bounds opened) + `3` accepted declared priors on standalone `coloc()`:**

| # | File & Line | Constant / Role | Status |
|---:|---|---|---|
| 1 | `_coloc.py:68` | Coloc `p1` clip `[1e-3, 0.25]` | OPEN |
| 2 | `_finemap.py:965,1003`, `_multi.py:168,216` | Posterior-weighted off-diagonal coherence `min_purity = 0.5` (`math.fsum` quadratic) | OPEN |
| 3 | `_finemap.py:1535,2721`, `_multi.py:468` | Component-entry threshold `lbf_enter = 0.5` | OPEN |
| 4 | `_link.py:286-287,483` | Distance prior scale `d0 = 10_000.0` and exponent `decay = 0.75` | OPEN |
| 5 | `_link.py:291-292` | Coding / exon prior weights `log_coding = 3.5`, `log_exon = 1.2` | OPEN |
| 6 | `_spectral.py:1662,2581` | Spectral nullspace tolerance `tol_null = max(1e-5 * lam_max, max(0, -lam_min_raw))` | OPEN |
| 7 | `_spectral.py:2987,3006,3166,3187,3321,3335,3415` | Student-`t` Phase-1 degrees of freedom `nu = 3` (`4.0 * log1p`) | OPEN |
| 8 | `_finemap.py:487,1628` | Repair mismatch floor `s_min = 2e-3` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 9 | `_finemap.py:727,1755,1773` | Repair tagging threshold `p_diag * sigma2 > 1.4` | OPEN |
| 10 | `_finemap.py:633,634,1169,1750,1751` | Flip / outlier prior floors `pi_f = pi_o = 0.002` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 11 | `_finemap.py:731,1852` | Repair posterior activation threshold `0.5` | OPEN |
| 12 | `_finemap.py:2349,2787,2796` | Drop-and-refit correlation mask thresholds `(0.90, 0.70)` | OPEN |
| 13 | `_finemap.py:1369,2223` | Multi-component growth backfit schedule `len(alphas) <= 6 or len % 2 == 0` | OPEN |
| 14 | `_finemap.py:3226` | Annotation EM inner pass schedule `range(2)` / max `4` passes | OPEN |
| 15 | `_link.py:430,448,462` | V2G GRN / DE `clip(1.0) + log1p` evidence scaling | OPEN |
| 16 | `_spectral.py:1959,2387`, `_finemap.py:209,1574` | Isolated-variant partition `iso_mask <= 1e-12` & `sum(cpl) >= 4` | OPEN |
| 17 | `_multi.py:66` | Multi-ancestry smooth `v_mle` denominator `ap * ap + 1e-6 * a_col_max^2` | OPEN |
| 18 | `_spectral.py:1848,1849,3462,3501,3502`, `apsidal_core.cpp:912,913` | Fisher-orthogonal shrink coefficient `0.5` in `-expm1(-0.5 * w_pos * orth)` | OPEN |
| 19 | `_spectral.py:1687,1688,2474,2489,2525,2924,2931,2935,2967`, `_finemap.py:1313,2031,2064,2840,2907`, `_reference.py:104,114,121`, `apsidal_core.cpp:164` | Stieltjes-derivative basis scale factor `4.0` in `4 * lam / (1 + lam)^2` (`u in [0, 1]`) | OPEN |
| 20 | `apsidal_core.cpp:1803`, `_spectral.py:1474` | Local Lanczos minimum Golub-Meurant step guard `k >= 5` (6 steps) | OPEN |
| 21 | `_finemap.py:2461` | Local-BFS per-mode `post_c0` cluster bound `max_size = 512, max_hops = 12` | OPEN |
| 22 | `_spectral.py:1474,1548,1549`, `apsidal_core.cpp:1803` | Golub-Meurant local Lanczos early-stop probe `s_probe = 0.05`, `tol_res = 1e-3` (`0.001`) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 23 | `_finemap.py:1642`, `_spectral.py:1547` | 48-step local Lanczos depth group (`max_m_ref = 48`, `max_m = 48`) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |
| 24 | `_finemap.py:1536` | Global Lanczos operator apply depth `M_global = 72` | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN**) |

- **New / updated `v0.10.0` infrastructure & `HARMLESS_FLAT` entries:**

| File & Line | Literal(s) | Classification | Evidence / Justification |
|---|---|---|---|
| `_spectral.py:163,1432` | `tile = 512` (PR #20 `FactoredLD.r_sq_matmat` + `_local_lanczos_python`) | `INFRA/TILE` (`EXEMPT`) | Pure memory-tiling chunk size; bit-exact algebra independent of tile width (`0.00e+00` dPP_H4 vs dense). |
| `_spectral.py:29,2027,2035` | `_SPARSE_DENSE_EIGH_MAX_BYTES = 64 MB`, flop crossover `2 * n^3` vs `10 * n * 40 * min(nnz, 40 * d^2)` | `INFRA/TILE` (`EXEMPT`) | Hardware RAM/flop crossover; `avg_d > 256` cap removed; sparse Lanczos matches dense on `59/60` mismatched loci (`17 vs 17` false, `336 vs 335` true) and `4/4` banded `p=3,600` (`0.0372` `orig`, `0.0566` `r2seeds`). |
| `_finemap.py:1839`, `_finemap.py:1923` | First-pass `(fp + op >= 0.05)` and second-pass `t^2 > 25.0` repair refinement triggers, chunk `32` | `HARMLESS_FLAT` (`EXEMPT`) | Both triggers tested at `0.5x / 2x` on 36 near-singular flipped loci: `0/36` CS changes at `0.5x` and `0/36` at `2x` (`max_m_ref = 48` tracked separately as open Row `#23`). |
| `_spectral.py:2208,2242,2255` | `k_cur >= max(64, n_cpl // 8)`, `bs_lo = 64`, `k_max_lo = 512` (exact Schur-Horn trace bound + `512 -> 513` step at `p >= 32,768`) | `INFRA/TILE` (`EXEMPT`) | `LinearOperator` exact BLAS-3 dense crossover (`0.0` vs dense at `p=2,500..3,600`); exact Schur-Horn bound allows low-rank panels up to rank 512 (inclusive) at `p >= 32,768` and fast-fails rank `>= 513`. |
| `_finemap.py:2083,2130,2131,2137` | `max_M = 24`, `max_M = 48`, `256` atoms, `B = 48` | `HARMLESS_FLAT` (`EXEMPT`) | Discrete Stieltjes DOS compression and secondary Lanczos basis bounds: swept at `0.5x / 2x` on 48 loci (`0/48` CS changes each; `M_global = 72` tracked separately as open Row `#24`). |
| `_finemap.py:2460,2502` | `1e-3` BFS seed cut, 2-hop boundary collar (`range(2)`) | `HARMLESS_FLAT` (`EXEMPT`) | Local-BFS seed threshold (`1e-4 / 1e-3 / 1e-2`) and boundary collar width (`0 / 1 / 2 / 4` hops): `0/12` CS changes on mismatched loci (collar max PIP shift `<= 0.15`, `0` set changes). |
| `_finemap.py:1548` | `12` IRLS steps, `1e-8` rel tol | `INFRA/TILE` (`EXEMPT`) | Fixed-point Student-`t` `nu = 3` coordinate MLE convergence loop mirroring dense `nu = 3` (`_STUDENT_T3_GAUSS_SCALE`). |
| `_finemap.py:487,712,1131,1158,1628,1718,1907,1997` | `2e-3` (`s_min`) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN** mirror) | Lanczos mirror of dense repair mismatch floor `s_min = 2e-3` (Row `#8`). |
| `_finemap.py:634,1169,1751,1920` | `0.002` (`pi_f`/`pi_o`) | `CLIFF/HEURISTIC` (`ACCEPTED` — **OPEN** mirror) | Lanczos mirror of dense repair flip/outlier prior floor `0.002` (Row `#10`). |
| `_finemap.py:1429,2275` | `max_diff = max(max_diff, 1e-2)` | `HARMLESS_FLAT` (`INFRA/TILE` mirror) | Lanczos mirror of dense convergence-guard bump forcing one extra sweep after component entry/prune. |
| `_coloc.py:224,234,391,409,738` | `-0.95`, `0.95` | `HARMLESS_FLAT` (`INFRA/TILE` mirror) | Lanczos `coloc()` overlap correlation clip mirroring dense `[-0.95, 0.95]`. |
| `_finemap.py:635,1752,1919` | `0.02` | `HARMLESS_FLAT` (`INFRA/TILE` mirror) | Lanczos repair `pi_c` cap mirroring dense `min(0.02, 2.0 / p)`. |

### `v0.11.0` Constant-Inventory Addendum (`AST = 5,648` Python numeric literals, `POST_BUMP_SHA = 9162468c4674e52ed55974adbf644fdb26f76f1f07e0eb2577d54a6669b997ae`)

Rows `#1`–`#24` above carry full `0.5x / 2x` perturbation sweeps; the **9** new `v0.11.0` sensitive-constant groups (`#25`–`#33`) below are inventoried openly with programmatically verified code-line citations and scheduled for dedicated `0.5x / 2x` sweeps in `v0.12.0`:

| # | Constant(s) | Exact Location | Classification | Role |
|---|---|---|---|---|
| 25 | `tr_s1 < 0.99`, `|r| >= 0.15`, `tau2 > 1e-4`, `cut = 0.01` | `_finemap.py:3950,3995,4016,4035,4047` | OPEN (`v0.11.0`, sweep pending) | Stage 1 exact-ELBO matched-LD `1 -> 2` split and correlated `(l, m)` argmax swap triggers |
| 26 | `1 - trust <= 0.02`, `q > 0.25`, `k > 12`, `0.95` | `_finemap.py:2027,2030,2034,2062` | OPEN (`v0.11.0`, sweep pending) | Stage 3 M1 joint 2-effect pair-sweep activity, top-12 cap, and trust gate |
| 27 | `0.5`; `1.0`-SD bg subtraction & `2.0` `s_cau` multiplier | `_finemap.py:1828,1829,784,785,794,2489,2709`, `_meta_n.py:452` | OPEN (`v0.11.0`, sweep pending) | Smooth `K = 0` ranking PIP cap (`< 0.5`) and neighbor-corroborated `R2` mismatch variance (`2.0 * s_cau * ... * min(sh_s^2, z^2)`, `1.0`-SD subtraction) |
| 28 | `rho = 0.25`, `cut = 40.0`, `seed = 64`, `p > 2048`, `512..2048`, `20.0`-nat band, `min_ev` margin `6.0` | `_pairs.py:87,316,317,318,443,575,579,580,581,612` | OPEN (`v0.11.0`, sweep pending) | Matrix-free 2-effect pair kernel near-field cutoff, pruning window, dynamic active width (`512..2,048` within `20.0` nats of peak), and exact `min_ev` upper-bound safety margin |
| 29 | `0.10` | `_link.py:588` | OPEN (`v0.11.0`, sweep pending) | V2G-EB tempered peak cis-contact background weight |
| 30 | `w_eq = 0.5` | `_meta_n.py:1820`, `_finemap.py:3547` | OPEN (`v0.11.0`, sweep pending) | Smooth linear pair-sweep blend `wb = (w_eq - 0.5) / 0.5` under per-variant vector `n` (dense & connected sparse) |
| 31 | `200.0` | `_pairs.py:280`, `csrc/apsidal_core.cpp:2115` | OPEN (`v0.11.0`, sweep pending) | Smooth sigmoid slot-preference slope in 2-effect conditional-Gaussian kernel |
| 32 | `2048`, `1e-4`, `4096`, `3072` | `_meta_n.py:35,835,841,888` | OPEN (`v0.11.0`, sweep pending) | Vector-`n` dense crossover (`2,048`/`4,096`), exact `Y Y^T` tier-rank cap (`3,072`), and `d_n` tier merge tolerance (`1e-4`) |
| 33 | `tr_s1 < 0.99`, `|r| >= 0.15`, `tau2 > 1e-4` | `_meta_n.py:1579,1620,1641` | OPEN (`v0.11.0`, sweep pending) | Vector-`n` Stage 1 exact-ELBO matched-LD `1 -> 2` split triggers (parity with Row `#25`) |

Total open sensitive-constant groups: **33** (+ **3** declared priors).

## v0.14.0 Delta Audit (v0.11.0 -> v0.14.0, exact Python AST numeric literals: 5,648 -> 5,686, +38 structural literals, 0 new behavioral constants, 0 net new sensitive cliffs)

- **`src/apsidal/_spectral.py` (Implicit Lossless Exact-Alias Householder Spectral Compression):** Adds `0` new behavioral or statistical constants. The `+38` AST numeric literals are exclusively structural indexing/shape integers (`0`, `1`, `2`, `8`) and the exact floating-point signed-duplicate quotient tolerance (`1.0 - 1e-12` / `1e-12` diagonal guard).
- **`src/apsidal/_finemap.py` (-5 net LOC, unifying `_compute_expected_spectral_energy_thin`) & `src/apsidal/_coloc.py` (1-line unused `U` drop):** Remove unused `spec.U`/`spec.U2` unpacks and unify `_compute_expected_spectral_energy_spec` without introducing any new constant.
- **Lossless Parity Proof:** Across all 12 multi-suite evaluation metrics (`0` diffs), all 1,092 4-split signal loci and 1,200 null loci (`max |dPIP| <= 4.72e-9`, `0` changed credible sets), and all 480 unseen-seed colocalization pairs (`max |dPP.H4| <= 1.35e-11`, `0` call flips), `v0.14.0` matches `v0.11.0` with zero statistical change.
- **Total open sensitive constants remaining in `v0.14.0`:** **`33`** (`0` net new cliffs vs `v0.11.0`).

## v0.14.1 Delta Audit (v0.14.0 -> v0.14.1, exact Python AST numeric literals: 5,686 -> 5,695, +9 structural literals, 0 new behavioral constants, 0 net new sensitive cliffs)

- **`src/apsidal/_spectral.py` (`_exact_alias_tol` & `_partition_exact_aliases`):** Replaces bit-exact `|R_ij| == 1.0` / `np.array_equal` with Higham's float64 inner-product rounding bound `min(1e-12, 64 * eps * sqrt(p))`, strict unit-diagonal validation (`|diag(R) - 1| <= tol`), preserved `<= 1e-12` $\ell_1$ off-diagonal row-sum isolation check computed strictly on finite `ud` rows (zero `Inf - Inf` warnings), and per-variant inconsistency isolation (never aborting valid groups).
- **`C3` 0.5x / 2.0x Perturbation Sweep (`32 * eps * sqrt(p)` vs `64` vs `128`):** **`HARMLESS_FLAT`** across both synthetic `np.corrcoef` (`near_dup_1e10` ungrouped `size = 1`, `max |dPIP| = 0.0`) AND **45 real 1000 Genomes loci (`R_eur_fin`, `R_eas`, `R_afr` across `open_blk_00..14`) with `max |dPIP| = 0.000000e+00`** on both `0.5x` and `2.0x`.
- **Total open sensitive constants remaining in `v0.14.1`:** **`33`** (`0` net new cliffs vs `v0.14.0`).

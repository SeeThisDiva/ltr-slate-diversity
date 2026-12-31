# Decisions & Failures Log

Track every query-group bug, IDCG=0 edge case, unclipped IPS variance blow-up, latency bottleneck, target-encoding leak, stress-test discovery, and trade-off across Phases 1-8.

---

### [2026-12-30] Zero-relevant query (`IDCG == 0`) convention and linear vs exponential gain
- **Phase:** Phase 1
- **What I expected:** Calling `sklearn.metrics.ndcg_score` directly on graded relevance labels matches LambdaMART NDCG@k.
- **What actually happened:** `sklearn.metrics.ndcg_score` uses **linear** gains (`g = y`), whereas LambdaMART uses **exponential** gains (`g = 2^y - 1`). Both return `0.0` when `IDCG == 0`, unlike some ranking libraries (e.g., LightGBM's default `eval_zero_label=1.0`).
- **Root cause:** Convention differences across IR implementations and `0/0` normalization.
- **Fix / Trade-off accepted:** `src/ltr/metrics.py` explicitly supports `gain_type="linear"` (verified against `ndcg_score(y, s)` to `atol=1e-6`) and `gain_type="exponential"` (verified against `ndcg_score(2^y - 1, s)` to `atol=1e-6`), with exact McSherry & Najork (2008) tie-averaging. `IDCG == 0` returns `0.0` everywhere to match `scikit-learn`.

### [2026-12-30] `GradientBoostingRegressor` rejects `NaN` features in scikit-learn 1.10.0
- **Phase:** Phase 2
- **What I expected:** Using `sklearn.ensemble.GradientBoostingRegressor` for the matched pointwise MSE baseline would accept the same inputs as `DecisionTreeRegressor`.
- **What actually happened:** `GradientBoostingRegressor` raises on `NaN` feature matrices in scikit-learn 1.10.0, whereas `DecisionTreeRegressor` handles `NaN` splits natively.
- **Root cause:** Different missing-value support paths inside scikit-learn's ensemble vs tree estimators.
- **Fix / Trade-off accepted:** Implemented `PointwiseMSERanker` in `src/ltr/lambdamart.py` as an explicit manual MSE boosting loop over `DecisionTreeRegressor` with identical `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf`, and `seed` budgets for apples-to-apples parity.

### [2026-12-30] From-Scratch LambdaMART vs Pointwise MSE & LightGBM speed/accuracy gap
- **Phase:** Phase 2
- **What I expected:** From-scratch LambdaMART would outperform Pointwise MSE within 50 trees at `lr=0.1` and run competitively with LightGBM.
- **What actually happened:** On MSLR-WEB10K Fold 1 (500 train / 500 val / 1000 test queries), initial `truncation_k=None` scored `0.3978` test NDCG@10 (`0.4158` val) in `209.28s` vs LightGBM's `0.4235` in `10.53s` (`19.9x` slower) and Pointwise MSE's `0.4191`. Tuning `truncation_k` strictly on validation (`None -> 0.4158`, `10 -> 0.4092`, `30 -> 0.4237`) lifted `truncation_k=30` to `0.4031` test (`0.4237` val) in `137.11s` vs LightGBM's `3.37s` (`40.65x` slower, single-threaded).
- **Root cause:** Two structural factors: (1) `DecisionTreeRegressor` splits on **MSE of pseudo-residuals `-g`** rather than LambdaMART's exact second-order split gain `(sum g_L)^2 / (sum h_L + lambda)`, causing slower early convergence than LightGBM; (2) LightGBM bins features into 255 discrete histograms once upfront and runs C++ loops with sibling subtraction, whereas Python + `sklearn` re-sorts float64 features from scratch on every tree and builds dense `O(n^2)` pairwise matrices per query each round.
- **Fix / Trade-off accepted:** Kept the honest apples-to-apples 50-tree budget with `truncation_k=30` selected strictly on validation, and documented both the accuracy gap vs Pointwise MSE/LightGBM and the `40.65x` compiled histogram speedup.

### [2026-12-30] Pure-Python Phase 4 runtime bottleneck (`max_features="sqrt"` speedup)
- **Phase:** Phase 4
- **What I expected:** Running 22 `FromScratchLambdaMART` models (oracle + 3 `eta` levels x (naive + unclipped + 5 clipping floors)) would finish in a few minutes.
- **What actually happened:** At `209s/model`, sequential execution would have taken ~76 minutes.
- **Root cause:** Profiling a single `DecisionTreeRegressor.fit` on `(61639, 136)` took `3.313s` (`max_features=None`), vs `0.901s` (`0.25`) and `0.321s` (`"sqrt"`, `10.3x` faster).
- **Fix / Trade-off accepted:** Added optional `max_features` parameter (default `None` to preserve exact Phase 2 behavior) and ran Phase 4 with `max_features="sqrt"` plus `ThreadPoolExecutor(max_workers=3)` over the clipping sweep (NumPy and Cython trees release the GIL, keeping memory at `1.18 GiB`). Total Phase 4 runtime dropped to `13m55s` with oracle test NDCG@10 `0.4080`.

### [2026-12-30] Unclipped IPS variance blow-up under severe position bias (`eta = 1.5`)
- **Phase:** Phase 4
- **What I expected:** Unclipped IPS is theoretically unbiased, so it should outperform naive click training.
- **What actually happened:** Under mild bias (`eta=0.5`), unclipped IPS helped (`0.3894` vs naive `0.3721`, `ESS=71.9%`, `max_w=28.4`). Under moderate bias (`eta=1.0`), it collapsed below naive (`0.3066` vs `0.3576`, `ESS=24.4%`, `max_w=556.0`). Under severe bias (`eta=1.5`), noisy tail clicks received weights up to `5,431.7`, crushing Effective Sample Size to `4.5%` (`ESS=193.6 / 4,303` clicks) and dropping oracle test NDCG@10 to **`0.2689`** (`-0.0837` below naive `0.3526`).
- **Root cause:** High-variance inverse propensity weights `1 / (1/k)^eta = k^eta` let rare noisy clicks at deep ranks dominate gradient and Hessian updates.
- **Fix / Trade-off accepted:** Clipped IPS (`1 / max(p_k, tau_clip)`) selected strictly on validation beat naive click training at **every** bias severity: `0.3928` (`+0.0207`, `tau=0.20`) at `eta=0.5`, `0.3672` (`+0.0097`, `tau=0.05`) at `eta=1.0`, and `0.3616` (`+0.0091`, `tau=0.01`, `ESS=21.1%`) at `eta=1.5`.

### [2026-12-30] Upstream Amazon ESCI official split leakage (`query_id=79706`, `"piano"`)
- **Phase:** Phase 5 (Data Audit)
- **What I expected:** Official `amazon-science/esci-data` `train` and `test` splits are strictly disjoint by `query_id`.
- **What actually happened:** Auditing all 1,818,825 US rows revealed `query_id=79706` (`"piano"`) appears in **both** `train` (3 rows) and `test` (31 rows).
- **Root cause:** Upstream dataset split generation bug in Amazon ESCI.
- **Fix / Trade-off accepted:** `src/ltr/data_esci.py` explicitly drops any raw `query_id` with `n_splits > 1` before deterministic sampling and asserts zero pairwise `query_id` overlap across `train`/`val`/`test`. Also logged that upstream `products.parquet` is a single 1.992 GiB uncompressed row group, requiring lazy projection + semi-join to hold peak RSS at `3.11 GiB`.

### [2026-12-30] In-fold brand target encoding caused Stage-1 overfitting (`best_iteration=13`)
- **Phase:** Phase 5
- **What I expected:** Combining BM25, TF-IDF, lexical features, and Bayesian-smoothed train brand relevance with LightGBM would clearly beat raw `bm25_title`.
- **What actually happened:** The first Phase 5 run scored `0.8678` test NDCG@10 (**`-0.0153` worse** than plain `bm25_title` at `0.8831`) and early-stopped at `best_iteration=13`. Feature importance revealed `brand_mean_rel_train` (gain `34,394`) and `log1p_brand_count_train` (gain `18,655`) completely dominated `bm25_title_zscore` (`8,571`).
- **Root cause:** Classic in-fold target-encoding self-leakage: across 56,949 train brands (~3.4 rows/brand), each training row saw its own label baked into `brand_mean_rel_train`, while 28.2% of non-missing test rows are unseen cold-start brands.
- **Fix / Trade-off accepted:** Switched `ESCIFeatureExtractor.transform(..., is_train=True)` to **query-grouped Leave-One-Query-Out** target encoding (subtracting the query's own brand sum and count before smoothing) and tightened regularization (`num_leaves=31`, `min_child_samples=50`, `reg_lambda=5.0`). `best_iteration` moved from `13 -> 133`, `bm25_title_zscore` / `query_cov_full` / `bm25_full_zscore` became the top 3 features, and Stage-1 test NDCG@10 jumped from `0.8678` to **`0.8977`** (`+0.0145` over BM25 `0.8831`, `+0.0207` on NDCG@5).

### [2026-12-30] `StatefulExposureReranker` O(|catalog_brands|) scan bottleneck
- **Phase:** Phase 7
- **What I expected:** Sub-millisecond p99 latency for all Stage-2 re-rankers on 50-candidate pools.
- **What actually happened:** `mmr_with_sim_compute` hit `0.275 ms` p99 (`6,932 QPS`), while `exposure_fairness` hit `3.352 ms` p99 (`574 QPS`) and `hybrid_with_sim_compute` hit `3.260 ms` p99 (`567 QPS`).
- **Root cause:** `StatefulExposureReranker.rerank_query` passed the entire accumulating `self.brand_exposure` dict (growing past 17,000 catalog brands over 1,000+ queries) into `_encode_brands`, which iterated and validated every key on every query.
- **Fix / Trade-off accepted:** Added `_slice_normalized_prior(brand_exposure, brands, missing_brand_token)` in `src/ltr/reranker.py` to project only the current pool's brands (`<= 50` lookups) while preserving full validation for external callers. `exposure_fairness` p50/p99 plunged from **`1.761 / 3.352 ms` to `0.149 / 0.348 ms` (`9.6x` p99 speedup, `6,490 QPS`)**, and `hybrid` p50/p99 plunged from **`1.772 / 3.260 ms` to `0.239 / 0.525 ms` (`6.2x` p99 speedup, `3,895 QPS`)**.

### [2026-12-30] JSON schema key mismatches between Phase 3/4/5 writers and UI/plot readers
- **Phase:** Phase 7 & Phase 8
- **What I expected:** `benchmark.py` and `app/simulator.py` would render every Phase 1-7 table and figure without schema changes.
- **What actually happened:** `click_sim.py` writes `eta_results` with `stats.pct_clicks_top5` on `[0, 100]`, `unbiased.py` writes `eta_benchmarks` / `test_metrics` / `clipping_curve` / `tau`, and `esci_pipeline.py` writes `split_sizes.test.n_queries` / `test_metrics_stage1`, whereas initial readers expected `by_eta` / `test` / `clip_sweep` / `clip_tau`.
- **Root cause:** Parallel module authoring before final schema reconciliation.
- **Fix / Trade-off accepted:** Updated both `src/ltr/benchmark.py` and `app/simulator.py` to read the exact canonical keys (with safe fallbacks), verified end-to-end by `tests/test_stress_e2e.py`.

### [2026-12-30] Stress-Testing Suite: Numerical, Validation & Leakage Hardening
- **Phase:** Post-Phase 8 Verification
- **What I expected:** Core NumPy math would survive property-based fuzzing and hostile edge cases.
- **What actually happened:** Property-based and edge-case tests uncovered 16+ genuine issues (472+ tests passing after fixes):
  1. **Norm overflow/underflow (`>=1e154` / `<=1e-162`)** in `intra_list_diversity` (`metrics.py`) and `compute_similarity_matrix` (`reranker.py`) caused silent wrong outputs (`1.0` ILD / all-zero similarity).
  2. **Zero-column embedding `(n, 0)`** crashed `intra_list_diversity` with `ValueError: zero-size array to reduction operation maximum`.
  3. **Huge finite linear labels (`1e308`)** caused `inf / inf = NaN` in `ndcg_at_k` (`metrics.py`).
  4. **Score-span overflow (`[-1e308, 1e308]`) & subnormal collapse (`1e-320`)** in `normalize_relevance_scores` (`reranker.py`) produced `NaN` or flattened rankings to `1.0`.
  5. **Aliased `prior_brand_exposure` sum overflow (`1e308 + 1e308`)** produced `inf * 0.0 = NaN` and inverted fairness ranking in `reranker.py`.
  6. **Unnormalized `sum_w**2` / `w**2` in `compute_weight_diagnostics`** (`unbiased.py`) raised `OverflowError` at `1e155+` and silently underflowed ESS to `0.0` at `1e-200`.
  7. **Subnormal propensity (`1e-320`)** produced `inf` in `compute_ips_weights`, and `p > 1.0` was unguarded (`unbiased.py`).
  8. **`int32` wraparound in `simulate_pbm_clicks`** (`click_sim.py`) wrapped `n_sessions > 2^31 - 1` to negative click counts.
  9. **`NaN` `qids` silently split into single-doc groups** (`np.nan != np.nan`) in `_group_ranges` (`metrics.py`) and `compute_logged_ranks` (`click_sim.py`).
  10. **Unconditional `np.int64` cast in `data_mslr.py`** caused float truncation, `NaN -> INT64_MIN`, `uint64` wraparound, crashes on string IDs, and `"01" == "1"` false collisions.
  11. **`metrics.assert_zero_query_leakage` iterated dict keys instead of values** when passed a `Mapping`, silently missing 100% overlap.
  12. **`map_at_k` lacked tie-averaging** (order-dependent under tied scores), `ndcg_at_k` length-1 shortcut skipped validation, empty-input fast paths bypassed validation, `eta` / `rel_threshold` / `bool` arrays lacked validation, and `sim_matrix` lacked symmetry and `[-1, 1]` bounds checks.
  13. **`__MISSING_BRAND__` sentinel collided with `None`** in `exposure_gini` / `brand_coverage`.
  14. **Asymmetric `1e150` overflow cap and `np.std(grads)` overflow** in `lambdamart.py` stored `inf` in `grad_std` under extreme `sigma`/`ips_weights`.
  15. **Consistent `lam=1.0` contract** in `reranker.py`: bypasses both `embeddings` and `sim_matrix` non-finite checks (shape-checked only) since redundancy weight is identically `0.0`.
- **Root cause:** Missing prescaling/normalization before squaring/subtracting, incomplete boundary validation on fast paths, and implicit NumPy dtype casts.
- **Fix / Trade-off accepted:** Fixed every root cause across `metrics.py`, `data_mslr.py`, `lambdamart.py`, `click_sim.py`, `unbiased.py`, `reranker.py`, and `profiling.py`, keeping all strict contracts intact (all 30 randomized finite-difference gradient/Hessian tests and all 200 Hypothesis NDCG-vs-sklearn tests pass).

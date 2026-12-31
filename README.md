# Learning-to-Rank & Slate-Diversity Optimizer

A two-stage search ranking and slate optimization engine implementing pairwise LambdaMART gradients and IPS position-bias click debiasing from scratch in NumPy, benchmarked against LightGBM's `lambdarank`, and paired with a sub-millisecond MMR / exposure-fairness re-ranker on real Amazon ESCI e-commerce queries.

> **One-line finding:** IPS click debiasing recovered **`+0.0091`** oracle NDCG@10 over naive click training under severe position bias (`eta = 1.5`, vs `-0.0837` collapse for unclipped IPS with `max_w = 5,431.7` and `ESS = 4.5%`), and second-stage exposure-fairness re-ranking (`lambda = 0.60`) cut brand exposure Gini by **`16.1%`** (`0.7005 -> 0.5876`) and raised catalog brand coverage from **`62.9%` to `74.9%`** at a cost of only **`-0.0156`** NDCG@10 and **`0.348 ms`** p99 latency per query (peak pipeline RAM: **`2.53 GiB`**).

---

## Architecture

```mermaid
flowchart LR
    A["MSLR-WEB10K Fold 1<br/>(6k/2k/2k queries, 1.2M docs)"] --> B["Phase 1: Metrics & Splits<br/>(exact sklearn NDCG, 0 overlap)"]
    B --> C["Phase 2: From-Scratch LambdaMART<br/>(O(1) swap delta-NDCG, Newton leaves)"]
    C --> D["Phase 3-4: PBM Click Sim & IPS<br/>(eta in {0.5, 1.0, 1.5}, tau_clip sweep)"]
    E["Amazon ESCI US<br/>(15k queries, 285k rows, 74k brands)"] --> F["Phase 5: Stage-1 LightGBM Ranker<br/>(33 leak-free features + LOO brand TE)"]
    F --> G["Phase 6-7: Stage-2 Slate Re-Ranker<br/>(MMR, Exposure-Fairness, Hybrid)"]
    G --> H["Phase 8: Pareto & Slate Inspector<br/>(Streamlit UI, p50/p99 latency)"]
```

---

## 1. Benchmark Results

### A. From-Scratch LambdaMART vs Baselines (MSLR-WEB10K Fold 1 Slice)
*500 train queries (61,639 docs) / 500 val queries (57,514 docs) / 1,000 test queries (120,586 docs), 136 features, 50 trees, `learning_rate=0.1`, `max_depth=4`, `seed=42`, single-threaded LightGBM (`n_jobs=1`), peak RSS `0.96 GiB`.*

| Model | Val NDCG@10 | Test NDCG@5 | Test NDCG@10 | Test MRR@10 | Test MAP@10 | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pointwise MSE Regressor (Baseline) | 0.4411 | 0.3992 | 0.4191 | 0.8087 | 0.5710 | 108.83 |
| **From-Scratch LambdaMART (`truncation_k=30`)** | **0.4237** | **0.3870** | **0.4031** | **0.8012** | **0.5414** | **137.11** |
| LightGBM `lambdarank` (Reference) | 0.4400 | 0.4057 | 0.4235 | 0.8211 | 0.5625 | 3.37 |

- Validation-only `truncation_k` tuning improved from-scratch LambdaMART from `0.4158` (`None`) and `0.4092` (`10`) to **`0.4237`** (`30`), lifting test NDCG@10 from `0.3978` to `0.4031`.
- LightGBM's C++ histogram binning runs **`40.65x` faster** than the Python + `sklearn` exact float64 tree-splitting loop.

![Phase 2 LambdaMART Benchmark](figures/phase2_lambdamart_benchmark.png)

### B. Unbiased LTR: Position-Bias Click Debiasing (Oracle Test NDCG@10)
*Strictly disjoint splits: 150 logging queries (`DecisionTreeRegressor(max_depth=2)`, test NDCG@10 `0.3088`), 500 click-train queries (25 sessions/query, `click_noise_neg=0.05`), 500 val queries, 1,000 test queries. Pure `FromScratchLambdaMART` (`max_features="sqrt"`, no LightGBM). Oracle Label Ceiling: **`0.4080`** test NDCG@10 (`0.4196` val). Peak RSS: `1.18 GiB`.*

| Position Bias Severity (`eta`) | Top-5 Click Share | Naive Click Ranker | Unclipped IPS (ESS / `max_w`) | Clipped IPS (val-tuned `tau_clip`) | Lift vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mild (`eta = 0.5`) | 20.4% | 0.3721 | 0.3894 (71.9% / 28.4) | **0.3928** (`tau=0.20`, ESS 88.4%) | **+0.0207** |
| Moderate (`eta = 1.0`) | 50.8% | 0.3576 | 0.3066 (24.4% / 556.0) | **0.3672** (`tau=0.05`, ESS 56.2%) | **+0.0097** |
| Severe (`eta = 1.5`) | 78.7% | 0.3526 | 0.2689 (4.5% / 5,431.7) | **0.3616** (`tau=0.01`, ESS 21.1%) | **+0.0091** |

![Phase 3 Click Position Bias](figures/phase3_click_position_bias.png)

![Phase 4 IPS Debiasing Curves](figures/phase4_ips_debiasing_curves.png)

### C. Stage-1 E-Commerce Ranker & Stage-2 Slate Re-Ranking Pareto Frontier (Amazon ESCI)
*Stage-1 LightGBM on 10,200 train / 1,800 val / 3,000 test US queries (285,250 rows, 33 leak-free features with query-grouped Leave-One-Query-Out brand target encoding, 64-dim SVD embeddings, `best_iteration=133`, peak RSS `2.53 GiB`): **Test NDCG@10 `0.8977`** vs BM25 title baseline `0.8831` (`+0.0145` lift; `+0.0207` on NDCG@5).*

| Re-Ranker Policy | NDCG@10 | Delta vs Stage-1 | Mean ILD | Brand Exposure Gini (Lower = Fairer) | Gini Reduction | Catalog Coverage | Mean Unique Brands / Slate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage-1 Relevance Only (`lambda = 1.00`) | 0.8978 | +0.0000 | 0.4164 | 0.7005 | 0.0% | 62.9% | 6.40 |
| MMR Balanced (`lambda = 0.75`) | 0.8947 | -0.0031 | 0.4338 | 0.6944 | 0.9% | 63.8% | 6.54 |
| MMR Diverse (`lambda = 0.50`) | 0.8858 | -0.0119 | 0.4590 | 0.6878 | 1.8% | 64.7% | 6.72 |
| Hybrid Balanced (`lambda = 0.75, alpha = 0.5`) | 0.8943 | -0.0035 | 0.4281 | 0.6593 | 5.9% | 67.6% | 6.77 |
| Hybrid Diverse (`lambda = 0.50, alpha = 0.5`) | 0.8828 | -0.0150 | 0.4437 | 0.6026 | 14.0% | 73.5% | 7.25 |
| Exposure-Fairness (`lambda = 0.75`) | 0.8921 | -0.0057 | 0.4207 | 0.6321 | 9.8% | 70.4% | 6.94 |
| **Exposure-Fairness Recommended (`lambda = 0.60`)** | **0.8822** | **-0.0156** | **0.4255** | **0.5876** | **16.1%** | **74.9%** | **7.28** |
| Exposure-Fairness Max Fairness (`lambda = 0.00`) | 0.8495 | -0.0483 | 0.4353 | 0.4862 | 30.6% | 83.8% | 7.84 |

#### Warm Re-Ranking Latency Profile (50 warmup, 1,000 real ESCI test queries, `top-50 -> top-10`, peak RSS `0.245 GiB`)
| Pipeline | Cold (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (QPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MMR (precomputed similarity) | 0.563 | 0.122 | 0.219 | 0.314 | 7,149 |
| MMR (on-the-fly cosine similarity) | 0.337 | 0.130 | 0.204 | 0.252 | 6,980 |
| Exposure-Fairness (stateful amortized) | 0.284 | 0.149 | 0.184 | 0.348 | 6,490 |
| Hybrid (on-the-fly sim + stateful exposure) | 0.486 | 0.239 | 0.371 | 0.525 | 3,895 |

*All policies verified `lam = 1.0` exact identity with Stage-1 (`lam1_identity_verified: true`).*

![Phase 7 Pareto Frontier](figures/phase7_pareto_frontier.png)

![Phase 7 Latency Profile](figures/phase7_latency_profile.png)

---

## 2. Where This Breaks (Known Limitations)

- **Unclipped IPS gradient variance explosion:** Under severe position bias (`eta = 1.5`), rare noisy tail clicks receive weights up to `5,431.7`, collapsing Effective Sample Size to `4.5%` and dropping NDCG@10 to `0.2689` (`-0.0837` vs naive click training). Propensity clipping (`tau_clip`) is mandatory in practice.
- **Python exact tree splits vs LightGBM C++ histograms:** From-scratch LambdaMART uses `sklearn.tree.DecisionTreeRegressor` (MSE split proxy on `-g`, full float64 sorting every tree), making it `40.65x` slower than LightGBM's C++ histogram ranker and slightly behind Pointwise MSE at a 50-tree budget (`0.4031` vs `0.4191` test NDCG@10).
- **Upstream Amazon ESCI split leakage:** Official `amazon-science/esci-data` contains `query_id=79706` (`"piano"`) in both `train` (3 rows) and `test` (31 rows). `src/ltr/data_esci.py` explicitly filters out cross-split queries before sampling.
- **Cold-start & missing brand metadata:** In the Amazon ESCI US sample, `4.5%` of test rows have missing/blank brands and `28.2%` of non-missing test rows belong to brands unseen in `train`, limiting target-encoded brand priors.
- **`IDCG == 0` convention divergence:** Matching `scikit-learn`, zero-relevant queries contribute `0.0` to macro NDCG@k rather than `1.0` (note: LightGBM defaults differ).

---

## 3. Reproduce Everything

### Unix / macOS (`Makefile`)
```bash
make setup       # Create .venv and install dependencies
make download    # Download MSLR-WEB10K Fold 1 and Amazon ESCI US sample
make test        # Run full unit + adversarial stress test suite
make profile     # Run Phase 7 Pareto & cold/warm latency benchmark
make reproduce   # Run Phases 1-7 sequentially and regenerate all figures
make app         # Launch Streamlit Slate Diversity Inspector
```

### Windows PowerShell
```powershell
.\.venv\Scripts\pytest.exe -v tests/
.\.venv\Scripts\python.exe -m ltr.cli download
.\.venv\Scripts\python.exe -m ltr.cli reproduce
.\.venv\Scripts\python.exe -m ltr.cli profile
.\.venv\Scripts\streamlit.exe run app/simulator.py
```

---

## 4. Build, Stress-Test & Failure Log

See [`decisions_and_failures.md`](decisions_and_failures.md) for every root-cause failure, upstream data leak, latency optimization, and stress-test fix discovered across Phases 1-8.

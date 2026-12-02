# Experiment Results & Logs

All Cornac experiment logs from baseline evaluation, validation ablations, and multi-dataset warm- and cold-start benchmarks.

## Multi-Dataset Benchmark Results (`results/benchmarks/`)

Results are mean ± std over 5 split seeds, with all models on the same binarized implicit feedback and `EASEᴿ` run with `posB=False`. Per-seed raw results are in `benchmarks/runs/`. See [benchmarks/SUMMARY.md](benchmarks/SUMMARY.md) for the full cross-dataset comparison across all 4 open-source datasets (`citeulike`, `movielens_100k`, `movielens_1m`, `amazon_clothing`) and [benchmarks/all_datasets_summary.json](benchmarks/all_datasets_summary.json) for machine-readable metrics.

| Dataset | Warm Log | Cold Log |
|---------|----------|----------|
| CiteULike-a | `benchmarks/citeulike_warm.log` | `benchmarks/citeulike_cold.log` |
| MovieLens 100K | `benchmarks/movielens_100k_warm.log` | `benchmarks/movielens_100k_cold.log` |
| MovieLens 1M | `benchmarks/movielens_1m_warm.log` | `benchmarks/movielens_1m_cold.log` |
| Amazon Clothing | `benchmarks/amazon_clothing_warm.log` | `benchmarks/amazon_clothing_cold.log` |

## Development & Ablation Logs Index (`results/ablations/`)

> **Note:** these are historical, single-seed development logs on CiteULike. They compare against Cornac's default `EASE` (`posB=True`, which clips weights to non-negative) rather than the fairer `posB=False` configuration. With `posB=False`, the auto-λ `EASEᴿ` reaches the same warm-start accuracy as `ContentVAE_hybrid` (see `benchmarks/SUMMARY.md`), so the "beating `EASEᴿ`" findings below do not hold under the final protocol.

| File | Stage | Description |
|------|-------|-------------|
| `ablations/01_smoke_test_synthetic.log` | Smoke test | Initial synthetic `RatioSplit` sanity check on original `ContentVAE`. |
| `ablations/02_bugfix_verification_synthetic.log` | Verification | Synthetic check after fixing `item_dropout=1.0` eval noise, out-of-place bias, and `score()` checks. |
| `ablations/03_baseline_warm_test_citeulike.log` | Baseline (Warm Test) | Original `ContentVAE` (`0.1671` NDCG@10) vs. Cornac baselines (`MostPop`, `BPR`, `ItemKNN`, `BiVAECF`, `VAECF`, `EASEᴿ`, `ContentCosine`, `ContentRidge`) on CiteULike 80/20 `RatioSplit`. |
| `ablations/04_baseline_cold_test_citeulike.log` | Baseline (Cold Test) | Original `ContentVAE` (`0.0163` / `0.0151` NDCG@10) vs. `ContentCosine` and `ContentRidge` (`0.0262`) on 20% unseen CiteULike items. |
| `ablations/05_ablation_v2_cosine_warm_val.log` | Ablation (Warm Val) | Mult-VAE loss + KL annealing + dual-stream encoder + cosine vs. dot-product decoder (`V2_cos_content` +45% over dot-product). |
| `ablations/06_ablation_semantic_kernel_warm_val.log` | Ablation (Warm Val) | Raw unwhitened `SemanticKNN` + multi-scale semantic kernel (showed unwhitened MiniLM anisotropy hurts warm accuracy). |
| `ablations/07_ablation_semantic_kernel_cold_val.log` | Ablation (Cold Val) | Raw unwhitened `SemanticKNN` + multi-scale semantic kernel on cold validation split. |
| `ablations/08_ablation_whitened_bridge_warm_val.log` | Ablation (Warm Val) | ZCA/ridge whitened features + inductive collaborative-content bridge (`0.1415` vs. `EASEᴿ(lamb=500)` `0.1357`). |
| `ablations/09_ablation_whitened_bridge_cold_val.log` | Ablation (Cold Val) | ZCA/ridge whitened features + calibrated bridge on cold validation (`0.0253` vs. `ContentRidge` `0.0230`). |
| `ablations/10_ablation_cease_gram_warm_val.log` | Ablation (Warm Val) | Content-regularized Gram matrix (`CEASE`) comparison (`lamb=300..500`, whitened vs. raw features). |
| `ablations/11_ablation_ease_lamb_mid_warm_val.log` | Ablation (Warm Val) | `EASE` / `CEASE` regularization sweep (`lamb=50..200`). |
| `ablations/12_ablation_ease_lamb_low_warm_val.log` | Ablation (Warm Val) | Low-regularization `EASE` / `CEASE` sweep (`lamb=10..40`, optimal near `1.5 × mean_item_degree ≈ 30`). |
| `ablations/13_final_warm_test_citeulike.log` | **Final (Warm Test)** | Upgraded `ContentVAE` hybrid (`0.2536` NDCG@10, `0.2925` Recall@10, seed 42) vs. `VAECF` (`0.1817`), default `EASEᴿ` (`0.1908`), and clipped auto-λ `EASEᴿ` (`0.2344`). Superseded by the 5-seed benchmark. |
| `ablations/14_final_cold_test_citeulike.log` | **Final (Cold Test)** | Upgraded `ContentVAE` content-only (`0.0288` NDCG@10, `0.0289` Recall@10, seed 42) vs. `ContentRidge` (`0.0262`) and `ContentCosine` (`0.0129`). Superseded by the 5-seed benchmark. |

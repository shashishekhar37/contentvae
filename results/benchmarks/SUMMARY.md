# Cross-Dataset Benchmark Results (`ContentVAE` vs. Cornac Models)

All 4 open-source datasets (documented in [benchmarks/README.md](../../benchmarks/README.md)) were evaluated with identical `ContentVAE` defaults (`seed=42`, `latent_dim=200`, `hidden_dim=400`, `n_epochs=50`) against both **collaborative** Cornac models (`MostPop`, `BPR`, `ItemKNN`, `BiVAECF`, `VAECF`, `EASEᴿ`) and **content-aware** Cornac models (`BiVAECF_CAP`, `VBPR`, `AMR`, `VMF`) plus linear content baselines (`ContentCosine`, `ContentRidge`):
- **Warm-Start:** 80/20 `RatioSplit` (`seed=42`)
- **Cold-Start:** 20% of items strictly held out from training, ranked across all items (`exclude_unknowns=False`)

*(Note: TensorFlow-only Cornac text models such as `CVAE`, `CDL`, `CDR`, and `ConvMF` are excluded because the environment runs PyTorch without TensorFlow; `BiVAECF_CAP`, `VBPR`, `AMR`, and `VMF` consume the same 384-d `all-MiniLM-L6-v2` embeddings via `FeatureModality` / `ImageModality`.)*

---

## 1. Warm-Start Summary (`NDCG@10` / `Recall@10`)

### A. vs. Cornac Content-Aware Models & Content Baselines
| Dataset | `BiVAECF_CAP` | `VBPR` | `AMR` | `VMF` | `ContentRidge` | **`ContentVAE_hybrid`** | **`ContentVAE_content`** | Gain vs. Best Cornac Content |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CiteULike** (NDCG@10) | 0.1106 | 0.0965 | 0.0699 | 0.0300 | 0.0227 | **0.2536** | 0.0736 | **+129.3%** |
| **CiteULike** (Recall@10) | 0.1291 | 0.1122 | 0.0787 | 0.0395 | 0.0222 | **0.2925** | 0.0966 | **+126.6%** |
| **MovieLens 100K** (NDCG@10) | 0.2662 | 0.2046 | 0.2261 | 0.0545 | 0.0147 | **0.2989** | 0.1290 | **+12.3%** |
| **MovieLens 100K** (Recall@10) | 0.2153 | 0.1703 | 0.1841 | 0.0372 | 0.0126 | **0.2410** | 0.1298 | **+11.9%** |
| **MovieLens 1M** (NDCG@10) | 0.2367 | 0.2252 | 0.2450 | 0.0343 | 0.0614 | **0.3346** | 0.1979 | **+36.6%** |
| **MovieLens 1M** (Recall@10) | 0.1382 | 0.1303 | 0.1429 | 0.0165 | 0.0347 | **0.2003** | 0.1297 | **+40.2%** |
| **Amazon Clothing** (NDCG@10) | 0.0052 | 0.0748 | 0.0670 | 0.0464 | 0.1126 | 0.1206 | **0.1231** | **+64.6%** |
| **Amazon Clothing** (Recall@10) | 0.0110 | 0.1227 | 0.1076 | 0.0704 | 0.1751 | 0.1819 | **0.1907** | **+55.4%** |

### B. vs. Cornac Collaborative Filtering Models
| Dataset | `MostPop` | `BPR` | `ItemKNN` | `BiVAECF` | `VAECF` | `EASE` (500) | `EASE` (auto-λ) | **`ContentVAE_hybrid`** | **`ContentVAE_content`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CiteULike** (NDCG@10) | 0.0398 | 0.0775 | 0.1025 | 0.1079 | 0.1817 | 0.1908 | 0.2342 | **0.2536** | 0.0736 |
| **CiteULike** (Recall@10) | 0.0648 | 0.0947 | 0.1281 | 0.1261 | 0.2227 | 0.2272 | 0.2753 | **0.2925** | 0.0966 |
| **MovieLens 100K** (NDCG@10) | 0.1563 | 0.2624 | 0.0023 | 0.2611 | 0.2963 | 0.2859 | 0.2477 | **0.2989** | 0.1290 |
| **MovieLens 100K** (Recall@10) | 0.1177 | 0.2118 | 0.0013 | 0.2136 | **0.2492** | 0.2322 | 0.2087 | 0.2410 | 0.1298 |
| **MovieLens 1M** (NDCG@10) | 0.1566 | 0.2692 | 0.0032 | 0.2338 | 0.2934 | 0.2858 | 0.2749 | **0.3346** | 0.1979 |
| **MovieLens 1M** (Recall@10) | 0.0853 | 0.1491 | 0.0010 | 0.1363 | 0.1895 | 0.1755 | 0.1689 | **0.2003** | 0.1297 |
| **Amazon Clothing** (NDCG@10) | 0.0210 | 0.0218 | 0.0518 | 0.0086 | 0.0745 | 0.0992 | 0.0887 | 0.1206 | **0.1231** |
| **Amazon Clothing** (Recall@10) | 0.0369 | 0.0389 | 0.0922 | 0.0162 | 0.1088 | 0.1404 | 0.1334 | 0.1819 | **0.1907** |

---

## 2. Cold-Start Summary (20% Strictly Unseen Items)

Pure collaborative Cornac baselines (`MostPop`, `BPR`, `ItemKNN`, `BiVAECF`, `VAECF`, `EASEᴿ`) and warm-item-indexed `BiVAECF_CAP` / `VMF` cannot score unseen items. Among Cornac's built-in PyTorch content-aware models, `VBPR` and `AMR` natively score `total_items` from `ImageModality`.

| Dataset | `ContentCosine` | `ContentRidge` | `VBPR` | `AMR` | `ContentVAE_hybrid` | **`ContentVAE_content`** | Gain vs. Best Cornac (`AMR`) | Gain vs. `ContentRidge` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CiteULike** (NDCG@10) | 0.0129 | 0.0262 | 0.0081 | 0.0128 | 0.0222 | **0.0288** | **+125.0%** | **+9.9%** |
| **CiteULike** (Recall@10) | 0.0159 | 0.0264 | 0.0030 | 0.0103 | 0.0214 | **0.0289** | **+180.6%** | **+9.5%** |
| **MovieLens 100K** (NDCG@10) | 0.0088 | 0.0209 | 0.0022 | 0.0265 | 0.0343 | **0.0380** | **+43.4%** | **+81.8%** |
| **MovieLens 100K** (Recall@10) | 0.0072 | 0.0139 | 0.0007 | 0.0143 | **0.0209** | 0.0205 | **+46.2%** | **+47.5%** |
| **MovieLens 1M** (NDCG@10) | 0.0180 | 0.0807 | 0.0003 | 0.0380 | 0.0360 | **0.1022** | **+168.9%** | **+26.6%** |
| **MovieLens 1M** (Recall@10) | 0.0130 | 0.0407 | 0.0001 | 0.0175 | 0.0186 | **0.0466** | **+166.3%** | **+14.5%** |
| **Amazon Clothing** (NDCG@10) | 0.1007 | 0.1175 | 0.0301 | 0.0490 | 0.0812 | **0.1187** | **+142.2%** | **+1.0%** |
| **Amazon Clothing** (Recall@10) | 0.1606 | 0.1792 | 0.0620 | 0.0869 | 0.1646 | **0.1890** | **+117.5%** | **+5.5%** |

---

## 3. Per-Dataset Log Files

- CiteULike: [citeulike_warm.log](citeulike_warm.log) · [citeulike_cold.log](citeulike_cold.log)
- MovieLens 100K: [movielens_100k_warm.log](movielens_100k_warm.log) · [movielens_100k_cold.log](movielens_100k_cold.log)
- MovieLens 1M: [movielens_1m_warm.log](movielens_1m_warm.log) · [movielens_1m_cold.log](movielens_1m_cold.log)
- Amazon Clothing: [amazon_clothing_warm.log](amazon_clothing_warm.log) · [amazon_clothing_cold.log](amazon_clothing_cold.log)
- Machine-readable JSON: [all_datasets_summary.json](all_datasets_summary.json)

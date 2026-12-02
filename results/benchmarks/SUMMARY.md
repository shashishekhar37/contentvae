# Cross-Dataset Benchmark Results (`ContentVAE` vs. Cornac Models)

All 4 open-source datasets (documented in [benchmarks/README.md](../../benchmarks/README.md)) are evaluated with identical `ContentVAE` defaults (`latent_dim=200`, `hidden_dim=400`, `n_epochs=50`) against **collaborative** Cornac models (`MostPop`, `BPR`, `ItemKNN`, `BiVAECF`, `VAECF`, `EASEᴿ`), **content-aware** Cornac models (`BiVAECF_CAP`, `VBPR`, `AMR`, `VMF`) and linear content baselines (`ContentCosine`, `ContentRidge`).

## Protocol

- **Warm-start:** 80/20 `RatioSplit`.
- **Cold-start:** 20% of items held out of training entirely, with every test user ranked over **all** items (`exclude_unknowns=False`).
- **Seeds:** every configuration is repeated over 5 split seeds (`42, 1, 2, 3, 4`). Tables report **mean ± sample standard deviation**. Differences smaller than about one standard deviation should be read as ties.
- **Same input for every model:** all interactions are binarized to implicit feedback (`rating = 1`), which is also what `ContentVAE` uses internally.
- **`EASEᴿ`** is run with `posB=False` (no non-negativity clipping), the same form as the item–item branch inside `ContentVAE`, at `λ=500` and at the auto-λ rule `max(10, 1.5 × mean item degree)` that `ContentVAE` uses. Cornac's default `posB=True` clips weights and scores noticeably lower.
- **Ablation:** `ContentVAE_hybrid, VAE off` sets `vae_weight=0`, to measure how much the VAE contributes to the hybrid score.
- **VBPR/AMR, unseen-item ID factors zeroed:** cold-start variants in which the untrained, randomly initialized ID factors of unseen items are set to zero, so unseen items are scored from content only. This changes almost nothing, so the original models' cold-start scores are not explained by that noise.
- **† Rating-prediction models:** `ItemKNN` and `VMF` predict ratings rather than rank items. On 0/1 data they produce near-constant scores, so they are not meaningful top-N baselines here and are listed for completeness only.
- TensorFlow-only Cornac text models (`CVAE`, `CDL`, `CDR`, `ConvMF`) are excluded because the environment runs PyTorch only. Content-aware models consume the same 384-d `all-MiniLM-L6-v2` embeddings via `FeatureModality` / `ImageModality`.

Bold marks the best mean per column (the ablation row is excluded from ranking).

---

## 1. Key Findings

- **Warm-start vs. `EASEᴿ`:** with `EASEᴿ` configured fairly, `ContentVAE_hybrid` **ties** it on CiteULike-a (−0.3%) and MovieLens 1M (−0.2%) and **trails** it on MovieLens 100K (−5.4%).
- **Warm-start on sparse data:** on ultra-sparse **Amazon Clothing**, ContentVAE clearly wins (**+24.5%** over the best `EASEᴿ`), because content fills in for missing interactions.
- **Warm-start vs. other models:** ContentVAE beats every Cornac content-aware model (`BiVAECF_CAP`, `VBPR`, `AMR`, `VMF`) by **+14% to +124%**, and `VAECF` by **+2% to +59%**.
- **Where the warm-start gain comes from:** the VAE contributes **0.000–0.005 NDCG@10** (compare `ContentVAE_hybrid` with `ContentVAE_hybrid, VAE off`). Most of the hybrid's warm-start accuracy comes from its zero-diagonal item–item branch with the degree-scaled λ, which is the same model as `EASEᴿ (auto-λ)`.
- **Cold-start vs. `ContentRidge`:** `ContentVAE_content` gives the best mean NDCG@10 on all 4 datasets. The margin is clear on MovieLens 1M (+28.2%), borderline on CiteULike-a (+6.6%) and MovieLens 100K (+36.1%, high variance across seeds), and a tie on Amazon Clothing (+0.5%).
- **Cold-start vs. Cornac's models:** `ContentVAE_content` beats Cornac's `VBPR`/`AMR` by **+56% to +176%**.

---

## 2. Warm-Start (NDCG@10 mean ± std, Recall@10 mean)

| Model | CiteULike-a NDCG@10 | CiteULike-a Recall@10 | MovieLens 100K NDCG@10 | MovieLens 100K Recall@10 | MovieLens 1M NDCG@10 | MovieLens 1M Recall@10 | Amazon Clothing NDCG@10 | Amazon Clothing Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MostPop | 0.0388 ± 0.0008 | 0.0635 | 0.1583 ± 0.0035 | 0.1188 | 0.1560 ± 0.0008 | 0.0848 | 0.0229 ± 0.0023 | 0.0382 |
| BPR | 0.0783 ± 0.0018 | 0.0951 | 0.2602 ± 0.0036 | 0.2097 | 0.2685 ± 0.0010 | 0.1493 | 0.0232 ± 0.0027 | 0.0387 |
| ItemKNN† | 0.1032 ± 0.0013 | 0.1282 | 0.0318 ± 0.0011 | 0.0318 | 0.0084 ± 0.0008 | 0.0047 | 0.0652 ± 0.0041 | 0.1101 |
| BiVAECF | 0.1087 ± 0.0044 | 0.1270 | 0.2667 ± 0.0057 | 0.2179 | 0.2373 ± 0.0043 | 0.1377 | 0.0099 ± 0.0048 | 0.0169 |
| VAECF (Mult-VAE) | 0.1787 ± 0.0029 | 0.2184 | 0.2968 ± 0.0033 | 0.2509 | 0.2941 ± 0.0040 | 0.1874 | 0.0742 ± 0.0026 | 0.1132 |
| EASEᴿ (λ=500) | 0.1924 ± 0.0016 | 0.2284 | **0.3213 ± 0.0029** | **0.2605** | **0.3348 ± 0.0013** | 0.1980 | 0.0950 ± 0.0034 | 0.1372 |
| EASEᴿ (auto-λ) | **0.2510 ± 0.0016** | 0.2881 | 0.3073 ± 0.0031 | 0.2504 | 0.3296 ± 0.0013 | 0.1967 | 0.0948 ± 0.0039 | 0.1372 |
| BiVAECF_CAP | 0.1119 ± 0.0015 | 0.1316 | 0.2662 ± 0.0061 | 0.2191 | 0.2353 ± 0.0081 | 0.1361 | 0.0066 ± 0.0018 | 0.0124 |
| VBPR | 0.0939 ± 0.0023 | 0.1104 | 0.2058 ± 0.0048 | 0.1745 | 0.2215 ± 0.0023 | 0.1289 | 0.0704 ± 0.0045 | 0.1115 |
| AMR | 0.0689 ± 0.0018 | 0.0772 | 0.2240 ± 0.0061 | 0.1866 | 0.2481 ± 0.0041 | 0.1422 | 0.0685 ± 0.0032 | 0.1103 |
| VMF† | 0.0343 ± 0.0053 | 0.0476 | 0.0030 ± 0.0011 | 0.0024 | 0.0010 ± 0.0003 | 0.0004 | 0.0602 ± 0.0022 | 0.0890 |
| ContentRidge (α=10) | 0.0226 ± 0.0005 | 0.0221 | 0.0159 ± 0.0014 | 0.0119 | 0.0627 ± 0.0012 | 0.0349 | 0.1073 ± 0.0059 | 0.1693 |
| **ContentVAE_hybrid (Ours)** | 0.2502 ± 0.0025 | **0.2884** | 0.3039 ± 0.0031 | 0.2505 | 0.3340 ± 0.0014 | **0.1988** | 0.1177 ± 0.0050 | 0.1809 |
| ContentVAE_hybrid, VAE off (ablation) | 0.2502 ± 0.0021 | 0.2870 | 0.2994 ± 0.0036 | 0.2457 | 0.3314 ± 0.0013 | 0.1974 | 0.1155 ± 0.0041 | 0.1779 |
| **ContentVAE_content (Ours)** | 0.0749 ± 0.0025 | 0.0962 | 0.1242 ± 0.0064 | 0.1220 | 0.1961 ± 0.0029 | 0.1275 | **0.1183 ± 0.0050** | **0.1896** |

---

## 3. Cold-Start, 20% Strictly Unseen Items (NDCG@10 mean ± std, Recall@10 mean)

Pure collaborative models and warm-item-indexed `BiVAECF_CAP` / `VMF` cannot score unseen items.

| Model | CiteULike-a NDCG@10 | CiteULike-a Recall@10 | MovieLens 100K NDCG@10 | MovieLens 100K Recall@10 | MovieLens 1M NDCG@10 | MovieLens 1M Recall@10 | Amazon Clothing NDCG@10 | Amazon Clothing Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ContentCosine | 0.0138 ± 0.0022 | 0.0162 | 0.0146 ± 0.0141 | 0.0124 | 0.0164 ± 0.0043 | 0.0104 | 0.0995 ± 0.0067 | 0.1537 |
| ContentRidge (α=10) | 0.0271 ± 0.0022 | 0.0272 | 0.0194 ± 0.0047 | 0.0157 | 0.0784 ± 0.0065 | 0.0404 | 0.1151 ± 0.0056 | 0.1813 |
| VBPR | 0.0083 ± 0.0007 | 0.0031 | 0.0023 ± 0.0005 | 0.0007 | 0.0007 ± 0.0002 | 0.0004 | 0.0343 ± 0.0037 | 0.0680 |
| AMR | 0.0151 ± 0.0018 | 0.0122 | 0.0166 ± 0.0063 | 0.0099 | 0.0356 ± 0.0060 | 0.0153 | 0.0523 ± 0.0031 | 0.0928 |
| VBPR, unseen-item ID factors zeroed | 0.0083 ± 0.0006 | 0.0031 | 0.0025 ± 0.0004 | 0.0007 | 0.0006 ± 0.0001 | 0.0002 | 0.0361 ± 0.0046 | 0.0696 |
| AMR, unseen-item ID factors zeroed | 0.0151 ± 0.0015 | 0.0121 | 0.0169 ± 0.0043 | 0.0102 | 0.0364 ± 0.0055 | 0.0156 | 0.0524 ± 0.0035 | 0.0932 |
| **ContentVAE_hybrid (Ours)** | 0.0218 ± 0.0006 | 0.0202 | 0.0262 ± 0.0048 | **0.0174** | 0.0393 ± 0.0040 | 0.0202 | 0.0816 ± 0.0037 | 0.1638 |
| **ContentVAE_content (Ours)** | **0.0289 ± 0.0012** | **0.0285** | **0.0264 ± 0.0078** | 0.0159 | **0.1005 ± 0.0119** | **0.0460** | **0.1157 ± 0.0072** | **0.1854** |

---

## 4. Files

- Per-dataset tables (mean ± std, all metrics and run times): `<dataset>_warm.log`, `<dataset>_cold.log`
- Machine-readable means, standard deviations and per-seed values: [all_datasets_summary.json](all_datasets_summary.json)
- Raw results per dataset and seed: [runs/](runs/)
- Reproduce: `python benchmarks/run_all_benchmarks.py` (all datasets, 5 seeds). Run times in the logs come from 5 seeds running in parallel on one machine, so they are useful only for relative comparison.

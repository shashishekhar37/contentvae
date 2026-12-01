# ContentVAE — Cornac Pull Request

## Summary
Adds **ContentVAE**, a whitened residual content-aware Mult-VAE that scores both warm and previously unseen (cold-start) items.

- ZCA/ridge item feature whitening fitted strictly on training items (zero cold-item leakage)
- Dual-stream user encoder (collaborative interactions + content profile) with KL annealing
- Residual content tower with cosine-scaled decoder and zero-initialized collaborative ID residual
- Adaptive zero-diagonal collaborative-content linear bridge calibrated across warm and cold items
- Content-only mode via `item_dropout=1.0`
- Accepts Cornac `item_feature` modality and scores unseen items from content alone

## Open-Source Datasets & Reproducibility
All 4 benchmark datasets are publicly available, open-source datasets distributed via Cornac and their original research repositories (`all-MiniLM-L6-v2` embeddings). Full dataset URLs, licenses, academic references, and reproduction scripts are in [benchmarks/README.md](../benchmarks/README.md):
- `benchmarks/prepare_datasets.py` — downloads and encodes all 4 datasets into `benchmarks/data/`
- `benchmarks/run_all_benchmarks.py` — reproduces all warm- and cold-start results into `results/benchmarks/`

## Cross-Dataset Benchmark Results (`NDCG@10`)

Evaluated with identical `ContentVAE` defaults (`seed=42`, `latent_dim=200`, `hidden_dim=400`, `n_epochs=50`). Full tables and logs are in [results/benchmarks/SUMMARY.md](../results/benchmarks/SUMMARY.md).

### Warm-Start (80/20 `RatioSplit`)

| Dataset | `BiVAECF_CAP` | `VBPR` | `AMR` | `VAECF` | `EASEᴿ` (500) | `EASEᴿ` (auto-λ) | `ContentRidge` | **`ContentVAE_hybrid`** | **`ContentVAE_content`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CiteULike-a** | 0.1106 | 0.0965 | 0.0699 | 0.1817 | 0.1908 | 0.2342 | 0.0227 | **0.2536** | 0.0736 |
| **MovieLens 100K** | 0.2662 | 0.2046 | 0.2261 | 0.2963 | 0.2859 | 0.2477 | 0.0147 | **0.2989** | 0.1290 |
| **MovieLens 1M** | 0.2367 | 0.2252 | 0.2450 | 0.2934 | 0.2858 | 0.2749 | 0.0614 | **0.3346** | 0.1979 |
| **Amazon Clothing** | 0.0052 | 0.0748 | 0.0670 | 0.0745 | 0.0992 | 0.0887 | 0.1126 | 0.1206 | **0.1231** |

### Cold-Start (20% Strictly Unseen Items, All-Item Ranking)

| Dataset | `ContentCosine` | `ContentRidge` | `VBPR` | `AMR` | `ContentVAE_hybrid` | **`ContentVAE_content`** |
|---|---:|---:|---:|---:|---:|---:|
| **CiteULike-a** | 0.0129 | 0.0262 | 0.0081 | 0.0128 | 0.0222 | **0.0288** |
| **MovieLens 100K** | 0.0088 | 0.0209 | 0.0022 | 0.0265 | 0.0343 | **0.0380** |
| **MovieLens 1M** | 0.0180 | 0.0807 | 0.0003 | 0.0380 | 0.0360 | **0.1022** |
| **Amazon Clothing** | 0.1007 | 0.1175 | 0.0301 | 0.0490 | 0.0812 | **0.1187** |

## Files to add
```
cornac/models/contentvae/
├── __init__.py
├── recom_contentvae.py      # ContentVAE class (this file)
└── contentvae.py            # network (optional split)
examples/contentvae_citeulike.py
```

## Integration steps
1. Copy `src/contentvae/model.py` into `cornac/models/contentvae/recom_contentvae.py` and `src/contentvae/network.py` into `cornac/models/contentvae/contentvae.py`
2. Add to `cornac/models/__init__.py`:
   ```python
   from .contentvae.recom_contentvae import ContentVAE
   ```
3. Add a row to the models table in `README.md`
4. Include `examples/citeulike_benchmark.py` as `examples/contentvae_citeulike.py`
5. Link the preprint ([paper/contentvae_preprint.pdf](../paper/contentvae_preprint.pdf))

## Recommended defaults
```python
# Hybrid mode (best warm-start + strong cold-start)
ContentVAE(
    name="ContentVAE_hybrid",
    item_dropout=0.3,
    latent_dim=200,
    hidden_dim=400,
    n_epochs=50,
)

# Content-only mode (best cold-start and ultra-sparse regimes)
ContentVAE(
    name="ContentVAE_content_only",
    item_dropout=1.0,
    vae_weight=0.5,
    latent_dim=200,
    hidden_dim=400,
    n_epochs=50,
)
```

## License
Apache-2.0

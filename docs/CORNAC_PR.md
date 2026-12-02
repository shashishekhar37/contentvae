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

Evaluated with identical `ContentVAE` defaults (`latent_dim=200`, `hidden_dim=400`, `n_epochs=50`). Values are mean ± std over 5 split seeds. All models receive the same binarized implicit feedback, and `EASEᴿ` runs with `posB=False`. Full tables, protocol and logs are in [results/benchmarks/SUMMARY.md](../results/benchmarks/SUMMARY.md).

**Summary for reviewers:**
- **Warm-start:** on par with a properly configured `EASEᴿ` on CiteULike-a and MovieLens 1M, below it on MovieLens 100K, and clearly above it on ultra-sparse Amazon Clothing (+24.5%). Above every Cornac content-aware model on all four datasets. The VAE component adds 0.000–0.005 NDCG@10 over the model's linear item–item branch.
- **Cold-start:** `ContentVAE_content` has the best mean NDCG@10 on all four datasets: +56% to +176% over `VBPR`/`AMR`, and +0.5% to +36% over a content-ridge baseline.

The main value for Cornac is a single model that scores warm and strictly unseen items on one calibrated scale, with no TensorFlow dependency.

### Warm-Start (80/20 `RatioSplit`)

| Model | CiteULike-a | MovieLens 100K | MovieLens 1M | Amazon Clothing |
|---|---:|---:|---:|---:|
| VAECF (Mult-VAE) | 0.1787 ± 0.0029 | 0.2968 ± 0.0033 | 0.2941 ± 0.0040 | 0.0742 ± 0.0026 |
| EASEᴿ (λ=500) | 0.1924 ± 0.0016 | **0.3213 ± 0.0029** | **0.3348 ± 0.0013** | 0.0950 ± 0.0034 |
| EASEᴿ (auto-λ) | **0.2510 ± 0.0016** | 0.3073 ± 0.0031 | 0.3296 ± 0.0013 | 0.0948 ± 0.0039 |
| BiVAECF_CAP | 0.1119 ± 0.0015 | 0.2662 ± 0.0061 | 0.2353 ± 0.0081 | 0.0066 ± 0.0018 |
| VBPR | 0.0939 ± 0.0023 | 0.2058 ± 0.0048 | 0.2215 ± 0.0023 | 0.0704 ± 0.0045 |
| AMR | 0.0689 ± 0.0018 | 0.2240 ± 0.0061 | 0.2481 ± 0.0041 | 0.0685 ± 0.0032 |
| ContentRidge (α=10) | 0.0226 ± 0.0005 | 0.0159 ± 0.0014 | 0.0627 ± 0.0012 | 0.1073 ± 0.0059 |
| ContentVAE_hybrid (Ours) | 0.2502 ± 0.0025 | 0.3039 ± 0.0031 | 0.3340 ± 0.0014 | 0.1177 ± 0.0050 |
| ContentVAE_hybrid, VAE off (ablation) | 0.2502 ± 0.0021 | 0.2994 ± 0.0036 | 0.3314 ± 0.0013 | 0.1155 ± 0.0041 |
| ContentVAE_content (Ours) | 0.0749 ± 0.0025 | 0.1242 ± 0.0064 | 0.1961 ± 0.0029 | **0.1183 ± 0.0050** |

### Cold-Start (20% Strictly Unseen Items, All-Item Ranking)

| Model | CiteULike-a | MovieLens 100K | MovieLens 1M | Amazon Clothing |
|---|---:|---:|---:|---:|
| ContentCosine | 0.0138 ± 0.0022 | 0.0146 ± 0.0141 | 0.0164 ± 0.0043 | 0.0995 ± 0.0067 |
| ContentRidge (α=10) | 0.0271 ± 0.0022 | 0.0194 ± 0.0047 | 0.0784 ± 0.0065 | 0.1151 ± 0.0056 |
| VBPR | 0.0083 ± 0.0007 | 0.0023 ± 0.0005 | 0.0007 ± 0.0002 | 0.0343 ± 0.0037 |
| AMR | 0.0151 ± 0.0018 | 0.0166 ± 0.0063 | 0.0356 ± 0.0060 | 0.0523 ± 0.0031 |
| ContentVAE_hybrid (Ours) | 0.0218 ± 0.0006 | 0.0262 ± 0.0048 | 0.0393 ± 0.0040 | 0.0816 ± 0.0037 |
| ContentVAE_content (Ours) | **0.0289 ± 0.0012** | **0.0264 ± 0.0078** | **0.1005 ± 0.0119** | **0.1157 ± 0.0072** |

## Files to add
```
cornac/models/contentvae/
├── __init__.py              # empty, or a module docstring
├── recom_contentvae.py      # ContentVAE recommender (from src/contentvae/model.py)
├── contentvae.py            # PyTorch network + whitening (from src/contentvae/network.py)
└── requirements.txt         # torch>=2.0 (from src/contentvae/requirements.txt)
tests/cornac/models/test_contentvae.py
examples/contentvae_citeulike.py
```

## Integration steps
1. Copy `src/contentvae/model.py` to `cornac/models/contentvae/recom_contentvae.py` and `src/contentvae/network.py` to `cornac/models/contentvae/contentvae.py`.
2. In `recom_contentvae.py`, change the lazy import inside `fit()` from `from .network import ...` to `from .contentvae import ContentVAENet, whiten_features`. Switch the two top-level imports to Cornac's relative style: `from ..recommender import Recommender` and `from ...exception import ScoreException`.
3. Copy `src/contentvae/requirements.txt` to `cornac/models/contentvae/requirements.txt`.
4. Add to `cornac/models/__init__.py`:
   ```python
   from .contentvae import ContentVAE
   ```
   and make `cornac/models/contentvae/__init__.py` export it: `from .recom_contentvae import ContentVAE`.
   PyTorch is imported only inside `fit()`, as in Cornac's `VAECF`, so `import cornac` keeps working without torch. The test `test_import_does_not_require_torch` checks this.
5. Port `tests/test_contentvae.py` to `tests/cornac/models/test_contentvae.py`, replacing `from contentvae import ContentVAE` with `from cornac.models import ContentVAE` and the `whiten_features` import with `from cornac.models.contentvae.contentvae import whiten_features`. Update the subprocess import check to `import cornac; cornac.models.ContentVAE()`.
6. Include `examples/citeulike_benchmark.py` as `examples/contentvae_citeulike.py`, and list it in `examples/README.md`.
7. Add a row to the models table in Cornac's `README.md`, and link the preprint ([paper/contentvae_preprint.pdf](../paper/contentvae_preprint.pdf)).

## Known review points
- `fit()` converts the user–item matrix to a dense array. This is fine for the catalogs benchmarked here (up to ~3.6K items), but large catalogs would need sparse input.
- The model's warm-start accuracy comes mostly from its built-in item–item (EASE-style) branch, as the ablation in the benchmark results shows; reviewers comparing it with `EASE(posB=False)` will see similar warm-start numbers on dense datasets.

## Recommended defaults
```python
# Hybrid mode (warm-start on par with tuned EASE, better on sparse data; scores cold items too)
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

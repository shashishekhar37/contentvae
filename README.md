# ContentVAE

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Framework](https://img.shields.io/badge/Cornac-compatible-orange.svg)](https://github.com/PreferredAI/cornac)

**ContentVAE** is a whitened residual content-aware variational autoencoder (Mult-VAE) for implicit-feedback top-N recommendation that natively scores both **warm-start** and **strictly unseen (cold-start)** items using dense item content embeddings. It implements the [Cornac](https://github.com/PreferredAI/cornac) `Recommender` interface and accepts Cornac's `FeatureModality`.

- **Preprint:** [paper/contentvae_preprint.pdf](paper/contentvae_preprint.pdf) *(Shashishekhar Ramagundam & Niharika Karne)*
- **Industry Use Cases & Production Playbook:** [docs/USE_CASES.md](docs/USE_CASES.md)
- **Cornac Upstream PR Guide:** [docs/CORNAC_PR.md](docs/CORNAC_PR.md)
- **Full Benchmark Results & Logs:** [results/benchmarks/SUMMARY.md](results/benchmarks/SUMMARY.md)

---

## Architecture

<p align="center">
  <img src="paper/figures/architecture.png" alt="ContentVAE Architecture Diagram" width="100%">
</p>

ContentVAE combines three tightly integrated stages:

1. **Dual-Stream User Encoder (`src/contentvae/network.py`):** L2-normalizes and drops user interaction history (`input_dropout=0.5`), fuses it with the user's normalized whitened content profile, and encodes variational latent parameters $(\boldsymbol{\mu}_u, \log\boldsymbol{\sigma}_u^2)$ trained with linear KL annealing (`beta=0.2`).
2. **Leak-Free ZCA Whitening & Residual Item Decoder (`src/contentvae/network.py`):** Fits ZCA/ridge whitening strictly on training items (`features[:num_items]`, zero cold-item leakage), passes all items through a `Linear → LayerNorm → GELU → Dropout → Linear + Skip` residual content tower, adds zero-initialized Bernoulli-masked collaborative item residuals (`item_dropout`), and scores via a learnable-temperature cosine-scaled multinomial decoder.
3. **Calibrated Collaborative-Content Linear Bridge (`src/contentvae/model.py`):** Combines an inductive leave-one-out whitened content-ridge branch with an adaptive zero-diagonal collaborative branch ($\lambda = \max(10, 1.5 \cdot \text{mean item degree})$), z-score calibrated across warm and unseen cold items.

### Operating Modes
- **Hybrid Mode (`item_dropout=0.3`, `vae_weight=0.30`, `content_weight=0.25`):** Warm-start accuracy on par with a well-tuned `EASEᴿ` on dense catalogs, clearly better on sparse catalogs, plus unified scoring of warm and cold items in one model.
- **Content-Only Mode (`item_dropout=1.0`, `vae_weight=0.50`):** Disables collaborative ID residuals and $\mathbf{B}_{\text{cf}}$ — strongest for strictly cold-start items and ultra-sparse catalogs.

---

## How to Run This Project

### Prerequisites
- **Python 3.10+** (tested on Python 3.12, macOS / Linux)
- `git` (optional, for cloning)
- Internet access is only required the **first time** you download datasets via `prepare_datasets.py` or `examples/citeulike_benchmark.py` (the datasets and `all-MiniLM-L6-v2` weights are cached locally afterward).

### 1. Clone & Install

```bash
git clone https://github.com/shashishekhar37/contentvae.git
cd contentvae

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install ContentVAE in editable mode
pip install -e .

# Install optional benchmark/example dependencies (sentence-transformers)
pip install -e ".[benchmarks]"
```

*(Alternatively, install all dependencies directly via `pip install -r requirements.txt`.)*

### 2. Run Unit Tests (Quick Sanity Check — <1s)

Verify installation, warm/cold scoring, zero-leakage whitening, single-item vs. all-item score parity, seed determinism, and that importing the package does not require PyTorch:

```bash
python -m unittest discover -s tests -v
```

Expected output: `Ran 6 tests in ~1s — OK`.

### 3. Run the Standalone CiteULike Example (~1 min)

Downloads CiteULike-a via Cornac, encodes paper titles & abstracts with `all-MiniLM-L6-v2`, and runs both warm-start (`VAECF`, `EASEᴿ`, `ContentVAE`) and cold-start (20% unseen items) evaluations:

```bash
python examples/citeulike_benchmark.py
```

### 4. Reproduce the Full 4-Dataset Benchmark Suite

Runs **15 warm-start configurations** (Cornac's collaborative and content-aware baselines `BiVAECF_CAP`, `VBPR`, `AMR`, `VMF`, `VAECF`, `EASEᴿ`, plus a no-VAE ablation) and **8 cold-start configurations** across **CiteULike-a**, **MovieLens 100K**, **MovieLens 1M**, and **Amazon Clothing**, each repeated over 5 split seeds:

```bash
# Step 4a: Download and encode all 4 open-source datasets into benchmarks/data/*.npz
python benchmarks/prepare_datasets.py

# Step 4b: Run all warm-start and cold-start benchmarks over 5 seeds (~15–20 min per seed on CPU)
python benchmarks/run_all_benchmarks.py

# Optional: a single seed or dataset, or seeds run in parallel then aggregated
python benchmarks/run_all_benchmarks.py --seeds 42 --datasets citeulike
python benchmarks/run_all_benchmarks.py --aggregate-only

# Rebuild the paper figure from the results JSON
python paper/figures/make_benchmark_figure.py
```

Outputs are written to:
- Per-dataset tables: `results/benchmarks/<dataset>_{warm,cold}.log`
- Machine-readable JSON: `results/benchmarks/all_datasets_summary.json`
- Aggregated summary: [results/benchmarks/SUMMARY.md](results/benchmarks/SUMMARY.md)

*(Tip: On macOS/Linux, if matplotlib prints a cache directory warning, prefix commands with `MPLCONFIGDIR=/tmp/mpl`.)*

### 5. Use `ContentVAE` on Your Own Dataset

#### Warm-Start (`RatioSplit`)

```python
import cornac
from cornac.data import FeatureModality
from cornac.eval_methods import RatioSplit
from cornac.metrics import NDCG, Recall
from contentvae import ContentVAE

# triples: list of (user_id, item_id, rating)
# item_embeddings: np.ndarray of shape (num_items, feature_dim), float32
# item_ids: list of item IDs aligned with rows of item_embeddings
rs = RatioSplit(
    data=triples,
    test_size=0.2,
    seed=42,
    item_feature=FeatureModality(features=item_embeddings, ids=item_ids),
)

models = [
    ContentVAE(name="ContentVAE_hybrid", item_dropout=0.3, seed=42),
    ContentVAE(name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, seed=42),
]

cornac.Experiment(
    eval_method=rs,
    models=models,
    metrics=[NDCG(k=10), Recall(k=10)],
).run()
```

#### Strict Cold-Start (Unseen Items, All-Item Ranking)

```python
from cornac.eval_methods import BaseMethod

cold_eval = BaseMethod.from_splits(
    train_data=train_triples,   # interactions excluding held-out cold items
    test_data=test_triples,     # interactions on strictly unseen cold items
    exclude_unknowns=False,     # rank unseen items against the full catalog
    item_feature=FeatureModality(features=item_embeddings, ids=item_ids),
)

model = ContentVAE(name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, seed=42)
cornac.Experiment(
    eval_method=cold_eval,
    models=[model],
    metrics=[NDCG(k=10), Recall(k=10)],
).run()
```

### 6. Key Hyperparameters

| Parameter | Default | Description |
|---|---:|---|
| `item_dropout` | `0.3` | Probability of masking collaborative item residuals during training (`0.3` = hybrid, `1.0` = content-only) |
| `latent_dim` | `200` | Latent dimension $d$ of user and item representations |
| `hidden_dim` | `400` | Hidden width $H$ of the dual-stream user encoder |
| `content_hidden` | `256` | Hidden width of the residual content tower |
| `n_epochs` | `50` | Training epochs (AdamW + CosineAnnealingLR) |
| `batch_size` | `256` | Users per mini-batch |
| `beta` | `0.2` | Final KL weight (linearly annealed over the first 50% of steps) |
| `whiten_alpha` | `10.0` | Ridge regularization $\alpha$ for leak-free ZCA whitening |
| `use_bridge` | `True` | Enable calibrated collaborative-content linear bridge |
| `collab_lamb` | `None` | Ridge $\lambda$ for $\mathbf{B}_{\text{cf}}$ (`None` auto-scales to `max(10.0, 1.5 * mean_item_degree)`) |
| `vae_weight` | `0.30` | Weight on standardized Mult-VAE score (`0.50` recommended when `item_dropout=1.0`) |
| `content_weight` | `0.25` | Weight on standardized content-ridge branch in hybrid mode |
| `device` | `"cpu"` | PyTorch device (`"cpu"`, `"cuda"`, or `"mps"`) |

### 7. Rebuild the Preprint PDF (Optional)

```bash
# Option A: Render from HTML (macOS with Google Chrome)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$(pwd)/paper/contentvae_preprint.pdf" \
  "file://$(pwd)/paper/contentvae_preprint.html"

# Option B: Compile LaTeX source (requires TeX Live / MacTeX)
pdflatex -output-directory=paper paper/contentvae_preprint.tex
```

---

## Benchmark Summary (`NDCG@10`)

<p align="center">
  <img src="paper/figures/benchmark_comparison.png" alt="Cross-Dataset Benchmark Comparison" width="100%">
</p>

Evaluated across 4 open-source datasets (`all-MiniLM-L6-v2` 384-d item embeddings) with identical defaults (`latent_dim=200`, `hidden_dim=400`, `n_epochs=50`). Values are **mean ± std NDCG@10 over 5 split seeds**. All models receive the same binarized implicit feedback, and `EASEᴿ` runs without non-negativity clipping (`posB=False`). Full metrics, protocol details and raw logs are in [results/benchmarks/SUMMARY.md](results/benchmarks/SUMMARY.md).

**In short:**
- **Warm-start:** ContentVAE ties a properly configured `EASEᴿ` on CiteULike-a and MovieLens 1M, trails it on MovieLens 100K, and beats it clearly (+24.5%) on ultra-sparse Amazon Clothing. It beats every Cornac content-aware model on all four datasets.
- **Where the gain comes from:** most of the warm-start accuracy comes from ContentVAE's item–item linear branch; the VAE adds 0.000–0.005 NDCG@10.
- **Cold-start:** `ContentVAE_content` has the best mean NDCG@10 on all four datasets. It beats Cornac's `VBPR`/`AMR` by +56% to +176%, and `ContentRidge` by +0.5% to +36% (clear on MovieLens 1M; within noise on Amazon Clothing).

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

---

## Repository Structure

```text
contentvae/
├── src/
│   └── contentvae/
│       ├── __init__.py          # Public exports (ContentVAE; network classes loaded lazily)
│       ├── model.py             # Cornac-compatible ContentVAE recommender
│       ├── network.py           # Whitening, ResidualContentTower, and ContentVAENet
│       └── requirements.txt     # Model dependency (torch), mirrors Cornac's per-model requirements
├── examples/
│   └── citeulike_benchmark.py   # End-to-end CiteULike warm- & cold-start example
├── benchmarks/
│   ├── README.md                # Open-source datasets, licenses, & reproduction guide
│   ├── datasets_manifest.json   # Machine-readable dataset metadata
│   ├── prepare_datasets.py      # Downloads & encodes all 4 benchmark datasets
│   └── run_all_benchmarks.py    # Runs warm- & cold-start benchmarks across all 4 datasets and 5 seeds
├── results/
│   ├── README.md                # Index of benchmark & ablation logs
│   ├── benchmarks/              # Cross-dataset summary, JSON, per-dataset logs, and per-seed runs/
│   └── ablations/               # Development & ablation study logs
├── tests/
│   └── test_contentvae.py       # Unit tests (warm, cold, content-only, score parity, determinism, torch-free import)
├── docs/
│   ├── CORNAC_PR.md             # Cornac upstream PR summary & integration guide
│   └── USE_CASES.md             # Cross-industry use cases & production playbook
├── paper/
│   ├── contentvae_preprint.pdf  # Rendered research preprint
│   ├── contentvae_preprint.html # Printable HTML source
│   ├── contentvae_preprint.tex  # arXiv-ready LaTeX source
│   └── figures/                 # Architecture & benchmark charts (make_benchmark_figure.py rebuilds the latter)
├── .github/workflows/ci.yml     # Automated GitHub Actions unit tests
├── CITATION.cff                 # Citation metadata (GitHub "Cite this repository")
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Rust recommender core

`rust/recore` loads the filtered interaction list and reproduces Cornac's seeded 80/20 `RatioSplit` (`numpy.random.RandomState`). MostPop and EASE (`posB=False`, λ = 500 and the benchmark's auto λ) then score NDCG@10 and Recall@10 with Cornac's metric formulas. EASE builds `XᵀX` from each user's item list, so the user-item matrix stays sparse, and inverts `XᵀX + λI` with LAPACK. The crate links `liblapack.so.3` and `libblas.so.3`.

```bash
python benchmarks/export_interactions.py
cargo run --manifest-path rust/Cargo.toml --release --bin recore-mostpop -- \
  --check --data-dir benchmarks/data --runs results/benchmarks/runs
cargo run --manifest-path rust/Cargo.toml --release --bin recore-ease -- \
  --check --data-dir benchmarks/data --runs results/benchmarks/runs
```

`export_interactions.py` uses `benchmarks/data/<name>.npz` when that cache already exists, and otherwise rebuilds the same text join and core filter as `prepare_datasets.py` without encoding embeddings. A checker passes when every seed is within 0.0005 of the published warm-start NDCG@10. MostPop ties break toward the lower item index; Cornac uses `np.argpartition`, which moves one CiteULike seed by 0.0001. A fresh Cornac 3.3.1 run on MovieLens 100K MostPop itself sits about 0.0003 below the published per-seed values. EASE matches all 30 published checks (λ = 500 and the computed auto λ of 33.7, 66.4, and 246.8, five seeds, three datasets). The largest gap to the published four-decimal NDCG@10 is 0.00005.

Unit tests for the generator, the split, the MostPop fixture, and the EASE weight matrix do not need the datasets:

```bash
cargo test --manifest-path rust/Cargo.toml
```

## Citation

If you use **ContentVAE** in your research or production systems, please cite the preprint below (also available via GitHub's **Cite this repository** button, from [CITATION.cff](CITATION.cff)):

```bibtex
@misc{ramagundam2026contentvae,
  title        = {ContentVAE: Whitened Residual Content-Aware Variational Autoencoder for Warm-Start and Cold-Start Top-N Recommendation},
  author       = {Ramagundam, Shashishekhar and Karne, Niharika},
  year         = {2026},
  howpublished = {\url{https://github.com/shashishekhar37/contentvae}},
  note         = {Preprint}
}
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).

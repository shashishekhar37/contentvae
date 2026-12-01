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
- **Hybrid Mode (`item_dropout=0.3`, `vae_weight=0.30`, `content_weight=0.25`):** Best warm-start ranking across dense and moderately sparse catalogs plus unified cold-item scoring.
- **Content-Only Mode (`item_dropout=1.0`, `vae_weight=0.50`):** Disables collaborative ID residuals and $\mathbf{B}_{\text{cf}}$ — strongest for strictly cold-start items, ultra-sparse catalogs, and large catalogs (>50K items).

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

Verify installation, warm/cold scoring, zero-leakage whitening, single-item vs. all-item score parity, and seed determinism:

```bash
python -m unittest discover -s tests -v
```

Expected output: `Ran 5 tests in ~0.7s — OK`.

### 3. Run the Standalone CiteULike Example (~1 min)

Downloads CiteULike-a via Cornac, encodes paper titles & abstracts with `all-MiniLM-L6-v2`, and runs both warm-start (`VAECF`, `EASEᴿ`, `ContentVAE`) and cold-start (20% unseen items) evaluations:

```bash
python examples/citeulike_benchmark.py
```

### 4. Reproduce the Full 4-Dataset Benchmark Suite

Runs all **14 warm-start models** (including Cornac's collaborative and content-aware baselines `BiVAECF_CAP`, `VBPR`, `AMR`, `VMF`, `VAECF`, `EASEᴿ`) and **6 cold-start models** across **CiteULike-a**, **MovieLens 100K**, **MovieLens 1M**, and **Amazon Clothing**:

```bash
# Step 4a: Download and encode all 4 open-source datasets into benchmarks/data/*.npz
python benchmarks/prepare_datasets.py

# Step 4b: Run all warm-start and cold-start benchmarks (~15–20 min on CPU)
python benchmarks/run_all_benchmarks.py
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

Evaluated across 4 open-source datasets (`all-MiniLM-L6-v2` 384-d item embeddings) with identical defaults (`seed=42`, `latent_dim=200`, `hidden_dim=400`, `n_epochs=50`). Full metrics (`NDCG@10/20`, `Recall@10/20`, runtimes) and raw logs are in [results/benchmarks/SUMMARY.md](results/benchmarks/SUMMARY.md).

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

---

## Repository Structure

```text
contentvae/
├── src/
│   └── contentvae/
│       ├── __init__.py          # Public exports (ContentVAE, ContentVAENet, ResidualContentTower)
│       ├── model.py             # Cornac-compatible ContentVAE recommender
│       └── network.py           # Whitening, ResidualContentTower, and ContentVAENet
├── examples/
│   └── citeulike_benchmark.py   # End-to-end CiteULike warm- & cold-start example
├── benchmarks/
│   ├── README.md                # Open-source datasets, licenses, & reproduction guide
│   ├── datasets_manifest.json   # Machine-readable dataset metadata
│   ├── prepare_datasets.py      # Downloads & encodes all 4 benchmark datasets
│   └── run_all_benchmarks.py    # Runs warm- & cold-start benchmarks across all 4 datasets
├── results/
│   ├── README.md                # Index of benchmark & ablation logs
│   ├── benchmarks/              # Cross-dataset summary, JSON, and per-dataset logs
│   └── ablations/               # Development & ablation study logs
├── tests/
│   └── test_contentvae.py       # Unit tests (warm, cold, content-only, score parity, determinism)
├── docs/
│   ├── CORNAC_PR.md             # Cornac upstream PR summary & integration guide
│   └── USE_CASES.md             # Cross-industry use cases & production playbook
├── paper/
│   ├── contentvae_preprint.pdf  # Rendered research preprint
│   ├── contentvae_preprint.html # Printable HTML source
│   ├── contentvae_preprint.tex  # arXiv-ready LaTeX source
│   └── figures/                 # Vector SVG & high-DPI PNG architecture and benchmark charts
├── .github/workflows/ci.yml     # Automated GitHub Actions unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Citation

If you use **ContentVAE** in your research or production systems, please cite:

```bibtex
@article{ramagundam2026contentvae,
  title   = {ContentVAE: Whitened Residual Content-Aware Variational Autoencoder for Warm-Start and Cold-Start Top-N Recommendation},
  author  = {Ramagundam, Shashishekhar and Karne, Niharika},
  year    = {2026},
  note    = {Preprint}
}
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).

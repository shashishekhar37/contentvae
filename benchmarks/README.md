# Open-Source Benchmark Datasets & Resources

All datasets used to benchmark **ContentVAE** are **publicly available, open-source academic datasets** distributed via [Cornac](https://github.com/PreferredAI/cornac) (`Apache-2.0`) and their original research repositories. Item text embeddings are generated with the open-source Sentence-Transformers model [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`Apache-2.0`).

## Dataset Summary

| Dataset | Domain | Users | Items | Interactions | Density | Content Modality | Processed Cache |
|---|---|---:|---:|---:|---:|---|---|
| **CiteULike-a** | Academic Papers | 5,551 | 3,609 | 101,237 | 0.505% | Title + Abstract (`384-d` MiniLM) | `data/citeulike.npz` |
| **MovieLens 100K** | Movies (Dense) | 938 | 940 | 52,003 | 5.898% | IMDb Plot Synopses (`384-d` MiniLM) | `data/movielens_100k.npz` |
| **MovieLens 1M** | Movies (Large-Scale) | 6,034 | 2,766 | 568,892 | 3.409% | IMDb Plot Synopses (`384-d` MiniLM) | `data/movielens_1m.npz` |
| **Amazon Clothing** | E-Commerce (Ultra-Sparse) | 4,295 | 3,039 | 12,277 | 0.094% | Product Descriptions (`384-d` MiniLM) | `data/amazon_clothing.npz` |

Machine-readable metadata is stored in [datasets_manifest.json](datasets_manifest.json).

---

## Sources, Licenses & References

### 1. CiteULike-a (`citeulike`)
- **Open-Source Availability:** Publicly distributed via Cornac (`cornac.datasets.citeulike.load_feedback()` and `load_text()`).
- **Direct URLs:**
  - Feedback: https://static.preferred.ai/cornac/datasets/citeulike/users.zip
  - Text (titles & abstracts): https://static.preferred.ai/cornac/datasets/citeulike/text.zip
  - Original page: http://www.wanghao.in/CDL.htm
- **Preprocessing:** Items with text and ≥ 15 interactions.
- **References:**
  - C. Wang and D. M. Blei, *"Collaborative Topic Modeling for Recommending Scientific Articles,"* KDD 2011.
  - H. Wang, B. Chen, and W.-J. Li, *"Collaborative Topic Regression with Social Regularization,"* IJCAI 2013.

### 2. MovieLens 100K & 1M (`movielens_100k`, `movielens_1m`)
- **Open-Source Availability:** Publicly distributed by GroupLens Research and via Cornac (`cornac.datasets.movielens.load_feedback(variant=...)` and `load_plot()`).
- **License:** GroupLens MovieLens Research License (free for non-commercial research use).
- **Direct URLs:**
  - Portal: https://grouplens.org/datasets/movielens/
  - ML-100K: https://files.grouplens.org/datasets/movielens/ml-100k/u.data
  - ML-1M: https://files.grouplens.org/datasets/movielens/ml-1m.zip
  - IMDb Plot Synopses (ConvMF): https://static.preferred.ai/cornac/datasets/movielens/ml_plot.zip
- **Preprocessing:** Positive implicit feedback (`rating >= 4.0`) joined with IMDb plot synopses; iterative core filtering (`min_item=5, min_user=5` for 100K; `min_item=10, min_user=5` for 1M).
- **References:**
  - F. M. Harper and J. A. Konstan, *"The MovieLens Datasets: History and Context,"* ACM TIIS, 2015.
  - D. Kim et al., *"Convolutional Matrix Factorization for Document Context-Aware Recommendation,"* RecSys 2016.

### 3. Amazon Clothing (`amazon_clothing`)
- **Open-Source Availability:** Publicly distributed via Julian McAuley's UCSD Amazon Product Data repository and Cornac (`cornac.datasets.amazon_clothing.load_feedback()` and `load_text()`).
- **Direct URLs:**
  - Portal: https://jmcauley.ucsd.edu/data/amazon/
  - Feedback: https://static.preferred.ai/cornac/datasets/amazon_clothing/rating.zip
  - Text descriptions: https://static.preferred.ai/cornac/datasets/amazon_clothing/text.zip
- **Preprocessing:** Items with descriptions, 2-core filtering (`min_item=2, min_user=2`).
- **References:**
  - J. McAuley et al., *"Image-Based Recommendations on Styles and Substitutes,"* SIGIR 2015.
  - R. He and J. McAuley, *"Ups and Downs: Modeling the Visual Evolution of Fashion Trends with One-Class Collaborative Filtering,"* WWW 2016.

### 4. Text Embedding Model & Framework
- **Cornac Framework:** https://github.com/PreferredAI/cornac (`Apache-2.0`) — Truong et al., *"Cornac: A Comparative Framework for Multimodal Recommender Systems,"* JMLR 2020.
- **Sentence Embeddings:** https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (`Apache-2.0`) — Reimers & Gurevych, EMNLP 2019.

---

## Reproducing Datasets & Benchmarks

```bash
source .venv/bin/activate

# 1. Download all 4 open-source datasets and build benchmarks/data/*.npz
python benchmarks/prepare_datasets.py

# 2. Run the full warm-start & cold-start benchmark across all 4 datasets
python benchmarks/run_all_benchmarks.py
```

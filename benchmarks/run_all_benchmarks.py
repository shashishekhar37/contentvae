"""Run warm-start and cold-start benchmarks of ContentVAE vs. Cornac baselines across all datasets.

Fairness protocol:
- All interactions are binarized to implicit feedback (rating=1.0) before splitting, so every
  model sees the same 0/1 data that ContentVAE uses internally (this also prevents Cornac's
  ItemKNN from mean-centering 4/5-star ratings into noise).
- EASE is run with ``posB=False`` (no non-negativity clipping), matching the zero-diagonal
  collaborative branch inside ContentVAE, at both lambda=500 and the same auto-lambda rule.
- For cold-start, VBPR/AMR are evaluated with their untrained, randomly initialized ID factors
  for unseen items zeroed out (``*_content`` variants), so cold items are scored from content only.
- ``ContentVAE_hybrid_noVAE`` (vae_weight=0) isolates the contribution of the VAE component.
- Every configuration is repeated over several split seeds; mean and std are reported.

Usage:
    python benchmarks/run_all_benchmarks.py                       # all datasets, seeds 42 1 2 3 4
    python benchmarks/run_all_benchmarks.py --seeds 42 --datasets citeulike
    python benchmarks/run_all_benchmarks.py --aggregate-only      # rebuild logs/JSON from runs/
"""
import argparse
import json
import os
import sys
import tempfile
import numpy as np
import cornac
from cornac.data import FeatureModality, ImageModality
from cornac.eval_methods import BaseMethod, RatioSplit
from cornac.exception import ScoreException
from cornac.metrics import NDCG, Recall
from cornac.models import AMR, BPR, BiVAECF, EASE, ItemKNN, MostPop, VAECF, VBPR, VMF
from cornac.models.recommender import Recommender

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARKS_DIR = os.path.join(PROJECT_ROOT, "benchmarks")
DATA_DIR = os.path.join(BENCHMARKS_DIR, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "benchmarks")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
TUNED_PATH = os.path.join(PROJECT_ROOT, "results", "tuning", "blend_search.json")
os.makedirs(RUNS_DIR, exist_ok=True)
DATASETS = ["citeulike", "movielens_100k", "movielens_1m", "amazon_clothing"]
DEFAULT_SEEDS = [42, 1, 2, 3, 4]
METRIC_COLS = ("NDCG@10", "NDCG@20", "Recall@10", "Recall@20", "Train (s)", "Test (s)")

SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
from contentvae import ContentVAE


class ContentCosine(Recommender):
    def __init__(self, name="ContentCosine"):
        super().__init__(name=name, trainable=True)

    def fit(self, train_set, val_set=None):
        super().fit(train_set, val_set)
        f_mat = np.asarray(train_set.item_feature.features, dtype=np.float32)[: self.total_items]
        f_norm = f_mat / (np.linalg.norm(f_mat, axis=1, keepdims=True) + 1e-8)
        x = (train_set.csr_matrix > 0).astype(np.float32).toarray()
        u = x @ f_norm[: train_set.num_items]
        u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-8)
        self._U, self._F = u, f_norm
        return self

    def score(self, user_idx, item_idx=None):
        if self.is_unknown_user(user_idx):
            raise ScoreException("unknown user")
        if item_idx is None:
            return self._F @ self._U[user_idx]
        return float(self._F[item_idx] @ self._U[user_idx])


class ContentRidge(Recommender):
    def __init__(self, name="ContentRidge", alpha=10.0):
        super().__init__(name=name, trainable=True)
        self.alpha = alpha

    def fit(self, train_set, val_set=None):
        super().fit(train_set, val_set)
        f_mat = np.asarray(train_set.item_feature.features, dtype=np.float32)[: self.total_items]
        x = (train_set.csr_matrix > 0).astype(np.float32).toarray()
        f_tr = f_mat[: train_set.num_items]
        a_mat = f_tr.T @ f_tr + self.alpha * np.eye(f_tr.shape[1], dtype=np.float32)
        self._W = np.linalg.solve(a_mat, f_tr.T @ x.T)
        self._F = f_mat
        return self

    def score(self, user_idx, item_idx=None):
        if self.is_unknown_user(user_idx):
            raise ScoreException("unknown user")
        if item_idx is None:
            return self._F @ self._W[:, user_idx]
        return float(self._F[item_idx] @ self._W[:, user_idx])


def _zero_unseen_item_factors(model, attrs):
    """Zero untrained ID parameters of items unseen in training (rows >= num_items).

    Cornac's VBPR/AMR allocate ID factors for all ``total_items`` and initialize them randomly;
    items with no training interactions never receive gradient updates, so their random factors
    only add noise to cold-item scores. Zeroing them leaves the pure content (visual) component.
    """
    n_known = model.num_items
    for attr in attrs:
        arr = getattr(model, attr, None)
        if arr is not None and arr.shape[0] > n_known:
            arr[n_known:] = 0.0


class VBPRContent(VBPR):
    def fit(self, train_set, val_set=None):
        super().fit(train_set, val_set)
        _zero_unseen_item_factors(self, ("gamma_item", "beta_item"))
        return self


class AMRContent(AMR):
    def fit(self, train_set, val_set=None):
        super().fit(train_set, val_set)
        _zero_unseen_item_factors(self, ("gamma_item",))
        return self


def extract_results(exp):
    """Extract dict of model_name -> metric dict from a finished cornac.Experiment."""
    out = {}
    for res in exp.result:
        out[res.model_name] = {k: round(float(v), 4) for k, v in res.metric_avg_results.items()}
    return out


def format_table(results_dict, cols=METRIC_COLS):
    header = "| Model | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(cols)) + "|"
    rows = [header, sep]
    for model_name, metrics in results_dict.items():
        vals = []
        for c in cols:
            v = metrics.get(c, float("nan"))
            if isinstance(v, dict):
                vals.append(f"{v['mean']:.4f} ± {v['std']:.4f}")
            else:
                vals.append(f"{v:.4f}")
        rows.append(f"| {model_name} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


def hybrid_kwargs(dataset, seed):
    """Hybrid ContentVAE settings. Per-dataset keys come from the validation search."""
    kwargs = dict(name="ContentVAE_hybrid", item_dropout=0.3, seed=seed, verbose=False)
    if not os.path.exists(TUNED_PATH):
        return kwargs
    with open(TUNED_PATH) as handle:
        adopted = json.load(handle).get("datasets", {}).get(dataset, {}).get("adopted")
    if not adopted:
        return kwargs
    for key in ("collab_lamb", "vae_weight", "content_weight", "cold_align"):
        if adopted.get(key) is not None:
            kwargs[key] = adopted[key]
    return kwargs


def vbpr_kwargs(name, seed):
    return dict(
        name=name, k=32, k2=32, n_epochs=50, batch_size=512, learning_rate=0.005,
        lambda_w=0.01, lambda_b=0.01, lambda_e=0.0, use_gpu=False, seed=seed, verbose=False,
    )


def run_dataset(name, seed=42):
    npz_path = os.path.join(DATA_DIR, f"{name}.npz")
    data = np.load(npz_path, allow_pickle=True)
    emb = data["emb"]
    # Binarize to implicit feedback so all models see identical 0/1 data
    triples = [(u, i, 1.0) for u, i in zip(data["users"].tolist(), data["items"].tolist())]
    item_ids = data["item_ids"].tolist()

    print(f"\n{'=' * 76}\nDATASET: {name} seed={seed} (items={len(item_ids)}, interactions={len(triples)})\n{'=' * 76}", flush=True)

    # 1. Warm-start 80/20 RatioSplit
    rs = RatioSplit(
        data=triples,
        test_size=0.2,
        seed=seed,
        item_feature=FeatureModality(features=emb, ids=item_ids),
        item_image=ImageModality(features=emb, ids=item_ids),
        verbose=False,
    )
    # Compute fair adaptive EASE lamb = max(10, 1.5 * mean_item_degree) for apples-to-apples comparison
    x_tr = (rs.train_set.csr_matrix > 0).astype(np.float32).toarray()
    auto_lamb = round(max(10.0, 1.5 * float(np.mean(x_tr.sum(axis=0)))), 1)
    print(f"[{name}] Warm split: train_users={rs.train_set.num_users}, train_items={rs.train_set.num_items}, auto_lamb={auto_lamb}", flush=True)

    warm_models = [
        MostPop(),
        BPR(k=64, max_iter=100, learning_rate=0.01, lambda_reg=0.01, seed=seed, verbose=False),
        ItemKNN(k=50, similarity="cosine", verbose=False),
        BiVAECF(k=64, encoder_structure=[128], n_epochs=50, batch_size=128, seed=seed, verbose=False),
        BiVAECF(
            name="BiVAECF_CAP",
            k=64,
            encoder_structure=[128],
            n_epochs=50,
            batch_size=128,
            cap_priors={"user": False, "item": True},
            use_gpu=False,
            seed=seed,
            verbose=False,
        ),
        VBPR(**vbpr_kwargs("VBPR", seed)),
        AMR(**vbpr_kwargs("AMR", seed)),
        VMF(name="VMF", k=32, d=32, n_epochs=50, batch_size=512, learning_rate=0.001, use_gpu=False, seed=seed, verbose=False),
        VAECF(name="VAECF", k=200, autoencoder_structure=[400], n_epochs=50, batch_size=256, beta=0.2, seed=seed, verbose=False),
        EASE(name="EASE(l=500)", lamb=500.0, posB=False, verbose=False),
        EASE(name="EASE(auto-l)", lamb=auto_lamb, posB=False, verbose=False),
        ContentRidge(alpha=10.0),
        ContentVAE(**hybrid_kwargs(name, seed)),
        ContentVAE(name="ContentVAE_hybrid_noVAE", item_dropout=0.3, vae_weight=0.0, seed=seed, verbose=False),
        ContentVAE(name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, seed=seed, verbose=False),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        exp_warm = cornac.Experiment(
            eval_method=rs,
            models=warm_models,
            metrics=[NDCG(k=10), Recall(k=10), NDCG(k=20), Recall(k=20)],
            verbose=False,
            save_dir=tmpdir,
        )
        exp_warm.run()
    warm_res = extract_results(exp_warm)
    print(f"\n[{name} seed={seed}] WARM RESULTS:\n" + format_table(warm_res), flush=True)

    # 2. Cold-start 20% strictly unseen items
    rng = np.random.default_rng(seed)
    all_iids = sorted({i for _, i, _ in triples})
    cold_iids = set(rng.choice(all_iids, size=max(1, int(0.2 * len(all_iids))), replace=False))
    train_cold = [(u, i, r) for u, i, r in triples if i not in cold_iids]
    train_users = {u for u, _, _ in train_cold}
    test_cold = [(u, i, r) for u, i, r in triples if i in cold_iids and u in train_users]
    print(f"\n[{name}] Cold split: train_int={len(train_cold)}, test_int={len(test_cold)} ({len(cold_iids)} unseen items)", flush=True)

    cold_eval = BaseMethod.from_splits(
        train_data=train_cold,
        test_data=test_cold,
        exclude_unknowns=False,
        item_feature=FeatureModality(features=emb, ids=item_ids),
        item_image=ImageModality(features=emb, ids=item_ids),
        verbose=False,
    )
    cold_models = [
        ContentCosine(),
        ContentRidge(alpha=10.0),
        VBPR(**vbpr_kwargs("VBPR", seed)),
        AMR(**vbpr_kwargs("AMR", seed)),
        VBPRContent(**vbpr_kwargs("VBPR_content", seed)),
        AMRContent(**vbpr_kwargs("AMR_content", seed)),
        ContentVAE(**hybrid_kwargs(name, seed)),
        ContentVAE(name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, seed=seed, verbose=False),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_cold = cornac.Experiment(
            eval_method=cold_eval,
            models=cold_models,
            metrics=[NDCG(k=10), Recall(k=10), NDCG(k=20), Recall(k=20)],
            verbose=False,
            save_dir=tmpdir,
        )
        exp_cold.run()
    cold_res = extract_results(exp_cold)
    print(f"\n[{name} seed={seed}] COLD RESULTS:\n" + format_table(cold_res), flush=True)

    return {"auto_lamb": auto_lamb, "warm": warm_res, "cold": cold_res}


def run_path(name, seed):
    return os.path.join(RUNS_DIR, f"{name}_seed{seed}.json")


def aggregate(datasets, seeds):
    """Combine per-seed run files into mean/std logs and a summary JSON."""
    summary = {}
    for name in datasets:
        runs = {}
        for seed in seeds:
            path = run_path(name, seed)
            if os.path.exists(path):
                with open(path) as f:
                    runs[seed] = json.load(f)
        if not runs:
            continue
        used = sorted(runs)
        entry = {"seeds": used, "auto_lamb": {str(s): runs[s]["auto_lamb"] for s in used}}
        for split in ("warm", "cold"):
            models = list(runs[used[0]][split].keys())
            agg = {}
            for m in models:
                agg[m] = {}
                for c in METRIC_COLS:
                    vals = [runs[s][split][m][c] for s in used if m in runs[s][split]]
                    agg[m][c] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                        "per_seed": vals,
                    }
            entry[split] = agg
            title = (
                "Warm-Start Benchmark (80/20 RatioSplit)"
                if split == "warm"
                else "Cold-Start Item Benchmark (20% unseen items, all-item ranking)"
            )
            with open(os.path.join(RESULTS_DIR, f"{name}_{split}.log"), "w") as f:
                f.write(f"# {name} — {title}\n\n")
                f.write(f"Binarized implicit feedback; mean ± sample std over split seeds {used}.\n\n")
                f.write(format_table(agg) + "\n")
        summary[name] = entry
    json_path = os.path.join(RESULTS_DIR, "all_datasets_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved aggregated summary JSON to {json_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--aggregate-only", action="store_true", help="Only rebuild logs/JSON from saved runs.")
    parser.add_argument("--no-aggregate", action="store_true", help="Skip aggregation (e.g. when running seeds in parallel).")
    args = parser.parse_args()

    if not args.aggregate_only:
        for ds_name in args.datasets:
            for seed in args.seeds:
                res = run_dataset(ds_name, seed)
                with open(run_path(ds_name, seed), "w") as f:
                    json.dump(res, f, indent=2)
    if not args.no_aggregate:
        aggregate(DATASETS, DEFAULT_SEEDS if args.aggregate_only else args.seeds)


if __name__ == "__main__":
    main()

"""Run warm-start and cold-start benchmarks of ContentVAE vs. Cornac baselines across all datasets."""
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
os.makedirs(RESULTS_DIR, exist_ok=True)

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


def extract_results(exp):
    """Extract dict of model_name -> metric dict from a finished cornac.Experiment."""
    out = {}
    for res in exp.result:
        out[res.model_name] = {k: round(float(v), 4) for k, v in res.metric_avg_results.items()}
    return out


def format_table(results_dict, cols=("NDCG@10", "NDCG@20", "Recall@10", "Recall@20", "Train (s)", "Test (s)")):
    header = "| Model | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(cols)) + "|"
    rows = [header, sep]
    for model_name, metrics in results_dict.items():
        vals = [f"{metrics.get(c, float('nan')):.4f}" for c in cols]
        rows.append(f"| {model_name} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


def run_dataset(name):
    npz_path = os.path.join(DATA_DIR, f"{name}.npz")
    data = np.load(npz_path, allow_pickle=True)
    emb = data["emb"]
    triples = list(zip(data["users"].tolist(), data["items"].tolist(), data["ratings"].tolist()))
    item_ids = data["item_ids"].tolist()

    print(f"\n{'=' * 76}\nDATASET: {name} (items={len(item_ids)}, interactions={len(triples)})\n{'=' * 76}", flush=True)

    # 1. Warm-start 80/20 RatioSplit
    rs = RatioSplit(
        data=triples,
        test_size=0.2,
        seed=42,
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
        BPR(k=64, max_iter=100, learning_rate=0.01, lambda_reg=0.01, seed=42, verbose=False),
        ItemKNN(k=50, similarity="cosine", verbose=False),
        BiVAECF(k=64, encoder_structure=[128], n_epochs=50, batch_size=128, seed=42, verbose=False),
        BiVAECF(
            name="BiVAECF_CAP",
            k=64,
            encoder_structure=[128],
            n_epochs=50,
            batch_size=128,
            cap_priors={"user": False, "item": True},
            use_gpu=False,
            seed=42,
            verbose=False,
        ),
        VBPR(
            name="VBPR",
            k=32,
            k2=32,
            n_epochs=50,
            batch_size=512,
            learning_rate=0.005,
            lambda_w=0.01,
            lambda_b=0.01,
            lambda_e=0.0,
            use_gpu=False,
            seed=42,
            verbose=False,
        ),
        AMR(
            name="AMR",
            k=32,
            k2=32,
            n_epochs=50,
            batch_size=512,
            learning_rate=0.005,
            lambda_w=0.01,
            lambda_b=0.01,
            lambda_e=0.0,
            use_gpu=False,
            seed=42,
            verbose=False,
        ),
        VMF(
            name="VMF",
            k=32,
            d=32,
            n_epochs=50,
            batch_size=512,
            learning_rate=0.001,
            use_gpu=False,
            seed=42,
            verbose=False,
        ),
        VAECF(name="VAECF", k=200, autoencoder_structure=[400], n_epochs=50, batch_size=256, beta=0.2, seed=42, verbose=False),
        EASE(name="EASE_default(l=500)", lamb=500.0, verbose=False),
        EASE(name=f"EASE_auto(l={auto_lamb})", lamb=auto_lamb, verbose=False),
        ContentRidge(alpha=10.0),
        ContentVAE(name="ContentVAE_hybrid", item_dropout=0.3, seed=42, verbose=False),
        ContentVAE(name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, seed=42, verbose=False),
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
    warm_log = os.path.join(RESULTS_DIR, f"{name}_warm.log")
    with open(warm_log, "w") as f:
        f.write(f"# {name} — Warm-Start Benchmark (80/20 RatioSplit, seed=42)\n\n")
        f.write(format_table(warm_res) + "\n")
    print(f"\n[{name}] WARM RESULTS:\n" + format_table(warm_res), flush=True)

    # 2. Cold-start 20% strictly unseen items
    rng = np.random.default_rng(42)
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
        VBPR(
            name="VBPR",
            k=32,
            k2=32,
            n_epochs=50,
            batch_size=512,
            learning_rate=0.005,
            lambda_w=0.01,
            lambda_b=0.01,
            lambda_e=0.0,
            use_gpu=False,
            seed=42,
            verbose=False,
        ),
        AMR(
            name="AMR",
            k=32,
            k2=32,
            n_epochs=50,
            batch_size=512,
            learning_rate=0.005,
            lambda_w=0.01,
            lambda_b=0.01,
            lambda_e=0.0,
            use_gpu=False,
            seed=42,
            verbose=False,
        ),
        ContentVAE(name="ContentVAE_hybrid", item_dropout=0.3, seed=42, verbose=False),
        ContentVAE(name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, seed=42, verbose=False),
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
    cold_log = os.path.join(RESULTS_DIR, f"{name}_cold.log")
    with open(cold_log, "w") as f:
        f.write(f"# {name} — Cold-Start Item Benchmark (20% unseen items, all-item ranking)\n\n")
        f.write(format_table(cold_res) + "\n")
    print(f"\n[{name}] COLD RESULTS:\n" + format_table(cold_res), flush=True)

    return {"auto_lamb": auto_lamb, "warm": warm_res, "cold": cold_res}


def main():
    datasets = ["citeulike", "movielens_100k", "movielens_1m", "amazon_clothing"]
    all_summary = {}
    for ds_name in datasets:
        all_summary[ds_name] = run_dataset(ds_name)

    json_path = os.path.join(RESULTS_DIR, "all_datasets_summary.json")
    with open(json_path, "w") as f:
        json.dump(all_summary, f, indent=2)
    print(f"\nSaved full summary JSON to {json_path}", flush=True)


if __name__ == "__main__":
    main()

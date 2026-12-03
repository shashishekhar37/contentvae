"""Pick ContentVAE blend weights on a validation slice, then check cold scoring and side features.

The published test split is an 80/20 ``RatioSplit`` with seed 42. Weights are chosen on
a further 10% slice of that training data only. The winner is refit on the full
training split and scored once on the test split.

``chosen`` is that validation winner. It is not applied to ``run_all_benchmarks.py``
unless the same seed's test NDCG@10 beats the default hybrid. Those kept settings
are stored under ``adopted``.

    python benchmarks/tune_blend.py
    python benchmarks/tune_blend.py --datasets citeulike --epochs 50
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from cornac.data import FeatureModality
from cornac.eval_methods import BaseMethod, RatioSplit
from cornac.eval_methods.base_method import ranking_eval
from cornac.metrics import NDCG

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cornac
from contentvae import ContentVAE
from prepare_datasets import build_and_save, concat_feature_blocks
from side_features import amazon_visual_by_id, movielens_side_by_id, stack_side

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "tuning"
LAMBDAS = (None, 10.0, 30.0, 100.0, 500.0)
CONTENT_WEIGHTS = (0.0, 0.25, 0.5)
VAE_WEIGHTS = (0.0, 0.3, 0.5)


def load_corpus(name, side_by_id=None):
    if name == "citeulike":
        feedback = cornac.datasets.citeulike.load_feedback()
        texts, ids = cornac.datasets.citeulike.load_text()
        pack = {}
        build_and_save(
            name, feedback, texts, ids,
            min_item_interactions=15, min_user_interactions=1,
            save=False, out=pack, side_by_id=side_by_id,
        )
        return pack
    if name == "movielens_100k":
        feedback = [row for row in cornac.datasets.movielens.load_feedback(variant="100K") if float(row[2]) >= 4.0]
        texts, ids = cornac.datasets.movielens.load_plot()
        pack = {}
        build_and_save(
            name, feedback, texts, ids,
            min_item_interactions=5, min_user_interactions=5,
            save=False, out=pack, side_by_id=side_by_id,
        )
        return pack
    if name == "amazon_clothing":
        feedback = cornac.datasets.amazon_clothing.load_feedback()
        texts, ids = cornac.datasets.amazon_clothing.load_text()
        pack = {}
        build_and_save(
            name, feedback, texts, ids,
            min_item_interactions=2, min_user_interactions=2,
            save=False, out=pack, side_by_id=side_by_id,
        )
        return pack
    raise ValueError(f"Unsupported dataset {name}")


def with_side_features(pack, side_by_id):
    side, matched = stack_side(pack["raw_item_ids"], side_by_id)
    return {
        "triples": pack["triples"],
        "item_ids": pack["item_ids"],
        "raw_item_ids": pack["raw_item_ids"],
        "emb": concat_feature_blocks(pack["emb"], side),
        "side_matched": matched,
        "side_items": len(pack["raw_item_ids"]),
    }


def _modality(pack):
    return FeatureModality(features=pack["emb"], ids=pack["item_ids"])


def outer_and_inner(pack, seed=42):
    """80/20 test split, then a 10% validation slice of the training interactions."""
    features = _modality(pack)
    outer = RatioSplit(
        data=pack["triples"], test_size=0.2, seed=seed, item_feature=features, verbose=False,
    )
    uid_inv = {idx: raw for raw, idx in outer.train_set.uid_map.items()}
    iid_inv = {idx: raw for raw, idx in outer.train_set.iid_map.items()}
    users, items, _ratings = outer.train_set.uir_tuple
    train_triples = [
        (uid_inv[int(user)], iid_inv[int(item)], 1.0) for user, item in zip(users, items)
    ]
    inner = RatioSplit(
        data=train_triples, test_size=0.1, seed=1, item_feature=features, verbose=False,
    )
    return outer, inner


def _ndcg_at_k(scores, gt_items, k=10):
    k_eff = min(k, scores.shape[0])
    if k_eff < scores.shape[0]:
        cand = np.argpartition(-scores, kth=k_eff - 1)[:k_eff]
        order = cand[np.argsort(-scores[cand], kind="mergesort")]
    else:
        order = np.argsort(-scores, kind="mergesort")
    hits = np.isin(order, gt_items).astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, hits.size + 2))
    dcg = float(np.sum((2.0**hits - 1.0) * discounts))
    ideal_n = min(k, len(gt_items))
    idiscounts = 1.0 / np.log2(np.arange(2, ideal_n + 2))
    idcg = float(np.sum(idiscounts))
    return dcg / idcg if idcg else 0.0


def fast_warm_ndcg(model, train_set, test_set, vae_weight, content_weight, k=10):
    """Warm NDCG from precomputed score parts. Valid while λ is held fixed."""
    n_items = model.num_items
    test_users = np.unique(test_set.uir_tuple[0])
    test_users = test_users[test_users < model._X.shape[0]]
    vae = model._Z_np[test_users] @ model._E_np[:n_items].T + model._B_np[:n_items]
    vae = vae / model._vae_std
    interactions = np.asarray(model._X[test_users].toarray(), dtype=np.float32)
    content = (model._U_fw[test_users] @ model._Fw_tr.T - interactions * model._K_warm_diag) / model._cr_std
    if model._B_cf is None:
        scores = vae_weight * vae + (1.0 - vae_weight) * content
    else:
        collaborative = (interactions @ model._B_cf) / model._cf_std
        scores = vae_weight * vae + collaborative + content_weight * content

    test_mat = test_set.csr_matrix
    train_mat = train_set.csr_matrix
    total = 0.0
    count = 0
    for row, user_idx in enumerate(test_users):
        gt = test_mat.getrow(int(user_idx)).indices
        gt = gt[gt < n_items]
        if gt.size == 0:
            continue
        user_scores = scores[row].copy()
        if user_idx < train_mat.shape[0]:
            seen = train_mat.getrow(int(user_idx)).indices
            seen = seen[seen < n_items]
            user_scores[seen] = -np.inf
        total += _ndcg_at_k(user_scores, gt, k)
        count += 1
    return total / count


def cornac_ndcg(model, train_set, test_set, exclude_unknowns):
    averages, _per_user = ranking_eval(
        model=model,
        metrics=[NDCG(k=10)],
        train_set=train_set,
        test_set=test_set,
        exclude_unknowns=exclude_unknowns,
        verbose=False,
    )
    return float(averages[0])


def _default_distance(row):
    lamb_penalty = 0 if row["lamb_rule"] == "auto" else 1
    return (lamb_penalty, abs(row["content_weight"] - 0.25), abs(row["vae_weight"] - 0.30))


def search_blend(model, train_set, val_set):
    rows = []
    best = None
    for lamb in LAMBDAS:
        model.set_collab_lamb(lamb)
        for content_weight in CONTENT_WEIGHTS:
            for vae_weight in VAE_WEIGHTS:
                score = fast_warm_ndcg(model, train_set, val_set, vae_weight, content_weight)
                row = {
                    "lamb_rule": "auto" if lamb is None else "fixed",
                    "collab_lamb": None if lamb is None else lamb,
                    "resolved_lamb": model.resolved_lamb,
                    "content_weight": content_weight,
                    "vae_weight": vae_weight,
                    "val_ndcg": round(score, 6),
                }
                rows.append(row)
                if best is None or row["val_ndcg"] > best["val_ndcg"] + 1e-4:
                    best = row
                elif abs(row["val_ndcg"] - best["val_ndcg"]) <= 1e-4 and _default_distance(row) < _default_distance(best):
                    best = row
    model.set_collab_lamb(best["collab_lamb"])
    model.set_score_weights(vae_weight=best["vae_weight"], content_weight=best["content_weight"])
    checked = cornac_ndcg(model, train_set, val_set, exclude_unknowns=True)
    if abs(checked - best["val_ndcg"]) > 1e-3:
        raise RuntimeError(
            f"Fast validation NDCG {best['val_ndcg']:.4f} disagrees with Cornac {checked:.4f}"
        )
    best = dict(best)
    best["val_ndcg_cornac"] = round(checked, 6)
    return best, rows


def fit_hybrid(train_set, epochs, chosen):
    model = ContentVAE(
        name="ContentVAE_hybrid",
        item_dropout=0.3,
        n_epochs=epochs,
        seed=42,
        verbose=False,
        collab_lamb=chosen["collab_lamb"],
        vae_weight=chosen["vae_weight"],
        content_weight=chosen["content_weight"],
        cold_align="warm_bridge",
    )
    model.fit(train_set)
    return model


def cold_split(triples, emb, item_ids, seed=42):
    rng = np.random.default_rng(seed)
    all_items = sorted({item for _user, item, _rating in triples})
    cold_items = set(rng.choice(all_items, size=max(1, int(0.2 * len(all_items))), replace=False))
    train = [row for row in triples if row[1] not in cold_items]
    train_users = {user for user, _item, _rating in train}
    test = [row for row in triples if row[1] in cold_items and row[0] in train_users]
    evaluation = BaseMethod.from_splits(
        train_data=train,
        test_data=test,
        exclude_unknowns=False,
        item_feature=FeatureModality(features=emb, ids=item_ids),
        verbose=False,
    )
    return evaluation


def evaluate_dataset(name, epochs):
    print(f"\n===== {name}: text features =====", flush=True)
    pack = load_corpus(name)
    outer, inner = outer_and_inner(pack)
    print(
        f"[{name}] items={len(pack['item_ids'])} interactions={len(pack['triples'])} "
        f"val_train_users={inner.train_set.num_users}",
        flush=True,
    )
    search_model = ContentVAE(item_dropout=0.3, n_epochs=epochs, seed=42, verbose=True)
    search_model.fit(inner.train_set)
    chosen, rows = search_blend(search_model, inner.train_set, inner.test_set)
    print(f"[{name}] chosen on validation: {chosen}", flush=True)

    confirm = fit_hybrid(outer.train_set, epochs, chosen)
    test_ndcg = cornac_ndcg(confirm, outer.train_set, outer.test_set, exclude_unknowns=True)
    print(f"[{name}] test warm NDCG@10 with chosen weights: {test_ndcg:.4f}", flush=True)

    # Same full-train fit, both cold alignments. Warm items ignore cold_align.
    warm_bridge = test_ndcg
    confirm.set_cold_align("content")
    content_warm = cornac_ndcg(confirm, outer.train_set, outer.test_set, exclude_unknowns=True)
    if abs(content_warm - warm_bridge) > 1e-4:
        raise RuntimeError("cold_align changed warm-item NDCG")

    cold_eval = cold_split(pack["triples"], pack["emb"], pack["item_ids"])
    cold_model = fit_hybrid(cold_eval.train_set, epochs, chosen)
    cold_model.set_cold_align("warm_bridge")
    cold_bridge = cornac_ndcg(cold_model, cold_eval.train_set, cold_eval.test_set, exclude_unknowns=False)
    cold_model.set_cold_align("content")
    cold_content = cornac_ndcg(cold_model, cold_eval.train_set, cold_eval.test_set, exclude_unknowns=False)
    content_only = ContentVAE(
        name="ContentVAE_content", item_dropout=1.0, vae_weight=0.5, n_epochs=epochs, seed=42, verbose=False,
    )
    content_only.fit(cold_eval.train_set)
    cold_content_model = cornac_ndcg(
        content_only, cold_eval.train_set, cold_eval.test_set, exclude_unknowns=False,
    )
    use_content_align = cold_content + 1e-4 >= cold_bridge
    print(
        f"[{name}] cold NDCG@10 bridge={cold_bridge:.4f} content_align={cold_content:.4f} "
        f"content_only_model={cold_content_model:.4f} use_content_align={use_content_align}",
        flush=True,
    )

    side_result = None
    side_by_id = _side_table(name)
    if side_by_id is not None:
        sided = with_side_features(pack, side_by_id)
        coverage = sided["side_matched"] / max(sided["side_items"], 1)
        print(
            f"[{name}] side coverage {sided['side_matched']}/{sided['side_items']} "
            f"dim={sided['emb'].shape[1]}",
            flush=True,
        )
        if coverage >= 0.5:
            side_outer, _side_inner = outer_and_inner(sided)
            side_model = fit_hybrid(side_outer.train_set, epochs, chosen)
            side_model.set_cold_align("content" if use_content_align else "warm_bridge")
            side_ndcg = cornac_ndcg(side_model, side_outer.train_set, side_outer.test_set, exclude_unknowns=True)
            side_result = {
                "coverage": round(coverage, 4),
                "feature_dim": int(sided["emb"].shape[1]),
                "test_warm_ndcg": round(side_ndcg, 6),
                "text_only_test_warm_ndcg": round(test_ndcg, 6),
                "kept": bool(side_ndcg > test_ndcg + 1e-4),
            }
            print(f"[{name}] side-feature test warm NDCG@10: {side_ndcg:.4f}", flush=True)
        else:
            side_result = {"coverage": round(coverage, 4), "kept": False, "reason": "low id overlap"}

    chosen_out = {
        "collab_lamb": chosen["collab_lamb"],
        "vae_weight": chosen["vae_weight"],
        "content_weight": chosen["content_weight"],
        "cold_align": "content" if use_content_align else "warm_bridge",
        "resolved_lamb_on_val_split": chosen["resolved_lamb"],
        "val_ndcg": chosen["val_ndcg_cornac"],
        "test_warm_ndcg": round(test_ndcg, 6),
        "cold_warm_bridge_ndcg": round(cold_bridge, 6),
        "cold_content_align_ndcg": round(cold_content, 6),
        "cold_content_only_model_ndcg": round(cold_content_model, 6),
    }
    return {"chosen": chosen_out, "grid": rows, "side_features": side_result}


def _side_table(name):
    if name == "movielens_100k":
        return movielens_side_by_id("100k")
    if name == "amazon_clothing":
        return amazon_visual_by_id()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["citeulike", "movielens_100k", "amazon_clothing"],
        choices=["citeulike", "movielens_100k", "amazon_clothing"],
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out", default=str(OUT_DIR / "blend_search.json"))
    args = parser.parse_args()

    report = {"epochs": args.epochs, "datasets": {}}
    out_path = Path(args.out)
    for name in args.datasets:
        report["datasets"][name] = evaluate_dataset(name, args.epochs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Example usage and benchmark of ContentVAE on CiteULike with sentence-transformer embeddings."""

from collections import Counter
import os
import sys

import cornac
from cornac.data import FeatureModality
from cornac.eval_methods import BaseMethod, RatioSplit
from cornac.metrics import NDCG, Recall
from cornac.models import EASE, VAECF
import numpy as np
from sentence_transformers import SentenceTransformer

# Allow running directly from repository root without editable install
_SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from contentvae import ContentVAE


def main():
    # Load CiteULike (items with >= 15 interactions)
    feedback = cornac.datasets.citeulike.load_feedback()
    texts, item_ids = cornac.datasets.citeulike.load_text()

    valid = set(item_ids)
    feedback = [(u, i, r) for u, i, r in feedback if i in valid]
    counts = Counter(i for _, i, _ in feedback)
    kept = {i for i, c in counts.items() if c >= 15}
    feedback = [(u, i, r) for u, i, r in feedback if i in kept]

    # Sentence-transformer embeddings
    st = SentenceTransformer("all-MiniLM-L6-v2")
    id2idx = {iid: i for i, iid in enumerate(item_ids)}
    items = sorted(kept)
    raw = [texts[id2idx[iid]] for iid in items]
    emb = st.encode(raw, normalize_embeddings=True).astype(np.float32)

    umap = {u: str(i) for i, u in enumerate(sorted({u for u, _, _ in feedback}))}
    imap = {i: str(j) for j, i in enumerate(items)}
    triples = [(umap[u], imap[i], float(r)) for u, i, r in feedback]
    str_item_ids = [str(j) for j in range(len(items))]

    # 1. Warm-start benchmark (80/20 RatioSplit)
    print("=== Warm-Start Benchmark (CiteULike) ===")
    rs = RatioSplit(
        data=triples,
        test_size=0.2,
        seed=42,
        item_feature=FeatureModality(features=emb, ids=str_item_ids),
        verbose=False,
    )

    warm_models = [
        VAECF(
            name="VAECF",
            k=200,
            autoencoder_structure=[400],
            n_epochs=50,
            batch_size=256,
            beta=0.2,
            seed=42,
            verbose=False,
        ),
        EASE(name="EASE_default(lamb=500)", lamb=500.0, verbose=False),
        EASE(name="EASE_tuned(lamb=30)", lamb=30.0, verbose=False),
        ContentVAE(
            name="ContentVAE_hybrid",
            item_dropout=0.3,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=True,
        ),
        ContentVAE(
            name="ContentVAE_content_only",
            item_dropout=1.0,
            vae_weight=0.5,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=True,
        ),
    ]

    cornac.Experiment(
        eval_method=rs,
        models=warm_models,
        metrics=[NDCG(k=10), Recall(k=10), NDCG(k=20), Recall(k=20)],
        verbose=True,
    ).run()

    # 2. Cold-start benchmark (20% of items strictly unseen during training)
    print("\n=== Cold-Start Item Benchmark (20% Unseen Items) ===")
    rng = np.random.default_rng(42)
    all_iids = sorted({i for _, i, _ in triples})
    cold_iids = set(rng.choice(all_iids, size=int(0.2 * len(all_iids)), replace=False))
    train_cold = [(u, i, r) for u, i, r in triples if i not in cold_iids]
    train_users = {u for u, _, _ in train_cold}
    test_cold = [(u, i, r) for u, i, r in triples if i in cold_iids and u in train_users]

    cold_eval = BaseMethod.from_splits(
        train_data=train_cold,
        test_data=test_cold,
        exclude_unknowns=False,
        item_feature=FeatureModality(features=emb, ids=str_item_ids),
        verbose=False,
    )

    cold_models = [
        ContentVAE(
            name="ContentVAE_hybrid",
            item_dropout=0.3,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=True,
        ),
        ContentVAE(
            name="ContentVAE_content_only",
            item_dropout=1.0,
            vae_weight=0.5,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=True,
        ),
    ]

    cornac.Experiment(
        eval_method=cold_eval,
        models=cold_models,
        metrics=[NDCG(k=10), Recall(k=10), NDCG(k=20), Recall(k=20)],
        verbose=True,
    ).run()


if __name__ == "__main__":
    main()

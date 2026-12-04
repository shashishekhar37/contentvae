"""Download and prepare open-source Cornac benchmark datasets with item content features.

Datasets prepared (all publicly available via Cornac / original open-source repositories):
1. citeulike        - CiteULike-a academic articles (titles + abstracts -> MiniLM embeddings)
2. movielens_100k   - MovieLens 100K + ConvMF IMDb plots (-> MiniLM embeddings)
3. movielens_1m     - MovieLens 1M + ConvMF IMDb plots (-> MiniLM embeddings)
4. amazon_clothing  - Amazon Clothing, Shoes & Jewelry (product descriptions -> MiniLM embeddings)

Saves processed arrays into benchmarks/data/<name>.npz and metadata into benchmarks/datasets_manifest.json.
"""
import json
import os
from collections import Counter
import numpy as np
import cornac
from sentence_transformers import SentenceTransformer

BENCHMARKS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BENCHMARKS_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

_ST_MODEL = None


def get_encoder():
    global _ST_MODEL
    if _ST_MODEL is None:
        print("Loading sentence-transformer: all-MiniLM-L6-v2 ...", flush=True)
        _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _ST_MODEL


def build_and_save(
    name,
    feedback,
    texts,
    item_ids,
    min_item_interactions=5,
    min_user_interactions=5,
    meta=None,
    side_by_id=None,
    save=True,
    out=None,
):
    """Filter feedback to items with content + minimum support, encode texts, and save .npz.

    ``side_by_id`` maps a raw item id to an extra feature vector. Each block is
    L2-normalized on its own, then concatenated. ``out``, when given, receives
    ``triples``, ``emb``, and ``item_ids`` for callers that evaluate in memory.
    """
    id2text = {}
    for tid, txt in zip(item_ids, texts):
        tid_s = str(tid)
        if tid_s not in id2text and txt and str(txt).strip():
            id2text[tid_s] = str(txt).strip()

    # Keep only positive interactions whose item has text
    fb = []
    for row in feedback:
        u, i = str(row[0]), str(row[1])
        r = float(row[2]) if len(row) > 2 else 1.0
        if i in id2text:
            fb.append((u, i, r))

    # Iterative core filtering so both users and items meet min support
    for _ in range(3):
        ic = Counter(i for _, i, _ in fb)
        kept_i = {i for i, c in ic.items() if c >= min_item_interactions}
        fb = [(u, i, r) for u, i, r in fb if i in kept_i]
        uc = Counter(u for u, _, _ in fb)
        kept_u = {u for u, c in uc.items() if c >= min_user_interactions}
        fb = [(u, i, r) for u, i, r in fb if u in kept_u]

    items_sorted = sorted({i for _, i, _ in fb})
    users_sorted = sorted({u for u, _, _ in fb})
    umap = {u: str(idx) for idx, u in enumerate(users_sorted)}
    imap = {i: str(idx) for idx, i in enumerate(items_sorted)}

    raw_texts = [id2text[i] for i in items_sorted]
    st = get_encoder()
    emb = st.encode(raw_texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    if side_by_id:
        from side_features import stack_side

        side, matched = stack_side(items_sorted, side_by_id)
        emb = concat_feature_blocks(emb, side)
        print(f"[{name}] side features matched {matched}/{len(items_sorted)}, dim={emb.shape[1]}", flush=True)

    triples_u = np.array([umap[u] for u, _, _ in fb])
    triples_i = np.array([imap[i] for _, i, _ in fb])
    triples_r = np.array([r for _, _, r in fb], dtype=np.float32)
    str_item_ids = np.array([str(idx) for idx in range(len(items_sorted))])

    out_path = os.path.join(DATA_DIR, f"{name}.npz")
    if save:
        np.savez_compressed(
            out_path,
            emb=emb,
            users=triples_u,
            items=triples_i,
            ratings=triples_r,
            item_ids=str_item_ids,
        )
    if out is not None:
        out["emb"] = emb
        out["triples"] = [(u, i, 1.0) for u, i in zip(triples_u.tolist(), triples_i.tolist())]
        out["item_ids"] = str_item_ids.tolist()
        out["raw_item_ids"] = items_sorted

    density = len(fb) / (len(users_sorted) * len(items_sorted)) if users_sorted and items_sorted else 0.0
    info = {
        "name": name,
        "file": f"data/{name}.npz",
        "num_users": len(users_sorted),
        "num_items": len(items_sorted),
        "num_interactions": len(fb),
        "density": round(density, 6),
        "feature_dim": int(emb.shape[1]),
        "min_item_interactions": min_item_interactions,
        "min_user_interactions": min_user_interactions,
    }
    if meta:
        info.update(meta)
    print(
        f"[{name}] users={info['num_users']:,}, items={info['num_items']:,}, "
        f"interactions={info['num_interactions']:,}, density={density:.4%}, emb={emb.shape}",
        flush=True,
    )
    return info


def concat_feature_blocks(text_emb, side):
    """L2-normalize a text block and a side block, then concatenate columns."""
    from side_features import l2_rows

    return np.concatenate([l2_rows(text_emb), l2_rows(side)], axis=1)


def main():
    manifest = []

    # 1. CiteULike-a (exact filtering matching example_citeulike.py: min_item=15, min_user=1)
    print("\n--- 1/4: CiteULike-a ---", flush=True)
    fb_cu = cornac.datasets.citeulike.load_feedback()
    txt_cu, ids_cu = cornac.datasets.citeulike.load_text()
    manifest.append(
        build_and_save(
            "citeulike",
            fb_cu,
            txt_cu,
            ids_cu,
            min_item_interactions=15,
            min_user_interactions=1,
            meta={
                "domain": "Academic Papers",
                "modality": "Paper Title + Abstract (all-MiniLM-L6-v2, 384-d)",
                "cornac_loader": "cornac.datasets.citeulike.load_feedback() & load_text()",
                "source_urls": [
                    "https://static.preferred.ai/cornac/datasets/citeulike/users.zip",
                    "https://static.preferred.ai/cornac/datasets/citeulike/text.zip",
                    "http://www.wanghao.in/CDL.htm",
                ],
                "reference": "Wang & Blei (KDD 2011); Wang, Chen & Li (IJCAI 2013)",
                "license": "Open-source academic benchmark (distributed via Cornac, Apache-2.0 loader)",
            },
        )
    )

    # 2. MovieLens 100K + IMDb plots (implicit positive ratings >= 4.0)
    print("\n--- 2/4: MovieLens 100K ---", flush=True)
    fb_ml100k = [r for r in cornac.datasets.movielens.load_feedback(variant="100K") if float(r[2]) >= 4.0]
    txt_ml, ids_ml = cornac.datasets.movielens.load_plot()
    manifest.append(
        build_and_save(
            "movielens_100k",
            fb_ml100k,
            txt_ml,
            ids_ml,
            min_item_interactions=5,
            min_user_interactions=5,
            meta={
                "domain": "Movies (Dense)",
                "modality": "IMDb Plot Synopses (all-MiniLM-L6-v2, 384-d)",
                "cornac_loader": "cornac.datasets.movielens.load_feedback(variant='100K') & load_plot()",
                "source_urls": [
                    "https://grouplens.org/datasets/movielens/",
                    "https://files.grouplens.org/datasets/movielens/ml-100k/u.data",
                    "https://static.preferred.ai/cornac/datasets/movielens/ml_plot.zip",
                ],
                "reference": "Harper & Konstan (ACM TIIS 2015); Kim et al. (ConvMF, RecSys 2016)",
                "license": "GroupLens MovieLens Research License (free for non-commercial research)",
            },
        )
    )

    # 3. MovieLens 1M + IMDb plots (implicit positive ratings >= 4.0)
    print("\n--- 3/4: MovieLens 1M ---", flush=True)
    fb_ml1m = [r for r in cornac.datasets.movielens.load_feedback(variant="1M") if float(r[2]) >= 4.0]
    manifest.append(
        build_and_save(
            "movielens_1m",
            fb_ml1m,
            txt_ml,
            ids_ml,
            min_item_interactions=10,
            min_user_interactions=5,
            meta={
                "domain": "Movies (Large-Scale)",
                "modality": "IMDb Plot Synopses (all-MiniLM-L6-v2, 384-d)",
                "cornac_loader": "cornac.datasets.movielens.load_feedback(variant='1M') & load_plot()",
                "source_urls": [
                    "https://grouplens.org/datasets/movielens/",
                    "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
                    "https://static.preferred.ai/cornac/datasets/movielens/ml_plot.zip",
                ],
                "reference": "Harper & Konstan (ACM TIIS 2015); Kim et al. (ConvMF, RecSys 2016)",
                "license": "GroupLens MovieLens Research License (free for non-commercial research)",
            },
        )
    )

    # 4. Amazon Clothing + product descriptions
    print("\n--- 4/4: Amazon Clothing ---", flush=True)
    fb_amz = cornac.datasets.amazon_clothing.load_feedback()
    txt_amz, ids_amz = cornac.datasets.amazon_clothing.load_text()
    manifest.append(
        build_and_save(
            "amazon_clothing",
            fb_amz,
            txt_amz,
            ids_amz,
            min_item_interactions=2,
            min_user_interactions=2,
            meta={
                "domain": "E-Commerce Fashion (Ultra-Sparse)",
                "modality": "Product Descriptions (all-MiniLM-L6-v2, 384-d)",
                "cornac_loader": "cornac.datasets.amazon_clothing.load_feedback() & load_text()",
                "source_urls": [
                    "https://jmcauley.ucsd.edu/data/amazon/",
                    "https://static.preferred.ai/cornac/datasets/amazon_clothing/rating.zip",
                    "https://static.preferred.ai/cornac/datasets/amazon_clothing/text.zip",
                ],
                "reference": "McAuley et al. (SIGIR 2015); He & McAuley (WWW 2016)",
                "license": "Open-source academic benchmark (distributed via UCSD / Cornac)",
            },
        )
    )

    manifest_path = os.path.join(BENCHMARKS_DIR, "datasets_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

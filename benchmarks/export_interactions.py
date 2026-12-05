"""Write the interaction cache the Rust core reads.

The cache is the filtered implicit-feedback list behind the Cornac benchmarks,
without the MiniLM embedding matrix. Filtering matches ``prepare_datasets.py``:
items must have text, then three passes of core filtering. An existing
``benchmarks/data/<name>.npz`` is preferred, so a cache produced by
``prepare_datasets.py`` is what Rust evaluates.

Output is ``benchmarks/data/<name>.rcr`` (little-endian ``RCR1`` header, then
``u32`` user and item ids in filtered feedback order).
"""
import os
import struct
import sys
from collections import Counter

import numpy as np

BENCHMARKS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BENCHMARKS_DIR, "data")

DATASETS = {
    "citeulike": dict(min_item=15, min_user=1, min_rating=None),
    "movielens_100k": dict(min_item=5, min_user=5, min_rating=4.0),
    "movielens_1m": dict(min_item=10, min_user=5, min_rating=4.0),
}


def pairs_from_npz(path):
    data = np.load(path, allow_pickle=True)
    users = [int(value) for value in data["users"].tolist()]
    items = [int(value) for value in data["items"].tolist()]
    if len(users) != len(items):
        raise ValueError(f"{path} users and items differ in length")
    return list(zip(users, items))


def filter_feedback(feedback, texts, item_ids, min_item, min_user, min_rating):
    """Same item-text join and core filter as ``prepare_datasets.build_and_save``."""
    id2text = {}
    for raw_id, text in zip(item_ids, texts):
        key = str(raw_id)
        if key not in id2text and text and str(text).strip():
            id2text[key] = str(text).strip()

    pairs = []
    for row in feedback:
        user, item = str(row[0]), str(row[1])
        rating = float(row[2]) if len(row) > 2 else 1.0
        if min_rating is not None and rating < min_rating:
            continue
        if item in id2text:
            pairs.append((user, item))

    for _ in range(3):
        item_counts = Counter(item for _, item in pairs)
        kept_items = {item for item, count in item_counts.items() if count >= min_item}
        pairs = [pair for pair in pairs if pair[1] in kept_items]
        user_counts = Counter(user for user, _ in pairs)
        kept_users = {user for user, count in user_counts.items() if count >= min_user}
        pairs = [pair for pair in pairs if pair[0] in kept_users]

    item_labels = {item: idx for idx, item in enumerate(sorted({item for _, item in pairs}))}
    user_labels = {user: idx for idx, user in enumerate(sorted({user for user, _ in pairs}))}
    return [(user_labels[user], item_labels[item]) for user, item in pairs], len(user_labels), len(item_labels)


def load_from_cornac(name, spec):
    import cornac

    if name == "citeulike":
        feedback = cornac.datasets.citeulike.load_feedback()
        texts, item_ids = cornac.datasets.citeulike.load_text()
    elif name == "movielens_100k":
        feedback = cornac.datasets.movielens.load_feedback(variant="100K")
        texts, item_ids = cornac.datasets.movielens.load_plot()
    elif name == "movielens_1m":
        feedback = cornac.datasets.movielens.load_feedback(variant="1M")
        texts, item_ids = cornac.datasets.movielens.load_plot()
    else:
        raise ValueError(name)
    return filter_feedback(
        feedback,
        texts,
        item_ids,
        spec["min_item"],
        spec["min_user"],
        spec["min_rating"],
    )


def write_rcr(path, pairs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"RCR1")
        handle.write(struct.pack("<I", len(pairs)))
        for user, item in pairs:
            handle.write(struct.pack("<II", user, item))


def export_one(name):
    spec = DATASETS[name]
    npz_path = os.path.join(DATA_DIR, f"{name}.npz")
    if os.path.exists(npz_path):
        pairs = pairs_from_npz(npz_path)
        source = npz_path
        n_users = len({user for user, _ in pairs})
        n_items = len({item for _, item in pairs})
    else:
        pairs, n_users, n_items = load_from_cornac(name, spec)
        source = "cornac"
    out_path = os.path.join(DATA_DIR, f"{name}.rcr")
    write_rcr(out_path, pairs)
    print(
        f"[{name}] pairs={len(pairs):,} users={n_users:,} items={n_items:,} "
        f"source={source} -> {out_path}",
        flush=True,
    )


def main(argv):
    names = argv[1:] or list(DATASETS)
    unknown = [name for name in names if name not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s): {', '.join(unknown)}")
    for name in names:
        export_one(name)


if __name__ == "__main__":
    main(sys.argv)

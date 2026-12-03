"""Extra item-feature blocks aligned to Cornac raw item ids.

Text embeddings stay a separate block. Each block is L2-normalized on its own
before concatenation, so a 4096-d visual vector does not drown a 384-d text vector.
"""

import os
import re

import numpy as np

# MovieLens 100K genre columns, in u.item order. MovieLens 1M uses the same names.
ML_GENRES = (
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)


def l2_rows(features):
    features = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-8)


def stack_side(item_ids, side_by_id):
    """Stack side vectors in ``item_ids`` order. Missing ids stay zero."""
    dim = len(next(iter(side_by_id.values())))
    side = np.zeros((len(item_ids), dim), dtype=np.float32)
    matched = 0
    for row, iid in enumerate(item_ids):
        vec = side_by_id.get(str(iid))
        if vec is None:
            continue
        side[row] = vec
        matched += 1
    return side, matched


def movielens_side_by_id(variant):
    """Genre indicators plus a scaled release year, keyed by raw movie id."""
    variant = variant.lower()
    if variant in ("100k", "movielens_100k"):
        table = _parse_ml100k_item(_cached_u_item())
    elif variant in ("1m", "movielens_1m"):
        table = _parse_ml1m_movies(_cached_movies_dat())
    else:
        raise ValueError(f"Unsupported MovieLens variant {variant!r}")
    return table


def amazon_visual_by_id():
    """Precomputed CNN visual features shipped with Cornac's Amazon Clothing build."""
    import cornac.datasets.amazon_clothing as amazon
    from cornac.data.reader import read_text

    features, item_ids = amazon.load_visual_feature()
    if isinstance(item_ids, tuple):
        item_ids = item_ids[0]
    # load_visual_feature passes the id file through read_text without a separator,
    # so item_ids is a list of raw id strings. Guard the other return shape.
    if item_ids and isinstance(item_ids[0], (tuple, list)):
        item_ids = [row[0] for row in item_ids]
    features = np.asarray(features, dtype=np.float32)
    if len(item_ids) != features.shape[0]:
        # Some Cornac builds return read_text(path) with sep omitted as one list.
        # If that list was itself wrapped, flatten once.
        flat = list(item_ids)
        if len(flat) != features.shape[0]:
            raise ValueError(
                f"Amazon visual features have {features.shape[0]} rows but {len(flat)} ids"
            )
        item_ids = flat
    return {str(iid): features[row] for row, iid in enumerate(item_ids)}


def _cached_u_item():
    from cornac.utils import cache

    return cache(
        url="https://files.grouplens.org/datasets/movielens/ml-100k/u.item",
        unzip=False,
        relative_path="ml-100k/u.item",
    )


def _cached_movies_dat():
    from cornac.utils import cache

    ratings = cache(
        url="https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        unzip=True,
        relative_path="ml-1m/ratings.dat",
    )
    return os.path.join(os.path.dirname(ratings), "movies.dat")


def _genre_year_vector(flags, year):
    vec = np.zeros(len(ML_GENRES) + 1, dtype=np.float32)
    vec[: len(ML_GENRES)] = flags
    if year:
        vec[-1] = (float(year) - 1920.0) / 100.0
    return vec


def _parse_ml100k_item(path):
    table = {}
    with open(path, encoding="latin-1") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 5 + len(ML_GENRES):
                continue
            flags = np.array([float(part) for part in parts[-len(ML_GENRES) :]], dtype=np.float32)
            year = _year_from_text(parts[2]) or _year_from_text(parts[1])
            table[str(parts[0])] = _genre_year_vector(flags, year)
    return table


def _parse_ml1m_movies(path):
    genre_index = {name.lower(): i for i, name in enumerate(ML_GENRES)}
    table = {}
    with open(path, encoding="latin-1") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("::")
            if len(parts) < 3:
                continue
            flags = np.zeros(len(ML_GENRES), dtype=np.float32)
            for name in parts[2].split("|"):
                idx = genre_index.get(name.strip().lower())
                if idx is not None:
                    flags[idx] = 1.0
            table[str(parts[0])] = _genre_year_vector(flags, _year_from_text(parts[1]))
    return table


def _year_from_text(text):
    match = re.search(r"(19|20)\d{2}", text or "")
    return int(match.group(0)) if match else None

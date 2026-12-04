# NeighborRec

NeighborRec is a sparse item–item recommender for implicit feedback. It answers a retrieval question: given the items a user already touched, which other items are worth scoring?

ContentVAE, in the parent directory, trains a content-aware ranking model in Python. Its collaborative bridge builds a dense item–item matrix and skips that step once the catalog passes `max_collab_items` (20,000). NeighborRec is the piece that still works at that size. It never allocates an item-by-item matrix. Each item keeps a fixed list of cosine neighbors, and one finished index can be shared across threads with `Arc` and no lock.

Use it as the candidate generator in front of a ranker. NeighborRec does not score cold-start items from text or images. That remains ContentVAE's job: retrieve a few hundred warm neighbors here, then rerank those candidates, including brand-new items, with the Python model.

## Algorithm

Interactions are binary. A repeated `(user, item)` pair counts once. Each user's history keeps the last `max_items_per_user` distinct items in input order (default 500), so a power user cannot explode the co-occurrence loop.

For items `i` and `j`, with `c` users who touched both and degrees `d_i`, `d_j`:

```text
cosine = c / sqrt(d_i * d_j)
weight = cosine                         if shrink = 0
weight = cosine * c / (c + shrink)      otherwise
```

Each item stores its top `neighbors` weights (default 50) at or above `min_cooc`. A query history `H` scores a candidate `j` as the sum of those weights over `i` in `H`, then drops anything already in `H`. Ties break by item id. Truncation is not symmetric: `i` can list `j` even when `j` did not keep `i`.

## Run

Rust 1.85 or newer (the pinned Clap release needs it).

```bash
cd neighborrec
cargo test
cargo run --release -- build \
  --input data/sample_interactions.csv \
  --output /tmp/neighborrec-sample.nkn
cargo run --release -- recommend \
  --index /tmp/neighborrec-sample.nkn \
  --user u6 --n 5
cargo run --release -- recommend \
  --index /tmp/neighborrec-sample.nkn \
  --items A --n 5
```

The sample file has two communities. `u6` has only touched `E`, so the model returns `F`. A history of `A` returns `B`, then `C` and `D`.

```text
F    0.816497

B    1.000000
C    0.577350
D    0.577350
```

`build` prints user, item, interaction, and neighbor-link counts to stderr. `recommend` prints `item<TAB>score`. Pass `--user` or `--items`, not both.

## Library

```rust
use neighborrec::{BuildConfig, Index};

fn main() -> Result<(), neighborrec::Error> {
    let pairs = [("u1", "a"), ("u1", "b"), ("u2", "a"), ("u2", "b")];
    let index = Index::build(pairs, &BuildConfig::default())?;
    let top = index.recommend(["a"], 10);
    index.save(std::path::Path::new("index.nkn"))?;
    println!("{}", top[0].item_id);
    Ok(())
}
```

The on-disk format starts with the bytes `NKN1`. `Index::load` rejects a truncated or unknown file instead of scoring garbage.

## Large catalog

`cargo run --release --example scale_catalog` builds a 40,000-id catalog: 20,000 background users with 15 random items each, plus 200 users who all touched items `i0` and `i1`. The example checks that `i0`'s strongest neighbor is `i1`.

On one release run that produced 39,976 observed items and 303,000 interactions:

| | |
|---|---:|
| Neighbor lists | 1,968,416 links, 15.02 MiB |
| Dense `f32` item–item matrix | 5.95 GiB |
| Payload / dense matrix | 0.0025 |
| Build | about 200 ms |
| 1,000 user queries | 108 ms |
| Process RSS after the raw pairs were dropped | about 122 MiB |

Timing will move with the machine. The payload ratio should not: the index stores `neighbors × items` links, not `items²` cells.

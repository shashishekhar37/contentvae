# Sequel

Sequel recommends the **next item in a session**. Training data is an ordered sequence per session (`session,item` rows). The model stores forward transitions: what tended to come after an item, with earlier steps faded by a decay. A query is the session so far, and the score is a recency-weighted average of those transitions.

An empty session returns the most frequent items. A non-empty session can mix in a little popularity so a frequent item stays visible beside a real transition.

## Score

For a query `h1 … hk` and a candidate `j` that is not already in the query:

```text
weight(gap) = decay ^ (gap - 1)
P(j | i)    = transition mass i→j / mass leaving i
Z           = sum of weight(age) over query items the model knows
transition  = sum_s weight(age_s) * P(j | h_s) / Z
score       = (1 - popularity_mix) * transition + popularity_mix * popularity(j)
```

`age` is 0 for the latest item. `popularity` is the item's event count divided by the count of the most frequent item. Each item keeps at most `transitions` outgoing links (default 50). Sessions longer than `max_session_len` (default 100) keep their latest events.

## Run

Rust 1.85 or newer.

```bash
cd sequelrec
cargo test
cargo run --release -- build \
  --input data/sample_sessions.csv \
  --output /tmp/sequel.seq1
cargo run --release -- recommend \
  --index /tmp/sequel.seq1 \
  --items "home, world" --n 3
cargo run --release -- serve \
  --index /tmp/sequel.seq1 \
  --bind 127.0.0.1:8787
```

The sample file has news, jazz, and shop sessions. With the default decay `0.6` and popularity mix `0.05`:

```text
home, world  →  weather  0.583008, sports 0.194336
jazz, piano  →  solo     0.509896, trio   0.254948
shoes        →  socks    0.716071, laces  0.296429
(empty)      →  home     1.000000, world  1.000000
```

`recommend` prints `item<TAB>score`. Pass `--session`, `--items`, or neither for the popularity list. `--keep-seen` leaves query items in the ranking.

The page at `http://127.0.0.1:8787` posts to `POST /api/recommend`:

```json
{"items":["home","world"],"n":8}
```

## Library

```rust
use sequelrec::{BuildConfig, Index};

fn main() -> Result<(), sequelrec::Error> {
    let sessions = [
        ("s1", vec!["a", "b", "c"]),
        ("s2", vec!["a", "b", "c"]),
    ];
    let mut config = BuildConfig::default();
    config.popularity_mix = 0.0;
    let index = Index::build(sessions, &config)?;
    let next = index.recommend(["a", "b"], 1, true);
    println!("{}", next[0].item_id);
    index.save(std::path::Path::new("sequel.seq1"))?;
    Ok(())
}
```

The file format starts with the bytes `SEQ1`. `Index::load` rejects a file without that header.

## Scale

`cargo run --release --example scale_sessions` builds 8,000 sessions. Each one starts with the step `i10 → i11`, then six random items. The example checks that `i10`'s top next item is `i11`.

One release run: 1,982 items, 64,000 events, 92,409 stored transitions (0.71 MiB), built in about 20 ms. One thousand queries took about 5 ms. Resident memory after dropping the raw sessions was about 14 MiB.

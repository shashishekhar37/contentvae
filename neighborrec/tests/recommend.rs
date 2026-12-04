use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use neighborrec::{parse_interactions_csv, BuildConfig, Error, Index};

fn sample() -> Vec<(&'static str, &'static str)> {
    vec![
        ("u1", "A"),
        ("u1", "B"),
        ("u1", "C"),
        ("u2", "A"),
        ("u2", "B"),
        ("u3", "A"),
        ("u3", "B"),
        ("u3", "D"),
        ("u4", "E"),
        ("u4", "F"),
        ("u5", "E"),
        ("u5", "F"),
        ("u6", "E"),
    ]
}

fn build(pairs: &[(&str, &str)], config: BuildConfig) -> Index {
    Index::build(pairs.iter().copied(), &config).unwrap()
}

fn cosine(cooc: f64, deg_i: f64, deg_j: f64) -> f64 {
    let raw = cooc / (deg_i * deg_j).sqrt();
    f64::from(raw as f32)
}

fn assert_close(actual: f64, expected: f64) {
    let diff = (actual - expected).abs();
    assert!(diff < 1e-6, "{actual} != {expected}");
}

fn temp_index(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("neighborrec-{name}-{nanos}.nkn"))
}

#[test]
fn strong_overlap_outranks_a_single_cooccurrence() {
    let index = build(&sample(), BuildConfig::default());
    let recs = index.recommend(["A"], 5);
    let ids: Vec<_> = recs.iter().map(|rec| rec.item_id.as_str()).collect();
    assert_eq!(ids, ["B", "C", "D"]);
    assert_close(recs[0].score, cosine(3.0, 3.0, 3.0));
    assert_close(recs[1].score, cosine(1.0, 3.0, 1.0));
    assert_close(recs[2].score, cosine(1.0, 3.0, 1.0));
    assert!(!ids.contains(&"E") && !ids.contains(&"F"));
}

#[test]
fn seen_items_are_excluded_from_a_user_history() {
    let index = build(&sample(), BuildConfig::default());
    let recs = index.recommend_user("u1", 10).unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].item_id, "D");
    assert_close(recs[0].score, cosine(1.0, 3.0, 1.0) * 2.0);
}

#[test]
fn repeated_pairs_stay_binary() {
    let mut doubled = sample();
    doubled.extend_from_slice(&[("u1", "A"), ("u1", "A"), ("u2", "B")]);
    let once = build(&sample(), config(false));
    let twice = build(&doubled, config(false));
    assert_eq!(once.stats().interactions, twice.stats().interactions);
    assert_eq!(
        once.recommend(["A"], 3)
            .into_iter()
            .map(|rec| rec.item_id)
            .collect::<Vec<_>>(),
        twice
            .recommend(["A"], 3)
            .into_iter()
            .map(|rec| rec.item_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn min_cooc_drops_one_off_pairs() {
    let index = build(
        &sample(),
        BuildConfig {
            min_cooc: 2,
            ..config(false)
        },
    );
    let recs = index.recommend(["A"], 5);
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].item_id, "B");
    assert!(index.item_neighbors("C").unwrap().is_empty());
    assert_eq!(index.item_neighbors("E").unwrap()[0].item_id, "F");
}

#[test]
fn shrink_keeps_the_stronger_pair_ahead() {
    let index = build(
        &sample(),
        BuildConfig {
            shrink: 10.0,
            ..config(false)
        },
    );
    let recs = index.recommend(["A"], 3);
    assert_eq!(recs[0].item_id, "B");
    assert!(recs[0].score > recs[1].score);
    let pure = cosine(3.0, 3.0, 3.0);
    assert!(recs[0].score < pure);
}

#[test]
fn history_cap_keeps_the_latest_items() {
    let pairs = [
        ("long", "old_a"),
        ("long", "old_b"),
        ("long", "recent_a"),
        ("long", "recent_b"),
        ("other", "old_a"),
        ("other", "other_item"),
    ];
    let index = build(
        &pairs,
        BuildConfig {
            max_items_per_user: 2,
            ..config(false)
        },
    );
    assert_eq!(index.stats().interactions, 4);
    assert!(index.item_neighbors("old_b").is_none());
    let old = index.item_neighbors("old_a").unwrap();
    assert_eq!(old.len(), 1);
    assert_eq!(old[0].item_id, "other_item");
    let recent = index.item_neighbors("recent_a").unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].item_id, "recent_b");
}

#[test]
fn truncated_graph_is_asymmetric() {
    let mut pairs = Vec::new();
    for user in 0..10 {
        pairs.push((format!("u{user}"), "P".to_owned()));
        pairs.push((format!("u{user}"), "Z".to_owned()));
    }
    pairs.push(("rare".to_owned(), "P".to_owned()));
    pairs.push(("rare".to_owned(), "R".to_owned()));
    let index = Index::build(
        pairs
            .iter()
            .map(|(user, item)| (user.as_str(), item.as_str())),
        &BuildConfig {
            neighbors: 1,
            ..config(false)
        },
    )
    .unwrap();
    assert_eq!(index.item_neighbors("P").unwrap()[0].item_id, "Z");
    assert_eq!(index.item_neighbors("R").unwrap()[0].item_id, "P");
    assert_eq!(index.recommend(["R"], 1)[0].item_id, "P");
    assert_eq!(index.recommend(["P"], 1)[0].item_id, "Z");
}

#[test]
fn parallel_build_matches_sequential_build() {
    let left = build(&sample(), config(false));
    let right = build(&sample(), config(true));
    for item in ["A", "B", "C", "D", "E", "F"] {
        let left_ids = neighbor_bits(&left, item);
        let right_ids = neighbor_bits(&right, item);
        assert_eq!(left_ids, right_ids, "{item}");
    }
    assert_eq!(
        left.recommend_user("u6", 3).unwrap(),
        right.recommend_user("u6", 3).unwrap()
    );
}

#[test]
fn save_and_load_roundtrip() {
    let index = build(&sample(), BuildConfig::default());
    let path = temp_index("roundtrip");
    index.save(&path).unwrap();
    let loaded = Index::load(&path).unwrap();
    fs::remove_file(&path).unwrap();
    assert_eq!(index.stats(), loaded.stats());
    assert_eq!(
        index.recommend_user("u3", 5).unwrap(),
        loaded.recommend_user("u3", 5).unwrap()
    );
}

#[test]
fn corrupt_index_is_rejected() {
    let path = temp_index("corrupt");
    fs::write(&path, b"not an index").unwrap();
    let err = Index::load(&path).unwrap_err();
    fs::remove_file(&path).unwrap();
    assert!(matches!(err, Error::BadIndex(_)));
}

#[test]
fn csv_header_comments_and_whitespace_parse() {
    let text = "\u{feff}# comment\n\nuser,item\n\nu1, A \n u2, B\n";
    let rows = parse_interactions_csv(text).unwrap();
    assert_eq!(
        rows,
        vec![
            ("u1".to_owned(), "A".to_owned()),
            ("u2".to_owned(), "B".to_owned())
        ]
    );
}

#[test]
fn csv_rejects_a_wide_row_and_an_empty_file() {
    let err = parse_interactions_csv("u1,A,extra\n").unwrap_err();
    assert!(matches!(err, Error::Csv { line: 1, .. }));
    assert!(matches!(
        parse_interactions_csv("# nothing\n").unwrap_err(),
        Error::EmptyInput
    ));
}

#[test]
fn unknown_user_and_empty_queries() {
    let index = build(&sample(), config(false));
    assert!(matches!(
        index.recommend_user("missing", 5).unwrap_err(),
        Error::UnknownUser(_)
    ));
    assert!(index.recommend(["missing", "A"], 0).is_empty());
    assert_eq!(index.recommend(["missing"], 5).len(), 0);
    let recs = index.recommend(["missing", "E"], 5);
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].item_id, "F");
}

#[test]
fn neighbor_lists_never_exceed_the_cap_or_include_self() {
    let mut pairs = Vec::new();
    for user in 0..40 {
        for item in 0..15 {
            pairs.push((format!("u{user}"), format!("i{item}")));
        }
    }
    let index = Index::build(
        pairs
            .iter()
            .map(|(user, item)| (user.as_str(), item.as_str())),
        &BuildConfig {
            neighbors: 5,
            ..config(true)
        },
    )
    .unwrap();
    let stats = index.stats();
    assert!(stats.neighbor_links <= stats.items * stats.neighbors_per_item);
    assert!(stats.neighbor_links > 0);
    for item in 0..15 {
        let neighbors = index.item_neighbors(&format!("i{item}")).unwrap();
        assert!(neighbors.len() <= 5);
        assert!(neighbors
            .iter()
            .all(|neighbor| neighbor.item_id != format!("i{item}")));
    }
}

#[test]
fn shared_index_serves_concurrent_readers() {
    let index = Arc::new(build(&sample(), BuildConfig::default()));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let index = Arc::clone(&index);
        handles.push(std::thread::spawn(move || index.recommend(["A"], 3)));
    }
    let expected = index.recommend(["A"], 3);
    for handle in handles {
        assert_eq!(handle.join().unwrap(), expected);
    }
}

#[test]
fn index_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Index>();
}

#[test]
fn invalid_config_and_empty_input_fail() {
    let err = Index::build(Vec::<(&str, &str)>::new(), &BuildConfig::default()).unwrap_err();
    assert!(matches!(err, Error::EmptyInput));
    let err = Index::build(
        [("u", "i")],
        &BuildConfig {
            shrink: f64::NAN,
            ..BuildConfig::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
    let err = Index::build([("", "i")], &BuildConfig::default()).unwrap_err();
    assert!(matches!(err, Error::InvalidInteraction(_)));
}

fn config(parallel: bool) -> BuildConfig {
    BuildConfig {
        parallel,
        ..BuildConfig::default()
    }
}

fn neighbor_bits(index: &Index, item: &str) -> Vec<(String, u32)> {
    index
        .item_neighbors(item)
        .unwrap()
        .into_iter()
        .map(|neighbor| (neighbor.item_id, (neighbor.score as f32).to_bits()))
        .collect()
}

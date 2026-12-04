use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use sequelrec::{parse_events_csv, BuildConfig, Error, Index};

fn config(parallel: bool) -> BuildConfig {
    BuildConfig {
        decay: 0.5,
        popularity_mix: 0.0,
        parallel,
        ..BuildConfig::default()
    }
}

fn train(sessions: Vec<(&str, Vec<&str>)>, config: BuildConfig) -> Index {
    Index::build(sessions, &config).unwrap()
}

fn ids(index: &Index, items: &[&str]) -> Vec<String> {
    index
        .recommend(items.iter().copied(), 5, true)
        .into_iter()
        .map(|item| item.item_id)
        .collect()
}

fn temp_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("sequelrec-{name}-{nanos}.seq1"))
}

#[test]
fn immediate_next_item_outranks_a_later_one() {
    let index = train(
        vec![
            ("s1", vec!["A", "B", "C"]),
            ("s2", vec!["A", "B", "C"]),
            ("s3", vec!["A", "B", "C"]),
            ("s4", vec!["A", "C"]),
        ],
        config(false),
    );
    assert_eq!(ids(&index, &["A"]), vec!["B".to_owned(), "C".to_owned()]);
}

#[test]
fn the_latest_item_changes_what_comes_next() {
    let index = train(
        vec![
            ("s1", vec!["A", "B", "C"]),
            ("s2", vec!["A", "B", "C"]),
            ("s3", vec!["A", "B", "D"]),
        ],
        config(false),
    );
    assert_eq!(
        ids(&index, &["A"]),
        vec!["B".to_owned(), "C".to_owned(), "D".to_owned()]
    );
    assert_eq!(ids(&index, &["A", "B"])[0], "C");
    let recs = index.recommend(["A", "B"], 2, true);
    assert_eq!(recs[0].item_id, "C");
    assert_eq!(recs[1].item_id, "D");
    assert!(recs[0].score > recs[1].score);
}

#[test]
fn transitions_point_forward_only() {
    let index = train(
        vec![("s1", vec!["B", "A"]), ("s2", vec!["B", "A"])],
        config(false),
    );
    assert_eq!(ids(&index, &["B"]), vec!["A".to_owned()]);
    assert!(index.recommend(["A"], 5, true).is_empty());
    assert!(index.transitions_from("A").unwrap().is_empty());
    assert_eq!(index.transitions_from("B").unwrap()[0].item_id, "A");
}

#[test]
fn last_step_dominates_a_small_decay() {
    let mut cfg = config(false);
    cfg.decay = 0.1;
    let mut sessions = Vec::new();
    for idx in 0..10 {
        sessions.push((format!("a{idx}"), vec!["A".to_owned(), "Z".to_owned()]));
        sessions.push((format!("b{idx}"), vec!["B".to_owned(), "Y".to_owned()]));
    }
    let index = Index::build(
        sessions
            .iter()
            .map(|(session, items)| (session.as_str(), items.iter().map(String::as_str).collect())),
        &cfg,
    )
    .unwrap();
    let recs = index.recommend(["A", "B"], 2, true);
    assert_eq!(recs[0].item_id, "Y");
    assert_eq!(recs[1].item_id, "Z");
    assert!(recs[0].score > recs[1].score * 2.0);
}

#[test]
fn full_decay_keeps_both_steps() {
    let mut cfg = config(false);
    cfg.decay = 1.0;
    let mut sessions = Vec::new();
    for idx in 0..10 {
        sessions.push((format!("a{idx}"), vec!["A".to_owned(), "Z".to_owned()]));
        sessions.push((format!("b{idx}"), vec!["B".to_owned(), "Y".to_owned()]));
    }
    let index = Index::build(
        sessions
            .iter()
            .map(|(session, items)| (session.as_str(), items.iter().map(String::as_str).collect())),
        &cfg,
    )
    .unwrap();
    let recs = index.recommend(["A", "B"], 2, true);
    assert!((recs[0].score - recs[1].score).abs() < 1e-5);
}

#[test]
fn empty_query_returns_popularity() {
    let index = train(
        vec![
            ("s1", vec!["A", "B"]),
            ("s2", vec!["A", "B"]),
            ("s3", vec!["A", "C"]),
        ],
        config(false),
    );
    let recs = index.recommend(Vec::<&str>::new(), 3, true);
    assert_eq!(recs[0].item_id, "A");
    assert!(recs[0].score >= recs[1].score);
}

#[test]
fn unknown_prefix_falls_back_to_popularity() {
    let index = train(
        vec![("s1", vec!["A", "B"]), ("s2", vec!["A", "B"])],
        config(false),
    );
    let recs = index.recommend(["missing"], 2, true);
    assert_eq!(recs[0].item_id, "A");
}

#[test]
fn seen_items_are_left_out() {
    let index = train(
        vec![("s1", vec!["A", "B", "A"]), ("s2", vec!["A", "B"])],
        config(false),
    );
    let hidden = index.recommend(["A"], 5, true);
    assert!(hidden.iter().all(|item| item.item_id != "A"));
    let kept = index.recommend(["A"], 5, false);
    assert_eq!(kept[0].item_id, "B");
}

#[test]
fn length_cap_keeps_the_tail() {
    let index = train(
        vec![
            ("long", vec!["old", "recentA", "recentB"]),
            ("other", vec!["old", "other"]),
        ],
        BuildConfig {
            max_session_len: 2,
            ..config(false)
        },
    );
    assert!(index
        .transitions_from("old")
        .unwrap()
        .iter()
        .all(|item| item.item_id != "recentA"));
    assert_eq!(
        index.transitions_from("recentA").unwrap()[0].item_id,
        "recentB"
    );
    assert_eq!(index.stats().events, 4);
}

#[test]
fn truncation_keeps_the_strongest_step() {
    let mut sessions = Vec::new();
    for idx in 0..6 {
        sessions.push((format!("s{idx}"), vec!["A".to_owned(), "B".to_owned()]));
    }
    sessions.push(("once".to_owned(), vec!["A".to_owned(), "C".to_owned()]));
    let index = Index::build(
        sessions
            .iter()
            .map(|(session, items)| (session.as_str(), items.iter().map(String::as_str).collect())),
        &BuildConfig {
            transitions: 1,
            ..config(false)
        },
    )
    .unwrap();
    let edges = index.transitions_from("A").unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].item_id, "B");
}

#[test]
fn parallel_build_matches_sequential_build() {
    let sessions = vec![
        ("s1", vec!["A", "B", "C"]),
        ("s2", vec!["A", "B", "D"]),
        ("s3", vec!["B", "C"]),
        ("s4", vec!["E", "F"]),
    ];
    let left = train(sessions.clone(), config(false));
    let right = train(sessions, config(true));
    for item in ["A", "B", "C", "D", "E", "F"] {
        assert_eq!(
            neighbor_bits(&left, item),
            neighbor_bits(&right, item),
            "{item}"
        );
    }
    assert_eq!(
        left.recommend(["A", "B"], 3, true),
        right.recommend(["A", "B"], 3, true)
    );
}

#[test]
fn save_and_load_roundtrip() {
    let index = train(
        vec![("s1", vec!["A", "B", "C"]), ("s2", vec!["A", "B"])],
        BuildConfig::default(),
    );
    let path = temp_path("roundtrip");
    index.save(&path).unwrap();
    let loaded = Index::load(&path).unwrap();
    fs::remove_file(&path).unwrap();
    assert_eq!(index.stats(), loaded.stats());
    assert_eq!(
        index.recommend(["A"], 3, true),
        loaded.recommend(["A"], 3, true)
    );
}

#[test]
fn corrupt_model_is_rejected() {
    let path = temp_path("corrupt");
    fs::write(&path, b"not a model").unwrap();
    let err = Index::load(&path).unwrap_err();
    fs::remove_file(&path).unwrap();
    assert!(matches!(err, Error::BadIndex(_)));
}

#[test]
fn csv_header_comments_and_whitespace_parse() {
    let text = "\u{feff}# note\n\nsession,item\n\ns1, A \n";
    let rows = parse_events_csv(text).unwrap();
    assert_eq!(rows, vec![("s1".to_owned(), "A".to_owned())]);
}

#[test]
fn csv_rejects_a_wide_row_and_an_empty_file() {
    let err = parse_events_csv("s1,A,extra\n").unwrap_err();
    assert!(matches!(err, Error::Csv { line: 1, .. }));
    assert!(matches!(
        parse_events_csv("# nothing\n").unwrap_err(),
        Error::EmptyInput
    ));
}

#[test]
fn events_for_one_session_append_in_order() {
    let index = Index::build_events(
        [("s", "A"), ("s", "B"), ("s", "C"), ("s", "B")],
        &config(false),
    )
    .unwrap();
    assert_eq!(index.recommend(["A", "B"], 1, true)[0].item_id, "C");
    assert!(matches!(
        index.recommend_session("missing", 1, true).unwrap_err(),
        Error::UnknownSession(_)
    ));
}

#[test]
fn shared_model_serves_concurrent_readers() {
    let index = Arc::new(train(
        vec![("s1", vec!["A", "B"]), ("s2", vec!["A", "B", "C"])],
        config(true),
    ));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let index = Arc::clone(&index);
        handles.push(std::thread::spawn(move || index.recommend(["A"], 2, true)));
    }
    let expected = index.recommend(["A"], 2, true);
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
    let err = Index::build(Vec::<(&str, Vec<&str>)>::new(), &BuildConfig::default()).unwrap_err();
    assert!(matches!(err, Error::EmptyInput));
    let err = Index::build(
        [("s", vec!["A"])],
        &BuildConfig {
            decay: 0.0,
            ..BuildConfig::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
    let err = Index::build_events([("", "A")], &BuildConfig::default()).unwrap_err();
    assert!(matches!(err, Error::InvalidEvent(_)));
}

fn neighbor_bits(index: &Index, item: &str) -> Vec<(String, u32)> {
    index
        .transitions_from(item)
        .unwrap()
        .into_iter()
        .map(|edge| (edge.item_id, (edge.score as f32).to_bits()))
        .collect()
}

//! Learn next-item transitions for thousands of sessions and check a planted step.
//!
//! Every session starts `10, 11`, then wanders. The top recommendation after
//! item 10 has to be item 11.

use std::time::Instant;

use sequelrec::{BuildConfig, Index};

const SESSIONS: usize = 8_000;
const TAIL: usize = 6;
const ITEMS: u64 = 2_000;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0
    }

    fn gen_range(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn main() {
    let mut rng = Lcg(42);
    let mut sessions = Vec::with_capacity(SESSIONS);
    for session in 0..SESSIONS {
        let mut items = Vec::with_capacity(2 + TAIL);
        items.push("i10".to_owned());
        items.push("i11".to_owned());
        for _ in 0..TAIL {
            let item = rng.gen_range(ITEMS - 20) + 20;
            items.push(format!("i{item}"));
        }
        sessions.push((format!("s{session}"), items));
    }

    let started = Instant::now();
    let index = Index::build(
        sessions
            .iter()
            .map(|(session, items)| (session.as_str(), items.clone())),
        &BuildConfig {
            popularity_mix: 0.0,
            parallel: true,
            ..BuildConfig::default()
        },
    )
    .expect("build model");
    drop(sessions);
    let build_ms = started.elapsed().as_millis();

    let next = index.recommend(["i10"], 5, true);
    assert_eq!(next[0].item_id, "i11", "planted step should rank first");

    let query_started = Instant::now();
    let mut returned = 0usize;
    for _ in 0..1_000 {
        returned += index.recommend(["i10", "i11"], 10, true).len();
    }
    let query_ms = query_started.elapsed().as_millis();
    let stats = index.stats();
    println!("sessions={}", stats.sessions);
    println!("items={}", stats.items);
    println!("events={}", stats.events);
    println!("transitions={}", stats.transitions);
    println!(
        "transition_payload_mib={:.2}",
        index.transition_payload_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!("build_ms={build_ms}");
    println!("thousand_queries_ms={query_ms}");
    println!("candidates_returned={returned}");
    println!("top_after_i10={}", next[0].item_id);
    println!("rss_kib={}", rss_kib());
    assert!(returned > 0);
}

fn rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse().ok())
        .unwrap_or(0)
}

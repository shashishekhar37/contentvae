//! Build a 40k-item catalog and check a planted neighborhood.
//!
//! A dense f32 item–item matrix at this size is about 6 GiB. NeighborRec stores
//! a capped neighbor list instead, then checks that 200 users who all touched
//! the same pair make those two items each other's strongest neighbor.

use std::collections::HashSet;
use std::time::Instant;

use neighborrec::{BuildConfig, Index};

const ITEMS: u64 = 40_000;
const BACKGROUND_USERS: u64 = 20_000;
const PLANTED_USERS: u64 = 200;
const HISTORY: usize = 15;
const NEIGHBORS: usize = 50;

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
    let mut pairs =
        Vec::with_capacity((BACKGROUND_USERS as usize + PLANTED_USERS as usize) * HISTORY);

    for user in 0..BACKGROUND_USERS {
        let mut chosen = HashSet::with_capacity(HISTORY);
        while chosen.len() < HISTORY {
            chosen.insert(rng.gen_range(ITEMS));
        }
        for item in chosen {
            pairs.push((format!("u{user}"), format!("i{item}")));
        }
    }
    for user in 0..PLANTED_USERS {
        let mut chosen = HashSet::from([0u64, 1u64]);
        while chosen.len() < HISTORY {
            chosen.insert(2 + rng.gen_range(ITEMS - 2));
        }
        for item in chosen {
            pairs.push((format!("plant{user}"), format!("i{item}")));
        }
    }

    let started = Instant::now();
    let index = Index::build(
        pairs
            .iter()
            .map(|(user, item)| (user.as_str(), item.as_str())),
        &BuildConfig {
            neighbors: NEIGHBORS,
            parallel: true,
            ..BuildConfig::default()
        },
    )
    .expect("build index");
    drop(pairs);
    let build_ms = started.elapsed().as_millis();
    let stats = index.stats();

    let top = index
        .item_neighbors("i0")
        .expect("planted item")
        .into_iter()
        .next()
        .expect("neighbor");
    assert_eq!(top.item_id, "i1", "planted pair should be the top neighbor");

    let query_started = Instant::now();
    let mut returned = 0usize;
    for user in 0..1_000 {
        returned += index
            .recommend_user(&format!("u{user}"), 10)
            .expect("user")
            .len();
    }
    let query_ms = query_started.elapsed().as_millis();

    let dense_bytes = (stats.items as u128) * (stats.items as u128) * 4;
    let payload = index.neighbor_payload_bytes() as u128;
    println!("users={}", stats.users);
    println!("items={}", stats.items);
    println!("interactions={}", stats.interactions);
    println!("neighbor_links={}", stats.neighbor_links);
    println!(
        "neighbor_payload_mib={:.2}",
        payload as f64 / (1024.0 * 1024.0)
    );
    println!(
        "dense_f32_matrix_gib={:.2}",
        dense_bytes as f64 / 1024.0_f64.powi(3)
    );
    println!(
        "payload_over_dense={:.6}",
        payload as f64 / dense_bytes as f64
    );
    println!("build_ms={build_ms}");
    println!("thousand_queries_ms={query_ms}");
    println!("candidates_returned={returned}");
    println!("rss_kib={}", rss_kib());
    assert!(
        payload * 20 < dense_bytes,
        "neighbor lists should be far smaller than a dense matrix"
    );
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

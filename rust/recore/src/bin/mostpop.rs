//! Compare Rust MostPop NDCG@10 with the published Cornac warm-start runs.
//!
//! ```text
//! python benchmarks/export_interactions.py
//! cargo run --manifest-path rust/Cargo.toml --release --bin recore-mostpop -- \
//!     --check --data-dir benchmarks/data --runs results/benchmarks/runs
//! ```

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use recore::{evaluate_mostpop, load_rcr, warm_mostpop_metric, Error};

const DATASETS: &[&str] = &["citeulike", "movielens_100k", "movielens_1m"];
const SEEDS: &[u32] = &[42, 1, 2, 3, 4];
/// Published MovieLens 100K per-seed values sit about 0.0003 away from a fresh
/// Cornac 3.3.1 run on the same filters. MostPop tie-breaking moves one
/// CiteULike seed by about 0.0001. 5e-4 covers both and still rejects a real
/// split or metric bug, which moves NDCG@10 by thousandths.
const PUBLISHED_TOLERANCE: f64 = 5e-4;

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(err) => {
            eprintln!("recore-mostpop: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, Error> {
    let args = Cli::parse()?;
    println!(
        "{:<16} {:>4} {:>10} {:>10} {:>10} {:>10} {:>10}  status",
        "dataset", "seed", "ndcg@10", "published", "delta", "recall@10", "published"
    );
    let mut checked = 0usize;
    let mut within = 0usize;
    for name in &args.datasets {
        let path = args.data_dir.join(format!("{name}.rcr"));
        let interactions = load_rcr(&path)?;
        for &seed in &args.seeds {
            let report = evaluate_mostpop(&interactions, 0.2, seed, 10)?;
            let run_path = args.runs.join(format!("{name}_seed{seed}.json"));
            let json = std::fs::read_to_string(&run_path).map_err(|source| Error::Io {
                path: run_path.clone(),
                source,
            })?;
            let published_ndcg = warm_mostpop_metric(&json, "NDCG@10")?;
            let published_recall = warm_mostpop_metric(&json, "Recall@10")?;
            let delta = report.ndcg - published_ndcg;
            let ok = delta.abs() <= PUBLISHED_TOLERANCE;
            checked += 1;
            if ok {
                within += 1;
            }
            println!(
                "{:<16} {:>4} {:>10.6} {:>10.4} {:>+10.6} {:>10.6} {:>10.4}  {}",
                name,
                seed,
                report.ndcg,
                published_ndcg,
                delta,
                report.recall,
                published_recall,
                if ok { "ok" } else { "MISS" }
            );
        }
    }
    println!("{within}/{checked} within {PUBLISHED_TOLERANCE:.4} of the published NDCG@10");
    Ok(within == checked && checked > 0)
}

struct Cli {
    data_dir: PathBuf,
    runs: PathBuf,
    datasets: Vec<String>,
    seeds: Vec<u32>,
}

impl Cli {
    fn parse() -> Result<Self, Error> {
        let mut args = env::args().skip(1);
        let mut data_dir = None;
        let mut runs = None;
        let mut datasets = Vec::new();
        let mut seeds = Vec::new();
        let mut check = false;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--check" => check = true,
                "--data-dir" => {
                    data_dir = Some(PathBuf::from(next_value(&mut args, "--data-dir")?));
                }
                "--runs" => {
                    runs = Some(PathBuf::from(next_value(&mut args, "--runs")?));
                }
                "--seeds" => {
                    let raw = next_value(&mut args, "--seeds")?;
                    for part in raw.split(',') {
                        let seed: u32 = part.parse().map_err(|_| {
                            Error::Format(format!("seed '{part}' is not an integer"))
                        })?;
                        seeds.push(seed);
                    }
                }
                "--help" | "-h" => {
                    eprintln!(
                        "usage: recore-mostpop --check --data-dir DIR --runs DIR [--seeds 42,1,2,3,4] [datasets...]"
                    );
                    std::process::exit(0);
                }
                other if other.starts_with('-') => {
                    return Err(Error::Format(format!("unknown argument {other}")));
                }
                name => datasets.push(name.to_string()),
            }
        }
        if !check {
            return Err(Error::Format(
                "pass --check to compare MostPop against the published run files".into(),
            ));
        }
        if datasets.is_empty() {
            datasets = DATASETS.iter().map(|name| (*name).to_string()).collect();
        }
        if seeds.is_empty() {
            seeds = SEEDS.to_vec();
        }
        Ok(Cli {
            data_dir: data_dir.ok_or_else(|| {
                Error::Format("pass --data-dir pointing at the .rcr caches".into())
            })?,
            runs: runs.ok_or_else(|| {
                Error::Format("pass --runs pointing at results/benchmarks/runs".into())
            })?,
            datasets,
            seeds,
        })
    }
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, Error> {
    args.next()
        .ok_or_else(|| Error::Format(format!("{flag} needs a value")))
}

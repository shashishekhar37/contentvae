//! Compare Rust EASE NDCG@10 with the published Cornac warm-start runs.
//!
//! ```text
//! python benchmarks/export_interactions.py
//! cargo run --manifest-path rust/Cargo.toml --release --bin recore-ease -- \
//!     --check --data-dir benchmarks/data --runs results/benchmarks/runs
//! ```

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use recore::{evaluate_ease, load_rcr, published_auto_lamb, warm_metric, Error};

const DATASETS: &[&str] = &["citeulike", "movielens_100k", "movielens_1m"];
const SEEDS: &[u32] = &[42, 1, 2, 3, 4];
const PUBLISHED_TOLERANCE: f64 = 5e-4;

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(err) => {
            eprintln!("recore-ease: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, Error> {
    let args = Cli::parse()?;
    println!(
        "{:<16} {:>4}  {:<12} {:>8} {:>8} {:>10} {:>10} {:>10} {:>8}  status",
        "dataset",
        "seed",
        "model",
        "lambda",
        "published",
        "ndcg@10",
        "published",
        "delta",
        "seconds"
    );
    let mut checked = 0usize;
    let mut within = 0usize;
    for name in &args.datasets {
        let path = args.data_dir.join(format!("{name}.rcr"));
        let interactions = load_rcr(&path)?;
        for &seed in &args.seeds {
            let run_path = args.runs.join(format!("{name}_seed{seed}.json"));
            let json = std::fs::read_to_string(&run_path).map_err(|source| Error::Io {
                path: run_path.clone(),
                source,
            })?;
            let published_lambda = published_auto_lamb(&json)?;
            for (model, lambda) in [("EASE(l=500)", Some(500.0)), ("EASE(auto-l)", None)] {
                let started = Instant::now();
                let report = evaluate_ease(&interactions, 0.2, seed, lambda, 10)?;
                let seconds = started.elapsed().as_secs_f64();
                let published_ndcg = warm_metric(&json, model, "NDCG@10")?;
                let delta = report.ranking.ndcg - published_ndcg;
                let lambda_ok = if model.ends_with("auto-l)") {
                    (report.lambda - published_lambda).abs() <= 1e-9
                } else {
                    (report.lambda - 500.0).abs() <= 1e-9
                };
                let ok = delta.abs() <= PUBLISHED_TOLERANCE && lambda_ok;
                checked += 1;
                if ok {
                    within += 1;
                }
                println!(
                    "{:<16} {:>4}  {:<12} {:>8.1} {:>8.1} {:>10.6} {:>10.4} {:>+10.6} {:>8.2}  {}",
                    name,
                    seed,
                    model,
                    report.lambda,
                    if model.ends_with("auto-l)") {
                        published_lambda
                    } else {
                        500.0
                    },
                    report.ranking.ndcg,
                    published_ndcg,
                    delta,
                    seconds,
                    if ok { "ok" } else { "MISS" }
                );
            }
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
                "--runs" => runs = Some(PathBuf::from(next_value(&mut args, "--runs")?)),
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
                        "usage: recore-ease --check --data-dir DIR --runs DIR [--seeds 42,1,2,3,4] [datasets...]"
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
                "pass --check to compare EASE against the published run files".into(),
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

//! Recommender experiment core aimed at the ContentVAE / Cornac benchmark.
//!
//! This crate covers the first parity check: load filtered implicit-feedback
//! pairs, reproduce Cornac's seeded 80/20 `RatioSplit`, fit MostPop, and score
//! NDCG@10 and Recall@10 with Cornac's metric definitions.

mod data;
mod metrics;
mod mostpop;
mod published;
mod rng;
mod split;

use std::io;
use std::path::PathBuf;

pub use data::{load_rcr, save_rcr, Interactions};
pub use mostpop::{evaluate_mostpop, evaluate_split, RankingReport};
pub use published::warm_mostpop_metric;
pub use split::{cornac_test_count, ratio_split, ShuffledSplit};

#[derive(Debug)]
pub enum Error {
    Io { path: PathBuf, source: io::Error },
    Format(String),
    Split(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Format(message) | Error::Split(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Format(_) | Error::Split(_) => None,
        }
    }
}

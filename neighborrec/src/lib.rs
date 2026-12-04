//! Sparse item–item retriever for implicit feedback.
//!
//! NeighborRec keeps a fixed number of cosine neighbors per item instead of a
//! dense item–item matrix. That is the collaborative candidate generator for
//! catalogs where a dense Gram inverse no longer fits.

mod error;
mod index;
mod io;

pub use error::Error;
pub use index::{BuildConfig, Index, IndexStats, ScoredItem};
pub use io::{load_interactions_csv, parse_interactions_csv};

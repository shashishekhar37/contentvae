//! Sequel: next-item recommendation from an ordered session.
//!
//! Each training session is a sequence. The model keeps forward transitions
//! from earlier items to later ones, weighted by how recently the source
//! occurred, and uses those transitions to score what comes next.

mod error;
mod io;
mod model;
mod serve;

pub use error::Error;
pub use io::{load_events_csv, parse_events_csv};
pub use model::{BuildConfig, Index, IndexStats, ScoredItem};
pub use serve::serve;

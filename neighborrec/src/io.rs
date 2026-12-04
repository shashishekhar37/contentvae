use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::index::{Index, Neighbor};

const MAGIC: &[u8; 4] = b"NKN1";
const FORMAT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
pub(crate) struct StoredIndex {
    version: u32,
    item_ids: Vec<String>,
    user_ids: Vec<String>,
    user_histories: Vec<Vec<u32>>,
    neighbors: Vec<Vec<StoredNeighbor>>,
    neighbors_per_item: u32,
    min_cooc: u32,
    shrink: f64,
    max_items_per_user: u32,
    retained_interactions: u64,
}

#[derive(Serialize, Deserialize)]
struct StoredNeighbor {
    item: u32,
    score: f32,
}

/// Read a `user,item` CSV into owned pairs.
///
/// Blank lines and lines that start with `#` are ignored. A first row of
/// `user,item` (also `user_id` / `item_id`) is treated as a header. Ids must
/// not contain commas.
pub fn load_interactions_csv(path: &Path) -> Result<Vec<(String, String)>, Error> {
    let text = std::fs::read_to_string(path)?;
    parse_interactions_csv(&text)
}

/// Parse the CSV format accepted by [`load_interactions_csv`].
pub fn parse_interactions_csv(text: &str) -> Result<Vec<(String, String)>, Error> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut cols = line.split(',');
        let user = cols.next().unwrap().trim();
        let Some(item) = cols.next() else {
            return Err(Error::Csv {
                line: line_no,
                message: "expected user,item".to_owned(),
            });
        };
        let item = item.trim();
        if cols.next().is_some() {
            return Err(Error::Csv {
                line: line_no,
                message: "expected exactly two columns".to_owned(),
            });
        }
        if user.is_empty() || item.is_empty() {
            return Err(Error::Csv {
                line: line_no,
                message: "user and item must be non-empty".to_owned(),
            });
        }
        if rows.is_empty() && is_header(user, item) {
            continue;
        }
        rows.push((user.to_owned(), item.to_owned()));
    }
    if rows.is_empty() {
        return Err(Error::EmptyInput);
    }
    Ok(rows)
}

fn is_header(user: &str, item: &str) -> bool {
    let user = user.to_ascii_lowercase();
    let item = item.to_ascii_lowercase();
    matches!(user.as_str(), "user" | "user_id" | "userid")
        && matches!(item.as_str(), "item" | "item_id" | "itemid")
}

pub(crate) fn save_index(index: &Index, path: &Path) -> Result<(), Error> {
    let stored = StoredIndex {
        version: FORMAT_VERSION,
        item_ids: index.item_ids.clone(),
        user_ids: index.user_ids.clone(),
        user_histories: index.user_histories.clone(),
        neighbors: index
            .neighbors
            .iter()
            .map(|list| {
                list.iter()
                    .map(|neighbor| StoredNeighbor {
                        item: neighbor.item,
                        score: neighbor.score,
                    })
                    .collect()
            })
            .collect(),
        neighbors_per_item: u32::try_from(index.neighbors_per_item)
            .map_err(|_| Error::Capacity("neighbors per item does not fit in u32".to_owned()))?,
        min_cooc: index.min_cooc,
        shrink: index.shrink,
        max_items_per_user: u32::try_from(index.max_items_per_user)
            .map_err(|_| Error::Capacity("max items per user does not fit in u32".to_owned()))?,
        retained_interactions: u64::try_from(index.retained_interactions)
            .map_err(|_| Error::Capacity("interaction count does not fit in u64".to_owned()))?,
    };
    let payload = bincode::serialize(&stored).map_err(|err| Error::BadIndex(err.to_string()))?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(MAGIC)?;
    writer.write_all(&payload)?;
    writer.flush()?;
    Ok(())
}

pub(crate) fn load_index(path: &Path) -> Result<Index, Error> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err(Error::BadIndex(
            "file does not start with the NKN1 header".to_owned(),
        ));
    }
    let stored: StoredIndex = bincode::deserialize(&bytes[MAGIC.len()..])
        .map_err(|err| Error::BadIndex(err.to_string()))?;
    if stored.version != FORMAT_VERSION {
        return Err(Error::BadIndex(format!(
            "unsupported version {} (this build reads version {FORMAT_VERSION})",
            stored.version
        )));
    }
    Index::from_stored(stored)
}

pub(crate) struct StoredParts {
    pub item_ids: Vec<String>,
    pub user_ids: Vec<String>,
    pub user_histories: Vec<Vec<u32>>,
    pub neighbors: Vec<Vec<Neighbor>>,
    pub neighbors_per_item: usize,
    pub min_cooc: u32,
    pub shrink: f64,
    pub max_items_per_user: usize,
    pub retained_interactions: usize,
}

pub(crate) fn unpack(stored: StoredIndex) -> Result<StoredParts, Error> {
    if stored.user_histories.len() != stored.user_ids.len() {
        return Err(Error::BadIndex(
            "user history count does not match user ids".to_owned(),
        ));
    }
    if stored.neighbors.len() != stored.item_ids.len() {
        return Err(Error::BadIndex(
            "neighbor list count does not match item ids".to_owned(),
        ));
    }
    let n_items = stored.item_ids.len();
    let n_items_u32 = u32::try_from(n_items)
        .map_err(|_| Error::BadIndex("item id table does not fit in u32".to_owned()))?;
    let mut neighbors = Vec::with_capacity(stored.neighbors.len());
    for list in stored.neighbors {
        if list.len() > stored.neighbors_per_item as usize {
            return Err(Error::BadIndex(
                "a neighbor list is longer than neighbors_per_item".to_owned(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(list.len());
        let mut converted = Vec::with_capacity(list.len());
        for neighbor in list {
            if neighbor.item >= n_items_u32 {
                return Err(Error::BadIndex(
                    "neighbor item id is out of range".to_owned(),
                ));
            }
            if !neighbor.score.is_finite() || neighbor.score < 0.0 {
                return Err(Error::BadIndex(
                    "neighbor score must be finite and non-negative".to_owned(),
                ));
            }
            if !seen.insert(neighbor.item) {
                return Err(Error::BadIndex(
                    "neighbor list contains a duplicate item".to_owned(),
                ));
            }
            converted.push(Neighbor {
                item: neighbor.item,
                score: neighbor.score,
            });
        }
        neighbors.push(converted);
    }
    let mut retained = 0usize;
    for (user_idx, history) in stored.user_histories.iter().enumerate() {
        let mut seen = std::collections::HashSet::with_capacity(history.len());
        for &item in history {
            if item >= n_items_u32 {
                return Err(Error::BadIndex(format!(
                    "user {} history item id is out of range",
                    stored
                        .user_ids
                        .get(user_idx)
                        .map(String::as_str)
                        .unwrap_or("?")
                )));
            }
            if !seen.insert(item) {
                return Err(Error::BadIndex(
                    "a user history contains a duplicate item".to_owned(),
                ));
            }
        }
        retained += history.len();
    }
    if u64::try_from(retained).ok() != Some(stored.retained_interactions) {
        return Err(Error::BadIndex(
            "retained interaction count does not match histories".to_owned(),
        ));
    }
    Ok(StoredParts {
        item_ids: stored.item_ids,
        user_ids: stored.user_ids,
        user_histories: stored.user_histories,
        neighbors,
        neighbors_per_item: stored.neighbors_per_item as usize,
        min_cooc: stored.min_cooc,
        shrink: stored.shrink,
        max_items_per_user: stored.max_items_per_user as usize,
        retained_interactions: retained,
    })
}

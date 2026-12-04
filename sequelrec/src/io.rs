use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::model::{Edge, Index};

const MAGIC: &[u8; 4] = b"SEQ1";
const FORMAT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
pub(crate) struct StoredModel {
    version: u32,
    item_ids: Vec<String>,
    session_ids: Vec<String>,
    session_items: Vec<Vec<u32>>,
    outgoing: Vec<Vec<StoredEdge>>,
    popularity: Vec<f32>,
    popular_order: Vec<u32>,
    decay: f64,
    transitions_per_item: u32,
    popularity_mix: f64,
    max_session_len: u32,
    events: u64,
}

#[derive(Serialize, Deserialize)]
struct StoredEdge {
    item: u32,
    weight: f32,
}

/// Read a `session,item` CSV.
///
/// Blank lines and `#` comments are ignored. A first row of `session,item`
/// is a header. Ids must not contain commas.
pub fn load_events_csv(path: &Path) -> Result<Vec<(String, String)>, Error> {
    let text = std::fs::read_to_string(path)?;
    parse_events_csv(&text)
}

/// Parse the CSV format accepted by [`load_events_csv`].
pub fn parse_events_csv(text: &str) -> Result<Vec<(String, String)>, Error> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut cols = line.split(',');
        let session = cols.next().unwrap().trim();
        let Some(item) = cols.next() else {
            return Err(Error::Csv {
                line: line_no,
                message: "expected session,item".to_owned(),
            });
        };
        let item = item.trim();
        if cols.next().is_some() {
            return Err(Error::Csv {
                line: line_no,
                message: "expected exactly two columns".to_owned(),
            });
        }
        if session.is_empty() || item.is_empty() {
            return Err(Error::Csv {
                line: line_no,
                message: "session and item must be non-empty".to_owned(),
            });
        }
        if rows.is_empty() && is_header(session, item) {
            continue;
        }
        rows.push((session.to_owned(), item.to_owned()));
    }
    if rows.is_empty() {
        return Err(Error::EmptyInput);
    }
    Ok(rows)
}

fn is_header(session: &str, item: &str) -> bool {
    let session = session.to_ascii_lowercase();
    let item = item.to_ascii_lowercase();
    matches!(session.as_str(), "session" | "session_id" | "sessionid")
        && matches!(item.as_str(), "item" | "item_id" | "itemid")
}

pub(crate) fn save_index(index: &Index, path: &Path) -> Result<(), Error> {
    let stored = StoredModel {
        version: FORMAT_VERSION,
        item_ids: index.item_ids.clone(),
        session_ids: index.session_ids.clone(),
        session_items: index.session_items.clone(),
        outgoing: index
            .outgoing
            .iter()
            .map(|edges| {
                edges
                    .iter()
                    .map(|edge| StoredEdge {
                        item: edge.item,
                        weight: edge.weight,
                    })
                    .collect()
            })
            .collect(),
        popularity: index.popularity.clone(),
        popular_order: index.popular_order.clone(),
        decay: index.decay,
        transitions_per_item: u32::try_from(index.transitions_per_item)
            .map_err(|_| Error::Capacity("transitions per item does not fit in u32".to_owned()))?,
        popularity_mix: index.popularity_mix,
        max_session_len: u32::try_from(index.max_session_len)
            .map_err(|_| Error::Capacity("max session length does not fit in u32".to_owned()))?,
        events: u64::try_from(index.events)
            .map_err(|_| Error::Capacity("event count does not fit in u64".to_owned()))?,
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
            "file does not start with the SEQ1 header".to_owned(),
        ));
    }
    let stored: StoredModel = bincode::deserialize(&bytes[MAGIC.len()..])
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
    pub session_ids: Vec<String>,
    pub session_items: Vec<Vec<u32>>,
    pub outgoing: Vec<Vec<Edge>>,
    pub popularity: Vec<f32>,
    pub popular_order: Vec<u32>,
    pub decay: f64,
    pub transitions_per_item: usize,
    pub popularity_mix: f64,
    pub max_session_len: usize,
    pub events: usize,
}

pub(crate) fn unpack(stored: StoredModel) -> Result<StoredParts, Error> {
    if !(stored.decay > 0.0 && stored.decay <= 1.0) || !stored.decay.is_finite() {
        return Err(Error::BadIndex("stored decay must be in (0, 1]".to_owned()));
    }
    if !(0.0..=1.0).contains(&stored.popularity_mix) || !stored.popularity_mix.is_finite() {
        return Err(Error::BadIndex(
            "stored popularity mix must be in [0, 1]".to_owned(),
        ));
    }
    if stored.session_items.len() != stored.session_ids.len() {
        return Err(Error::BadIndex(
            "session count does not match session ids".to_owned(),
        ));
    }
    let n_items = stored.item_ids.len();
    if stored.outgoing.len() != n_items || stored.popularity.len() != n_items {
        return Err(Error::BadIndex(
            "transition or popularity table does not match item ids".to_owned(),
        ));
    }
    let n_items_u32 = u32::try_from(n_items)
        .map_err(|_| Error::BadIndex("item id table does not fit in u32".to_owned()))?;

    let mut outgoing = Vec::with_capacity(stored.outgoing.len());
    for edges in stored.outgoing {
        if edges.len() > stored.transitions_per_item as usize {
            return Err(Error::BadIndex(
                "a transition list is longer than transitions_per_item".to_owned(),
            ));
        }
        let mut seen = HashSet::with_capacity(edges.len());
        let mut converted = Vec::with_capacity(edges.len());
        for edge in edges {
            if edge.item >= n_items_u32 {
                return Err(Error::BadIndex(
                    "transition target is out of range".to_owned(),
                ));
            }
            if !edge.weight.is_finite() || edge.weight < 0.0 {
                return Err(Error::BadIndex(
                    "transition weight must be finite and non-negative".to_owned(),
                ));
            }
            if !seen.insert(edge.item) {
                return Err(Error::BadIndex(
                    "transition list contains a duplicate target".to_owned(),
                ));
            }
            converted.push(Edge {
                item: edge.item,
                weight: edge.weight,
            });
        }
        outgoing.push(converted);
    }

    let mut event_count = 0usize;
    for items in &stored.session_items {
        for &item in items {
            if item >= n_items_u32 {
                return Err(Error::BadIndex(
                    "session item id is out of range".to_owned(),
                ));
            }
        }
        event_count += items.len();
    }
    if u64::try_from(event_count).ok() != Some(stored.events) {
        return Err(Error::BadIndex(
            "event count does not match stored sessions".to_owned(),
        ));
    }

    let mut seen_popular = HashSet::with_capacity(stored.popular_order.len());
    for &item in &stored.popular_order {
        if item >= n_items_u32 || !seen_popular.insert(item) {
            return Err(Error::BadIndex(
                "popularity order contains an out-of-range or duplicate item".to_owned(),
            ));
        }
    }
    for &popularity in &stored.popularity {
        if !popularity.is_finite() || popularity < 0.0 {
            return Err(Error::BadIndex(
                "popularity must be finite and non-negative".to_owned(),
            ));
        }
    }

    Ok(StoredParts {
        item_ids: stored.item_ids,
        session_ids: stored.session_ids,
        session_items: stored.session_items,
        outgoing,
        popularity: stored.popularity,
        popular_order: stored.popular_order,
        decay: stored.decay,
        transitions_per_item: stored.transitions_per_item as usize,
        popularity_mix: stored.popularity_mix,
        max_session_len: stored.max_session_len as usize,
        events: event_count,
    })
}

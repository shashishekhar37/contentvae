use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use rayon::prelude::*;
use serde::Serialize;

use crate::error::Error;
use crate::io::{self, StoredParts};

/// How many globally popular items are mixed into a non-empty query.
const POPULAR_POOL: usize = 100;

/// One recommended next item.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScoredItem {
    /// Item id from the session file.
    pub item_id: String,
    /// Higher means the item is a stronger next step. Range is 0 to 1.
    pub score: f64,
}

/// Counts stored in a built model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexStats {
    /// Sessions retained after the length cap.
    pub sessions: usize,
    /// Distinct items that remain after the length cap.
    pub items: usize,
    /// Item occurrences kept after the length cap.
    pub events: usize,
    /// Directed transition links stored after top-K truncation.
    pub transitions: usize,
}

/// Settings for [`Index::build`].
#[derive(Debug, Clone, PartialEq)]
pub struct BuildConfig {
    /// How fast earlier items fade. `1` keeps every earlier item at full
    /// strength. Values closer to `0` let the latest item dominate.
    ///
    /// A step of size `gap` (1 for the immediately previous item) contributes
    /// `decay.pow(gap - 1)`.
    pub decay: f64,
    /// Maximum outgoing transitions stored for each item.
    pub transitions: usize,
    /// Blend of max-normalized popularity into a non-empty query.
    /// `0` uses transitions only. An empty query always falls back to popularity.
    pub popularity_mix: f64,
    /// Keep only the last this-many events of each session.
    pub max_session_len: usize,
    /// Truncate outgoing lists across a Rayon thread pool.
    pub parallel: bool,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            decay: 0.6,
            transitions: 50,
            popularity_mix: 0.05,
            max_session_len: 100,
            parallel: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Edge {
    pub item: u32,
    pub weight: f32,
}

/// Forward-transition model for next-item recommendation.
///
/// The model is immutable after [`Index::build`] and is `Send + Sync`.
pub struct Index {
    pub(crate) item_ids: Vec<String>,
    pub(crate) session_ids: Vec<String>,
    item_to_idx: HashMap<String, u32>,
    session_to_idx: HashMap<String, u32>,
    pub(crate) session_items: Vec<Vec<u32>>,
    pub(crate) outgoing: Vec<Vec<Edge>>,
    pub(crate) popularity: Vec<f32>,
    pub(crate) popular_order: Vec<u32>,
    pub(crate) decay: f64,
    pub(crate) transitions_per_item: usize,
    pub(crate) popularity_mix: f64,
    pub(crate) max_session_len: usize,
    pub(crate) events: usize,
}

impl Index {
    /// Learn transitions from ordered sessions.
    ///
    /// Each session is `(session_id, items in time order)`.
    ///
    /// # Example
    ///
    /// ```
    /// use sequelrec::{BuildConfig, Index};
    ///
    /// let sessions = [
    ///     ("s1", vec!["a", "b"]),
    ///     ("s2", vec!["a", "b"]),
    /// ];
    /// let mut config = BuildConfig::default();
    /// config.popularity_mix = 0.0;
    /// let index = Index::build(sessions, &config).unwrap();
    /// let next = index.recommend(["a"], 1, true);
    /// assert_eq!(next[0].item_id, "b");
    /// ```
    pub fn build<I, S, T>(sessions: I, config: &BuildConfig) -> Result<Self, Error>
    where
        I: IntoIterator<Item = (S, Vec<T>)>,
        S: AsRef<str>,
        T: AsRef<str>,
    {
        let mut grouped = Vec::new();
        for (session, items) in sessions {
            let session = session.as_ref().trim();
            if session.is_empty() {
                return Err(Error::InvalidEvent(
                    "session id must be non-empty".to_owned(),
                ));
            }
            let mut owned = Vec::with_capacity(items.len());
            for item in items {
                let item = item.as_ref().trim();
                if item.is_empty() {
                    return Err(Error::InvalidEvent("item id must be non-empty".to_owned()));
                }
                owned.push(item.to_owned());
            }
            if owned.is_empty() {
                continue;
            }
            grouped.push((session.to_owned(), owned));
        }
        build_grouped(grouped, config)
    }

    /// Learn from a flat stream of `(session_id, item)` events.
    ///
    /// Events for the same session are appended in the order they appear.
    pub fn build_events<I, S, T>(events: I, config: &BuildConfig) -> Result<Self, Error>
    where
        I: IntoIterator<Item = (S, T)>,
        S: AsRef<str>,
        T: AsRef<str>,
    {
        let mut order = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut sessions: Vec<Vec<String>> = Vec::new();
        for (session, item) in events {
            let session = session.as_ref().trim();
            let item = item.as_ref().trim();
            if session.is_empty() || item.is_empty() {
                return Err(Error::InvalidEvent(
                    "session and item ids must be non-empty".to_owned(),
                ));
            }
            let slot = if let Some(&slot) = index.get(session) {
                slot
            } else {
                let slot = order.len();
                order.push(session.to_owned());
                index.insert(session.to_owned(), slot);
                sessions.push(Vec::new());
                slot
            };
            sessions[slot].push(item.to_owned());
        }
        if order.is_empty() {
            return Err(Error::EmptyInput);
        }
        build_grouped(order.into_iter().zip(sessions).collect(), config)
    }

    /// Score next items for an ordered query.
    ///
    /// Unknown item ids are skipped. When `exclude_seen` is set, items that
    /// appear in the query are left out of the result. An empty or fully
    /// unknown query returns the most frequent items.
    pub fn recommend<I, S>(&self, items: I, n: usize, exclude_seen: bool) -> Vec<ScoredItem>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        if n == 0 {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        let mut known = Vec::new();
        for raw in items {
            let Some(&idx) = self.item_to_idx.get(raw.as_ref()) else {
                continue;
            };
            known.push(idx);
            if exclude_seen {
                seen.insert(idx);
            }
        }
        self.score_known(&known, n, &seen)
    }

    /// Continue a session that was stored at build time.
    pub fn recommend_session(
        &self,
        session: &str,
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<ScoredItem>, Error> {
        let Some(&idx) = self.session_to_idx.get(session) else {
            return Err(Error::UnknownSession(session.to_owned()));
        };
        let items = self.session_items[idx as usize]
            .iter()
            .map(|&item| self.item_ids[item as usize].as_str());
        Ok(self.recommend(items, n, exclude_seen))
    }

    /// Outgoing transitions for `item_id`, strongest first.
    pub fn transitions_from(&self, item_id: &str) -> Option<Vec<ScoredItem>> {
        let &idx = self.item_to_idx.get(item_id)?;
        Some(
            self.outgoing[idx as usize]
                .iter()
                .map(|edge| ScoredItem {
                    item_id: self.item_ids[edge.item as usize].clone(),
                    score: f64::from(edge.weight),
                })
                .collect(),
        )
    }

    /// Summary counts.
    pub fn stats(&self) -> IndexStats {
        IndexStats {
            sessions: self.session_ids.len(),
            items: self.item_ids.len(),
            events: self.events,
            transitions: self.outgoing.iter().map(Vec::len).sum(),
        }
    }

    /// Bytes used by the stored transition payloads.
    pub fn transition_payload_bytes(&self) -> usize {
        self.stats().transitions * std::mem::size_of::<Edge>()
    }

    /// Write the model with the `SEQ1` header.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        io::save_index(self, path)
    }

    /// Read a model written by [`Index::save`].
    pub fn load(path: &Path) -> Result<Self, Error> {
        io::load_index(path)
    }

    pub(crate) fn from_stored(stored: io::StoredModel) -> Result<Self, Error> {
        let StoredParts {
            item_ids,
            session_ids,
            session_items,
            outgoing,
            popularity,
            popular_order,
            decay,
            transitions_per_item,
            popularity_mix,
            max_session_len,
            events,
        } = io::unpack(stored)?;
        let item_to_idx = map_ids(&item_ids)?;
        let session_to_idx = map_ids(&session_ids)?;
        Ok(Self {
            item_ids,
            session_ids,
            item_to_idx,
            session_to_idx,
            session_items,
            outgoing,
            popularity,
            popular_order,
            decay,
            transitions_per_item,
            popularity_mix,
            max_session_len,
            events,
        })
    }

    fn score_known(&self, known: &[u32], n: usize, seen: &HashSet<u32>) -> Vec<ScoredItem> {
        let mut position_weight = Vec::with_capacity(known.len());
        let mut normalizer = 0.0;
        for (pos, _) in known.iter().enumerate() {
            let age = known.len() - 1 - pos;
            let weight = self.decay.powi(i32::try_from(age).unwrap_or(i32::MAX));
            position_weight.push(weight);
            normalizer += weight;
        }
        if normalizer == 0.0 {
            return self.popular_items(n, seen);
        }

        let mut mass: HashMap<u32, f64> = HashMap::new();
        for (pos, &source) in known.iter().enumerate() {
            let mult = position_weight[pos];
            for edge in &self.outgoing[source as usize] {
                if seen.contains(&edge.item) {
                    continue;
                }
                *mass.entry(edge.item).or_insert(0.0) += mult * f64::from(edge.weight);
            }
        }
        if self.popularity_mix > 0.0 {
            for &item in self.popular_order.iter().take(POPULAR_POOL) {
                if !seen.contains(&item) {
                    mass.entry(item).or_default();
                }
            }
        }

        let mix = self.popularity_mix;
        let mut scored = Vec::with_capacity(mass.len());
        for (item, transition_mass) in mass {
            let transition = transition_mass / normalizer;
            let popular = f64::from(self.popularity[item as usize]);
            let score = (1.0 - mix) * transition + mix * popular;
            if score > 0.0 {
                scored.push(ScoredItem {
                    item_id: self.item_ids[item as usize].clone(),
                    score,
                });
            }
        }
        sort_scores(&mut scored);
        scored.truncate(n);
        scored
    }

    fn popular_items(&self, n: usize, seen: &HashSet<u32>) -> Vec<ScoredItem> {
        let mut scored = Vec::new();
        for &item in &self.popular_order {
            if seen.contains(&item) {
                continue;
            }
            let score = f64::from(self.popularity[item as usize]);
            if score <= 0.0 {
                continue;
            }
            scored.push(ScoredItem {
                item_id: self.item_ids[item as usize].clone(),
                score,
            });
            if scored.len() == n {
                break;
            }
        }
        scored
    }
}

impl fmt::Debug for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("Index")
            .field("sessions", &stats.sessions)
            .field("items", &stats.items)
            .field("events", &stats.events)
            .field("transitions", &stats.transitions)
            .finish()
    }
}

fn build_grouped(
    sessions: Vec<(String, Vec<String>)>,
    config: &BuildConfig,
) -> Result<Index, Error> {
    validate_config(config)?;
    let mut sessions = merge_sessions(sessions);
    if sessions.is_empty() {
        return Err(Error::EmptyInput);
    }
    for (_, items) in &mut sessions {
        if items.len() > config.max_session_len {
            let start = items.len() - config.max_session_len;
            items.drain(..start);
        }
    }

    let mut item_ids = Vec::new();
    let mut item_to_idx: HashMap<String, u32> = HashMap::new();
    let mut session_ids = Vec::with_capacity(sessions.len());
    let mut session_items = Vec::with_capacity(sessions.len());
    let mut events = 0usize;
    for (session, items) in sessions {
        if items.is_empty() {
            continue;
        }
        let mut mapped = Vec::with_capacity(items.len());
        for item in items {
            let idx = if let Some(&idx) = item_to_idx.get(&item) {
                idx
            } else {
                let idx = u32::try_from(item_ids.len())
                    .map_err(|_| Error::Capacity("more than 2^32 items".to_owned()))?;
                item_ids.push(item.clone());
                item_to_idx.insert(item, idx);
                idx
            };
            mapped.push(idx);
        }
        events += mapped.len();
        session_ids.push(session);
        session_items.push(mapped);
    }
    if session_ids.is_empty() {
        return Err(Error::EmptyInput);
    }
    let _ = u32::try_from(session_ids.len())
        .map_err(|_| Error::Capacity("more than 2^32 sessions".to_owned()))?;

    let n_items = item_ids.len();
    let mut counts = vec![0u32; n_items];
    let mut raw: Vec<HashMap<u32, f64>> = (0..n_items).map(|_| HashMap::new()).collect();
    for items in &session_items {
        for &item in items {
            counts[item as usize] += 1;
        }
        for later in 1..items.len() {
            for earlier in 0..later {
                let gap = later - earlier;
                let weight = config
                    .decay
                    .powi(i32::try_from(gap - 1).unwrap_or(i32::MAX));
                if weight < 1e-8 {
                    continue;
                }
                let source = items[earlier];
                let target = items[later];
                *raw[source as usize].entry(target).or_insert(0.0) += weight;
            }
        }
    }

    let item_ids_for_sort = item_ids.clone();
    let truncate_one = |source: usize| -> Vec<Edge> {
        let mut edges: Vec<Edge> = raw[source]
            .iter()
            .filter(|(_, weight)| **weight > 0.0 && weight.is_finite())
            .map(|(&target, &weight)| Edge {
                item: target,
                weight: weight as f32,
            })
            .collect();
        edges.sort_by(|left, right| {
            right.weight.total_cmp(&left.weight).then_with(|| {
                item_ids_for_sort[left.item as usize].cmp(&item_ids_for_sort[right.item as usize])
            })
        });
        edges.truncate(config.transitions);
        let sum: f64 = edges.iter().map(|edge| f64::from(edge.weight)).sum();
        if sum > 0.0 {
            for edge in &mut edges {
                edge.weight = (f64::from(edge.weight) / sum) as f32;
            }
        }
        edges
    };
    let outgoing: Vec<Vec<Edge>> = if config.parallel {
        (0..n_items).into_par_iter().map(truncate_one).collect()
    } else {
        (0..n_items).map(truncate_one).collect()
    };

    let max_count = counts.iter().copied().max().unwrap_or(0);
    let popularity: Vec<f32> = counts
        .iter()
        .map(|&count| {
            if max_count == 0 {
                0.0
            } else {
                (f64::from(count) / f64::from(max_count)) as f32
            }
        })
        .collect();
    let mut popular_order: Vec<u32> = (0..n_items).map(|idx| idx as u32).collect();
    popular_order.sort_by(|&left, &right| {
        popularity[right as usize]
            .total_cmp(&popularity[left as usize])
            .then_with(|| item_ids[left as usize].cmp(&item_ids[right as usize]))
    });

    let session_to_idx = map_ids(&session_ids)?;
    Ok(Index {
        item_ids,
        session_ids,
        item_to_idx,
        session_to_idx,
        session_items,
        outgoing,
        popularity,
        popular_order,
        decay: config.decay,
        transitions_per_item: config.transitions,
        popularity_mix: config.popularity_mix,
        max_session_len: config.max_session_len,
        events,
    })
}

fn merge_sessions(sessions: Vec<(String, Vec<String>)>) -> Vec<(String, Vec<String>)> {
    let mut order = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut merged: Vec<Vec<String>> = Vec::new();
    for (session, items) in sessions {
        let slot = if let Some(&slot) = index.get(&session) {
            slot
        } else {
            let slot = order.len();
            order.push(session.clone());
            index.insert(session, slot);
            merged.push(Vec::new());
            slot
        };
        merged[slot].extend(items);
    }
    order.into_iter().zip(merged).collect()
}

fn validate_config(config: &BuildConfig) -> Result<(), Error> {
    if !(config.decay > 0.0 && config.decay <= 1.0) || !config.decay.is_finite() {
        return Err(Error::InvalidConfig(
            "decay must be finite and in (0, 1]".to_owned(),
        ));
    }
    if config.transitions == 0 {
        return Err(Error::InvalidConfig(
            "transitions must be at least 1".to_owned(),
        ));
    }
    if !(0.0..=1.0).contains(&config.popularity_mix) || !config.popularity_mix.is_finite() {
        return Err(Error::InvalidConfig(
            "popularity_mix must be finite and in [0, 1]".to_owned(),
        ));
    }
    if config.max_session_len == 0 || config.max_session_len > 10_000 {
        return Err(Error::InvalidConfig(
            "max_session_len must be from 1 to 10000".to_owned(),
        ));
    }
    Ok(())
}

fn map_ids(ids: &[String]) -> Result<HashMap<String, u32>, Error> {
    let mut map = HashMap::with_capacity(ids.len());
    for (idx, id) in ids.iter().enumerate() {
        let idx =
            u32::try_from(idx).map_err(|_| Error::Capacity("more than 2^32 ids".to_owned()))?;
        if map.insert(id.clone(), idx).is_some() {
            return Err(Error::BadIndex(format!("duplicate id {id}")));
        }
    }
    Ok(map)
}

fn sort_scores(scored: &mut [ScoredItem]) {
    scored.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.item_id.cmp(&right.item_id))
    });
}

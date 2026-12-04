use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use rayon::prelude::*;

use crate::error::Error;
use crate::io::{self, StoredParts};

/// One recommended item and its aggregated neighbor score.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredItem {
    /// Item id from the interaction file.
    pub item_id: String,
    /// Sum of item–item similarities from the query history. Higher is closer.
    pub score: f64,
}

/// Counts that describe a built index, without the neighbor lists themselves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexStats {
    /// Distinct users retained after history capping.
    pub users: usize,
    /// Distinct items that survived history capping.
    pub items: usize,
    /// Unique user–item pairs kept after dedup and history capping.
    pub interactions: usize,
    /// Stored directed neighbor links. At most `items * neighbors_per_item`.
    pub neighbor_links: usize,
    /// Cap on neighbors stored for each item.
    pub neighbors_per_item: usize,
    /// Minimum co-occurrence count required to keep a neighbor.
    pub min_cooc: u32,
    /// History length cap applied before co-occurrence.
    pub max_items_per_user: usize,
}

/// Settings for [`Index::build`].
#[derive(Debug, Clone, PartialEq)]
pub struct BuildConfig {
    /// How many neighbors to keep for each item.
    pub neighbors: usize,
    /// Drop item pairs that co-occur in fewer than this many users.
    pub min_cooc: u32,
    /// Extra penalty on thin overlap. `0` keeps pure cosine.
    ///
    /// The stored weight is
    /// `cosine * cooc / (cooc + shrink)`.
    pub shrink: f64,
    /// Keep only the last this-many distinct items of each user, in input order.
    pub max_items_per_user: usize,
    /// Build neighbor lists across a Rayon thread pool.
    pub parallel: bool,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            neighbors: 50,
            min_cooc: 1,
            shrink: 0.0,
            max_items_per_user: 500,
            parallel: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Neighbor {
    pub item: u32,
    pub score: f32,
}

/// Sparse item–item cosine index.
///
/// The index is immutable after [`Index::build`]. It is `Send + Sync`, so a
/// server can share one `Arc<Index>` across requests without a lock.
pub struct Index {
    pub(crate) item_ids: Vec<String>,
    pub(crate) user_ids: Vec<String>,
    item_to_idx: HashMap<String, u32>,
    user_to_idx: HashMap<String, u32>,
    pub(crate) user_histories: Vec<Vec<u32>>,
    pub(crate) neighbors: Vec<Vec<Neighbor>>,
    pub(crate) neighbors_per_item: usize,
    pub(crate) min_cooc: u32,
    pub(crate) shrink: f64,
    pub(crate) max_items_per_user: usize,
    pub(crate) retained_interactions: usize,
}

impl Index {
    /// Build an index from binary implicit feedback.
    ///
    /// Each pair is one observation that `user` interacted with `item`.
    /// Repeated pairs are ignored. Input order is the history order used by
    /// `max_items_per_user`: when a user is over the cap, the earliest items
    /// are dropped and the latest ones are kept.
    ///
    /// # Example
    ///
    /// ```
    /// use neighborrec::{BuildConfig, Index};
    ///
    /// let pairs = [("u1", "a"), ("u1", "b"), ("u2", "a"), ("u2", "b")];
    /// let index = Index::build(pairs, &BuildConfig::default()).unwrap();
    /// let recs = index.recommend(["a"], 1);
    /// assert_eq!(recs[0].item_id, "b");
    /// ```
    pub fn build<I, U, T>(interactions: I, config: &BuildConfig) -> Result<Self, Error>
    where
        I: IntoIterator<Item = (U, T)>,
        U: AsRef<str>,
        T: AsRef<str>,
    {
        validate_config(config)?;
        let (user_ids, histories) = collect_histories(interactions, config.max_items_per_user)?;
        let Interned {
            item_ids,
            item_to_idx,
            user_histories,
            retained_interactions,
        } = intern(histories)?;
        let neighbors = build_neighbor_lists(
            &user_histories,
            config.neighbors,
            config.min_cooc,
            config.shrink,
            config.parallel,
        )?;
        let user_to_idx = map_ids(&user_ids)?;
        Ok(Self {
            item_ids,
            user_ids,
            item_to_idx,
            user_to_idx,
            user_histories,
            neighbors,
            neighbors_per_item: config.neighbors,
            min_cooc: config.min_cooc,
            shrink: config.shrink,
            max_items_per_user: config.max_items_per_user,
            retained_interactions,
        })
    }

    /// Score items that co-occur with `history`, skipping items already in it.
    ///
    /// Unknown item ids are ignored. An empty or fully unknown history yields
    /// no candidates. `n == 0` yields an empty list. Ties break by item id.
    pub fn recommend<I, S>(&self, history: I, n: usize) -> Vec<ScoredItem>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        if n == 0 {
            return Vec::new();
        }
        let mut blocked = HashSet::new();
        let mut known = Vec::new();
        for raw in history {
            let Some(&idx) = self.item_to_idx.get(raw.as_ref()) else {
                continue;
            };
            if blocked.insert(idx) {
                known.push(idx);
            }
        }

        let mut acc: HashMap<u32, f64> = HashMap::new();
        for item in known {
            for neighbor in &self.neighbors[item as usize] {
                if blocked.contains(&neighbor.item) {
                    continue;
                }
                *acc.entry(neighbor.item).or_insert(0.0) += f64::from(neighbor.score);
            }
        }

        let mut scored: Vec<ScoredItem> = acc
            .into_iter()
            .map(|(item, score)| ScoredItem {
                item_id: self.item_ids[item as usize].clone(),
                score,
            })
            .collect();
        scored.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.item_id.cmp(&right.item_id))
        });
        scored.truncate(n);
        scored
    }

    /// Recommend from the capped history stored for `user`.
    pub fn recommend_user(&self, user: &str, n: usize) -> Result<Vec<ScoredItem>, Error> {
        let Some(&idx) = self.user_to_idx.get(user) else {
            return Err(Error::UnknownUser(user.to_owned()));
        };
        let history = self.user_histories[idx as usize]
            .iter()
            .map(|&item| self.item_ids[item as usize].as_str());
        Ok(self.recommend(history, n))
    }

    /// Neighbors stored for `item_id`, highest score first.
    ///
    /// Returns `None` when the item is not in the index. Truncation makes the
    /// graph asymmetric: `a` can list `b` even when `b` did not keep `a`.
    pub fn item_neighbors(&self, item_id: &str) -> Option<Vec<ScoredItem>> {
        let &idx = self.item_to_idx.get(item_id)?;
        Some(
            self.neighbors[idx as usize]
                .iter()
                .map(|neighbor| ScoredItem {
                    item_id: self.item_ids[neighbor.item as usize].clone(),
                    score: f64::from(neighbor.score),
                })
                .collect(),
        )
    }

    /// Summary counts for logs and memory comparisons.
    pub fn stats(&self) -> IndexStats {
        IndexStats {
            users: self.user_ids.len(),
            items: self.item_ids.len(),
            interactions: self.retained_interactions,
            neighbor_links: self.neighbors.iter().map(Vec::len).sum(),
            neighbors_per_item: self.neighbors_per_item,
            min_cooc: self.min_cooc,
            max_items_per_user: self.max_items_per_user,
        }
    }

    /// Bytes occupied by the stored neighbor payloads (`item` + `score`).
    ///
    /// This is the quantity to compare with a dense item–item matrix. It does
    /// not include the string tables or the user histories.
    pub fn neighbor_payload_bytes(&self) -> usize {
        self.stats().neighbor_links * std::mem::size_of::<Neighbor>()
    }

    /// Write the index to `path` using the `NKN1` binary format.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        io::save_index(self, path)
    }

    /// Read an index written by [`Index::save`].
    pub fn load(path: &Path) -> Result<Self, Error> {
        io::load_index(path)
    }

    pub(crate) fn from_stored(stored: io::StoredIndex) -> Result<Self, Error> {
        let StoredParts {
            item_ids,
            user_ids,
            user_histories,
            neighbors,
            neighbors_per_item,
            min_cooc,
            shrink,
            max_items_per_user,
            retained_interactions,
        } = io::unpack(stored)?;
        let item_to_idx = map_ids(&item_ids)?;
        let user_to_idx = map_ids(&user_ids)?;
        Ok(Self {
            item_ids,
            user_ids,
            item_to_idx,
            user_to_idx,
            user_histories,
            neighbors,
            neighbors_per_item,
            min_cooc,
            shrink,
            max_items_per_user,
            retained_interactions,
        })
    }
}

impl fmt::Debug for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("Index")
            .field("users", &stats.users)
            .field("items", &stats.items)
            .field("interactions", &stats.interactions)
            .field("neighbor_links", &stats.neighbor_links)
            .finish()
    }
}

fn validate_config(config: &BuildConfig) -> Result<(), Error> {
    if config.neighbors == 0 {
        return Err(Error::InvalidConfig(
            "neighbors must be at least 1".to_owned(),
        ));
    }
    if config.min_cooc == 0 {
        return Err(Error::InvalidConfig(
            "min_cooc must be at least 1".to_owned(),
        ));
    }
    if !config.shrink.is_finite() || config.shrink < 0.0 {
        return Err(Error::InvalidConfig(
            "shrink must be finite and >= 0".to_owned(),
        ));
    }
    if config.max_items_per_user == 0 {
        return Err(Error::InvalidConfig(
            "max_items_per_user must be at least 1".to_owned(),
        ));
    }
    Ok(())
}

fn collect_histories<I, U, T>(
    interactions: I,
    max_items_per_user: usize,
) -> Result<(Vec<String>, Vec<Vec<String>>), Error>
where
    I: IntoIterator<Item = (U, T)>,
    U: AsRef<str>,
    T: AsRef<str>,
{
    let mut user_ids = Vec::new();
    let mut user_to_idx: HashMap<String, usize> = HashMap::new();
    let mut histories: Vec<Vec<String>> = Vec::new();
    let mut seen: Vec<HashSet<String>> = Vec::new();

    for (user, item) in interactions {
        let user = user.as_ref().trim();
        let item = item.as_ref().trim();
        if user.is_empty() || item.is_empty() {
            return Err(Error::InvalidInteraction(
                "user and item ids must be non-empty".to_owned(),
            ));
        }
        let user_idx = if let Some(&idx) = user_to_idx.get(user) {
            idx
        } else {
            let idx = user_ids.len();
            user_ids.push(user.to_owned());
            user_to_idx.insert(user.to_owned(), idx);
            histories.push(Vec::new());
            seen.push(HashSet::new());
            idx
        };
        if seen[user_idx].insert(item.to_owned()) {
            histories[user_idx].push(item.to_owned());
        }
    }

    if user_ids.is_empty() {
        return Err(Error::EmptyInput);
    }

    for history in &mut histories {
        if history.len() > max_items_per_user {
            let start = history.len() - max_items_per_user;
            history.drain(..start);
        }
    }
    Ok((user_ids, histories))
}

struct Interned {
    item_ids: Vec<String>,
    item_to_idx: HashMap<String, u32>,
    user_histories: Vec<Vec<u32>>,
    retained_interactions: usize,
}

fn intern(histories: Vec<Vec<String>>) -> Result<Interned, Error> {
    let mut item_ids = Vec::new();
    let mut item_to_idx = HashMap::new();
    let mut mapped = Vec::with_capacity(histories.len());
    let mut retained = 0usize;

    for history in histories {
        let mut items = Vec::with_capacity(history.len());
        for item in history {
            let idx = if let Some(&idx) = item_to_idx.get(&item) {
                idx
            } else {
                let idx = u32::try_from(item_ids.len())
                    .map_err(|_| Error::Capacity("more than 2^32 items".to_owned()))?;
                item_ids.push(item.clone());
                item_to_idx.insert(item, idx);
                idx
            };
            items.push(idx);
        }
        retained += items.len();
        mapped.push(items);
    }
    Ok(Interned {
        item_ids,
        item_to_idx,
        user_histories: mapped,
        retained_interactions: retained,
    })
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

fn build_neighbor_lists(
    user_histories: &[Vec<u32>],
    neighbors_per_item: usize,
    min_cooc: u32,
    shrink: f64,
    parallel: bool,
) -> Result<Vec<Vec<Neighbor>>, Error> {
    let n_items = user_histories
        .iter()
        .flat_map(|history| history.iter().copied())
        .map(|item| item as usize + 1)
        .max()
        .unwrap_or(0);
    let mut users_of_item = vec![Vec::<u32>::new(); n_items];
    for (user_idx, history) in user_histories.iter().enumerate() {
        let user_idx = u32::try_from(user_idx)
            .map_err(|_| Error::Capacity("more than 2^32 users".to_owned()))?;
        for &item in history {
            users_of_item[item as usize].push(user_idx);
        }
    }
    let degrees: Vec<u32> = users_of_item
        .iter()
        .map(|users| users.len() as u32)
        .collect();

    let build_one = |item: usize| -> Vec<Neighbor> {
        if degrees[item] == 0 {
            return Vec::new();
        }
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &user in &users_of_item[item] {
            for &other in &user_histories[user as usize] {
                if other != item as u32 {
                    *counts.entry(other).or_insert(0) += 1;
                }
            }
        }
        let mut scored: Vec<Neighbor> = counts
            .into_iter()
            .filter(|(_, count)| *count >= min_cooc)
            .map(|(other, count)| Neighbor {
                item: other,
                score: similarity(count, degrees[item], degrees[other as usize], shrink),
            })
            .collect();
        scored.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.item.cmp(&right.item))
        });
        scored.truncate(neighbors_per_item);
        scored
    };

    let lists = if parallel {
        (0..n_items).into_par_iter().map(build_one).collect()
    } else {
        (0..n_items).map(build_one).collect()
    };
    Ok(lists)
}

fn similarity(cooc: u32, deg_i: u32, deg_j: u32, shrink: f64) -> f32 {
    let overlap = f64::from(cooc);
    let cosine = overlap / (f64::from(deg_i) * f64::from(deg_j)).sqrt();
    let score = if shrink == 0.0 {
        cosine
    } else {
        cosine * (overlap / (overlap + shrink))
    };
    score as f32
}

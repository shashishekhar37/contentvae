//! Cornac's train-then-test id assignment for one `RatioSplit`.
//!
//! Users and items that appear only in the test split are dropped
//! (`exclude_unknowns=True`). Duplicate pairs inside one side are dropped.
//! Item popularity is the training column count.

use std::collections::{HashMap, HashSet};

use crate::metrics::RankingReport;
use crate::Error;

#[derive(Clone, Debug)]
pub struct IndexedSplit {
    pub train_items: Vec<Vec<u32>>,
    pub test_items: Vec<Vec<u32>>,
    pub popularity: Vec<u32>,
    pub train_pairs: usize,
    pub test_pairs: usize,
}

pub fn index_split(train: &[(u32, u32)], test: &[(u32, u32)]) -> Result<IndexedSplit, Error> {
    let mut user_index: HashMap<u32, u32> = HashMap::new();
    let mut item_index: HashMap<u32, u32> = HashMap::new();
    let mut seen_train: HashSet<(u32, u32)> = HashSet::new();
    let mut train_pairs: Vec<(u32, u32)> = Vec::new();

    for &(user, item) in train {
        if !seen_train.insert((user, item)) {
            continue;
        }
        let user_idx = intern(&mut user_index, user);
        let item_idx = intern(&mut item_index, item);
        train_pairs.push((user_idx, item_idx));
    }
    if train_pairs.is_empty() {
        return Err(Error::Split("training split is empty".into()));
    }

    let mut seen_test: HashSet<(u32, u32)> = HashSet::new();
    let mut test_pairs: Vec<(u32, u32)> = Vec::new();
    for &(user, item) in test {
        if !user_index.contains_key(&user) || !item_index.contains_key(&item) {
            continue;
        }
        if !seen_test.insert((user, item)) {
            continue;
        }
        test_pairs.push((user_index[&user], item_index[&item]));
    }
    if test_pairs.is_empty() {
        return Err(Error::Split(
            "test split is empty after dropping unknown users and items".into(),
        ));
    }

    let n_users = user_index.len();
    let n_items = item_index.len();
    let mut train_items = vec![Vec::new(); n_users];
    let mut popularity = vec![0u32; n_items];
    for &(user, item) in &train_pairs {
        train_items[user as usize].push(item);
        popularity[item as usize] += 1;
    }
    for items in &mut train_items {
        items.sort_unstable();
    }
    let mut test_items = vec![Vec::new(); n_users];
    for &(user, item) in &test_pairs {
        test_items[user as usize].push(item);
    }

    Ok(IndexedSplit {
        train_items,
        test_items,
        popularity,
        train_pairs: train_pairs.len(),
        test_pairs: test_pairs.len(),
    })
}

fn intern(map: &mut HashMap<u32, u32>, id: u32) -> u32 {
    if let Some(&idx) = map.get(&id) {
        return idx;
    }
    let idx = map.len() as u32;
    map.insert(id, idx);
    idx
}

/// Mean of per-user top-k hits. `score_user` writes one score per training item.
pub fn average_scores(
    split: &IndexedSplit,
    k: usize,
    mut score_user: impl FnMut(usize, &mut [f64]),
) -> Result<RankingReport, Error> {
    if k == 0 {
        return Err(Error::Split("k must be at least 1".into()));
    }
    let n_items = split.popularity.len();
    let mut scores = vec![0.0; n_items];
    let mut order = Vec::with_capacity(n_items);
    let mut ndcg_sum = 0.0;
    let mut recall_sum = 0.0;
    let mut eval_users = 0usize;
    let mut positives = HashSet::new();

    for (user, test_items) in split.test_items.iter().enumerate() {
        if test_items.is_empty() {
            continue;
        }
        score_user(user, &mut scores);
        positives.clear();
        positives.extend(test_items.iter().copied());
        let seen = &split.train_items[user];
        order.clear();
        for item in 0..n_items as u32 {
            let in_train = seen.binary_search(&item).is_ok();
            if in_train && !positives.contains(&item) {
                continue;
            }
            order.push(item);
        }
        order.sort_by(|&left, &right| {
            scores[right as usize]
                .total_cmp(&scores[left as usize])
                .then(left.cmp(&right))
        });
        let hits: Vec<bool> = order
            .iter()
            .take(k)
            .map(|item| positives.contains(item))
            .collect();
        let n_pos = positives.len();
        ndcg_sum += crate::metrics::ndcg_at_k(&hits, n_pos, k);
        recall_sum += crate::metrics::recall_at_k(&hits, n_pos);
        eval_users += 1;
    }
    if eval_users == 0 {
        return Err(Error::Split("no users have test positives".into()));
    }
    Ok(RankingReport {
        k,
        ndcg: ndcg_sum / eval_users as f64,
        recall: recall_sum / eval_users as f64,
        eval_users,
        n_users: split.train_items.len(),
        n_items,
        train_pairs: split.train_pairs,
        test_pairs: split.test_pairs,
    })
}

//! Most-popular item ranking, scored the way Cornac's `MostPop` is scored.
//!
//! Popularity is the number of distinct training pairs per item
//! (`np.ediff1d(csc_matrix.indptr)`). Evaluation follows `ranking_eval` with
//! `exclude_unknowns=True` and `rating_threshold=1`:
//!
//! - users or items that never appear in training are dropped
//! - duplicate pairs inside one side of the split are dropped
//! - a training item is removed from the candidate list unless it is also a
//!   test positive
//! - users with no remaining test positives are skipped
//! - the reported score is the unweighted mean over the users that remain
//!
//! Ties break toward the lower internal item index. Cornac breaks the same
//! ties with `np.argpartition` plus an unstable `argsort`, which is not a
//! stable rule across NumPy versions. On these benchmarks the two rules move
//! NDCG@10 by about 0.0001 when a user's cutoff sits inside a popularity tie.

use std::collections::{HashMap, HashSet};

use crate::metrics::{ndcg_at_k, recall_at_k};
use crate::split::ratio_split;
use crate::Error;
use crate::Interactions;

#[derive(Clone, Debug)]
pub struct RankingReport {
    pub k: usize,
    pub ndcg: f64,
    pub recall: f64,
    pub eval_users: usize,
    pub n_users: usize,
    pub n_items: usize,
    pub train_pairs: usize,
    pub test_pairs: usize,
}

/// 80/20 `RatioSplit` at `seed`, then MostPop at `k`.
pub fn evaluate_mostpop(
    interactions: &Interactions,
    test_size: f64,
    seed: u32,
    k: usize,
) -> Result<RankingReport, Error> {
    if interactions.users.len() != interactions.items.len() {
        return Err(Error::Format(
            "user and item columns have different lengths".into(),
        ));
    }
    let pairs: Vec<(u32, u32)> = interactions.pairs().collect();
    let split = ratio_split(&pairs, test_size, seed)?;
    evaluate_split(&split.train, &split.test, k)
}

/// MostPop on an already split pair list. Order is Cornac's first-seen order.
pub fn evaluate_split(
    train: &[(u32, u32)],
    test: &[(u32, u32)],
    k: usize,
) -> Result<RankingReport, Error> {
    if k == 0 {
        return Err(Error::Split("k must be at least 1".into()));
    }
    let indexed = index_split(train, test)?;
    rank_mostpop(&indexed, k)
}

struct IndexedSplit {
    train_items: Vec<Vec<u32>>,
    test_items: Vec<Vec<u32>>,
    popularity: Vec<u32>,
    train_pairs: usize,
    test_pairs: usize,
}

fn index_split(train: &[(u32, u32)], test: &[(u32, u32)]) -> Result<IndexedSplit, Error> {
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

fn rank_mostpop(split: &IndexedSplit, k: usize) -> Result<RankingReport, Error> {
    let n_items = split.popularity.len();
    let mut order: Vec<u32> = (0..n_items as u32).collect();
    order.sort_by(|&left, &right| {
        split.popularity[right as usize]
            .cmp(&split.popularity[left as usize])
            .then(left.cmp(&right))
    });

    let mut ndcg_sum = 0.0;
    let mut recall_sum = 0.0;
    let mut eval_users = 0usize;
    let mut positives = HashSet::new();

    for (user, test_items) in split.test_items.iter().enumerate() {
        if test_items.is_empty() {
            continue;
        }
        positives.clear();
        positives.extend(test_items.iter().copied());
        let seen = &split.train_items[user];
        let mut hits = Vec::with_capacity(k.min(n_items));
        for &item in &order {
            let in_train = seen.binary_search(&item).is_ok();
            if in_train && !positives.contains(&item) {
                continue;
            }
            hits.push(positives.contains(&item));
            if hits.len() == k {
                break;
            }
        }
        let n_pos = positives.len();
        ndcg_sum += ndcg_at_k(&hits, n_pos, k);
        recall_sum += recall_at_k(&hits, n_pos);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tie_free_fixture_matches_cornac() {
        // Train degrees are 6, 5, 4, 3, 2, so the top-k order has no ties.
        // Cornac 3.3.1 BaseMethod.from_splits + MostPop reports
        // NDCG@10 = 0.8769765845238192 and Recall@10 = 1.
        let mut train = Vec::new();
        for item in 0..5u32 {
            for user in 0..(6 - item) {
                train.push((user, item));
            }
        }
        let test = vec![(5, 1), (5, 2), (4, 2), (4, 3), (3, 4)];
        let report = evaluate_split(&train, &test, 10).unwrap();
        assert_eq!(report.n_users, 6);
        assert_eq!(report.n_items, 5);
        assert_eq!(report.eval_users, 3);
        assert!((report.ndcg - 0.8769765845238192).abs() < 1e-12);
        assert!((report.recall - 1.0).abs() < 1e-12);
    }
}

//! Cornac ranking metrics for binary relevance.
//!
//! `NDCG.dcg_score` uses gain `2^rel - 1` and discount `1 / log2(rank + 2)`
//! with ranks starting at 0. `Recall` divides hits inside the cutoff by the
//! number of positive items.

/// Discounted cumulative gain of a ranked hit list. `true` is a relevant item.
pub fn dcg(hits: &[bool]) -> f64 {
    hits.iter()
        .enumerate()
        .map(|(rank, hit)| {
            if *hit {
                1.0 / ((rank + 2) as f64).log2()
            } else {
                0.0
            }
        })
        .sum()
}

/// Ideal DCG for `n_pos` relevant items, truncated at `k`.
pub fn idcg(n_pos: usize, k: usize) -> f64 {
    let kept = n_pos.min(k);
    (0..kept).map(|rank| 1.0 / ((rank + 2) as f64).log2()).sum()
}

pub fn ndcg_at_k(hits: &[bool], n_pos: usize, k: usize) -> f64 {
    let ideal = idcg(n_pos, k);
    if ideal == 0.0 {
        0.0
    } else {
        dcg(hits) / ideal
    }
}

/// Mean NDCG and Recall over the users Cornac actually scores.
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

pub fn recall_at_k(hits: &[bool], n_pos: usize) -> f64 {
    if n_pos == 0 {
        0.0
    } else {
        let hits = hits.iter().filter(|hit| **hit).count() as f64;
        hits / n_pos as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discounts_match_the_cornac_formula() {
        // Positions 0 and 1 relevant: 1/log2(2) + 1/log2(3).
        let gain = dcg(&[true, true]);
        assert!((gain - (1.0 + 1.0 / 3.0_f64.log2())).abs() < 1e-12);
        assert!((idcg(2, 10) - gain).abs() < 1e-12);
        assert!((ndcg_at_k(&[true, true], 2, 10) - 1.0).abs() < 1e-12);
        assert!((recall_at_k(&[true, false], 2) - 0.5).abs() < 1e-12);
    }
}

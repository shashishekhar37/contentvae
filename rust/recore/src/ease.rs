//! Cornac `EASE` with `posB=False`.
//!
//! The Gram matrix `G = XᵀX` is accumulated from each user's item list, so the
//! user-item matrix stays sparse. `X` is the binarized training split. Then
//!
//! ```text
//! P = (G + λI)⁻¹
//! Bᵢⱼ = Pᵢⱼ / (−Pⱼⱼ)   for i ≠ j, and 0 on the diagonal
//! ```
//!
//! which is what `cornac.models.EASE.fit` computes with `np.linalg.inv`. Scores
//! for a user are the sum of the rows of `B` for the items that user touched.
//!
//! `auto` λ matches the benchmark: `round(max(10, 1.5 * mean item degree), 1)`,
//! with the mean taken in float32 the way NumPy 2 does.

use crate::indexed::{average_scores, index_split};
use crate::lapack::invert_spd;
use crate::metrics::RankingReport;
use crate::split::ratio_split;
use crate::Error;
use crate::Interactions;

#[derive(Clone, Debug)]
pub struct EaseReport {
    pub lambda: f64,
    pub ranking: RankingReport,
}

/// 80/20 split, then EASE at `k`. `lambda = None` uses the benchmark's auto λ.
pub fn evaluate_ease(
    interactions: &Interactions,
    test_size: f64,
    seed: u32,
    lambda: Option<f64>,
    k: usize,
) -> Result<EaseReport, Error> {
    if interactions.users.len() != interactions.items.len() {
        return Err(Error::Format(
            "user and item columns have different lengths".into(),
        ));
    }
    if let Some(value) = lambda {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::Model("EASE lambda must be greater than zero".into()));
        }
    }
    let pairs: Vec<(u32, u32)> = interactions.pairs().collect();
    let split = ratio_split(&pairs, test_size, seed)?;
    let indexed = index_split(&split.train, &split.test)?;
    let lambda =
        lambda.unwrap_or_else(|| cornac_auto_lambda(indexed.train_pairs, indexed.popularity.len()));
    let weights = ease_weights(&indexed.train_items, lambda)?;
    let n_items = indexed.popularity.len();
    let ranking = average_scores(&indexed, k, |user, scores| {
        scores.fill(0.0);
        for &item in &indexed.train_items[user] {
            let row = &weights[item as usize * n_items..(item as usize + 1) * n_items];
            for (slot, weight) in scores.iter_mut().zip(row) {
                *slot += *weight;
            }
        }
    })?;
    Ok(EaseReport { lambda, ranking })
}

/// `round(max(10, 1.5 * mean_item_degree), 1)` with a float32 mean.
pub fn cornac_auto_lambda(train_pairs: usize, n_items: usize) -> f64 {
    let mean = (train_pairs as f32) / (n_items as f32);
    let raw = 10.0f32.max(1.5 * mean);
    python_round_1(f64::from(raw))
}

/// Half-to-even rounding at one decimal place, on the float64 value `x * 10`.
fn python_round_1(value: f64) -> f64 {
    let scaled = value * 10.0;
    let floor = scaled.floor();
    let fraction = scaled - floor;
    let rounded = if fraction > 0.5 || (fraction == 0.5 && (floor as i64) % 2 != 0) {
        floor + 1.0
    } else {
        floor
    };
    rounded / 10.0
}

fn ease_weights(train_items: &[Vec<u32>], lambda: f64) -> Result<Vec<f64>, Error> {
    let n = train_items
        .iter()
        .flat_map(|items| items.iter().copied())
        .map(|item| item as usize + 1)
        .max()
        .ok_or_else(|| Error::Model("EASE training data has no items".into()))?;
    let mut gram = vec![0.0; n * n];
    for items in train_items {
        for &left in items {
            for &right in items {
                gram[left as usize + right as usize * n] += 1.0;
            }
        }
    }
    for item in 0..n {
        gram[item + item * n] += lambda;
    }
    invert_spd(&mut gram, n)?;
    let mut diag = vec![0.0; n];
    for item in 0..n {
        diag[item] = gram[item + item * n];
    }
    let mut weights = vec![0.0; n * n];
    for col in 0..n {
        let scale = -diag[col];
        if scale == 0.0 {
            return Err(Error::Model(
                "EASE inverse has a zero diagonal entry".into(),
            ));
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            weights[row * n + col] = gram[row + col * n] / scale;
        }
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_decimal_round_matches_python() {
        // These decimals are exact halfway cases in binary, where this
        // half-to-even rule matches Python. A few other decimals (12.35, 66.45)
        // go through CPython's shortest-float dtoa and differ; the dataset
        // check compares the computed λ with the published auto_lamb.
        let cases = [
            (10.04, 10.0),
            (33.64, 33.6),
            (33.65, 33.6),
            (33.66, 33.7),
            (33.74, 33.7),
            (33.75, 33.8),
            (66.44, 66.4),
            (246.75, 246.8),
            (246.84, 246.8),
            (12.25, 12.2),
            (1.25, 1.2),
            (1.35, 1.4),
        ];
        for (value, expected) in cases {
            let got = python_round_1(value);
            assert!(
                (got - expected).abs() < 1e-9,
                "round({value}, 1) = {got}, python = {expected}"
            );
        }
    }

    #[test]
    fn fixture_weights_match_numpy_inverse() {
        // Same 5-item Gram Cornac builds for the tie-free fixture, λ = 500.
        // numpy.linalg.inv then B = P / (-diag(P)) with a zero diagonal gives
        // B[0, 1] = 0.009769667608852851.
        let mut train = vec![Vec::new(); 6];
        for item in 0..5u32 {
            for user in 0..(6 - item) {
                train[user as usize].push(item);
            }
        }
        let weights = ease_weights(&train, 500.0).unwrap();
        assert!((weights[1] - 0.009769667608852851).abs() < 1e-12);
        assert!((weights[5] - 0.00978901567321187).abs() < 1e-12);
        assert!((weights[4 * 5 + 3] - 0.003914440349283437).abs() < 1e-12);
        for item in 0..5 {
            assert_eq!(weights[item * 5 + item], 0.0);
        }
    }
}

//! Cornac `RatioSplit` with `test_size=0.2` and `val_size=0`.
//!
//! The shuffle is NumPy's `RandomState.permutation`. Train is the prefix of
//! that permutation and test is the suffix, which together cover every row
//! when there is no validation slice. `math.ceil` decides the test count.

use crate::rng::NumpyRandomState;
use crate::Error;

/// Train and test rows in Cornac's permutation order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShuffledSplit {
    pub train: Vec<(u32, u32)>,
    pub test: Vec<(u32, u32)>,
}

/// `RatioSplit.validate_size` for a fractional or absolute test size and no
/// validation rows.
pub fn cornac_test_count(n: usize, test_size: f64) -> Result<usize, Error> {
    if test_size <= 0.0 || !test_size.is_finite() {
        return Err(Error::Split(format!(
            "test_size={test_size} should be greater than zero"
        )));
    }
    if test_size >= n as f64 {
        return Err(Error::Split(format!(
            "test_size={test_size} should be smaller than data_size={n}"
        )));
    }
    let count = if test_size < 1.0 {
        (test_size * n as f64).ceil() as usize
    } else {
        test_size as usize
    };
    if count == 0 || count >= n {
        return Err(Error::Split(format!(
            "test count {count} does not leave a non-empty train split of {n} rows"
        )));
    }
    Ok(count)
}

/// Shuffle `pairs` the way `RatioSplit._split` does. Row order is the
/// permutation order, which is what assigns Cornac's internal ids.
pub fn ratio_split(
    pairs: &[(u32, u32)],
    test_size: f64,
    seed: u32,
) -> Result<ShuffledSplit, Error> {
    let n = pairs.len();
    let test_count = cornac_test_count(n, test_size)?;
    let train_count = n - test_count;
    let perm = NumpyRandomState::new(seed).permutation(n);
    let train = perm[..train_count].iter().map(|&idx| pairs[idx]).collect();
    let test = perm[n - test_count..]
        .iter()
        .map(|&idx| pairs[idx])
        .collect();
    Ok(ShuffledSplit { train, test })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_matches_python_on_the_benchmark_sizes() {
        // math.ceil(0.2 * n) for the filtered benchmark matrices.
        assert_eq!(cornac_test_count(10, 0.2).unwrap(), 2);
        assert_eq!(cornac_test_count(11, 0.2).unwrap(), 3);
        assert_eq!(cornac_test_count(101_237, 0.2).unwrap(), 20_248);
        assert_eq!(cornac_test_count(52_003, 0.2).unwrap(), 10_401);
        assert_eq!(cornac_test_count(568_892, 0.2).unwrap(), 113_779);
    }

    #[test]
    fn split_follows_numpy_permutation() {
        let pairs: Vec<(u32, u32)> = (0..20).map(|i| (i, (i * 3) % 7)).collect();
        let split = ratio_split(&pairs, 0.2, 42).unwrap();
        assert_eq!(
            split.train,
            vec![
                (0, 0),
                (17, 2),
                (15, 3),
                (1, 3),
                (8, 3),
                (5, 1),
                (11, 5),
                (3, 2),
                (18, 5),
                (16, 6),
                (13, 4),
                (2, 6),
                (9, 6),
                (19, 1),
                (4, 5),
                (12, 1),
            ]
        );
        assert_eq!(split.test, vec![(7, 0), (10, 2), (14, 0), (6, 4)]);
    }
}

//! NumPy's legacy `RandomState` (MT19937).
//!
//! Cornac's `RatioSplit` shuffles with `numpy.random.RandomState(seed)`, not
//! with `np.random.default_rng`. The permutation has to match that generator
//! or the train and test edges will not be the ones behind the published runs.

const N: usize = 624;
const M: usize = 397;

pub struct NumpyRandomState {
    key: [u32; N],
    pos: usize,
}

impl NumpyRandomState {
    pub fn new(seed: u32) -> Self {
        let mut key = [0u32; N];
        let mut state = seed;
        for (pos, slot) in key.iter_mut().enumerate() {
            *slot = state;
            state = 1_812_433_253u32
                .wrapping_mul(state ^ (state >> 30))
                .wrapping_add(pos as u32 + 1);
        }
        Self { key, pos: N }
    }

    fn twist(&mut self) {
        for i in 0..(N - M) {
            let y = (self.key[i] & 0x8000_0000) | (self.key[i + 1] & 0x7fff_ffff);
            let mag = if y & 1 == 0 { 0 } else { 0x9908_b0df };
            self.key[i] = self.key[i + M] ^ (y >> 1) ^ mag;
        }
        for i in (N - M)..(N - 1) {
            let y = (self.key[i] & 0x8000_0000) | (self.key[i + 1] & 0x7fff_ffff);
            let mag = if y & 1 == 0 { 0 } else { 0x9908_b0df };
            self.key[i] = self.key[i + M - N] ^ (y >> 1) ^ mag;
        }
        let y = (self.key[N - 1] & 0x8000_0000) | (self.key[0] & 0x7fff_ffff);
        let mag = if y & 1 == 0 { 0 } else { 0x9908_b0df };
        self.key[N - 1] = self.key[M - 1] ^ (y >> 1) ^ mag;
        self.pos = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos == N {
            self.twist();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Uniform integer in `0..=max`, matching `RandomState.randint(0, max + 1)`.
    pub fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        loop {
            let value = self.next_u32() & mask;
            if value <= max {
                return value;
            }
        }
    }

    /// `RandomState.permutation(n)`: Fisher–Yates over `0..n`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..n).collect();
        if n < 2 {
            return order;
        }
        for i in (1..n).rev() {
            let j =
                self.interval(u32::try_from(i).expect("permutation length fits in u32")) as usize;
            order.swap(i, j);
        }
        order
    }
}

#[cfg(test)]
mod tests {
    use super::NumpyRandomState;

    #[test]
    fn permutation_matches_numpy_random_state() {
        // numpy.random.RandomState(42).permutation(20)
        let mut rng = NumpyRandomState::new(42);
        assert_eq!(
            rng.permutation(20),
            vec![0, 17, 15, 1, 8, 5, 11, 3, 18, 16, 13, 2, 9, 19, 4, 12, 7, 10, 14, 6]
        );
        // numpy.random.RandomState(1).permutation(15)
        let mut rng = NumpyRandomState::new(1);
        assert_eq!(
            rng.permutation(15),
            vec![3, 7, 6, 2, 10, 4, 1, 13, 0, 14, 9, 8, 12, 11, 5]
        );
    }
}

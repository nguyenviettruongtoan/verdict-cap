//! Repeatable uniform sampling without replacement and finite-population inference.
pub fn draw(size: usize, n: usize, seed: u64) -> Vec<usize> {
    let mut ids: Vec<_> = (0..size).collect();
    let mut state = seed;
    for i in 0..n {
        let width = (size - i) as u64;
        // Rejection avoids bias from the incomplete block of 64-bit integers.
        let offset = loop {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            if z >= width.wrapping_neg() % width {
                break (z % width) as usize;
            }
        };
        ids.swap(i, i + offset);
    }
    ids.truncate(n);
    ids
}

pub fn factor(size: usize, n: usize) -> f64 {
    (size - n) as f64 / ((size - 1) as f64 * n as f64)
}

pub struct Interval {
    log_factorial: Vec<f64>,
    n: usize,
    size: usize,
}

impl Interval {
    pub fn new(size: usize, n: usize) -> Self {
        let mut log_factorial = vec![0.0];
        for i in 1..=size {
            log_factorial.push(log_factorial[i - 1] + (i as f64).ln());
        }
        Self {
            log_factorial,
            n,
            size,
        }
    }

    fn choose(&self, a: usize, b: usize) -> f64 {
        self.log_factorial[a] - self.log_factorial[b] - self.log_factorial[a - b]
    }

    fn lower(&self, hits: usize) -> usize {
        // Smallest total K for which observing >= hits is plausible.
        let mut left = hits;
        let mut right = self.size - self.n + hits;
        let normalizer = self.choose(self.size, self.n);
        while left < right {
            let k = left + (right - left) / 2;
            let tail: f64 = (hits..=k.min(self.n))
                .map(|x| {
                    (self.choose(k, x) + self.choose(self.size - k, self.n - x) - normalizer).exp()
                })
                .sum();
            if tail < 0.025 - 1e-10 {
                left = k + 1;
            } else {
                right = k;
            }
        }
        left
    }

    pub fn bounds(&self, hits: usize) -> (usize, usize) {
        (self.lower(hits), self.size - self.lower(self.n - hits))
    }
}

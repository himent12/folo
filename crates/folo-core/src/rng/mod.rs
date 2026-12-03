//! Seeded, reproducible random numbers (xoshiro256++ seeded via SplitMix64) and counter-based
//! deterministic Philox-4x32-10 generation ([`philox`]).

pub mod philox;

/// A xoshiro256++ generator (not cryptographically secure).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    s: [u64; 4],
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

macro_rules! rng_fns {
    ($($doc:literal $(#[$m:meta])* pub fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* })*) => {
        $(#[doc = $doc] $(#[$m])* pub fn $name ($($args)*) -> $ret { $($body)* })*
    };
}

impl Rng {
    /// Algorithm name stored alongside [`Rng::state`] in checkpoints.
    pub const ALGO: &'static str = "xoshiro256pp";

    rng_fns! {
        "Full generator state for checkpoints." pub fn state(&self) -> [u64; 4] { self.s }
        "Resume from [`Rng::state`]; returns `None` for the all-zero state." pub fn from_state(s: [u64; 4]) -> Option<Rng> { (s != [0; 4]).then_some(Rng { s }) }
        "Generator from a 64-bit seed (identical streams across platforms)." pub fn seed(mut st: u64) -> Self { Rng { s: std::array::from_fn(|_| splitmix64(&mut st)) } }
        "Next 32 random bits." #[inline] pub fn next_u32(&mut self) -> u32 { (self.next_u64() >> 32) as u32 }
        "Uniform in `[0, 1)` with 24 bits of precision." #[inline] pub fn next_f32(&mut self) -> f32 { (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32) }
        "Uniform in `[0, 1)` with 53 bits of precision." #[inline] pub fn next_f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) }
        "Uniform in `[lo, hi)`." #[inline] pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.next_f32() }
        "True with probability `p`." #[inline] pub fn bernoulli(&mut self, p: f64) -> bool { self.next_f64() < p }
        "Independent child generator derived from `self`." pub fn fork(&mut self) -> Rng { Rng::seed(self.next_u64()) }
    }

    /// Next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = (s[0].wrapping_add(s[3])).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Unbiased uniform integer in `0..n` (Lemire's method; `n > 0`).
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "Rng::below(0)");
        loop {
            let m = (self.next_u64() as u128) * (n as u128);
            if (m as u64) >= n.wrapping_neg() % n {
                return (m >> 64) as u64;
            }
        }
    }

    /// Standard normal sample (Box-Muller in `f64`).
    pub fn normal(&mut self) -> f32 {
        let (u1, u2) = (1.0 - self.next_f64(), self.next_f64());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    /// Fill `out` with normal samples `(mean, std)` using both Box-Muller outputs.
    pub fn fill_normal(&mut self, out: &mut [f32], mean: f32, std: f32) {
        let (pairs, rest) = out.as_chunks_mut::<2>();
        for pair in pairs {
            let r = (-2.0 * (1.0 - self.next_f64()).ln()).sqrt();
            let (s, c) = (std::f64::consts::TAU * self.next_f64()).sin_cos();
            pair[0] = mean + std * (r * c) as f32;
            pair[1] = mean + std * (r * s) as f32;
        }
        for v in rest {
            *v = mean + std * self.normal();
        }
    }

    /// Fisher-Yates shuffle in place.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_spread_and_round_trip() {
        let (mut a, mut b) = (Rng::seed(42), Rng::seed(42));
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let (mut r, n) = (Rng::seed(7), 100_000);
        let mut v = vec![0f32; n];
        r.fill_normal(&mut v, 1.0, 2.0);
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        assert!((mean - 1.0).abs() < 0.03 && (var.sqrt() - 2.0).abs() < 0.03, "{mean} {var}");
        assert!(((0..n).map(|_| r.next_f32() as f64).sum::<f64>() / n as f64 - 0.5).abs() < 0.01);
        let mut counts = [0usize; 5];
        for _ in 0..n {
            counts[r.below(5) as usize] += 1;
        }
        assert!(counts.iter().all(|&c| (c as f64 - n as f64 / 5.0).abs() < 1000.0));

        let mut a = Rng::seed(99);
        for _ in 0..10 {
            a.next_u64();
        }
        let mut b = Rng::from_state(a.state()).unwrap();
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert!(Rng::from_state([0; 4]).is_none() && Rng::ALGO == "xoshiro256pp");
    }
}

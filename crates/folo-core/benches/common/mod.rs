//! Shared timing and parity helpers for `folo-core` benchmarks.
#![allow(dead_code)]

use std::hint::black_box;
use std::time::{Duration, Instant};

use folo_core::{Result, Tensor};

pub fn env_u64(var: &str, default: u64) -> u64 {
    std::env::var(var).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

pub fn budget(default_ms: u64) -> Duration {
    Duration::from_millis(env_u64("FOLO_BENCH_BUDGET_MS", default_ms))
}

/// First non-flag CLI argument used as a benchmark case substring filter.
pub fn filter_arg() -> Option<String> {
    std::env::args().skip(1).find(|a| !a.starts_with('-'))
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Lower quartile of `v`.
pub fn quartile(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 4]
}

/// Maximum absolute elementwise difference between two finite `f32` tensors of matching length.
pub fn max_abs_diff(a: &Tensor, b: &Tensor, label: &str) -> f32 {
    let (av, bv) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
    assert_eq!(av.len(), bv.len(), "{label}: len");
    av.iter().zip(&bv).fold(0.0f32, |worst, (&x, &y)| {
        assert!(x.is_finite() && y.is_finite(), "{label}: non-finite output ({x} vs {y})");
        worst.max((x - y).abs())
    })
}

pub fn median_and_min(budget: Duration, mut f: impl FnMut()) -> (f64, f64) {
    (0..3).for_each(|_| f());
    let (mut t, start) = (Vec::new(), Instant::now());
    while t.len() < 7 || start.elapsed() < budget {
        let s = Instant::now();
        f();
        t.push(s.elapsed().as_secs_f64());
    }
    t.sort_by(f64::total_cmp);
    (t[t.len() / 2], t[0])
}

pub fn median_ms(budget: Duration, f: impl FnMut()) -> f64 {
    median_and_min(budget, f).0 * 1e3
}

pub fn best_dur(budget: Duration, min_runs: usize, mut f: impl FnMut()) -> Duration {
    f();
    let (mut best, start, mut runs) = (Duration::MAX, Instant::now(), 0);
    while runs < min_runs || start.elapsed() < budget {
        let t = Instant::now();
        f();
        (best, runs) = (best.min(t.elapsed()), runs + 1);
    }
    best
}

pub fn assert_bits_eq(a: &Tensor, b: &Tensor, label: &str) -> Result<()> {
    let (av, bv) = (a.to_vec::<f32>()?, b.to_vec::<f32>()?);
    assert_eq!(av.len(), bv.len(), "{label}: len");
    for (x, y) in av.into_iter().zip(bv) {
        assert!(x.is_finite() && x.to_bits() == y.to_bits(), "{label}: {x} vs {y}");
    }
    Ok(())
}

pub fn paired_medians(
    rounds: usize,
    warmup: usize,
    iters: usize,
    scale: f64,
    mut f: impl FnMut(bool) -> Result<Tensor>,
) -> Result<[f64; 2]> {
    let mut times = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
    for i in 0..rounds {
        for j in 0..2 {
            let k = (i + j) % 2;
            for _ in 0..warmup {
                black_box(f(k == 1)?);
            }
            let t = Instant::now();
            for _ in 0..iters {
                black_box(f(k == 1)?);
            }
            times[k].push(t.elapsed().as_secs_f64() * scale / iters as f64);
        }
    }
    Ok(times.map(median))
}

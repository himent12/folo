//! Activation statistics of one quantised boundary: minimum and maximum, histograms, and the range search.
//!
//! [`BoundaryStats::record`] spreads the channels of an activation over the current Rayon pool. Every statistic is
//! an order-free merge (minimum, maximum with [one zero](canonical_zero), integer counts), so the result does not
//! depend on the thread count, bit for bit.

use rayon::prelude::*;

use super::{BINS, CH_BINS, Method};

/// Activation elements handed to one Rayon task at least, so small maps are not split into tasks that cost more to
/// schedule than to count.
const MIN_TASK: usize = 1 << 14;

/// Minimum, maximum and histogram of one tensor or channel.
#[derive(Default)]
pub(super) struct Stats {
    min: f32,
    max: f32,
    seen: bool,
    hist: Vec<u64>,
}

/// Uniform histogram bins over a [`Stats`]' observed range.
#[derive(Clone, Copy)]
struct Binning {
    lo: f64,
    width: f64,
    last: isize,
}

impl Binning {
    #[inline]
    fn bin(self, x: f32) -> usize {
        (((x as f64 - self.lo) / self.width) as isize).clamp(0, self.last) as usize
    }
}

crate::short_fns! {
    fn canonical_zero(x: f32) -> f32 => if x == 0.0 { 0.0 } else { x } => "`0.0` for either zero. `f32::min` and `f32::max` may return `-0.0` or `0.0` when both occur, so without this the sign of a stored range end, and its JSON, would depend on the order of the merge.";
    fn min_max(v: &[f32]) -> [f32; 2] => v.iter().fold([v[0]; 2], |[lo, hi], &x| [lo.min(x), hi.max(x)]);
    fn join([a, b]: [f32; 2], [c, d]: [f32; 2]) -> [f32; 2] => [a.min(c), b.max(d)];
    fn add_counts(mut a: Vec<u64>, b: Vec<u64>) -> Vec<u64> => { a.iter_mut().zip(b).for_each(|(a, b)| *a += b); a };
    pub(super) fn first_non_finite(v: &[f32]) -> Option<f32> => v.par_chunks(MIN_TASK).find_map_first(|part| part.iter().copied().find(|x| !x.is_finite())) => "The first non-finite element of `v`, in order.";
}

impl Stats {
    fn merge_range(&mut self, [lo, hi]: [f32; 2]) {
        if !self.seen {
            (self.min, self.max, self.seen) = (lo, hi, true);
        }
        self.min = canonical_zero(self.min.min(lo));
        self.max = canonical_zero(self.max.max(hi));
    }

    fn binning(&self, bins: usize) -> Binning {
        let span = (self.max as f64 - self.min as f64).max(1e-12);
        Binning { lo: self.min as f64, width: span / bins as f64, last: bins as isize - 1 }
    }

    /// The histogram, allocated on first use.
    fn hist_mut(&mut self, bins: usize) -> &mut [u64] {
        if self.hist.is_empty() {
            self.hist = vec![0; bins];
        }
        &mut self.hist
    }

    fn count(&mut self, counts: &[u64]) {
        for (h, &n) in self.hist_mut(counts.len()).iter_mut().zip(counts) {
            *h += n;
        }
    }

    /// `[lo, hi]` by `method`.
    pub(super) fn range(&self, method: Method) -> [f32; 2] {
        let bins = self.hist.len();
        if bins == 0 || method == Method::MinMax || self.max <= self.min {
            return [self.min, self.max];
        }
        let w = (self.max as f64 - self.min as f64) / bins as f64;
        let edge = |i: usize| self.min as f64 + w * i as f64;
        let total: u64 = self.hist.iter().sum();
        match method {
            Method::MinMax => unreachable!(),
            Method::Percentile { p } => {
                let cut = (p.clamp(0.0, 0.5) * total as f64) as u64;
                let (mut lo, mut acc) = (0usize, 0u64);
                while lo < bins && acc + self.hist[lo] <= cut {
                    acc += self.hist[lo];
                    lo += 1;
                }
                let (mut hi, mut acc) = (bins, 0u64);
                while hi > 0 && acc + self.hist[hi - 1] <= cut {
                    acc += self.hist[hi - 1];
                    hi -= 1;
                }
                let lo = lo.min(bins - 1);
                let hi = hi.clamp(lo + 1, bins);
                [edge(lo) as f32, edge(hi) as f32]
            }
            Method::Mse => self.mse_range(w, bins),
        }
    }

    /// Search `lo` over the lowest and `hi` over the highest edges with prefix sums.
    fn mse_range(&self, w: f64, n: usize) -> [f32; 2] {
        let c = |i: usize| self.min as f64 + w * (i as f64 + 0.5);
        let (mut s0, mut s1, mut s2) = (vec![0f64; n + 1], vec![0f64; n + 1], vec![0f64; n + 1]);
        for i in 0..n {
            let (h, x) = (self.hist[i] as f64, c(i));
            s0[i + 1] = s0[i] + h;
            s1[i + 1] = s1[i] + h * x;
            s2[i + 1] = s2[i] + h * x * x;
        }
        let edge = |i: usize| self.min as f64 + w * i as f64;
        let zero = (((0.0 - self.min as f64) / w).floor().max(0.0) as usize).min(n);
        let step = (n / 512).max(1);
        let los: Vec<usize> = (0..=zero).step_by(step).chain([zero]).collect();
        let his: Vec<usize> = (zero.max(1)..=n).rev().step_by(step).chain([zero.max(1)]).collect();
        let mut best = (f64::INFINITY, 0, n);
        for &l in &los {
            for &h in &his {
                if h <= l {
                    continue;
                }
                let (el, eh) = (edge(l).min(0.0), edge(h).max(0.0));
                let d = (eh - el) / 255.0;
                let below = s2[l] - 2.0 * el * s1[l] + el * el * s0[l];
                let above = (s2[n] - s2[h]) - 2.0 * eh * (s1[n] - s1[h]) + eh * eh * (s0[n] - s0[h]);
                let inside = (s0[h] - s0[l]) * d * d / 12.0;
                let e = below + above + inside;
                if e < best.0 {
                    best = (e, l, h);
                }
            }
        }
        [edge(best.1) as f32, edge(best.2) as f32]
    }
}

/// The per-tensor and per-channel statistics of one boundary.
#[derive(Default)]
pub(super) struct BoundaryStats {
    pub(super) tensor: Stats,
    pub(super) channels: Vec<Stats>,
}

impl BoundaryStats {
    /// Add the finite activation `v` (`[n, c, hw]`) to the ranges (`pass == 0`) or to the histograms between them.
    pub(super) fn record(&mut self, v: &[f32], [n, c, hw]: [usize; 3], pass: u8) {
        debug_assert_eq!(v.len(), n * c * hw);
        if self.channels.len() != c {
            self.channels = (0..c).map(|_| Stats::default()).collect();
        }
        if v.is_empty() {
            return;
        }
        let planes = |ch: usize| (0..n).map(move |img| &v[(img * c + ch) * hw..][..hw]);
        let channels = self.channels.par_iter_mut().enumerate().with_min_len((MIN_TASK / (n * hw)).max(1));
        if pass == 0 {
            let range = channels
                .map(|(ch, stats)| {
                    let range = planes(ch).map(min_max).reduce(join).expect("at least one image");
                    stats.merge_range(range);
                    range
                })
                .reduce_with(join);
            self.tensor.merge_range(range.expect("at least one channel"));
        } else {
            // One read of each plane fills its channel's histogram and this task's share of the tensor's.
            let tensor = self.tensor.binning(BINS);
            let counts = channels
                .fold(
                    || vec![0u64; BINS],
                    |mut counts, (ch, stats)| {
                        let channel = stats.binning(CH_BINS);
                        let hist = stats.hist_mut(CH_BINS);
                        for &x in planes(ch).flatten() {
                            hist[channel.bin(x)] += 1;
                            counts[tensor.bin(x)] += 1;
                        }
                        counts
                    },
                )
                .reduce_with(add_counts);
            self.tensor.count(&counts.expect("at least one channel"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(v: &[f32]) -> Stats {
        let mut s = BoundaryStats::default();
        s.record(v, [1, 1, v.len()], 0);
        s.record(v, [1, 1, v.len()], 1);
        s.tensor
    }

    #[test]
    fn ranges_have_their_known_answers() {
        let v: Vec<f32> = (0..20480).map(|i| i as f32).collect();
        let s = stats(&v);
        assert_eq!(s.range(Method::MinMax), [0.0, 20479.0]);
        assert_eq!(s.range(Method::Percentile { p: 0.0 }), [0.0, 20479.0]);
        let [lo, hi] = s.range(Method::Percentile { p: 0.01 });
        assert!((lo - 204.8).abs() < 12.0 && (hi - (20479.0 - 204.8)).abs() < 12.0, "[{lo}, {hi}]");
        let [lo, hi] = s.range(Method::Mse);
        assert!(lo == 0.0 && hi > 20479.0 * 0.98, "[{lo}, {hi}]");
        let mut v: Vec<f32> = (0..1_000_000).map(|i| (i % 100) as f32).collect();
        v.push(10_000.0);
        let s = stats(&v);
        assert_eq!(s.range(Method::MinMax), [0.0, 10_000.0]);
        let [lo, hi] = s.range(Method::Mse);
        assert!(lo == 0.0 && (3_900.0..4_900.0).contains(&hi), "[{lo}, {hi}]");
    }

    #[test]
    fn stats_handles_constant_channels_wide_spans_and_clamped_percentile() {
        // Constant (e.g. dead ReLU) channel: w == 0 must not produce NaN in Percentile or Mse.
        let methods = [Method::MinMax, Method::Percentile { p: 0.01 }, Method::Mse];
        for (val, s) in [(0.0, stats(&[0.0; 64])), (3.5, stats(&[3.5; 64]))] {
            assert!(methods.iter().all(|&m| s.range(m) == [val, val]));
        }
        // Wide span exceeding f32::MAX must not overflow to Inf/NaN in histogramming or range search.
        let wide = stats(&[-2.0e38, -1.0e38, 0.0, 1.0e38, 2.0e38]);
        for m in methods {
            let [lo, hi] = wide.range(m);
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi && lo >= -2.0e38 && hi <= 2.0e38);
        }
        // Clamped internal percentile never walks past `bins` or emits `hi > max`.
        let [lo, hi] = stats(&[0.0, 1.0, 2.0, 3.0]).range(Method::Percentile { p: 0.5 });
        assert!(lo.is_finite() && hi.is_finite() && lo < hi && lo >= 0.0 && hi <= 3.0);
    }

    /// The serial per-element accumulation that [`BoundaryStats::record`] must reproduce bit for bit, with its zeros
    /// made canonical.
    fn add_serial(s: &mut Stats, v: &[f32], pass: u8, bins: usize) {
        if pass == 0 {
            for &x in v {
                if !s.seen {
                    (s.min, s.max, s.seen) = (x, x, true);
                }
                s.min = s.min.min(x);
                s.max = s.max.max(x);
            }
            (s.min, s.max) = (canonical_zero(s.min), canonical_zero(s.max));
            return;
        }
        if s.hist.is_empty() {
            s.hist = vec![0; bins];
        }
        let span = (s.max as f64 - s.min as f64).max(1e-12);
        let (lo, w) = (s.min as f64, span / bins as f64);
        for &x in v {
            let b = (((x as f64 - lo) / w) as isize).clamp(0, bins as isize - 1) as usize;
            s.hist[b] += 1;
        }
    }

    fn record_serial(s: &mut BoundaryStats, v: &[f32], [n, c, hw]: [usize; 3], pass: u8) {
        add_serial(&mut s.tensor, v, pass, BINS);
        s.channels.resize_with(c, Stats::default);
        for (i, plane) in v.chunks_exact(hw.max(1)).enumerate().take(n * c) {
            add_serial(&mut s.channels[i % c], plane, pass, CH_BINS);
        }
    }

    #[test]
    fn record_matches_the_serial_accumulation_on_any_thread_count() {
        let mut rng = folo_core::rng::Rng::seed(7);
        // Batches of one and more, planes under and over a task, odd sizes, single pixels, one channel, no pixels.
        for shape in
            [[1, 3, 80 * 80], [3, 17, 41 * 23], [2, 64, 1], [1, 1, MIN_TASK + 3], [5, 2, 7], [1, 4, 0]]
        {
            let [n, c, hw] = shape;
            // Two batches, so ranges and counts also accumulate. Channel 0 is constant and channel 1 spans past
            // `f32::MAX`. The second pass of a real run sees the same images, so both passes read both batches.
            let batches: Vec<Vec<f32>> = (0..2)
                .map(|batch| {
                    (0..n * c * hw)
                        .map(|i| match i / hw % c {
                            0 => 0.5,
                            1 => rng.uniform(-1.5e38, 1.5e38) * 2.0,
                            ch => rng.uniform(-0.3, 0.7) * (ch + batch) as f32,
                        })
                        .collect()
                })
                .collect();
            let run = |record: fn(&mut BoundaryStats, &[f32], [usize; 3], u8)| {
                let mut s = BoundaryStats::default();
                for pass in 0..2 {
                    batches.iter().for_each(|v| record(&mut s, v, shape, pass));
                }
                s
            };
            let expected = run(record_serial);
            for threads in [1, 2, 5] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let got = pool.install(|| run(BoundaryStats::record));
                assert_eq!(got.channels.len(), c);
                let pairs =
                    got.channels.iter().zip(&expected.channels).chain([(&got.tensor, &expected.tensor)]);
                for (i, (got, want)) in pairs.enumerate() {
                    let ends = |s: &Stats| (s.min.to_bits(), s.max.to_bits(), s.seen);
                    assert_eq!(ends(got), ends(want), "{shape:?} {i} on {threads} threads");
                    // An image without pixels leaves the histogram unallocated here and all zero there.
                    assert!(got.hist == want.hist || hw == 0, "{shape:?} {i} on {threads} threads");
                    for m in [Method::MinMax, Method::Percentile { p: 1e-3 }, Method::Mse] {
                        let bits = |s: &Stats| s.range(m).map(f32::to_bits);
                        assert_eq!(bits(got), bits(want), "{shape:?} {i} {m:?} on {threads} threads");
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_zeros_and_subnormals_keep_their_bits_in_any_order() {
        let tiny = f32::from_bits(1);
        // At most four values each, so even the smallest shape holds all of them.
        let cases: [(&[f32], f32, f32); 5] = [
            (&[1.0, -0.0, 0.0, 1.0], 0.0, 1.0),
            (&[-1.0, 0.0, -0.0, -1.0], -1.0, 0.0),
            (&[0.0, -0.0, -0.0], 0.0, 0.0),
            (&[-0.0], 0.0, 0.0),
            (&[-0.0, tiny, 0.0, -tiny], -tiny, tiny),
        ];
        let pools =
            [1, 2, 5].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("test pool"));
        // Few values per plane, vector tails, and planes large enough to run as separate tasks.
        for shape in [[2, 2, 1], [1, 3, 37], [2, 5, MIN_TASK / 2 + 3]] {
            for (values, min, max) in cases {
                for rotate in 0..values.len() {
                    let v: Vec<f32> =
                        (rotate..).map(|i| values[i % values.len()]).take(shape.iter().product()).collect();
                    let mut serial = BoundaryStats::default();
                    record_serial(&mut serial, &v, shape, 0);
                    for pool in &pools {
                        let mut s = BoundaryStats::default();
                        pool.install(|| (0..2).for_each(|pass| s.record(&v, shape, pass)));
                        let bits = |s: &Stats| s.range(Method::MinMax).map(f32::to_bits);
                        let at = format!("{values:?} from {rotate} in {shape:?}");
                        assert_eq!(bits(&s.tensor), [min, max].map(f32::to_bits), "{at}");
                        assert!(s.channels.iter().map(bits).eq(serial.channels.iter().map(bits)), "{at}");
                        assert_eq!(s.tensor.hist.iter().sum::<u64>(), v.len() as u64, "{at}");
                    }
                }
            }
        }
    }

    #[test]
    fn first_non_finite_is_the_first_in_order() {
        let mut v = vec![1.0f32; 3 * MIN_TASK];
        assert_eq!(first_non_finite(&v), None);
        v[2 * MIN_TASK + 1] = f32::NEG_INFINITY;
        v[MIN_TASK - 1] = f32::INFINITY;
        v[MIN_TASK] = f32::NEG_INFINITY;
        assert_eq!(first_non_finite(&v), Some(f32::INFINITY));
        v[7] = f32::NAN;
        assert!(first_non_finite(&v).is_some_and(f32::is_nan));
    }
}

//! Opt-in class-balanced Repeat-Factor Sampling (RFS, Gupta et al. 2019).
//!
//! Computes exact per-class image frequencies `f_c = img_count[c] / N` and per-image repeat factors
//! `r_i = max_{c in image i} max(1.0, sqrt(t / f_c))` directly from [`Dataset::boxes`] with zero image
//! decoding, then decomposes each `r_i = base_i + frac_i` to produce a strictly constant epoch length
//! `epoch_len = sum_i base_i + floor(sum_i frac_i)` across all epochs via deterministic `O(N)`
//! systematic fractional sampling.

use crate::dataset::Dataset;
use crate::error::{DataError, Result};
use crate::rng::Rng;
use std::collections::HashMap;

/// Dedicated domain-separation tag for RFS fractional offset draws, distinct from the epoch shuffle
/// tag (`u64::MAX`), sample position streams (`0..epoch_len`), and multi-scale resolution draws.
const RFS_TAG: u64 = 0x5246_535F_5341_4D50;

/// Precomputed per-image repeat schedule for a dataset at threshold `t in (0.0, 1.0]`.
pub(super) struct RepeatFactorSampler {
    /// Deterministic base copy count `floor(r_i) >= 1` for each dataset index `i in 0..N`.
    base: Box<[usize]>,
    /// Scaled fractional weights `(index, w_i)` with `0.0 < w_i < 1.0` in strictly ascending `index`
    /// order, summing to `extra_count` (empty when `extra_count == 0`).
    frac_weights: Box<[(usize, f64)]>,
    /// Exact number of extra fractional copies drawn every epoch (`floor(sum_i frac_i)`).
    extra_count: usize,
    /// Constant epoch sample count `sum_i base_i + extra_count`.
    epoch_len: usize,
}

/// Computes exact Gupta et al. (2019) per-image repeat factors `r_i = max_{c in i} max(1.0, sqrt(t / f_c))`
/// from `ds.boxes(i)` without decoding any image.
///
/// Multiple boxes of the same class inside a single image count once toward `f_c`. Images without boxes
/// receive `r_i = 1.0`. Arbitrary `u32` class IDs are handled safely even if they exceed `ds.class_names().len()`.
pub(super) fn compute_repeat_factors(ds: &dyn Dataset, t: f64) -> Vec<f64> {
    let n = ds.len();
    let mut img_count: HashMap<u32, usize> = HashMap::new();
    let mut seen: Vec<u32> = Vec::new();
    for i in 0..n {
        seen.clear();
        seen.extend(ds.boxes(i).iter().map(|b| b.class));
        seen.sort_unstable();
        seen.dedup();
        for &c in &seen {
            *img_count.entry(c).or_insert(0) += 1;
        }
    }
    let n_f64 = n as f64;
    let class_repeat: HashMap<u32, f64> = img_count
        .into_iter()
        .map(|(c, cnt)| {
            let f_c = (cnt as f64) / n_f64;
            let r_c = (t / f_c).sqrt().max(1.0);
            (c, r_c)
        })
        .collect();
    let mut factors = Vec::with_capacity(n);
    for i in 0..n {
        let mut r_i = 1.0_f64;
        for b in ds.boxes(i) {
            if let Some(&r_c) = class_repeat.get(&b.class) {
                r_i = r_i.max(r_c);
            }
        }
        factors.push(r_i);
    }
    factors
}

impl RepeatFactorSampler {
    /// Builds the constant-length RFS schedule for `ds` at threshold `t` (`0.0 < t <= 1.0`).
    pub(super) fn new(ds: &dyn Dataset, t: f32) -> Result<Self> {
        debug_assert!(t.is_finite() && t > 0.0 && t <= 1.0);
        let factors = compute_repeat_factors(ds, f64::from(t));
        Self::from_factors(&factors)
    }

    fn from_factors(factors: &[f64]) -> Result<Self> {
        let mut base = Vec::with_capacity(factors.len());
        let mut raw_fracs: Vec<(usize, f64)> = Vec::new();
        let mut base_total = 0usize;
        let (mut frac_sum, mut frac_comp) = (0.0_f64, 0.0_f64);

        for (i, &r_i) in factors.iter().enumerate() {
            let r = r_i.max(1.0);
            let floor_r = r.floor();
            if !(floor_r.is_finite() && floor_r >= 1.0 && floor_r <= usize::MAX as f64) {
                return Err(DataError::Config(
                    "repeat_factor_t produces an epoch length that overflows usize".into(),
                ));
            }
            let base_i = floor_r as usize;
            let frac_i = (r - floor_r).max(0.0);
            debug_assert!(frac_i < 1.0);
            base_total = base_total.checked_add(base_i).ok_or_else(|| {
                DataError::Config("repeat_factor_t produces an epoch length that overflows usize".into())
            })?;
            base.push(base_i);
            if frac_i > 0.0 {
                // Neumaier compensated summation preserves accuracy on large datasets.
                let next = frac_sum + frac_i;
                if frac_sum.abs() >= frac_i.abs() {
                    frac_comp += (frac_sum - next) + frac_i;
                } else {
                    frac_comp += (frac_i - next) + frac_sum;
                }
                frac_sum = next;
                raw_fracs.push((i, frac_i));
            }
        }

        let frac_total = frac_sum + frac_comp;
        let extra_count = frac_total.floor() as usize;
        let epoch_len = base_total
            .checked_add(extra_count)
            .filter(|&len| len <= (isize::MAX as usize) / size_of::<usize>())
            .ok_or_else(|| {
                DataError::Config("repeat_factor_t produces an epoch length that overflows usize".into())
            })?;

        let frac_weights = if extra_count > 0 {
            let scale = (extra_count as f64) / frac_total;
            raw_fracs
                .into_iter()
                .filter_map(|(i, frac_i)| {
                    let w = frac_i * scale;
                    (w > 0.0).then_some((i, w))
                })
                .collect::<Vec<_>>()
                .into_boxed_slice()
        } else {
            Box::default()
        };

        Ok(Self { base: base.into_boxed_slice(), frac_weights, extra_count, epoch_len })
    }

    /// Constant sample count delivered per epoch (before any `drop_last` truncation).
    pub(super) fn epoch_len(&self) -> usize {
        self.epoch_len
    }

    /// Deterministically builds the unshuffled dataset index list of exact length [`Self::epoch_len`]
    /// for `(seed, epoch)`.
    pub(super) fn sample_epoch_indices(&self, seed: u64, epoch: u32) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.epoch_len);
        for (i, &copies) in self.base.iter().enumerate() {
            out.extend(std::iter::repeat_n(i, copies));
        }
        if self.extra_count > 0 {
            let u = Rng::derive(&[seed, epoch as u64, RFS_TAG]).f64();
            self.push_systematic_extras(u, &mut out);
        }
        debug_assert_eq!(out.len(), self.epoch_len);
        out
    }

    fn push_systematic_extras(&self, u: f64, out: &mut Vec<usize>) {
        let base_len = out.len();
        let mut acc = 0.0_f64;
        let mut picked = 0usize;
        for &(i, w) in &self.frac_weights {
            let next = acc + w;
            if picked < self.extra_count && next > (picked as f64) + u {
                out.push(i);
                picked += 1;
            }
            acc = next;
        }
        if picked < self.extra_count {
            top_up_unpicked(&self.frac_weights, out, base_len, self.extra_count - picked);
        }
    }
}

/// Deterministically fills any residual `need` extra slots left by floating-point rounding at the tail
/// of systematic sampling from the highest-weight unpicked indices (tie-broken by ascending index).
fn top_up_unpicked(frac_weights: &[(usize, f64)], out: &mut Vec<usize>, base_len: usize, need: usize) {
    let picked = &out[base_len..];
    let mut remaining: Vec<(usize, f64)> =
        frac_weights.iter().copied().filter(|(i, _)| picked.binary_search(i).is_err()).collect();
    remaining.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.extend(remaining.into_iter().take(need).map(|(i, _)| i));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox::BBox;
    use crate::dataset::{Dataset, InMemoryDataset, Split};
    use crate::image::{Image, Sample};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingDs {
        inner: InMemoryDataset,
        gets: AtomicUsize,
    }

    impl Dataset for CountingDs {
        fn len(&self) -> usize {
            self.inner.len()
        }
        fn get(&self, index: usize) -> Result<Sample> {
            self.gets.fetch_add(1, Ordering::Relaxed);
            self.inner.get(index)
        }
        fn boxes(&self, index: usize) -> &[BBox] {
            self.inner.boxes(index)
        }
        fn class_names(&self) -> &[String] {
            self.inner.class_names()
        }
        fn split(&self) -> Split {
            self.inner.split()
        }
    }

    fn mk_sample(classes: &[u32]) -> Sample {
        Sample {
            image: Image::new(8, 8, [10, 20, 30]),
            boxes: classes.iter().map(|&c| BBox::new(c, 0.5, 0.5, 0.2, 0.2)).collect(),
            weights: None,
        }
    }

    #[test]
    fn exact_gupta_factors_zero_decode_multibox_background_and_sparse_classes() {
        // N = 36, t = 0.25:
        // - 25 images with class 0 (plus image 29 also has class 0 -> 26/36 > 0.25 => r_0 = 1.0)
        // - 4 images (25..29) with class 1 (f_1 = 4/36 = 1/9 => r_1 = sqrt(0.25 * 9) = 1.5)
        // - 1 image (29) with THREE boxes of sparse class 99 + one box of class 0
        //   (counts ONCE toward img_count[99] = 1 => f_99 = 1/36 => r_99 = sqrt(0.25 * 36) = 3.0)
        // - 6 images (30..36) with no boxes (background => r_i = 1.0)
        let mut samples = Vec::with_capacity(36);
        for _ in 0..25 {
            samples.push(mk_sample(&[0]));
        }
        for _ in 0..4 {
            samples.push(mk_sample(&[1]));
        }
        samples.push(mk_sample(&[99, 99, 0, 99]));
        for _ in 0..6 {
            samples.push(mk_sample(&[]));
        }
        let ds = CountingDs {
            inner: InMemoryDataset {
                samples,
                classes: vec!["common".into(), "rare".into()],
                split: Split::Train,
            },
            gets: AtomicUsize::new(0),
        };

        let factors = compute_repeat_factors(&ds, 0.25);
        assert_eq!(ds.gets.load(Ordering::Relaxed), 0, "RFS must never decode images");
        assert_eq!(factors.len(), 36);
        for (i, &r) in factors.iter().enumerate() {
            let want = match i {
                0..=24 | 30..=35 => 1.0,
                25..=28 => 1.5,
                29 => 3.0,
                _ => unreachable!(),
            };
            assert!((r - want).abs() < 1e-12, "image {i}: got {r}, want {want}");
        }

        let sampler = RepeatFactorSampler::new(&ds, 0.25).unwrap();
        assert_eq!(ds.gets.load(Ordering::Relaxed), 0);
        // base_total = 25*1 + 4*1 + 1*3 + 6*1 = 38; frac_total = 4*0.5 = 2.0 => extra_count = 2 => epoch_len = 40.
        assert_eq!((sampler.epoch_len(), sampler.extra_count), (40, 2));

        let mut counts = vec![0usize; 36];
        let epochs = 400u32;
        for e in 0..epochs {
            let idx = sampler.sample_epoch_indices(7, e);
            assert_eq!(idx.len(), 40);
            for i in idx {
                counts[i] += 1;
            }
        }
        for i in 0..36 {
            let avg = counts[i] as f64 / epochs as f64;
            let want = factors[i];
            if (want - want.floor()).abs() < 1e-12 {
                assert_eq!(counts[i], (want as usize) * (epochs as usize), "exact integer repeat for {i}");
            } else {
                assert!((avg - want).abs() < 0.08, "image {i}: empirical avg {avg:.3} vs exact {want:.3}");
            }
        }
    }

    #[test]
    fn empty_boxes_dataset_and_top_up_rounding_guard() {
        let ds = InMemoryDataset {
            samples: (0..5).map(|_| mk_sample(&[])).collect(),
            classes: vec!["a".into()],
            split: Split::Train,
        };
        let sampler = RepeatFactorSampler::new(&ds, 0.5).unwrap();
        assert_eq!((sampler.epoch_len(), sampler.extra_count), (5, 0));
        assert_eq!(sampler.sample_epoch_indices(0, 0), vec![0, 1, 2, 3, 4]);

        // Exercise floating-point under-accumulation where sum(w_i) < extra_count and u is close to 1.0.
        let rounded = RepeatFactorSampler {
            base: vec![1, 1, 1, 1].into_boxed_slice(),
            frac_weights: vec![(0, 0.49), (1, 0.50), (2, 0.51), (3, 0.499)].into_boxed_slice(),
            extra_count: 2,
            epoch_len: 6,
        };
        let mut out = vec![0, 1, 2, 3];
        rounded.push_systematic_extras(0.999999999999, &mut out);
        assert_eq!(out.len(), 6);
        let extras = &out[4..];
        assert_eq!(extras.len(), 2);
        assert_ne!(extras[0], extras[1], "top-up must pick a distinct unpicked index");
        assert!(extras.contains(&2) || extras.contains(&1), "top-up picks highest-weight unpicked index");
    }
}

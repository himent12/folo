//! Opt-in class-balanced Repeat-Factor Sampling (RFS, Gupta et al. 2019).
//!
//! Computes exact per-class image frequencies `f_c = img_count[c] / N` and per-image repeat factors
//! `r_i = max_{c in image i} max(1.0, sqrt(t / f_c))` directly from [`Dataset::boxes`] with zero image
//! decoding, then decomposes each `r_i = base_i + frac_i` to produce a strictly constant epoch length
//! `epoch_len = sum_i base_i + floor(sum_i frac_i)` across all epochs via deterministic `O(N)`
//! systematic fractional sampling.

use crate::dataset::{Dataset, soft_scores::is_valid_score};
use crate::error::{DataError, Result, ensure_cfg, ensure_fmt};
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
fn compute_repeat_factors(ds: &dyn Dataset, t: f64, ignore_below: f32) -> Result<Vec<f64>> {
    if ignore_below == 0.0 {
        return factors_from_classes(ds.len(), t, |i| Ok(ds.boxes(i).iter().map(|b| b.class)));
    }
    factors_from_classes(ds.len(), t, |i| {
        let boxes = ds.boxes(i);
        let scores = ds.weights(i);
        if let Some(ws) = scores {
            ensure_fmt!(
                ws.len() == boxes.len(),
                "RFS image {i}: {} boxes but {} weights",
                boxes.len(),
                ws.len()
            );
            if let Some(j) = ws.iter().position(|&s| !is_valid_score(s)) {
                crate::error::bail_fmt!("RFS image {i}: weight {j} must be finite in (0, 1], got {}", ws[j]);
            }
        }
        Ok(boxes
            .iter()
            .enumerate()
            .filter_map(move |(j, b)| scores.is_none_or(|ws| ws[j] >= ignore_below).then_some(b.class)))
    })
}

// Use the same class selection for both passes. In particular, a rare class may be active
// elsewhere while appearing only as an ignore region in this image.
fn factors_from_classes<I: Iterator<Item = u32>>(
    n: usize,
    t: f64,
    classes: impl Fn(usize) -> Result<I>,
) -> Result<Vec<f64>> {
    let mut img_count: HashMap<u32, usize> = HashMap::new();
    let mut seen: Vec<u32> = Vec::new();
    for i in 0..n {
        seen.clear();
        seen.extend(classes(i)?);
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
        for c in classes(i)? {
            if let Some(&r_c) = class_repeat.get(&c) {
                r_i = r_i.max(r_c);
            }
        }
        factors.push(r_i);
    }
    Ok(factors)
}

impl RepeatFactorSampler {
    /// Builds the constant-length RFS schedule for `ds` at threshold `t` (`0.0 < t <= 1.0`).
    pub(super) fn new(ds: &dyn Dataset, t: f32, ignore_below: f32) -> Result<Self> {
        debug_assert!(t.is_finite() && t > 0.0 && t <= 1.0);
        let factors = compute_repeat_factors(ds, f64::from(t), ignore_below)?;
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
            ensure_cfg!(
                floor_r.is_finite() && floor_r >= 1.0 && floor_r <= usize::MAX as f64,
                "repeat_factor_t produces an epoch length that overflows usize"
            );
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
    use crate::test_util::{HookDataset, strings};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counting_ds(samples: Vec<Sample>, classes: &[&str]) -> (Arc<dyn Dataset>, Arc<AtomicUsize>) {
        let gets = Arc::new(AtomicUsize::new(0));
        let inner: Arc<dyn Dataset> =
            Arc::new(InMemoryDataset { samples, classes: strings(classes), split: Split::Train });
        let (ds, g) = (inner.clone(), gets.clone());
        (
            Arc::new(HookDataset {
                inner,
                on_get: move |i| {
                    g.fetch_add(1, Ordering::Relaxed);
                    ds.get(i)
                },
            }),
            gets,
        )
    }

    fn mk_sample(classes: &[u32]) -> Sample {
        Sample {
            image: Image::new(8, 8, [10, 20, 30]),
            boxes: classes.iter().map(|&c| BBox::new(c, 0.5, 0.5, 0.2, 0.2)).collect(),
            weights: None,
        }
    }

    #[test]
    fn exact_gupta_factors_empty_boxes_and_top_up_guard() {
        let mut samples = vec![mk_sample(&[0]); 25];
        samples.extend(std::iter::repeat_n(mk_sample(&[1]), 4));
        samples.push(mk_sample(&[99, 99, 0, 99]));
        samples.extend(std::iter::repeat_n(mk_sample(&[]), 6));
        let (ds, gets) = counting_ds(samples, &["common", "rare"]);

        let factors = compute_repeat_factors(ds.as_ref(), 0.25, 0.0).unwrap();
        assert_eq!(compute_repeat_factors(ds.as_ref(), 0.25, 0.3).unwrap(), factors);
        assert_eq!((gets.load(Ordering::Relaxed), factors.len()), (0, 36));
        for (i, &r) in factors.iter().enumerate() {
            let want = match i {
                0..=24 | 30..=35 => 1.0,
                25..=28 => 1.5,
                29 => 3.0,
                _ => unreachable!(),
            };
            assert!((r - want).abs() < 1e-12, "image {i}: got {r}, want {want}");
        }

        let sampler = RepeatFactorSampler::new(ds.as_ref(), 0.25, 0.0).unwrap();
        assert_eq!((gets.load(Ordering::Relaxed), sampler.epoch_len(), sampler.extra_count), (0, 40, 2));
        let mut counts = vec![0usize; 36];
        for e in 0..400u32 {
            let idx = sampler.sample_epoch_indices(7, e);
            assert_eq!(idx.len(), 40);
            idx.into_iter().for_each(|i| counts[i] += 1);
        }
        for (i, (&cnt, &want)) in counts.iter().zip(&factors).enumerate() {
            if (want - want.floor()).abs() < 1e-12 {
                assert_eq!(cnt, (want as usize) * 400, "exact integer repeat for {i}");
            } else {
                assert!((cnt as f64 / 400.0 - want).abs() < 0.08, "image {i}");
            }
        }

        // Empty-box dataset produces uniform 1x repeats; rounding top-up picks distinct high-weight extras.
        let empty_ds = InMemoryDataset {
            samples: vec![mk_sample(&[]); 5],
            classes: vec!["a".into()],
            split: Split::Train,
        };
        let empty = RepeatFactorSampler::new(&empty_ds, 0.5, 0.0).unwrap();
        assert_eq!(
            (empty.epoch_len(), empty.extra_count, empty.sample_epoch_indices(0, 0)),
            (5, 0, vec![0, 1, 2, 3, 4])
        );
        let rounded = RepeatFactorSampler {
            base: vec![1, 1, 1, 1].into_boxed_slice(),
            frac_weights: vec![(0, 0.49), (1, 0.50), (2, 0.51), (3, 0.499)].into_boxed_slice(),
            extra_count: 2,
            epoch_len: 6,
        };
        let mut out = vec![0, 1, 2, 3];
        rounded.push_systematic_extras(0.999999999999, &mut out);
        assert_eq!((out.len(), out[4..].len()), (6, 2));
        assert!(out[4] != out[5] && (out[4..].contains(&2) || out[4..].contains(&1)));
    }

    #[test]
    fn rfs_active_class_filtering_mask_targets_and_score_validation() {
        use crate::{DataLoader, LoaderConfig};
        let mut samples = vec![mk_sample(&[0]); 16];
        samples[0] = Sample { weights: Some(vec![0.8, 0.3_f32.next_down()]), ..mk_sample(&[0, 1]) };
        samples[1] = Sample { weights: Some(vec![0.15]), ..mk_sample(&[1]) };
        samples[2] = Sample { weights: Some(vec![0.2, 0.3]), ..mk_sample(&[1, 1]) };
        samples[3] = mk_sample(&[2]);
        let (ds, gets) = counting_ds(samples, &["common", "rare", "unscored"]);
        let cfg = LoaderConfig {
            batch_size: 18,
            imgsz: 32,
            workers: 0,
            repeat_factor_t: 0.25,
            shuffle: false,
            augment: None,
            ..LoaderConfig::default()
        };
        let loader = DataLoader::new_with_rfs_ignore_below(ds.clone(), cfg.clone(), 0.3).unwrap();
        let legacy = DataLoader::new(ds.clone(), cfg.clone()).unwrap();
        let disabled = DataLoader::new_with_rfs_ignore_below(ds.clone(), cfg.clone(), 0.0).unwrap();
        for bad in [-0.1, 1.0, f32::NAN, f32::INFINITY] {
            assert!(DataLoader::new_with_rfs_ignore_below(ds.clone(), cfg.clone(), bad).is_err());
        }
        assert_eq!((loader.epoch_len(), legacy.epoch_len()), (18, 17));
        for epoch in 0..4 {
            let order = loader.order(epoch);
            assert_eq!(
                (&order[..6], &order[6..]),
                (&[0, 1, 2, 2, 3, 3][..], &(4..16).collect::<Vec<_>>()[..])
            );
            assert_eq!(legacy.order(epoch), disabled.order(epoch));
        }
        assert_eq!(gets.load(Ordering::Relaxed), 0);
        assert_eq!(legacy.epoch(0).next().unwrap().unwrap(), disabled.epoch(0).next().unwrap().unwrap());
        let batch = loader.epoch(0).next().unwrap().unwrap();
        let weights = batch.target_weights.unwrap();
        assert_eq!(
            (weights.len(), &weights[..9]),
            (batch.targets.len(), &[0.8, 0.3_f32.next_down(), 0.15, 0.2, 0.3, 0.2, 0.3, 1.0, 1.0][..])
        );
        assert_eq!((batch.targets[1][1], &batch.targets[2][..2]), (1.0, &[1.0, 1.0][..]));

        // Score validation runs only when RFS + ignore_below are both active.
        let mut sds = InMemoryDataset {
            samples: vec![mk_sample(&[0])],
            classes: vec!["a".into()],
            split: Split::Train,
        };
        for bad in
            [vec![], vec![1.0, 0.2], vec![f32::NAN], vec![f32::INFINITY], vec![0.0], vec![-0.1], vec![1.1]]
        {
            sds.samples[0].weights = Some(bad);
            assert!(RepeatFactorSampler::new(&sds, 0.5, 0.3).is_err());
            assert_eq!(RepeatFactorSampler::new(&sds, 0.5, 0.0).unwrap().epoch_len(), 1);
        }
        assert_eq!(
            DataLoader::new_with_rfs_ignore_below(Arc::new(sds), LoaderConfig::default(), 0.3)
                .unwrap()
                .epoch_len(),
            1
        );
    }
}

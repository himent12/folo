//! Score ordering, 101-point AP and the confidence curves of [`super::Evaluator`], also used by the other evaluators.

use super::{DetRecord, NUM_CONF_POINTS, NUM_IOU_THRESHOLDS, NUM_RECALL_POINTS};
use crate::nms::{Detection, sort_by_int_key};

/// Detections of an image from which they are grouped by class before sorting.
const GROUP_MIN_DETS: usize = 24;
/// Class ids that grouping by class counts. An image with a larger one is sorted as a whole.
const GROUP_MAX_CLASSES: usize = 1024;

crate::short_fns!(
    #[inline] pub(crate) fn desc_f32_key(s: f32) -> u32 => { let b = s.to_bits(); !(b ^ (((b as i32) >> 31) as u32 | 0x8000_0000)) } => "Order-reversing `u32` bijection for every non-NaN `f32`.";
);

/// Pack non-NaN detections as `((class << 32) | desc_score_key, idx)` and sort into `out` (reusing capacity).
pub(crate) fn sort_dets_by_class_score(dets: &[Detection], out: &mut Vec<(u64, u32)>) {
    let packed =
        |(i, d): (usize, &Detection)| (((d.class as u64) << 32) | desc_f32_key(d.score) as u64, i as u32);
    debug_assert!(dets.len() <= u32::MAX as usize, "detection positions are `u32`");
    out.clear();
    let max_class = dets.iter().fold(0, |m, d| m.max(d.class)) as usize;
    if dets.len() < GROUP_MIN_DETS || max_class >= GROUP_MAX_CLASSES {
        out.extend(dets.iter().enumerate().filter(|(_, d)| !d.score.is_nan()).map(packed));
        out.sort_unstable();
        return;
    }
    // Counting sort by class. NMS returns its detections by descending score, so each class's run usually comes out
    // in its final order.
    let mut next = [0usize; GROUP_MAX_CLASSES + 1];
    let next = &mut next[..max_class + 2];
    for d in dets {
        next[d.class as usize + 1] += usize::from(!d.score.is_nan());
    }
    for c in 0..=max_class {
        next[c + 1] += next[c];
    }
    out.resize(next[max_class + 1], (0, 0));
    for (i, d) in dets.iter().enumerate().filter(|(_, d)| !d.score.is_nan()) {
        let slot = &mut next[d.class as usize];
        out[*slot] = packed((i, d));
        *slot += 1;
    }
    let mut lo = 0;
    for &hi in &next[..=max_class] {
        let run = &mut out[lo..hi];
        if !run.is_sorted() {
            run.sort_unstable();
        }
        lo = hi;
    }
}

crate::short_fns!(
    fn by_descending_score(recs: &[DetRecord]) -> Vec<u64> => { let mut v: Vec<u64> = recs.iter().map(|d| ((desc_f32_key(d.score) as u64) << 32) | ((d.tp as u64) << 16) | d.ig as u64).collect(); sort_by_int_key(&mut v, 32, |&x| x >> 32); v } => "The records packed as `(desc_score_key << 32) | (tp << 16) | ig`, highest score first, ties in input order.";
    #[inline] pub(super) fn conf_grid(i: usize) -> f32 => i as f32 / (NUM_CONF_POINTS - 1) as f32;
);

/// Shared zero-allocation 10-threshold 101-point COCO AP & final recall accumulation over sorted `(tp_bits, ig_bits)`.
pub(crate) fn accumulate_ap(
    records: impl Iterator<Item = (u16, u16)>,
    n_gt: u64,
    recall_pts: &[f64; NUM_RECALL_POINTS],
) -> ([f64; NUM_IOU_THRESHOLDS], [f64; NUM_IOU_THRESHOLDS], [f64; NUM_RECALL_POINTS]) {
    const ALL_BITS: u16 = (1 << NUM_IOU_THRESHOLDS) - 1;
    let n = n_gt as f64;
    let (mut tp, mut fp, mut cur_b) =
        ([0u64; NUM_IOU_THRESHOLDS], [0u64; NUM_IOU_THRESHOLDS], [0usize; NUM_IOU_THRESHOLDS]);
    // Most detections match nothing: a false positive at every threshold, counted once for all of them.
    let mut fp_everywhere = 0u64;
    let mut bucket_max = [[0.0f64; NUM_RECALL_POINTS]; NUM_IOU_THRESHOLDS];
    for (tp_bits, ig_bits) in records {
        if tp_bits | ig_bits == 0 {
            fp_everywhere += 1;
            continue;
        }
        let mut hits = tp_bits & !ig_bits & ALL_BITS;
        while hits != 0 {
            let t = hits.trailing_zeros() as usize;
            hits &= hits - 1;
            tp[t] += 1;
            let tp_f = tp[t] as f64;
            let rc = tp_f / n;
            let mut b = cur_b[t];
            while b + 1 < NUM_RECALL_POINTS && rc >= recall_pts[b + 1] {
                b += 1;
            }
            cur_b[t] = b;
            let p = tp_f / (tp_f + (fp_everywhere + fp[t]) as f64 + f64::EPSILON);
            if p > bucket_max[t][b] {
                bucket_max[t][b] = p;
            }
        }
        let mut misses = !(tp_bits | ig_bits) & ALL_BITS;
        while misses != 0 {
            fp[misses.trailing_zeros() as usize] += 1;
            misses &= misses - 1;
        }
    }
    let (mut ap, mut recall) = ([0.0; NUM_IOU_THRESHOLDS], [0.0; NUM_IOU_THRESHOLDS]);
    for t in 0..NUM_IOU_THRESHOLDS {
        recall[t] = tp[t] as f64 / n;
        let bm = &mut bucket_max[t];
        let mut running = 0.0f64;
        for v in bm.iter_mut().rev() {
            if *v > running {
                running = *v;
            } else {
                *v = running;
            }
        }
        ap[t] = bm.iter().sum::<f64>() / NUM_RECALL_POINTS as f64;
    }
    (ap, recall, bucket_max[0])
}

pub(super) struct ClassEval {
    pub(super) ap: [f64; NUM_IOU_THRESHOLDS],
    pub(super) pr: [f64; NUM_RECALL_POINTS],
    pub(super) p: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) f1: Vec<f64>,
}

impl ClassEval {
    pub(super) fn ap_mean(&self) -> f64 {
        self.ap.iter().sum::<f64>() / NUM_IOU_THRESHOLDS as f64
    }
}

pub(super) fn class_eval(recs: &[DetRecord], n_gt: u64, recall_pts: &[f64; NUM_RECALL_POINTS]) -> ClassEval {
    let (mut p, mut r, mut f1) =
        (vec![0.0; NUM_CONF_POINTS], vec![0.0; NUM_CONF_POINTS], vec![0.0; NUM_CONF_POINTS]);
    if recs.is_empty() {
        return ClassEval { ap: [0.0; NUM_IOU_THRESHOLDS], pr: [0.0; NUM_RECALL_POINTS], p, r, f1 };
    }
    let sorted = by_descending_score(recs);
    let (ap, _, pr) = accumulate_ap(sorted.iter().map(|&x| ((x >> 16) as u16, x as u16)), n_gt, recall_pts);

    let (nd, n_gt_f) = (sorted.len(), n_gt as f64);
    let (mut j, mut tp, mut n) = (0usize, 0u64, 0u64);
    let (mut prec, mut rec, mut f1_v) = (0.0f64, 0.0f64, 0.0f64);
    for i in (0..NUM_CONF_POINTS).rev() {
        // `score >= c` on the packed keys, where a score of -0.0 also passes the last point, 0.0.
        let c = conf_grid(i);
        let last = desc_f32_key(if c == 0.0 { -0.0 } else { c });
        let j0 = j;
        while j < nd && (sorted[j] >> 32) as u32 <= last {
            tp += (sorted[j] >> 16) & 1;
            n += u64::from(sorted[j] & 1 == 0);
            j += 1;
        }
        if j != j0 {
            prec = if n > 0 { tp as f64 / n as f64 } else { 0.0 };
            rec = tp as f64 / n_gt_f;
            f1_v = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        }
        (p[i], r[i], f1[i]) = (prec, rec, f1_v);
    }
    ClassEval { ap, pr, p, r, f1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;

    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 33
    }

    const SCORES: [f32; 9] =
        [0.0, -0.0, 1.0, 0.25, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, 0.999];

    #[test]
    fn grouped_order_matches_one_sort_across_sizes_ties_and_classes() {
        let mut s = 7;
        for n in [0, 1, GROUP_MIN_DETS - 1, GROUP_MIN_DETS, 25, 300, 1000] {
            for classes in [1, 3, 80, GROUP_MAX_CLASSES as u64, 5000] {
                for descending in [false, true] {
                    let mut dets: Vec<Detection> = (0..n)
                        .map(|_| {
                            let r = next(&mut s);
                            let score = match r % 5 {
                                0 => SCORES[(r / 5) as usize % SCORES.len()],
                                1 => f32::NAN,
                                _ => (r % 997) as f32 / 997.0,
                            };
                            let class = (next(&mut s) % classes) as u32;
                            Detection { bbox: Xyxy::default(), score, class }
                        })
                        .collect();
                    if descending {
                        dets.sort_by(|a, b| b.score.total_cmp(&a.score));
                    }
                    let mut want: Vec<(u64, u32)> = dets
                        .iter()
                        .enumerate()
                        .filter(|(_, d)| !d.score.is_nan())
                        .map(|(i, d)| (((d.class as u64) << 32) | desc_f32_key(d.score) as u64, i as u32))
                        .collect();
                    want.sort_unstable();
                    // A dirty buffer from an earlier image must not leak into this one.
                    let mut got = vec![(u64::MAX, u32::MAX); 17];
                    sort_dets_by_class_score(&dets, &mut got);
                    assert_eq!(got, want, "n {n} classes {classes} descending {descending}");
                }
            }
        }
    }

    #[test]
    fn radix_order_is_the_stable_descending_order() {
        let mut s = 11;
        for n in [1, 511, 512, 5000] {
            let recs: Vec<DetRecord> = (0..n)
                .map(|i| {
                    let r = next(&mut s);
                    let score = match r % 4 {
                        0 => SCORES[(r / 4) as usize % SCORES.len()],
                        1 => (r % 16) as f32 / 16.0,
                        _ => f32::from_bits((r as u32) & 0x3FFF_FFFF),
                    };
                    // The input position, to see that ties keep it.
                    DetRecord { score, tp: (i >> 8) as u16, ig: (i & 0xFF) as u16 }
                })
                .collect();
            let mut want = recs.clone();
            want.sort_by(|a, b| b.score.total_cmp(&a.score));
            let want: Vec<_> = want.iter().map(|d| (desc_f32_key(d.score), d.tp, d.ig)).collect();
            let got: Vec<_> = by_descending_score(&recs)
                .into_iter()
                .map(|x| ((x >> 32) as u32, (x >> 16) as u16, x as u16))
                .collect();
            assert_eq!(got, want, "{n} records");
        }
    }

    /// The per-threshold definition of AP: one counter pair per threshold, every record visited at each of them.
    fn ap_ref(recs: &[(u16, u16)], n_gt: u64, t: usize) -> (f64, f64) {
        let recall_pts = super::super::recall_points();
        let (mut tp, mut fp, mut best) = (0u64, 0u64, [0.0f64; NUM_RECALL_POINTS]);
        for &(tp_bits, _) in recs.iter().filter(|r| (r.1 >> t) & 1 == 0) {
            if (tp_bits >> t) & 1 == 0 {
                fp += 1;
                continue;
            }
            tp += 1;
            let p = tp as f64 / (tp as f64 + fp as f64 + f64::EPSILON);
            for (b, &r) in best.iter_mut().zip(&recall_pts) {
                if tp as f64 / n_gt as f64 >= r {
                    *b = b.max(p);
                }
            }
        }
        (best.iter().sum::<f64>() / NUM_RECALL_POINTS as f64, tp as f64 / n_gt as f64)
    }

    #[test]
    fn shared_false_positive_counter_matches_one_counter_per_threshold() {
        let mut s = 3;
        for n in [0, 1, 40, 3000] {
            let recs: Vec<(u16, u16)> = (0..n)
                .map(|_| {
                    // Unmatched, matched up to some threshold, ignored above it, or ignored everywhere.
                    let eligible = (1u16 << (next(&mut s) % 11)) - 1;
                    match next(&mut s) % 8 {
                        0..5 => (0, 0),
                        5 => (eligible, 0),
                        6 => (eligible, !eligible & 0x3FF),
                        _ => (0, 0x3FF),
                    }
                })
                .collect();
            let n_gt = n as u64 / 4 + 3;
            let (ap, recall, _) = accumulate_ap(recs.iter().copied(), n_gt, &super::super::recall_points());
            for t in 0..NUM_IOU_THRESHOLDS {
                let (want_ap, want_recall) = ap_ref(&recs, n_gt, t);
                assert_eq!(
                    (ap[t].to_bits(), recall[t].to_bits()),
                    (want_ap.to_bits(), want_recall.to_bits())
                );
            }
        }
    }
}

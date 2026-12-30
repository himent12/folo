//! Fast, bit-exact bootstrap confidence interval for `mAP@0.5:0.95`.
//!
//! Each image's per-class greedy matching (`tp` bitmask across the 10 IoU thresholds, capped at COCO's `maxDets = 100`)
//! depends only on that image, never on which other images appear in a bootstrap resample. Precomputing those compact
//! `(score, tp)` records once per image eliminates 200× redundant IoU matching, confusion-matrix updates, and F1
//! confidence sweeps.
//!
//! For every class with no score ties between detections of differing `tp` bitmasks (the standard case for scored
//! detectors), detections are also pre-sorted once globally by descending score: a resample is then only the number of
//! times it drew each image, and [`LANES`] resamples accumulate their weights together in one pass over the slice.
//! Classes with differing-`tp` score ties group records by score rank in exact draw order so stable tie-breaking matches
//! [`folo_vision::Evaluator`] bit for bit, without sorting the scores again on every resample.
//!
//! Weights are 32-bit: a resample holds at most `maxDets` detections of a class per drawn image, so they are exact up to
//! 21 million images (`folo-server` stops at 5,000).

use folo_core::rng::Rng;
use folo_vision::metrics::{NUM_IOU_THRESHOLDS, NUM_RECALL_POINTS, iou_thresholds, recall_points};
use rayon::prelude::*;

use super::{
    BOOTSTRAP_RESAMPLES, BOOTSTRAP_STREAM, Prepared, box_area_clamped_f64 as box_area_clamped,
    iou_with_areas, percentile,
};
use crate::pixels::mix;

/// COCO `maxDets` per image and class, matching [`folo_vision::EvalConfig::default`].
const MAX_DETS_PER_CLASS: usize = 100;

/// One pre-matched detection of a class in a specific image (during construction).
#[derive(Clone, Copy)]
struct PreDet {
    score: f32,
    tp: u16,
    img: u32,
}

/// Resamples evaluated together.
const LANES: usize = 8;
/// One weight per resample of a batch.
type Lanes = [u32; LANES];

/// Pre-sorted tie-free detections: the hits, and between them only the images of the misses, which count towards the
/// weight above a hit and nothing else. Misses after the last hit are left out.
#[derive(Default)]
struct TieFreeDets {
    hits: Vec<Hit>,
    misses: Vec<u32>,
}

/// A detection that is right at one or more IoU thresholds.
struct Hit {
    img: u32,
    /// How many of the misses rank above it.
    misses: u32,
    tp: u16,
}

impl TieFreeDets {
    fn new(sorted: &[PreDet]) -> Self {
        let mut out = Self::default();
        for d in sorted {
            if d.tp == 0 {
                out.misses.push(d.img);
            } else {
                out.hits.push(Hit { img: d.img, misses: out.misses.len() as u32, tp: d.tp });
            }
        }
        out
    }
}

/// Per-class detection layout for bootstrap resampling.
enum ClassDets {
    /// Every score tie in this class has identical `tp` bits: globally pre-sorted by descending score.
    TieFree(TieFreeDets),
    /// All scores are equal. Resampling concatenates whole images without changing their internal order.
    SingleScore { images: Vec<ImageSpan>, hits: Vec<(u16, u16)> },
    /// Score ties exist with differing `tp` bits: per-image CSR slices preserve exact draw-order stability.
    WithTies(TiedDets),
}

/// An image's slice of (one-based position, TP bits) matches. Both counts are bounded by COCO maxDets.
#[derive(Clone, Copy, Default)]
struct ImageSpan {
    start: u32,
    matches: u16,
    detections: u16,
}

fn single_score(sorted: &[PreDet], n: usize) -> ClassDets {
    let mut images = vec![ImageSpan::default(); n];
    let mut hits = Vec::new();
    // The stable score sort preserved image order. False positives contribute to positions and
    // totals, but never need their own precision or recall calculation.
    for group in sorted.chunk_by(|a, b| a.img == b.img) {
        let start = hits.len();
        for (i, d) in group.iter().enumerate() {
            if d.tp != 0 {
                hits.push(((i + 1) as u16, d.tp));
            }
        }
        images[group[0].img as usize] = ImageSpan {
            start: start as u32,
            matches: (hits.len() - start) as u16,
            detections: group.len() as u16,
        };
    }
    ClassDets::SingleScore { images, hits }
}

/// Turn bucket lengths into their starting offsets and return the total number of entries.
fn bucket_starts(counts: &mut [u32]) -> u32 {
    let mut total = 0;
    for count in counts {
        let len = *count;
        *count = total;
        total += len;
    }
    total
}

/// A score's position in the descending list of distinct scores is fixed across all resamples.
struct TiedDets {
    img_offsets: Vec<u32>,
    /// `(score rank, TP bits)` per image, only of the ranks that hold a hit.
    img_dets: Vec<(u32, u16)>,
    dets: Ranks,
    hits: Ranks,
}

/// The images of some detections in rank order, and where each rank ends.
#[derive(Default)]
struct Ranks {
    images: Vec<u32>,
    ends: Vec<u32>,
}

impl Ranks {
    /// The weight above each rank in every resample; returns the weight of all ranks.
    fn starts(&self, mult: &[Lanes], out: &mut Vec<Lanes>) -> Lanes {
        let (mut total, mut from) = ([0; LANES], 0);
        out.clear();
        for &end in &self.ends {
            out.push(total);
            for &img in &self.images[from..end as usize] {
                add(&mut total, &mult[img as usize]);
            }
            from = end as usize;
        }
        total
    }
}

impl TiedDets {
    fn new(sorted: &[PreDet], images: usize) -> Self {
        let groups = || {
            let ranks = sorted.chunk_by(|a, b| a.score.to_bits() == b.score.to_bits());
            ranks.map(|group| (group, group.iter().any(|d| d.tp != 0)))
        };
        // Store each image's start in slot img + 1. Filling that image advances the slot to its end,
        // leaving the usual [offsets[img], offsets[img + 1]) layout, including for empty images.
        let mut img_offsets = vec![0u32; images + 1];
        for d in groups().filter(|&(_, has_hit)| has_hit).flat_map(|(group, _)| group) {
            img_offsets[d.img as usize + 1] += 1;
        }
        let kept = bucket_starts(&mut img_offsets[1..]);
        let mut img_dets = vec![(0, 0); kept as usize];
        let (mut dets, mut hits) = (Ranks::default(), Ranks::default());
        for (rank, (group, has_hit)) in groups().enumerate() {
            for d in group {
                dets.images.push(d.img);
                if d.tp != 0 {
                    hits.images.push(d.img);
                }
                if has_hit {
                    let next = &mut img_offsets[d.img as usize + 1];
                    img_dets[*next as usize] = (rank as u32, d.tp);
                    *next += 1;
                }
            }
            dets.ends.push(dets.images.len() as u32);
            hits.ends.push(hits.images.len() as u32);
        }
        Self { img_offsets, img_dets, dets, hits }
    }

    fn image(&self, img: u32) -> &[(u32, u16)] {
        let i = img as usize;
        &self.img_dets[self.img_offsets[i] as usize..self.img_offsets[i + 1] as usize]
    }
}

/// Precomputed per-class data for bootstrap resampling.
struct ClassData {
    gt_entries: Vec<(u32, u64)>,
    dets: ClassDets,
}

/// Per-image matching output produced once in parallel before resampling.
struct ImagePre {
    /// `(class, gt_count)` for classes with `gt_count > 0` in this image.
    gts: Vec<(u32, u64)>,
    /// `(class, score, tp_bits)` in descending score order per class (capped at `MAX_DETS_PER_CLASS`).
    dets: Vec<(u32, f32, u16)>,
}

/// Reusable per-worker scratch for `precompute_image`.
#[derive(Default)]
struct PreScratch {
    pred_order: Vec<u32>,
    gt_order: Vec<u32>,
    gt_areas: Vec<f64>,
    ious: Vec<f64>,
    tp_bits: Vec<u16>,
    gt_matched: Vec<bool>,
}

/// Runs the exact per-image, per-class greedy matching of `Evaluator::add_image` (`EvalConfig::default()`).
fn precompute_image(p: &Prepared, thresholds: &[f64; NUM_IOU_THRESHOLDS], sc: &mut PreScratch) -> ImagePre {
    let preds = &p.dets;
    let truths = &p.truths;
    let mut gts = Vec::new();
    let mut dets = Vec::new();
    if truths.is_empty() && preds.is_empty() {
        return ImagePre { gts, dets };
    }

    sc.pred_order.clear();
    sc.pred_order.extend((0..preds.len() as u32).filter(|&i| !preds[i as usize].score.is_nan()));
    sc.pred_order.sort_by(|&a, &b| {
        let (pa, pb) = (&preds[a as usize], &preds[b as usize]);
        pa.class.cmp(&pb.class).then(pb.score.total_cmp(&pa.score))
    });

    sc.gt_order.clear();
    sc.gt_order.extend(0..truths.len() as u32);
    sc.gt_order.sort_by_key(|&i| truths[i as usize].class);

    // Record per-class ground truth counts.
    let mut gi = 0;
    while gi < sc.gt_order.len() {
        let class = truths[sc.gt_order[gi] as usize].class;
        let g_end = gi + sc.gt_order[gi..].partition_point(|&i| truths[i as usize].class == class);
        gts.push((class, (g_end - gi) as u64));
        gi = g_end;
    }

    // Match detections per class across all 10 IoU thresholds.
    dets.reserve(sc.pred_order.len());
    let (mut pi, mut gi) = (0, 0);
    while pi < sc.pred_order.len() {
        let class = preds[sc.pred_order[pi] as usize].class;
        let p_end = pi + sc.pred_order[pi..].partition_point(|&i| preds[i as usize].class == class);
        while gi < sc.gt_order.len() && truths[sc.gt_order[gi] as usize].class < class {
            gi += 1;
        }
        let g_end = gi + sc.gt_order[gi..].partition_point(|&i| truths[i as usize].class == class);
        let np = (p_end - pi).min(MAX_DETS_PER_CLASS);
        let ng = g_end - gi;

        sc.tp_bits.clear();
        sc.tp_bits.resize(np, 0u16);
        if ng > 0 {
            sc.gt_areas.clear();
            sc.gt_areas
                .extend(sc.gt_order[gi..g_end].iter().map(|&g| box_area_clamped(&truths[g as usize].bbox)));
            sc.ious.clear();
            sc.ious.reserve(np * ng);
            for &p_idx in &sc.pred_order[pi..pi + np] {
                let pb = &preds[p_idx as usize].bbox;
                let pa = box_area_clamped(pb);
                for (lg, &g_idx) in sc.gt_order[gi..g_end].iter().enumerate() {
                    sc.ious.push(iou_with_areas(pb, pa, &truths[g_idx as usize].bbox, sc.gt_areas[lg]));
                }
            }
            for (t, &thr) in thresholds.iter().enumerate() {
                sc.gt_matched.clear();
                sc.gt_matched.resize(ng, false);
                let min_iou = thr.min(1.0 - 1e-10);
                for (d, tp) in sc.tp_bits.iter_mut().enumerate() {
                    let mut best = min_iou;
                    let mut m = usize::MAX;
                    let row = d * ng;
                    for (g, matched) in sc.gt_matched.iter().enumerate() {
                        if *matched {
                            continue;
                        }
                        let v = sc.ious[row + g];
                        if v < best {
                            continue;
                        }
                        best = v;
                        m = g;
                    }
                    if m != usize::MAX {
                        sc.gt_matched[m] = true;
                        *tp |= 1 << t;
                    }
                }
            }
        }
        for (k, &p_idx) in sc.pred_order[pi..pi + np].iter().enumerate() {
            dets.push((class, preds[p_idx as usize].score, sc.tp_bits[k]));
        }
        pi = p_end;
        gi = g_end;
    }

    ImagePre { gts, dets }
}

/// A hit of one resample, in descending score order.
#[derive(Clone, Copy, Default)]
struct Drawn {
    tp: u16,
    /// How often the resample drew it.
    weight: u32,
    /// The weight of every detection down to it, itself included.
    seen: u32,
}

/// Reusable per-worker scratch for [`class_aps`].
#[derive(Default)]
struct ResampleScratch {
    /// Per hit of a tie-free class, its weight and the weight down to it in every resample.
    rows: Vec<(Lanes, Lanes)>,
    drawn: Vec<Drawn>,
    /// The next free position of every rank, among all detections and among the hits.
    next: Vec<Lanes>,
    next_hit: Vec<Lanes>,
    reach: Vec<u8>,
}

#[inline]
fn add(a: &mut Lanes, b: &Lanes) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

/// `weight` at every IoU threshold `tp` is right at, 0 at the others.
#[inline]
fn weights(tp: u16, weight: u32) -> [i32; NUM_IOU_THRESHOLDS] {
    const BIT: [u32; NUM_IOU_THRESHOLDS] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
    std::array::from_fn(|t| if tp as u32 & BIT[t] != 0 { weight as i32 } else { 0 })
}

/// The larger of two precisions (never NaN), in the form that compiles to one vector instruction.
#[inline]
fn larger(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `AP@0.5:0.95` of one resample's hits, every IoU threshold at once.
///
/// Skipping false positives is bit-identical to evaluating the full PR curve: at any FP, `tp` and recall are unchanged
/// and `pr = tp / (tp + fp + eps)` can only decrease, so an FP neither raises the monotone precision envelope nor reaches
/// a recall point before the preceding TP (and leading FPs have `pr = 0`). For the same reason a hit can stay in the
/// scan of a threshold it misses.
///
/// The scan runs from the last hit to the first, so the envelope is a running maximum. Each hit writes it to the last
/// recall point it reaches, without asking whether the hit is the first to do so: an earlier hit that reaches the same
/// point overwrites it. A hit that reaches several points at once leaves the lower ones at 0, and they take the value
/// of the next higher point afterwards.
fn ap_sparse(hits: &[Drawn], n_gt: u64, recall_pts: &[f64; NUM_RECALL_POINTS], reach: &mut Vec<u8>) -> f64 {
    const T: usize = NUM_IOU_THRESHOLDS;
    /// Hits per block, small enough for the first-level cache. Separate loops over a block vectorize.
    const BLOCK: usize = 32;

    let mut tp = [0i32; T];
    for h in hits {
        let w = weights(h.tp, h.weight);
        for t in 0..T {
            tp[t] += w[t];
        }
    }
    let most = tp.iter().fold(0, |a, &b| a.max(b));
    if most == 0 {
        return 0.0;
    }
    // The last recall point each count of true positives reaches.
    reach.clear();
    let mut k = 0;
    for tp in 0..=most {
        let recall = tp as f64 / n_gt as f64;
        while k + 1 < NUM_RECALL_POINTS && recall_pts[k + 1] <= recall {
            k += 1;
        }
        reach.push(k as u8);
    }

    // Row i holds hit i of the block, and the row after its last hit what the block below ended with.
    let mut tps = [[0i32; T]; BLOCK + 1];
    let mut env = [[0.0f64; T]; BLOCK + 1];
    let mut at_recall = [[0.0f64; T]; NUM_RECALL_POINTS];
    let mut below = (tp, [0.0f64; T]);
    for block in hits.rchunks(BLOCK) {
        let n = block.len();
        (tps[n], env[n]) = below;
        // tps[i + 1] counts the true positives down to hit i.
        for (i, h) in block.iter().enumerate().rev() {
            let w = weights(h.tp, h.weight);
            let after = tps[i + 1];
            for t in 0..T {
                tps[i][t] = after[t] - w[t];
            }
        }
        for (i, h) in block.iter().enumerate().rev() {
            let seen = h.seen as f64 + f64::EPSILON;
            let after = env[i + 1];
            for t in 0..T {
                env[i][t] = larger(tps[i + 1][t] as f64 / seen, after[t]);
            }
        }
        for i in (0..n).rev() {
            for t in 0..T {
                at_recall[reach[tps[i + 1][t] as usize] as usize][t] = env[i][t];
            }
        }
        below = (tps[0], env[0]);
    }

    for k in (0..NUM_RECALL_POINTS - 1).rev() {
        let above = at_recall[k + 1];
        for t in 0..T {
            at_recall[k][t] = larger(at_recall[k][t], above[t]);
        }
    }
    let mut sums = [0.0f64; T];
    for row in &at_recall {
        for t in 0..T {
            sums[t] += row[t];
        }
    }
    sums.iter().fold(0.0, |ap, sum| ap + sum / NUM_RECALL_POINTS as f64) / T as f64
}

/// The class's AP in every resample of a batch: `mult` is how often each drew an image, `draws` its images in draw
/// order (empty when no class needs them). `None` for a resample without true boxes of the class.
fn class_aps(
    cls: &ClassData,
    mult: &[Lanes],
    draws: &[Vec<u32>],
    recall_pts: &[f64; NUM_RECALL_POINTS],
    s: &mut ResampleScratch,
) -> [Option<f64>; LANES] {
    let mut n_gt = [0u64; LANES];
    for &(img, count) in &cls.gt_entries {
        for (n, &m) in n_gt.iter_mut().zip(&mult[img as usize]) {
            *n += count * m as u64;
        }
    }
    let mut tied_hits = [0; LANES];
    match &cls.dets {
        ClassDets::TieFree(d) => {
            let (mut seen, mut from) = ([0; LANES], 0);
            s.rows.clear();
            for h in &d.hits {
                for &img in &d.misses[from..h.misses as usize] {
                    add(&mut seen, &mult[img as usize]);
                }
                from = h.misses as usize;
                let weight = mult[h.img as usize];
                add(&mut seen, &weight);
                s.rows.push((weight, seen));
            }
        }
        ClassDets::WithTies(d) => {
            d.dets.starts(mult, &mut s.next);
            tied_hits = d.hits.starts(mult, &mut s.next_hit);
        }
        ClassDets::SingleScore { .. } => {}
    }
    std::array::from_fn(|l| {
        if n_gt[l] == 0 {
            return None;
        }
        s.drawn.clear();
        match &cls.dets {
            ClassDets::TieFree(d) => {
                // Keep the hits this resample drew. Whether it did is a coin toss, so no branch on it.
                s.drawn.resize(d.hits.len(), Drawn::default());
                let mut len = 0;
                for (h, (weight, seen)) in d.hits.iter().zip(&s.rows) {
                    s.drawn[len] = Drawn { tp: h.tp, weight: weight[l], seen: seen[l] };
                    len += (weight[l] != 0) as usize;
                }
                s.drawn.truncate(len);
            }
            ClassDets::SingleScore { images, hits } => {
                let mut seen = 0;
                for &img in &draws[l] {
                    let span = images[img as usize];
                    let start = span.start as usize;
                    for &(pos, tp) in &hits[start..start + span.matches as usize] {
                        s.drawn.push(Drawn { tp, weight: 1, seen: seen + u32::from(pos) });
                    }
                    seen += u32::from(span.detections);
                }
            }
            // Each score has a contiguous range of positions. Visiting draws in order preserves both repeated
            // images and the original order of equal scores inside an image.
            ClassDets::WithTies(d) => {
                s.drawn.resize(tied_hits[l] as usize, Drawn::default());
                for &img in &draws[l] {
                    for &(rank, tp) in d.image(img) {
                        let seen = &mut s.next[rank as usize][l];
                        *seen += 1;
                        if tp != 0 {
                            let slot = &mut s.next_hit[rank as usize][l];
                            s.drawn[*slot as usize] = Drawn { tp, weight: 1, seen: *seen };
                            *slot += 1;
                        }
                    }
                }
            }
        }
        Some(ap_sparse(&s.drawn, n_gt[l], recall_pts, &mut s.reach))
    })
}

/// Builds per-class precomputed structures for all classes that have at least one ground truth in `images`.
fn build_class_data(images: &[Prepared], num_classes: usize) -> Vec<ClassData> {
    let n = images.len();
    let thresholds = iou_thresholds();
    let per_img: Vec<ImagePre> = images
        .par_iter()
        .map_init(PreScratch::default, |sc, p| precompute_image(p, &thresholds, sc))
        .collect();

    let mut gt_counts = vec![0usize; num_classes];
    let mut det_counts = vec![0usize; num_classes];
    for pre in &per_img {
        for &(c, _) in &pre.gts {
            gt_counts[c as usize] += 1;
        }
        for &(c, _, _) in &pre.dets {
            det_counts[c as usize] += 1;
        }
    }
    let mut gt_by_class: Vec<Vec<(u32, u64)>> = gt_counts.into_iter().map(Vec::with_capacity).collect();
    let mut det_by_class: Vec<Vec<PreDet>> = det_counts.into_iter().map(Vec::with_capacity).collect();
    for (img_idx, pre) in per_img.into_iter().enumerate() {
        let img = img_idx as u32;
        for (c, cnt) in pre.gts {
            gt_by_class[c as usize].push((img, cnt));
        }
        for (c, score, tp) in pre.dets {
            det_by_class[c as usize].push(PreDet { score, tp, img });
        }
    }

    gt_by_class
        .into_iter()
        .zip(det_by_class)
        .filter(|(gts, _)| !gts.is_empty())
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(gt_entries, mut raw_dets)| {
            raw_dets.sort_by(|a, b| b.score.total_cmp(&a.score));
            // Lower scores cannot change any TP's cumulative weight. Keep the entire last TP score
            // group since resampling may move a tied false positive ahead of the last TP.
            let keep = raw_dets
                .iter()
                .rfind(|d| d.tp != 0)
                .map_or(0, |last| raw_dets.partition_point(|d| d.score.total_cmp(&last.score).is_ge()));
            raw_dets.truncate(keep);
            let tie_free = raw_dets
                .windows(2)
                .all(|w| w[0].score.to_bits() != w[1].score.to_bits() || w[0].tp == w[1].tp);
            let dets = if tie_free {
                ClassDets::TieFree(TieFreeDets::new(&raw_dets))
            } else if raw_dets[0].score.to_bits() == raw_dets[raw_dets.len() - 1].score.to_bits() {
                single_score(&raw_dets, n)
            } else {
                ClassDets::WithTies(TiedDets::new(&raw_dets, n))
            };
            ClassData { gt_entries, dets }
        })
        .collect()
}

/// mAP@0.5:0.95's 95% interval around `measured`: [`BOOTSTRAP_RESAMPLES`] resamples of the images with
/// replacement, their 2.5th and 97.5th percentile (linear interpolation between order statistics, numpy's
/// default), shifted by the difference between `measured` and the resamples' mean. The shift matters when classes
/// are rare: a resample that happens to hold none of a hard class leaves it out of the class mean, so resamples
/// run higher than the measured value and their plain percentiles would sit beside it instead of around it. The
/// interval is clamped to `[0, 1]` and always holds `measured`. `[0, 0]` without images.
pub(super) fn bootstrap(images: &[Prepared], num_classes: usize, seed: u64, measured: f32) -> [f32; 2] {
    let n = images.len();
    if n == 0 || num_classes == 0 {
        return [0.0; 2];
    }
    let classes = build_class_data(images, num_classes);
    let needs_draws = classes.iter().any(|c| !matches!(c.dets, ClassDets::TieFree(_)));
    let recall_pts = recall_points();

    let mut maps: Vec<f32> = (0..BOOTSTRAP_RESAMPLES.div_ceil(LANES))
        .into_par_iter()
        .flat_map_iter(|batch| {
            let resamples = batch * LANES..((batch + 1) * LANES).min(BOOTSTRAP_RESAMPLES);
            let lanes = resamples.len();
            let mut mult = vec![[0; LANES]; n];
            let mut draws = vec![Vec::new(); lanes];
            for (l, r) in resamples.enumerate() {
                let mut rng = Rng::seed(mix(seed ^ BOOTSTRAP_STREAM, r as u64));
                if needs_draws {
                    draws[l].reserve_exact(n);
                }
                for _ in 0..n {
                    let img = rng.below(n as u64) as usize;
                    if needs_draws {
                        draws[l].push(img as u32);
                    }
                    mult[img][l] += 1;
                }
            }
            let aps: Vec<[Option<f64>; LANES]> = classes
                .par_iter()
                .map_init(ResampleScratch::default, |s, cls| class_aps(cls, &mult, &draws, &recall_pts, s))
                .collect();
            // Summed in class order: the same for every thread count.
            (0..lanes).map(move |l| {
                let of_lane = aps.iter().filter_map(|ap| ap[l]);
                let (sum, n) = of_lane.fold((0.0f64, 0usize), |(sum, n), ap| (sum + ap, n + 1));
                if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
            })
        })
        .collect();

    maps.sort_by(f32::total_cmp);
    // Summed in sorted order, in f64: the same for every thread count.
    let mean = maps.iter().map(|&m| m as f64).sum::<f64>() / maps.len() as f64;
    let shift = measured as f64 - mean;
    let at = |q: f64| (percentile(&maps, q) as f64 + shift).clamp(0.0, 1.0) as f32;
    [at(0.025).min(measured), at(0.975).max(measured)]
}

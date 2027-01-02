//! A bounded learned readout of the four feedback passes.
//!
//! An overlapping box with another label can indicate ambiguity. A separate
//! instance of the same shape and class can be supporting evidence. Read both
//! from a frozen set of senders so that no box sees an already adjusted score.

use super::{Members, Xyxy, branch_safe_sigmoid, overlap};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fit;
mod table;
#[cfg(test)]
mod tests;
mod weights;

pub use table::LoadedRankTable;

const SENDERS: usize = 24;
const FLOOR: f32 = 0.002;
const FULL: f32 = 0.01;
const BOUND: f32 = 1.5;
const FEATURE_CEILING: f32 = 0.999999;
const HIDDEN: usize = 12;
const FEATURES: usize = 25;
/// Feature width of an IoU-aware DFL-Rank table (`25` base features + `kept_iou_logit`, `cluster_mean_iou_logit`).
pub(super) const IOU_FEATURES: usize = FEATURES + 2;

/// Compressed 12-unit SiLU + linear-skip readout table for either standard (`25`) or IoU-aware (`27`) DFL-Rank.
#[derive(Clone, Debug, PartialEq)]
pub struct RankTable<const F: usize> {
    /// Per-feature normalization centers (`(x - center) * gain`).
    pub center: [f32; F],
    /// Per-feature normalization gains (non-zero finite scale factors).
    pub gain: [f32; F],
    /// Hidden-layer biases (`12` SiLU units).
    pub bias: [f32; HIDDEN],
    /// Hidden-to-output projection weights (`12` units).
    pub output: [f32; HIDDEN],
    /// Folded linear-skip weights (`F` features).
    pub linear: [f32; F],
    /// Constant output logit offset.
    pub shift: f32,
    /// Input-to-hidden weights (`F × 12`).
    pub input: [[f32; HIDDEN]; F],
}

/// Append finite `(kept_iou_logit, cluster_mean_iou_logit)` to a 25-feature base vector for IoU-aware DFL-Rank.
#[inline]
pub(super) fn append_iou_features(
    base: [f32; FEATURES],
    kept_iou_logit: f32,
    cluster_mean_iou_logit: f32,
) -> Option<[f32; IOU_FEATURES]> {
    if !kept_iou_logit.is_finite() || !cluster_mean_iou_logit.is_finite() {
        return None;
    }
    let mut out = [0.0f32; IOU_FEATURES];
    out[..FEATURES].copy_from_slice(&base);
    out[FEATURES] = kept_iou_logit;
    out[FEATURES + 1] = cluster_mean_iou_logit;
    Some(out)
}

#[inline]
fn apply_readout_correction(p: f32, z: f32, correction: f32, fallback_nonfinite: bool) -> f32 {
    if fallback_nonfinite && !correction.is_finite() {
        return p;
    }
    let fade = ((p - FLOOR) / (FULL - FLOOR)).min(1.);
    let delta = fade * correction.clamp(-BOUND, BOUND);
    // Feature clipping must not move the starting probability. Reuse the
    // feature logit whenever it is exact. Only the upper tail can be clipped.
    let base = if p > FEATURE_CEILING { (p / (1. - p)).ln() } else { z };
    let out = branch_safe_sigmoid(f64::from(base + delta)) as f32;
    if fallback_nonfinite && !out.is_finite() { p } else { out }
}

/// Evaluate the 12-unit SiLU + linear-skip MLP correction for an `F`-feature vector.
#[inline]
fn eval_correction<const F: usize>(features: &[f32; F], table: &RankTable<F>, guard_denom: bool) -> f32 {
    let (mut hidden, mut correction) = (table.bias, table.shift);
    for (j, &f) in features.iter().enumerate() {
        let value = ((f - table.center[j]) * table.gain[j]).clamp(-3., 3.);
        correction += value * table.linear[j];
        for (u, w) in hidden.iter_mut().zip(table.input[j]) {
            *u += value * w;
        }
    }
    for (u, w) in hidden.into_iter().zip(table.output) {
        // Guard `(-u).exp()` overflow (`u < -88.72` in f32 where `silu(u) == 0`) so extreme
        // `w * u` cannot form `inf / inf = NaN`.
        let denom = 1. + (-u).exp();
        if !guard_denom || denom.is_finite() {
            correction += w * u / denom;
        }
    }
    correction
}

/// Evaluate a [`RankTable`] on an `F`-feature input vector (supports both `25`-feature and `27`-feature IoU tables).
pub(super) fn readout_with_table<const F: usize>(features: &[f32; F], table: &RankTable<F>) -> f32 {
    apply_readout_correction(features[1], features[2], eval_correction(features, table, true), true)
}

/// Precomputed per-kept-box exclusive cluster statistics gathered in the same pass as the DFL prior.
#[derive(Clone, Copy, Default)]
pub(super) struct ClusterStats {
    pub mass: f32,
    pub power: f32,
    pub square: f32,
    pub entropy: f32,
    pub other: f32,
    pub octave: f32,
    pub scatter: f32,
    pub valid: bool,
}

impl ClusterStats {
    #[inline]
    pub(super) fn push(&mut self, r: f32, st: f32, st_k: f32, uncertainty: f32, box_overlap: f32) {
        if !(st > 0. && st.is_finite() && uncertainty >= 0. && uncertainty.is_finite()) {
            self.valid = false;
            return;
        }
        self.mass += r;
        self.power += r * r.sqrt();
        self.square += r * r;
        self.entropy += r * uncertainty;
        if st != st_k {
            self.other += r;
            self.octave += r * (st / st_k).log2();
        }
        self.scatter += r * (1. - box_overlap);
    }
}

/// Structure-of-arrays frozen sender table (`<= 24` highest-scoring usable detections).
#[derive(Default)]
struct Sources {
    count: usize,
    slot: [usize; SENDERS],
    x1: [f32; SENDERS],
    y1: [f32; SENDERS],
    x2: [f32; SENDERS],
    y2: [f32; SENDERS],
    w: [f32; SENDERS],
    h: [f32; SENDERS],
    wh: [f32; SENDERS],
    area: [f32; SENDERS],
    class: [u32; SENDERS],
    prob: [f32; SENDERS],
    prob_sqrt: [f32; SENDERS],
}

impl Sources {
    /// Bit `s` is set when sender `s` can affect box `b` of class `class`: the same class at any distance,
    /// another class only where the boxes intersect. A few dozen branch-free comparisons replace a
    /// mispredicted branch or two per sender, as most pairs are disjoint boxes of different classes.
    #[inline]
    fn relevant(&self, b: &Xyxy, class: u32) -> u32 {
        const { assert!(SENDERS <= 32) };
        let mut hit = [0u32; SENDERS];
        for (s, hit) in hit.iter_mut().enumerate() {
            let apart = u32::from(b.x2 <= self.x1[s])
                | u32::from(self.x2[s] <= b.x1)
                | u32::from(b.y2 <= self.y1[s])
                | u32::from(self.y2[s] <= b.y1);
            *hit = (u32::from(self.class[s] == class) | (apart ^ 1)) << s;
        }
        let mask = hit.iter().fold(0, |m, h| m | h);
        mask & ((1u64 << self.count) - 1) as u32
    }

    fn select(boxes: &[Xyxy], scores: &[f32], kept: &[usize], classes: &[u32]) -> Self {
        let mut slots = [(0usize, 0.0f32); SENDERS];
        let mut count = 0usize;
        for (slot, (&b, &p)) in boxes.iter().zip(scores).enumerate() {
            if !(p > FLOOR && p <= 1. && usable(&b)) {
                continue;
            }
            if count == SENDERS && p <= slots[SENDERS - 1].1 {
                continue;
            }
            let pos = slots[..count].partition_point(|s| s.1 >= p);
            count = (count + 1).min(SENDERS);
            slots.copy_within(pos..count - 1, pos + 1);
            slots[pos] = (slot, p);
        }
        let mut top = Self { count, ..Self::default() };
        for (s, &(slot, p)) in slots.iter().enumerate().take(count) {
            let c = boxes[slot];
            let (cw, ch) = (c.width().max(1.), c.height().max(1.));
            top.slot[s] = slot;
            top.x1[s] = c.x1;
            top.y1[s] = c.y1;
            top.x2[s] = c.x2;
            top.y2[s] = c.y2;
            top.w[s] = cw;
            top.h[s] = ch;
            top.wh[s] = cw * ch;
            top.area[s] = c.area();
            top.class[s] = classes[kept[slot]];
            top.prob[s] = p;
            top.prob_sqrt[s] = p.sqrt();
        }
        top
    }
}

#[inline]
pub(super) fn usable(b: &Xyxy) -> bool {
    b.is_finite() && b.width() > 0. && b.height() > 0. && b.area().is_normal()
}

#[inline]
fn feature_logit(s: f32) -> f32 {
    let q = s.clamp(1e-8, FEATURE_CEILING);
    (q / (1. - q)).ln()
}

/// Gather `(kept_iou_logit, cluster_mean_iou_logit)` per kept box using exclusive NMS ownership,
/// matching `fit::export_image` (`FOLO_RANK_WITH_IOU=1`) bit-for-bit.
pub(super) fn collect_cluster_iou_features<I: Fn(usize) -> f32>(
    kept: &[usize],
    members: &Members,
    iou_logit: I,
) -> Vec<[f32; 2]> {
    kept.iter()
        .enumerate()
        .map(|(kp, &k)| {
            let raw_k = iou_logit(k);
            let kept_iou = if raw_k.is_finite() { raw_k } else { 0.0 };
            let (mut sum, mut count) = (0.0f32, 0u32);
            members.for_each(kp, k, |m| {
                let v = iou_logit(m);
                if v.is_finite() {
                    sum += v;
                    count += 1;
                }
            });
            let cluster_mean_iou = if count > 0 { sum / count as f32 } else { kept_iou };
            [kept_iou, cluster_mean_iou]
        })
        .collect()
}

/// Refine feedback probabilities using precomputed [`ClusterStats`] (zero extra cluster scan, zero vtable dispatch).
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_precomputed<E, S>(
    kept: &[usize],
    boxes: &[Xyxy],
    fused: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    stats: &[ClusterStats],
    entropy: E,
    stride: S,
    table: Option<&LoadedRankTable>,
    iou_features: Option<&[[f32; 2]]>,
    probabilities: &mut [f32],
) where
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
{
    if matches!(table, Some(LoadedRankTable::Iou(_))) && iou_features.is_none() {
        return;
    }
    let senders = Sources::select(fused, probabilities, kept, classes);
    for (i, p) in probabilities.iter_mut().enumerate() {
        if let Some(features) =
            build_features(i, *p, kept, boxes, fused, scores, classes, &stats[i], &entropy, &stride, &senders)
        {
            match table {
                None => *p = readout(features),
                Some(LoadedRankTable::Base(t)) => *p = readout_with_table(&features, t),
                Some(LoadedRankTable::Iou(t)) => {
                    let [kept_iou, cluster_iou] = iou_features.expect("checked above")[i];
                    if let Some(f27) = append_iou_features(features, kept_iou, cluster_iou) {
                        *p = readout_with_table(&f27, t);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn build_features<E, S>(
    i: usize,
    p: f32,
    kept: &[usize],
    boxes: &[Xyxy],
    fused: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    cs: &ClusterStats,
    entropy: &E,
    stride: &S,
    senders: &Sources,
) -> Option<[f32; FEATURES]>
where
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
{
    if !(p > FLOOR && p < 1.) || !(cs.valid && cs.mass > 0. && cs.mass.is_finite()) {
        return None;
    }
    let k = kept[i];
    let (s, h, st) = (scores[k], entropy(k), stride(k));
    let b = &fused[i];
    let area = b.area();
    let (e, cross) = (cs.entropy / cs.mass, cs.other / cs.mass);
    let support = cs.power.min(10.).ln();
    let prior = feature_logit(s) + 0.7 * (support - 3f32.ln()) - 0.55 * (e - 1.5) + 0.3 * cross;
    let (w, ht) = (b.width().max(1.), b.height().max(1.));
    let z = feature_logit(p);
    let mut x = [0.; FEATURES];
    x[..15].copy_from_slice(&[
        s,
        p,
        z,
        z - prior,
        support,
        e,
        cross,
        h,
        ((w * ht).sqrt() / st).ln(),
        (st / 16.).ln(),
        cs.scatter / cs.mass,
        cs.octave / cs.mass,
        cs.mass.ln() - support,
        support - cs.square.ln(),
        1. - overlap(b, area, &boxes[k]),
    ]);
    x[15..].copy_from_slice(&neighbors_soa(i, p, b, area, w, ht, classes[k], senders)?);
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn neighbors_soa(
    i: usize,
    p: f32,
    b: &Xyxy,
    ba: f32,
    w: f32,
    h: f32,
    cls_i: u32,
    senders: &Sources,
) -> Option<[f32; 10]> {
    let wh = w * h;
    let mut same = SameClass::default();
    let mut other = OtherClasses::default();
    let mut relevant = senders.relevant(b, cls_i);
    while relevant != 0 {
        let s = relevant.trailing_zeros() as usize;
        relevant &= relevant - 1;
        if senders.slot[s] == i {
            continue;
        }
        let (sx1, sy1, sx2, sy2) = (senders.x1[s], senders.y1[s], senders.x2[s], senders.y2[s]);
        let disjoint = b.x2 <= sx1 || sx2 <= b.x1 || b.y2 <= sy1 || sy2 <= b.y1;
        let q = senders.prob[s];
        let iou = || {
            let inter = (b.x2.min(sx2) - b.x1.max(sx1)) * (b.y2.min(sy2) - b.y1.max(sy1));
            let union = ba + senders.area[s] - inter;
            if union > 0.0 { (inter / union).clamp(0., 1.) } else { 0.0 }
        };
        if senders.class[s] != cls_i {
            if !disjoint {
                let d = iou();
                if d > 0.2 {
                    let d2 = d * d;
                    let share = q / (p + q);
                    let pressure = d2 * d2 * share;
                    other.competition += pressure;
                    other.mass += q * d2;
                    other.rival = other.rival.max(pressure);
                }
            }
            continue;
        }
        let (cw, ch) = (senders.w[s], senders.h[s]);
        // Preserve left-to-right subtraction order (`b.x1 + b.x2 - sx1 - sx2`) to avoid rounding drift
        // and `inf - inf` NaN when both boxes sit near `f32::MAX / 2`.
        let dx = b.x1 + b.x2 - sx1 - sx2;
        let dy = b.y1 + b.y2 - sy1 - sy2;
        let dist2 = 0.25 * (dx * dx + dy * dy);
        let shape = ((cw / w).min(w / cw) * (ch / h).min(h / ch)).sqrt();
        let d = if disjoint { 0.0 } else { iou() };
        let separated = if disjoint { q * shape } else { q * (shape * (1. - 2. * d).max(0.).sqrt()) };
        same.similar = same.similar.max(separated);
        let local = separated / (1. + dist2 / (8. * (wh + senders.wh[s])));
        if !local.is_finite() {
            return None;
        }
        same.local = same.local.max(local);
        if d > 0.0 {
            let d2 = d * d;
            let share = q / (p + q);
            let vote = (q / p).min(1.);
            same.overlap = same.overlap.max(d * vote);
            same.strength = same.strength.max(d * senders.prob_sqrt[s] * vote);
            same.mass += q * d2;
            same.competition += share * d2 * d2;
            same.rival = same.rival.max(d * share);
        }
    }
    Some([
        same.similar,
        same.overlap,
        same.strength,
        other.competition.ln_1p(),
        other.mass.ln_1p(),
        same.local,
        same.mass.ln_1p(),
        same.competition.ln_1p(),
        other.rival,
        same.rival,
    ])
}

#[cfg(test)]
pub(super) struct RankInput<'a> {
    pub kept: &'a [usize],
    pub boxes: &'a [Xyxy],
    pub fused: &'a [Xyxy],
    pub scores: &'a [f32],
    pub classes: &'a [u32],
    pub members: &'a Members,
    pub entropy: &'a dyn Fn(usize) -> f32,
    pub stride: &'a dyn Fn(usize) -> f32,
}

#[cfg(test)]
impl RankInput<'_> {
    pub(super) fn refine(&self, probabilities: &mut [f32]) {
        let senders = Sources::select(self.fused, probabilities, self.kept, self.classes);
        for (i, p) in probabilities.iter_mut().enumerate() {
            if let Some(features) = self.features(i, *p, &senders) {
                *p = readout(features);
            }
        }
    }

    fn features(&self, i: usize, p: f32, senders: &Sources) -> Option<[f32; FEATURES]> {
        let k = self.kept[i];
        if !(p > FLOOR && p < 1.) {
            return None;
        }
        let (s, h, stride) = (self.scores[k], (self.entropy)(k), (self.stride)(k));
        let b = &self.fused[i];
        if !(s > 0. && s <= 1. && h.is_finite() && h >= 0. && stride.is_finite() && stride > 0. && usable(b))
        {
            return None;
        }
        let mut cs = ClusterStats { valid: true, ..ClusterStats::default() };
        let area = b.area();
        super::for_exclusive_members(i, k, self.boxes, self.scores, self.members, |j, score| {
            cs.push(
                score as f32 / s,
                (self.stride)(j),
                stride,
                (self.entropy)(j),
                overlap(b, area, &self.boxes[j]),
            );
        });
        build_features(
            i,
            p,
            self.kept,
            self.boxes,
            self.fused,
            self.scores,
            self.classes,
            &cs,
            &self.entropy,
            &self.stride,
            senders,
        )
    }

    fn neighbors(&self, i: usize, p: f32, senders: &Sources) -> Option<[f32; 10]> {
        let b = &self.fused[i];
        let (w, h) = (b.width().max(1.), b.height().max(1.));
        neighbors_soa(i, p, b, b.area(), w, h, self.classes[self.kept[i]], senders)
    }
}

#[derive(Default)]
struct SameClass {
    similar: f32,
    local: f32,
    overlap: f32,
    strength: f32,
    mass: f32,
    competition: f32,
    rival: f32,
}

#[derive(Default)]
struct OtherClasses {
    mass: f32,
    competition: f32,
    rival: f32,
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    use crate::decode::silu8_fma;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum4(v: __m128) -> f32 {
        let s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2)))
    }

    /// AVX2+FMA 25→12 hidden layer + SiLU readout matching `readout_correction_scalar` within `<= 1e-6`
    /// (consistent with `edges::project` and `folo-core` SIMD tolerances).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn readout_correction_avx2_fma(features: &[f32; super::FEATURES]) -> f32 {
        use super::weights::{BIAS, CENTER, GAIN, INPUT, LINEAR, OUTPUT, SHIFT};
        const {
            assert!(BIAS.len() == 12);
            assert!(OUTPUT.len() == 12);
            assert!(INPUT.len() == super::FEATURES);
            assert!(INPUT[0].len() == 12);
        }
        let mut h0 = unsafe { _mm256_loadu_ps(BIAS.as_ptr()) };
        let mut h1 = unsafe { _mm_loadu_ps(BIAS.as_ptr().add(8)) };
        let mut correction = SHIFT;
        for j in 0..super::FEATURES {
            let value = ((features[j] - CENTER[j]) * GAIN[j]).clamp(-3., 3.);
            correction += value * LINEAR[j];
            let row = INPUT[j].as_ptr();
            h0 = _mm256_fmadd_ps(_mm256_set1_ps(value), unsafe { _mm256_loadu_ps(row) }, h0);
            h1 = _mm_fmadd_ps(_mm_set1_ps(value), unsafe { _mm_loadu_ps(row.add(8)) }, h1);
        }
        let s0 = unsafe { silu8_fma(h0) };
        let h1_256 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(h1), _mm_setzero_ps());
        let s1 = _mm256_castps256_ps128(unsafe { silu8_fma(h1_256) });
        let p0 = _mm256_mul_ps(s0, unsafe { _mm256_loadu_ps(OUTPUT.as_ptr()) });
        let p1 = _mm_mul_ps(s1, unsafe { _mm_loadu_ps(OUTPUT.as_ptr().add(8)) });
        let sum4 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(p0), _mm256_extractf128_ps::<1>(p0)), p1);
        correction + unsafe { hsum4(sum4) }
    }
}

const FROZEN_TABLE: RankTable<FEATURES> = RankTable {
    center: weights::CENTER,
    gain: weights::GAIN,
    bias: weights::BIAS,
    output: weights::OUTPUT,
    linear: weights::LINEAR,
    shift: weights::SHIFT,
    input: weights::INPUT,
};

fn readout_correction_scalar(features: &[f32; FEATURES]) -> f32 {
    eval_correction(features, &FROZEN_TABLE, false)
}

// Training predicts three overlap targets. Their weighted logits share one
// hidden layer, so only one combined output row is needed during inference.
fn readout(features: [f32; FEATURES]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    let correction = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2+FMA runtime-checked above.
        unsafe { simd::readout_correction_avx2_fma(&features) }
    } else {
        readout_correction_scalar(&features)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let correction = readout_correction_scalar(&features);

    apply_readout_correction(features[1], features[2], correction, false)
}

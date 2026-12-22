//! A bounded learned readout of the four feedback passes.
//!
//! An overlapping box with another label can indicate ambiguity. A separate
//! instance of the same shape and class can be supporting evidence. Read both
//! from a frozen set of senders so that no box sees an already adjusted score.

#[cfg(test)]
use super::Members;
use super::{Xyxy, branch_safe_sigmoid, overlap};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fit;
#[cfg(test)]
mod tests;
mod weights;

const SENDERS: usize = 24;
const FLOOR: f32 = 0.002;
const FULL: f32 = 0.01;
const BOUND: f32 = 1.5;
const FEATURE_CEILING: f32 = 0.999999;
const FEATURES: usize = 25;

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

/// Structure-of-arrays frozen sender table (`<= 24` highest-scoring usable detections).
#[derive(Default)]
struct Sources {
    count: usize,
    slot: [usize; SENDERS],
    x1: [f32; SENDERS],
    y1: [f32; SENDERS],
    x2: [f32; SENDERS],
    y2: [f32; SENDERS],
    cx2: [f32; SENDERS],
    cy2: [f32; SENDERS],
    w: [f32; SENDERS],
    h: [f32; SENDERS],
    wh: [f32; SENDERS],
    area: [f32; SENDERS],
    class: [u32; SENDERS],
    prob: [f32; SENDERS],
    prob_sqrt: [f32; SENDERS],
}

impl Sources {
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
        for s in 0..count {
            let (slot, p) = slots[s];
            let c = boxes[slot];
            let (cw, ch) = (c.width().max(1.), c.height().max(1.));
            top.slot[s] = slot;
            top.x1[s] = c.x1;
            top.y1[s] = c.y1;
            top.x2[s] = c.x2;
            top.y2[s] = c.y2;
            top.cx2[s] = c.x1 + c.x2;
            top.cy2[s] = c.y1 + c.y2;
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
    probabilities: &mut [f32],
) where
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
{
    let senders = Sources::select(fused, probabilities, kept, classes);
    for (i, p) in probabilities.iter_mut().enumerate() {
        if let Some(features) =
            build_features(i, *p, kept, boxes, fused, scores, classes, &stats[i], &entropy, &stride, &senders)
        {
            *p = readout(features);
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
    let (bcx2, bcy2) = (b.x1 + b.x2, b.y1 + b.y2);
    let mut same = SameClass::default();
    let mut other = OtherClasses::default();
    for s in 0..senders.count {
        if senders.slot[s] == i {
            continue;
        }
        let (sx1, sy1, sx2, sy2) = (senders.x1[s], senders.y1[s], senders.x2[s], senders.y2[s]);
        let disjoint = b.x2 <= sx1 || sx2 <= b.x1 || b.y2 <= sy1 || sy2 <= b.y1;
        let q = senders.prob[s];
        if senders.class[s] != cls_i {
            if disjoint {
                continue;
            }
            let inter = (b.x2.min(sx2) - b.x1.max(sx1)) * (b.y2.min(sy2) - b.y1.max(sy1));
            let union = ba + senders.area[s] - inter;
            let d = if union > 0.0 { (inter / union).clamp(0., 1.) } else { 0.0 };
            if d > 0.2 {
                let d2 = d * d;
                let share = q / (p + q);
                let pressure = d2 * d2 * share;
                other.competition += pressure;
                other.mass += q * d2;
                other.rival = other.rival.max(pressure);
            }
            continue;
        }
        let (cw, ch) = (senders.w[s], senders.h[s]);
        let dx = bcx2 - senders.cx2[s];
        let dy = bcy2 - senders.cy2[s];
        let dist2 = 0.25 * (dx * dx + dy * dy);
        let shape = ((cw / w).min(w / cw) * (ch / h).min(h / ch)).sqrt();
        if disjoint {
            let separated = q * shape;
            same.similar = same.similar.max(separated);
            let local = separated / (1. + dist2 / (8. * (wh + senders.wh[s])));
            if !local.is_finite() {
                return None;
            }
            same.local = same.local.max(local);
            continue;
        }
        let inter = (b.x2.min(sx2) - b.x1.max(sx1)) * (b.y2.min(sy2) - b.y1.max(sy1));
        let union = ba + senders.area[s] - inter;
        let d = if union > 0.0 { (inter / union).clamp(0., 1.) } else { 0.0 };
        let separated = q * (shape * (1. - 2. * d).max(0.).sqrt());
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
            let r = score as f32 / s;
            let st = (self.stride)(j);
            let uncertainty = (self.entropy)(j);
            if !(st > 0. && st.is_finite() && uncertainty >= 0. && uncertainty.is_finite()) {
                cs.valid = false;
                return;
            }
            cs.mass += r;
            cs.power += r * r.sqrt();
            cs.square += r * r;
            cs.entropy += r * uncertainty;
            if st != stride {
                cs.other += r;
                cs.octave += r * (st / stride).log2();
            }
            cs.scatter += r * (1. - overlap(b, area, &self.boxes[j]));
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

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn silu8_fma(x: __m256) -> __m256 {
        const LOG2E: f32 = std::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693_359_4;
        const LN2_LO: f32 = -2.121_944_4e-4;
        const EXP5: [f32; 5] = [9.999_997e-1, 4.999_915e-1, 1.666_763_6e-1, 4.189_795_3e-2, 8.290_312e-3];
        const EXP_MAGIC: f32 = 12_582_912.0;
        const EXP_MAGIC_BITS: i32 = 0x4B40_0000;
        const RECIP_MAGIC: i32 = 0x7EF3_11C3u32 as i32;

        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let magic = _mm256_set1_ps(EXP_MAGIC);
        let abs_x = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
        let t = _mm256_max_ps(_mm256_sub_ps(zero, abs_x), _mm256_set1_ps(-104.0));
        let z = _mm256_fmadd_ps(t, _mm256_set1_ps(LOG2E), magic);
        let n = _mm256_sub_ps(z, magic);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_LO), _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), t));
        let mut p = _mm256_set1_ps(EXP5[4]);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[3]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[2]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[1]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP5[0]));
        let y = _mm256_fmadd_ps(p, r, one);
        let ni = _mm256_sub_epi32(_mm256_castps_si256(z), _mm256_set1_epi32(EXP_MAGIC_BITS));
        let n1 = _mm256_srai_epi32::<1>(ni);
        let n2 = _mm256_sub_epi32(ni, n1);
        let bias = _mm256_set1_epi32(127);
        let s1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n1, bias)));
        let s2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n2, bias)));
        let e = _mm256_mul_ps(_mm256_mul_ps(y, s1), s2);
        let d = _mm256_add_ps(one, e);
        let r0 =
            _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(RECIP_MAGIC), _mm256_castps_si256(d)));
        let e0 = _mm256_fnmadd_ps(d, r0, one);
        let u = _mm256_fmadd_ps(r0, e0, r0);
        let e2 = _mm256_mul_ps(e0, e0);
        let rec = _mm256_fmadd_ps(u, _mm256_fmadd_ps(e2, e2, e2), u);
        let ge0 = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
        let sig = _mm256_blendv_ps(_mm256_mul_ps(e, rec), rec, ge0);
        _mm256_mul_ps(x, sig)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum4(v: __m128) -> f32 {
        let s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn readout_correction_avx2_fma(features: &[f32; super::FEATURES]) -> f32 {
        use super::weights::{BIAS, CENTER, GAIN, INPUT, LINEAR, OUTPUT, SHIFT};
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

fn readout_correction_scalar(features: &[f32; FEATURES]) -> f32 {
    use weights::{BIAS, CENTER, GAIN, INPUT, LINEAR, OUTPUT, SHIFT};
    let mut hidden = BIAS;
    // For twenty low-curvature units, SiLU(t) ≈ t/2. Their linear
    // contributions have already been combined into a single skip.
    let mut correction = SHIFT;
    for j in 0..FEATURES {
        let value = ((features[j] - CENTER[j]) * GAIN[j]).clamp(-3., 3.);
        correction += value * LINEAR[j];
        for (u, w) in hidden.iter_mut().zip(INPUT[j]) {
            *u += value * w;
        }
    }
    for (u, w) in hidden.into_iter().zip(OUTPUT) {
        correction += w * u / (1. + (-u).exp());
    }
    correction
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

    let p = features[1];
    let fade = ((p - FLOOR) / (FULL - FLOOR)).min(1.);
    let delta = fade * correction.clamp(-BOUND, BOUND);
    // Feature clipping must not move the starting probability. Reuse the
    // feature logit whenever it is exact. Only the upper tail can be clipped.
    let base = if p > FEATURE_CEILING { (p / (1. - p)).ln() } else { features[2] };
    branch_safe_sigmoid(f64::from(base + delta)) as f32
}

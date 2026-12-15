//! A bounded learned readout of the four feedback passes.
//!
//! An overlapping box with another label can indicate ambiguity. A separate
//! instance of the same shape and class can be supporting evidence. Read both
//! from a frozen set of senders so that no box sees an already adjusted score.

use super::{Members, Xyxy, branch_safe_sigmoid, overlap};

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

#[derive(Clone, Copy, Default)]
struct Source {
    slot: usize,
    probability: f32,
}

#[derive(Default)]
struct Sources {
    slots: [Source; SENDERS],
    count: usize,
}

impl Sources {
    fn select(boxes: &[Xyxy], scores: &[f32]) -> Self {
        let mut top = Self::default();
        for (slot, (&b, &p)) in boxes.iter().zip(scores).enumerate() {
            if !(p > FLOOR && p <= 1. && usable(&b)) {
                continue;
            }
            if top.count == SENDERS && p <= top.slots[SENDERS - 1].probability {
                continue;
            }
            let pos = top.slots[..top.count].partition_point(|s| s.probability >= p);
            top.count = (top.count + 1).min(SENDERS);
            top.slots.copy_within(pos..top.count - 1, pos + 1);
            top.slots[pos] = Source { slot, probability: p };
        }
        top
    }
}

fn usable(b: &Xyxy) -> bool {
    b.is_finite() && b.width() > 0. && b.height() > 0. && b.area().is_normal()
}

fn feature_logit(s: f32) -> f32 {
    let q = s.clamp(1e-8, FEATURE_CEILING);
    (q / (1. - q)).ln()
}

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

impl RankInput<'_> {
    pub(super) fn refine(&self, probabilities: &mut [f32]) {
        let senders = Sources::select(self.fused, probabilities);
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

        // The log mass and entropy are the same measurements used in the
        // prior. Keep the original ownership even when fusion moved the box.
        let (mut mass, mut power, mut square, mut entropy) = (0., 0., 0., 0.);
        let (mut other, mut octave, mut scatter) = (0., 0., 0.);
        let mut valid = true;
        let area = b.area();
        super::for_exclusive_members(i, k, self.boxes, self.scores, self.members, |j, score| {
            let r = score as f32 / s;
            let st = (self.stride)(j);
            let uncertainty = (self.entropy)(j);
            if !(st > 0. && st.is_finite() && uncertainty >= 0. && uncertainty.is_finite()) {
                valid = false;
                return;
            }
            mass += r;
            power += r * r.sqrt();
            square += r * r;
            entropy += r * uncertainty;
            if st != stride {
                other += r;
                octave += r * (st / stride).log2();
            }
            scatter += r * (1. - overlap(b, area, &self.boxes[j]));
        });
        if !(valid && mass > 0. && mass.is_finite()) {
            return None;
        }
        let (e, cross) = (entropy / mass, other / mass);
        let support = power.min(10.).ln();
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
            ((w * ht).sqrt() / stride).ln(),
            (stride / 16.).ln(),
            scatter / mass,
            octave / mass,
            mass.ln() - support,
            support - square.ln(),
            1. - overlap(b, area, &self.boxes[k]),
        ]);
        x[15..].copy_from_slice(&self.neighbors(i, p, senders)?);
        x.iter().all(|v| v.is_finite()).then_some(x)
    }

    fn neighbors(&self, i: usize, p: f32, senders: &Sources) -> Option<[f32; 10]> {
        let b = &self.fused[i];
        let (w, h) = (b.width().max(1.), b.height().max(1.));
        let mut same = SameClass::default();
        let mut other = OtherClasses::default();
        for &Source { slot: j, probability: q } in &senders.slots[..senders.count] {
            if i == j {
                continue;
            }
            let c = &self.fused[j];
            let d = overlap(b, b.area(), c).clamp(0., 1.);
            let d2 = d * d;
            let share = q / (p + q);
            if self.classes[self.kept[i]] == self.classes[self.kept[j]] {
                let (cw, ch) = (c.width().max(1.), c.height().max(1.));
                let dx = b.x1 + b.x2 - c.x1 - c.x2;
                let dy = b.y1 + b.y2 - c.y1 - c.y2;
                let dist2 = 0.25 * (dx * dx + dy * dy);
                let shape = ((cw / w).min(w / cw) * (ch / h).min(h / ch)).sqrt();
                let separated = q * (shape * (1. - 2. * d).max(0.).sqrt());
                let vote = (q / p).min(1.);
                same.similar = same.similar.max(separated);
                let local = separated / (1. + dist2 / (8. * (w * h + cw * ch)));
                if !local.is_finite() {
                    return None;
                }
                same.local = same.local.max(local);
                same.overlap = same.overlap.max(d * vote);
                same.strength = same.strength.max(d * q.sqrt() * vote);
                same.mass += q * d2;
                same.competition += share * d2 * d2;
                same.rival = same.rival.max(d * share);
            } else if d > 0.2 {
                let pressure = d2 * d2 * share;
                other.competition += pressure;
                other.mass += q * d2;
                other.rival = other.rival.max(pressure);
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

// Training predicts three overlap targets. Their weighted logits share one
// hidden layer, so only one combined output row is needed during inference.
fn readout(features: [f32; FEATURES]) -> f32 {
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
    let p = features[1];
    let fade = ((p - FLOOR) / (FULL - FLOOR)).min(1.);
    let delta = fade * correction.clamp(-BOUND, BOUND);
    // Feature clipping must not move the starting probability. Reuse the
    // feature logit whenever it is exact. Only the upper tail can be clipped.
    let base = if p > FEATURE_CEILING { (p / (1. - p)).ln() } else { features[2] };
    branch_safe_sigmoid(f64::from(base + delta)) as f32
}

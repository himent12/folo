//! Fit a greedy controller directly on a frozen FOLO detector.

use std::borrow::Borrow;

use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace, DoneFlag, EpisodeTransitions, WorldDataset};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::model::{Detector, DetectorOutput, HeadMode};
use serde::{Deserialize, Serialize};

use super::{EpisodeMoments, MAX_GEOSPATIAL_PAIRWISE_CLASSES, Motion, MotionTrace, Reversal};
use crate::error::{Result, ensure_omni};

/// Greedy policy for a frozen FOLO or FOLO2 detector, fitted from logged actions and rewards.
///
/// This keeps the detector's class and box heads. There is no world model, critic or
/// optimization loop. Save the policy with serde and reuse the **same detector weights**.
/// The stored names and geometry check compatibility but do not fingerprint the weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectorMotionPolicy {
    classes: Vec<(usize, String)>,
    space: ActionSpace,
    imgsz: u32,
    dfl_margin: u32,
    weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reversal: Option<Reversal>,
}

impl DetectorMotionPolicy {
    /// Learn how actions move selected classes and which relative positions predict
    /// higher returns. Pass two to twelve distinct class indices in any order.
    ///
    /// Use a detector in evaluation mode. Replay must include rewards in at least
    /// two episodes, variation along each continuous axis or coverage of all discrete
    /// actions, and a useful connection between motion and return. The fit assumes
    /// consistent effects of controls. Heading-dependent effects can cancel, and
    /// correlated controls, camera motion and missed detections can confound the fit.
    pub fn fit(model: &Detector, data: &dyn WorldDataset, indices: &[usize]) -> Result<Self> {
        let k = indices.len();
        ensure_omni!(
            (2..=MAX_GEOSPATIAL_PAIRWISE_CLASSES).contains(&k),
            "detector control needs two to {MAX_GEOSPATIAL_PAIRWISE_CLASSES} classes"
        );
        ensure_omni!(data.len() >= 2, "detector control needs at least two episodes");
        let mut classes = Vec::with_capacity(k);
        for &i in indices {
            ensure_omni!(i < model.classes().len(), "invalid detector class index {i}");
            classes.push((i, model.classes()[i].clone()));
        }
        let mut policy = Self {
            classes,
            space: data.action_space().clone(),
            imgsz: model.imgsz(),
            dfl_margin: model.dfl_margin(),
            weights: Vec::new(),
            reversal: None,
        };
        policy.check_model(model)?;
        let mut motion = Motion::new(k, &policy.space);
        let pairs = k * (k - 1) / 2;
        let width = 2 * k + 3 * pairs;
        let mut moments = Vec::with_capacity(data.len());
        for ep in 0..data.len() {
            let count = data.episode_len(ep);
            ensure_omni!(count >= 2, "episode {ep} needs at least two frames");
            let mut transitions = data.get_transitions(ep)?;
            check_steps(&transitions, count - 1, &policy.space)?;
            let mut features = Vec::new();
            for first in (0..count).step_by(policy.batch_size()) {
                let end = (first + policy.batch_size()).min(count);
                let images =
                    (first..end).map(|t| data.get_frame(ep, t)).collect::<folo_data::Result<Vec<_>>>()?;
                policy.rows(model, &images, &mut features)?;
            }
            let rewards = transitions.rewards.as_deref().expect("validated rewards");
            let dones = transitions.dones.get_or_insert_with(|| vec![DoneFlag::Running; count - 1]);
            let trace = MotionTrace {
                features: &features,
                feature_dim: width,
                discrete: &transitions.actions_discrete,
                continuous: &transitions.actions_continuous,
                rewards,
                dones,
            };
            motion.observe(trace, k, &policy.space);
            moments.push(EpisodeMoments::new(trace, 3 * pairs));
        }
        let (mut w, reversal) = motion.scores(&moments, k, &policy.space)?;
        // The global scale cancels in action selection. Normalize once before saving.
        let peak = w.iter().copied().map(f64::abs).fold(0., f64::max);
        ensure_omni!(peak > 0., "no usable link between detector motion and logged rewards");
        for x in &mut w {
            *x /= peak;
        }
        policy.weights = w;
        policy.reversal = reversal;
        Ok(policy)
    }

    /// The action order and bounds used for fitting and prediction.
    pub fn action_space(&self) -> &ActionSpace {
        &self.space
    }

    /// One greedy action per RGB image, in input order. No episode state is required.
    pub fn actions(&self, model: &Detector, images: &[impl Borrow<Image>]) -> Result<Vec<Action>> {
        self.check_model(model)?;
        let k = self.classes.len();
        let pairs = k * (k - 1) / 2;
        ensure_omni!(
            self.weights.len() == 2 * pairs * self.space.size()
                && self.weights.iter().all(|w| w.abs() <= 1.)
                && self.weights.iter().any(|w| w.abs() == 1.),
            "invalid detector policy coefficients"
        );
        if let Some(response) = &self.reversal {
            ensure_omni!(
                matches!(&self.space, ActionSpace::Discrete { .. })
                    && response.pair < pairs
                    && response.factors.len() == self.space.size()
                    && response.factors.iter().flatten().all(|v| (0.0..=1.0).contains(v)),
                "invalid detector policy reversal"
            );
        }
        let mut out = Vec::with_capacity(images.len());
        let mut rows = Vec::new();
        for batch in images.chunks(self.batch_size()) {
            rows.clear();
            self.rows(model, batch, &mut rows)?;
            for row in rows.chunks_exact(2 * k + 3 * pairs) {
                out.push(self.choose(&row[2 * k..]));
            }
        }
        Ok(out)
    }

    fn check_space(&self) -> Result<()> {
        self.space.validate()?;
        // Both normalization and action selection use f64. A positive
        // span is sufficient even when its reciprocal overflows f32.
        if let ActionSpace::Continuous { low, high, .. } = &self.space {
            ensure_omni!(
                low.iter().zip(high).all(|(lo, hi)| lo < hi),
                "detector control needs positive continuous spans"
            );
        }
        Ok(())
    }

    fn check_model(&self, model: &Detector) -> Result<()> {
        self.check_space()?;
        ensure_omni!(!model.is_training(), "detector control needs an evaluation-mode model");
        ensure_omni!(
            (32..=8192).contains(&self.imgsz)
                && self.imgsz.is_multiple_of(32)
                && self.imgsz == model.imgsz()
                && self.dfl_margin == model.dfl_margin(),
            "incompatible detector input size or DFL margin"
        );
        ensure_omni!(
            (2..=MAX_GEOSPATIAL_PAIRWISE_CLASSES).contains(&self.classes.len())
                && self.classes.iter().enumerate().all(|(j, (i, name))| {
                    model.classes().get(*i) == Some(name)
                        && !self.classes[..j].iter().any(|(other, _)| i == other)
                }),
            "detector control needs distinct matching classes"
        );
        Ok(())
    }

    // Limit the size of the image and dense prediction batches on larger detectors.
    fn batch_size(&self) -> usize {
        (1_048_576 / (self.imgsz as usize).pow(2)).clamp(1, 32)
    }

    fn rows(&self, model: &Detector, images: &[impl Borrow<Image>], rows: &mut Vec<f32>) -> Result<()> {
        let _guard = no_grad();
        let side = self.imgsz;
        let s = side as usize;
        let opts = LetterboxOptions::default();
        let mut pixels = vec![0.; images.len() * 3 * s * s];
        for (img, dst) in images.iter().zip(pixels.chunks_exact_mut(3 * s * s)) {
            let img = img.borrow();
            let (w, h) = (img.width, img.height);
            ensure_omni!(
                w > 0
                    && h > 0
                    && (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(3))
                        == Some(img.data.len()),
                "expected a nonempty RGB image"
            );
            let geom = Letterbox::compute(w, h, side, side, &opts);
            geom.apply_planar_f32(img, opts.pad_value, 1. / 255., dst);
        }
        let decoded = with_autocast(false, || -> Result<_> {
            let x = Tensor::from_vec(pixels, [images.len(), 3, s, s])?
                .to_device(model.device())?
                .to_dtype(model.dtype())?;
            let out = model.forward_head(&x, HeadMode::O2m)?;
            Ok(out.decode_images(DetectorOutput::default_iou_alpha())?)
        })?;
        for (boxes, scores) in decoded {
            self.project(&boxes, &scores, model.num_classes(), rows)?;
        }
        Ok(())
    }

    // Each anchor votes at its own decoded box center. A smooth distribution over
    // positions preserves small motions when scores swap rank or cross a cutoff.
    fn project(&self, boxes: &[Xyxy], scores: &[f32], nc: usize, rows: &mut Vec<f32>) -> Result<()> {
        let k = self.classes.len();
        let count = boxes.len();
        let mut centers = Vec::with_capacity(count);
        for b in boxes {
            let x = (b.x1 + b.x2) / self.imgsz as f32 - 1.;
            let y = (b.y1 + b.y2) / self.imgsz as f32 - 1.;
            ensure_omni!(x.is_finite() && y.is_finite(), "non-finite detector box center");
            centers.push([f64::from(x.clamp(-1., 1.)), f64::from(y.clamp(-1., 1.))]);
        }

        let mut mass = vec![0.; count * k];
        let mut means = [[0.; 2]; MAX_GEOSPATIAL_PAIRWISE_CLASSES];
        let mut spread = [0.; MAX_GEOSPATIAL_PAIRWISE_CLASSES];
        let mut confidence = [0.; MAX_GEOSPATIAL_PAIRWISE_CLASSES];
        for (i, &(class, _)) in self.classes.iter().enumerate() {
            let weights = &mut mass[i * count..(i + 1) * count];
            let (mut sum, mut peak) = (0., 0.0f64);
            for ((s, p), w) in scores.chunks_exact(nc).zip(&centers).zip(weights.iter_mut()) {
                let v = f64::from(s[class]);
                ensure_omni!(v.is_finite(), "non-finite detector confidence");
                *w = v * v;
                sum += *w;
                peak = peak.max(v);
                means[i][0] += *w * p[0];
                means[i][1] += *w * p[1];
            }
            confidence[i] = peak / (peak + 0.1);
            if sum > 0. {
                means[i][0] /= sum;
                means[i][1] /= sum;
                for (p, w) in centers.iter().zip(weights) {
                    *w /= sum;
                    spread[i] += *w * ((p[0] - means[i][0]).powi(2) + (p[1] - means[i][1]).powi(2));
                }
            }
        }

        // As in ObjectRelations, prefer nearby instances of a diffuse class.
        // Anchor the measurement more strongly on the class with lower variance.
        let directed = |i: usize, j: usize| {
            let (mut x, mut y, mut sum) = (0., 0., 0.);
            for (p, &w) in centers.iter().zip(&mass[j * count..(j + 1) * count]) {
                let dx = p[0] - means[i][0];
                let dy = p[1] - means[i][1];
                let v = w / (dx * dx + dy * dy + 0.08).powi(2);
                sum += v;
                x += v * dx;
                y += v * dy;
            }
            if sum > 0. { [x / sum, y / sum] } else { [0., 0.] }
        };
        let pairs = k * (k - 1) / 2;
        let start = rows.len();
        rows.resize(start + 2 * k + 3 * pairs, 0.);
        let row = &mut rows[start..];
        let mut pair = 0;
        for i in 0..k {
            row[i] = (means[i][0] * confidence[i]) as f32;
            row[k + i] = (means[i][1] * confidence[i]) as f32;
            for j in i + 1..k {
                let a = directed(i, j);
                let b = directed(j, i);
                let alpha = (spread[j] + 0.02) / (spread[i] + spread[j] + 0.04);
                let x = alpha * a[0] - (1. - alpha) * b[0];
                let y = alpha * a[1] - (1. - alpha) * b[1];
                let distance = (x * x + y * y + 1e-6).sqrt();
                let gate = 3. * confidence[i] * confidence[j] / (distance + 0.1);
                for (axis, value) in [x, y, distance].into_iter().enumerate() {
                    row[2 * k + axis * pairs + pair] = (gate * value) as f32;
                }
                pair += 1;
            }
        }
        Ok(())
    }

    // Evaluate the same reversal term as OmniPolicyHead::set_motion_scores
    // without instantiating a neural network. LayerNorm sees paired opposite
    // projections. Its mean is zero, and the linear projections' total squared
    // norm (one side) is exactly energy / peak². Multiplying every logit by
    // peak * rms cancels the normalization of the linear part.
    fn penalize(&self, response: &Reversal, relations: &[f32], energy: f64, logits: &mut [f64]) {
        let p = relations.len() / 3;
        let peak = self
            .weights
            .chunks_exact(logits.len())
            .map(|row| row.iter().map(|w| w * w).sum::<f64>())
            .fold(0., f64::max)
            .sqrt();
        let [x, y, r] = [0, p, 2 * p].map(|j| f64::from(relations[response.pair + j]));
        let mut cost = [-x - 0.5 * r, x - 0.5 * r, -y - 0.5 * r, y - 0.5 * r, r];
        let squares = cost.iter().map(|v| v * v).sum::<f64>();
        let rms = ((energy / peak.powi(2) + squares) / (2 * p + cost.len()) as f64 + folo_nn::LAYER_NORM_EPS)
            .sqrt();
        for v in &mut cost[..4] {
            *v = 8. * *v / (1. + (-8. * *v / rms).exp());
        }
        for (score, factors) in logits.iter_mut().zip(&response.factors) {
            let penalty: f64 = cost.iter().zip(factors).map(|(v, w)| v * f64::from(*w)).sum();
            *score -= 0.5 * peak * penalty;
        }
    }

    fn choose(&self, relations: &[f32]) -> Action {
        let offsets = &relations[..2 * (relations.len() / 3)];
        let dim = self.space.size();
        let mut logits = vec![0.; dim];
        let mut energy = 0.;
        for (row, &x) in self.weights.chunks_exact(dim).zip(offsets) {
            for (score, &weight) in logits.iter_mut().zip(row) {
                let v = f64::from(x) * weight;
                *score += v;
                energy += v * v;
            }
        }
        match &self.space {
            ActionSpace::Discrete { .. } => {
                if let Some(response) = &self.reversal {
                    self.penalize(response, relations, energy, &mut logits);
                }
                let mut best = 0;
                for a in 1..dim {
                    if logits[a] > logits[best] {
                        best = a;
                    }
                }
                Action::Discrete(best as u32)
            }
            ActionSpace::Continuous { low, high, .. } => {
                // Normalize by the RMS response before cancellations between
                // pairs. A small floor damps the command when both classes vanish.
                let gain = 2. * (dim as f64 / (energy + 1e-5 * offsets.len() as f64)).sqrt();
                let controls = logits
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let (lo, hi) = (f64::from(low[i]), f64::from(high[i]));
                        let u = (gain * v).tanh();
                        ((0.5 * (lo + hi) + 0.5 * (hi - lo) * u) as f32).clamp(low[i], high[i])
                    })
                    .collect();
                Action::Continuous(controls)
            }
        }
    }
}

fn check_steps(t: &EpisodeTransitions, steps: usize, space: &ActionSpace) -> Result<()> {
    let rewards = t.rewards.as_deref().unwrap_or_default();
    ensure_omni!(
        rewards.len() == steps && rewards.iter().all(|x| x.is_finite()),
        "expected a finite reward for each transition"
    );
    let ok = match space {
        ActionSpace::Discrete { names } => {
            t.actions_discrete.len() == steps
                && t.actions_discrete.iter().all(|&a| (a as usize) < names.len())
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            steps.checked_mul(*dim) == Some(t.actions_continuous.len())
                && t.actions_continuous
                    .chunks_exact(*dim)
                    .all(|u| (0..*dim).all(|i| (low[i]..=high[i]).contains(&u[i])))
        }
    };
    ensure_omni!(ok, "expected a valid action for each transition");
    ensure_omni!(t.dones.as_ref().is_none_or(|v| v.len() == steps), "wrong number of episode flags");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_centers_and_class_order_drive_symmetric_actions() {
        let mut policy = DetectorMotionPolicy {
            classes: vec![(2, "self".into()), (0, "goal".into())],
            space: ActionSpace::Discrete { names: vec!["left".into(), "right".into()] },
            imgsz: 64,
            dfl_margin: 0,
            weights: vec![-1., 1., 0., 0.],
            reversal: None,
        };
        let at = |x: f32| Xyxy { x1: x - 1., x2: x + 1., y1: 28., y2: 36. };
        let mut rows = vec![];
        for x in [33., 37.] {
            // A two-pixel motion within a single grid cell. Ignore the high
            // scores for class 1, and read the selected classes in policy order.
            policy.project(&[at(35.), at(x)], &[0., 1., 0.5, 0.5, 1., 0.], 3, &mut rows).unwrap();
        }
        assert_eq!(policy.choose(&rows[4..7]), Action::Discrete(0));
        assert_eq!(policy.choose(&rows[11..14]), Action::Discrete(1));
        assert_eq!(rows[4], -rows[11]);
        assert_eq!(rows[6], rows[13]);

        // Both moves reverse when aimed at the other class.
        policy.reversal =
            Some(Reversal { pair: 0, factors: vec![[1., 0., 0., 0., 0.], [0., 1., 0., 0., 0.]] });
        assert_eq!(policy.choose(&rows[4..7]), Action::Discrete(1));
        assert_eq!(policy.choose(&rows[11..14]), Action::Discrete(0));
        policy.reversal = None;

        policy.space =
            ActionSpace::Continuous { dim: 1, names: vec!["x".into()], low: vec![-2.], high: vec![4.] };
        policy.weights = vec![1., 0.];
        assert!(matches!(policy.choose(&rows[4..7]), Action::Continuous(u) if (-2.0..1.0).contains(&u[0])));
        rows.clear();
        policy.project(&[at(36.)], &[0., 1., 0.5], 3, &mut rows).unwrap();
        assert_eq!(policy.choose(&rows[4..7]), Action::Continuous(vec![1.]));

        // The policy normalizes controls in f64, even when the inverse span
        // cannot be represented in f32. A fixed axis still cannot be fitted.
        let narrow =
            |hi| ActionSpace::Continuous { dim: 1, names: vec!["x".into()], low: vec![0.], high: vec![hi] };
        policy.space = narrow(1e-39);
        policy.check_space().unwrap();
        assert!(
            matches!(policy.choose(&[1., 0., 1.]), Action::Continuous(u) if u[0] > 5e-40 && u[0] <= 1e-39)
        );
        policy.space = narrow(0.);
        assert!(policy.check_space().is_err());
    }
}

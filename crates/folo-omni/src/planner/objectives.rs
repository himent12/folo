//! Object-aware MPC branch scoring ([`ObjectAwareBranchScorer`]) evaluating
//! [`folo_api::OmniPlanObjective`] lists deterministically in `f64` over imagined detections and
//! predicted neural rewards.

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_vision::nms::Detection;

use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;

#[derive(Debug, Clone)]
enum CompiledObjective {
    NeuralReward { weight: f64 },
    Approach { actor_id: u32, target_id: u32, weight: f64 },
    Avoid { actor_id: u32, hazard_id: u32, min_dist_norm: f64, penalty_abs: f64 },
    AlignAxis { actor_id: u32, target_id: u32, axis: OmniAxis, weight: f64 },
    KeepVisible { class_id: u32, bonus: f64 },
}

/// Validated, pre-compiled scorer for a list of [`OmniPlanObjective`]s.
///
/// Resolves all class names to integer class IDs upfront and scores each imagined branch
/// deterministically in `f64` (zero `libm` calls beyond standard `f64::sqrt`):
///
/// - [`OmniPlanObjective::NeuralReward`]: `weight * reward`
/// - [`OmniPlanObjective::Approach`]: highest-score actor box & nearest target box in normalized
///   `[0, 1]` centers; rewards `weight * (1.0 - dist / SQRT_2)` in `[0, weight]` (`0.0` if absent)
/// - [`OmniPlanObjective::Avoid`]: for every detected hazard within `min_dist_norm` of the actor,
///   adds `-|penalty| * ((min_dist_norm - dist) / min_dist_norm)`
/// - [`OmniPlanObjective::AlignAxis`]: rewards `weight * (1.0 - |actor_coord - target_coord|)`
///   along `X` or `Y` (`0.0` if absent)
/// - [`OmniPlanObjective::KeepVisible`]: adds `bonus` if at least one instance of `class_name` is
///   detected
#[derive(Debug, Clone)]
pub struct ObjectAwareBranchScorer {
    objectives: Vec<OmniPlanObjective>,
    compiled: Vec<CompiledObjective>,
    needs_detections: bool,
    uses_neural_reward: bool,
}

impl ObjectAwareBranchScorer {
    /// Validate `objectives` against `(class_names, num_classes)` and compile class-name lookups.
    ///
    /// When `class_names` is non-empty, every class name in `objectives` must match an entry in
    /// `class_names` (length must equal `num_classes`). When `class_names` is empty, decimal class
    /// indices (`"0"`, `"1"`, ..., `< num_classes`) are accepted.
    pub fn new(
        objectives: Vec<OmniPlanObjective>,
        class_names: &[String],
        num_classes: usize,
    ) -> Result<Self> {
        if num_classes == 0 {
            return Err(OmniError::Invalid("ObjectAwareBranchScorer: num_classes must be >= 1".into()));
        }
        if !class_names.is_empty() && class_names.len() != num_classes {
            return Err(OmniError::Invalid(format!(
                "ObjectAwareBranchScorer: class_names len ({}) != num_classes ({num_classes})",
                class_names.len()
            )));
        }

        let mut compiled = Vec::with_capacity(objectives.len());
        let mut needs_detections = false;
        let mut uses_neural_reward = false;

        for (idx, obj) in objectives.iter().enumerate() {
            match obj {
                OmniPlanObjective::NeuralReward { weight } => {
                    if !weight.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer: objectives[{idx}] NeuralReward weight ({weight}) must be finite"
                        )));
                    }
                    uses_neural_reward = true;
                    compiled.push(CompiledObjective::NeuralReward { weight: f64::from(*weight) });
                }
                OmniPlanObjective::Approach { actor_class, target_class, weight } => {
                    if !weight.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer: objectives[{idx}] Approach weight ({weight}) must be finite"
                        )));
                    }
                    let actor_id =
                        resolve_class_id(actor_class, class_names, num_classes, idx, "actor_class")?;
                    let target_id =
                        resolve_class_id(target_class, class_names, num_classes, idx, "target_class")?;
                    needs_detections = true;
                    compiled.push(CompiledObjective::Approach {
                        actor_id,
                        target_id,
                        weight: f64::from(*weight),
                    });
                }
                OmniPlanObjective::Avoid { actor_class, hazard_class, min_dist_norm, penalty } => {
                    if !min_dist_norm.is_finite() || *min_dist_norm <= 0.0 {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer: objectives[{idx}] Avoid min_dist_norm ({min_dist_norm}) must be finite and > 0.0"
                        )));
                    }
                    if !penalty.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer: objectives[{idx}] Avoid penalty ({penalty}) must be finite"
                        )));
                    }
                    let actor_id =
                        resolve_class_id(actor_class, class_names, num_classes, idx, "actor_class")?;
                    let hazard_id =
                        resolve_class_id(hazard_class, class_names, num_classes, idx, "hazard_class")?;
                    needs_detections = true;
                    compiled.push(CompiledObjective::Avoid {
                        actor_id,
                        hazard_id,
                        min_dist_norm: f64::from(*min_dist_norm),
                        penalty_abs: f64::from(*penalty).abs(),
                    });
                }
                OmniPlanObjective::AlignAxis { actor_class, target_class, axis, weight } => {
                    if !weight.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer: objectives[{idx}] AlignAxis weight ({weight}) must be finite"
                        )));
                    }
                    let actor_id =
                        resolve_class_id(actor_class, class_names, num_classes, idx, "actor_class")?;
                    let target_id =
                        resolve_class_id(target_class, class_names, num_classes, idx, "target_class")?;
                    needs_detections = true;
                    compiled.push(CompiledObjective::AlignAxis {
                        actor_id,
                        target_id,
                        axis: *axis,
                        weight: f64::from(*weight),
                    });
                }
                OmniPlanObjective::KeepVisible { class_name, bonus } => {
                    if !bonus.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer: objectives[{idx}] KeepVisible bonus ({bonus}) must be finite"
                        )));
                    }
                    let class_id = resolve_class_id(class_name, class_names, num_classes, idx, "class_name")?;
                    needs_detections = true;
                    compiled.push(CompiledObjective::KeepVisible { class_id, bonus: f64::from(*bonus) });
                }
            }
        }

        Ok(Self { objectives, compiled, needs_detections, uses_neural_reward })
    }

    /// Construct and validate a scorer using `model.config().class_names` and `num_classes`.
    pub fn for_model(objectives: Vec<OmniPlanObjective>, model: &FoloOmniModel) -> Result<Self> {
        let cfg = model.config();
        Self::new(objectives, &cfg.class_names, cfg.num_classes)
    }

    /// Active list of [`OmniPlanObjective`]s.
    pub fn objectives(&self) -> &[OmniPlanObjective] {
        &self.objectives
    }

    /// `true` iff any objective inspects detected objects (`Approach`, `Avoid`, `AlignAxis`, or
    /// `KeepVisible`). When `false`, planners can skip `decode_future_head` completely!
    #[inline]
    pub fn needs_detections(&self) -> bool {
        self.needs_detections
    }

    /// `true` iff any objective consumes the model's neural reward prediction
    /// ([`OmniPlanObjective::NeuralReward`]). When `false`, planners skip downloading and decoding
    /// unused neural reward logits.
    #[inline]
    pub fn uses_neural_reward(&self) -> bool {
        self.uses_neural_reward
    }

    /// Score a single branch's `(detections, image_hw = [height_px, width_px], reward)` in `f64`.
    pub fn score_branch(&self, detections: &[Detection], image_hw: [usize; 2], reward: f32) -> Result<f64> {
        let [img_h, img_w] = image_hw;
        if self.needs_detections && (img_h == 0 || img_w == 0) {
            return Err(OmniError::Invalid(format!(
                "ObjectAwareBranchScorer::score_branch: image_hw must be positive, got {image_hw:?}"
            )));
        }
        let inv_w = if img_w > 0 { 1.0 / (img_w as f64) } else { 0.0 };
        let inv_h = if img_h > 0 { 1.0 / (img_h as f64) } else { 0.0 };

        let mut total = 0.0f64;
        for obj in &self.compiled {
            match *obj {
                CompiledObjective::NeuralReward { weight } => {
                    if !reward.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "ObjectAwareBranchScorer::score_branch: non-finite neural reward ({reward})"
                        )));
                    }
                    total += weight * f64::from(reward);
                }
                CompiledObjective::Approach { actor_id, target_id, weight } => {
                    let Some((actor_idx, ax, ay)) = best_actor_center(detections, actor_id, inv_w, inv_h)
                    else {
                        continue;
                    };
                    let Some((_tx, _ty, dist)) = nearest_class_center(
                        detections, target_id, actor_idx, actor_id, ax, ay, inv_w, inv_h,
                    ) else {
                        continue;
                    };
                    let closeness = (1.0 - dist / std::f64::consts::SQRT_2).clamp(0.0, 1.0);
                    total += weight * closeness;
                }
                CompiledObjective::Avoid { actor_id, hazard_id, min_dist_norm, penalty_abs } => {
                    let Some((actor_idx, ax, ay)) = best_actor_center(detections, actor_id, inv_w, inv_h)
                    else {
                        continue;
                    };
                    for (idx, det) in detections.iter().enumerate() {
                        if det.class != hazard_id || (hazard_id == actor_id && idx == actor_idx) {
                            continue;
                        }
                        let Some((hx, hy)) = normalized_center(det, inv_w, inv_h) else {
                            continue;
                        };
                        let dx = ax - hx;
                        let dy = ay - hy;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist < min_dist_norm {
                            total += -penalty_abs * ((min_dist_norm - dist) / min_dist_norm);
                        }
                    }
                }
                CompiledObjective::AlignAxis { actor_id, target_id, axis, weight } => {
                    let Some((actor_idx, ax, ay)) = best_actor_center(detections, actor_id, inv_w, inv_h)
                    else {
                        continue;
                    };
                    let Some((tx, ty, _dist)) = nearest_class_center(
                        detections, target_id, actor_idx, actor_id, ax, ay, inv_w, inv_h,
                    ) else {
                        continue;
                    };
                    let delta = match axis {
                        OmniAxis::X => (ax - tx).abs(),
                        OmniAxis::Y => (ay - ty).abs(),
                    };
                    total += weight * (1.0 - delta).clamp(0.0, 1.0);
                }
                CompiledObjective::KeepVisible { class_id, bonus } => {
                    let visible = detections
                        .iter()
                        .any(|d| d.class == class_id && d.score.is_finite() && bbox_is_finite(&d.bbox));
                    if visible {
                        total += bonus;
                    }
                }
            }
        }

        if !total.is_finite() {
            return Err(OmniError::Invalid(format!(
                "ObjectAwareBranchScorer::score_branch: total score ({total}) overflowed to non-finite"
            )));
        }
        Ok(total)
    }

    /// Score all `B` branches in a batch in `f64`.
    pub fn score_batch(
        &self,
        branch_detections: Option<&[Vec<Detection>]>,
        image_hw: [usize; 2],
        rewards: &[f32],
    ) -> Result<Vec<f64>> {
        let b = rewards.len();
        if self.needs_detections {
            let dets = branch_detections.ok_or_else(|| {
                OmniError::Invalid(
                    "ObjectAwareBranchScorer::score_batch: object-centric objectives require branch_detections"
                        .into(),
                )
            })?;
            if dets.len() != b {
                return Err(OmniError::Invalid(format!(
                    "ObjectAwareBranchScorer::score_batch: branch_detections len ({}) != rewards len ({b})",
                    dets.len()
                )));
            }
            let mut out = Vec::with_capacity(b);
            for i in 0..b {
                out.push(self.score_branch(&dets[i], image_hw, rewards[i])?);
            }
            Ok(out)
        } else {
            let mut out = Vec::with_capacity(b);
            for &r in rewards {
                out.push(self.score_branch(&[], image_hw, r)?);
            }
            Ok(out)
        }
    }
}

fn resolve_class_id(
    name: &str,
    class_names: &[String],
    num_classes: usize,
    obj_idx: usize,
    field: &str,
) -> Result<u32> {
    if name.trim().is_empty() {
        return Err(OmniError::Invalid(format!(
            "ObjectAwareBranchScorer: objectives[{obj_idx}].{field} cannot be empty"
        )));
    }
    if !class_names.is_empty() {
        if let Some(pos) = class_names.iter().position(|n| n == name) {
            return Ok(pos as u32);
        }
        return Err(OmniError::Invalid(format!(
            "ObjectAwareBranchScorer: objectives[{obj_idx}].{field} `{name}` not found in class_names {class_names:?}"
        )));
    }
    if let Ok(id) = name.parse::<usize>()
        && id < num_classes
    {
        return Ok(id as u32);
    }
    Err(OmniError::Invalid(format!(
        "ObjectAwareBranchScorer: objectives[{obj_idx}].{field} `{name}` is invalid (model has empty class_names and num_classes={num_classes}; pass numeric index \"0\"..\"{}\", or configure OmniModelConfig::with_class_names)",
        num_classes - 1
    )))
}

#[inline]
fn bbox_is_finite(b: &folo_vision::boxes::Xyxy) -> bool {
    b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

#[inline]
fn normalized_center(det: &Detection, inv_w: f64, inv_h: f64) -> Option<(f64, f64)> {
    if !det.score.is_finite() || !bbox_is_finite(&det.bbox) {
        return None;
    }
    let cx = (0.5 * (f64::from(det.bbox.x1) + f64::from(det.bbox.x2)) * inv_w).clamp(0.0, 1.0);
    let cy = (0.5 * (f64::from(det.bbox.y1) + f64::from(det.bbox.y2)) * inv_h).clamp(0.0, 1.0);
    Some((cx, cy))
}

fn best_actor_center(
    detections: &[Detection],
    actor_id: u32,
    inv_w: f64,
    inv_h: f64,
) -> Option<(usize, f64, f64)> {
    let mut best: Option<(usize, f32, f64, f64)> = None;
    for (idx, det) in detections.iter().enumerate() {
        if det.class != actor_id {
            continue;
        }
        let Some((cx, cy)) = normalized_center(det, inv_w, inv_h) else {
            continue;
        };
        match best {
            Some((_, best_score, _, _)) if det.score <= best_score => {}
            _ => best = Some((idx, det.score, cx, cy)),
        }
    }
    best.map(|(idx, _, cx, cy)| (idx, cx, cy))
}

/// Find the nearest detection of `target_id` to `(ax, ay)` by Euclidean distance in normalized
/// `[0, 1]` frame coordinates (skipping `actor_idx` when `target_id == actor_id`).
#[allow(clippy::too_many_arguments)]
fn nearest_class_center(
    detections: &[Detection],
    target_id: u32,
    actor_idx: usize,
    actor_id: u32,
    ax: f64,
    ay: f64,
    inv_w: f64,
    inv_h: f64,
) -> Option<(f64, f64, f64)> {
    let mut nearest: Option<(f64, f64, f64)> = None;
    for (idx, det) in detections.iter().enumerate() {
        if det.class != target_id || (target_id == actor_id && idx == actor_idx) {
            continue;
        }
        let Some((tx, ty)) = normalized_center(det, inv_w, inv_h) else {
            continue;
        };
        let dx = ax - tx;
        let dy = ay - ty;
        let dist = (dx * dx + dy * dy).sqrt();
        match nearest {
            Some((_, _, best_d)) if dist >= best_d => {}
            _ => nearest = Some((tx, ty, dist)),
        }
    }
    nearest
}

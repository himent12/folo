//! Object-aware MPC branch scoring ([`ObjectAwareBranchScorer`]) evaluating
//! [`folo_api::OmniPlanObjective`] lists deterministically in `f64` over imagined detections and
//! predicted neural rewards.

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_vision::nms::Detection;

use crate::error::{OmniError, Result, bail_omni, ensure_omni};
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
        ensure_omni!(num_classes > 0, "ObjectAwareBranchScorer: num_classes must be >= 1");
        ensure_omni!(
            class_names.is_empty() || class_names.len() == num_classes,
            "ObjectAwareBranchScorer: class_names len ({}) != num_classes ({num_classes})",
            class_names.len()
        );

        let mut compiled = Vec::with_capacity(objectives.len());
        let (mut needs_detections, mut uses_neural_reward) = (false, false);
        let check_finite = |idx: usize, label: &str, v: f32| -> Result<f64> {
            ensure_omni!(
                v.is_finite(),
                "ObjectAwareBranchScorer: objectives[{idx}] {label} ({v}) must be finite"
            );
            Ok(f64::from(v))
        };
        let res = |name: &str, idx: usize, field: &str| {
            resolve_class_id(name, class_names, num_classes, idx, field)
        };

        for (idx, obj) in objectives.iter().enumerate() {
            match obj {
                OmniPlanObjective::NeuralReward { weight } => {
                    uses_neural_reward = true;
                    compiled.push(CompiledObjective::NeuralReward {
                        weight: check_finite(idx, "NeuralReward weight", *weight)?,
                    });
                }
                OmniPlanObjective::Approach { actor_class, target_class, weight } => {
                    needs_detections = true;
                    compiled.push(CompiledObjective::Approach {
                        actor_id: res(actor_class, idx, "actor_class")?,
                        target_id: res(target_class, idx, "target_class")?,
                        weight: check_finite(idx, "Approach weight", *weight)?,
                    });
                }
                OmniPlanObjective::Avoid { actor_class, hazard_class, min_dist_norm, penalty } => {
                    let min_dist_norm = check_finite(idx, "Avoid min_dist_norm", *min_dist_norm)?;
                    ensure_omni!(
                        min_dist_norm > 0.0,
                        "ObjectAwareBranchScorer: objectives[{idx}] Avoid min_dist_norm ({min_dist_norm}) must be > 0.0"
                    );
                    needs_detections = true;
                    compiled.push(CompiledObjective::Avoid {
                        actor_id: res(actor_class, idx, "actor_class")?,
                        hazard_id: res(hazard_class, idx, "hazard_class")?,
                        min_dist_norm,
                        penalty_abs: check_finite(idx, "Avoid penalty", *penalty)?.abs(),
                    });
                }
                OmniPlanObjective::AlignAxis { actor_class, target_class, axis, weight } => {
                    needs_detections = true;
                    compiled.push(CompiledObjective::AlignAxis {
                        actor_id: res(actor_class, idx, "actor_class")?,
                        target_id: res(target_class, idx, "target_class")?,
                        axis: *axis,
                        weight: check_finite(idx, "AlignAxis weight", *weight)?,
                    });
                }
                OmniPlanObjective::KeepVisible { class_name, bonus } => {
                    needs_detections = true;
                    compiled.push(CompiledObjective::KeepVisible {
                        class_id: res(class_name, idx, "class_name")?,
                        bonus: check_finite(idx, "KeepVisible bonus", *bonus)?,
                    });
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
        self.score_branch_with_reliability(detections, image_hw, reward, 1.0, false)
    }

    /// Score a single branch with risk-averse horizon reliability attenuation (`reliability` in
    /// `[0.0, 1.0]`) and optional detection-confidence weighting (`confidence_weighted`).
    ///
    /// Optimistic object rewards (`Approach`, `AlignAxis`, `KeepVisible`) are scaled by
    /// `reliability` (and by detection confidence when `confidence_weighted` is `true`), while
    /// `Avoid` hazard penalties and `NeuralReward` remain at full conservative strength.
    pub fn score_branch_with_reliability(
        &self,
        detections: &[Detection],
        image_hw: [usize; 2],
        reward: f32,
        reliability: f64,
        confidence_weighted: bool,
    ) -> Result<f64> {
        ensure_omni!(
            reliability.is_finite() && (0.0..=1.0).contains(&reliability),
            "ObjectAwareBranchScorer::score_branch_with_reliability: reliability ({reliability}) must be finite and in [0.0, 1.0]"
        );
        let [img_h, img_w] = image_hw;
        ensure_omni!(
            !self.needs_detections || (img_h > 0 && img_w > 0),
            "ObjectAwareBranchScorer::score_branch: image_hw must be positive, got {image_hw:?}"
        );
        let inv_w = if img_w > 0 { 1.0 / (img_w as f64) } else { 0.0 };
        let inv_h = if img_h > 0 { 1.0 / (img_h as f64) } else { 0.0 };

        let mut total = 0.0f64;
        for obj in &self.compiled {
            match *obj {
                CompiledObjective::NeuralReward { weight } => {
                    ensure_omni!(
                        reward.is_finite(),
                        "ObjectAwareBranchScorer::score_branch: non-finite neural reward ({reward})"
                    );
                    total += weight * f64::from(reward);
                }
                CompiledObjective::Approach { actor_id, target_id, weight } => {
                    let Some((actor_idx, ax, ay, actor_conf)) =
                        best_actor_center(detections, actor_id, inv_w, inv_h)
                    else {
                        continue;
                    };
                    let Some((_tx, _ty, dist, target_conf)) = nearest_class_center(
                        detections, target_id, actor_idx, actor_id, ax, ay, inv_w, inv_h,
                    ) else {
                        continue;
                    };
                    let closeness = (1.0 - dist / std::f64::consts::SQRT_2).clamp(0.0, 1.0);
                    let scale = if confidence_weighted {
                        reliability * actor_conf * target_conf
                    } else {
                        reliability
                    };
                    total += if scale == 1.0 { weight * closeness } else { weight * closeness * scale };
                }
                CompiledObjective::Avoid { actor_id, hazard_id, min_dist_norm, penalty_abs } => {
                    let Some((actor_idx, ax, ay, _actor_conf)) =
                        best_actor_center(detections, actor_id, inv_w, inv_h)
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
                    let Some((actor_idx, ax, ay, actor_conf)) =
                        best_actor_center(detections, actor_id, inv_w, inv_h)
                    else {
                        continue;
                    };
                    let Some((tx, ty, _dist, target_conf)) = nearest_class_center(
                        detections, target_id, actor_idx, actor_id, ax, ay, inv_w, inv_h,
                    ) else {
                        continue;
                    };
                    let delta = match axis {
                        OmniAxis::X => (ax - tx).abs(),
                        OmniAxis::Y => (ay - ty).abs(),
                    };
                    let align = (1.0 - delta).clamp(0.0, 1.0);
                    let scale = if confidence_weighted {
                        reliability * actor_conf * target_conf
                    } else {
                        reliability
                    };
                    total += if scale == 1.0 { weight * align } else { weight * align * scale };
                }
                CompiledObjective::KeepVisible { class_id, bonus } => {
                    let best_conf = detections
                        .iter()
                        .filter(|d| d.class == class_id && d.score.is_finite() && bbox_is_finite(&d.bbox))
                        .map(|d| f64::from(d.score).clamp(0.0, 1.0))
                        .fold(None, |acc: Option<f64>, s| Some(acc.map_or(s, |a| a.max(s))));
                    if let Some(conf) = best_conf {
                        let scale = if confidence_weighted { reliability * conf } else { reliability };
                        total += if scale == 1.0 { bonus } else { bonus * scale };
                    }
                }
            }
        }

        ensure_omni!(
            total.is_finite(),
            "ObjectAwareBranchScorer::score_branch: total score ({total}) overflowed to non-finite"
        );
        Ok(total)
    }

    /// Score all `B` branches in a batch in `f64`.
    pub fn score_batch(
        &self,
        branch_detections: Option<&[Vec<Detection>]>,
        image_hw: [usize; 2],
        rewards: &[f32],
    ) -> Result<Vec<f64>> {
        self.score_batch_with_reliability(branch_detections, image_hw, rewards, 1.0, false)
    }

    /// Score all `B` branches in a batch in `f64` with explicit horizon `reliability` attenuation
    /// and optional detection-confidence weighting (`confidence_weighted`).
    pub fn score_batch_with_reliability(
        &self,
        branch_detections: Option<&[Vec<Detection>]>,
        image_hw: [usize; 2],
        rewards: &[f32],
        reliability: f64,
        confidence_weighted: bool,
    ) -> Result<Vec<f64>> {
        let b = rewards.len();
        if self.needs_detections {
            let dets = branch_detections.ok_or_else(|| {
                OmniError::Invalid(
                    "ObjectAwareBranchScorer::score_batch: object-centric objectives require branch_detections"
                        .into(),
                )
            })?;
            ensure_omni!(
                dets.len() == b,
                "ObjectAwareBranchScorer::score_batch: branch_detections len ({}) != rewards len ({b})",
                dets.len()
            );
            (0..b)
                .map(|i| {
                    self.score_branch_with_reliability(
                        &dets[i],
                        image_hw,
                        rewards[i],
                        reliability,
                        confidence_weighted,
                    )
                })
                .collect()
        } else {
            rewards
                .iter()
                .map(|&r| {
                    self.score_branch_with_reliability(&[], image_hw, r, reliability, confidence_weighted)
                })
                .collect()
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
    ensure_omni!(
        !name.trim().is_empty(),
        "ObjectAwareBranchScorer: objectives[{obj_idx}].{field} cannot be empty"
    );
    if !class_names.is_empty() {
        return class_names.iter().position(|n| n == name).map(|pos| pos as u32).ok_or_else(|| {
            OmniError::Invalid(format!(
                "ObjectAwareBranchScorer: objectives[{obj_idx}].{field} `{name}` not found in class_names {class_names:?}"
            ))
        });
    }
    if let Ok(id) = name.parse::<usize>()
        && id < num_classes
    {
        return Ok(id as u32);
    }
    bail_omni!(
        "ObjectAwareBranchScorer: objectives[{obj_idx}].{field} `{name}` is invalid (model has empty class_names and num_classes={num_classes}; pass numeric index \"0\"..\"{}\", or configure OmniModelConfig::with_class_names)",
        num_classes - 1
    );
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
) -> Option<(usize, f64, f64, f64)> {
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
    best.map(|(idx, score, cx, cy)| (idx, cx, cy, f64::from(score).clamp(0.0, 1.0)))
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
) -> Option<(f64, f64, f64, f64)> {
    let mut nearest: Option<(f64, f64, f64, f64)> = None;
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
            Some((_, _, best_d, _)) if dist >= best_d => {}
            _ => nearest = Some((tx, ty, dist, f64::from(det.score).clamp(0.0, 1.0))),
        }
    }
    nearest
}

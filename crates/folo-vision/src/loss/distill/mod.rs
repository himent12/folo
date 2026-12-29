//! Dense distillation (docs/MODEL.md §8.9): student raw head outputs learn a frozen teacher's class
//! probabilities and DFL distributions, anchor by anchor.

mod adapters;
mod cross_kd;
mod cwd;
mod fused;
mod iou;
#[cfg(test)]
mod tests;
mod vfm;

use folo_core::{DType, Error, Result, Tensor, no_grad};
use serde::{Deserialize, Serialize};

use super::invalid;
use super::terms::sum_fixed_order;

pub use adapters::DistillAdapters;
pub use cross_kd::{
    cross_kd_loss, cross_kd_loss_fused, cross_kd_loss_fused_device, cross_kd_loss_fused_with_context,
    cross_kd_loss_with_context,
};
pub use cwd::cwd_loss;
pub use fused::{
    distill_loss_fused, distill_loss_fused_device, distill_loss_fused_with_context, fused_supported,
};
pub use iou::{iou_distill_loss, iou_distill_loss_with_inv_normaliser};
pub use vfm::{
    vfm_cosine_loss, vfm_p3_cosine_loss, vfm_p4_cosine_loss, vfm_p5_cosine_loss, vfm_relation_loss,
};

/// Default CWD spatial softmax temperature (`4.0`).
pub const DEFAULT_CWD_TEMPERATURE: f32 = 4.0;
/// Default VFM P5 cosine feature distillation gain (`1.0`) when `--vfm-dir` is enabled on the CLI.
pub const DEFAULT_VFM_GAIN: f32 = 1.0;

fn is_default_cwd_temperature(v: &f32) -> bool {
    *v == DEFAULT_CWD_TEMPERATURE
}

fn is_unscaled(v: &f32) -> bool {
    *v == 1.0
}

/// Schedule for reducing the distillation gains to [`DistillConfig::close_scale`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DistillAnneal {
    /// Keep full gains until the first closed-mosaic epoch.
    #[default]
    None,
    /// Follow a half cosine from epoch zero to mosaic closure or the final epoch.
    Cosine,
    /// Interpolate linearly over the same interval.
    Linear,
}

impl DistillAnneal {
    fn is_none(&self) -> bool {
        *self == Self::None
    }
}

/// `TrainConfig.distill` (docs/MODEL.md §8.9): teacher path/name and distillation loss settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DistillConfig {
    /// Teacher `.folo` weights file or published name.
    pub teacher: String,
    /// Opt-in per-teacher weights for multi-teacher ensembles (`None` = equal `1/M` weights; omitted from
    /// serialized JSON when `None`; must be finite, strictly positive, and match the resolved teacher count;
    /// docs/MODEL.md §8.9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_weights: Option<Vec<f32>>,
    /// `lambda_c`, weight of the class term `L_kc`.
    pub cls_gain: f32,
    /// `lambda_d`, weight of the DFL term `L_kd`.
    pub dfl_gain: f32,
    /// `T`, temperature of the DFL softmaxes (`> 0`).
    pub temperature: f32,
    /// BCKD focal disagreement exponent `γ` (`0.0` = legacy dense Bernoulli KL).
    #[serde(skip_serializing_if = "crate::is_zero_f32")]
    pub bckd_gamma: f32,
    /// Fraction of classification KD retained on TAL-unassigned anchors (0 through 1).
    #[serde(skip_serializing_if = "is_unscaled")]
    pub background_cls_scale: f32,
    /// GT-Verified DFL KD (`false` = legacy `max_c p_T` weighting).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub gt_verify: bool,
    /// Box + Cls CrossKD gain multiplier (`0.0` = disabled; requires a `folo2-*` teacher with a `folo-*` or
    /// `folo2-*` student; zero-adapter when head widths match, training-only `1×1` adapters otherwise;
    /// docs/MODEL.md §8.9, §11.1).
    #[serde(skip_serializing_if = "crate::is_zero_f32")]
    pub cross_kd_gain: f32,
    /// Channel-Wise Knowledge Distillation (CWD, Shu et al. ICCV 2021) gain on `[P3, P4, P5]` neck
    /// features (`0.0` = disabled; docs/MODEL.md §8.9).
    #[serde(skip_serializing_if = "crate::is_zero_f32")]
    pub cwd_gain: f32,
    /// Spatial softmax temperature `T` (`0.05..=100.0`, default `4.0`) for [`cwd_loss`].
    #[serde(skip_serializing_if = "is_default_cwd_temperature")]
    pub cwd_temperature: f32,
    /// Optional `.fvfm` Vision Foundation Model dense feature bank directory (or comma-separated list of
    /// directories sharing `(grid_h, grid_w, channels)`). May be used standalone without `teacher` or combined
    /// with a detector teacher.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vfm_dir: Option<String>,
    /// Precomputed VFM P5 (stride-32) cosine feature distillation gain (`0.0` = disabled; `0.0..=MAX_GAIN`).
    #[serde(skip_serializing_if = "crate::is_zero_f32")]
    pub vfm_gain: f32,
    /// Opt-in precomputed VFM P4 (stride-16) cosine feature distillation gain (`0.0` = disabled; `0.0..=MAX_GAIN`).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub vfm_p4_gain: f32,
    /// Stride-8 P3 cosine feature gain, zero disables the P3 warp and adapter.
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub vfm_p3_gain: f32,
    /// Patch cosine affinity gain on unprojected P5 features, zero disables relation distillation.
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub vfm_rel_gain: f32,
    /// Opt-in localization-quality IoU-head distillation gain (`0.0` = disabled; requires a FOLO v2
    /// student with `iou_head = true` and at least one teacher with `iou_head = true`; docs/MODEL.md §8.9).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub iou_gain: f32,
    /// Fraction of detector and VFM distillation to retain after mosaic closes (0 through 1).
    /// The default keeps all terms unchanged. Zero skips the teacher and adapter forwards.
    #[serde(skip_serializing_if = "is_unscaled")]
    pub close_scale: f32,
    /// How to approach [`Self::close_scale`] (default is a step at mosaic closure).
    #[serde(skip_serializing_if = "DistillAnneal::is_none")]
    pub anneal: DistillAnneal,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            teacher: String::new(),
            teacher_weights: None,
            cls_gain: 0.5,
            dfl_gain: 1.5,
            temperature: 4.0,
            bckd_gamma: 0.0,
            background_cls_scale: 1.0,
            gt_verify: false,
            cross_kd_gain: 0.0,
            cwd_gain: 0.0,
            cwd_temperature: DEFAULT_CWD_TEMPERATURE,
            vfm_dir: None,
            vfm_gain: 0.0,
            vfm_p4_gain: 0.0,
            vfm_p3_gain: 0.0,
            vfm_rel_gain: 0.0,
            iou_gain: 0.0,
            close_scale: 1.0,
            anneal: DistillAnneal::None,
        }
    }
}

/// Largest `cls_gain` and `dfl_gain` [`DistillConfig::validate`] accepts.
pub const MAX_GAIN: f32 = 1e6;
/// Temperatures [`DistillConfig::validate`] accepts.
pub const TEMPERATURE: std::ops::RangeInclusive<f32> = 0.05..=100.0;

impl DistillConfig {
    /// Scale every teacher loss once, keeping the checkpoint recipe unchanged.
    pub(crate) fn scaled(&self, factor: f32) -> Self {
        let mut d = self.clone();
        if factor != 1.0 {
            // CrossKD already multiplies the scaled class and DFL gains by cross_kd_gain.
            d.cls_gain *= factor;
            d.dfl_gain *= factor;
            d.cwd_gain *= factor;
            d.iou_gain *= factor;
            d.vfm_gain *= factor;
            d.vfm_p4_gain *= factor;
            d.vfm_p3_gain *= factor;
            d.vfm_rel_gain *= factor;
        }
        d
    }

    /// Default distillation settings for `teacher`.
    pub fn new(teacher: impl Into<String>) -> Self {
        Self { teacher: teacher.into(), ..Self::default() }
    }

    /// Standalone VFM P5 dense feature distillation settings (no detector teacher).
    pub fn new_vfm(vfm_dir: impl Into<String>, vfm_gain: f32) -> Self {
        Self { vfm_dir: Some(vfm_dir.into()), vfm_gain, ..Self::default() }
    }

    /// Standalone dual-scale P5 + P4 (or P4-only) VFM dense feature distillation settings (no detector teacher).
    pub fn new_vfm_dual(vfm_dir: impl Into<String>, vfm_gain: f32, vfm_p4_gain: f32) -> Self {
        Self { vfm_dir: Some(vfm_dir.into()), vfm_gain, vfm_p4_gain, ..Self::default() }
    }

    /// Whether a frozen detector teacher (or multi-teacher ensemble) is configured.
    pub fn has_teacher(&self) -> bool {
        !self.teacher.trim().is_empty()
    }

    /// Whether a non-empty VFM `.fvfm` bank directory spec is configured.
    pub fn has_vfm_dir(&self) -> bool {
        self.vfm_dir.as_deref().is_some_and(|s| !s.trim().is_empty())
    }

    /// Whether precomputed VFM P5 (stride-32) dense feature distillation is active.
    pub fn has_vfm_p5(&self) -> bool {
        self.vfm_gain > 0.0 && self.has_vfm_dir()
    }

    /// Whether precomputed VFM P4 (stride-16) dense feature distillation is active.
    pub fn has_vfm_p4(&self) -> bool {
        self.vfm_p4_gain > 0.0 && self.has_vfm_dir()
    }

    /// Whether stride-8 P3 cosine distillation is active.
    pub fn has_vfm_p3(&self) -> bool {
        self.vfm_p3_gain > 0.0 && self.has_vfm_dir()
    }

    /// Whether patch affinity distillation on raw P5 features is active.
    pub fn has_vfm_rel(&self) -> bool {
        self.vfm_rel_gain > 0.0 && self.has_vfm_dir()
    }

    pub(crate) fn vfm_gains(&self) -> [(&'static str, f32); 4] {
        [
            ("vfm_gain", self.vfm_gain),
            ("vfm_p4_gain", self.vfm_p4_gain),
            ("vfm_p3_gain", self.vfm_p3_gain),
            ("vfm_rel_gain", self.vfm_rel_gain),
        ]
    }

    /// Whether any VFM term is active.
    pub fn has_vfm(&self) -> bool {
        self.has_vfm_dir() && self.vfm_gains().iter().any(|&(_, gain)| gain > 0.0)
    }

    /// Whether at least one distillation term (detector teacher or VFM) is active.
    pub fn has_any_active_term(&self) -> bool {
        self.has_teacher() || self.has_vfm()
    }

    /// Whether the teacher loss needs the student's one-to-many assignment.
    pub(crate) fn needs_assignment(&self) -> bool {
        self.bckd_gamma > 0.0 || self.gt_verify || self.background_cls_scale != 1.0
    }

    /// Validate distillation settings.
    pub fn validate(&self) -> std::result::Result<(), String> {
        for (name, v, lo, hi, fmt_range) in [
            ("distill.cls_gain", self.cls_gain, 0.0, MAX_GAIN, None),
            ("distill.dfl_gain", self.dfl_gain, 0.0, MAX_GAIN, None),
            ("distill.cross_kd_gain", self.cross_kd_gain, 0.0, MAX_GAIN, None),
            ("distill.cwd_gain", self.cwd_gain, 0.0, MAX_GAIN, None),
            ("distill.iou_gain", self.iou_gain, 0.0, MAX_GAIN, None),
            ("distill.background_cls_scale", self.background_cls_scale, 0.0, 1.0, None),
            ("distill.close_scale", self.close_scale, 0.0, 1.0, None),
            ("distill.temperature", self.temperature, *TEMPERATURE.start(), *TEMPERATURE.end(), None),
            ("distill.cwd_temperature", self.cwd_temperature, *TEMPERATURE.start(), *TEMPERATURE.end(), None),
            ("distill.bckd_gamma", self.bckd_gamma, 0.0, 5.0, Some("in 0..=5")),
        ] {
            if !(lo..=hi).contains(&v) {
                return Err(match fmt_range {
                    Some(r) => format!("{name} must be {r}, got {v}"),
                    None => format!("{name} must be a number from {lo} to {hi}, got {v}"),
                });
            }
        }
        if self.vfm_dir.as_deref().is_some_and(|d| d.trim().is_empty()) {
            return Err("distill.vfm_dir must not be empty".into());
        }
        for (name, gain) in self.vfm_gains() {
            if !(0.0..=MAX_GAIN).contains(&gain) {
                return Err(format!("distill.{name} must be a number from 0 to {MAX_GAIN}, got {gain}"));
            }
            if gain > 0.0 && !self.has_vfm_dir() {
                return Err(format!("distill.{name} > 0 requires distill.vfm_dir to be set"));
            }
        }
        if !self.has_any_active_term() {
            return Err(
                "distill.teacher must name a .folo weights file or published weights (or set distill.vfm_dir with a positive VFM gain)"
                    .into(),
            );
        }
        if !self.has_teacher() {
            for (desc, on) in [
                ("distill.background_cls_scale != 1", self.background_cls_scale != 1.0),
                ("distill.cwd_gain > 0", self.cwd_gain > 0.0),
                ("distill.cross_kd_gain > 0", self.cross_kd_gain > 0.0),
                ("distill.iou_gain > 0", self.iou_gain > 0.0),
                ("distill.teacher_weights", self.teacher_weights.is_some()),
            ] {
                if on {
                    return Err(format!("{desc} requires distill.teacher to be set"));
                }
            }
        }
        if let Some(ws) = &self.teacher_weights {
            normalize_weights(ws)?;
        }
        Ok(())
    }

    /// Resolve normalized per-teacher ensemble weights summing to `1.0` for `count >= 1` teachers.
    ///
    /// Returns uniform `1.0 / count` weights when `teacher_weights` is `None`. When `Some`, verifies
    /// non-empty weights matching `count`, finite strictly positive entries, and normal (`>= f32::MIN_POSITIVE`)
    /// `f64`-normalized `f32` weights.
    pub fn normalized_teacher_weights(&self, count: usize) -> crate::error::Result<Vec<f32>> {
        if count == 0 {
            return Err(crate::error::Error::Config(
                "distill teacher count must be at least 1, got 0".into(),
            ));
        }
        let Some(ws) = &self.teacher_weights else {
            return Ok(vec![1.0 / count as f32; count]);
        };
        if ws.is_empty() {
            return Err(crate::error::Error::Config("distill.teacher_weights must not be empty".into()));
        }
        config_error_if!(
            ws.len() != count,
            "distill.teacher_weights has {} weight(s), expected {count} to match distill.teacher",
            ws.len()
        );
        normalize_weights(ws).map_err(crate::error::Error::Config)
    }
}

fn normalize_weights(ws: &[f32]) -> std::result::Result<Vec<f32>, String> {
    if ws.is_empty() {
        return Err("distill.teacher_weights must not be empty".into());
    }
    let mut sum = 0.0f64;
    for (i, &w) in ws.iter().enumerate() {
        if !(w.is_finite() && w > 0.0) {
            return Err(format!("distill.teacher_weights[{i}] must be a finite number > 0, got {w}"));
        }
        sum += f64::from(w);
    }
    if !(sum.is_finite() && sum > 0.0) {
        return Err(format!("distill.teacher_weights sum must be finite and > 0, got {sum}"));
    }
    let mut out = Vec::with_capacity(ws.len());
    for (i, &w) in ws.iter().enumerate() {
        let norm = (f64::from(w) / sum) as f32;
        if !(norm.is_normal() && norm > 0.0) {
            return Err(format!(
                "distill.teacher_weights[{i}] ({w}) underflows after normalization (sum {sum}); reduce the ratio between teacher weights"
            ));
        }
        out.push(norm);
    }
    Ok(out)
}

/// Teacher probabilities of one forward (built under `no_grad`, `F32`).
#[derive(Clone, Debug)]
pub struct TeacherView {
    /// `sigmoid(cls_raw_T)`, `[B, nc, A]`.
    pub cls_prob: Tensor,
    /// `softmax(box_raw_T / T)`, `[B, 4, reg_max, A]`.
    pub box_prob: Tensor,
}

impl TeacherView {
    /// Build a [`TeacherView`] from raw teacher outputs at `temperature`.
    pub fn new(box_raw: &Tensor, cls_raw: &Tensor, reg_max: usize, temperature: f32) -> Result<Self> {
        let _g = no_grad();
        let (b, ch, a) = box_raw.dims3()?;
        loss_error_if!(
            reg_max == 0 || ch != 4 * reg_max,
            "teacher box_raw {} is not [B, 4 · {reg_max}, A]",
            box_raw.shape()
        );
        let z = box_raw.to_dtype(DType::F32)?.reshape([b, 4, reg_max, a])?;
        let z = if temperature == 1.0 { z } else { z.div_scalar(temperature)? };
        Ok(Self { cls_prob: cls_raw.to_dtype(DType::F32)?.sigmoid()?, box_prob: z.softmax(2)? })
    }
}

/// Constants of [`distill_loss`] for one batch, built from a [`TeacherView`].
#[derive(Clone, Debug)]
pub struct DistillTargets {
    /// `p~`, `[B, nc, A]`.
    pub cls_prob: Tensor,
    /// Per-element Bernoulli entropy `H(p~)`, `[B, nc, A]`.
    pub cls_entropy: Tensor,
    /// `ln s~`, `[B, 4, reg_max, A]`.
    pub box_log_prob: Tensor,
    /// `q_a · s~`, `[B, 4, reg_max, A]`.
    pub box_weight: Tensor,
    /// Unweighted `s~`, `[B, 4, reg_max, A]`.
    pub box_prob: Tensor,
}

/// Reject tensors outside the two supported floating-point dtypes.
pub(super) fn check_f32_or_f16(op: &'static str, t: &Tensor) -> Result<()> {
    match t.dtype() {
        DType::F32 | DType::F16 => Ok(()),
        got => Err(folo_core::Error::DTypeMismatch { op, expected: DType::F32, got }),
    }
}

/// Return the input in a floating-point format supported by distillation.
pub(super) fn as_f32_or_f16(op: &'static str, t: &Tensor) -> Result<Tensor> {
    match t.dtype() {
        DType::F32 => Ok(t.clone()),
        DType::F16 => t.to_dtype(DType::F32),
        got => Err(folo_core::Error::DTypeMismatch { op, expected: DType::F32, got }),
    }
}

/// Check the device, dtype and scalar shape of the inverse normalizer.
pub(super) fn check_inv_normaliser(
    op: &'static str,
    dev: folo_core::Device,
    inv_normaliser: &Tensor,
) -> Result<()> {
    if inv_normaliser.device() != dev {
        return Err(folo_core::Error::DeviceMismatch { op, lhs: dev, rhs: inv_normaliser.device() });
    }
    if inv_normaliser.dtype() != DType::F32 {
        return Err(folo_core::Error::DTypeMismatch {
            op,
            expected: DType::F32,
            got: inv_normaliser.dtype(),
        });
    }
    loss_error_if!(
        !inv_normaliser.dims().is_empty(),
        "{op}: inv_normaliser {:?} must be a rank-0 scalar",
        inv_normaliser.dims()
    );
    Ok(())
}

/// Compute the per-element Bernoulli entropy in nats, including the endpoints.
pub(super) fn bernoulli_entropy(p: &Tensor) -> Result<Tensor> {
    let tiny = f32::MIN_POSITIVE;
    let xlogx = |t: &Tensor| t.mul(&t.clamp(tiny, f32::MAX)?.log()?);
    xlogx(p)?.add(&xlogx(&p.rsub_scalar(1.0)?)?)?.neg()
}

impl DistillTargets {
    /// Build distillation targets from `view`.
    pub fn new(view: &TeacherView) -> Result<Self> {
        let _g = no_grad();
        let (p, s) = (&view.cls_prob, &view.box_prob);
        let (b, _, a) = p.dims3()?;
        let cls_entropy = bernoulli_entropy(p)?;
        let q = p.max(1, false)?.reshape([b, 1, 1, a])?;
        Ok(Self {
            cls_prob: p.clone(),
            cls_entropy,
            box_log_prob: s.clamp(f32::MIN_POSITIVE, f32::MAX)?.log()?,
            box_weight: s.mul(&q)?,
            box_prob: s.clone(),
        })
    }
}

/// Positive-only GT-verified DFL KD anchor weights `[B, 1, 1, A]` on the host (matching GPU `kd_gt_verify.wgsl`).
pub fn gt_verify_weights_cpu(
    student_box: &Tensor,
    teacher_box: &Tensor,
    anchors: &crate::decode::Anchors,
    asg: &super::BatchAssignment,
    reg_max: usize,
) -> Result<Tensor> {
    let _g = no_grad();
    let (b, _, a) = student_box.dims3()?;
    let (sb, tb) = (
        student_box.to_dtype(DType::F32)?.to_vec::<f32>()?,
        teacher_box.to_dtype(DType::F32)?.to_vec::<f32>()?,
    );
    let mut weights = vec![0.0f32; b * a];
    let decode_one = |raw: &[f32], img: usize, anc: usize| {
        let base = img * 4 * reg_max * a + anc;
        let d = std::array::from_fn(|side| {
            let m =
                (0..reg_max).map(|k| raw[base + (side * reg_max + k) * a]).fold(f32::NEG_INFINITY, f32::max);
            let (z, e) = (0..reg_max).fold((0.0f32, 0.0f32), |(z, e), k| {
                let p = (raw[base + (side * reg_max + k) * a] - m).exp();
                (z + p, e + p * k as f32)
            });
            e / z
        });
        crate::decode::dist2bbox(d, anchors.points[anc])
    };
    for k in 0..asg.num_fg() {
        if asg.score[k] <= 0.0 {
            continue;
        }
        let (img, anc) = (asg.image[k] as usize, asg.anchor[k] as usize);
        let inv = 1.0 / anchors.strides[anc];
        let gt = asg.target[k].scale(inv, inv);
        let (iou_s, iou_t) = (
            crate::assign::iou_plain(&decode_one(&sb, img, anc), &gt),
            crate::assign::iou_plain(&decode_one(&tb, img, anc), &gt),
        );
        if iou_t > iou_s + 0.02 && iou_t > 0.50 {
            weights[img * a + anc] = iou_t - iou_s;
        }
    }
    Tensor::from_vec(weights, [b, 1, 1, a])?.to_device(student_box.device())
}

/// The result of [`distill_loss`].
#[derive(Clone, Debug)]
pub struct DistillLoss {
    /// `B · (cls_gain · L_kc + dfl_gain · L_kd)`, rank 0.
    pub total: Tensor,
    /// `cls_gain · L_kc`, without `B`.
    pub cls: f32,
    /// `dfl_gain · L_kd`, without `B`.
    pub dfl: f32,
}

impl DistillLoss {
    /// Whether both reported terms are finite.
    pub fn is_finite(&self) -> bool {
        self.cls.is_finite() && self.dfl.is_finite()
    }
}

// Broadcast over classes. TAL membership is independent of the assigned class and soft score.
fn background_cls_weights(
    scale: f32,
    assignment: Option<&super::BatchAssignment>,
    (b, nc, a): (usize, usize, usize),
) -> Result<Tensor> {
    loss_error_if!(!(0.0..=1.0).contains(&scale), "distill.background_cls_scale must be in 0..=1");
    let asg = assignment
        .ok_or_else(|| invalid("distill.background_cls_scale requires the supervised assignment"))?;
    let n = asg.num_fg();
    loss_error_if!(
        (asg.batch, asg.num_classes, asg.num_anchors) != (b, nc, a)
            || [asg.image.len(), asg.label.len(), asg.score.len(), asg.target.len()] != [n; 4],
        "distill.background_cls_scale requires a matching assignment for B={b}, nc={nc}, A={a}"
    );
    let mut weights = vec![scale; b * a];
    for k in 0..n {
        let (img, anc, label) = (asg.image[k] as usize, asg.anchor[k] as usize, asg.label[k] as usize);
        loss_error_if!(img >= b || anc >= a || label >= nc, "assignment entry {k} out of range");
        let cell = &mut weights[img * a + anc];
        loss_error_if!(*cell == 1.0, "duplicate assignment for image {img}, anchor {anc}");
        loss_error_if!(
            !asg.score[k].is_finite() || asg.score[k] < 0.0,
            "invalid assignment score at entry {k}"
        );
        *cell = 1.0;
    }
    Tensor::from_vec(weights, [b, 1, a])
}

/// Distillation loss of docs/MODEL.md §8.9 for student raw outputs and teacher targets.
/// Use [`distill_loss_with_context`] when `background_cls_scale != 1` or `gt_verify` is enabled.
pub fn distill_loss(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    targets: &DistillTargets,
    target_score_sum: f32,
    cfg: &DistillConfig,
) -> Result<DistillLoss> {
    distill_loss_with_context(box_raw, cls_raw, targets, target_score_sum, cfg, None, None)
}

/// [`distill_loss`] with supervised context. Background scaling requires `gt_asg`, and GT-verified
/// DFL requires `anchor_ver_w`. Only positive `bckd_gamma` permits clamping class targets.
pub fn distill_loss_with_context(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    targets: &DistillTargets,
    target_score_sum: f32,
    cfg: &DistillConfig,
    gt_asg: Option<&super::BatchAssignment>,
    anchor_ver_w: Option<&Tensor>,
) -> Result<DistillLoss> {
    for t in [box_raw, cls_raw] {
        if t.dtype() != DType::F32 {
            return Err(Error::DTypeMismatch { op: "distill_loss", expected: DType::F32, got: t.dtype() });
        }
    }
    let ((b, nc, a), (b2, ch, a2)) = (cls_raw.dims3()?, box_raw.dims3()?);
    let r = ch / 4;
    loss_error_if!(
        (b2, a2) != (b, a)
            || ch != 4 * r
            || targets.cls_prob.dims() != [b, nc, a]
            || targets.cls_entropy.dims() != [b, nc, a]
            || targets.box_weight.dims() != [b, 4, r, a]
            || targets.box_log_prob.dims() != [b, 4, r, a],
        "student box_raw {} and cls_raw {} do not match teacher targets {} and {}",
        box_raw.shape(),
        cls_raw.shape(),
        targets.box_weight.shape(),
        targets.cls_prob.shape()
    );
    let (n, temp) = (target_score_sum.max(1.0), cfg.temperature);
    let cls_weights = (cfg.background_cls_scale != 1.0)
        .then(|| background_cls_weights(cfg.background_cls_scale, gt_asg, (b, nc, a)))
        .transpose()?;
    let (cls_prob, cls_entropy) = if cfg.bckd_gamma > 0.0
        && let Some(asg) = gt_asg
        && asg.num_fg() > 0
    {
        let _g = no_grad();
        let (mut p, mut h) = (targets.cls_prob.to_vec::<f32>()?, targets.cls_entropy.to_vec::<f32>()?);
        for k in 0..asg.num_fg() {
            let idx = (asg.image[k] as usize * nc + asg.label[k] as usize) * a + asg.anchor[k] as usize;
            let t_gt = asg.score[k];
            if t_gt > p[idx] {
                p[idx] = t_gt;
                let q = 1.0 - t_gt;
                h[idx] =
                    if t_gt > 1e-7 && t_gt < 1.0 - 1e-7 { -(t_gt * t_gt.ln() + q * q.ln()) } else { 0.0 };
            }
        }
        let dev = cls_raw.device();
        (Tensor::from_vec(p, [b, nc, a])?.to_device(dev)?, Tensor::from_vec(h, [b, nc, a])?.to_device(dev)?)
    } else {
        (targets.cls_prob.clone(), targets.cls_entropy.clone())
    };

    let mut elem_c = cls_raw.softplus()?.sub(&cls_raw.mul(&cls_prob)?)?.sub(&cls_entropy)?;
    if cfg.bckd_gamma > 0.0 {
        let w = {
            let _g = no_grad();
            cls_raw.sigmoid()?.sub(&cls_prob)?.abs()?.powf(cfg.bckd_gamma)?
        };
        elem_c = elem_c.mul(&w)?;
    }
    if let Some(weights) = cls_weights {
        elem_c = elem_c.mul(&weights.to_device(cls_raw.device())?)?;
    }
    let l_kc = sum_fixed_order(&elem_c.sum(2, false)?)?.mul_scalar(cfg.cls_gain / n)?;

    let z = box_raw.reshape([b, 4, r, a])?;
    let z = if temp == 1.0 { z } else { z.div_scalar(temp)? };
    let bw = match anchor_ver_w {
        Some(vw) => targets.box_prob.mul(vw)?,
        None if cfg.gt_verify => return Err(invalid("distill_loss: cfg.gt_verify requires anchor_ver_w")),
        None => targets.box_weight.clone(),
    };
    let elem_d = targets.box_log_prob.sub(&z.log_softmax(2)?)?.mul(&bw)?;
    let l_kd = sum_fixed_order(&elem_d.sum(3, false)?)?.mul_scalar(cfg.dfl_gain * temp * temp / (4.0 * n))?;

    let v = Tensor::stack(&[l_kc.detach(), l_kd.detach()], 0)?.to_vec::<f32>()?;
    Ok(DistillLoss { total: l_kc.add(&l_kd)?.mul_scalar(b as f32)?, cls: v[0], dfl: v[1] })
}

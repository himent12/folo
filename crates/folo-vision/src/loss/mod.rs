//! Detection loss of `docs/MODEL.md` §7: detached host/GPU task-aligned assignment ([`assign_batch`],
//! [`assign_batch_device`]), differentiable BCE/MAL/VFL/QFL, CIoU/Inner-CIoU/WIoU-v3/R-PIoU/S-AEIoU/NWD,
//! and DFL/OT-DFL/CRPS-DFL terms ([`loss_with_assignment`], [`detection_loss`], [`dual_loss`], [`step_loss`]),
//! plus opt-in distillation ([`distill`]).

macro_rules! loss_error_if {
    ($condition:expr, $($message:tt)+) => {
        if $condition {
            return Err($crate::loss::invalid(format!($($message)+)));
        }
    };
}

pub(crate) mod assignment;
mod device;
pub mod distill;
mod terms;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_class_weights;
#[cfg(test)]
mod tests_math;

pub use assignment::assign_batch;
pub use device::assign_batch_device;
// Omni encodes several heads before a single readback.
#[doc(hidden)]
pub use device::{assignment_from_device_slices, device_loss_settings, with_device_targets};
pub(crate) use device::{decode_device_loss_values, encode_detection_loss_device, loss_head_inputs};
pub use distill::{
    DEFAULT_VFM_GAIN, DistillAdapters, DistillAnneal, DistillConfig, DistillLoss, DistillTargets,
    TeacherView, cwd_loss, distill_loss, distill_loss_with_context, gt_verify_weights_cpu, iou_distill_loss,
    vfm_cosine_loss, vfm_p3_cosine_loss, vfm_p4_cosine_loss, vfm_p5_cosine_loss, vfm_relation_loss,
};
pub(crate) use terms::cls_loss_sum;
pub use terms::{
    GOLSD_MAX_TEMP, ciou, go_lsd_loss, go_lsd_loss_for_assignment, inner_ciou_loss, loss_with_assignment,
    nwd_loss, rpiou_loss, saeiou_loss, wiou_v3_loss,
};

use crate::assign::TalConfig;
use crate::boxes::Xyxy;
use crate::decode::Anchors;
use folo_core::{DType, Error, Result, Tensor};
use serde::{Deserialize, Serialize};

const OP: &str = "detection_loss";

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: OP, msg: msg.into() }
}

/// Return a graph-connected `F32` scalar zero on `inputs[0].device()` whose backward produces
/// matching-shape/dtype zeros for every input (avoiding NaN/Inf poisoning on disabled losses).
pub(crate) fn zero_connected<const N: usize>(op: &'static str, inputs: &[&Tensor; N]) -> Result<Tensor> {
    let dev = inputs[0].device();
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    let specs = inputs.map(|t| (t.shape().clone(), t.dtype()));
    Tensor::custom_op(op, inputs, out, move |_| {
        specs.iter().map(|(s, dt)| Ok(Some(Tensor::zeros_with(s, *dt, dev)?))).collect()
    })
}

/// Which classification loss [`detection_loss`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClsLossKind {
    /// Standard BCE-with-logits (or MAL when `mal_gamma > 0`, default).
    #[default]
    Bce,
    /// Varifocal Loss (Zhang et al. 2021).
    Vfl,
    /// Quality Focal Loss (Li et al. 2020).
    Qfl,
}

/// Which box regression geometry loss [`detection_loss`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxLossKind {
    /// Complete IoU (default, `docs/MODEL.md` §7.2).
    #[default]
    Ciou,
    /// Rational-Focal Edge-Decoupled IoU (`R-PIoU`).
    Rpiou,
    /// Scale-normalized Algebraic Edge IoU (`S-AEIoU`).
    Saeiou,
    /// Inner-CIoU (Zhang et al. 2023).
    InnerCiou,
    /// Wise-IoU v3 (Tong et al. 2023 §III-B).
    WiouV3,
}

/// Loss hyper-parameters. Defaults are `docs/MODEL.md` §7.4's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LossConfig {
    /// Weight of the box regression term.
    pub box_gain: f32,
    /// Weight of the classification term.
    pub cls_gain: f32,
    /// Weight of the distribution focal loss.
    pub dfl_gain: f32,
    /// DFL bins per side (the head's `reg_max`).
    pub reg_max: usize,
    /// Assigner settings.
    pub tal: TalConfig,
    /// Matchability-Aware Loss (MAL) background focal exponent (`0.0` = plain BCE).
    pub mal_gamma: f32,
    /// Classification loss family.
    pub cls_loss: ClsLossKind,
    /// Negative weight `α > 0` for [`ClsLossKind::Vfl`].
    pub vfl_alpha: f32,
    /// Negative focal exponent `γ >= 0` for [`ClsLossKind::Vfl`].
    pub vfl_gamma: f32,
    /// Focal exponent `β` (`0` or `>= 1`) for [`ClsLossKind::Qfl`].
    pub qfl_beta: f32,
    /// Scale-adaptive NWD blending weight `λ₀` in `[0, 1]` for the box loss.
    pub nwd_weight: f32,
    /// Box regression geometry loss.
    pub box_loss: BoxLossKind,
    /// Auxiliary box scale ratio `r` in `[0.5, 1.5]` for [`BoxLossKind::InnerCiou`].
    pub inner_ratio: f32,
    /// Non-monotonic focusing base `α > 1` for [`BoxLossKind::WiouV3`].
    pub wiou_alpha: f32,
    /// Non-monotonic focusing pivot `δ > 0` for [`BoxLossKind::WiouV3`].
    pub wiou_delta: f32,
    /// EMA momentum `m` in `[0, 1]` for [`BoxLossKind::WiouV3`] running `L_IoU` mean.
    pub wiou_momentum: f32,
    /// High-IoU focusing slope `β` in `[0, 1]` for `R-PIoU` and `S-AEIoU`.
    pub rpiou_beta: f32,
    /// Edge-penalty sharpness `κ > 0` for `R-PIoU` and `S-AEIoU`.
    pub rpiou_kappa: f32,
    /// Grid-unit GT-size floor `δ₀ > 0` for `R-PIoU` and `S-AEIoU`.
    pub rpiou_delta: f32,
    /// Weight `λ_ot >= 0` of the 1D optimal-transport cumulative tail-barrier term added to DFL.
    pub dfl_ot_weight: f32,
    /// Weight `λ_crps >= 0` of the closed-form 1D excess CRPS term added to DFL.
    pub dfl_crps_weight: f32,
    /// Weight `λ_golsd >= 0` of GO-LSD self-distillation from final Looped-FDR logits to earlier loops (`0.0` = off).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub golsd_weight: f32,
    /// Distillation temperature `T` in `(0, GOLSD_MAX_TEMP]` for GO-LSD KL divergence (default `2.0`).
    #[serde(default = "default_golsd_temp", skip_serializing_if = "is_default_golsd_temp")]
    pub golsd_temp: f32,
    /// Exponent `γ` in `[0, 10]` for soft-weighted pseudo-label training (`w_g = score_g^γ`; `0.0` = disabled).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub pseudo_weight_gamma: f32,
    /// Confidence threshold `τ` in `[0, 1)` below which soft-scored pseudo-boxes (`score < τ`) are masked as
    /// uncertain classification ignore regions instead of positive targets or background negatives (`0.0` = off).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub pseudo_ignore_below: f32,
}

fn default_golsd_temp() -> f32 {
    2.0
}

fn is_default_golsd_temp(v: &f32) -> bool {
    *v == default_golsd_temp()
}

impl Default for LossConfig {
    fn default() -> Self {
        Self {
            box_gain: 7.5,
            cls_gain: 0.5,
            dfl_gain: 1.5,
            reg_max: 16,
            tal: TalConfig::default(),
            mal_gamma: 0.0,
            cls_loss: ClsLossKind::Bce,
            vfl_alpha: 0.75,
            vfl_gamma: 2.0,
            qfl_beta: 2.0,
            nwd_weight: 0.0,
            box_loss: BoxLossKind::Ciou,
            inner_ratio: 0.7,
            wiou_alpha: 1.9,
            wiou_delta: 3.0,
            wiou_momentum: 0.01,
            rpiou_beta: 0.5,
            rpiou_kappa: 2.0,
            rpiou_delta: 0.5,
            dfl_ot_weight: 0.0,
            dfl_crps_weight: 0.0,
            golsd_weight: 0.0,
            golsd_temp: 2.0,
            pseudo_weight_gamma: 0.0,
            pseudo_ignore_below: 0.0,
        }
    }
}

impl LossConfig {
    /// The one-to-one branch's loss (MODEL.md §6.6).
    pub fn o2o() -> Self {
        Self { tal: TalConfig::o2o(), ..Self::default() }
    }

    /// The one-to-one branch's loss of a run with this config.
    pub fn o2o_branch(&self, keeps_tal: bool) -> Self {
        Self { tal: if keeps_tal { self.tal.one_to_one() } else { TalConfig::o2o() }, ..*self }
    }

    /// Whether this classification loss applies `p^γ` focal negative down-weighting and needs the focal bias prior.
    pub fn uses_focal_bias_prior(&self) -> bool {
        match self.cls_loss {
            ClsLossKind::Bce => self.mal_gamma > 0.0,
            ClsLossKind::Vfl => self.vfl_gamma > 0.0,
            ClsLossKind::Qfl => self.qfl_beta > 0.0,
        }
    }

    /// Validate all loss hyper-parameters (shared by [`detection_loss`] and `TrainConfig::validate`).
    pub fn validate_params(&self) -> std::result::Result<(), String> {
        if self.cls_loss != ClsLossKind::Bce && self.mal_gamma != 0.0 {
            return Err(format!(
                "loss.mal_gamma ({}) applies only to ClsLossKind::Bce, got {:?}",
                self.mal_gamma, self.cls_loss
            ));
        }
        let checks = [
            ("mal_gamma", self.mal_gamma, (0.0..=5.0).contains(&self.mal_gamma)),
            ("rpiou_beta", self.rpiou_beta, (0.0..=1.0).contains(&self.rpiou_beta)),
            ("rpiou_kappa", self.rpiou_kappa, self.rpiou_kappa > 0.0),
            ("rpiou_delta", self.rpiou_delta, self.rpiou_delta > 0.0),
            ("dfl_ot_weight", self.dfl_ot_weight, self.dfl_ot_weight >= 0.0),
            ("dfl_crps_weight", self.dfl_crps_weight, self.dfl_crps_weight >= 0.0),
            ("vfl_alpha", self.vfl_alpha, self.vfl_alpha > 0.0),
            ("vfl_gamma", self.vfl_gamma, self.vfl_gamma >= 0.0),
            ("qfl_beta", self.qfl_beta, self.qfl_beta == 0.0 || self.qfl_beta >= 1.0),
            ("inner_ratio", self.inner_ratio, (0.5..=1.5).contains(&self.inner_ratio)),
            ("wiou_alpha", self.wiou_alpha, self.wiou_alpha > 1.0),
            ("wiou_delta", self.wiou_delta, self.wiou_delta > 0.0),
            ("wiou_momentum", self.wiou_momentum, (0.0..=1.0).contains(&self.wiou_momentum)),
            ("nwd_weight", self.nwd_weight, (0.0..=1.0).contains(&self.nwd_weight)),
            ("tal.nwd_weight", self.tal.nwd_weight, (0.0..=1.0).contains(&self.tal.nwd_weight)),
            ("tal.stal_min_px", self.tal.stal_min_px, self.tal.stal_min_px >= 0.0),
            ("golsd_weight", self.golsd_weight, self.golsd_weight >= 0.0),
            ("golsd_temp", self.golsd_temp, terms::is_valid_golsd_temp(self.golsd_temp)),
            (
                "pseudo_weight_gamma",
                self.pseudo_weight_gamma,
                (0.0..=10.0).contains(&self.pseudo_weight_gamma),
            ),
            ("pseudo_ignore_below", self.pseudo_ignore_below, (0.0..1.0).contains(&self.pseudo_ignore_below)),
        ];
        for (name, v, ok) in checks {
            if !(v.is_finite() && ok) {
                return Err(format!("loss.{name} out of range, got {v}"));
            }
        }
        Ok(())
    }
}

/// The weight `w_m` of the one-to-many loss after `completed` epochs of a run of `epochs` (MODEL.md §6.6).
pub fn o2m_weight(completed: u32, epochs: u32) -> f32 {
    let d = epochs.saturating_sub(1).max(1) as f64;
    ((1.0 - completed as f64 / d).max(0.0) * 0.7 + 0.1) as f32
}

/// Dual-assignment loss of a `head = "o2o"` model (MODEL.md §6.6): `L = w_m · L_o2m + (1 − w_m) · L_o2o`.
pub fn dual_loss(o2m: &LossOutput, o2o: &LossOutput, w_m: f32) -> Result<LossOutput> {
    let w_o = 1.0 - w_m;
    let mix = |a: f32, b: f32| w_m * a + w_o * b;
    let (m, o) = (&o2m.items, &o2o.items);
    Ok(LossOutput {
        total: o2m.total.mul_scalar(w_m)?.add(&o2o.total.mul_scalar(w_o)?)?,
        total_value: mix(o2m.total_value, o2o.total_value),
        items: LossItems { box_: mix(m.box_, o.box_), cls: mix(m.cls, o.cls), dfl: mix(m.dfl, o.dfl) },
        num_fg: o2m.num_fg,
        target_score_sum: o2m.target_score_sum,
        mean_iou_loss: o2m.mean_iou_loss,
        mean_iou_loss_o2o: o2o.mean_iou_loss,
    })
}

/// Loss of one training step (§8.3): `o2m` plus optional distillation `kd`, and optional [`dual_loss`] with `o2o`.
pub fn step_loss(
    mut o2m: LossOutput,
    kd: Option<&DistillLoss>,
    o2o: Option<(&LossOutput, f32)>,
    batch: usize,
) -> Result<LossOutput> {
    if let Some(kd) = kd {
        o2m.total = o2m.total.add(&kd.total)?;
        o2m.total_value += batch as f32 * (kd.cls + kd.dfl);
    }
    match o2o {
        Some((o2o, w_m)) => dual_loss(&o2m, o2o, w_m),
        None => Ok(o2m),
    }
}

/// The ground truth of one image: boxes in input pixels, their class ids, and optional per-box weights.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageTargets {
    /// `xyxy` boxes in input pixels.
    pub boxes: Vec<Xyxy>,
    /// Class id of each box.
    pub labels: Vec<u32>,
    /// Optional per-box supervision confidence in `[0, 1]` (real GT = `1.0`, pseudo boxes = teacher score).
    /// `None` keeps every box unweighted at exact `1.0` with zero overhead.
    pub weights: Option<Vec<f32>>,
}

impl ImageTargets {
    /// Number of boxes.
    pub fn len(&self) -> usize {
        self.boxes.len()
    }

    /// Whether the image has no boxes.
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }
}

/// Group folo-data's target rows `[batch_idx, class, cx, cy, w, h]` by image and convert to `xyxy` input pixels.
pub fn targets_from_normalized(
    rows: &[[f32; 6]],
    batch: usize,
    height: u32,
    width: u32,
) -> Result<Vec<ImageTargets>> {
    targets_from_normalized_with_weights(rows, None, batch, height, width)
}

/// Group folo-data's target rows `[batch_idx, class, cx, cy, w, h]` and optional aligned per-box weights
/// by image, converting boxes to `xyxy` input pixels.
pub fn targets_from_normalized_with_weights(
    rows: &[[f32; 6]],
    weights: Option<&[f32]>,
    batch: usize,
    height: u32,
    width: u32,
) -> Result<Vec<ImageTargets>> {
    if let Some(ws) = weights
        && ws.len() != rows.len()
    {
        return Err(invalid(format!("{} target rows but {} target weights", rows.len(), ws.len())));
    }
    let (fw, fh) = (width as f32, height as f32);
    let mut out = vec![ImageTargets::default(); batch];
    let is_index = |v: f32| v >= 0.0 && v.fract() == 0.0 && v < u32::MAX as f32;
    for (r, &[bi, cls, cx, cy, w, h]) in rows.iter().enumerate() {
        loss_error_if!(
            !is_index(bi) || bi as usize >= batch,
            "target row {r}: batch_idx {bi} is not an image index below {batch}"
        );
        loss_error_if!(!is_index(cls), "target row {r}: class {cls} is not a class id");
        loss_error_if!(
            ![cx, cy, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0,
            "target row {r}: degenerate box cx {cx} cy {cy} w {w} h {h}"
        );
        let img = &mut out[bi as usize];
        let (cx, cy, hw, hh) = (cx * fw, cy * fh, w * fw * 0.5, h * fh * 0.5);
        img.boxes.push(Xyxy::new(cx - hw, cy - hh, cx + hw, cy + hh));
        img.labels.push(cls as u32);
        if let Some(ws) = weights {
            let wt = ws[r];
            loss_error_if!(!wt.is_finite(), "target row {r}: non-finite target weight {wt}");
            img.weights.get_or_insert_with(Vec::new).push(wt);
        }
    }
    Ok(out)
}

pub(crate) fn check_targets(targets: &[ImageTargets], batch: usize, nc: usize) -> Result<()> {
    loss_error_if!(targets.len() != batch, "{} target images for a batch of {batch}", targets.len());
    for (i, t) in targets.iter().enumerate() {
        loss_error_if!(
            t.labels.len() != t.boxes.len(),
            "image {i}: {} boxes but {} labels",
            t.boxes.len(),
            t.labels.len()
        );
        if let Some(&l) = t.labels.iter().find(|&&l| l as usize >= nc) {
            return Err(invalid(format!("image {i}: class {l} >= nc {nc}")));
        }
        if let Some(ws) = &t.weights {
            loss_error_if!(
                ws.len() != t.boxes.len(),
                "image {i}: {} boxes but {} weights",
                t.boxes.len(),
                ws.len()
            );
            if let Some(&w) = ws.iter().find(|&&w| !w.is_finite()) {
                return Err(invalid(format!("image {i}: non-finite target weight {w}")));
            }
        }
    }
    Ok(())
}

/// Foreground anchors of a batch with their targets, in order of image then anchor (constant for autograd).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchAssignment {
    /// Images in the batch (`B`).
    pub batch: usize,
    /// Anchors per image (`A`).
    pub num_anchors: usize,
    /// Classes (`nc`).
    pub num_classes: usize,
    /// Image of each foreground entry.
    pub image: Vec<u32>,
    /// Anchor index of each foreground entry.
    pub anchor: Vec<u32>,
    /// Assigned class.
    pub label: Vec<u32>,
    /// Soft target `t[a]` (§7.3 step 5).
    pub score: Vec<f32>,
    /// Assigned gt box in input pixels.
    pub target: Vec<Xyxy>,
    /// Flat `[B, NC, A]` indices `(image * nc + class) * n_a + anchor` excluded from classification loss and
    /// gradient (sorted, unique, disjoint from foreground anchors). Empty when `pseudo_ignore_below == 0.0`.
    pub ignore_cls: Vec<usize>,
    /// Whether every value of `box_raw` and `cls_raw` was finite.
    pub inputs_finite: bool,
}

impl BatchAssignment {
    /// Number of foreground anchors in the batch.
    pub fn num_fg(&self) -> usize {
        self.anchor.len()
    }

    /// The unfloored target-score sum `Σ T` over the batch (accumulated in `f64`).
    pub fn target_score_sum(&self) -> f64 {
        self.score.iter().map(|&s| s as f64).sum()
    }
}

/// The reported loss items of §7.4: the weighted terms, **not** multiplied by the batch size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LossItems {
    /// `box_gain · L_box`.
    #[serde(rename = "box")]
    pub box_: f32,
    /// `cls_gain · L_cls`.
    pub cls: f32,
    /// `dfl_gain · L_dfl`.
    pub dfl: f32,
}

impl LossItems {
    /// `box + cls + dfl`.
    pub fn total(&self) -> f32 {
        self.box_ + self.cls + self.dfl
    }

    /// Whether all three items are finite.
    pub fn is_finite(&self) -> bool {
        self.box_.is_finite() && self.cls.is_finite() && self.dfl.is_finite()
    }
}

/// The result of [`detection_loss`] / [`loss_with_assignment`].
#[derive(Clone, Debug)]
pub struct LossOutput {
    /// `L = B · (box + cls + dfl)` as a rank-0 tensor on the head's device.
    pub total: Tensor,
    /// The value of `total`.
    pub total_value: f32,
    /// The detached, reported items (§7.4).
    pub items: LossItems,
    /// Foreground anchors in the batch.
    pub num_fg: usize,
    /// The unfloored target-score sum `Σ T`.
    pub target_score_sum: f32,
    /// Mean unweighted `1 - IoU` over foreground anchors for [`BoxLossKind::WiouV3`].
    pub mean_iou_loss: Option<f32>,
    /// Mean unweighted `1 - IoU` over `o2o` foreground anchors for [`BoxLossKind::WiouV3`].
    pub mean_iou_loss_o2o: Option<f32>,
}

impl LossOutput {
    /// Whether the reported items and the batch-scaled `total` are finite.
    pub fn is_finite(&self) -> bool {
        self.items.is_finite() && self.total_value.is_finite()
    }
}

/// [`check_head`] for the host terms, which compute on `F32` tensors only.
fn check_inputs(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    cfg: &LossConfig,
) -> Result<(usize, usize, usize)> {
    for t in [box_raw, cls_raw] {
        if t.dtype() != DType::F32 {
            return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got: t.dtype() });
        }
    }
    check_head(box_raw, cls_raw, anchors, cfg)
}

/// Checks devices, settings, and shapes of head outputs and returns `(B, nc, A)`.
fn check_head(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    cfg: &LossConfig,
) -> Result<(usize, usize, usize)> {
    if box_raw.device() != cls_raw.device() {
        return Err(Error::DeviceMismatch { op: OP, lhs: box_raw.device(), rhs: cls_raw.device() });
    }
    loss_error_if!(cfg.reg_max < 2, "reg_max must be >= 2, got {}", cfg.reg_max);
    cfg.validate_params().map_err(invalid)?;
    let shapes = || format!("box_raw {}, cls_raw {}", box_raw.shape(), cls_raw.shape());
    let ((b, ch, a), (b2, nc, a2)) = (
        box_raw.dims3().map_err(|_| invalid(format!("{}: both must be rank 3", shapes())))?,
        cls_raw.dims3().map_err(|_| invalid(format!("{}: both must be rank 3", shapes())))?,
    );
    loss_error_if!(
        ch != 4 * cfg.reg_max || b2 != b || a2 != a || a != anchors.len() || nc == 0 || a == 0,
        "{} must be [B, {}, A] and [B, nc >= 1, A] with A = {} anchors (> 0)",
        shapes(),
        4 * cfg.reg_max,
        anchors.len()
    );
    Ok((b, nc, a))
}

fn host_f32<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
    if t.device().is_cpu() { t.with_f32_slice(f) } else { Ok(f(&t.to_vec::<f32>()?)) }
}

/// The full detection loss of `docs/MODEL.md` §7 (host or folo-gpu kernels).
pub fn detection_loss(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> Result<LossOutput> {
    detection_loss_in_run(box_raw, cls_raw, anchors, targets, cfg, RunTerms::default())
}

/// What a training run adds to its [`LossConfig`]: state that changes while it trains and values made from its data.
#[derive(Clone, Copy)]
pub(crate) struct RunTerms<'a> {
    /// Running mean of the IoU loss that WIoU v3 divides by.
    pub wiou_iou_mean: f32,
    /// A weight per class `[nc]` of the classification loss, on the device of the outputs. `None` weights all
    /// classes the same.
    pub class_weights: Option<&'a Tensor>,
}

impl Default for RunTerms<'_> {
    fn default() -> Self {
        RunTerms { wiou_iou_mean: 1.0, class_weights: None }
    }
}

pub(crate) fn detection_loss_in_run(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
    run: RunTerms<'_>,
) -> Result<LossOutput> {
    detection_loss_for_distill_in_run(box_raw, cls_raw, anchors, targets, cfg, false, run).map(|(out, _)| out)
}

/// Supervised assignment context kept alongside [`LossOutput`] for distillation.
pub enum DistillAssignment {
    /// Host assignment.
    Host(BatchAssignment),
    /// Device assignment buffers on `folo-gpu`.
    Device(folo_gpu::detect::Assignment),
}

/// The device auxiliary losses need the exact normalizer from the supervised reduction.
/// Keep it with its assignment until those losses have been encoded.
pub(crate) enum TrainingAssignment {
    Host(BatchAssignment),
    Device { assignment: folo_gpu::detect::Assignment, stats: Tensor },
}

impl TrainingAssignment {
    pub(crate) fn into_distill(self) -> DistillAssignment {
        match self {
            Self::Host(a) => DistillAssignment::Host(a),
            Self::Device { assignment, .. } => DistillAssignment::Device(assignment),
        }
    }
}

impl DistillAssignment {
    pub(crate) fn as_host<'a>(
        &'a self,
        b: usize,
        n_a: usize,
        nc: usize,
        targets: &[ImageTargets],
        pseudo_ignore_below: f32,
    ) -> Result<std::borrow::Cow<'a, BatchAssignment>> {
        match self {
            Self::Host(a) => Ok(std::borrow::Cow::Borrowed(a)),
            Self::Device(asg) => Ok(std::borrow::Cow::Owned(device::unpack_device_assignment(
                asg,
                b,
                n_a,
                nc,
                targets,
                pseudo_ignore_below,
            )?)),
        }
    }
}

/// [`detection_loss`], also returning the supervised [`DistillAssignment`] when `keep_assignment` is true.
pub fn detection_loss_for_distill(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
    keep_assignment: bool,
) -> Result<(LossOutput, Option<DistillAssignment>)> {
    let run = RunTerms::default();
    detection_loss_for_distill_in_run(box_raw, cls_raw, anchors, targets, cfg, keep_assignment, run)
        .map(|(loss, asg)| (loss, asg.map(TrainingAssignment::into_distill)))
}

pub(crate) fn detection_loss_for_distill_in_run(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
    keep_assignment: bool,
    run: RunTerms<'_>,
) -> Result<(LossOutput, Option<TrainingAssignment>)> {
    if device_loss_supported(box_raw, cfg) {
        let weights = run.class_weights;
        let (out, asg) =
            device::detection_loss_device_with_assignment(box_raw, cls_raw, anchors, targets, cfg, weights)?;
        return Ok((out, asg.filter(|_| keep_assignment)));
    }
    host_loss_impl(box_raw, cls_raw, anchors, targets, cfg, keep_assignment, run)
}

fn host_loss_impl(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
    keep_assignment: bool,
    run: RunTerms<'_>,
) -> Result<(LossOutput, Option<TrainingAssignment>)> {
    let asg = assign_batch(box_raw, cls_raw, anchors, targets, cfg)?;
    if !asg.inputs_finite {
        return Ok((nan_loss(cls_raw.device())?, None));
    }
    let out = terms::loss_with_assignment_in_run(box_raw, cls_raw, anchors, &asg, cfg, run)?;
    Ok((out, keep_assignment.then_some(TrainingAssignment::Host(asg))))
}

/// Whether [`detection_loss`] runs on the device for these outputs.
pub fn device_loss_supported(box_raw: &Tensor, cfg: &LossConfig) -> bool {
    folo_gpu::detect::supported(box_raw.device())
        && matches!(cfg.cls_loss, ClsLossKind::Bce | ClsLossKind::Vfl | ClsLossKind::Qfl)
        && matches!(cfg.box_loss, BoxLossKind::Ciou | BoxLossKind::Rpiou | BoxLossKind::Saeiou)
        && (1..=folo_gpu::detect::MAX_TOPK).contains(&cfg.tal.topk)
        && cfg.tal.topk2 != Some(0)
        && (2..=folo_gpu::detect::MAX_REG_MAX).contains(&cfg.reg_max)
}

/// [`detection_loss`] with the assigner on the host, whatever the device.
pub fn detection_loss_host(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> Result<LossOutput> {
    host_loss_impl(box_raw, cls_raw, anchors, targets, cfg, false, RunTerms::default()).map(|(out, _)| out)
}

fn nan_loss(device: folo_core::Device) -> Result<LossOutput> {
    let nan = f32::NAN;
    Ok(LossOutput {
        total: Tensor::scalar(nan).to_device(device)?,
        total_value: nan,
        items: LossItems { box_: nan, cls: nan, dfl: nan },
        num_fg: 0,
        target_score_sum: 0.0,
        mean_iou_loss: None,
        mean_iou_loss_o2o: None,
    })
}

//! GPU VRAM-budget auto-batch-size prober and OOM-safe micro-batch planner (`folo-gpu` `MemoryBudget`
//! integration).

mod footprint;
mod wgrad;

use std::fmt;

use folo_core::Device;
use folo_gpu::{AllocationKind, HeadroomBlocker, HeadroomEstimate, MemoryBudget};
use folo_nn::optim::{OptimKind, accumulate_steps};
use serde::{Deserialize, Serialize};

use footprint::{FIXED_WORKSPACE_BYTES, FootprintDetails, estimate_footprint_details};
pub use footprint::{MemoryFootprint, forward_gflops};
use wgrad::max_wgrad_scratch_bytes;

use super::TrainConfig;
use crate::error::{Error, Result};
use crate::model::HeadMode;
use crate::model::v2::{VitBackboneSpec, resolve_window_grid};

/// Default target VRAM utilization fraction when auto-batch sizing is enabled (`80%`).
pub const DEFAULT_AUTO_BATCH_UTILIZATION: f64 = 0.80;
/// Lowest valid [`TrainConfig::auto_batch_target`] / [`AutoBatchRequest::target_utilization`].
pub const MIN_AUTO_BATCH_UTILIZATION: f64 = 0.25;
/// Highest valid [`TrainConfig::auto_batch_target`] / [`AutoBatchRequest::target_utilization`].
pub const MAX_AUTO_BATCH_UTILIZATION: f64 = 0.95;
/// Maximum physical micro-batch size allowed by [`TrainConfig::validate`].
pub const MAX_AUTO_BATCH: usize = 1024;
/// Upper bound on `num_classes` accepted by [`AutoBatchRequest::validate`].
pub const MAX_AUTO_BATCH_CLASSES: usize = 1_000_000;
const MAX_VAL_BATCH: usize = 4096;

/// Inputs describing a training run for [`estimate_training_footprint`], [`auto_batch_plan`], and
/// [`probe_batch_size`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutoBatchRequest {
    /// Detector architecture (`"folo-n"` … `"folo-x"`, `"folo2-n"` … `"folo2-x"`, or scale letter `"n"` … `"x"`).
    pub arch: String,
    /// Square training image size (multiple of 32 in `64..=4096`).
    pub imgsz: u32,
    /// Number of detection classes (`1..=1_000_000`).
    pub num_classes: usize,
    /// Detection head (`o2m` or dual `o2o`).
    pub head: HeadMode,
    /// Mixed-precision (`F16` activations / `F32` master weights, BN stats, softmax, loss, optimizer).
    pub amp: bool,
    /// Whether an EMA shadow model is kept on the device.
    pub ema: bool,
    /// Resolved optimizer kind.
    pub optimizer: OptimKind,
    /// User-requested physical micro-batch size (`1..=1024`).
    pub requested_batch: usize,
    /// Nominal effective batch size (`nbs`, `>= 1`) used for gradient accumulation.
    pub nominal_batch: usize,
    /// Target fraction of dedicated VRAM to stay within (default `0.80`, valid in `0.25..=0.95`).
    pub target_utilization: f64,
    /// Optional upper cap on the chosen physical micro-batch.
    pub max_batch: Option<usize>,
    /// Requested validation batch size (`0` = default `2 * chosen_batch`).
    #[serde(default)]
    pub val_batch: usize,
    /// Optional frozen distillation teacher architecture.
    pub teacher_arch: Option<String>,
    /// Detection head of the frozen distillation teacher.
    #[serde(default)]
    pub teacher_head: HeadMode,
    /// Optional exact frozen teacher parameter count.
    pub teacher_params: Option<usize>,
    /// Optional resolved student [`folo_nn::io::ModelConfig`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_config: Option<folo_nn::io::ModelConfig>,
    /// Optional resolved distillation teacher [`folo_nn::io::ModelConfig`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_config: Option<folo_nn::io::ModelConfig>,
    /// Whether Channel-Wise Knowledge Distillation (`distill.cwd_gain > 0`) is enabled on `[P3, P4, P5]`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub distill_cwd: bool,
    /// Whether to retain the differentiable CrossKD tail and train any required projections.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub distill_cross_kd: bool,
    /// Primary teacher for CrossKD when an ensemble's largest teacher supplies `teacher_config`.
    /// Also supplies the ordinary teacher shape if CrossKD is enabled and no other shape is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_kd_teacher_config: Option<folo_nn::io::ModelConfig>,
    /// Optional precomputed VFM P5 dense feature channel width (`C_vfm`) when `distill.vfm_gain > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distill_vfm_channels: Option<usize>,
    /// Optional precomputed VFM P4 dense feature channel width (`C_vfm`) when `distill.vfm_p4_gain > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distill_vfm_p4_channels: Option<usize>,
    /// Bank channel count for P3 cosine distillation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distill_vfm_p3_channels: Option<usize>,
    /// Bank channel count for raw P5 patch affinity distillation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distill_vfm_rel_channels: Option<usize>,
    /// Whether training-only auxiliary backbone supervision (`aux_head_gain > 0`) is enabled.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub aux_head: bool,
    /// Whether per-block gradient checkpointing (`grad_checkpoint = true`) is enabled for ViT and ConvNeXt backbones.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grad_checkpoint: bool,
    /// Whether `SparseQueryRefiner` intermediate-layer auxiliary supervision (`sparse_aux_gain > 0`) is enabled.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sparse_aux: bool,
    /// Whether `SparseQueryRefiner` Contrastive Denoising Training (`sparse_cdn_gain > 0`) is enabled.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sparse_cdn: bool,
    /// Optional lower multi-scale bound (`< imgsz`, multiple of 32) when `multi_scale > 0`.
    /// Used on `vit_backbone` models to also check the largest padded-window resolution below a
    /// window-divisible upper bound `imgsz`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_scale_min_imgsz: Option<u32>,
}

macro_rules! auto_batch_builders {
    ($($(#[$meta:meta])* pub fn $name:ident($arg:ident: $ty:ty) => $field:ident = $val:expr;)*) => {
        $($(#[$meta])* pub fn $name(mut self, $arg: $ty) -> Self { self.$field = $val; self })*
    };
}

impl AutoBatchRequest {
    /// Build a probe request from a validated [`TrainConfig`], class count, training split size, and optional
    /// distillation teacher info.
    pub fn from_train_config(
        cfg: &TrainConfig,
        num_classes: usize,
        n_train: usize,
        teacher_arch: Option<String>,
        teacher_head: Option<HeadMode>,
        teacher_params: Option<usize>,
    ) -> Result<Self> {
        let (probe_imgsz, multi_scale_min_imgsz) = if cfg.multi_scale > 0.0 {
            let (lo, hi) = folo_data::multi_scale_bounds(cfg.imgsz, cfg.multi_scale);
            let hi = hi.max(cfg.imgsz);
            (hi, (lo < hi).then_some(lo))
        } else {
            (cfg.imgsz, None)
        };
        let req = AutoBatchRequest {
            arch: cfg.arch.clone(),
            imgsz: probe_imgsz,
            num_classes,
            head: cfg.head,
            amp: cfg.amp,
            ema: cfg.ema,
            optimizer: cfg.resolve_optimizer(n_train, num_classes).kind,
            requested_batch: cfg.batch,
            nominal_batch: cfg.nbs,
            target_utilization: cfg.auto_batch_target,
            max_batch: Some(cfg.batch.saturating_mul(cfg.accumulate()).min(n_train.max(1))),
            val_batch: cfg.val_batch,
            teacher_arch,
            teacher_head: teacher_head.unwrap_or(HeadMode::O2m),
            teacher_params,
            model_config: if cfg.compact_box == Some(true)
                || cfg.cls_channels.is_some()
                || (cfg.is_v2() && cfg.has_v2_overrides())
            {
                let mut mc = footprint::model_config_for(&cfg.arch, num_classes, cfg.head)?;
                mc.compact_box = cfg.compact_box == Some(true);
                mc.cls_channels = cfg.cls_channels;
                if cfg.is_v2() {
                    super::setup::apply_v2_overrides(cfg, &mut mc);
                }
                // Transfer runs may pass partial overrides (e.g. `v2_sparse_refine_layers` or
                // `v2_fdr_edge_sample`) whose prerequisites live in the checkpoint; defer to
                // the caller's `.with_model_config(mconf)` when standalone validation fails.
                (!(cfg.transfer && mc.validate().is_err())).then_some(mc)
            } else {
                None
            },
            teacher_config: None,
            distill_cwd: cfg.distill.as_ref().is_some_and(|d| d.has_teacher() && d.cwd_gain > 0.0),
            distill_cross_kd: cfg.distill.as_ref().is_some_and(|d| d.has_teacher() && d.cross_kd_gain > 0.0),
            cross_kd_teacher_config: None,
            distill_vfm_channels: None,
            distill_vfm_p4_channels: None,
            distill_vfm_rel_channels: None,
            distill_vfm_p3_channels: None,
            aux_head: cfg.aux_head_gain > 0.0,
            grad_checkpoint: cfg.grad_checkpoint,
            sparse_aux: cfg.sparse_aux_gain > 0.0,
            sparse_cdn: cfg.sparse_cdn_gain > 0.0,
            multi_scale_min_imgsz,
        };
        req.validate()?;
        Ok(req)
    }

    auto_batch_builders! {
        /// Attach the resolved student [`folo_nn::io::ModelConfig`].
        pub fn with_model_config(model_config: folo_nn::io::ModelConfig) => model_config = Some(model_config);
        /// Attach the resolved distillation teacher [`folo_nn::io::ModelConfig`].
        pub fn with_teacher_config(teacher_config: folo_nn::io::ModelConfig) => teacher_config = Some(teacher_config);
        /// Enable or disable CWD working-memory accounting (`distill.cwd_gain > 0`).
        pub fn with_distill_cwd(enabled: bool) => distill_cwd = enabled;
        /// Enable or disable CrossKD accounting (`distill.cross_kd_gain > 0`).
        pub fn with_distill_cross_kd(enabled: bool) => distill_cross_kd = enabled;
        /// Attach precomputed VFM P5 channel count (`C_vfm`) for adapter and cosine-loss memory accounting.
        pub fn with_distill_vfm_channels(channels: Option<usize>) => distill_vfm_channels = channels;
        /// Include P3 cosine distillation in memory accounting.
        pub fn with_distill_vfm_p3_channels(channels: Option<usize>) => distill_vfm_p3_channels = channels;
        /// Include raw P5 patch affinity distillation in memory accounting.
        pub fn with_distill_vfm_rel_channels(channels: Option<usize>) => distill_vfm_rel_channels = channels;
        /// Attach precomputed VFM P4 channel count (`C_vfm`) for adapter and cosine-loss memory accounting.
        pub fn with_distill_vfm_p4_channels(channels: Option<usize>) => distill_vfm_p4_channels = channels;
        /// Enable or disable training-only auxiliary backbone supervision head accounting (`aux_head_gain > 0`).
        pub fn with_aux_head(enabled: bool) => aux_head = enabled;
        /// Enable or disable per-block gradient checkpointing accounting (`grad_checkpoint = true`).
        pub fn with_grad_checkpoint(enabled: bool) => grad_checkpoint = enabled;
        /// Enable or disable `SparseQueryRefiner` intermediate-layer auxiliary supervision accounting.
        pub fn with_sparse_aux(enabled: bool) => sparse_aux = enabled;
        /// Enable or disable `SparseQueryRefiner` Contrastive Denoising Training (CDN) accounting.
        pub fn with_sparse_cdn(enabled: bool) => sparse_cdn = enabled;
    }

    /// Validate every request field before estimating memory or planning batch sizes.
    pub fn validate(&self) -> Result<()> {
        parse_scale(&self.arch)?;
        let (lo, hi) = (MIN_AUTO_BATCH_UTILIZATION, MAX_AUTO_BATCH_UTILIZATION);
        for (ok, msg) in [
            (
                self.imgsz.is_multiple_of(32) && (64..=4096).contains(&self.imgsz),
                "imgsz must be a multiple of 32 in 64..=4096",
            ),
            ((1..=MAX_AUTO_BATCH_CLASSES).contains(&self.num_classes), "num_classes out of range"),
            ((1..=MAX_AUTO_BATCH).contains(&self.requested_batch), "requested_batch out of range"),
            (self.nominal_batch > 0, "nominal_batch must be at least 1"),
            (
                self.target_utilization.is_finite() && (lo..=hi).contains(&self.target_utilization),
                "target_utilization out of range",
            ),
            (self.max_batch != Some(0), "max_batch must be at least 1 when set"),
            (self.distill_vfm_channels != Some(0), "distill_vfm_channels must be at least 1 when set"),
            (self.distill_vfm_p3_channels != Some(0), "distill_vfm_p3_channels must be at least 1 when set"),
            (
                self.distill_vfm_rel_channels != Some(0),
                "distill_vfm_rel_channels must be at least 1 when set",
            ),
            (self.distill_vfm_p4_channels != Some(0), "distill_vfm_p4_channels must be at least 1 when set"),
            (self.val_batch <= MAX_VAL_BATCH, "val_batch out of range"),
            (
                self.multi_scale_min_imgsz
                    .is_none_or(|m| m.is_multiple_of(32) && (64..=self.imgsz).contains(&m)),
                "multi_scale_min_imgsz must be a multiple of 32 in 64..=imgsz",
            ),
        ] {
            config_error_if!(!ok, "auto_batch: {msg}");
        }
        if let Some(t) = &self.teacher_arch {
            parse_scale(t)?;
        }
        for (name, mc) in [
            ("model_config", &self.model_config),
            ("teacher_config", &self.teacher_config),
            ("cross_kd_teacher_config", &self.cross_kd_teacher_config),
        ] {
            if let Some(mc) = mc {
                mc.validate().map_err(|e| Error::Config(format!("auto_batch: invalid {name}: {e}")))?;
            }
        }
        Ok(())
    }
}

/// Which constraint determined [`AutoBatchPlan::chosen_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchLimitFactor {
    /// Hardware headroom exceeded the target batch; kept `max(requested_batch, nominal_batch)`.
    RequestedBatch,
    /// Capped by `max_batch` (such as the training dataset size).
    MaxBatchCap,
    /// Capped by [`MAX_AUTO_BATCH`] (`1024`).
    ConfigMaxBatch,
    /// Limited by remaining usable dedicated VRAM under `target_utilization`.
    VramBudget,
    /// Limited by `wgpu::Limits::max_storage_buffer_binding_size`.
    StorageBindingLimit,
    /// Limited by `wgpu::Limits::max_buffer_size`.
    MaxBufferSize,
    /// Dedicated VRAM is unknown on this backend and single-buffer limits did not cap `requested_batch`.
    DeviceUnbounded,
}

impl fmt::Display for BatchLimitFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::RequestedBatch => "requested/nominal batch",
            Self::MaxBatchCap => "max_batch cap",
            Self::ConfigMaxBatch => "config max batch (1024)",
            Self::VramBudget => "VRAM budget",
            Self::StorageBindingLimit => "max_storage_buffer_binding_size",
            Self::MaxBufferSize => "max_buffer_size",
            Self::DeviceUnbounded => "device VRAM unknown (kept requested batch)",
        })
    }
}

/// Serializable summary of `folo_gpu::HeadroomEstimate` for the planned micro-batch's peak single storage buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadroomSummary {
    /// Largest single storage allocation requested for the planned micro-batch (or batch 1 when `!fits`).
    pub requested_bytes: u64,
    /// Pool-aligned allocation size, or `None` if it exceeds the single-buffer limit.
    pub aligned_bytes: Option<u64>,
    /// Effective storage buffer limit (`min(max_buffer_size, max_storage_buffer_binding_size)`).
    pub single_buffer_limit: u64,
    /// Whether this single-buffer allocation fits.
    pub fits: bool,
    /// Whether reclaiming cached pool buffers is needed for headroom.
    pub needs_reclaim: bool,
    /// Human-readable blocker name if `!fits`.
    pub blocker: Option<String>,
}

impl HeadroomSummary {
    fn from_estimate(est: HeadroomEstimate, needs_reclaim: bool) -> Self {
        let blocker = est.blocker.map(|b| {
            match b {
                HeadroomBlocker::ExceedsStorageBindingLimit => "exceeds_storage_buffer_binding_size",
                HeadroomBlocker::ExceedsMaxBufferSize => "exceeds_max_buffer_size",
                HeadroomBlocker::ExceedsDeviceMemory => "exceeds_device_memory",
            }
            .to_string()
        });
        Self {
            requested_bytes: est.requested_bytes,
            aligned_bytes: est.aligned_bytes,
            single_buffer_limit: est.single_buffer_limit,
            fits: est.fits,
            needs_reclaim: est.needs_reclaim || needs_reclaim,
            blocker,
        }
    }
}

/// Structured auto-batch sizing plan and VRAM headroom diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutoBatchPlan {
    /// Originally requested micro-batch size.
    pub requested_batch: usize,
    /// Original resolved effective batch targeted for schedule preservation.
    pub target_effective_batch: usize,
    /// Chosen safe physical micro-batch size (`0` when `!fits`).
    pub chosen_batch: usize,
    /// Chosen safe epoch-validation batch size (`0` when `!fits`).
    pub chosen_val_batch: usize,
    /// Gradient accumulation steps paired with `chosen_batch` (`0` when `!fits`).
    pub grad_accum: usize,
    /// Effective nominal batch size (`nbs`) paired with `chosen_batch`.
    pub nominal_batch: usize,
    /// Resulting effective batch size per optimizer step (`chosen_batch * grad_accum`).
    pub effective_batch: usize,
    /// Raw maximum batch size that fits hardware limits (`None` when unbounded).
    pub max_fit_batch: Option<usize>,
    /// Constraint that bounded `chosen_batch`.
    pub limiting_factor: BatchLimitFactor,
    /// Target VRAM utilization fraction used.
    pub target_utilization: f64,
    /// Adapter's dedicated VRAM total in bytes, when reported.
    pub dedicated_vram_bytes: Option<u64>,
    /// Usable VRAM bytes after subtracting the safety reserve.
    pub usable_vram_bytes: Option<u64>,
    /// Estimated free VRAM available before placing this run.
    pub free_vram_bytes: Option<u64>,
    /// Effective per-buffer storage limit.
    pub single_buffer_limit_bytes: u64,
    /// Adapter's `wgpu::Limits::max_buffer_size` in bytes.
    pub max_buffer_size_bytes: u64,
    /// Estimated fixed resident bytes for this run.
    pub fixed_bytes: u64,
    /// Estimated per-sample working bytes (including pool overhead).
    pub per_sample_bytes: u64,
    /// Largest single storage tensor per sample in bytes.
    pub max_single_tensor_per_sample_bytes: u64,
    /// Estimated peak device bytes.
    pub estimated_peak_bytes: u64,
    /// True when cached pool/plan/anchor buffers should be reclaimed before placing the run.
    pub needs_reclaim: bool,
    /// Reclaimable cached bytes currently held on the device.
    pub reclaimable_bytes: u64,
    /// Whether at least batch 1 fits within both VRAM and per-buffer limits.
    pub fits: bool,
    /// Headroom details for the largest single storage buffer of the planned batch.
    pub headroom: HeadroomSummary,
}

impl AutoBatchPlan {
    /// The error of a run on `device` that does not fit, with what helps. Only `folo doctor` can tell whether `--amp`
    /// does: without it a run leaves the tensor cores of an untested driver off.
    pub(super) fn does_not_fit(&self, device: Device, amp: bool) -> Error {
        let try_amp = if amp { "" } else { ", or try --amp if `folo doctor` shows tensor cores" };
        Error::Config(format!(
            "auto_batch: cannot fit training on {device}: {}; lower --imgsz or choose a smaller model scale{try_amp}",
            self.summary_line()
        ))
    }

    /// Concise, actionable diagnostic line suitable for training logs and CLI/UI surfaces.
    pub fn summary_line(&self) -> String {
        let vram = match (self.dedicated_vram_bytes, self.free_vram_bytes) {
            (Some(t), Some(f)) => format!(
                ", VRAM {} total / {} est. free (target {:.0}%)",
                fmt_bytes(t),
                fmt_bytes(f),
                self.target_utilization * 100.0
            ),
            _ => String::new(),
        };
        let (fx, ps, pk, lim) = (
            fmt_bytes(self.fixed_bytes),
            fmt_bytes(self.per_sample_bytes),
            fmt_bytes(self.estimated_peak_bytes),
            fmt_bytes(self.single_buffer_limit_bytes),
        );
        if !self.fits {
            return format!(
                "batch 1 does not fit (limited by {}: est. fixed {fx}, per-sample {ps}, peak {pk}, single-buffer limit {lim}{vram})",
                self.limiting_factor
            );
        }
        let reclaim = if self.needs_reclaim {
            format!("; reclaiming {} cache", fmt_bytes(self.reclaimable_bytes))
        } else {
            String::new()
        };
        let drift = if self.effective_batch != self.target_effective_batch {
            format!(" [target effective {}]", self.target_effective_batch)
        } else {
            String::new()
        };
        format!(
            "auto-batch: batch {} × grad_accum {} = {} effective{drift}, val_batch {} (requested {}, limited by {}; \
             est. {fx} fixed + {ps}/sample = {pk} peak, buffer limit {lim}{vram}{reclaim})",
            self.chosen_batch,
            self.grad_accum,
            self.effective_batch,
            self.chosen_val_batch,
            self.requested_batch,
            self.limiting_factor,
        )
    }
}

/// Probe a live device's `folo-gpu` [`MemoryBudget`] and compute an [`AutoBatchPlan`].
/// Returns `Ok(None)` when `device` is not backed by a `folo-gpu` context.
pub fn probe_batch_size(device: Device, req: &AutoBatchRequest) -> Result<Option<AutoBatchPlan>> {
    req.validate()?;
    folo_gpu::context_for(device).map(|ctx| auto_batch_plan(req, &ctx.memory_budget())).transpose()
}

fn opt_min(a: Option<usize>, b: Option<usize>) -> Option<usize> {
    a.into_iter().chain(b).min()
}

/// Analytically estimate GPU memory footprint without allocating tensors.
///
/// For `vit_backbone` runs with `multi_scale_min_imgsz` set and a window-divisible upper bound `imgsz`,
/// takes the worst-case upper bound across `imgsz` and the largest padded-window resolution in
/// `multi_scale_min_imgsz..imgsz`.
pub fn estimate_training_footprint(req: &AutoBatchRequest) -> Result<MemoryFootprint> {
    Ok(worst_case_footprint_details(req)?.fp)
}

fn worst_case_footprint_details(req: &AutoBatchRequest) -> Result<FootprintDetails> {
    let mut det = estimate_footprint_details(req)?;
    let Some(lo) = req.multi_scale_min_imgsz else { return Ok(det) };
    let Some(vit) = req
        .model_config
        .as_ref()
        .and_then(|m| m.vit_backbone.as_deref())
        .and_then(VitBackboneSpec::from_name)
    else {
        return Ok(det);
    };
    let is_padded = |sz: u32| {
        let g = sz as usize / vit.patch_size;
        let (wh, ww) = resolve_window_grid(g, g, vit.window_size);
        !g.is_multiple_of(wh) || !g.is_multiple_of(ww)
    };
    if is_padded(req.imgsz) {
        return Ok(det);
    }
    let min_sz = lo.max(64);
    let mut sz = req.imgsz.saturating_sub(32);
    while sz >= min_sz {
        if is_padded(sz) {
            let pad_req = AutoBatchRequest { imgsz: sz, multi_scale_min_imgsz: None, ..req.clone() };
            let pad_det = estimate_footprint_details(&pad_req)?;
            det.fp.per_sample_bytes = det.fp.per_sample_bytes.max(pad_det.fp.per_sample_bytes);
            det.fp.max_single_tensor_per_sample =
                det.fp.max_single_tensor_per_sample.max(pad_det.fp.max_single_tensor_per_sample);
            det.eval_per_sample_bytes = det.eval_per_sample_bytes.max(pad_det.eval_per_sample_bytes);
            det.eval_max_single_tensor = det.eval_max_single_tensor.max(pad_det.eval_max_single_tensor);
            break;
        }
        sz = sz.saturating_sub(32);
    }
    Ok(det)
}

/// Deterministic auto-batch planner over any [`MemoryBudget`] (live GPU or mock limits/usage in tests).
pub fn auto_batch_plan(req: &AutoBatchRequest, budget: &MemoryBudget) -> Result<AutoBatchPlan> {
    req.validate()?;
    let det = worst_case_footprint_details(req)?;
    let fp = det.fp;
    let budgeted = budget.with_reserve_fraction(1.0 - req.target_utilization);
    let storage_limit = budgeted.limits.single_buffer_limit(AllocationKind::Storage);

    let wgrad = |b: usize| max_wgrad_scratch_bytes(&det.convs, b, req.amp);
    let single_req = |b: usize| {
        (b as u64)
            .saturating_mul(fp.max_single_tensor_per_sample)
            .max(wgrad(b))
            .max(det.max_fixed_tensor_bytes)
    };
    let peak = |b: usize| {
        fp.fixed_bytes
            .saturating_add((b as u64).saturating_mul(fp.per_sample_bytes))
            .saturating_add(wgrad(b).saturating_sub(FIXED_WORKSPACE_BYTES))
    };
    let fits_buf = |b: usize| budgeted.aligned_bytes(single_req(b), AllocationKind::Storage).is_some();
    let fits_both = |b: usize| budgeted.free_vram_bytes().is_none_or(|f| peak(b) <= f) && fits_buf(b);

    let target_eff =
        req.requested_batch.saturating_mul(accumulate_steps(req.nominal_batch, req.requested_batch));
    let def_target = target_eff.min(MAX_AUTO_BATCH);
    let cap = req.max_batch.unwrap_or(def_target).min(MAX_AUTO_BATCH);
    let raw_hw = opt_min(
        budgeted.estimate_max_batch(fp.fixed_bytes, fp.per_sample_bytes, 0),
        budgeted.estimate_max_batch(0, 0, fp.max_single_tensor_per_sample),
    );
    let target_cap =
        if budgeted.limits.dedicated_bytes.is_none() { req.requested_batch.min(cap) } else { cap };
    let mut best = raw_hw.map_or(target_cap, |hw| hw.min(target_cap));
    while best > 0 && !fits_both(best) {
        best -= 1;
    }

    let fail_factor = |b: usize| {
        if !fits_buf(b) { buffer_limit_factor(budgeted, single_req(b)) } else { BatchLimitFactor::VramBudget }
    };
    let (raw_chosen, mut limiting_factor, mut fits, hw_limited) = if best == 0 {
        (0, fail_factor(1), false, true)
    } else if best < target_cap {
        (best, fail_factor(best.saturating_add(1).min(target_cap)), true, true)
    } else {
        let f = if budgeted.limits.dedicated_bytes.is_none() {
            if target_cap < req.requested_batch {
                BatchLimitFactor::MaxBatchCap
            } else {
                BatchLimitFactor::DeviceUnbounded
            }
        } else if req.max_batch.unwrap_or(target_eff) > MAX_AUTO_BATCH {
            BatchLimitFactor::ConfigMaxBatch
        } else if req.max_batch.is_some_and(|m| m != def_target && m <= MAX_AUTO_BATCH) {
            BatchLimitFactor::MaxBatchCap
        } else {
            BatchLimitFactor::RequestedBatch
        };
        (target_cap, f, true, false)
    };
    let mut max_fit_batch = if !fits {
        Some(0)
    } else if hw_limited {
        Some(raw_chosen)
    } else {
        raw_hw.map(|hw| hw.max(raw_chosen))
    };

    let (mut chosen_batch, mut nominal_batch, mut grad_accum, mut effective_batch) = if fits {
        let c = if hw_limited && raw_chosen < target_eff {
            compatible_micro_batch(raw_chosen, target_eff, fits_both)
        } else {
            raw_chosen
        };
        let nom = if c.saturating_mul(accumulate_steps(req.nominal_batch, c)) == target_eff {
            req.nominal_batch
        } else {
            target_eff
        };
        let acc = accumulate_steps(nom, c);
        (c, nom, acc, c.saturating_mul(acc))
    } else {
        (0, req.nominal_batch, 0, 0)
    };

    let eval_single_1 = det.eval_max_single_tensor.max(det.max_fixed_tensor_bytes);
    let max_val_buf = if budgeted.aligned_bytes(eval_single_1, AllocationKind::Storage).is_none() {
        Some(0)
    } else {
        budgeted.estimate_max_batch(0, 0, det.eval_max_single_tensor)
    };
    let max_val_vram = budgeted
        .limits
        .dedicated_bytes
        .and_then(|_| budgeted.estimate_max_batch(det.eval_fixed_bytes, det.eval_per_sample_bytes, 0));
    let mut val_blocked = false;
    let chosen_val_batch = if fits {
        let desired =
            if req.val_batch > 0 { req.val_batch } else { chosen_batch.saturating_mul(2) }.min(MAX_VAL_BATCH);
        match opt_min(max_val_vram, max_val_buf) {
            Some(0) => {
                (fits, val_blocked, chosen_batch, grad_accum, effective_batch) = (false, true, 0, 0, 0);
                (nominal_batch, max_fit_batch) = (req.nominal_batch, Some(0));
                limiting_factor = if max_val_buf == Some(0) {
                    buffer_limit_factor(budgeted, eval_single_1)
                } else {
                    BatchLimitFactor::VramBudget
                };
                0
            }
            Some(m) => desired.min(m),
            None => desired,
        }
    } else {
        0
    };

    let probe_b = chosen_batch.max(1);
    let estimated_peak_bytes = if val_blocked {
        peak(1).max(det.eval_fixed_bytes.saturating_add(det.eval_per_sample_bytes))
    } else {
        peak(probe_b)
    };
    let single_req_b = if val_blocked { single_req(1).max(eval_single_1) } else { single_req(probe_b) };
    let single_est = budgeted.estimate_headroom(single_req_b, AllocationKind::Storage);
    let reclaimable_bytes = budgeted.usage.reclaimable_bytes();
    let needs_reclaim = fits
        && (single_est.needs_reclaim
            || (reclaimable_bytes > 0
                && budgeted.free_without_reclaim_bytes().is_some_and(|a| estimated_peak_bytes > a)));

    Ok(AutoBatchPlan {
        requested_batch: req.requested_batch,
        target_effective_batch: target_eff,
        chosen_batch,
        chosen_val_batch,
        grad_accum,
        nominal_batch,
        effective_batch,
        max_fit_batch,
        limiting_factor,
        target_utilization: req.target_utilization,
        dedicated_vram_bytes: budgeted.limits.dedicated_bytes,
        usable_vram_bytes: budgeted.usable_vram_bytes(),
        free_vram_bytes: budgeted.free_vram_bytes(),
        single_buffer_limit_bytes: storage_limit,
        max_buffer_size_bytes: budgeted.limits.max_buffer_size,
        fixed_bytes: fp.fixed_bytes,
        per_sample_bytes: fp.per_sample_bytes,
        max_single_tensor_per_sample_bytes: fp.max_single_tensor_per_sample,
        estimated_peak_bytes,
        needs_reclaim,
        reclaimable_bytes,
        fits,
        headroom: HeadroomSummary::from_estimate(single_est, needs_reclaim),
    })
}

/// Chooses the largest micro-batch `b <= max_b` preserving `nominal` cleanly under `accumulate_steps`: prefers
/// an exact divisor in `(max_b / 2).max(1)..=max_b`, otherwise minimizes effective-batch drift.
fn compatible_micro_batch(max_b: usize, nominal: usize, mut fits: impl FnMut(usize) -> bool) -> usize {
    let lo = (max_b / 2).max(1);
    let (mut best, mut best_err) = (max_b, usize::MAX);
    for b in (lo..=max_b).rev() {
        if !fits(b) {
            continue;
        }
        if nominal.is_multiple_of(b) {
            return b;
        }
        let err = b.saturating_mul(accumulate_steps(nominal, b)).abs_diff(nominal);
        if err < best_err {
            (best_err, best) = (err, b);
        }
    }
    best
}

fn buffer_limit_factor(budget: MemoryBudget, over_bytes: u64) -> BatchLimitFactor {
    match budget.estimate_headroom(over_bytes, AllocationKind::Storage).blocker {
        Some(HeadroomBlocker::ExceedsStorageBindingLimit) => BatchLimitFactor::StorageBindingLimit,
        Some(HeadroomBlocker::ExceedsMaxBufferSize) => BatchLimitFactor::MaxBufferSize,
        _ if budget.limits.max_storage_buffer_binding_size < budget.limits.max_buffer_size => {
            BatchLimitFactor::StorageBindingLimit
        }
        _ => BatchLimitFactor::MaxBufferSize,
    }
}

pub(super) fn parse_arch(arch: &str) -> Result<(bool, &str)> {
    let (is_v2, s) = arch
        .strip_prefix("folo2-")
        .map(|s| (true, s))
        .unwrap_or_else(|| (false, arch.strip_prefix("folo-").unwrap_or(arch)));
    match s {
        "n" | "s" | "m" | "l" | "x" => Ok((is_v2, s)),
        _ => Err(Error::Config(format!("arch `{arch}` is not one of folo-n..x or folo2-n..x"))),
    }
}

pub(super) fn parse_scale(arch: &str) -> Result<&str> {
    parse_arch(arch).map(|(_, s)| s)
}

fn fmt_bytes(bytes: u64) -> String {
    const UNITS: [(u64, &str, usize); 3] = [(1 << 30, "GiB", 2), (1 << 20, "MiB", 1), (1 << 10, "KiB", 1)];
    for (div, unit, prec) in UNITS {
        if bytes >= div {
            return format!("{:.prec$} {unit}", bytes as f64 / div as f64);
        }
    }
    format!("{bytes} B")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::v2::FoloV2Config;

    #[test]
    fn fdr_edge_sample_accounts_for_o2o_replay_and_eval_working_memory() {
        let details = |head: HeadMode, edge: bool, loops: usize| {
            let mut cfg = TrainConfig::for_arch("folo2-n");
            cfg.head = head;
            cfg.amp = false;
            cfg.v2_fdr_loops = Some(loops);
            cfg.v2_fdr_edge_sample = Some(edge);
            let mc = FoloV2Config::new("n", 80)
                .unwrap()
                .with_head(head)
                .with_fdr_loops(loops)
                .with_fdr_edge_sample(edge)
                .to_model_config()
                .unwrap();
            let req = AutoBatchRequest::from_train_config(&cfg, 80, 32, None, None, None)
                .unwrap()
                .with_model_config(mc);
            estimate_footprint_details(&req).unwrap()
        };
        let (o2m_off, o2m_on) = (details(HeadMode::O2m, false, 2), details(HeadMode::O2m, true, 2));
        let (o2o_off, o2o_on) = (details(HeadMode::O2o, false, 2), details(HeadMode::O2o, true, 2));
        // Shared weights: exact +1,280 params on both O2m and O2o (no double-counting).
        assert_eq!(o2m_on.fp.model_params - o2m_off.fp.model_params, 1_280);
        assert_eq!(o2o_on.fp.model_params - o2o_off.fp.model_params, 1_280);
        // Training activations: O2o replays edge_in + sampled_edge + edge_proj across all loops -> 2x delta.
        let o2m_act = o2m_on.fp.per_sample_bytes - o2m_off.fp.per_sample_bytes;
        let o2o_act = o2o_on.fp.per_sample_bytes - o2o_off.fp.per_sample_bytes;
        assert!(o2m_act > 0 && o2o_act == 2 * o2m_act, "o2m={o2m_act} o2o={o2o_act}");
        // Eval working memory includes edge_in (c_edge=8) + sampled_edge (4*c_edge=32) = 40 ch/anchor,
        // scaled by eval_forward_bytes / 2 and the 5/4 pool allowance.
        let eval_delta = o2m_on.eval_per_sample_bytes - o2m_off.eval_per_sample_bytes;
        assert_eq!(eval_delta, 8400 * 40 * 4 / 2 * 5 / 4);
        assert_eq!(o2o_on.eval_per_sample_bytes - o2o_off.eval_per_sample_bytes, eval_delta);
    }

    #[test]
    fn vit_multi_scale_divisible_upper_bound_accounts_for_padded_peak() {
        // imgsz=1280 with multi_scale=0.25 spans 960..=1600. 1600 (g=100) is window-divisible (FlashAttn),
        // while 1568 (g=98) triggers ViTDet padded 10x10 windows across 8 blocks with a real VRAM surcharge.
        let single_1600 = TrainConfig {
            imgsz: 1600,
            amp: true,
            v2_vit_backbone: Some("dinov2_s_reg4".into()),
            ..TrainConfig::for_arch("folo2-l")
        };
        let ms_1280 = TrainConfig { imgsz: 1280, multi_scale: 0.25, ..single_1600.clone() };
        let req_single =
            AutoBatchRequest::from_train_config(&single_1600, 80, 1000, None, None, None).unwrap();
        let req_ms = AutoBatchRequest::from_train_config(&ms_1280, 80, 1000, None, None, None).unwrap();
        assert_eq!(req_single.multi_scale_min_imgsz, None);
        assert!(!serde_json::to_string(&req_single).unwrap().contains("multi_scale_min_imgsz"));
        assert_eq!((req_ms.imgsz, req_ms.multi_scale_min_imgsz), (1600, Some(960)));

        let fp_1600 = estimate_training_footprint(&req_single).unwrap();
        let fp_1568 = estimate_training_footprint(&AutoBatchRequest {
            imgsz: 1568,
            multi_scale_min_imgsz: None,
            ..req_single.clone()
        })
        .unwrap();
        let fp_ms = estimate_training_footprint(&req_ms).unwrap();

        // Padded 1568 exceeds divisible 1600 in per-sample activation VRAM (8 padded attention blocks),
        // while 1600 keeps the larger peak single tensor; multi-scale takes the elementwise upper bound.
        assert!(
            fp_1568.per_sample_bytes > fp_1600.per_sample_bytes,
            "expected padded 1568 ({}) > divisible 1600 ({})",
            fp_1568.per_sample_bytes,
            fp_1600.per_sample_bytes
        );
        assert_eq!(fp_ms.per_sample_bytes, fp_1568.per_sample_bytes);
        assert_eq!(
            fp_ms.max_single_tensor_per_sample,
            fp_1600.max_single_tensor_per_sample.max(fp_1568.max_single_tensor_per_sample)
        );
        assert_eq!(fp_ms.fixed_bytes, fp_1600.fixed_bytes);
    }
}

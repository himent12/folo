//! The training configuration: docs/API.md's `TrainConfig` plus docs/MODEL.md §8.1's recipe keys.

use folo_data::AugmentConfig;
use folo_nn::lora::LoraTarget;
use folo_nn::optim::{
    AUTO_RULE, AUTO_V2_SCRATCH_LR0, AUTO_VIT_BACKBONE_LAYER_DECAY, AUTO_VIT_BACKBONE_LR_SCALE, AUTO_VIT_LR0,
    AUTO_VIT_MOMENTUM, AUTO_VIT_WARMUP_BIAS_LR, AUTO_VIT_WEIGHT_DECAY, MuonGeoMode, OptimContract, OptimKind,
    auto_optimizer_rule, effective_weight_decay,
};
use serde::{Deserialize, Serialize};

use super::TrackerConfig;
use crate::error::{Error, Result};
use crate::loss::{BoxLossKind, LossConfig};
use crate::model::HeadMode;

mod recipe;
mod validate;
pub use recipe::TrainRecipe;
pub use validate::resolve_device;

/// Default box loss gain paired with [`BoxLossKind::Rpiou`] in the unified FOLO training recipe (docs/MODEL.md §11.5).
pub const FOLO2_RPIOU_BOX_GAIN: f32 = 5.5;

/// Default cautious decoupled weight decay for the unified FOLO training recipe on SGD/MuSGD (docs/MODEL.md §11.5).
pub const FOLO2_CAUTIOUS_WEIGHT_DECAY: f64 = 0.004;

/// Default optimal-transport Wasserstein-1 weight paired with DFL (`loss.dfl_ot_weight`) in [`TrainConfig::for_arch`].
pub const DEFAULT_DFL_OT_WEIGHT: f32 = 0.25;

/// `optimizer`: `auto`, `sgd`, `adamw` or `musgd` (docs/MODEL.md §8.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimizerChoice {
    /// MuSGD for CNN runs (`auto_rule` 4–7; rule 6 raises `lr0` to `0.012` for `folo2-*` from scratch), and
    /// AdamW (`lr0 = 5e-4`, `wd = 0.05`, `backbone_lr_scale = 0.5`, `backbone_layer_decay = 0.85`) for
    /// ViT-backbone `folo2-*` runs (`auto_rule >= 7`), §8.2.
    #[default]
    Auto,
    /// SGD with Nesterov momentum.
    Sgd,
    /// AdamW (decoupled weight decay).
    Adamw,
    /// MuSGD: SGD plus a Muon (orthogonalised momentum) update on conv weights.
    Musgd,
}

/// Learning-rate decay schedule (`lr_schedule`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LrScheduleKind {
    /// Linear decay from `lr0` to `lr0 * lrf` after warmup (default).
    #[default]
    Linear,
    /// Cosine decay from `lr0` to `lr0 * lrf` after warmup.
    Cosine,
    /// Warmup–Stable–Decay: holds `lr0` on a plateau, then decays over the last `wsd_decay_fraction`.
    Wsd,
    /// OneCycleLR (Smith & Topin 2019): cosine rise then cosine anneal with inverse momentum cycling.
    OneCycle,
    /// Cosine annealing with warm restarts (SGDR) over `restarts_cycles` equal post-warmup cycles.
    CosineRestarts,
}

impl LrScheduleKind {
    /// Lowercase snake_case name matching serde and `folo.sched.type`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Cosine => "cosine",
            Self::Wsd => "wsd",
            Self::OneCycle => "one_cycle",
            Self::CosineRestarts => "cosine_restarts",
        }
    }

    /// Corresponding [`folo_nn::DecayKind`].
    pub fn into_decay_kind(self) -> folo_nn::DecayKind {
        match self {
            Self::Linear => folo_nn::DecayKind::Linear,
            Self::Cosine => folo_nn::DecayKind::Cosine,
            Self::Wsd => folo_nn::DecayKind::Wsd,
            Self::OneCycle => folo_nn::DecayKind::OneCycle,
            Self::CosineRestarts => folo_nn::DecayKind::CosineRestarts,
        }
    }
}

/// Decay tail shape for [`LrScheduleKind::Wsd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WsdTailKind {
    /// Half-cosine decay from `1.0` to `lrf` (default).
    #[default]
    Cosine,
    /// Linear decay from `1.0` to `lrf`.
    Linear,
    /// `1 - sqrt(u)` decay from `1.0` to `lrf`.
    Sqrt,
}

impl WsdTailKind {
    /// Corresponding [`folo_nn::WsdTail`].
    pub fn into_nn(self) -> folo_nn::WsdTail {
        match self {
            Self::Cosine => folo_nn::WsdTail::Cosine,
            Self::Linear => folo_nn::WsdTail::Linear,
            Self::Sqrt => folo_nn::WsdTail::Sqrt,
        }
    }
}

/// A training run's settings (docs/API.md's `TrainConfig` extended with docs/MODEL.md §8.1's recipe keys).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainConfig {
    /// Run name (informational).
    pub name: String,
    /// The dataset path or registered id (informational; `folo train --resume` reopens it from here).
    pub dataset: String,
    /// How `dataset` is read.
    pub data_format: folo_data::Format,
    /// Architecture, `folo-n` … `folo-x` or `folo2-n` … `folo2-x`.
    pub arch: String,
    /// Epochs, `1..=10000`.
    pub epochs: u32,
    /// Images per forward / backward, `1..=1024`.
    pub batch: usize,
    /// Square training and validation size: a multiple of 32, at least 64 (MODEL.md §8.1).
    pub imgsz: u32,
    /// `auto`, `cpu`, `gpu:<n>`, or for a local swarm `gpu:0,1,...` / `gpu:all`
    /// ([`resolve_devices`](super::resolve_devices)).
    pub device: String,
    /// Optimizer.
    pub optimizer: OptimizerChoice,
    /// Version of the `auto` rule (MODEL.md §8.2); missing in older configs defaults to 1.
    #[serde(default = "legacy_auto_rule")]
    pub auto_rule: u32,
    /// Base LR (ignored by `auto`).
    pub lr0: f64,
    /// Final LR fraction: the last iteration runs at `lr0 · lrf`.
    pub lrf: f64,
    /// SGD momentum / AdamW β1 (ignored by `auto`).
    pub momentum: f64,
    /// Weight decay before the batch scaling of §8.2.
    pub weight_decay: f64,
    /// Whether `weight_decay` (or `wd_eff`) was explicitly set (e.g. by [`TrainRecipe::Vit`] or `--set`),
    /// preventing `auto_rule >= 7` ViT auto-substitution from overriding explicit values like `0.0005` / `0.004`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub weight_decay_explicit: bool,
    /// Warmup length in epochs (§8.4).
    pub warmup_epochs: f64,
    /// Warmup floor in iterations (0 by default; missing in older configs defaults to 100).
    #[serde(default = "legacy_warmup_floor")]
    pub warmup_floor: u64,
    /// Momentum / β1 at the start of warmup.
    pub warmup_momentum: f64,
    /// `bias`-group LR at the start of warmup (0 under `auto`).
    pub warmup_bias_lr: f64,
    /// Cosine instead of linear LR decay (legacy flag; preserved when `lr_schedule` is `Linear`).
    pub cos_lr: bool,
    /// Learning-rate decay schedule (`linear`, `cosine`, `wsd`, `one_cycle`, `cosine_restarts`).
    pub lr_schedule: LrScheduleKind,
    /// Decay-phase fraction in `0.01..=0.95` for [`LrScheduleKind::Wsd`] (default `0.2`).
    pub wsd_decay_fraction: f32,
    /// Decay tail shape for [`LrScheduleKind::Wsd`] (`cosine`, `linear`, `sqrt`; default `cosine`).
    pub wsd_tail: WsdTailKind,
    /// Number of equal post-warmup cosine cycles for [`LrScheduleKind::CosineRestarts`] (default `2`).
    pub restarts_cycles: usize,
    /// Nominal batch: gradients accumulate over `max(round(nbs / batch), 1)` batches.
    pub nbs: usize,
    /// Keep an EMA of the weights for validation, checkpoints and export (§8.5).
    pub ema: bool,
    /// EMA decay schedule (`legacy` exponential ramp or `power` for `PC-PEMA`).
    pub ema_mode: folo_nn::EmaMode,
    /// A fine-tune's EMA window as a fraction of its optimizer steps (§8.5); missing in older configs defaults to 0.
    #[serde(default = "f64::default")]
    pub ema_run_fraction: f64,
    /// Global gradient-norm clip; `0` disables it.
    pub clip_grad_norm: f64,
    /// Mixed-precision training (docs/MODEL.md §8.8).
    pub amp: bool,
    /// Detection head (`o2m` or dual `o2o`, docs/MODEL.md §6.6).
    pub head: HeadMode,
    /// `head = "o2o"` only: epochs for which the one-to-one branch's inputs stay attached.
    pub o2o_attached_epochs: u32,
    /// `head = "o2o"` only: whether the one-to-one branch inherits `loss.tal` (missing in older configs: `false`).
    #[serde(default = "bool::default")]
    pub o2o_keeps_tal: bool,
    /// Stop after this many epochs without a fitness gain.
    pub patience: u32,
    /// Seed of the initial weights, the epoch order and the augmentation.
    pub seed: u64,
    /// Loader worker threads (`0` loads on the training thread).
    pub workers: usize,
    /// Base augmentation recipe, including scale jitter, `decay_epochs` and `close_mosaic` (docs/DATA.md).
    pub augment: AugmentConfig,
    /// Validation batch size; `0` means `2 · batch` (§8.7).
    pub val_batch: usize,
    /// Loss gains and assigner settings (docs/MODEL.md §7).
    pub loss: LossConfig,
    /// MuSGD step weights, class-branch LR factor and orthogonalisation schedule (missing in older configs: `ns5`).
    #[serde(default = "legacy_musgd_config")]
    pub musgd: MuSgdConfig,
    /// Whether the run started from pretrained weights (set by [`super::Trainer::new`]).
    pub transfer: bool,
    /// Initialize box logits for sub-cell objects on new runs from scratch (docs/MODEL.md §6.5).
    pub tiny_box_prior: bool,
    /// Train with signed DFL side distances. Inherit the source model's margin on transfer,
    /// otherwise default to zero. Set to 1–4 input pixels for objects smaller than a stride.
    pub dfl_margin: Option<u32>,
    /// Narrow the two interior box layers on FOLO-n. Inherit from a Nano checkpoint on transfer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compact_box: Option<bool>,
    /// FOLO v1 only: override classification-branch width `c_cls` (e.g. `80` when pretraining `folo-n` on Objects365 for full-head COCO transfer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cls_channels: Option<usize>,
    /// Dense distillation from a frozen teacher (docs/MODEL.md §8.9).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distill: Option<crate::loss::DistillConfig>,
    /// Decouple weight decay from SGD/MuSGD Nesterov momentum.
    pub decoupled_wd: bool,
    /// Cautious decoupled weight decay (`u · p > 0` mask) on SGD/MuSGD.
    pub cautious_wd: bool,
    /// Optional explicit effective weight decay overriding batch-scaled [`effective_weight_decay`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wd_eff: Option<f64>,
    /// Apply exact function-preserving Floor Conv+BN Gauge Normalization on `--weights` load.
    pub gauge_norm: bool,
    /// Freeze BatchNorm running stats during closed-mosaic epochs (automatically skips
    /// [`TrainConfig::ema_bn_recalibrate_batches`] on those epochs so EMA stats stay aligned).
    pub bn_freeze_close_mosaic: bool,
    /// Multiplier applied to `.cls` parameter groups' LR during closed-mosaic epochs.
    pub cls_lr_close_scale: f64,
    /// Differential learning-rate multiplier applied to `backbone.*` parameter groups.
    pub backbone_lr_scale: f64,
    /// Per-stage LR decay toward the input, in (0, 1]. One preserves flat backbone groups.
    #[serde(skip_serializing_if = "is_one")]
    pub backbone_layer_decay: f64,
    /// Whether `backbone_lr_scale` or `backbone_layer_decay` was explicitly set (e.g. by
    /// [`TrainRecipe::Vit`] or `--set`), preventing `auto_rule >= 7` ViT auto-substitution from
    /// overriding explicit `(1.0, 1.0)`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub backbone_lr_explicit: bool,
    /// Number of initial epochs during which `backbone.*` weights and BN running stats stay frozen
    /// ([`TrainConfig::ema_bn_recalibrate_batches`] also keeps `backbone.*` BN layers frozen in eval
    /// mode during these epochs).
    pub freeze_backbone_epochs: u32,
    /// Opt-in GPU auto-batch sizing before placing the model on a GPU in [`super::Trainer::new`].
    pub auto_batch: bool,
    /// Target fraction of dedicated VRAM for [`TrainConfig::auto_batch`] (valid in `0.25..=0.95`).
    pub auto_batch_target: f64,
    /// FOLO v2 only: override `FoloV2Config::plus` (`v2-Plus` high-capacity depth tier) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_plus: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::iou_head` (separate IoU quality branch) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_iou_head: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::spd_stem` (`SPD(2×2) + Conv1×1` stem) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_spd_stem: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::fullpad` (`FullPAD-Lite` FiLM gates) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_fullpad: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::fdr_loops` (Looped-FDR iterations, `0..=8`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_fdr_loops: Option<usize>,
    /// FOLO v2 only: override `FoloV2Config::mhc_neck` (Birkhoff neck context mixing) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_mhc_neck: Option<bool>,
    /// FOLO v2 only (spec 3): override `FoloV2Config::wide_p5` (wide-P5 channel reallocation) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_wide_p5: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::spatial_pe` (`DWConv5×5` PE in `HyperContext`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_spatial_pe: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::area_attn` (P4 Area Self-Attention `A2`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_area_attn: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::aifi_layers` (P5 AIFI encoder layers, `0..=4`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_aifi_layers: Option<usize>,
    /// FOLO v2 only: override `FoloV2Config::fdr_cls_ctx` (cls-context injection in `LoopedFdrHead`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_fdr_cls_ctx: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::fdr_edge_sample` (4-edge bilinear feature sampling in `LoopedFdrHead`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_fdr_edge_sample: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::vit_backbone` (`"dinov2_s"`, `"dinov2_s_reg4"`, `"dinov2_b"`,
    /// `"dinov2_b_reg4"`, `"dinov2_l_reg4"`, or `"vit_t"`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_vit_backbone: Option<String>,
    /// FOLO v2 only: override `FoloV2Config::convnext_backbone` (`"convnext_t"`, `"convnext_s"`, or
    /// `"convnext_b"`) when `Some`. Excludes `v2_vit_backbone`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_convnext_backbone: Option<String>,
    /// FOLO v2 only: override `FoloV2Config::sta_rich` (Rich-STA refinement of the ViT detail stream) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_sta_rich: Option<bool>,
    /// FOLO v2 only: override `FoloV2Config::sparse_refine_k` (`0` or `16..=512`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_sparse_refine_k: Option<usize>,
    /// FOLO v2 only: override `FoloV2Config::sparse_refine_layers` (`0..=4`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_sparse_refine_layers: Option<usize>,
    /// FOLO v2 only: override `FoloV2Config::sparse_refine_iter` (iterative per-layer multi-scale box
    /// re-sampling in `SparseQueryRefiner`, requiring `v2_sparse_refine_k > 0` and
    /// `v2_sparse_refine_layers >= 2`) when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_sparse_refine_iter: Option<bool>,
    /// Loss gain for FOLO v2's opt-in `iou_head` localization-quality branch (default `1.0`).
    pub iou_loss_gain: f32,
    /// Loss weight for the opt-in training-only auxiliary backbone supervision head (`AuxBackboneHead` on
    /// backbone `[P3, P4, P5]` for FOLO v1 and v2, `0.0` = disabled, valid `0.0..=10.0`; zero extra
    /// inference parameters or FLOPs).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub aux_head_gain: f32,
    /// FOLO v2 only: training-only intermediate-layer auxiliary deep supervision gain for `SparseQueryRefiner`
    /// (`x_1 .. x_{L-1}` when `sparse_refine_layers >= 2`; `0.0` = disabled, valid `0.0..=10.0`, omitted when `0.0`).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub sparse_aux_gain: f32,
    /// FOLO v2 only: training-only Contrastive Denoising Training (CDN) loss gain for `SparseQueryRefiner`
    /// (`0.0` = disabled, valid `0.0..=10.0`, omitted from JSON when `0.0`; zero inference parameters or latency).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub sparse_cdn_gain: f32,
    /// FOLO v2 only: paired positive + hard-negative CDN groups per image (`1..=10`, default `5`, omitted when default).
    #[serde(default = "default_sparse_cdn_groups", skip_serializing_if = "is_default_sparse_cdn_groups")]
    pub sparse_cdn_groups: usize,
    /// When starting from `--weights`, load `ema.*` weights (if present) instead of raw live weights.
    pub transfer_load_ema: bool,
    /// When starting from `--weights`, partially copy classification output rows whose class names
    /// match between the source checkpoint and target dataset (default `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub transfer_match_classes: bool,
    /// On a transfer run (`--weights`), clamp `warmup_bias_lr` to at most this value when `Some`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_bias_lr_cap: Option<f32>,
    /// Number of clean (non-mosaic) batches used to recalibrate EMA BatchNorm running stats at the
    /// close-mosaic transition and final epoch (`0` disables). Automatically skipped on closed-mosaic
    /// epochs when [`TrainConfig::bn_freeze_close_mosaic`] freezes BatchNorm layers, and keeps
    /// `backbone.*` BatchNorm layers frozen while `epoch < freeze_backbone_epochs`.
    pub ema_bn_recalibrate_batches: usize,
    /// Multi-scale training fraction in `0.0..=0.5` (`0.0` keeps fixed `imgsz`; e.g. `0.25` samples per-batch
    /// square sizes in multiples of 32 from `[0.75 * imgsz, 1.25 * imgsz]`).
    pub multi_scale: f32,
    /// Number of consecutive batches to hold each sampled multi-scale resolution (`>= 1`, default `1`).
    #[serde(default = "default_one")]
    pub multi_scale_interval: usize,
    /// Opt-in mid-epoch snapshot & progress log interval in global optimizer steps (`0` disables).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub save_every_steps: u64,
    /// Opt-in number of most-recent unfused epoch weight snapshots (`weights/epoch_NNN.folo`) to
    /// retain for SWA model soups (`0` disables, valid `0..=100`; omitted from JSON when `0`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub keep_last_epochs: u32,
    /// Opt-in class-balanced Repeat-Factor Sampling threshold `t` in `0.0..=1.0` (Gupta et al. 2019;
    /// `0.0` disables with zero overhead and is omitted from serialized JSON).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub repeat_factor_t: f32,
    /// Opt-in per-block gradient checkpointing for ViT and ConvNeXt backbones during training (default `false`;
    /// omitted from serialized JSON when `false`, no-op on CNN / v1 models, never saved in inference config).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grad_checkpoint: bool,
    /// Rank of a low-rank (LoRA) fine-tuning run on pretrained weights. `0` trains the whole model. Above 0, only the
    /// adapters of the layers in [`lora_target`](Self::lora_target) and the detection head train.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub lora_rank: usize,
    /// Strength of the adapters: their update is scaled by `lora_alpha / lora_rank`.
    #[serde(skip_serializing_if = "is_default_lora_alpha")]
    pub lora_alpha: f32,
    /// The backbone and neck layers that get adapters.
    #[serde(skip_serializing_if = "is_zero")]
    pub lora_target: LoraTarget,
    /// Also train the BatchNorm layers of the backbone and neck, weights and running statistics. By default they stay
    /// frozen like the other base weights.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lora_train_bn: bool,
    /// Write `weights/best.lora.folo` beside `best.folo`: the adapters and the head without the base weights.
    #[serde(skip_serializing_if = "Clone::clone")]
    pub lora_save_adapter: bool,
    /// Stop the run after this many seconds of training, with the status `stopped` and the reason `time_limit`. It ends
    /// with a whole epoch and can be resumed, and then the time counts again. The first epoch always ends. The
    /// learning rate still follows `epochs`. `None` has no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_time_secs: Option<f64>,
    /// Train on these classes only, given as names or ids of the dataset (`name:NAME` and `id:N` when both could be
    /// meant), numbered from 0 in the order of the dataset. Boxes of other classes are dropped in training and
    /// validation; their images stay as background. `None` keeps all classes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<String>>,
    /// Train and validate with all (kept) classes as one, `object`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub single_cls: bool,
    /// Share of the training images to use, above 0 and at most 1, chosen by `seed`. Validation keeps all its images.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub fraction: f64,
    /// Rectangular training batches: images of a similar shape share a batch, which has no more padding than they need
    /// (docs/DATA.md). For datasets of wide or tall images; the default trains on squares.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rect_train: bool,
    /// Weight of each class in the classification loss, one value `>= 0` per trained class, used as given. It
    /// multiplies the terms of objects and of background (docs/MODEL.md §7.4). `None` weights all classes the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cls_weights: Option<Vec<f32>>,
    /// Weights the classes by the number of their training boxes to the power of minus this, with a mean of 1: `1` is
    /// the inverse frequency, less is milder. In `0..=1`; `0` is off.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub auto_cls_weights: f64,
    /// Draw the plots of the run into its folder ([`TrainOptions::run_dir`](super::TrainOptions::run_dir)): the labels
    /// (`labels.png`), the first batch (`train_batch0.jpg`), the losses and metrics of all epochs (`results.png`), and the
    /// precision-recall curve, F1 curve and confusion matrices of the best epoch (docs/VISION.md).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub plots: bool,
    /// Extra records of the run for other tools (`results.csv`, TensorBoard, JSON lines, a webhook), all off.
    #[serde(skip_serializing_if = "is_zero")]
    pub trackers: TrackerConfig,
    /// Write what the run reads and starts from into [`START_RECORD_DIR`](super::START_RECORD_DIR) of its folder before
    /// the first step, and compare a resumed run with it (docs/FORMAT.md). Needs [`folo_data::open_recorded`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub start_record: bool,
}

const DEFAULT_LORA_ALPHA: f32 = 16.0;
fn is_default_lora_alpha(v: &f32) -> bool {
    *v == DEFAULT_LORA_ALPHA
}

/// `musgd.*` (docs/MODEL.md §8.2): Muon/SGD step weights, class-branch LR factor, orthogonalisation schedule,
/// geometric conditioning, NorMuon second-moment normalisation, and Cautious update masking.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MuSgdConfig {
    /// Weight of the orthogonalised (Muon) update.
    pub muon: f64,
    /// Weight of the SGD update of a conv weight.
    pub sgd: f64,
    /// LR factor of the head's class branches.
    pub cls_lr: f64,
    /// Muon orthogonalisation schedule (`polar4` default; missing in older configs reads as `ns5`).
    #[serde(default = "legacy_muon_ortho")]
    pub ortho: folo_nn::optim::MuonOrtho,
    /// Geometric conditioning mode (`legacy` default; `geo` = conv aspect + depthwise Polar LMO).
    #[serde(default)]
    pub geo: folo_nn::optim::MuonGeoMode,
    /// Opt-in NorMuon neuron-wise second-moment EMA decay `beta2` in `[0.0, 1.0)` (e.g. `0.95`; `None` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normuon_beta2: Option<f64>,
    /// Opt-in Cautious update masking (`u · g > 0` mask) on every MuSGD parameter group (default `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cautious: bool,
}

impl Default for MuSgdConfig {
    fn default() -> Self {
        let w = folo_nn::optim::MuSgdWeights::default();
        Self {
            muon: w.muon,
            sgd: w.sgd,
            cls_lr: super::MUSGD_CLS_LR_FACTOR,
            ortho: folo_nn::optim::MuonOrtho::default(),
            geo: folo_nn::optim::MuonGeoMode::default(),
            normuon_beta2: None,
            cautious: false,
        }
    }
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            dataset: String::new(),
            data_format: folo_data::Format::Auto,
            arch: "folo-n".into(),
            epochs: 100,
            batch: 16,
            imgsz: 640,
            device: "auto".into(),
            optimizer: OptimizerChoice::Auto,
            auto_rule: AUTO_RULE,
            lr0: 0.01,
            lrf: 0.01,
            momentum: 0.937,
            weight_decay: 0.0005,
            weight_decay_explicit: false,
            warmup_epochs: 3.0,
            warmup_floor: 0,
            warmup_momentum: 0.8,
            warmup_bias_lr: 0.1,
            cos_lr: false,
            lr_schedule: LrScheduleKind::Linear,
            wsd_decay_fraction: 0.2,
            wsd_tail: WsdTailKind::Cosine,
            restarts_cycles: 2,
            nbs: 64,
            ema: true,
            ema_mode: folo_nn::EmaMode::Legacy,
            ema_run_fraction: 0.25,
            clip_grad_norm: 10.0,
            amp: false,
            head: HeadMode::O2m,
            o2o_attached_epochs: 0,
            o2o_keeps_tal: true,
            patience: 100,
            seed: 0,
            workers: default_workers(),
            augment: AugmentConfig::default(),
            val_batch: 0,
            loss: LossConfig::default(),
            musgd: MuSgdConfig::default(),
            transfer: false,
            tiny_box_prior: false,
            dfl_margin: None,
            compact_box: None,
            cls_channels: None,
            distill: None,
            decoupled_wd: false,
            cautious_wd: false,
            wd_eff: None,
            gauge_norm: false,
            bn_freeze_close_mosaic: false,
            cls_lr_close_scale: 1.0,
            backbone_lr_scale: 1.0,
            backbone_layer_decay: 1.0,
            backbone_lr_explicit: false,
            freeze_backbone_epochs: 0,
            auto_batch: false,
            auto_batch_target: super::DEFAULT_AUTO_BATCH_UTILIZATION,
            v2_plus: None,
            v2_iou_head: None,
            v2_spd_stem: None,
            v2_fullpad: None,
            v2_fdr_loops: None,
            v2_mhc_neck: None,
            v2_wide_p5: None,
            v2_spatial_pe: None,
            v2_area_attn: None,
            v2_aifi_layers: None,
            v2_fdr_cls_ctx: None,
            v2_fdr_edge_sample: None,
            v2_vit_backbone: None,
            v2_convnext_backbone: None,
            v2_sta_rich: None,
            v2_sparse_refine_k: None,
            v2_sparse_refine_layers: None,
            v2_sparse_refine_iter: None,
            iou_loss_gain: 1.0,
            aux_head_gain: 0.0,
            sparse_aux_gain: 0.0,
            sparse_cdn_gain: 0.0,
            sparse_cdn_groups: default_sparse_cdn_groups(),
            transfer_load_ema: false,
            transfer_match_classes: false,
            transfer_bias_lr_cap: None,
            ema_bn_recalibrate_batches: 0,
            multi_scale: 0.0,
            multi_scale_interval: 1,
            save_every_steps: 0,
            keep_last_epochs: 0,
            repeat_factor_t: 0.0,
            grad_checkpoint: false,
            lora_rank: 0,
            lora_alpha: DEFAULT_LORA_ALPHA,
            lora_target: LoraTarget::default(),
            lora_train_bn: false,
            lora_save_adapter: true,
            max_time_secs: None,
            classes: None,
            single_cls: false,
            fraction: 1.0,
            rect_train: false,
            cls_weights: None,
            auto_cls_weights: 0.0,
            plots: false,
            trackers: TrackerConfig::default(),
            start_record: false,
        }
    }
}

/// An `f32` as the `f64` of its shortest decimal form (`0.01f32` → `0.01`).
pub fn f32_decimal(v: f32) -> f64 {
    v.to_string().parse().unwrap_or(v as f64)
}

fn legacy_warmup_floor() -> u64 {
    folo_nn::WARMUP_FLOOR
}
fn legacy_auto_rule() -> u32 {
    1
}
fn legacy_muon_ortho() -> folo_nn::optim::MuonOrtho {
    folo_nn::optim::MuonOrtho::Ns5
}
fn legacy_musgd_config() -> MuSgdConfig {
    MuSgdConfig { ortho: legacy_muon_ortho(), ..MuSgdConfig::default() }
}
fn is_one(v: &f64) -> bool {
    *v == 1.0
}
fn one() -> f64 {
    1.0
}

fn default_one() -> usize {
    1
}
fn default_sparse_cdn_groups() -> usize {
    crate::model::v2::DEFAULT_SPARSE_CDN_GROUPS
}
fn is_default_sparse_cdn_groups(v: &usize) -> bool {
    *v == default_sparse_cdn_groups()
}
fn is_zero<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// `min(available cores, 16)`.
pub fn default_workers() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get().min(16))
}

/// What the optimizer settings resolve to for a given training set (docs/MODEL.md §8.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedOptim {
    /// SGD, AdamW or MuSGD.
    pub kind: OptimKind,
    /// Base LR of every group.
    pub lr0: f64,
    /// SGD μ / AdamW β1 after warmup.
    pub momentum: f64,
    /// `bias`-group LR at iteration 0.
    pub warmup_bias_lr: f64,
    /// MuSGD's step weights (used only by MuSGD).
    pub musgd: folo_nn::optim::MuSgdWeights,
}

impl TrainConfig {
    /// Default training configuration for `arch` (`"folo-*"` or `"folo2-*"`, docs/MODEL.md §11.5).
    pub fn for_arch(arch: impl Into<String>) -> Self {
        Self::for_arch_and_optimizer(arch, OptimizerChoice::Auto)
    }
    /// Like [`TrainConfig::for_arch`], respecting an explicit [`OptimizerChoice`].
    pub fn for_arch_and_optimizer(arch: impl Into<String>, optimizer: OptimizerChoice) -> Self {
        let mut cfg = Self { arch: arch.into(), optimizer, ..Self::default() };
        (
            cfg.musgd.geo,
            cfg.loss.tal.eps_free,
            cfg.loss.box_loss,
            cfg.loss.box_gain,
            cfg.loss.dfl_ot_weight,
        ) = (MuonGeoMode::Geo, true, BoxLossKind::Rpiou, FOLO2_RPIOU_BOX_GAIN, DEFAULT_DFL_OT_WEIGHT);
        if optimizer != OptimizerChoice::Adamw {
            (cfg.decoupled_wd, cfg.cautious_wd, cfg.weight_decay) = (true, true, FOLO2_CAUTIOUS_WEIGHT_DECAY);
        }
        cfg
    }
    /// The API.md `TrainConfig` mapped onto the trainer's.
    pub fn from_api(c: &folo_api::TrainConfig) -> Result<Self> {
        Self::from_api_with_arch(c, None)
    }
    /// Like [`TrainConfig::from_api`], with an optional architecture override (e.g. `"folo2-n"`).
    pub fn from_api_with_arch(c: &folo_api::TrainConfig, arch_override: Option<&str>) -> Result<Self> {
        let opt = match c.optimizer {
            folo_api::Optimizer::Auto => OptimizerChoice::Auto,
            folo_api::Optimizer::Sgd => OptimizerChoice::Sgd,
            folo_api::Optimizer::Adamw => OptimizerChoice::Adamw,
            folo_api::Optimizer::Musgd => OptimizerChoice::Musgd,
            folo_api::Optimizer::Unknown => {
                return Err(Error::Config(
                    "optimizer: unknown value (this build knows auto, sgd, adamw and musgd)".into(),
                ));
            }
        };
        let (base, a) =
            (Self::for_arch_and_optimizer(arch_override.unwrap_or(c.arch.as_str()), opt), &c.augment);
        let mut cfg = Self {
            name: c.name.clone(),
            dataset: c.dataset_id.clone(),
            epochs: c.epochs,
            batch: c.batch as usize,
            imgsz: c.imgsz,
            device: c.device.clone(),
            lr0: f32_decimal(c.lr0),
            amp: c.amp,
            head: match c.head {
                folo_api::Head::O2m => HeadMode::O2m,
                folo_api::Head::O2o => HeadMode::O2o,
            },
            seed: c.seed,
            augment: AugmentConfig {
                mosaic: a.mosaic,
                mixup: a.mixup,
                hsv: a.hsv,
                fliplr: a.fliplr,
                scale: a.scale,
                translate: a.translate,
                close_mosaic: a.close_mosaic,
                ..AugmentConfig::default()
            },
            ..base
        };
        cfg.cos_lr = c.cos_lr.unwrap_or(cfg.cos_lr);
        cfg.patience = c.patience.unwrap_or(cfg.patience);
        cfg.lrf = c.lrf.map_or(cfg.lrf, f32_decimal);
        cfg.warmup_epochs = c.warmup_epochs.map_or(cfg.warmup_epochs, f32_decimal);
        Ok(cfg)
    }
    /// Whether training batches differ in height or width.
    pub(crate) fn varies_batch_size(&self) -> bool {
        self.multi_scale > 0.0 || self.rect_train
    }
    /// Whether `arch` selects a FOLO v2-Iso model (`folo2-n` … `folo2-x`).
    pub fn is_v2(&self) -> bool {
        self.arch.starts_with("folo2-")
    }
    /// The scale letter of `arch` (`folo-n` or `folo2-n` → `n`).
    pub fn scale(&self) -> Result<&str> {
        super::auto_batch::parse_scale(&self.arch)
    }

    /// Effective LR schedule: honours legacy `cos_lr = true` when `lr_schedule` is left at `Linear`.
    pub fn effective_lr_schedule(&self) -> LrScheduleKind {
        if self.lr_schedule == LrScheduleKind::Linear && self.cos_lr {
            LrScheduleKind::Cosine
        } else {
            self.lr_schedule
        }
    }

    /// `accumulate = max(round(nbs / batch), 1)`.
    pub fn accumulate(&self) -> usize {
        folo_nn::optim::accumulate_steps(self.nbs, self.batch)
    }

    /// The validation batch: `val_batch`, or `2 · batch` when it is 0.
    pub fn val_batch(&self) -> usize {
        if self.val_batch == 0 { 2 * self.batch } else { self.val_batch }
    }

    /// docs/API.md's `Run.resolved`: what this config trains with on `n_train` images of `num_classes` classes.
    pub fn resolved_train(&self, n_train: usize, num_classes: usize) -> folo_api::ResolvedTrain {
        let accumulate = self.accumulate();
        let spe = n_train.div_ceil(self.batch.max(1)).div_ceil(accumulate);
        self.resolve_optimizer(n_train, num_classes).to_api(self, accumulate, spe as u64)
    }

    /// Whether `optimizer: auto` resolves to the AdamW + LLRD rule that ViT and ConvNeXt backbones share
    /// (`auto_rule >= 7`, docs/MODEL.md §8.2).
    pub fn uses_auto_vit(&self) -> bool {
        self.optimizer == OptimizerChoice::Auto
            && self.auto_rule >= 7
            && (self.v2_vit_backbone.is_some() || self.v2_convnext_backbone.is_some())
    }

    /// Effective `(backbone_lr_scale, backbone_layer_decay)` after applying the `auto` rule 7 defaults of ViT and ConvNeXt runs.
    ///
    /// Explicit user overrides (including explicit `1.0` when `backbone_lr_explicit` is set) are preserved verbatim.
    pub fn resolved_backbone_lr(&self) -> (f64, f64) {
        if self.uses_auto_vit()
            && !self.backbone_lr_explicit
            && self.backbone_lr_scale == 1.0
            && self.backbone_layer_decay == 1.0
        {
            (AUTO_VIT_BACKBONE_LR_SCALE, AUTO_VIT_BACKBONE_LAYER_DECAY)
        } else {
            (self.backbone_lr_scale, self.backbone_layer_decay)
        }
    }

    /// The optimizer this config trains with on `n_train` images of `num_classes` classes (§8.2 `auto`).
    pub fn resolve_optimizer(&self, n_train: usize, num_classes: usize) -> ResolvedOptim {
        let configured = folo_nn::optim::MuSgdWeights { muon: self.musgd.muon, sgd: self.musgd.sgd };
        let mut resolved = match self.optimizer {
            OptimizerChoice::Auto if self.uses_auto_vit() => ResolvedOptim {
                kind: OptimKind::AdamW,
                lr0: AUTO_VIT_LR0,
                momentum: AUTO_VIT_MOMENTUM,
                warmup_bias_lr: AUTO_VIT_WARMUP_BIAS_LR,
                musgd: configured,
            },
            OptimizerChoice::Auto => {
                let a = auto_optimizer_rule(
                    self.auto_rule,
                    n_train,
                    self.batch,
                    self.nbs,
                    self.epochs as usize,
                    num_classes,
                );
                ResolvedOptim {
                    kind: a.kind,
                    lr0: if self.auto_rule >= 6 && !self.transfer && self.is_v2() {
                        AUTO_V2_SCRATCH_LR0
                    } else {
                        a.lr0
                    },
                    momentum: a.momentum,
                    warmup_bias_lr: a.warmup_bias_lr,
                    musgd: if self.auto_rule >= 5 && !self.transfer {
                        folo_nn::optim::AUTO_MUSGD_SCRATCH_WEIGHTS
                    } else {
                        configured
                    },
                }
            }
            opt => ResolvedOptim {
                kind: match opt {
                    OptimizerChoice::Sgd => OptimKind::Sgd,
                    OptimizerChoice::Musgd => OptimKind::MuSgd,
                    _ => OptimKind::AdamW,
                },
                lr0: self.lr0,
                momentum: self.momentum,
                warmup_bias_lr: self.warmup_bias_lr,
                musgd: configured,
            },
        };
        if self.transfer
            && let Some(cap) = self.transfer_bias_lr_cap
        {
            resolved.warmup_bias_lr = resolved.warmup_bias_lr.min(f32_decimal(cap));
        }
        resolved
    }

    /// The warmup length `W` of docs/MODEL.md §8.4 in iterations (`0` for [`LrScheduleKind::OneCycle`],
    /// which manages its own cosine rise via `pct_start` / `div_factor`).
    pub fn warmup_iters(&self, steps_per_epoch: u64) -> u64 {
        if self.effective_lr_schedule() == LrScheduleKind::OneCycle {
            return 0;
        }
        folo_nn::warmup_iters_floor(
            self.warmup_epochs,
            self.epochs as u64,
            steps_per_epoch,
            self.warmup_floor,
        )
    }

    /// The effective weight decay actually passed to the optimizer and recorded in run metadata.
    pub fn effective_wd(&self, accumulate: usize) -> f64 {
        self.wd_eff
            .unwrap_or_else(|| effective_weight_decay(self.weight_decay, self.batch, accumulate, self.nbs))
    }

    /// Resolved `(decoupled_wd, cautious_wd, effective_wd)` for `resolved_kind`.
    pub(crate) fn resolved_wd_mode(&self, kind: OptimKind, acc: usize) -> (bool, bool, f64) {
        if self.uses_auto_vit() && kind == OptimKind::AdamW {
            let untouched_default = (self.weight_decay - FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12
                || (self.weight_decay - 0.0005).abs() < 1e-12;
            let wd = if self.wd_eff.is_none() && !self.weight_decay_explicit && untouched_default {
                effective_weight_decay(AUTO_VIT_WEIGHT_DECAY, self.batch, acc, self.nbs)
            } else {
                self.effective_wd(acc)
            };
            return (false, false, wd);
        }
        if self.optimizer == OptimizerChoice::Auto
            && self.auto_rule <= 3
            && kind == OptimKind::AdamW
            && self.cautious_wd
        {
            let wd =
                if self.wd_eff.is_none() && (self.weight_decay - FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12 {
                    effective_weight_decay(0.0005, self.batch, acc, self.nbs)
                } else {
                    self.effective_wd(acc)
                };
            return (false, false, wd);
        }
        (self.decoupled_wd, self.cautious_wd, self.effective_wd(acc))
    }

    /// The EMA's `(decay, tau)` in a run of `total_iters` optimizer steps (docs/MODEL.md §8.5).
    pub fn ema_params(&self, total_iters: u64) -> (f64, f64) {
        if self.transfer {
            folo_nn::ema_for_run(total_iters, self.ema_run_fraction)
        } else {
            (folo_nn::EMA_DECAY, folo_nn::EMA_TAU)
        }
    }
}

impl ResolvedOptim {
    /// docs/API.md's `Run.resolved` of a run with `cfg` that resolved to `self`.
    pub fn to_api(&self, cfg: &TrainConfig, accumulate: usize, spe: u64) -> folo_api::ResolvedTrain {
        let ema = (cfg.ema && cfg.ema_mode == folo_nn::EmaMode::Legacy)
            .then(|| cfg.ema_params(cfg.epochs as u64 * spe));
        folo_api::ResolvedTrain {
            optimizer: match self.kind {
                OptimKind::Sgd => folo_api::ResolvedOptimizer::Sgd,
                OptimKind::AdamW => folo_api::ResolvedOptimizer::Adamw,
                OptimKind::MuSgd => folo_api::ResolvedOptimizer::Musgd,
            },
            lr0: self.lr0,
            lrf: cfg.lrf,
            cos_lr: cfg.effective_lr_schedule() == LrScheduleKind::Cosine,
            momentum: self.momentum,
            betas: (self.kind == OptimKind::AdamW).then_some([self.momentum, folo_nn::optim::DEFAULT_BETA2]),
            weight_decay: cfg.resolved_wd_mode(self.kind, accumulate).2,
            batch: cfg.batch as u32,
            accumulate: accumulate as u32,
            nbs: cfg.nbs as u32,
            optimizer_steps_per_epoch: spe,
            warmup_iters: cfg.warmup_iters(spe),
            warmup_epochs: cfg.warmup_epochs,
            warmup_momentum: cfg.warmup_momentum,
            warmup_bias_lr: self.warmup_bias_lr,
            close_mosaic: Some(cfg.augment.close_mosaic_epochs(cfg.epochs)),
            ema_decay: ema.map(|e| e.0),
            ema_tau: ema.map(|e| e.1),
            musgd: (self.kind == OptimKind::MuSgd).then_some(folo_api::ResolvedMusgd {
                muon: self.musgd.muon,
                sgd: self.musgd.sgd,
                cls_lr: cfg.musgd.cls_lr,
            }),
        }
    }

    /// The `Run.resolved` of a run folder's `config.json` ([`super::Trainer::run_config`]).
    pub fn from_run_config(v: &serde_json::Value) -> Option<folo_api::ResolvedTrain> {
        let close_mosaic = v.get("close_mosaic_epochs").and_then(|x| x.as_u64()).map(|n| n as u32);
        if let Some(mut r) =
            v.get("resolved").and_then(|r| serde_json::from_value::<folo_api::ResolvedTrain>(r.clone()).ok())
        {
            r.close_mosaic = r.close_mosaic.or(close_mosaic);
            if r.ema_decay.is_none()
                && let Some(t) =
                    v.get("train").and_then(|t| serde_json::from_value::<TrainConfig>(t.clone()).ok())
                && t.ema
                && t.ema_mode == folo_nn::EmaMode::Legacy
            {
                let (d, tau) = t.ema_params(t.epochs as u64 * r.optimizer_steps_per_epoch);
                (r.ema_decay, r.ema_tau) = (Some(d), Some(tau));
            }
            return Some(r);
        }
        let (o, train) =
            (v.get("optimizer")?, serde_json::from_value::<TrainConfig>(v.get("train")?.clone()).ok()?);
        let (f, n) =
            (|k: &str| o.get(k).and_then(|x| x.as_f64()), |k: &str| v.get(k).and_then(|x| x.as_u64()));
        let kind = match o.get("type")?.as_str()? {
            "sgd" => OptimKind::Sgd,
            "adamw" => OptimKind::AdamW,
            "musgd" => OptimKind::MuSgd,
            _ => return None,
        };
        let res = Self {
            kind,
            lr0: f("lr0")?,
            momentum: f("momentum")?,
            warmup_bias_lr: f("warmup_bias_lr")?,
            musgd: train.resolve_optimizer(0, 1).musgd,
        };
        let mut r = res.to_api(&train, n("accumulate")? as usize, n("steps_per_epoch")?);
        (r.weight_decay, r.warmup_iters, r.close_mosaic, r.musgd) = (
            f("weight_decay").unwrap_or(r.weight_decay),
            n("warmup_iters").unwrap_or(r.warmup_iters),
            close_mosaic.or(r.close_mosaic),
            None,
        );
        Some(r)
    }
}

/// MuSGD's step weights and class-head LR factor as an optimizer holds them.
pub(super) fn musgd_in_use(c: &OptimContract, recipe: f64) -> folo_api::ResolvedMusgd {
    let w = c.musgd.unwrap_or_default();
    let lrs = c.groups.iter().find_map(|g| {
        let plain = g.name.strip_suffix(".cls")?;
        Some((c.groups.iter().find(|b| b.name == plain)?.lr, g.lr))
    });
    let cls_lr = match lrs {
        Some((base, cls)) if base > 0.0 && base * recipe != cls => cls / base,
        _ => recipe,
    };
    folo_api::ResolvedMusgd { muon: w.muon, sgd: w.sgd, cls_lr }
}

#[cfg(test)]
mod tests;

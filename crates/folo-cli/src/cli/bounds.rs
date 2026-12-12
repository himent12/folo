//! Shared numeric validation bounds for CLI arguments, read by both runtime validation and `folo describe`.

use serde_json::{Map, Value, json};

/// A numeric bound value (unsigned integer or finite float) serialized without spurious `.0` on integers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundValue {
    /// An unsigned integer bound.
    Int(u64),
    /// A floating-point bound.
    Float(f64),
}

impl BoundValue {
    fn to_json(self) -> Value {
        match self {
            Self::Int(v) => json!(v),
            Self::Float(v) => json!(v),
        }
    }

    fn as_f64(self) -> f64 {
        match self {
            Self::Int(n) => n as f64,
            Self::Float(f) => f,
        }
    }
}

/// Validated numeric bounds for a CLI argument, shared between runtime checks and `folo describe`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericBounds {
    /// Lower bound, if any.
    pub min: Option<BoundValue>,
    /// Upper bound, if any.
    pub max: Option<BoundValue>,
    /// Whether `min` is inclusive (`>=`) rather than strictly exclusive (`>`).
    pub min_inclusive: bool,
    /// Whether `max` is inclusive (`<=`) rather than strictly exclusive (`<`).
    pub max_inclusive: bool,
    /// Required integer divisor, if any (e.g. `32` for network stride).
    pub multiple_of: Option<u64>,
}

impl NumericBounds {
    const fn new(
        min: Option<BoundValue>,
        max: Option<BoundValue>,
        min_inclusive: bool,
        max_inclusive: bool,
        multiple_of: Option<u64>,
    ) -> Self {
        Self { min, max, min_inclusive, max_inclusive, multiple_of }
    }

    /// Inclusive integer range `[min..=max]`.
    pub const fn int_range(min: u64, max: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), Some(BoundValue::Int(max)), true, true, None)
    }

    /// Lower-bounded integer `[>= min]`.
    pub const fn int_min(min: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), None, true, true, None)
    }

    /// Inclusive integer range `[min..=max]` restricted to multiples of `step`.
    pub const fn int_range_multiple(min: u64, max: u64, step: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), Some(BoundValue::Int(max)), true, true, Some(step))
    }

    /// Lower-bounded integer `[>= min]` restricted to multiples of `step`.
    pub const fn int_min_multiple(min: u64, step: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), None, true, true, Some(step))
    }

    /// Floating-point range with configurable endpoint inclusivity.
    pub const fn float_range(min: f64, min_inclusive: bool, max: f64, max_inclusive: bool) -> Self {
        Self::new(
            Some(BoundValue::Float(min)),
            Some(BoundValue::Float(max)),
            min_inclusive,
            max_inclusive,
            None,
        )
    }

    /// Lower-bounded finite float `[>= min]` or `(> min)`.
    pub const fn float_min(min: f64, min_inclusive: bool) -> Self {
        Self::new(Some(BoundValue::Float(min)), None, min_inclusive, true, None)
    }

    /// Whether an unsigned integer value satisfies these bounds.
    pub fn contains_u64(self, v: u64) -> bool {
        let min_ok = self.min.is_none_or(|b| match b {
            BoundValue::Int(lo) => {
                if self.min_inclusive {
                    v >= lo
                } else {
                    v > lo
                }
            }
            BoundValue::Float(lo) if !lo.is_finite() => false,
            BoundValue::Float(lo) if lo < 0.0 => true,
            BoundValue::Float(0.0) => self.min_inclusive || v > 0,
            BoundValue::Float(lo) => {
                let floor = lo.floor();
                floor < u64::MAX as f64 && {
                    let k = floor as u64;
                    if lo == floor && self.min_inclusive { v >= k } else { v > k }
                }
            }
        });
        let max_ok = self.max.is_none_or(|b| match b {
            BoundValue::Int(hi) => {
                if self.max_inclusive {
                    v <= hi
                } else {
                    v < hi
                }
            }
            BoundValue::Float(hi) if !hi.is_finite() || hi < 0.0 => false,
            BoundValue::Float(0.0) => self.max_inclusive && v == 0,
            BoundValue::Float(hi) => {
                let floor = hi.floor();
                floor >= u64::MAX as f64 || {
                    let k = floor as u64;
                    if hi == floor && !self.max_inclusive { v < k } else { v <= k }
                }
            }
        });
        min_ok && max_ok && self.multiple_of.is_none_or(|step| step > 0 && v.is_multiple_of(step))
    }

    /// Whether a finite floating-point value satisfies these bounds (`NaN` and infinities always fail).
    pub fn contains_f64(self, v: f64) -> bool {
        if !v.is_finite() {
            return false;
        }
        let min_ok = self.min.is_none_or(|b| {
            let lo = b.as_f64();
            lo.is_finite() && if self.min_inclusive { v >= lo } else { v > lo }
        });
        let max_ok = self.max.is_none_or(|b| {
            let hi = b.as_f64();
            hi.is_finite() && if self.max_inclusive { v <= hi } else { v < hi }
        });
        min_ok && max_ok && self.multiple_of.is_none_or(|step| step > 0 && (v % step as f64) == 0.0)
    }

    /// Serializes active bounds as a JSON object (`minimum`/`exclusive_minimum`, `maximum`/`exclusive_maximum`, `multiple_of`).
    pub fn to_json(self) -> Value {
        let mut map = Map::new();
        if let Some(min) = self.min {
            map.insert(
                if self.min_inclusive { "minimum" } else { "exclusive_minimum" }.into(),
                min.to_json(),
            );
        }
        if let Some(max) = self.max {
            map.insert(
                if self.max_inclusive { "maximum" } else { "exclusive_maximum" }.into(),
                max.to_json(),
            );
        }
        if let Some(step) = self.multiple_of {
            map.insert("multiple_of".into(), json!(step));
        }
        Value::Object(map)
    }
}

/// Unit interval `[0..=1]` (confidence thresholds, IoU thresholds, probabilities).
pub const UNIT_INTERVAL: NumericBounds = NumericBounds::float_range(0.0, true, 1.0, true);
/// Positive integer `[>= 1]` (batch sizes, max detections, image counts, 1-based offsets).
pub const POSITIVE_INT: NumericBounds = NumericBounds::int_min(1);
/// Non-negative integer `[>= 0]` (optional counts, horizons, or intervals where `0` disables).
pub const NON_NEGATIVE_INT: NumericBounds = NumericBounds::int_min(0);
/// Non-negative finite float `[>= 0]`.
pub const NON_NEGATIVE_FLOAT: NumericBounds = NumericBounds::float_min(0.0, true);
/// Strictly positive finite float `(> 0)` (e.g. TTA scale multipliers).
pub const POSITIVE_FLOAT: NumericBounds = NumericBounds::float_min(0.0, false);
/// Half-open unit interval `[0, 1)` (SAHI tile overlap ratio).
pub const TILE_OVERLAP: NumericBounds = NumericBounds::float_range(0.0, true, 1.0, false);

/// Network stride divisor for square input sizes.
pub const IMGSZ_STRIDE: u64 = 32;
/// Maximum square input size for inference, ONNX export, quantization, and synthetic generation.
pub const INFER_IMGSZ_MAX: u32 = 8192;

/// Square input size for `predict`, `export`, and `quantize`: `32..=8192`, multiple of 32.
pub const INFER_IMGSZ: NumericBounds =
    NumericBounds::int_range_multiple(IMGSZ_STRIDE, INFER_IMGSZ_MAX as u64, IMGSZ_STRIDE);
/// Square input size for `val`: `>= 32`, multiple of 32.
pub const VAL_IMGSZ: NumericBounds = NumericBounds::int_min_multiple(IMGSZ_STRIDE, IMGSZ_STRIDE);

/// `folo train --epochs`.
pub const TRAIN_EPOCHS: NumericBounds = NumericBounds::int_range(1, 10_000);
/// `folo train --auto-batch-target`.
pub const TRAIN_AUTO_BATCH_TARGET: NumericBounds = NumericBounds::float_range(
    folo_vision::train::MIN_AUTO_BATCH_UTILIZATION,
    true,
    folo_vision::train::MAX_AUTO_BATCH_UTILIZATION,
    true,
);
/// `folo train --imgsz`.
pub const TRAIN_IMGSZ: NumericBounds = NumericBounds::int_range_multiple(64, 4096, IMGSZ_STRIDE);
/// `folo train --lr0`.
pub const TRAIN_LR0: NumericBounds = NumericBounds::float_range(0.0, false, 10.0, false);
/// `folo train --lrf`.
pub const TRAIN_LRF: NumericBounds = NumericBounds::float_range(0.0, false, 1.0, true);
/// `folo train --scale`.
pub const TRAIN_SCALE: NumericBounds = NumericBounds::float_range(0.0, true, 1.0, false);
/// `folo train --cloud --max-hours`.
pub const CLOUD_MAX_HOURS: NumericBounds = NumericBounds::float_range(0.25, true, 720.0, true);
/// `folo train --cloud --disk-gb`.
pub const CLOUD_DISK_GB: NumericBounds = NumericBounds::int_range(10, 4096);
/// `folo train --cloud --swarm-size`.
pub const CLOUD_SWARM_SIZE: NumericBounds = NumericBounds::int_range(1, folo_api::MAX_SWARM_SIZE as u64);
/// `folo train --cloud --max-preempt-retries`.
pub const CLOUD_MAX_PREEMPT_RETRIES: NumericBounds =
    NumericBounds::int_range(0, folo_server::store::MAX_PREEMPT_RETRIES as u64);

/// `folo quantize --tail` (open interval `(0, 0.5)`).
pub const QUANTIZE_TAIL: NumericBounds = NumericBounds::float_range(0.0, false, 0.5, false);

/// `folo dataset synth --images`.
pub const SYNTH_IMAGES: NumericBounds = NumericBounds::int_range(1, 1_000_000);
/// `folo dataset synth --imgsz`.
pub const SYNTH_IMGSZ: NumericBounds = NumericBounds::int_range(32, INFER_IMGSZ_MAX as u64);

/// `folo label start --batch`.
pub const LABEL_BATCH: NumericBounds = NumericBounds::int_range(1, 16);
/// `folo label start --parallel`.
pub const LABEL_PARALLEL: NumericBounds = NumericBounds::int_range(1, 8);
/// `folo label status --log`.
pub const LABEL_LOG: NumericBounds = NumericBounds::int_range(0, 50);
/// `folo label images --limit`.
pub const LABEL_LIMIT: NumericBounds = NumericBounds::int_range(1, 1000);
/// `folo label view --size`.
pub const LABEL_VIEW_SIZE: NumericBounds = NumericBounds::int_range(256, 1568);
/// `folo label export --val-fraction`.
pub const LABEL_VAL_FRACTION: NumericBounds = NumericBounds::float_range(0.0, true, 0.5, true);

/// `folo serve --port` (`0..=65535`; `0` picks a free port).
pub const SERVE_PORT: NumericBounds = NumericBounds::int_range(0, u16::MAX as u64);

/// `folo dataset check --dhash-threshold` (64-bit Hamming distance `0..=64`).
pub const DHASH_THRESHOLD: NumericBounds = NumericBounds::int_range(0, 64);

/// `folo bench create --max-images` / `--images`.
pub const BENCH_MAX_IMAGES: NumericBounds = NumericBounds::int_range(1, 5000);
/// `folo bench create --generated --imgsz`.
pub const BENCH_GENERATED_IMGSZ: NumericBounds = NumericBounds::int_range(
    folo_server::bench::GENERATED_MIN_IMGSZ as u64,
    folo_server::bench::GENERATED_MAX_IMGSZ as u64,
);
/// `folo bench create --seed` (exact JS safe integer limit `2^53 - 1`).
pub const BENCH_SEED: NumericBounds = NumericBounds::int_range(0, (1u64 << 53) - 1);

/// `folo world vae train --downsample` (`4` or `8`).
pub const WORLD_VAE_DOWNSAMPLE: NumericBounds = NumericBounds::int_range_multiple(4, 8, 4);
/// `folo world vae train --latent-channels` (`1..=512`).
pub const WORLD_VAE_LATENT_CHANNELS: NumericBounds = NumericBounds::int_range(1, 512);
/// `folo world vae train --base-channels` (`1..=1024`).
pub const WORLD_VAE_BASE_CHANNELS: NumericBounds = NumericBounds::int_range(1, 1024);
/// `folo world train --memory-channels` (`0` or `4..=512`).
pub const WORLD_MEMORY_CHANNELS: NumericBounds = NumericBounds::int_range(0, 512);
/// `folo world train --terminal-oversample` (`1..=64`).
pub const WORLD_TERMINAL_OVERSAMPLE: NumericBounds = NumericBounds::int_range(1, 64);
/// `folo world train --shortcut-dt` (`(0, 0.5]`).
pub const WORLD_SHORTCUT_DT: NumericBounds = NumericBounds::float_range(0.0, false, 0.5, true);
/// `folo world train --shortcut-fraction` (`(0, 1]`).
pub const WORLD_SHORTCUT_FRACTION: NumericBounds = NumericBounds::float_range(0.0, false, 1.0, true);
/// JPEG quality (`1..=100`).
pub const JPEG_QUALITY: NumericBounds = NumericBounds::int_range(1, 100);
/// `folo world import --episode-len` (`>= 2`).
pub const WORLD_EPISODE_LEN: NumericBounds = NumericBounds::int_min(2);
/// `folo world plan --discount` (`(0, 1]`).
pub const WORLD_DISCOUNT: NumericBounds = NumericBounds::float_range(0.0, false, 1.0, true);
/// `folo omni train --context` (`1..=64`).
pub const OMNI_CONTEXT_LEN: NumericBounds = NumericBounds::int_range(1, 64);
/// `folo omni train --rare-class-oversample` (`1..=16`).
pub const OMNI_RARE_CLASS_OVERSAMPLE: NumericBounds = NumericBounds::int_range(1, 16);
/// `folo omni rl-train --critics` (`1..=16`).
pub const OMNI_RL_CRITICS: NumericBounds = NumericBounds::int_range(1, folo_omni::rl::MAX_RL_CRITICS as u64);

/// Validated numeric bounds for CLI arguments, keyed by `(command_path, arg_id)`.
pub const ARG_BOUNDS: &[(&str, &str, NumericBounds)] = &[
    ("folo serve", "port", SERVE_PORT),
    ("folo train", "epochs", TRAIN_EPOCHS),
    ("folo train", "auto_batch_target", TRAIN_AUTO_BATCH_TARGET),
    ("folo train", "imgsz", TRAIN_IMGSZ),
    ("folo train", "lr0", TRAIN_LR0),
    ("folo train", "lrf", TRAIN_LRF),
    ("folo train", "warmup_epochs", NON_NEGATIVE_FLOAT),
    ("folo train", "mosaic", UNIT_INTERVAL),
    ("folo train", "mixup", UNIT_INTERVAL),
    ("folo train", "hsv", NON_NEGATIVE_FLOAT),
    ("folo train", "fliplr", UNIT_INTERVAL),
    ("folo train", "scale", TRAIN_SCALE),
    ("folo train", "translate", NON_NEGATIVE_FLOAT),
    ("folo train", "max_hours", CLOUD_MAX_HOURS),
    ("folo train", "disk_gb", CLOUD_DISK_GB),
    ("folo train", "swarm_size", CLOUD_SWARM_SIZE),
    ("folo train", "max_preempt_retries", CLOUD_MAX_PREEMPT_RETRIES),
    ("folo val", "batch", POSITIVE_INT),
    ("folo val", "imgsz", VAL_IMGSZ),
    ("folo val", "conf", UNIT_INTERVAL),
    ("folo val", "iou", UNIT_INTERVAL),
    ("folo val", "max_det", POSITIVE_INT),
    ("folo val", "fusion_iou", UNIT_INTERVAL),
    ("folo val", "worst", POSITIVE_INT),
    ("folo val", "diag_conf", UNIT_INTERVAL),
    ("folo val", "diag_tp_iou", UNIT_INTERVAL),
    ("folo val", "diag_bg_iou", UNIT_INTERVAL),
    ("folo predict", "conf", UNIT_INTERVAL),
    ("folo predict", "iou", UNIT_INTERVAL),
    ("folo predict", "max_det", POSITIVE_INT),
    ("folo predict", "fusion_iou", UNIT_INTERVAL),
    ("folo predict", "imgsz", INFER_IMGSZ),
    ("folo predict", "tile", POSITIVE_INT),
    ("folo predict", "tile_overlap", TILE_OVERLAP),
    ("folo predict", "tile_batch", POSITIVE_INT),
    ("folo predict", "tta_scales", POSITIVE_FLOAT),
    ("folo predict", "track_high_thresh", UNIT_INTERVAL),
    ("folo predict", "track_low_thresh", UNIT_INTERVAL),
    ("folo predict", "track_new_thresh", UNIT_INTERVAL),
    ("folo predict", "track_match_iou", UNIT_INTERVAL),
    ("folo predict", "track_min_hits", POSITIVE_INT),
    ("folo export", "imgsz", INFER_IMGSZ),
    ("folo export", "batch", POSITIVE_INT),
    ("folo export", "max_det", POSITIVE_INT),
    ("folo quantize", "images", POSITIVE_INT),
    ("folo quantize", "tail", QUANTIZE_TAIL),
    ("folo quantize", "imgsz", INFER_IMGSZ),
    ("folo quantize", "batch", POSITIVE_INT),
    ("folo quantize", "max_f32_macs", UNIT_INTERVAL),
    ("folo dataset check", "dhash_threshold", DHASH_THRESHOLD),
    ("folo dataset synth", "images", SYNTH_IMAGES),
    ("folo dataset synth", "imgsz", SYNTH_IMGSZ),
    ("folo dataset synth", "val_frac", UNIT_INTERVAL),
    ("folo dataset split", "val", UNIT_INTERVAL),
    ("folo dataset split", "test", UNIT_INTERVAL),
    ("folo dataset merge", "val", UNIT_INTERVAL),
    ("folo dataset merge", "test", UNIT_INTERVAL),
    ("folo dataset filter", "min_box_area", UNIT_INTERVAL),
    ("folo dataset filter", "max_box_area", UNIT_INTERVAL),
    ("folo dataset filter", "min_box_width", NON_NEGATIVE_FLOAT),
    ("folo dataset filter", "max_box_width", NON_NEGATIVE_FLOAT),
    ("folo dataset filter", "min_box_height", NON_NEGATIVE_FLOAT),
    ("folo dataset filter", "max_box_height", NON_NEGATIVE_FLOAT),
    ("folo dataset filter", "min_image_width", POSITIVE_INT),
    ("folo dataset filter", "max_image_width", POSITIVE_INT),
    ("folo dataset filter", "min_image_height", POSITIVE_INT),
    ("folo dataset filter", "max_image_height", POSITIVE_INT),
    ("folo label start", "batch", LABEL_BATCH),
    ("folo label start", "parallel", LABEL_PARALLEL),
    ("folo label status", "log", LABEL_LOG),
    ("folo label images", "limit", LABEL_LIMIT),
    ("folo label view", "size", LABEL_VIEW_SIZE),
    ("folo label view", "from", POSITIVE_INT),
    ("folo label set", "remove", POSITIVE_INT),
    ("folo label export", "val_fraction", LABEL_VAL_FRACTION),
    ("folo bench create", "images", BENCH_MAX_IMAGES),
    ("folo bench create", "imgsz", BENCH_GENERATED_IMGSZ),
    ("folo bench create", "max_images", BENCH_MAX_IMAGES),
    ("folo bench create", "seed", BENCH_SEED),
    ("folo bench run", "max_images", POSITIVE_INT),
    ("folo world synth", "episodes", POSITIVE_INT),
    ("folo world synth", "steps", POSITIVE_INT),
    ("folo world synth", "val_fraction", UNIT_INTERVAL),
    ("folo world pack", "jpeg_quality", JPEG_QUALITY),
    ("folo world split", "val_fraction", UNIT_INTERVAL),
    ("folo world split", "test_fraction", UNIT_INTERVAL),
    ("folo world import", "fps", POSITIVE_FLOAT),
    ("folo world import", "val_fraction", UNIT_INTERVAL),
    ("folo world import", "episode_len", WORLD_EPISODE_LEN),
    ("folo world vae train", "downsample", WORLD_VAE_DOWNSAMPLE),
    ("folo world vae train", "latent_channels", WORLD_VAE_LATENT_CHANNELS),
    ("folo world vae train", "base_channels", WORLD_VAE_BASE_CHANNELS),
    ("folo world vae train", "groups", POSITIVE_INT),
    ("folo world vae train", "epochs", TRAIN_EPOCHS),
    ("folo world vae train", "batch", POSITIVE_INT),
    ("folo world vae train", "lr", TRAIN_LR0),
    ("folo world train", "epochs", TRAIN_EPOCHS),
    ("folo world train", "batch", POSITIVE_INT),
    ("folo world train", "grad_accum", POSITIVE_INT),
    ("folo world train", "context", POSITIVE_INT),
    ("folo world train", "lr", TRAIN_LR0),
    ("folo world train", "memory_channels", WORLD_MEMORY_CHANNELS),
    ("folo world train", "bptt_steps", POSITIVE_INT),
    ("folo world train", "self_forcing", UNIT_INTERVAL),
    ("folo world train", "self_forcing_steps", POSITIVE_INT),
    ("folo world train", "shortcut_weight", NON_NEGATIVE_FLOAT),
    ("folo world train", "shortcut_dt", WORLD_SHORTCUT_DT),
    ("folo world train", "shortcut_fraction", WORLD_SHORTCUT_FRACTION),
    ("folo world train", "context_noise", NON_NEGATIVE_FLOAT),
    ("folo world train", "context_noise_prob", UNIT_INTERVAL),
    ("folo world train", "terminal_oversample", WORLD_TERMINAL_OVERSAMPLE),
    ("folo world train", "eval_episodes", POSITIVE_INT),
    ("folo world train", "eval_horizon", POSITIVE_INT),
    ("folo world train", "denoise_steps", POSITIVE_INT),
    ("folo world train", "cfg", NON_NEGATIVE_FLOAT),
    ("folo world train", "cfg_rescale", UNIT_INTERVAL),
    ("folo world eval", "horizon", POSITIVE_INT),
    ("folo world eval", "episodes", POSITIVE_INT),
    ("folo world eval", "eval_batch_size", POSITIVE_INT),
    ("folo world eval", "denoise_steps", POSITIVE_INT),
    ("folo world eval", "cfg", NON_NEGATIVE_FLOAT),
    ("folo world eval", "cfg_rescale", UNIT_INTERVAL),
    ("folo world bench", "horizon", POSITIVE_INT),
    ("folo world bench", "episodes", POSITIVE_INT),
    ("folo world bench", "denoise_steps", POSITIVE_INT),
    ("folo world bench", "cfg", NON_NEGATIVE_FLOAT),
    ("folo world rollout", "steps", POSITIVE_INT),
    ("folo world rollout", "denoise_steps", POSITIVE_INT),
    ("folo world rollout", "cfg", NON_NEGATIVE_FLOAT),
    ("folo world rollout", "cfg_rescale", UNIT_INTERVAL),
    ("folo world plan", "horizon", POSITIVE_INT),
    ("folo world plan", "branches", POSITIVE_INT),
    ("folo world plan", "beam_width", POSITIVE_INT),
    ("folo world plan", "iterations", POSITIVE_INT),
    ("folo world plan", "elites", POSITIVE_INT),
    ("folo world plan", "temperature", POSITIVE_FLOAT),
    ("folo world plan", "discount", WORLD_DISCOUNT),
    ("folo world plan", "terminal_penalty", NON_NEGATIVE_FLOAT),
    ("folo world plan", "action_repeat", POSITIVE_INT),
    ("folo world plan", "steps", POSITIVE_INT),
    ("folo world plan", "episodes", POSITIVE_INT),
    ("folo world plan", "denoise_steps", POSITIVE_INT),
    ("folo world plan", "cfg", NON_NEGATIVE_FLOAT),
    ("folo omni synth", "episodes", POSITIVE_INT),
    ("folo omni synth", "steps", POSITIVE_INT),
    ("folo omni synth", "val_fraction", UNIT_INTERVAL),
    ("folo omni train", "epochs", TRAIN_EPOCHS),
    ("folo omni train", "steps", POSITIVE_INT),
    ("folo omni train", "batch", POSITIVE_INT),
    ("folo omni train", "lr", TRAIN_LR0),
    ("folo omni train", "context", OMNI_CONTEXT_LEN),
    ("folo omni train", "memory_channels", WORLD_MEMORY_CHANNELS),
    ("folo omni train", "rare_class_oversample", OMNI_RARE_CLASS_OVERSAMPLE),
    ("folo omni train", "motion_flow_weight", NON_NEGATIVE_FLOAT),
    ("folo omni train", "laplacian_flow_weight", NON_NEGATIVE_FLOAT),
    ("folo omni train", "flow_straightness_weight", NON_NEGATIVE_FLOAT),
    ("folo omni train", "prior_grad_scale", UNIT_INTERVAL),
    ("folo omni train", "small_entity_knockout_prob", UNIT_INTERVAL),
    ("folo omni train", "jepa_cosine_weight", NON_NEGATIVE_FLOAT),
    ("folo omni train", "context_corrupt_prob", UNIT_INTERVAL),
    ("folo omni train", "freeze_encoder_epochs", NON_NEGATIVE_INT),
    ("folo omni train", "encoder_lr_scale", POSITIVE_FLOAT),
    ("folo omni train", "dynamics_lr_scale", POSITIVE_FLOAT),
    ("folo omni train", "aux_vision_every", POSITIVE_INT),
    ("folo omni train", "aux_vision_weight", POSITIVE_FLOAT),
    ("folo omni train", "val_every", NON_NEGATIVE_INT),
    ("folo omni rl-train", "iterations", POSITIVE_INT),
    ("folo omni rl-train", "batch_size", POSITIVE_INT),
    ("folo omni rl-train", "horizon", POSITIVE_INT),
    ("folo omni rl-train", "gamma", UNIT_INTERVAL),
    ("folo omni rl-train", "lambda", UNIT_INTERVAL),
    ("folo omni rl-train", "actor_lr", TRAIN_LR0),
    ("folo omni rl-train", "critic_lr", TRAIN_LR0),
    ("folo omni rl-train", "offline_critic_weight", NON_NEGATIVE_FLOAT),
    ("folo omni rl-train", "bc_weight", NON_NEGATIVE_FLOAT),
    ("folo omni rl-train", "steps", POSITIVE_INT),
    ("folo omni rl-train", "hidden_dim", POSITIVE_INT),
    ("folo omni rl-train", "critics", OMNI_RL_CRITICS),
    ("folo omni rl-train", "simnorm_groups", NON_NEGATIVE_INT),
    ("folo omni detect", "max_frames", POSITIVE_INT),
    ("folo omni detect", "anticipate", NON_NEGATIVE_INT),
    ("folo omni detect", "conf", UNIT_INTERVAL),
    ("folo omni detect", "iou", UNIT_INTERVAL),
    ("folo omni detect", "max_det", POSITIVE_INT),
    ("folo omni rollout", "horizon", POSITIVE_INT),
    ("folo omni rollout", "denoise_steps", POSITIVE_INT),
    ("folo omni rollout", "cfg", NON_NEGATIVE_FLOAT),
    ("folo omni rollout", "conf", UNIT_INTERVAL),
    ("folo omni rollout", "iou", UNIT_INTERVAL),
    ("folo omni plan", "horizon", POSITIVE_INT),
    ("folo omni plan", "samples", POSITIVE_INT),
    ("folo omni plan", "beam_width", POSITIVE_INT),
    ("folo omni plan", "iterations", POSITIVE_INT),
    ("folo omni plan", "elites", POSITIVE_INT),
    ("folo omni plan", "steps", POSITIVE_INT),
    ("folo omni plan", "discount", WORLD_DISCOUNT),
    ("folo omni plan", "terminal_penalty", NON_NEGATIVE_FLOAT),
    ("folo omni plan", "denoise_steps", POSITIVE_INT),
    ("folo omni plan", "policy_prior_fraction", UNIT_INTERVAL),
    ("folo omni plan", "policy_prior_weight", NON_NEGATIVE_FLOAT),
    ("folo omni plan", "conf", UNIT_INTERVAL),
    ("folo omni plan", "iou", UNIT_INTERVAL),
    ("folo omni bench", "episodes", POSITIVE_INT),
    ("folo omni bench", "horizon", POSITIVE_INT),
    ("folo omni bench", "counterfactual_pairs", NON_NEGATIVE_INT),
    ("folo omni bench", "mpc_episodes", NON_NEGATIVE_INT),
    ("folo omni bench", "denoise_steps", POSITIVE_INT),
    ("folo omni bench", "conf", UNIT_INTERVAL),
    ("folo omni bench", "iou", UNIT_INTERVAL),
];

/// Looks up the validated numeric bounds for `(cmd_path, arg_id)`, if any.
pub fn for_arg(cmd_path: &str, arg_id: &str) -> Option<NumericBounds> {
    ARG_BOUNDS.iter().find(|&&(p, a, _)| p == cmd_path && a == arg_id).map(|&(_, _, b)| b)
}

/// Peer arguments unconditionally required whenever an argument is supplied, keyed by `(command_path, arg_id)`.
pub const ARG_REQUIRES: &[(&str, &str, &[&str])] = &[
    ("folo serve", "tls_cert", &["tls_key"]),
    ("folo serve", "tls_key", &["tls_cert"]),
    ("folo predict", "tile_overlap", &["tile"]),
    ("folo predict", "no_tile_full_image", &["tile"]),
    ("folo predict", "tile_batch", &["tile"]),
    ("folo predict", "tile_merge", &["tile"]),
    ("folo predict", "tta_scales", &["tta"]),
    ("folo predict", "no_tta_hflip", &["tta"]),
    ("folo predict", "track_high_thresh", &["track"]),
    ("folo predict", "track_low_thresh", &["track"]),
    ("folo predict", "track_new_thresh", &["track"]),
    ("folo predict", "track_match_iou", &["track"]),
    ("folo predict", "track_buffer", &["track"]),
    ("folo predict", "track_min_hits", &["track"]),
    ("folo predict", "track_class_agnostic", &["track"]),
    ("folo bench create", "images", &["generated"]),
    ("folo bench create", "classes", &["generated"]),
    ("folo bench create", "imgsz", &["generated"]),
    ("folo bench create", "vary_aspect", &["generated"]),
    ("folo bench compare", "min_delta", &["fail_on_regression"]),
    ("folo train", "offer", &["cloud"]),
    ("folo train", "max_hours", &["cloud"]),
    ("folo train", "disk_gb", &["cloud"]),
    ("folo train", "swarm_size", &["cloud"]),
    ("folo train", "max_preempt_retries", &["cloud"]),
    ("folo world import", "chunk_overlap", &["episode_len"]),
    ("folo world eval", "split", &["data"]),
    ("folo world rollout", "split", &["data"]),
    ("folo world rollout", "episode", &["data"]),
    ("folo world rollout", "policy", &["env"]),
    ("folo omni train", "aux_vision_every", &["aux_vision"]),
    ("folo omni train", "aux_vision_weight", &["aux_vision"]),
    ("folo omni detect", "split", &["dataset"]),
    ("folo omni detect", "episode", &["dataset"]),
    ("folo omni rollout", "split", &["dataset"]),
    ("folo omni rollout", "episode", &["dataset"]),
    ("folo omni rollout", "policy", &["env"]),
];

/// Peer arguments required when an env-backed argument is passed explicitly on the command line.
pub const ARG_CLI_REQUIRES: &[(&str, &str, &[&str])] = &[
    ("folo train", "data_dir", &["cloud"]),
    ("folo train", "server", &["cloud"]),
    ("folo train", "token", &["cloud"]),
    ("folo train", "tls_ca", &["cloud"]),
];

/// Effective defaults for conditional `Option<T>` arguments that cannot carry clap `default_value_t`.
pub const ARG_EFFECTIVE_DEFAULTS: &[(&str, &str, &str)] = &[
    ("folo train", "auto_batch_target", "0.80"),
    ("folo train", "max_hours", "12"),
    ("folo train", "swarm_size", "1"),
    ("folo train", "max_preempt_retries", "3"),
    ("folo bench compare", "min_delta", "0.0"),
    ("folo world train", "self_forcing", "0.2"),
    ("folo world train", "terminal_oversample", "4"),
    ("folo world eval", "split", "val"),
    ("folo world rollout", "split", "val"),
    ("folo world rollout", "episode", "0"),
    ("folo world rollout", "policy", "mixed"),
    ("folo omni train", "aux_vision_every", "4"),
    ("folo omni train", "aux_vision_weight", "1.0"),
    ("folo omni rl-train", "hidden_dim", "256"),
    ("folo omni rl-train", "critics", "2"),
    ("folo omni detect", "split", "val"),
    ("folo omni detect", "episode", "0"),
    ("folo omni rollout", "split", "val"),
    ("folo omni rollout", "episode", "0"),
    ("folo omni rollout", "policy", "mixed"),
];

/// Looks up the peer argument ids required whenever `(cmd_path, arg_id)` is supplied on the command line.
pub fn required_args(cmd_path: &str, arg_id: &str) -> &'static [&'static str] {
    ARG_REQUIRES
        .iter()
        .chain(ARG_CLI_REQUIRES.iter())
        .find(|&&(p, a, _)| p == cmd_path && a == arg_id)
        .map_or(&[], |&(_, _, reqs)| reqs)
}

/// Looks up the effective default value for a conditional argument, if one is declared.
pub fn effective_default(cmd_path: &str, arg_id: &str) -> Option<&'static str> {
    ARG_EFFECTIVE_DEFAULTS.iter().find(|&&(p, a, _)| p == cmd_path && a == arg_id).map(|&(_, _, val)| val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_f64_handles_inclusive_exclusive_nonfinite_and_multiple_of() {
        let cases: &[(NumericBounds, &[f64], &[f64])] = &[
            (UNIT_INTERVAL, &[0.0, 0.5, 1.0], &[-0.001, 1.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
            (QUANTIZE_TAIL, &[1e-4], &[0.0, 0.5, f64::NAN]),
            (TRAIN_LR0, &[0.01], &[0.0, 10.0]),
            (TRAIN_LRF, &[1.0], &[0.0]),
            (TRAIN_SCALE, &[0.0], &[1.0]),
            (NON_NEGATIVE_FLOAT, &[0.0, 100.0], &[-1e-9, f64::INFINITY, f64::NAN]),
            (INFER_IMGSZ, &[32.0, 640.0], &[33.0, 32.5]),
            (NumericBounds::int_min_multiple(1, 0), &[], &[32.0]),
        ];
        for &(b, ok, bad) in cases {
            for &v in ok {
                assert!(b.contains_f64(v), "{b:?} should accept {v}");
            }
            for &v in bad {
                assert!(!b.contains_f64(v), "{b:?} should reject {v}");
            }
        }
    }

    #[test]
    fn contains_u64_enforces_int_float_and_multiple_of_bounds() {
        let cases: &[(NumericBounds, &[u64], &[u64])] = &[
            (POSITIVE_INT, &[1], &[0]),
            (INFER_IMGSZ, &[32, 8192], &[0, 33, 8224]),
            (NumericBounds::int_min_multiple(1, 0), &[], &[32]),
            (BENCH_SEED, &[0, (1u64 << 53) - 1], &[1u64 << 53]),
            (UNIT_INTERVAL, &[0, 1], &[2, 42]),
            (QUANTIZE_TAIL, &[], &[0, 1]),
            (TRAIN_SCALE, &[0], &[1]),
            (TRAIN_LR0, &[1, 9], &[0, 10]),
            (NumericBounds::float_range(f64::NAN, true, 1.0, true), &[], &[0]),
        ];
        for &(b, ok, bad) in cases {
            for &v in ok {
                assert!(b.contains_u64(v), "{b:?} should accept {v}");
            }
            for &v in bad {
                assert!(!b.contains_u64(v), "{b:?} should reject {v}");
            }
        }
    }

    #[test]
    fn to_json_serializes_active_keys_only() {
        for (b, want) in [
            (UNIT_INTERVAL, json!({ "minimum": 0.0, "maximum": 1.0 })),
            (POSITIVE_INT, json!({ "minimum": 1 })),
            (INFER_IMGSZ, json!({ "minimum": 32, "maximum": 8192, "multiple_of": 32 })),
            (VAL_IMGSZ, json!({ "minimum": 32, "multiple_of": 32 })),
            (TRAIN_LR0, json!({ "exclusive_minimum": 0.0, "exclusive_maximum": 10.0 })),
            (TRAIN_LRF, json!({ "exclusive_minimum": 0.0, "maximum": 1.0 })),
            (TRAIN_SCALE, json!({ "minimum": 0.0, "exclusive_maximum": 1.0 })),
        ] {
            assert_eq!(b.to_json(), want);
        }
    }
}

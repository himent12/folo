//! DreamerV3-grade symlog two-hot distributional value estimation ([`SymlogTwoHot`],
//! [`WorldValueHeadConfig`], [`WorldValueHead`]) and standalone `.folo` persistence.
//!
//! Compiles cleanly to `wasm32-unknown-unknown` (byte-based `.folo` serialization is always
//! available; filesystem helpers are gated behind `#[cfg(not(target_arch = "wasm32"))]`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, NormAct, Tensor, with_autocast};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, write_weights_any};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Linear, Module};
use serde::{Deserialize, Serialize};

use super::{match_dtype, symexp, symexp_f32, symlog};
use crate::error::{Result, WorldError};

/// Default number of bins for [`SymlogTwoHot`] (DreamerV3 uses 255 odd bins so `0.0` is an exact center).
pub const DEFAULT_VALUE_NUM_BINS: usize = 255;

/// Default symmetric symlog boundary `[-max_symlog, +max_symlog]` for [`SymlogTwoHot`]
/// (`symexp(20.0) ≈ 4.85e8`).
pub const DEFAULT_VALUE_MAX_SYMLOG: f32 = 20.0;

/// Canonical `folo.task` string for standalone [`WorldValueHead`] `.folo` files.
pub const WORLD_VALUE_TASK: &str = "world-value";

/// Canonical `folo.config.family` string for standalone [`WorldValueHead`] `.folo` files.
pub const WORLD_VALUE_FAMILY: &str = "folo-world-value";

/// Current `folo.config.spec` schema revision for standalone [`WorldValueHead`] `.folo` files.
pub const WORLD_VALUE_FORMAT_SPEC: u32 = 1;

/// Canonical [`TaskKind`] for `folo.task = "world-value"`.
pub fn world_value_task_kind() -> TaskKind {
    TaskKind::Other(WORLD_VALUE_TASK.to_string())
}

/// DreamerV3 symlog two-hot distributional codec (Hafner et al., 2023).
///
/// Maps arbitrary scalar returns across many orders of magnitude into `num_bins` uniformly spaced
/// bin centers in `[-max_symlog, +max_symlog]` in symlog space (`sign(x) * ln(1 + |x|)`), placing
/// sparse linear interpolation weights onto the two adjacent bins.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SymlogTwoHot {
    /// Number of discrete support bins (`>= 3` and odd so `0.0` is an exact bin center).
    pub num_bins: usize,
    /// Symmetric symlog support limit `B > 0` (`bin_centers` span `[-B, +B]`).
    pub max_symlog: f32,
}

impl Default for SymlogTwoHot {
    fn default() -> Self {
        Self { num_bins: DEFAULT_VALUE_NUM_BINS, max_symlog: DEFAULT_VALUE_MAX_SYMLOG }
    }
}

impl SymlogTwoHot {
    /// Construct and validate a [`SymlogTwoHot`] distributional codec.
    pub fn new(num_bins: usize, max_symlog: f32) -> Result<Self> {
        let codec = Self { num_bins, max_symlog };
        codec.validate()?;
        Ok(codec)
    }

    /// Validate `num_bins` (`>= 3` and odd) and `max_symlog` (finite, `> 0.0`, safe under `symexp`,
    /// and producing finite non-zero bin spacing and reciprocal scale).
    pub fn validate(&self) -> Result<()> {
        if self.num_bins < 3 || self.num_bins.is_multiple_of(2) {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot: num_bins must be >= 3 and odd so 0.0 is an exact bin center, got {}",
                self.num_bins
            )));
        }
        if !self.max_symlog.is_finite() || self.max_symlog <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot: max_symlog must be finite and > 0.0, got {}",
                self.max_symlog
            )));
        }
        // Ensure `symexp(max_symlog)` stays finite in `f32` with headroom for 1-ULP rounding, and
        // `max_symlog >= 1e-4` so F32 `1 + |x|` and `exp(|y|) - 1` resolve bin centers cleanly.
        if self.max_symlog < 1e-4 {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot: max_symlog ({}) is too small for f32 symlog/symexp resolution (must be >= 1e-4)",
                self.max_symlog
            )));
        }
        if !symexp_f32(self.max_symlog).is_finite() || self.max_symlog > 88.0 {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot: max_symlog ({}) overflows f32 symexp (must be <= 88.0)",
                self.max_symlog
            )));
        }
        let half_k = ((self.num_bins - 1) / 2) as f32;
        let step = self.bin_step();
        if !(half_k / self.max_symlog).is_finite() || !step.is_finite() || step <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot: max_symlog ({}) is too small for {} bins (derived bin scale overflows f32)",
                self.max_symlog, self.num_bins
            )));
        }
        Ok(())
    }

    /// Uniform spacing between adjacent bin centers in symlog space (`2 * max_symlog / (num_bins - 1)`).
    ///
    /// Returns `0.0` if called on an unvalidated struct with `num_bins < 2`.
    #[inline]
    pub fn bin_step(&self) -> f32 {
        if self.num_bins < 2 {
            return 0.0;
        }
        (2.0 * f64::from(self.max_symlog) / ((self.num_bins - 1) as f64)) as f32
    }

    /// Uniformly spaced, bit-for-bit antisymmetric bin centers in `[-max_symlog, +max_symlog]` with
    /// exact `0.0` at the middle bin.
    ///
    /// Returns an empty vector if called on an unvalidated struct with `num_bins < 2`.
    pub fn bin_centers(&self) -> Vec<f32> {
        let k = self.num_bins;
        if k < 2 {
            return Vec::new();
        }
        let mid = k / 2;
        let max = f64::from(self.max_symlog);
        let half_span = mid as f64;
        let mut centers = Vec::with_capacity(k);
        for i in 0..k {
            if i == 0 {
                centers.push(-self.max_symlog);
            } else if i + 1 == k {
                centers.push(self.max_symlog);
            } else if k % 2 == 1 && i == mid {
                centers.push(0.0);
            } else if k % 2 == 1 {
                let offset = (i as isize) - (mid as isize);
                centers.push(((offset as f64) * max / half_span) as f32);
            } else {
                let frac = (i as f64) / ((k - 1) as f64);
                centers.push((-max + 2.0 * max * frac) as f32);
            }
        }
        centers
    }

    /// Encode scalar targets `[B]` or `[B, 1]` into sparse two-hot probability weights `[B, num_bins]`
    /// in `F32` on `targets.device()`.
    ///
    /// Targets are mapped via `symlog(x)` and clamped to `[-max_symlog, +max_symlog]`, then linearly
    /// interpolated onto their two adjacent bins (`w_hi = frac`, `w_lo = 1 - frac`, exact `1.0` at
    /// bin centers and endpoints). `±Inf` saturates cleanly to endpoint bins `0` / `num_bins - 1`,
    /// while `NaN` targets propagate `NaN` rather than silently clamping to `-max_symlog`. Output
    /// tensors are detached from autograd.
    pub fn encode_twohot(&self, targets: &Tensor) -> Result<Tensor> {
        self.validate()?;
        let idx_grid = self.bin_index_tensor(targets.device())?;
        self.encode_twohot_with_indices(targets, &idx_grid)
    }

    /// Encode scalar targets `[B]` or `[B, 1]` using a pre-uploaded `[1, num_bins]` `F32` index grid
    /// on `targets.device()` (zero host-to-device uploads).
    pub(crate) fn encode_twohot_with_indices(&self, targets: &Tensor, idx_grid: &Tensor) -> Result<Tensor> {
        self.validate()?;
        if !targets.dtype().is_float() {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot::encode_twohot: targets must be floating-point, got {}",
                targets.dtype()
            )));
        }
        let b = match targets.dims() {
            [b] if *b >= 1 => *b,
            [b, 1] if *b >= 1 => *b,
            dims => {
                return Err(WorldError::Invalid(format!(
                    "SymlogTwoHot::encode_twohot: expected targets shape [B] or [B, 1] with B >= 1, got {dims:?}"
                )));
            }
        };
        let k = self.num_bins;
        let half_k = ((k - 1) / 2) as f32;

        with_autocast(false, || -> Result<Tensor> {
            let t_f32 = match_dtype(&targets.detach(), DType::F32)?.reshape([b])?;
            let y_sym = symlog(&t_f32)?.clamp(-self.max_symlog, self.max_symlog)?;
            // Divide by `max_symlog` before multiplying by `half_k` so `y_sym == ±max_symlog` hits
            // exact `0.0` / `(k - 1)` for every `max_symlog` and `y_sym == 0.0` hits exact `half_k`.
            let pos = y_sym
                .div_scalar(self.max_symlog)?
                .mul_scalar(half_k)?
                .add_scalar(half_k)?
                .clamp(0.0, (k - 1) as f32)?
                .reshape([b, 1])?;
            // Linear hat kernel `max(0, 1 - |pos - bin_idx|)` places exact `1 - frac` on `floor(pos)`
            // and `frac` on `floor(pos) + 1` (exact `1.0` at bin centers and saturated endpoints).
            let raw_weights = pos.sub(idx_grid)?.abs()?.rsub_scalar(1.0)?.clamp(0.0, 1.0)?;
            // `Tensor::clamp` replaces `NaN` with `lo` (`min_num`/`max_num`), so explicitly propagate
            // `NaN` targets while preserving saturated `±Inf` endpoints (`Inf == Inf` is true).
            let t_col = t_f32.reshape([b, 1])?;
            let weights = t_col.eq(&t_col)?.where_cond(&raw_weights, &t_col)?;
            Ok(weights)
        })
    }

    /// Decode distributional bin logits `[B, num_bins]` into scalar value expectations `[B]` in `F32`:
    /// `symexp(sum_k softmax(logits)_k * bin_k)`.
    ///
    /// Always promotes logits to `F32` with autocast disabled so `F16` inference remains numerically
    /// accurate across wide value ranges, and preserves `NaN` on invalid logits (`NaN`, `+Inf`, or
    /// all-`-Inf`) rather than silently clamping them to `-symexp(max_symlog)`.
    pub fn decode_expectation(&self, logits: &Tensor) -> Result<Tensor> {
        self.validate()?;
        let bins = self.bin_centers_tensor(logits.device())?;
        self.decode_expectation_with_bins(logits, &bins)
    }

    /// Decode distributional bin logits `[B, num_bins]` using a pre-uploaded `[1, num_bins]` `F32`
    /// bin-center tensor on `logits.device()` (zero host-to-device uploads).
    pub(crate) fn decode_expectation_with_bins(&self, logits: &Tensor, bins_f32: &Tensor) -> Result<Tensor> {
        self.validate()?;
        validate_logits(logits, self.num_bins, "SymlogTwoHot::decode_expectation")?;
        with_autocast(false, || -> Result<Tensor> {
            let logits_f32 = match_dtype(logits, DType::F32)?;
            let probs = logits_f32.softmax(1)?;
            let raw = probs.mul(bins_f32)?.sum(1, false)?;
            let clamped = raw.clamp(-self.max_symlog, self.max_symlog)?;
            // Preserve `NaN` from invalid logits (`NaN`, `+Inf`, all-`-Inf`) through `clamp`.
            let symlog_val = raw.eq(&raw)?.where_cond(&clamped, &raw)?;
            symexp(&symlog_val)
        })
    }

    /// Compute the batch-averaged two-hot cross-entropy loss in `F32` (AMP-safe):
    /// `mean_b(-sum_k twohot(targets_b)_k * log_softmax(logits_b)_k)`.
    ///
    /// Zero-weight bins are masked out before multiplying by `log_softmax(logits)` so `-inf` logits
    /// in zero-weight bins do not introduce `0 * -inf = NaN`, while `NaN` targets or `NaN`/`+inf`
    /// logits still propagate `NaN` cleanly.
    pub fn loss(&self, logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
        self.validate()?;
        let idx_grid = self.bin_index_tensor(logits.device())?;
        self.loss_with_indices(logits, targets, &idx_grid)
    }

    /// Compute the batch-averaged two-hot cross-entropy loss using a pre-uploaded `[1, num_bins]`
    /// `F32` index grid on `logits.device()` (zero host-to-device uploads).
    pub(crate) fn loss_with_indices(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        idx_grid: &Tensor,
    ) -> Result<Tensor> {
        self.validate()?;
        let (b, _) = validate_logits(logits, self.num_bins, "SymlogTwoHot::loss")?;
        if logits.device() != targets.device() {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot::loss: logits device {:?} != targets device {:?}",
                logits.device(),
                targets.device()
            )));
        }
        let target_b = match targets.dims() {
            [tb] => *tb,
            [tb, 1] => *tb,
            dims => {
                return Err(WorldError::Invalid(format!(
                    "SymlogTwoHot::loss: expected targets shape [{b}] or [{b}, 1], got {dims:?}"
                )));
            }
        };
        if target_b != b {
            return Err(WorldError::Invalid(format!(
                "SymlogTwoHot::loss: logits batch ({b}) != targets batch ({target_b})"
            )));
        }

        with_autocast(false, || -> Result<Tensor> {
            let logits_f32 = match_dtype(logits, DType::F32)?;
            let twohot = self.encode_twohot_with_indices(targets, idx_grid)?;
            let log_probs = logits_f32.log_softmax(1)?;
            // Mask zero-weight entries (`0.0 == 0.0`) so `-inf` logits on zero-weight bins do not
            // produce `0 * -inf = NaN`, while positive weights AND `NaN` targets (`NaN == 0.0` is
            // false) route through `log_probs` so `NaN` targets propagate `NaN` in both forward
            // and backward passes.
            let zero = Tensor::zeros_with(log_probs.shape().clone(), DType::F32, log_probs.device())?;
            let safe_log_probs = twohot.eq_scalar(0.0)?.where_cond(&zero, &log_probs)?;
            let per_sample = twohot.mul(&safe_log_probs)?.sum(1, false)?.neg()?;
            Ok(per_sample.mean_all()?)
        })
    }

    fn bin_centers_tensor(&self, device: Device) -> Result<Tensor> {
        let mut t = Tensor::from_vec(self.bin_centers(), [1, self.num_bins])?;
        if !device.is_cpu() {
            t = t.to_device(device)?;
        }
        Ok(t)
    }

    fn bin_index_tensor(&self, device: Device) -> Result<Tensor> {
        let indices: Vec<f32> = (0..self.num_bins).map(|i| i as f32).collect();
        let mut t = Tensor::from_vec(indices, [1, self.num_bins])?;
        if !device.is_cpu() {
            t = t.to_device(device)?;
        }
        Ok(t)
    }
}

fn validate_logits(logits: &Tensor, num_bins: usize, op: &str) -> Result<(usize, usize)> {
    if !logits.dtype().is_float() {
        return Err(WorldError::Invalid(format!(
            "{op}: logits must be floating-point, got {}",
            logits.dtype()
        )));
    }
    let (b, k) = logits.dims2().map_err(|_| {
        WorldError::Invalid(format!("{op}: expected logits shape [B, {num_bins}], got {:?}", logits.dims()))
    })?;
    if b == 0 {
        return Err(WorldError::Invalid(format!("{op}: batch size must be >= 1")));
    }
    if k != num_bins {
        return Err(WorldError::Invalid(format!(
            "{op}: logits last dim ({k}) != configured num_bins ({num_bins})"
        )));
    }
    Ok((b, k))
}

/// Configuration for [`WorldValueHead`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldValueHeadConfig {
    /// Input channel count (`C_z` for a single latent/pixel frame, or `C_z * L` for stacked context).
    pub in_channels: usize,
    /// Output channels for each strided `Conv3x3(stride=2) + GroupNorm + SiLU` trunk stage.
    pub channels: Vec<usize>,
    /// Hidden width of the post-pooling MLP (`2 * channels.last() -> hidden_dim -> dist.num_bins`).
    pub hidden_dim: usize,
    /// Maximum `GroupNorm` group count per stage (clamped to the largest divisor of each stage's channels).
    pub groups: usize,
    /// Symlog two-hot distributional specification.
    pub dist: SymlogTwoHot,
}

impl Default for WorldValueHeadConfig {
    fn default() -> Self {
        Self {
            in_channels: 3,
            channels: vec![32, 64, 128],
            hidden_dim: 256,
            groups: 8,
            dist: SymlogTwoHot::default(),
        }
    }
}

impl WorldValueHeadConfig {
    /// Construct a default [`WorldValueHeadConfig`] for inputs with `in_channels` channels.
    pub fn new(in_channels: usize) -> Self {
        Self { in_channels, ..Self::default() }
    }

    /// Override the conv trunk stage channels (e.g. `vec![32, 64]` or `vec![64, 128, 256]`).
    pub fn with_channels(mut self, channels: Vec<usize>) -> Self {
        self.channels = channels;
        self
    }

    /// Override the post-pooling MLP hidden dimension.
    pub fn with_hidden_dim(mut self, hidden_dim: usize) -> Self {
        self.hidden_dim = hidden_dim;
        self
    }

    /// Override the maximum `GroupNorm` groups per conv stage.
    pub fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    /// Override the [`SymlogTwoHot`] bin configuration.
    pub fn with_dist(mut self, dist: SymlogTwoHot) -> Self {
        self.dist = dist;
        self
    }

    /// Override `dist.num_bins`.
    pub fn with_num_bins(mut self, num_bins: usize) -> Self {
        self.dist.num_bins = num_bins;
        self
    }

    /// Override `dist.max_symlog`.
    pub fn with_max_symlog(mut self, max_symlog: f32) -> Self {
        self.dist.max_symlog = max_symlog;
        self
    }

    /// Short canonical architecture label written to `folo.arch` in `.folo` files.
    pub fn arch_name(&self) -> String {
        format!("folo-world-value-c{}b{}", self.in_channels, self.dist.num_bins)
    }

    /// Validate all architecture and distributional hyperparameters (including overflow checks on
    /// derived layer dimensions and tensor element counts).
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 {
            return Err(WorldError::Invalid("WorldValueHeadConfig: in_channels must be >= 1".into()));
        }
        if self.channels.is_empty() || self.channels.len() > 8 {
            return Err(WorldError::Invalid(format!(
                "WorldValueHeadConfig: channels must have 1..=8 stages, got {}",
                self.channels.len()
            )));
        }
        if self.hidden_dim == 0 {
            return Err(WorldError::Invalid("WorldValueHeadConfig: hidden_dim must be >= 1".into()));
        }
        if self.groups == 0 {
            return Err(WorldError::Invalid("WorldValueHeadConfig: groups must be >= 1".into()));
        }
        self.dist.validate()?;

        let mut cur_ch = self.in_channels;
        for (i, &out_ch) in self.channels.iter().enumerate() {
            if out_ch == 0 {
                return Err(WorldError::Invalid(format!("WorldValueHeadConfig: channels[{i}] must be >= 1")));
            }
            if out_ch.checked_mul(cur_ch).and_then(|v| v.checked_mul(9)).is_none() {
                return Err(WorldError::Invalid(format!(
                    "WorldValueHeadConfig: stage {i} conv weight [{out_ch}, {cur_ch}, 3, 3] overflows usize"
                )));
            }
            cur_ch = out_ch;
        }
        let pooled_dim = cur_ch.checked_mul(2).ok_or_else(|| {
            WorldError::Invalid(format!("WorldValueHeadConfig: 2 * last_channels ({cur_ch}) overflows usize"))
        })?;
        if self.hidden_dim.checked_mul(pooled_dim).is_none() {
            return Err(WorldError::Invalid(format!(
                "WorldValueHeadConfig: fc1 weight [{}, {pooled_dim}] overflows usize",
                self.hidden_dim
            )));
        }
        if self.dist.num_bins.checked_mul(self.hidden_dim).is_none() {
            return Err(WorldError::Invalid(format!(
                "WorldValueHeadConfig: out weight [{}, {}] overflows usize",
                self.dist.num_bins, self.hidden_dim
            )));
        }
        Ok(())
    }
}

#[inline]
fn effective_groups(max_groups: usize, channels: usize) -> usize {
    (1..=max_groups.min(channels)).rev().find(|&g| channels.is_multiple_of(g)).unwrap_or(1)
}

/// Strided convolutional downsampling stage: `Conv3x3(stride=2, pad=1, bias=false) -> GroupNorm -> SiLU`.
struct ValueConvStage {
    conv: Conv2d,
    norm: GroupNorm,
}

impl ValueConvStage {
    fn new(in_ch: usize, out_ch: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let conv =
            Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).stride(2).padding(1).bias(false), rng)?;
        let g = effective_groups(groups, out_ch);
        let norm = GroupNorm::new(g, out_ch)?;
        Ok(Self { conv, norm })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv.forward(x)?;
        Ok(self.norm.forward_act(&h, NormAct::Silu)?)
    }
}

impl Module for ValueConvStage {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("conv", &self.conv);
        f("norm", &self.norm);
    }
}

/// Compact distributional state-value estimator predicting DreamerV3 symlog two-hot logits over
/// `[B, in_channels, H, W]` latent or pixel frames.
///
/// The final projection layer (`out`) is zero-initialised so initial logits are identically `0.0`
/// and initial predicted values are cleanly `0.0` for stable early TD(λ) bootstrapping.
pub struct WorldValueHead {
    config: WorldValueHeadConfig,
    stages: Vec<ValueConvStage>,
    fc1: Linear,
    out: Linear,
    /// Pre-computed `[1, num_bins]` `F32` bin centers kept on the model's device (never quantized to
    /// `F16` and excluded from `.folo` weights since it is deterministically derived from `config`).
    bins_f32: Tensor,
    /// Pre-computed `[1, num_bins]` `F32` bin indices `0..num_bins` kept on the model's device so
    /// training loss calls incur zero per-minibatch host-to-device uploads.
    idx_grid_f32: Tensor,
}

impl WorldValueHead {
    /// Construct a fresh [`WorldValueHead`] with zero-initialised final projection layer.
    pub fn new(config: WorldValueHeadConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let mut stages = Vec::with_capacity(config.channels.len());
        let mut cur_ch = config.in_channels;
        for &out_ch in &config.channels {
            stages.push(ValueConvStage::new(cur_ch, out_ch, config.groups, rng)?);
            cur_ch = out_ch;
        }
        let pooled_dim = cur_ch.checked_mul(2).ok_or_else(|| {
            WorldError::Invalid(format!("WorldValueHead: 2 * last_channels ({cur_ch}) overflows usize"))
        })?;
        let fc1 = Linear::new(pooled_dim, config.hidden_dim, true, rng);
        // Zero-initialise the final projection layer (DreamerV3 trick) so initial V(s) == 0.0.
        let out_w = Tensor::zeros([config.dist.num_bins, config.hidden_dim]).requires_grad_();
        let out_b = Tensor::zeros([config.dist.num_bins]).requires_grad_();
        let out = Linear::from_tensors(out_w, Some(out_b))?;
        let bins_f32 = config.dist.bin_centers_tensor(Device::Cpu)?;
        let idx_grid_f32 = config.dist.bin_index_tensor(Device::Cpu)?;
        Ok(Self { config, stages, fc1, out, bins_f32, idx_grid_f32 })
    }

    /// Model configuration (architecture & [`SymlogTwoHot`] codec).
    pub fn config(&self) -> &WorldValueHeadConfig {
        &self.config
    }

    /// Distributional symlog two-hot codec used by this value head.
    pub fn dist(&self) -> SymlogTwoHot {
        self.config.dist
    }

    /// Device on which this value head's parameters reside.
    pub fn device(&self) -> Device {
        self.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device())
    }

    /// Floating dtype of this value head's parameters (`F32` or `F16`).
    pub fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }

    /// Allocate a fresh [`WorldValueHead`] with the exact same architecture, device, and dtype.
    pub fn clone_structure(&self, seed: u64) -> Result<Self> {
        let mut copy = Self::new(self.config.clone(), &mut Rng::seed(seed))?;
        let dt = self.weight_dtype();
        if dt != DType::F32 {
            copy.to_dtype(dt)?;
        }
        let dev = self.device();
        if !dev.is_cpu() {
            copy.to_device(dev)?;
        }
        Ok(copy)
    }

    /// Deep-copy this value head's structure and parameter weights onto the same device and dtype.
    pub fn clone_weights(&self) -> Result<Self> {
        let copy = self.clone_structure(0)?;
        let _ng = folo_core::no_grad();
        for (dst, src) in copy.named_tensors().iter().zip(self.named_tensors()) {
            dst.tensor.copy_from(&src.tensor)?;
        }
        Ok(copy)
    }

    /// Run the forward pass on `x` (`[B, in_channels, H, W]`), returning raw two-hot logits
    /// `[B, num_bins]`.
    pub fn forward_logits(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "WorldValueHead::forward_logits: expected [B, {}, H, W], got {:?}",
                self.config.in_channels,
                x.dims()
            ))
        })?;
        if b == 0 || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "WorldValueHead::forward_logits: input dims must be non-zero, got {:?}",
                x.dims()
            )));
        }
        if c != self.config.in_channels {
            return Err(WorldError::Invalid(format!(
                "WorldValueHead::forward_logits: expected {} input channels, got {c}",
                self.config.in_channels
            )));
        }
        if !x.dtype().is_float() {
            return Err(WorldError::Invalid(format!(
                "WorldValueHead::forward_logits: input must be floating-point, got {}",
                x.dtype()
            )));
        }
        let dev = self.device();
        if x.device() != dev {
            return Err(WorldError::Invalid(format!(
                "WorldValueHead::forward_logits: input device {:?} != model device {dev:?}",
                x.device()
            )));
        }

        let mut h_feat = match_dtype(x, self.weight_dtype())?;
        for stage in &self.stages {
            h_feat = stage.forward(&h_feat)?;
        }
        let gap = h_feat.mean([2, 3], false)?;
        let target_dt = gap.dtype();
        let gmp = spatial_max_safe(&h_feat, target_dt)?;
        let pooled = Tensor::cat(&[gap, gmp], 1)?;
        let hidden = self.fc1.forward(&pooled)?.silu()?;
        Ok(self.out.forward(&hidden)?)
    }

    /// Decode pre-computed two-hot logits `[B, num_bins]` into scalar values `[B]` in `F32` using
    /// the cached device-resident bin centers (zero host-to-device uploads).
    pub fn decode_logits(&self, logits: &Tensor) -> Result<Tensor> {
        let bins = if self.bins_f32.device() == logits.device() {
            self.bins_f32.clone()
        } else {
            self.bins_f32.to_device(logits.device())?
        };
        self.config.dist.decode_expectation_with_bins(logits, &bins)
    }

    /// Compute the two-hot cross-entropy loss from pre-computed `logits` (`[B, num_bins]`) and
    /// `targets` (`[B]` or `[B, 1]`) using the cached device-resident bin index grid (zero
    /// host-to-device uploads).
    pub fn loss_from_logits(&self, logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
        let idx_grid = if self.idx_grid_f32.device() == logits.device() {
            self.idx_grid_f32.clone()
        } else {
            self.idx_grid_f32.to_device(logits.device())?
        };
        self.config.dist.loss_with_indices(logits, targets, &idx_grid)
    }

    /// Predict scalar state values `[B]` in `F32` via `symexp(E[bins | x])`.
    pub fn predict_value(&self, x: &Tensor) -> Result<Tensor> {
        let logits = self.forward_logits(x)?;
        self.decode_logits(&logits)
    }

    /// Serialise this [`WorldValueHead`] into an in-memory `.folo` (`folo.task = "world-value"`)
    /// buffer (`wasm32`-safe).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.to_bytes_with_metrics(None)
    }

    /// Serialise this [`WorldValueHead`] with optional JSON metrics into an in-memory `.folo` buffer
    /// (`wasm32`-safe).
    pub fn to_bytes_with_metrics(&self, metrics: Option<serde_json::Value>) -> Result<Vec<u8>> {
        let meta = WorldValueHeadMeta::from_model(self)?;
        let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
        let fm = FileMetadata::from(cm);
        let mut buf = Vec::new();
        write_weights_any(&mut buf, &fm, self)?;
        Ok(buf)
    }

    /// Load an eval-mode [`WorldValueHead`] from an in-memory `.folo` (`folo.task = "world-value"`)
    /// buffer onto `device` (`wasm32`-safe).
    pub fn from_bytes(bytes: Vec<u8>, device: Device) -> Result<Self> {
        let file = FoloFile::from_bytes(bytes)?;
        let (model, _meta) = load_value_head_from_file(&file, device)?;
        Ok(model)
    }
}

/// Global spatial max pooling over `[H, W]`, promoting F16 training activations to F32 so tied
/// maxima never overflow tie-count denominators in `max` backward under AMP.
fn spatial_max_safe(x: &Tensor, target_dt: DType) -> Result<Tensor> {
    let raw = if x.dtype() == DType::F16 && x.requires_grad() {
        x.to_dtype(DType::F32)?.max([2, 3], false)?
    } else {
        x.max([2, 3], false)?
    };
    match_dtype(&raw, target_dt)
}

impl Module for WorldValueHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, stage) in self.stages.iter().enumerate() {
            f(&format!("stages.{i}"), stage);
        }
        f("fc1", &self.fc1);
        f("out", &self.out);
    }

    fn to_device(&mut self, device: Device) -> folo_nn::Result<()> {
        for t in self.named_tensors() {
            t.tensor.to_device_(device)?;
        }
        self.bins_f32.to_device_(device)?;
        self.idx_grid_f32.to_device_(device)?;
        Ok(())
    }
}

/// Metadata stored inside `folo.config` of a standalone `folo.task = "world-value"` `.folo` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldValueHeadMeta {
    /// Always [`WORLD_VALUE_FAMILY`] (`"folo-world-value"`).
    pub family: String,
    /// Schema revision (always [`WORLD_VALUE_FORMAT_SPEC`] = `1`).
    pub spec: u32,
    /// Complete [`WorldValueHeadConfig`].
    pub value_head: WorldValueHeadConfig,
}

impl WorldValueHeadMeta {
    /// Construct validated metadata for `value_head`.
    pub fn new(value_head: WorldValueHeadConfig) -> Result<Self> {
        let meta = Self { family: WORLD_VALUE_FAMILY.to_string(), spec: WORLD_VALUE_FORMAT_SPEC, value_head };
        meta.validate()?;
        Ok(meta)
    }

    /// Construct validated metadata directly from a live [`WorldValueHead`].
    pub fn from_model(model: &WorldValueHead) -> Result<Self> {
        Self::new(model.config().clone())
    }

    /// Validate family, spec version, and value-head config.
    pub fn validate(&self) -> Result<()> {
        if self.family != WORLD_VALUE_FAMILY {
            return Err(WorldError::Invalid(format!(
                "unsupported world value-head family `{}` (expected `{WORLD_VALUE_FAMILY}`)",
                self.family
            )));
        }
        if self.spec != WORLD_VALUE_FORMAT_SPEC {
            return Err(WorldError::Invalid(format!(
                "unsupported world value-head format spec {} (expected {WORLD_VALUE_FORMAT_SPEC})",
                self.spec
            )));
        }
        self.value_head.validate()?;
        Ok(())
    }

    /// Build a validated `folo-nn` [`CustomMetadata`] header.
    pub fn to_custom_metadata(
        &self,
        kind: FileKind,
        metrics: Option<serde_json::Value>,
    ) -> Result<CustomMetadata> {
        self.validate()?;
        let mut cm = CustomMetadata::new(world_value_task_kind(), kind, self.value_head.arch_name(), self)?;
        cm.metrics = metrics;
        Ok(cm)
    }
}

fn validate_value_head_header_shapes(file: &FoloFile, cfg: &WorldValueHeadConfig) -> Result<()> {
    cfg.validate()?;
    let mut expected: Vec<(String, Vec<usize>)> = Vec::new();
    let mut cur_ch = cfg.in_channels;
    for (i, &out_ch) in cfg.channels.iter().enumerate() {
        expected.push((format!("stages.{i}.conv.weight"), vec![out_ch, cur_ch, 3, 3]));
        expected.push((format!("stages.{i}.norm.weight"), vec![out_ch]));
        expected.push((format!("stages.{i}.norm.bias"), vec![out_ch]));
        cur_ch = out_ch;
    }
    let pooled_dim = cur_ch.checked_mul(2).ok_or_else(|| {
        WorldError::Invalid(format!("world-value header: 2 * last_channels ({cur_ch}) overflows usize"))
    })?;
    expected.push(("fc1.weight".into(), vec![cfg.hidden_dim, pooled_dim]));
    expected.push(("fc1.bias".into(), vec![cfg.hidden_dim]));
    expected.push(("out.weight".into(), vec![cfg.dist.num_bins, cfg.hidden_dim]));
    expected.push(("out.bias".into(), vec![cfg.dist.num_bins]));

    // Match `FoloFile::load_for_inference`'s exact EMA namespace selection (`file.has_ema()`).
    let use_ema = file.has_ema();
    for (name, want_shape) in expected {
        let key = if use_ema { format!("ema.{name}") } else { name };
        let info = file.info(&key).ok_or_else(|| {
            WorldError::Invalid(format!("world-value .folo file is missing required tensor `{key}`"))
        })?;
        if info.shape != want_shape {
            return Err(WorldError::Invalid(format!(
                "world-value tensor `{key}` has shape {:?}, expected {want_shape:?} for {cfg:?}",
                info.shape
            )));
        }
    }
    Ok(())
}

fn load_value_head_from_file(
    file: &FoloFile,
    device: Device,
) -> Result<(WorldValueHead, WorldValueHeadMeta)> {
    if file.task() != world_value_task_kind() {
        return Err(WorldError::Invalid(format!(
            "expected folo.task = `{WORLD_VALUE_TASK}`, found `{}`",
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| WorldError::Invalid("world-value .folo file is missing CustomMetadata".into()))?;
    let meta: WorldValueHeadMeta = cm.parse_config()?;
    meta.validate()?;
    validate_value_head_header_shapes(file, &meta.value_head)?;

    let mut model = WorldValueHead::new(meta.value_head.clone(), &mut Rng::seed(0))?;
    file.load_for_inference(&model)?;
    if !device.is_cpu() {
        model.to_device(device)?;
    }
    model.eval();
    Ok((model, meta))
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::Path;

    use folo_core::Device;
    use folo_nn::io::{FileKind, FileMetadata, FloatDType, FoloFile, export_module_any, save_weights_any};

    use super::{
        WORLD_VALUE_TASK, WorldValueHead, WorldValueHeadMeta, load_value_head_from_file,
        world_value_task_kind,
    };
    use crate::error::{Result, WorldError};

    impl WorldValueHead {
        /// Save this [`WorldValueHead`] atomically to a standalone `.folo`
        /// (`folo.task = "world-value"`) weights file.
        pub fn save_folo(&self, path: impl AsRef<Path>) -> Result<()> {
            self.save_folo_with_metrics(path, None)
        }

        /// Save this [`WorldValueHead`] with optional JSON metrics to a `.folo` weights file.
        pub fn save_folo_with_metrics(
            &self,
            path: impl AsRef<Path>,
            metrics: Option<serde_json::Value>,
        ) -> Result<()> {
            let meta = WorldValueHeadMeta::from_model(self)?;
            let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
            save_weights_any(path, &FileMetadata::from(cm), self)?;
            Ok(())
        }

        /// Export unfused `F16` [`WorldValueHead`] weights atomically to `path`.
        pub fn export_f16(&self, path: impl AsRef<Path>) -> Result<()> {
            let meta = WorldValueHeadMeta::from_model(self)?;
            let cm = meta.to_custom_metadata(FileKind::Weights, None)?;
            export_module_any(path, &FileMetadata::from(cm), self, FloatDType::F16, false)?;
            Ok(())
        }

        /// Load an eval-mode [`WorldValueHead`] from a `.folo` (`folo.task = "world-value"`) file
        /// onto `device`.
        pub fn load_folo(path: impl AsRef<Path>, device: Device) -> Result<Self> {
            let file = FoloFile::open(path)?;
            let (model, _meta) = load_value_head_from_file(&file, device)?;
            Ok(model)
        }
    }

    /// Inspect only the [`WorldValueHeadMeta`] of a `world-value` `.folo` file without allocating weights.
    pub fn inspect_world_value_head_meta(path: impl AsRef<Path>) -> Result<WorldValueHeadMeta> {
        let file = FoloFile::open(path)?;
        if file.task() != world_value_task_kind() {
            return Err(WorldError::Invalid(format!(
                "expected folo.task = `{WORLD_VALUE_TASK}`, found `{}`",
                file.task()
            )));
        }
        let cm = file
            .as_custom_metadata()
            .ok_or_else(|| WorldError::Invalid("world-value .folo file is missing CustomMetadata".into()))?;
        let meta: WorldValueHeadMeta = cm.parse_config()?;
        meta.validate()?;
        Ok(meta)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::inspect_world_value_head_meta;

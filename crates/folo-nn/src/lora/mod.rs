//! Low-rank adaptation (LoRA, <https://arxiv.org/abs/2106.09685>): fine-tune a frozen model through small factors.
//!
//! An adapted layer computes `W + scale · B·A` with `scale = alpha / rank`. `W` stays frozen. `A` starts Kaiming
//! uniform and `B` starts at zero, so an adapter changes nothing until it is trained.
//!
//! There are two ways to use it:
//!
//! - [`LoraLinear`] and [`LoraConv2d`] are layers. They compute the low-rank path beside the frozen one.
//! - [`LoraAdapters`] adapts the [`Linear`](crate::Linear) and [`Conv2d`](crate::Conv2d) layers of any existing
//!   model without changing its types. The model keeps `W + scale · B·A` in its own weights, so its forward costs
//!   the same as before, fused kernels still apply and a saved model is already merged.
//!
//! [`LoraFile`] is the adapter alone as a small `.folo` file (docs/FORMAT.md) that is applied to its base model.
//!
//! ```
//! use folo_core::{Tensor, rng::Rng};
//! use folo_nn::lora::{LoraConfig, LoraLinear};
//! use folo_nn::{Forward, Linear, Module};
//!
//! # fn main() -> folo_nn::Result<()> {
//! let mut rng = Rng::seed(0);
//! let base = Linear::new(16, 8, true, &mut rng);
//! let x = Tensor::rand_uniform([4, 16], -1.0, 1.0, &mut rng);
//! let before = base.forward(&x)?.to_vec::<f32>()?;
//!
//! let mut layer = LoraLinear::new(base, &LoraConfig::new(4), &mut rng)?;
//! assert_eq!(layer.forward(&x)?.to_vec::<f32>()?, before);
//! assert_eq!(layer.num_parameters(), 4 * 16 + 8 * 4); // only A and B are trained
//!
//! layer.merge_weights()?;
//! assert_eq!(layer.forward(&x)?.to_vec::<f32>()?, before);
//! # Ok(())
//! # }
//! ```

mod adapters;
mod file;
mod layers;
mod target;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use serde::{Deserialize, Serialize};

pub use adapters::{LoraAdapters, LoraFactors, LoraPair};
pub use file::{
    LORA_TASK, LoraBaseCheck, LoraFile, LoraLoadReport, base_fingerprint, load_lora_adapters,
    save_lora_adapters,
};
pub use layers::{LoraConv2d, LoraLinear, freeze_base};
pub use target::LoraTarget;

use crate::Result;
use crate::init::{FanMode, kaiming_uniform};
use crate::module::Module;

/// Name of the down projection `A` in a layer.
pub(crate) const LORA_A: &str = "lora_a";
/// Name of the up projection `B` in a layer.
pub(crate) const LORA_B: &str = "lora_b";

/// Settings of a low-rank adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraConfig {
    /// Rank `r` of the update, at least 1.
    pub rank: usize,
    /// Strength of the update. It is scaled by `alpha / rank`.
    pub alpha: f32,
    /// Probability of dropping an input of the low-rank path in training, in `[0, 1)`. Only [`LoraLinear`] and
    /// [`LoraConv2d`] support it.
    #[serde(default)]
    pub dropout: f32,
    /// The layers of a model to adapt.
    #[serde(default)]
    pub target: LoraTarget,
}

impl LoraConfig {
    /// Rank `rank` with `alpha = rank` (scale 1), no dropout and the default target.
    pub fn new(rank: usize) -> Self {
        Self { rank, alpha: rank as f32, dropout: 0.0, target: LoraTarget::default() }
    }

    crate::layers::config_setters! {
        /// Set the strength of the update.
        alpha: f32;
        /// Set the dropout of the low-rank path.
        dropout: f32;
        /// Set the layers to adapt.
        target: LoraTarget;
    }

    /// The factor `alpha / rank` of the low-rank update.
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Check every setting.
    pub fn validate(&self) -> Result<()> {
        invalid_if!(self.rank == 0, "LoRA: rank must be at least 1");
        invalid_if!(
            !(self.alpha.is_finite() && self.alpha > 0.0),
            "LoRA: alpha must be finite and positive, got {}",
            self.alpha
        );
        invalid_if!(
            !(0.0..1.0).contains(&self.dropout),
            "LoRA: dropout must be in [0, 1), got {}",
            self.dropout
        );
        self.target.validate()
    }
}

/// Name of the tensor `name` of the layer at `path`, which is empty if the layer is the whole model.
fn join(path: &str, name: &str) -> String {
    if path.is_empty() { name.to_string() } else { format!("{path}.{name}") }
}

/// Call `f` on `model`, with an empty path, and on every module in it.
fn visit_modules(model: &dyn Module, f: &mut dyn FnMut(&str, &dyn Module)) {
    f("", model);
    model.for_each_module(f);
}

/// Fresh factors of a weight `[out, in]` or `[out, in, k, k]`: `A` Kaiming uniform with PyTorch's `a = √5`, which is
/// `U(±1 / √fan_in)`, and `B` zero.
fn new_factors(weight: &Tensor, rank: usize, rng: &mut Rng) -> Result<(Tensor, Tensor)> {
    let (a_dims, b_dims) = factor_dims(weight.dims(), rank)?;
    let a = kaiming_uniform(a_dims, 5f64.sqrt(), FanMode::FanIn, rng)?.to_device(weight.device())?;
    let b = Tensor::zeros_with(b_dims, DType::F32, weight.device())?;
    Ok((a.detach().requires_grad_(), b.requires_grad_()))
}

/// Shapes of `A` and `B`: `[r, in]` and `[out, r]`, or `[r, in, k, k]` and `[out, r, 1, 1]`.
fn factor_dims(weight: &[usize], rank: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    invalid_if!(
        !matches!(weight.len(), 2 | 4) || weight.contains(&0),
        "LoRA adapts [out, in] and [out, in, k, k] weights, got {weight:?}"
    );
    invalid_if!(rank == 0, "LoRA: rank must be at least 1");
    let (mut a, mut b) = (weight.to_vec(), vec![weight[0], rank]);
    a[0] = rank;
    b.resize(weight.len(), 1);
    Ok((a, b))
}

/// `t` as a matrix with its first dimension as rows.
fn as_matrix(t: &Tensor) -> Result<Tensor> {
    let rows = t.dims()[0];
    Ok(t.reshape([rows, t.numel() / rows.max(1)])?)
}

/// `B·A` in the shape of `weight`, as `F32`.
fn low_rank_product(weight: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let [a, b] = [a, b].map(|t| as_matrix(t).and_then(|t| Ok(t.to_dtype(DType::F32)?)));
    Ok(b?.matmul(&a?)?.reshape(weight.shape())?)
}

/// Allocate a fresh tensor matching `t`'s shape, dtype, and device and copy its storage without gradients.
fn clone_storage(t: &Tensor) -> Result<Tensor> {
    let _g = no_grad();
    let copy = Tensor::zeros_with(t.shape(), t.dtype(), t.device())?;
    copy.copy_from(t)?;
    Ok(copy)
}

/// Add `scale · B·A` to `weight` in place.
fn add_delta(weight: &Tensor, a: &Tensor, b: &Tensor, scale: f32) -> Result<()> {
    let _g = no_grad();
    let delta = low_rank_product(weight, a, b)?.to_device(weight.device())?;
    if weight.dtype() == DType::F32 {
        return Ok(weight.add_scaled_assign(&delta, scale)?);
    }
    let sum = weight.to_dtype(DType::F32)?.add(&delta.mul_scalar(scale)?)?;
    Ok(weight.copy_from(&sum.to_dtype(weight.dtype())?)?)
}

//! Layers with a low-rank path beside a frozen weight: [`LoraLinear`] and [`LoraConv2d`].

use std::any::Any;
use std::sync::Mutex;

use folo_core::rng::Rng;
use folo_core::{Conv2dParams, DType, Tensor};

use super::{LORA_A, LORA_B, LoraConfig, add_delta, new_factors, visit_modules};
use crate::init::copy_;
use crate::module::{Forward, Mode, Module, TensorKind};
use crate::{Conv2d, Linear, Result};

/// A layer an adapter can cover.
pub(super) enum Adaptable<'a> {
    Linear(&'a Linear),
    Conv2d(&'a Conv2d),
}

impl<'a> Adaptable<'a> {
    /// `m` if it is a linear layer or a convolution with one group.
    pub(super) fn of(m: &'a dyn Module) -> Option<Self> {
        let any = m as &dyn Any;
        if let Some(l) = any.downcast_ref::<Linear>() {
            return Some(Self::Linear(l));
        }
        any.downcast_ref::<Conv2d>().filter(|c| c.config().groups == 1).map(Self::Conv2d)
    }

    pub(super) fn weight(&self) -> &'a Tensor {
        match self {
            Self::Linear(l) => &l.weight,
            Self::Conv2d(c) => &c.weight,
        }
    }
}

/// The trained half of a layer, shared by both kinds.
struct Path {
    a: Tensor,
    b: Tensor,
    scale: f32,
    dropout: f32,
    rng: Mutex<Rng>,
    mode: Mode,
    /// The frozen weight while `weight` holds the merged one.
    unmerged: Option<Tensor>,
}

impl Path {
    fn new(weight: &Tensor, bias: Option<&Tensor>, cfg: &LoraConfig, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        invalid_if!(
            weight.dtype() != DType::F32,
            "LoRA: the layer to adapt is {}, training needs F32; convert it first, and the adapted layer afterwards",
            weight.dtype()
        );
        let (a, b) = new_factors(weight, cfg.rank, rng)?;
        let rng = Mutex::new(if cfg.dropout > 0.0 { rng.fork() } else { Rng::seed(0) });
        weight.set_requires_grad(false);
        if let Some(b) = bias {
            b.set_requires_grad(false);
        }
        Ok(Self { a, b, scale: cfg.scale(), dropout: cfg.dropout, rng, mode: Mode::new(), unmerged: None })
    }

    /// `x` with elements dropped at rate `dropout` and the others scaled up to keep the mean.
    fn drop_input(&self, x: &Tensor) -> Result<Tensor> {
        if self.dropout == 0.0 || !self.mode.is_training() {
            return Ok(x.clone());
        }
        let keep = 1.0 - self.dropout;
        let mask: Vec<f32> = {
            let mut rng = self.rng.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (0..x.numel()).map(|_| if rng.next_f32() < keep { 1.0 / keep } else { 0.0 }).collect()
        };
        let mask = Tensor::from_vec(mask, x.shape().clone())?.to_dtype(x.dtype())?.to_device(x.device())?;
        Ok(x.mul(&mask)?)
    }

    fn merge(&mut self, weight: &Tensor) -> Result<()> {
        if self.unmerged.is_none() {
            let base = Tensor::zeros_with(weight.shape(), weight.dtype(), weight.device())?;
            copy_(&base, weight)?;
            add_delta(weight, &self.a, &self.b, self.scale)?;
            self.unmerged = Some(base);
        }
        Ok(())
    }

    fn unmerge(&mut self, weight: &Tensor) -> Result<()> {
        if let Some(base) = &self.unmerged {
            copy_(weight, &base.to_dtype(weight.dtype())?.to_device(weight.device())?)?;
            // A merged layer does not list its factors, so a conversion of the model passed them by.
            for t in [&self.a, &self.b] {
                t.to_dtype_(weight.dtype())?;
                t.to_device_(weight.device())?;
            }
            self.unmerged = None;
        }
        Ok(())
    }

    /// The frozen weight and bias are buffers, so optimizer groups hold only the factors. A merged layer lists the
    /// tensors of the plain layer it equals.
    fn visit(&self, weight: &Tensor, bias: Option<&Tensor>, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("weight", weight, TensorKind::Buffer);
        if let Some(b) = bias {
            f("bias", b, TensorKind::Buffer);
        }
        if self.unmerged.is_none() {
            f(LORA_A, &self.a, TensorKind::Parameter);
            f(LORA_B, &self.b, TensorKind::Parameter);
        }
    }
}

macro_rules! lora_layer {
    ($(#[$doc:meta])* $name:ident($base:ident), $path_forward:expr) => {
        $(#[$doc])*
        pub struct $name {
            base: $base,
            path: Path,
        }

        impl $name {
            /// The frozen layer. Its weight is the merged one between [`Self::merge_weights`] and
            /// [`Self::unmerge_weights`].
            pub fn base(&self) -> &$base {
                &self.base
            }

            /// The down projection `A` and the up projection `B`.
            pub fn factors(&self) -> (&Tensor, &Tensor) {
                (&self.path.a, &self.path.b)
            }

            /// The factor `alpha / rank` of the low-rank path.
            pub fn scale(&self) -> f32 {
                self.path.scale
            }

            /// Whether the weight holds the adapter.
            pub fn is_merged(&self) -> bool {
                self.path.unmerged.is_some()
            }

            /// Add `scale · B·A` to the weight. The forward then costs what the plain layer's does, trains nothing
            /// and lists only the plain layer's tensors. The frozen weight is kept, so this holds a second copy of it.
            pub fn merge_weights(&mut self) -> Result<()> {
                self.path.merge(&self.base.weight)
            }

            /// Take the adapter out of the weight again. This restores the frozen weight bit for bit. If the layer was
            /// moved or converted while merged, its factors follow.
            pub fn unmerge_weights(&mut self) -> Result<()> {
                self.path.unmerge(&self.base.weight)
            }

            /// The plain layer with the adapter merged into its weight.
            pub fn into_merged(mut self) -> Result<$base> {
                self.merge_weights()?;
                Ok(self.base)
            }
        }

        impl Module for $name {
            fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
                self.path.visit(&self.base.weight, self.base.bias.as_ref(), f);
            }

            fn mode(&self) -> Option<&Mode> {
                Some(&self.path.mode)
            }
        }

        impl Forward for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                let y = self.base.forward(x)?;
                if self.is_merged() {
                    return Ok(y);
                }
                let low_rank: fn(&$base, &Path, &Tensor) -> Result<Tensor> = $path_forward;
                let delta = low_rank(&self.base, &self.path, &self.path.drop_input(x)?)?;
                Ok(y.add(&delta.mul_scalar(self.path.scale)?)?)
            }
        }
    };
}

lora_layer! {
    /// A frozen [`Linear`] with a trained low-rank path: `y = x·Wᵀ + b + scale · (x·Aᵀ)·Bᵀ`.
    ///
    /// Tensor names: `weight`, `bias` (both frozen buffers), `lora_a` `[r, in]` and `lora_b` `[out, r]`.
    ///
    /// Dropout draws a new mask in every training forward, so do not put a layer with dropout inside
    /// [`checkpoint_module`](crate::checkpoint_module), which repeats the forward.
    LoraLinear(Linear),
    |_, p, x| {
        let last = x.dims().last().copied().unwrap_or(1);
        let mut out = x.dims().to_vec();
        if let Some(d) = out.last_mut() {
            *d = p.b.dims()[0];
        }
        let rows = x.reshape([x.numel() / last.max(1), last])?;
        Ok(rows.matmul(&p.a.t()?)?.matmul(&p.b.t()?)?.reshape(out)?)
    }
}

lora_layer! {
    /// A frozen [`Conv2d`] with a trained low-rank path: a convolution `A` with the layer's own kernel, stride,
    /// padding and dilation into `r` channels, then a 1×1 convolution `B`.
    ///
    /// Tensor names: `weight`, `bias` (both frozen buffers), `lora_a` `[r, in, k, k]` and `lora_b` `[out, r, 1, 1]`.
    /// Dropout has the same limit as in [`LoraLinear`].
    LoraConv2d(Conv2d),
    |base, p, x| {
        let up = Conv2dParams { stride: [1; 2], padding: [0; 2], dilation: [1; 2], groups: 1 };
        Ok(x.conv2d_with(&p.a, None, &base.config().params())?.conv2d_with(&p.b, None, &up)?)
    }
}

impl LoraLinear {
    /// Freeze `base`, which must be `F32`, and give it a new adapter.
    pub fn new(base: Linear, config: &LoraConfig, rng: &mut Rng) -> Result<Self> {
        let path = Path::new(&base.weight, base.bias.as_ref(), config, rng)?;
        Ok(Self { base, path })
    }
}

impl LoraConv2d {
    /// Freeze `base` and give it a new adapter. `base` must be `F32` and have one group: a depthwise or grouped
    /// convolution has no low-rank form that saves weights.
    pub fn new(base: Conv2d, config: &LoraConfig, rng: &mut Rng) -> Result<Self> {
        let groups = base.config().groups;
        invalid_if!(groups != 1, "LoraConv2d: needs a convolution with one group, got {groups}");
        let path = Path::new(&base.weight, base.bias.as_ref(), config, rng)?;
        Ok(Self { base, path })
    }
}

/// The scale and factors of `m` if it is an unmerged LoRA layer.
pub(super) fn lora_layer(m: &dyn Module) -> Option<(f32, &Tensor, &Tensor)> {
    let any = m as &dyn Any;
    let path = any
        .downcast_ref::<LoraLinear>()
        .map(|l| &l.path)
        .or_else(|| any.downcast_ref::<LoraConv2d>().map(|c| &c.path))?;
    path.unmerged.is_none().then_some((path.scale, &path.a, &path.b))
}

/// Whether `m` is a LoRA layer that is merged.
pub(super) fn is_merged_layer(m: &dyn Module) -> bool {
    let any = m as &dyn Any;
    any.downcast_ref::<LoraLinear>().is_some_and(LoraLinear::is_merged)
        || any.downcast_ref::<LoraConv2d>().is_some_and(LoraConv2d::is_merged)
}

/// Freeze every tensor of `model` except the factors of its LoRA layers.
pub fn freeze_base(model: &dyn Module) {
    let mut factors = std::collections::HashSet::new();
    let mut note = |m: &dyn Module| {
        if let Some((_, a, b)) = lora_layer(m) {
            factors.extend([a.id(), b.id()]);
        }
    };
    visit_modules(model, &mut |_, m| note(m));
    for t in model.named_tensors() {
        if !factors.contains(&t.tensor.id()) {
            t.tensor.set_requires_grad(false);
        }
    }
}

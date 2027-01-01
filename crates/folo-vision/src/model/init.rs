//! Shared layer construction for v1 and v2 detectors.

use folo_core::rng::Rng;
use folo_core::{Shape, Tensor};
use folo_nn::io::{Metadata, ModelConfig};
use folo_nn::{
    Activation, BN_EPS, BN_MOMENTUM, BatchNorm2d, Conv2d, Conv2dConfig, ConvBnAct, Linear, Result, init,
};

/// Construction context: the model's RNG stream and the BatchNorm options of its config.
pub struct Init<'a> {
    /// The seeded stream every conv weight draws from, in canonical order.
    pub rng: &'a mut Rng,
    /// BatchNorm ε (`folo.config.bn_eps`).
    pub bn_eps: f64,
    /// BatchNorm momentum (`folo.config.bn_momentum`).
    pub bn_momentum: f64,
}

impl<'a> Init<'a> {
    /// docs/MODEL.md's BatchNorm defaults (`eps = 1e-3`, `momentum = 0.03`).
    pub fn new(rng: &'a mut Rng) -> Self {
        Init { rng, bn_eps: BN_EPS, bn_momentum: BN_MOMENTUM }
    }

    /// `Conv(c1→c2, k, s, g, act)` (MODEL.md §2.1).
    pub fn conv_with(
        &mut self,
        c1: usize,
        c2: usize,
        k: usize,
        s: usize,
        g: usize,
        act: Activation,
    ) -> ConvBnAct {
        self.layers().conv_with(c1, c2, k, s, g, act)
    }

    /// `Conv(c1→c2, k, s)` with SiLU.
    pub fn conv(&mut self, c1: usize, c2: usize, k: usize, s: usize) -> ConvBnAct {
        self.layers().conv(c1, c2, k, s)
    }

    pub(super) fn layers(&mut self) -> LayerInit<'_> {
        LayerInit::Seeded(Init { rng: self.rng, ..*self })
    }
}

/// Strict inference loads and EMA copies overwrite every weight. Keep their placeholders
/// private so new models and partial loads always draw from the seeded stream.
pub(super) enum LayerInit<'a> {
    Seeded(Init<'a>),
    Load(&'a Metadata),
    /// A load that builds the layers unfused, whatever the file holds.
    LoadUnfused(&'a ModelConfig),
    Ema(&'a ModelConfig),
}

impl LayerInit<'_> {
    /// A tensor of zeros that a file or a copy overwrites.
    fn empty(&self, shape: impl Into<Shape>) -> Tensor {
        self.full(shape, 0.0)
    }

    /// A tensor with `value` in every element, the start value of a fresh model.
    pub(super) fn full(&self, shape: impl Into<Shape>, value: f32) -> Tensor {
        let shape = shape.into();
        match self {
            // Ordinary memory. A buffer of the engine's cache goes back there when the model moves to a GPU, and the
            // cache keeps it, because it was once missing.
            Self::Load(_) | Self::LoadUnfused(_) => {
                let values = vec![value; shape.numel()];
                Tensor::from_vec(values, shape).expect("a value for each element")
            }
            // A training run asks the cache for them again.
            Self::Ema(_) | Self::Seeded(_) => Tensor::full(shape, value),
        }
    }

    /// Whether the tensors come from a fused file, which holds folded scales inside its convolutions.
    pub(super) fn is_fused_load(&self) -> bool {
        matches!(self, Self::Load(m) if m.fused)
    }

    pub(super) fn batch_norm(&self, c: usize) -> BatchNorm2d {
        let (eps, momentum) = match self {
            Self::Seeded(i) => (i.bn_eps, i.bn_momentum),
            Self::Load(m) => (m.config.bn_eps, m.config.bn_momentum),
            Self::LoadUnfused(c) | Self::Ema(c) => (c.bn_eps, c.bn_momentum),
        };
        BatchNorm2d::with_options(c, eps, momentum)
    }

    pub(super) fn conv_with(
        &mut self,
        c1: usize,
        c2: usize,
        k: usize,
        s: usize,
        g: usize,
        act: Activation,
    ) -> ConvBnAct {
        let cfg = Conv2dConfig::new(c1, c2, k).stride(s).groups(g);
        match self {
            Self::Seeded(i) => ConvBnAct::with_config(cfg, act, i.bn_eps, i.bn_momentum, i.rng),
            Self::Load(_) | Self::LoadUnfused(_) | Self::Ema(_) => {
                // A fused file already contains the bias. Folded parameters have gradients off.
                let fused = self.is_fused_load();
                let conv = self.empty_conv(cfg.bias(fused), !fused);
                ConvBnAct { conv, bn: (!fused).then(|| self.batch_norm(c2)), act }
            }
        }
    }

    pub(super) fn conv(&mut self, c1: usize, c2: usize, k: usize, s: usize) -> ConvBnAct {
        self.conv_with(c1, c2, k, s, 1, Activation::Silu)
    }

    fn empty_conv(&self, cfg: Conv2dConfig, requires_grad: bool) -> Conv2d {
        let empty = |shape: &[usize]| {
            let t = self.empty(shape);
            t.set_requires_grad(requires_grad);
            t
        };
        let weight = empty(&cfg.weight_shape());
        let bias = cfg.bias.then(|| empty(&[cfg.out_channels]));
        Conv2d::from_tensors(cfg, weight, bias).expect("validated detector convolution")
    }

    pub(super) fn conv2d(&mut self, cfg: Conv2dConfig) -> Conv2d {
        match self {
            Self::Seeded(i) => Conv2d::new(cfg, i.rng),
            Self::Load(_) | Self::LoadUnfused(_) | Self::Ema(_) => self.empty_conv(cfg, true),
        }
    }

    pub(super) fn linear(&mut self, inputs: usize, outputs: usize) -> Linear {
        self.linear_with_bias(inputs, outputs, true)
    }

    pub(super) fn linear_no_bias(&mut self, inputs: usize, outputs: usize) -> Linear {
        self.linear_with_bias(inputs, outputs, false)
    }

    fn linear_with_bias(&mut self, inputs: usize, outputs: usize, bias: bool) -> Linear {
        match self {
            Self::Seeded(i) => Linear::new(inputs, outputs, bias, i.rng),
            Self::Load(_) | Self::LoadUnfused(_) | Self::Ema(_) => Linear {
                weight: self.empty([outputs, inputs]).requires_grad_(),
                bias: bias.then(|| self.empty([outputs]).requires_grad_()),
            },
        }
    }

    pub(super) fn zero_linear(&mut self, inputs: usize, outputs: usize) -> Result<Linear> {
        // Even zero-initialized projections consume their original draws on the seeded path.
        let proj = self.linear(inputs, outputs);
        init::constant_(&proj.weight, 0.0)?;
        if let Some(b) = &proj.bias {
            init::constant_(b, 0.0)?;
        }
        Ok(proj)
    }

    pub(super) fn uniform(&mut self, shape: [usize; 4], bound: f64) -> Tensor {
        match self {
            Self::Seeded(i) => init::uniform(shape, bound, i.rng),
            Self::Load(_) | Self::LoadUnfused(_) | Self::Ema(_) => self.empty(shape),
        }
    }

    pub(super) fn randn(&mut self, shape: impl Into<Shape>, std: f32) -> Tensor {
        let shape = shape.into();
        match self {
            Self::Seeded(i) => Tensor::randn(shape, 0.0, std, i.rng),
            Self::Load(_) | Self::LoadUnfused(_) | Self::Ema(_) => self.empty(shape),
        }
    }
}

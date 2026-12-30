//! `ConvBnAct` (docs/MODEL.md §2.1 `Conv` block) and Conv+BN fusion (§9.1).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, is_grad_enabled};

use super::batchnorm::{BN_EPS, BN_MOMENTUM, BatchNorm2d};
use super::conv::{Conv2d, Conv2dConfig};
use super::simple::Activation;
use crate::module::{Forward, Module};
use crate::{Error, Result};

/// `Conv(c1→c2, k, s, g, act)`: `act(BN(conv2d(x)))` with a bias-free conv (or fused conv+bias once fused).
pub struct ConvBnAct {
    /// The convolution (no bias unless fused).
    pub conv: Conv2d,
    /// The BatchNorm; `None` once fused.
    pub bn: Option<BatchNorm2d>,
    /// The activation applied last.
    pub act: Activation,
}

impl ConvBnAct {
    /// `Conv(c1→c2, k, s, g=groups, act)` with padding `k / 2` and default BatchNorm options.
    pub fn new(
        c1: usize,
        c2: usize,
        k: usize,
        s: usize,
        groups: usize,
        act: Activation,
        rng: &mut Rng,
    ) -> Self {
        let cfg = Conv2dConfig::new(c1, c2, k).stride(s).groups(groups).bias(false);
        Self::with_config(cfg, act, BN_EPS, BN_MOMENTUM, rng)
    }

    /// From a conv config (`bias` forced off) and explicit BatchNorm options.
    pub fn with_config(cfg: Conv2dConfig, act: Activation, eps: f64, momentum: f64, rng: &mut Rng) -> Self {
        Self {
            conv: Conv2d::new(cfg.bias(false), rng),
            bn: Some(BatchNorm2d::with_options(cfg.out_channels, eps, momentum)),
            act,
        }
    }

    /// The fused structure (conv with bias, no BatchNorm) for loading `folo.fused = "true"` files.
    pub fn new_fused(
        c1: usize,
        c2: usize,
        k: usize,
        s: usize,
        groups: usize,
        act: Activation,
        rng: &mut Rng,
    ) -> Self {
        let cfg = Conv2dConfig::new(c1, c2, k).stride(s).groups(groups).bias(true);
        Self { conv: Conv2d::new(cfg, rng), bn: None, act }
    }

    /// True once the BatchNorm has been folded into the conv.
    pub fn is_fused(&self) -> bool {
        self.bn.is_none()
    }

    /// Fold the BatchNorm into the conv in `F32`, in place (no-op if already fused).
    pub fn fuse_(&mut self) -> Result<()> {
        let Some(bn) = self.bn.take() else { return Ok(()) };
        let dtype = self.conv.weight.dtype();
        let (w, b) = fuse_conv_bn(
            &self.conv.weight,
            self.conv.bias.as_ref(),
            &bn.weight,
            &bn.bias,
            &bn.running_mean,
            &bn.running_var,
            bn.eps,
        )?;
        self.conv = Conv2d::from_tensors(*self.conv.config(), w.to_dtype(dtype)?, Some(b.to_dtype(dtype)?))?;
        Ok(())
    }

    /// `forward(&Tensor::cat(xs, 1))`, using [`Tensor::conv2d_act_cat`] when running fused or folded-eval.
    pub fn forward_cat(&self, xs: &[&Tensor]) -> Result<Tensor> {
        let first = *xs.first().ok_or_else(|| Error::Invalid("ConvBnAct::forward_cat: no inputs".into()))?;
        let (p, act) = (self.conv.config().params(), self.act.unary_op());
        match &self.bn {
            None => Ok(Tensor::conv2d_act_cat(xs, &self.conv.weight, self.conv.bias.as_ref(), &p, act)?),
            Some(bn) if !bn.is_training() && (!first.device().is_cpu() || !is_grad_enabled()) => {
                let (w, b) = self.folded_eval(bn)?;
                Ok(Tensor::conv2d_act_cat(xs, &w, Some(&b), &p, act)?)
            }
            Some(_) => self.forward(&Tensor::cat(xs, 1)?),
        }
    }

    fn folded_eval(&self, bn: &BatchNorm2d) -> Result<(Tensor, Tensor)> {
        let (scale, shift) = bn.eval_scale_shift()?;
        let w = self.conv.weight.mul(&scale.reshape([scale.numel(), 1, 1, 1])?)?;
        let b = match &self.conv.bias {
            Some(cb) => cb.mul(&scale)?.add(&shift)?,
            None => shift,
        };
        Ok((w, b))
    }
}

crate::impl_module_children!(ConvBnAct => conv, (opt bn));

impl Forward for ConvBnAct {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (p, act) = (self.conv.config().params(), self.act.unary_op());
        match &self.bn {
            None => Ok(x.conv2d_act(&self.conv.weight, self.conv.bias.as_ref(), &p, act)?),
            Some(bn) if bn.is_training() => bn.forward_act(&self.conv.forward(x)?, self.act),
            Some(bn) if !x.device().is_cpu() || !is_grad_enabled() => {
                let (w, b) = self.folded_eval(bn)?;
                Ok(x.conv2d_act(&w, Some(&b), &p, act)?)
            }
            Some(bn) => self.act.forward(&bn.forward(&self.conv.forward(x)?)?),
        }
    }
}

/// Fold BatchNorm into the preceding convolution in `F32` (docs/MODEL.md §9.1):
/// `k = γ / sqrt(running_var + eps)`, `W' = W · k`, `b' = β + (b − running_mean) · k`.
pub fn fuse_conv_bn(
    weight: &Tensor,
    conv_bias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let o = *weight.dims().first().ok_or_else(|| Error::Invalid("fuse_conv_bn: scalar weight".into()))?;
    let vec = |t: &Tensor, what: &str| -> Result<Vec<f32>> {
        invalid_if!(t.dims() != [o], "fuse_conv_bn: {what} is {:?}, expected [{o}]", t.dims());
        Ok(t.to_dtype(DType::F32)?.to_vec::<f32>()?)
    };
    let (g, be, rm, rv) = (
        vec(gamma, "weight")?,
        vec(beta, "bias")?,
        vec(running_mean, "running_mean")?,
        vec(running_var, "running_var")?,
    );
    let cb = conv_bias.map(|b| vec(b, "conv bias")).transpose()?;
    let src = weight.to_device(Device::Cpu)?.to_dtype(DType::F32)?;
    let mut w = folo_core::cpu::take_buffer(src.numel());
    let (per, eps) = (w.len() / o.max(1), eps as f32);
    let k: Vec<f32> = g.iter().zip(&rv).map(|(&g, &v)| g / (v + eps).sqrt()).collect();
    src.with_f32_slice(|src| {
        for (c, &k) in k.iter().enumerate() {
            let at = c * per..(c + 1) * per;
            w[at.clone()].iter_mut().zip(&src[at]).for_each(|(d, &v)| *d = v * k);
        }
    })?;
    let mut b = vec![0f32; o];
    for c in 0..o {
        let k = k[c];
        b[c] = match &cb {
            Some(cb) => (cb[c] - rm[c]) * k + be[c],
            None => be[c] - rm[c] * k,
        };
    }
    let dev = weight.device();
    let to = |t: Tensor| -> Result<Tensor> { Ok(if dev == Device::Cpu { t } else { t.to_device(dev)? }) };
    Ok((to(Tensor::from_vec(w, weight.shape().clone())?)?, to(Tensor::from_vec(b, [o])?)?))
}

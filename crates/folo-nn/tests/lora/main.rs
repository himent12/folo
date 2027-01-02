//! Low-rank adaptation: layers, adapters over plain models, adapter files and checkpoints.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::lora::{LoraConfig, LoraTarget};
use folo_nn::*;

#[path = "../common/mod.rs"]
mod common;

mod adapters;
mod checkpoint;
mod file;
mod layers;

pub(crate) use common::{
    assert_bits_eq, assert_err_contains, bits, close_tol, f32s, mk_opt, no_grad_run, randn, state_bits,
};

/// Fill the factors of a layer or adapter set with random values, as if it had been trained.
pub(crate) fn randomize(params: &[(String, Tensor)], rng: &mut Rng) {
    let _g = no_grad();
    for (name, t) in params.iter().filter(|(n, _)| n.ends_with(".lora_b") || n == "lora_b") {
        assert!(f32s(t).iter().all(|v| *v == 0.0), "{name} starts at zero");
        t.copy_from(&Tensor::randn(t.shape(), 0.0, 0.3, rng)).unwrap();
    }
}

/// Compare `grad` of `param` with central differences of `loss`, which must read `param` in place.
#[track_caller]
pub(crate) fn check_grad(name: &str, param: &Tensor, grad: &Tensor, loss: &dyn Fn() -> f64) {
    let (start, grad) = (f32s(param), f32s(grad));
    assert_eq!(start.len(), grad.len(), "{name}");
    let set = |i: usize, d: f32| {
        let mut v = start.clone();
        v[i] += d;
        init::copy_(param, &Tensor::from_vec(v, param.shape().clone()).unwrap()).unwrap();
    };
    let eps = 1e-2f32;
    for i in (0..start.len()).step_by((start.len() / 24).max(1)) {
        set(i, eps);
        let up = loss();
        set(i, -eps);
        let want = (up - loss()) / f64::from(2.0 * eps);
        let got = f64::from(grad[i]);
        assert!((got - want).abs() <= 3e-3 + 1e-2 * want.abs(), "{name}[{i}]: {got} vs {want}");
    }
    set(0, 0.0);
}

/// `Σ y·w` with fixed weights `w`, computed in `f64`.
pub(crate) fn weighted_sum(y: &Tensor, w: &Tensor) -> f64 {
    f32s(y).iter().zip(f32s(w)).map(|(a, b)| f64::from(*a) * f64::from(b)).sum()
}

/// A small detector-like model: a conv stem, an attention block, a grouped conv, a neck and a head.
pub(crate) struct Net {
    pub(crate) stem: ConvBnAct,
    qkv: ConvBnAct,
    pe: ConvBnAct,
    proj: ConvBnAct,
    gate: Linear,
    pub(crate) head: Conv2d,
}

impl Net {
    pub(crate) fn new(seed: u64, out: usize) -> Self {
        let r = &mut Rng::seed(seed);
        let conv = |i, o, k, g, r: &mut Rng| ConvBnAct::new(i, o, k, 1, g, Activation::Silu, r);
        Self {
            stem: conv(3, 8, 3, 1, r),
            qkv: conv(8, 8, 1, 1, r),
            pe: conv(8, 8, 3, 8, r),
            proj: conv(8, 8, 1, 1, r),
            gate: Linear::new(8, 8, true, r),
            head: Conv2d::new(Conv2dConfig::new(8, out, 1), r),
        }
    }
}

impl Module for Net {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("backbone.stem", &self.stem);
        f("backbone.attn.qkv", &self.qkv);
        f("backbone.attn.pe", &self.pe);
        f("backbone.attn.proj", &self.proj);
        f("neck.gate.proj", &self.gate);
        f("head", &self.head);
    }
}

impl Forward for Net {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.stem.forward(x)?;
        let x = self.proj.forward(&self.pe.forward(&self.qkv.forward(&x)?)?)?;
        let y = self.gate.forward(&x.permute([0, 2, 3, 1])?)?.permute([0, 3, 1, 2])?;
        self.head.forward(&y.contiguous()?)
    }
}

pub(crate) fn patterns(p: &[&str]) -> LoraTarget {
    LoraTarget::CustomPatterns(p.iter().map(|s| s.to_string()).collect())
}

/// Freeze all of `net` but its head, as a LoRA run does.
pub(crate) fn freeze_all_but_head(net: &Net) {
    net.eval();
    for t in net.named_tensors() {
        if !t.name.starts_with("head.") {
            t.tensor.set_requires_grad(false);
        }
    }
}

#[test]
fn configs_are_validated() {
    let ok = LoraConfig::new(4);
    assert_eq!((ok.scale(), ok.clone().alpha(8.0).scale()), (1.0, 2.0));
    ok.validate().unwrap();
    for (bad, want) in [
        (LoraConfig { rank: 0, ..ok.clone() }, "rank"),
        (ok.clone().alpha(0.0), "alpha"),
        (ok.clone().alpha(f32::NAN), "alpha"),
        (ok.clone().dropout(1.0), "dropout"),
        (ok.clone().dropout(-0.1), "dropout"),
        (ok.clone().target(patterns(&[])), "custom_patterns"),
        (ok.clone().target(patterns(&["neck", " "])), "custom_patterns"),
    ] {
        assert_err_contains(bad.validate(), want);
    }
    let json = serde_json::to_string(&ok.clone().target(LoraTarget::AllLinear)).unwrap();
    assert_eq!(serde_json::from_str::<LoraConfig>(&json).unwrap(), ok.target(LoraTarget::AllLinear));
}

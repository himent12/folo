//! Adapters over the plain layers of an existing model: [`LoraAdapters`].

use std::collections::{HashMap, HashSet};

use folo_core::rng::Rng;
use folo_core::{DType, Grads, Tensor, TensorId, no_grad};

use super::layers::Adaptable;
use super::{LORA_A, LORA_B, LoraConfig, add_delta, as_matrix, join, new_factors, visit_modules};
use crate::module::{Module, TensorKind};
use crate::{Error, Result};

/// The factors of one layer.
#[derive(Debug, Clone)]
pub struct LoraPair {
    /// Path of the layer in its model, such as `backbone.stage2.cv1.conv`. Its weight is `<layer>.weight`. The path is
    /// empty if the layer is the whole model, and the names then have no `<layer>.`.
    pub layer: String,
    /// Down projection, `[r, in]` or `[r, in, k, k]`.
    pub a: Tensor,
    /// Up projection, `[out, r]` or `[out, r, 1, 1]`.
    pub b: Tensor,
}

impl LoraPair {
    /// Name of the adapted weight.
    pub fn weight_name(&self) -> String {
        join(&self.layer, "weight")
    }
}

/// The factors of several layers. Tensor names: `<layer>.lora_a` and `<layer>.lora_b`, all parameters.
#[derive(Debug, Clone, Default)]
pub struct LoraFactors(pub Vec<LoraPair>);

impl LoraFactors {
    /// A copy with its own storage and no gradients.
    pub fn snapshot(&self) -> Result<Self> {
        let _g = no_grad();
        let copy = |t: &Tensor| -> Result<Tensor> {
            let c = Tensor::zeros_with(t.shape(), t.dtype(), t.device())?;
            c.copy_from(t)?;
            Ok(c)
        };
        let pair = |p: &LoraPair| Ok(LoraPair { layer: p.layer.clone(), a: copy(&p.a)?, b: copy(&p.b)? });
        self.0.iter().map(pair).collect::<Result<_>>().map(Self)
    }
}

impl Module for LoraFactors {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for p in &self.0 {
            f(&join(&p.layer, LORA_A), &p.a, TensorKind::Parameter);
            f(&join(&p.layer, LORA_B), &p.b, TensorKind::Parameter);
        }
    }
}

/// Low-rank adapters for the layers of an existing model.
///
/// Attaching keeps a copy `W₀` of every covered weight. The model's own weight then always holds
/// `W₀ + scale · B·A`, so nothing about the model's forward changes. A training step is:
///
/// 1. run the model and its backward as usual,
/// 2. [`project_grads`](Self::project_grads): turn the gradient `G` of each covered weight into those of its factors,
///    `∂B = scale · G·Aᵀ` and `∂A = scale · Bᵀ·G`,
/// 3. step the optimizer on the factors and the other trained tensors,
/// 4. [`write_weights`](Self::write_weights): put the new `W₀ + scale · B·A` into the model.
///
/// Those are the gradients that [`LoraLinear`](super::LoraLinear) and [`LoraConv2d`](super::LoraConv2d) compute.
///
/// Tensor names: `<layer>.lora_a` and `<layer>.lora_b` (parameters), `<layer>.base` (the buffer `W₀`).
///
/// ```
/// use folo_core::{Tensor, rng::Rng};
/// use folo_nn::lora::{LoraAdapters, LoraConfig, LoraTarget};
/// use folo_nn::optim::{GradAccumulator, Optimizer, ParamGroup, Sgd};
/// use folo_nn::{Forward, Linear, Module, Sequential};
///
/// # fn main() -> folo_nn::Result<()> {
/// let mut rng = Rng::seed(0);
/// let model = Sequential::new()
///     .push_named("first", Linear::new(8, 8, true, &mut rng))
///     .push_named("last", Linear::new(8, 2, true, &mut rng));
/// let cfg = LoraConfig::new(2).target(LoraTarget::CustomPatterns(vec!["first".into()]));
/// let lora = LoraAdapters::attach(&model, &cfg, &|_| true, &mut rng)?;
///
/// let mut opt = Sgd::new(vec![ParamGroup::new("factors", lora.named_factors()).lr(0.1)])?;
/// let mut acc = GradAccumulator::new(&lora.parameters());
/// let x = Tensor::rand_uniform([4, 8], -1.0, 1.0, &mut rng);
/// let mut grads = model.forward(&x)?.square()?.mean_all()?.backward()?;
/// lora.project_grads(&mut grads)?;
/// acc.add_owned(grads)?;
/// opt.step(&acc)?;
/// lora.write_weights()?;
/// # Ok(())
/// # }
/// ```
pub struct LoraAdapters {
    config: LoraConfig,
    factors: LoraFactors,
    /// The model's weight and its frozen value, in the order of `factors`.
    weights: Vec<(Tensor, Tensor)>,
    grouped: Vec<String>,
}

impl LoraAdapters {
    /// Give new adapters to the layers of `model` that `config.target` covers and `eligible` accepts by path.
    ///
    /// The covered weights keep requiring gradients, because [`Self::project_grads`] reads them. Other tensors are
    /// left as they are: freeze the ones that must not train. Fails if no layer is covered.
    pub fn attach(
        model: &dyn Module,
        config: &LoraConfig,
        eligible: &dyn Fn(&str) -> bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        config.validate()?;
        invalid_if!(
            config.dropout > 0.0,
            "LoraAdapters: dropout acts on a layer's input, which a model with merged weights has no low-rank path \
             for; use LoraLinear and LoraConv2d, or set it to 0"
        );
        let (mut paths, mut grouped) = (HashSet::new(), Vec::new());
        visit_modules(model, &mut |path, m| {
            if Adaptable::of(m).is_some() {
                paths.insert(path.to_string());
            } else if (m as &dyn std::any::Any).is::<crate::Conv2d>() && eligible(path) {
                grouped.push(path.to_string());
            }
        });
        let (mut factors, mut weights) = (Vec::new(), Vec::new());
        let (mut seen, mut failed) = (HashSet::new(), None);
        visit_modules(model, &mut |path, m| {
            let Some(layer) = Adaptable::of(m) else { return };
            let weight = layer.weight();
            let covered = eligible(path) && config.target.covers(path, &layer, &|p| paths.contains(p));
            if failed.is_some() || !covered || !seen.insert(weight.id()) {
                return;
            }
            let mut add = || -> Result<()> {
                invalid_if!(
                    weight.dtype() != DType::F32,
                    "LoraAdapters: `{}` is {}, training needs F32",
                    join(path, "weight"),
                    weight.dtype()
                );
                let (a, b) = new_factors(weight, config.rank, rng)?;
                let base = Tensor::zeros_with(weight.shape(), DType::F32, weight.device())?;
                crate::init::copy_(&base, weight)?;
                weight.set_requires_grad(true);
                factors.push(LoraPair { layer: path.to_string(), a, b });
                weights.push((weight.clone(), base));
                Ok(())
            };
            failed = add().err();
        });
        if let Some(e) = failed {
            return Err(e);
        }
        invalid_if!(
            factors.is_empty(),
            "LoRA: no layer of the model matches the target {}; it has {} linear layers and ungrouped convolutions",
            serde_json::to_string(&config.target).unwrap_or_default(),
            paths.len()
        );
        Ok(Self { config: config.clone(), factors: LoraFactors(factors), weights, grouped })
    }

    /// The settings the adapters were made with.
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// The factors, sharing storage with the ones that are trained.
    pub fn factors(&self) -> &LoraFactors {
        &self.factors
    }

    /// The factors with their names, for an optimizer group.
    pub fn named_factors(&self) -> Vec<(String, Tensor)> {
        self.factors.named_parameters()
    }

    /// Eligible depthwise and grouped convolutions, which stay frozen under every target.
    pub fn grouped_layers(&self) -> &[String] {
        &self.grouped
    }

    pub(super) fn weight_ids(&self) -> HashSet<TensorId> {
        self.weights.iter().map(|(w, _)| w.id()).collect()
    }

    /// The frozen values `W₀` by the names of their weights.
    pub(super) fn base_weights(&self) -> HashMap<String, &Tensor> {
        self.factors.0.iter().zip(&self.weights).map(|(p, (_, base))| (p.weight_name(), base)).collect()
    }

    /// Replace the gradient of every covered weight by those of its factors.
    pub fn project_grads(&self, grads: &mut Grads) -> Result<()> {
        let _g = no_grad();
        let scale = self.config.scale();
        for (p, (weight, _)) in self.factors.0.iter().zip(&self.weights) {
            let Some(g) = grads.remove(weight) else { continue };
            let (g, a, b) = (as_matrix(&g)?, as_matrix(&p.a)?, as_matrix(&p.b)?);
            let db = g.matmul(&a.t()?)?.mul_scalar(scale)?.reshape(p.b.shape())?;
            let da = b.t()?.matmul(&g)?.mul_scalar(scale)?.reshape(p.a.shape())?;
            grads.insert(&p.a, da);
            grads.insert(&p.b, db);
        }
        Ok(())
    }

    /// Set every covered weight of the model to `W₀ + scale · B·A`.
    pub fn write_weights(&self) -> Result<()> {
        let _g = no_grad();
        for (p, (weight, base)) in self.factors.0.iter().zip(&self.weights) {
            weight.copy_from(base)?;
            add_delta(weight, &p.a, &p.b, self.config.scale())?;
        }
        Ok(())
    }

    /// Set the covered weights of `model`, another copy of the adapted one, to `W₀ + scale · B·A` with `factors`.
    /// For example, `factors` can be the moving average of [`Self::factors`] and `model` the averaged model.
    ///
    /// The factors are matched by layer and can be in any order. Nothing is changed if anything does not fit.
    pub fn write_weights_to(&self, factors: &LoraFactors, model: &dyn Module) -> Result<()> {
        let _g = no_grad();
        let given: HashMap<&str, &LoraPair> = factors.0.iter().map(|p| (p.layer.as_str(), p)).collect();
        invalid_if!(
            factors.0.len() != self.weights.len() || given.len() != self.weights.len(),
            "LoraAdapters: got factors of {} different layers in {} pairs, the adapters have {}",
            given.len(),
            factors.0.len(),
            self.weights.len()
        );
        let tensors: HashMap<String, Tensor> =
            model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
        let mut updates = Vec::new();
        for (own, (_, base)) in self.factors.0.iter().zip(&self.weights) {
            let p = given
                .get(own.layer.as_str())
                .filter(|p| p.a.shape() == own.a.shape() && p.b.shape() == own.b.shape())
                .ok_or_else(|| {
                    Error::Invalid(format!("LoraAdapters: no factors of the right shape for `{}`", own.layer))
                })?;
            let weight =
                tensors.get(&own.weight_name()).filter(|t| t.shape() == base.shape()).ok_or_else(|| {
                    Error::Invalid(format!(
                        "LoraAdapters: the model has no `{}` of shape {:?}",
                        own.weight_name(),
                        base.dims()
                    ))
                })?;
            updates.push((weight, base, p));
        }
        for (weight, base, p) in updates {
            weight.copy_from(&base.to_dtype(weight.dtype())?.to_device(weight.device())?)?;
            add_delta(weight, &p.a, &p.b, self.config.scale())?;
        }
        Ok(())
    }
}

impl Module for LoraAdapters {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.factors.visit_tensors(f);
        for (p, (_, base)) in self.factors.0.iter().zip(&self.weights) {
            f(&join(&p.layer, "base"), base, TensorKind::Buffer);
        }
    }
}

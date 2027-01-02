//! Low-rank fine-tuning of a pretrained detector (`lora_rank > 0`).
//!
//! The run trains the adapters of the layers `lora_target` covers and the whole detection head, and with
//! `lora_train_bn` the BatchNorm layers of the backbone and neck. Every other weight keeps its pretrained value.
//!
//! The detector's weights always hold `W₀ + scale · B·A` ([`LoraAdapters`]), so its fused kernels, validation and
//! every weights file work as in a normal run. The EMA averages the factors and not the product, so that
//! the pretrained weights plus `best.lora.folo` are the averaged model exactly.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor, no_grad};
use folo_nn::io::{FileContents, LoadOptions, Metadata, ModelFile, Purpose};
use folo_nn::lora::{LoraAdapters, LoraBaseCheck, LoraConfig, LoraFactors, LoraFile, LoraPair};
use folo_nn::optim::StandardGroups;
use folo_nn::{BatchNorm2d, ModelEma, Module, TensorKind};

use super::TrainConfig;
use crate::error::{Error, Result};
use crate::model::Detector;

/// Namespace of the run's state in a checkpoint.
const PREFIX: &str = "lora";

impl TrainConfig {
    /// The adapter settings of a LoRA run, or `None` when the whole model trains.
    pub fn lora_config(&self) -> Option<LoraConfig> {
        (self.lora_rank > 0)
            .then(|| LoraConfig::new(self.lora_rank).alpha(self.lora_alpha).target(self.lora_target.clone()))
    }
}

/// The detection head trains in full: its class outputs are new on a new dataset.
pub(super) fn is_head(name: &str) -> bool {
    name.starts_with("head.")
}

/// What a LoRA run keeps beside the trainer's usual state.
pub(super) struct LoraRun {
    adapters: LoraAdapters,
    /// Moving average of the factors, in step with the trainer's EMA model.
    ema: Option<ModelEma<LoraFactors>>,
    train_bn: bool,
    trained: HashSet<String>,
    fingerprint: Option<String>,
}

impl LoraRun {
    /// Freeze `model` as `cfg` says and attach adapters. `ema` averages the same model.
    pub(super) fn new(
        cfg: &TrainConfig,
        model: &Detector,
        ema: Option<&mut ModelEma<Detector>>,
    ) -> Result<Option<Self>> {
        let Some(config) = cfg.lora_config() else { return Ok(None) };
        let mut bn = HashSet::new();
        if cfg.lora_train_bn {
            for_each_bn(model, &mut |_, m| bn.extend([m.weight.id(), m.bias.id()]));
        }
        for t in model.named_tensors() {
            let trains = is_head(&t.name) || bn.contains(&t.tensor.id());
            t.tensor.set_requires_grad(t.kind == TensorKind::Parameter && trains);
        }
        let rng = &mut Rng::seed(cfg.seed ^ 0x4c6f_5241);
        let adapters = LoraAdapters::attach(model, &config, &|path| !is_head(path), rng)?;
        let trained: HashSet<String> =
            adapters.trained_tensors(model).into_iter().map(|(name, _)| name).collect();
        let ema = ema
            .map(|e| {
                let names = model.named_tensors().into_iter().map(|t| t.name);
                e.set_fixed(names.filter(|n| !trained.contains(n)).collect());
                ModelEma::new(adapters.factors().snapshot()?, adapters.factors())
            })
            .transpose()?;
        Ok(Some(Self { adapters, ema, train_bn: cfg.lora_train_bn, trained, fingerprint: None }))
    }

    pub(super) fn adapters(&self) -> &LoraAdapters {
        &self.adapters
    }
    pub(super) fn trains_bn(&self) -> bool {
        self.train_bn
    }
    /// Keep only the trained parameters in the optimizer's groups, and add the factors.
    pub(super) fn restrict(&self, groups: &mut StandardGroups) {
        for g in [&mut groups.decay, &mut groups.bn, &mut groups.bias] {
            g.retain(|(name, _)| self.trained.contains(name));
        }
        groups.decay.extend(self.named_parameters());
    }
    /// Put the frozen BatchNorm layers in evaluation mode. Call it after `model.train()`.
    pub(super) fn freeze_bn(&self, model: &Detector) {
        if !self.train_bn {
            for_each_bn(model, &mut |path, bn| {
                if !is_head(path) {
                    bn.eval();
                }
            });
        }
    }
    /// Turn the gradients of the adapted weights into those of their factors.
    pub(super) fn project(&self, grads: &mut Grads) -> Result<()> {
        Ok(self.adapters.project_grads(grads)?)
    }
    /// After an optimizer step: write the new weights into the model and average the factors with the EMA's `decay`.
    pub(super) fn stepped(&mut self, decay: Option<f64>) -> Result<()> {
        self.adapters.write_weights()?;
        if let (Some(ema), Some(d)) = (&mut self.ema, decay) {
            ema.update_with_decay(self.adapters.factors(), d)?;
        }
        Ok(())
    }
    /// Write the adapted weights of the EMA model. They are stale after every step until then.
    pub(super) fn sync_ema(&self, model: Option<&ModelEma<Detector>>) -> Result<()> {
        if let (Some(factors), Some(model)) = (&self.ema, model) {
            self.adapters.write_weights_to(factors.module(), model.module())?;
        }
        Ok(())
    }
    /// Restore `lora.*` from a checkpoint whose model and EMA are already loaded.
    pub(super) fn restore(&mut self, file: &ModelFile) -> Result<()> {
        self.fingerprint = None;
        Ok(file.as_folo_file().restore_lora(self)?)
    }
    /// What the writer needs to make an adapter file from the tensors of a checkpoint.
    pub(super) fn sidecar(&mut self, model: &Detector, meta: BTreeMap<String, String>) -> Result<Sidecar> {
        let base = match &self.fingerprint {
            Some(f) => f.clone(),
            None => self.fingerprint.insert(self.adapters.base_fingerprint(model)?).clone(),
        };
        Ok(Sidecar {
            config: self.adapters.config().clone(),
            trained: self.trained.clone(),
            ema: self.ema.is_some(),
            base,
            meta,
        })
    }
    /// The startup log line.
    pub(super) fn summary(&self, model: &Detector) -> String {
        let c = self.adapters.config();
        let full: usize = model
            .named_parameters()
            .iter()
            .filter(|(n, _)| self.trained.contains(n))
            .map(|(_, t)| t.numel())
            .sum();
        let skipped = match self.adapters.grouped_layers().len() {
            0 => String::new(),
            n => format!("; depthwise and grouped convolutions have no low-rank form and stay frozen ({n})"),
        };
        format!(
            "LoRA: rank {}, alpha {} (scale {}) on {} layers of a model with {} parameters; trains {} in \
             the adapters and {full} in the head{}{skipped}",
            c.rank,
            c.alpha,
            c.scale(),
            self.adapters.factors().0.len(),
            model.num_parameters(),
            self.num_parameters(),
            if self.train_bn { " and BatchNorm layers" } else { "; other BatchNorm layers are frozen" },
        )
    }
    /// A warning if the adapters are not small, which is the point of them.
    pub(super) fn size_warning(&self) -> Option<String> {
        let weights: usize = self
            .adapters
            .factors()
            .0
            .iter()
            .map(|p| p.b.dims()[0] * p.a.dims()[1..].iter().product::<usize>())
            .sum();
        let factors = self.num_parameters();
        (factors > weights).then(|| {
            format!(
                "LoRA: the adapters have {factors} parameters, more than the {weights} of the weights they adapt; a \
                 lower lora_rank needs less memory and makes smaller files"
            )
        })
    }
}

/// The factors as `lora.<layer>.lora_a` / `lora_b`, `W₀` as `.base` and the averaged factors as `.ema_a` / `.ema_b`.
impl Module for LoraRun {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for p in self.ema.iter().flat_map(|e| &e.module().0) {
            f(&format!("{PREFIX}.{}.ema_a", p.layer), &p.a, TensorKind::Buffer);
            f(&format!("{PREFIX}.{}.ema_b", p.layer), &p.b, TensorKind::Buffer);
        }
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f(PREFIX, &self.adapters);
    }
}

fn for_each_bn(model: &Detector, f: &mut dyn FnMut(&str, &BatchNorm2d)) {
    model.for_each_module(&mut |path, m| {
        if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
            f(path, bn);
        }
    });
}

/// Fails if a pretrained file left part of the frozen model at its random initialisation.
pub(super) fn check_transfer(missing: &[String]) -> Result<()> {
    let fresh: Vec<&str> = missing.iter().map(String::as_str).filter(|n| !is_head(n)).collect();
    config_error_if!(
        !fresh.is_empty(),
        "lora_rank > 0 freezes the backbone and neck, but the weights file does not fill {} of their tensors ({}{}); \
         use weights of the same model, or train without LoRA",
        fresh.len(),
        fresh[..fresh.len().min(3)].join(", "),
        if fresh.len() > 3 { ", ..." } else { "" }
    );
    Ok(())
}

/// Makes `best.lora.folo` out of the tensors of `best.folo`.
pub(super) struct Sidecar {
    config: LoraConfig,
    trained: HashSet<String>,
    ema: bool,
    base: String,
    meta: BTreeMap<String, String>,
}

impl Sidecar {
    pub(super) fn write(&self, path: &Path, contents: &FileContents) -> Result<()> {
        let tensors: HashMap<&str, &Tensor> = contents.1.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let get = |name: String| {
            tensors.get(name.as_str()).map(|t| (*t).clone()).ok_or_else(|| {
                Error::Failed(format!("the checkpoint has no `{name}` for the LoRA adapter file"))
            })
        };
        let (a, b, ns) = if self.ema { ("ema_a", "ema_b", "ema.") } else { ("lora_a", "lora_b", "") };
        let mut factors = Vec::new();
        for (name, _) in &contents.1 {
            let Some(layer) = name.strip_prefix("lora.").and_then(|n| n.strip_suffix(".lora_a")) else {
                continue;
            };
            factors.push(LoraPair {
                layer: layer.to_string(),
                a: get(format!("lora.{layer}.{a}"))?,
                b: get(format!("lora.{layer}.{b}"))?,
            });
        }
        let mut trained: Vec<&String> = self.trained.iter().collect();
        trained.sort_unstable();
        let trained = trained
            .into_iter()
            .map(|n| Ok((n.clone(), get(format!("{ns}{n}"))?)))
            .collect::<Result<Vec<_>>>()?;
        let file = LoraFile {
            config: self.config.clone(),
            factors: LoraFactors(factors),
            trained,
            base: Some(self.base.clone()),
            model: self.meta.clone(),
        };
        Ok(file.save(path)?)
    }
}

impl Detector {
    /// The fine-tuned detector that `adapter` (a run's `weights/best.lora.folo`) makes of its pretrained weights
    /// `base`, unfused in `F32` on the CPU.
    ///
    /// Fails if `base` is not the file the run started from, or has been changed since.
    pub fn open_with_lora(base: impl AsRef<Path>, adapter: impl AsRef<Path>) -> Result<Self> {
        let (base, adapter) = (ModelFile::open(base)?, LoraFile::open(adapter)?);
        let meta = Metadata::from_map(&adapter.model)?;
        let model = Self::for_strict_load(&meta, Purpose::Training)?;
        let _g = no_grad();
        // A checkpoint has live and averaged weights, and a run can start from either.
        let sources = [Purpose::Training, Purpose::Inference];
        let mut result = Ok(());
        for purpose in &sources[..if base.has_ema() { 2 } else { 1 }] {
            model.load(&base, LoadOptions::partial(*purpose))?;
            result = adapter.apply(&model, LoraBaseCheck::Require).map(drop);
            if result.is_ok() {
                break;
            }
        }
        result?;
        model.eval();
        Ok(model)
    }
}

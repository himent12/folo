//! Adapter files: the factors and the fully trained tensors of a LoRA run, without the base model.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use folo_core::{DType, Device, Tensor, TensorId, no_grad};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::adapters::{LoraAdapters, LoraFactors, LoraPair};
use super::layers::{is_merged_layer, lora_layer};
use super::{LORA_A, LORA_B, LoraConfig, add_delta, factor_dims, join, visit_modules};
use crate::io::{CustomMetadata, FileContents, FileKind, FoloFile, Namespace, TaskKind, safetensors};
use crate::module::{Module, TensorKind};
use crate::{Error, Result};

/// `folo.task` of an adapter file.
pub const LORA_TASK: &str = "lora";
const SPEC: u32 = 1;

#[derive(Serialize, Deserialize)]
struct FileConfig {
    family: String,
    spec: u32,
    lora: LoraConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    model: BTreeMap<String, String>,
}

/// Whether applying an adapter checks that the model is the one it was trained on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraBaseCheck {
    /// Fail if the frozen weights differ from the training run's, or if the file does not say what they were.
    Require,
    /// Apply it to any model with the same layers. The result is only useful if the weights are close.
    Ignore,
}

/// What [`LoraFile::apply`] changed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoraLoadReport {
    /// Plain layers whose weight now holds the adapter.
    pub merged: Vec<String>,
    /// LoRA layers that got the file's factors.
    pub loaded: Vec<String>,
    /// Tensors replaced by fully trained ones.
    pub replaced: Vec<String>,
}

/// An adapter as stored in a `.folo` file (docs/FORMAT.md).
///
/// ```
/// use folo_core::rng::Rng;
/// use folo_nn::lora::{LoraBaseCheck, LoraConfig, LoraFile, LoraLinear};
/// use folo_nn::{Linear, Sequential};
///
/// # fn main() -> folo_nn::Result<()> {
/// let base = || Linear::new(8, 4, true, &mut Rng::seed(0));
/// let cfg = LoraConfig::new(2);
/// let tuned = Sequential::new().push_named("fc", LoraLinear::new(base(), &cfg, &mut Rng::seed(1))?);
/// let file = LoraFile::from_model(&tuned, &cfg)?;
///
/// let plain = Sequential::new().push_named("fc", base());
/// let report = file.apply(&plain, LoraBaseCheck::Require)?;
/// assert_eq!(report.merged, ["fc"]);
/// # Ok(())
/// # }
/// ```
pub struct LoraFile {
    /// Rank, strength and target.
    pub config: LoraConfig,
    /// The factors of every adapted layer.
    pub factors: LoraFactors,
    /// Tensors that were trained in full, such as a detection head. They replace the base model's.
    pub trained: Vec<(String, Tensor)>,
    /// [`base_fingerprint`] of the frozen weights.
    pub base: Option<String>,
    /// `.folo` metadata of the tuned model, from which it can be built again. May be empty.
    pub model: BTreeMap<String, String>,
}

impl LoraFile {
    /// The adapter of a model that contains [`LoraLinear`](super::LoraLinear) and
    /// [`LoraConv2d`](super::LoraConv2d) layers.
    ///
    /// Parameters outside those layers count as trained if they require gradients, together with the buffers of
    /// their module. Call [`freeze_base`](super::freeze_base) before training to keep only the factors.
    pub fn from_model(model: &dyn Module, config: &LoraConfig) -> Result<Self> {
        config.validate()?;
        let (mut pairs, mut problem) = (Vec::new(), None);
        visit_modules(model, &mut |path, m| {
            if is_merged_layer(m) {
                problem.get_or_insert(format!("`{path}` is merged; unmerge it to save its adapter"));
            } else if let Some((scale, a, b)) = lora_layer(m) {
                if scale != config.scale() || a.dims()[0] != config.rank {
                    problem.get_or_insert(format!(
                        "`{path}` has rank {} and scale {scale}, the config rank {} and scale {}",
                        a.dims()[0],
                        config.rank,
                        config.scale()
                    ));
                }
                pairs.push(LoraPair { layer: path.to_string(), a: a.clone(), b: b.clone() });
            }
        });
        if let Some(p) = problem {
            return Err(Error::Invalid(format!("LoRA adapter: {p}")));
        }
        invalid_if!(pairs.is_empty(), "LoRA adapter: the model has no LoRA layer");
        let trained = trained_tensors(model, &HashSet::new());
        let factors = LoraFactors(pairs);
        let base = Some(base_fingerprint(&frozen_tensors(model, &factors, &trained))?);
        Ok(Self { config: config.clone(), factors, trained, base, model: BTreeMap::new() })
    }

    /// Check what does not depend on the model: the factors have the configured rank, and no two tensors of the file
    /// set the same weight.
    fn validate(&self) -> Result<()> {
        let bad = |why: String| Err(Error::Load(format!("LoRA adapter: {why}")));
        self.config.validate()?;
        if self.factors.0.is_empty() {
            return bad("it has no factors".into());
        }
        for p in &self.factors.0 {
            let (a, b, rank) = (p.a.dims(), p.b.dims(), self.config.rank);
            // The shape of the weight that these factors are for.
            let weight: Vec<usize> = b.iter().take(1).chain(a.iter().skip(1)).copied().collect();
            if !factor_dims(&weight, rank).is_ok_and(|(want_a, want_b)| want_a == a && want_b == b) {
                return bad(format!(
                    "`{}` has factors {a:?} and {b:?}, which are not of rank {rank}",
                    p.layer
                ));
            }
        }
        let mut tensors = Vec::new();
        self.factors.visit_tensors(&mut |name, t, _| tensors.push((name.to_string(), t.dtype())));
        tensors.extend(self.trained.iter().map(|(name, t)| (name.clone(), t.dtype())));
        if let Some((name, dtype)) = tensors.iter().find(|(_, d)| !d.is_float()) {
            return bad(format!("`{name}` is {dtype}, not a float tensor"));
        }
        let mut names: HashSet<String> = self.factors.0.iter().map(LoraPair::weight_name).collect();
        let count = self.factors.0.len() + tensors.len();
        names.extend(tensors.into_iter().map(|(name, _)| name));
        if names.len() != count {
            return bad("two of its tensors set the same weight".into());
        }
        Ok(())
    }

    /// Metadata and tensors of the file, on the CPU as `F32`.
    pub fn contents(&self) -> Result<FileContents> {
        self.validate()?;
        let config = FileConfig {
            family: LORA_TASK.into(),
            spec: SPEC,
            lora: self.config.clone(),
            base: self.base.clone(),
            model: self.model.clone(),
        };
        let arch = self.model.get("folo.arch").map_or(LORA_TASK, String::as_str);
        let task = TaskKind::Other(LORA_TASK.into());
        let meta = CustomMetadata::new(task, FileKind::Weights, arch, config)?;
        let _g = no_grad();
        let tensors = self
            .factors
            .named_parameters()
            .into_iter()
            .chain(self.trained.iter().cloned())
            .map(|(n, t)| Ok((n, t.to_dtype(DType::F32)?.to_device(Device::Cpu)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok((meta.to_map(), tensors))
    }

    /// Write the file atomically.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let (map, tensors) = self.contents()?;
        safetensors::write_file(path.as_ref(), Some(&map), &tensors)
    }

    /// Open an adapter file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(&FoloFile::open(path)?)
    }

    /// Read the adapter in an opened file.
    pub fn from_file(file: &FoloFile) -> Result<Self> {
        let meta = file.as_custom_metadata().filter(|m| m.task.as_str() == LORA_TASK).ok_or_else(|| {
            Error::Load(format!("not a LoRA adapter file (its folo.task is `{}`)", file.task()))
        })?;
        if meta.spec != SPEC {
            return Err(Error::Load(format!(
                "LoRA adapter format {} is not supported, only {SPEC}",
                meta.spec
            )));
        }
        if meta.kind != FileKind::Weights || meta.family != LORA_TASK {
            return Err(Error::Load(format!(
                "not a LoRA adapter file (it is a {} file of the family `{}`)",
                meta.kind.as_str(),
                meta.family
            )));
        }
        let config: FileConfig = meta.parse_config()?;
        config.lora.validate().map_err(|e| Error::Metadata(e.to_string()))?;
        /// The layer of the factor `name`, if it is one.
        fn layer_of<'a>(name: &'a str, factor: &str) -> Option<&'a str> {
            let path = name.strip_suffix(factor)?;
            if path.is_empty() { Some(path) } else { path.strip_suffix('.') }
        }
        let (mut pairs, mut trained) = (Vec::new(), Vec::new());
        for name in file.names(Namespace::Model) {
            if let Some(layer) = layer_of(name, LORA_A) {
                let b = join(layer, LORA_B);
                if file.info(&b).is_none() {
                    return Err(Error::Load(format!("LoRA adapter: `{name}` has no `{b}`")));
                }
                pairs.push(LoraPair { layer: layer.into(), a: file.tensor(name)?, b: file.tensor(&b)? });
            } else if let Some(layer) = layer_of(name, LORA_B) {
                let a = join(layer, LORA_A);
                if file.info(&a).is_none() {
                    return Err(Error::Load(format!("LoRA adapter: `{name}` has no `{a}`")));
                }
            } else {
                trained.push((name.to_string(), file.tensor(name)?));
            }
        }
        let FileConfig { lora, base, model, .. } = config;
        let file = Self { config: lora, factors: LoraFactors(pairs), trained, base, model };
        file.validate()?;
        for (name, t) in file.factors.named_parameters().iter().chain(&file.trained) {
            check_finite(name, t)?;
        }
        Ok(file)
    }

    /// Apply the adapter to its base `model`.
    ///
    /// A LoRA layer gets the factors and stays unmerged. A plain layer gets `scale · B·A` added to its weight. The
    /// fully trained tensors replace the model's. Nothing is changed if anything does not fit.
    ///
    /// Apply it to the model as trained: in `F32`, with BatchNorm not yet fused. Afterwards convert or fuse it.
    pub fn apply(&self, model: &dyn Module, check: LoraBaseCheck) -> Result<LoraLoadReport> {
        self.validate()?;
        if check == LoraBaseCheck::Require && self.base.is_none() {
            return Err(Error::Load(
                "the LoRA adapter does not say which base weights it was trained on, so they cannot be checked \
                 (`LoraBaseCheck::Ignore` applies it anyway)"
                    .into(),
            ));
        }
        let tensors: HashMap<String, Tensor> =
            model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
        let (mut layers, mut problems) = (HashMap::new(), Vec::new());
        visit_modules(model, &mut |path, m| {
            if is_merged_layer(m) {
                problems.push(format!("`{path}` is already merged"));
            } else if let Some((scale, a, b)) = lora_layer(m) {
                layers.insert(path.to_string(), (scale, a.clone(), b.clone()));
            }
        });
        let mut check_shape = |name: &str, model: Option<&[usize]>, file: &[usize]| match model {
            None => problems.push(format!("the model has no `{name}`")),
            Some(dims) if dims != file => {
                problems.push(format!("`{name}` is {file:?} in the adapter, {dims:?} in the model"));
            }
            Some(_) => {}
        };
        let mut scales = Vec::new();
        for p in &self.factors.0 {
            let weight = tensors.get(&p.weight_name()).filter(|t| t.dtype().is_float());
            match (weight.map(|w| factor_dims(w.dims(), self.config.rank)), layers.get(&p.layer)) {
                (Some(Ok((a, b))), layer) => {
                    check_shape(&join(&p.layer, LORA_A), Some(&a), p.a.dims());
                    check_shape(&join(&p.layer, LORA_B), Some(&b), p.b.dims());
                    if let Some((scale, la, _)) = layer {
                        check_shape(&join(&p.layer, LORA_A), Some(la.dims()), p.a.dims());
                        if *scale != self.config.scale() {
                            scales.push(format!(
                                "`{}` has scale {scale}, the adapter {}",
                                p.layer,
                                self.config.scale()
                            ));
                        }
                    }
                }
                _ => check_shape(&p.weight_name(), None, &[]),
            }
        }
        for (name, t) in &self.trained {
            check_shape(name, tensors.get(name).filter(|t| t.dtype().is_float()).map(Tensor::dims), t.dims());
        }
        problems.extend(scales);
        if !problems.is_empty() {
            return Err(Error::Load(format!(
                "the LoRA adapter does not fit the model: {}",
                problems.join("; ")
            )));
        }
        if let (LoraBaseCheck::Require, Some(want)) = (check, &self.base) {
            let got = base_fingerprint(&frozen_tensors(model, &self.factors, &self.trained))?;
            if got != *want {
                return Err(Error::Load(format!(
                    "the model is not the one this LoRA adapter was trained on (frozen weights {got}, expected \
                     {want}); use the original base weights, unmodified and in f32"
                )));
            }
        }

        // Work everything out before the first write: finite factors can still overflow in the product or in `F16`.
        let _g = no_grad();
        let mut writes = Vec::new();
        let like = |dst: &Tensor, src: &Tensor| -> Result<Tensor> {
            Ok(src.to_dtype(dst.dtype())?.to_device(dst.device())?)
        };
        let mut put = |name: &str, dst: &Tensor, value: Tensor| -> Result<()> {
            check_finite(name, &value)?;
            writes.push((dst.clone(), value));
            Ok(())
        };
        let mut report = LoraLoadReport::default();
        for p in &self.factors.0 {
            let (name, [a, b]) = (p.weight_name(), [LORA_A, LORA_B].map(|f| join(&p.layer, f)));
            let weight = &tensors[&name];
            let merged = Tensor::zeros_with(weight.shape(), weight.dtype(), weight.device())?;
            merged.copy_from(weight)?;
            if let Some((_, to_a, to_b)) = layers.get(&p.layer) {
                // The layer merges the factors as it stores them, and rounding to `F16` can make them larger.
                let (value_a, value_b) = (like(to_a, &p.a)?, like(to_b, &p.b)?);
                add_delta(&merged, &value_a, &value_b, self.config.scale())?;
                check_finite(&name, &merged)?;
                put(&a, to_a, value_a)?;
                put(&b, to_b, value_b)?;
                report.loaded.push(p.layer.clone());
            } else {
                add_delta(&merged, &p.a, &p.b, self.config.scale())?;
                put(&name, weight, merged)?;
                report.merged.push(p.layer.clone());
            }
        }
        for (name, t) in &self.trained {
            put(name, &tensors[name], like(&tensors[name], t)?)?;
            report.replaced.push(name.clone());
        }
        for (dst, value) in &writes {
            dst.copy_from(value)?;
        }
        Ok(report)
    }
}

/// Save the adapter of a model with LoRA layers ([`LoraFile::from_model`]) to `path`.
pub fn save_lora_adapters(path: impl AsRef<Path>, model: &dyn Module, config: &LoraConfig) -> Result<()> {
    LoraFile::from_model(model, config)?.save(path)
}

/// Apply the adapter file at `path` to its base `model` ([`LoraFile::apply`], with the base checked).
pub fn load_lora_adapters(path: impl AsRef<Path>, model: &dyn Module) -> Result<LoraLoadReport> {
    LoraFile::open(path)?.apply(model, LoraBaseCheck::Require)
}

impl LoraAdapters {
    /// The tensors of `model` that train in full beside the adapters: every parameter that requires gradients and is
    /// not a covered weight, and the buffers of its module (a BatchNorm's running statistics).
    pub fn trained_tensors(&self, model: &dyn Module) -> Vec<(String, Tensor)> {
        trained_tensors(model, &self.weight_ids())
    }

    /// Fingerprint of the frozen part of `model`, for [`LoraFile::base`]. Covered weights count with their original
    /// values.
    pub fn base_fingerprint(&self, model: &dyn Module) -> Result<String> {
        let mut frozen = frozen_tensors(model, self.factors(), &self.trained_tensors(model));
        let base = self.base_weights();
        for (name, t) in &mut frozen {
            if let Some(b) = base.get(name) {
                *t = (*b).clone();
            }
        }
        base_fingerprint(&frozen)
    }
}

/// Fail if `t`, which is or becomes the tensor `name`, has a NaN or infinite value.
fn check_finite(name: &str, t: &Tensor) -> Result<()> {
    let values = t.detach().to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
    if values.iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    Err(Error::Load(format!("LoRA adapter: it gives `{name}` a NaN or infinite value")))
}

fn trained_tensors(model: &dyn Module, adapted: &HashSet<TensorId>) -> Vec<(String, Tensor)> {
    let mut out = Vec::new();
    visit_modules(model, &mut |path, m| {
        if lora_layer(m).is_some() {
            return;
        }
        let trains =
            |t: &Tensor, k| k == TensorKind::Parameter && t.requires_grad() && !adapted.contains(&t.id());
        let mut any = false;
        m.visit_tensors(&mut |_, t, k| any |= trains(t, k));
        if any {
            m.visit_tensors(&mut |name, t, k| {
                if trains(t, k) || (k == TensorKind::Buffer && t.dtype().is_float()) {
                    out.push((join(path, name), t.clone()));
                }
            });
        }
    });
    out
}

fn frozen_tensors(
    model: &dyn Module,
    factors: &LoraFactors,
    trained: &[(String, Tensor)],
) -> Vec<(String, Tensor)> {
    let mut skip: HashSet<String> = trained.iter().map(|(n, _)| n.clone()).collect();
    skip.extend(factors.named_parameters().into_iter().map(|(n, _)| n));
    model
        .named_tensors()
        .into_iter()
        .filter(|t| t.tensor.dtype().is_float() && !skip.contains(&t.name))
        .map(|t| (t.name, t.tensor))
        .collect()
}

/// A 64-bit FNV-1a hash of the names, shapes and `F32` bits of `tensors`, in any order. It tells one set of weights
/// from another. It is no protection against a file made to collide.
pub fn base_fingerprint(tensors: &[(String, Tensor)]) -> Result<String> {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
    let one = |(name, t): &(String, Tensor)| -> Result<u64> {
        let t = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?;
        let h = name.bytes().fold(OFFSET, |h, b| mix(h, u64::from(b)));
        let h = t.dims().iter().fold(mix(h, t.rank() as u64), |h, &d| mix(h, d as u64));
        Ok(t.to_vec::<f32>()?.iter().fold(h, |h, v| mix(h, u64::from(v.to_bits()))))
    };
    let _g = no_grad();
    let mut hashes = if tensors.iter().all(|(_, t)| t.device().is_cpu()) {
        folo_core::cpu::in_pool(|| tensors.par_iter().map(one).collect::<Result<Vec<_>>>())?
    } else {
        tensors.iter().map(one).collect::<Result<Vec<_>>>()?
    };
    // Each hash includes its name, so sorting them removes the order of the tensors and nothing else.
    hashes.sort_unstable();
    Ok(format!("fnv1a64:{:016x}", hashes.into_iter().fold(OFFSET, mix)))
}

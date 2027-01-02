//! Optimizers (SGD with Nesterov momentum, AdamW, MuSGD), parameter groups, gradient accumulation and clipping.
//!
//! Update rules follow docs/MODEL.md §8.2 (`f64` hyperparameters, `f32` per-element arithmetic; parameters
//! without gradients are skipped).
//!
//! ```
//! use folo_core::{rng::Rng, Tensor};
//! use folo_nn::optim::{GradAccumulator, Optimizer, Sgd, StandardGroups};
//! use folo_nn::{Conv2d, Conv2dConfig, Forward, Module};
//!
//! let mut rng = Rng::seed(0);
//! let conv = Conv2d::new(Conv2dConfig::new(3, 4, 3), &mut rng);
//! let groups = StandardGroups::from_module(&conv).into_groups(0.01, 0.937, 5e-4);
//! let mut opt = Sgd::new(groups).unwrap();
//! let mut acc = GradAccumulator::new(&conv.parameters());
//!
//! let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, &mut rng);
//! let loss = conv.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
//! acc.add(&loss.backward().unwrap()).unwrap();
//! acc.clip_grad_norm(10.0).unwrap();
//! opt.step(&acc).unwrap();
//! acc.zero();
//! assert_eq!(opt.step_count(), 1);
//! ```

mod adamw;
mod agc;
mod cautious;
mod dispatch;
mod grads;
mod musgd;
mod normuon;
mod ortho;
mod sgd;
pub(crate) mod simd;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use folo_core::{Device, Grads, Tensor};
use serde::{Deserialize, Serialize};

pub use adamw::AdamW;
pub use agc::{AGC_DEFAULT_CLIP_FACTOR, AGC_DEFAULT_EPS, AgcStats, clip_grad_agc_tensor};
pub(crate) use dispatch::{
    GradRef, PAR_THRESHOLD, ParamPlan, check_aliasing, check_grad_shape, collect_f16_shadow_indices,
    cpu_fast, cpu_fast_disjoint, for_each_param_planned, refresh_f16_shadows, step_many, step_many_resolved,
    storage_key,
};
pub use grads::{DeviceUnscaleClip, GradAccumulator, global_grad_norm};
pub use musgd::{MUON_SCALE, MuSgd, MuSgdWeights, is_muon_group};
pub use normuon::{MuonNormMode, NORMUON_DEFAULT_BETA2, NORMUON_DEFAULT_EPS, NorMuonConfig};
pub use ortho::{
    MuonGeoMode, MuonOrtho, NS_COEFFS, NS_EPS, NS_STEPS, NS5_SCHEDULE, POLAR3_CS9_COEFFS, POLAR4_COEFFS,
    POLAR5_COEFFS, muon_scale, muon_scale_geo, orthogonalize, orthogonalize_many, orthogonalize_many_with,
    orthogonalize_with,
};
pub use sgd::Sgd;

use crate::module::Module;
use crate::{BatchNorm2d, Error, Result};

/// The optimizer family, as written in `folo.optim.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimKind {
    /// SGD with (Nesterov) momentum and L2 weight decay.
    Sgd,
    /// Adam with decoupled weight decay.
    AdamW,
    /// SGD plus a Muon (orthogonalised momentum) update on matrix-shaped weights ([`MuSgd`]).
    MuSgd,
}

/// Generates documented optimizer configuration and helper functions.
macro_rules! optim_fns {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } )*) => {
        $( $(#[$m])* $vis fn $name ($($args)*) $(-> $ret)? { $($body)* } )*
    };
}

impl OptimKind {
    optim_fns! {
        /// `"sgd"`, `"adamw"` or `"musgd"`.
        pub fn as_str(self) -> &'static str { match self { OptimKind::Sgd => "sgd", OptimKind::AdamW => "adamw", OptimKind::MuSgd => "musgd" } }
    }
}

/// The name of the bias group, which docs/MODEL.md §8.4 warms up from `warmup_bias_lr`.
pub const BIAS_GROUP: &str = "bias";

optim_fns! {
    /// Whether a group warms up from `warmup_bias_lr`: [`BIAS_GROUP`] and its `bias.<suffix>` splits.
    pub fn is_bias_group(name: &str) -> bool { name == BIAS_GROUP || name.strip_prefix(BIAS_GROUP).is_some_and(|r| r.starts_with('.')) }
    pub(crate) fn is_depthwise_conv_shape(shape: &[usize]) -> bool { matches!(shape, &[c, 1, kh, kw] if c > 1 && kh > 0 && kw > 0) }
    pub(crate) fn depthwise_mask(params: &[(String, Tensor)], pred: impl Fn(&str) -> bool) -> Vec<bool> { let mask: Vec<bool> = params.iter().map(|(n, _)| pred(n)).collect(); if mask.iter().any(|&b| b) { mask } else { Vec::new() } }
    fn is_false(b: &bool) -> bool { !*b }
    /// Gradient accumulation length, docs/MODEL.md §8.1: `max(round(nbs / batch), 1)`.
    pub fn accumulate_steps(nbs: usize, batch: usize) -> usize { ((nbs as f64 / batch.max(1) as f64).round() as usize).max(1) }
    /// Effective weight decay, docs/MODEL.md §8.2: `weight_decay · batch · accumulate / nbs`.
    pub fn effective_weight_decay(weight_decay: f64, batch: usize, accumulate: usize, nbs: usize) -> f64 { weight_decay * batch as f64 * accumulate as f64 / nbs.max(1) as f64 }
    /// docs/MODEL.md §8.2 `auto`, using [`AUTO_RULE`].
    pub fn auto_optimizer(n_train: usize, batch: usize, nbs: usize, epochs: usize, num_classes: usize) -> AutoChoice { auto_optimizer_rule(AUTO_RULE, n_train, batch, nbs, epochs, num_classes) }
}

/// A named set of parameters sharing hyperparameters (`base_*` for config; `lr`/`momentum` for current step).
#[derive(Debug, Clone)]
pub struct ParamGroup {
    /// Group name (`decay`, `bn`, `bias` for the standard groups).
    pub name: String,
    /// `(name, tensor)` of every parameter, in canonical order.
    pub params: Vec<(String, Tensor)>,
    /// Base learning rate (before the schedule multiplier).
    pub base_lr: f64,
    /// Base SGD momentum μ / AdamW β1.
    pub base_momentum: f64,
    /// Weight decay (L2 for SGD, decoupled for AdamW).
    pub weight_decay: f64,
    /// SGD: Nesterov momentum.
    pub nesterov: bool,
    /// AdamW: β2.
    pub beta2: f64,
    /// AdamW: ε.
    pub eps: f64,
    /// Current learning rate.
    pub lr: f64,
    /// Current momentum / β1.
    pub momentum: f64,
    /// Decouple weight decay from SGD/MuSGD momentum (`p -= lr·u + lr_unscaled·wd·p`).
    pub decoupled_wd: bool,
    /// Cautious decoupled weight decay: apply decoupled decay only where `u · p > 0`.
    pub cautious_wd: bool,
    /// Opt-in Cautious update masking (Liang et al. 2024; supported by [`AdamW`], [`Sgd`], and [`MuSgd`]).
    pub cautious: bool,
    /// Per-parameter depthwise conv mask aligned with `params` (empty = all false) for `Conv-GeoMuon`.
    pub depthwise: Vec<bool>,
}

/// Default AdamW β2 for [`ParamGroup`].
pub const DEFAULT_BETA2: f64 = 0.999;

impl ParamGroup {
    /// Default group (`lr = 0.01`, momentum 0.937, Nesterov on, wd 0, `β2 = 0.999`, `ε = 1e-8`).
    pub fn new(name: impl Into<String>, params: Vec<(String, Tensor)>) -> Self {
        ParamGroup {
            name: name.into(),
            params,
            base_lr: 0.01,
            base_momentum: 0.937,
            weight_decay: 0.0,
            nesterov: true,
            beta2: DEFAULT_BETA2,
            eps: 1e-8,
            lr: 0.01,
            momentum: 0.937,
            decoupled_wd: false,
            cautious_wd: false,
            cautious: false,
            depthwise: Vec::new(),
        }
    }

    optim_fns! {
        /// Whether parameter `i` is a depthwise convolution weight.
        pub fn is_depthwise(&self, i: usize) -> bool { self.depthwise.get(i).copied().unwrap_or(false) }
        /// Set the base (and current) learning rate.
        pub fn lr(mut self, lr: f64) -> Self { (self.base_lr, self.lr) = (lr, lr); self }
        /// Set the base (and current) momentum / β1.
        pub fn momentum(mut self, m: f64) -> Self { (self.base_momentum, self.momentum) = (m, m); self }
        /// Set AdamW's β2 and ε.
        pub fn adam(mut self, beta2: f64, eps: f64) -> Self { (self.beta2, self.eps) = (beta2, eps); self }
        /// Set the per-parameter depthwise conv mask.
        pub fn with_depthwise(mut self, mask: Vec<bool>) -> Self { self.depthwise = mask; self }
    }

    crate::layers::config_setters! {
        /// Set the weight decay.
        weight_decay: f64;
        /// Enable or disable Nesterov momentum (SGD).
        nesterov: bool;
        /// Enable or disable decoupled weight decay (SGD / MuSGD).
        decoupled_wd: bool;
        /// Enable or disable cautious decoupled weight decay (SGD / MuSGD).
        cautious_wd: bool;
        /// Enable or disable Cautious update masking for [`AdamW`], [`Sgd`], and [`MuSgd`].
        cautious: bool;
    }

    fn validate(&self) -> Result<()> {
        let ok = self.base_lr.is_finite()
            && self.base_lr >= 0.0
            && (0.0..1.0).contains(&self.base_momentum)
            && self.weight_decay.is_finite()
            && self.weight_decay >= 0.0
            && (0.0..1.0).contains(&self.beta2)
            && self.eps.is_finite()
            && self.eps > 0.0;
        invalid_if!(!ok, "optimizer group `{}`: invalid hyperparameters", self.name);
        invalid_if!(
            !self.depthwise.is_empty() && self.depthwise.len() != self.params.len(),
            "optimizer group `{}`: depthwise mask length {} does not match {} parameters",
            self.name,
            self.depthwise.len(),
            self.params.len()
        );
        Ok(())
    }
}

/// Maps a parameter to its gradient ([`Grads`] or [`GradAccumulator`]).
pub trait GradSource: Sync {
    /// The gradient of `param`, if it has one.
    fn grad(&self, param: &Tensor) -> Option<&Tensor>;
}

impl GradSource for Grads {
    fn grad(&self, param: &Tensor) -> Option<&Tensor> {
        self.get(param)
    }
}

macro_rules! impl_optim_basics {
    ($kind:ident, $groups:ident, $step:ident) => {
        fn kind(&self) -> OptimKind {
            OptimKind::$kind
        }
        fn groups(&self) -> &[ParamGroup] {
            &self.$groups
        }
        fn groups_mut(&mut self) -> &mut [ParamGroup] {
            &mut self.$groups
        }
        fn step_count(&self) -> u64 {
            self.$step
        }
    };
    ($kind:ident, delegate $inner:ident) => {
        fn kind(&self) -> OptimKind {
            OptimKind::$kind
        }
        fn groups(&self) -> &[ParamGroup] {
            self.$inner.groups()
        }
        fn groups_mut(&mut self) -> &mut [ParamGroup] {
            self.$inner.groups_mut()
        }
        fn step_count(&self) -> u64 {
            self.$inner.step_count()
        }
    };
}
pub(super) use impl_optim_basics;

pub(super) fn run_remaining_planned(
    done: Option<&dispatch::StepDone>,
    plan: &ParamPlan,
    groups: &[ParamGroup],
    grads: &dyn GradSource,
    f: impl Fn(usize, usize) -> Result<()> + Sync,
) -> Result<()> {
    if done.is_none_or(|d| !d.all_done()) {
        for_each_param_planned(plan, groups, grads, |gi, pi| {
            if done.is_some_and(|d| d.is_done(gi, pi)) { Ok(()) } else { f(gi, pi) }
        })?;
    }
    Ok(())
}

/// An optimizer over [`ParamGroup`]s.
pub trait Optimizer: Send {
    /// SGD, AdamW or MuSGD.
    fn kind(&self) -> OptimKind;
    /// The groups.
    fn groups(&self) -> &[ParamGroup];
    /// The groups, mutable (the schedule sets `lr` and `momentum` through this).
    fn groups_mut(&mut self) -> &mut [ParamGroup];
    /// Update every parameter that has a gradient in `grads`, under `no_grad`, then count the step.
    fn step(&mut self, grads: &dyn GradSource) -> Result<()>;
    /// Number of completed `step()` calls (`optim.__step`).
    fn step_count(&self) -> u64;
    /// State tensors as `(<param name>.<state>, tensor)`.
    fn state_tensors(&self) -> Result<Vec<(String, Tensor)>>;
    /// Restore step count and state tensors from a checkpoint.
    fn load_state(&mut self, step: u64, state: &HashMap<String, Tensor>) -> Result<()>;

    /// Move every group's parameters and optimizer state to `device`, in place.
    fn to_device(&mut self, device: Device) -> Result<()> {
        for (_, p) in self.groups().iter().flat_map(|g| &g.params) {
            p.to_device_(device)?;
        }
        for (_, t) in self.state_tensors()? {
            t.to_device_(device)?;
        }
        Ok(())
    }

    /// The `folo.optim` contract.
    fn contract(&self) -> OptimContract {
        group_contract(self)
    }

    /// Check `c` against this optimizer and adopt its group hyperparameters.
    fn apply_contract(&mut self, c: &OptimContract) -> Result<()> {
        apply_group_contract(self, c)
    }

    /// Reset per-parameter step counters (e.g. [`AdamW`] bias correction) to zero where `pred(name)` holds.
    fn reset_param_steps(&mut self, _pred: &dyn Fn(&str) -> bool) {}
}

fn group_contract<O: Optimizer + ?Sized>(o: &O) -> OptimContract {
    let kind = o.kind();
    OptimContract {
        kind,
        groups: o.groups().iter().map(|g| GroupContract::from_group(g, kind)).collect(),
        step: o.step_count(),
        musgd: None,
        muon_ortho: None,
        muon_geo: None,
        muon_norm: None,
        muon_depthwise: Vec::new(),
        param_steps: BTreeMap::new(),
    }
}

pub(crate) fn check_optim_contract_fields(c: &OptimContract, err: impl Fn(String) -> Error) -> Result<()> {
    for (field, present, allowed) in [
        ("musgd", c.musgd.is_some(), OptimKind::MuSgd),
        ("muon_ortho", c.muon_ortho.is_some(), OptimKind::MuSgd),
        ("muon_geo", c.muon_geo.is_some(), OptimKind::MuSgd),
        ("muon_norm", c.muon_norm.is_some(), OptimKind::MuSgd),
        ("param_steps", !c.param_steps.is_empty(), OptimKind::AdamW),
    ] {
        if present && c.kind != allowed {
            return Err(err(format!("folo.optim: a `{}` contract cannot have `{field}`", c.kind.as_str())));
        }
    }
    if let Some(norm) = c.muon_norm {
        norm.validate().map_err(|e| err(format!("folo.optim: {e}")))?;
    }
    if !c.muon_depthwise.is_empty() && (c.kind != OptimKind::MuSgd || c.muon_geo != Some(MuonGeoMode::Geo)) {
        return Err(err(
            "folo.optim: `muon_depthwise` is only valid on a `musgd` contract with `muon_geo: \"geo\"`"
                .into(),
        ));
    }
    Ok(())
}

fn apply_group_contract<O: Optimizer + ?Sized>(o: &mut O, c: &OptimContract) -> Result<()> {
    let kind = o.kind();
    if c.kind != kind {
        return Err(Error::Load(format!(
            "checkpoint optimizer is {}, but the run uses {}",
            c.kind.as_str(),
            kind.as_str()
        )));
    }
    check_optim_contract_fields(c, Error::Load)?;
    check_param_sets(o.groups(), &c.groups)?;
    if !c.muon_depthwise.is_empty() {
        let muon_shapes: HashMap<&str, &[usize]> = o
            .groups()
            .iter()
            .filter(|g| is_muon_group(&g.name))
            .flat_map(|g| g.params.iter().map(|(n, p)| (n.as_str(), p.dims())))
            .collect();
        c.check_depthwise(|name| muon_shapes.get(name).copied(), Error::Load)?;
    }
    for (g, gc) in o.groups_mut().iter_mut().zip(&c.groups) {
        gc.apply_to(g, kind)?;
    }
    Ok(())
}

/// `folo.optim` (docs/FORMAT.md).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimContract {
    /// `"sgd"`, `"adamw"` or `"musgd"`.
    #[serde(rename = "type")]
    pub kind: OptimKind,
    /// The groups, in order.
    pub groups: Vec<GroupContract>,
    /// Completed optimizer steps; equals `optim.__step`.
    pub step: u64,
    /// MuSGD's step weights when non-default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub musgd: Option<MuSgdWeights>,
    /// MuSGD's orthogonalisation schedule when not legacy [`MuonOrtho::Ns5`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muon_ortho: Option<MuonOrtho>,
    /// Optional `Conv-GeoMuon` mode (`"geo"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muon_geo: Option<MuonGeoMode>,
    /// Optional neuron-wise second-moment normalisation mode (`NorMuon`) for `MuSgd`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muon_norm: Option<MuonNormMode>,
    /// Muon-group parameter names routed to depthwise Polar LMO under `muon_geo: "geo"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub muon_depthwise: Vec<String>,
    /// Per-parameter step counts for `AdamW` parameters whose step differs from `step`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub param_steps: BTreeMap<String, u64>,
}

impl OptimContract {
    /// Validate the depthwise list against either live Muon parameters or checkpoint tensor metadata.
    pub(crate) fn check_depthwise<'a>(
        &self,
        muon_shape: impl Fn(&str) -> Option<&'a [usize]>,
        err: impl Fn(String) -> Error,
    ) -> Result<()> {
        let mut seen = HashSet::with_capacity(self.muon_depthwise.len());
        for name in &self.muon_depthwise {
            if !seen.insert(name.as_str()) {
                return Err(err(format!("folo.optim: duplicate `{name}` in `muon_depthwise`")));
            }
            let Some(shape) = muon_shape(name) else {
                return Err(err(format!(
                    "folo.optim: `muon_depthwise` names `{name}`, which is not in a Muon group"
                )));
            };
            if !is_depthwise_conv_shape(shape) {
                return Err(err(format!(
                    "folo.optim: `muon_depthwise` names `{name}` with shape {shape:?}, expected depthwise conv weight `[C > 1, 1, kH, kW]`"
                )));
            }
        }
        Ok(())
    }
}

/// One group of `folo.optim`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupContract {
    /// Group name.
    pub name: String,
    /// Parameter names, in canonical order.
    pub params: Vec<String>,
    /// Base learning rate.
    pub lr: f64,
    /// SGD momentum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub momentum: Option<f64>,
    /// SGD Nesterov flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nesterov: Option<bool>,
    /// Weight decay.
    pub weight_decay: f64,
    /// AdamW `[β1, β2]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub betas: Option<[f64; 2]>,
    /// AdamW ε.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps: Option<f64>,
    /// Decoupled weight decay (SGD / MuSGD).
    #[serde(default, skip_serializing_if = "is_false")]
    pub decoupled_wd: bool,
    /// Cautious decoupled weight decay (SGD / MuSGD).
    #[serde(default, skip_serializing_if = "is_false")]
    pub cautious_wd: bool,
    /// Cautious update masking (AdamW / SGD / MuSGD).
    #[serde(default, skip_serializing_if = "is_false")]
    pub cautious: bool,
}

impl GroupContract {
    fn from_group(g: &ParamGroup, kind: OptimKind) -> Self {
        let sgd = kind != OptimKind::AdamW;
        GroupContract {
            name: g.name.clone(),
            params: g.params.iter().map(|(n, _)| n.clone()).collect(),
            lr: g.base_lr,
            momentum: sgd.then_some(g.base_momentum),
            nesterov: sgd.then_some(g.nesterov),
            weight_decay: g.weight_decay,
            betas: (!sgd).then_some([g.base_momentum, g.beta2]),
            eps: (!sgd).then_some(g.eps),
            decoupled_wd: sgd && g.decoupled_wd,
            cautious_wd: sgd && g.cautious_wd,
            cautious: g.cautious,
        }
    }

    fn apply_to(&self, g: &mut ParamGroup, kind: OptimKind) -> Result<()> {
        let missing = |f: &str| Error::Load(format!("folo.optim group `{}` has no `{f}`", self.name));
        (g.base_lr, g.weight_decay) = (self.lr, self.weight_decay);
        match kind {
            OptimKind::Sgd | OptimKind::MuSgd => {
                g.base_momentum = self.momentum.ok_or_else(|| missing("momentum"))?;
                g.nesterov = self.nesterov.ok_or_else(|| missing("nesterov"))?;
                (g.decoupled_wd, g.cautious_wd) = (self.decoupled_wd, self.cautious_wd);
            }
            OptimKind::AdamW => {
                let [b1, b2] = self.betas.ok_or_else(|| missing("betas"))?;
                (g.base_momentum, g.beta2) = (b1, b2);
                g.eps = self.eps.ok_or_else(|| missing("eps"))?;
            }
        }
        g.cautious = self.cautious;
        (g.lr, g.momentum) = (g.base_lr, g.base_momentum);
        g.validate().map_err(|e| Error::Load(e.to_string()))
    }
}

fn check_param_sets(groups: &[ParamGroup], file: &[GroupContract]) -> Result<()> {
    let mut problems = Vec::new();
    let names = |gs: Vec<&str>| gs.join(", ");
    if groups.len() != file.len() || groups.iter().zip(file).any(|(g, f)| g.name != f.name) {
        problems.push(format!(
            "groups differ: run has [{}], checkpoint has [{}]",
            names(groups.iter().map(|g| g.name.as_str()).collect()),
            names(file.iter().map(|g| g.name.as_str()).collect())
        ));
    } else {
        for (g, f) in groups.iter().zip(file) {
            let ours: BTreeSet<&str> = g.params.iter().map(|(n, _)| n.as_str()).collect();
            let theirs: BTreeSet<&str> = f.params.iter().map(String::as_str).collect();
            if theirs.len() != f.params.len() {
                problems.push(format!("group `{}` lists a parameter twice", g.name));
            }
            for n in ours.difference(&theirs) {
                problems.push(format!("`{n}` (group `{}`) is missing from the checkpoint", g.name));
            }
            for n in theirs.difference(&ours) {
                problems.push(format!("`{n}` (group `{}`) is not a parameter of this run", g.name));
            }
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(Error::Load(format!("optimizer parameter set mismatch: {}", problems.join("; "))))
    }
}

fn validate_groups(groups: &[ParamGroup]) -> Result<()> {
    let (mut seen, mut names) = (HashSet::new(), HashSet::new());
    for g in groups {
        g.validate()?;
        invalid_if!(!names.insert(g.name.as_str()), "optimizer: two groups are named `{}`", g.name);
        for (n, t) in &g.params {
            invalid_if!(!seen.insert(n.as_str()), "optimizer: parameter `{n}` is in more than one group");
            invalid_if!(
                t.dtype() != folo_core::DType::F32,
                "optimizer: parameter `{n}` is {}, expected f32",
                t.dtype()
            );
        }
    }
    Ok(())
}

/// Collect F32 state tensors in parameter/key order. A missing expected shape skips the parameter.
/// Most buffers use the full parameter shape, while NorMuon stores one value per row.
fn collect_state(
    groups: &[ParamGroup],
    state: &HashMap<String, Tensor>,
    label: &str,
    keys: &[&str],
    expected_dims: impl for<'a> Fn(&ParamGroup, &'a Tensor) -> Option<&'a [usize]>,
    mut required: impl FnMut(&ParamGroup) -> bool,
) -> Result<Vec<(usize, usize, usize, Tensor)>> {
    let (mut problems, mut loaded) = (Vec::new(), Vec::new());
    for (gi, g) in groups.iter().enumerate() {
        let req = required(g);
        for (pi, (pname, param)) in g.params.iter().enumerate() {
            let Some(dims) = expected_dims(g, param) else { continue };
            for (ki, &what) in keys.iter().enumerate() {
                let key = format!("{pname}.{what}");
                match state.get(&key) {
                    Some(t) if t.dims() == dims && t.dtype() == folo_core::DType::F32 => {
                        loaded.push((gi, pi, ki, t.clone()));
                    }
                    Some(t) => problems.push(format!(
                        "`optim.{key}` is {:?} {}, expected {dims:?} f32",
                        t.dims(),
                        t.dtype()
                    )),
                    None if req => problems.push(format!("`optim.{key}` is missing")),
                    None => {}
                }
            }
        }
    }
    if problems.is_empty() {
        Ok(loaded)
    } else {
        Err(Error::Load(format!("{label} state: {}", problems.join("; "))))
    }
}

/// Copy what [`collect_state`] found into the state tensors `buffer(group, param, key)`.
fn load_buffers<'a>(
    loaded: &[(usize, usize, usize, Tensor)],
    buffer: impl Fn(usize, usize, usize) -> &'a Tensor,
) -> Result<()> {
    crate::copy::copy_each(
        loaded,
        |&(gi, pi, k, ref t)| (buffer(gi, pi, k), Some(t)),
        |_, _| Ok(false),
        |(.., t)| Ok(t.clone()),
    )
}

fn is_no_decay_scale(name: &str, t: &Tensor) -> bool {
    let leaf = name.rsplit('.').next();
    let is_1d_scale = t.dims().len() == 1
        && leaf.is_some_and(|l| {
            matches!(
                l,
                "gamma_id"
                    | "alpha_raw"
                    | "step_gamma"
                    | "mix_logits"
                    | "gamma"
                    | "gamma1"
                    | "gamma2"
                    | "ls1"
                    | "ls2"
            ) || l.starts_with("iter_gamma")
        });
    let is_token_embed = matches!(leaf, Some("pos_embed" | "register_tokens"));
    is_1d_scale || is_token_embed
}

/// docs/MODEL.md §8.2's three groups: `decay`, `bn` (norm γ, 1-D scale/gate, and ViT token-embedding params), and `bias`.
#[derive(Debug, Clone, Default)]
pub struct StandardGroups {
    /// Weights that get weight decay.
    pub decay: Vec<(String, Tensor)>,
    /// Normalisation γ (`BatchNorm2d`, `GroupNorm`, `LayerNorm`, `RmsNorm`), 1-D scale/gate parameters
    /// (`gamma_id`, `alpha_raw`, `step_gamma`, `mix_logits`, `gamma`, `gamma1`, `gamma2`, `ls1`, `ls2`,
    /// `iter_gamma*`), ViT positional/register embeddings (`pos_embed`, `register_tokens`),
    /// `ManifoldHyperConnect`/`DynamicRouter` routing biases and gates, and `DiffMultiHeadAttention`
    /// `lambda_*` vectors with no weight decay.
    pub bn: Vec<(String, Tensor)>,
    /// Biases (normalisation β and layer biases).
    pub bias: Vec<(String, Tensor)>,
    /// Names of depthwise conv weights in `decay`.
    pub depthwise: HashSet<String>,
}

impl StandardGroups {
    /// Split `model`'s parameters into `decay`, `bn`, and `bias`, tracking depthwise conv weights.
    pub fn from_module(model: &dyn Module) -> Self {
        let (mut bn_ids, mut dw_ids) = (HashSet::new(), HashSet::new());
        let mut note = |m: &dyn Module| {
            let any = m as &dyn std::any::Any;
            let norm_w = any
                .downcast_ref::<BatchNorm2d>()
                .map(|m| &m.weight)
                .or_else(|| any.downcast_ref::<crate::GroupNorm>().and_then(|m| m.weight.as_ref()))
                .or_else(|| any.downcast_ref::<crate::LayerNorm>().and_then(|m| m.weight.as_ref()))
                .or_else(|| any.downcast_ref::<crate::RmsNorm>().and_then(|m| m.weight.as_ref()));
            if let Some(w) = norm_w {
                bn_ids.insert(w.id());
            } else if let Some(mhc) = any.downcast_ref::<crate::ManifoldHyperConnect>() {
                bn_ids.extend([&mhc.res_bias, &mhc.pre_bias, &mhc.post_bias].map(Tensor::id));
            } else if let Some(dr) = any.downcast_ref::<crate::DynamicRouter>() {
                bn_ids.extend([&dr.alpha_res, &dr.alpha_pre, &dr.alpha_post].map(Tensor::id));
            } else if let Some(dmha) = any.downcast_ref::<crate::DiffMultiHeadAttention>() {
                bn_ids.extend(
                    [&dmha.lambda_q1, &dmha.lambda_k1, &dmha.lambda_q2, &dmha.lambda_k2].map(Tensor::id),
                );
            } else if let Some(conv) = any.downcast_ref::<crate::Conv2d>() {
                let c = conv.config();
                if c.groups > 1 && c.groups == c.in_channels && c.groups == c.out_channels {
                    dw_ids.insert(conv.weight.id());
                }
            }
        };
        note(model);
        model.for_each_module(&mut |_, m| note(m));
        let mut out = StandardGroups::default();
        for (name, t) in model.named_parameters() {
            if bn_ids.contains(&t.id()) || is_no_decay_scale(&name, &t) {
                out.bn.push((name, t));
            } else if name == "bias" || name.ends_with(".bias") {
                out.bias.push((name, t));
            } else {
                if dw_ids.contains(&t.id()) {
                    out.depthwise.insert(name.clone());
                }
                out.decay.push((name, t));
            }
        }
        out
    }

    fn make_group(
        name: impl Into<String>,
        params: Vec<(String, Tensor)>,
        lr: f64,
        momentum: f64,
        wd: f64,
        dw: Option<&HashSet<String>>,
    ) -> ParamGroup {
        let mask = dw.map(|set| depthwise_mask(&params, |n| set.contains(n))).unwrap_or_default();
        ParamGroup::new(name, params).lr(lr).momentum(momentum).weight_decay(wd).with_depthwise(mask)
    }

    /// The three groups `decay`, `bn`, `bias` with `weight_decay` on `decay` only.
    pub fn into_groups(self, lr: f64, momentum: f64, weight_decay: f64) -> Vec<ParamGroup> {
        self.into_boosted_groups(lr, momentum, weight_decay, |_| false, 1.0)
    }

    /// MuSGD's groups with parameters matching `boost` moved into `<group>.cls` at `boost_factor · lr`.
    pub fn into_boosted_groups(
        self,
        lr: f64,
        momentum: f64,
        weight_decay: f64,
        boost: impl Fn(&str) -> bool,
        boost_factor: f64,
    ) -> Vec<ParamGroup> {
        let mut out = Vec::new();
        for (name, params, wd, dw) in [
            ("decay", self.decay, weight_decay, Some(&self.depthwise)),
            ("bn", self.bn, 0.0, None),
            (BIAS_GROUP, self.bias, 0.0, None),
        ] {
            let (b, rest): (Vec<_>, Vec<_>) = params.into_iter().partition(|(n, _)| boost(n));
            out.push(Self::make_group(name, rest, lr, momentum, wd, dw));
            if !b.is_empty() {
                out.push(Self::make_group(format!("{name}.cls"), b, lr * boost_factor, momentum, wd, dw));
            }
        }
        out
    }
}

/// What `optimizer: auto` chooses (docs/MODEL.md §8.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoChoice {
    /// Chosen optimizer family.
    pub kind: OptimKind,
    /// Base learning rate.
    pub lr0: f64,
    /// SGD momentum / AdamW β1.
    pub momentum: f64,
    /// Bias-group warmup start LR.
    pub warmup_bias_lr: f64,
}

/// Current version of the `auto` rule (docs/MODEL.md §8.2).
pub const AUTO_RULE: u32 = 7;
/// Rule 7 AdamW base LR for FOLO v2 ViT+STA (`v2_vit_backbone`) runs under `optimizer: auto`.
pub const AUTO_VIT_LR0: f64 = 5e-4;
/// Rule 7 AdamW β1 for FOLO v2 ViT+STA runs under `optimizer: auto`.
pub const AUTO_VIT_MOMENTUM: f64 = 0.9;
/// Rule 7 bias-group warmup start LR for FOLO v2 ViT+STA runs under `optimizer: auto`.
pub const AUTO_VIT_WARMUP_BIAS_LR: f64 = 0.0;
/// Rule 7 AdamW weight decay for FOLO v2 ViT+STA runs under `optimizer: auto`.
pub const AUTO_VIT_WEIGHT_DECAY: f64 = 0.05;
/// Rule 7 default backbone LR multiplier for FOLO v2 ViT+STA runs under `optimizer: auto`.
pub const AUTO_VIT_BACKBONE_LR_SCALE: f64 = 0.5;
/// Rule 7 default layer-wise backbone LR decay (LLRD) for FOLO v2 ViT+STA runs under `optimizer: auto`.
pub const AUTO_VIT_BACKBONE_LAYER_DECAY: f64 = 0.85;
/// Rule 6 base LR for FOLO v2 (`folo2-*`) runs trained from scratch under `optimizer: auto`.
pub const AUTO_V2_SCRATCH_LR0: f64 = 0.012;
/// Rule 5 MuSGD step weights for runs trained from scratch.
pub const AUTO_MUSGD_SCRATCH_WEIGHTS: MuSgdWeights = MuSgdWeights { muon: 0.5, sgd: 0.5 };
/// Rule 4 momentum default.
pub const AUTO_MUSGD_MOMENTUM: f64 = 0.937;
/// Rule 4 bias-group warmup start LR.
pub const AUTO_MUSGD_WARMUP_BIAS_LR: f64 = 0.1;
/// Rule 2 floor on AdamW `lr0`.
pub const AUTO_ADAMW_MIN_LR0: f64 = 0.001;

/// docs/MODEL.md §8.2 `auto` by rule version.
pub fn auto_optimizer_rule(
    rule: u32,
    n_train: usize,
    batch: usize,
    nbs: usize,
    epochs: usize,
    num_classes: usize,
) -> AutoChoice {
    if rule >= 4 {
        return AutoChoice {
            kind: OptimKind::MuSgd,
            lr0: 0.01,
            momentum: AUTO_MUSGD_MOMENTUM,
            warmup_bias_lr: AUTO_MUSGD_WARMUP_BIAS_LR,
        };
    }
    let iterations = n_train.div_ceil(batch.max(nbs).max(1)) * epochs;
    if iterations > 10_000 {
        let kind = if rule >= 3 { OptimKind::MuSgd } else { OptimKind::Sgd };
        AutoChoice { kind, lr0: 0.01, momentum: 0.9, warmup_bias_lr: 0.0 }
    } else {
        let fit = (0.002 * 5.0 / (4.0 + num_classes as f64) * 1e6).round() / 1e6;
        let lr0 = if rule == 1 { fit } else { fit.max(AUTO_ADAMW_MIN_LR0) };
        AutoChoice { kind: OptimKind::AdamW, lr0, momentum: 0.9, warmup_bias_lr: 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_helpers() {
        assert_eq!((accumulate_steps(64, 16), accumulate_steps(64, 128)), (4, 1));
        assert_eq!(effective_weight_decay(0.0005, 16, 4, 64), 0.0005);
        let m = AutoChoice { kind: OptimKind::MuSgd, lr0: 0.01, momentum: 0.937, warmup_bias_lr: 0.1 };
        for (n, epochs, nc) in [(2000, 30, 4), (205, 100, 3), (20_000, 20, 80), (118_287, 100, 80)] {
            assert_eq!(auto_optimizer(n, 16, 64, epochs, nc), m, "{n}/{epochs}/{nc}");
        }
        let a = auto_optimizer_rule(3, 2000, 16, 64, 30, 4);
        assert_eq!((a.kind, a.lr0, a.momentum, a.warmup_bias_lr), (OptimKind::AdamW, 0.00125, 0.9, 0.0));
        for (rule, nc, want) in [(3, 80, 0.001), (3, 6, 0.001), (3, 2, 0.001667), (1, 80, 0.000119)] {
            assert_eq!(auto_optimizer_rule(rule, 2000, 16, 64, 30, nc).lr0, want);
        }
        assert_eq!(auto_optimizer_rule(1, 2000, 16, 64, 30, 4), a);
        let l = auto_optimizer_rule(3, 118_287, 16, 64, 100, 80);
        assert_eq!((l.kind, l.warmup_bias_lr), (OptimKind::MuSgd, 0.0));
        assert_eq!(auto_optimizer_rule(2, 118_287, 16, 64, 100, 80).kind, OptimKind::Sgd);
        assert_eq!(
            auto_optimizer_rule(2, 2000, 16, 64, 30, 80),
            auto_optimizer_rule(3, 2000, 16, 64, 30, 80)
        );
    }
}

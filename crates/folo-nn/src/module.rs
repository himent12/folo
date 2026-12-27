//! The [`Module`] trait (named parameters/buffers, train/eval mode, traversal), [`Forward`], and [`Layer`].

use std::any::Any;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::{DType, Device, Tensor};

use crate::{Error, Result};

/// Implement [`Module`] for a type whose state is entirely in its child modules.
///
/// List children in checkpoint order. An identifier uses its own name. Use `("name": field)` for
/// a different path, `(opt field)` or `(opt "name": field)` for an optional child, and `(flat field)`
/// to visit a child's children without a prefix. `(each "layer.": layers)` appends the zero-based index.
/// `(deref "name": field)` and `(each deref "layer.": layers)` call `as_ref()` on a shared child.
///
/// ```
/// use folo_nn::{Linear, impl_module_children};
/// struct Block { input: Linear, extra: Option<Linear> }
/// impl_module_children!(Block => input, (opt "output": extra));
/// ```
#[macro_export]
macro_rules! impl_module_children {
    ($ty:ty => $($item:tt),+ $(,)?) => {
        impl $crate::Module for $ty {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn $crate::Module)) {
                $($crate::impl_module_children!(@visit self, f, $item);)+
            }
        }
    };
    (@visit $s:ident, $f:ident, $field:ident) => {
        $f(stringify!($field), &$s.$field);
    };
    (@visit $s:ident, $f:ident, ($name:literal: $field:ident)) => {
        $f($name, &$s.$field);
    };
    (@visit $s:ident, $f:ident, (opt $field:ident)) => {
        if let Some(child) = &$s.$field {
            $f(stringify!($field), child);
        }
    };
    (@visit $s:ident, $f:ident, (opt $name:literal: $field:ident)) => {
        if let Some(child) = &$s.$field {
            $f($name, child);
        }
    };
    (@visit $s:ident, $f:ident, (deref $name:literal: $field:ident)) => {
        $f($name, $s.$field.as_ref());
    };
    (@visit $s:ident, $f:ident, (flat $field:ident)) => {
        $crate::Module::visit_children(&$s.$field, $f);
    };
    (@visit $s:ident, $f:ident, (each $prefix:literal: $field:ident)) => {
        for (i, child) in $s.$field.iter().enumerate() {
            $f(&format!(concat!($prefix, "{}"), i), child);
        }
    };
    (@visit $s:ident, $f:ident, (each deref $prefix:literal: $field:ident)) => {
        for (i, child) in $s.$field.iter().enumerate() {
            $f(&format!(concat!($prefix, "{}"), i), child.as_ref());
        }
    };
}

/// Whether a tensor is learned (parameter) or non-learnable state (buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorKind {
    /// Learnable, requires grad.
    Parameter,
    /// Non-learnable state, saved in weight files.
    Buffer,
}

/// A tensor with its dotted name, as returned by [`Module::named_tensors`].
#[derive(Debug, Clone)]
pub struct NamedTensor {
    /// Dotted path, e.g. `backbone.stem.conv.weight`.
    pub name: String,
    /// The module's tensor handle (shares storage).
    pub tensor: Tensor,
    /// Parameter or buffer.
    pub kind: TensorKind,
}

/// Train/eval flag with interior mutability so [`Module::set_training`] works through `&self`.
#[derive(Debug)]
pub struct Mode(AtomicBool);

impl Mode {
    /// A new flag in training mode.
    pub fn new() -> Self {
        Self(AtomicBool::new(true))
    }
    /// True in training mode.
    pub fn is_training(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
    /// Set training (`true`) or evaluation (`false`) mode.
    pub fn set(&self, training: bool) {
        self.0.store(training, Ordering::Relaxed);
    }
}

impl Default for Mode {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Mode {
    fn clone(&self) -> Self {
        Self(AtomicBool::new(self.is_training()))
    }
}

/// A node in a model tree: its tensors, its children, and its mode.
///
/// ```
/// use folo_core::{rng::Rng, Tensor};
/// use folo_nn::{BatchNorm2d, Conv2d, Conv2dConfig, Module, TensorKind};
///
/// struct Block { conv: Conv2d, bn: BatchNorm2d }
/// impl Module for Block {
///     fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
///         f("conv", &self.conv);
///         f("bn", &self.bn);
///     }
/// }
///
/// let mut rng = Rng::seed(0);
/// let b = Block { conv: Conv2d::new(Conv2dConfig::new(3, 8, 3), &mut rng), bn: BatchNorm2d::new(8) };
/// let names: Vec<_> = b.named_tensors().into_iter().map(|t| t.name).collect();
/// assert_eq!(names, ["conv.weight", "conv.bias", "bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"]);
/// assert_eq!(b.num_parameters(), 8 * 3 * 9 + 8 + 8 + 8);
/// b.eval();
/// assert!(!b.is_training());
/// ```
pub trait Module: Any + Send + Sync {
    /// Call `f` for each tensor owned directly by this module, in canonical order.
    fn visit_tensors(&self, _f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {}
    /// Call `f` for each direct child in canonical order (empty name = transparent prefix).
    fn visit_children(&self, _f: &mut dyn FnMut(&str, &dyn Module)) {}
    /// This module's own train/eval flag, if its forward depends on the mode.
    fn mode(&self) -> Option<&Mode> {
        None
    }

    /// Every tensor of this module and its descendants with its dotted name, in canonical order.
    fn named_tensors(&self) -> Vec<NamedTensor> {
        let (mut out, mut prefix) = (Vec::new(), String::new());
        collect_tensors(self, &mut prefix, &mut out);
        out
    }

    /// Parameters with dotted names, in canonical order.
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        filter_kind(self.named_tensors(), TensorKind::Parameter)
    }

    /// Buffers with dotted names, in canonical order.
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        filter_kind(self.named_tensors(), TensorKind::Buffer)
    }

    /// Parameters, in canonical order.
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|(_, t)| t).collect()
    }

    /// Total number of learnable scalars (buffers excluded).
    fn num_parameters(&self) -> usize {
        self.named_parameters().iter().map(|(_, t)| t.numel()).sum()
    }

    /// Call `f` for every descendant module (pre-order) with its dotted path.
    fn for_each_module(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        walk_children(self, &mut String::new(), f);
    }

    /// Put this module and every descendant in training (`true`) or evaluation (`false`) mode.
    fn set_training(&self, training: bool) {
        if let Some(m) = self.mode() {
            m.set(training);
        }
        self.for_each_module(&mut |_, m| {
            if let Some(mode) = m.mode() {
                mode.set(training);
            }
        });
    }

    /// Training mode (`set_training(true)`).
    fn train(&self) {
        self.set_training(true);
    }
    /// Evaluation mode (`set_training(false)`).
    fn eval(&self) {
        self.set_training(false);
    }

    /// Move every parameter and buffer to `device` in place, preserving tensor identities and `requires_grad`.
    ///
    /// ```
    /// use folo_core::{rng::Rng, Device};
    /// use folo_nn::{Conv2d, Conv2dConfig, Module};
    ///
    /// let mut conv = Conv2d::new(Conv2dConfig::new(3, 8, 3), &mut Rng::seed(0));
    /// let id = conv.weight.id();
    /// conv.to_device(Device::Cpu).unwrap();
    /// assert_eq!(conv.weight.id(), id);
    /// assert!(conv.weight.requires_grad());
    /// ```
    fn to_device(&mut self, device: Device) -> Result<()> {
        for t in self.named_tensors() {
            t.tensor.to_device_(device)?;
        }
        Ok(())
    }

    /// Convert every floating parameter and buffer to `dtype` (`F32` or `F16`) in place.
    ///
    /// ```
    /// use folo_core::{rng::Rng, DType};
    /// use folo_nn::{Conv2d, Conv2dConfig, Module};
    ///
    /// let mut conv = Conv2d::new(Conv2dConfig::new(3, 8, 3), &mut Rng::seed(0));
    /// conv.to_dtype(DType::F16).unwrap();
    /// assert_eq!(conv.weight.dtype(), DType::F16);
    /// ```
    fn to_dtype(&mut self, dtype: DType) -> Result<()> {
        if !dtype.is_float() {
            return Err(Error::Invalid(format!("Module::to_dtype: {dtype} is not a float dtype")));
        }
        for t in self.named_tensors() {
            if t.tensor.dtype().is_float() {
                t.tensor.to_dtype_(dtype)?;
            }
        }
        Ok(())
    }

    /// The dtype of the first floating parameter or buffer (`F32` if none).
    fn dtype(&self) -> DType {
        self.named_tensors()
            .into_iter()
            .map(|t| t.tensor.dtype())
            .find(|d| d.is_float())
            .unwrap_or(DType::F32)
    }

    /// The mode of this module, or of its first descendant that has one (`true` if none).
    fn is_training(&self) -> bool {
        if let Some(m) = self.mode() {
            return m.is_training();
        }
        let mut found = None;
        self.for_each_module(&mut |_, m| {
            if found.is_none() {
                found = m.mode().map(Mode::is_training);
            }
        });
        found.unwrap_or(true)
    }
}

/// A module that maps one tensor to one tensor.
pub trait Forward {
    /// Run the module on `x`.
    fn forward(&self, x: &Tensor) -> Result<Tensor>;
}

/// A [`Module`] that is also a [`Forward`] (element type of [`crate::Sequential`]).
pub trait Layer: Module + Forward {}
impl<T: Module + Forward> Layer for T {}

/// Activation-checkpoint a closure over `module` and `inputs` via [`folo_core::checkpoint`].
///
/// Automatically collects all unique leaf tensors from `module.named_tensors()` — both learnable parameters
/// and non-grad leaf buffers (such as `freqs`, `cos`, `sin`, or running statistics) — so callers do not need
/// to enumerate them manually and in-place buffer mutations before backward are caught by storage-version
/// checks.
///
/// # Replay contract for stateful layers
/// During backward recomputation, [`crate::no_bn_stats_update`] is enabled automatically so a training-mode
/// [`crate::BatchNorm2d`] updates its running statistics once (on forward) rather than twice. If the same
/// training-mode `BatchNorm2d` is checkpointed multiple times before a single backward pass, wrap those
/// forward calls in [`crate::no_bn_stats_update`] (or prefer stateless norms such as [`crate::GroupNorm`],
/// [`crate::LayerNorm`], or [`crate::RmsNorm`]) so later forwards do not mutate the earlier checkpoint's
/// saved buffer versions.
pub fn checkpoint_module<M, F>(module: &M, inputs: &[&Tensor], f: F) -> Result<Tensor>
where
    M: Module + ?Sized,
    F: Fn(&[Tensor]) -> Result<Tensor> + Send + Sync + 'static,
{
    let mut seen = HashSet::new();
    let params: Vec<Tensor> =
        module.named_tensors().into_iter().map(|nt| nt.tensor).filter(|t| seen.insert(t.id())).collect();
    let replaying = std::sync::atomic::AtomicBool::new(false);
    Ok(folo_core::checkpoint(inputs, &params, move |xs| {
        let is_replay = replaying.swap(true, std::sync::atomic::Ordering::AcqRel);
        let _bn_guard = is_replay.then(crate::no_bn_stats_update);
        f(xs).map_err(|e| match e {
            Error::Core(c) => c,
            other => folo_core::Error::Autograd(other.to_string()),
        })
    })?)
}

fn filter_kind(ts: Vec<NamedTensor>, kind: TensorKind) -> Vec<(String, Tensor)> {
    ts.into_iter().filter(|t| t.kind == kind).map(|t| (t.name, t.tensor)).collect()
}

fn with_prefix<R>(prefix: &mut String, name: &str, f: impl FnOnce(&mut String) -> R) -> R {
    let len = prefix.len();
    if !name.is_empty() {
        if !prefix.is_empty() {
            prefix.push('.');
        }
        prefix.push_str(name);
    }
    let out = f(prefix);
    prefix.truncate(len);
    out
}

fn collect_tensors<M: Module + ?Sized>(m: &M, prefix: &mut String, out: &mut Vec<NamedTensor>) {
    m.visit_tensors(&mut |name, t, kind| {
        with_prefix(prefix, name, |p| out.push(NamedTensor { name: p.clone(), tensor: t.clone(), kind }));
    });
    m.visit_children(&mut |name, child| with_prefix(prefix, name, |p| collect_tensors(child, p, out)));
}

fn walk_children<M: Module + ?Sized>(m: &M, prefix: &mut String, f: &mut dyn FnMut(&str, &dyn Module)) {
    m.visit_children(&mut |name, child| {
        with_prefix(prefix, name, |p| {
            f(p, child);
            walk_children(child, p, f);
        });
    });
}

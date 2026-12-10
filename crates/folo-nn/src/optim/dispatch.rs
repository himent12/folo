//! Optimizer step dispatch helpers: O(1) storage identity, zero-allocation CPU parameter scheduling, and
//! multi-group GPU coalescing for [`Tensor::optimizer_step_many_`].

use std::collections::HashSet;

use folo_core::backend::OptimStep;
use folo_core::{DType, Device, Tensor};

use super::{GradSource, ParamGroup};
use crate::{Error, Result};

/// Stable storage identity key while `t` is alive (two live tensors share storage iff their keys match).
///
/// Matches [`Tensor::same_storage`] in O(1) so multi-tensor alias checks stay O(N) instead of O(N²).
#[inline]
pub(crate) fn storage_key(t: &Tensor) -> usize {
    t.with_view(|v| v.storage as *const folo_core::Storage as usize)
}

/// Above this many parameter elements in one step, parameters are updated in parallel.
pub(crate) const PAR_THRESHOLD: usize = 1 << 16;

/// Check storage aliasing in O(N): returns `(all_written_unique, no_read_aliases_written)`.
pub(crate) fn check_aliasing<'a>(
    written: impl IntoIterator<Item = &'a Tensor>,
    read: impl IntoIterator<Item = &'a Tensor>,
) -> (bool, bool) {
    let iter = written.into_iter();
    let mut keys = HashSet::with_capacity(iter.size_hint().0);
    let mut unique = true;
    for t in iter {
        unique &= keys.insert(storage_key(t));
    }
    let clean = read.into_iter().all(|t| !keys.contains(&storage_key(t)));
    (unique, clean)
}

/// Verify that gradient `g` has the exact same shape as parameter `p`.
#[inline]
pub(crate) fn check_grad_shape(what: &str, name: &str, g: &Tensor, p: &Tensor) -> Result<()> {
    if g.shape() != p.shape() {
        return Err(Error::Invalid(format!(
            "{what}: gradient of `{name}` is {:?}, parameter is {:?}",
            g.dims(),
            p.dims()
        )));
    }
    Ok(())
}

/// True if every tensor is a contiguous CPU `F32` tensor (the fused-kernel fast path applies).
#[inline]
pub(crate) fn cpu_fast(ts: &[&Tensor]) -> bool {
    ts.iter().all(|t| t.device().is_cpu() && t.dtype() == DType::F32 && t.is_contiguous())
}

/// True if `rw` are contiguous CPU `F32` tensors, `ro` is a CPU `F32` tensor, and all storages in `rw` are
/// pairwise disjoint and disjoint from `ro`.
#[inline]
pub(crate) fn cpu_fast_disjoint(rw: &[&Tensor], ro: &Tensor) -> bool {
    if !cpu_fast(rw) || !ro.device().is_cpu() || ro.dtype() != DType::F32 {
        return false;
    }
    for (i, a) in rw.iter().enumerate() {
        if a.same_storage(ro) || rw[i + 1..].iter().any(|b| a.same_storage(b)) {
            return false;
        }
    }
    true
}

/// Reusable flat `(group_index, param_index)` schedule so steady-state CPU optimizer steps perform zero heap
/// allocations even when parallelizing across parameter groups.
pub(crate) struct ParamPlan {
    group_lens: Vec<usize>,
    items: Vec<(usize, usize)>,
}

impl ParamPlan {
    pub(crate) fn from_groups(groups: &[ParamGroup]) -> Self {
        let mut plan = ParamPlan { group_lens: Vec::new(), items: Vec::new() };
        plan.sync(groups);
        plan
    }

    pub(crate) fn sync(&mut self, groups: &[ParamGroup]) {
        if self.group_lens.len() == groups.len()
            && self.group_lens.iter().zip(groups).all(|(&len, g)| len == g.params.len())
        {
            return;
        }
        self.group_lens.clear();
        self.group_lens.extend(groups.iter().map(|g| g.params.len()));
        self.items.clear();
        self.items.reserve(self.group_lens.iter().sum());
        for (gi, g) in groups.iter().enumerate() {
            self.items.extend((0..g.params.len()).map(|pi| (gi, pi)));
        }
    }
}

/// True when any two parameters with gradients share storage, any incoming gradient aliases any updated
/// parameter's storage, or any updated parameter lives off the CPU (where sequential submission preserves
/// strict canonical group order on the device queue).
fn needs_serial_order(groups: &[ParamGroup], grads: &dyn GradSource) -> bool {
    let total_params: usize = groups.iter().map(|g| g.params.len()).sum();
    let mut written = HashSet::with_capacity(total_params);
    for grp in groups {
        for (_, p) in &grp.params {
            if grads.grad(p).is_none() {
                continue;
            }
            if !p.device().is_cpu() || !written.insert(storage_key(p)) {
                return true;
            }
        }
    }
    for grp in groups {
        for (_, p) in &grp.params {
            if let Some(g) = grads.grad(p)
                && written.contains(&storage_key(g))
            {
                return true;
            }
        }
    }
    false
}

/// Run `f` for every `(group index, param index)` in `plan`, in parallel on the CPU when the step is large
/// and no storage aliases across parameters or gradients (otherwise serially in strict canonical group order).
/// `f` runs under `no_grad` on whichever thread executes it.
pub(crate) fn for_each_param_planned<F>(
    plan: &ParamPlan,
    groups: &[ParamGroup],
    grads: &dyn GradSource,
    f: F,
) -> Result<()>
where
    F: Fn(usize, usize) -> Result<()> + Sync,
{
    use rayon::prelude::*;
    let total: usize = groups.iter().flat_map(|g| &g.params).map(|(_, t)| t.numel()).sum();
    if total < PAR_THRESHOLD || needs_serial_order(groups, grads) {
        let _g = folo_core::no_grad();
        for &(gi, pi) in &plan.items {
            f(gi, pi)?;
        }
        return Ok(());
    }
    folo_core::cpu::in_pool(|| {
        plan.items.par_iter().try_for_each(|&(gi, pi)| {
            let _g = folo_core::no_grad();
            f(gi, pi)
        })
    })
}

/// Borrowed-or-converted `F32` gradient tensor to avoid cloning `Tensor` handles in the common `F32` case.
pub(crate) enum GradRef<'a> {
    Borrowed(&'a Tensor),
    Owned(Tensor),
}

impl<'a> GradRef<'a> {
    #[inline]
    pub(crate) fn as_f32(g: &'a Tensor) -> Result<Self> {
        if g.dtype() == DType::F32 { Ok(Self::Borrowed(g)) } else { Ok(Self::Owned(g.to_dtype(DType::F32)?)) }
    }

    #[inline]
    pub(crate) fn as_tensor(&self) -> &Tensor {
        match self {
            Self::Borrowed(t) => t,
            Self::Owned(t) => t,
        }
    }
}

/// Bitwise equality on [`OptimStep`] so GPU parameter groups with identical hyperparameters (for example `bn`
/// and `bias` after warmup) can be coalesced into one [`Tensor::optimizer_step_many_`] call.
fn optim_step_bits_eq(a: &OptimStep, b: &OptimStep) -> bool {
    match (a, b) {
        (
            OptimStep::Sgd { lr: a0, momentum: a1, weight_decay: a2, nesterov: a3 },
            OptimStep::Sgd { lr: b0, momentum: b1, weight_decay: b2, nesterov: b3 },
        ) => (a0.to_bits(), a1.to_bits(), a2.to_bits(), a3) == (b0.to_bits(), b1.to_bits(), b2.to_bits(), b3),
        (
            OptimStep::SgdDecoupled { lr: a0, momentum: a1, wd_step: a2, nesterov: a3, cautious: a4 },
            OptimStep::SgdDecoupled { lr: b0, momentum: b1, wd_step: b2, nesterov: b3, cautious: b4 },
        ) => {
            (a0.to_bits(), a1.to_bits(), a2.to_bits(), a3, a4)
                == (b0.to_bits(), b1.to_bits(), b2.to_bits(), b3, b4)
        }
        (
            OptimStep::AdamW {
                decay: a0,
                beta1: a1,
                one_minus_beta1: a2,
                beta2: a3,
                one_minus_beta2: a4,
                step_size: a5,
                bc2_sqrt: a6,
                eps: a7,
            },
            OptimStep::AdamW {
                decay: b0,
                beta1: b1,
                one_minus_beta1: b2,
                beta2: b3,
                one_minus_beta2: b4,
                step_size: b5,
                bc2_sqrt: b6,
                eps: b7,
            },
        ) => {
            (
                a0.map(f32::to_bits),
                a1.to_bits(),
                a2.to_bits(),
                a3.to_bits(),
                a4.to_bits(),
                a5.to_bits(),
                a6.to_bits(),
                a7.to_bits(),
            ) == (
                b0.map(f32::to_bits),
                b1.to_bits(),
                b2.to_bits(),
                b3.to_bits(),
                b4.to_bits(),
                b5.to_bits(),
                b6.to_bits(),
                b7.to_bits(),
            )
        }
        (OptimStep::Axpby { a: a1, b: b1 }, OptimStep::Axpby { a: a2, b: b2 }) => {
            (a1.to_bits(), b1.to_bits()) == (a2.to_bits(), b2.to_bits())
        }
        _ => false,
    }
}

/// The multi-tensor device path of an optimizer step: per group with parameters off the CPU, every parameter that
/// has a gradient is updated by [`Tensor::optimizer_step_many_`] with `step(group)` and the state tensors
/// `state(group, param)` (the GPU updates 16 parameters per dispatch, against one each). Non-CPU groups sharing
/// bitwise-identical [`OptimStep`], device, and state arity (such as `bn` and `bias` after warmup) are coalesced
/// into a single batched call when their storage buffers do not alias across groups.
///
/// Returns `None` without allocating when every parameter is on the CPU, else per-parameter completion flags; the
/// caller updates any remaining parameters one at a time. `what` names the optimizer in errors.
pub(crate) fn step_many<'a>(
    what: &str,
    groups: &'a [ParamGroup],
    grads: &'a dyn GradSource,
    step: impl Fn(usize) -> OptimStep,
    state: impl Fn(usize, usize) -> Vec<&'a Tensor>,
) -> Result<Option<StepDone>> {
    step_many_per_param(what, groups, grads, |gi, _| step(gi), state)
}

/// Per-parameter completion flags returned by [`step_many`] and [`step_many_per_param`].
pub(crate) struct StepDone {
    params: Vec<Vec<bool>>,
}

impl StepDone {
    #[inline]
    pub(crate) fn is_done(&self, gi: usize, pi: usize) -> bool {
        self.params[gi][pi]
    }

    #[inline]
    pub(crate) fn all_done(&self) -> bool {
        self.params.iter().all(|g| g.iter().all(|&v| v))
    }
}

/// Multi-tensor device path when parameters within the same group can have different [`OptimStep`] coefficients
/// (for example [`super::AdamW`] after `freeze_backbone_epochs` unfreezes the backbone).
///
/// When all active non-CPU parameters have pairwise-disjoint mutated storages, no gradient aliases any mutated
/// storage, and every gradient is contiguous, active items are coalesced across groups by bitwise-identical
/// `(OptimStep, Device, state arity)` into batched [`Tensor::optimizer_step_many_`] calls. Otherwise, strict
/// canonical group order is preserved by dispatching only uniform non-CPU prefix groups via `optimizer_step_many_`
/// and leaving the rest for the per-parameter fallback.
pub(crate) fn step_many_per_param<'a>(
    what: &str,
    groups: &'a [ParamGroup],
    grads: &'a dyn GradSource,
    step: impl Fn(usize, usize) -> OptimStep,
    state: impl Fn(usize, usize) -> Vec<&'a Tensor>,
) -> Result<Option<StepDone>> {
    if groups.iter().all(|grp| grp.params.iter().all(|(_, p)| p.device().is_cpu())) {
        return Ok(None);
    }
    let _g = folo_core::no_grad();

    struct Item<'a> {
        gi: usize,
        pi: usize,
        dev: Device,
        op: OptimStep,
        p: &'a Tensor,
        g: GradRef<'a>,
        st: Vec<&'a Tensor>,
    }

    let mut done_params: Vec<Vec<bool>> = groups.iter().map(|g| vec![false; g.params.len()]).collect();
    let mut group_items: Vec<Vec<Item<'a>>> = Vec::new();
    let mut has_mixed_dev_group = false;

    for (gi, grp) in groups.iter().enumerate() {
        if grp.params.iter().all(|(_, p)| p.device().is_cpu()) {
            continue;
        }
        let mut items = Vec::new();
        for (pi, (name, p)) in grp.params.iter().enumerate() {
            let Some(g) = grads.grad(p) else {
                done_params[gi][pi] = true;
                continue;
            };
            check_grad_shape(what, name, g, p)?;
            has_mixed_dev_group |= p.device().is_cpu();
            items.push(Item {
                gi,
                pi,
                dev: p.device(),
                op: step(gi, pi),
                p,
                g: GradRef::as_f32(g)?,
                st: state(gi, pi),
            });
        }
        if !items.is_empty() {
            group_items.push(items);
        }
    }

    if group_items.is_empty() {
        return Ok(Some(StepDone { params: done_params }));
    }

    let all_items = || group_items.iter().flatten();
    let globally_disjoint = !has_mixed_dev_group
        && all_items().all(|it| !it.dev.is_cpu() && it.g.as_tensor().is_contiguous())
        && {
            let (unique, clean) = check_aliasing(
                all_items().flat_map(|it| std::iter::once(it.p).chain(it.st.iter().copied())),
                all_items().map(|it| it.g.as_tensor()),
            );
            unique && clean
        };

    let dispatch_items = |items: &[&Item<'a>], op: &OptimStep, done: &mut [Vec<bool>]| -> Result<bool> {
        let ps: Vec<&Tensor> = items.iter().map(|it| it.p).collect();
        let gr: Vec<&Tensor> = items.iter().map(|it| it.g.as_tensor()).collect();
        let ss: Vec<Vec<&Tensor>> = items.iter().map(|it| it.st.clone()).collect();
        let ok = Tensor::optimizer_step_many_(&ps, &gr, &ss, op)?;
        if ok {
            items.iter().for_each(|it| done[it.gi][it.pi] = true);
        }
        Ok(ok)
    };

    if !globally_disjoint {
        for items in &group_items {
            let first = &items[0];
            let uniform = !first.dev.is_cpu()
                && items.iter().all(|it| {
                    it.dev == first.dev
                        && it.st.len() == first.st.len()
                        && optim_step_bits_eq(&it.op, &first.op)
                });
            if !uniform {
                break;
            }
            let refs: Vec<&Item<'a>> = items.iter().collect();
            if !dispatch_items(&refs, &first.op, &mut done_params)? {
                break;
            }
        }
        return Ok(Some(StepDone { params: done_params }));
    }

    let mut buckets: Vec<(Device, usize, OptimStep, Vec<&Item<'a>>)> = Vec::new();
    for it in all_items() {
        let arity = it.st.len();
        if let Some(b) =
            buckets.iter_mut().find(|b| b.0 == it.dev && b.1 == arity && optim_step_bits_eq(&b.2, &it.op))
        {
            b.3.push(it);
        } else {
            buckets.push((it.dev, arity, it.op, vec![it]));
        }
    }
    for (_, _, op, items) in &buckets {
        dispatch_items(items, op, &mut done_params)?;
    }
    Ok(Some(StepDone { params: done_params }))
}

/// Collects `(group_index, param_index)` for active GPU `F32` parameters that currently hold a cached
/// `F16` shadow before an optimizer step mutates them and invalidates their `f16_cache`.
///
/// Performs zero heap allocations on CPU or non-AMP (`F32`) training steps.
pub(crate) fn collect_f16_shadow_indices(
    groups: &[ParamGroup],
    grads: &dyn GradSource,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (gi, grp) in groups.iter().enumerate() {
        for (pi, (_, p)) in grp.params.iter().enumerate() {
            if !p.device().is_cpu()
                && p.has_f16_cache()
                && grads.grad(p).is_some()
                && folo_core::backend::computes_f16(p.device())
            {
                out.push((gi, pi));
            }
        }
    }
    out
}

/// Batch-repopulates the `F16` weight/bias shadows recorded by [`collect_f16_shadow_indices`] after
/// parameter updates complete, via [`Tensor::prewarm_f16_caches`].
pub(crate) fn refresh_f16_shadows(groups: &[ParamGroup], indices: &[(usize, usize)]) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
    let _g = folo_core::no_grad();
    let params: Vec<&Tensor> = indices.iter().map(|&(gi, pi)| &groups[gi].params[pi].1).collect();
    Tensor::prewarm_f16_caches(&params)?;
    Ok(())
}

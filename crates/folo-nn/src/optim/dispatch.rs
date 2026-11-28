//! Optimizer step dispatch helpers: O(1) storage identity, zero-allocation CPU parameter scheduling, and
//! multi-group GPU coalescing for [`Tensor::optimizer_step_many_`].

use std::collections::HashSet;

use folo_core::backend::OptimStep;
use folo_core::{DType, Device, Tensor};

use super::{GradSource, ParamGroup};
use crate::Result;

/// Stable storage identity key while `t` is alive (two live tensors share storage iff their keys match).
///
/// Matches [`Tensor::same_storage`] in O(1) so multi-tensor alias checks stay O(N) instead of O(N²).
#[inline]
pub(crate) fn storage_key(t: &Tensor) -> usize {
    t.with_view(|v| v.storage as *const folo_core::Storage as usize)
}

/// Above this many parameter elements in one step, parameters are updated in parallel.
pub(crate) const PAR_THRESHOLD: usize = 1 << 16;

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
        let total_params: usize = self.group_lens.iter().sum();
        self.items.clear();
        self.items.reserve(total_params);
        for (gi, g) in groups.iter().enumerate() {
            for pi in 0..g.params.len() {
                self.items.push((gi, pi));
            }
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
            OptimStep::Sgd { lr: a_lr, momentum: a_m, weight_decay: a_wd, nesterov: a_n },
            OptimStep::Sgd { lr: b_lr, momentum: b_m, weight_decay: b_wd, nesterov: b_n },
        ) => {
            a_lr.to_bits() == b_lr.to_bits()
                && a_m.to_bits() == b_m.to_bits()
                && a_wd.to_bits() == b_wd.to_bits()
                && a_n == b_n
        }
        (
            OptimStep::SgdDecoupled { lr: a_lr, momentum: a_m, wd_step: a_wd, nesterov: a_n, cautious: a_c },
            OptimStep::SgdDecoupled { lr: b_lr, momentum: b_m, wd_step: b_wd, nesterov: b_n, cautious: b_c },
        ) => {
            a_lr.to_bits() == b_lr.to_bits()
                && a_m.to_bits() == b_m.to_bits()
                && a_wd.to_bits() == b_wd.to_bits()
                && a_n == b_n
                && a_c == b_c
        }
        (
            OptimStep::AdamW {
                decay: a_d,
                beta1: a_b1,
                one_minus_beta1: a_ob1,
                beta2: a_b2,
                one_minus_beta2: a_ob2,
                step_size: a_ss,
                bc2_sqrt: a_bc2,
                eps: a_eps,
            },
            OptimStep::AdamW {
                decay: b_d,
                beta1: b_b1,
                one_minus_beta1: b_ob1,
                beta2: b_b2,
                one_minus_beta2: b_ob2,
                step_size: b_ss,
                bc2_sqrt: b_bc2,
                eps: b_eps,
            },
        ) => {
            a_d.map(f32::to_bits) == b_d.map(f32::to_bits)
                && a_b1.to_bits() == b_b1.to_bits()
                && a_ob1.to_bits() == b_ob1.to_bits()
                && a_b2.to_bits() == b_b2.to_bits()
                && a_ob2.to_bits() == b_ob2.to_bits()
                && a_ss.to_bits() == b_ss.to_bits()
                && a_bc2.to_bits() == b_bc2.to_bits()
                && a_eps.to_bits() == b_eps.to_bits()
        }
        (OptimStep::Axpby { a: a1, b: b1 }, OptimStep::Axpby { a: a2, b: b2 }) => {
            a1.to_bits() == a2.to_bits() && b1.to_bits() == b2.to_bits()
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
    let mut group_items: Vec<(usize, Vec<Item<'a>>)> = Vec::new();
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
            if g.shape() != p.shape() {
                return Err(crate::Error::Invalid(format!(
                    "{what}: gradient of `{name}` is {:?}, parameter is {:?}",
                    g.dims(),
                    p.dims()
                )));
            }
            if p.device().is_cpu() {
                has_mixed_dev_group = true;
            }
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
            group_items.push((gi, items));
        }
    }

    let total_items: usize = group_items.iter().map(|(_, v)| v.len()).sum();
    if total_items == 0 {
        return Ok(Some(StepDone { params: done_params }));
    }

    let mut globally_disjoint = !has_mixed_dev_group
        && group_items
            .iter()
            .all(|(_, items)| items.iter().all(|it| !it.dev.is_cpu() && it.g.as_tensor().is_contiguous()));
    if globally_disjoint {
        let mut all_written: HashSet<usize> = HashSet::with_capacity(total_items * 3);
        'check: for (_, items) in &group_items {
            for it in items {
                if !all_written.insert(storage_key(it.p)) {
                    globally_disjoint = false;
                    break 'check;
                }
                for s in &it.st {
                    if !all_written.insert(storage_key(s)) {
                        globally_disjoint = false;
                        break 'check;
                    }
                }
            }
        }
        if globally_disjoint {
            'gcheck: for (_, items) in &group_items {
                for it in items {
                    if all_written.contains(&storage_key(it.g.as_tensor())) {
                        globally_disjoint = false;
                        break 'gcheck;
                    }
                }
            }
        }
    }

    if !globally_disjoint {
        // Preserve strict canonical group order: dispatch contiguous uniform prefix groups and hand any
        // remaining groups to the serial per-parameter fallback.
        for (_, items) in &group_items {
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
            let ps: Vec<&Tensor> = items.iter().map(|it| it.p).collect();
            let gr: Vec<&Tensor> = items.iter().map(|it| it.g.as_tensor()).collect();
            let ss: Vec<Vec<&Tensor>> = items.iter().map(|it| it.st.clone()).collect();
            if Tensor::optimizer_step_many_(&ps, &gr, &ss, &first.op)? {
                for it in items {
                    done_params[it.gi][it.pi] = true;
                }
            } else {
                break;
            }
        }
        return Ok(Some(StepDone { params: done_params }));
    }

    // Coalesce all disjoint non-CPU items by bitwise-identical (OptimStep, Device, state arity).
    struct Bucket<'a> {
        dev: Device,
        state_arity: usize,
        op: OptimStep,
        coords: Vec<(usize, usize)>,
        ps: Vec<&'a Tensor>,
        gr: Vec<&'a Tensor>,
        ss: Vec<Vec<&'a Tensor>>,
    }
    let mut buckets: Vec<Bucket<'_>> = Vec::new();
    for (_, items) in &group_items {
        for it in items {
            let arity = it.st.len();
            if let Some(b) = buckets
                .iter_mut()
                .find(|b| b.dev == it.dev && b.state_arity == arity && optim_step_bits_eq(&b.op, &it.op))
            {
                b.coords.push((it.gi, it.pi));
                b.ps.push(it.p);
                b.gr.push(it.g.as_tensor());
                b.ss.push(it.st.clone());
            } else {
                buckets.push(Bucket {
                    dev: it.dev,
                    state_arity: arity,
                    op: it.op,
                    coords: vec![(it.gi, it.pi)],
                    ps: vec![it.p],
                    gr: vec![it.g.as_tensor()],
                    ss: vec![it.st.clone()],
                });
            }
        }
    }
    for b in &buckets {
        if Tensor::optimizer_step_many_(&b.ps, &b.gr, &b.ss, &b.op)? {
            for &(gi, pi) in &b.coords {
                done_params[gi][pi] = true;
            }
        }
    }
    Ok(Some(StepDone { params: done_params }))
}

/// True if every tensor is a contiguous CPU `F32` tensor (the fused-kernel fast path applies).
pub(crate) fn cpu_fast(ts: &[&Tensor]) -> bool {
    ts.iter().all(|t| t.device().is_cpu() && t.dtype() == DType::F32 && t.is_contiguous())
}

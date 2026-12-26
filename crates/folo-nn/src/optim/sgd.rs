//! SGD with momentum (PyTorch semantics, no dampening), Nesterov, and L2 weight decay.

use std::collections::HashMap;

use folo_core::backend::OptimStep;
use folo_core::{DType, Device, Tensor};

use super::cautious::{
    cautious_mask_and_scale_tensor, sgd_coupled_cautious_slice, sgd_decoupled_cautious_slice,
};
use super::simd::{SgdParams, sgd_coupled_slice, sgd_decoupled_slice};
use super::{
    GradSource, OptimKind, Optimizer, ParamGroup, ParamPlan, check_grad_shape, collect_f16_shadow_indices,
    collect_state, cpu_fast_disjoint, for_each_param_planned, refresh_f16_shadows, step_many,
    validate_groups,
};
use crate::Result;

/// SGD, docs/MODEL.md §8.2: `g = g + wd·p` (L2, coupled), `buf = μ·buf + g`,
/// `p = p − lr·(g + μ·buf)` (Nesterov) / `p − lr·buf` (plain) / `p − lr·g` (`μ = 0`).
pub struct Sgd {
    groups: Vec<ParamGroup>,
    bufs: Vec<Vec<Option<Tensor>>>,
    plan: ParamPlan,
    step: u64,
}

impl Sgd {
    /// An optimizer over `groups` (no parameter in two groups; all `F32`).
    pub fn new(groups: Vec<ParamGroup>) -> Result<Self> {
        validate_groups(&groups)?;
        let plan = ParamPlan::from_groups(&groups);
        let mut s =
            Sgd { bufs: groups.iter().map(|g| vec![None; g.params.len()]).collect(), groups, plan, step: 0 };
        s.ensure_buffers(|g| g.base_momentum > 0.0)?;
        Ok(s)
    }

    fn ensure_buffers(&mut self, want: impl Fn(&ParamGroup) -> bool) -> Result<()> {
        for (g, bufs) in self.groups.iter().zip(&mut self.bufs) {
            if !want(g) {
                continue;
            }
            for ((_, p), b) in g.params.iter().zip(bufs.iter_mut()) {
                if b.is_none() {
                    *b = Some(Tensor::zeros_with(p.shape(), DType::F32, p.device())?);
                }
            }
        }
        Ok(())
    }

    /// The momentum buffer of a parameter, if allocated.
    pub fn momentum_buffer(&self, group: usize, param: usize) -> Option<&Tensor> {
        self.bufs.get(group)?.get(param)?.as_ref()
    }

    /// Step with optional per-group LR scales on `u` (used by [`super::MuSgd`]).
    /// When `refresh_f16` is true, parameters that had cached `F16` shadows before the step are
    /// batch-repopulated afterwards via [`Tensor::prewarm_f16_caches`].
    pub(crate) fn step_with_lr_scales(
        &mut self,
        grads: &dyn GradSource,
        lr_scales: Option<&[f64]>,
        refresh_f16: bool,
    ) -> Result<()> {
        self.ensure_buffers(|g| g.momentum > 0.0)?;
        self.plan.sync(&self.groups);
        let (groups, bufs, plan) = (&self.groups, &self.bufs, &self.plan);
        let f16_shadows = if refresh_f16 { collect_f16_shadow_indices(groups, grads) } else { Vec::new() };
        let scale_of = |gi: usize| lr_scales.map_or(1.0, |s| s[gi]);
        let sgd_step = |gi: usize| {
            let (c, decoupled) = sgd_params(&groups[gi], scale_of(gi));
            to_optim_step(c, decoupled, groups[gi].cautious)
        };
        let state = |gi: usize, pi: usize| -> Vec<&Tensor> {
            bufs[gi][pi].as_ref().filter(|_| groups[gi].momentum as f32 != 0.0).into_iter().collect()
        };
        let done = step_many("sgd", groups, grads, sgd_step, state)?;
        if done.as_ref().is_none_or(|d| !d.all_done()) {
            for_each_param_planned(plan, groups, grads, |gi, pi| {
                if done.as_ref().is_some_and(|d| d.is_done(gi, pi)) {
                    return Ok(());
                }
                let grp = &groups[gi];
                let (name, p) = &grp.params[pi];
                let Some(g) = grads.grad(p) else { return Ok(()) };
                check_grad_shape("sgd", name, g, p)?;
                update_param(p, g, bufs[gi][pi].as_ref(), grp, scale_of(gi))
            })?;
        }
        self.step += 1;
        refresh_f16_shadows(&self.groups, &f16_shadows)
    }
}

fn sgd_params(grp: &ParamGroup, lr_scale: f64) -> (SgdParams, bool) {
    let decoupled = grp.decoupled_wd || grp.cautious_wd;
    let c = SgdParams {
        lr: (grp.lr * lr_scale) as f32,
        mu: grp.momentum as f32,
        wd: if decoupled { (grp.lr * grp.weight_decay) as f32 } else { grp.weight_decay as f32 },
        nesterov: grp.nesterov,
        cautious_wd: grp.cautious_wd,
    };
    (c, decoupled)
}

fn to_optim_step(c: SgdParams, decoupled: bool, cautious: bool) -> OptimStep {
    match (decoupled, cautious) {
        (true, true) => OptimStep::SgdDecoupledCautious {
            lr: c.lr,
            momentum: c.mu,
            wd_step: c.wd,
            nesterov: c.nesterov,
            cautious_wd: c.cautious_wd,
        },
        (true, false) => OptimStep::SgdDecoupled {
            lr: c.lr,
            momentum: c.mu,
            wd_step: c.wd,
            nesterov: c.nesterov,
            cautious: c.cautious_wd,
        },
        (false, true) => {
            OptimStep::SgdCautious { lr: c.lr, momentum: c.mu, weight_decay: c.wd, nesterov: c.nesterov }
        }
        (false, false) => {
            OptimStep::Sgd { lr: c.lr, momentum: c.mu, weight_decay: c.wd, nesterov: c.nesterov }
        }
    }
}

fn update_param(p: &Tensor, g: &Tensor, buf: Option<&Tensor>, grp: &ParamGroup, lr_scale: f64) -> Result<()> {
    let (c, decoupled) = sgd_params(grp, lr_scale);
    let fast_ok = buf.map_or_else(|| cpu_fast_disjoint(&[p], g), |b| cpu_fast_disjoint(&[p, b], g));
    if fast_ok {
        let kernel = match (decoupled, grp.cautious) {
            (true, true) => sgd_decoupled_cautious_slice,
            (true, false) => sgd_decoupled_slice,
            (false, true) => sgd_coupled_cautious_slice,
            (false, false) => sgd_coupled_slice,
        };
        return g.with_f32_slice(|gs| -> Result<()> {
            match buf {
                Some(b) => b.update_f32(|bs| p.update_f32(|ps| kernel(ps, gs, Some(bs), c)))??,
                None => p.update_f32(|ps| kernel(ps, gs, None, c))?,
            }
            Ok(())
        })?;
    }
    let g = g.to_dtype(DType::F32)?;
    if !p.device().is_cpu() {
        let state: Vec<&Tensor> = buf.filter(|_| c.mu != 0.0).into_iter().collect();
        if p.optimizer_step_(&g, &state, &to_optim_step(c, decoupled, grp.cautious))? {
            return Ok(());
        }
    }
    let d = if !decoupled && c.wd != 0.0 { g.add(&p.mul_scalar(c.wd)?)? } else { g };
    let u = if let Some(b) = buf
        && c.mu != 0.0
    {
        b.mul_scalar_assign(c.mu)?;
        b.add_assign(&d)?;
        if c.nesterov { d.add(&b.mul_scalar(c.mu)?)? } else { b.clone() }
    } else {
        d.clone()
    };
    let (u_eff, scale_t) = if grp.cautious {
        let (mask, scale) = cautious_mask_and_scale_tensor(&u, &d)?;
        (u.mul(&mask)?, Some(scale))
    } else {
        (u, None)
    };
    let decay = if decoupled && c.wd != 0.0 {
        if c.cautious_wd {
            Some(u_eff.mul(p)?.gt_scalar(0.0)?.where_cond(&p.mul_scalar(c.wd)?, &p.zeros_like()?)?)
        } else {
            Some(p.mul_scalar(c.wd)?)
        }
    } else {
        None
    };
    if let Some(scale) = scale_t {
        p.add_assign(&u_eff.mul(&scale.mul_scalar(-c.lr)?)?)?;
    } else {
        p.add_scaled_assign(&u_eff, -c.lr)?;
    }
    if let Some(decay) = decay {
        p.add_scaled_assign(&decay, -1.0)?;
    }
    Ok(())
}

impl Optimizer for Sgd {
    fn kind(&self) -> OptimKind {
        OptimKind::Sgd
    }

    fn groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    fn groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn step(&mut self, grads: &dyn GradSource) -> Result<()> {
        self.step_with_lr_scales(grads, None, true)
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn state_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let mut out = Vec::new();
        for (g, bufs) in self.groups.iter().zip(&self.bufs) {
            let needed = g.base_momentum > 0.0;
            for ((name, p), b) in g.params.iter().zip(bufs) {
                match b {
                    Some(b) => out.push((format!("{name}.momentum_buffer"), b.clone())),
                    None if needed => out.push((
                        format!("{name}.momentum_buffer"),
                        Tensor::zeros_with(p.shape(), DType::F32, p.device())?,
                    )),
                    None => {}
                }
            }
        }
        Ok(out)
    }

    fn to_device(&mut self, device: Device) -> Result<()> {
        for (g, bufs) in self.groups.iter().zip(&self.bufs) {
            for ((_, p), b) in g.params.iter().zip(bufs) {
                p.to_device_(device)?;
                if let Some(b) = b {
                    b.to_device_(device)?;
                }
            }
        }
        Ok(())
    }

    fn load_state(&mut self, step: u64, state: &HashMap<String, Tensor>) -> Result<()> {
        let loaded = collect_state(
            &self.groups,
            state,
            "SGD",
            &["momentum_buffer"],
            |_, p| Some(p.dims()),
            |g| step > 0 && g.base_momentum > 0.0,
        )?;
        self.bufs = self.groups.iter().map(|g| vec![None; g.params.len()]).collect();
        self.ensure_buffers(|g| g.base_momentum > 0.0)?;
        let _g = folo_core::no_grad();
        for (gi, pi, _, t) in loaded {
            let p = &self.groups[gi].params[pi].1;
            let src = t.to_device(p.device())?;
            if let Some(b) = &self.bufs[gi][pi] {
                b.copy_from(&src)?;
            } else {
                let b = Tensor::zeros_with(p.shape(), DType::F32, p.device())?;
                b.copy_from(&src)?;
                self.bufs[gi][pi] = Some(b);
            }
        }
        self.step = step;
        Ok(())
    }
}

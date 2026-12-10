//! AdamW: Adam with decoupled weight decay.

use std::collections::{BTreeMap, HashMap, HashSet};

use folo_core::backend::OptimStep;
use folo_core::{DType, Tensor};

use super::cautious::{adamw_cautious_slice, cautious_mask_and_scale_tensor};
use super::simd::{AdamWParams, adamw_slice};
use super::{
    GradSource, OptimContract, OptimKind, Optimizer, ParamGroup, ParamPlan, apply_group_contract,
    check_grad_shape, collect_f16_shadow_indices, collect_state, cpu_fast_disjoint, for_each_param_planned,
    group_contract, refresh_f16_shadows, step_many_per_param, validate_groups,
};
use crate::{Error, Result};

/// AdamW, docs/MODEL.md §8.2, with per-parameter step counters `t` (preserving exact bias correction across
/// selective freezing) and PyTorch's evaluation order:
/// `p = p · (1 − lr · wd)`, `m = β1·m + (1 − β1)·g`, `v = β2·v + (1 − β2)·g²`,
/// `p = p − (lr / (1 − β1^t)) · m / (sqrt(v) / sqrt(1 − β2^t) + ε)`.
pub struct AdamW {
    groups: Vec<ParamGroup>,
    state: Vec<Vec<(Tensor, Tensor)>>,
    param_steps: Vec<Vec<u64>>,
    loaded_param_steps: Option<(u64, BTreeMap<String, u64>)>,
    plan: ParamPlan,
    step: u64,
}

impl AdamW {
    /// An optimizer over `groups` (no parameter in two groups; all `F32`).
    pub fn new(groups: Vec<ParamGroup>) -> Result<Self> {
        validate_groups(&groups)?;
        let state = zero_state(&groups)?;
        let param_steps = groups.iter().map(|g| vec![0; g.params.len()]).collect();
        let plan = ParamPlan::from_groups(&groups);
        Ok(AdamW { groups, state, param_steps, loaded_param_steps: None, plan, step: 0 })
    }

    /// `(exp_avg, exp_avg_sq)` of a parameter.
    pub fn moments(&self, group: usize, param: usize) -> Option<(&Tensor, &Tensor)> {
        self.state.get(group)?.get(param).map(|(m, v)| (m, v))
    }

    /// Number of updates applied to parameter `(group, param)`.
    pub fn param_step(&self, group: usize, param: usize) -> Option<u64> {
        self.param_steps.get(group)?.get(param).copied()
    }
}

fn params_for(g: &ParamGroup, step_before: u64) -> AdamWParams {
    let t = step_before.saturating_add(1).min(i32::MAX as u64) as i32;
    let (b1, b2) = (g.momentum, g.beta2);
    AdamWParams {
        decay: (g.weight_decay != 0.0).then_some((1.0 - g.lr * g.weight_decay) as f32),
        b1: b1 as f32,
        one_minus_b1: (1.0 - b1) as f32,
        b2: b2 as f32,
        one_minus_b2: (1.0 - b2) as f32,
        step_size: (g.lr / (1.0 - b1.powi(t))) as f32,
        bc2_sqrt: (1.0 - b2.powi(t)).sqrt() as f32,
        eps: g.eps as f32,
    }
}

fn to_optim_step(c: AdamWParams) -> OptimStep {
    OptimStep::AdamW {
        decay: c.decay,
        beta1: c.b1,
        one_minus_beta1: c.one_minus_b1,
        beta2: c.b2,
        one_minus_beta2: c.one_minus_b2,
        step_size: c.step_size,
        bc2_sqrt: c.bc2_sqrt,
        eps: c.eps,
    }
}

fn zero_state(groups: &[ParamGroup]) -> Result<Vec<Vec<(Tensor, Tensor)>>> {
    groups
        .iter()
        .map(|g| {
            g.params
                .iter()
                .map(|(_, p)| {
                    Ok((
                        Tensor::zeros_with(p.shape(), DType::F32, p.device())?,
                        Tensor::zeros_with(p.shape(), DType::F32, p.device())?,
                    ))
                })
                .collect()
        })
        .collect()
}

fn update(p: &Tensor, g: &Tensor, m: &Tensor, v: &Tensor, c: AdamWParams, cautious: bool) -> Result<()> {
    if cpu_fast_disjoint(&[p, m, v], g) {
        let kernel = if cautious { adamw_cautious_slice } else { adamw_slice };
        return g.with_f32_slice(|g| -> Result<()> {
            m.update_f32(|m| v.update_f32(|v| p.update_f32(|p| kernel(p, g, m, v, c))))???;
            Ok(())
        })?;
    }
    let g = g.to_dtype(DType::F32)?;
    if !cautious && !p.device().is_cpu() && p.optimizer_step_(&g, &[m, v], &to_optim_step(c))? {
        return Ok(());
    }
    if let Some(d) = c.decay {
        p.mul_scalar_assign(d)?;
    }
    m.mul_scalar_assign(c.b1)?;
    m.add_scaled_assign(&g, c.one_minus_b1)?;
    v.mul_scalar_assign(c.b2)?;
    v.add_scaled_assign(&g.square()?, c.one_minus_b2)?;
    let u = m.div(&v.sqrt()?.div_scalar(c.bc2_sqrt)?.add_scalar(c.eps)?)?;
    if cautious {
        let (mask, scale) = cautious_mask_and_scale_tensor(&u, &g)?;
        p.add_assign(&u.mul(&mask)?.mul(&scale.mul_scalar(-c.step_size)?)?)?;
    } else {
        p.add_scaled_assign(&u, -c.step_size)?;
    }
    Ok(())
}

impl Optimizer for AdamW {
    fn kind(&self) -> OptimKind {
        OptimKind::AdamW
    }

    fn groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    fn groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn step(&mut self, grads: &dyn GradSource) -> Result<()> {
        self.plan.sync(&self.groups);
        for g in &self.groups {
            for (name, p) in &g.params {
                if let Some(grad) = grads.grad(p) {
                    check_grad_shape("adamw", name, grad, p)?;
                }
            }
        }
        let (groups, state, param_steps, plan) = (&self.groups, &self.state, &self.param_steps, &self.plan);
        let f16_shadows = collect_f16_shadow_indices(groups, grads);
        let done = if groups.iter().any(|g| g.cautious) {
            None
        } else {
            step_many_per_param(
                "adamw",
                groups,
                grads,
                |gi, pi| to_optim_step(params_for(&groups[gi], param_steps[gi][pi])),
                |gi, pi| vec![&state[gi][pi].0, &state[gi][pi].1],
            )?
        };
        if done.as_ref().is_none_or(|d| !d.all_done()) {
            for_each_param_planned(plan, groups, grads, |gi, pi| {
                if done.as_ref().is_some_and(|d| d.is_done(gi, pi)) {
                    return Ok(());
                }
                let grp = &groups[gi];
                let Some(g) = grads.grad(&grp.params[pi].1) else { return Ok(()) };
                let (m, v) = &state[gi][pi];
                update(&grp.params[pi].1, g, m, v, params_for(grp, param_steps[gi][pi]), grp.cautious)
            })?;
        }
        refresh_f16_shadows(groups, &f16_shadows)?;
        for (gi, g) in self.groups.iter().enumerate() {
            for (pi, (_, p)) in g.params.iter().enumerate() {
                if grads.grad(p).is_some() {
                    self.param_steps[gi][pi] += 1;
                }
            }
        }
        self.step += 1;
        Ok(())
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn contract(&self) -> OptimContract {
        let mut c = group_contract(self);
        for (g, steps) in self.groups.iter().zip(&self.param_steps) {
            for ((name, _), &s) in g.params.iter().zip(steps) {
                if s != self.step {
                    c.param_steps.insert(name.clone(), s);
                }
            }
        }
        c
    }

    fn apply_contract(&mut self, c: &OptimContract) -> Result<()> {
        if c.kind == OptimKind::AdamW && !c.param_steps.is_empty() {
            let known: HashSet<&str> =
                self.groups.iter().flat_map(|g| g.params.iter().map(|(n, _)| n.as_str())).collect();
            for (name, &s) in &c.param_steps {
                if !known.contains(name.as_str()) {
                    return Err(Error::Load(format!(
                        "folo.optim: `param_steps` names `{name}`, which is not a parameter of this run"
                    )));
                }
                if s > c.step {
                    return Err(Error::Load(format!(
                        "folo.optim: `param_steps[{name}]` ({s}) exceeds optimizer step ({})",
                        c.step
                    )));
                }
            }
        }
        apply_group_contract(self, c)?;
        self.loaded_param_steps = (!c.param_steps.is_empty()).then(|| (c.step, c.param_steps.clone()));
        Ok(())
    }

    fn reset_param_steps(&mut self, pred: &dyn Fn(&str) -> bool) {
        for (g, steps) in self.groups.iter().zip(&mut self.param_steps) {
            for ((name, _), s) in g.params.iter().zip(steps.iter_mut()) {
                if pred(name) {
                    *s = 0;
                }
            }
        }
    }

    fn state_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let mut out = Vec::new();
        for (g, st) in self.groups.iter().zip(&self.state) {
            for ((name, _), (m, v)) in g.params.iter().zip(st) {
                out.push((format!("{name}.exp_avg"), m.clone()));
                out.push((format!("{name}.exp_avg_sq"), v.clone()));
            }
        }
        Ok(out)
    }

    fn load_state(&mut self, step: u64, state: &HashMap<String, Tensor>) -> Result<()> {
        let overrides = self.loaded_param_steps.take();
        if let Some((expected_step, ref map)) = overrides {
            if expected_step != step {
                return Err(Error::Load(format!(
                    "AdamW state: step ({step}) disagrees with contract step ({expected_step}) for `param_steps`"
                )));
            }
            for (name, &s) in map {
                if s > step {
                    return Err(Error::Load(format!(
                        "AdamW state: `param_steps[{name}]` ({s}) exceeds step ({step})"
                    )));
                }
            }
        }
        let loaded = collect_state(
            &self.groups,
            state,
            "AdamW",
            &["exp_avg", "exp_avg_sq"],
            |_, _| true,
            |_| step > 0,
        )?;
        let fresh = zero_state(&self.groups)?;
        let _g = folo_core::no_grad();
        for (gi, pi, k, t) in loaded {
            let dst = if k == 0 { &fresh[gi][pi].0 } else { &fresh[gi][pi].1 };
            dst.copy_from(&t.to_device(dst.device())?)?;
        }
        self.param_steps = self
            .groups
            .iter()
            .map(|g| {
                g.params
                    .iter()
                    .map(|(n, _)| overrides.as_ref().and_then(|(_, m)| m.get(n).copied()).unwrap_or(step))
                    .collect()
            })
            .collect();
        self.state = fresh;
        self.step = step;
        Ok(())
    }
}

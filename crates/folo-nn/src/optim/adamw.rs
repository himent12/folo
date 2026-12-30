//! AdamW: Adam with decoupled weight decay.

use std::collections::{BTreeMap, HashMap, HashSet};

use folo_core::backend::OptimStep;
use folo_core::{DType, Tensor};

use super::cautious::{adamw_cautious_slice, cautious_mask_and_scale_tensor};
use super::simd::{AdamWParams, adamw_slice};
use super::{
    GradSource, OptimContract, OptimKind, Optimizer, ParamGroup, ParamPlan, apply_group_contract,
    check_grad_shape, collect_state, cpu_fast_disjoint, group_contract, impl_optim_basics,
    refresh_f16_shadows, run_remaining_planned, step_many_resolved, validate_groups,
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
    let z = |p: &Tensor| Tensor::zeros_with(p.shape(), DType::F32, p.device());
    groups.iter().map(|g| g.params.iter().map(|(_, p)| Ok((z(p)?, z(p)?))).collect()).collect()
}

fn check_step_bounds(map: &BTreeMap<String, u64>, step: u64, prefix: &str, label: &str) -> Result<()> {
    for (name, &s) in map {
        if s > step {
            return Err(Error::Load(format!(
                "{prefix}: `param_steps[{name}]` ({s}) exceeds {label} ({step})"
            )));
        }
    }
    Ok(())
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
    impl_optim_basics!(AdamW, groups, step);

    fn step(&mut self, grads: &dyn GradSource) -> Result<()> {
        self.plan.sync(&self.groups);
        let total_params: usize = self.groups.iter().map(|g| g.params.len()).sum();
        let mut group_offsets = Vec::with_capacity(self.groups.len());
        let mut resolved: Vec<Option<&Tensor>> = Vec::with_capacity(total_params);
        let mut f16_shadows = Vec::new();
        let mut cached_f16: Option<(folo_core::Device, bool)> = None;
        for (gi, g) in self.groups.iter().enumerate() {
            group_offsets.push(resolved.len());
            for (pi, (name, p)) in g.params.iter().enumerate() {
                let grad = grads.grad(p);
                if let Some(grad) = grad {
                    check_grad_shape("adamw", name, grad, p)?;
                    let dev = p.device();
                    if !dev.is_cpu() && p.has_f16_cache() {
                        let f16 = match cached_f16 {
                            Some((d, ok)) if d == dev => ok,
                            _ => {
                                let ok = folo_core::backend::computes_f16(dev);
                                cached_f16 = Some((dev, ok));
                                ok
                            }
                        };
                        if f16 {
                            f16_shadows.push((gi, pi));
                        }
                    }
                }
                resolved.push(grad);
            }
        }
        let (groups, state, param_steps, plan) = (&self.groups, &self.state, &self.param_steps, &self.plan);
        let done = if groups.iter().any(|g| g.cautious) {
            None
        } else {
            step_many_resolved(
                "adamw",
                groups,
                |gi, pi| resolved[group_offsets[gi] + pi],
                false,
                |gi, pi| to_optim_step(params_for(&groups[gi], param_steps[gi][pi])),
                |gi, pi, out| {
                    out.push(&state[gi][pi].0);
                    out.push(&state[gi][pi].1);
                },
            )?
        };
        run_remaining_planned(done.as_ref(), plan, groups, grads, |gi, pi| {
            let grp = &groups[gi];
            let Some(g) = resolved[group_offsets[gi] + pi] else { return Ok(()) };
            let (m, v) = &state[gi][pi];
            update(&grp.params[pi].1, g, m, v, params_for(grp, param_steps[gi][pi]), grp.cautious)
        })?;
        for (gi, g) in self.groups.iter().enumerate() {
            let base = group_offsets[gi];
            for pi in 0..g.params.len() {
                if resolved[base + pi].is_some() {
                    self.param_steps[gi][pi] += 1;
                }
            }
        }
        self.step += 1;
        refresh_f16_shadows(&self.groups, &f16_shadows)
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
            for name in c.param_steps.keys() {
                if !known.contains(name.as_str()) {
                    return Err(Error::Load(format!(
                        "folo.optim: `param_steps` names `{name}`, which is not a parameter of this run"
                    )));
                }
            }
            check_step_bounds(&c.param_steps, c.step, "folo.optim", "optimizer step")?;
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
            check_step_bounds(map, step, "AdamW state", "step")?;
        }
        let loaded = collect_state(
            &self.groups,
            state,
            "AdamW",
            &["exp_avg", "exp_avg_sq"],
            |_, p| Some(p.dims()),
            |_| step > 0,
        )?;
        let fresh = zero_state(&self.groups)?;
        let _g = folo_core::no_grad();
        for (gi, pi, k, t) in loaded {
            let dst = if k == 0 { &fresh[gi][pi].0 } else { &fresh[gi][pi].1 };
            dst.copy_from(&t.to_device(dst.device())?)?;
        }
        let ov = overrides.as_ref().map(|(_, m)| m);
        self.param_steps = self
            .groups
            .iter()
            .map(|g| {
                g.params.iter().map(|(n, _)| ov.and_then(|m| m.get(n).copied()).unwrap_or(step)).collect()
            })
            .collect();
        self.state = fresh;
        self.step = step;
        Ok(())
    }
}

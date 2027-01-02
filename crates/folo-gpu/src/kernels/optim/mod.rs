//! Fused in-place optimizer updates (SGD, AdamW, heterogeneous LLRD multi-tensor steps, and high-packing
//! `p = a·p + b·g` EMA updates), single-pass AMP gradient unscaling + finiteness check + scaled L2-norm
//! reduction, and early-exit two-factor scaling.

mod norm;
mod step;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::check_buf;
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::pipeline::{KernelDef, Params, Spec, SpecVal};

pub use norm::{
    NormPartial, norm_partials_len, norm_partials_many, reduce_scaled_norm, reduce_scaled_norm_clip,
    scale_many, unscale_check, unscale_check_and_norm_many, unscale_check_many,
};
pub use step::{
    EMA_MAX_PAIRS, HETERO_ADAMW_MAX_J, HETERO_ADAMW_PER_BC2_MAX_J, HETERO_SGD_MAX_J, ema_update_many,
    ema_update_many_capped, optimizer_step, optimizer_step_many, optimizer_step_many_hetero,
};

/// One tensor of [`optimizer_step_many`]: the arguments of [`optimizer_step`].
#[derive(Clone, Copy, Debug)]
pub struct ManyItem<'a> {
    /// Parameter.
    pub p: &'a wgpu::Buffer,
    /// Gradient.
    pub g: &'a wgpu::Buffer,
    /// First state buffer (momentum, `exp_avg`).
    pub s0: Option<&'a wgpu::Buffer>,
    /// Second state buffer (`exp_avg_sq`).
    pub s1: Option<&'a wgpu::Buffer>,
    /// Elements.
    pub n: usize,
}

/// One tensor of [`optimizer_step_many_hetero`] with its own per-tensor [`OptimUpdate`].
#[derive(Clone, Copy, Debug)]
pub struct ManyHeteroItem<'a> {
    /// Parameter.
    pub p: &'a wgpu::Buffer,
    /// Gradient.
    pub g: &'a wgpu::Buffer,
    /// First state buffer (momentum, `exp_avg`).
    pub s0: Option<&'a wgpu::Buffer>,
    /// Second state buffer (`exp_avg_sq`).
    pub s1: Option<&'a wgpu::Buffer>,
    /// Elements.
    pub n: usize,
    /// Per-parameter update coefficients (allows heterogeneous LLRD `lr`, `decay`, `step_size`, `bc2_sqrt`).
    pub update: OptimUpdate,
}

/// One update, with its hyper-parameters (the formulas are in `optim_update_body` and folo-core's `OptimStep`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OptimUpdate {
    /// SGD; `momentum` is used with a momentum buffer.
    Sgd {
        /// Learning rate.
        lr: f32,
        /// Momentum.
        momentum: f32,
        /// Coupled weight decay (`0` for none).
        weight_decay: f32,
        /// Nesterov momentum.
        nesterov: bool,
    },
    /// Decoupled or Cautious-Decoupled SGD (P3).
    SgdDecoupled {
        /// Learning rate for `u`.
        lr: f32,
        /// Momentum.
        momentum: f32,
        /// Pre-multiplied decoupled decay `lr_unscaled · wd`.
        wd_step: f32,
        /// Nesterov momentum.
        nesterov: bool,
        /// Cautious mask (`u · p > 0`).
        cautious: bool,
    },
    /// Cautious-masked coupled SGD (`same_sign(u, d)` with `n / max(active, 1)` rescaling).
    SgdCautious {
        /// Learning rate.
        lr: f32,
        /// Momentum.
        momentum: f32,
        /// Coupled weight decay (`0` for none).
        weight_decay: f32,
        /// Nesterov momentum.
        nesterov: bool,
    },
    /// Cautious-masked decoupled SGD (`same_sign(u, g)` with `n / max(active, 1)` rescaling and optional `cautious_wd`).
    SgdDecoupledCautious {
        /// Learning rate for `u`.
        lr: f32,
        /// Momentum.
        momentum: f32,
        /// Pre-multiplied decoupled decay `lr_unscaled · wd`.
        wd_step: f32,
        /// Nesterov momentum.
        nesterov: bool,
        /// Cautious decoupled weight decay (`u_m · p > 0`).
        cautious_wd: bool,
    },
    /// AdamW with precomputed bias corrections.
    AdamW {
        /// `1 − lr · wd`, if decayed.
        decay: Option<f32>,
        /// β1.
        beta1: f32,
        /// `1 − β1`.
        one_minus_beta1: f32,
        /// β2.
        beta2: f32,
        /// `1 − β2`.
        one_minus_beta2: f32,
        /// `lr / (1 − β1^t)`.
        step_size: f32,
        /// `sqrt(1 − β2^t)`.
        bc2_sqrt: f32,
        /// ε.
        eps: f32,
    },
    /// `p = a·p + b·g`.
    Axpby {
        /// Weight of `p`.
        a: f32,
        /// Weight of `g`.
        b: f32,
    },
}

/// Maximum tensors per dispatch for uniform multi-tensor kernels ([`optimizer_step_many`], [`norm_partials_many`]).
pub const MANY: usize = 16;

/// Maximum tensors per dispatch for high-packing uniform-parameter multi-tensor kernels
/// (`ema_update_many`, `unscale_check_and_norm_many`, `unscale_check_many`, `scale_many`: 4 header + 2×30 = 64 words).
pub const MAX_PACK: usize = 30;

/// Fixed optimizer/norm kernel definitions for the precompile registry (`kernels::all_defs`).
pub(crate) static DEFS: &[&KernelDef] =
    &[&step::OPTIM, &norm::UNSCALE, &norm::NORM_SCALED_PART, &norm::NORM_SCALED_CLIP];

/// Looks up a per-layout multi-tensor optimizer/norm kernel for the precompile registry (`kernels::find_def`).
pub(crate) fn many_def_for(name: &str, spec: &Spec) -> Option<&'static KernelDef> {
    let j = spec.get_u32("J", 0) as usize;
    match name {
        "optim_many" if (1..=MANY).contains(&j) => {
            let ns = spec.get_u32("NS", 3);
            (ns <= 2).then(|| step::many_def(ns, j))
        }
        "optim_many_hetero" if (1..=HETERO_SGD_MAX_J).contains(&j) => {
            let ns = spec.get_u32("NS", 3);
            (ns <= 2).then(|| step::many_hetero_def(ns, j))
        }
        "optim_cautious_count" if (1..=MANY).contains(&j) => {
            let ns = spec.get_u32("NS", 2);
            (ns <= 1).then(|| step::cautious_def(false, ns, j))
        }
        "optim_cautious_apply" if (1..=MANY).contains(&j) => {
            let ns = spec.get_u32("NS", 2);
            (ns <= 1).then(|| step::cautious_def(true, ns, j))
        }
        "ema_update_many" if (1..=EMA_MAX_PAIRS).contains(&j) => Some(step::ema_def(j)),
        "unscale_check_many" if (1..=MAX_PACK).contains(&j) => Some(norm::unscale_many_def(j)),
        "norm_partials_many" if (1..=MANY).contains(&j) => {
            let op = spec.get_u32("OP", 2);
            (op <= 1).then(|| norm::norm_partials_def(op, j))
        }
        "scale_many" if (1..=MAX_PACK).contains(&j) => Some(norm::scale_many_def(j)),
        "unscale_check_and_norm_many" if (1..=MAX_PACK).contains(&j) => {
            Some(norm::unscale_norm_def(spec.get_bool("WRITE_UNSCALED"), spec.get_bool("HAS_FLAG"), j))
        }
        _ => None,
    }
}

/// Validates recorded kernel-list specs for the new optimizer/norm kernels (`kernels::bounds::precompilable`).
pub(crate) fn precompilable(name: &str, spec: &Spec) -> bool {
    let opt_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), None | Some(SpecVal::Bool(_))));
    let req_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), Some(SpecVal::Bool(_))));
    let u32_in =
        |k: &str, lo: u32, hi: u32| matches!(spec.get(k), Some(SpecVal::U32(v)) if (lo..=hi).contains(&v));
    match name {
        "optim_many_hetero" => {
            if spec.is_f16()
                || spec.is_subgroups()
                || !req_bools(&["VEC4"])
                || !opt_bools(&["PER_BC2", "NESTEROV"])
            {
                return false;
            }
            let Some(SpecVal::U32(mode)) = spec.get("MODE") else { return false };
            let Some(SpecVal::U32(ns)) = spec.get("NS") else { return false };
            let Some(SpecVal::U32(j)) = spec.get("J") else { return false };
            let per_bc2 = spec.get_bool("PER_BC2");
            match mode {
                2 => {
                    let cap = if per_bc2 { HETERO_ADAMW_PER_BC2_MAX_J } else { HETERO_ADAMW_MAX_J } as u32;
                    ns == 2
                        && req_bools(&["PER_BC2"])
                        && spec.get("NESTEROV").is_none()
                        && (1..=cap).contains(&j)
                }
                0 | 4 | 6 => {
                    ns == 0
                        && spec.get("PER_BC2").is_none()
                        && spec.get("NESTEROV").is_none()
                        && (1..=HETERO_SGD_MAX_J as u32).contains(&j)
                }
                1 | 5 | 7 => {
                    ns == 1
                        && spec.get("PER_BC2").is_none()
                        && req_bools(&["NESTEROV"])
                        && (1..=HETERO_SGD_MAX_J as u32).contains(&j)
                }
                _ => false,
            }
        }
        "ema_update_many" => {
            !spec.is_f16()
                && !spec.is_subgroups()
                && opt_bools(&["VEC4"])
                && u32_in("J", 1, EMA_MAX_PAIRS as u32)
        }
        "unscale_check_and_norm_many" => {
            !spec.is_f16()
                && opt_bools(&["WRITE_UNSCALED", "HAS_FLAG", "VEC4"])
                && u32_in("J", 1, MAX_PACK as u32)
        }
        "norm_scaled_part" | "norm_scaled_clip" => !spec.is_f16(),
        _ => false,
    }
}

pub(super) fn storage_slots(ctx: &GpuContext) -> usize {
    crate::backend::ctx_storage_slots(ctx) as usize
}

pub(super) fn vty(vec4: bool) -> &'static str {
    if vec4 { "vec4<f32>" } else { "f32" }
}

pub(super) fn nonfinite_expr(vec4: bool) -> &'static str {
    if vec4 {
        "any((bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))"
    } else {
        "(bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u"
    }
}

pub(super) fn xor_bitcast(vec4: bool, word: u32, expr: &str) -> String {
    if vec4 {
        format!("bitcast<vec4<f32>>(bitcast<vec4<u32>>({expr}) ^ vec4<u32>(pu({word}u)))")
    } else {
        format!("bitcast<f32>(bitcast<u32>({expr}) ^ pu({word}u))")
    }
}

pub(super) fn emit_xs(s: &mut String, j: usize, acc: &str, ty: &str) {
    for t in 0..j {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, {acc}> X{t}: array<{ty}>;", t + 1);
    }
}

pub(super) fn emit_optim_pgs(s: &mut String, j: usize, ns: u32, p_acc: &str, s_acc: &str, ty: &str) -> usize {
    let mut b = 1;
    for t in 0..j {
        let _ = writeln!(
            s,
            "@group(0) @binding({b}) var<storage, {p_acc}> P{t}: array<{ty}>;\n\
             @group(0) @binding({}) var<storage, read> G{t}: array<{ty}>;",
            b + 1
        );
        b += 2;
        for k in 0..ns {
            let _ = writeln!(s, "@group(0) @binding({b}) var<storage, {s_acc}> S{k}_{t}: array<{ty}>;");
            b += 1;
        }
    }
    b
}

/// Emits a balanced compile-time binary search assigning `j = {t}u;` for the largest `t in lo..hi` with `w >= start[t]`.
pub(super) fn emit_bsearch_j(s: &mut String, lo: usize, hi: usize, start_word: &impl Fn(usize) -> usize) {
    if lo + 1 == hi {
        let _ = writeln!(s, "  j = {lo}u;");
        return;
    }
    let mid = lo + (hi - lo) / 2;
    let _ = writeln!(s, "  if (w < pu({}u)) {{", start_word(mid));
    emit_bsearch_j(s, lo, mid, start_word);
    s.push_str("  } else {\n");
    emit_bsearch_j(s, mid, hi, start_word);
    s.push_str("  }\n");
}

/// Emits the `@compute @workgroup_size(wg) fn main(...)` header + `w >= pu(0u)` guard + binary search on `j`.
pub(super) fn emit_packed_main_hdr(
    s: &mut String,
    j: usize,
    wg: u32,
    extra: &str,
    pre_w: &str,
    start_word: &impl Fn(usize) -> usize,
) {
    let _ = write!(
        s,
        "@compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         {pre_w}  let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(0u)) {{ return; }}\n\
         \x20 var j = 0u;\n"
    );
    emit_bsearch_j(s, 0, j, start_word);
}

/// Emits the `packed_params_wg` `switch j` (`start_wg` at `4 + t`, `units` at `34 + t`).
pub(super) fn emit_packed_switch(s: &mut String, j: usize, wg: u32, case_body: impl Fn(usize) -> String) {
    s.push_str("  switch j {\n");
    for t in 0..j {
        let _ = writeln!(
            s,
            "  case {t}u: {{ let i = (w - pu({}u)) * {wg}u + lid; if (i < pu({}u)) {{ {} }} }}",
            4 + t,
            34 + t,
            case_body(t),
        );
    }
    s.push_str("  default: {}\n  }\n");
}

pub(super) fn emit_many_hdr(s: &mut String, j: usize, wg: u32, extra: &str, guard_w: Option<u32>) {
    let guard = guard_w.map_or(String::new(), |u| format!("  if (w >= pu({u}u)) {{ return; }}\n"));
    let _ = write!(
        s,
        "@compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n{guard}  var j = 0u;\n"
    );
    for t in 1..j {
        let _ = writeln!(s, "  if (w >= pu({}u)) {{ j = {t}u; }}", 16 + t);
    }
    let _ = writeln!(s, "  let i = (w - pu(16u + j)) * {wg}u + lid;");
}

pub(super) fn many_switch(
    s: &mut String,
    j: usize,
    wg: u32,
    extra: &str,
    guard_w: bool,
    pre: &str,
    case_body: impl Fn(usize) -> String,
) {
    emit_many_hdr(s, j, wg, extra, guard_w.then_some(2));
    let _ = writeln!(s, "{pre}  switch j {{");
    for t in 0..j {
        let _ = writeln!(s, "  case {t}u: {{ if (i < pu({}u)) {{ {} }} }}", 32 + t, case_body(t));
    }
    s.push_str("  default: {}\n  }\n");
}

pub(super) fn many_params_wg(mut p: Params, ns: &[usize], wg: u64) -> Result<(Params, u64)> {
    let (mut start, mut starts) = (0u64, [0u32; MANY]);
    for (i, &n) in ns.iter().enumerate() {
        starts[i] = u32::try_from(start).map_err(|_| GpuError::Limit("too many elements".into()))?;
        start = start
            .checked_add((n as u64).div_ceil(wg))
            .ok_or_else(|| GpuError::Limit("workgroup count overflow".into()))?;
    }
    p = p.at(16);
    for &s in &starts[..ns.len()] {
        p = p.u(s);
    }
    p = p.at(32);
    for &n in ns {
        p = p.uz(n)?;
    }
    Ok((p, start))
}

/// Packs up to [`MAX_PACK`] tensors into the 64-word `Params` layout:
/// `0 = total_wgs`, `1..4 = (w1, w2, w3)`, `4..4+J = start_wg[t]`, `34..34+J = units[t]`.
pub(super) fn packed_params_wg(w1: u32, w2: u32, w3: u32, units: &[usize], wg: u64) -> Result<(Params, u64)> {
    let (mut start, mut starts) = (0u64, [0u32; MAX_PACK]);
    for (i, &u) in units.iter().enumerate() {
        starts[i] = u32::try_from(start).map_err(|_| GpuError::Limit("too many elements".into()))?;
        start = start
            .checked_add((u as u64).div_ceil(wg))
            .ok_or_else(|| GpuError::Limit("workgroup count overflow".into()))?;
    }
    let total_u32 = u32::try_from(start).map_err(|_| GpuError::Limit("too many elements".into()))?;
    let mut p = Params::new().u(total_u32).u(w1).u(w2).u(w3);
    for &s in &starts[..units.len()] {
        p = p.u(s);
    }
    p = p.at(34);
    for &u in units {
        p = p.uz(u)?;
    }
    Ok((p, start))
}

pub(super) fn max_total_wgs(ctx: &GpuContext) -> u64 {
    let max_wg = ctx.caps().max_workgroups_per_dim as u64;
    if max_wg > 65535 && max_wg < u32::MAX as u64 {
        (u32::MAX as u64 / max_wg) * max_wg
    } else {
        max_wg.saturating_mul(max_wg).min(u32::MAX as u64)
    }
}

pub(super) fn check_optim_bufs(
    p: &wgpu::Buffer,
    g: &wgpu::Buffer,
    s0: Option<&wgpu::Buffer>,
    s1: Option<&wgpu::Buffer>,
    n: usize,
) -> Result<()> {
    for (b, w) in [
        (Some(p), "optimizer param"),
        (Some(g), "optimizer grad"),
        (s0, "optimizer state"),
        (s1, "optimizer state"),
    ] {
        if let Some(b) = b {
            check_buf(b, n, DType::F32, w)?;
        }
    }
    Ok(())
}

pub(super) fn check_f32_xs(xs: &[(&wgpu::Buffer, usize)], what: &str) -> Result<()> {
    xs.iter().try_for_each(|&(x, n)| check_buf(x, n, DType::F32, what))
}

/// Rejects duplicate writable bindings or read/write buffer aliasing across a single multi-buffer kernel call.
pub(super) fn check_no_rw_alias<'a>(
    writes: impl IntoIterator<Item = &'a wgpu::Buffer>,
    reads: impl IntoIterator<Item = &'a wgpu::Buffer>,
    what: &str,
) -> Result<()> {
    let key_of = |b: &wgpu::Buffer| {
        let mut h = DefaultHasher::new();
        b.hash(&mut h);
        h.finish()
    };
    let mut seen: HashMap<u64, Vec<&'a wgpu::Buffer>> = HashMap::new();
    for b in writes {
        let bucket = seen.entry(key_of(b)).or_default();
        if bucket.contains(&b) {
            return Err(shape_err(format!("{what}: duplicate writable buffer binding")));
        }
        bucket.push(b);
    }
    for r in reads {
        if seen.get(&key_of(r)).is_some_and(|bucket| bucket.contains(&r)) {
            return Err(shape_err(format!("{what}: writable buffer aliases a read buffer")));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_partitioned<'a, T: Copy>(
    ctx: &GpuContext,
    items: &[T],
    j_max: usize,
    def_for: impl Fn(usize) -> &'static KernelDef,
    base: &Params,
    len_of: impl Fn(T) -> usize,
    spec_for: impl Fn(usize, bool) -> Spec,
    push_bufs: impl Fn(&[T], &mut Vec<&'a wgpu::Buffer>),
) -> Result<()> {
    let (aligned, unaligned): (Vec<T>, Vec<T>) =
        items.iter().copied().filter(|&x| len_of(x) > 0).partition(|&x| len_of(x).is_multiple_of(4));
    for (vec4, group) in [(true, aligned), (false, unaligned)] {
        let mut bufs = Vec::new();
        for chunk in group.chunks(j_max) {
            let k = ctx.kernel(def_for(chunk.len()), spec_for(chunk.len(), vec4))?;
            let mut units = [0usize; MANY];
            for (u, &x) in units.iter_mut().zip(chunk) {
                *u = if vec4 { len_of(x) / 4 } else { len_of(x) };
            }
            let (p, groups) = many_params_wg(base.clone(), &units[..chunk.len()], 256)?;
            bufs.clear();
            push_bufs(chunk, &mut bufs);
            ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(groups * 256, 256)?)?;
        }
    }
    Ok(())
}

/// Partitions non-empty `items` into 4-aligned (`vec4`) and unaligned groups, yielding workgroup-capped chunks.
pub(super) fn for_each_wg_chunk<T: Copy>(
    ctx: &GpuContext,
    items: &[T],
    j_max: usize,
    len_of: impl Fn(T) -> usize,
    wg_of: impl Fn(bool) -> u32,
    mut f: impl FnMut(&[T], bool, u32, u64) -> Result<()>,
) -> Result<()> {
    let max_wgs = max_total_wgs(ctx);
    let (aligned, unaligned): (Vec<T>, Vec<T>) =
        items.iter().copied().filter(|&x| len_of(x) > 0).partition(|&x| len_of(x).is_multiple_of(4));
    for (vec4, group) in [(true, aligned), (false, unaligned)] {
        let wg = wg_of(vec4);
        let mut start = 0;
        while start < group.len() {
            let (mut end, mut acc_wgs) = (start, 0u64);
            while end < group.len() && (end - start) < j_max {
                let u = if vec4 { len_of(group[end]) / 4 } else { len_of(group[end]) } as u64;
                let wgs = u.div_ceil(wg as u64);
                if end > start && acc_wgs.saturating_add(wgs) > max_wgs {
                    break;
                }
                acc_wgs = acc_wgs.saturating_add(wgs);
                end += 1;
            }
            f(&group[start..end], vec4, wg, acc_wgs)?;
            start = end;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_packed_partitioned<'a, T: Copy>(
    ctx: &GpuContext,
    items: &[T],
    j_max: usize,
    (w1, w2, w3): (u32, u32, u32),
    def_for: impl Fn(usize) -> &'static KernelDef,
    len_of: impl Fn(T) -> usize,
    spec_for: impl Fn(usize, bool) -> Spec,
    push_bufs: impl Fn(&[T], &mut Vec<&'a wgpu::Buffer>),
) -> Result<()> {
    let mut bufs = Vec::new();
    for_each_wg_chunk(
        ctx,
        items,
        j_max,
        &len_of,
        |_| 256,
        |chunk, vec4, wg, _| {
            let k = ctx.kernel(def_for(chunk.len()), spec_for(chunk.len(), vec4))?;
            let mut units = [0usize; MAX_PACK];
            for (u, &x) in units.iter_mut().zip(chunk) {
                *u = if vec4 { len_of(x) / 4 } else { len_of(x) };
            }
            let (p, groups) = packed_params_wg(w1, w2, w3, &units[..chunk.len()], wg as u64)?;
            bufs.clear();
            push_bufs(chunk, &mut bufs);
            ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(groups * wg as u64, wg)?)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::assert_no_const_nonfinite;

    #[test]
    fn optim_precompilable_bounds_and_wgsl_hygiene() {
        let het = |m, ns, j, v4| Spec::new().u32("MODE", m).u32("NS", ns).u32("J", j).bool("VEC4", v4);
        for (name, spec, want) in [
            ("optim_many_hetero", het(2, 2, 14, true).bool("PER_BC2", false), true),
            ("optim_many_hetero", het(2, 2, 11, false).bool("PER_BC2", true), true),
            ("optim_many_hetero", het(2, 2, 12, true).bool("PER_BC2", true), false),
            ("optim_many_hetero", het(2, 2, 15, true).bool("PER_BC2", false), false),
            ("optim_many_hetero", het(5, 1, 15, true).bool("NESTEROV", true), true),
            ("optim_many_hetero", het(2, 2, 4, true), false),
            ("optim_many_hetero", het(0, 0, 4, true).bool("NESTEROV", false), false),
            ("optim_many_hetero", het(0, 1, 4, true), false),
            ("ema_update_many", Spec::new().u32("J", 30).bool("VEC4", true), true),
            ("ema_update_many", Spec::new().u32("J", 31).bool("VEC4", true), false),
            (
                "unscale_check_and_norm_many",
                Spec::new().u32("J", 30).flags(&["WRITE_UNSCALED", "HAS_FLAG", "VEC4"], true).subgroups(true),
                true,
            ),
            ("unscale_check_and_norm_many", Spec::new().u32("J", 0).bool("VEC4", true), false),
            ("norm_scaled_part", Spec::new().subgroups(true), true),
            ("norm_scaled_clip", Spec::new().subgroups(false), true),
            ("norm_scaled_clip", Spec::new().f16(true), false),
        ] {
            assert_eq!(precompilable(name, &spec), want, "{name} {spec:?}");
        }
        // Momentum modes {1, 5, 7} require `NESTEROV`.
        for mode in [1u32, 5, 7] {
            assert!(!precompilable("optim_many_hetero", &het(mode, 1, 4, true)));
            assert!(precompilable("optim_many_hetero", &het(mode, 1, 4, true).bool("NESTEROV", false)));
        }

        // Verify generated WGSL never embeds const-evaluated non-finite bitcasts and keeps all
        // barriers/subgroup ops in workgroup-uniform control flow (only the uniform `w >= pu(0u)` return).
        for sg in [false, true] {
            for vec4 in [false, true] {
                for write_unscaled in [false, true] {
                    for has_flag in [false, true] {
                        let s = Spec::new()
                            .u32("J", 4)
                            .bool("WRITE_UNSCALED", write_unscaled)
                            .bool("HAS_FLAG", has_flag)
                            .bool("VEC4", vec4)
                            .subgroups(sg);
                        let def = many_def_for("unscale_check_and_norm_many", &s).unwrap();
                        if let crate::pipeline::Source::Generated(gen_fn) = def.source {
                            let wgsl = gen_fn(&s);
                            assert_no_const_nonfinite(&wgsl, "unscale_check_and_norm_many");
                            let returns: Vec<_> = wgsl.match_indices("return;").collect();
                            assert_eq!(
                                returns.len(),
                                1,
                                "unscale_check_and_norm_many(sg={sg},v4={vec4}) must have only the uniform w>=pu(0u) return"
                            );
                            let sh_pos = wgsl.find("sh_max[").expect("sh_max reduction");
                            assert!(
                                returns[0].0 < sh_pos,
                                "no early return allowed after reading non-uniform workgroup sh_max"
                            );
                        }
                    }
                }
            }
            for def in [&norm::NORM_SCALED_PART, &norm::NORM_SCALED_CLIP] {
                if let crate::pipeline::Source::Generated(gen_fn) = def.source {
                    assert_no_const_nonfinite(&gen_fn(&Spec::new().subgroups(sg)), def.name);
                }
            }
        }
    }

    #[test]
    fn adamw_kernels_fix_the_direction_before_scaling_it() {
        for vec4 in [false, true] {
            let spec = Spec::new().u32("MODE", 2).u32("NS", 2).u32("J", 3).bool("VEC4", vec4);
            let word = if vec4 { "vec4<u32>" } else { "u32" };
            for (def, per_bc2, directions) in [
                (&step::OPTIM, None, 1),
                (step::many_def(2, 3), None, 3),
                (step::many_hetero_def(2, 3), Some(false), 1),
                (step::many_hetero_def(2, 3), Some(true), 1),
            ] {
                let spec = per_bc2.map_or(spec.clone(), |on| spec.clone().bool("PER_BC2", on));
                let wgsl = crate::pipeline::render(def, &spec);
                let fixed: usize = ["m", "s0"]
                    .iter()
                    .map(|m| wgsl.matches(&format!("bitcast<{word}>({m} / (sqrt(")).count())
                    .sum();
                assert_eq!(
                    [fixed, wgsl.matches(" / (sqrt(").count()],
                    [directions; 2],
                    "{} {spec:?}",
                    def.name
                );
            }
        }
    }
}

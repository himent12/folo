//! Single-tensor, uniform multi-tensor, heterogeneous LLRD multi-tensor, cautious SGD, and high-packing EMA
//! in-place optimizer kernels.

use std::fmt::Write as _;

use super::{
    MANY, MAX_PACK, ManyHeteroItem, ManyItem, OptimUpdate, check_no_rw_alias, check_optim_bufs,
    dispatch_packed_partitioned, dispatch_partitioned, emit_bsearch_j, emit_many_hdr, emit_optim_pgs,
    many_params_wg, many_switch, max_total_wgs, storage_slots, vty, xor_bitcast,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::{LayoutCache, cached_layout, check_buf, push_f, wgsl_tree256_sum};
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Maximum `(ema, src)` tensor pairs fused into one [`ema_update_many`] dispatch (uniform budget: `4 + 2*30 = 64`).
pub const EMA_MAX_PAIRS: usize = MAX_PACK;

/// Maximum tensors per dispatch in heterogeneous LLRD `AdamW` with shared `bc2_sqrt` (`8 + 4*14 = 64` words).
pub const HETERO_ADAMW_MAX_J: usize = 14;

/// Maximum tensors per dispatch in heterogeneous `AdamW` with per-tensor `bc2_sqrt` (`8 + 5*11 = 63` words).
pub const HETERO_ADAMW_PER_BC2_MAX_J: usize = 11;

/// Maximum tensors per dispatch in heterogeneous LLRD `SGD` / `SgdDecoupled` (`4 + 4*15 = 64` words).
pub const HETERO_SGD_MAX_J: usize = 15;

pub(super) static OPTIM: KernelDef = KernelDef::generated(
    "optim",
    &[Access::ReadWrite, Access::Read, Access::ReadWrite, Access::ReadWrite],
    gen_optim_single,
);

pub(super) fn many_def(ns: u32, j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<(u32, usize)> = LayoutCache::new();
    cached_layout(&DEFS, (ns, j), "optim_many defs lock", || {
        let (r, rw) = (Access::Read, Access::ReadWrite);
        let storage =
            (0..j).flat_map(|_| [rw, r].into_iter().chain(std::iter::repeat_n(rw, ns as usize))).collect();
        ("optim_many", storage, gen_optim_many)
    })
}

pub(super) fn many_hetero_def(ns: u32, j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<(u32, usize)> = LayoutCache::new();
    cached_layout(&DEFS, (ns, j), "optim_many_hetero defs lock", || {
        let (r, rw) = (Access::Read, Access::ReadWrite);
        let storage =
            (0..j).flat_map(|_| [rw, r].into_iter().chain(std::iter::repeat_n(rw, ns as usize))).collect();
        ("optim_many_hetero", storage, gen_optim_many_hetero)
    })
}

pub(super) fn cautious_def(apply: bool, ns: u32, j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<(bool, u32, usize)> = LayoutCache::new();
    cached_layout(&DEFS, (apply, ns, j), "optim_cautious defs lock", || {
        let (r, rw) = (Access::Read, Access::ReadWrite);
        let (pa, sa, ta) = if apply { (rw, r, r) } else { (r, rw, rw) };
        let storage = (0..j)
            .flat_map(|_| [pa, r].into_iter().chain(std::iter::repeat_n(sa, ns as usize)))
            .chain([ta])
            .collect();
        if apply {
            ("optim_cautious_apply", storage, |s| gen_optim_cautious(s, true))
        } else {
            ("optim_cautious_count", storage, |s| gen_optim_cautious(s, false))
        }
    })
}

pub(super) fn ema_def(j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<usize> = LayoutCache::new();
    cached_layout(&DEFS, j, "ema_update_many defs lock", || {
        let storage = (0..j).flat_map(|_| [Access::ReadWrite, Access::Read]).collect();
        ("ema_update_many", storage, gen_ema_update_many)
    })
}

/// The `AdamW` direction `m / (sqrt(v) / bc2 + eps)`, fixed as one value before the step size scales it.
///
/// WGSL lets a driver compute `-step * (m / d)` as `(-step * m) / d`, which rounds differently. NVIDIA's Vulkan
/// driver uses both for one pipeline and can switch between submissions while any process creates or drops a GPU
/// device, so equal training steps gave different last bits. Word `zero` is a parameter that is always 0, which the
/// compiler cannot know, so it cannot move a multiplication across the XOR.
fn adamw_direction(vec4: bool, zero: u32, m: &str, v: &str, bc2: &str, eps: &str) -> String {
    xor_bitcast(vec4, zero, &format!("{m} / (sqrt({v}) / {bc2} + V({eps}))"))
}

fn optim_update_body(mode: u32, s0: &str, s1: &str, vec4: bool) -> String {
    match mode {
        0 => "var d = g; if (FLAG) { d = g + pf(3u) * p; } p = p + (-pf(1u)) * d;".into(),
        1 => format!(
            "var d = g; if (FLAG) {{ d = g + pf(3u) * p; }} let mu = pf(2u); let b = mu * {s0}[i] + d; {s0}[i] = b; if (NESTEROV) {{ d = d + mu * b; }} else {{ d = b; }} p = p + (-pf(1u)) * d;"
        ),
        2 => format!(
            "if (FLAG) {{ p = p * pf(1u); }} let m = pf(2u) * {s0}[i] + pf(3u) * g; let v = pf(4u) * {s1}[i] + pf(5u) * (g * g); {s0}[i] = m; {s1}[i] = v; p = p + (-pf(6u)) * {};",
            adamw_direction(vec4, 9, "m", "v", "pf(7u)", "pf(8u)")
        ),
        4..=7 => {
            let (mom, dir) = (mode % 2 == 1, if mode % 2 == 1 { "u" } else { "g" });
            let m = if mom {
                format!(
                    "let mu = pf(2u); let b = mu * {s0}[i] + g; {s0}[i] = b; var u = b; if (NESTEROV) {{ u = g + mu * b; }} "
                )
            } else {
                String::new()
            };
            let dec = if mode >= 6 {
                format!("select(V(0.0), pf(3u) * p, {dir} * p > V(0.0))")
            } else {
                "pf(3u) * p".into()
            };
            format!("{m}var decay = V(0.0); if (FLAG) {{ decay = {dec}; }} p = p - pf(1u) * {dir} - decay;")
        }
        _ => "p = p * pf(1u) + g * pf(2u);".into(),
    }
}

fn gen_optim_single(spec: &Spec) -> String {
    format!(
        "alias V = {};\n\
         @group(0) @binding(1) var<storage, read_write> PARAM: array<V>;\n\
         @group(0) @binding(2) var<storage, read> G: array<V>;\n\
         @group(0) @binding(3) var<storage, read_write> S0: array<V>;\n\
         @group(0) @binding(4) var<storage, read_write> S1: array<V>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let g = G[i]; var p = PARAM[i]; {} PARAM[i] = p;\n}}\n",
        vty(spec.get_bool("VEC4")),
        optim_update_body(spec.get_u32("MODE", 0), "S0", "S1", spec.get_bool("VEC4")),
    )
}

fn gen_optim_many(spec: &Spec) -> String {
    let (j, ns, mode) = (spec.get_u32("J", 1) as usize, spec.get_u32("NS", 0), spec.get_u32("MODE", 0));
    let mut s = format!("alias V = {};\n", vty(spec.get_bool("VEC4")));
    emit_optim_pgs(&mut s, j, ns, "read_write", "read_write", "V");
    many_switch(&mut s, j, 256, "", false, "", |t| {
        format!(
            "let g = G{t}[i]; var p = P{t}[i]; {} P{t}[i] = p;",
            optim_update_body(mode, &format!("S0_{t}"), &format!("S1_{t}"), spec.get_bool("VEC4"))
        )
    });
    s.push_str("}\n");
    s
}

fn gen_optim_many_hetero(spec: &Spec) -> String {
    let (j, ns, mode, per_bc2) = (
        spec.get_u32("J", 1) as usize,
        spec.get_u32("NS", 0),
        spec.get_u32("MODE", 2),
        spec.get_bool("PER_BC2"),
    );
    let (base_off, stride) = match (mode, per_bc2) {
        (2, false) => (8usize, 4usize),
        (2, true) => (8, 5),
        _ => (4, 4),
    };
    let mut s = format!("alias V = {};\n", vty(spec.get_bool("VEC4")));
    emit_optim_pgs(&mut s, j, ns, "read_write", "read_write", "V");
    s.push_str(
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(0u)) { return; }\n\
         \x20 var j = 0u;\n",
    );
    emit_bsearch_j(&mut s, 0, j, &|t| base_off + t * stride);
    s.push_str("  var i = 0u;\n  var in_b = false;\n  var p = V(0.0);\n  var g = V(0.0);\n");
    if ns >= 1 {
        s.push_str("  var s0 = V(0.0);\n");
    }
    if ns >= 2 {
        s.push_str("  var s1 = V(0.0);\n");
    }
    if mode == 2 {
        s.push_str("  var dec = 1.0;\n  var step_sz = 0.0;\n");
        if per_bc2 {
            s.push_str("  var bc2 = 1.0;\n");
        }
    } else {
        s.push_str("  var lr = 0.0;\n  var wd = 0.0;\n");
    }
    s.push_str("  switch j {\n");
    for t in 0..j {
        let off = base_off + t * stride;
        let load_s = match ns {
            0 => String::new(),
            1 => format!(" s0 = S0_{t}[i];"),
            _ => format!(" s0 = S0_{t}[i]; s1 = S1_{t}[i];"),
        };
        let load_u = if mode == 2 {
            if per_bc2 {
                format!(" dec = pf({}u); step_sz = pf({}u); bc2 = pf({}u);", off + 2, off + 3, off + 4)
            } else {
                format!(" dec = pf({}u); step_sz = pf({}u);", off + 2, off + 3)
            }
        } else {
            format!(" lr = pf({}u); wd = pf({}u);", off + 2, off + 3)
        };
        let _ = writeln!(
            s,
            "  case {t}u: {{ i = (w - pu({off}u)) * 256u + lid; in_b = i < pu({}u); \
             if (in_b) {{ p = P{t}[i]; g = G{t}[i];{load_s}{load_u} }} }}",
            off + 1,
        );
    }
    s.push_str("  default: {}\n  }\n  if (!in_b) { return; }\n");
    match mode {
        2 => {
            let bc2 = if per_bc2 { "bc2" } else { "pf(6u)" };
            let _ = writeln!(
                s,
                "  if (dec != 1.0) {{ p = p * dec; }}\n\
                 \x20 s0 = pf(1u) * s0 + pf(2u) * g;\n\
                 \x20 s1 = pf(3u) * s1 + pf(4u) * (g * g);\n\
                 \x20 p = p + (-step_sz) * {};",
                adamw_direction(spec.get_bool("VEC4"), 7, "s0", "s1", bc2, "pf(5u)"),
            );
        }
        0 => {
            s.push_str("  var d = g; if (wd != 0.0) { d = g + wd * p; }\n  p = p + (-lr) * d;\n");
        }
        1 => {
            s.push_str(
                "  var d = g; if (wd != 0.0) { d = g + wd * p; }\n\
                 \x20 let mu = pf(1u); let b = mu * s0 + d; s0 = b;\n\
                 \x20 if (NESTEROV) { d = d + mu * b; } else { d = b; }\n\
                 \x20 p = p + (-lr) * d;\n",
            );
        }
        4..=7 => {
            let (mom, dir) = (mode % 2 == 1, if mode % 2 == 1 { "u" } else { "g" });
            if mom {
                s.push_str(
                    "  let mu = pf(1u); let b = mu * s0 + g; s0 = b;\n\
                     \x20 var u = b; if (NESTEROV) { u = g + mu * b; }\n",
                );
            }
            let dec = if mode >= 6 {
                format!("select(V(0.0), wd * p, {dir} * p > V(0.0))")
            } else {
                "wd * p".into()
            };
            let _ = writeln!(
                s,
                "  var decay = V(0.0); if (wd != 0.0) {{ decay = {dec}; }}\n\
                 \x20 p = p - lr * {dir} - decay;"
            );
        }
        _ => unreachable!("invalid optim_many_hetero mode {mode}"),
    }
    s.push_str("  switch j {\n");
    for t in 0..j {
        let store_s = match ns {
            0 => String::new(),
            1 => format!(" S0_{t}[i] = s0;"),
            _ => format!(" S0_{t}[i] = s0; S1_{t}[i] = s1;"),
        };
        let _ = writeln!(s, "  case {t}u: {{ P{t}[i] = p;{store_s} }}");
    }
    s.push_str("  default: {}\n  }\n}\n");
    s
}

fn gen_ema_update_many(spec: &Spec) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let mut s = format!("alias V = {};\n", vty(spec.get_bool("VEC4")));
    emit_optim_pgs(&mut s, j, 0, "read_write", "read_write", "V");
    s.push_str(
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(0u)) { return; }\n\
         \x20 var j = 0u;\n",
    );
    emit_bsearch_j(&mut s, 0, j, &|t| 4 + t);
    s.push_str("  switch j {\n");
    for t in 0..j {
        let _ = writeln!(
            s,
            "  case {t}u: {{ let i = (w - pu({}u)) * 256u + lid; \
             if (i < pu({}u)) {{ P{t}[i] = P{t}[i] * pf(1u) + G{t}[i] * pf(2u); }} }}",
            4 + t,
            34 + t,
        );
    }
    s.push_str("  default: {}\n  }\n}\n");
    s
}

fn gen_optim_cautious(spec: &Spec, apply: bool) -> String {
    let (j, ns, decoupled) =
        (spec.get_u32("J", 1) as usize, spec.get_u32("NS", 0), spec.get_bool("DECOUPLED"));
    let (p_acc, s_acc) = if apply { ("read_write", "read") } else { ("read", "read_write") };
    let mut s = String::new();
    let b = emit_optim_pgs(&mut s, j, ns.min(1), p_acc, s_acc, "f32");
    let _ = writeln!(
        s,
        "@group(0) @binding({b}) var<storage, {}> ACTIVE: array<{}>;\n{}",
        if apply { "read" } else { "read_write" },
        if apply { "u32" } else { "atomic<u32>" },
        if apply {
            "fn mask_nan_safe(o: f32, agree: bool, nan: f32) -> f32 { let nf = (bitcast<u32>(o) & 0x7f800000u) == 0x7f800000u; return select(select(0.0, nan, nf), o, agree); }"
        } else {
            "var<workgroup> red_u: array<u32, 256>;"
        }
    );
    emit_many_hdr(&mut s, j, 256, "", Some(0));
    s.push_str(if apply {
        "  let n = pu(32u + j); if (i >= n) { return; }\n\
         \x20 let neg_lr = (f32(n) / f32(max(ACTIVE[pu(4u) + j], 1u))) * (-pf(1u));\n  switch j {\n"
    } else {
        "  var agree_u = 0u;\n  if (i < pu(32u + j)) {\n    switch j {\n"
    });
    let g_ref = if decoupled { "g" } else { "d" };
    let sign_eq = format!("(u > 0.0 && {g_ref} > 0.0) || (u < 0.0 && {g_ref} < 0.0)");
    for t in 0..j {
        let p_ref = if apply { "p".into() } else { format!("P{t}[i]") };
        let d_stmt = if decoupled {
            String::new()
        } else {
            format!("var d = g; if (FLAG) {{ d = g + pf(3u) * {p_ref}; }} ")
        };
        let body = if apply {
            let u_expr = if ns == 1 {
                format!("let b = S0_{t}[i]; let u = select(b, {g_ref} + pf(2u) * b, NESTEROV);")
            } else {
                format!("let u = {g_ref};")
            };
            let upd = if decoupled {
                format!(
                    "var decay = 0.0; if (FLAG) {{ if (!CAUTIOUS_WD || u_m * p > 0.0) {{ decay = pf(3u) * p; }} }} p = p + u_m * neg_lr; if (FLAG) {{ p = p + (-decay); }} P{t}[i] = p;"
                )
            } else {
                format!("P{t}[i] = p + u_m * neg_lr;")
            };
            format!(
                "let g = G{t}[i]; var p = P{t}[i]; {d_stmt}{u_expr} let u_m = mask_nan_safe(u, {sign_eq}, pf(5u)); {upd}"
            )
        } else if ns == 1 {
            format!(
                "let g = G{t}[i]; {d_stmt}let mu = pf(2u); let b = mu * S0_{t}[i] + {g_ref}; S0_{t}[i] = b; let u = select(b, {g_ref} + mu * b, NESTEROV); agree_u = select(0u, 1u, {sign_eq});"
            )
        } else {
            format!("let g = G{t}[i]; {d_stmt}agree_u = select(0u, 1u, {g_ref} > 0.0 || {g_ref} < 0.0);")
        };
        let _ = writeln!(s, "  case {t}u: {{ {body} }}");
    }
    s.push_str(&if apply {
        "  default: {}\n  }\n}\n".into()
    } else {
        format!(
            "    default: {{}}\n    }}\n  }}\n  red_u[lid] = agree_u;\n{}\
             \x20 if (lid == 0u && red_u[0] != 0u) {{ atomicAdd(&ACTIVE[pu(4u) + j], red_u[0]); }}\n}}\n",
            wgsl_tree256_sum("red_u"),
        )
    });
    s
}

/// High-packing multi-tensor EMA / `axpby` update: `ema = ema * decay + src * weight` in place, batching up
/// to `EMA_MAX_PAIRS.min(max_storage_buffers / 2)` pairs per dispatch (`<= 4` on 8-buffer WebGPU adapters).
pub fn ema_update_many(
    ctx: &GpuContext,
    pairs: &[(&wgpu::Buffer, &wgpu::Buffer, usize)],
    decay: f32,
    weight: f32,
) -> Result<()> {
    ema_update_many_capped(ctx, pairs, decay, weight, EMA_MAX_PAIRS)
}

/// Like [`ema_update_many`] with an explicit upper bound `max_pairs` on pairs per dispatch
/// (still clamped to `EMA_MAX_PAIRS.min(max_storage_buffers / 2)`).
pub fn ema_update_many_capped(
    ctx: &GpuContext,
    pairs: &[(&wgpu::Buffer, &wgpu::Buffer, usize)],
    decay: f32,
    weight: f32,
    max_pairs: usize,
) -> Result<()> {
    for &(ema, src, n) in pairs {
        check_buf(ema, n, DType::F32, "ema_update_many ema")?;
        check_buf(src, n, DType::F32, "ema_update_many src")?;
    }
    check_no_rw_alias(
        pairs.iter().filter(|p| p.2 > 0).map(|p| p.0),
        pairs.iter().filter(|p| p.2 > 0).map(|p| p.1),
        "ema_update_many",
    )?;
    let j_max = max_pairs.min(EMA_MAX_PAIRS).min(storage_slots(ctx) / 2);
    if j_max < 2 {
        let u = OptimUpdate::Axpby { a: decay, b: weight };
        return pairs.iter().try_for_each(|&(ema, src, n)| optimizer_step(ctx, &u, ema, src, None, None, n));
    }
    dispatch_packed_partitioned(
        ctx,
        pairs,
        j_max,
        (decay.to_bits(), weight.to_bits(), 0),
        ema_def,
        |x| x.2,
        |j, v4| Spec::new().u32("J", j as u32).bool("VEC4", v4),
        |chunk, bufs| {
            for &(ema, src, _) in chunk {
                bufs.push(ema);
                bufs.push(src);
            }
        },
    )
}

/// [`optimizer_step`] for many tensors with the same update: one dispatch per [`MANY`] tensors
/// (or up to [`EMA_MAX_PAIRS`] pairs for [`OptimUpdate::Axpby`]).
pub fn optimizer_step_many(ctx: &GpuContext, u: &OptimUpdate, items: &[ManyItem<'_>]) -> Result<()> {
    let Some(first) = items.first() else { return Ok(()) };
    let ns = usize::from(first.s0.is_some()) + usize::from(first.s1.is_some());
    if items.iter().any(|it| {
        usize::from(it.s0.is_some()) + usize::from(it.s1.is_some()) != ns
            || (it.s1.is_some() && it.s0.is_none())
    }) {
        return Err(shape_err("optimizer_step_many: tensors with different state buffers"));
    }
    if let OptimUpdate::Axpby { a, b } = *u {
        shape_error_if!(ns != 0, "optimizer_step_many: Axpby accepts no state buffers");
        let pairs: Vec<_> = items.iter().map(|it| (it.p, it.g, it.n)).collect();
        return ema_update_many(ctx, &pairs, a, b);
    }
    if matches!(u, OptimUpdate::SgdCautious { .. } | OptimUpdate::SgdDecoupledCautious { .. }) {
        return optimizer_step_cautious_many(ctx, u, items, ns);
    }
    let j_max = MANY.min(storage_slots(ctx) / (2 + ns));
    if j_max < 2 {
        return items.iter().try_for_each(|it| optimizer_step(ctx, u, it.p, it.g, it.s0, it.s1, it.n));
    }
    for it in items {
        check_optim_bufs(it.p, it.g, it.s0, it.s1, it.n)?;
    }
    let (mode, flag, nesterov, base) = update_params(u, ns > 0, 0)?;
    shape_error_if!(mode == 2 && ns != 2, "optimizer_step: AdamW needs exp_avg and exp_avg_sq");
    dispatch_partitioned(
        ctx,
        items,
        j_max,
        |j| many_def(ns as u32, j),
        &base,
        |it| it.n,
        |j, v4| {
            Spec::new()
                .u32("MODE", mode)
                .bool("FLAG", flag)
                .bool("NESTEROV", nesterov)
                .bool("VEC4", v4)
                .u32("J", j as u32)
                .u32("NS", ns as u32)
        },
        |chunk, bufs| {
            chunk.iter().for_each(|it| bufs.extend([it.p, it.g].into_iter().chain(it.s0).chain(it.s1)))
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeteroFamily {
    AdamW { b1: u32, ob1: u32, b2: u32, ob2: u32, eps: u32 },
    Sgd { mode: u32, nesterov: bool, ns: usize, mu: u32 },
    Exact(usize),
}

fn exact_update_bits(u: &OptimUpdate) -> (u8, [u32; 8], bool, bool) {
    match *u {
        OptimUpdate::Sgd { lr, momentum, weight_decay, nesterov } => {
            (0, [lr.to_bits(), momentum.to_bits(), weight_decay.to_bits(), 0, 0, 0, 0, 0], nesterov, false)
        }
        OptimUpdate::SgdDecoupled { lr, momentum, wd_step, nesterov, cautious } => {
            (1, [lr.to_bits(), momentum.to_bits(), wd_step.to_bits(), 0, 0, 0, 0, 0], nesterov, cautious)
        }
        OptimUpdate::SgdCautious { lr, momentum, weight_decay, nesterov } => {
            (2, [lr.to_bits(), momentum.to_bits(), weight_decay.to_bits(), 0, 0, 0, 0, 0], nesterov, false)
        }
        OptimUpdate::SgdDecoupledCautious { lr, momentum, wd_step, nesterov, cautious_wd } => {
            (3, [lr.to_bits(), momentum.to_bits(), wd_step.to_bits(), 0, 0, 0, 0, 0], nesterov, cautious_wd)
        }
        OptimUpdate::AdamW {
            decay,
            beta1,
            one_minus_beta1,
            beta2,
            one_minus_beta2,
            step_size,
            bc2_sqrt,
            eps,
        } => (
            4,
            [
                decay.map_or(0, f32::to_bits),
                beta1.to_bits(),
                one_minus_beta1.to_bits(),
                beta2.to_bits(),
                one_minus_beta2.to_bits(),
                step_size.to_bits(),
                bc2_sqrt.to_bits(),
                eps.to_bits(),
            ],
            decay.is_some(),
            false,
        ),
        OptimUpdate::Axpby { a, b } => (5, [a.to_bits(), b.to_bits(), 0, 0, 0, 0, 0, 0], false, false),
    }
}

fn family_of(u: &OptimUpdate, ns: usize) -> Result<HeteroFamily> {
    match *u {
        OptimUpdate::AdamW { beta1, one_minus_beta1, beta2, one_minus_beta2, eps, .. } => {
            shape_error_if!(ns != 2, "optimizer_step_many_hetero: AdamW needs exp_avg and exp_avg_sq");
            Ok(HeteroFamily::AdamW {
                b1: beta1.to_bits(),
                ob1: one_minus_beta1.to_bits(),
                b2: beta2.to_bits(),
                ob2: one_minus_beta2.to_bits(),
                eps: eps.to_bits(),
            })
        }
        OptimUpdate::Sgd { momentum, nesterov, .. } => {
            shape_error_if!(ns > 1, "optimizer_step_many_hetero: SGD accepts at most one state buffer");
            Ok(HeteroFamily::Sgd {
                mode: u32::from(ns > 0),
                nesterov: ns > 0 && nesterov,
                ns,
                mu: momentum.to_bits(),
            })
        }
        OptimUpdate::SgdDecoupled { momentum, nesterov, cautious, .. } => {
            shape_error_if!(ns > 1, "optimizer_step_many_hetero: SGD accepts at most one state buffer");
            Ok(HeteroFamily::Sgd {
                mode: if cautious { 6 } else { 4 } + u32::from(ns > 0),
                nesterov: ns > 0 && nesterov,
                ns,
                mu: momentum.to_bits(),
            })
        }
        OptimUpdate::Axpby { .. } => {
            shape_error_if!(ns != 0, "optimizer_step_many_hetero: Axpby accepts no state buffers");
            Ok(HeteroFamily::Exact(ns))
        }
        OptimUpdate::SgdCautious { .. } | OptimUpdate::SgdDecoupledCautious { .. } => {
            shape_error_if!(
                ns > 1,
                "optimizer_step_many_hetero: cautious SGD accepts at most one state buffer"
            );
            Ok(HeteroFamily::Exact(ns))
        }
    }
}

/// Multi-tensor optimizer step packing heterogeneous per-parameter hyperparameters (`lr`, `decay`,
/// `step_size`, `bc2_sqrt`) from different LLRD parameter groups into shared GPU dispatches.
///
/// Respects the adapter's `max_storage_buffers` limit (falling back to `<= 2` tensors per dispatch for
/// `AdamW` / momentum `SGD` and `<= 4` for stateless `SGD` on 8-buffer WebGPU adapters, or single-tensor
/// `optimizer_step` below that).
pub fn optimizer_step_many_hetero(ctx: &GpuContext, items: &[ManyHeteroItem<'_>]) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let mut families = Vec::with_capacity(items.len());
    for it in items {
        shape_error_if!(it.s1.is_some() && it.s0.is_none(), "optimizer_step_many_hetero: s1 set without s0");
        let ns = usize::from(it.s0.is_some()) + usize::from(it.s1.is_some());
        families.push(family_of(&it.update, ns)?);
        check_optim_bufs(it.p, it.g, it.s0, it.s1, it.n)?;
    }
    check_no_rw_alias(
        items.iter().filter(|it| it.n > 0).flat_map(|it| std::iter::once(it.p).chain(it.s0).chain(it.s1)),
        items.iter().filter(|it| it.n > 0).map(|it| it.g),
        "optimizer_step_many_hetero",
    )?;

    type ExactUpdateBits = (u8, [u32; 8], bool, bool);
    struct HeteroBucket<'a> {
        fam: HeteroFamily,
        exact: Option<ExactUpdateBits>,
        items: Vec<ManyHeteroItem<'a>>,
    }

    let mut buckets: Vec<HeteroBucket<'_>> = Vec::new();
    for (&it, fam) in items.iter().zip(families) {
        if it.n == 0 {
            continue;
        }
        let exact = matches!(fam, HeteroFamily::Exact(_)).then(|| exact_update_bits(&it.update));
        if let Some(b) = buckets.iter_mut().find(|b| b.fam == fam && b.exact == exact) {
            b.items.push(it);
        } else {
            buckets.push(HeteroBucket { fam, exact, items: vec![it] });
        }
    }

    for HeteroBucket { fam, items: bucket, .. } in buckets {
        let first_bits = exact_update_bits(&bucket[0].update);
        if matches!(fam, HeteroFamily::Exact(_))
            || bucket.iter().all(|it| exact_update_bits(&it.update) == first_bits)
        {
            let plain: Vec<ManyItem<'_>> = bucket
                .iter()
                .map(|it| ManyItem { p: it.p, g: it.g, s0: it.s0, s1: it.s1, n: it.n })
                .collect();
            optimizer_step_many(ctx, &bucket[0].update, &plain)?;
            continue;
        }
        match fam {
            HeteroFamily::AdamW { b1, ob1, b2, ob2, eps } => {
                dispatch_hetero_adamw(ctx, &bucket, (b1, ob1, b2, ob2, eps))?;
            }
            HeteroFamily::Sgd { mode, nesterov, ns, mu } => {
                dispatch_hetero_sgd(ctx, &bucket, mode, nesterov, ns, mu)?;
            }
            HeteroFamily::Exact(_) => unreachable!(),
        }
    }
    Ok(())
}

fn dispatch_hetero_adamw(
    ctx: &GpuContext,
    items: &[ManyHeteroItem<'_>],
    (b1, ob1, b2, ob2, eps): (u32, u32, u32, u32, u32),
) -> Result<()> {
    let bc2_of = |it: &ManyHeteroItem<'_>| match it.update {
        OptimUpdate::AdamW { bc2_sqrt, .. } => bc2_sqrt,
        _ => unreachable!(),
    };
    let first_bc2 = bc2_of(&items[0]);
    let per_bc2 = !items.iter().all(|it| bc2_of(it).to_bits() == first_bc2.to_bits());
    let cap = if per_bc2 { HETERO_ADAMW_PER_BC2_MAX_J } else { HETERO_ADAMW_MAX_J };
    let j_max = cap.min(storage_slots(ctx) / 4);
    if j_max < 2 {
        return items
            .iter()
            .try_for_each(|it| optimizer_step(ctx, &it.update, it.p, it.g, it.s0, it.s1, it.n));
    }
    let max_wgs = max_total_wgs(ctx);
    let (aligned, unaligned): (Vec<_>, Vec<_>) = items.iter().copied().partition(|it| it.n.is_multiple_of(4));
    let mut bufs = Vec::with_capacity(j_max * 4);
    for (vec4, group) in [(true, aligned), (false, unaligned)] {
        let mut start = 0;
        while start < group.len() {
            let (mut end, mut acc_wgs) = (start, 0u64);
            while end < group.len() && (end - start) < j_max {
                let u = (if vec4 { group[end].n / 4 } else { group[end].n }) as u64;
                let wgs = u.div_ceil(256);
                if end > start && acc_wgs.saturating_add(wgs) > max_wgs {
                    break;
                }
                acc_wgs = acc_wgs.saturating_add(wgs);
                end += 1;
            }
            let chunk = &group[start..end];
            let total_wgs =
                u32::try_from(acc_wgs).map_err(|_| GpuError::Limit("too many elements".into()))?;
            let shared_bc2 = if per_bc2 { 0.0 } else { first_bc2 };
            let mut p = Params::new().u(total_wgs).u(b1).u(ob1).u(b2).u(ob2).u(eps).f(shared_bc2).u(0);
            let mut wg_off = 0u64;
            bufs.clear();
            for it in chunk {
                let (decay, step_size, bc2) = match it.update {
                    OptimUpdate::AdamW { decay, step_size, bc2_sqrt, .. } => {
                        (decay.unwrap_or(1.0), step_size, bc2_sqrt)
                    }
                    _ => unreachable!(),
                };
                let units = if vec4 { it.n / 4 } else { it.n };
                let wg_u32 =
                    u32::try_from(wg_off).map_err(|_| GpuError::Limit("too many elements".into()))?;
                p = p.u(wg_u32).uz(units)?.f(decay).f(step_size);
                if per_bc2 {
                    p = p.f(bc2);
                }
                wg_off += (units as u64).div_ceil(256);
                bufs.extend([it.p, it.g, it.s0.expect("s0"), it.s1.expect("s1")]);
            }
            let spec = Spec::new()
                .u32("MODE", 2)
                .u32("NS", 2)
                .u32("J", chunk.len() as u32)
                .bool("PER_BC2", per_bc2)
                .bool("VEC4", vec4);
            let k = ctx.kernel(many_hetero_def(2, chunk.len()), spec)?;
            ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(acc_wgs * 256, 256)?)?;
            start = end;
        }
    }
    Ok(())
}

fn dispatch_hetero_sgd(
    ctx: &GpuContext,
    items: &[ManyHeteroItem<'_>],
    mode: u32,
    nesterov: bool,
    ns: usize,
    mu: u32,
) -> Result<()> {
    let j_max = HETERO_SGD_MAX_J.min(storage_slots(ctx) / (2 + ns));
    if j_max < 2 {
        return items
            .iter()
            .try_for_each(|it| optimizer_step(ctx, &it.update, it.p, it.g, it.s0, it.s1, it.n));
    }
    let max_wgs = max_total_wgs(ctx);
    let (aligned, unaligned): (Vec<_>, Vec<_>) = items.iter().copied().partition(|it| it.n.is_multiple_of(4));
    let mut bufs = Vec::with_capacity(j_max * (2 + ns));
    for (vec4, group) in [(true, aligned), (false, unaligned)] {
        let mut start = 0;
        while start < group.len() {
            let (mut end, mut acc_wgs) = (start, 0u64);
            while end < group.len() && (end - start) < j_max {
                let u = (if vec4 { group[end].n / 4 } else { group[end].n }) as u64;
                let wgs = u.div_ceil(256);
                if end > start && acc_wgs.saturating_add(wgs) > max_wgs {
                    break;
                }
                acc_wgs = acc_wgs.saturating_add(wgs);
                end += 1;
            }
            let chunk = &group[start..end];
            let total_wgs =
                u32::try_from(acc_wgs).map_err(|_| GpuError::Limit("too many elements".into()))?;
            let mut p = Params::new().u(total_wgs).u(mu).u(0).u(0);
            let mut wg_off = 0u64;
            bufs.clear();
            for it in chunk {
                let (lr, wd) = match it.update {
                    OptimUpdate::Sgd { lr, weight_decay, .. } => (lr, weight_decay),
                    OptimUpdate::SgdDecoupled { lr, wd_step, .. } => (lr, wd_step),
                    _ => unreachable!(),
                };
                let units = if vec4 { it.n / 4 } else { it.n };
                let wg_u32 =
                    u32::try_from(wg_off).map_err(|_| GpuError::Limit("too many elements".into()))?;
                p = p.u(wg_u32).uz(units)?.f(lr).f(wd);
                wg_off += (units as u64).div_ceil(256);
                bufs.extend([it.p, it.g].into_iter().chain(it.s0));
            }
            let mut spec = Spec::new()
                .u32("MODE", mode)
                .u32("NS", ns as u32)
                .u32("J", chunk.len() as u32)
                .bool("VEC4", vec4);
            if ns > 0 {
                spec = spec.bool("NESTEROV", nesterov);
            }
            let k = ctx.kernel(many_hetero_def(ns as u32, chunk.len()), spec)?;
            ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(acc_wgs * 256, 256)?)?;
            start = end;
        }
    }
    Ok(())
}

fn optimizer_step_cautious_many(
    ctx: &GpuContext,
    u: &OptimUpdate,
    items: &[ManyItem<'_>],
    ns: usize,
) -> Result<()> {
    shape_error_if!(ns > 1, "optimizer_step_many: cautious SGD accepts at most one state buffer");
    for it in items {
        check_optim_bufs(it.p, it.g, it.s0, it.s1, it.n)?;
    }
    let live: Vec<&ManyItem<'_>> = items.iter().filter(|it| it.n > 0).collect();
    if live.is_empty() {
        return Ok(());
    }
    let (decoupled, lr, mu, wd, nesterov, cautious_wd) = match *u {
        OptimUpdate::SgdCautious { lr, momentum, weight_decay, nesterov } => {
            (false, lr, momentum, weight_decay, nesterov, false)
        }
        OptimUpdate::SgdDecoupledCautious { lr, momentum, wd_step, nesterov, cautious_wd } => {
            (true, lr, momentum, wd_step, nesterov, cautious_wd)
        }
        _ => unreachable!(),
    };
    let flag = wd != 0.0;
    let j_max = MANY.min(storage_slots(ctx).saturating_sub(1) / (2 + ns)).max(1);
    let active = ctx.alloc(DType::F32.bytes(live.len()))?;
    ctx.clear(active.raw(), (live.len() * 4) as u64);
    let mut bufs = Vec::with_capacity((2 + ns) * j_max + 1);
    for (ci, chunk) in live.chunks(j_max).enumerate() {
        let j = chunk.len();
        let mut ns_arr = [0usize; MANY];
        let mut wgs_u64 = 0u64;
        bufs.clear();
        for (i, it) in chunk.iter().enumerate() {
            ns_arr[i] = it.n;
            wgs_u64 += (it.n as u64).div_ceil(256);
            bufs.extend([it.p, it.g].into_iter().chain(it.s0));
        }
        bufs.push(active.raw());
        let wgs_u32 = u32::try_from(wgs_u64).map_err(|_| GpuError::Limit("too many elements".into()))?;
        let base = push_f(Params::new().u(wgs_u32), &[lr, mu, wd]).uz(ci * j_max)?.f(f32::NAN);
        let (p, wgs) = many_params_wg(base, &ns_arr[..j], 256)?;
        let grid = ctx.grid_1d(wgs * 256, 256)?;
        let common = Spec::new()
            .u32("J", j as u32)
            .u32("NS", ns as u32)
            .bool("DECOUPLED", decoupled)
            .bool("FLAG", flag);
        let count = common.clone().bool("NESTEROV", nesterov);
        let k_cnt = ctx.kernel(cautious_def(false, ns as u32, j), count)?;
        ctx.dispatch(&k_cnt, &bufs, &p, grid)?;
        let apply = common.bool("CAUTIOUS_WD", cautious_wd).bool("NESTEROV", nesterov);
        let k_app = ctx.kernel(cautious_def(true, ns as u32, j), apply)?;
        ctx.dispatch(&k_app, &bufs, &p, grid)?;
    }
    Ok(())
}

fn update_params(u: &OptimUpdate, momentum_buffer: bool, word0: usize) -> Result<(u32, bool, bool, Params)> {
    let p0 = Params::new().uz(word0)?;
    Ok(match *u {
        OptimUpdate::Sgd { lr, momentum, weight_decay, nesterov } => {
            (u32::from(momentum_buffer), weight_decay != 0.0, nesterov, p0.f(lr).f(momentum).f(weight_decay))
        }
        OptimUpdate::SgdDecoupled { lr, momentum, wd_step, nesterov, cautious } => (
            if cautious { 6 } else { 4 } + u32::from(momentum_buffer),
            wd_step != 0.0,
            nesterov,
            p0.f(lr).f(momentum).f(wd_step),
        ),
        OptimUpdate::AdamW {
            decay,
            beta1: b1,
            one_minus_beta1: ob1,
            beta2: b2,
            one_minus_beta2: ob2,
            step_size: ss,
            bc2_sqrt: bc2,
            eps,
        } => (2, decay.is_some(), false, push_f(p0, &[decay.unwrap_or(1.0), b1, ob1, b2, ob2, ss, bc2, eps])),
        OptimUpdate::Axpby { a, b } => (3, false, false, p0.f(a).f(b)),
        OptimUpdate::SgdCautious { .. } | OptimUpdate::SgdDecoupledCautious { .. } => {
            unreachable!("handled by optimizer_step_cautious_many")
        }
    })
}

/// Applies `u` to the `n` f32 elements of `p` with gradient `g` and required state buffers `s0`/`s1`.
pub fn optimizer_step(
    ctx: &GpuContext,
    u: &OptimUpdate,
    p: &wgpu::Buffer,
    g: &wgpu::Buffer,
    s0: Option<&wgpu::Buffer>,
    s1: Option<&wgpu::Buffer>,
    n: usize,
) -> Result<()> {
    check_optim_bufs(p, g, s0, s1, n)?;
    if n == 0 {
        return Ok(());
    }
    if matches!(u, OptimUpdate::SgdCautious { .. } | OptimUpdate::SgdDecoupledCautious { .. }) {
        return optimizer_step_cautious_many(
            ctx,
            u,
            &[ManyItem { p, g, s0, s1, n }],
            usize::from(s0.is_some()) + usize::from(s1.is_some()),
        );
    }
    let vec4 = n.is_multiple_of(4);
    let units = if vec4 { n / 4 } else { n };
    let (mode, flag, nesterov, p_) = update_params(u, s0.is_some(), units)?;
    shape_error_if!(
        mode == 2 && (s0.is_none() || s1.is_none()),
        "optimizer_step: AdamW needs exp_avg and exp_avg_sq"
    );
    let k = ctx.kernel(
        &OPTIM,
        Spec::new().u32("MODE", mode).bool("FLAG", flag).bool("NESTEROV", nesterov).bool("VEC4", vec4),
    )?;
    ctx.dispatch(
        &k,
        &[p, g, s0.unwrap_or(ctx.dummy()), s1.unwrap_or(ctx.dummy())],
        &p_,
        ctx.grid_1d(units as u64, 256)?,
    )
}

//! Fused in-place optimizer updates (SGD, AdamW, and `p = a·p + b·g` for EMAs), gradient unscaling,
//! multi-tensor norm partials, and two-factor scaling.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use super::{check_buf, use_subgroups};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

static OPTIM: KernelDef = KernelDef {
    name: "optim",
    storage: &[Access::ReadWrite, Access::Read, Access::ReadWrite, Access::ReadWrite],
    source: Source::Generated(|s| {
        format!("alias V = {};\n{}", vty(s.get_bool("VEC4")), include_str!("../shaders/optim.wgsl"))
    }),
};
static UNSCALE: KernelDef = KernelDef {
    name: "unscale_check",
    storage: &[Access::ReadWrite, Access::ReadWrite],
    source: Source::Generated(gen_unscale),
};

fn vty(vec4: bool) -> &'static str {
    if vec4 { "vec4<f32>" } else { "f32" }
}

fn nonfinite_expr(vec4: bool) -> &'static str {
    if vec4 {
        "any((bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))"
    } else {
        "(bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u"
    }
}

fn gen_unscale(spec: &Spec) -> String {
    let (vec4, sg) = (spec.get_bool("VEC4"), spec.is_subgroups());
    let (ty, nf) = (vty(vec4), nonfinite_expr(vec4));
    let (extra, body) = if sg {
        (
            ", @builtin(subgroup_invocation_id) lane: u32",
            format!(
                "  var bad = false;\n  if (i < pu(0u)) {{ let v = X[i] * pf(1u); X[i] = v; bad = {nf}; }}\n  if (subgroupAny(bad) && lane == 0u) {{ atomicOr(&FLAG[0], 1u); }}\n"
            ),
        )
    } else {
        (
            "",
            format!(
                "  if (i >= pu(0u)) {{ return; }}\n  let v = X[i] * pf(1u); X[i] = v;\n  if ({nf}) {{ atomicOr(&FLAG[0], 1u); }}\n"
            ),
        )
    };
    format!(
        "@group(0) @binding(1) var<storage, read_write> X: array<{ty}>;\n\
         @group(0) @binding(2) var<storage, read_write> FLAG: array<atomic<u32>>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u);\n{body}}}\n"
    )
}

/// Loss scaler unscale and overflow check: `x *= factor` in place, setting `flag[0] |= 1` if any value is non-finite.
pub fn unscale_check(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    n: usize,
    factor: f32,
    flag: &wgpu::Buffer,
) -> Result<()> {
    check_buf(x, n, DType::F32, "unscale_check input")?;
    check_buf(flag, 1, DType::F32, "unscale_check flag")?;
    if n == 0 {
        return Ok(());
    }
    let vec4 = n.is_multiple_of(4);
    let units = if vec4 { n / 4 } else { n };
    let k = ctx.kernel(&UNSCALE, Spec::new().bool("VEC4", vec4).subgroups(use_subgroups(ctx)))?;
    ctx.dispatch(&k, &[x, flag], &Params::new().uz(units)?.f(factor), ctx.grid_1d(units as u64, 256)?)
}

/// Tensors one multi-tensor dispatch updates ([`optimizer_step_many`], [`unscale_check_many`]).
pub const MANY: usize = 16;

fn many_def(kind: u32, j: usize) -> &'static KernelDef {
    static DEFS: OnceLock<Mutex<HashMap<(u32, usize), &'static KernelDef>>> = OnceLock::new();
    let mut defs = DEFS.get_or_init(Default::default).lock().expect("many defs lock");
    defs.entry((kind, j)).or_insert_with(|| {
        let (r, rw) = (Access::Read, Access::ReadWrite);
        let rep = |a, n| std::iter::repeat_n(a, n);
        let (storage, name, source): (Vec<Access>, &'static str, fn(&Spec) -> String) = match kind {
            3 => (vec![rw; j + 1], "unscale_check_many", gen_unscale_many),
            4 => (rep(r, j).chain([rw]).collect(), "norm_partials_many", gen_norm_partials_many),
            5 => (rep(r, j).chain([r, rw]).collect(), "norm_partials_many", gen_norm_partials_many),
            6 => (rep(rw, j).chain([r, r]).collect(), "scale_many", gen_scale_many),
            7 | 8 => {
                let ns = (kind - 7) as usize;
                (
                    (0..j).flat_map(|_| [r, r].into_iter().chain(rep(rw, ns))).chain([rw]).collect(),
                    "optim_cautious_count",
                    gen_optim_cautious_count,
                )
            }
            9 | 10 => {
                let ns = (kind - 9) as usize;
                (
                    (0..j).flat_map(|_| [rw, r].into_iter().chain(rep(r, ns))).chain([r]).collect(),
                    "optim_cautious_apply",
                    gen_optim_cautious_apply,
                )
            }
            ns => (
                (0..j).flat_map(|_| [rw, r].into_iter().chain(rep(rw, ns as usize))).collect(),
                "optim_many",
                gen_optim_many,
            ),
        };
        Box::leak(Box::new(KernelDef {
            name,
            storage: Box::leak(storage.into_boxed_slice()),
            source: Source::Generated(source),
        }))
    })
}

/// The multi-tensor kernel recorded as `name` with `spec` (for the precompile registry, `kernels::find_def`).
pub(crate) fn many_def_for(name: &str, spec: &Spec) -> Option<&'static KernelDef> {
    let j = spec.get_u32("J", 0) as usize;
    if !(1..=MANY).contains(&j) {
        return None;
    }
    let kind = match name {
        "optim_many" => Some(spec.get_u32("NS", 3)).filter(|&ns| ns <= 2)?,
        "optim_cautious_count" => 7 + Some(spec.get_u32("NS", 2)).filter(|&ns| ns <= 1)?,
        "optim_cautious_apply" => 9 + Some(spec.get_u32("NS", 2)).filter(|&ns| ns <= 1)?,
        "unscale_check_many" => 3,
        "norm_partials_many" => 4 + spec.get_u32("OP", 0).min(1),
        "scale_many" => 6,
        _ => return None,
    };
    Some(many_def(kind, j))
}

fn many_params_wg(mut p: Params, ns: &[usize], wg: u64) -> Result<(Params, u64)> {
    let (mut start, mut starts) = (0u64, [0u32; MANY]);
    for (i, &n) in ns.iter().enumerate() {
        starts[i] = u32::try_from(start).map_err(|_| GpuError::Limit("too many elements".into()))?;
        start += (n as u64).div_ceil(wg);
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

fn emit_xs(s: &mut String, j: usize, acc: &str, ty: &str) {
    for t in 0..j {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, {acc}> X{t}: array<{ty}>;", t + 1);
    }
}

fn many_switch(
    s: &mut String,
    j: usize,
    wg: u32,
    extra: &str,
    guard_w: bool,
    pre: &str,
    case_body: impl Fn(usize) -> String,
) {
    let guard = if guard_w { "  if (w >= pu(2u)) { return; }\n" } else { "" };
    let _ = write!(
        s,
        "@compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n{guard}  var j = 0u;\n"
    );
    for t in 1..j {
        let _ = writeln!(s, "  if (w >= pu({}u)) {{ j = {t}u; }}", 16 + t);
    }
    let _ = writeln!(s, "  let i = (w - pu(16u + j)) * {wg}u + lid;\n{pre}  switch j {{");
    for t in 0..j {
        let _ = writeln!(s, "  case {t}u: {{ if (i < pu({}u)) {{ {} }} }}", 32 + t, case_body(t));
    }
    s.push_str("  default: {}\n  }\n");
}

fn gen_optim_many(spec: &Spec) -> String {
    let (j, ns, mode) = (spec.get_u32("J", 1) as usize, spec.get_u32("NS", 0), spec.get_u32("MODE", 0));
    let mut s = format!("alias V = {};\n", vty(spec.get_bool("VEC4")));
    let mut b = 1;
    for t in 0..j {
        let _ = writeln!(
            s,
            "@group(0) @binding({b}) var<storage, read_write> P{t}: array<V>;\n@group(0) @binding({}) var<storage, read> G{t}: array<V>;",
            b + 1
        );
        b += 2;
        for k in 0..ns {
            let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> S{k}_{t}: array<V>;");
            b += 1;
        }
    }
    let body: String = match mode {
        0 => "var d = g; if (FLAG) { d = g + pf(3u) * p; } p = p + (-pf(1u)) * d;".into(),
        1 => "var d = g; if (FLAG) { d = g + pf(3u) * p; } let mu = pf(2u); let b = mu * S0_T[i] + d; S0_T[i] = b; if (NESTEROV) { d = d + mu * b; } else { d = b; } p = p + (-pf(1u)) * d;".into(),
        2 => "if (FLAG) { p = p * pf(1u); } let m = pf(2u) * S0_T[i] + pf(3u) * g; let v = pf(4u) * S1_T[i] + pf(5u) * (g * g); S0_T[i] = m; S1_T[i] = v; p = p + (-pf(6u)) * (m / (sqrt(v) / pf(7u) + V(pf(8u))));".into(),
        4..=7 => {
            let (mom, dir) = (mode % 2 == 1, if mode % 2 == 1 { "u" } else { "g" });
            let m = if mom { "let mu = pf(2u); let b = mu * S0_T[i] + g; S0_T[i] = b; var u = b; if (NESTEROV) { u = g + mu * b; } " } else { "" };
            let dec = if mode >= 6 { format!("select(V(0.0), pf(3u) * p, {dir} * p > V(0.0))") } else { "pf(3u) * p".into() };
            format!("{m}var decay = V(0.0); if (FLAG) {{ decay = {dec}; }} p = p - pf(1u) * {dir} - decay;")
        }
        _ => "p = p * pf(1u) + g * pf(2u);".into(),
    };
    many_switch(&mut s, j, 256, "", false, "", |t| {
        format!(
            "let g = G{t}[i]; var p = P{t}[i]; {} P{t}[i] = p;",
            body.replace("S0_T", &format!("S0_{t}")).replace("S1_T", &format!("S1_{t}"))
        )
    });
    s.push_str("}\n");
    s
}

fn gen_optim_cautious_count(spec: &Spec) -> String {
    let (j, ns, decoupled) =
        (spec.get_u32("J", 1) as usize, spec.get_u32("NS", 0), spec.get_bool("DECOUPLED"));
    let mut s = String::new();
    let mut b = 1;
    for t in 0..j {
        let _ = writeln!(
            s,
            "@group(0) @binding({b}) var<storage, read> P{t}: array<f32>;\n@group(0) @binding({}) var<storage, read> G{t}: array<f32>;",
            b + 1
        );
        b += 2;
        if ns == 1 {
            let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> S0_{t}: array<f32>;");
            b += 1;
        }
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({b}) var<storage, read_write> ACTIVE: array<atomic<u32>>;\n\
         var<workgroup> red_u: array<u32, 256>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x; if (w >= pu(0u)) {{ return; }}\n\
         \x20 var j = 0u;"
    );
    for t in 1..j {
        let _ = writeln!(s, "  if (w >= pu({}u)) {{ j = {t}u; }}", 16 + t);
    }
    s.push_str(
        "  let i = (w - pu(16u + j)) * 256u + lid; var agree_u = 0u;\n\
         \x20 if (i < pu(32u + j)) {\n\
         \x20   switch j {\n",
    );
    for t in 0..j {
        let body = if decoupled {
            if ns == 1 {
                format!(
                    "let g = G{t}[i]; let mu = pf(2u); let b = mu * S0_{t}[i] + g; S0_{t}[i] = b; let u = select(b, g + mu * b, NESTEROV); agree_u = select(0u, 1u, (u > 0.0 && g > 0.0) || (u < 0.0 && g < 0.0));"
                )
            } else {
                format!("let g = G{t}[i]; agree_u = select(0u, 1u, g > 0.0 || g < 0.0);")
            }
        } else if ns == 1 {
            format!(
                "let g = G{t}[i]; var d = g; if (FLAG) {{ d = g + pf(3u) * P{t}[i]; }} let mu = pf(2u); let b = mu * S0_{t}[i] + d; S0_{t}[i] = b; let u = select(b, d + mu * b, NESTEROV); agree_u = select(0u, 1u, (u > 0.0 && d > 0.0) || (u < 0.0 && d < 0.0));"
            )
        } else {
            format!(
                "let g = G{t}[i]; var d = g; if (FLAG) {{ d = g + pf(3u) * P{t}[i]; }} agree_u = select(0u, 1u, d > 0.0 || d < 0.0);"
            )
        };
        let _ = writeln!(s, "    case {t}u: {{ {body} }}");
    }
    s.push_str(
        "    default: {}\n    }\n  }\n\
         \x20 red_u[lid] = agree_u;\n\
         \x20 workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) { if (lid < h) { red_u[lid] += red_u[lid + h]; } workgroupBarrier(); }\n\
         \x20 if (lid == 0u && red_u[0] != 0u) { atomicAdd(&ACTIVE[pu(4u) + j], red_u[0]); }\n\
         }\n",
    );
    s
}

fn gen_optim_cautious_apply(spec: &Spec) -> String {
    let (j, ns, decoupled) =
        (spec.get_u32("J", 1) as usize, spec.get_u32("NS", 0), spec.get_bool("DECOUPLED"));
    let mut s = String::new();
    let mut b = 1;
    for t in 0..j {
        let _ = writeln!(
            s,
            "@group(0) @binding({b}) var<storage, read_write> P{t}: array<f32>;\n@group(0) @binding({}) var<storage, read> G{t}: array<f32>;",
            b + 1
        );
        b += 2;
        if ns == 1 {
            let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> S0_{t}: array<f32>;");
            b += 1;
        }
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({b}) var<storage, read> ACTIVE: array<u32>;\n\
         fn mask_nan_safe(o: f32, agree: bool, nan: f32) -> f32 {{ let nf = (bitcast<u32>(o) & 0x7f800000u) == 0x7f800000u; return select(select(0.0, nan, nf), o, agree); }}\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x; if (w >= pu(0u)) {{ return; }}\n\
         \x20 var j = 0u;"
    );
    for t in 1..j {
        let _ = writeln!(s, "  if (w >= pu({}u)) {{ j = {t}u; }}", 16 + t);
    }
    s.push_str(
        "  let i = (w - pu(16u + j)) * 256u + lid; let n = pu(32u + j); if (i >= n) { return; }\n\
         \x20 let neg_lr = (f32(n) / f32(max(ACTIVE[pu(4u) + j], 1u))) * (-pf(1u));\n\
         \x20 switch j {\n",
    );
    for t in 0..j {
        let body = if decoupled {
            let u_expr = if ns == 1 {
                format!("let b = S0_{t}[i]; let u = select(b, g + pf(2u) * b, NESTEROV);")
            } else {
                "let u = g;".into()
            };
            format!(
                "let g = G{t}[i]; var p = P{t}[i]; {u_expr} let u_m = mask_nan_safe(u, (u > 0.0 && g > 0.0) || (u < 0.0 && g < 0.0), pf(5u)); var decay = 0.0; if (FLAG) {{ if (!CAUTIOUS_WD || u_m * p > 0.0) {{ decay = pf(3u) * p; }} }} p = p + u_m * neg_lr; if (FLAG) {{ p = p + (-decay); }} P{t}[i] = p;"
            )
        } else {
            let u_expr = if ns == 1 {
                format!("let b = S0_{t}[i]; let u = select(b, d + pf(2u) * b, NESTEROV);")
            } else {
                "let u = d;".into()
            };
            format!(
                "let g = G{t}[i]; var p = P{t}[i]; var d = g; if (FLAG) {{ d = g + pf(3u) * p; }} {u_expr} let u_m = mask_nan_safe(u, (u > 0.0 && d > 0.0) || (u < 0.0 && d < 0.0), pf(5u)); P{t}[i] = p + u_m * neg_lr;"
            )
        };
        let _ = writeln!(s, "  case {t}u: {{ {body} }}");
    }
    s.push_str("  default: {}\n  }\n}\n");
    s
}

fn gen_unscale_many(spec: &Spec) -> String {
    let (j, sg, vec4) = (spec.get_u32("J", 1) as usize, spec.is_subgroups(), spec.get_bool("VEC4"));
    let nf = nonfinite_expr(vec4);
    let mut s = String::new();
    emit_xs(&mut s, j, "read_write", vty(vec4));
    let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> FLAG: array<atomic<u32>>;", j + 1);
    let (extra, pre) =
        if sg { (", @builtin(subgroup_invocation_id) lane: u32", "  var bad = false;\n") } else { ("", "") };
    let chk = if sg { format!("bad = {nf};") } else { format!("if ({nf}) {{ atomicOr(&FLAG[0], 1u); }}") };
    many_switch(&mut s, j, 256, extra, false, pre, |t| {
        format!("let v = X{t}[i] * pf(1u); X{t}[i] = v; {chk}")
    });
    if sg {
        s.push_str("  if (subgroupAny(bad) && lane == 0u) { atomicOr(&FLAG[0], 1u); }\n");
    }
    s.push_str("}\n");
    s
}

fn gen_norm_partials_many(spec: &Spec) -> String {
    let (j, sq, sg, vec4) = (
        spec.get_u32("J", 1) as usize,
        spec.get_u32("OP", 0) == 1,
        spec.is_subgroups(),
        spec.get_bool("VEC4"),
    );
    let wg = if vec4 { 64u32 } else { 256u32 };
    let red_len = if sg { wg / 32 } else { wg };
    let mut s = String::new();
    emit_xs(&mut s, j, "read", vty(vec4));
    let mut b = j + 1;
    if sq {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> H: array<f32>;");
        b += 1;
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({b}) var<storage, read_write> PART: array<f32>;\n\
         fn nmax(a: f32, b: f32) -> f32 {{ if ((bitcast<u32>(a) & 0x7fffffffu) > 0x7f800000u) {{ return a; }} if ((bitcast<u32>(b) & 0x7fffffffu) > 0x7f800000u) {{ return b; }} return max(a, b); }}\n\
         var<workgroup> red: array<f32, {red_len}>;"
    );
    let extra =
        if sg { ", @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let term = match (vec4, sq) {
        (true, true) => {
            "let h0 = H[0]; let s = bitcast<vec4<f32>>(bitcast<vec4<u32>>(x * h0) ^ vec4<u32>(pu(0u))); let t = s * h0; let q = t * t; v = (q.x + q.y) + (q.z + q.w);"
        }
        (true, false) => "let a = abs(x); v = nmax(nmax(a.x, a.y), nmax(a.z, a.w));",
        (false, true) => {
            "let h0 = H[0]; let s = bitcast<f32>(bitcast<u32>(x * h0) ^ pu(0u)); let t = s * h0; v = t * t;"
        }
        (false, false) => "v = abs(x);",
    };
    many_switch(&mut s, j, wg, extra, true, "  var v = 0.0;\n", |t| format!("let x = X{t}[i]; {term}"));
    if sg {
        let sg_red = if sq {
            "  let r = subgroupAdd(v);\n"
        } else {
            "  let nan_v = (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; let mask = subgroupBallot(nan_v).x;\n\
             \x20 let r = select(subgroupMax(select(v, 0.0, nan_v)), subgroupShuffle(v, select(0u, firstTrailingBit(mask), mask != 0u)), mask != 0u);\n"
        };
        let merge = match (sq, vec4) {
            (true, true) => "red[0] + red[1]",
            (true, false) => {
                "((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]))"
            }
            (false, true) => "nmax(red[0], red[1])",
            (false, false) => {
                "nmax(nmax(nmax(red[0], red[1]), nmax(red[2], red[3])), nmax(nmax(red[4], red[5]), nmax(red[6], red[7])))"
            }
        };
        let _ = writeln!(
            s,
            "{sg_red}  if (lane == 0u) {{ red[min(sgid, {}u)] = r; }}\n  workgroupBarrier();\n  if (lid == 0u) {{ PART[pu(1u) + w] = {merge}; }}\n}}",
            red_len - 1
        );
    } else {
        let op = if sq { "red[lid] + red[lid + s]" } else { "nmax(red[lid], red[lid + s])" };
        let _ = writeln!(
            s,
            "  red[lid] = v; workgroupBarrier();\n  for (var s = {}u; s > 0u; s >>= 1u) {{ if (lid < s) {{ red[lid] = {op}; }} workgroupBarrier(); }}\n  if (lid == 0u) {{ PART[pu(1u) + w] = red[0]; }}\n}}",
            wg / 2
        );
    }
    s
}

fn gen_scale_many(spec: &Spec) -> String {
    let (j, vec4) = (spec.get_u32("J", 1) as usize, spec.get_bool("VEC4"));
    let mut s = String::new();
    emit_xs(&mut s, j, "read_write", vty(vec4));
    let _ = writeln!(
        s,
        "@group(0) @binding({}) var<storage, read> F1: array<f32>;\n@group(0) @binding({}) var<storage, read> F2: array<f32>;",
        j + 1,
        j + 2
    );
    let mul = if vec4 {
        "let y = bitcast<vec4<f32>>(bitcast<vec4<u32>>(X_T[i] * F1[0]) ^ vec4<u32>(pu(0u))); X_T[i] = y * F2[0];"
    } else {
        "let y = bitcast<f32>(bitcast<u32>(X_T[i] * F1[0]) ^ pu(0u)); X_T[i] = y * F2[0];"
    };
    many_switch(&mut s, j, 256, "", false, "", |t| mul.replace("X_T", &format!("X{t}")));
    s.push_str("}\n");
    s
}

fn dispatch_partitioned<'a, T: Copy>(
    ctx: &GpuContext,
    items: &[T],
    (j_max, kind): (usize, u32),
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
            let k = ctx.kernel(many_def(kind, chunk.len()), spec_for(chunk.len(), vec4))?;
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

fn check_optim_bufs(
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

/// [`optimizer_step`] for many tensors with the same update: one dispatch per [`MANY`] tensors.
pub fn optimizer_step_many(ctx: &GpuContext, u: &OptimUpdate, items: &[ManyItem<'_>]) -> Result<()> {
    let Some(first) = items.first() else { return Ok(()) };
    let ns = usize::from(first.s0.is_some()) + usize::from(first.s1.is_some());
    if items.iter().any(|it| {
        usize::from(it.s0.is_some()) + usize::from(it.s1.is_some()) != ns
            || (it.s1.is_some() && it.s0.is_none())
    }) {
        return Err(shape_err("optimizer_step_many: tensors with different state buffers"));
    }
    if matches!(u, OptimUpdate::SgdCautious { .. } | OptimUpdate::SgdDecoupledCautious { .. }) {
        return optimizer_step_cautious_many(ctx, u, items, ns);
    }
    let j_max = MANY.min(ctx.caps().max_storage_buffers as usize / (2 + ns));
    if j_max < 2 {
        return items.iter().try_for_each(|it| optimizer_step(ctx, u, it.p, it.g, it.s0, it.s1, it.n));
    }
    for it in items {
        check_optim_bufs(it.p, it.g, it.s0, it.s1, it.n)?;
    }
    let (mode, flag, nesterov, base) = update_params(u, ns > 0, 0)?;
    if mode == 2 && ns != 2 {
        return Err(shape_err("optimizer_step: AdamW needs exp_avg and exp_avg_sq"));
    }
    dispatch_partitioned(
        ctx,
        items,
        (j_max, ns as u32),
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

fn optimizer_step_cautious_many(
    ctx: &GpuContext,
    u: &OptimUpdate,
    items: &[ManyItem<'_>],
    ns: usize,
) -> Result<()> {
    if ns > 1 {
        return Err(shape_err("optimizer_step_many: cautious SGD accepts at most one state buffer"));
    }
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
    let j_max = MANY.min((ctx.caps().max_storage_buffers as usize).saturating_sub(1) / (2 + ns)).max(1);
    let active = ctx.alloc(DType::F32.bytes(live.len()))?;
    ctx.clear(active.raw(), (live.len() * 4) as u64);
    for (ci, chunk) in live.chunks(j_max).enumerate() {
        let j = chunk.len();
        let off = ci * j_max;
        let ns_vec: Vec<usize> = chunk.iter().map(|it| it.n).collect();
        let total_wgs: u64 = ns_vec.iter().map(|&n| (n as u64).div_ceil(256)).sum();
        let wgs_u32 = u32::try_from(total_wgs).map_err(|_| GpuError::Limit("too many elements".into()))?;
        let (p, wgs) =
            many_params_wg(Params::new().u(wgs_u32).f(lr).f(mu).f(wd).uz(off)?.f(f32::NAN), &ns_vec, 256)?;
        debug_assert_eq!(wgs, total_wgs);
        let grid = ctx.grid_1d(wgs * 256, 256)?;
        let mut bufs = Vec::with_capacity((2 + ns) * j + 1);
        for it in chunk {
            bufs.extend([it.p, it.g].into_iter().chain(it.s0));
        }
        bufs.push(active.raw());
        let sp_cnt = Spec::new()
            .u32("J", j as u32)
            .u32("NS", ns as u32)
            .bool("DECOUPLED", decoupled)
            .bool("FLAG", flag)
            .bool("NESTEROV", nesterov);
        let k_cnt = ctx.kernel(many_def(7 + ns as u32, j), sp_cnt)?;
        ctx.dispatch(&k_cnt, &bufs, &p, grid)?;
        let sp_app = Spec::new()
            .u32("J", j as u32)
            .u32("NS", ns as u32)
            .bool("DECOUPLED", decoupled)
            .bool("FLAG", flag)
            .bool("CAUTIOUS_WD", cautious_wd)
            .bool("NESTEROV", nesterov);
        let k_app = ctx.kernel(many_def(9 + ns as u32, j), sp_app)?;
        ctx.dispatch(&k_app, &bufs, &p, grid)?;
    }
    Ok(())
}

/// What [`norm_partials_many`] reduces, per workgroup of 256 elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormPartial {
    /// Largest `|x|`; NaN propagates.
    AbsMax,
    /// `Σ t²` with `t = (x · h) · h` (`h` a one-element buffer).
    ScaledSquares,
}

/// The partial count [`norm_partials_many`] writes for tensors of `ns` elements: one per 256 elements of each.
pub fn norm_partials_len(ns: &[usize]) -> usize {
    ns.iter().map(|n| n.div_ceil(256)).sum()
}

fn check_f32_xs(xs: &[(&wgpu::Buffer, usize)], what: &str) -> Result<()> {
    xs.iter().try_for_each(|&(x, n)| check_buf(x, n, DType::F32, what))
}

/// One partial per workgroup of 256 elements of each tensor in `xs` into `part`, [`MANY`] tensors per dispatch.
pub fn norm_partials_many(
    ctx: &GpuContext,
    op: NormPartial,
    xs: &[(&wgpu::Buffer, usize)],
    h: Option<&wgpu::Buffer>,
    part: &wgpu::Buffer,
) -> Result<()> {
    let squares = op == NormPartial::ScaledSquares;
    let h = match (squares, h) {
        (true, Some(h)) => {
            check_buf(h, 1, DType::F32, "norm partials scale")?;
            Some(h)
        }
        (true, None) => return Err(shape_err("norm_partials_many: squares need a scale")),
        (false, _) => None,
    };
    let total_partials: usize = xs.iter().map(|x| x.1.div_ceil(256)).sum();
    check_buf(part, total_partials.max(1), DType::F32, "norm partials output")?;
    check_f32_xs(xs, "norm partials input")?;
    let j_max =
        MANY.min((ctx.caps().max_storage_buffers as usize).saturating_sub(1 + usize::from(squares))).max(1);
    let live: Vec<_> = xs.iter().copied().filter(|x| x.1 > 0).collect();
    let (mut first, sg) = (0usize, use_subgroups(ctx));
    for chunk in live.chunks(j_max) {
        let vec4 = chunk.iter().all(|x| x.1.is_multiple_of(4));
        let k = ctx.kernel(
            many_def(4 + u32::from(squares), chunk.len()),
            Spec::new()
                .u32("J", chunk.len() as u32)
                .u32("OP", u32::from(squares))
                .bool("VEC4", vec4)
                .subgroups(sg),
        )?;
        let groups: usize = chunk.iter().map(|x| x.1.div_ceil(256)).sum();
        let wg = if vec4 { 64u32 } else { 256u32 };
        let mut units = [0usize; MANY];
        let mut bufs = [ctx.dummy(); MANY + 2];
        for (i, &(b, n)) in chunk.iter().enumerate() {
            units[i] = if vec4 { n / 4 } else { n };
            bufs[i] = b;
        }
        let mut nb = chunk.len();
        if let Some(hb) = h {
            bufs[nb] = hb;
            nb += 1;
        }
        bufs[nb] = part;
        nb += 1;
        let (p, _) =
            many_params_wg(Params::new().u(0).uz(first)?.uz(groups)?, &units[..chunk.len()], wg as u64)?;
        ctx.dispatch(&k, &bufs[..nb], &p, ctx.grid_1d(groups as u64 * wg as u64, wg)?)?;
        first += groups;
    }
    Ok(())
}

/// `x = (x · f1) · f2` in place for every tensor in `xs` (`f1`, `f2` one f32 each on the device).
pub fn scale_many(
    ctx: &GpuContext,
    xs: &[(&wgpu::Buffer, usize)],
    f1: &wgpu::Buffer,
    f2: &wgpu::Buffer,
) -> Result<()> {
    for b in [f1, f2] {
        check_buf(b, 1, DType::F32, "scale factor")?;
    }
    check_f32_xs(xs, "scale input")?;
    let j_max = MANY.min((ctx.caps().max_storage_buffers as usize).saturating_sub(2)).max(1);
    dispatch_partitioned(
        ctx,
        xs,
        (j_max, 6),
        &Params::new().u(0),
        |x| x.1,
        |j, v4| Spec::new().u32("J", j as u32).bool("VEC4", v4),
        |chunk, bufs| bufs.extend(chunk.iter().map(|x| x.0).chain([f1, f2])),
    )
}

/// [`unscale_check`] for many tensors: one dispatch per [`MANY`] tensors, one shared flag.
pub fn unscale_check_many(
    ctx: &GpuContext,
    xs: &[(&wgpu::Buffer, usize)],
    factor: f32,
    flag: &wgpu::Buffer,
) -> Result<()> {
    let j_max = MANY.min((ctx.caps().max_storage_buffers as usize).saturating_sub(1));
    if j_max < 2 {
        return xs.iter().try_for_each(|&(x, n)| unscale_check(ctx, x, n, factor, flag));
    }
    check_buf(flag, 1, DType::F32, "unscale_check flag")?;
    check_f32_xs(xs, "unscale_check input")?;
    let sg = use_subgroups(ctx);
    dispatch_partitioned(
        ctx,
        xs,
        (j_max, 3),
        &Params::new().u(0).f(factor),
        |x| x.1,
        |j, v4| Spec::new().u32("J", j as u32).bool("VEC4", v4).subgroups(sg),
        |chunk, bufs| bufs.extend(chunk.iter().map(|x| x.0).chain([flag])),
    )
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
        } => {
            let p = [decay.unwrap_or(1.0), b1, ob1, b2, ob2, ss, bc2, eps].into_iter().fold(p0, Params::f);
            (2, decay.is_some(), false, p)
        }
        OptimUpdate::Axpby { a, b } => (3, false, false, p0.f(a).f(b)),
        OptimUpdate::SgdCautious { .. } | OptimUpdate::SgdDecoupledCautious { .. } => {
            unreachable!("handled by optimizer_step_cautious_many")
        }
    })
}

/// One update, with its hyper-parameters (the formulas are in `shaders/optim.wgsl` and folo-core's `OptimStep`).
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
    if mode == 2 && (s0.is_none() || s1.is_none()) {
        return Err(shape_err("optimizer_step: AdamW needs exp_avg and exp_avg_sq"));
    }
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

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&OPTIM, &UNSCALE];

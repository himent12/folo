//! AMP gradient unscaling, single-pass fused unscale + overflow check + power-of-2 scaled L2-norm partials,
//! scaled norm / clip-factor reductions, and early-exit two-factor scaling.

use std::fmt::Write as _;

use super::{
    MANY, MAX_PACK, check_f32_xs, check_no_rw_alias, dispatch_packed_partitioned, emit_bsearch_j, emit_xs,
    many_params_wg, many_switch, max_total_wgs, nonfinite_expr, packed_params_wg, storage_slots, vty,
    xor_bitcast,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::{
    LayoutCache, cached_layout, check_buf, check_storage_slots, emit_binds, use_subgroups, wgsl_sum8,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

pub(super) static UNSCALE: KernelDef =
    KernelDef::generated("unscale_check", &[Access::ReadWrite, Access::ReadWrite], gen_unscale);

pub(super) static NORM_SCALED_PART: KernelDef =
    KernelDef::generated("norm_scaled_part", &[Access::Read, Access::ReadWrite], |s| {
        gen_norm_scaled_reduce(s, false)
    });

pub(super) static NORM_SCALED_CLIP: KernelDef = KernelDef::generated(
    "norm_scaled_clip",
    &[Access::Read, Access::ReadWrite, Access::ReadWrite, Access::ReadWrite],
    |s| gen_norm_scaled_reduce(s, true),
);

const WGSL_SCALED_MERGE: &str = "\
fn is_nan_f32(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn is_nonfinite_f32(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }\n\
fn merge_scaled(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {\n\
  if (is_nan_f32(a.x) || is_nan_f32(a.y)) { let n = select(a.y, a.x, is_nan_f32(a.x)); return vec2<f32>(n, n); }\n\
  if (is_nan_f32(b.x) || is_nan_f32(b.y)) { let n = select(b.y, b.x, is_nan_f32(b.x)); return vec2<f32>(n, n); }\n\
  if (is_nonfinite_f32(a.x) || is_nonfinite_f32(a.y)) { let inf = select(a.y, a.x, is_nonfinite_f32(a.x)); return vec2<f32>(inf, inf); }\n\
  if (is_nonfinite_f32(b.x) || is_nonfinite_f32(b.y)) { let inf = select(b.y, b.x, is_nonfinite_f32(b.x)); return vec2<f32>(inf, inf); }\n\
  if (a.x == 0.0) { return b; }\n\
  if (b.x == 0.0) { return a; }\n\
  if (a.x >= b.x) { let r = b.x / a.x; return vec2<f32>(a.x, a.y + b.y * (r * r)); }\n\
  let r = a.x / b.x;\n\
  return vec2<f32>(b.x, b.y + a.y * (r * r));\n\
}\n";

const WGSL_NMAX: &str = "\
fn nmax(a: f32, b: f32) -> f32 {\n\
  if ((bitcast<u32>(a) & 0x7fffffffu) > 0x7f800000u) { return a; }\n\
  if ((bitcast<u32>(b) & 0x7fffffffu) > 0x7f800000u) { return b; }\n\
  return max(a, b);\n\
}\n";

pub(super) fn unscale_many_def(j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<usize> = LayoutCache::new();
    cached_layout(&DEFS, j, "unscale_many defs lock", || {
        ("unscale_check_many", vec![Access::ReadWrite; j + 1], gen_unscale_many)
    })
}

pub(super) fn norm_partials_def(op: u32, j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<(u32, usize)> = LayoutCache::new();
    cached_layout(&DEFS, (op, j), "norm_partials defs lock", || {
        let (r, rw) = (Access::Read, Access::ReadWrite);
        let storage = if op == 0 {
            std::iter::repeat_n(r, j).chain([rw]).collect()
        } else {
            std::iter::repeat_n(r, j).chain([r, rw]).collect()
        };
        ("norm_partials_many", storage, gen_norm_partials_many)
    })
}

pub(super) fn scale_many_def(j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<usize> = LayoutCache::new();
    cached_layout(&DEFS, j, "scale_many defs lock", || {
        let storage = std::iter::repeat_n(Access::ReadWrite, j).chain([Access::Read, Access::Read]).collect();
        ("scale_many", storage, gen_scale_many)
    })
}

pub(super) fn unscale_norm_def(write_unscaled: bool, has_flag: bool, j: usize) -> &'static KernelDef {
    static DEFS: LayoutCache<(bool, bool, usize)> = LayoutCache::new();
    cached_layout(&DEFS, (write_unscaled, has_flag, j), "unscale_norm defs lock", || {
        let x_acc = if write_unscaled { Access::ReadWrite } else { Access::Read };
        let mut storage: Vec<Access> = std::iter::repeat_n(x_acc, j).collect();
        storage.push(Access::ReadWrite); // PART
        if has_flag {
            storage.push(Access::ReadWrite); // FLAG
        }
        ("unscale_check_and_norm_many", storage, gen_unscale_check_and_norm_many)
    })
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
        "{}@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u);\n{body}}}\n",
        emit_binds(&[], &[("X", ty), ("FLAG", "atomic<u32>")]),
    )
}

fn gen_unscale_many(spec: &Spec) -> String {
    let (j, sg, vec4) = (spec.get_u32("J", 1) as usize, spec.is_subgroups(), spec.get_bool("VEC4"));
    let nf = nonfinite_expr(vec4);
    let mut s = String::new();
    emit_xs(&mut s, j, "read_write", vty(vec4));
    let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> FLAG: array<atomic<u32>>;", j + 1);
    let extra = if sg { ", @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let chk = if sg { format!("bad = {nf};") } else { format!("if ({nf}) {{ atomicOr(&FLAG[0], 1u); }}") };
    let _ = write!(
        s,
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(0u)) {{ return; }}\n\
         \x20 var j = 0u;\n"
    );
    emit_bsearch_j(&mut s, 0, j, &|t| 4 + t);
    if sg {
        s.push_str("  var bad = false;\n");
    }
    s.push_str("  switch j {\n");
    for t in 0..j {
        let _ = writeln!(
            s,
            "  case {t}u: {{ let i = (w - pu({}u)) * 256u + lid; if (i < pu({}u)) {{ let v = X{t}[i] * pf(1u); X{t}[i] = v; {chk} }} }}",
            4 + t,
            34 + t,
        );
    }
    s.push_str("  default: {}\n  }\n");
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
         {WGSL_NMAX}var<workgroup> red: array<f32, {red_len}>;"
    );
    let extra =
        if sg { ", @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let term = match (vec4, sq) {
        (true, true) => format!(
            "let h0 = H[0]; let s = {}; let t = s * h0; let q = t * t; v = (q.x + q.y) + (q.z + q.w);",
            xor_bitcast(true, 0, "x * h0")
        ),
        (true, false) => "let a = abs(x); v = nmax(nmax(a.x, a.y), nmax(a.z, a.w));".into(),
        (false, true) => {
            format!("let h0 = H[0]; let s = {}; let t = s * h0; v = t * t;", xor_bitcast(false, 0, "x * h0"))
        }
        (false, false) => "v = abs(x);".into(),
    };
    many_switch(&mut s, j, wg, extra, true, "  var v = 0.0;\n", |t| format!("let x = X{t}[i]; {term}"));
    if sg {
        let sg_red = if sq {
            "  let r = subgroupAdd(v);\n"
        } else {
            "  let nan_v = (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; let mask = subgroupBallot(nan_v).x;\n\
             \x20 let r = select(subgroupMax(select(v, 0.0, nan_v)), subgroupShuffle(v, select(0u, firstTrailingBit(mask), mask != 0u)), mask != 0u);\n"
        };
        let sum8 = wgsl_sum8("red");
        let merge: &str = match (sq, vec4) {
            (true, true) => "red[0] + red[1]",
            (true, false) => &sum8,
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
        "@group(0) @binding({}) var<storage, read> F1: array<f32>;\n\
         @group(0) @binding({}) var<storage, read> F2: array<f32>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let f1 = F1[0]; let f2 = F2[0];\n\
         \x20 if (f1 == 1.0 && f2 == 1.0) {{ return; }}\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(0u)) {{ return; }}\n\
         \x20 var j = 0u;",
        j + 1,
        j + 2,
    );
    emit_bsearch_j(&mut s, 0, j, &|t| 4 + t);
    s.push_str("  switch j {\n");
    let mul = format!("let y = {}; X_T[i] = y * f2;", xor_bitcast(vec4, 1, "X_T[i] * f1"));
    for t in 0..j {
        let _ = writeln!(
            s,
            "  case {t}u: {{ let i = (w - pu({}u)) * 256u + lid; if (i < pu({}u)) {{ {} }} }}",
            4 + t,
            34 + t,
            mul.replace("X_T", &format!("X{t}")),
        );
    }
    s.push_str("  default: {}\n  }\n}\n");
    s
}

/// Generates single-pass fused unscale + overflow check + power-of-2 workgroup-scaled squared-sum partials.
/// Uniform layout (`packed_params_wg`): `0 = total_wgs`, `1 = factor (f32)`, `2 = first_wg (u32)`,
/// `4..4+J = start_wg`, `34..34+J = units`.
fn gen_unscale_check_and_norm_many(spec: &Spec) -> String {
    let (j, write_unscaled, has_flag, vec4, sg) = (
        spec.get_u32("J", 1) as usize,
        spec.get_bool("WRITE_UNSCALED"),
        spec.get_bool("HAS_FLAG"),
        spec.get_bool("VEC4"),
        spec.is_subgroups(),
    );
    let wg = if vec4 { 64u32 } else { 256u32 };
    let red_len = if sg { wg / 32 } else { wg };
    let ty = vty(vec4);
    let mut s = format!("alias V = {ty};\n");
    emit_xs(&mut s, j, if write_unscaled { "read_write" } else { "read" }, "V");
    let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> PART: array<vec2<f32>>;", j + 1);
    if has_flag {
        let _ =
            writeln!(s, "@group(0) @binding({}) var<storage, read_write> FLAG: array<atomic<u32>>;", j + 2);
    }
    let _ = write!(
        s,
        "{WGSL_NMAX}\
         var<workgroup> sh_max: array<f32, {red_len}>;\n\
         var<workgroup> sh_sum: array<f32, {red_len}>;\n"
    );
    let extra =
        if sg { ", @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let _ = write!(
        s,
        "@compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, \
         @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(0u)) {{ return; }}\n\
         \x20 var j = 0u;\n"
    );
    emit_bsearch_j(&mut s, 0, j, &|t| 4 + t);
    s.push_str("  let fac = pf(1u);\n  var v = V(0.0);\n  var a_max = 0.0;\n  switch j {\n");
    let abs_max_expr = if vec4 {
        "let a = abs(v); a_max = nmax(nmax(a.x, a.y), nmax(a.z, a.w));"
    } else {
        "a_max = abs(v);"
    };
    for t in 0..j {
        let load_unscale = if write_unscaled {
            format!("v = X{t}[i] * fac; X{t}[i] = v;")
        } else {
            format!("v = X{t}[i]; if (fac != 1.0) {{ v = v * fac; }}")
        };
        let _ = writeln!(
            s,
            "  case {t}u: {{ let i = (w - pu({}u)) * {wg}u + lid; if (i < pu({}u)) {{ {load_unscale} {abs_max_expr} }} }}",
            4 + t,
            34 + t,
        );
    }
    s.push_str("  default: {}\n  }\n");

    // Reduction 1: workgroup peak magnitude (NaN-propagating) broadcast to all lanes.
    if sg {
        let max_merge = if vec4 {
            "nmax(sh_max[0], sh_max[1])"
        } else {
            "nmax(nmax(nmax(sh_max[0], sh_max[1]), nmax(sh_max[2], sh_max[3])), nmax(nmax(sh_max[4], sh_max[5]), nmax(sh_max[6], sh_max[7])))"
        };
        let _ = write!(
            s,
            "  let nan_a = (bitcast<u32>(a_max) & 0x7fffffffu) > 0x7f800000u;\n\
             \x20 let mask = subgroupBallot(nan_a).x;\n\
             \x20 let sg_m = select(subgroupMax(select(a_max, 0.0, nan_a)), \
             subgroupShuffle(a_max, select(0u, firstTrailingBit(mask), mask != 0u)), mask != 0u);\n\
             \x20 if (lane == 0u) {{ sh_max[min(sgid, {}u)] = sg_m; }}\n\
             \x20 workgroupBarrier();\n\
             \x20 let w_max = {max_merge};\n",
            red_len - 1,
        );
    } else {
        let _ = write!(
            s,
            "  sh_max[lid] = a_max;\n\
             \x20 workgroupBarrier();\n\
             \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
             \x20   if (lid < step) {{ sh_max[lid] = nmax(sh_max[lid], sh_max[lid + step]); }}\n\
             \x20   workgroupBarrier();\n\
             \x20 }}\n\
             \x20 let w_max = sh_max[0];\n",
            wg / 2,
        );
    }

    // Keep Reduction 2 in strictly workgroup-uniform control flow (no early return after reading sh_max).
    let flag_stmt = if has_flag { " atomicOr(&FLAG[0], 1u);" } else { "" };
    let _ = write!(
        s,
        "  let w_bits = bitcast<u32>(w_max) & 0x7fffffffu;\n\
         \x20 let w_nf = w_bits >= 0x7f800000u;\n\
         \x20 let w_zero = w_bits == 0u;\n\
         \x20 let b_exp = clamp(w_bits >> 23u, 1u, 253u);\n\
         \x20 let scale_w = bitcast<f32>(b_exp << 23u);\n\
         \x20 let inv_s = select(bitcast<f32>((254u - b_exp) << 23u), 0.0, w_nf || w_zero);\n"
    );
    if vec4 {
        s.push_str("  let t = v * inv_s; let q = t * t; let sq = (q.x + q.y) + (q.z + q.w);\n");
    } else {
        s.push_str("  let t = v * inv_s; let sq = t * t;\n");
    }

    // Reduction 2: workgroup squared sum into separate sh_sum (no extra barrier vs sh_max).
    let emit_store = |sum_expr: &str| {
        format!(
            "  if (lid == 0u) {{\n\
             \x20   if (w_nf) {{ PART[pu(2u) + w] = vec2<f32>(w_max, w_max);{flag_stmt} }}\n\
             \x20   else if (w_zero) {{ PART[pu(2u) + w] = vec2<f32>(0.0, 0.0); }}\n\
             \x20   else {{ PART[pu(2u) + w] = vec2<f32>(scale_w, {sum_expr}); }}\n\
             \x20 }}\n}}\n"
        )
    };
    if sg {
        let sum8 = wgsl_sum8("sh_sum");
        let sum_merge: &str = if vec4 { "sh_sum[0] + sh_sum[1]" } else { &sum8 };
        let _ = write!(
            s,
            "  let sg_sq = subgroupAdd(sq);\n\
             \x20 if (lane == 0u) {{ sh_sum[min(sgid, {}u)] = sg_sq; }}\n\
             \x20 workgroupBarrier();\n{}",
            red_len - 1,
            emit_store(sum_merge),
        );
    } else {
        let _ = write!(
            s,
            "  sh_sum[lid] = sq;\n\
             \x20 workgroupBarrier();\n\
             \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
             \x20   if (lid < step) {{ sh_sum[lid] += sh_sum[lid + step]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20 }}\n{}",
            wg / 2,
            emit_store("sh_sum[0]"),
        );
    }
    s
}

fn gen_norm_scaled_reduce(spec: &Spec, clip: bool) -> String {
    let sg = spec.is_subgroups();
    let red_len = if sg { 8 } else { 256 };
    let binds = if clip {
        emit_binds(&[("PART", "vec2<f32>")], &[("FINITE", "f32"), ("F1", "f32"), ("F2", "f32")])
    } else {
        emit_binds(&[("PART", "vec2<f32>")], &[("OUT", "vec2<f32>")])
    };
    let extra =
        if sg { ", @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let loop_hdr = if clip {
        "  for (var i = lid; i < pu(0u); i += 256u) { acc = merge_scaled(acc, PART[i]); }\n"
    } else {
        "  let stride = pu(1u) * 256u;\n  for (var i = wid.x * 256u + lid; i < pu(0u); i += stride) { acc = merge_scaled(acc, PART[i]); }\n"
    };
    let finish = if clip {
        "    let sc = res.x;\n\
         \x20   let sq = res.y;\n\
         \x20   if (is_nonfinite_f32(sc) || is_nonfinite_f32(sq)) {\n\
         \x20     FINITE[0] = select(sq, sc, is_nonfinite_f32(sc));\n\
         \x20     F1[0] = 1.0; F2[0] = 1.0;\n\
         \x20   } else if (sc == 0.0 || sq == 0.0) {\n\
         \x20     FINITE[0] = 0.0; F1[0] = 1.0; F2[0] = 1.0;\n\
         \x20   } else {\n\
         \x20     let sc_exp = i32(bitcast<u32>(sc) >> 23u) - 127;\n\
         \x20     let inv_sc = bitcast<f32>(u32(127 - sc_exp) << 23u);\n\
         \x20     let r = sqrt(sq);\n\
         \x20     let max_n = pf(1u);\n\
         \x20     let do_clip = r > (max_n * inv_sc);\n\
         \x20     let denom = r + inv_sc * 1e-6;\n\
         \x20     let e_max = i32(max((bitcast<u32>(max_n) >> 23u) & 0xffu, 1u)) - 127;\n\
         \x20     let e_den = i32(max((bitcast<u32>(denom) >> 23u) & 0xffu, 1u)) - 127;\n\
         \x20     let e_c = e_max - e_den - sc_exp;\n\
         \x20     let e1 = clamp(e_c / 2, -126, 0);\n\
         \x20     let shift = -(sc_exp + e1);\n\
         \x20     let s_num = clamp(shift, -126, 126);\n\
         \x20     let s_den = clamp(s_num - shift, -126, 0);\n\
         \x20     let f1 = bitcast<f32>(u32(e1 + 127) << 23u);\n\
         \x20     let f2 = (max_n * bitcast<f32>(u32(s_num + 127) << 23u)) / (denom * bitcast<f32>(u32(s_den + 127) << 23u));\n\
         \x20     FINITE[0] = r;\n\
         \x20     F1[0] = select(1.0, f1, do_clip);\n\
         \x20     F2[0] = select(1.0, f2, do_clip);\n\
         \x20   }\n"
    } else {
        "    OUT[wid.x] = res;\n"
    };
    let red = if sg {
        format!(
            "  for (var off = 16u; off > 0u; off >>= 1u) {{\n\
             \x20   let bx = subgroupShuffleDown(acc.x, off);\n\
             \x20   let by = subgroupShuffleDown(acc.y, off);\n\
             \x20   if (lane < off) {{ acc = merge_scaled(acc, vec2<f32>(bx, by)); }}\n\
             \x20 }}\n\
             \x20 if (lane == 0u) {{ sh[min(sgid, 7u)] = acc; }}\n\
             \x20 workgroupBarrier();\n\
             \x20 if (lid == 0u) {{\n\
             \x20   var res = sh[0];\n\
             \x20   for (var k = 1u; k < 8u; k += 1u) {{ res = merge_scaled(res, sh[k]); }}\n\
             {finish}  }}\n"
        )
    } else {
        format!(
            "  sh[lid] = acc;\n\
             \x20 workgroupBarrier();\n\
             \x20 for (var step = 128u; step > 0u; step >>= 1u) {{\n\
             \x20   if (lid < step) {{ sh[lid] = merge_scaled(sh[lid], sh[lid + step]); }}\n\
             \x20   workgroupBarrier();\n\
             \x20 }}\n\
             \x20 if (lid == 0u) {{ let res = sh[0];\n{finish}  }}\n"
        )
    };
    format!(
        "{binds}{WGSL_SCALED_MERGE}\
         var<workgroup> sh: array<vec2<f32>, {red_len}>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 var acc = vec2<f32>(0.0, 0.0);\n\
         {loop_hdr}{red}}}\n"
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

/// [`unscale_check`] for many tensors: packs up to `MAX_PACK.min(max_storage_buffers - 1)` tensors per dispatch.
pub fn unscale_check_many(
    ctx: &GpuContext,
    xs: &[(&wgpu::Buffer, usize)],
    factor: f32,
    flag: &wgpu::Buffer,
) -> Result<()> {
    check_buf(flag, 1, DType::F32, "unscale_check flag")?;
    check_f32_xs(xs, "unscale_check input")?;
    check_no_rw_alias(
        xs.iter().filter(|x| x.1 > 0).map(|x| x.0).chain([flag]),
        std::iter::empty(),
        "unscale_check_many",
    )?;
    let j_max = MAX_PACK.min(storage_slots(ctx).saturating_sub(1));
    if j_max < 2 {
        return xs.iter().try_for_each(|&(x, n)| unscale_check(ctx, x, n, factor, flag));
    }
    let sg = use_subgroups(ctx);
    dispatch_packed_partitioned(
        ctx,
        xs,
        j_max,
        (factor.to_bits(), 0, 0),
        unscale_many_def,
        |x| x.1,
        |j, v4| Spec::new().u32("J", j as u32).bool("VEC4", v4).subgroups(sg),
        |chunk, bufs| bufs.extend(chunk.iter().map(|x| x.0).chain([flag])),
    )
}

/// What [`norm_partials_many`] reduces, per workgroup of 256 elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormPartial {
    /// Largest `|x|`; NaN propagates.
    AbsMax,
    /// `Σ t²` with `t = (x · h) · h` (`h` a one-element buffer).
    ScaledSquares,
}

/// The partial count [`norm_partials_many`] and [`unscale_check_and_norm_many`] write for tensors of `ns` elements:
/// one per 256 elements of each.
pub fn norm_partials_len(ns: &[usize]) -> usize {
    ns.iter().map(|n| n.div_ceil(256)).sum()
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
    let j_max = MANY.min(storage_slots(ctx).saturating_sub(1 + usize::from(squares))).max(1);
    let live: Vec<_> = xs.iter().copied().filter(|x| x.1 > 0).collect();
    let (mut first, sg) = (0usize, use_subgroups(ctx));
    for chunk in live.chunks(j_max) {
        let vec4 = chunk.iter().all(|x| x.1.is_multiple_of(4));
        let k = ctx.kernel(
            norm_partials_def(u32::from(squares), chunk.len()),
            Spec::new()
                .u32("J", chunk.len() as u32)
                .u32("OP", u32::from(squares))
                .bool("VEC4", vec4)
                .subgroups(sg),
        )?;
        let (groups, wg) =
            (chunk.iter().map(|x| x.1.div_ceil(256)).sum::<usize>(), if vec4 { 64u32 } else { 256u32 });
        let mut units = [0usize; MANY];
        let mut bufs = [ctx.dummy(); MANY + 2];
        for (i, &(b, n)) in chunk.iter().enumerate() {
            (units[i], bufs[i]) = (if vec4 { n / 4 } else { n }, b);
        }
        let mut nb = chunk.len();
        for b in h.into_iter().chain([part]) {
            bufs[nb] = b;
            nb += 1;
        }
        let (p, _) =
            many_params_wg(Params::new().u(0).uz(first)?.uz(groups)?, &units[..chunk.len()], wg as u64)?;
        ctx.dispatch(&k, &bufs[..nb], &p, ctx.grid_1d(groups as u64 * wg as u64, wg)?)?;
        first += groups;
    }
    Ok(())
}

/// Single-pass fused AMP gradient unscale + finiteness check + overflow/underflow-free scaled L2-norm partials.
///
/// For each 256-element workgroup across `xs`:
/// - Reads each element once, computes `v = x * factor`, and writes `x = v` in place when `write_unscaled` is true.
/// - Writes one `vec2<f32>(scale_w, sum_sq_w)` partial into `part` (`2 * norm_partials_len` `f32`s total), where
///   `scale_w` is an exact normal power of two in `[2^-126, 2^126]` (or `0.0` for all-zero groups, or `NaN`/`+Inf`
///   for non-finite groups) and `sum_sq_w = Σ (v / scale_w)²`.
/// - When `flag` is `Some`, atomically sets `flag[0] |= 1` if any workgroup encounters a non-finite value.
///
/// Partitions 4-aligned (`vec4<f32>`) and unaligned (`f32`) tensors and batches up to
/// `MAX_PACK.min(max_storage_buffers - 1 - has_flag)` tensors per dispatch (`<= 6` / `7` on 8-buffer WebGPU).
/// The partials written into `part` are unordered and consumed by [`reduce_scaled_norm`] / [`reduce_scaled_norm_clip`].
pub fn unscale_check_and_norm_many(
    ctx: &GpuContext,
    xs: &[(&wgpu::Buffer, usize)],
    factor: f32,
    write_unscaled: bool,
    flag: Option<&wgpu::Buffer>,
    part: &wgpu::Buffer,
) -> Result<()> {
    let has_flag = flag.is_some();
    check_storage_slots(ctx, 2 + u32::from(has_flag), "unscale_check_and_norm_many")?;
    if let Some(f) = flag {
        check_buf(f, 1, DType::F32, "unscale_check_and_norm_many flag")?;
    }
    let total_partials: usize = xs.iter().map(|x| x.1.div_ceil(256)).sum();
    check_buf(part, total_partials.max(1) * 2, DType::F32, "unscale_check_and_norm_many part")?;
    check_f32_xs(xs, "unscale_check_and_norm_many input")?;
    if write_unscaled {
        check_no_rw_alias(
            xs.iter().filter(|x| x.1 > 0).map(|x| x.0).chain([part]).chain(flag),
            std::iter::empty(),
            "unscale_check_and_norm_many",
        )?;
    } else {
        check_no_rw_alias(
            std::iter::once(part).chain(flag),
            xs.iter().filter(|x| x.1 > 0).map(|x| x.0),
            "unscale_check_and_norm_many",
        )?;
    }

    let j_max = MAX_PACK.min(storage_slots(ctx).saturating_sub(1 + usize::from(has_flag))).max(1);
    let max_wgs = max_total_wgs(ctx);
    let sg = use_subgroups(ctx);
    let (aligned, unaligned): (Vec<_>, Vec<_>) =
        xs.iter().copied().filter(|x| x.1 > 0).partition(|x| x.1.is_multiple_of(4));
    let mut first_wg = 0usize;
    let mut bufs = Vec::with_capacity(j_max + 2);
    for (vec4, group) in [(true, aligned), (false, unaligned)] {
        let wg = if vec4 { 64u32 } else { 256u32 };
        let mut start = 0;
        while start < group.len() {
            let (mut end, mut acc_wgs) = (start, 0u64);
            while end < group.len() && (end - start) < j_max {
                let wgs = (group[end].1 as u64).div_ceil(256);
                if end > start && acc_wgs.saturating_add(wgs) > max_wgs {
                    break;
                }
                acc_wgs = acc_wgs.saturating_add(wgs);
                end += 1;
            }
            let chunk = &group[start..end];
            let mut units = [0usize; MAX_PACK];
            bufs.clear();
            for (i, &(b, n)) in chunk.iter().enumerate() {
                units[i] = if vec4 { n / 4 } else { n };
                bufs.push(b);
            }
            bufs.push(part);
            if let Some(f) = flag {
                bufs.push(f);
            }
            let first_u32 =
                u32::try_from(first_wg).map_err(|_| GpuError::Limit("too many norm partials".into()))?;
            let (p, groups) =
                packed_params_wg(factor.to_bits(), first_u32, 0, &units[..chunk.len()], wg as u64)?;
            let k = ctx.kernel(
                unscale_norm_def(write_unscaled, has_flag, chunk.len()),
                Spec::new()
                    .u32("J", chunk.len() as u32)
                    .bool("WRITE_UNSCALED", write_unscaled)
                    .bool("HAS_FLAG", has_flag)
                    .bool("VEC4", vec4)
                    .subgroups(sg),
            )?;
            ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(groups * wg as u64, wg)?)?;
            first_wg += groups as usize;
            start = end;
        }
    }
    Ok(())
}

fn dispatch_scaled_norm_stage1(
    ctx: &GpuContext,
    part: &wgpu::Buffer,
    n_partials: usize,
    k_part: Option<&crate::pipeline::Kernel>,
    sg: bool,
) -> Result<Option<(crate::pool::GpuBuffer, usize)>> {
    if n_partials <= 1024 {
        return Ok(None);
    }
    let stage1_wgs = n_partials.div_ceil(1024).min(256);
    let tmp = ctx.alloc(DType::F32.bytes(stage1_wgs * 2))?;
    let owned_k;
    let k = match k_part {
        Some(k) => k,
        None => {
            owned_k = ctx.kernel(&NORM_SCALED_PART, Spec::new().subgroups(sg))?;
            &owned_k
        }
    };
    ctx.dispatch(
        k,
        &[part, tmp.raw()],
        &Params::new().uz(n_partials)?.uz(stage1_wgs)?,
        [stage1_wgs as u32, 1, 1],
    )?;
    Ok(Some((tmp, stage1_wgs)))
}

/// Reduces `n_partials` `vec2<f32>(scale, sum_sq)` entries produced by [`unscale_check_and_norm_many`] into a
/// single `vec2<f32>(scale, sum_sq)` pair in `out_scale_sq` (2 `f32`s) in at most two dispatches.
pub fn reduce_scaled_norm(
    ctx: &GpuContext,
    part: &wgpu::Buffer,
    n_partials: usize,
    out_scale_sq: &wgpu::Buffer,
) -> Result<()> {
    check_buf(part, n_partials.max(1) * 2, DType::F32, "reduce_scaled_norm part")?;
    check_buf(out_scale_sq, 2, DType::F32, "reduce_scaled_norm out")?;
    check_no_rw_alias([out_scale_sq], [part], "reduce_scaled_norm")?;
    let sg = use_subgroups(ctx);
    let k = ctx.kernel(&NORM_SCALED_PART, Spec::new().subgroups(sg))?;
    let stage1 = dispatch_scaled_norm_stage1(ctx, part, n_partials, Some(&k), sg)?;
    let (src, count) = stage1.as_ref().map_or((part, n_partials), |(t, w)| (t.raw(), *w));
    ctx.dispatch(&k, &[src, out_scale_sq], &Params::new().uz(count)?.u(1), [1, 1, 1])
}

/// Reduces `n_partials` `vec2<f32>(scale, sum_sq)` entries into `(out_finite, out_f1, out_f2)` (one `f32` each)
/// for global L2-norm clipping at `max_norm` in at most two dispatches.
///
/// - `out_finite[0]` is finite iff every input element was finite (`NaN` / `+Inf` otherwise).
/// - When finite and `norm > max_norm`, `(out_f1[0], out_f2[0])` are overflow-safe two-factor clip multipliers
///   whose product is `max_norm / (norm + 1e-6)`. Otherwise both are `1.0` so [`scale_many`] early-exits.
pub fn reduce_scaled_norm_clip(
    ctx: &GpuContext,
    part: &wgpu::Buffer,
    n_partials: usize,
    max_norm: f32,
    out_finite: &wgpu::Buffer,
    out_f1: &wgpu::Buffer,
    out_f2: &wgpu::Buffer,
) -> Result<()> {
    check_buf(part, n_partials.max(1) * 2, DType::F32, "reduce_scaled_norm_clip part")?;
    for (b, w) in [(out_finite, "out_finite"), (out_f1, "out_f1"), (out_f2, "out_f2")] {
        check_buf(b, 1, DType::F32, w)?;
    }
    check_no_rw_alias([out_finite, out_f1, out_f2], [part], "reduce_scaled_norm_clip")?;
    let sg = use_subgroups(ctx);
    let stage1 = dispatch_scaled_norm_stage1(ctx, part, n_partials, None, sg)?;
    let (src, count) = stage1.as_ref().map_or((part, n_partials), |(t, w)| (t.raw(), *w));
    let k_clip = ctx.kernel(&NORM_SCALED_CLIP, Spec::new().subgroups(sg))?;
    ctx.dispatch(
        &k_clip,
        &[src, out_finite, out_f1, out_f2],
        &Params::new().uz(count)?.f(max_norm),
        [1, 1, 1],
    )
}

/// `x = (x · f1) · f2` in place for every tensor in `xs` (`f1`, `f2` one f32 each on the device).
/// Early-exits without touching gradient memory when `f1 == 1.0 && f2 == 1.0`.
pub fn scale_many(
    ctx: &GpuContext,
    xs: &[(&wgpu::Buffer, usize)],
    f1: &wgpu::Buffer,
    f2: &wgpu::Buffer,
) -> Result<()> {
    check_storage_slots(ctx, 3, "scale_many")?;
    for b in [f1, f2] {
        check_buf(b, 1, DType::F32, "scale factor")?;
    }
    check_f32_xs(xs, "scale input")?;
    check_no_rw_alias(xs.iter().filter(|x| x.1 > 0).map(|x| x.0), [f1, f2], "scale_many")?;
    let j_max = MAX_PACK.min(storage_slots(ctx).saturating_sub(2)).max(1);
    dispatch_packed_partitioned(
        ctx,
        xs,
        j_max,
        (0, 0, 0),
        scale_many_def,
        |x| x.1,
        |j, v4| Spec::new().u32("J", j as u32).bool("VEC4", v4),
        |chunk, bufs| bufs.extend(chunk.iter().map(|x| x.0).chain([f1, f2])),
    )
}

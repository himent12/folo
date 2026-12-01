//! Single-dispatch train-mode BatchNorm forward and backward kernels:
//! - Register-cached (`REGS = 4 | 8`, `WG = 256 | 512`, up to 2,048 units = 8,192 elements/ch under `VEC4`):
//!   one workgroup per channel holds its slice in registers and reads `X` (and `G` in backward) once.
//! - Streaming two-pass (`REGS = 0`, `WG = 256 | 512`, up to [`FUSED_STREAM_MED_UNITS`] with `C >= 32` and
//!   [`FUSED_STREAM_MAX_UNITS`] with `C >= 64`): zero intermediate buffers, 2× unrolled `vec4` loads in backward.
//! - Optional `STRIDED` specialization reads channel-slice NCHW views (`offset`, `n_stride`) directly in place.

use std::fmt::Write as _;

use super::COMMON;
use crate::kernels::{WGSL_CHAN_MERGE, vec_prelude_for, wg_chan_reduce};
use crate::pipeline::{Access, KernelDef, Source, Spec};

/// Minimum storage buffers needed by [`FUSED_BWD`] (9: X, G, MEAN, INVSTD, W, B, DX, DW, DB).
pub(super) const FUSED_BWD_BUFFERS: u32 = 9;
/// Max units (`N · hw_units`) handled by the register-cached fused BatchNorm kernels.
pub(super) const FUSED_MAX_UNITS: usize = 256 * 8;
/// Medium streaming unit cap (6,400 units = 25,600 elems/ch under `VEC4`) eligible at `C >= 32`.
pub(super) const FUSED_STREAM_MED_UNITS: usize = 256 * 25;
/// Minimum channels for medium streaming single-dispatch BatchNorm (`m_u <= 6,400`).
pub(super) const FUSED_STREAM_MIN_CHANNELS_MED: usize = 32;
/// Large streaming unit cap (25,600 units = 102,400 elems/ch under `VEC4`) eligible at `C >= 64`.
pub(super) const FUSED_STREAM_MAX_UNITS: usize = 256 * 100;
/// Minimum channels for large streaming single-dispatch BatchNorm (`6,400 < m_u <= 25,600`).
pub(super) const FUSED_STREAM_MIN_CHANNELS_LARGE: usize = 64;

/// Bounds check for precompiling `"bn_fused_fwd"` / `"bn_fused_bwd"` from a kernel list (`kernels::bounds`).
pub(crate) fn fused_fits(spec: &Spec) -> bool {
    let regs = spec.get_u32("REGS", 4);
    let wg = spec.get_u32("WG", 256);
    matches!(wg, 256 | 512) && matches!(regs, 0 | 4 | 8) && !(wg == 512 && regs == 8)
}

const FWD_BINDS: &str = "\
@group(0) @binding(1) var<storage, read> X: array<E>;\n\
@group(0) @binding(2) var<storage, read> W: array<f32>;\n\
@group(0) @binding(3) var<storage, read> B: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> Y: array<E>;\n\
@group(0) @binding(5) var<storage, read_write> MEAN: array<f32>;\n\
@group(0) @binding(6) var<storage, read_write> INVSTD: array<f32>;\n\
@group(0) @binding(7) var<storage, read_write> RM: array<f32>;\n\
@group(0) @binding(8) var<storage, read_write> RV: array<f32>;\n";

const BWD_BINDS: &str = "\
@group(0) @binding(1) var<storage, read> X: array<E>;\n\
@group(0) @binding(2) var<storage, read> G: array<E>;\n\
@group(0) @binding(3) var<storage, read> MEAN: array<f32>;\n\
@group(0) @binding(4) var<storage, read> INVSTD: array<f32>;\n\
@group(0) @binding(5) var<storage, read> W: array<f32>;\n\
@group(0) @binding(6) var<storage, read> B: array<f32>;\n\
@group(0) @binding(7) var<storage, read_write> DX: array<E>;\n\
@group(0) @binding(8) var<storage, read_write> DW: array<f32>;\n\
@group(0) @binding(9) var<storage, read_write> DB: array<f32>;\n";

pub(super) fn push_main_hdr(s: &mut String, wg: u32, sg: bool) {
    let extra = if sg {
        ",\n        @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32"
    } else {
        ""
    };
    let _ = writeln!(
        s,
        "@compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{"
    );
}

/// Emits a 2-value workgroup sum reduction over `s1`/`s2`. When `broadcast`, all lanes receive `v1`/`v2`
/// (`db`/`dw`); otherwise only `lid == 0u` runs `on_zero` with `v1`/`v2`.
pub(super) fn push_wg_sum2(
    s: &mut String,
    wg: u32,
    sg: bool,
    e1: &str,
    e2: &str,
    broadcast: bool,
    on_zero: &str,
) {
    if sg {
        let n_sg = wg / 32;
        let last = n_sg - 1;
        let _ = write!(
            s,
            "  let r1 = subgroupAdd({e1}); let r2 = subgroupAdd({e2}); let sg = min(sgid, {last}u);\n\
             \x20 if (lane == 0u) {{ s1[sg] = r1; s2[sg] = r2; }}\n  workgroupBarrier();\n"
        );
        if broadcast {
            let _ = write!(
                s,
                "  let v1 = subgroupAdd(select(0.0, s1[min(lane, {last}u)], lane < {n_sg}u));\n\
                 \x20 let v2 = subgroupAdd(select(0.0, s2[min(lane, {last}u)], lane < {n_sg}u));\n\
                 \x20 if (lid == 0u) {{ {on_zero} }}\n"
            );
        } else {
            debug_assert_eq!(wg, 256);
            let _ = write!(
                s,
                "  if (lid == 0u) {{\n\
                 \x20   let v1 = ((s1[0] + s1[1]) + (s1[2] + s1[3])) + ((s1[4] + s1[5]) + (s1[6] + s1[7]));\n\
                 \x20   let v2 = ((s2[0] + s2[1]) + (s2[2] + s2[3])) + ((s2[4] + s2[5]) + (s2[6] + s2[7]));\n\
                 \x20   {on_zero}\n  }}\n"
            );
        }
    } else {
        let _ = write!(
            s,
            "  s1[lid] = {e1}; s2[lid] = {e2};\n  workgroupBarrier();\n\
             \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
             \x20   if (lid < step) {{ s1[lid] += s1[lid + step]; s2[lid] += s2[lid + step]; }}\n\
             \x20   workgroupBarrier();\n  }}\n\
             \x20 if (lid == 0u) {{ let v1 = s1[0]; let v2 = s2[0]; {on_zero} }}\n",
            wg / 2
        );
    }
}

fn push_fwd_finalize_write(s: &mut String, mean_delta_expr: &str, var_raw_expr: &str, store_wg: bool) {
    let _ = write!(
        s,
        "let var_raw = {var_raw_expr}; let var_b = select(var_raw, 0.0, var_raw < 0.0);\n\
         let inv_c = 1.0 / sqrt(var_b + pf(7u)); let mean_c = base + {mean_delta_expr};\n\
         MEAN[c] = mean_c; INVSTD[c] = inv_c;\n\
         if (RUNNING) {{ RM[c] = RM[c] * pf(8u) + pf(9u) * mean_c; RV[c] = RV[c] * pf(8u) + pf(10u) * var_b; }}\n"
    );
    if store_wg {
        let _ = writeln!(s, "wmean = {mean_delta_expr}; winv = inv_c;");
    }
}

/// Streaming two-pass single-dispatch train-mode BatchNorm forward (`REGS = 0`, `WG = 256 | 512`).
fn gen_fused_fwd_streaming(spec: &Spec) -> String {
    let wg = if spec.get_u32("WG", 256) == 512 { 512u32 } else { 256u32 };
    let (sg, vec4, strided) = (spec.is_subgroups(), spec.get_bool("VEC4"), spec.get_bool("STRIDED"));
    let sh_n = if sg { wg / 32 } else { wg };
    let mut s = format!(
        "{}{COMMON}{WGSL_CHAN_MERGE}\
         var<workgroup> wn: array<f32, {sh_n}>;\nvar<workgroup> wm: array<f32, {sh_n}>;\nvar<workgroup> wq: array<f32, {sh_n}>;\n\
         var<workgroup> wmean: f32;\nvar<workgroup> winv: f32;\n{FWD_BINDS}",
        vec_prelude_for(spec)
    );
    push_main_hdr(&mut s, wg, sg);
    let (x_off, x_ns) = if strided { ("pu(3u)", "pu(4u)") } else { ("0u", "channels * hw") };
    let _ = write!(
        s,
        "  let c = wid.x; let channels = pu(0u); let hw = pu(1u); let m_u = pu(2u);\n\
         \x20 let ch_off = c * hw; let x_off = {x_off}; let x_ns = {x_ns};\n\
         \x20 let step_n = pu(5u); let step_i = pu(6u); let x_step = step_n * x_ns + step_i; let x_gap = x_ns - hw;\n\
         \x20 let x0 = V4(X[x_off + ch_off]).x; let base = select(0.0, x0, abs(x0) < 1e37);\n\
         \x20 var k = 0.0; var m4 = vec4<f32>(0.0); var q4 = vec4<f32>(0.0);\n\
         \x20 var e = lid; let n0 = e / hw; var wi = e - n0 * hw; var x_idx = x_off + n0 * x_ns + ch_off + wi;\n\
         \x20 loop {{\n    if (e >= m_u) {{ break; }}\n    let x = V4(X[x_idx]) - base; k += 1.0; let inv_k = 1.0 / k;\n"
    );
    if vec4 {
        let _ = write!(
            s,
            "    let d = x - m4; m4 += d * inv_k; q4 += d * (x - m4);\n\
             \x20   e += {wg}u; wi += step_i; x_idx += x_step; if (wi >= hw) {{ wi -= hw; x_idx += x_gap; }}\n  }}\n\
             \x20 var st_t = vec3<f32>(0.0);\n\
             \x20 if (k > 0.0) {{\n\
             \x20   let d01 = m4.y - m4.x; let m01 = m4.x + 0.5 * d01; let q01 = q4.x + q4.y + (0.5 * k * d01) * d01;\n\
             \x20   let d23 = m4.w - m4.z; let m23 = m4.z + 0.5 * d23; let q23 = q4.z + q4.w + (0.5 * k * d23) * d23;\n\
             \x20   let d_all = m23 - m01;\n\
             \x20   st_t = vec3<f32>(4.0 * k, m01 + 0.5 * d_all, q01 + q23 + (k * d_all) * d_all);\n  }}\n"
        );
    } else {
        let _ = write!(
            s,
            "    let d = x.x - m4.x; m4.x += d * inv_k; q4.x += d * (x.x - m4.x);\n\
             \x20   e += {wg}u; wi += step_i; x_idx += x_step; if (wi >= hw) {{ wi -= hw; x_idx += x_gap; }}\n  }}\n\
             \x20 let st_t = vec3<f32>(k, m4.x, q4.x);\n"
        );
    }
    let mut fin = String::new();
    push_fwd_finalize_write(&mut fin, "acc.y", "acc.z / acc.x", true);
    s.push_str(&wg_chan_reduce(wg, sg, "st_t", &fin));
    s.push_str(
        "  workgroupBarrier();\n\
         \x20 let md_c = wmean; let inv_c = winv; let w_c = W[c]; let b_c = B[c];\n\
         \x20 e = lid; wi = e - n0 * hw; x_idx = x_off + n0 * x_ns + ch_off + wi;\n",
    );
    if strided {
        s.push_str(
            "  let y_ns = channels * hw; let y_step = step_n * y_ns + step_i; let y_gap = y_ns - hw; var y_idx = n0 * y_ns + ch_off + wi;\n",
        );
    }
    let (y_tgt, y_step, y_gap) =
        if strided { ("y_idx", " y_idx += y_step;", " y_idx += y_gap;") } else { ("x_idx", "", "") };
    let store = if vec4 {
        format!("let xh = ((V4(X[x_idx]) - base) - md_c) * inv_c; Y[{y_tgt}] = OUT(bn_act(xh * w_c + b_c));")
    } else {
        format!(
            "let xh = ((V4(X[x_idx]).x - base) - md_c) * inv_c; Y[{y_tgt}] = OUT(vec4<f32>(bn_act_f32(xh * w_c + b_c)));"
        )
    };
    let _ = write!(
        s,
        "  loop {{\n\
         \x20   if (e >= m_u) {{ break; }}\n\
         \x20   {store}\n\
         \x20   e += {wg}u; wi += step_i; x_idx += x_step;{y_step}\n\
         \x20   if (wi >= hw) {{ wi -= hw; x_idx += x_gap;{y_gap} }}\n\
         \x20 }}\n}}\n"
    );
    s
}

/// Emits a 1-value workgroup sum reduction (`WG = 256 | 512`, subgroup or portable tree).
fn push_wg_sum1(
    s: &mut String,
    sh: &str,
    in_expr: &str,
    out_var: &str,
    wg: u32,
    sg: bool,
    broadcast_var: Option<(&str, &str)>,
) {
    if sg {
        let n_sg = wg / 32;
        let sg_last = n_sg - 1;
        let _ = write!(
            s,
            "  let r_{out_var} = subgroupAdd({in_expr});\n\
             \x20 if (lane == 0u) {{ {sh}[min(sgid, {sg_last}u)] = r_{out_var}; }}\n\
             \x20 workgroupBarrier();\n\
             \x20 let {out_var} = subgroupAdd(select(0.0, {sh}[min(lane, {sg_last}u)], lane < {n_sg}u));\n"
        );
        if let Some((bvar, expr)) = broadcast_var {
            let _ = writeln!(s, "  let {bvar} = {expr};");
        }
    } else {
        let _ = write!(
            s,
            "  {sh}[lid] = {in_expr};\n\
             \x20 workgroupBarrier();\n\
             \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
             \x20   if (lid < step) {{ {sh}[lid] += {sh}[lid + step]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20 }}\n",
            wg / 2
        );
        if let Some((bvar, expr)) = broadcast_var {
            let _ = write!(
                s,
                "  if (lid == 0u) {{ let {out_var} = {sh}[0]; wmd = {expr}; }}\n\
                 \x20 workgroupBarrier();\n\
                 \x20 let {bvar} = wmd;\n"
            );
        } else {
            let _ = writeln!(s, "  let {out_var} = {sh}[0];");
        }
    }
}

fn push_step(s: &mut String, tag: &str, r: u32, pairs: &[(&str, &str, &str)]) {
    let _ = write!(s, "  wi += step_i;");
    for &(idx, step, _) in pairs {
        let _ = write!(s, " {idx} += {step};");
    }
    let _ = write!(s, " let {tag}{r} = wi >= hw; wi = select(wi, wi - hw, {tag}{r});");
    for &(idx, _, gap) in pairs {
        let _ = write!(s, " {idx} += select(0u, {gap}, {tag}{r});");
    }
    s.push('\n');
}

/// Single-dispatch train-mode BatchNorm forward: register-cached (`REGS = 4 | 8`) or streaming (`REGS = 0`).
fn gen_fused_fwd(spec: &Spec) -> String {
    let raw_regs = spec.get_u32("REGS", 4);
    if raw_regs == 0 {
        return gen_fused_fwd_streaming(spec);
    }
    let wg = if spec.get_u32("WG", 256) == 512 { 512u32 } else { 256u32 };
    let n_sg = wg / 32;
    let regs = if wg == 512 { raw_regs.clamp(1, 4) } else { raw_regs.clamp(1, 8) };
    let (sg, vec4, half, strided) =
        (spec.is_subgroups(), spec.get_bool("VEC4"), spec.is_f16(), spec.get_bool("STRIDED"));
    let mut s = format!("{}{COMMON}var<workgroup> wbase: f32;\n", vec_prelude_for(spec));
    if sg {
        let _ = write!(s, "var<workgroup> ws: array<f32, {n_sg}>;\nvar<workgroup> wq: array<f32, {n_sg}>;\n");
    } else {
        let _ = write!(s, "var<workgroup> wmd: f32;\nvar<workgroup> ws: array<f32, {wg}>;\n");
    }
    s.push_str(FWD_BINDS);
    push_main_hdr(&mut s, wg, sg);
    let mf_expr = if vec4 { "f32(m_u) * 4.0" } else { "f32(m_u)" };
    let (x_off, x_ns) = if strided { ("pu(3u)", "pu(4u)") } else { ("0u", "channels * hw") };
    let _ = write!(
        s,
        "  let c = wid.x; let channels = pu(0u); let hw = pu(1u); let m_u = pu(2u); let m_f = {mf_expr};\n\
         \x20 let ch_off = c * hw; let x_off = {x_off}; let x_ns = {x_ns};\n\
         \x20 let step_n = pu(5u); let step_i = pu(6u); let x_step = step_n * x_ns + step_i; let x_gap = x_ns - hw;\n\
         \x20 let n0 = lid / hw; var wi = lid - n0 * hw; var x_idx = x_off + n0 * x_ns + ch_off + wi;\n"
    );
    for r in 0..regs {
        let _ = writeln!(s, "  var v{r}: E;");
    }
    for r in 0..regs {
        let _ = writeln!(s, "  if (lid + {}u < m_u) {{ v{r} = X[x_idx]; }}", r * wg);
        if r + 1 < regs {
            push_step(&mut s, "wx", r, &[("x_idx", "x_step", "x_gap")]);
        }
    }
    s.push_str(
        "  if (lid == 0u) { let x0 = V4(v0).x; wbase = select(0.0, x0, abs(x0) <= 3.4028234e38); }\n\
         \x20 workgroupBarrier();\n  let base = wbase;\n",
    );
    let (acc_init, acc_var, lane_red) = if vec4 {
        ("var s4 = vec4<f32>(0.0);", "s4", "let s_t = (s4.x + s4.y) + (s4.z + s4.w);")
    } else {
        ("var s_t = 0.0;", "s_t", "")
    };
    let _ = writeln!(s, "  {acc_init}");
    for r in 0..regs {
        let load = match (half, vec4) {
            (true, true) => format!("{acc_var} += V4(v{r}) - base;"),
            (true, false) => format!("{acc_var} += V4(v{r}).x - base;"),
            (false, _) => format!("v{r} = v{r} - base; {acc_var} += v{r};"),
        };
        let _ = writeln!(s, "  if (lid + {}u < m_u) {{ {load} }}", r * wg);
    }
    if !lane_red.is_empty() {
        let _ = writeln!(s, "  {lane_red}");
    }
    push_wg_sum1(&mut s, "ws", "s_t", "sum_s", wg, sg, Some(("mean_delta", "sum_s / m_f")));

    let (q_init, q_var, q_red) = if vec4 {
        ("var q4 = vec4<f32>(0.0);", "q4", "let q_t = (q4.x + q4.y) + (q4.z + q4.w);")
    } else {
        ("var q_t = 0.0;", "q_t", "")
    };
    let _ = writeln!(s, "  {q_init}");
    for r in 0..regs {
        let diff = match (half, vec4) {
            (true, true) => format!("(V4(v{r}) - base) - mean_delta"),
            (true, false) => format!("(V4(v{r}).x - base) - mean_delta"),
            (false, _) => format!("v{r} - mean_delta"),
        };
        let _ =
            writeln!(s, "  if (lid + {}u < m_u) {{ let d = {diff}; {q_var} = fma(d, d, {q_var}); }}", r * wg);
    }
    if !q_red.is_empty() {
        let _ = writeln!(s, "  {q_red}");
    }
    push_wg_sum1(&mut s, if sg { "wq" } else { "ws" }, "q_t", "sum_q", wg, sg, None);

    s.push_str(
        "  let mean_c = base + mean_delta; let var_raw = sum_q / m_f;\n\
         \x20 let var_b = select(var_raw, 0.0, var_raw < 0.0); let inv_c = 1.0 / sqrt(var_b + pf(7u));\n\
         \x20 if (lid == 0u) {\n\
         \x20   MEAN[c] = mean_c; INVSTD[c] = inv_c;\n\
         \x20   if (RUNNING) { RM[c] = RM[c] * pf(8u) + pf(9u) * mean_c; RV[c] = RV[c] * pf(8u) + pf(10u) * var_b; }\n\
         \x20 }\n\
         \x20 let w_c = W[c]; let b_c = B[c];\n\
         \x20 let y_ns = channels * hw; let y_step = step_n * y_ns + step_i; let y_gap = y_ns - hw;\n\
         \x20 wi = lid - n0 * hw; var y_idx = n0 * y_ns + ch_off + wi;\n",
    );
    for r in 0..regs {
        let xh = match (half, vec4) {
            (true, true) => format!("(V4(v{r}) - mean_c) * inv_c"),
            (true, false) => format!("(V4(v{r}).x - mean_c) * inv_c"),
            (false, _) => format!("(v{r} - mean_delta) * inv_c"),
        };
        let y_expr = if vec4 {
            format!("OUT(bn_act({xh} * w_c + b_c))")
        } else {
            format!("OUT(vec4<f32>(bn_act_f32({xh} * w_c + b_c)))")
        };
        let _ = writeln!(s, "  if (lid + {}u < m_u) {{ Y[y_idx] = {y_expr}; }}", r * wg);
        if r + 1 < regs {
            push_step(&mut s, "wy", r, &[("y_idx", "y_step", "y_gap")]);
        }
    }
    s.push_str("}\n");
    s
}

/// Emits streaming Pass 1 (`pass2 == false`) or Pass 2 (`pass2 == true`) for `bn_fused_bwd`.
fn push_bwd_stream_pass(s: &mut String, wg: u32, vec4: bool, strided: bool, pass2: bool) {
    let g_ref = if strided { "g_idx" } else { "x_idx" };
    let dx_ref = if strided { "dx_idx" } else { "x_idx" };
    let adv = match (strided, pass2) {
        (true, true) => format!(
            "e += {wg}u; wi += step_i; x_idx += x_step; g_idx += g_step; dx_idx += dx_step; \
             if (wi >= hw) {{ wi -= hw; x_idx += x_gap; g_idx += g_gap; dx_idx += dx_gap; }}"
        ),
        (true, false) => format!(
            "e += {wg}u; wi += step_i; x_idx += x_step; g_idx += g_step; \
             if (wi >= hw) {{ wi -= hw; x_idx += x_gap; g_idx += g_gap; }}"
        ),
        (false, _) => format!(
            "e += {wg}u; wi += step_i; x_idx += dx_step; if (wi >= hw) {{ wi -= hw; x_idx += dx_gap; }}"
        ),
    };
    if vec4 {
        let (g0, g1) = if strided { ("gi0", "gi1") } else { ("xi0", "xi1") };
        let (d0, d1) = if strided { ("di0", "di1") } else { ("xi0", "xi1") };
        let save0 = match (strided, pass2) {
            (true, true) => " let gi0 = g_idx; let di0 = dx_idx;",
            (true, false) => " let gi0 = g_idx;",
            (false, _) => "",
        };
        let save1 = match (strided, pass2) {
            (true, true) => " let gi1 = g_idx; let di1 = dx_idx;",
            (true, false) => " let gi1 = g_idx;",
            (false, _) => "",
        };
        let pair_op = if pass2 {
            format!(
                "DX[{d0}] = OUT(scale * (dz0 - db_n - xh0 * dw_n));\n    DX[{d1}] = OUT(scale * (dz1 - db_n - xh1 * dw_n));"
            )
        } else {
            "a1 += dz0 + dz1;\n    a2 += dz0 * xh0 + dz1 * xh1;".into()
        };
        let tail_op = if pass2 {
            format!("DX[{dx_ref}] = OUT(scale * (dz - db_n - xh * dw_n));")
        } else {
            "a1 += dz; a2 += dz * xh;".into()
        };
        let _ = write!(
            s,
            "  loop {{\n\
             \x20   if (e + {wg}u >= m_u) {{ break; }}\n\
             \x20   let xi0 = x_idx;{save0}\n    {adv}\n\
             \x20   let xi1 = x_idx;{save1}\n    {adv}\n\
             \x20   let xv0 = V4(X[xi0]); let gv0 = V4(G[{g0}]);\n\
             \x20   let xv1 = V4(X[xi1]); let gv1 = V4(G[{g1}]);\n\
             \x20   let xh0 = (xv0 - vec4<f32>(m)) * inv; var dz0 = gv0;\n\
             \x20   if (ACT != 0u) {{ dz0 *= bn_act_grad(xh0 * wc + vec4<f32>(bc)); }}\n\
             \x20   let xh1 = (xv1 - vec4<f32>(m)) * inv; var dz1 = gv1;\n\
             \x20   if (ACT != 0u) {{ dz1 *= bn_act_grad(xh1 * wc + vec4<f32>(bc)); }}\n\
             \x20   {pair_op}\n\
             \x20 }}\n\
             \x20 if (e < m_u) {{\n\
             \x20   let xh = (V4(X[x_idx]) - vec4<f32>(m)) * inv; var dz = V4(G[{g_ref}]);\n\
             \x20   if (ACT != 0u) {{ dz *= bn_act_grad(xh * wc + vec4<f32>(bc)); }}\n\
             \x20   {tail_op}\n\
             \x20 }}\n"
        );
    } else {
        let step_op = if pass2 {
            format!("DX[{dx_ref}] = OUT(vec4<f32>(scale * (dz - db_n - xh * dw_n)));")
        } else {
            "a1.x += dz; a2.x += dz * xh;".into()
        };
        let _ = write!(
            s,
            "  loop {{\n\
             \x20   if (e >= m_u) {{ break; }}\n\
             \x20   let xh = (V4(X[x_idx]).x - m) * inv; var dz = V4(G[{g_ref}]).x;\n\
             \x20   if (ACT != 0u) {{ dz *= bn_act_grad_f32(xh * wc + bc); }}\n\
             \x20   {step_op}\n    {adv}\n  }}\n"
        );
    }
}

/// Single-dispatch train-mode BatchNorm backward: register-cached (`REGS = 4 | 8`) or streaming (`REGS = 0`).
fn gen_fused_bwd(spec: &Spec) -> String {
    let raw_regs = spec.get_u32("REGS", 4);
    let wg = if spec.get_u32("WG", 256) == 512 { 512u32 } else { 256u32 };
    let streaming = raw_regs == 0;
    let regs = if wg == 512 { raw_regs.clamp(1, 4) } else { raw_regs.clamp(1, 8) };
    let (sg, vec4, strided) = (spec.is_subgroups(), spec.get_bool("VEC4"), spec.get_bool("STRIDED"));
    let reg_ty = if vec4 { "vec4<f32>" } else { "f32" };
    let smem_len = if sg { wg / 32 } else { wg };
    let mut s = format!(
        "{}{COMMON}var<workgroup> s1: array<f32, {smem_len}>;\nvar<workgroup> s2: array<f32, {smem_len}>;\n{BWD_BINDS}",
        vec_prelude_for(spec)
    );
    push_main_hdr(&mut s, wg, sg);
    s.push_str(
        "  let c = wid.x; let channels = pu(0u); let hw = pu(1u); let m_u = pu(2u);\n\
         \x20 let m = MEAN[c]; let inv = INVSTD[c]; let wc = W[c]; let bc = B[c];\n\
         \x20 let ch_off = c * hw; let step_n = pu(5u); let step_i = pu(6u);\n\
         \x20 let dx_ns = channels * hw; let dx_step = step_n * dx_ns + step_i; let dx_gap = dx_ns - hw;\n\
         \x20 var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0);\n\
         \x20 var e = lid; let n0 = e / hw; var wi = e - n0 * hw;\n",
    );
    if strided {
        s.push_str(
            "  let x_off = pu(7u); let x_ns = pu(8u); let x_step = step_n * x_ns + step_i; let x_gap = x_ns - hw;\n\
             \x20 let g_off = pu(9u); let g_ns = pu(10u); let g_step = step_n * g_ns + step_i; let g_gap = g_ns - hw;\n\
             \x20 var x_idx = x_off + n0 * x_ns + ch_off + wi; var g_idx = g_off + n0 * g_ns + ch_off + wi;\n",
        );
    } else {
        s.push_str("  var x_idx = n0 * dx_ns + ch_off + wi;\n");
    }
    let g_ref = if strided { "g_idx" } else { "x_idx" };
    if streaming {
        push_bwd_stream_pass(&mut s, wg, vec4, strided, false);
    } else {
        for r in 0..regs {
            let _ = writeln!(s, "  var xh{r}: {reg_ty}; var dz{r}: {reg_ty};");
        }
        for r in 0..regs {
            let off = r * wg;
            if vec4 {
                let _ = writeln!(
                    s,
                    "  if (lid + {off}u < m_u) {{ let xh = (V4(X[x_idx]) - vec4<f32>(m)) * inv; var dz = V4(G[{g_ref}]); \
                     if (ACT != 0u) {{ dz *= bn_act_grad(xh * wc + vec4<f32>(bc)); }} xh{r} = xh; dz{r} = dz; a1 += dz; a2 += dz * xh; }}"
                );
            } else {
                let _ = writeln!(
                    s,
                    "  if (lid + {off}u < m_u) {{ let xh = (V4(X[x_idx]).x - m) * inv; var dz = V4(G[{g_ref}]).x; \
                     if (ACT != 0u) {{ dz *= bn_act_grad_f32(xh * wc + bc); }} xh{r} = xh; dz{r} = dz; a1.x += dz; a2.x += dz * xh; }}"
                );
            }
            if r + 1 < regs {
                if strided {
                    push_step(&mut s, "wx", r, &[("x_idx", "x_step", "x_gap"), ("g_idx", "g_step", "g_gap")]);
                } else {
                    push_step(&mut s, "wx", r, &[("x_idx", "dx_step", "dx_gap")]);
                }
            }
        }
    }
    let (v1, v2) = if vec4 {
        ("(a1.x + a1.y) + (a1.z + a1.w)", "(a2.x + a2.y) + (a2.z + a2.w)")
    } else {
        ("a1.x", "a2.x")
    };
    if sg {
        push_wg_sum2(&mut s, wg, true, v1, v2, true, "DB[c] = v1; DW[c] = v2;");
        s.push_str("  let db_n = v1 * pf(3u); let dw_n = v2 * pf(3u);\n");
    } else {
        push_wg_sum2(
            &mut s,
            wg,
            false,
            v1,
            v2,
            false,
            "DB[c] = v1; DW[c] = v2; s1[0] = v1 * pf(3u); s2[0] = v2 * pf(3u);",
        );
        s.push_str("  workgroupBarrier();\n  let db_n = s1[0]; let dw_n = s2[0];\n");
    }
    s.push_str("  let scale = wc * inv; e = lid; wi = e - n0 * hw;\n");
    if streaming {
        if strided {
            s.push_str(
                "  x_idx = x_off + n0 * x_ns + ch_off + wi; g_idx = g_off + n0 * g_ns + ch_off + wi; var dx_idx = n0 * dx_ns + ch_off + wi;\n",
            );
        } else {
            s.push_str("  x_idx = n0 * dx_ns + ch_off + wi;\n");
        }
        push_bwd_stream_pass(&mut s, wg, vec4, strided, true);
    } else {
        s.push_str("  var dx_idx = n0 * dx_ns + ch_off + wi;\n");
        for r in 0..regs {
            let expr = if vec4 {
                format!("OUT(scale * (dz{r} - db_n - xh{r} * dw_n))")
            } else {
                format!("OUT(vec4<f32>(scale * (dz{r} - db_n - xh{r} * dw_n)))")
            };
            let _ = writeln!(s, "  if (lid + {}u < m_u) {{ DX[dx_idx] = {expr}; }}", r * wg);
            if r + 1 < regs {
                push_step(&mut s, "wd", r, &[("dx_idx", "dx_step", "dx_gap")]);
            }
        }
    }
    s.push_str("}\n");
    s
}

use Access::{Read as R, ReadWrite as RW};

pub(super) static FUSED_FWD: KernelDef = KernelDef {
    name: "bn_fused_fwd",
    storage: &[R, R, R, RW, RW, RW, RW, RW],
    source: Source::Generated(gen_fused_fwd),
};
pub(super) static FUSED_BWD: KernelDef = KernelDef {
    name: "bn_fused_bwd",
    storage: &[R, R, R, R, R, R, RW, RW, RW],
    source: Source::Generated(gen_fused_bwd),
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bn_fused_portable_emits_no_subgroup_tokens() {
        let cases: &[(&KernelDef, u32, bool, bool, u32, u32, bool)] = &[
            (&FUSED_FWD, 1, true, true, 4, 256, false),
            (&FUSED_FWD, 1, true, true, 4, 512, true),
            (&FUSED_FWD, 1, true, true, 0, 512, false),
            (&FUSED_FWD, 0, false, false, 0, 256, false),
            (&FUSED_BWD, 1, true, false, 8, 256, false),
            (&FUSED_BWD, 1, true, false, 4, 512, true),
            (&FUSED_BWD, 1, true, false, 0, 512, true),
            (&FUSED_BWD, 2, false, false, 0, 256, false),
        ];
        for &(def, act, vec4, run, regs, wg, strided) in cases {
            let mut spec = Spec::new()
                .u32("ACT", act)
                .bool("VEC4", vec4)
                .u32("REGS", regs)
                .u32("WG", wg)
                .subgroups(false);
            if def.name == "bn_fused_fwd" {
                spec = spec.bool("RUNNING", run);
            }
            if strided {
                spec = spec.bool("STRIDED", true);
            }
            assert!(fused_fits(&spec), "expected fused_fits for {} {:?}", def.name, spec);
            let wgsl = crate::pipeline::render(def, &spec);
            assert!(!wgsl.contains("subgroup"), "portable {} emitted subgroup token:\n{wgsl}", def.name);
        }
        assert!(!fused_fits(&Spec::new().u32("REGS", 1)));
        assert!(!fused_fits(&Spec::new().u32("REGS", 16)));
        assert!(!fused_fits(&Spec::new().u32("WG", 128).u32("REGS", 4)));
        assert!(!fused_fits(&Spec::new().u32("WG", 512).u32("REGS", 8)));
    }
}

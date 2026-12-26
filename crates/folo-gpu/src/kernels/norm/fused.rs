//! Single-dispatch train-mode BatchNorm forward and backward kernels:
//! - Register-cached (`REGS = 4 | 8`, `WG = 256 | 512`, up to 2,048 units = 8,192 elements/ch under `VEC4`):
//!   one workgroup per channel holds its slice in registers and reads `X` (and `G` in backward) once.
//! - Streaming two-pass (`REGS = 0`, `WG = 256 | 512`, up to [`FUSED_STREAM_MED_UNITS`] with `C >= 32` and
//!   [`FUSED_STREAM_MAX_UNITS`] with `C >= 64`): zero intermediate buffers, 2× unrolled `vec4` loads in backward.
//! - Optional `STRIDED` specialization reads channel-slice NCHW views (`offset`, `n_stride`) directly in place.

use std::fmt::Write as _;

use super::COMMON;
use crate::kernels::{
    WGSL_CHAN_MERGE, emit_binds, vec_prelude_for, wg_chan_reduce, wgsl_sh_decls, wgsl_sum8,
};
use crate::pipeline::{Access, KernelDef, Spec};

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
    let (regs, wg) = (spec.get_u32("REGS", 4), spec.get_u32("WG", 256));
    matches!(wg, 256 | 512) && matches!(regs, 0 | 4 | 8) && !(wg == 512 && regs == 8)
}

fn fwd_binds() -> String {
    emit_binds(
        &[("X", "E"), ("W", "f32"), ("B", "f32")],
        &[("Y", "E"), ("MEAN", "f32"), ("INVSTD", "f32"), ("RM", "f32"), ("RV", "f32")],
    )
}

pub(super) fn push_main_hdr(s: &mut String, wg: u32, sg: bool) {
    let extra = if sg {
        ",\n        @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32"
    } else {
        ""
    };
    let _ = writeln!(
        s,
        "@compute @workgroup_size({wg})\nfn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{"
    );
}

/// Emits a 1- or 2-value workgroup sum reduction for `(expr, sh_arr, out_var)` items.
pub(super) fn push_wg_sums(
    s: &mut String,
    wg: u32,
    sg: bool,
    items: &[(&str, &str, &str)],
    broadcast: bool,
    on_zero: Option<&str>,
) {
    if sg {
        let (n_sg, last) = (wg / 32, wg / 32 - 1);
        for &(e, _, o) in items {
            let _ = writeln!(s, "  let r_{o} = subgroupAdd({e});");
        }
        let _ = write!(s, "  let sg_{} = min(sgid, {last}u);\n  if (lane == 0u) {{", items[0].2);
        for &(_, sh, o) in items {
            let _ = write!(s, " {sh}[sg_{}] = r_{o};", items[0].2);
        }
        s.push_str(" }\n  workgroupBarrier();\n");
        if broadcast {
            for &(_, sh, o) in items {
                let _ = writeln!(
                    s,
                    "  let {o} = subgroupAdd(select(0.0, {sh}[min(lane, {last}u)], lane < {n_sg}u));"
                );
            }
            if let Some(z) = on_zero {
                let _ = writeln!(s, "  if (lid == 0u) {{ {z} }}");
            }
        } else if let Some(z) = on_zero {
            debug_assert_eq!(wg, 256);
            s.push_str("  if (lid == 0u) {\n");
            for &(_, sh, o) in items {
                let _ = writeln!(s, "    let {o} = {};", wgsl_sum8(sh));
            }
            let _ = writeln!(s, "    {z}\n  }}");
        }
    } else {
        s.push(' ');
        for &(e, sh, _) in items {
            let _ = write!(s, " {sh}[lid] = {e};");
        }
        let _ = write!(
            s,
            "\n  workgroupBarrier();\n  for (var step = {}u; step > 0u; step >>= 1u) {{\n    if (lid < step) {{",
            wg / 2
        );
        for &(_, sh, _) in items {
            let _ = write!(s, " {sh}[lid] += {sh}[lid + step];");
        }
        s.push_str(" }\n    workgroupBarrier();\n  }\n");
        if let Some(z) = on_zero {
            s.push_str("  if (lid == 0u) {");
            for &(_, sh, o) in items {
                let _ = write!(s, " let {o} = {sh}[0];");
            }
            let _ = writeln!(s, " {z} }}");
        } else {
            for &(_, sh, o) in items {
                let _ = writeln!(s, "  let {o} = {sh}[0];");
            }
            if broadcast {
                s.push_str("  workgroupBarrier();\n");
            }
        }
    }
}

const FWD_STORE_STATS: &str = "\
MEAN[c] = mean_c; INVSTD[c] = inv_c;\n\
if (RUNNING) { RM[c] = RM[c] * pf(8u) + pf(9u) * mean_c; RV[c] = RV[c] * pf(8u) + pf(10u) * var_b; }\n";

fn bn_out_expr(vec4: bool, inner: &str) -> String {
    if vec4 { format!("OUT({inner})") } else { format!("OUT(vec4<f32>({inner}))") }
}

fn push_fwd_nchw_setup(s: &mut String, strided: bool, extra_decl: &str) {
    let (x_off, x_ns) = if strided { ("pu(3u)", "pu(4u)") } else { ("0u", "channels * hw") };
    let _ = write!(
        s,
        "  let c = wid.x; let channels = pu(0u); let hw = pu(1u); let m_u = pu(2u);{extra_decl}\n\
         \x20 let ch_off = c * hw; let x_off = {x_off}; let x_ns = {x_ns};\n\
         \x20 let step_n = pu(5u); let step_i = pu(6u); let x_step = step_n * x_ns + step_i; let x_gap = x_ns - hw;\n"
    );
}

/// Streaming two-pass single-dispatch train-mode BatchNorm forward (`REGS = 0`, `WG = 256 | 512`).
fn gen_fused_fwd_streaming(spec: &Spec) -> String {
    let wg = if spec.get_u32("WG", 256) == 512 { 512u32 } else { 256u32 };
    let (sg, vec4, strided) = (spec.is_subgroups(), spec.get_bool("VEC4"), spec.get_bool("STRIDED"));
    let sh_n = (if sg { wg / 32 } else { wg }) as usize;
    let mut s = format!(
        "{}{COMMON}{WGSL_CHAN_MERGE}{}var<workgroup> wmean: f32;\nvar<workgroup> winv: f32;\n{}",
        vec_prelude_for(spec),
        wgsl_sh_decls(&["wn", "wm", "wq"], "f32", sh_n),
        fwd_binds(),
    );
    push_main_hdr(&mut s, wg, sg);
    push_fwd_nchw_setup(&mut s, strided, "");
    s.push_str(
        "  let x0 = V4(X[x_off + ch_off]).x; let base = select(0.0, x0, abs(x0) < 1e37);\n\
         \x20 var k = 0.0; var m4 = vec4<f32>(0.0); var q4 = vec4<f32>(0.0);\n\
         \x20 var e = lid; let n0 = e / hw; var wi = e - n0 * hw; var x_idx = x_off + n0 * x_ns + ch_off + wi;\n\
         \x20 loop {\n    if (e >= m_u) { break; }\n    let x = V4(X[x_idx]) - base; k += 1.0; let inv_k = 1.0 / k;\n",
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
    let fin = format!(
        "let var_raw = acc.z / acc.x; let var_b = select(var_raw, 0.0, var_raw < 0.0);\n\
         let inv_c = 1.0 / sqrt(var_b + pf(7u)); let mean_c = base + acc.y;\n\
         {FWD_STORE_STATS}wmean = acc.y; winv = inv_c;\n"
    );
    s.push_str(&wg_chan_reduce(wg, sg, "st_t", &fin));
    s.push_str(
        "  workgroupBarrier();\n\
         \x20 let md_c = wmean; let inv_c = winv; let w_c = W[c]; let b_c = B[c];\n\
         \x20 e = lid; wi = e - n0 * hw; x_idx = x_off + n0 * x_ns + ch_off + wi;\n",
    );
    if strided {
        s.push_str("  let y_ns = channels * hw; let y_step = step_n * y_ns + step_i; let y_gap = y_ns - hw; var y_idx = n0 * y_ns + ch_off + wi;\n");
    }
    let (y_tgt, y_step, y_gap) =
        if strided { ("y_idx", " y_idx += y_step;", " y_idx += y_gap;") } else { ("x_idx", "", "") };
    let (load_x, act_fn) = if vec4 { ("V4(X[x_idx])", "bn_act") } else { ("V4(X[x_idx]).x", "bn_act_f32") };
    let store = format!(
        "let xh = (({load_x} - base) - md_c) * inv_c; Y[{y_tgt}] = {};",
        bn_out_expr(vec4, &format!("{act_fn}(xh * w_c + b_c)"))
    );
    let _ = write!(
        s,
        "  loop {{\n    if (e >= m_u) {{ break; }}\n    {store}\n\
         \x20   e += {wg}u; wi += step_i; x_idx += x_step;{y_step}\n\
         \x20   if (wi >= hw) {{ wi -= hw; x_idx += x_gap;{y_gap} }}\n  }}\n}}\n"
    );
    s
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

fn push_reg_reduce(
    s: &mut String,
    name: &str,
    vec4: bool,
    regs: u32,
    wg: u32,
    body: impl Fn(u32, &str) -> String,
) {
    let var = if vec4 { format!("{name}4") } else { format!("{name}_t") };
    let _ = writeln!(s, "  var {var} = {};", if vec4 { "vec4<f32>(0.0)" } else { "0.0" });
    for r in 0..regs {
        let _ = writeln!(s, "  if (lid + {}u < m_u) {{ {} }}", r * wg, body(r, &var));
    }
    if vec4 {
        let _ = writeln!(s, "  let {name}_t = ({var}.x + {var}.y) + ({var}.z + {var}.w);");
    }
}

/// Single-dispatch train-mode BatchNorm forward: register-cached (`REGS = 4 | 8`) or streaming (`REGS = 0`).
fn gen_fused_fwd(spec: &Spec) -> String {
    let raw_regs = spec.get_u32("REGS", 4);
    if raw_regs == 0 {
        return gen_fused_fwd_streaming(spec);
    }
    let wg = if spec.get_u32("WG", 256) == 512 { 512u32 } else { 256u32 };
    let regs = if wg == 512 { raw_regs.clamp(1, 4) } else { raw_regs.clamp(1, 8) };
    let (sg, vec4, half, strided) =
        (spec.is_subgroups(), spec.get_bool("VEC4"), spec.is_f16(), spec.get_bool("STRIDED"));
    let mut s = format!(
        "{}{COMMON}var<workgroup> wbase: f32;\n{}{}",
        vec_prelude_for(spec),
        if sg {
            wgsl_sh_decls(&["ws", "wq"], "f32", (wg / 32) as usize)
        } else {
            wgsl_sh_decls(&["ws"], "f32", wg as usize)
        },
        fwd_binds(),
    );
    push_main_hdr(&mut s, wg, sg);
    push_fwd_nchw_setup(
        &mut s,
        strided,
        if vec4 { " let m_f = f32(m_u) * 4.0;" } else { " let m_f = f32(m_u);" },
    );
    s.push_str("  let n0 = lid / hw; var wi = lid - n0 * hw; var x_idx = x_off + n0 * x_ns + ch_off + wi;\n");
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
    let vr = |r: u32| match (half, vec4) {
        (true, true) => format!("V4(v{r})"),
        (true, false) => format!("V4(v{r}).x"),
        (false, _) => format!("v{r}"),
    };
    push_reg_reduce(&mut s, "s", vec4, regs, wg, |r, acc| {
        if half {
            format!("{acc} += {} - base;", vr(r))
        } else {
            format!("v{r} = v{r} - base; {acc} += v{r};")
        }
    });
    push_wg_sums(&mut s, wg, sg, &[("s_t", "ws", "sum_s")], true, None);
    s.push_str("  let mean_delta = sum_s / m_f;\n");
    push_reg_reduce(&mut s, "q", vec4, regs, wg, |r, acc| {
        let diff =
            if half { format!("({} - base) - mean_delta", vr(r)) } else { format!("v{r} - mean_delta") };
        format!("let d = {diff}; {acc} = fma(d, d, {acc});")
    });
    push_wg_sums(&mut s, wg, sg, &[("q_t", if sg { "wq" } else { "ws" }, "sum_q")], sg, None);

    let _ = write!(
        s,
        "  let mean_c = base + mean_delta; let var_raw = sum_q / m_f;\n\
         \x20 let var_b = select(var_raw, 0.0, var_raw < 0.0); let inv_c = 1.0 / sqrt(var_b + pf(7u));\n\
         \x20 if (lid == 0u) {{\n{FWD_STORE_STATS}  }}\n\
         \x20 let w_c = W[c]; let b_c = B[c];\n\
         \x20 let y_ns = channels * hw; let y_step = step_n * y_ns + step_i; let y_gap = y_ns - hw;\n\
         \x20 wi = lid - n0 * hw; var y_idx = n0 * y_ns + ch_off + wi;\n",
    );
    let act_fn = if vec4 { "bn_act" } else { "bn_act_f32" };
    for r in 0..regs {
        let xh = format!("({} - {}) * inv_c", vr(r), if half { "mean_c" } else { "mean_delta" });
        let y_expr = bn_out_expr(vec4, &format!("{act_fn}({xh} * w_c + b_c)"));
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
    let (g_ref, dx_ref) = if strided { ("g_idx", "dx_idx") } else { ("x_idx", "x_idx") };
    let (steps, gaps) = match (strided, pass2) {
        (true, true) => (
            "x_idx += x_step; g_idx += g_step; dx_idx += dx_step;",
            "x_idx += x_gap; g_idx += g_gap; dx_idx += dx_gap;",
        ),
        (true, false) => ("x_idx += x_step; g_idx += g_step;", "x_idx += x_gap; g_idx += g_gap;"),
        (false, _) => ("x_idx += dx_step;", "x_idx += dx_gap;"),
    };
    let adv = format!("e += {wg}u; wi += step_i; {steps} if (wi >= hw) {{ wi -= hw; {gaps} }}");
    if vec4 {
        let (g0, g1) = if strided { ("gi0", "gi1") } else { ("xi0", "xi1") };
        let (d0, d1) = if strided { ("di0", "di1") } else { ("xi0", "xi1") };
        let save = |k: u8| match (strided, pass2) {
            (true, true) => format!(" let gi{k} = g_idx; let di{k} = dx_idx;"),
            (true, false) => format!(" let gi{k} = g_idx;"),
            (false, _) => String::new(),
        };
        let (pair_op, tail_op) = if pass2 {
            (
                format!(
                    "DX[{d0}] = OUT(scale * (dz0 - db_n - xh0 * dw_n));\n    DX[{d1}] = OUT(scale * (dz1 - db_n - xh1 * dw_n));"
                ),
                format!("DX[{dx_ref}] = OUT(scale * (dz - db_n - xh * dw_n));"),
            )
        } else {
            ("a1 += dz0 + dz1;\n    a2 += dz0 * xh0 + dz1 * xh1;".into(), "a1 += dz; a2 += dz * xh;".into())
        };
        let _ = write!(
            s,
            "  loop {{\n\
             \x20   if (e + {wg}u >= m_u) {{ break; }}\n\
             \x20   let xi0 = x_idx;{}\n    {adv}\n\
             \x20   let xi1 = x_idx;{}\n    {adv}\n\
             \x20   let xv0 = V4(X[xi0]); let gv0 = V4(G[{g0}]);\n\
             \x20   let xv1 = V4(X[xi1]); let gv1 = V4(G[{g1}]);\n\
             \x20   let xh0 = (xv0 - vec4<f32>(m)) * inv; var dz0 = gv0;\n\
             \x20   if (ACT != 0u) {{ dz0 *= bn_act_grad(xh0 * wc + vec4<f32>(bc)); }}\n\
             \x20   let xh1 = (xv1 - vec4<f32>(m)) * inv; var dz1 = gv1;\n\
             \x20   if (ACT != 0u) {{ dz1 *= bn_act_grad(xh1 * wc + vec4<f32>(bc)); }}\n\
             \x20   {pair_op}\n  }}\n\
             \x20 if (e < m_u) {{\n\
             \x20   let xh = (V4(X[x_idx]) - vec4<f32>(m)) * inv; var dz = V4(G[{g_ref}]);\n\
             \x20   if (ACT != 0u) {{ dz *= bn_act_grad(xh * wc + vec4<f32>(bc)); }}\n\
             \x20   {tail_op}\n  }}\n",
            save(0),
            save(1),
        );
    } else {
        let step_op = if pass2 {
            format!("DX[{dx_ref}] = OUT(vec4<f32>(scale * (dz - db_n - xh * dw_n)));")
        } else {
            "a1.x += dz; a2.x += dz * xh;".into()
        };
        let _ = write!(
            s,
            "  loop {{\n    if (e >= m_u) {{ break; }}\n\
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
    let (reg_ty, smem_len) =
        (if vec4 { "vec4<f32>" } else { "f32" }, (if sg { wg / 32 } else { wg }) as usize);
    let mut s = format!(
        "{}{COMMON}{}{}",
        vec_prelude_for(spec),
        wgsl_sh_decls(&["s1", "s2"], "f32", smem_len),
        emit_binds(
            &[("X", "E"), ("G", "E"), ("MEAN", "f32"), ("INVSTD", "f32"), ("W", "f32"), ("B", "f32")],
            &[("DX", "E"), ("DW", "f32"), ("DB", "f32")],
        )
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
            let (off, load) = (
                r * wg,
                if vec4 {
                    format!(
                        "let xh = (V4(X[x_idx]) - vec4<f32>(m)) * inv; var dz = V4(G[{g_ref}]); if (ACT != 0u) {{ dz *= bn_act_grad(xh * wc + vec4<f32>(bc)); }} xh{r} = xh; dz{r} = dz; a1 += dz; a2 += dz * xh;"
                    )
                } else {
                    format!(
                        "let xh = (V4(X[x_idx]).x - m) * inv; var dz = V4(G[{g_ref}]).x; if (ACT != 0u) {{ dz *= bn_act_grad_f32(xh * wc + bc); }} xh{r} = xh; dz{r} = dz; a1.x += dz; a2.x += dz * xh;"
                    )
                },
            );
            let _ = writeln!(s, "  if (lid + {off}u < m_u) {{ {load} }}");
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
    let pairs = [(v1, "s1", "v1"), (v2, "s2", "v2")];
    if sg {
        push_wg_sums(&mut s, wg, true, &pairs, true, Some("DB[c] = v1; DW[c] = v2;"));
        s.push_str("  let db_n = v1 * pf(3u); let dw_n = v2 * pf(3u);\n");
    } else {
        push_wg_sums(
            &mut s,
            wg,
            false,
            &pairs,
            false,
            Some("DB[c] = v1; DW[c] = v2; s1[0] = v1 * pf(3u); s2[0] = v2 * pf(3u);"),
        );
        s.push_str("  workgroupBarrier();\n  let db_n = s1[0]; let dw_n = s2[0];\n");
    }
    s.push_str("  let scale = wc * inv; e = lid; wi = e - n0 * hw;\n");
    if streaming {
        if strided {
            s.push_str("  x_idx = x_off + n0 * x_ns + ch_off + wi; g_idx = g_off + n0 * g_ns + ch_off + wi; var dx_idx = n0 * dx_ns + ch_off + wi;\n");
        } else {
            s.push_str("  x_idx = n0 * dx_ns + ch_off + wi;\n");
        }
        push_bwd_stream_pass(&mut s, wg, vec4, strided, true);
    } else {
        s.push_str("  var dx_idx = n0 * dx_ns + ch_off + wi;\n");
        for r in 0..regs {
            let expr = bn_out_expr(vec4, &format!("scale * (dz{r} - db_n - xh{r} * dw_n)"));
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

pub(super) static FUSED_FWD: KernelDef =
    KernelDef::generated("bn_fused_fwd", &[R, R, R, RW, RW, RW, RW, RW], gen_fused_fwd);
pub(super) static FUSED_BWD: KernelDef =
    KernelDef::generated("bn_fused_bwd", &[R, R, R, R, R, R, RW, RW, RW], gen_fused_bwd);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bn_fused_portable_emits_no_subgroup_tokens() {
        for &(def, act, vec4, run, regs, wg, strided) in &[
            (&FUSED_FWD, 1, true, true, 4, 256, false),
            (&FUSED_FWD, 1, true, true, 4, 512, true),
            (&FUSED_FWD, 1, true, true, 0, 512, false),
            (&FUSED_FWD, 0, false, false, 0, 256, false),
            (&FUSED_BWD, 1, true, false, 8, 256, false),
            (&FUSED_BWD, 1, true, false, 4, 512, true),
            (&FUSED_BWD, 1, true, false, 0, 512, true),
            (&FUSED_BWD, 2, false, false, 0, 256, false),
        ] {
            let mut spec = Spec::new().u32("ACT", act).bool("VEC4", vec4).u32("REGS", regs).u32("WG", wg);
            if def.name == "bn_fused_fwd" {
                spec = spec.bool("RUNNING", run);
            }
            if strided {
                spec = spec.bool("STRIDED", true);
            }
            assert!(fused_fits(&spec), "expected fused_fits for {} {:?}", def.name, spec);
            crate::pipeline::portable_wgsl(def, spec);
        }
        assert!(!fused_fits(&Spec::new().u32("REGS", 1)));
        assert!(!fused_fits(&Spec::new().u32("REGS", 16)));
        assert!(!fused_fits(&Spec::new().u32("WG", 128).u32("REGS", 4)));
        assert!(!fused_fits(&Spec::new().u32("WG", 512).u32("REGS", 8)));
    }
}

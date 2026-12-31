//! WGSL shader generators for fused LayerNorm, RMSNorm, and LayerNorm + AdaLN modulation kernels.

use super::super::{
    WGSL_LANE_SUM, emit_binds, vec_prelude_for, wg_entry, wg256_entry, wg256_reduce_sum_fn, wgsl_1d,
    wgsl_sh_decls, wgsl_sum8_col,
};
use crate::pipeline::Spec;

pub(in crate::kernels) fn param_f32_prelude(vec: bool) -> &'static str {
    if vec {
        "alias PF = vec4<f32>;\nfn PF4(x: PF) -> vec4<f32> { return x; }\nfn PFOUT(v: vec4<f32>) -> PF { return v; }\n"
    } else {
        "alias PF = f32;\nfn PF4(x: PF) -> vec4<f32> { return vec4<f32>(x); }\nfn PFOUT(v: vec4<f32>) -> PF { return v.x; }\n"
    }
}

pub(super) fn param_read_prelude(ty: &str, load_fn: &str, vec: bool, f16: bool) -> String {
    let (elem, expr) = match (vec, f16) {
        (true, false) => ("vec4<f32>", "x"),
        (false, false) => ("f32", "vec4<f32>(x)"),
        (true, true) => ("vec4<f16>", "vec4<f32>(x)"),
        (false, true) => ("f16", "vec4<f32>(f32(x))"),
    };
    format!("alias {ty} = {elem};\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return {expr}; }}\n")
}

const ADALN_PARAMS: [(&str, &str, &str); 4] =
    [("PW", "PW4", "W_F16"), ("PB", "PB4", "B_F16"), ("PSC", "PSC4", "SC_F16"), ("PSH", "PSH4", "SH_F16")];

fn param_read_preludes(s: &Spec, vec: bool, specs: &[(&str, &str, &str)]) -> String {
    let f16 = s.is_f16();
    specs.iter().map(|&(ty, ld, key)| param_read_prelude(ty, ld, vec, f16 && s.get_bool(key))).collect()
}

/// Subgroup sum and maximum reductions for numerically scaled normalization.
pub(in crate::kernels) const REDUCE_EXTRA_SG: &str = "\
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {\n\
    let rs = subgroupAdd(s); let rm = subgroupMax(mx); let sg = min(sgid, 7u);\n\
    if (lane == 0u) { sh_a[sg] = rs; sh_b[sg] = rm; } workgroupBarrier();\n\
    if (lid == 0u) {\n\
        let vs = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));\n\
        let vm = max(max(max(sh_b[0], sh_b[1]), max(sh_b[2], sh_b[3])), max(max(sh_b[4], sh_b[5]), max(sh_b[6], sh_b[7])));\n\
        sh_u = vec2<f32>(vs, vm);\n    }\n    return workgroupUniformLoad(&sh_u);\n}\n\
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {\n\
    let ra = subgroupAdd(a); let rb = subgroupAdd(b); let rc = subgroupAdd(c); let sg = min(sgid, 7u);\n\
    if (lane == 0u) { sh_a[sg] = ra; sh_b[sg] = rb; sh_c[sg] = rc; } workgroupBarrier();\n\
    var va = sh_a[lane & 7u]; var vb = sh_b[lane & 7u]; var vc = sh_c[lane & 7u];\n\
    for (var m = 4u; m > 0u; m >>= 1u) { va += subgroupShuffleXor(va, m); vb += subgroupShuffleXor(vb, m); vc += subgroupShuffleXor(vc, m); }\n\
    return vec3<f32>(va, vb, vc);\n}\n";

/// Workgroup reductions for adapters without subgroups.
pub(in crate::kernels) const REDUCE_EXTRA_PORTABLE: &str = "\
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {\n\
    sh_a[lid] = s; sh_b[lid] = mx; workgroupBarrier();\n\
    for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] = max(sh_b[lid], sh_b[lid + step]); } workgroupBarrier(); }\n\
    if (lid == 0u) { sh_u = vec2<f32>(sh_a[0], sh_b[0]); } return workgroupUniformLoad(&sh_u);\n}\n\
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {\n\
    sh_a[lid] = a; sh_b[lid] = b; sh_c[lid] = c; workgroupBarrier();\n\
    for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] += sh_b[lid + step]; sh_c[lid] += sh_c[lid + step]; } workgroupBarrier(); }\n\
    let res = vec3<f32>(sh_a[0], sh_b[0], sh_c[0]); workgroupBarrier(); return res;\n}\n";

/// Lane-wise reductions and arithmetic for the vectorized row kernels.
pub(in crate::kernels) const LANE_HELPERS: &str = "\
fn lane_amax(v: vec4<f32>) -> f32 { let a = abs(v); if (VEC) { return max(max(a.x, a.y), max(a.z, a.w)); } return a.x; }\n\
fn is_finite1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }\n\
fn is_inf1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }\n\
fn norm_xh(x: vec4<f32>, mean: f32, rstd: f32) -> vec4<f32> {\n\
    if (rstd > 0.0 && rstd < 1e-30) { return (ldexp(x, vec4<i32>(-96i)) - select(vec4<f32>(ldexp(mean, -96i)), vec4<f32>(0.0), RMS)) * ldexp(rstd, 96i); }\n\
    return select(x - vec4<f32>(mean), x, RMS) * rstd;\n}\n";

/// Shared `(32, 8)` column reduction generator for `norm_bwd_dwb`/`param` (`adaln = false`) and
/// `norm_adaln_bwd_ac`/`ac1` (`adaln = true`).
pub(super) fn gen_col_reduce_32x8(spec: &Spec, two_out: bool, adaln: bool) -> String {
    let (pre, pf) = (vec_prelude_for(spec), param_f32_prelude(spec.get_bool("VEC4")));
    let reads: &[(&str, &str)] = if adaln {
        &[("X", "E"), ("G", "E"), ("STATS", "f32")]
    } else {
        &[("X", "E"), ("G", "E"), ("MEAN", "f32"), ("RSTD", "f32")]
    };
    let rws: &[(&str, &str)] = if two_out { &[("OUT_A", "PF"), ("OUT_B", "PF")] } else { &[("OUT_A", "PF")] };
    let (mean_stmt, xh_expr) = if adaln {
        ("", "norm_xh(V4(X[idx]), STATS[row * 2u], STATS[row * 2u + 1u])")
    } else {
        ("var mean = 0.0; if (!RMS) { mean = MEAN[row]; } ", "norm_xh(V4(X[idx]), mean, RSTD[row])")
    };
    let (sh_decls, acc_decls, loop_body, sh_store, reduce_store) = if two_out {
        (
            "var<workgroup> sh_a: array<vec4<f32>, 256>;\nvar<workgroup> sh_b: array<vec4<f32>, 256>;",
            "var aa = vec4<f32>(0.0); var ab = vec4<f32>(0.0);",
            format!("{mean_stmt}aa += gv * {xh_expr}; ab += gv;"),
            "sh_a[slot] = aa; sh_b[slot] = ab;",
            format!(
                "OUT_A[out_i] = PFOUT({}); OUT_B[out_i] = PFOUT({});",
                wgsl_sum8_col("sh_a"),
                wgsl_sum8_col("sh_b")
            ),
        )
    } else {
        (
            "var<workgroup> sh_a: array<vec4<f32>, 256>;",
            "var aa = vec4<f32>(0.0);",
            format!("if (MODE == 0u) {{ {mean_stmt}aa += gv * {xh_expr}; }} else {{ aa += gv; }}"),
            "sh_a[slot] = aa;",
            format!("OUT_A[out_i] = PFOUT({});", wgsl_sum8_col("sh_a")),
        )
    };
    let (rms_const, header_idx, loop_hdr, out_idx) = if adaln {
        (
            "const RMS: bool = false;\n",
            "let batch = pu(0u); let s_len = pu(1u); let units = pu(2u);\n\
             let col_groups = pu(3u); let splits = pu(4u); let chunk = pu(5u);\n\
             let cg = g % col_groups; let rem = g / col_groups; let b = rem % batch; let sidx = rem / batch;\n\
             let col = cg * 32u + lid.x; let limit = s_len;",
            "let row = b * s_len + o;",
            "let out_i = (sidx * batch + b) * units + col;",
        )
    } else {
        (
            "",
            "let outer = pu(0u); let units = pu(1u); let col_groups = pu(2u); let splits = pu(3u); let chunk = pu(4u);\n\
             let sidx = g / col_groups; let col = (g % col_groups) * 32u + lid.x; let limit = outer;",
            "let row = o;",
            "let out_i = sidx * units + col;",
        )
    };
    format!(
        "{pre}{pf}{rms_const}{WGSL_LANE_SUM}{LANE_HELPERS}\n{}{sh_decls}\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x; {header_idx}\n\
             {acc_decls} let valid = sidx < splits && col < units;\n\
             if (valid) {{\n\
                 let start = sidx * chunk; let end = min(start + chunk, limit);\n\
                 for (var o = start + lid.y; o < end; o += 8u) {{ {loop_hdr} let idx = row * units + col; let gv = V4(G[idx]); {loop_body} }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x; {sh_store} workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{ {out_idx} {reduce_store} }}\n\
         }}\n",
        emit_binds(reads, rws),
    )
}

/// Emit the shared row-normalization declarations and reduction helpers.
pub(in crate::kernels) fn row_norm_common(
    s: &Spec,
    rms_false: bool,
    extra_preludes: &str,
    hooks: &str,
    body: &str,
    entry: &str,
) -> String {
    let sg = s.is_subgroups();
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let rms_const = if rms_false { "const RMS: bool = false;\n" } else { "" };
    format!(
        "{}{extra_preludes}{rms_const}const CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
         {}var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{hooks}{body}{}",
        vec_prelude_for(s),
        s.get_bool("CACHE"),
        wgsl_sh_decls(&["sh_a", "sh_b", "sh_c"], "f32", n),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry(entry, sg),
    )
}

/// `norm_warp_fwd_run` for `spec`: `layer_norm_warp_fwd.wgsl`, or its F16 version when `F16_ROW`, with every line that
/// contains a `#` repeated for each of the `COLS` units that a lane holds.
pub(super) fn warp_fwd_body(spec: &Spec) -> String {
    let src = if spec.get_bool("F16_ROW") {
        include_str!("../../shaders/layer_norm_warp_f16_fwd.wgsl")
    } else {
        include_str!("../../shaders/layer_norm_warp_fwd.wgsl")
    };
    let cols = spec.get_u32("COLS", 1);
    let mut out = String::with_capacity(src.len() * 2);
    for line in src.lines().filter(|l| !l.trim_start().starts_with("//")) {
        for c in 0..if line.contains('#') { cols } else { 1 } {
            out.push_str(&line.replace('#', &c.to_string()));
            out.push('\n');
        }
    }
    out
}

pub(super) fn gen_row_norm_fwd(s: &Spec, adaln: bool) -> String {
    let pre = param_read_preludes(s, s.get_bool("VEC4"), &ADALN_PARAMS[..if adaln { 4 } else { 2 }]);
    let (binds, row_init, wr_st, adaln_out) = if adaln {
        (
            emit_binds(
                &[("X", "E"), ("W", "PW"), ("B", "PB"), ("SC", "PSC"), ("SH", "PSH")],
                &[("Y", "E"), ("STATS", "f32")],
            ),
            "let b = row / pu(5u); return NormFwdRow(pf(2u), pf(3u), pf(4u), pu(6u) + b * pu(7u), pu(8u) + b * pu(9u), 0u, 0u);",
            "STATS[row * 2u] = mean; STATS[row * 2u + 1u] = rstd;",
            " if (HAS_SC) { v *= vec4<f32>(1.0) + PSC4(SC[r.a + idx]); } if (HAS_SH) { v += PSH4(SH[r.b + idx]); }",
        )
    } else {
        (
            emit_binds(
                &[("X", "E"), ("W", "PW"), ("B", "PB")],
                &[("Y", "E"), ("MEAN", "f32"), ("RSTD", "f32")],
            ),
            "return NormFwdRow(pf(2u), pf(3u), pf(4u), 0u, 0u, 0u, 0u);",
            "if (!RMS) { MEAN[row] = mean; } RSTD[row] = rstd;",
            "",
        )
    };
    let warp = s.get_bool("WARP_ROW");
    let load_hook = if warp {
        "fn norm_load_in(idx: u32, u: u32, r: NormFwdRow) -> vec4<f32> { return V4(X[idx]); }\n"
    } else {
        ""
    };
    let hooks = format!(
        "{binds}struct NormFwdRow {{ inv_m: f32, eps: f32, eps_sqrt: f32, a: u32, b: u32, c: u32, d: u32 }};\n\
         fn norm_fwd_row(row: u32) -> NormFwdRow {{ {row_init} }}\n\
         {load_hook}\
         fn norm_write_stats(row: u32, mean: f32, rstd_s: f32, scale_pow: f32, shift_s: i32, need_scale: bool) {{\n\
           let rstd = select(rstd_s, ldexp(rstd_s, shift_s), need_scale); {wr_st}\n}}\n\
         fn norm_apply_out(xh: vec4<f32>, idx: u32, r: NormFwdRow) -> E {{\n\
           var v = xh; if (HAS_W) {{ v *= PW4(W[idx]); }} if (HAS_B) {{ v += PB4(B[idx]); }}{adaln_out} return OUT(v);\n}}\n"
    );
    if warp {
        let rms_const = if adaln { "const RMS: bool = false;\n" } else { "" };
        format!(
            "{}{pre}{rms_const}{WGSL_LANE_SUM}{LANE_HELPERS}{hooks}{}{}",
            vec_prelude_for(s),
            warp_fwd_body(s),
            wg_entry(64, "norm_warp_fwd_run", true),
        )
    } else {
        row_norm_common(
            s,
            adaln,
            &pre,
            &hooks,
            include_str!("../../shaders/layer_norm_fwd.wgsl"),
            "norm_fwd_run",
        )
    }
}

pub(super) fn gen_row_norm_bwd_dx(s: &Spec, adaln: bool) -> String {
    let pre = param_read_preludes(
        s,
        s.get_bool("VEC4"),
        &[ADALN_PARAMS[0], ADALN_PARAMS[2]][..if adaln { 2 } else { 1 }],
    );
    let (reads, sc_b, ld_st, sc_mul): (&[(&str, &str)], _, _, _) = if adaln {
        (
            &[("X", "E"), ("G", "E"), ("W", "PW"), ("SC", "PSC"), ("STATS", "f32")],
            "pu(4u) + (row / pu(3u)) * pu(5u)",
            "return vec3<f32>(STATS[row * 2u], STATS[row * 2u + 1u], 1.0);",
            " if (HAS_SC) { v *= vec4<f32>(1.0) + PSC4(SC[r.a + idx]); }",
        )
    } else {
        (
            &[("X", "E"), ("G", "E"), ("W", "PW"), ("MEAN", "f32"), ("RSTD", "f32")],
            "0u",
            "var m = 0.0; if (!RMS) { m = MEAN[row]; } return vec3<f32>(m, RSTD[row], 1.0);",
            "",
        )
    };
    let hooks = format!(
        "{}struct NormBwdRow {{ inv_m: f32, a: u32, b: u32, c: u32, d: u32 }};\n\
         fn norm_bwd_row(row: u32) -> NormBwdRow {{ return NormBwdRow(pf(2u), {sc_b}, 0u, 0u, 0u); }}\n\
         fn norm_bwd_stats(row: u32) -> vec3<f32> {{ {ld_st} }}\n\
         fn norm_bwd_xh(x: vec4<f32>, st: vec3<f32>) -> vec4<f32> {{ return norm_xh(x, st.x, st.y); }}\n\
         fn norm_bwd_gw(xh: vec4<f32>, g: vec4<f32>, idx: u32, r: NormBwdRow) -> vec4<f32> {{\n\
           var v = g;{sc_mul} if (HAS_W) {{ v *= PW4(W[idx]); }} return v;\n}}\n\
         fn norm_bwd_out(d: vec4<f32>, st: vec3<f32>) -> E {{ return OUT(st.y * d); }}\n",
        emit_binds(reads, &[("DX", "E")])
    );
    row_norm_common(
        s,
        adaln,
        &pre,
        &hooks,
        include_str!("../../shaders/layer_norm_bwd_dx.wgsl"),
        "norm_bwd_dx_run",
    )
}

/// Finishing pass combining split partials `PA`/`PC [splits, B, units]` with optional `W`/`B`
/// into `DSC` (`w * sum(A) + b * sum(C)`) and/or `DSH` (`sum(C)`).
pub(super) fn gen_adaln_bwd_mod_finish(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    let pre = format!("{}{}\n", param_f32_prelude(vec), param_read_preludes(spec, vec, &ADALN_PARAMS[..2]));
    format!(
        "{pre}{}",
        wgsl_1d(
            &[("PA", "PF"), ("PC", "PF"), ("W", "PW"), ("B", "PB")],
            &[("DSC", "PF"), ("DSH", "PF")],
            "",
            "(pu(0u) * pu(1u))",
            "  let units = pu(1u); let splits = pu(2u); let total = pu(0u) * units;\n\
             \x20 let col = i % units; var sa = vec4<f32>(0.0); var sc = vec4<f32>(0.0);\n\
             \x20 let need_a = (MODE & 1u) != 0u; let need_c = (MODE & 2u) != 0u || (need_a && HAS_B);\n\
             \x20 for (var sp = 0u; sp < splits; sp += 1u) { let p = sp * total + i; if (need_a) { sa += PF4(PA[p]); } if (need_c) { sc += PF4(PC[p]); } }\n\
             \x20 if (need_a) { var v = sa; if (HAS_W) { v *= PW4(W[col]); } if (HAS_B) { v += PB4(B[col]) * sc; } DSC[i] = PFOUT(v); }\n\
             \x20 if ((MODE & 2u) != 0u) { DSH[i] = PFOUT(sc); }\n",
        )
    )
}

/// Finishing pass reducing `PA`/`PC [splits, B, units]` across `(splits, B)` weighted by `(1 + scale)`
/// into `DW [units]` and/or `DB [units]`.
pub(super) fn gen_adaln_bwd_wb_finish(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    format!(
        "{}{}\n{}{}\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x; let batch = pu(0u); let units = pu(1u); let splits = pu(2u);\n\
             let sc_off = pu(3u); let sc_stride = pu(4u); let col = g * 32u + lid.x;\n\
             var aw = vec4<f32>(0.0); var ab = vec4<f32>(0.0); let valid = col < units;\n\
             if (valid) {{ let total_sb = splits * batch;\n\
                 for (var sb = lid.y; sb < total_sb; sb += 8u) {{\n\
                     var sf = vec4<f32>(1.0); if (HAS_SC) {{ sf += PSC4(SC[sc_off + (sb % batch) * sc_stride + col]); }}\n\
                     let p = sb * units + col; if ((MODE & 1u) != 0u) {{ aw += sf * PF4(PA[p]); }} if ((MODE & 2u) != 0u) {{ ab += sf * PF4(PC[p]); }}\n\
                 }}\n             }}\n\
             let slot = lid.y * 32u + lid.x; sh_w[slot] = aw; sh_b[slot] = ab; workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{ if ((MODE & 1u) != 0u) {{ DW[col] = PFOUT({}); }} if ((MODE & 2u) != 0u) {{ DB[col] = PFOUT({}); }} }}\n\
         }}\n",
        param_f32_prelude(vec),
        param_read_preludes(spec, vec, &ADALN_PARAMS[2..3]),
        emit_binds(&[("PA", "PF"), ("PC", "PF"), ("SC", "PSC")], &[("DW", "PF"), ("DB", "PF")]),
        wgsl_sh_decls(&["sh_w", "sh_b"], "vec4<f32>", 256),
        wgsl_sum8_col("sh_w"),
        wgsl_sum8_col("sh_b"),
    )
}

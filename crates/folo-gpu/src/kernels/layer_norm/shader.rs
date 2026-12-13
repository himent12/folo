//! WGSL shader generators for fused LayerNorm, RMSNorm, and LayerNorm + AdaLN modulation kernels.

use super::super::{WGSL_LANE_SUM, emit_binds, vec_prelude_for, wg256_entry, wg256_reduce_sum_fn};
use crate::pipeline::Spec;

pub(super) fn param_f32_prelude(vec: bool) -> &'static str {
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

pub(in crate::kernels) const REDUCE_EXTRA_SG: &str = r#"
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {
    let rs = subgroupAdd(s); let rm = subgroupMax(mx);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = rs; sh_b[sg] = rm; }
    workgroupBarrier();
    if (lid == 0u) {
        let vs = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));
        let vm = max(max(max(sh_b[0], sh_b[1]), max(sh_b[2], sh_b[3])), max(max(sh_b[4], sh_b[5]), max(sh_b[6], sh_b[7])));
        sh_u = vec2<f32>(vs, vm);
    }
    return workgroupUniformLoad(&sh_u);
}
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {
    let ra = subgroupAdd(a); let rb = subgroupAdd(b); let rc = subgroupAdd(c);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = ra; sh_b[sg] = rb; sh_c[sg] = rc; }
    workgroupBarrier();
    var va = sh_a[lane & 7u]; var vb = sh_b[lane & 7u]; var vc = sh_c[lane & 7u];
    for (var m = 4u; m > 0u; m >>= 1u) {
        va += subgroupShuffleXor(va, m); vb += subgroupShuffleXor(vb, m); vc += subgroupShuffleXor(vc, m);
    }
    return vec3<f32>(va, vb, vc);
}
"#;

pub(in crate::kernels) const REDUCE_EXTRA_PORTABLE: &str = r#"
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {
    sh_a[lid] = s; sh_b[lid] = mx;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] = max(sh_b[lid], sh_b[lid + step]); }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u = vec2<f32>(sh_a[0], sh_b[0]); }
    return workgroupUniformLoad(&sh_u);
}
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {
    sh_a[lid] = a; sh_b[lid] = b; sh_c[lid] = c;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] += sh_b[lid + step]; sh_c[lid] += sh_c[lid + step]; }
        workgroupBarrier();
    }
    let res = vec3<f32>(sh_a[0], sh_b[0], sh_c[0]);
    workgroupBarrier();
    return res;
}
"#;

pub(in crate::kernels) const LANE_HELPERS: &str = r#"
fn lane_amax(v: vec4<f32>) -> f32 {
    let a = abs(v);
    if (VEC) { return max(max(a.x, a.y), max(a.z, a.w)); }
    return a.x;
}
fn is_finite1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }
fn is_inf1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
fn norm_xh(x: vec4<f32>, mean: f32, rstd: f32) -> vec4<f32> {
    if (rstd > 0.0 && rstd < 1e-30) {
        let xs = ldexp(x, vec4<i32>(-96i));
        let ms = select(vec4<f32>(ldexp(mean, -96i)), vec4<f32>(0.0), RMS);
        return (xs - ms) * ldexp(rstd, 96i);
    }
    let xc = select(x - vec4<f32>(mean), x, RMS);
    return xc * rstd;
}
"#;

fn sum8(sh: &str) -> String {
    format!(
        "(({sh}[lid.x] + {sh}[32u + lid.x]) + ({sh}[64u + lid.x] + {sh}[96u + lid.x])) \
         + (({sh}[128u + lid.x] + {sh}[160u + lid.x]) + ({sh}[192u + lid.x] + {sh}[224u + lid.x]))"
    )
}

/// Shared `(32, 8)` column reduction generator for `norm_bwd_dwb`/`param` (`adaln = false`) and
/// `norm_adaln_bwd_ac`/`ac1` (`adaln = true`).
fn gen_col_reduce_32x8(spec: &Spec, two_out: bool, adaln: bool) -> String {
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
            format!("OUT_A[out_i] = PFOUT({}); OUT_B[out_i] = PFOUT({});", sum8("sh_a"), sum8("sh_b")),
        )
    } else {
        (
            "var<workgroup> sh_a: array<vec4<f32>, 256>;",
            "var aa = vec4<f32>(0.0);",
            format!("if (MODE == 0u) {{ {mean_stmt}aa += gv * {xh_expr}; }} else {{ aa += gv; }}"),
            "sh_a[slot] = aa;",
            format!("OUT_A[out_i] = PFOUT({});", sum8("sh_a")),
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
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x;\n\
             {header_idx}\n\
             {acc_decls}\n\
             let valid = sidx < splits && col < units;\n\
             if (valid) {{\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, limit);\n\
                 for (var o = start + lid.y; o < end; o += 8u) {{\n\
                     {loop_hdr}\n\
                     let idx = row * units + col;\n\
                     let gv = V4(G[idx]);\n\
                     {loop_body}\n\
                 }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x;\n\
             {sh_store}\n\
             workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{\n\
                 {out_idx}\n\
                 {reduce_store}\n\
             }}\n\
         }}\n",
        emit_binds(reads, rws),
    )
}

pub(super) fn gen_bwd_dwb(spec: &Spec, two_out: bool) -> String {
    gen_col_reduce_32x8(spec, two_out, false)
}

pub(super) fn gen_adaln_bwd_ac(spec: &Spec, two_out: bool) -> String {
    gen_col_reduce_32x8(spec, two_out, true)
}

fn row_norm_common(
    s: &Spec,
    adaln: bool,
    extra_preludes: &str,
    hooks: &str,
    body: &str,
    entry: &str,
) -> String {
    let sg = s.is_subgroups();
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let rms_const = if adaln { "const RMS: bool = false;\n" } else { "" };
    format!(
        "{}{extra_preludes}{rms_const}const CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{hooks}{body}{}",
        vec_prelude_for(s),
        s.get_bool("CACHE"),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry(entry, sg),
    )
}

pub(super) fn gen_row_norm_fwd(s: &Spec, adaln: bool) -> String {
    let (vec, f16) = (s.get_bool("VEC4"), s.is_f16());
    let mut pre = param_read_prelude("PW", "PW4", vec, f16 && s.get_bool("W_F16"));
    pre.push_str(&param_read_prelude("PB", "PB4", vec, f16 && s.get_bool("B_F16")));
    let hooks = if adaln {
        pre.push_str(&param_read_prelude("PSC", "PSC4", vec, f16 && s.get_bool("SC_F16")));
        pre.push_str(&param_read_prelude("PSH", "PSH4", vec, f16 && s.get_bool("SH_F16")));
        format!(
            "{}fn row_bases(row: u32) -> vec2<u32> {{ let b = row / pu(5u); return vec2<u32>(pu(6u) + b * pu(7u), pu(8u) + b * pu(9u)); }}\n\
             fn write_stats(row: u32, mean: f32, rstd: f32) {{ STATS[row * 2u] = mean; STATS[row * 2u + 1u] = rstd; }}\n\
             fn apply_out(xh: vec4<f32>, idx: u32, sc_base: u32, sh_base: u32) -> E {{\n\
               var v = xh; if (HAS_W) {{ v *= PW4(W[idx]); }} if (HAS_B) {{ v += PB4(B[idx]); }}\n\
               if (HAS_SC) {{ v *= vec4<f32>(1.0) + PSC4(SC[sc_base + idx]); }}\n\
               if (HAS_SH) {{ v += PSH4(SH[sh_base + idx]); }} return OUT(v);\n}}\n",
            emit_binds(
                &[("X", "E"), ("W", "PW"), ("B", "PB"), ("SC", "PSC"), ("SH", "PSH")],
                &[("Y", "E"), ("STATS", "f32")]
            )
        )
    } else {
        format!(
            "{}fn row_bases(row: u32) -> vec2<u32> {{ return vec2<u32>(0u); }}\n\
             fn write_stats(row: u32, mean: f32, rstd: f32) {{ if (!RMS) {{ MEAN[row] = mean; }} RSTD[row] = rstd; }}\n\
             fn apply_out(xh: vec4<f32>, idx: u32, sc_base: u32, sh_base: u32) -> E {{\n\
               var v = xh; if (HAS_W) {{ v *= PW4(W[idx]); }} if (HAS_B) {{ v += PB4(B[idx]); }} return OUT(v);\n}}\n",
            emit_binds(
                &[("X", "E"), ("W", "PW"), ("B", "PB")],
                &[("Y", "E"), ("MEAN", "f32"), ("RSTD", "f32")]
            )
        )
    };
    row_norm_common(s, adaln, &pre, &hooks, include_str!("../../shaders/layer_norm_fwd.wgsl"), "norm_fwd_run")
}

pub(super) fn gen_row_norm_bwd_dx(s: &Spec, adaln: bool) -> String {
    let (vec, f16) = (s.get_bool("VEC4"), s.is_f16());
    let mut pre = param_read_prelude("PW", "PW4", vec, f16 && s.get_bool("W_F16"));
    let hooks = if adaln {
        pre.push_str(&param_read_prelude("PSC", "PSC4", vec, f16 && s.get_bool("SC_F16")));
        format!(
            "{}fn row_sc_base(row: u32) -> u32 {{ return pu(4u) + (row / pu(3u)) * pu(5u); }}\n\
             fn load_stats(row: u32) -> vec2<f32> {{ return vec2<f32>(STATS[row * 2u], STATS[row * 2u + 1u]); }}\n\
             fn apply_gw(g: vec4<f32>, idx: u32, sc_base: u32) -> vec4<f32> {{\n\
               var v = g; if (HAS_SC) {{ v *= vec4<f32>(1.0) + PSC4(SC[sc_base + idx]); }} if (HAS_W) {{ v *= PW4(W[idx]); }} return v;\n}}\n",
            emit_binds(
                &[("X", "E"), ("G", "E"), ("W", "PW"), ("SC", "PSC"), ("STATS", "f32")],
                &[("DX", "E")]
            )
        )
    } else {
        format!(
            "{}fn row_sc_base(row: u32) -> u32 {{ return 0u; }}\n\
             fn load_stats(row: u32) -> vec2<f32> {{ var m = 0.0; if (!RMS) {{ m = MEAN[row]; }} return vec2<f32>(m, RSTD[row]); }}\n\
             fn apply_gw(g: vec4<f32>, idx: u32, sc_base: u32) -> vec4<f32> {{\n\
               var v = g; if (HAS_W) {{ v *= PW4(W[idx]); }} return v;\n}}\n",
            emit_binds(
                &[("X", "E"), ("G", "E"), ("W", "PW"), ("MEAN", "f32"), ("RSTD", "f32")],
                &[("DX", "E")]
            )
        )
    };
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
    let (vec, f16) = (spec.get_bool("VEC4"), spec.is_f16());
    format!(
        "{}{}{}\n{}\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
             let idx = linear_id(wid, nwg, lid, 256u);\n\
             let batch = pu(0u); let units = pu(1u); let splits = pu(2u); let total = batch * units;\n\
             if (idx >= total) {{ return; }}\n\
             let col = idx % units;\n\
             var sa = vec4<f32>(0.0); var sc = vec4<f32>(0.0);\n\
             let need_a = (MODE & 1u) != 0u; let need_c = (MODE & 2u) != 0u || (need_a && HAS_B);\n\
             for (var sp = 0u; sp < splits; sp += 1u) {{\n\
                 let p = sp * total + idx;\n\
                 if (need_a) {{ sa += PF4(PA[p]); }}\n\
                 if (need_c) {{ sc += PF4(PC[p]); }}\n\
             }}\n\
             if ((MODE & 1u) != 0u) {{\n\
                 var v = sa; if (HAS_W) {{ v *= PW4(W[col]); }} if (HAS_B) {{ v += PB4(B[col]) * sc; }}\n\
                 DSC[idx] = PFOUT(v);\n\
             }}\n\
             if ((MODE & 2u) != 0u) {{ DSH[idx] = PFOUT(sc); }}\n\
         }}\n",
        param_f32_prelude(vec),
        param_read_prelude("PW", "PW4", vec, f16 && spec.get_bool("W_F16")),
        param_read_prelude("PB", "PB4", vec, f16 && spec.get_bool("B_F16")),
        emit_binds(&[("PA", "PF"), ("PC", "PF"), ("W", "PW"), ("B", "PB")], &[("DSC", "PF"), ("DSH", "PF")]),
    )
}

/// Finishing pass reducing `PA`/`PC [splits, B, units]` across `(splits, B)` weighted by `(1 + scale)`
/// into `DW [units]` and/or `DB [units]`.
pub(super) fn gen_adaln_bwd_wb_finish(spec: &Spec) -> String {
    let (vec, f16) = (spec.get_bool("VEC4"), spec.is_f16());
    format!(
        "{}{}\n{}\
         var<workgroup> sh_w: array<vec4<f32>, 256>;\nvar<workgroup> sh_b: array<vec4<f32>, 256>;\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x;\n\
             let batch = pu(0u); let units = pu(1u); let splits = pu(2u); let sc_off = pu(3u); let sc_stride = pu(4u);\n\
             let col = g * 32u + lid.x;\n\
             var aw = vec4<f32>(0.0); var ab = vec4<f32>(0.0);\n\
             let valid = col < units;\n\
             if (valid) {{\n\
                 let total_sb = splits * batch;\n\
                 for (var sb = lid.y; sb < total_sb; sb += 8u) {{\n\
                     let b = sb % batch;\n\
                     var sf = vec4<f32>(1.0); if (HAS_SC) {{ sf += PSC4(SC[sc_off + b * sc_stride + col]); }}\n\
                     let p = sb * units + col;\n\
                     if ((MODE & 1u) != 0u) {{ aw += sf * PF4(PA[p]); }}\n\
                     if ((MODE & 2u) != 0u) {{ ab += sf * PF4(PC[p]); }}\n\
                 }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x;\n\
             sh_w[slot] = aw; sh_b[slot] = ab;\n\
             workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{\n\
                 if ((MODE & 1u) != 0u) {{ DW[col] = PFOUT({}); }}\n\
                 if ((MODE & 2u) != 0u) {{ DB[col] = PFOUT({}); }}\n\
             }}\n\
         }}\n",
        param_f32_prelude(vec),
        param_read_prelude("PSC", "PSC4", vec, f16 && spec.get_bool("SC_F16")),
        emit_binds(&[("PA", "PF"), ("PC", "PF"), ("SC", "PSC")], &[("DW", "PF"), ("DB", "PF")]),
        sum8("sh_w"),
        sum8("sh_b"),
    )
}

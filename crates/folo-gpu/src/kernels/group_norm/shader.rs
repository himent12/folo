//! WGSL shader generators for fused GroupNorm (+ optional FiLM + optional GELU/SiLU) kernels.

use std::fmt::Write as _;

use crate::kernels::layer_norm::{LANE_HELPERS, REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG};
use crate::kernels::{
    WGSL_LANE_SUM, emit_binds, scalar_io, vec_prelude_for, wg256_entry, wg256_reduce_sum_fn,
    wg256_reduce_sums,
};
use crate::pipeline::Spec;

pub(super) const GN_XH_HELPER: &str = "
fn gn_xh(x: vec4<f32>, mean: f32, rstd_s: f32, scale: f32) -> vec4<f32> {
    if (scale != 1.0) { return (x * scale - vec4<f32>(mean * scale)) * rstd_s; }
    return (x - vec4<f32>(mean)) * rstd_s;
}
";

pub(super) fn gn_param_preludes(s: &Spec, has_b: bool, has_film: bool) -> String {
    let f16 = s.is_f16();
    let mut out = scalar_io("PW_S", "PWS", None, f16 && s.get_bool("W_F16"));
    if has_b {
        out.push_str(&scalar_io("PB_S", "PBS", None, f16 && s.get_bool("B_F16")));
    }
    if has_film {
        out.push_str(&scalar_io("PFS_S", "PFSS", None, f16 && s.get_bool("FS_F16")));
        out.push_str(&scalar_io("PFB_S", "PFBS", None, f16 && s.get_bool("FB_F16")));
    }
    out
}

pub(super) fn gn_dx_reads(
    has_b: bool,
    has_film: bool,
    tail: (&'static str, &'static str),
) -> Vec<(&'static str, &'static str)> {
    let mut r = vec![("X", "E"), ("G", "E"), ("W", "PW_S")];
    if has_b {
        r.push(("B", "PB_S"));
    }
    if has_film {
        r.extend([("FS", "PFS_S"), ("FB", "PFB_S")]);
    }
    r.push(tail);
    r
}

/// WGSL activation forward (`gn_act_fwd`) and backward (`gn_act_bwd`) matching `kernels::ew` semantics.
pub(super) fn act_prelude(act: u32, need_bwd: bool) -> &'static str {
    match (act, need_bwd) {
        (0, false) => "fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> { return x; }\n",
        (0, true) => "fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> { return g; }\n",
        (1, false) => {
            "fn gn_isnan4(x: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }\n\
             fn gn_tanh4(x: vec4<f32>) -> vec4<f32> { return select(select(tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0))), sign(x), abs(x) >= vec4<f32>(9.0)), x, gn_isnan4(x)); }\n\
             fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> {\n\
                 let xc = clamp(x, vec4<f32>(-10.0), vec4<f32>(10.0));\n\
                 let u = 0.7978845608028654 * (xc + 0.044715 * xc * xc * xc);\n\
                 let raw = 0.5 * xc * (vec4<f32>(1.0) + gn_tanh4(u));\n\
                 let sat = select(vec4<f32>(0.0), x, x >= vec4<f32>(0.0));\n\
                 return select(select(raw, sat, abs(x) >= vec4<f32>(10.0)), x, gn_isnan4(x));\n\
             }\n"
        }
        (1, true) => {
            "fn gn_isnan4(x: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }\n\
             fn gn_tanh4(x: vec4<f32>) -> vec4<f32> { return select(select(tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0))), sign(x), abs(x) >= vec4<f32>(9.0)), x, gn_isnan4(x)); }\n\
             fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> {\n\
                 let xc = clamp(x, vec4<f32>(-10.0), vec4<f32>(10.0)); let x2 = xc * xc;\n\
                 let u = 0.7978845608028654 * (xc + 0.044715 * x2 * xc);\n\
                 let t = gn_tanh4(u); let e = exp(max(-2.0 * abs(u), vec4<f32>(-104.0)));\n\
                 let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e); let sech2 = min(4.0 * e * r * r, vec4<f32>(1.0));\n\
                 let du = 0.7978845608028654 * (vec4<f32>(1.0) + 0.134145 * x2);\n\
                 let raw = 0.5 * (vec4<f32>(1.0) + t + xc * sech2 * du);\n\
                 let sat = select(vec4<f32>(0.0), vec4<f32>(1.0), x >= vec4<f32>(0.0));\n\
                 return g * select(select(raw, sat, abs(x) >= vec4<f32>(10.0)), x, gn_isnan4(x));\n\
             }\n"
        }
        (_, false) => {
            "// Compute `(x * e) * r` for x < 0 to match `adagn_act` bit-for-bit and avoid the observed NVIDIA Vulkan Tier-2 reassociation.\n\
             fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> { let e = exp(-abs(x)); let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e); return select(x * e, x, x >= vec4<f32>(0.0)) * r; }\n"
        }
        (_, true) => {
            "fn gn_sigm4(x: vec4<f32>) -> vec4<f32> { let e = exp(-abs(x)); let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e); return select(e * r, r, x >= vec4<f32>(0.0)); }\n\
             fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> { let s = gn_sigm4(x); return g * (s + x * s * (vec4<f32>(1.0) - s)); }\n"
        }
    }
}

pub(super) fn gen_apply_affine(has_film: bool) -> String {
    let skip = if has_film { "!HAS_W && !HAS_B && !HAS_FS && !HAS_FB" } else { "!HAS_W && !HAS_B" };
    let single_film = if has_film {
        "        if (HAS_FS) { v *= 1.0 + PFSS(FS[fs_base + c]); }\n        if (HAS_FB) { v += vec4<f32>(PFBS(FB[fb_base + c])); }\n"
    } else {
        ""
    };
    let quad_film = if has_film {
        "        if (HAS_FS) { v *= vec4<f32>(1.0 + PFSS(FS[fs_base + c0]), 1.0 + PFSS(FS[fs_base + c1]), 1.0 + PFSS(FS[fs_base + c2]), 1.0 + PFSS(FS[fs_base + c3])); }\n\
         \x20       if (HAS_FB) { v += vec4<f32>(PFBS(FB[fb_base + c0]), PFBS(FB[fb_base + c1]), PFBS(FB[fb_base + c2]), PFBS(FB[fb_base + c3])); }\n"
    } else {
        ""
    };
    format!(
        "fn apply_affine(xh: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> E {{\n\
             var v = xh;\n\
             if ({skip}) {{ return OUT(gn_act_fwd(v)); }}\n\
             if (!VEC || HW_VEC4) {{\n\
                 let c = g_base_c + unit / hw_or_hwu;\n\
                 if (HAS_W) {{ v *= PWS(W[c]); }}\n\
                 if (HAS_B) {{ v += vec4<f32>(PBS(B[c])); }}\n\
                 {single_film}\
                 return OUT(gn_act_fwd(v));\n\
             }}\n\
             let e0 = unit * 4u; let cg0 = e0 / hw_or_hwu; let s0 = e0 - cg0 * hw_or_hwu;\n\
             if (s0 + 3u < hw_or_hwu) {{\n\
                 let c = g_base_c + cg0;\n\
                 if (HAS_W) {{ v *= PWS(W[c]); }}\n\
                 if (HAS_B) {{ v += vec4<f32>(PBS(B[c])); }}\n\
                 {single_film}\
             }} else {{\n\
                 let c0 = g_base_c + cg0; let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;\n\
                 let c2 = g_base_c + (e0 + 2u) / hw_or_hwu; let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;\n\
                 if (HAS_W) {{ v *= vec4<f32>(PWS(W[c0]), PWS(W[c1]), PWS(W[c2]), PWS(W[c3])); }}\n\
                 if (HAS_B) {{ v += vec4<f32>(PBS(B[c0]), PBS(B[c1]), PBS(B[c2]), PBS(B[c3])); }}\n\
                 {quad_film}\
             }}\n\
             return OUT(gn_act_fwd(v));\n\
         }}\n"
    )
}

pub(super) fn gen_eval_gw(has_b: bool, has_film: bool, has_act: bool) -> String {
    let mut s = String::from(
        "fn eval_gw(xh: vec4<f32>, g: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> vec4<f32> {\n",
    );
    if !has_act && !has_film {
        s.push_str(
            "    if (!HAS_W) { return g; }\n\
             \x20   if (!VEC || HW_VEC4) { return g * PWS(W[g_base_c + unit / hw_or_hwu]); }\n\
             \x20   let e0 = unit * 4u; let cg0 = e0 / hw_or_hwu; let s0 = e0 - cg0 * hw_or_hwu;\n\
             \x20   if (s0 + 3u < hw_or_hwu) { return g * PWS(W[g_base_c + cg0]); }\n\
             \x20   return g * vec4<f32>(PWS(W[g_base_c + cg0]), PWS(W[g_base_c + (e0 + 1u) / hw_or_hwu]),\n\
             \x20                        PWS(W[g_base_c + (e0 + 2u) / hw_or_hwu]), PWS(W[g_base_c + (e0 + 3u) / hw_or_hwu]));\n}\n",
        );
        return s;
    }
    let load_v = |single: bool, expr_for: &dyn Fn(&str) -> String| -> String {
        if single {
            format!("vec4<f32>({})", expr_for("c"))
        } else {
            format!(
                "vec4<f32>({}, {}, {}, {})",
                expr_for("c0"),
                expr_for("c1"),
                expr_for("c2"),
                expr_for("c3")
            )
        }
    };
    let body_for = |single: bool| -> String {
        let mut b = format!(
            "    var wv = vec4<f32>(1.0); if (HAS_W) {{ wv = {}; }}\n",
            load_v(single, &|c| format!("PWS(W[{c}])"))
        );
        if has_b {
            let _ = writeln!(
                b,
                "    var bv = vec4<f32>(0.0); if (HAS_B) {{ bv = {}; }}",
                load_v(single, &|c| format!("PBS(B[{c}])"))
            );
        }
        if has_film {
            let _ = writeln!(
                b,
                "    var sf = vec4<f32>(1.0); if (HAS_FS) {{ sf = {}; }}",
                load_v(single, &|c| format!("1.0 + PFSS(FS[fs_base + {c}])"))
            );
            let _ = writeln!(
                b,
                "    var tf = vec4<f32>(0.0); if (HAS_FB) {{ tf = {}; }}",
                load_v(single, &|c| format!("PFBS(FB[fb_base + {c}])"))
            );
        }
        if has_act {
            b.push_str("    var z = xh; if (HAS_W) { z *= wv; }\n");
            if has_b {
                b.push_str("    if (HAS_B) { z += bv; }\n");
            }
            if has_film {
                b.push_str("    if (HAS_FS) { z *= sf; } if (HAS_FB) { z += tf; }\n");
            }
            b.push_str("    var gw = gn_act_bwd(g, z);\n");
        } else {
            b.push_str("    var gw = g;\n");
        }
        if has_film {
            b.push_str("    if (HAS_FS) { gw *= sf; }\n");
        }
        b.push_str("    if (HAS_W) { gw *= wv; }\n    return gw;\n");
        b
    };
    let (single_body, quad_body) = (body_for(true), body_for(false));
    let _ = write!(
        s,
        "    if (!VEC || HW_VEC4) {{\n        let c = g_base_c + unit / hw_or_hwu;\n{single_body}    }}\n\
         \x20   let e0 = unit * 4u; let cg0 = e0 / hw_or_hwu; let s0 = e0 - cg0 * hw_or_hwu;\n\
         \x20   if (s0 + 3u < hw_or_hwu) {{\n        let c = g_base_c + cg0;\n{single_body}    }}\n\
         \x20   let c0 = g_base_c + cg0; let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;\n\
         \x20   let c2 = g_base_c + (e0 + 2u) / hw_or_hwu; let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;\n{quad_body}}}\n"
    );
    s
}

fn gn_row_prelude(
    s: &Spec,
    (has_b, has_film, need_bwd): (bool, bool, bool),
    binds: &str,
    helper: &str,
    body: &str,
    entry: &str,
) -> String {
    let (sg, act) = (s.is_subgroups(), s.get_u32("ACT", 0));
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    format!(
        "{}{}const CACHE_ROW: bool = {};\nconst HAS_FILM: bool = {has_film};\nconst RMS: bool = false;\n\
         {}{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\
         var<workgroup> sh_a: array<f32, {n}>;\nvar<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\nvar<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{binds}{helper}{body}{}",
        vec_prelude_for(s),
        gn_param_preludes(s, has_b, has_film),
        s.get_bool("CACHE"),
        act_prelude(act, need_bwd),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry(entry, sg),
    )
}

pub(super) fn gen_gn_fwd(s: &Spec, has_film: bool) -> String {
    let mut reads = vec![("X", "E"), ("W", "PW_S"), ("B", "PB_S")];
    if has_film {
        reads.extend([("FS", "PFS_S"), ("FB", "PFB_S")]);
    }
    let binds = emit_binds(&reads, &[("Y", "E"), ("STATS", "f32")]);
    gn_row_prelude(
        s,
        (true, has_film, false),
        &binds,
        &gen_apply_affine(has_film),
        include_str!("../../shaders/group_norm_fwd.wgsl"),
        "gn_fwd_run",
    )
}

pub(super) fn gen_gn_bwd_dx(s: &Spec, has_b: bool, has_film: bool) -> String {
    let act = s.get_u32("ACT", 0);
    let binds = emit_binds(&gn_dx_reads(has_b, has_film, ("STATS", "f32")), &[("DX", "E")]);
    gn_row_prelude(
        s,
        (has_b, has_film, true),
        &binds,
        &gen_eval_gw(has_b, has_film, act != 0),
        include_str!("../../shaders/group_norm_bwd_dx.wgsl"),
        "gn_bwd_dx_run",
    )
}

/// Coalesced per-channel reduction over `(N, H, W)` for `F32` `dweight` and/or `dbias` (no FiLM).
pub(super) fn gen_gn_bwd_dwb(spec: &Spec, two_out: bool, with_act: bool) -> String {
    let (sg, sh_n) = (spec.is_subgroups(), if spec.is_subgroups() { 8 } else { 256 });
    let act = if with_act { spec.get_u32("ACT", 1) } else { 0 };
    let param_pre = if with_act {
        format!("{}{}", gn_param_preludes(spec, true, false), act_prelude(act, true))
    } else {
        String::new()
    };
    let reads: &[(&str, &str)] = if with_act {
        &[("X", "E"), ("G", "E"), ("W", "PW_S"), ("B", "PB_S"), ("STATS", "f32")]
    } else {
        &[("X", "E"), ("G", "E"), ("STATS", "f32")]
    };
    let rws: &[(&str, &str)] = if two_out { &[("DW", "f32"), ("DB", "f32")] } else { &[("OUTB", "f32")] };
    let load_wb = if with_act {
        "var wc = 1.0; if (HAS_W) { wc = PWS(W[c]); } var bc = 0.0; if (HAS_B) { bc = PBS(B[c]); }"
    } else {
        ""
    };
    let (sh_decls, acc_decls, loop_body, reduce_store) = if two_out {
        let body = if with_act {
            "let sb = (n * num_groups + g) * 3u; let xh = gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]);\n\
             var z = xh; if (HAS_W) { z *= wc; } if (HAS_B) { z += vec4<f32>(bc); }\n\
             let dz = gn_act_bwd(gv, z); aw += lane_sum(dz * xh); ab += lane_sum(dz);"
        } else {
            "let sb = (n * num_groups + g) * 3u; aw += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u])); ab += lane_sum(gv);"
        };
        let red = wg256_reduce_sums(sg, &[("aw", "sh_a"), ("ab", "sh_b")], Some("valid"), |v| {
            format!(
                "        DW[sidx * channels + c] = {};\n        DB[sidx * channels + c] = {};\n",
                v[0], v[1]
            )
        });
        (
            format!("var<workgroup> sh_a: array<f32, {sh_n}>;\nvar<workgroup> sh_b: array<f32, {sh_n}>;"),
            "var aw = 0.0; var ab = 0.0;",
            body,
            red,
        )
    } else {
        let body = if with_act {
            "let sb = (n * num_groups + g) * 3u; let xh = gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]);\n\
             var z = xh; if (HAS_W) { z *= wc; } if (HAS_B) { z += vec4<f32>(bc); }\n\
             let dz = gn_act_bwd(gv, z); if (MODE == 0u) { acc += lane_sum(dz * xh); } else { acc += lane_sum(dz); }"
        } else {
            "if (MODE == 0u) { let sb = (n * num_groups + g) * 3u; acc += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u])); } else { acc += lane_sum(gv); }"
        };
        let red = wg256_reduce_sums(sg, &[("acc", "sh_a")], Some("valid"), |v| {
            format!("        OUTB[sidx * channels + c] = {};\n", v[0])
        });
        (format!("var<workgroup> sh_a: array<f32, {sh_n}>;"), "var acc = 0.0;", body, red)
    };
    format!(
        "{}{param_pre}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\n{}{sh_decls}\n\
         fn gn_bwd_dwb_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let gid = wid.y * nwg.x + wid.x;\n\
             let channels = pu(0u); let hw_u = pu(1u); let m_u = pu(2u);\n\
             let cpg = pu(3u); let num_groups = pu(4u); let splits = pu(5u); let chunk = pu(6u);\n\
             let sidx = gid / channels; let c = gid % channels; let g = c / cpg; let valid = sidx < splits;\n\
             {acc_decls}\n\
             if (valid) {{\n\
                 {load_wb}\n\
                 let start = sidx * chunk; let end = min(start + chunk, m_u);\n\
                 for (var e = start + lid; e < end; e += 256u) {{\n\
                     let n = e / hw_u; let s = e - n * hw_u; let idx = (n * channels + c) * hw_u + s;\n\
                     let gv = V4(G[idx]); {loop_body}\n\
                 }}\n\
             }}\n\
             {reduce_store}\
         }}{}",
        vec_prelude_for(spec),
        emit_binds(reads, rws),
        wg256_entry("gn_bwd_dwb_run", sg),
    )
}

/// Single-read per-`(split, n, c)` reduction for fused GroupNorm + FiLM + Act backward.
pub(super) fn gen_gn_film_bwd_nc(spec: &Spec) -> String {
    let (sg, act, mask) = (spec.is_subgroups(), spec.get_u32("ACT", 0), spec.get_u32("MASK", 1));
    let (nw, nb, nfs, nfb) = ((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0);
    let sh_n = if sg { 8 } else { 256 };
    let active: Vec<(&str, &str)> =
        [(nw, ("aw", "sh_w")), (nb, ("ab", "sh_b")), (nfs, ("afs", "sh_fs")), (nfb, ("afb", "sh_fb"))]
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, p)| p)
            .collect();
    let mut sh_decls = String::new();
    let mut acc_decls = String::new();
    for &(acc, sh) in &active {
        let _ = writeln!(sh_decls, "var<workgroup> {sh}: array<f32, {sh_n}>;");
        let _ = writeln!(acc_decls, "    var {acc} = 0.0;");
    }
    let need_u = act != 0 || nfs;
    let mut inner = String::new();
    if nw || need_u {
        inner.push_str("            let xh = gn_xh(V4(X[idx]), mean, rstd_s, scale);\n");
    }
    if need_u {
        inner
            .push_str("            var u = xh; if (HAS_W) { u *= wc; } if (HAS_B) { u += vec4<f32>(bc); }\n");
    }
    if act != 0 {
        inner.push_str("            var z = u; if (HAS_FS) { z *= s_eff; } if (HAS_FB) { z += vec4<f32>(fbc); } let dz = gn_act_bwd(V4(G[idx]), z);\n");
    } else {
        inner.push_str("            let dz = V4(G[idx]);\n");
    }
    if nw || nb {
        inner.push_str("            let du = select(dz, dz * s_eff, HAS_FS);\n");
    }
    for (on, stmt) in [
        (nw, "aw += lane_sum(du * xh);"),
        (nb, "ab += lane_sum(du);"),
        (nfs, "afs += lane_sum(dz * u);"),
        (nfb, "afb += lane_sum(dz);"),
    ] {
        if on {
            let _ = writeln!(inner, "            {stmt}");
        }
    }
    let reduce = wg256_reduce_sums(sg, &active, Some("valid"), |vals| {
        let mut o = String::from("        let plane = splits * nc_total; let dst = sidx * nc_total + nc;\n");
        for (slot, val) in vals.iter().enumerate() {
            let _ = writeln!(o, "        PART[{slot}u * plane + dst] = {val};");
        }
        o
    });
    format!(
        "{}{}{}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\n{}{sh_decls}\n\
         fn gn_film_bwd_nc_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let gid = wid.y * nwg.x + wid.x;\n\
             let n = pu(0u); let c = pu(1u); let hw_u = pu(2u); let cpg = pu(3u); let num_groups = pu(4u);\n\
             let splits = pu(5u); let chunk = pu(6u);\n\
             let fs_off = pu(7u); let fs_stride = pu(8u); let fb_off = pu(9u); let fb_stride = pu(10u);\n\
             let nc_total = n * c; let sidx = gid / nc_total; let nc = gid - sidx * nc_total; let valid = sidx < splits;\n\
         {acc_decls}\
             if (valid) {{\n\
                 let n_idx = nc / c; let c_idx = nc - n_idx * c; let g_idx = c_idx / cpg;\n\
                 let sb = (n_idx * num_groups + g_idx) * 3u;\n\
                 let mean = STATS[sb]; let rstd_s = STATS[sb + 1u]; let scale = STATS[sb + 2u];\n\
                 var wc = 1.0; if (HAS_W) {{ wc = PWS(W[c_idx]); }}\n\
                 var bc = 0.0; if (HAS_B) {{ bc = PBS(B[c_idx]); }}\n\
                 var s_eff = 1.0; if (HAS_FS) {{ s_eff = 1.0 + PFSS(FS[fs_off + n_idx * fs_stride + c_idx]); }}\n\
                 var fbc = 0.0; if (HAS_FB) {{ fbc = PFBS(FB[fb_off + n_idx * fb_stride + c_idx]); }}\n\
                 let start = sidx * chunk; let end = min(start + chunk, hw_u); let row_base = nc * hw_u;\n\
                 for (var s = start + lid; s < end; s += 256u) {{ let idx = row_base + s;\n{inner} }}\n\
             }}\n\
         {reduce}\
         }}{}",
        vec_prelude_for(spec),
        gn_param_preludes(spec, true, true),
        act_prelude(act, true),
        emit_binds(&gn_dx_reads(true, true, ("STATS", "f32")), &[("PART", "f32")]),
        wg256_entry("gn_film_bwd_nc_run", sg),
    )
}

/// Reduces packed `[splits * N, C]` planes from `PART` into `DW [C]` and/or `DB [C]`.
pub(super) fn gen_gn_film_bwd_reduce_c(spec: &Spec) -> String {
    let (sg, mode) = (spec.is_subgroups(), spec.get_u32("MODE", 3));
    let (has_a, has_b) = ((mode & 1) != 0, (mode & 2) != 0);
    let sh_n = if sg { 8 } else { 256 };
    let active: Vec<(&str, &str, &str)> =
        [(has_a, ("aa", "sh_a", "OUT_A")), (has_b, ("ab", "sh_b", "OUT_B"))]
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, t)| t)
            .collect();
    let sh_decls: String =
        active.iter().map(|&(_, sh, _)| format!("var<workgroup> {sh}: array<f32, {sh_n}>;\n")).collect();
    let pairs: Vec<(&str, &str)> = active.iter().map(|&(a, sh, _)| (a, sh)).collect();
    let reduce = wg256_reduce_sums(sg, &pairs, Some("valid"), |vals| {
        active.iter().zip(vals).map(|(&(_, _, out), v)| format!("        {out}[c_idx] = {v};\n")).collect()
    });
    format!(
        "{}{sh_decls}\n\
         fn gn_reduce_c_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let c_idx = wid.y * nwg.x + wid.x;\n\
             let c = pu(0u); let sn = pu(1u); let off_a = pu(2u); let off_b = pu(3u); let valid = c_idx < c;\n\
             var aa = 0.0; var ab = 0.0;\n\
             if (valid) {{ for (var i = lid; i < sn; i += 256u) {{ {}{} }} }}\n\
         {reduce}\
         }}{}",
        emit_binds(&[("PART", "f32")], &[("OUT_A", "f32"), ("OUT_B", "f32")]),
        if has_a { "aa += PART[off_a + i * c + c_idx]; " } else { "" },
        if has_b { "ab += PART[off_b + i * c + c_idx]; " } else { "" },
        wg256_entry("gn_reduce_c_run", sg),
    )
}

/// Reduces packed `[splits, N * C]` planes from `PART` into `DFS [N, C]` and/or `DFB [N, C]`.
pub(super) fn gen_gn_film_bwd_reduce_nc(spec: &Spec) -> String {
    let mode = spec.get_u32("MODE", 3);
    let (has_a, has_b) = ((mode & 1) != 0, (mode & 2) != 0);
    format!(
        "{}@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
             let nc = linear_id(wid, nwg, lid, 256u);\n\
             let nc_total = pu(0u); let splits = pu(1u); let off_a = pu(2u); let off_b = pu(3u);\n\
             if (nc >= nc_total) {{ return; }}\n\
             var aa = 0.0; var ab = 0.0;\n\
             for (var s = 0u; s < splits; s += 1u) {{ {}{} }}\n\
             {}{}\
         }}\n",
        emit_binds(&[("PART", "f32")], &[("OUT_A", "f32"), ("OUT_B", "f32")]),
        if has_a { "aa += PART[off_a + s * nc_total + nc]; " } else { "" },
        if has_b { "ab += PART[off_b + s * nc_total + nc]; " } else { "" },
        if has_a { "OUT_A[nc] = aa;\n" } else { "" },
        if has_b { "OUT_B[nc] = ab;\n" } else { "" },
    )
}

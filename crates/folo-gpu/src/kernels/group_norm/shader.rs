//! WGSL shader generators for fused GroupNorm (+ optional FiLM + optional GELU/SiLU) kernels.

use std::fmt::Write as _;

use crate::kernels::layer_norm::{LANE_HELPERS, row_norm_common};
use crate::kernels::{
    WGSL_LANE_SUM, emit_binds, scalar_io, vec_prelude_for, wg256_entry, wg256_reduce_sums, wgsl_1d,
    wgsl_sh_decls,
};
use crate::pipeline::Spec;

pub(super) const GN_XH_HELPER: &str = "
fn gn_xh(x: vec4<f32>, mean: f32, rstd_s: f32, scale: f32) -> vec4<f32> {
    if (scale != 1.0) { return (x * scale - vec4<f32>(mean * scale)) * rstd_s; }
    return (x - vec4<f32>(mean)) * rstd_s;
}
";

pub(super) const GN_DX_HELPER: &str = "
fn gn_dx(d: vec4<f32>, rstd_s: f32, scale: f32) -> E {
    if (scale == 1.0) { return OUT(rstd_s * d); }
    if (scale == ldexp(1.0, 64i)) {
        if (abs(rstd_s) > 1.8e19) { return OUT(ldexp(d * rstd_s, vec4<i32>(64i))); }
        return OUT(d * (rstd_s * scale));
    }
    if (scale == ldexp(1.0, -64i)) {
        if (abs(rstd_s) < 2.2e-19) { return OUT(ldexp(d * rstd_s, vec4<i32>(-64i))); }
        return OUT(d * (rstd_s * scale));
    }
    return OUT((d * rstd_s) * scale);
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
    macro_rules! tanh_pre {
        () => {
            "fn gn_isnan4(x: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }\n\
             fn gn_tanh4(x: vec4<f32>) -> vec4<f32> { return select(select(tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0))), sign(x), abs(x) >= vec4<f32>(9.0)), x, gn_isnan4(x)); }\n"
        };
    }
    match (act, need_bwd) {
        (0, false) => "fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> { return x; }\n",
        (0, true) => "fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> { return g; }\n",
        (1, false) => concat!(
            tanh_pre!(),
            "fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> {\n\
                 let xc = clamp(x, vec4<f32>(-10.0), vec4<f32>(10.0));\n\
                 let u = 0.7978845608028654 * (xc + 0.044715 * xc * xc * xc);\n\
                 let raw = 0.5 * xc * (vec4<f32>(1.0) + gn_tanh4(u));\n\
                 let sat = select(vec4<f32>(0.0), x, x >= vec4<f32>(0.0));\n\
                 return select(select(raw, sat, abs(x) >= vec4<f32>(10.0)), x, gn_isnan4(x));\n\
             }\n"
        ),
        (1, true) => concat!(
            tanh_pre!(),
            "fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> {\n\
                 let xc = clamp(x, vec4<f32>(-10.0), vec4<f32>(10.0)); let x2 = xc * xc;\n\
                 let u = 0.7978845608028654 * (xc + 0.044715 * x2 * xc);\n\
                 let t = gn_tanh4(u); let e = exp(max(-2.0 * abs(u), vec4<f32>(-104.0)));\n\
                 let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e); let sech2 = min(4.0 * e * r * r, vec4<f32>(1.0));\n\
                 let du = 0.7978845608028654 * (vec4<f32>(1.0) + 0.134145 * x2);\n\
                 let raw = 0.5 * (vec4<f32>(1.0) + t + xc * sech2 * du);\n\
                 let sat = select(vec4<f32>(0.0), vec4<f32>(1.0), x >= vec4<f32>(0.0));\n\
                 return g * select(select(raw, sat, abs(x) >= vec4<f32>(10.0)), x, gn_isnan4(x));\n\
             }\n"
        ),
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

fn emit_gn_chan_dispatch(single: &str, quad: &str) -> String {
    format!(
        "    if (!VEC || HW_VEC4) {{ let c = g_base_c + unit / hw_or_hwu;\n{single}    }}\n\
         \x20   let e0 = unit * 4u; let cg0 = e0 / hw_or_hwu; let s0 = e0 - cg0 * hw_or_hwu;\n\
         \x20   if (s0 + 3u < hw_or_hwu) {{ let c = g_base_c + cg0;\n{single}    }}\n\
         \x20   let c0 = g_base_c + cg0; let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;\n\
         \x20   let c2 = g_base_c + (e0 + 2u) / hw_or_hwu; let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;\n{quad}"
    )
}

fn gn_load_v(single: bool, expr_for: impl Fn(&str) -> String) -> String {
    if single {
        format!("vec4<f32>({})", expr_for("c"))
    } else {
        format!("vec4<f32>({}, {}, {}, {})", expr_for("c0"), expr_for("c1"), expr_for("c2"), expr_for("c3"))
    }
}

pub(super) fn gen_apply_affine(has_film: bool) -> String {
    let skip = if has_film { "!HAS_W && !HAS_B && !HAS_FS && !HAS_FB" } else { "!HAS_W && !HAS_B" };
    let body_for = |single: bool| {
        let mut b = format!(
            "    if (HAS_W) {{ v *= {}; }} if (HAS_B) {{ v += {}; }}\n",
            gn_load_v(single, |c| format!("PWS(W[{c}])")),
            gn_load_v(single, |c| format!("PBS(B[{c}])")),
        );
        if has_film {
            let _ = writeln!(
                b,
                "    if (HAS_FS) {{ v *= {}; }} if (HAS_FB) {{ v += {}; }}",
                gn_load_v(single, |c| format!("1.0 + PFSS(FS[fs_base + {c}])")),
                gn_load_v(single, |c| format!("PFBS(FB[fb_base + {c}])")),
            );
        }
        b.push_str("    return OUT(gn_act_fwd(v));\n");
        b
    };
    format!(
        "fn apply_affine(xh: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> E {{\n\
         \x20   var v = xh;\n    if ({skip}) {{ return OUT(gn_act_fwd(v)); }}\n{}}}\n",
        emit_gn_chan_dispatch(&body_for(true), &body_for(false))
    )
}

pub(super) fn gen_eval_gw(has_b: bool, has_film: bool, has_act: bool) -> String {
    let hdr = "fn eval_gw(xh: vec4<f32>, g: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> vec4<f32> {\n";
    if !has_act && !has_film {
        return format!(
            "{hdr}    if (!HAS_W) {{ return g; }}\n{}}}\n",
            emit_gn_chan_dispatch(
                "        return g * PWS(W[c]);\n",
                "    return g * vec4<f32>(PWS(W[c0]), PWS(W[c1]), PWS(W[c2]), PWS(W[c3]));\n",
            )
        );
    }
    let body_for = |single: bool| -> String {
        let mut b = format!(
            "    var wv = vec4<f32>(1.0); if (HAS_W) {{ wv = {}; }}\n",
            gn_load_v(single, |c| format!("PWS(W[{c}])"))
        );
        if has_b {
            let _ = writeln!(
                b,
                "    var bv = vec4<f32>(0.0); if (HAS_B) {{ bv = {}; }}",
                gn_load_v(single, |c| format!("PBS(B[{c}])"))
            );
        }
        if has_film {
            let _ = writeln!(
                b,
                "    var sf = vec4<f32>(1.0); if (HAS_FS) {{ sf = {}; }}",
                gn_load_v(single, |c| format!("1.0 + PFSS(FS[fs_base + {c}])"))
            );
            let _ = writeln!(
                b,
                "    var tf = vec4<f32>(0.0); if (HAS_FB) {{ tf = {}; }}",
                gn_load_v(single, |c| format!("PFBS(FB[fb_base + {c}])"))
            );
        }
        if has_act {
            let b_add = if has_b { " if (HAS_B) { z += bv; }" } else { "" };
            let f_add = if has_film { " if (HAS_FS) { z *= sf; } if (HAS_FB) { z += tf; }" } else { "" };
            let _ = writeln!(
                b,
                "    var z = xh; if (HAS_W) {{ z *= wv; }}{b_add}{f_add}\n    var gw = gn_act_bwd(g, z);"
            );
        } else {
            b.push_str("    var gw = g;\n");
        }
        let fs_mul = if has_film { "if (HAS_FS) { gw *= sf; } " } else { "" };
        let _ = writeln!(b, "    {fs_mul}if (HAS_W) {{ gw *= wv; }} return gw;");
        b
    };
    format!("{hdr}{}}}\n", emit_gn_chan_dispatch(&body_for(true), &body_for(false)))
}

fn gn_row_prelude(
    s: &Spec,
    (has_b, has_film, need_bwd): (bool, bool, bool),
    binds: &str,
    helper: &str,
    body: &str,
    entry: &str,
) -> String {
    let pre = format!(
        "{}const HAS_FILM: bool = {has_film};\n{}",
        gn_param_preludes(s, has_b, has_film),
        act_prelude(s.get_u32("ACT", 0), need_bwd),
    );
    let hooks = format!("{GN_XH_HELPER}{binds}{helper}");
    row_norm_common(s, true, &pre, &hooks, body, entry)
}

pub(super) fn gen_gn_fwd(s: &Spec, has_film: bool) -> String {
    let mut reads = vec![("X", "E"), ("W", "PW_S"), ("B", "PB_S")];
    if has_film {
        reads.extend([("FS", "PFS_S"), ("FB", "PFB_S")]);
    }
    let binds = emit_binds(&reads, &[("Y", "E"), ("STATS", "f32")]);
    let hooks = format!(
        "{}struct NormFwdRow {{ inv_m: f32, eps: f32, eps_sqrt: f32, a: u32, b: u32, c: u32, d: u32 }};\n\
         fn norm_fwd_row(row: u32) -> NormFwdRow {{\n\
           let cpg = pu(2u); let hw_or_hwu = pu(3u); let num_groups = pu(4u);\n\
           let n_idx = row / num_groups; let g_base_c = (row - n_idx * num_groups) * cpg;\n\
           var fs_base = 0u; var fb_base = 0u;\n\
           if (HAS_FILM) {{ fs_base = pu(8u) + n_idx * pu(9u); fb_base = pu(10u) + n_idx * pu(11u); }}\n\
           return NormFwdRow(pf(5u), pf(6u), pf(7u), g_base_c, fs_base, fb_base, hw_or_hwu);\n}}\n\
         fn norm_write_stats(row: u32, mean: f32, rstd_s: f32, scale_pow: f32, shift_s: i32, need_scale: bool) {{\n\
           STATS[row * 3u] = mean; STATS[row * 3u + 1u] = rstd_s; STATS[row * 3u + 2u] = scale_pow;\n}}\n\
         fn norm_apply_out(xh: vec4<f32>, idx: u32, r: NormFwdRow) -> E {{ return apply_affine(xh, r.a, r.b, r.c, idx, r.d); }}\n",
        gen_apply_affine(has_film)
    );
    gn_row_prelude(
        s,
        (true, has_film, false),
        &binds,
        &hooks,
        include_str!("../../shaders/layer_norm_fwd.wgsl"),
        "norm_fwd_run",
    )
}

pub(super) fn gen_gn_bwd_dx(s: &Spec, has_b: bool, has_film: bool) -> String {
    let act = s.get_u32("ACT", 0);
    let binds = emit_binds(&gn_dx_reads(has_b, has_film, ("STATS", "f32")), &[("DX", "E")]);
    let hooks = format!(
        "{GN_DX_HELPER}{}struct NormBwdRow {{ inv_m: f32, a: u32, b: u32, c: u32, d: u32 }};\n\
         fn norm_bwd_row(row: u32) -> NormBwdRow {{\n\
           let cpg = pu(2u); let hw_or_hwu = pu(3u); let num_groups = pu(4u);\n\
           let n_idx = row / num_groups; let g_base_c = (row - n_idx * num_groups) * cpg;\n\
           var fs_base = 0u; var fb_base = 0u;\n\
           if (HAS_FILM) {{ fs_base = pu(6u) + n_idx * pu(7u); fb_base = pu(8u) + n_idx * pu(9u); }}\n\
           return NormBwdRow(pf(5u), g_base_c, fs_base, fb_base, hw_or_hwu);\n}}\n\
         fn norm_bwd_stats(row: u32) -> vec3<f32> {{ return vec3<f32>(STATS[row * 3u], STATS[row * 3u + 1u], STATS[row * 3u + 2u]); }}\n\
         fn norm_bwd_xh(x: vec4<f32>, st: vec3<f32>) -> vec4<f32> {{ return gn_xh(x, st.x, st.y, st.z); }}\n\
         fn norm_bwd_gw(xh: vec4<f32>, g: vec4<f32>, idx: u32, r: NormBwdRow) -> vec4<f32> {{ return eval_gw(xh, g, r.a, r.b, r.c, idx, r.d); }}\n\
         fn norm_bwd_out(d: vec4<f32>, st: vec3<f32>) -> E {{ return gn_dx(d, st.y, st.z); }}\n",
        gen_eval_gw(has_b, has_film, act != 0)
    );
    gn_row_prelude(
        s,
        (has_b, has_film, true),
        &binds,
        &hooks,
        include_str!("../../shaders/layer_norm_bwd_dx.wgsl"),
        "norm_bwd_dx_run",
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
    let act_pre = "let sb = (n * num_groups + g) * 3u; let xh = gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]);\n\
                   var z = xh; if (HAS_W) { z *= wc; } if (HAS_B) { z += vec4<f32>(bc); }\nlet dz = gn_act_bwd(gv, z);";
    let sh_decls = wgsl_sh_decls(if two_out { &["sh_a", "sh_b"] } else { &["sh_a"] }, "f32", sh_n);
    let (acc_decls, loop_body, reduce_store) = if two_out {
        let body = if with_act {
            format!("{act_pre} aw += lane_sum(dz * xh); ab += lane_sum(dz);")
        } else {
            "let sb = (n * num_groups + g) * 3u; aw += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u])); ab += lane_sum(gv);".into()
        };
        let red = wg256_reduce_sums(sg, &[("aw", "sh_a"), ("ab", "sh_b")], Some("valid"), |v| {
            format!(
                "        DW[sidx * channels + c] = {};\n        DB[sidx * channels + c] = {};\n",
                v[0], v[1]
            )
        });
        ("var aw = 0.0; var ab = 0.0;", body, red)
    } else {
        let body = if with_act {
            format!(
                "{act_pre} if (MODE == 0u) {{ acc += lane_sum(dz * xh); }} else {{ acc += lane_sum(dz); }}"
            )
        } else {
            "if (MODE == 0u) { let sb = (n * num_groups + g) * 3u; acc += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u])); } else { acc += lane_sum(gv); }".into()
        };
        let red = wg256_reduce_sums(sg, &[("acc", "sh_a")], Some("valid"), |v| {
            format!("        OUTB[sidx * channels + c] = {};\n", v[0])
        });
        ("var acc = 0.0;", body, red)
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
    wgsl_1d(
        &[("PART", "f32")],
        &[("OUT_A", "f32"), ("OUT_B", "f32")],
        "",
        "pu(0u)",
        &format!(
            "  let nc_total = pu(0u); let splits = pu(1u); let off_a = pu(2u); let off_b = pu(3u);\n\
             \x20 var aa = 0.0; var ab = 0.0;\n\
             \x20 for (var s = 0u; s < splits; s += 1u) {{ {}{} }}\n  {}{}\n",
            if has_a { "aa += PART[off_a + s * nc_total + i]; " } else { "" },
            if has_b { "ab += PART[off_b + s * nc_total + i]; " } else { "" },
            if has_a { "OUT_A[i] = aa;\n" } else { "" },
            if has_b { "OUT_B[i] = ab;\n" } else { "" },
        ),
    )
}

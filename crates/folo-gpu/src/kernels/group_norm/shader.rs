//! WGSL shader generators for fused GroupNorm (+ optional FiLM + optional GELU/SiLU) kernels.

use std::fmt::Write as _;

use crate::kernels::layer_norm::{LANE_HELPERS, REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG};
use crate::kernels::{WGSL_LANE_SUM, vec_prelude_for, wg256_entry, wg256_reduce_sum_fn};
use crate::pipeline::Spec;

pub(super) const GN_XH_HELPER: &str = "
fn gn_xh(x: vec4<f32>, mean: f32, rstd_s: f32, scale: f32) -> vec4<f32> {
    if (scale != 1.0) {
        return (x * scale - vec4<f32>(mean * scale)) * rstd_s;
    }
    return (x - vec4<f32>(mean)) * rstd_s;
}
";

pub(super) fn scalar_param_prelude(ty: &str, load_fn: &str, f16: bool) -> String {
    if f16 {
        format!("alias {ty} = f16;\nfn {load_fn}(x: {ty}) -> f32 {{ return f32(x); }}\n")
    } else {
        format!("alias {ty} = f32;\nfn {load_fn}(x: {ty}) -> f32 {{ return x; }}\n")
    }
}

/// WGSL activation forward (`gn_act_fwd`) and backward (`gn_act_bwd`) matching `kernels::ew` semantics.
pub(super) fn act_prelude(act: u32, need_bwd: bool) -> &'static str {
    match (act, need_bwd) {
        (0, false) => "fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> { return x; }\n",
        (0, true) => "fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> { return g; }\n",
        (1, false) => {
            "fn gn_isnan4(x: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }\n\
             fn gn_tanh4(x: vec4<f32>) -> vec4<f32> {\n\
                 return select(select(tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0))), sign(x), abs(x) >= vec4<f32>(9.0)), x, gn_isnan4(x));\n\
             }\n\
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
             fn gn_tanh4(x: vec4<f32>) -> vec4<f32> {\n\
                 return select(select(tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0))), sign(x), abs(x) >= vec4<f32>(9.0)), x, gn_isnan4(x));\n\
             }\n\
             fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> {\n\
                 let xc = clamp(x, vec4<f32>(-10.0), vec4<f32>(10.0));\n\
                 let x2 = xc * xc;\n\
                 let u = 0.7978845608028654 * (xc + 0.044715 * x2 * xc);\n\
                 let t = gn_tanh4(u);\n\
                 let e = exp(max(-2.0 * abs(u), vec4<f32>(-104.0)));\n\
                 let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);\n\
                 let sech2 = min(4.0 * e * r * r, vec4<f32>(1.0));\n\
                 let du = 0.7978845608028654 * (vec4<f32>(1.0) + 0.134145 * x2);\n\
                 let raw = 0.5 * (vec4<f32>(1.0) + t + xc * sech2 * du);\n\
                 let sat = select(vec4<f32>(0.0), vec4<f32>(1.0), x >= vec4<f32>(0.0));\n\
                 let d = select(select(raw, sat, abs(x) >= vec4<f32>(10.0)), x, gn_isnan4(x));\n\
                 return g * d;\n\
             }\n"
        }
        (_, false) => {
            "fn gn_sigm4(x: vec4<f32>) -> vec4<f32> {\n\
                 let e = exp(-abs(x)); let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);\n\
                 return select(e * r, r, x >= vec4<f32>(0.0));\n\
             }\n\
             fn gn_act_fwd(x: vec4<f32>) -> vec4<f32> { return x * gn_sigm4(x); }\n"
        }
        (_, true) => {
            "fn gn_sigm4(x: vec4<f32>) -> vec4<f32> {\n\
                 let e = exp(-abs(x)); let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);\n\
                 return select(e * r, r, x >= vec4<f32>(0.0));\n\
             }\n\
             fn gn_act_bwd(g: vec4<f32>, x: vec4<f32>) -> vec4<f32> {\n\
                 let s = gn_sigm4(x);\n\
                 return g * (s + x * s * (vec4<f32>(1.0) - s));\n\
             }\n"
        }
    }
}

pub(super) fn gen_apply_affine(has_film: bool) -> &'static str {
    if has_film {
        r#"
fn apply_affine(xh: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> E {
    var v = xh;
    if (!HAS_W && !HAS_B && !HAS_FS && !HAS_FB) {
        return OUT(gn_act_fwd(v));
    }
    if (!VEC || HW_VEC4) {
        let c = g_base_c + unit / hw_or_hwu;
        if (HAS_W) { v *= PWS(W[c]); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c])); }
        if (HAS_FS) { v *= 1.0 + PFSS(FS[fs_base + c]); }
        if (HAS_FB) { v += vec4<f32>(PFBS(FB[fb_base + c])); }
        return OUT(gn_act_fwd(v));
    }
    let e0 = unit * 4u;
    let cg0 = e0 / hw_or_hwu;
    let s0 = e0 - cg0 * hw_or_hwu;
    if (s0 + 3u < hw_or_hwu) {
        let c = g_base_c + cg0;
        if (HAS_W) { v *= PWS(W[c]); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c])); }
        if (HAS_FS) { v *= 1.0 + PFSS(FS[fs_base + c]); }
        if (HAS_FB) { v += vec4<f32>(PFBS(FB[fb_base + c])); }
    } else {
        let c0 = g_base_c + cg0;
        let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;
        let c2 = g_base_c + (e0 + 2u) / hw_or_hwu;
        let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;
        if (HAS_W) { v *= vec4<f32>(PWS(W[c0]), PWS(W[c1]), PWS(W[c2]), PWS(W[c3])); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c0]), PBS(B[c1]), PBS(B[c2]), PBS(B[c3])); }
        if (HAS_FS) {
            v *= vec4<f32>(1.0 + PFSS(FS[fs_base + c0]), 1.0 + PFSS(FS[fs_base + c1]),
                           1.0 + PFSS(FS[fs_base + c2]), 1.0 + PFSS(FS[fs_base + c3]));
        }
        if (HAS_FB) {
            v += vec4<f32>(PFBS(FB[fb_base + c0]), PFBS(FB[fb_base + c1]),
                           PFBS(FB[fb_base + c2]), PFBS(FB[fb_base + c3]));
        }
    }
    return OUT(gn_act_fwd(v));
}
"#
    } else {
        r#"
fn apply_affine(xh: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> E {
    var v = xh;
    if (!HAS_W && !HAS_B) {
        return OUT(gn_act_fwd(v));
    }
    if (!VEC || HW_VEC4) {
        let c = g_base_c + unit / hw_or_hwu;
        if (HAS_W) { v *= PWS(W[c]); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c])); }
        return OUT(gn_act_fwd(v));
    }
    let e0 = unit * 4u;
    let cg0 = e0 / hw_or_hwu;
    let s0 = e0 - cg0 * hw_or_hwu;
    if (s0 + 3u < hw_or_hwu) {
        let c = g_base_c + cg0;
        if (HAS_W) { v *= PWS(W[c]); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c])); }
    } else {
        let c0 = g_base_c + cg0;
        let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;
        let c2 = g_base_c + (e0 + 2u) / hw_or_hwu;
        let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;
        if (HAS_W) { v *= vec4<f32>(PWS(W[c0]), PWS(W[c1]), PWS(W[c2]), PWS(W[c3])); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c0]), PBS(B[c1]), PBS(B[c2]), PBS(B[c3])); }
    }
    return OUT(gn_act_fwd(v));
}
"#
    }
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
             \x20                        PWS(W[g_base_c + (e0 + 2u) / hw_or_hwu]), PWS(W[g_base_c + (e0 + 3u) / hw_or_hwu]));\n\
             }\n",
        );
        return s;
    }
    let body_for = |single: bool| -> String {
        let mut b = String::new();
        if single {
            b.push_str("    var wv = vec4<f32>(1.0);\n");
            b.push_str("    if (HAS_W) { wv = vec4<f32>(PWS(W[c])); }\n");
            if has_b {
                b.push_str("    var bv = vec4<f32>(0.0);\n    if (HAS_B) { bv = vec4<f32>(PBS(B[c])); }\n");
            }
            if has_film {
                b.push_str(
                    "    var sf = vec4<f32>(1.0);\n    if (HAS_FS) { sf = vec4<f32>(1.0 + PFSS(FS[fs_base + c])); }\n\
                     \x20   var tf = vec4<f32>(0.0);\n    if (HAS_FB) { tf = vec4<f32>(PFBS(FB[fb_base + c])); }\n",
                );
            }
        } else {
            b.push_str(
                "    var wv = vec4<f32>(1.0);\n\
                 \x20   if (HAS_W) { wv = vec4<f32>(PWS(W[c0]), PWS(W[c1]), PWS(W[c2]), PWS(W[c3])); }\n",
            );
            if has_b {
                b.push_str(
                    "    var bv = vec4<f32>(0.0);\n\
                     \x20   if (HAS_B) { bv = vec4<f32>(PBS(B[c0]), PBS(B[c1]), PBS(B[c2]), PBS(B[c3])); }\n",
                );
            }
            if has_film {
                b.push_str(
                    "    var sf = vec4<f32>(1.0);\n\
                     \x20   if (HAS_FS) { sf = vec4<f32>(1.0 + PFSS(FS[fs_base + c0]), 1.0 + PFSS(FS[fs_base + c1]), 1.0 + PFSS(FS[fs_base + c2]), 1.0 + PFSS(FS[fs_base + c3])); }\n\
                     \x20   var tf = vec4<f32>(0.0);\n\
                     \x20   if (HAS_FB) { tf = vec4<f32>(PFBS(FB[fb_base + c0]), PFBS(FB[fb_base + c1]), PFBS(FB[fb_base + c2]), PFBS(FB[fb_base + c3])); }\n",
                );
            }
        }
        if has_act {
            b.push_str("    var z = xh;\n    if (HAS_W) { z *= wv; }\n");
            if has_b {
                b.push_str("    if (HAS_B) { z += bv; }\n");
            }
            if has_film {
                b.push_str("    if (HAS_FS) { z *= sf; }\n    if (HAS_FB) { z += tf; }\n");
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
    let single_body = body_for(true);
    let quad_body = body_for(false);
    let _ = write!(
        s,
        "    if (!VEC || HW_VEC4) {{\n        let c = g_base_c + unit / hw_or_hwu;\n{single_body}    }}\n\
         \x20   let e0 = unit * 4u; let cg0 = e0 / hw_or_hwu; let s0 = e0 - cg0 * hw_or_hwu;\n\
         \x20   if (s0 + 3u < hw_or_hwu) {{\n        let c = g_base_c + cg0;\n{single_body}    }}\n\
         \x20   let c0 = g_base_c + cg0;\n\
         \x20   let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;\n\
         \x20   let c2 = g_base_c + (e0 + 2u) / hw_or_hwu;\n\
         \x20   let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;\n{quad_body}}}\n"
    );
    s
}

pub(super) fn gen_gn_fwd(s: &Spec, has_film: bool) -> String {
    let sg = s.is_subgroups();
    let act = s.get_u32("ACT", 0);
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let fs_f16 = s.is_f16() && s.get_bool("FS_F16");
    let fb_f16 = s.is_f16() && s.get_bool("FB_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let film_pre = if has_film {
        format!(
            "{}{}",
            scalar_param_prelude("PFS_S", "PFSS", fs_f16),
            scalar_param_prelude("PFB_S", "PFBS", fb_f16)
        )
    } else {
        String::new()
    };
    let binds = if has_film {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(3) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(4) var<storage, read> FS: array<PFS_S>;\n\
         @group(0) @binding(5) var<storage, read> FB: array<PFB_S>;\n\
         @group(0) @binding(6) var<storage, read_write> Y: array<E>;\n\
         @group(0) @binding(7) var<storage, read_write> STATS: array<f32>;\n"
    } else {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(3) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(4) var<storage, read_write> Y: array<E>;\n\
         @group(0) @binding(5) var<storage, read_write> STATS: array<f32>;\n"
    };
    format!(
        "{}{}{}{}const CACHE_ROW: bool = {};\nconst HAS_FILM: bool = {has_film};\nconst RMS: bool = false;\n\
         {}{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{binds}{}{}{}",
        vec_prelude_for(s),
        scalar_param_prelude("PW_S", "PWS", w_f16),
        scalar_param_prelude("PB_S", "PBS", b_f16),
        film_pre,
        s.get_bool("CACHE"),
        act_prelude(act, false),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        gen_apply_affine(has_film),
        include_str!("../../shaders/group_norm_fwd.wgsl"),
        wg256_entry("gn_fwd_run", sg),
    )
}

pub(super) fn gen_gn_bwd_dx(s: &Spec, has_b: bool, has_film: bool) -> String {
    let sg = s.is_subgroups();
    let act = s.get_u32("ACT", 0);
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let fs_f16 = s.is_f16() && s.get_bool("FS_F16");
    let fb_f16 = s.is_f16() && s.get_bool("FB_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let pb = if has_b { scalar_param_prelude("PB_S", "PBS", b_f16) } else { String::new() };
    let film_pre = if has_film {
        format!(
            "{}{}",
            scalar_param_prelude("PFS_S", "PFSS", fs_f16),
            scalar_param_prelude("PFB_S", "PFBS", fb_f16)
        )
    } else {
        String::new()
    };
    let binds = if has_film {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> FS: array<PFS_S>;\n\
         @group(0) @binding(6) var<storage, read> FB: array<PFB_S>;\n\
         @group(0) @binding(7) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(8) var<storage, read_write> DX: array<E>;\n"
    } else if has_b {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(6) var<storage, read_write> DX: array<E>;\n"
    } else {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(5) var<storage, read_write> DX: array<E>;\n"
    };
    format!(
        "{}{}{}{}const CACHE_ROW: bool = {};\nconst HAS_FILM: bool = {has_film};\nconst RMS: bool = false;\n\
         {}{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{binds}{}{}{}",
        vec_prelude_for(s),
        scalar_param_prelude("PW_S", "PWS", w_f16),
        pb,
        film_pre,
        s.get_bool("CACHE"),
        act_prelude(act, true),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        gen_eval_gw(has_b, has_film, act != 0),
        include_str!("../../shaders/group_norm_bwd_dx.wgsl"),
        wg256_entry("gn_bwd_dx_run", sg),
    )
}

/// Coalesced per-channel reduction over `(N, H, W)` for `F32` `dweight` and/or `dbias` (no FiLM).
/// When `with_act` is true, also binds `W`, `B` to recompute pre-activation `z` for `gn_act_bwd`.
pub(super) fn gen_gn_bwd_dwb(spec: &Spec, two_out: bool, with_act: bool) -> String {
    let sg = spec.is_subgroups();
    let act = if with_act { spec.get_u32("ACT", 1) } else { 0 };
    let sh_n = if sg { 8 } else { 256 };
    let pre = vec_prelude_for(spec);
    let w_f16 = spec.is_f16() && spec.get_bool("W_F16");
    let b_f16 = spec.is_f16() && spec.get_bool("B_F16");
    let param_pre = if with_act {
        format!(
            "{}{}{}",
            scalar_param_prelude("PW_S", "PWS", w_f16),
            scalar_param_prelude("PB_S", "PBS", b_f16),
            act_prelude(act, true)
        )
    } else {
        String::new()
    };
    let in_binds = if with_act {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> STATS: array<f32>;"
    } else {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> STATS: array<f32>;"
    };
    let out_b0 = if with_act { 6u32 } else { 4u32 };
    let load_wb = if with_act {
        "var wc = 1.0; if (HAS_W) { wc = PWS(W[c]); }\n\
         var bc = 0.0; if (HAS_B) { bc = PBS(B[c]); }"
    } else {
        ""
    };
    let (out_binds, sh_decls, acc_decls, loop_body, reduce_store) = if two_out {
        let reduce = if sg {
            "let rw = subgroupAdd(aw); let rb = subgroupAdd(ab);\n\
             let sg = min(sgid, 7u);\n\
             if (lane == 0u) { sh_a[sg] = rw; sh_b[sg] = rb; }\n\
             workgroupBarrier();\n\
             if (lid == 0u && valid) {\n\
                 DW[sidx * channels + c] = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));\n\
                 DB[sidx * channels + c] = ((sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3])) + ((sh_b[4] + sh_b[5]) + (sh_b[6] + sh_b[7]));\n\
             }"
        } else {
            "sh_a[lid] = aw; sh_b[lid] = ab;\n\
             workgroupBarrier();\n\
             for (var step = 128u; step > 0u; step >>= 1u) {\n\
                 if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] += sh_b[lid + step]; }\n\
                 workgroupBarrier();\n\
             }\n\
             if (lid == 0u && valid) { DW[sidx * channels + c] = sh_a[0]; DB[sidx * channels + c] = sh_b[0]; }"
        };
        let body = if with_act {
            "let sb = (n * num_groups + g) * 3u;\n\
             let xh = gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]);\n\
             var z = xh; if (HAS_W) { z *= wc; } if (HAS_B) { z += vec4<f32>(bc); }\n\
             let dz = gn_act_bwd(gv, z);\n\
             aw += lane_sum(dz * xh);\n\
             ab += lane_sum(dz);"
        } else {
            "let sb = (n * num_groups + g) * 3u;\n\
             aw += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]));\n\
             ab += lane_sum(gv);"
        };
        (
            format!(
                "@group(0) @binding({out_b0}) var<storage, read_write> DW: array<f32>;\n\
                 @group(0) @binding({}) var<storage, read_write> DB: array<f32>;",
                out_b0 + 1
            ),
            format!("var<workgroup> sh_a: array<f32, {sh_n}>;\nvar<workgroup> sh_b: array<f32, {sh_n}>;"),
            "var aw = 0.0; var ab = 0.0;",
            body,
            reduce,
        )
    } else {
        let reduce = if sg {
            "let rv = subgroupAdd(acc);\n\
             let sg = min(sgid, 7u);\n\
             if (lane == 0u) { sh_a[sg] = rv; }\n\
             workgroupBarrier();\n\
             if (lid == 0u && valid) {\n\
                 OUTB[sidx * channels + c] = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));\n\
             }"
        } else {
            "sh_a[lid] = acc;\n\
             workgroupBarrier();\n\
             for (var step = 128u; step > 0u; step >>= 1u) {\n\
                 if (lid < step) { sh_a[lid] += sh_a[lid + step]; }\n\
                 workgroupBarrier();\n\
             }\n\
             if (lid == 0u && valid) { OUTB[sidx * channels + c] = sh_a[0]; }"
        };
        let body = if with_act {
            "let sb = (n * num_groups + g) * 3u;\n\
             let xh = gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]);\n\
             var z = xh; if (HAS_W) { z *= wc; } if (HAS_B) { z += vec4<f32>(bc); }\n\
             let dz = gn_act_bwd(gv, z);\n\
             if (MODE == 0u) { acc += lane_sum(dz * xh); } else { acc += lane_sum(dz); }"
        } else {
            "if (MODE == 0u) {\n\
                 let sb = (n * num_groups + g) * 3u;\n\
                 acc += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]));\n\
             } else {\n\
                 acc += lane_sum(gv);\n\
             }"
        };
        (
            format!("@group(0) @binding({out_b0}) var<storage, read_write> OUTB: array<f32>;"),
            format!("var<workgroup> sh_a: array<f32, {sh_n}>;"),
            "var acc = 0.0;",
            body,
            reduce,
        )
    };
    let entry = wg256_entry("gn_bwd_dwb_run", sg);
    format!(
        "{pre}{param_pre}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\n\
         {in_binds}\n{out_binds}\n{sh_decls}\n\
         fn gn_bwd_dwb_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let gid = wid.y * nwg.x + wid.x;\n\
             let channels = pu(0u); let hw_u = pu(1u); let m_u = pu(2u);\n\
             let cpg = pu(3u); let num_groups = pu(4u); let splits = pu(5u); let chunk = pu(6u);\n\
             let sidx = gid / channels;\n\
             let c = gid % channels;\n\
             let g = c / cpg;\n\
             let valid = sidx < splits;\n\
             {acc_decls}\n\
             if (valid) {{\n\
                 {load_wb}\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, m_u);\n\
                 for (var e = start + lid; e < end; e += 256u) {{\n\
                     let n = e / hw_u;\n\
                     let s = e - n * hw_u;\n\
                     let idx = (n * channels + c) * hw_u + s;\n\
                     let gv = V4(G[idx]);\n\
                     {loop_body}\n\
                 }}\n\
             }}\n\
             {reduce_store}\n\
         }}{entry}"
    )
}

/// Single-read per-`(split, n, c)` reduction for fused GroupNorm + FiLM + Act backward.
/// Writes active partial sums (`MASK` bits: 0=dw, 1=db, 2=dfs, 3=dfb) into packed `PART [slots, splits, N, C]`.
pub(super) fn gen_gn_film_bwd_nc(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let act = spec.get_u32("ACT", 0);
    let mask = spec.get_u32("MASK", 1);
    let (nw, nb, nfs, nfb) = ((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0);
    let sh_n = if sg { 8 } else { 256 };
    let w_f16 = spec.is_f16() && spec.get_bool("W_F16");
    let b_f16 = spec.is_f16() && spec.get_bool("B_F16");
    let fs_f16 = spec.is_f16() && spec.get_bool("FS_F16");
    let fb_f16 = spec.is_f16() && spec.get_bool("FB_F16");

    let active: Vec<(&str, &str)> =
        [(nw, ("aw", "sh_w")), (nb, ("ab", "sh_b")), (nfs, ("afs", "sh_fs")), (nfb, ("afb", "sh_fb"))]
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, pair)| pair)
            .collect();

    let mut sh_decls = String::new();
    let mut acc_decls = String::new();
    for (acc, sh) in &active {
        let _ = writeln!(sh_decls, "var<workgroup> {sh}: array<f32, {sh_n}>;");
        let _ = writeln!(acc_decls, "    var {acc} = 0.0;");
    }

    let need_u = act != 0 || nfs;
    let need_xh = nw || need_u;
    let mut inner = String::new();
    if need_xh {
        inner.push_str("            let xh = gn_xh(V4(X[idx]), mean, rstd_s, scale);\n");
    }
    if need_u {
        inner.push_str(
            "            var u = xh;\n\
             \x20           if (HAS_W) { u *= wc; }\n\
             \x20           if (HAS_B) { u += vec4<f32>(bc); }\n",
        );
    }
    if act != 0 {
        inner.push_str(
            "            var z = u;\n\
             \x20           if (HAS_FS) { z *= s_eff; }\n\
             \x20           if (HAS_FB) { z += vec4<f32>(fbc); }\n\
             \x20           let dz = gn_act_bwd(V4(G[idx]), z);\n",
        );
    } else {
        inner.push_str("            let dz = V4(G[idx]);\n");
    }
    if nw || nb {
        inner.push_str("            let du = select(dz, dz * s_eff, HAS_FS);\n");
    }
    if nw {
        inner.push_str("            aw += lane_sum(du * xh);\n");
    }
    if nb {
        inner.push_str("            ab += lane_sum(du);\n");
    }
    if nfs {
        inner.push_str("            afs += lane_sum(dz * u);\n");
    }
    if nfb {
        inner.push_str("            afb += lane_sum(dz);\n");
    }

    let mut reduce = String::new();
    if sg {
        for (i, (acc, _)) in active.iter().enumerate() {
            let _ = writeln!(reduce, "    let r{i} = subgroupAdd({acc});");
        }
        reduce.push_str("    let sg = min(sgid, 7u);\n    if (lane == 0u) {\n");
        for (i, (_, sh)) in active.iter().enumerate() {
            let _ = writeln!(reduce, "        {sh}[sg] = r{i};");
        }
        reduce.push_str(
            "    }\n    workgroupBarrier();\n    if (lid == 0u && valid) {\n        let plane = splits * nc_total;\n        let dst = sidx * nc_total + nc;\n",
        );
        for (slot, (_, sh)) in active.iter().enumerate() {
            let _ = writeln!(
                reduce,
                "        PART[{slot}u * plane + dst] = (({sh}[0] + {sh}[1]) + ({sh}[2] + {sh}[3])) + (({sh}[4] + {sh}[5]) + ({sh}[6] + {sh}[7]));"
            );
        }
        reduce.push_str("    }\n");
    } else {
        for (acc, sh) in &active {
            let _ = writeln!(reduce, "    {sh}[lid] = {acc};");
        }
        reduce.push_str(
            "    workgroupBarrier();\n    for (var step = 128u; step > 0u; step >>= 1u) {\n        if (lid < step) {\n",
        );
        for (_, sh) in &active {
            let _ = writeln!(reduce, "            {sh}[lid] += {sh}[lid + step];");
        }
        reduce.push_str(
            "        }\n        workgroupBarrier();\n    }\n    if (lid == 0u && valid) {\n        let plane = splits * nc_total;\n        let dst = sidx * nc_total + nc;\n",
        );
        for (slot, (_, sh)) in active.iter().enumerate() {
            let _ = writeln!(reduce, "        PART[{slot}u * plane + dst] = {sh}[0];");
        }
        reduce.push_str("    }\n");
    }

    format!(
        "{}{}{}{}{}{}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\n\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> FS: array<PFS_S>;\n\
         @group(0) @binding(6) var<storage, read> FB: array<PFB_S>;\n\
         @group(0) @binding(7) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(8) var<storage, read_write> PART: array<f32>;\n\
         {sh_decls}\n\
         fn gn_film_bwd_nc_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let gid = wid.y * nwg.x + wid.x;\n\
             let n = pu(0u); let c = pu(1u); let hw_u = pu(2u);\n\
             let cpg = pu(3u); let num_groups = pu(4u); let splits = pu(5u); let chunk = pu(6u);\n\
             let fs_off = pu(7u); let fs_stride = pu(8u); let fb_off = pu(9u); let fb_stride = pu(10u);\n\
             let nc_total = n * c;\n\
             let sidx = gid / nc_total;\n\
             let nc = gid - sidx * nc_total;\n\
             let valid = sidx < splits;\n\
         {acc_decls}\
             if (valid) {{\n\
                 let n_idx = nc / c;\n\
                 let c_idx = nc - n_idx * c;\n\
                 let g_idx = c_idx / cpg;\n\
                 let sb = (n_idx * num_groups + g_idx) * 3u;\n\
                 let mean = STATS[sb]; let rstd_s = STATS[sb + 1u]; let scale = STATS[sb + 2u];\n\
                 var wc = 1.0; if (HAS_W) {{ wc = PWS(W[c_idx]); }}\n\
                 var bc = 0.0; if (HAS_B) {{ bc = PBS(B[c_idx]); }}\n\
                 var s_eff = 1.0; if (HAS_FS) {{ s_eff = 1.0 + PFSS(FS[fs_off + n_idx * fs_stride + c_idx]); }}\n\
                 var fbc = 0.0; if (HAS_FB) {{ fbc = PFBS(FB[fb_off + n_idx * fb_stride + c_idx]); }}\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, hw_u);\n\
                 let row_base = nc * hw_u;\n\
                 for (var s = start + lid; s < end; s += 256u) {{\n\
                     let idx = row_base + s;\n\
         {inner}\
                 }}\n\
             }}\n\
         {reduce}\
         }}{}",
        vec_prelude_for(spec),
        scalar_param_prelude("PW_S", "PWS", w_f16),
        scalar_param_prelude("PB_S", "PBS", b_f16),
        scalar_param_prelude("PFS_S", "PFSS", fs_f16),
        scalar_param_prelude("PFB_S", "PFBS", fb_f16),
        act_prelude(act, true),
        wg256_entry("gn_film_bwd_nc_run", sg),
    )
}

/// Reduces packed `[splits * N, C]` planes from `PART` into `DW [C]` and/or `DB [C]`.
/// `MODE`: `1` = A (`DW`) only, `2` = B (`DB`) only, `3` = both.
pub(super) fn gen_gn_film_bwd_reduce_c(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let mode = spec.get_u32("MODE", 3);
    let (has_a, has_b) = ((mode & 1) != 0, (mode & 2) != 0);
    let sh_n = if sg { 8 } else { 256 };
    let sh_decls = format!(
        "{}{}",
        if has_a { format!("var<workgroup> sh_a: array<f32, {sh_n}>;\n") } else { String::new() },
        if has_b { format!("var<workgroup> sh_b: array<f32, {sh_n}>;\n") } else { String::new() }
    );
    let reduce = if sg {
        let mut r = String::new();
        if has_a {
            r.push_str("    let ra = subgroupAdd(aa);\n");
        }
        if has_b {
            r.push_str("    let rb = subgroupAdd(ab);\n");
        }
        r.push_str("    let sg = min(sgid, 7u);\n    if (lane == 0u) {\n");
        if has_a {
            r.push_str("        sh_a[sg] = ra;\n");
        }
        if has_b {
            r.push_str("        sh_b[sg] = rb;\n");
        }
        r.push_str("    }\n    workgroupBarrier();\n    if (lid == 0u && valid) {\n");
        if has_a {
            r.push_str("        OUT_A[c_idx] = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));\n");
        }
        if has_b {
            r.push_str("        OUT_B[c_idx] = ((sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3])) + ((sh_b[4] + sh_b[5]) + (sh_b[6] + sh_b[7]));\n");
        }
        r.push_str("    }\n");
        r
    } else {
        let mut r = String::new();
        if has_a {
            r.push_str("    sh_a[lid] = aa;\n");
        }
        if has_b {
            r.push_str("    sh_b[lid] = ab;\n");
        }
        r.push_str("    workgroupBarrier();\n    for (var step = 128u; step > 0u; step >>= 1u) {\n        if (lid < step) {\n");
        if has_a {
            r.push_str("            sh_a[lid] += sh_a[lid + step];\n");
        }
        if has_b {
            r.push_str("            sh_b[lid] += sh_b[lid + step];\n");
        }
        r.push_str("        }\n        workgroupBarrier();\n    }\n    if (lid == 0u && valid) {\n");
        if has_a {
            r.push_str("        OUT_A[c_idx] = sh_a[0];\n");
        }
        if has_b {
            r.push_str("        OUT_B[c_idx] = sh_b[0];\n");
        }
        r.push_str("    }\n");
        r
    };
    format!(
        "@group(0) @binding(1) var<storage, read> PART: array<f32>;\n\
         @group(0) @binding(2) var<storage, read_write> OUT_A: array<f32>;\n\
         @group(0) @binding(3) var<storage, read_write> OUT_B: array<f32>;\n\
         {sh_decls}\n\
         fn gn_reduce_c_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let c_idx = wid.y * nwg.x + wid.x;\n\
             let c = pu(0u); let sn = pu(1u); let off_a = pu(2u); let off_b = pu(3u);\n\
             let valid = c_idx < c;\n\
             var aa = 0.0; var ab = 0.0;\n\
             if (valid) {{\n\
                 for (var i = lid; i < sn; i += 256u) {{\n\
                     {}{}\
                 }}\n\
             }}\n\
         {reduce}\
         }}{}",
        if has_a { "aa += PART[off_a + i * c + c_idx];\n" } else { "" },
        if has_b { "ab += PART[off_b + i * c + c_idx];\n" } else { "" },
        wg256_entry("gn_reduce_c_run", sg),
    )
}

/// Reduces packed `[splits, N * C]` planes from `PART` into `DFS [N, C]` and/or `DFB [N, C]`.
/// `MODE`: `1` = A (`DFS`) only, `2` = B (`DFB`) only, `3` = both.
pub(super) fn gen_gn_film_bwd_reduce_nc(spec: &Spec) -> String {
    let mode = spec.get_u32("MODE", 3);
    let (has_a, has_b) = ((mode & 1) != 0, (mode & 2) != 0);
    format!(
        "@group(0) @binding(1) var<storage, read> PART: array<f32>;\n\
         @group(0) @binding(2) var<storage, read_write> OUT_A: array<f32>;\n\
         @group(0) @binding(3) var<storage, read_write> OUT_B: array<f32>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
             let nc = linear_id(wid, nwg, lid, 256u);\n\
             let nc_total = pu(0u); let splits = pu(1u); let off_a = pu(2u); let off_b = pu(3u);\n\
             if (nc >= nc_total) {{ return; }}\n\
             var aa = 0.0; var ab = 0.0;\n\
             for (var s = 0u; s < splits; s += 1u) {{\n\
                 {}{}\
             }}\n\
             {}{}\
         }}\n",
        if has_a { "aa += PART[off_a + s * nc_total + nc];\n" } else { "" },
        if has_b { "ab += PART[off_b + s * nc_total + nc];\n" } else { "" },
        if has_a { "OUT_A[nc] = aa;\n" } else { "" },
        if has_b { "OUT_B[nc] = ab;\n" } else { "" },
    )
}

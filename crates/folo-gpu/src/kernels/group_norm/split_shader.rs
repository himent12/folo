//! WGSL shader generators for spatial-split two-pass GroupNorm (+ optional FiLM + optional GELU/SiLU)
//! forward and backward `dx` kernels.

use super::shader::{GN_XH_HELPER, act_prelude, gen_apply_affine, gen_eval_gw, scalar_param_prelude};
use crate::kernels::layer_norm::LANE_HELPERS;
use crate::kernels::{WGSL_CHAN_MERGE, WGSL_LANE_SUM, vec_prelude_for, wg_chan_reduce, wg256_entry};
use crate::pipeline::Spec;

const LANE_AMAX_SAFE: &str = r#"
fn lane_amax_safe(v: vec4<f32>) -> f32 {
    let a = abs(v);
    let fin = (bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
    let s = select(vec4<f32>(bitcast<f32>(0x7f800000u)), a, fin);
    if (VEC) { return max(max(s.x, s.y), max(s.z, s.w)); }
    return s.x;
}
"#;

fn gen_reduce_max_uniform(sg: bool, f32_scale: bool) -> String {
    if !f32_scale {
        return "fn reduce_max_uniform(lid: u32, sgid: u32, lane: u32, am: f32) -> f32 { return 0.0; }\n"
            .to_string();
    }
    if sg {
        r#"
var<workgroup> sh_am: array<f32, 8>;
var<workgroup> sh_u_am: f32;
fn reduce_max_uniform(lid: u32, sgid: u32, lane: u32, am: f32) -> f32 {
    let rm = subgroupMax(am);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_am[sg] = rm; }
    workgroupBarrier();
    if (lid == 0u) {
        sh_u_am = max(
            max(max(sh_am[0], sh_am[1]), max(sh_am[2], sh_am[3])),
            max(max(sh_am[4], sh_am[5]), max(sh_am[6], sh_am[7]))
        );
    }
    return workgroupUniformLoad(&sh_u_am);
}
"#
        .to_string()
    } else {
        r#"
var<workgroup> sh_am: array<f32, 256>;
var<workgroup> sh_u_am: f32;
fn reduce_max_uniform(lid: u32, sgid: u32, lane: u32, am: f32) -> f32 {
    sh_am[lid] = am;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_am[lid] = max(sh_am[lid], sh_am[lid + step]); }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u_am = sh_am[0]; }
    return workgroupUniformLoad(&sh_u_am);
}
"#
        .to_string()
    }
}

/// Pass 1 of spatial-split GroupNorm forward: partial Chan/Welford stats per `(row, split)`.
pub(super) fn gen_gn_stats_part(s: &Spec) -> String {
    let sg = s.is_subgroups();
    let f32_scale = !s.is_f16();
    let sh_n = if sg { 8 } else { 256 };
    let reduce_body =
        wg_chan_reduce(256, sg, "t", "PART[out_idx] = vec4<f32>(acc.x, acc.y, acc.z, shift_f);");
    format!(
        "{}const F32_SCALE: bool = {f32_scale};\nconst RMS: bool = false;\n\
         {WGSL_CHAN_MERGE}{LANE_HELPERS}{LANE_AMAX_SAFE}\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read_write> PART: array<vec4<f32>>;\n\
         var<workgroup> wn: array<f32, {sh_n}>;\n\
         var<workgroup> wm: array<f32, {sh_n}>;\n\
         var<workgroup> wq: array<f32, {sh_n}>;\n\
         {}\
         fn wg_chan_reduce_write(lid: u32, sgid: u32, lane: u32, t: vec3<f32>, out_idx: u32, shift_f: f32) {{\n\
         {reduce_body}\
         }}\n{}{}",
        vec_prelude_for(s),
        gen_reduce_max_uniform(sg, f32_scale),
        include_str!("../../shaders/group_norm_stats_part.wgsl"),
        wg256_entry("gn_stats_part_run", sg),
    )
}

fn gen_film_loaders(has_film: bool) -> &'static str {
    if has_film {
        r#"
fn load_fs(idx: u32) -> f32 { if (HAS_FS) { return 1.0 + PFSS(FS[idx]); } return 1.0; }
fn load_fb(idx: u32) -> f32 { if (HAS_FB) { return PFBS(FB[idx]); } return 0.0; }
"#
    } else {
        r#"
fn load_fs(idx: u32) -> f32 { return 1.0; }
fn load_fb(idx: u32) -> f32 { return 0.0; }
"#
    }
}

fn gen_apply_affine_c(has_film: bool) -> &'static str {
    if has_film {
        r#"
fn apply_affine_c(xh: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> E {
    var v = xh;
    if (HAS_W) { v *= wc; }
    if (HAS_B) { v += vec4<f32>(bc); }
    if (HAS_FS) { v *= s_eff; }
    if (HAS_FB) { v += vec4<f32>(fbc); }
    return OUT(gn_act_fwd(v));
}
"#
    } else {
        r#"
fn apply_affine_c(xh: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> E {
    var v = xh;
    if (HAS_W) { v *= wc; }
    if (HAS_B) { v += vec4<f32>(bc); }
    return OUT(gn_act_fwd(v));
}
"#
    }
}

fn gen_merge_part_stats(sg: bool, f32_scale: bool) -> String {
    let rescale_loop = r#"
        var min_sh = 127i;
        for (var s = 0u; s < splits; s += 1u) {
            let p = PART[pbase + s];
            if (p.x > 0.0 && (p.y != 0.0 || p.z != 0.0 || p.w != 0.0)) {
                min_sh = min(min_sh, i32(p.w));
            }
        }
        target_shift = select(min_sh, 0i, min_sh == 127i);
        acc = vec3<f32>(0.0);
        for (var s = 0u; s < splits; s += 1u) {
            let p = PART[pbase + s];
            if (p.x <= 0.0) { continue; }
            let sh_s = i32(p.w);
            var mp = p.y;
            var qp = p.z;
            let dsh = target_shift - sh_s;
            if (dsh < 0i && (mp != 0.0 || qp != 0.0) && is_finite1(mp) && is_finite1(qp)) {
                if (dsh >= -96i) {
                    mp = ldexp(mp, dsh);
                    qp = ldexp(ldexp(qp, dsh), dsh);
                } else {
                    let h1 = dsh / 2i;
                    let h2 = dsh - h1;
                    mp = ldexp(ldexp(mp, h1), h2);
                    qp = ldexp(ldexp(ldexp(ldexp(qp, h1), h2), h1), h2);
                }
            }
            acc = chan_merge(acc.x, acc.y, acc.z, p.x, mp, qp);
        }
"#;
    if sg {
        if f32_scale {
            format!(
                r#"
fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {{
    let pbase = row * splits;
    var st = vec3<f32>(0.0);
    var any_sh = false;
    for (var s = lane; s < splits; s += 32u) {{
        let p = PART[pbase + s];
        if (p.w != 0.0) {{ any_sh = true; }}
        st = chan_merge(st.x, st.y, st.z, p.x, p.y, p.z);
    }}
    let need_rescale = subgroupAny(any_sh);
    for (var off = 16u; off > 0u; off >>= 1u) {{
        let nb = subgroupShuffleDown(st.x, off);
        let mb = subgroupShuffleDown(st.y, off);
        let qb = subgroupShuffleDown(st.z, off);
        if (lane < off) {{
            st = chan_merge(st.x, st.y, st.z, nb, mb, qb);
        }}
    }}
    if (sgid == 0u && lane == 0u) {{
        var acc = st;
        var target_shift = 0i;
        if (need_rescale) {{
{rescale_loop}
        }}
        sh_stats = gn_finalize_stats(acc, target_shift, inv_m, eps, eps_sqrt, row, s_idx);
    }}
}}
"#
            )
        } else {
            r#"
fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {
    let pbase = row * splits;
    var st = vec3<f32>(0.0);
    for (var s = lane; s < splits; s += 32u) {
        let p = PART[pbase + s];
        st = chan_merge(st.x, st.y, st.z, p.x, p.y, p.z);
    }
    for (var off = 16u; off > 0u; off >>= 1u) {
        let nb = subgroupShuffleDown(st.x, off);
        let mb = subgroupShuffleDown(st.y, off);
        let qb = subgroupShuffleDown(st.z, off);
        if (lane < off) {
            st = chan_merge(st.x, st.y, st.z, nb, mb, qb);
        }
    }
    if (sgid == 0u && lane == 0u) {
        sh_stats = gn_finalize_stats(st, 0i, inv_m, eps, eps_sqrt, row, s_idx);
    }
}
"#
            .to_string()
        }
    } else if f32_scale {
        format!(
            r#"
fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {{
    if (lid == 0u) {{
        let pbase = row * splits;
        var acc = vec3<f32>(0.0);
        var need_rescale = false;
        for (var s = 0u; s < splits; s += 1u) {{
            let p = PART[pbase + s];
            if (p.w != 0.0) {{ need_rescale = true; }}
            acc = chan_merge(acc.x, acc.y, acc.z, p.x, p.y, p.z);
        }}
        var target_shift = 0i;
        if (need_rescale) {{
{rescale_loop}
        }}
        sh_stats = gn_finalize_stats(acc, target_shift, inv_m, eps, eps_sqrt, row, s_idx);
    }}
}}
"#
        )
    } else {
        r#"
fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {
    if (lid == 0u) {
        let pbase = row * splits;
        var acc = vec3<f32>(0.0);
        for (var s = 0u; s < splits; s += 1u) {
            let p = PART[pbase + s];
            acc = chan_merge(acc.x, acc.y, acc.z, p.x, p.y, p.z);
        }
        sh_stats = gn_finalize_stats(acc, 0i, inv_m, eps, eps_sqrt, row, s_idx);
    }
}
"#
        .to_string()
    }
}

/// Pass 2 of spatial-split GroupNorm (+ optional FiLM + optional activation) forward.
pub(super) fn gen_gn_apply_split(s: &Spec, has_film: bool) -> String {
    let sg = s.is_subgroups();
    let f32_scale = !s.is_f16();
    let act = s.get_u32("ACT", 0);
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let fs_f16 = s.is_f16() && s.get_bool("FS_F16");
    let fb_f16 = s.is_f16() && s.get_bool("FB_F16");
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
         @group(0) @binding(6) var<storage, read> PART: array<vec4<f32>>;\n\
         @group(0) @binding(7) var<storage, read_write> Y: array<E>;\n\
         @group(0) @binding(8) var<storage, read_write> STATS: array<f32>;\n"
    } else {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(3) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(4) var<storage, read> PART: array<vec4<f32>>;\n\
         @group(0) @binding(5) var<storage, read_write> Y: array<E>;\n\
         @group(0) @binding(6) var<storage, read_write> STATS: array<f32>;\n"
    };
    let merge_fn = gen_merge_part_stats(sg, f32_scale);
    let body = include_str!("../../shaders/group_norm_apply_split.wgsl");
    format!(
        "{}{}{}{}const HAS_FILM: bool = {has_film};\nconst F32_SCALE: bool = {f32_scale};\nconst RMS: bool = false;\n\
         {}{WGSL_CHAN_MERGE}{LANE_HELPERS}\
         var<workgroup> sh_stats: vec4<f32>;\n\
         {binds}{}{}{}{merge_fn}{body}{}",
        vec_prelude_for(s),
        scalar_param_prelude("PW_S", "PWS", w_f16),
        scalar_param_prelude("PB_S", "PBS", b_f16),
        film_pre,
        act_prelude(act, false),
        gen_film_loaders(has_film),
        gen_apply_affine(has_film),
        gen_apply_affine_c(has_film),
        wg256_entry("gn_apply_split_run", sg),
    )
}

fn gen_eval_gw_c(has_b: bool, has_film: bool, has_act: bool) -> String {
    let mut s = String::from(
        "fn eval_gw_c(xh: vec4<f32>, g: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> vec4<f32> {\n",
    );
    if !has_act && !has_film {
        s.push_str("    if (HAS_W) { return g * wc; }\n    return g;\n}\n");
        return s;
    }
    if has_act {
        s.push_str("    var z = xh;\n    if (HAS_W) { z *= wc; }\n");
        if has_b {
            s.push_str("    if (HAS_B) { z += vec4<f32>(bc); }\n");
        }
        if has_film {
            s.push_str("    if (HAS_FS) { z *= s_eff; }\n    if (HAS_FB) { z += vec4<f32>(fbc); }\n");
        }
        s.push_str("    var gw = gn_act_bwd(g, z);\n");
    } else {
        s.push_str("    var gw = g;\n");
    }
    if has_film {
        s.push_str("    if (HAS_FS) { gw *= s_eff; }\n");
    }
    s.push_str("    if (HAS_W) { gw *= wc; }\n    return gw;\n}\n");
    s
}

fn gen_load_b(has_b: bool) -> &'static str {
    if has_b {
        "fn load_b(c: u32) -> f32 { if (HAS_B) { return PBS(B[c]); } return 0.0; }\n"
    } else {
        "fn load_b(c: u32) -> f32 { return 0.0; }\n"
    }
}

fn gen_wg_sum3_write(sg: bool) -> &'static str {
    if sg {
        r#"
var<workgroup> sh_a: array<f32, 8>;
var<workgroup> sh_b: array<f32, 8>;
var<workgroup> sh_c: array<f32, 8>;
fn wg_sum3_write(
    lid: u32, sgid: u32, lane: u32,
    s1: f32, s2: f32, s3: f32,
    pbase: u32, s_idx: u32, splits: u32,
    mean: f32, rstd_s: f32, scale: f32,
) {
    let ra = subgroupAdd(s1);
    let rb = subgroupAdd(s2);
    let rc = subgroupAdd(s3);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = ra; sh_b[sg] = rb; sh_c[sg] = rc; }
    workgroupBarrier();
    if (lid == 0u) {
        let t1 = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));
        let t2 = ((sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3])) + ((sh_b[4] + sh_b[5]) + (sh_b[6] + sh_b[7]));
        let t3 = ((sh_c[0] + sh_c[1]) + (sh_c[2] + sh_c[3])) + ((sh_c[4] + sh_c[5]) + (sh_c[6] + sh_c[7]));
        PART[pbase + s_idx] = vec4<f32>(t1, t2, t3, 0.0);
        if (s_idx == 0u) {
            PART[pbase + splits] = vec4<f32>(mean, rstd_s, scale, 0.0);
        }
    }
}
"#
    } else {
        r#"
var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;
var<workgroup> sh_c: array<f32, 256>;
fn wg_sum3_write(
    lid: u32, sgid: u32, lane: u32,
    s1: f32, s2: f32, s3: f32,
    pbase: u32, s_idx: u32, splits: u32,
    mean: f32, rstd_s: f32, scale: f32,
) {
    sh_a[lid] = s1; sh_b[lid] = s2; sh_c[lid] = s3;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) {
            sh_a[lid] += sh_a[lid + step];
            sh_b[lid] += sh_b[lid + step];
            sh_c[lid] += sh_c[lid + step];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        PART[pbase + s_idx] = vec4<f32>(sh_a[0], sh_b[0], sh_c[0], 0.0);
        if (s_idx == 0u) {
            PART[pbase + splits] = vec4<f32>(mean, rstd_s, scale, 0.0);
        }
    }
}
"#
    }
}

fn gen_sum_part_dx(sg: bool) -> &'static str {
    if sg {
        r#"
fn gn_sum_part_dx(lid: u32, lane: u32, pbase: u32, splits: u32) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    for (var s = lane; s < splits; s += 32u) {
        acc += PART[pbase + s].xyz;
    }
    return vec3<f32>(subgroupAdd(acc.x), subgroupAdd(acc.y), subgroupAdd(acc.z));
}
"#
    } else {
        r#"
var<workgroup> sh_sum3: vec3<f32>;
fn gn_sum_part_dx(lid: u32, lane: u32, pbase: u32, splits: u32) -> vec3<f32> {
    if (lid == 0u) {
        var acc = vec3<f32>(0.0);
        for (var s = 0u; s < splits; s += 1u) {
            acc += PART[pbase + s].xyz;
        }
        sh_sum3 = acc;
    }
    workgroupBarrier();
    return sh_sum3;
}
"#
    }
}

fn bwd_dx_common_preludes(s: &Spec, has_b: bool, has_film: bool) -> (String, String, String, u32) {
    let act = s.get_u32("ACT", 0);
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let fs_f16 = s.is_f16() && s.get_bool("FS_F16");
    let fb_f16 = s.is_f16() && s.get_bool("FB_F16");
    let pw = scalar_param_prelude("PW_S", "PWS", w_f16);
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
    (pw, pb, film_pre, act)
}

/// Pass 1 of spatial-split GroupNorm backward `dx`: per-split `(s1, s2, s3)` partial sums.
pub(super) fn gen_gn_bwd_dx_part(s: &Spec, has_b: bool, has_film: bool) -> String {
    let sg = s.is_subgroups();
    let (pw, pb, film_pre, act) = bwd_dx_common_preludes(s, has_b, has_film);
    let binds = if has_film {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> FS: array<PFS_S>;\n\
         @group(0) @binding(6) var<storage, read> FB: array<PFB_S>;\n\
         @group(0) @binding(7) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(8) var<storage, read_write> PART: array<vec4<f32>>;\n"
    } else if has_b {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(6) var<storage, read_write> PART: array<vec4<f32>>;\n"
    } else {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> STATS: array<f32>;\n\
         @group(0) @binding(5) var<storage, read_write> PART: array<vec4<f32>>;\n"
    };
    format!(
        "{}{pw}{pb}{film_pre}const HAS_FILM: bool = {has_film};\n\
         {}{WGSL_LANE_SUM}{GN_XH_HELPER}{binds}{}{}{}{}{}{}{}",
        vec_prelude_for(s),
        act_prelude(act, true),
        gen_load_b(has_b),
        gen_film_loaders(has_film),
        gen_eval_gw(has_b, has_film, act != 0),
        gen_eval_gw_c(has_b, has_film, act != 0),
        gen_wg_sum3_write(sg),
        include_str!("../../shaders/group_norm_bwd_dx_part.wgsl"),
        wg256_entry("gn_bwd_dx_part_run", sg),
    )
}

/// Pass 2 of spatial-split GroupNorm backward `dx`: merges partial sums and writes `DX`.
pub(super) fn gen_gn_bwd_dx_apply(s: &Spec, has_b: bool, has_film: bool) -> String {
    let sg = s.is_subgroups();
    let (pw, pb, film_pre, act) = bwd_dx_common_preludes(s, has_b, has_film);
    let binds = if has_film {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> FS: array<PFS_S>;\n\
         @group(0) @binding(6) var<storage, read> FB: array<PFB_S>;\n\
         @group(0) @binding(7) var<storage, read> PART: array<vec4<f32>>;\n\
         @group(0) @binding(8) var<storage, read_write> DX: array<E>;\n"
    } else if has_b {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB_S>;\n\
         @group(0) @binding(5) var<storage, read> PART: array<vec4<f32>>;\n\
         @group(0) @binding(6) var<storage, read_write> DX: array<E>;\n"
    } else {
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW_S>;\n\
         @group(0) @binding(4) var<storage, read> PART: array<vec4<f32>>;\n\
         @group(0) @binding(5) var<storage, read_write> DX: array<E>;\n"
    };
    format!(
        "{}{pw}{pb}{film_pre}const HAS_FILM: bool = {has_film};\n\
         {}{GN_XH_HELPER}{binds}{}{}{}{}{}{}{}",
        vec_prelude_for(s),
        act_prelude(act, true),
        gen_load_b(has_b),
        gen_film_loaders(has_film),
        gen_eval_gw(has_b, has_film, act != 0),
        gen_eval_gw_c(has_b, has_film, act != 0),
        gen_sum_part_dx(sg),
        include_str!("../../shaders/group_norm_bwd_dx_apply.wgsl"),
        wg256_entry("gn_bwd_dx_apply_run", sg),
    )
}

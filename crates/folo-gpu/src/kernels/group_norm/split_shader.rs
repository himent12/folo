//! WGSL shader generators for spatial-split two-pass GroupNorm (+ optional FiLM + optional GELU/SiLU)
//! forward and backward `dx` kernels.

use super::shader::{
    GN_XH_HELPER, act_prelude, gen_apply_affine, gen_eval_gw, gn_dx_reads, gn_param_preludes,
};
use crate::kernels::layer_norm::LANE_HELPERS;
use crate::kernels::{
    WGSL_CHAN_MERGE, WGSL_LANE_SUM, emit_binds, vec_prelude_for, wg_chan_reduce, wg256_entry,
    wg256_reduce_sums,
};
use crate::pipeline::Spec;

const LANE_AMAX_SAFE: &str = "
fn lane_amax_safe(v: vec4<f32>) -> f32 {
    let a = abs(v);
    let fin = (bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
    let s = select(vec4<f32>(bitcast<f32>(0x7f800000u)), a, fin);
    if (VEC) { return max(max(s.x, s.y), max(s.z, s.w)); }
    return s.x;
}
";

fn gen_reduce_max_uniform(sg: bool, f32_scale: bool) -> &'static str {
    if !f32_scale {
        return "fn reduce_max_uniform(lid: u32, sgid: u32, lane: u32, am: f32) -> f32 { return 0.0; }\n";
    }
    if sg {
        "var<workgroup> sh_am: array<f32, 8>;\nvar<workgroup> sh_u_am: f32;\n\
         fn reduce_max_uniform(lid: u32, sgid: u32, lane: u32, am: f32) -> f32 {\n\
             let rm = subgroupMax(am); let sg = min(sgid, 7u);\n\
             if (lane == 0u) { sh_am[sg] = rm; }\n\
             workgroupBarrier();\n\
             if (lid == 0u) { sh_u_am = max(max(max(sh_am[0], sh_am[1]), max(sh_am[2], sh_am[3])), max(max(sh_am[4], sh_am[5]), max(sh_am[6], sh_am[7]))); }\n\
             return workgroupUniformLoad(&sh_u_am);\n}\n"
    } else {
        "var<workgroup> sh_am: array<f32, 256>;\nvar<workgroup> sh_u_am: f32;\n\
         fn reduce_max_uniform(lid: u32, sgid: u32, lane: u32, am: f32) -> f32 {\n\
             sh_am[lid] = am; workgroupBarrier();\n\
             for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { sh_am[lid] = max(sh_am[lid], sh_am[lid + step]); } workgroupBarrier(); }\n\
             if (lid == 0u) { sh_u_am = sh_am[0]; }\n\
             return workgroupUniformLoad(&sh_u_am);\n}\n"
    }
}

/// Pass 1 of spatial-split GroupNorm forward: partial Chan/Welford stats per `(row, split)`.
pub(super) fn gen_gn_stats_part(s: &Spec) -> String {
    let (sg, f32_scale) = (s.is_subgroups(), !s.is_f16());
    let sh_n = if sg { 8 } else { 256 };
    let reduce_body =
        wg_chan_reduce(256, sg, "t", "PART[out_idx] = vec4<f32>(acc.x, acc.y, acc.z, shift_f);");
    format!(
        "{}const F32_SCALE: bool = {f32_scale};\nconst RMS: bool = false;\n\
         {WGSL_CHAN_MERGE}{LANE_HELPERS}{LANE_AMAX_SAFE}{}\
         var<workgroup> wn: array<f32, {sh_n}>;\nvar<workgroup> wm: array<f32, {sh_n}>;\nvar<workgroup> wq: array<f32, {sh_n}>;\n\
         {}fn wg_chan_reduce_write(lid: u32, sgid: u32, lane: u32, t: vec3<f32>, out_idx: u32, shift_f: f32) {{\n{reduce_body}}}\n{}{}",
        vec_prelude_for(s),
        emit_binds(&[("X", "E")], &[("PART", "vec4<f32>")]),
        gen_reduce_max_uniform(sg, f32_scale),
        include_str!("../../shaders/group_norm_stats_part.wgsl"),
        wg256_entry("gn_stats_part_run", sg),
    )
}

fn gen_film_loaders(has_film: bool) -> &'static str {
    if has_film {
        "fn load_fs(idx: u32) -> f32 { if (HAS_FS) { return 1.0 + PFSS(FS[idx]); } return 1.0; }\n\
         fn load_fb(idx: u32) -> f32 { if (HAS_FB) { return PFBS(FB[idx]); } return 0.0; }\n"
    } else {
        "fn load_fs(idx: u32) -> f32 { return 1.0; }\nfn load_fb(idx: u32) -> f32 { return 0.0; }\n"
    }
}

fn gen_apply_affine_c(has_film: bool) -> &'static str {
    if has_film {
        "fn apply_affine_c(xh: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> E {\n\
             var v = xh; if (HAS_W) { v *= wc; } if (HAS_B) { v += vec4<f32>(bc); }\n\
             if (HAS_FS) { v *= s_eff; } if (HAS_FB) { v += vec4<f32>(fbc); }\n\
             return OUT(gn_act_fwd(v));\n}\n"
    } else {
        "fn apply_affine_c(xh: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> E {\n\
             var v = xh; if (HAS_W) { v *= wc; } if (HAS_B) { v += vec4<f32>(bc); }\n\
             return OUT(gn_act_fwd(v));\n}\n"
    }
}

const RESCALE_LOOP: &str = "
        var min_sh = 127i;
        for (var s = 0u; s < splits; s += 1u) {
            let p = PART[pbase + s];
            if (p.x > 0.0 && (p.y != 0.0 || p.z != 0.0 || p.w != 0.0)) { min_sh = min(min_sh, i32(p.w)); }
        }
        target_shift = select(min_sh, 0i, min_sh == 127i);
        acc = vec3<f32>(0.0);
        for (var s = 0u; s < splits; s += 1u) {
            let p = PART[pbase + s];
            if (p.x <= 0.0) { continue; }
            let sh_s = i32(p.w); var mp = p.y; var qp = p.z; let dsh = target_shift - sh_s;
            if (dsh < 0i && (mp != 0.0 || qp != 0.0) && is_finite1(mp) && is_finite1(qp)) {
                if (dsh >= -96i) { mp = ldexp(mp, dsh); qp = ldexp(ldexp(qp, dsh), dsh); }
                else { let h1 = dsh / 2i; let h2 = dsh - h1; mp = ldexp(ldexp(mp, h1), h2); qp = ldexp(ldexp(ldexp(ldexp(qp, h1), h2), h1), h2); }
            }
            acc = chan_merge(acc.x, acc.y, acc.z, p.x, mp, qp);
        }
";

fn gen_merge_part_stats(sg: bool, f32_scale: bool) -> String {
    let sh_decl = if f32_scale { "var any_sh = false;\n" } else { "" };
    let sh_chk = if f32_scale { "if (p.w != 0.0) { any_sh = true; }\n" } else { "" };
    let finalize = if f32_scale {
        format!(
            "var acc = st; var target_shift = 0i;\n        if (need_rescale) {{{RESCALE_LOOP}}}\n        sh_stats = gn_finalize_stats(acc, target_shift, inv_m, eps, eps_sqrt, row, s_idx);"
        )
    } else {
        "sh_stats = gn_finalize_stats(st, 0i, inv_m, eps, eps_sqrt, row, s_idx);".into()
    };
    if sg {
        let need_res = if f32_scale { "let need_rescale = subgroupAny(any_sh);\n" } else { "" };
        format!(
            "fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {{\n\
                 let pbase = row * splits; var st = vec3<f32>(0.0); {sh_decl}\
                 for (var s = lane; s < splits; s += 32u) {{ let p = PART[pbase + s]; {sh_chk} st = chan_merge(st.x, st.y, st.z, p.x, p.y, p.z); }}\n\
                 {need_res}\
                 for (var off = 16u; off > 0u; off >>= 1u) {{\n\
                     let nb = subgroupShuffleDown(st.x, off); let mb = subgroupShuffleDown(st.y, off); let qb = subgroupShuffleDown(st.z, off);\n\
                     if (lane < off) {{ st = chan_merge(st.x, st.y, st.z, nb, mb, qb); }}\n\
                 }}\n\
                 if (sgid == 0u && lane == 0u) {{ {finalize} }}\n}}\n"
        )
    } else {
        let need_res = if f32_scale { "let need_rescale = any_sh;\n" } else { "" };
        format!(
            "fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {{\n\
                 if (lid == 0u) {{\n\
                     let pbase = row * splits; var st = vec3<f32>(0.0); {sh_decl}\
                     for (var s = 0u; s < splits; s += 1u) {{ let p = PART[pbase + s]; {sh_chk} st = chan_merge(st.x, st.y, st.z, p.x, p.y, p.z); }}\n\
                     {need_res}{finalize}\n\
                 }}\n}}\n"
        )
    }
}

/// Pass 2 of spatial-split GroupNorm (+ optional FiLM + optional activation) forward.
pub(super) fn gen_gn_apply_split(s: &Spec, has_film: bool) -> String {
    let (sg, f32_scale, act) = (s.is_subgroups(), !s.is_f16(), s.get_u32("ACT", 0));
    let mut reads = vec![("X", "E"), ("W", "PW_S"), ("B", "PB_S")];
    if has_film {
        reads.extend([("FS", "PFS_S"), ("FB", "PFB_S")]);
    }
    reads.push(("PART", "vec4<f32>"));
    format!(
        "{}{}const HAS_FILM: bool = {has_film};\nconst F32_SCALE: bool = {f32_scale};\nconst RMS: bool = false;\n\
         {}{WGSL_CHAN_MERGE}{LANE_HELPERS}var<workgroup> sh_stats: vec4<f32>;\n{}{}{}{}{}{}{}",
        vec_prelude_for(s),
        gn_param_preludes(s, true, has_film),
        act_prelude(act, false),
        emit_binds(&reads, &[("Y", "E"), ("STATS", "f32")]),
        gen_film_loaders(has_film),
        gen_apply_affine(has_film),
        gen_apply_affine_c(has_film),
        gen_merge_part_stats(sg, f32_scale),
        include_str!("../../shaders/group_norm_apply_split.wgsl"),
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
        s.push_str("    var z = xh; if (HAS_W) { z *= wc; }\n");
        if has_b {
            s.push_str("    if (HAS_B) { z += vec4<f32>(bc); }\n");
        }
        if has_film {
            s.push_str("    if (HAS_FS) { z *= s_eff; } if (HAS_FB) { z += vec4<f32>(fbc); }\n");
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

fn gen_wg_sum3_write(sg: bool) -> String {
    let n = if sg { 8 } else { 256 };
    let body = wg256_reduce_sums(sg, &[("s1", "sh_a"), ("s2", "sh_b"), ("s3", "sh_c")], None, |v| {
        format!(
            "        PART[pbase + s_idx] = vec4<f32>({}, {}, {}, 0.0);\n\
             \x20       if (s_idx == 0u) {{ PART[pbase + splits] = vec4<f32>(mean, rstd_s, scale, 0.0); }}\n",
            v[0], v[1], v[2]
        )
    });
    format!(
        "var<workgroup> sh_a: array<f32, {n}>;\nvar<workgroup> sh_b: array<f32, {n}>;\nvar<workgroup> sh_c: array<f32, {n}>;\n\
         fn wg_sum3_write(lid: u32, sgid: u32, lane: u32, s1: f32, s2: f32, s3: f32, pbase: u32, s_idx: u32, splits: u32, mean: f32, rstd_s: f32, scale: f32) {{\n{body}}}\n"
    )
}

fn gen_sum_part_dx(sg: bool) -> &'static str {
    if sg {
        "fn gn_sum_part_dx(lid: u32, lane: u32, pbase: u32, splits: u32) -> vec3<f32> {\n\
             var acc = vec3<f32>(0.0);\n\
             for (var s = lane; s < splits; s += 32u) { acc += PART[pbase + s].xyz; }\n\
             return vec3<f32>(subgroupAdd(acc.x), subgroupAdd(acc.y), subgroupAdd(acc.z));\n}\n"
    } else {
        "var<workgroup> sh_sum3: vec3<f32>;\n\
         fn gn_sum_part_dx(lid: u32, lane: u32, pbase: u32, splits: u32) -> vec3<f32> {\n\
             if (lid == 0u) { var acc = vec3<f32>(0.0); for (var s = 0u; s < splits; s += 1u) { acc += PART[pbase + s].xyz; } sh_sum3 = acc; }\n\
             workgroupBarrier();\n    return sh_sum3;\n}\n"
    }
}

fn gen_gn_bwd_dx_split(s: &Spec, has_b: bool, has_film: bool, is_apply: bool) -> String {
    let (sg, act) = (s.is_subgroups(), s.get_u32("ACT", 0));
    let (tail_in, out_rw, extra_wgsl, sum_fn, body, entry) = if is_apply {
        (
            ("PART", "vec4<f32>"),
            ("DX", "E"),
            "",
            gen_sum_part_dx(sg).to_string(),
            include_str!("../../shaders/group_norm_bwd_dx_apply.wgsl"),
            "gn_bwd_dx_apply_run",
        )
    } else {
        (
            ("STATS", "f32"),
            ("PART", "vec4<f32>"),
            WGSL_LANE_SUM,
            gen_wg_sum3_write(sg),
            include_str!("../../shaders/group_norm_bwd_dx_part.wgsl"),
            "gn_bwd_dx_part_run",
        )
    };
    let load_b = if has_b {
        "fn load_b(c: u32) -> f32 { if (HAS_B) { return PBS(B[c]); } return 0.0; }\n"
    } else {
        "fn load_b(c: u32) -> f32 { return 0.0; }\n"
    };
    format!(
        "{}{}const HAS_FILM: bool = {has_film};\n{}{extra_wgsl}{GN_XH_HELPER}{}{load_b}{}{}{}{sum_fn}{body}{}",
        vec_prelude_for(s),
        gn_param_preludes(s, has_b, has_film),
        act_prelude(act, true),
        emit_binds(&gn_dx_reads(has_b, has_film, tail_in), &[out_rw]),
        gen_film_loaders(has_film),
        gen_eval_gw(has_b, has_film, act != 0),
        gen_eval_gw_c(has_b, has_film, act != 0),
        wg256_entry(entry, sg),
    )
}

/// Pass 1 of spatial-split GroupNorm backward `dx`: per-split `(s1, s2, s3)` partial sums.
pub(super) fn gen_gn_bwd_dx_part(s: &Spec, has_b: bool, has_film: bool) -> String {
    gen_gn_bwd_dx_split(s, has_b, has_film, false)
}

/// Pass 2 of spatial-split GroupNorm backward `dx`: merges partial sums and writes `DX`.
pub(super) fn gen_gn_bwd_dx_apply(s: &Spec, has_b: bool, has_film: bool) -> String {
    gen_gn_bwd_dx_split(s, has_b, has_film, true)
}

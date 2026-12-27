//! WGSL shader generators for spatial-split two-pass GroupNorm (+ optional FiLM + optional GELU/SiLU)
//! forward and backward `dx` kernels.

use super::shader::{
    GN_DX_HELPER, GN_XH_HELPER, act_prelude, gen_apply_affine, gen_eval_gw, gn_dx_reads, gn_param_preludes,
};
use crate::kernels::layer_norm::LANE_HELPERS;
use crate::kernels::{
    WGSL_CHAN_MERGE, WGSL_LANE_SUM, emit_binds, vec_prelude_for, wg_chan_reduce, wg256_entry,
    wg256_reduce_sums, wgsl_sh_decls,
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
         {WGSL_CHAN_MERGE}{LANE_HELPERS}{LANE_AMAX_SAFE}{}{}{}fn wg_chan_reduce_write(lid: u32, sgid: u32, lane: u32, t: vec3<f32>, out_idx: u32, shift_f: f32) {{\n{reduce_body}}}\n{}{}",
        vec_prelude_for(s),
        emit_binds(&[("X", "E")], &[("PART", "vec4<f32>")]),
        wgsl_sh_decls(&["wn", "wm", "wq"], "f32", sh_n),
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

fn gen_apply_affine_c(has_film: bool) -> String {
    let film =
        if has_film { "if (HAS_FS) { v *= s_eff; } if (HAS_FB) { v += vec4<f32>(fbc); } " } else { "" };
    format!(
        "fn apply_affine_c(xh: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> E {{\n\
         \x20 var v = xh; if (HAS_W) {{ v *= wc; }} if (HAS_B) {{ v += vec4<f32>(bc); }} {film}return OUT(gn_act_fwd(v));\n}}\n"
    )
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
    let (sh_decl, sh_chk) =
        if f32_scale { ("var any_sh = false;\n", "if (p.w != 0.0) { any_sh = true; } ") } else { ("", "") };
    let finalize = if f32_scale {
        format!(
            "var acc = st; var target_shift = 0i;\n  if (need_rescale) {{{RESCALE_LOOP}}}\n  sh_stats = gn_finalize_stats(acc, target_shift, inv_m, eps, eps_sqrt, row, s_idx);"
        )
    } else {
        "sh_stats = gn_finalize_stats(st, 0i, inv_m, eps, eps_sqrt, row, s_idx);".into()
    };
    let (guard, step, need_res, tail) = if sg {
        (
            "",
            ("lane", "32u"),
            if f32_scale { "let need_rescale = subgroupAny(any_sh);\n" } else { "" },
            format!(
                "for (var off = 16u; off > 0u; off >>= 1u) {{\n\
                 \x20 let nb = subgroupShuffleDown(st.x, off); let mb = subgroupShuffleDown(st.y, off); let qb = subgroupShuffleDown(st.z, off);\n\
                 \x20 if (lane < off) {{ st = chan_merge(st.x, st.y, st.z, nb, mb, qb); }}\n}}\n\
                 if (sgid == 0u && lane == 0u) {{ {finalize} }}"
            ),
        )
    } else {
        (
            "if (lid == 0u) {\n",
            ("0u", "1u"),
            if f32_scale { "let need_rescale = any_sh;\n" } else { "" },
            format!("{finalize}\n}}"),
        )
    };
    format!(
        "fn gn_merge_part_stats(lid: u32, sgid: u32, lane: u32, row: u32, s_idx: u32, splits: u32, inv_m: f32, eps: f32, eps_sqrt: f32) {{\n\
         {guard}let pbase = row * splits; var st = vec3<f32>(0.0); {sh_decl}\
         for (var s = {}; s < splits; s += {}) {{ let p = PART[pbase + s]; {sh_chk}st = chan_merge(st.x, st.y, st.z, p.x, p.y, p.z); }}\n\
         {need_res}{tail}\n}}\n",
        step.0, step.1
    )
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
    let body = if !has_act && !has_film {
        "  if (HAS_W) { return g * wc; }\n  return g;".to_string()
    } else {
        let b = if has_b { " if (HAS_B) { z += vec4<f32>(bc); }" } else { "" };
        let fm =
            if has_film { " if (HAS_FS) { z *= s_eff; } if (HAS_FB) { z += vec4<f32>(fbc); }" } else { "" };
        let pre = if has_act {
            format!("  var z = xh; if (HAS_W) {{ z *= wc; }}{b}{fm}\n  var gw = gn_act_bwd(g, z);")
        } else {
            "  var gw = g;".to_string()
        };
        let fs = if has_film { " if (HAS_FS) { gw *= s_eff; }" } else { "" };
        format!("{pre}{fs} if (HAS_W) {{ gw *= wc; }} return gw;")
    };
    format!(
        "fn eval_gw_c(xh: vec4<f32>, g: vec4<f32>, wc: f32, bc: f32, s_eff: f32, fbc: f32) -> vec4<f32> {{\n{body}\n}}\n"
    )
}

fn gen_wg_sum3_write(sg: bool) -> String {
    let body = wg256_reduce_sums(sg, &[("s1", "sh_a"), ("s2", "sh_b"), ("s3", "sh_c")], None, |v| {
        format!(
            "        PART[pbase + s_idx] = vec4<f32>({}, {}, {}, 0.0);\n\
             \x20       if (s_idx == 0u) {{ PART[pbase + splits] = vec4<f32>(mean, rstd_s, scale, 0.0); }}\n",
            v[0], v[1], v[2]
        )
    });
    format!(
        "{}fn wg_sum3_write(lid: u32, sgid: u32, lane: u32, s1: f32, s2: f32, s3: f32, pbase: u32, s_idx: u32, splits: u32, mean: f32, rstd_s: f32, scale: f32) {{\n{body}}}\n",
        wgsl_sh_decls(&["sh_a", "sh_b", "sh_c"], "f32", if sg { 8 } else { 256 })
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

/// Pass 1 (`is_apply = false`) or Pass 2 (`is_apply = true`) of spatial-split GroupNorm backward `dx`.
pub(super) fn gen_gn_bwd_dx_split(s: &Spec, has_b: bool, has_film: bool, is_apply: bool) -> String {
    let (sg, act) = (s.is_subgroups(), s.get_u32("ACT", 0));
    let (tail_in, out_rw, extra_wgsl, sum_fn, entry, step_p, film_p, pre, step, tail) = if is_apply {
        (
            ("PART", "vec4<f32>"),
            ("DX", "E"),
            GN_DX_HELPER,
            gen_sum_part_dx(sg).to_string(),
            "gn_bwd_dx_apply_run",
            7u32,
            9u32,
            "let inv_m = pf(6u); let pbase = row * (splits + 1u); let sums = gn_sum_part_dx(lid, lane, pbase, splits);\n\
             \x20   let st = PART[pbase + splits]; let mean = st.x; let rstd_s = st.y; let scale = st.z;\n\
             \x20   let c2_d = sums.y * inv_m; let c1_adj = sums.x * inv_m - (sums.z * inv_m) * c2_d;\n",
            "DX[base + i] = gn_dx(gw - (vec4<f32>(c1_adj) + xh * c2_d), rstd_s, scale);",
            "",
        )
    } else {
        (
            ("STATS", "f32"),
            ("PART", "vec4<f32>"),
            WGSL_LANE_SUM,
            gen_wg_sum3_write(sg),
            "gn_bwd_dx_part_run",
            6u32,
            8u32,
            "let mean = STATS[row * 3u]; let rstd_s = STATS[row * 3u + 1u]; let scale = STATS[row * 3u + 2u];\n\
             \x20   var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;\n",
            "s1 += lane_sum(gw); s2 += lane_sum(gw * xh); s3 += lane_sum(xh);",
            "    wg_sum3_write(lid, sgid, lane, s1, s2, s3, row * (splits + 1u), s_idx, splits, mean, rstd_s, scale);\n",
        )
    };
    let load_b = if has_b {
        "fn load_b(c: u32) -> f32 { if (HAS_B) { return PBS(B[c]); } return 0.0; }\n"
    } else {
        "fn load_b(c: u32) -> f32 { return 0.0; }\n"
    };
    format!(
        "{}{}const HAS_FILM: bool = {has_film};\n{}{extra_wgsl}{GN_XH_HELPER}{}{load_b}{}{}{}{sum_fn}\
         fn {entry}(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20   let s_idx = wid.x; let row = wid.y;\n\
         \x20   let units = pu(0u); let splits = pu(1u); let chunk = pu(2u); let cpg = pu(3u); let hw_or_hwu = pu(4u);\n\
         \x20   let num_groups = pu(5u); let step_c = pu({step_p}u); let step_s = pu({}u);\n\
         \x20   let base = row * units; let start = s_idx * chunk; let end = min(start + chunk, units);\n\
         \x20   let n_idx = row / num_groups; let g_base_c = (row - n_idx * num_groups) * cpg;\n\
         \x20   var fs_base = 0u; var fb_base = 0u;\n\
         \x20   if (HAS_FILM) {{ fs_base = pu({film_p}u) + n_idx * pu({}u); fb_base = pu({}u) + n_idx * pu({}u); }}\n\
         \x20   {pre}\
         \x20   if (!VEC || HW_VEC4) {{\n\
         \x20       var i = start + lid;\n\
         \x20       if (i < end) {{\n\
         \x20           var cg = i / hw_or_hwu; var si = i - cg * hw_or_hwu; var last_cg = 0xffffffffu;\n\
         \x20           var wc = 1.0; var bc = 0.0; var s_eff = 1.0; var fbc = 0.0;\n\
         \x20           loop {{\n\
         \x20               if (cg != last_cg) {{\n\
         \x20                   last_cg = cg; let c = g_base_c + cg;\n\
         \x20                   if (HAS_W) {{ wc = PWS(W[c]); }} bc = load_b(c);\n\
         \x20                   if (HAS_FILM) {{ s_eff = load_fs(fs_base + c); fbc = load_fb(fb_base + c); }}\n\
         \x20               }}\n\
         \x20               let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);\n\
         \x20               let gw = eval_gw_c(xh, V4(G[base + i]), wc, bc, s_eff, fbc);\n\
         \x20               {step}\n\
         \x20               i += 256u; if (i >= end) {{ break; }}\n\
         \x20               cg += step_c; si += step_s; if (si >= hw_or_hwu) {{ si -= hw_or_hwu; cg += 1u; }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (var i = start + lid; i < end; i += 256u) {{\n\
         \x20           let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);\n\
         \x20           let gw = eval_gw(xh, V4(G[base + i]), g_base_c, fs_base, fb_base, i, hw_or_hwu);\n\
         \x20           {step}\n\
         \x20       }}\n\
         \x20   }}\n{tail}}}\n{}",
        vec_prelude_for(s),
        gn_param_preludes(s, has_b, has_film),
        act_prelude(act, true),
        emit_binds(&gn_dx_reads(has_b, has_film, tail_in), &[out_rw]),
        gen_film_loaders(has_film),
        gen_eval_gw(has_b, has_film, act != 0),
        gen_eval_gw_c(has_b, has_film, act != 0),
        step_p + 1,
        film_p + 1,
        film_p + 2,
        film_p + 3,
        wg256_entry(entry, sg),
    )
}

// Pass 2 of spatial-split GroupNorm (+ optional FiLM + optional activation) forward over dense NCHW `[N, C, H, W]`.
// Launches `(splits, ng, 1)` workgroups (`256` threads/WG). Each WG merges the `splits` partial Chan stats
// from `PART[row * splits + 0..splits]`, writes `STATS[row * 3 + 0..2]` on `(s_idx == 0 && lid == 0)`,
// broadcasts `(mean_sh, rstd_sh, target_shift)` via `sh_stats`, and normalizes + applies affine/FiLM/act
// over `[start..end)` in a single coalesced pass.
//
// `group_norm/split_shader.rs` prepends `vec_prelude` / `vec_prelude_f16`, scalar param preludes,
// `HAS_FILM`, `F32_SCALE`, `act_prelude`, `WGSL_CHAN_MERGE`, `LANE_HELPERS`, `gn_merge_part_stats`,
// `apply_affine`, `apply_affine_c`, bindings (`X`, `W`, `B`, optional `FS`/`FB`, `PART`, `Y`, `STATS`),
// `var<workgroup> sh_stats: vec4<f32>;`, and `@compute fn main`.
// Params: 0 = units, 1 = splits, 2 = chunk, 3 = cpg, 4 = hw_or_hwu, 5 = num_groups,
//         6 = inv_m, 7 = eps, 8 = eps_sqrt, 9 = step_c, 10 = step_s.
//         When `HAS_FILM`: 11 = fs_off, 12 = fs_stride, 13 = fb_off, 14 = fb_stride.

fn is_finite4(v: vec4<f32>) -> vec4<bool> {
    return (bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
}

fn gn_finalize_stats(
    acc: vec3<f32>,
    target_shift: i32,
    inv_m: f32,
    eps: f32,
    eps_sqrt: f32,
    row: u32,
    s_idx: u32,
) -> vec4<f32> {
    let m2 = select(acc.z, 0.0, acc.z < 0.0);
    let mean_sh = acc.y;
    var rstd_sh = 0.0;
    var mean_out = mean_sh;
    var rstd_s = 0.0;
    var scale_pow = 1.0;
    if (!F32_SCALE || target_shift == 0i) {
        rstd_sh = inverseSqrt(m2 * inv_m + eps);
        rstd_s = rstd_sh;
        scale_pow = 1.0;
    } else {
        mean_out = select(mean_sh, ldexp(mean_sh, -target_shift), is_finite1(mean_sh));
        let es = ldexp(eps_sqrt, target_shift);
        let var_sh = m2 * inv_m + es * es;
        if ((var_sh == 0.0 || (target_shift < 0i && m2 == 0.0)) && eps > 0.0) {
            rstd_s = 1.0 / eps_sqrt;
            scale_pow = 1.0;
            rstd_sh = 0.0;
        } else {
            rstd_sh = inverseSqrt(var_sh);
            if (target_shift == -64i) {
                rstd_s = rstd_sh;
                scale_pow = ldexp(1.0, -64i);
            } else if (target_shift == -96i) {
                rstd_s = select(rstd_sh, ldexp(rstd_sh, -32i), is_finite1(rstd_sh));
                scale_pow = ldexp(1.0, -64i);
            } else if (target_shift == 64i) {
                rstd_s = rstd_sh;
                scale_pow = ldexp(1.0, 64i);
            } else {
                rstd_s = select(rstd_sh, ldexp(rstd_sh, 32i), is_finite1(rstd_sh));
                scale_pow = ldexp(1.0, 64i);
            }
        }
    }
    if (s_idx == 0u) {
        STATS[row * 3u] = mean_out;
        STATS[row * 3u + 1u] = rstd_s;
        STATS[row * 3u + 2u] = scale_pow;
    }
    return vec4<f32>(mean_sh, rstd_sh, f32(target_shift), 0.0);
}

fn gn_apply_split_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let s_idx = wid.x;
    let row = wid.y;
    let units = pu(0u);
    let splits = pu(1u);
    let chunk = pu(2u);
    let cpg = pu(3u);
    let hw_or_hwu = pu(4u);
    let num_groups = pu(5u);
    let inv_m = pf(6u);
    let eps = pf(7u);
    let eps_sqrt = pf(8u);
    let step_c = pu(9u);
    let step_s = pu(10u);
    let base = row * units;
    let start = s_idx * chunk;
    let end = min(start + chunk, units);
    let n_idx = row / num_groups;
    let g_base_c = (row - n_idx * num_groups) * cpg;
    var fs_base = 0u;
    var fb_base = 0u;
    if (HAS_FILM) {
        fs_base = pu(11u) + n_idx * pu(12u);
        fb_base = pu(13u) + n_idx * pu(14u);
    }

    gn_merge_part_stats(lid, sgid, lane, row, s_idx, splits, inv_m, eps, eps_sqrt);
    workgroupBarrier();
    let st = sh_stats;
    let mv = vec4<f32>(st.x);
    let rstd_sh = st.y;
    let target_shift = i32(st.z);

    if (!VEC || HW_VEC4) {
        var i = start + lid;
        if (i >= end) { return; }
        var cg = i / hw_or_hwu;
        var si = i - cg * hw_or_hwu;
        var last_cg = 0xffffffffu;
        var wc = 1.0;
        var bc = 0.0;
        var s_eff = 1.0;
        var fbc = 0.0;
        if (!F32_SCALE || target_shift == 0i) {
            loop {
                if (cg != last_cg) {
                    last_cg = cg;
                    let c = g_base_c + cg;
                    if (HAS_W) { wc = PWS(W[c]); }
                    if (HAS_B) { bc = PBS(B[c]); }
                    if (HAS_FILM) {
                        s_eff = load_fs(fs_base + c);
                        fbc = load_fb(fb_base + c);
                    }
                }
                let xh = (V4(X[base + i]) - mv) * rstd_sh;
                Y[base + i] = apply_affine_c(xh, wc, bc, s_eff, fbc);
                i += 256u;
                if (i >= end) { break; }
                cg += step_c;
                si += step_s;
                if (si >= hw_or_hwu) {
                    si -= hw_or_hwu;
                    cg += 1u;
                }
            }
        } else {
            let sv = vec4<i32>(target_shift);
            loop {
                if (cg != last_cg) {
                    last_cg = cg;
                    let c = g_base_c + cg;
                    if (HAS_W) { wc = PWS(W[c]); }
                    if (HAS_B) { bc = PBS(B[c]); }
                    if (HAS_FILM) {
                        s_eff = load_fs(fs_base + c);
                        fbc = load_fb(fb_base + c);
                    }
                }
                let vx = V4(X[base + i]);
                let xs = select(vx, ldexp(vx, sv), is_finite4(vx));
                let xh = (xs - mv) * rstd_sh;
                Y[base + i] = apply_affine_c(xh, wc, bc, s_eff, fbc);
                i += 256u;
                if (i >= end) { break; }
                cg += step_c;
                si += step_s;
                if (si >= hw_or_hwu) {
                    si -= hw_or_hwu;
                    cg += 1u;
                }
            }
        }
        return;
    }

    if (!F32_SCALE || target_shift == 0i) {
        for (var i = start + lid; i < end; i += 256u) {
            let xh = (V4(X[base + i]) - mv) * rstd_sh;
            Y[base + i] = apply_affine(xh, g_base_c, fs_base, fb_base, i, hw_or_hwu);
        }
    } else {
        let sv = vec4<i32>(target_shift);
        for (var i = start + lid; i < end; i += 256u) {
            let vx = V4(X[base + i]);
            let xs = select(vx, ldexp(vx, sv), is_finite4(vx));
            let xh = (xs - mv) * rstd_sh;
            Y[base + i] = apply_affine(xh, g_base_c, fs_base, fb_base, i, hw_or_hwu);
        }
    }
}

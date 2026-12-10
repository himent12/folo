// Pass 2 of spatial-split GroupNorm (+ optional FiLM + optional activation) backward `dx`.
// Launches `(splits, ng, 1)` workgroups (`256` threads/WG). Each WG sums the `splits` partial `(s1, s2, s3)`
// triples from `PART[pbase + 0..splits]` (zero barriers on the warp-reduction path!) and reads `(mean, rstd_s, scale)`
// from `PART[pbase + splits]`, then computes and writes `DX[base + i]` across `[start..end)` in one pass.
//
// `group_norm/split_shader.rs` prepends `vec_prelude` / `vec_prelude_f16`, scalar param preludes,
// `HAS_FILM`, `act_prelude`, `GN_XH_HELPER`, `gn_dx`, `eval_gw`, `eval_gw_c`, `load_b`/`load_fs`/`load_fb`,
// `gn_sum_part_dx`, bindings (`X`, `G`, `W`, optional `B`/`FS`/`FB`, `PART`, `DX`), and `@compute fn main`.
// Params: 0 = units, 1 = splits, 2 = chunk, 3 = cpg, 4 = hw_or_hwu, 5 = num_groups, 6 = inv_m,
//         7 = step_c, 8 = step_s.
//         When `HAS_FILM`: 9 = fs_off, 10 = fs_stride, 11 = fb_off, 12 = fb_stride.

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

fn gn_bwd_dx_apply_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let s_idx = wid.x;
    let row = wid.y;
    let units = pu(0u);
    let splits = pu(1u);
    let chunk = pu(2u);
    let cpg = pu(3u);
    let hw_or_hwu = pu(4u);
    let num_groups = pu(5u);
    let inv_m = pf(6u);
    let step_c = pu(7u);
    let step_s = pu(8u);
    let base = row * units;
    let start = s_idx * chunk;
    let end = min(start + chunk, units);
    let n_idx = row / num_groups;
    let g_base_c = (row - n_idx * num_groups) * cpg;
    var fs_base = 0u;
    var fb_base = 0u;
    if (HAS_FILM) {
        fs_base = pu(9u) + n_idx * pu(10u);
        fb_base = pu(11u) + n_idx * pu(12u);
    }

    let pbase = row * (splits + 1u);
    let sums = gn_sum_part_dx(lid, lane, pbase, splits);
    let st = PART[pbase + splits];
    let mean = st.x;
    let rstd_s = st.y;
    let scale = st.z;
    let c2_d = sums.y * inv_m;
    let c1_adj = sums.x * inv_m - (sums.z * inv_m) * c2_d;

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
        loop {
            if (cg != last_cg) {
                last_cg = cg;
                let c = g_base_c + cg;
                if (HAS_W) { wc = PWS(W[c]); }
                bc = load_b(c);
                if (HAS_FILM) {
                    s_eff = load_fs(fs_base + c);
                    fbc = load_fb(fb_base + c);
                }
            }
            let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
            let gw = eval_gw_c(xh, V4(G[base + i]), wc, bc, s_eff, fbc);
            DX[base + i] = gn_dx(gw - (vec4<f32>(c1_adj) + xh * c2_d), rstd_s, scale);
            i += 256u;
            if (i >= end) { break; }
            cg += step_c;
            si += step_s;
            if (si >= hw_or_hwu) {
                si -= hw_or_hwu;
                cg += 1u;
            }
        }
        return;
    }

    for (var i = start + lid; i < end; i += 256u) {
        let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
        let gw = eval_gw(xh, V4(G[base + i]), g_base_c, fs_base, fb_base, i, hw_or_hwu);
        DX[base + i] = gn_dx(gw - (vec4<f32>(c1_adj) + xh * c2_d), rstd_s, scale);
    }
}

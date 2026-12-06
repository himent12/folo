// Backward `dx` kernel for fused GroupNorm (+ optional FiLM + optional activation) over dense NCHW `[N, C, H, W]`
// (`F32` or `F16` activations and params, `F32` stats).
// `group_norm/shader.rs` prepends `vec_prelude` / `vec_prelude_f16`, scalar param preludes, bindings
// (`X`, `G`, `W`, optional `B`/`FS`/`FB`, `STATS`, `DX`), `eval_gw`, `CACHE_ROW`, `RMS = false`,
// `LANE_HELPERS`, reduction helpers, and `@compute fn main`.
// Params: 0 = ng (`N * G`), 1 = units (`M / 4` when `VEC4` else `M`), 2 = cpg (`C / G`),
//         3 = hw_or_hwu (`hw / 4` when `HW_VEC4` else `hw`), 4 = num_groups (`G`), 5 = `inv_m` (`1 / M`).
//         When `HAS_FILM`: 6 = `fs_off`, 7 = `fs_stride`, 8 = `fb_off`, 9 = `fb_stride`.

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

fn gn_bwd_dx_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let ng = pu(0u);
    let units = pu(1u);
    let cpg = pu(2u);
    let hw_or_hwu = pu(3u);
    let num_groups = pu(4u);
    let inv_m = pf(5u);
    let valid = row < ng;
    let base = row * units;
    let n_idx = row / num_groups;
    let g_base_c = (row - n_idx * num_groups) * cpg;
    var fs_base = 0u;
    var fb_base = 0u;
    if (HAS_FILM) {
        fs_base = pu(6u) + n_idx * pu(7u);
        fb_base = pu(8u) + n_idx * pu(9u);
    }
    var mean = 0.0;
    var rstd_s = 0.0;
    var scale = 1.0;
    if (valid) {
        mean = STATS[row * 3u];
        rstd_s = STATS[row * 3u + 1u];
        scale = STATS[row * 3u + 2u];
    }

    if (CACHE_ROW) {
        var xh0 = vec4<f32>(0.0); var gw0 = vec4<f32>(0.0);
        var xh1 = vec4<f32>(0.0); var gw1 = vec4<f32>(0.0);
        var xh2 = vec4<f32>(0.0); var gw2 = vec4<f32>(0.0);
        var xh3 = vec4<f32>(0.0); var gw3 = vec4<f32>(0.0);
        let i0 = lid;
        let i1 = lid + 256u;
        let i2 = lid + 512u;
        let i3 = lid + 768u;
        let h0 = valid && i0 < units;
        let h1 = valid && i1 < units;
        let h2 = valid && i2 < units;
        let h3 = valid && i3 < units;
        var s1 = 0.0;
        var s2 = 0.0;
        var s3 = 0.0;
        if (h0) {
            xh0 = gn_xh(V4(X[base + i0]), mean, rstd_s, scale);
            gw0 = eval_gw(xh0, V4(G[base + i0]), g_base_c, fs_base, fb_base, i0, hw_or_hwu);
            s1 += lane_sum(gw0); s2 += lane_sum(gw0 * xh0); s3 += lane_sum(xh0);
        }
        if (h1) {
            xh1 = gn_xh(V4(X[base + i1]), mean, rstd_s, scale);
            gw1 = eval_gw(xh1, V4(G[base + i1]), g_base_c, fs_base, fb_base, i1, hw_or_hwu);
            s1 += lane_sum(gw1); s2 += lane_sum(gw1 * xh1); s3 += lane_sum(xh1);
        }
        if (h2) {
            xh2 = gn_xh(V4(X[base + i2]), mean, rstd_s, scale);
            gw2 = eval_gw(xh2, V4(G[base + i2]), g_base_c, fs_base, fb_base, i2, hw_or_hwu);
            s1 += lane_sum(gw2); s2 += lane_sum(gw2 * xh2); s3 += lane_sum(xh2);
        }
        if (h3) {
            xh3 = gn_xh(V4(X[base + i3]), mean, rstd_s, scale);
            gw3 = eval_gw(xh3, V4(G[base + i3]), g_base_c, fs_base, fb_base, i3, hw_or_hwu);
            s1 += lane_sum(gw3); s2 += lane_sum(gw3 * xh3); s3 += lane_sum(xh3);
        }
        let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);
        if (!valid) { return; }
        let c2_d = sums.y * inv_m;
        let c1_adj = sums.x * inv_m - (sums.z * inv_m) * c2_d;
        if (h0) { DX[base + i0] = gn_dx(gw0 - (vec4<f32>(c1_adj) + xh0 * c2_d), rstd_s, scale); }
        if (h1) { DX[base + i1] = gn_dx(gw1 - (vec4<f32>(c1_adj) + xh1 * c2_d), rstd_s, scale); }
        if (h2) { DX[base + i2] = gn_dx(gw2 - (vec4<f32>(c1_adj) + xh2 * c2_d), rstd_s, scale); }
        if (h3) { DX[base + i3] = gn_dx(gw3 - (vec4<f32>(c1_adj) + xh3 * c2_d), rstd_s, scale); }
        return;
    }

    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
            let gw = eval_gw(xh, V4(G[base + i]), g_base_c, fs_base, fb_base, i, hw_or_hwu);
            s1 += lane_sum(gw); s2 += lane_sum(gw * xh); s3 += lane_sum(xh);
        }
    }
    let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);
    if (!valid) { return; }
    let c2_d = sums.y * inv_m;
    let c1_adj = sums.x * inv_m - (sums.z * inv_m) * c2_d;
    for (var i = lid; i < units; i += 256u) {
        let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
        let gw = eval_gw(xh, V4(G[base + i]), g_base_c, fs_base, fb_base, i, hw_or_hwu);
        DX[base + i] = gn_dx(gw - (vec4<f32>(c1_adj) + xh * c2_d), rstd_s, scale);
    }
}

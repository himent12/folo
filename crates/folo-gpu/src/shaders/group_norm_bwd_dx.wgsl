// Backward `dx` kernel for fused GroupNorm over dense NCHW `[N, C, H, W]` (`F32` or `F16` activations, `F32` or `F16` weight, `F32` stats).
// `group_norm.rs` prepends `vec_prelude` / `vec_prelude_f16`, `PW_S` scalar param prelude, `CACHE_ROW`, `RMS = false`, `LANE_HELPERS`, reduction helpers, and `@compute fn main`.
// Params: 0 = ng (`N * G`), 1 = units (`M / 4` when `VEC4` else `M`), 2 = cpg (`C / G`),
//         3 = hw_or_hwu (`hw / 4` when `HW_VEC4` else `hw`), 4 = num_groups (`G`), 5 = `inv_m` (`1 / M`).
// Bindings: 1 = X, 2 = G, 3 = W (`[C]`), 4 = STATS (`[N * G, 3]` = `(mean, rstd_scaled, scale)`), 5 = DX.
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> G: array<E>;
@group(0) @binding(3) var<storage, read> W: array<PW_S>;
@group(0) @binding(4) var<storage, read> STATS: array<f32>;
@group(0) @binding(5) var<storage, read_write> DX: array<E>;

fn load_w(g_base_c: u32, unit: u32, hw_or_hwu: u32) -> vec4<f32> {
    if (!VEC || HW_VEC4) {
        return vec4<f32>(PWS(W[g_base_c + unit / hw_or_hwu]));
    }
    let e0 = unit * 4u;
    let cg0 = e0 / hw_or_hwu;
    let s0 = e0 - cg0 * hw_or_hwu;
    if (s0 + 3u < hw_or_hwu) {
        return vec4<f32>(PWS(W[g_base_c + cg0]));
    }
    return vec4<f32>(
        PWS(W[g_base_c + cg0]),
        PWS(W[g_base_c + (e0 + 1u) / hw_or_hwu]),
        PWS(W[g_base_c + (e0 + 2u) / hw_or_hwu]),
        PWS(W[g_base_c + (e0 + 3u) / hw_or_hwu]),
    );
}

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
    let g_base_c = (row % num_groups) * cpg;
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
            gw0 = V4(G[base + i0]);
            if (HAS_W) { gw0 *= load_w(g_base_c, i0, hw_or_hwu); }
            s1 += lane_sum(gw0); s2 += lane_sum(gw0 * xh0); s3 += lane_sum(xh0);
        }
        if (h1) {
            xh1 = gn_xh(V4(X[base + i1]), mean, rstd_s, scale);
            gw1 = V4(G[base + i1]);
            if (HAS_W) { gw1 *= load_w(g_base_c, i1, hw_or_hwu); }
            s1 += lane_sum(gw1); s2 += lane_sum(gw1 * xh1); s3 += lane_sum(xh1);
        }
        if (h2) {
            xh2 = gn_xh(V4(X[base + i2]), mean, rstd_s, scale);
            gw2 = V4(G[base + i2]);
            if (HAS_W) { gw2 *= load_w(g_base_c, i2, hw_or_hwu); }
            s1 += lane_sum(gw2); s2 += lane_sum(gw2 * xh2); s3 += lane_sum(xh2);
        }
        if (h3) {
            xh3 = gn_xh(V4(X[base + i3]), mean, rstd_s, scale);
            gw3 = V4(G[base + i3]);
            if (HAS_W) { gw3 *= load_w(g_base_c, i3, hw_or_hwu); }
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
            var gw = V4(G[base + i]);
            if (HAS_W) { gw *= load_w(g_base_c, i, hw_or_hwu); }
            s1 += lane_sum(gw); s2 += lane_sum(gw * xh); s3 += lane_sum(xh);
        }
    }
    let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);
    if (!valid) { return; }
    let c2_d = sums.y * inv_m;
    let c1_adj = sums.x * inv_m - (sums.z * inv_m) * c2_d;
    for (var i = lid; i < units; i += 256u) {
        let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
        var gw = V4(G[base + i]);
        if (HAS_W) { gw *= load_w(g_base_c, i, hw_or_hwu); }
        DX[base + i] = gn_dx(gw - (vec4<f32>(c1_adj) + xh * c2_d), rstd_s, scale);
    }
}

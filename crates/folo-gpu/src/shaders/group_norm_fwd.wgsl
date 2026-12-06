// Forward fused GroupNorm over dense NCHW `[N, C, H, W]` (`F32` or `F16` activations, `F32` or `F16` per-channel params, `F32` stats).
// `group_norm.rs` prepends `vec_prelude` / `vec_prelude_f16`, `PW_S`/`PB_S` scalar param preludes, `CACHE_ROW`, `RMS = false`, `LANE_HELPERS`, reduction helpers, and `@compute fn main`.
// Params: 0 = ng (`N * G`), 1 = units (`M / 4` when `VEC4` else `M`), 2 = cpg (`C / G`),
//         3 = hw_or_hwu (`hw / 4` when `HW_VEC4` else `hw`), 4 = num_groups (`G`),
//         5 = `inv_m` (`1 / M`), 6 = `eps`, 7 = `sqrt(eps)`.
// Bindings: 1 = X, 2 = W (`[C]`), 3 = B (`[C]`), 4 = Y, 5 = STATS (`[N * G, 3]` = `(mean, rstd_scaled, scale)`).
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> W: array<PW_S>;
@group(0) @binding(3) var<storage, read> B: array<PB_S>;
@group(0) @binding(4) var<storage, read_write> Y: array<E>;
@group(0) @binding(5) var<storage, read_write> STATS: array<f32>;

fn apply_affine(xh: vec4<f32>, g_base_c: u32, unit: u32, hw_or_hwu: u32) -> E {
    var v = xh;
    if (!HAS_W && !HAS_B) {
        return OUT(v);
    }
    if (!VEC || HW_VEC4) {
        let c = g_base_c + unit / hw_or_hwu;
        if (HAS_W) { v *= PWS(W[c]); }
        if (HAS_B) { v += vec4<f32>(PBS(B[c])); }
        return OUT(v);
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
    return OUT(v);
}

fn gn_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let ng = pu(0u);
    let units = pu(1u);
    let cpg = pu(2u);
    let hw_or_hwu = pu(3u);
    let num_groups = pu(4u);
    let inv_m = pf(5u);
    let eps = pf(6u);
    let eps_sqrt = pf(7u);
    let valid = row < ng;
    let base = row * units;
    let g_base_c = (row % num_groups) * cpg;

    if (CACHE_ROW) {
        var v0 = vec4<f32>(0.0);
        var v1 = vec4<f32>(0.0);
        var v2 = vec4<f32>(0.0);
        var v3 = vec4<f32>(0.0);
        let i0 = lid;
        let i1 = lid + 256u;
        let i2 = lid + 512u;
        let i3 = lid + 768u;
        let h0 = valid && i0 < units;
        let h1 = valid && i1 < units;
        let h2 = valid && i2 < units;
        let h3 = valid && i3 < units;
        if (h0) { v0 = V4(X[base + i0]); }
        if (h1) { v1 = V4(X[base + i1]); }
        if (h2) { v2 = V4(X[base + i2]); }
        if (h3) { v3 = V4(X[base + i3]); }

        var s = 0.0;
        var am = 0.0;
        if (h0) { s += lane_sum(v0); am = max(am, lane_amax(v0)); }
        if (h1) { s += lane_sum(v1); am = max(am, lane_amax(v1)); }
        if (h2) { s += lane_sum(v2); am = max(am, lane_amax(v2)); }
        if (h3) { s += lane_sum(v3); am = max(am, lane_amax(v3)); }
        let sm = reduce_sum_max(lid, sgid, lane, s, am);
        var mean = sm.x * inv_m;
        let raw_nonfinite = !is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y);
        if (raw_nonfinite) {
            var ss = 0.0;
            if (h0) { ss += lane_sum(ldexp(v0, vec4<i32>(-32))); }
            if (h1) { ss += lane_sum(ldexp(v1, vec4<i32>(-32))); }
            if (h2) { ss += lane_sum(ldexp(v2, vec4<i32>(-32))); }
            if (h3) { ss += lane_sum(ldexp(v3, vec4<i32>(-32))); }
            mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * inv_m, 32i);
        }
        let mv = vec4<f32>(mean);
        var sq = 0.0;
        var dam = 0.0;
        if (h0) { let d0 = v0 - mv; sq += lane_sum(d0 * d0); dam = max(dam, lane_amax(d0)); }
        if (h1) { let d1 = v1 - mv; sq += lane_sum(d1 * d1); dam = max(dam, lane_amax(d1)); }
        if (h2) { let d2 = v2 - mv; sq += lane_sum(d2 * d2); dam = max(dam, lane_amax(d2)); }
        if (h3) { let d3 = v3 - mv; sq += lane_sum(d3 * d3); dam = max(dam, lane_amax(d3)); }
        let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
        let ms = sq_m.x * inv_m;
        let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
        let finite_scale = select(sm.y, sq_m.y, is_finite1(sq_m.y));
        let need_scale = !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
            && finite_scale > 0.0 && is_finite1(finite_scale);
        var rstd_s = inverseSqrt(ms + eps);
        var scale_pow = 1.0;
        var shift_s = 0i;
        var inv_adj = 1.0;
        var inv_rms_s = rstd_s;
        if (need_scale) {
            let scale = max(finite_scale, eps_sqrt);
            shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
            scale_pow = ldexp(1.0, shift_s);
            inv_adj = 1.0 / ldexp(scale, shift_s);
            let sv = vec4<i32>(shift_s);
            let ms_s = vec4<f32>(ldexp(mean, shift_s));
            var usq = 0.0;
            if (h0) { let u = (ldexp(v0, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h1) { let u = (ldexp(v1, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h2) { let u = (ldexp(v2, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h3) { let u = (ldexp(v3, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            let usq_tot = reduce_sum1(lid, sgid, lane, usq);
            let es = ldexp(eps_sqrt, shift_s) * inv_adj;
            inv_rms_s = inverseSqrt(usq_tot * inv_m + es * es);
            rstd_s = inv_rms_s * inv_adj;
        }
        if (!valid) { return; }
        if (lid == 0u) {
            STATS[row * 3u] = mean;
            STATS[row * 3u + 1u] = rstd_s;
            STATS[row * 3u + 2u] = scale_pow;
        }
        if (need_scale) {
            let sv = vec4<i32>(shift_s);
            let ms_s = vec4<f32>(ldexp(mean, shift_s));
            if (h0) { Y[base + i0] = apply_affine(((ldexp(v0, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, i0, hw_or_hwu); }
            if (h1) { Y[base + i1] = apply_affine(((ldexp(v1, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, i1, hw_or_hwu); }
            if (h2) { Y[base + i2] = apply_affine(((ldexp(v2, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, i2, hw_or_hwu); }
            if (h3) { Y[base + i3] = apply_affine(((ldexp(v3, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, i3, hw_or_hwu); }
        } else {
            if (h0) { Y[base + i0] = apply_affine((v0 - mv) * rstd_s, g_base_c, i0, hw_or_hwu); }
            if (h1) { Y[base + i1] = apply_affine((v1 - mv) * rstd_s, g_base_c, i1, hw_or_hwu); }
            if (h2) { Y[base + i2] = apply_affine((v2 - mv) * rstd_s, g_base_c, i2, hw_or_hwu); }
            if (h3) { Y[base + i3] = apply_affine((v3 - mv) * rstd_s, g_base_c, i3, hw_or_hwu); }
        }
        return;
    }

    var s = 0.0;
    var am = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            let v = V4(X[base + i]);
            s += lane_sum(v);
            am = max(am, lane_amax(v));
        }
    }
    let sm = reduce_sum_max(lid, sgid, lane, s, am);
    var mean = sm.x * inv_m;
    let raw_nonfinite = !is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y);
    if (raw_nonfinite) {
        var ss = 0.0;
        if (valid) {
            for (var i = lid; i < units; i += 256u) {
                ss += lane_sum(ldexp(V4(X[base + i]), vec4<i32>(-32)));
            }
        }
        mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * inv_m, 32i);
    }

    var sq = 0.0;
    var dam = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            let v = V4(X[base + i]) - vec4<f32>(mean);
            sq += lane_sum(v * v);
            dam = max(dam, lane_amax(v));
        }
    }
    let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
    let ms = sq_m.x * inv_m;
    let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
    let finite_scale = select(sm.y, sq_m.y, is_finite1(sq_m.y));
    let need_scale = !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
        && finite_scale > 0.0 && is_finite1(finite_scale);
    var rstd_s = inverseSqrt(ms + eps);
    var scale_pow = 1.0;
    var shift_s = 0i;
    var inv_adj = 1.0;
    var inv_rms_s = rstd_s;
    if (need_scale) {
        let scale = max(finite_scale, eps_sqrt);
        shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
        scale_pow = ldexp(1.0, shift_s);
        inv_adj = 1.0 / ldexp(scale, shift_s);
        let sv = vec4<i32>(shift_s);
        let ms_s = vec4<f32>(ldexp(mean, shift_s));
        var usq = 0.0;
        if (valid) {
            for (var i = lid; i < units; i += 256u) {
                let u = (ldexp(V4(X[base + i]), sv) - ms_s) * inv_adj;
                usq += lane_sum(u * u);
            }
        }
        let usq_tot = reduce_sum1(lid, sgid, lane, usq);
        let es = ldexp(eps_sqrt, shift_s) * inv_adj;
        inv_rms_s = inverseSqrt(usq_tot * inv_m + es * es);
        rstd_s = inv_rms_s * inv_adj;
    }
    if (!valid) { return; }
    if (lid == 0u) {
        STATS[row * 3u] = mean;
        STATS[row * 3u + 1u] = rstd_s;
        STATS[row * 3u + 2u] = scale_pow;
    }
    let sv = vec4<i32>(shift_s);
    let ms_s = vec4<f32>(ldexp(mean, shift_s));
    let mv = vec4<f32>(mean);
    for (var i = lid; i < units; i += 256u) {
        let vx = V4(X[base + i]);
        let xh = select((vx - mv) * rstd_s, ((ldexp(vx, sv) - ms_s) * inv_adj) * inv_rms_s, need_scale);
        Y[base + i] = apply_affine(xh, g_base_c, i, hw_or_hwu);
    }
}

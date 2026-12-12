// Forward LayerNorm (`!RMS`), LayerNorm+AdaLN, and RMSNorm (`RMS`) over dense `[outer, d]`.
// `layer_norm/shader.rs` prepends bindings, `apply_out`, `row_bases`, `write_stats`, preludes, and `@compute fn main`.

fn norm_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u);
    let units = pu(1u);
    let inv_d = pf(2u);
    let eps = pf(3u);
    let eps_sqrt = pf(4u);
    let valid = row < rows;
    let base = row * units;
    let rb = row_bases(row);
    let sc_base = rb.x;
    let sh_base = rb.y;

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

        var mean = 0.0;
        var raw_amax = 0.0;
        if (!RMS) {
            var s = 0.0;
            var am = 0.0;
            if (h0) { s += lane_sum(v0); am = max(am, lane_amax(v0)); }
            if (h1) { s += lane_sum(v1); am = max(am, lane_amax(v1)); }
            if (h2) { s += lane_sum(v2); am = max(am, lane_amax(v2)); }
            if (h3) { s += lane_sum(v3); am = max(am, lane_amax(v3)); }
            let sm = reduce_sum_max(lid, sgid, lane, s, am);
            mean = sm.x * inv_d;
            raw_amax = sm.y;
            let raw_nonfinite = !is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y);
            if (raw_nonfinite) {
                var ss = 0.0;
                if (h0) { ss += lane_sum(ldexp(v0, vec4<i32>(-32))); }
                if (h1) { ss += lane_sum(ldexp(v1, vec4<i32>(-32))); }
                if (h2) { ss += lane_sum(ldexp(v2, vec4<i32>(-32))); }
                if (h3) { ss += lane_sum(ldexp(v3, vec4<i32>(-32))); }
                mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * inv_d, 32i);
            }
        }

        let mv = select(vec4<f32>(mean), vec4<f32>(0.0), RMS);
        var sq = 0.0;
        var dam = 0.0;
        if (h0) { let d0 = v0 - mv; sq += lane_sum(d0 * d0); dam = max(dam, lane_amax(d0)); }
        if (h1) { let d1 = v1 - mv; sq += lane_sum(d1 * d1); dam = max(dam, lane_amax(d1)); }
        if (h2) { let d2 = v2 - mv; sq += lane_sum(d2 * d2); dam = max(dam, lane_amax(d2)); }
        if (h3) { let d3 = v3 - mv; sq += lane_sum(d3 * d3); dam = max(dam, lane_amax(d3)); }
        let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
        let ms = sq_m.x * inv_d;
        let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
        let finite_scale = select(raw_amax, sq_m.y, RMS || is_finite1(sq_m.y));
        let need_scale = !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
            && finite_scale > 0.0 && is_finite1(finite_scale);
        var rstd = inverseSqrt(ms + eps);
        var shift_s = 0i;
        var inv_adj = 1.0;
        var inv_rms_s = rstd;
        if (need_scale) {
            let scale = max(finite_scale, eps_sqrt);
            shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
            inv_adj = 1.0 / ldexp(scale, shift_s);
            let sv = vec4<i32>(shift_s);
            let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
            var usq = 0.0;
            if (h0) { let u = (ldexp(v0, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h1) { let u = (ldexp(v1, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h2) { let u = (ldexp(v2, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h3) { let u = (ldexp(v3, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            let usq_tot = reduce_sum1(lid, sgid, lane, usq);
            let es = ldexp(eps_sqrt, shift_s) * inv_adj;
            inv_rms_s = inverseSqrt(usq_tot * inv_d + es * es);
            rstd = ldexp(inv_rms_s * inv_adj, shift_s);
        }
        if (!valid) { return; }
        if (lid == 0u) { write_stats(row, mean, rstd); }
        if (need_scale) {
            let sv = vec4<i32>(shift_s);
            let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
            if (h0) { Y[base + i0] = apply_out(((ldexp(v0, sv) - ms_s) * inv_adj) * inv_rms_s, i0, sc_base, sh_base); }
            if (h1) { Y[base + i1] = apply_out(((ldexp(v1, sv) - ms_s) * inv_adj) * inv_rms_s, i1, sc_base, sh_base); }
            if (h2) { Y[base + i2] = apply_out(((ldexp(v2, sv) - ms_s) * inv_adj) * inv_rms_s, i2, sc_base, sh_base); }
            if (h3) { Y[base + i3] = apply_out(((ldexp(v3, sv) - ms_s) * inv_adj) * inv_rms_s, i3, sc_base, sh_base); }
        } else {
            if (h0) { Y[base + i0] = apply_out((v0 - mv) * rstd, i0, sc_base, sh_base); }
            if (h1) { Y[base + i1] = apply_out((v1 - mv) * rstd, i1, sc_base, sh_base); }
            if (h2) { Y[base + i2] = apply_out((v2 - mv) * rstd, i2, sc_base, sh_base); }
            if (h3) { Y[base + i3] = apply_out((v3 - mv) * rstd, i3, sc_base, sh_base); }
        }
        return;
    }

    var mean = 0.0;
    var raw_amax = 0.0;
    if (!RMS) {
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
        mean = sm.x * inv_d;
        raw_amax = sm.y;
        let raw_nonfinite = !is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y);
        if (raw_nonfinite) {
            var ss = 0.0;
            if (valid) {
                for (var i = lid; i < units; i += 256u) {
                    ss += lane_sum(ldexp(V4(X[base + i]), vec4<i32>(-32)));
                }
            }
            mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * inv_d, 32i);
        }
    }

    var sq = 0.0;
    var dam = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            var v = V4(X[base + i]);
            if (!RMS) { v -= vec4<f32>(mean); }
            sq += lane_sum(v * v);
            dam = max(dam, lane_amax(v));
        }
    }
    let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
    let ms = sq_m.x * inv_d;
    let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
    let finite_scale = select(raw_amax, sq_m.y, RMS || is_finite1(sq_m.y));
    let need_scale = !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
        && finite_scale > 0.0 && is_finite1(finite_scale);
    var rstd = inverseSqrt(ms + eps);
    var shift_s = 0i;
    var inv_adj = 1.0;
    var inv_rms_s = rstd;
    if (need_scale) {
        let scale = max(finite_scale, eps_sqrt);
        shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
        inv_adj = 1.0 / ldexp(scale, shift_s);
        let sv = vec4<i32>(shift_s);
        let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
        var usq = 0.0;
        if (valid) {
            for (var i = lid; i < units; i += 256u) {
                let u = (ldexp(V4(X[base + i]), sv) - ms_s) * inv_adj;
                usq += lane_sum(u * u);
            }
        }
        let usq_tot = reduce_sum1(lid, sgid, lane, usq);
        let es = ldexp(eps_sqrt, shift_s) * inv_adj;
        inv_rms_s = inverseSqrt(usq_tot * inv_d + es * es);
        rstd = ldexp(inv_rms_s * inv_adj, shift_s);
    }
    if (!valid) { return; }
    if (lid == 0u) { write_stats(row, mean, rstd); }
    let sv = vec4<i32>(shift_s);
    let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
    let mv = select(vec4<f32>(mean), vec4<f32>(0.0), RMS);
    for (var i = lid; i < units; i += 256u) {
        let vx = V4(X[base + i]);
        let xh = select((vx - mv) * rstd, ((ldexp(vx, sv) - ms_s) * inv_adj) * inv_rms_s, need_scale);
        Y[base + i] = apply_out(xh, i, sc_base, sh_base);
    }
}

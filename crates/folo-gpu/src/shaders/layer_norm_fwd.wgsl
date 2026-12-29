// Shared forward kernel for LayerNorm (`!RMS`), LayerNorm+AdaLN, RMSNorm (`RMS`), and GroupNorm (+FiLM +Act).
// `layer_norm/shader.rs` and `group_norm/shader.rs` prepend `NormFwdRow`, `norm_fwd_row`, `norm_write_stats`,
// `norm_apply_out`, bindings, preludes, and `@compute fn main`.

// Keep `gn_need_scale` and `gn_scale_params` single-return and branchless so FXC (DX12) does not
// misclassify `need_scale` as potentially uninitialized / varying before `reduce_sum1` (X4000 -> X3663).
fn gn_need_scale(sm_y: f32, sq_m: vec2<f32>, inv_m: f32, eps: f32) -> bool {
    let ms = sq_m.x * inv_m;
    let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
    let finite_scale = select(sm_y, max(sm_y, sq_m.y), is_finite1(sq_m.y));
    let cancel = sq_m.y > 0.0 && sq_m.y < sm_y * 1e-4;
    return !sq_nan && (is_inf1(sq_m.x) || finite_scale > 1e18 || cancel || (ms < 1e-30 && eps < 1e-30))
        && finite_scale > 0.0 && is_finite1(finite_scale);
}

fn gn_scale_params(sm_y: f32, sq_m_y: f32, eps_sqrt: f32) -> vec3<f32> {
    let finite_scale = select(sm_y, max(sm_y, sq_m_y), is_finite1(sq_m_y));
    let scale = max(finite_scale, eps_sqrt);
    let shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
    return vec3<f32>(f32(shift_s), ldexp(1.0, shift_s), 1.0 / ldexp(scale, shift_s));
}

fn norm_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let units = pu(1u);
    let valid = row < rows; let base = row * units;
    let rc = norm_fwd_row(row);
    let d_f = f32(select(units, units * 4u, VEC));

    let u0 = lid; let u1 = lid + 256u; let u2 = lid + 512u; let u3 = lid + 768u;
    var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
    if (CACHE_ROW && valid) {
        if (u0 < units) { v0 = V4(X[base + u0]); } if (u1 < units) { v1 = V4(X[base + u1]); }
        if (u2 < units) { v2 = V4(X[base + u2]); } if (u3 < units) { v3 = V4(X[base + u3]); }
    }

    var mean = 0.0; var raw_amax = 0.0;
    if (!RMS) {
        var s = 0.0; var am = 0.0;
        if (CACHE_ROW && valid) {
            if (u0 < units) { s += lane_sum(v0); am = max(am, lane_amax(v0)); }
            if (u1 < units) { s += lane_sum(v1); am = max(am, lane_amax(v1)); }
            if (u2 < units) { s += lane_sum(v2); am = max(am, lane_amax(v2)); }
            if (u3 < units) { s += lane_sum(v3); am = max(am, lane_amax(v3)); }
        } else if (!CACHE_ROW && valid) {
            for (var i = lid; i < units; i += 256u) { let v = V4(X[base + i]); s += lane_sum(v); am = max(am, lane_amax(v)); }
        }
        let sm = reduce_sum_max(lid, sgid, lane, s, am);
        mean = sm.x / d_f; raw_amax = sm.y;
        if (!is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y)) {
            var ss = 0.0;
            if (CACHE_ROW && valid) {
                if (u0 < units) { ss += lane_sum(ldexp(v0, vec4<i32>(-32))); }
                if (u1 < units) { ss += lane_sum(ldexp(v1, vec4<i32>(-32))); }
                if (u2 < units) { ss += lane_sum(ldexp(v2, vec4<i32>(-32))); }
                if (u3 < units) { ss += lane_sum(ldexp(v3, vec4<i32>(-32))); }
            } else if (!CACHE_ROW && valid) {
                for (var i = lid; i < units; i += 256u) { ss += lane_sum(ldexp(V4(X[base + i]), vec4<i32>(-32))); }
            }
            mean = ldexp(reduce_sum1(lid, sgid, lane, ss) / d_f, 32i);
        }
    }

    let mv = select(vec4<f32>(mean), vec4<f32>(0.0), RMS);
    var sq = 0.0; var dam = 0.0;
    if (CACHE_ROW && valid) {
        if (u0 < units) { let d = v0 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
        if (u1 < units) { let d = v1 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
        if (u2 < units) { let d = v2 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
        if (u3 < units) { let d = v3 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
    } else if (!CACHE_ROW && valid) {
        for (var i = lid; i < units; i += 256u) {
            var v = V4(X[base + i]); if (!RMS) { v -= vec4<f32>(mean); }
            sq += lane_sum(v * v); dam = max(dam, lane_amax(v));
        }
    }
    let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
    let sm_y = select(raw_amax, sq_m.y, RMS);
    let need_scale = gn_need_scale(sm_y, sq_m, rc.inv_m, rc.eps);
    var shift_s = 0i; var scale_pow = 1.0; var inv_adj = 1.0;
    var rstd_s = inverseSqrt(sq_m.x * rc.inv_m + rc.eps); var inv_rms_s = rstd_s;
    var stat_need_scale = need_scale; var stat_scale_pow = scale_pow; var stat_shift_s = shift_s;
    if (need_scale) {
        let sp = gn_scale_params(sm_y, sq_m.y, rc.eps_sqrt);
        shift_s = i32(sp.x); scale_pow = sp.y; inv_adj = sp.z;
        stat_scale_pow = scale_pow; stat_shift_s = shift_s;
        let sv = vec4<i32>(shift_s);
        if (!RMS) {
            var a0 = 0.0;
            if (valid && lid == 0u) {
                var first_x = v0.x;
                if (!CACHE_ROW) { first_x = V4(X[base]).x; }
                a0 = ldexp(first_x, shift_s);
            }
            let anchor = reduce_sum1(lid, sgid, lane, a0);
            let av = vec4<f32>(anchor);
            var zs = 0.0;
            if (CACHE_ROW && valid) {
                if (u0 < units) { zs += lane_sum((ldexp(v0, sv) - av) * inv_adj); }
                if (u1 < units) { zs += lane_sum((ldexp(v1, sv) - av) * inv_adj); }
                if (u2 < units) { zs += lane_sum((ldexp(v2, sv) - av) * inv_adj); }
                if (u3 < units) { zs += lane_sum((ldexp(v3, sv) - av) * inv_adj); }
            } else if (!CACHE_ROW && valid) {
                for (var i = lid; i < units; i += 256u) { zs += lane_sum((ldexp(V4(X[base + i]), sv) - av) * inv_adj); }
            }
            let z_mean = reduce_sum1(lid, sgid, lane, zs) / d_f;
            mean = ldexp(anchor + z_mean / inv_adj, -shift_s);
        }
        let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
        var usq = 0.0;
        if (CACHE_ROW && valid) {
            if (u0 < units) { let u = (ldexp(v0, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (u1 < units) { let u = (ldexp(v1, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (u2 < units) { let u = (ldexp(v2, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (u3 < units) { let u = (ldexp(v3, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
        } else if (!CACHE_ROW && valid) {
            for (var i = lid; i < units; i += 256u) { let u = (ldexp(V4(X[base + i]), sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
        }
        let es = ldexp(rc.eps_sqrt, shift_s) * inv_adj;
        let denom = reduce_sum1(lid, sgid, lane, usq) * rc.inv_m + es * es;
        if (denom == 0.0 && rc.eps > 0.0) {
            inv_rms_s = 0.0;
            rstd_s = 1.0 / rc.eps_sqrt;
            stat_need_scale = false; stat_scale_pow = 1.0; stat_shift_s = 0i;
        } else {
            inv_rms_s = inverseSqrt(denom);
            rstd_s = inv_rms_s * inv_adj;
        }
    }
    if (!valid) { return; }
    if (lid == 0u) { norm_write_stats(row, mean, rstd_s, stat_scale_pow, stat_shift_s, stat_need_scale); }
    if (need_scale) {
        let sv = vec4<i32>(shift_s);
        let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
        if (CACHE_ROW) {
            if (u0 < units) { Y[base + u0] = norm_apply_out(((ldexp(v0, sv) - ms_s) * inv_adj) * inv_rms_s, u0, rc); }
            if (u1 < units) { Y[base + u1] = norm_apply_out(((ldexp(v1, sv) - ms_s) * inv_adj) * inv_rms_s, u1, rc); }
            if (u2 < units) { Y[base + u2] = norm_apply_out(((ldexp(v2, sv) - ms_s) * inv_adj) * inv_rms_s, u2, rc); }
            if (u3 < units) { Y[base + u3] = norm_apply_out(((ldexp(v3, sv) - ms_s) * inv_adj) * inv_rms_s, u3, rc); }
        } else {
            for (var i = lid; i < units; i += 256u) {
                let xh = ((ldexp(V4(X[base + i]), sv) - ms_s) * inv_adj) * inv_rms_s;
                Y[base + i] = norm_apply_out(xh, i, rc);
            }
        }
    } else if (CACHE_ROW) {
        if (u0 < units) { Y[base + u0] = norm_apply_out((v0 - mv) * rstd_s, u0, rc); }
        if (u1 < units) { Y[base + u1] = norm_apply_out((v1 - mv) * rstd_s, u1, rc); }
        if (u2 < units) { Y[base + u2] = norm_apply_out((v2 - mv) * rstd_s, u2, rc); }
        if (u3 < units) { Y[base + u3] = norm_apply_out((v3 - mv) * rstd_s, u3, rc); }
    } else {
        for (var i = lid; i < units; i += 256u) {
            Y[base + i] = norm_apply_out((V4(X[base + i]) - mv) * rstd_s, i, rc);
        }
    }
}

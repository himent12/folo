// Shared forward kernel for LayerNorm (`!RMS`), LayerNorm+AdaLN, RMSNorm (`RMS`), and GroupNorm (+FiLM +Act).
// `layer_norm/shader.rs` and `group_norm/shader.rs` prepend `NormFwdRow`, `norm_fwd_row`, `norm_write_stats`,
// `norm_apply_out`, bindings, preludes, and `@compute fn main`.

// Keep `gn_need_scale` and `gn_scale_params` single-return and branchless so FXC (DX12) does not
// misclassify `need_scale` as potentially uninitialized / varying before `reduce_sum1` (X4000 -> X3663).
fn gn_need_scale(sm_y: f32, sq_m: vec2<f32>, inv_m: f32, eps: f32) -> bool {
    let ms = sq_m.x * inv_m;
    let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
    let finite_scale = select(sm_y, sq_m.y, is_finite1(sq_m.y));
    return !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
        && finite_scale > 0.0 && is_finite1(finite_scale);
}

fn gn_scale_params(sm_y: f32, sq_m_y: f32, eps_sqrt: f32) -> vec3<f32> {
    let finite_scale = select(sm_y, sq_m_y, is_finite1(sq_m_y));
    let scale = max(finite_scale, eps_sqrt);
    let shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
    return vec3<f32>(f32(shift_s), ldexp(1.0, shift_s), 1.0 / ldexp(scale, shift_s));
}

fn norm_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let units = pu(1u);
    let valid = row < rows; let base = row * units;
    let rc = norm_fwd_row(row);

    var vs: array<vec4<f32>, 4>;
    if (CACHE_ROW && valid) {
        for (var j = 0u; j < 4u; j++) { let idx = lid + j * 256u; if (idx < units) { vs[j] = V4(X[base + idx]); } }
    }

    var mean = 0.0; var raw_amax = 0.0;
    if (!RMS) {
        var s = 0.0; var am = 0.0;
        if (CACHE_ROW && valid) {
            for (var j = 0u; j < 4u; j++) { if (lid + j * 256u < units) { s += lane_sum(vs[j]); am = max(am, lane_amax(vs[j])); } }
        } else if (!CACHE_ROW && valid) {
            for (var i = lid; i < units; i += 256u) { let v = V4(X[base + i]); s += lane_sum(v); am = max(am, lane_amax(v)); }
        }
        let sm = reduce_sum_max(lid, sgid, lane, s, am);
        mean = sm.x * rc.inv_m; raw_amax = sm.y;
        if (!is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y)) {
            var ss = 0.0;
            if (CACHE_ROW && valid) {
                for (var j = 0u; j < 4u; j++) { if (lid + j * 256u < units) { ss += lane_sum(ldexp(vs[j], vec4<i32>(-32))); } }
            } else if (!CACHE_ROW && valid) {
                for (var i = lid; i < units; i += 256u) { ss += lane_sum(ldexp(V4(X[base + i]), vec4<i32>(-32))); }
            }
            mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * rc.inv_m, 32i);
        }
    }

    let mv = select(vec4<f32>(mean), vec4<f32>(0.0), RMS);
    var sq = 0.0; var dam = 0.0;
    if (CACHE_ROW && valid) {
        for (var j = 0u; j < 4u; j++) { if (lid + j * 256u < units) { let d = vs[j] - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); } }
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
    if (need_scale) {
        let sp = gn_scale_params(sm_y, sq_m.y, rc.eps_sqrt);
        shift_s = i32(sp.x); scale_pow = sp.y; inv_adj = sp.z;
        let sv = vec4<i32>(shift_s);
        let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
        var usq = 0.0;
        if (CACHE_ROW && valid) {
            for (var j = 0u; j < 4u; j++) { if (lid + j * 256u < units) { let u = (ldexp(vs[j], sv) - ms_s) * inv_adj; usq += lane_sum(u * u); } }
        } else if (!CACHE_ROW && valid) {
            for (var i = lid; i < units; i += 256u) { let u = (ldexp(V4(X[base + i]), sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
        }
        let es = ldexp(rc.eps_sqrt, shift_s) * inv_adj;
        inv_rms_s = inverseSqrt(reduce_sum1(lid, sgid, lane, usq) * rc.inv_m + es * es);
        rstd_s = inv_rms_s * inv_adj;
    }
    if (!valid) { return; }
    if (lid == 0u) { norm_write_stats(row, mean, rstd_s, scale_pow, shift_s, need_scale); }
    let sv = vec4<i32>(shift_s);
    let ms_s = select(vec4<f32>(ldexp(mean, shift_s)), vec4<f32>(0.0), RMS);
    if (CACHE_ROW) {
        for (var j = 0u; j < 4u; j++) {
            let idx = lid + j * 256u;
            if (idx < units) {
                let xh = select((vs[j] - mv) * rstd_s, ((ldexp(vs[j], sv) - ms_s) * inv_adj) * inv_rms_s, need_scale);
                Y[base + idx] = norm_apply_out(xh, idx, rc);
            }
        }
    } else {
        for (var i = lid; i < units; i += 256u) {
            let vx = V4(X[base + i]);
            let xh = select((vx - mv) * rstd_s, ((ldexp(vx, sv) - ms_s) * inv_adj) * inv_rms_s, need_scale);
            Y[base + i] = norm_apply_out(xh, i, rc);
        }
    }
}

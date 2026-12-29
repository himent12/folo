// Warp-per-row (2 rows per 64-thread workgroup, 32 lanes per row, zero barriers, zero shared memory)
// forward kernel for LayerNorm (`!RMS`), RMSNorm (`RMS`), LayerNorm+AdaLN, and fused
// `Gated-Residual (+ optional delta_bias) + LayerNorm/AdaLN` (`norm_res_fwd`).
//
// Callers prepend `NormFwdRow`, `norm_fwd_row`, `norm_load_in`, `norm_write_stats`, `norm_apply_out`,
// bindings, preludes (`E`, `V4`, `OUT`), `const RMS: bool`, `LANE_HELPERS`, and `@compute @workgroup_size(64)`.
// Every `subgroupAdd` / `subgroupMax` call is at top-level uniform control flow for strict Naga/DXC/SPIR-V
// uniformity.

fn gn_need_scale(sm_y: f32, sq_m: vec2<f32>, inv_m: f32, eps: f32) -> bool {
    let ms = sq_m.x * inv_m;
    let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
    let finite_scale = select(sm_y, max(sm_y, sq_m.y), is_finite1(sq_m.y));
    return !sq_nan && (is_inf1(sq_m.x) || finite_scale > 1e18 || (ms < 1e-30 && eps < 1e-30))
        && finite_scale > 0.0 && is_finite1(finite_scale);
}

fn gn_scale_params(sm_y: f32, sq_m_y: f32, eps_sqrt: f32) -> vec3<f32> {
    let finite_scale = select(sm_y, max(sm_y, sq_m_y), is_finite1(sq_m_y));
    let scale = max(finite_scale, eps_sqrt);
    let shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
    return vec3<f32>(f32(shift_s), ldexp(1.0, shift_s), 1.0 / ldexp(scale, shift_s));
}

fn norm_warp_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let sg = min(sgid, 1u);
    let row = (wid.y * nwg.x + wid.x) * 2u + sg;
    let rows = pu(0u); let units = pu(1u);
    let valid = row < rows; let base = row * units;
    let rc = norm_fwd_row(row);
    let d_f = f32(select(units, units * 4u, VEC));

    let u0 = lane; let u1 = lane + 32u; let u2 = lane + 64u; let u3 = lane + 96u;
    var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
    if (valid) {
        if (u0 < units) { v0 = norm_load_in(base + u0, u0, rc); }
        if (u1 < units) { v1 = norm_load_in(base + u1, u1, rc); }
        if (u2 < units) { v2 = norm_load_in(base + u2, u2, rc); }
        if (u3 < units) { v3 = norm_load_in(base + u3, u3, rc); }
    }

    var mean = 0.0; var raw_amax = 0.0;
    if (!RMS) {
        var s = 0.0; var am = 0.0;
        if (valid) {
            if (u0 < units) { s += lane_sum(v0); am = max(am, lane_amax(v0)); }
            if (u1 < units) { s += lane_sum(v1); am = max(am, lane_amax(v1)); }
            if (u2 < units) { s += lane_sum(v2); am = max(am, lane_amax(v2)); }
            if (u3 < units) { s += lane_sum(v3); am = max(am, lane_amax(v3)); }
        }
        let sm_x = subgroupAdd(s);
        let sm_y = subgroupMax(am);
        mean = sm_x / d_f; raw_amax = sm_y;
        let mean_ovf = !is_finite1(sm_x) && sm_y > 0.0 && is_finite1(sm_y);
        var ss = 0.0;
        if (mean_ovf && valid) {
            if (u0 < units) { ss += lane_sum(ldexp(v0, vec4<i32>(-32))); }
            if (u1 < units) { ss += lane_sum(ldexp(v1, vec4<i32>(-32))); }
            if (u2 < units) { ss += lane_sum(ldexp(v2, vec4<i32>(-32))); }
            if (u3 < units) { ss += lane_sum(ldexp(v3, vec4<i32>(-32))); }
        }
        let ss_sum = subgroupAdd(ss);
        if (mean_ovf) { mean = ldexp(ss_sum / d_f, 32i); }
    }

    let mv = select(vec4<f32>(mean), vec4<f32>(0.0), RMS);
    var sq = 0.0; var dam = 0.0;
    if (valid) {
        if (u0 < units) { let d = v0 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
        if (u1 < units) { let d = v1 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
        if (u2 < units) { let d = v2 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
        if (u3 < units) { let d = v3 - mv; sq += lane_sum(d * d); dam = max(dam, lane_amax(d)); }
    }
    let sq_x = subgroupAdd(sq);
    let sq_y = subgroupMax(dam);
    let sm_y = select(raw_amax, sq_y, RMS);
    let need_scale = gn_need_scale(sm_y, vec2<f32>(sq_x, sq_y), rc.inv_m, rc.eps);
    var shift_s = 0i; var scale_pow = 1.0; var inv_adj = 1.0; var es = 0.0;
    if (need_scale) {
        let sp = gn_scale_params(sm_y, sq_y, rc.eps_sqrt);
        shift_s = i32(sp.x); scale_pow = sp.y; inv_adj = sp.z;
        es = ldexp(rc.eps_sqrt, shift_s) * inv_adj;
    }
    let sv = vec4<i32>(shift_s);
    var anchor = 0.0; var z_mean = 0.0;
    if (!RMS) {
        let a0 = select(0.0, ldexp(v0.x, shift_s), need_scale && valid);
        anchor = subgroupBroadcastFirst(a0);
        var zs = 0.0;
        if (need_scale && valid) {
            let av = vec4<f32>(anchor);
            if (u0 < units) { zs += lane_sum((ldexp(v0, sv) - av) * inv_adj); }
            if (u1 < units) { zs += lane_sum((ldexp(v1, sv) - av) * inv_adj); }
            if (u2 < units) { zs += lane_sum((ldexp(v2, sv) - av) * inv_adj); }
            if (u3 < units) { zs += lane_sum((ldexp(v3, sv) - av) * inv_adj); }
        }
        let zs_sum = subgroupAdd(zs);
        if (need_scale) {
            z_mean = zs_sum / d_f;
            mean = ldexp(anchor + z_mean / inv_adj, -shift_s);
        }
    }
    let av = select(vec4<f32>(anchor), vec4<f32>(0.0), RMS);
    let zmv = select(vec4<f32>(z_mean), vec4<f32>(0.0), RMS);
    var usq = 0.0;
    if (need_scale && valid) {
        if (u0 < units) { let u = (ldexp(v0, sv) - av) * inv_adj - zmv; usq += lane_sum(u * u); }
        if (u1 < units) { let u = (ldexp(v1, sv) - av) * inv_adj - zmv; usq += lane_sum(u * u); }
        if (u2 < units) { let u = (ldexp(v2, sv) - av) * inv_adj - zmv; usq += lane_sum(u * u); }
        if (u3 < units) { let u = (ldexp(v3, sv) - av) * inv_adj - zmv; usq += lane_sum(u * u); }
    }
    let usq_sum = subgroupAdd(usq);
    var rstd_s = inverseSqrt(sq_x * rc.inv_m + rc.eps); var inv_rms_s = rstd_s;
    var stat_need_scale = need_scale; var stat_scale_pow = scale_pow; var stat_shift_s = shift_s;
    if (need_scale) {
        let denom = usq_sum * rc.inv_m + es * es;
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
    if (lane == 0u) { norm_write_stats(row, mean, rstd_s, stat_scale_pow, stat_shift_s, stat_need_scale); }
    if (need_scale) {
        if (u0 < units) { Y[base + u0] = norm_apply_out(((ldexp(v0, sv) - av) * inv_adj - zmv) * inv_rms_s, u0, rc); }
        if (u1 < units) { Y[base + u1] = norm_apply_out(((ldexp(v1, sv) - av) * inv_adj - zmv) * inv_rms_s, u1, rc); }
        if (u2 < units) { Y[base + u2] = norm_apply_out(((ldexp(v2, sv) - av) * inv_adj - zmv) * inv_rms_s, u2, rc); }
        if (u3 < units) { Y[base + u3] = norm_apply_out(((ldexp(v3, sv) - av) * inv_adj - zmv) * inv_rms_s, u3, rc); }
    } else {
        if (u0 < units) { Y[base + u0] = norm_apply_out((v0 - mv) * rstd_s, u0, rc); }
        if (u1 < units) { Y[base + u1] = norm_apply_out((v1 - mv) * rstd_s, u1, rc); }
        if (u2 < units) { Y[base + u2] = norm_apply_out((v2 - mv) * rstd_s, u2, rc); }
        if (u3 < units) { Y[base + u3] = norm_apply_out((v3 - mv) * rstd_s, u3, rc); }
    }
}

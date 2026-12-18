// Single-dispatch fused GroupNorm + optional AdaGN/FiLM + optional GELU/SiLU over dense NCHW `[B, C, H, W]`.
// 100% WebGPU/wasm32 portable: 1 workgroup of 256 threads per `(batch, group)`, portable shared-memory tree
// reduction, F32 statistics/accumulation, and native F32 or F16 storage.
// `kernels/vision/adagn.rs` prepends `vec_prelude_for`, parameter `scalar_io` helpers, and storage bindings.
// Spec constants: VEC4, HW_VEC4, CACHE, HAS_GAMMA, HAS_BETA, HAS_FS, HAS_FB, ACT (0=None, 1=Gelu, 2=Silu),
//                 G_F16, B_F16, FS_F16, FB_F16.
// Params: 0 = ng, 1 = units, 2 = cpg, 3 = hw_or_hwu, 4 = num_groups, 5 = inv_m (f32), 6 = eps (f32),
//         7 = sqrt(eps) (f32), 8 = step_c, 9 = step_s, 10 = fs_off, 11 = fs_stride, 12 = fb_off, 13 = fb_stride.

var<workgroup> sh_n: array<f32, 256>;
var<workgroup> sh_m: array<f32, 256>;
var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_u2: vec2<f32>;
var<workgroup> sh_u4: vec4<f32>;

fn adagn_is_fin1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }

fn adagn_isnan4(x: vec4<f32>) -> vec4<bool> {
    return (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u);
}

fn adagn_lane_sum(v: vec4<f32>) -> f32 {
    if (VEC) { return (v.x + v.y) + (v.z + v.w); }
    return v.x;
}

fn adagn_lane_amax_or_inf(v: vec4<f32>) -> f32 {
    let a = bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu);
    let m = select(a.x, max(max(a.x, a.y), max(a.z, a.w)), VEC);
    if (m >= 0x7f800000u) { return bitcast<f32>(0x7f800000u); }
    return bitcast<f32>(m);
}

fn lane_amax_bits(v: vec4<f32>) -> vec4<u32> {
    return bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu);
}

fn amax_bits_to_f32(am_u: vec4<u32>) -> f32 {
    let m = select(am_u.x, max(max(am_u.x, am_u.y), max(am_u.z, am_u.w)), VEC);
    if (m >= 0x7f800000u) { return bitcast<f32>(0x7f800000u); }
    return bitcast<f32>(m);
}

fn adagn_tanh4(x: vec4<f32>) -> vec4<f32> {
    let clamped = tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0)));
    return select(select(clamped, sign(x), abs(x) >= vec4<f32>(9.0)), x, adagn_isnan4(x));
}

fn adagn_act(x: vec4<f32>) -> vec4<f32> {
    if (ACT == 0u) { return x; }
    if (ACT == 1u) {
        let xc = clamp(x, vec4<f32>(-10.0), vec4<f32>(10.0));
        let u = 0.7978845608028654 * (xc + 0.044715 * xc * xc * xc);
        let raw = 0.5 * xc * (vec4<f32>(1.0) + adagn_tanh4(u));
        let sat = select(vec4<f32>(0.0), x, x >= vec4<f32>(0.0));
        return select(select(raw, sat, abs(x) >= vec4<f32>(10.0)), x, adagn_isnan4(x));
    }
    let e = exp(-abs(x));
    let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);
    return x * select(e * r, r, x >= vec4<f32>(0.0));
}

fn adagn_load_c(c: u32, fs_base: u32, fb_base: u32) -> vec4<f32> {
    var gc = 1.0; var bc = 0.0; var sc = 1.0; var fc = 0.0;
    if (HAS_GAMMA) { gc = PGL(GAMMA[c]); }
    if (HAS_BETA) { bc = PBL(BETA[c]); }
    if (HAS_FS) { sc = 1.0 + PFSL(FILM_SCALE[fs_base + c]); }
    if (HAS_FB) { fc = PFBL(FILM_SHIFT[fb_base + c]); }
    return vec4<f32>(gc, bc, sc, fc);
}

fn adagn_load_affine(c: u32, fs_base: u32, fb_base: u32, rstd: f32) -> vec2<f32> {
    let cp = adagn_load_c(c, fs_base, fb_base);
    return vec2<f32>(rstd * cp.x * cp.z, cp.y * cp.z + cp.w);
}

fn adagn_apply_affine(dx: vec4<f32>, aff: vec2<f32>) -> E {
    return OUT(adagn_act(dx * aff.x + vec4<f32>(aff.y)));
}

fn adagn_apply_c(xh: vec4<f32>, cp: vec4<f32>) -> E {
    var v = xh;
    if (HAS_GAMMA) { v *= cp.x; }
    if (HAS_BETA) { v += vec4<f32>(cp.y); }
    if (HAS_FS) { v *= cp.z; }
    if (HAS_FB) { v += vec4<f32>(cp.w); }
    return OUT(adagn_act(v));
}

fn adagn_apply_unit(xh: vec4<f32>, g_base_c: u32, fs_base: u32, fb_base: u32, unit: u32, hw_or_hwu: u32) -> E {
    if (!HAS_GAMMA && !HAS_BETA && !HAS_FS && !HAS_FB) { return OUT(adagn_act(xh)); }
    if (!VEC || HW_VEC4) {
        return adagn_apply_c(xh, adagn_load_c(g_base_c + unit / hw_or_hwu, fs_base, fb_base));
    }
    let e0 = unit * 4u;
    let cg0 = e0 / hw_or_hwu;
    let s0 = e0 - cg0 * hw_or_hwu;
    if (s0 + 3u < hw_or_hwu) {
        return adagn_apply_c(xh, adagn_load_c(g_base_c + cg0, fs_base, fb_base));
    }
    let c0 = g_base_c + cg0;
    let c1 = g_base_c + (e0 + 1u) / hw_or_hwu;
    let c2 = g_base_c + (e0 + 2u) / hw_or_hwu;
    let c3 = g_base_c + (e0 + 3u) / hw_or_hwu;
    var v = xh;
    if (HAS_GAMMA) { v *= vec4<f32>(PGL(GAMMA[c0]), PGL(GAMMA[c1]), PGL(GAMMA[c2]), PGL(GAMMA[c3])); }
    if (HAS_BETA) { v += vec4<f32>(PBL(BETA[c0]), PBL(BETA[c1]), PBL(BETA[c2]), PBL(BETA[c3])); }
    if (HAS_FS) {
        v *= vec4<f32>(
            1.0 + PFSL(FILM_SCALE[fs_base + c0]),
            1.0 + PFSL(FILM_SCALE[fs_base + c1]),
            1.0 + PFSL(FILM_SCALE[fs_base + c2]),
            1.0 + PFSL(FILM_SCALE[fs_base + c3]),
        );
    }
    if (HAS_FB) {
        v += vec4<f32>(
            PFBL(FILM_SHIFT[fb_base + c0]),
            PFBL(FILM_SHIFT[fb_base + c1]),
            PFBL(FILM_SHIFT[fb_base + c2]),
            PFBL(FILM_SHIFT[fb_base + c3]),
        );
    }
    return OUT(adagn_act(v));
}

fn reduce_sum_max(lid: u32, s: f32, mx: f32) -> vec2<f32> {
    sh_m[lid] = s;
    sh_q[lid] = mx;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) {
            sh_m[lid] += sh_m[lid + step];
            sh_q[lid] = max(sh_q[lid], sh_q[lid + step]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u2 = vec2<f32>(sh_m[0], sh_q[0]); }
    return workgroupUniformLoad(&sh_u2);
}

fn reduce_sum1(lid: u32, s: f32) -> f32 {
    sh_m[lid] = s;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_m[lid] += sh_m[lid + step]; }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u2 = vec2<f32>(sh_m[0], 0.0); }
    return workgroupUniformLoad(&sh_u2).x;
}

fn chan_merge(na: f32, ma: f32, qa: f32, nb: f32, mb: f32, qb: f32) -> vec3<f32> {
    if (na == 0.0) { return vec3<f32>(nb, mb, qb); }
    if (nb <= 0.0) { return vec3<f32>(na, ma, qa); }
    let n = na + nb;
    let d = mb - ma;
    let delta = d * (nb / n);
    return vec3<f32>(n, ma + delta, qa + qb + d * (delta * na));
}

fn stats_finish_shifted(k: f32, a4: vec4<f32>, s1: vec4<f32>, s2: vec4<f32>) -> vec3<f32> {
    let inv_k = 1.0 / k;
    let m4 = s1 * inv_k;
    let raw_q4 = s2 - s1 * m4;
    let q4 = select(raw_q4, vec4<f32>(0.0), raw_q4 < vec4<f32>(0.0));
    if (!VEC) {
        return vec3<f32>(k, a4.x + m4.x, select(q4.x, a4.x - a4.x, !adagn_is_fin1(a4.x)));
    }
    let r0 = m4.x;
    let r1 = (a4.y - a4.x) + m4.y;
    let r2 = (a4.z - a4.x) + m4.z;
    let r3 = (a4.w - a4.x) + m4.w;
    let d01 = r1 - r0; let m01 = r0 + 0.5 * d01; let q01 = q4.x + q4.y + (0.5 * k * d01) * d01;
    let d23 = r3 - r2; let m23 = r2 + 0.5 * d23; let q23 = q4.z + q4.w + (0.5 * k * d23) * d23;
    let d_all = m23 - m01;
    let fin = (bitcast<vec4<u32>>(a4) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
    let m2 = select(bitcast<f32>(0x7fc00000u), q01 + q23 + (k * d_all) * d_all, all(fin));
    return vec3<f32>(4.0 * k, a4.x + (m01 + 0.5 * d_all), m2);
}

fn stats_slice(base: u32, units: u32, lid: u32, valid: bool) -> vec4<f32> {
    if (!valid || lid >= units) { return vec4<f32>(0.0); }
    let a4 = V4(X[base + lid]);
    var am_u = lane_amax_bits(a4);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var k = 1u;
    var i = lid + 256u;
    for (; i + 768u < units; i += 1024u) {
        let x0 = V4(X[base + i]);
        let x1 = V4(X[base + i + 256u]);
        let x2 = V4(X[base + i + 512u]);
        let x3 = V4(X[base + i + 768u]);
        am_u = max(am_u, max(max(lane_amax_bits(x0), lane_amax_bits(x1)),
                             max(lane_amax_bits(x2), lane_amax_bits(x3))));
        let d0 = x0 - a4; let d1 = x1 - a4; let d2 = x2 - a4; let d3 = x3 - a4;
        s1 += (d0 + d1) + (d2 + d3);
        s2 += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        k += 4u;
    }
    for (; i < units; i += 256u) {
        let xv = V4(X[base + i]);
        am_u = max(am_u, lane_amax_bits(xv));
        let d = xv - a4;
        s1 += d;
        s2 += d * d;
        k += 1u;
    }
    return vec4<f32>(stats_finish_shifted(f32(k), a4, s1, s2), amax_bits_to_f32(am_u));
}

fn stats_slice_scaled(base: u32, units: u32, lid: u32, valid: bool, shift_s: i32) -> vec3<f32> {
    if (!valid || lid >= units) { return vec3<f32>(0.0); }
    let sv = vec4<i32>(shift_s);
    let a4 = ldexp(V4(X[base + lid]), sv);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var k = 1u;
    var i = lid + 256u;
    for (; i + 768u < units; i += 1024u) {
        let d0 = ldexp(V4(X[base + i]), sv) - a4;
        let d1 = ldexp(V4(X[base + i + 256u]), sv) - a4;
        let d2 = ldexp(V4(X[base + i + 512u]), sv) - a4;
        let d3 = ldexp(V4(X[base + i + 768u]), sv) - a4;
        s1 += (d0 + d1) + (d2 + d3);
        s2 += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        k += 4u;
    }
    for (; i < units; i += 256u) {
        let d = ldexp(V4(X[base + i]), sv) - a4;
        s1 += d;
        s2 += d * d;
        k += 1u;
    }
    return stats_finish_shifted(f32(k), a4, s1, s2);
}

fn reduce_chan_max(lid: u32, st: vec3<f32>, am: f32) -> vec4<f32> {
    sh_n[lid] = st.x;
    sh_m[lid] = st.y;
    sh_q[lid] = st.z;
    sh_a[lid] = am;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) {
            let mg = chan_merge(
                sh_n[lid], sh_m[lid], sh_q[lid],
                sh_n[lid + step], sh_m[lid + step], sh_q[lid + step],
            );
            sh_n[lid] = mg.x;
            sh_m[lid] = mg.y;
            sh_q[lid] = mg.z;
            sh_a[lid] = max(sh_a[lid], sh_a[lid + step]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u4 = vec4<f32>(sh_n[0], sh_m[0], sh_q[0], sh_a[0]); }
    return workgroupUniformLoad(&sh_u4);
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let row = wid.y * nwg.x + wid.x;
    let ng = pu(0u);
    let units = pu(1u);
    let cpg = pu(2u);
    let hw_or_hwu = pu(3u);
    let num_groups = pu(4u);
    let inv_m = pf(5u);
    let eps = pf(6u);
    let eps_sqrt = pf(7u);
    let step_c = pu(8u);
    let step_s = pu(9u);
    let valid = row < ng;
    let base = row * units;
    let n_idx = row / num_groups;
    let g_base_c = (row - n_idx * num_groups) * cpg;
    var fs_base = 0u;
    var fb_base = 0u;
    if (HAS_FS) { fs_base = pu(10u) + n_idx * pu(11u); }
    if (HAS_FB) { fb_base = pu(12u) + n_idx * pu(13u); }

    if (CACHE) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
        let i0 = lid; let i1 = lid + 256u; let i2 = lid + 512u; let i3 = lid + 768u;
        let h0 = valid && i0 < units; let h1 = valid && i1 < units;
        let h2 = valid && i2 < units; let h3 = valid && i3 < units;
        if (h0) { v0 = V4(X[base + i0]); }
        if (h1) { v1 = V4(X[base + i1]); }
        if (h2) { v2 = V4(X[base + i2]); }
        if (h3) { v3 = V4(X[base + i3]); }

        var s = 0.0; var am = 0.0;
        if (h0) { s += adagn_lane_sum(v0); am = max(am, adagn_lane_amax_or_inf(v0)); }
        if (h1) { s += adagn_lane_sum(v1); am = max(am, adagn_lane_amax_or_inf(v1)); }
        if (h2) { s += adagn_lane_sum(v2); am = max(am, adagn_lane_amax_or_inf(v2)); }
        if (h3) { s += adagn_lane_sum(v3); am = max(am, adagn_lane_amax_or_inf(v3)); }
        let sm = reduce_sum_max(lid, s, am);
        var mean = sm.x * inv_m;
        if (!adagn_is_fin1(sm.x) && sm.y > 0.0 && adagn_is_fin1(sm.y)) {
            var ss = 0.0;
            if (h0) { ss += adagn_lane_sum(ldexp(v0, vec4<i32>(-32))); }
            if (h1) { ss += adagn_lane_sum(ldexp(v1, vec4<i32>(-32))); }
            if (h2) { ss += adagn_lane_sum(ldexp(v2, vec4<i32>(-32))); }
            if (h3) { ss += adagn_lane_sum(ldexp(v3, vec4<i32>(-32))); }
            mean = ldexp(reduce_sum1(lid, ss) * inv_m, 32i);
        }
        let mv = vec4<f32>(mean);
        var sq = 0.0; var dam = 0.0;
        if (h0) { let d0 = v0 - mv; sq += adagn_lane_sum(d0 * d0); dam = max(dam, adagn_lane_amax_or_inf(d0)); }
        if (h1) { let d1 = v1 - mv; sq += adagn_lane_sum(d1 * d1); dam = max(dam, adagn_lane_amax_or_inf(d1)); }
        if (h2) { let d2 = v2 - mv; sq += adagn_lane_sum(d2 * d2); dam = max(dam, adagn_lane_amax_or_inf(d2)); }
        if (h3) { let d3 = v3 - mv; sq += adagn_lane_sum(d3 * d3); dam = max(dam, adagn_lane_amax_or_inf(d3)); }
        let sq_m = reduce_sum_max(lid, sq, dam);
        let ms = sq_m.x * inv_m;
        let finite_scale = select(sm.y, sq_m.y, adagn_is_fin1(sq_m.y));
        let need_scale = adagn_is_fin1(sm.y)
            && (!adagn_is_fin1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
            && finite_scale > 0.0 && adagn_is_fin1(finite_scale);
        var rstd = inverseSqrt(ms + eps);
        var shift_s = 0i;
        var inv_adj = 1.0;
        var inv_rms_s = rstd;
        if (need_scale) {
            let scale = max(finite_scale, eps_sqrt);
            shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
            inv_adj = 1.0 / ldexp(scale, shift_s);
            let sv = vec4<i32>(shift_s);
            let ms_s = vec4<f32>(ldexp(mean, shift_s));
            var usq = 0.0;
            if (h0) { let u = (ldexp(v0, sv) - ms_s) * inv_adj; usq += adagn_lane_sum(u * u); }
            if (h1) { let u = (ldexp(v1, sv) - ms_s) * inv_adj; usq += adagn_lane_sum(u * u); }
            if (h2) { let u = (ldexp(v2, sv) - ms_s) * inv_adj; usq += adagn_lane_sum(u * u); }
            if (h3) { let u = (ldexp(v3, sv) - ms_s) * inv_adj; usq += adagn_lane_sum(u * u); }
            let es = ldexp(eps_sqrt, shift_s) * inv_adj;
            let var_u = reduce_sum1(lid, usq) * inv_m + es * es;
            inv_rms_s = select(inverseSqrt(var_u), 0.0, var_u == 0.0 && eps > 0.0);
        }
        if (!valid) { return; }
        if (need_scale) {
            let sv = vec4<i32>(shift_s);
            let ms_s = vec4<f32>(ldexp(mean, shift_s));
            if (h0) { Y[base + i0] = adagn_apply_unit(((ldexp(v0, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, fs_base, fb_base, i0, hw_or_hwu); }
            if (h1) { Y[base + i1] = adagn_apply_unit(((ldexp(v1, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, fs_base, fb_base, i1, hw_or_hwu); }
            if (h2) { Y[base + i2] = adagn_apply_unit(((ldexp(v2, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, fs_base, fb_base, i2, hw_or_hwu); }
            if (h3) { Y[base + i3] = adagn_apply_unit(((ldexp(v3, sv) - ms_s) * inv_adj) * inv_rms_s, g_base_c, fs_base, fb_base, i3, hw_or_hwu); }
        } else {
            if (h0) { Y[base + i0] = adagn_apply_unit((v0 - mv) * rstd, g_base_c, fs_base, fb_base, i0, hw_or_hwu); }
            if (h1) { Y[base + i1] = adagn_apply_unit((v1 - mv) * rstd, g_base_c, fs_base, fb_base, i1, hw_or_hwu); }
            if (h2) { Y[base + i2] = adagn_apply_unit((v2 - mv) * rstd, g_base_c, fs_base, fb_base, i2, hw_or_hwu); }
            if (h3) { Y[base + i3] = adagn_apply_unit((v3 - mv) * rstd, g_base_c, fs_base, fb_base, i3, hw_or_hwu); }
        }
        return;
    }

    // Streaming single-read anchor-shifted moments + Chan tree merge (2 global reads + 1 global write total).
    let raw = stats_slice(base, units, lid, valid);
    let tot = reduce_chan_max(lid, raw.xyz, raw.w);
    var mean_sh = tot.y;
    var m2_sh = tot.z;
    let wg_am = tot.w;
    var shift_s = 0i;
    if (adagn_is_fin1(wg_am) && wg_am > 0.0) {
        if (wg_am > 1e24) {
            shift_s = -96i;
        } else if (wg_am > 1e13 || !adagn_is_fin1(m2_sh)) {
            shift_s = -64i;
        } else if (m2_sh * inv_m < 1e-30 && eps < 1e-28) {
            if (wg_am < 1e-26) { shift_s = 96i; } else if (wg_am < 1e-11) { shift_s = 64i; }
        }
    }
    if (shift_s != 0i) {
        let sc_slice = stats_slice_scaled(base, units, lid, valid, shift_s);
        let sc_tot = reduce_chan_max(lid, sc_slice, wg_am);
        mean_sh = sc_tot.y;
        m2_sh = sc_tot.z;
    }
    if (!valid) { return; }
    let m2_clamped = select(m2_sh, 0.0, adagn_is_fin1(m2_sh) && m2_sh < 0.0);
    let es = select(eps_sqrt, ldexp(eps_sqrt, shift_s), shift_s != 0i);
    let var_sh = m2_clamped * inv_m + select(eps, es * es, shift_s != 0i);
    let rstd_sh = select(inverseSqrt(var_sh), 0.0, var_sh == 0.0 && eps > 0.0);
    let mv = vec4<f32>(mean_sh);

    if (!VEC || HW_VEC4) {
        var i = lid;
        if (i >= units) { return; }
        var cg = i / hw_or_hwu;
        var si = i - cg * hw_or_hwu;
        var last_cg = 0xffffffffu;
        var aff = vec2<f32>(rstd_sh, 0.0);
        if (shift_s == 0i) {
            loop {
                if (cg != last_cg) {
                    last_cg = cg;
                    aff = adagn_load_affine(g_base_c + cg, fs_base, fb_base, rstd_sh);
                }
                if (step_c == 0u && i + 768u < units && si + 3u * step_s < hw_or_hwu) {
                    let x0 = V4(X[base + i]);
                    let x1 = V4(X[base + i + 256u]);
                    let x2 = V4(X[base + i + 512u]);
                    let x3 = V4(X[base + i + 768u]);
                    Y[base + i] = adagn_apply_affine(x0 - mv, aff);
                    Y[base + i + 256u] = adagn_apply_affine(x1 - mv, aff);
                    Y[base + i + 512u] = adagn_apply_affine(x2 - mv, aff);
                    Y[base + i + 768u] = adagn_apply_affine(x3 - mv, aff);
                    i += 1024u;
                    si += 4u * step_s;
                    if (i >= units) { break; }
                    if (si >= hw_or_hwu) { si -= hw_or_hwu; cg += 1u; }
                    continue;
                }
                Y[base + i] = adagn_apply_affine(V4(X[base + i]) - mv, aff);
                i += 256u;
                if (i >= units) { break; }
                cg += step_c;
                si += step_s;
                if (si >= hw_or_hwu) { si -= hw_or_hwu; cg += 1u; }
            }
        } else {
            let sv = vec4<i32>(shift_s);
            loop {
                if (cg != last_cg) {
                    last_cg = cg;
                    aff = adagn_load_affine(g_base_c + cg, fs_base, fb_base, rstd_sh);
                }
                let vx = V4(X[base + i]);
                let fin = (bitcast<vec4<u32>>(vx) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
                let xs = select(vx, ldexp(vx, sv), fin);
                Y[base + i] = adagn_apply_affine(xs - mv, aff);
                i += 256u;
                if (i >= units) { break; }
                cg += step_c;
                si += step_s;
                if (si >= hw_or_hwu) { si -= hw_or_hwu; cg += 1u; }
            }
        }
        return;
    }

    if (shift_s == 0i) {
        for (var i = lid; i < units; i += 256u) {
            Y[base + i] = adagn_apply_unit((V4(X[base + i]) - mv) * rstd_sh, g_base_c, fs_base, fb_base, i, hw_or_hwu);
        }
    } else {
        let sv = vec4<i32>(shift_s);
        for (var i = lid; i < units; i += 256u) {
            let vx = V4(X[base + i]);
            let fin = (bitcast<vec4<u32>>(vx) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
            let xs = select(vx, ldexp(vx, sv), fin);
            Y[base + i] = adagn_apply_unit((xs - mv) * rstd_sh, g_base_c, fs_base, fb_base, i, hw_or_hwu);
        }
    }
}

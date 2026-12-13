// Pass 1 of spatial-split GroupNorm forward: anchor-shifted 4-lane Welford/Chan partial stats per `(row, split)`.
// `group_norm/split_shader.rs` prepends preludes, `F32_SCALE`, Chan helpers, bindings, `wg_chan_reduce_write`, `main`.
// Params: 0 = units, 1 = splits, 2 = chunk, 3 = eps (f32).

fn gn_welford_finish_shifted(k: f32, a4: vec4<f32>, m4: vec4<f32>, q4: vec4<f32>) -> vec3<f32> {
    if (!VEC) {
        return vec3<f32>(k, a4.x + m4.x, select(q4.x, a4.x - a4.x, !is_finite1(a4.x)));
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

fn gn_welford_step(y: vec4<f32>, inv_k: f32, m4: ptr<function, vec4<f32>>, q4: ptr<function, vec4<f32>>) {
    if (VEC) {
        let d = y - *m4;
        *m4 += d * inv_k;
        *q4 += d * (y - *m4);
    } else {
        let d = y.x - (*m4).x;
        (*m4).x += d * inv_k;
        (*q4).x += d * (y.x - (*m4).x);
    }
}

fn gn_welford_slice(base: u32, start: u32, end: u32, lid: u32) -> vec4<f32> {
    var i = start + lid;
    if (i >= end) { return vec4<f32>(0.0); }
    let a4 = V4(X[base + i]);
    var am = 0.0;
    if (F32_SCALE) { am = lane_amax_safe(a4); }
    var k = 1.0;
    var m4 = vec4<f32>(0.0); var q4 = vec4<f32>(0.0);
    for (i += 256u; i < end; i += 256u) {
        let x = V4(X[base + i]);
        if (F32_SCALE) { am = max(am, lane_amax_safe(x)); }
        k += 1.0;
        gn_welford_step(x - a4, 1.0 / k, &m4, &q4);
    }
    return vec4<f32>(gn_welford_finish_shifted(k, a4, m4, q4), am);
}

fn gn_welford_slice_scaled(base: u32, start: u32, end: u32, lid: u32, shift_s: i32) -> vec3<f32> {
    var i = start + lid;
    if (i >= end) { return vec3<f32>(0.0); }
    let sv = vec4<i32>(shift_s);
    let a4 = ldexp(V4(X[base + i]), sv);
    var k = 1.0;
    var m4 = vec4<f32>(0.0); var q4 = vec4<f32>(0.0);
    for (i += 256u; i < end; i += 256u) {
        k += 1.0;
        gn_welford_step(ldexp(V4(X[base + i]), sv) - a4, 1.0 / k, &m4, &q4);
    }
    return gn_welford_finish_shifted(k, a4, m4, q4);
}

fn gn_stats_part_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let s_idx = wid.x; let row = wid.y;
    let units = pu(0u); let splits = pu(1u); let chunk = pu(2u); let eps = pf(3u);
    let base = row * units;
    let start = s_idx * chunk; let end = min(start + chunk, units);
    let r = gn_welford_slice(base, start, end, lid);
    var t = r.xyz;
    var shift_s = 0i;
    if (F32_SCALE) {
        let wg_am = reduce_max_uniform(lid, sgid, lane, r.w);
        if (is_finite1(wg_am)) {
            if (wg_am > 1e24) { shift_s = -96i; }
            else if (wg_am > 1e13) { shift_s = -64i; }
            else if (wg_am > 0.0 && eps < 1e-28) {
                if (wg_am < 1e-26) { shift_s = 96i; }
                else if (wg_am < 1e-11) { shift_s = 64i; }
            }
        }
        if (shift_s != 0i) { t = gn_welford_slice_scaled(base, start, end, lid, shift_s); }
    }
    wg_chan_reduce_write(lid, sgid, lane, t, row * splits + s_idx, f32(shift_s));
}

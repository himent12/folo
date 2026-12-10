// Pass 1 of spatial-split GroupNorm forward over dense NCHW `[N, C, H, W]`.
// Launches `(splits, ng, 1)` workgroups (`256` threads/WG); each WG computes exact single-pass
// anchor-shifted 4-lane Welford/Chan partial stats `(count, mean, m2, shift_f32)` over its slice
// `[start..end)` of group `row = wid.y` and writes `PART[row * splits + s_idx]`.
//
// `group_norm/split_shader.rs` prepends `vec_prelude` / `vec_prelude_f16`, `F32_SCALE`, `WGSL_CHAN_MERGE`,
// `LANE_HELPERS`, `lane_amax_safe`, `reduce_max_uniform` (when `F32_SCALE`), workgroup arrays `wn`/`wm`/`wq`,
// bindings (`X`, `PART`), `wg_chan_reduce_write`, and `@compute fn main`.
// Params: 0 = units, 1 = splits, 2 = chunk, 3 = eps (f32).

fn gn_welford_finish_shifted(k: f32, a4: vec4<f32>, m4: vec4<f32>, q4: vec4<f32>) -> vec3<f32> {
    if (!VEC) {
        let mean = a4.x + m4.x;
        let q = select(q4.x, a4.x - a4.x, !is_finite1(a4.x));
        return vec3<f32>(k, mean, q);
    }
    // Keep lane deltas relative to `a4.x` before merging so large constant offsets never stagnate.
    let r0 = m4.x;
    let r1 = (a4.y - a4.x) + m4.y;
    let r2 = (a4.z - a4.x) + m4.z;
    let r3 = (a4.w - a4.x) + m4.w;
    let d01 = r1 - r0;
    let m01 = r0 + 0.5 * d01;
    let q01 = q4.x + q4.y + (0.5 * k * d01) * d01;
    let d23 = r3 - r2;
    let m23 = r2 + 0.5 * d23;
    let q23 = q4.z + q4.w + (0.5 * k * d23) * d23;
    let d_all = m23 - m01;
    let mean = a4.x + (m01 + 0.5 * d_all);
    let fin = (bitcast<vec4<u32>>(a4) & vec4<u32>(0x7fffffffu)) < vec4<u32>(0x7f800000u);
    let raw_m2 = q01 + q23 + (k * d_all) * d_all;
    let m2 = select(bitcast<f32>(0x7fc00000u), raw_m2, all(fin));
    return vec3<f32>(4.0 * k, mean, m2);
}

fn gn_welford_slice(base: u32, start: u32, end: u32, lid: u32) -> vec3<f32> {
    var i = start + lid;
    if (i >= end) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let a4 = V4(X[base + i]);
    var k = 1.0;
    var m4 = vec4<f32>(0.0);
    var q4 = vec4<f32>(0.0);
    i += 256u;
    for (; i < end; i += 256u) {
        let y = V4(X[base + i]) - a4;
        k += 1.0;
        let inv_k = 1.0 / k;
        if (VEC) {
            let d = y - m4;
            m4 += d * inv_k;
            q4 += d * (y - m4);
        } else {
            let d = y.x - m4.x;
            m4.x += d * inv_k;
            q4.x += d * (y.x - m4.x);
        }
    }
    return gn_welford_finish_shifted(k, a4, m4, q4);
}

fn gn_welford_slice_amax(base: u32, start: u32, end: u32, lid: u32) -> vec4<f32> {
    var i = start + lid;
    if (i >= end) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let a4 = V4(X[base + i]);
    var am = lane_amax_safe(a4);
    var k = 1.0;
    var m4 = vec4<f32>(0.0);
    var q4 = vec4<f32>(0.0);
    i += 256u;
    for (; i < end; i += 256u) {
        let x = V4(X[base + i]);
        am = max(am, lane_amax_safe(x));
        let y = x - a4;
        k += 1.0;
        let inv_k = 1.0 / k;
        if (VEC) {
            let d = y - m4;
            m4 += d * inv_k;
            q4 += d * (y - m4);
        } else {
            let d = y.x - m4.x;
            m4.x += d * inv_k;
            q4.x += d * (y.x - m4.x);
        }
    }
    let st = gn_welford_finish_shifted(k, a4, m4, q4);
    return vec4<f32>(st.x, st.y, st.z, am);
}

fn gn_welford_slice_scaled(base: u32, start: u32, end: u32, lid: u32, shift_s: i32) -> vec3<f32> {
    var i = start + lid;
    if (i >= end) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let sv = vec4<i32>(shift_s);
    let a4 = ldexp(V4(X[base + i]), sv);
    var k = 1.0;
    var m4 = vec4<f32>(0.0);
    var q4 = vec4<f32>(0.0);
    i += 256u;
    for (; i < end; i += 256u) {
        let y = ldexp(V4(X[base + i]), sv) - a4;
        k += 1.0;
        let inv_k = 1.0 / k;
        if (VEC) {
            let d = y - m4;
            m4 += d * inv_k;
            q4 += d * (y - m4);
        } else {
            let d = y.x - m4.x;
            m4.x += d * inv_k;
            q4.x += d * (y.x - m4.x);
        }
    }
    return gn_welford_finish_shifted(k, a4, m4, q4);
}

fn gn_stats_part_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let s_idx = wid.x;
    let row = wid.y;
    let units = pu(0u);
    let splits = pu(1u);
    let chunk = pu(2u);
    let eps = pf(3u);
    let base = row * units;
    let start = s_idx * chunk;
    let end = min(start + chunk, units);
    let out_idx = row * splits + s_idx;

    var t = vec3<f32>(0.0);
    var shift_s = 0i;
    if (F32_SCALE) {
        let r = gn_welford_slice_amax(base, start, end, lid);
        t = r.xyz;
        let wg_am = reduce_max_uniform(lid, sgid, lane, r.w);
        if (is_finite1(wg_am)) {
            if (wg_am > 1e24) {
                shift_s = -96i;
            } else if (wg_am > 1e13) {
                shift_s = -64i;
            } else if (wg_am > 0.0 && eps < 1e-28) {
                if (wg_am < 1e-26) {
                    shift_s = 96i;
                } else if (wg_am < 1e-11) {
                    shift_s = 64i;
                }
            }
        }
        if (shift_s != 0i) {
            t = gn_welford_slice_scaled(base, start, end, lid, shift_s);
        }
    } else {
        t = gn_welford_slice(base, start, end, lid);
    }
    wg_chan_reduce_write(lid, sgid, lane, t, out_idx, f32(shift_s));
}

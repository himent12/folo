// Single-pass per-anchor DFL stats from BOX [B, 4 * R, A] into OUT [B, ch, A] (MOMENTS: mean + E[k^2], ENT: entropy).
// Spec: f16, R (1..=32), MOMENTS, ENT. Params: 0 = B * A, 1 = A.
@group(0) @binding(1) var<storage, read> BOX: array<T>;
@group(0) @binding(2) var<storage, read_write> OUT: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let na = pu(1u);
    let b = i / na; let a = i % na;
    let ch = select(0u, 8u, MOMENTS) + select(0u, 1u, ENT);
    var ent_sum = 0.0;
    var ent_bad = false;
    var v: array<f32, R>;
    for (var side = 0u; side < 4u; side++) {
        let base = (b * 4u + side) * R * na + a;
        var m = f32(BOX[base]);
        v[0] = m;
        var has_nan = is_nan_f(m);
        for (var k = 1u; k < R; k++) {
            let x = f32(BOX[base + k * na]);
            v[k] = x;
            has_nan = has_nan || is_nan_f(x);
            m = max(m, x);
        }
        if (has_nan || !is_finite_f(m)) {
            if (MOMENTS) {
                OUT[(b * ch + side) * na + a] = 0x7fc00000u;
                OUT[(b * ch + 4u + side) * na + a] = 0x7fc00000u;
            }
            if (ENT) { ent_bad = true; }
            continue;
        }
        var z = 0.0; var e = 0.0; var e2 = 0.0; var su = 0.0;
        for (var k = 0u; k < R; k++) {
            let u = v[k] - m;
            let p = fexp(u);
            z += p;
            if (MOMENTS) { let kf = f32(k); e = fma(p, kf, e); e2 = fma(p, kf * kf, e2); }
            if (ENT && p > 0.0) { su = fma(p, u, su); }
        }
        let inv_z = 1.0 / z;
        if (MOMENTS) {
            OUT[(b * ch + side) * na + a] = bitcast<u32>(e * inv_z);
            OUT[(b * ch + 4u + side) * na + a] = bitcast<u32>(e2 * inv_z);
        }
        if (ENT) {
            let side_ent = log_ge1(z) - su * inv_z;
            if (is_finite_f(side_ent)) { ent_sum += max(side_ent, 0.0); } else { ent_bad = true; }
        }
    }
    if (ENT) {
        OUT[(b * ch + select(0u, 8u, MOMENTS)) * na + a] =
            select(bitcast<u32>(0.25 * ent_sum), 0x7fc00000u, ent_bad);
    }
}

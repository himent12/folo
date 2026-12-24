// Shared DFL box decode and candidate emitter for `sites_decode` and `sites_decode_iou`.
// Decodes `RAW [B, 4 * RM, CAP]` at column `s` into `(anchor, class, score, x1, y1, x2, y2[, mean[4], m2[4]][, ent])`
// (`RECORD_WORDS` words) in `OUT`.
// Params: 0 = B * CAP, 1 = CAP, 2 = RM, 3 = W, 4 = stride, 5 = first anchor, 6 = OUT words/img, 7 = level bit.
@group(0) @binding(1) var<storage, read> RAW: array<T>;
@group(0) @binding(2) var<storage, read> SITES: array<u32>;
@group(0) @binding(3) var<storage, read> RECS: array<u32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<atomic<u32>>;

fn sites_decode_emit(b: u32, s: u32, cap: u32, rm: u32, j: u32, best: u32, score_bits: u32, region: u32) {
    var d = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var m1 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var m2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var bad = array<bool, 4>(false, false, false, false);
    var ent_sum = 0.0;
    var ent_bad = false;
    if (R > 0u) {
        var v: array<f32, R_CAP>;
        for (var side = 0u; side < 4u; side++) {
            let base = (b * 4u + side) * R * cap + s;
            var m = f32(RAW[base]);
            var has_nan = is_nan_f(m);
            v[0] = m;
            for (var k = 1u; k < R; k++) {
                let x = f32(RAW[base + k * cap]);
                has_nan = has_nan || is_nan_f(x);
                v[k] = x;
                m = max(m, x);
            }
            if (has_nan || !is_finite_f(m)) {
                bad[side] = true;
                if (HAS_ENT) { ent_bad = true; }
                continue;
            }
            var z = 0.0; var e = 0.0; var e2 = 0.0; var su = 0.0;
            for (var k = 0u; k < R; k++) {
                let u = v[k] - m;
                let p = fexp(u);
                z += p;
                let kf = f32(k);
                e = fma(p, kf, e);
                if (HAS_MOMENTS) { e2 = fma(p, kf * kf, e2); }
                if (HAS_ENT && p > 0.0) { su = fma(p, u, su); }
            }
            d[side] = e / z;
            if (HAS_MOMENTS || HAS_ENT) {
                let inv_z = 1.0 / z;
                if (HAS_MOMENTS) { m1[side] = e * inv_z; m2[side] = e2 * inv_z; }
                if (HAS_ENT) {
                    let side_ent = log_ge1(z) - su * inv_z;
                    if (is_finite_f(side_ent)) { ent_sum += max(side_ent, 0.0); } else { ent_bad = true; }
                }
            }
        }
    } else {
        for (var side = 0u; side < 4u; side++) {
            let base = (b * 4u + side) * rm * cap + s;
            var m = f32(RAW[base]);
            var has_nan = is_nan_f(m);
            for (var k = 1u; k < rm; k++) {
                let x = f32(RAW[base + k * cap]);
                has_nan = has_nan || is_nan_f(x);
                m = max(m, x);
            }
            if (has_nan || !is_finite_f(m)) {
                bad[side] = true;
                if (HAS_ENT) { ent_bad = true; }
                continue;
            }
            var z = 0.0; var e = 0.0; var e2 = 0.0; var su = 0.0;
            for (var k = 0u; k < rm; k++) {
                let u = f32(RAW[base + k * cap]) - m;
                let p = fexp(u);
                z += p;
                let kf = f32(k);
                e = fma(p, kf, e);
                if (HAS_MOMENTS) { e2 = fma(p, kf * kf, e2); }
                if (HAS_ENT && p > 0.0) { su = fma(p, u, su); }
            }
            d[side] = e / z;
            if (HAS_MOMENTS || HAS_ENT) {
                let inv_z = 1.0 / z;
                if (HAS_MOMENTS) { m1[side] = e * inv_z; m2[side] = e2 * inv_z; }
                if (HAS_ENT) {
                    let side_ent = log_ge1(z) - su * inv_z;
                    if (is_finite_f(side_ent)) { ent_sum += max(side_ent, 0.0); } else { ent_bad = true; }
                }
            }
        }
    }
    let w = pu(3u);
    let ax = f32(j % w) + 0.5; let ay = f32(j / w) + 0.5; let st = pf(4u);
    let r = region + 2u + atomicAdd(&OUT[region], 1u) * RECORD_WORDS;
    atomicStore(&OUT[r], pu(5u) + j);
    atomicStore(&OUT[r + 1u], best);
    atomicStore(&OUT[r + 2u], score_bits);
    atomicStore(&OUT[r + 3u], select(bitcast<u32>((ax - d[0]) * st), 0x7fc00000u, bad[0]));
    atomicStore(&OUT[r + 4u], select(bitcast<u32>((ay - d[1]) * st), 0x7fc00000u, bad[1]));
    atomicStore(&OUT[r + 5u], select(bitcast<u32>((ax + d[2]) * st), 0x7fc00000u, bad[2]));
    atomicStore(&OUT[r + 6u], select(bitcast<u32>((ay + d[3]) * st), 0x7fc00000u, bad[3]));
    if (HAS_MOMENTS) {
        atomicStore(&OUT[r + 7u], select(bitcast<u32>(m1[0]), 0x7fc00000u, bad[0]));
        atomicStore(&OUT[r + 8u], select(bitcast<u32>(m1[1]), 0x7fc00000u, bad[1]));
        atomicStore(&OUT[r + 9u], select(bitcast<u32>(m1[2]), 0x7fc00000u, bad[2]));
        atomicStore(&OUT[r + 10u], select(bitcast<u32>(m1[3]), 0x7fc00000u, bad[3]));
        atomicStore(&OUT[r + 11u], select(bitcast<u32>(m2[0]), 0x7fc00000u, bad[0]));
        atomicStore(&OUT[r + 12u], select(bitcast<u32>(m2[1]), 0x7fc00000u, bad[1]));
        atomicStore(&OUT[r + 13u], select(bitcast<u32>(m2[2]), 0x7fc00000u, bad[2]));
        atomicStore(&OUT[r + 14u], select(bitcast<u32>(m2[3]), 0x7fc00000u, bad[3]));
    }
    if (HAS_ENT) {
        let ent_off = select(7u, 15u, HAS_MOMENTS);
        atomicStore(&OUT[r + ent_off], select(bitcast<u32>(0.25 * ent_sum), 0x7fc00000u, ent_bad));
    }
}

// Shared DFL box decode and candidate emitter for `sites_decode` and `sites_decode_iou`.
// Decodes `RAW [B, 4 * RM, CAP]` at column `s` into `(anchor, class, score, x1, y1, x2, y2)` in `OUT`.
// Params: 0 = B * CAP, 1 = CAP, 2 = RM, 3 = W, 4 = stride, 5 = first anchor, 6 = OUT words/img, 7 = level bit.
@group(0) @binding(1) var<storage, read> RAW: array<T>;
@group(0) @binding(2) var<storage, read> SITES: array<u32>;
@group(0) @binding(3) var<storage, read> RECS: array<u32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<atomic<u32>>;

fn sites_decode_emit(b: u32, s: u32, cap: u32, rm: u32, j: u32, best: u32, score_bits: u32, region: u32) {
    var d = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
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
            var z = 0.0; var e = 0.0;
            for (var k = 0u; k < R; k++) { let p = fexp(v[k] - m); z += p; e = fma(p, f32(k), e); }
            d[side] = select(e / z, bitcast<f32>(0x7fc00000u), has_nan || !is_finite_f(m));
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
            var z = 0.0; var e = 0.0;
            for (var k = 0u; k < rm; k++) { let p = fexp(f32(RAW[base + k * cap]) - m); z += p; e = fma(p, f32(k), e); }
            d[side] = select(e / z, bitcast<f32>(0x7fc00000u), has_nan || !is_finite_f(m));
        }
    }
    let w = pu(3u);
    let ax = f32(j % w) + 0.5; let ay = f32(j / w) + 0.5; let st = pf(4u);
    let r = region + 2u + atomicAdd(&OUT[region], 1u) * 7u;
    atomicStore(&OUT[r], pu(5u) + j);
    atomicStore(&OUT[r + 1u], best);
    atomicStore(&OUT[r + 2u], score_bits);
    atomicStore(&OUT[r + 3u], bitcast<u32>((ax - d[0]) * st));
    atomicStore(&OUT[r + 4u], bitcast<u32>((ay - d[1]) * st));
    atomicStore(&OUT[r + 5u], bitcast<u32>((ax + d[2]) * st));
    atomicStore(&OUT[r + 6u], bitcast<u32>((ay + d[3]) * st));
}

// Distillation DFL term (docs/MODEL.md §8.9), one thread per (image, anchor):
// MODE 0 sums weighted KL over R bins per side into WG partials and raises MISC[0] bit 0 on non-finite terms;
// MODE 1 writes DZ = GRAD[0] * S * q * (softmax(z / T) - s~).
// Spec: TF16, R, MODE, USE_VER_W. Params: 0 = A, 1 = NC, 2 = B·A, 3 = T, 4 = S (MODE 1).
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read> TZ: array<TW>;
@group(0) @binding(3) var<storage, read> TC: array<TW>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(5) var<storage, read_write> MISC: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> GRAD: array<f32>;
@group(0) @binding(7) var<storage, read> VER_W: array<f32>;

var<workgroup> ACC: array<f32, 256>;

fn anchor(i: u32) -> f32 {
    let na = pu(0u); let nc = pu(1u); let temp = pf(3u);
    let b = i / na; let a = i - b * na;
    var q = 0.0;
    if (USE_VER_W) {
        q = VER_W[i];
        if (q <= 0.0) {
            if (MODE == 0u) {
                // Validate logits independently of zero GT weight (`NaN * 0 == NaN` parity).
                var bad_zero = false;
                for (var side = 0u; side < 4u; side++) {
                    let base = (b * 4u + side) * R * na + a;
                    var ms = -3.40282347e38; var live = 0u;
                    var vs_arr: array<f32, R>;
                    for (var r = 0u; r < R; r++) {
                        let k = base + r * na;
                        let zt = tv(TZ[ti(k)], k); let zs = Z[k]; let vs = zs / temp;
                        bad_zero = bad_zero || !is_finite_f(zs) || !is_finite_f(vs) || is_nan_f(zt) || is_pos_inf_f(zt);
                        if (is_finite_f(zt)) {
                            let qt = zt / temp;
                            bad_zero = bad_zero || is_pos_inf_f(qt);
                            if (is_finite_f(qt)) { live = live | (1u << r); }
                        }
                        vs_arr[r] = vs; ms = max(ms, vs);
                    }
                    bad_zero = bad_zero || live == 0u;
                    for (var r = 0u; r < R; r++) { bad_zero = bad_zero || !is_finite_f(vs_arr[r] - ms); }
                }
                if (bad_zero) { atomicOr(&MISC[0], 1u); }
            } else {
                let z = GRAD[0] * 0.0;
                for (var side = 0u; side < 4u; side++) {
                    let base = (b * 4u + side) * R * na + a;
                    for (var r = 0u; r < R; r++) { OUT[base + r * na] = z; }
                }
            }
            return 0.0;
        }
    } else {
        var m = tv(TC[ti(b * nc * na + a)], b * nc * na + a);
        for (var c = 1u; c < nc; c++) { let k = (b * nc + c) * na + a; m = max(m, tv(TC[ti(k)], k)); }
        q = sigmoid_f(m);
    }
    var acc = 0.0;
    var bad = false;
    var u: array<f32, R>; var v: array<f32, R>; var et: array<f32, R>;
    for (var side = 0u; side < 4u; side++) {
        let base = (b * 4u + side) * R * na + a;
        var mt = -3.40282347e38; var mq = -3.40282347e38; var ms = -3.40282347e38;
        var live = 0u;
        for (var r = 0u; r < R; r++) {
            let k = base + r * na;
            let zt = tv(TZ[ti(k)], k); let zs = Z[k]; let vs = zs / temp;
            bad = bad || !is_finite_f(zs) || !is_finite_f(vs) || is_nan_f(zt) || is_pos_inf_f(zt);
            if (is_finite_f(zt)) {
                let qt = zt / temp;
                bad = bad || is_pos_inf_f(qt);
                if (is_finite_f(qt)) { live = live | (1u << r); mt = max(mt, zt); mq = max(mq, qt); }
            }
            u[r] = zt; v[r] = vs; ms = max(ms, vs);
        }
        bad = bad || live == 0u;
        var st = 0.0; var ss = 0.0;
        for (var r = 0u; r < R; r++) {
            let raw = u[r] - mt;
            let d = select(u[r] / temp - mq, raw / temp, is_finite_f(raw));
            let fin = (live & (1u << r)) != 0u && is_finite_f(d);
            u[r] = select(0.0, d, fin);
            v[r] = v[r] - ms;
            bad = bad || !is_finite_f(v[r]);
            et[r] = select(0.0, fexp(u[r]), fin);
            st = st + et[r]; ss = ss + fexp(v[r]);
        }
        if (MODE == 0u) {
            let lt = log_ge1(st); let ls = log_ge1(ss);
            var side_sum = 0.0;
            for (var r = 0u; r < R; r++) {
                if (et[r] > 0.0) { side_sum = side_sum + ((u[r] - lt) - (v[r] - ls)) * (et[r] / st * q); }
            }
            acc = acc + side_sum;
        } else {
            let s = GRAD[0] * pf(4u) * q;
            for (var r = 0u; r < R; r++) { OUT[base + r * na] = s * (fexp(v[r]) / ss - et[r] / st); }
        }
    }
    if (MODE == 0u && bad) { atomicOr(&MISC[0], 1u); }
    return acc;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    var acc = 0.0;
    if (i < pu(2u)) { acc = anchor(i); }
    if (MODE == 0u) {
        ACC[lid] = acc;
        workgroupBarrier();
        for (var step = 128u; step > 0u; step = step >> 1u) {
            if (lid < step) { ACC[lid] = ACC[lid] + ACC[lid + step]; }
            workgroupBarrier();
        }
        if (lid == 0u) { OUT[wid.y * nwg.x + wid.x] = ACC[0]; }
    }
}

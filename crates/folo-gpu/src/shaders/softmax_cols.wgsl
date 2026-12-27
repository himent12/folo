// Softmax / log-softmax over middle axis of [outer, D, inner] (`inner > 1`), one thread per column.
// `reduce/mod.rs` prepends bindings, `online_step`, and `softmax_norm_ms`.
// Spec: LOG, SMALL. Params: 0 = outer * inner, 1 = D, 2 = inner, 3 = -inf. XT/YT = f32|f16 (f32 math).

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = linear_id(wid, nwg, lid, 256u);
    if (t >= pu(0u)) { return; }
    let d = pu(1u); let inner = pu(2u); let neg_inf = pf(3u);
    let base = (t / inner) * d * inner + t % inner;
    if (SMALL_COL) {
        var vals: array<f32, 32>; var m = neg_inf;
        for (var i = 0u; i < d; i++) { let x = f32(X[base + i * inner]); vals[i] = x; m = max(m, x); }
        if ((bitcast<u32>(m) & 0x7fffffffu) >= 0x7f800000u) { m = 0.0; }
        var s = 0.0;
        for (var i = 0u; i < d; i++) {
            let sh = vals[i] - m; let e = exp(sh);
            if (LOG) { vals[i] = sh; } else { vals[i] = e; }
            s += e;
        }
        if (LOG) {
            let ls = log(s);
            for (var i = 0u; i < d; i++) { Y[base + i * inner] = YT(vals[i] - ls); }
        } else {
            let inv = 1.0 / s;
            for (var i = 0u; i < d; i++) { Y[base + i * inner] = YT(vals[i] * inv); }
        }
        return;
    }
    var st = vec2<f32>(neg_inf, 0.0);
    for (var i = 0u; i < d; i++) { st = online_step(st, f32(X[base + i * inner]), neg_inf); }
    let ms = softmax_norm_ms(st); let m = ms.x;
    if (LOG) {
        let ls = log(ms.y);
        for (var i = 0u; i < d; i++) { let o = base + i * inner; Y[o] = YT(f32(X[o]) - m - ls); }
    } else {
        let inv = 1.0 / ms.y;
        for (var i = 0u; i < d; i++) { let o = base + i * inner; Y[o] = YT(exp(f32(X[o]) - m) * inv); }
    }
}

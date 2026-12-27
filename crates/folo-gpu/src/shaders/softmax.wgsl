// Online softmax / log-softmax over the contiguous last axis (1 WG per row, `CACHE_ROW` for n <= 1024).
// `reduce/mod.rs` prepends bindings, `online_step`, `softmax_norm_ms`, `reduce_online`, and `main`.
// Spec: LOG, CACHE. Params: 0 = rows, 1 = row length, 2 = -inf. XT/YT = f32|f16 (f32 math).

fn online_merge(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (a.y == 0.0) { return b; }
    if (b.y == 0.0) { return a; }
    if (a.x > b.x) { return vec2<f32>(a.x, a.y + b.y * exp(b.x - a.x)); }
    if (b.x > a.x) { return vec2<f32>(b.x, b.y + a.y * exp(a.x - b.x)); }
    return vec2<f32>(a.x, a.y + b.y);
}

fn softmax_out(v: f32, m: f32, k: f32) -> YT {
    return select(YT(exp(v - m) * k), YT(v - m - k), LOG);
}

fn softmax_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let n = pu(1u); let neg_inf = pf(2u);
    let valid = row < rows; let base = row * n;
    var st = vec2<f32>(neg_inf, 0.0);
    if (CACHE_ROW) {
        var v = vec4<f32>(0.0);
        if (valid) {
            for (var j = 0u; j < 4u; j++) {
                let idx = lid + j * 256u;
                if (idx < n) { let x = f32(X[base + idx]); v[j] = x; st = online_step(st, x, neg_inf); }
            }
        }
        st = reduce_online(lid, sgid, lane, st);
        if (!valid) { return; }
        let ms = softmax_norm_ms(st); let m = ms.x; let k = select(1.0 / ms.y, log(ms.y), LOG);
        for (var j = 0u; j < 4u; j++) {
            let idx = lid + j * 256u;
            if (idx < n) { Y[base + idx] = softmax_out(v[j], m, k); }
        }
        return;
    }
    if (valid) { for (var i = lid; i < n; i += 256u) { st = online_step(st, f32(X[base + i]), neg_inf); } }
    st = reduce_online(lid, sgid, lane, st);
    if (!valid) { return; }
    let ms = softmax_norm_ms(st); let m = ms.x; let k = select(1.0 / ms.y, log(ms.y), LOG);
    for (var i = lid; i < n; i += 256u) { Y[base + i] = softmax_out(f32(X[base + i]), m, k); }
}

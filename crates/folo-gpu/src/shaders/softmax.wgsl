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

fn softmax_k(s: f32) -> f32 {
    if (LOG) { return log(s); } else { return 1.0 / s; }
}

fn softmax_out(v: f32, m: f32, k: f32) -> YT {
    if (LOG) { return YT(v - m - k); } else { return YT(exp(v - m) * k); }
}

fn softmax_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let n = pu(1u); let neg_inf = pf(2u);
    let valid = row < rows; let base = row * n;
    var st = vec2<f32>(neg_inf, 0.0);
    if (CACHE_ROW) {
        let i0 = lid; let i1 = lid + 256u; let i2 = lid + 512u; let i3 = lid + 768u;
        var v0 = 0.0; var v1 = 0.0; var v2 = 0.0; var v3 = 0.0;
        if (valid) {
            if (i0 < n) { v0 = f32(X[base + i0]); st = online_step(st, v0, neg_inf); }
            if (i1 < n) { v1 = f32(X[base + i1]); st = online_step(st, v1, neg_inf); }
            if (i2 < n) { v2 = f32(X[base + i2]); st = online_step(st, v2, neg_inf); }
            if (i3 < n) { v3 = f32(X[base + i3]); st = online_step(st, v3, neg_inf); }
        }
        st = reduce_online(lid, sgid, lane, st);
        if (!valid) { return; }
        let ms = softmax_norm_ms(st); let m = ms.x; let k = softmax_k(ms.y);
        if (i0 < n) { Y[base + i0] = softmax_out(v0, m, k); }
        if (i1 < n) { Y[base + i1] = softmax_out(v1, m, k); }
        if (i2 < n) { Y[base + i2] = softmax_out(v2, m, k); }
        if (i3 < n) { Y[base + i3] = softmax_out(v3, m, k); }
        return;
    }
    if (valid) { for (var i = lid; i < n; i += 256u) { st = online_step(st, f32(X[base + i]), neg_inf); } }
    st = reduce_online(lid, sgid, lane, st);
    if (!valid) { return; }
    let ms = softmax_norm_ms(st); let m = ms.x; let k = softmax_k(ms.y);
    for (var i = lid; i < n; i += 256u) { Y[base + i] = softmax_out(f32(X[base + i]), m, k); }
}

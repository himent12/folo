// Online softmax / log-softmax over the contiguous last axis (1 WG per row, `CACHE_ROW` for n <= 1024).
// `reduce/mod.rs` prepends subgroup or shared-memory `reduce_online` and `@compute fn main`.
// Spec: LOG, CACHE. Params: 0 = rows, 1 = row length, 2 = -inf. XT/YT = f32|f16 (f32 math).
@group(0) @binding(1) var<storage, read> X: array<XT>;
@group(0) @binding(2) var<storage, read_write> Y: array<YT>;

fn online_step(st: vec2<f32>, x: f32, neg_inf: f32) -> vec2<f32> {
    let m = st.x; var d = st.y;
    if (x > m) {
        if (d == 0.0) { return vec2<f32>(x, 1.0); }
        return vec2<f32>(x, d * exp(m - x) + 1.0);
    }
    if (x == m) { if (x != neg_inf) { d += 1.0; } return vec2<f32>(m, d); }
    return vec2<f32>(m, d + exp(x - m));
}

fn online_merge(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (a.y == 0.0) { return b; }
    if (b.y == 0.0) { return a; }
    if (a.x > b.x) { return vec2<f32>(a.x, a.y + b.y * exp(b.x - a.x)); }
    if (b.x > a.x) { return vec2<f32>(b.x, b.y + a.y * exp(a.x - b.x)); }
    return vec2<f32>(a.x, a.y + b.y);
}

// Replace non-finite row max (+/-inf) with 0 (+inf adds into s while preserving NaN), matching CPU.
fn softmax_norm_ms(st: vec2<f32>) -> vec2<f32> {
    var m = st.x; var s = st.y;
    if ((bitcast<u32>(m) & 0x7fffffffu) >= 0x7f800000u) {
        if (m > 0.0) { s = s + m; }
        m = 0.0;
    }
    return vec2<f32>(m, s);
}

fn softmax_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let n = pu(1u); let neg_inf = pf(2u);
    let valid = row < rows;
    let base = row * n;
    var st = vec2<f32>(neg_inf, 0.0);
    if (CACHE_ROW) {
        var v0 = 0.0; var v1 = 0.0; var v2 = 0.0; var v3 = 0.0;
        let i0 = lid; let i1 = lid + 256u; let i2 = lid + 512u; let i3 = lid + 768u;
        if (valid) {
            if (i0 < n) { v0 = f32(X[base + i0]); st = online_step(st, v0, neg_inf); }
            if (i1 < n) { v1 = f32(X[base + i1]); st = online_step(st, v1, neg_inf); }
            if (i2 < n) { v2 = f32(X[base + i2]); st = online_step(st, v2, neg_inf); }
            if (i3 < n) { v3 = f32(X[base + i3]); st = online_step(st, v3, neg_inf); }
        }
        st = reduce_online(lid, sgid, lane, st);
        if (!valid) { return; }
        let ms = softmax_norm_ms(st); let m = ms.x; let s = ms.y;
        if (LOG) {
            let ls = log(s);
            if (i0 < n) { Y[base + i0] = YT(v0 - m - ls); }
            if (i1 < n) { Y[base + i1] = YT(v1 - m - ls); }
            if (i2 < n) { Y[base + i2] = YT(v2 - m - ls); }
            if (i3 < n) { Y[base + i3] = YT(v3 - m - ls); }
        } else {
            let inv = 1.0 / s;
            if (i0 < n) { Y[base + i0] = YT(exp(v0 - m) * inv); }
            if (i1 < n) { Y[base + i1] = YT(exp(v1 - m) * inv); }
            if (i2 < n) { Y[base + i2] = YT(exp(v2 - m) * inv); }
            if (i3 < n) { Y[base + i3] = YT(exp(v3 - m) * inv); }
        }
        return;
    }
    if (valid) {
        for (var i = lid; i < n; i += 256u) { st = online_step(st, f32(X[base + i]), neg_inf); }
    }
    st = reduce_online(lid, sgid, lane, st);
    if (!valid) { return; }
    let ms = softmax_norm_ms(st); let m = ms.x; let s = ms.y;
    if (LOG) {
        let ls = log(s);
        for (var i = lid; i < n; i += 256u) { Y[base + i] = YT(f32(X[base + i]) - m - ls); }
    } else {
        let inv = 1.0 / s;
        for (var i = lid; i < n; i += 256u) { Y[base + i] = YT(exp(f32(X[base + i]) - m) * inv); }
    }
}

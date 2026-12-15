// Local color projection on the last frame of a [B, 3 * L, H, W] history.
// pu: pixel count, plane size, width, history channels, raw offset, history offset.
@group(0) @binding(1) var<storage, read> X: array<T>;
@group(0) @binding(2) var<storage, read> HISTORY: array<T>;
@group(0) @binding(3) var<storage, read_write> Y: array<T>;

fn prior(i: u32, hw: u32) -> vec3<f32> {
    return vec3<f32>(f32(HISTORY[i]), f32(HISTORY[i + hw]), f32(HISTORY[i + 2u * hw]));
}

fn prediction(i: u32, hw: u32) -> vec3<f32> {
    let v = vec3<f32>(f32(X[i]), f32(X[i + hw]), f32(X[i + 2u * hw]));
    return clamp(v, vec3<f32>(-1.0), vec3<f32>(1.0));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_id(wid, nwg, lid, 256u);
    if (id >= pu(0u)) { return; }
    let hw = pu(1u); let w = pu(2u); let h = hw / w;
    let batch = id / hw; let i = id % hw;
    let x = i % w; let y = i / w;
    let dst = batch * 3u * hw + i;
    let start = pu(4u) + batch * 3u * hw;
    let last = pu(5u) + ((batch + 1u) * pu(3u) - 3u) * hw;
    let p = prediction(start + i, hw);
    var best = prior(last + i, hw);
    var d = dot(best - p, best - p);
    var sum = vec3<f32>(0.0);
    var spatial = 0.0;
    var motion = 0.0;
    var count = 0.0;
    // Only valid locations participate. No repeated border pixels.
    for (var row = max(y, 1u) - 1u; row <= min(y + 1u, h - 1u); row++) {
        for (var col = max(x, 1u) - 1u; col <= min(x + 1u, w - 1u); col++) {
            let j = row * w + col;
            let q = prediction(start + j, hw);
            let v = prior(last + j, hw);
            let dd = dot(v - p, v - p);
            if (dd < d) { d = dd; best = v; }
            spatial += dot(q - p, q - p);
            motion += dot(q - v, q - v);
            sum += q - p;
            count += 1.0;
        }
    }
    var s = p;
    if (spatial <= 3.4028234e38 && motion <= 3.4028234e38) {
        let a = 0.0036 / (0.0036 + spatial / (3.0 * count));
        s += a * (sum / count);
        let trust = 0.0025 / (0.0025 + motion / (3.0 * count));
        let support = max(0.0, 1.0 - dot(s - best, s - best) / 0.0432);
        s += (trust * support * support) * (best - s);
    }
    s = clamp(s, vec3<f32>(-1.0), vec3<f32>(1.0));
    Y[dst] = T(s.x);
    Y[dst + hw] = T(s.y);
    Y[dst + 2u * hw] = T(s.z);
}

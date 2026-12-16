// Motion feedback for a clamped RGB prediction and the last two frames.
// pu: pixel count, plane size, width, history channels, raw offset, history offset.
@group(0) @binding(1) var<storage, read> X: array<T>;
@group(0) @binding(2) var<storage, read> HISTORY: array<T>;
@group(0) @binding(3) var<storage, read_write> Y: array<T>;

fn prior(i: u32, hw: u32) -> vec3<f32> {
    return vec3<f32>(f32(HISTORY[i]), f32(HISTORY[i + hw]), f32(HISTORY[i + 2u * hw]));
}

fn prediction(i: u32, hw: u32) -> vec3<f32> {
    let v = vec3<f32>(f32(X[i]), f32(X[i + hw]), f32(X[i + 2u * hw]));
    // clamp may replace a NaN by a bound. Preserve it through the
    // stencil so affected neighbors keep their own proposal, as on CPU.
    let nan = (bitcast<vec3u>(v) & vec3u(0x7fffffffu)) > vec3u(0x7f800000u);
    return select(clamp(v, vec3f(-1.0), vec3f(1.0)), v, nan);
}

fn energy(v: vec3f) -> f32 {
    return dot(v, v) / 3.0;
}

fn agreement(a: vec3f, b: vec3f) -> f32 {
    return (2.0 * (dot(a, b) / 3.0)) / (0.0004 + energy(a) + energy(b));
}

fn log_rms(e: f32) -> f32 {
    return log(1.0 + 64.0 * sqrt(e));
}

fn limit(a: vec3f, radius: f32) -> vec3f {
    return a * (radius / sqrt(radius * radius + energy(a)));
}

fn mean(c: vec3f) -> f32 {
    return (c.x + c.y + c.z) / 3.0;
}

fn chroma(c: vec3f) -> f32 {
    return log_rms(energy(c - vec3f(mean(c))));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_id(wid, nwg, lid, 64u);
    if (id >= pu(0u)) { return; }
    let hw = pu(1u); let w = pu(2u); let h = hw / w;
    let batch = id / hw; let i = id % hw;
    let x = i % w; let y = i / w;
    let dst = batch * 3u * hw + i;
    let start = pu(4u) + batch * 3u * hw;
    let last = pu(5u) + ((batch + 1u) * pu(3u) - 3u) * hw;
    let older = last - select(0u, 3u * hw, pu(3u) >= 6u);
    let cur = prediction(start + i, hw);
    let prev = prior(last + i, hw);
    let old = prior(older + i, hw);
    let delta = prev - cur;
    let velocity = prev - old;
    var nearest = delta;
    var best = energy(delta);
    var older_best = energy(velocity);
    var sum0 = vec3f(0.0);
    var sum1 = vec3f(0.0);
    var sum2 = vec3f(0.0);
    var sp = 0.0;
    var sq = 0.0;
    var sa = 0.0;
    var motion = 0.0;
    var past = 0.0;
    var trend = 0.0;
    var coherence = 0.0;
    var older_coherence = 0.0;
    var flatness = 0.0;
    var prev_flat = 0.0;
    var still = 0.0;
    var peak = 0.0;
    var contrast = 0.0;
    var prev_contrast = 0.0;
    var near_sum = vec3f(0.0);
    var restore = vec3f(0.0);
    var local_weight = 0.0;
    var edge_weight = 0.0;
    var n = 0.0;
    var usable = true;
    for (var r = max(y, 1u) - 1u; r <= min(y + 1u, h - 1u); r++) {
        for (var c = max(x, 1u) - 1u; c <= min(x + 1u, w - 1u); c++) {
            let j = r * w + c;
            let p = prediction(start + j, hw);
            // Test the input bits before arithmetic. Fast floating point
            // operations may otherwise turn poisoned features into a number.
            usable = usable && all((bitcast<vec3u>(p) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
            let q = prior(last + j, hw);
            let a = prior(older + j, hw);
            let err = q - cur;
            if (energy(err) < best) {
                best = energy(err);
                nearest = err;
            }
            older_best = min(older_best, energy(prev - a));
            let f = p - cur;
            let g = q - prev;
            let b = a - old;
            let de = q - p;
            let dp = a - q;
            let df = g - f;
            let alpha = 0.005 / (0.005 + energy(f));
            let beta = 0.01 / (0.01 + energy(df) + 0.5 * energy(f));
            near_sum += alpha * f;
            restore += beta * df;
            local_weight += alpha;
            edge_weight += beta;
            flatness += 0.0025 / (0.0025 + energy(f));
            prev_flat += 0.0001 / (0.0001 + energy(g));
            still += 0.0025 / (0.0025 + energy(de));
            sp += energy(f);
            sq += energy(g);
            sa += energy(b);
            motion += energy(de);
            past += energy(dp);
            peak = max(peak, energy(de));
            contrast = max(contrast, energy(f));
            prev_contrast = max(prev_contrast, energy(g));
            trend += dot(de, dp) / 3.0;
            coherence += dot(f, g) / 3.0;
            older_coherence += dot(g, b) / 3.0;
            sum0 += f;
            sum1 += g;
            sum2 += b;
            n += 1.0;
        }
    }

    let avg = sum0 * (1.0 / n);
    let edge = sum1 * (1.0 / n);
    let older_edge = sum2 * (1.0 / n);
    let local = near_sum * (1.0 / local_weight);
    let detail = restore * (1.0 / edge_weight);

    let x0 = vec4f(log_rms(energy(delta)), log_rms(energy(velocity)), log_rms(best), log_rms(older_best));
    let x1 = vec4f(log_rms(sp / n), log_rms(sq / n), log_rms(sa / n), log_rms(motion / n));
    let x2 = vec4f(log_rms(past / n), log_rms(peak), log_rms(contrast), log_rms(energy(avg)));
    let x3 = vec4f(log_rms(energy(avg - edge)), 2.0 * trend / (0.0004 * n + motion + past),
                   2.0 * coherence / (0.0004 * n + sp + sq), 2.0 * older_coherence / (0.0004 * n + sq + sa));
    let x4 = vec4f(flatness / n, agreement(delta, avg), agreement(delta, edge), agreement(delta, old - prev));
    let x5 = vec4f(log_rms(energy(local)), log_rms(energy(detail)), log_rms(prev_contrast), mean(cur));
    let x6 = vec4f(mean(prev), mean(old), chroma(cur), chroma(prev));
    let x7 = vec4f(chroma(delta), prev_flat / n, still / n, agreement(local, detail));
    // The generated readout maps x0..x7 to the two gain vectors c0 and c1.
    // READOUT
    var residual = limit(delta, 0.5) * c0.x;
    residual += limit(nearest, 0.23) * c0.y;
    residual += limit(avg, 0.28) * c0.z;
    residual += limit(edge, 0.35) * c0.w;
    residual += limit(velocity, 0.3) * c1.x;
    residual += limit(edge - older_edge, 0.3) * c1.y;
    residual += limit(local, 0.2) * c1.z;
    residual += limit(detail, 0.25) * c1.w;

    let sm = avg * (0.0036 / (0.0036 + sp / n));
    let support = max(0.0, 1.0 - energy(sm - nearest) / 0.0144);
    let base = sm + (nearest - sm) * (support * support * 0.0025 / (0.0025 + motion / n));
    let diff = residual;
    let adjusted = cur + (base + diff * (0.1 / max(0.1, sqrt(energy(diff)))));
    // A nonfinite neighbor does not invalidate an otherwise finite pixel.
    let valid = usable && all((bitcast<vec3u>(adjusted) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
    let s = select(cur, clamp(adjusted, vec3f(-1.0), vec3f(1.0)), valid);
    Y[dst] = T(s.x);
    Y[dst + hw] = T(s.y);
    Y[dst + 2u * hw] = T(s.z);
}

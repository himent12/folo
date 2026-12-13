// Counter-based deterministic Philox-4x32-10 PRNG (pure u32 arithmetic; WebGPU portable).
// Spec: MODE (0 = uniform [lo, hi), 1 = Box-Muller normal (mean, std)), T = f32|f16.
// Params: 0 = len, 1 = blocks, 2..3 = key, 4..5 = off, 6 = lo|mean, 7 = hi|std, 8..9 = lo/hi clamp (MODE 0).
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;
const INV_2_24: f32 = 1.0 / 16777216.0;
const TAU: f32 = 6.283185307179586;

@group(0) @binding(1) var<storage, read_write> Y: array<T>;

fn mulhilo32(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xffffu; let a_hi = a >> 16u;
    let b_lo = b & 0xffffu; let b_hi = b >> 16u;
    let p0 = a_lo * b_lo; let p1 = a_lo * b_hi; let p2 = a_hi * b_lo; let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    return vec2<u32>((p0 & 0xffffu) | (mid << 16u), p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u));
}

fn philox4x32_10(c0_in: u32, c1_in: u32, k0_in: u32, k1_in: u32) -> vec4<u32> {
    var c0 = c0_in; var c1 = c1_in; var c2 = 0u; var c3 = 0u;
    var k0 = k0_in; var k1 = k1_in;
    for (var r = 0u; r < 10u; r += 1u) {
        let p0 = mulhilo32(PHILOX_M0, c0);
        let p1 = mulhilo32(PHILOX_M1, c2);
        c0 = p1.y ^ c1 ^ k0; c1 = p1.x;
        c2 = p0.y ^ c3 ^ k1; c3 = p0.x;
        k0 += PHILOX_W0; k1 += PHILOX_W1;
    }
    return vec4<u32>(c0, c1, c2, c3);
}

fn box_muller2(wx: u32, wy: u32, mean: f32, std_dev: f32) -> vec2<f32> {
    let r = sqrt(max(-2.0 * log(1.0 - f32(wx >> 8u) * INV_2_24), 0.0));
    let th = TAU * (f32(wy >> 8u) * INV_2_24);
    return vec2<f32>(mean + std_dev * (r * cos(th)), mean + std_dev * (r * sin(th)));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let b = linear_id(wid, nwg, lid, 256u);
    if (b >= pu(1u)) { return; }
    let off_lo = pu(4u);
    let c0 = off_lo + b;
    let w = philox4x32_10(c0, pu(5u) + select(0u, 1u, c0 < off_lo), pu(2u), pu(3u));
    var vals: vec4<f32>;
    if (MODE == 0u) {
        let lo = pf(6u); let span = pf(7u) - lo;
        vals = clamp(
            vec4<f32>(lo) + vec4<f32>(span) * (vec4<f32>(w >> vec4<u32>(8u)) * INV_2_24),
            vec4<f32>(pf(8u)),
            vec4<f32>(pf(9u)),
        );
    } else {
        let mean = pf(6u); let std_dev = pf(7u);
        vals = vec4<f32>(box_muller2(w.x, w.y, mean, std_dev), box_muller2(w.z, w.w, mean, std_dev));
    }
    let n = pu(0u); let base = b * 4u;
    if (base < n) { Y[base] = T(vals.x); }
    if (base + 1u < n) { Y[base + 1u] = T(vals.y); }
    if (base + 2u < n) { Y[base + 2u] = T(vals.z); }
    if (base + 3u < n) { Y[base + 3u] = T(vals.w); }
}

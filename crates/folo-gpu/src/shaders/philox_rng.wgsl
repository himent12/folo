// Counter-based deterministic Philox-4x32-10 PRNG (pure u32 arithmetic; wasm32 / WebGPU portable).
// Spec: MODE (0 = uniform [lo, hi), 1 = Box-Muller normal (mean, std)), optional f16 (alias T = f32 | f16).
// Params: 0 = len (elements), 1 = blocks (ceil(len / 4)), 2 = key_lo, 3 = key_hi,
//         4 = off_lo, 5 = off_hi, 6 = lo | mean, 7 = hi | std,
//         8 = lo_clamp (MODE 0), 9 = hi_clamp (MODE 0).

const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;
const INV_2_24: f32 = 1.0 / 16777216.0;
const TAU: f32 = 6.283185307179586;

@group(0) @binding(1) var<storage, read_write> Y: array<T>;

// Exact 32x32 -> 64-bit unsigned multiply using 16-bit half-words; returns vec2(lo, hi).
fn mulhilo32(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xffffu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xffffu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    let lo = (p0 & 0xffffu) | (mid << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn philox4x32_10(c0_in: u32, c1_in: u32, k0_in: u32, k1_in: u32) -> vec4<u32> {
    var c0 = c0_in;
    var c1 = c1_in;
    var c2 = 0u;
    var c3 = 0u;
    var k0 = k0_in;
    var k1 = k1_in;
    for (var r = 0u; r < 10u; r += 1u) {
        let p0 = mulhilo32(PHILOX_M0, c0);
        let p1 = mulhilo32(PHILOX_M1, c2);
        let n0 = p1.y ^ c1 ^ k0;
        let n1 = p1.x;
        let n2 = p0.y ^ c3 ^ k1;
        let n3 = p0.x;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 = k0 + PHILOX_W0;
        k1 = k1 + PHILOX_W1;
    }
    return vec4<u32>(c0, c1, c2, c3);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let b = linear_id(wid, nwg, lid, 256u);
    if (b >= pu(1u)) { return; }

    let off_lo = pu(4u);
    let c0 = off_lo + b;
    let carry = select(0u, 1u, c0 < off_lo);
    let c1 = pu(5u) + carry;
    let w = philox4x32_10(c0, c1, pu(2u), pu(3u));

    var vals: vec4<f32>;
    if (MODE == 0u) {
        let lo = pf(6u);
        let span = pf(7u) - lo;
        let lo_c = pf(8u);
        let hi_c = pf(9u);
        vals = vec4<f32>(
            clamp(lo + span * (f32(w.x >> 8u) * INV_2_24), lo_c, hi_c),
            clamp(lo + span * (f32(w.y >> 8u) * INV_2_24), lo_c, hi_c),
            clamp(lo + span * (f32(w.z >> 8u) * INV_2_24), lo_c, hi_c),
            clamp(lo + span * (f32(w.w >> 8u) * INV_2_24), lo_c, hi_c),
        );
    } else {
        let mean = pf(6u);
        let std_dev = pf(7u);
        let u1_a = 1.0 - f32(w.x >> 8u) * INV_2_24;
        let u2_a = f32(w.y >> 8u) * INV_2_24;
        let r_a = sqrt(max(-2.0 * log(u1_a), 0.0));
        let th_a = TAU * u2_a;
        let u1_b = 1.0 - f32(w.z >> 8u) * INV_2_24;
        let u2_b = f32(w.w >> 8u) * INV_2_24;
        let r_b = sqrt(max(-2.0 * log(u1_b), 0.0));
        let th_b = TAU * u2_b;
        vals = vec4<f32>(
            mean + std_dev * (r_a * cos(th_a)),
            mean + std_dev * (r_a * sin(th_a)),
            mean + std_dev * (r_b * cos(th_b)),
            mean + std_dev * (r_b * sin(th_b)),
        );
    }

    let n = pu(0u);
    let base = b * 4u;
    if (base < n) { Y[base] = T(vals.x); }
    if (base + 1u < n) { Y[base + 1u] = T(vals.y); }
    if (base + 2u < n) { Y[base + 2u] = T(vals.z); }
    if (base + 3u < n) { Y[base + 3u] = T(vals.w); }
}

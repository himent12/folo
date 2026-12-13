// Multi-label candidate compaction from decoded DEC [B, 4 + NC, A] into per-image OUT regions:
// word 0 = count (counts past CAP for overflow detection), followed by up to CAP `(anchor, class, score bits)`.
// Params: 0 = B * A, 1 = A, 2 = NC, 3 = CAP, 4 = conf (f32).
@group(0) @binding(1) var<storage, read> DEC: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<atomic<u32>>;

fn emit_cand(region: u32, at: u32, cap: u32, a: u32, c: u32, s: f32) {
    if (at < cap) {
        let r = region + 1u + 3u * at;
        atomicStore(&OUT[r], a);
        atomicStore(&OUT[r + 1u], c);
        atomicStore(&OUT[r + 2u], bitcast<u32>(s));
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let na = pu(1u); let nc = pu(2u); let cap = pu(3u); let conf = pf(4u);
    let b = i / na; let a = i % na;
    let base = (b * (4u + nc) + 4u) * na + a;
    let region = b * (1u + 3u * cap);
    if (nc <= 128u) {
        var hit = array<u32, 4>(0u, 0u, 0u, 0u);
        var n = 0u;
        for (var c = 0u; c < nc; c++) {
            if (DEC[base + c * na] > conf) { hit[c >> 5u] |= 1u << (c & 31u); n++; }
        }
        if (n == 0u) { return; }
        var at = atomicAdd(&OUT[region], n);
        for (var w = 0u; w < 4u; w++) {
            var mask = hit[w];
            while (mask != 0u) {
                let c = (w << 5u) | countTrailingZeros(mask);
                mask &= mask - 1u;
                if (at < cap) { emit_cand(region, at, cap, a, c, DEC[base + c * na]); }
                at++;
            }
        }
        return;
    }
    var n = 0u;
    for (var c = 0u; c < nc; c++) { if (DEC[base + c * na] > conf) { n++; } }
    if (n == 0u) { return; }
    var at = atomicAdd(&OUT[region], n);
    for (var c = 0u; c < nc; c++) {
        let s = DEC[base + c * na];
        if (s > conf) { emit_cand(region, at, cap, a, c, s); at++; }
    }
}

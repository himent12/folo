// Multi-label candidate compaction from decoded DEC [B, 4 + NC, A] (+ optional raw IOU [B, 1, A] when `IOU`)
// into per-image OUT regions: word 0 = count (past CAP for overflow), followed by up to CAP `(a, c, bits)`.
// Params: 0 = B * A, 1 = A, 2 = NC, 3 = CAP, 4 = conf (or conf_guard for `IOU`).
// @if IOU
@group(0) @binding(1) var<storage, read> DEC: array<u32>;
@group(0) @binding(2) var<storage, read> IOU: array<u32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<atomic<u32>>;
// @else
@group(0) @binding(1) var<storage, read> DEC: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<atomic<u32>>;
// @endif

fn emit_cand(region: u32, at: u32, cap: u32, a: u32, c: u32, raw_bits: u32) {
    if (at < cap) {
        let r = region + 1u + 3u * at;
        atomicStore(&OUT[r], a);
        atomicStore(&OUT[r + 1u], c);
        atomicStore(&OUT[r + 2u], raw_bits);
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let na = pu(1u); let nc = pu(2u); let cap = pu(3u); let conf = pf(4u);
// @if IOU
    let p_iou = load_iou_prob(i);
    if (p_iou < 0.0) { return; }
// @endif
    let b = i / na; let a = i % na;
    let base = (b * (4u + nc) + 4u) * na + a;
    let region = b * (1u + 3u * cap);
    for (var c0 = 0u; c0 < nc; c0 += 128u) {
        let c_end = min(c0 + 128u, nc);
        var hit = array<u32, 4>(0u, 0u, 0u, 0u);
        var n = 0u;
        for (var c = c0; c < c_end; c++) {
// @if IOU
            let cb = DEC[base + c * na];
            let cam = cb & 0x7fffffffu;
            if (cam > 0x7f800000u) { continue; }
            let c_clamped = select(
                select(bitcast<f32>(cb), 1.0, cam >= 0x3f800000u),
                0.0,
                (cb & 0x80000000u) != 0u || cam == 0u,
            );
            let ok = sqrt(c_clamped * p_iou) > conf;
// @else
            let ok = DEC[base + c * na] > conf;
// @endif
            if (ok) {
                let k = c - c0;
                hit[k >> 5u] |= 1u << (k & 31u);
                n++;
            }
        }
        if (n == 0u) { continue; }
        var at = atomicAdd(&OUT[region], n);
        for (var w = 0u; w < 4u; w++) {
            var mask = hit[w];
            while (mask != 0u) {
                let c = c0 + ((w << 5u) | countTrailingZeros(mask));
                mask &= mask - 1u;
// @if IOU
                if (at < cap) { emit_cand(region, at, cap, a, c, DEC[base + c * na]); }
// @else
                if (at < cap) { emit_cand(region, at, cap, a, c, bitcast<u32>(DEC[base + c * na])); }
// @endif
                at++;
            }
        }
    }
}

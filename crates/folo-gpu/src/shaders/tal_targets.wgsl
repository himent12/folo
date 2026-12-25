// Task-aligned assigner, step 5 (docs/MODEL.md §7.3): one WG per (gt g, image b), one thread per pick.
// Writes SLOT = (t bits, is_pos) and DENSE = [label + 1 | t bits] for owned picks (first K2 if K2 > 0).
// Spec: K (<= 64), K2 (0 = off), HAS_WEIGHTS (optional bool).
// Params: 0 = A, 1 = G, 2 = B·A, 3 = label off, 4 = eps, 5 = eps_free [, 6 = weight off when HAS_WEIGHTS].
@group(0) @binding(1) var<storage, read> PICK: array<u32>;
@group(0) @binding(2) var<storage, read> OWN: array<u32>;
@group(0) @binding(3) var<storage, read> META: array<u32>;
@group(0) @binding(4) var<storage, read_write> SLOT: array<u32>;
@group(0) @binding(5) var<storage, read_write> DENSE: array<u32>;

var<workgroup> MM: array<f32, 64>;
var<workgroup> UM: array<f32, 64>;
var<workgroup> POS: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wid.x; let b = wid.y;
    let na = pu(0u); let gi = b * pu(1u) + g;
    let s = gi * K + lid;
    var pos = false; var a = 0u; var m = 0.0; var u = 0.0;
    if (lid < K) {
        a = PICK[3u * s];
        if (a != DET_NONE) {
            m = bitcast<f32>(PICK[3u * s + 1u]);
            u = bitcast<f32>(PICK[3u * s + 2u]);
            pos = OWN[pu(2u) + b * na + a] == ~g;
        }
    }
    if (K2 > 0u) {
        POS[lid] = select(0u, 1u, pos);
        workgroupBarrier();
        var before = 0u;
        for (var j = 0u; j < lid; j = j + 1u) { before = before + POS[j]; }
        pos = pos && before < K2;
    }
    MM[lid] = select(0.0, m, pos);
    UM[lid] = select(0.0, u, pos);
    workgroupBarrier();
    for (var step = 32u; step > 0u; step = step >> 1u) {
        if (lid < step) {
            MM[lid] = max(MM[lid], MM[lid + step]);
            UM[lid] = max(UM[lid], UM[lid + step]);
        }
        workgroupBarrier();
    }
    if (lid < K) {
        var t = 0.0;
        if (pos) {
            if (pu(5u) != 0u) { t = select(0.0, (m / MM[0]) * UM[0], MM[0] > 0.0); }
            else { t = m * UM[0] / (MM[0] + pf(4u)); }
// @if HAS_WEIGHTS
            t = t * bitcast<f32>(META[pu(6u) + gi]);
// @endif
            let cell = b * na + a;
            DENSE[cell] = META[pu(3u) + gi] + 1u;
            DENSE[pu(2u) + cell] = bitcast<u32>(t);
        }
        SLOT[2u * s] = bitcast<u32>(t);
        SLOT[2u * s + 1u] = select(0u, 1u, pos);
    }
}

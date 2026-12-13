// Sparse class prefilter per (image, pixel): records candidates with best sigmoid score > conf into
// SITES/RECS and marks their 3x3 window into FIELD via MARK.
// Params: 0 = B * HW, 1 = HW, 2 = NC, 3 = conf (f32), 4 = W, 5 = H, 6 = CAP, 7 = FCAP.
@group(0) @binding(1) var<storage, read> CLS: array<T>;
@group(0) @binding(2) var<storage, read_write> SITES: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> RECS: array<u32>;
@group(0) @binding(4) var<storage, read_write> FIELD: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> MARK: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let hw = pu(1u); let nc = pu(2u);
    let b = i / hw; let j = i % hw;
    let choice = class_choice(b * nc * hw + j, hw, nc, 1.0, 0.0, 0u);
    if (choice.index >= nc || !(choice.score > pf(3u))) { return; }
    let cap = pu(6u);
    let slot = atomicAdd(&SITES[b * (cap + 1u)], 1u);
    if (slot >= cap) { return; }
    atomicStore(&SITES[b * (cap + 1u) + 1u + slot], j);
    RECS[(b * cap + slot) * 2u] = choice.index;
    RECS[(b * cap + slot) * 2u + 1u] = bitcast<u32>(choice.score);
    let w = pu(4u); let h = pu(5u); let fcap = pu(7u);
    let y = j / w; let x = j % w;
    for (var yy = max(y, 1u) - 1u; yy < min(y + 2u, h); yy++) {
        for (var xx = max(x, 1u) - 1u; xx < min(x + 2u, w); xx++) {
            let p = yy * w + xx;
            if (atomicOr(&MARK[b * hw + p], 1u) == 0u) {
                let f = atomicAdd(&FIELD[b * (fcap + 1u)], 1u);
                if (f < fcap) { atomicStore(&FIELD[b * (fcap + 1u) + 1u + f], p); }
            }
        }
    }
}

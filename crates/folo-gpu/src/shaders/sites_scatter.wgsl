// Scatter sparse conv sites back into full map: DST[b][c][SITES[b][1 + s]] = SRC[b][c][s].
// Params: 0 = B * C * CAP, 1 = CAP, 2 = C, 3 = HW.
@group(0) @binding(1) var<storage, read> SRC: array<T>;
@group(0) @binding(2) var<storage, read> SITES: array<u32>;
@group(0) @binding(3) var<storage, read_write> DST: array<T>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let cap = pu(1u); let s = i % cap; let bc = i / cap;
    let row = (bc / pu(2u)) * (cap + 1u);
    if (s >= min(SITES[row], cap)) { return; }
    DST[bc * pu(3u) + SITES[row + 1u + s]] = SRC[i];
}

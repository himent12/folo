@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 64u);
    if (i >= pu(0u)) { return; }
    let lanes = fexp_v(VF(X[i]));
    OUT[3u * i] = fexp(X[i]); OUT[3u * i + 1u] = LANE(lanes, 0u); OUT[3u * i + 2u] = LANE(lanes, LANES - 1u);
}

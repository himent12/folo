// Zero the same logical ranges as the three encoder clears before sites_class.
// The site and field lists include count words. The pixel marks do not.
@group(0) @binding(1) var<storage, read_write> SITES: array<u32>;
@group(0) @binding(2) var<storage, read_write> FIELD: array<u32>;
@group(0) @binding(3) var<storage, read_write> MARK: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i < pu(0u)) { SITES[i] = 0u; }
    if (i < pu(1u)) { FIELD[i] = 0u; }
    if (i < pu(2u)) { MARK[i] = 0u; }
}

// Task-aligned assigner, step 4 (docs/MODEL.md §7.3): resolve shared anchors to max u, ties to min gt (~g).
// Spec: MODE (0 = max u, 1 = max ~g), K. Params: 0 = B·G·K, 1 = A, 2 = G, 3 = B·A.
@group(0) @binding(1) var<storage, read> PICK: array<u32>;
@group(0) @binding(2) var<storage, read_write> OWN: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let s = linear_id(wid, nwg, lid, 256u);
    if (s >= pu(0u)) { return; }
    let a = PICK[3u * s];
    if (a == DET_NONE) { return; }
    let gi = s / K; let ng = pu(2u);
    let b = gi / ng; let g = gi - b * ng;
    let cell = b * pu(1u) + a;
    let u = PICK[3u * s + 2u];
    if (MODE == 0u) { atomicMax(&OWN[cell], u); }
    else if (atomicLoad(&OWN[cell]) == u) { atomicMax(&OWN[pu(3u) + cell], ~g); }
}

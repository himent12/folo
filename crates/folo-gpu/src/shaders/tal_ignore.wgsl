// One writer per anchor. Subsequent TAL positives overwrite both words.
// REGIONS starts with B+1 word offsets into packed (x1,y1,x2,y2,class+1) records.
@group(0) @binding(1) var<storage, read> META: array<u32>;
@group(0) @binding(2) var<storage, read> REGIONS: array<u32>;
@group(0) @binding(3) var<storage, read_write> DENSE: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    let ba = pu(0u);
    if (i >= ba) { return; }
    let b = i / pu(1u);
    let a = (i % pu(1u)) * 3u;
    let p = vec2<f32>(bitcast<f32>(META[a]), bitcast<f32>(META[a+1u])) * bitcast<f32>(META[a+2u]);
    let eps = vec2<f32>(pf(2u));
    var code = 0u;
    for (var j = REGIONS[b]; j < REGIONS[b+1u]; j += 5u) {
        let lo = vec2<f32>(bitcast<f32>(REGIONS[j]), bitcast<f32>(REGIONS[j+1u]));
        let hi = vec2<f32>(bitcast<f32>(REGIONS[j+2u]), bitcast<f32>(REGIONS[j+3u]));
        if (all(p - lo > eps) && all(hi - p > eps)) {
            let label = REGIONS[j+4u];
            if (code != 0u && code != label) { code = DET_NONE; break; }
            code = label;
        }
    }
    DENSE[i] = code;
    DENSE[ba+i] = select(0u, bitcast<u32>(-1.0f), code != 0u);
}

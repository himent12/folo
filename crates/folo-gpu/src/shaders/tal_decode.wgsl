// Task-aligned assigner, step 0 (docs/MODEL.md §7.1): DFL decode of every anchor to input-pixel xyxy.
// `LANES` anchors per thread. Raises MISC[0] bit 0 on non-finite logits. Spec: R, VEC4, BOX_F16. Params: 0 = B·A, 1 = A.
@group(0) @binding(1) var<storage, read> BOX: array<TB>;
@group(0) @binding(2) var<storage, read> META: array<u32>;
@group(0) @binding(3) var<storage, read_write> PD: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> MISC: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u) / LANES) { return; }
    let nq = pu(1u) / LANES; let b = i / nq; let q = i - b * nq; let base = b * 4u * R * nq + q;
    var bad = false; var d: array<VF, 4>;
    for (var side = 0u; side < 4u; side++) {
        var v: array<VF, R>; var m = VF(-3.402823466e+38);
        for (var k = 0u; k < R; k++) { let x = LB(BOX[base + (side * R + k) * nq]); v[k] = x; bad = bad || ANY(non_finite_v(x)); m = max(m, x); }
        var z = VF(0.0); var e = VF(0.0);
        for (var k = 0u; k < R; k++) { let p = fexp_v(v[k] - m); z += p; e += p * f32(k); }
        d[side] = e / z;
    }
    for (var w = 0u; w < LANES; w++) {
        let a = q * LANES + w;
        let ax = bitcast<f32>(META[3u * a]); let ay = bitcast<f32>(META[3u * a + 1u]); let s = bitcast<f32>(META[3u * a + 2u]);
        PD[i * LANES + w] = vec4<f32>((ax - LANE(d[0], w)) * s, (ay - LANE(d[1], w)) * s, (ax + LANE(d[2], w)) * s, (ay + LANE(d[3], w)) * s);
    }
    if (bad) { atomicOr(&MISC[0], 1u); }
}

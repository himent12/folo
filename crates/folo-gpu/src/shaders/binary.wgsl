// out = a (op) b with NumPy broadcasting. Spec: OP, RANK (0 = linear fast path), VEC4, BCAST_A/B.
// Params: 0 = elements (E), 4..12 = out dims, 12..20 = a strides, 20..28 = b strides, 28 = NaN, 29 = +inf.
@group(0) @binding(1) var<storage, read> A: array<TA>;
@group(0) @binding(2) var<storage, read> B: array<TB>;
@group(0) @binding(3) var<storage, read_write> O: array<E>;

fn binop(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    switch OP {
        case 0u: { return a + b; }
        case 1u: { return a - b; }
        case 2u: { return a * b; }
        case 3u: { return a / b; }
        case 4u: { return max(a, b); }
        case 5u: { return min(a, b); }
        case 6u: { return vec4<f32>(pow1(a.x, b.x), pow1(a.y, b.y), pow1(a.z, b.z), pow1(a.w, b.w)); }
        default: { return a; }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    if (RANK == 0u) {
        O[i] = OUT(binop(ld_a(select(i, 0u, BCAST_A)), ld_b(select(i, 0u, BCAST_B))));
        return;
    }
    var rem = i; var ia = 0u; var ib = 0u;
    for (var d = 0u; d < RANK; d++) {
        let k = RANK - 1u - d;
        let dim = pu(4u + k);
        let c = rem % dim; rem = rem / dim;
        ia += c * pu(12u + k); ib += c * pu(20u + k);
    }
    O[i] = OUT(binop(ld_a(ia), ld_b(ib)));
}

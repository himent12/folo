// Fused 2-D spatial RoPE (forward: sign = +1.0, backward: sign = -1.0) on [B*H, h, w, 4*q].
// Params: 0 = B * H * h * w * units_q, 1 = units_q, 2 = h, 3 = w, 4 = sign.
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> COS_H: array<TE>;
@group(0) @binding(3) var<storage, read> SIN_H: array<TE>;
@group(0) @binding(4) var<storage, read> COS_W: array<TE>;
@group(0) @binding(5) var<storage, read> SIN_W: array<TE>;
@group(0) @binding(6) var<storage, read_write> Y: array<E>;

fn rope_pair(i0: u32, i1: u32, c: vec4<f32>, s: vec4<f32>) {
    let x0 = V4(X[i0]); let x1 = V4(X[i1]);
    Y[i0] = OUT(x0 * c - x1 * s);
    Y[i1] = OUT(x0 * s + x1 * c);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let units_q = pu(1u); let h = pu(2u); let w = pu(3u); let sign = pf(4u);
    let tok = i / units_q; let j = i - tok * units_q;
    let row_bh = tok / w; let xi = tok - row_bh * w; let yi = row_bh % h;
    let base = tok * (4u * units_q) + j;
    let h_idx = yi * units_q + j;
    rope_pair(base, base + units_q, TV4(COS_H[h_idx]), TV4(SIN_H[h_idx]) * sign);
    let w_idx = xi * units_q + j;
    rope_pair(base + 2u * units_q, base + 3u * units_q, TV4(COS_W[w_idx]), TV4(SIN_W[w_idx]) * sign);
}

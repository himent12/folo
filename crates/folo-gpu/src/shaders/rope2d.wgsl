// Fused 2-D spatial rotary positional embedding (forward when sign = +1.0, backward when sign = -1.0).
// X, Y: [B * H, h, w, 4 * q] stored as array<E> (scalar or vec4 when q % 4 == 0).
// COS_H, SIN_H: [h, q]; COS_W, SIN_W: [w, q] stored as array<TE> (F32 or F16 independently of E).
// Params: 0 = total (B * H * h * w * units_q), 1 = units_q, 2 = h, 3 = w, 4 = sign (+1.0 or -1.0).
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> COS_H: array<TE>;
@group(0) @binding(3) var<storage, read> SIN_H: array<TE>;
@group(0) @binding(4) var<storage, read> COS_W: array<TE>;
@group(0) @binding(5) var<storage, read> SIN_W: array<TE>;
@group(0) @binding(6) var<storage, read_write> Y: array<E>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let total = pu(0u);
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= total) { return; }

    let units_q = pu(1u);
    let h = pu(2u);
    let w = pu(3u);
    let sign = pf(4u);

    let tok = i / units_q;
    let j = i - tok * units_q;
    let row_bh = tok / w;
    let xi = tok - row_bh * w;
    let yi = row_bh % h;

    let base = tok * (4u * units_q) + j;
    let u2 = 2u * units_q;
    let u3 = 3u * units_q;

    let h_idx = yi * units_q + j;
    let ch = TV4(COS_H[h_idx]);
    let sh = TV4(SIN_H[h_idx]) * sign;
    let x0 = V4(X[base]);
    let x1 = V4(X[base + units_q]);
    Y[base] = OUT(x0 * ch - x1 * sh);
    Y[base + units_q] = OUT(x0 * sh + x1 * ch);

    let w_idx = xi * units_q + j;
    let cw = TV4(COS_W[w_idx]);
    let sw = TV4(SIN_W[w_idx]) * sign;
    let x2 = V4(X[base + u2]);
    let x3 = V4(X[base + u3]);
    Y[base + u2] = OUT(x2 * cw - x3 * sw);
    Y[base + u3] = OUT(x2 * sw + x3 * cw);
}

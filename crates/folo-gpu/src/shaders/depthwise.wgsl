// Direct depthwise conv2d with fused bias + activation, NCHW (`taps` and `store` prepended by `conv/depthwise.rs`).
// Spec: KH, KW, SH, SW, PH, PW, DH, DW, MULT, HAS_BIAS, ACT.
// Params: 0 = invocations, 1 = H, 2 = W, 3 = OH, 4 = OW, 5 = C_out, 6 = act alpha, 7 = QW.
@group(0) @binding(1) var<storage, read> X: array<T>;
@group(0) @binding(2) var<storage, read> Wt: array<T>;
@group(0) @binding(3) var<storage, read> BIAS: array<T>;
@group(0) @binding(4) var<storage, read_write> Y: array<T>;

fn ld(row: u32, ix: i32, w: i32) -> f32 {
    return select(0.0, f32(X[row + u32(clamp(ix, 0, w - 1))]), ix >= 0 && ix < w);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let h = i32(pu(1u)); let w = i32(pu(2u)); let oh = pu(3u); let ow = pu(4u); let cout = pu(5u);
    let qw = pu(7u);
    let q = i % qw; let t = i / qw; let oy = t % oh; let nc = t / oh;
    let co = nc % cout; let n = nc / cout;
    let base = (n * (cout / MULT) + co / MULT) * u32(h) * u32(w);
    let ox0 = q * DW_VX;
    var acc = array<f32, DW_VX>();
    taps(&acc, base, co * KH * KW, i32(oy * SH) - PH, i32(ox0 * SW) - PW, h, w);
    var b = 0.0;
    if (HAS_BIAS) { b = f32(BIAS[co]); }
    store(&acc, nc * oh * ow + oy * ow + ox0, ox0, ow, b);
}

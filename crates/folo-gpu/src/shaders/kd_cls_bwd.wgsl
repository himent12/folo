// Distillation class gradient: dx = GRAD[0] * S * anchor_scale * |ps - pt|^gamma * (ps - pt).
// Spec: TF16, HAS_GT. Params: 0 = B·NC·A, 1 = S, 2 = A, 3 = NC, 4 = B·A, 5 = bckd_gamma, 6 = background_cls_scale.
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> TC: array<TW>;
@group(0) @binding(3) var<storage, read> GRAD: array<f32>;
@group(0) @binding(4) var<storage, read_write> DX: array<f32>;
@group(0) @binding(5) var<storage, read> GT_DENSE: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }
    let ps = sigmoid_f(X[i]); var pt = sigmoid_f(tv(TC[ti(i)], i));
    var scale = 1.0; let gamma = pf(5u);
    if (HAS_GT) {
        let na = pu(2u); let row = i / na; let a = i - row * na;
        let b = row / pu(3u); let c = row - b * pu(3u); let cell = b * na + a;
        let label = GT_DENSE[cell];
        if (pf(6u) != 1.0) { scale = kd_cls_scale(label, bitcast<f32>(GT_DENSE[pu(4u) + cell])); }
        if (gamma > 0.0 && label == c + 1u) {
            let t_gt = bitcast<f32>(GT_DENSE[pu(4u) + cell]);
            if (t_gt > pt) { pt = t_gt; }
        }
    }
    var diff = ps - pt;
    if (gamma > 0.0) { diff = pow_pos(abs(diff), gamma) * diff; }
    DX[i] = GRAD[0] * pf(1u) * (scale * diff);
}

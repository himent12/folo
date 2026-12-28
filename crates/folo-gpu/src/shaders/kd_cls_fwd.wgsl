// Distillation class term (docs/MODEL.md §8.9): Bernoulli KL `softplus(x) - x*p~ - H(p~)` per 1024-anchor chunk.
// Raises MISC[0] bit 0 on non-finite student logit or NaN teacher logit.
// Spec: TF16, HAS_GT. Params: 0 = A, 1 = chunks/row, 2 = workgroups, 3 = NC, 4 = B·A, 5 = bckd_gamma, 6 = background_cls_scale.
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> TC: array<TW>;
@group(0) @binding(3) var<storage, read_write> PART: array<f32>;
@group(0) @binding(4) var<storage, read_write> MISC: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> GT_DENSE: array<u32>;

var<workgroup> ACC: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let na = pu(0u); let chunks = pu(1u); let nc = pu(3u); let ba = pu(4u); let gamma = pf(5u);
    let w = wid.y * nwg.x + wid.x; let live = w < pu(2u);
    let row = w / chunks; let chunk = w - row * chunks; let b = row / nc; let c = row - b * nc;
    var acc = 0.0; var bad = false;
    for (var e = 0u; e < 4u; e++) {
        let a = chunk * 1024u + e * 256u + lid;
        if (live && a < na) {
            let i = row * na + a; let x = X[i]; let y = tv(TC[ti(i)], i);
            bad = bad || !is_finite_f(x) || is_nan_f(y);
            var p = sigmoid_f(y);
            var h = select(0.0, p * softplus_f(-y) + (1.0 - p) * softplus_f(y), is_finite_f(y));
            var scale = 1.0;
            if (HAS_GT) {
                let cell = b * na + a; let label = GT_DENSE[cell];
                if (pf(6u) != 1.0) { scale = kd_cls_scale(label, bitcast<f32>(GT_DENSE[ba + cell])); }
                if (gamma > 0.0 && label == c + 1u) {
                    let t_gt = bitcast<f32>(GT_DENSE[ba + cell]);
                    if (t_gt > p) {
                        p = t_gt; let q = 1.0 - p;
                        h = select(0.0, -(p * log(max(p, 1.17549435e-38)) + q * log(max(q, 1.17549435e-38))), p > 1e-7 && p < 1.0 - 1e-7);
                    }
                }
            }
            var kl = softplus_f(x) - x * p - h;
            if (gamma > 0.0) { kl = pow_pos(abs(sigmoid_f(x) - p), gamma) * kl; }
            acc += scale * kl;
        }
    }
    if (bad) { atomicOr(&MISC[0], 1u); }
    ACC[lid] = acc; workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { ACC[lid] += ACC[lid + step]; }
        workgroupBarrier();
    }
    if (lid == 0u && live) { PART[w] = ACC[0]; }
}

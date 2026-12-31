// Detection loss classification gradient: d/dx = GRAD[0] * STATS[9] * dL_cls/dx, stored in the logits' dtype.
// Same kinds, flags, and (8-class group, 1024-anchor chunk) workgroups as `det_bce_fwd.wgsl`.
// Params: 0 = A, 1 = NC, 2 = chunks/row, 3 = class groups per image, 4 = B, 5 = exponent, 6 = VFL alpha.
@group(0) @binding(1) var<storage, read> CLS: array<TC>;
@group(0) @binding(2) var<storage, read> DENSE: array<VU>;
@group(0) @binding(3) var<storage, read> STATS: array<f32>;
@group(0) @binding(4) var<storage, read> GRAD: array<f32>;
@group(0) @binding(5) var<storage, read_write> DX: array<TC>;
// @if CLASS_WEIGHTS
@group(0) @binding(6) var<storage, read> CW: array<f32>; // one weight per class
// @endif

// @if FOCAL
// d/dx of `w * softplus(x)` with `w = alpha * p^g`; 0 where `p` is 0 or NaN.
fn focal_neg_grad(l: Logit, w: VF, g: f32) -> VF { return select(VF(0.0), w * (g * l.q * l.sp + l.p), l.p > VF(0.0)); }
// @if QFL
// d/dx of `|p - t|^g * bce` on a positive. At most one class per anchor has one, so this stays scalar.
fn qfl_pos_grad(x: f32, t: f32, g: f32) -> f32 {
    let p = sigmoid_f(x); let diff = p - t; let d = abs(diff); let bce = softplus_f(x) - x * t;
    if (d == 0.0 && is_finite_f(bce)) { return 0.0; }
    var d_pow: f32;
    if (g == 2.0) { d_pow = 2.0 * diff; }
    else if (g == 1.0) { d_pow = sign(diff); }
    else { d_pow = g * pow_pos(d, g - 1.0) * sign(diff); }
    return pow_pos(d, g) * diff + d_pow * p * sigmoid_f(-x) * bce;
}
// @endif
// @endif

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let nq = pu(0u) / LANES; let nc = pu(1u); let ng = pu(3u); let b = wid.y / ng; let c0 = (wid.y - b * ng) * 8u;
    let scale = GRAD[0] * STATS[9];
    for (var q = wid.x * (1024u / LANES) + lid; q < min(nq, (wid.x + 1u) * (1024u / LANES)); q += 256u) {
        let cell = b * nq + q; let lbl = DENSE[cell]; let val = bitcast<VF>(DENSE[pu(4u) * nq + cell]);
        for (var c = c0; c < min(c0 + 8u, nc); c++) {
            let at = (b * nc + c) * nq + q; let x = LC(CLS[at]);
            let own = lbl == VU(c + 1u); let skip = (lbl == VU(DET_NONE)) | (own & (val < VF(0.0)));
            let t = select(VF(0.0), val, own); let l = logit_v(x);
// @if BCE
            var g_x = l.p - t;
// @if FOCAL
            let g = pf(5u); g_x = select(g_x, focal_neg_grad(l, pow_pos_v(l.p, g), g), t == VF(0.0));
// @endif
// @endif
// @if VFL
            var neg = VF(pf(6u));
// @if FOCAL
            let g = pf(5u); neg = focal_neg_grad(l, neg * pow_pos_v(l.p, g), g);
// @else
            neg = neg * l.p;
// @endif
            let g_x = select(neg, t * (l.p - t), t != VF(0.0));
// @endif
// @if QFL
            var g_x = l.p - t;
// @if FOCAL
            let g = pf(5u); g_x = focal_neg_grad(l, pow_pos_v(l.p, g), g);
            if (ANY(own)) {
                for (var w = 0u; w < LANES; w++) {
                    let tw = LANE(t, w); if (tw != 0.0) { SET_LANE(&g_x, w, qfl_pos_grad(LANE(x, w), tw, g)); }
                }
            }
// @endif
// @endif
// @if CLASS_WEIGHTS
            DX[at] = SC(select(scale * CW[c] * g_x, VF(0.0), skip));
// @else
            DX[at] = SC(select(scale * g_x, VF(0.0), skip));
// @endif
        }
    }
}

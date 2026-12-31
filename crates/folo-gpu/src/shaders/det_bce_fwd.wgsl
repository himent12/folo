// Detection loss classification term (docs/MODEL.md §7.4). One of BCE/MAL (`BCE`), VFL, QFL; `FOCAL` when its exponent > 0.
// One WG per (image, 8-class group) row and 1024-anchor chunk, so a thread reads its anchors' targets once for 8 classes;
// `kernels/detect.rs` appends the WG reduction. Raises MISC[0] bit 0 on non-finite logits.
// Params: 0 = A, 1 = NC, 2 = chunks/row, 3 = class groups per image, 4 = B, 5 = exponent, 6 = VFL alpha.
@group(0) @binding(1) var<storage, read> CLS: array<TC>;
@group(0) @binding(2) var<storage, read> DENSE: array<VU>;
@group(0) @binding(3) var<storage, read_write> PART: array<f32>;
@group(0) @binding(4) var<storage, read_write> MISC: array<atomic<u32>>;
// @if CLASS_WEIGHTS
@group(0) @binding(5) var<storage, read> CW: array<f32>; // one weight per class
// @endif

fn det_bce_thread(wid: vec3<u32>, lid: u32) -> vec2<f32> {
    let nq = pu(0u) / LANES; let nc = pu(1u); let ng = pu(3u); let b = wid.y / ng; let c0 = (wid.y - b * ng) * 8u;
    var acc = VF(0.0); var bad = false;
    for (var q = wid.x * (1024u / LANES) + lid; q < min(nq, (wid.x + 1u) * (1024u / LANES)); q += 256u) {
        let cell = b * nq + q; let lbl = DENSE[cell]; let val = bitcast<VF>(DENSE[pu(4u) * nq + cell]);
        for (var c = c0; c < min(c0 + 8u, nc); c++) {
            let x = LC(CLS[(b * nc + c) * nq + q]);
            bad = bad || ANY(non_finite_v(x));
            let own = lbl == VU(c + 1u); let skip = (lbl == VU(DET_NONE)) | (own & (val < VF(0.0)));
            let t = select(VF(0.0), val, own); let l = logit_v(x);
// @if BCE
            var elem = l.sp - x * t;
// @if FOCAL
            elem = select(elem, pow_pos_v(l.p, pf(5u)) * l.sp, t == VF(0.0));
// @endif
// @endif
// @if VFL
            var neg = VF(pf(6u));
// @if FOCAL
            neg = neg * pow_pos_v(l.p, pf(5u));
// @endif
            let elem = select(neg * l.sp, t * (l.sp - x * t), t != VF(0.0));
// @endif
// @if QFL
            var elem = l.sp - x * t;
// @if FOCAL
            elem = pow_pos_v(abs(l.p - t), pf(5u)) * elem;
// @endif
// @endif
// @if CLASS_WEIGHTS
            acc = acc + CW[c] * select(elem, VF(0.0), skip);
// @else
            acc = acc + select(elem, VF(0.0), skip);
// @endif
        }
    }
    return vec2<f32>(HSUM(acc), select(0.0, 1.0, bad));
}

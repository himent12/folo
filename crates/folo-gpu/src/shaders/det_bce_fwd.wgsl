// Detection loss classification term (docs/MODEL.md §7.4): BCE/MAL (`0`), VFL (`1`), QFL (`2`).
// One WG per (image·class row, 1024-anchor chunk); `kernels/detect.rs` appends the WG reduction.
// Raises MISC[0] bit 0 on non-finite logits.
// Params: 0 = A, 1 = NC, 2 = chunks/row, 3 = B·A, 4 = mal_gamma, 5 = cls_kind, 6 = cls_p0, 7 = cls_p1.
@group(0) @binding(1) var<storage, read> CLS: array<f32>;
@group(0) @binding(2) var<storage, read> DENSE: array<u32>;
@group(0) @binding(3) var<storage, read_write> PART: array<f32>;
@group(0) @binding(4) var<storage, read_write> MISC: array<atomic<u32>>;

fn det_bce_thread(wid: vec3<u32>, lid: u32) -> vec2<f32> {
    let na = pu(0u); let nc = pu(1u);
    let gamma = pf(4u); let cls_kind = pu(5u); let p0 = pf(6u); let p1 = pf(7u);
    let row = wid.y;
    let b = row / nc;
    let c = row - b * nc;
    var acc = 0.0;
    var bad = false;
    for (var e = 0u; e < 4u; e++) {
        let a = wid.x * 1024u + e * 256u + lid;
        if (a < na) {
            let x = CLS[row * na + a];
            bad = bad || !is_finite_f(x);
            let cell = b * na + a;
            let t = select(0.0, bitcast<f32>(DENSE[pu(3u) + cell]), DENSE[cell] == c + 1u);
            let sp = softplus_f(x);
            var elem = 0.0;
            if (cls_kind == 0u) {
                elem = sp - x * t;
                if (gamma > 0.0 && t == 0.0) { elem = pow_pos(sigmoid_f(x), gamma) * sp; }
            } else if (cls_kind == 1u) {
                if (t == 0.0) {
                    if (p1 == 0.0) { elem = p0 * sp; }
                    else { elem = p0 * pow_pos(sigmoid_f(x), p1) * sp; }
                } else {
                    elem = t * (sp - x * t);
                }
            } else {
                if (t == 0.0) {
                    if (p0 == 0.0) { elem = sp; }
                    else { elem = pow_pos(sigmoid_f(x), p0) * sp; }
                } else {
                    let bce = sp - x * t;
                    if (p0 == 0.0) {
                        elem = bce;
                    } else {
                        let d = abs(sigmoid_f(x) - t);
                        if (!(d == 0.0 && is_finite_f(bce))) { elem = pow_pos(d, p0) * bce; }
                    }
                }
            }
            acc = acc + elem;
        }
    }
    return vec2<f32>(acc, select(0.0, 1.0, bad));
}

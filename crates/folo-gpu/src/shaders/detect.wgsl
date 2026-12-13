// Detection-head decode with candidate compaction and optional fused IoU score fusion (f32 decode, T = f32|f16).
// Appends `(anchor, class, score, x1, y1, x2, y2)` to per-image OUT regions (word 0 = count) when score > conf.
// Params: 0 = B * A, 1 = A, 2 = NC, 3 = RM, 4 = conf (f32), 5 = iou_alpha (f32), 6 = has_iou (u32).
@group(0) @binding(1) var<storage, read> BOX: array<T>;
@group(0) @binding(2) var<storage, read> CLS: array<T>;
@group(0) @binding(3) var<storage, read> ANC: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> IOU: array<T>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let na = pu(1u); let nc = pu(2u); let rm = pu(3u);
    let conf = pf(4u); let iou_alpha = pf(5u); let has_iou = pu(6u);
    let b = i / na; let a = i % na;
    var p_iou = 1.0;
    if (has_iou != 0u) {
        let iou_x = f32(IOU[b * na + a]);
        if (is_nan_f(iou_x)) { return; }
        p_iou = sigmoid_f(iou_x);
    }
    var best = 0u;
    var bs = p_iou;
    if (!(has_iou != 0u && iou_alpha == 1.0)) {
        let choice = class_choice(b * nc * na + a, na, nc, p_iou, iou_alpha, has_iou);
        if (choice.index >= nc) { return; }
        best = choice.index;
        bs = choice.score;
    }
    if (!(bs > conf)) { return; }
    var d = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    if (R > 0u) {
        var v: array<f32, R_CAP>;
        for (var side = 0u; side < 4u; side++) {
            let base = (b * 4u + side) * R * na + a;
            var m = f32(BOX[base]);
            var has_nan = is_nan_f(m);
            v[0] = m;
            for (var k = 1u; k < R; k++) {
                let x = f32(BOX[base + k * na]);
                has_nan = has_nan || is_nan_f(x);
                v[k] = x;
                m = max(m, x);
            }
            var z = 0.0; var e = 0.0;
            for (var k = 0u; k < R; k++) { let p = fexp(v[k] - m); z += p; e = fma(p, f32(k), e); }
            d[side] = select(e / z, bitcast<f32>(0x7fc00000u), has_nan || !is_finite_f(m));
        }
    } else {
        for (var side = 0u; side < 4u; side++) {
            let base = (b * 4u + side) * rm * na + a;
            var m = f32(BOX[base]);
            var has_nan = is_nan_f(m);
            for (var k = 1u; k < rm; k++) {
                let x = f32(BOX[base + k * na]);
                has_nan = has_nan || is_nan_f(x);
                m = max(m, x);
            }
            var z = 0.0; var e = 0.0;
            for (var k = 0u; k < rm; k++) { let p = fexp(f32(BOX[base + k * na]) - m); z += p; e = fma(p, f32(k), e); }
            d[side] = select(e / z, bitcast<f32>(0x7fc00000u), has_nan || !is_finite_f(m));
        }
    }
    let ax = ANC[a]; let ay = ANC[na + a]; let st = ANC[2u * na + a];
    let region = b * (1u + 7u * na);
    let r = region + 1u + atomicAdd(&OUT[region], 1u) * 7u;
    atomicStore(&OUT[r], a);
    atomicStore(&OUT[r + 1u], best);
    atomicStore(&OUT[r + 2u], bitcast<u32>(bs));
    atomicStore(&OUT[r + 3u], bitcast<u32>((ax - d[0]) * st));
    atomicStore(&OUT[r + 4u], bitcast<u32>((ay - d[1]) * st));
    atomicStore(&OUT[r + 5u], bitcast<u32>((ax + d[2]) * st));
    atomicStore(&OUT[r + 6u], bitcast<u32>((ay + d[3]) * st));
}

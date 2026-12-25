// Detection-head decode with candidate compaction, optional fused IoU score fusion, and optional inline
// DFL side moments + Shannon entropy (f32 decode, T = f32|f16).
// Appends `(anchor, class, score, x1, y1, x2, y2[, mean[4], m2[4]][, entropy])` (`RECORD_WORDS` words)
// to per-image OUT regions (word 0 = count) when score > conf.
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
    var m1 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var m2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var bad = array<bool, 4>(false, false, false, false);
    var ent_sum = 0.0;
    var ent_bad = false;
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
            if (has_nan || !is_finite_f(m)) {
                bad[side] = true;
                if (HAS_ENT) { ent_bad = true; }
                continue;
            }
            var z = 0.0; var e = 0.0; var e2 = 0.0; var su = 0.0;
            for (var k = 0u; k < R; k++) {
                let u = v[k] - m;
                let p = fexp(u);
                z += p;
                let kf = f32(k);
                e = fma(p, kf, e);
                if (HAS_MOMENTS) { e2 = fma(p, kf * kf, e2); }
                if (HAS_ENT && p > 0.0) { su = fma(p, u, su); }
            }
            d[side] = e / z;
            if (HAS_MOMENTS || HAS_ENT) {
                let inv_z = 1.0 / z;
                if (HAS_MOMENTS) { m1[side] = e * inv_z; m2[side] = e2 * inv_z; }
                if (HAS_ENT) {
                    let side_ent = log_ge1(z) - su * inv_z;
                    if (is_finite_f(side_ent)) { ent_sum += max(side_ent, 0.0); } else { ent_bad = true; }
                }
            }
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
            if (has_nan || !is_finite_f(m)) {
                bad[side] = true;
                if (HAS_ENT) { ent_bad = true; }
                continue;
            }
            var z = 0.0; var e = 0.0; var e2 = 0.0; var su = 0.0;
            for (var k = 0u; k < rm; k++) {
                let u = f32(BOX[base + k * na]) - m;
                let p = fexp(u);
                z += p;
                let kf = f32(k);
                e = fma(p, kf, e);
                if (HAS_MOMENTS) { e2 = fma(p, kf * kf, e2); }
                if (HAS_ENT && p > 0.0) { su = fma(p, u, su); }
            }
            d[side] = e / z;
            if (HAS_MOMENTS || HAS_ENT) {
                let inv_z = 1.0 / z;
                if (HAS_MOMENTS) { m1[side] = e * inv_z; m2[side] = e2 * inv_z; }
                if (HAS_ENT) {
                    let side_ent = log_ge1(z) - su * inv_z;
                    if (is_finite_f(side_ent)) { ent_sum += max(side_ent, 0.0); } else { ent_bad = true; }
                }
            }
        }
    }
    let ax = ANC[a]; let ay = ANC[na + a]; let st = ANC[2u * na + a];
    let region = b * (1u + RECORD_WORDS * na);
    let r = region + 1u + atomicAdd(&OUT[region], 1u) * RECORD_WORDS;
    atomicStore(&OUT[r], a);
    atomicStore(&OUT[r + 1u], best);
    atomicStore(&OUT[r + 2u], bitcast<u32>(bs));
    atomicStore(&OUT[r + 3u], select(bitcast<u32>((ax - d[0]) * st), 0x7fc00000u, bad[0]));
    atomicStore(&OUT[r + 4u], select(bitcast<u32>((ay - d[1]) * st), 0x7fc00000u, bad[1]));
    atomicStore(&OUT[r + 5u], select(bitcast<u32>((ax + d[2]) * st), 0x7fc00000u, bad[2]));
    atomicStore(&OUT[r + 6u], select(bitcast<u32>((ay + d[3]) * st), 0x7fc00000u, bad[3]));
    if (HAS_MOMENTS) {
        atomicStore(&OUT[r + 7u], select(bitcast<u32>(m1[0]), 0x7fc00000u, bad[0]));
        atomicStore(&OUT[r + 8u], select(bitcast<u32>(m1[1]), 0x7fc00000u, bad[1]));
        atomicStore(&OUT[r + 9u], select(bitcast<u32>(m1[2]), 0x7fc00000u, bad[2]));
        atomicStore(&OUT[r + 10u], select(bitcast<u32>(m1[3]), 0x7fc00000u, bad[3]));
        atomicStore(&OUT[r + 11u], select(bitcast<u32>(m2[0]), 0x7fc00000u, bad[0]));
        atomicStore(&OUT[r + 12u], select(bitcast<u32>(m2[1]), 0x7fc00000u, bad[1]));
        atomicStore(&OUT[r + 13u], select(bitcast<u32>(m2[2]), 0x7fc00000u, bad[2]));
        atomicStore(&OUT[r + 14u], select(bitcast<u32>(m2[3]), 0x7fc00000u, bad[3]));
    }
    if (HAS_ENT) {
        let ent_off = select(7u, 15u, HAS_MOMENTS);
        atomicStore(&OUT[r + ent_off], select(bitcast<u32>(0.25 * ent_sum), 0x7fc00000u, ent_bad));
    }
}

// Detection-head decode with candidate compaction, optional fused IoU score fusion, and optional inline
// DFL side moments + Shannon entropy (f32 decode, T = f32|f16). `vision.rs` appends `detect_dfl_emit`.
// Appends `(anchor, class, score, x1, y1, x2, y2[, mean[4], m2[4]][, entropy])` (`RECORD_WORDS` words)
// to per-image OUT regions (word 0 = count) when score > conf.
// Params: 0 = B * A, 1 = A, 2 = NC, 3 = RM, 4 = conf (f32), 5 = iou_alpha (f32), 6 = has_iou (u32).
@group(0) @binding(1) var<storage, read> BOX: array<T>;
@group(0) @binding(2) var<storage, read> CLS: array<T>;
@group(0) @binding(3) var<storage, read> ANC: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> IOU: array<T>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let na = pu(1u); let nc = pu(2u); let rm = pu(3u); let conf = pf(4u); let iou_alpha = pf(5u); let has_iou = pu(6u);
    let b = i / na; let a = i % na;
    var p_iou = 1.0;
    if (has_iou != 0u) { let iou_x = f32(IOU[b * na + a]); if (is_nan_f(iou_x)) { return; } p_iou = sigmoid_f(iou_x); }
    var best = 0u; var bs = p_iou;
    if (!(has_iou != 0u && iou_alpha == 1.0)) {
        let choice = class_choice(b * nc * na + a, na, nc, p_iou, iou_alpha, has_iou);
        if (choice.index >= nc) { return; }
        best = choice.index; bs = choice.score;
    }
    if (!(bs > conf)) { return; }
    let region = b * (1u + RECORD_WORDS * na);
    let r = region + 1u + atomicAdd(&OUT[region], 1u) * RECORD_WORDS;
    detect_dfl_emit(b, a, na, rm, ANC[a], ANC[na + a], ANC[2u * na + a], a, best, bitcast<u32>(bs), r);
}

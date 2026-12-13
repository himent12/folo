// IoU-fused site decode entry point appended after `sites_decode.wgsl` (`sites_decode_iou`).
// Extra params: 8 = post_conf, 9 = iou_alpha in [0, 1), 10 = HW, 11 = NC.
@group(0) @binding(5) var<storage, read> IOU: array<T>;
@group(0) @binding(6) var<storage, read> CLS: array<T>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let cap = pu(1u); let rm = pu(2u);
    let b = i / cap; let s = i % cap;
    let row = b * (cap + 1u);
    let n = SITES[row];
    let region = b * pu(6u);
    if (s == 0u && n > cap) { atomicOr(&OUT[region + 1u], pu(7u)); }
    if (s >= min(n, cap)) { return; }
    let j = SITES[row + 1u + s];
    let rec_at = (b * cap + s) * 2u;
    var best = RECS[rec_at];
    let hw = pu(10u); let nc = pu(11u);
    if (j >= hw || best >= nc) { return; }
    var bs = bitcast<f32>(RECS[rec_at + 1u]);
    let iou_alpha = pf(9u);
    if (iou_alpha > 0.0) {
        let iou_x = f32(IOU[b * cap + s]);
        if (is_nan_f(iou_x)) { return; }
        let choice = class_choice(b * nc * hw + j, hw, nc, sigmoid_f(iou_x), iou_alpha, 1u);
        if (choice.index >= nc) { return; }
        best = choice.index;
        bs = choice.score;
    }
    if (!(bs > pf(8u))) { return; }
    sites_decode_emit(b, s, cap, rm, j, best, bitcast<u32>(bs), region);
}

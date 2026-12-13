// First maximum of f32 fused class scores over `[batch, classes, sites]` tensor `CLS`.
struct ClassChoice { index: u32, score: f32 }

fn class_choice(cb: u32, pitch: u32, nc: u32, p_iou: f32, alpha: f32, has_iou: u32) -> ClassChoice {
    let first = f32(CLS[cb]);
    if (is_nan_f(first)) { return ClassChoice(0xffffffffu, 0.0); }
    if (has_iou != 0u && p_iou == 0.0) { return ClassChoice(0u, 0.0); }
    var factor = 1.0;
    if (has_iou != 0u && alpha != 0.5 && p_iou < 1.0) { factor = pow(p_iou, alpha); }
    var best = ClassChoice(0u, fuse_cls_iou_f(sigmoid_f(first), p_iou, factor, alpha, has_iou));
    for (var c = 1u; c < nc; c++) {
        let x = f32(CLS[cb + c * pitch]);
        if (!is_nan_f(x)) {
            let score = fuse_cls_iou_f(sigmoid_f(x), p_iou, factor, alpha, has_iou);
            if (score > best.score) { best = ClassChoice(c, score); }
        }
    }
    return best;
}

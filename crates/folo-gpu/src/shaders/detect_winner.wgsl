// First maximum of the actual f32 scores. The winning logit alone cannot identify it:
// adjacent inputs can tie or change order after the rounded sigmoid and quality fusion.
// Each entry point supplies its own class tensor CLS, in [batch, classes, sites] order.
struct ClassChoice {
    index: u32,
    score: f32,
}

fn class_choice(cb: u32, pitch: u32, nc: u32, p_iou: f32, alpha: f32, has_iou: u32) -> ClassChoice {
    let first = f32(CLS[cb]);
    // Ordinary single-label NMS seeds its maximum with class 0. A NaN there invalidates
    // the site, while subsequent NaNs cannot beat a finite score.
    if ((bitcast<u32>(first) & 0x7fffffffu) > 0x7f800000u) {
        return ClassChoice(0xffffffffu, 0.0);
    }
    if (has_iou != 0u && p_iou == 0.0) {
        return ClassChoice(0u, 0.0);
    }
    var factor = 1.0;
    if (has_iou != 0u && alpha != 0.5 && p_iou < 1.0) {
        factor = pow(p_iou, alpha);
    }
    var best = ClassChoice(0u, fuse_cls_iou_f(sigmoid_f(first), p_iou, factor, alpha, has_iou));
    for (var c = 1u; c < nc; c++) {
        let x = f32(CLS[cb + c * pitch]);
        if ((bitcast<u32>(x) & 0x7fffffffu) <= 0x7f800000u) {
            let score = fuse_cls_iou_f(sigmoid_f(x), p_iou, factor, alpha, has_iou);
            if (score > best.score) {
                best = ClassChoice(c, score);
            }
        }
    }
    return best;
}

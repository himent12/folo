//! Oriented boxes of one image.

use folo_api::OrientedBox;
use folo_data::Letterbox;
use folo_data::dataset::obb::unletterbox;
use folo_vision::boxes::Xyxy;
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::obb::{ObbDetection, ObbNmsConfig, ObbOutput, obb_nms};

/// The objects of the image, best first: the upright rectangle around each, cut at the edges of the image, and its
/// turned box.
pub(super) fn finish(
    out: &mut ObbOutput,
    letterbox: &Letterbox,
    nms: &NmsConfig,
) -> folo_vision::Result<(Vec<Detection>, Vec<OrientedBox>)> {
    let [w, h] = letterbox.orig.map(|v| v as f32);
    Ok(pick(out, nms)?
        .into_iter()
        .filter_map(|d| Some((d, unletterbox(&d.bbox, letterbox)?)))
        .map(|(d, b)| {
            let [x1, y1, x2, y2] = b.aabb();
            let bbox = Xyxy::new(x1.clamp(0.0, w), y1.clamp(0.0, h), x2.clamp(0.0, w), y2.clamp(0.0, h));
            let turned =
                OrientedBox { cx: b.cx, cy: b.cy, w: b.w, h: b.h, angle: b.angle, corners: b.corners() };
            (Detection { bbox, score: d.score, class: d.class }, turned)
        })
        .unzip())
}

/// The detections in pixels of the network's input. Drops other classes and low scores before NMS and before `max_det`
/// counts.
fn pick(out: &mut ObbOutput, nms: &NmsConfig) -> folo_vision::Result<Vec<ObbDetection>> {
    // Read as an NMS-free output without a limit, it gives the box of every anchor with its best class.
    let head = std::mem::replace(&mut out.mode, HeadMode::O2o);
    let every = ObbNmsConfig { conf: nms.min_conf(), max_det: usize::MAX, ..Default::default() };
    let mut found = out.detections(&every)?.pop().unwrap_or_default();
    found.retain(|d| {
        nms.score_passes(d.score, nms.conf_for_class(d.class))
            && nms.classes.as_ref().is_none_or(|only| only.contains(&d.class))
    });
    if head == HeadMode::O2o {
        found.truncate(nms.max_det);
        return Ok(found);
    }
    let (iou, max_det, agnostic) = (nms.iou, nms.max_det, nms.agnostic);
    Ok(obb_nms(&found, &ObbNmsConfig { conf: 0.0, iou, max_det, agnostic, ..Default::default() }))
}

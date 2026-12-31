//! From images to detections: the network input, and thresholds and NMS that keep each detection's anchor, so that
//! its mask or keypoints can be looked up.

use folo_core::Tensor;
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::Module;

use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::fusion::{BoxFusion, ScoreRule};
use crate::model::{Detector, DetectorOutput};
use crate::nms::{Detection, NmsConfig, batched_nms_with_kind, class_allowed};
use crate::predict::letterbox_on_host;

/// A detection in network-input pixels and the anchor that predicted it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Selected {
    pub detection: Detection,
    pub anchor: u32,
}

/// Rejects settings that move or re-score boxes after NMS, or that decay scores: a detection's extra outputs belong
/// to one anchor, so its box has to be that anchor's.
fn check(nms: &NmsConfig) -> Result<()> {
    config_error_if!(
        !(0.0..=1.0).contains(&nms.conf) || !(0.0..=1.0).contains(&nms.iou),
        "conf ({}) and iou ({}) must be in [0, 1]",
        nms.conf,
        nms.iou
    );
    if nms.fusion != BoxFusion::None || nms.score != ScoreRule::None || nms.nms_kind.is_soft() {
        return Err(Error::Unsupported(
            "segmentation and pose use plain or DIoU NMS: box fusion, score rules and soft NMS are for detection"
                .into(),
        ));
    }
    Ok(())
}

/// The detections of each image of a batch, best first.
pub(crate) fn select(out: &DetectorOutput, nms: &NmsConfig) -> Result<Vec<Vec<Selected>>> {
    check(nms)?;
    let nc = out.head.num_classes;
    let pick = |(boxes, scores): (Vec<_>, Vec<f32>)| {
        let passes = |c: usize, s: f32| {
            nms.score_passes(s, nms.conf_for_class(c as u32)) && class_allowed(nms, c as u32)
        };
        let mut found: Vec<Selected> = Vec::new();
        for (anchor, (row, &bbox)) in scores.chunks_exact(nc).zip(&boxes).enumerate() {
            let mut add = |c: usize| {
                if passes(c, row[c]) {
                    let detection = Detection { bbox, score: row[c], class: c as u32 };
                    found.push(Selected { detection, anchor: anchor as u32 });
                }
            };
            if nms.multi_label {
                (0..nc).for_each(add);
            } else {
                // The first of equal scores, and never a NaN.
                let best = |b: usize, c: usize| if row[c] > row[b] || row[b].is_nan() { c } else { b };
                add((1..nc).fold(0, best));
            }
        }
        if found.len() > nms.max_candidates {
            found.sort_by(|a, b| b.detection.score.total_cmp(&a.detection.score));
            found.truncate(nms.max_candidates);
        }
        let boxes: Vec<_> = found.iter().map(|s| s.detection.bbox).collect();
        let scores: Vec<_> = found.iter().map(|s| s.detection.score).collect();
        let classes: Vec<_> = found.iter().map(|s| s.detection.class).collect();
        let kept = batched_nms_with_kind(
            &boxes,
            &scores,
            &classes,
            nms.iou,
            nms.conf,
            nms.max_det,
            nms.agnostic,
            nms.nms_kind,
        );
        kept.into_iter().map(|(i, _)| found[i]).collect()
    };
    let decoded = out.decode_images(DetectorOutput::default_iou_alpha())?;
    Ok(decoded.into_iter().map(pick).collect())
}

/// Letterboxes images into one `imgsz` square batch on the model's device.
pub(crate) fn network_input(
    images: &[Image],
    imgsz: u32,
    det: &Detector,
) -> Result<(Tensor, Vec<Letterbox>)> {
    let stride = *det.strides().iter().max().expect("three strides");
    config_error_if!(
        imgsz == 0 || !imgsz.is_multiple_of(stride),
        "imgsz {imgsz} must be a positive multiple of {stride}"
    );
    config_error_if!(det.is_training(), "the model is in training mode: call eval() or fuse() first");
    config_error_if!(
        images.iter().any(|i| i.width == 0 || i.height == 0),
        "cannot predict on an image without pixels"
    );
    let boxes: Vec<_> = images
        .iter()
        .map(|i| Letterbox::compute(i.width, i.height, imgsz, imgsz, &LetterboxOptions::default()))
        .collect();
    let input = letterbox_on_host(images, &boxes)?.to_device(det.device())?.to_dtype(det.dtype())?;
    Ok((input, boxes))
}

/// A detection's box in the pixels of the original image, clipped to it.
pub(crate) fn to_image(d: &Detection, lb: &Letterbox) -> Detection {
    let [x1, y1, x2, y2] = lb.unmap_xyxy([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]);
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), ..*d }
}

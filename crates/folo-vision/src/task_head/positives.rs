//! The anchors that the detection loss assigned to objects, for losses that need more of the object than its box.

use folo_core::{DType, Tensor};
use folo_data::BBox;

use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::loss::{BatchAssignment, ImageTargets, LossConfig, LossOutput, detection_loss_for_distill};
use crate::model::DetectorOutput;

/// Foreground anchors in order of image, then anchor, each with the index of its object in the image.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Positives {
    pub image: Vec<u32>,
    pub anchor: Vec<u32>,
    pub object: Vec<u32>,
    num_anchors: usize,
}

impl Positives {
    /// Finds each assigned box among the image's targets. Of two objects with the same class and the same box, the
    /// first gets all their anchors: the assigner cannot tell them apart either.
    fn new(asg: &BatchAssignment, targets: &[ImageTargets]) -> Result<Self> {
        let object = |((&image, target), &label): ((&u32, &Xyxy), &u32)| {
            let t = &targets[image as usize];
            let i = t.boxes.iter().zip(&t.labels).position(|(b, &l)| l == label && b == target);
            i.map(|i| i as u32).ok_or_else(|| Error::Failed("an assigned box is not a target".into()))
        };
        Ok(Positives {
            object: asg.image.iter().zip(&asg.target).zip(&asg.label).map(object).collect::<Result<_>>()?,
            image: asg.image.clone(),
            anchor: asg.anchor.clone(),
            num_anchors: asg.num_anchors,
        })
    }

    pub fn len(&self) -> usize {
        self.anchor.len()
    }

    /// The rows `[P, D]` of these anchors in a per-anchor output `[B, D, A]`.
    pub fn gather(&self, raw: &Tensor) -> Result<Tensor> {
        gather_anchors(raw, &self.image, &self.anchor, self.num_anchors)
    }
}

/// The rows `[N, D]` of `[B, D, A]` at `(image, anchor)`.
pub(crate) fn gather_anchors(
    raw: &Tensor,
    image: &[u32],
    anchor: &[u32],
    num_anchors: usize,
) -> Result<Tensor> {
    let [b, d, a] = raw.dims()[..] else {
        return Err(Error::Failed(format!("per-anchor output has shape {}", raw.shape())));
    };
    config_error_if!(a != num_anchors, "per-anchor output has {a} anchors, the detection head {num_anchors}");
    let rows: Vec<i64> = image.iter().zip(anchor).map(|(&i, &n)| i as i64 * a as i64 + n as i64).collect();
    let rows = Tensor::from_vec(rows, [image.len()])?.to_device(raw.device())?;
    Ok(raw.transpose(1, 2)?.reshape([b * a, d])?.index_select(0, &rows)?)
}

/// The detection loss of `out`, and the anchors it assigned. `None` when an output is not finite, which also makes
/// the loss NaN.
pub(crate) fn detection_loss_with_positives(
    out: &DetectorOutput,
    mut targets: Vec<ImageTargets>,
    cfg: &LossConfig,
) -> Result<(LossOutput, Option<Positives>)> {
    let head = &out.head;
    // Signed DFL sides are trained on boxes grown by the margin, as in the detection trainer.
    let margin = head.anchors.dfl_margin as f32;
    if margin > 0.0 {
        for b in targets.iter_mut().flat_map(|t| &mut t.boxes) {
            *b = Xyxy::new(b.x1 - margin, b.y1 - margin, b.x2 + margin, b.y2 + margin);
        }
    }
    let cfg = LossConfig { reg_max: head.reg_max, ..*cfg };
    let (loss, asg) =
        detection_loss_for_distill(&head.box_raw, &head.cls_raw, &head.anchors, &targets, &cfg, true)?;
    let Some(asg) = asg else { return Ok((loss, None)) };
    let (b, a) = (head.batch(), head.num_anchors());
    let host = asg.as_host(b, a, head.num_classes, &targets, cfg.pseudo_ignore_below)?;
    let positives = Positives::new(&host, &targets)?;
    Ok((loss, Some(positives)))
}

/// Boxes normalised to a `width x height` input as detection targets.
pub(crate) fn image_targets(boxes: impl Iterator<Item = BBox>, width: f32, height: f32) -> ImageTargets {
    let (boxes, labels) = boxes.map(|b| (pixel_box(&b, width, height), b.class)).unzip();
    ImageTargets { boxes, labels, weights: None }
}

/// A normalised box in pixels.
pub(crate) fn pixel_box(b: &BBox, width: f32, height: f32) -> Xyxy {
    let [x1, y1, x2, y2] = b.xyxy();
    Xyxy::new(x1 * width, y1 * height, x2 * width, y2 * height)
}

/// Reads a floating tensor of any device as `f32`.
pub(crate) fn host_f32(t: &Tensor) -> Result<Vec<f32>> {
    let t = t.detach();
    let t = if t.dtype() == DType::F32 { t } else { t.to_dtype(DType::F32)? };
    Ok(t.to_vec::<f32>()?)
}

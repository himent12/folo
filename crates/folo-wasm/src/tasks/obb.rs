//! [`ObbDetector`]: objects in boxes that turn with them.

use std::mem::replace;

use folo_core::Tensor;
use folo_data::dataset::obb::unletterbox;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::boxes::Xyxy;
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::obb::{FoloObbModel, ObbBox, ObbDetection, ObbNmsConfig, ObbOutput, obb_nms};
use folo_vision::{Prediction, Timing};
use serde::Serialize;

use super::runtime::{NetInfo, Outputs, TaskNet, TaskRuntime};
use super::{TaskInfo, TaskOptions, TaskResult};
use crate::detector::{Instant, LoadOptions, err, ms};

/// A detected object in an oriented box. (JS: `FoloObbBox`.)
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OrientedBox {
    /// Class, score, and the upright rectangle around the box, cut at the edges of the image.
    #[serde(flatten)]
    pub detection: folo_api::ScoredBox,
    /// Centre, size and angle in image pixels and radians. The angle is in `[0, π/2)` and turns clockwise.
    #[serde(flatten)]
    pub bbox: ObbBox,
    /// `[x, y]` of the four corners in order around the box ([`ObbBox::corners`]). They can lie outside the image.
    pub corners: [[f32; 2]; 4],
}

/// What [`ObbDetector::predict`] returns.
pub type ObbResult = TaskResult<OrientedBox>;

/// A loaded oriented-box model.
pub struct ObbDetector(TaskRuntime<FoloObbModel>);

impl TaskNet for FoloObbModel {
    const TASK: &'static str = "obb";
    type Output = ObbOutput;

    fn read(file: &FoloFile) -> folo_vision::Result<Self> {
        let mut model = Self::from_file(file, Purpose::Inference)?;
        model.fuse()?;
        Ok(model)
    }

    fn describe(&self) -> NetInfo {
        NetInfo {
            arch: self.arch(),
            classes: self.classes().to_vec(),
            imgsz: self.imgsz(),
            ..Default::default()
        }
    }

    fn run(&self, input: &Tensor) -> folo_vision::Result<ObbOutput> {
        Ok(self.forward(input)?)
    }

    fn tensors(out: &mut ObbOutput) -> Vec<&mut Tensor> {
        out.o2o = None;
        vec![&mut out.main.box_raw, &mut out.main.cls_raw, &mut out.main.angle_raw]
    }
}

impl ObbDetector {
    /// Reads a `.folo` file with an oriented-box model and places it on the chosen backend. The precision is `f32` or
    /// `f16`.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        TaskRuntime::load(bytes, opts).await.map(Self)
    }

    /// Backend, model and class details.
    pub fn info(&self) -> &TaskInfo {
        &self.0.info
    }

    /// Finds objects and how they are turned in an RGBA image (`width * height * 4` bytes, alpha ignored).
    ///
    /// The defaults are those of [`ObbNmsConfig`]: `iou` is 0.45, and `conf_inclusive` is `true`.
    pub async fn predict(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: TaskOptions,
    ) -> Result<ObbResult, String> {
        let ObbNmsConfig { conf, iou, max_det, agnostic, .. } = ObbNmsConfig::default();
        let def = NmsConfig { conf, iou, max_det, agnostic, conf_inclusive: true, ..Default::default() };
        let nms = opts.nms(&self.info().classes, &def)?;
        let Outputs { net, letterbox, preprocess_ms, inference_ms } =
            self.0.run(rgba, width, height, opts.rect()).await?;
        let start = Instant::now();
        let (w, h) = (width as f32, height as f32);
        let (detections, boxes) = pick(net, &nms)
            .map_err(err)?
            .into_iter()
            .filter_map(|d| Some((d, unletterbox(&d.bbox, &letterbox)?)))
            .map(|(d, bbox)| {
                let [x1, y1, x2, y2] = bbox.aabb();
                let upright =
                    Xyxy::new(x1.clamp(0.0, w), y1.clamp(0.0, h), x2.clamp(0.0, w), y2.clamp(0.0, h));
                (Detection { bbox: upright, score: d.score, class: d.class }, bbox)
            })
            .unzip();
        let timing = Timing::new(preprocess_ms, inference_ms, ms(start));
        let found = Prediction { width, height, detections, timing };
        Ok(TaskResult::new(self.info(), found, boxes, |detection, bbox: ObbBox| OrientedBox {
            detection,
            bbox,
            corners: bbox.corners(),
        }))
    }
}

/// The detections of one image, best first, in pixels of the network's input. Drops other classes and low scores before
/// NMS and before `max_det` counts.
fn pick(mut out: ObbOutput, nms: &NmsConfig) -> folo_vision::Result<Vec<ObbDetection>> {
    // Read as an NMS-free output without a limit, it gives the box of every anchor with its best class.
    let head = replace(&mut out.mode, HeadMode::O2o);
    let every = ObbNmsConfig { conf: nms.min_conf(), max_det: usize::MAX, ..Default::default() };
    let mut found = out.detections(&every)?.pop().unwrap_or_default();
    found.retain(|d| {
        nms.score_passes(d.score, nms.conf_for_class(d.class))
            && nms.classes.as_ref().is_none_or(|only| only.contains(&d.class))
    });
    if head == HeadMode::O2m {
        let (iou, max_det, agnostic) = (nms.iou, nms.max_det, nms.agnostic);
        return Ok(obb_nms(
            &found,
            &ObbNmsConfig { conf: 0.0, iou, max_det, agnostic, ..Default::default() },
        ));
    }
    found.truncate(nms.max_det);
    Ok(found)
}

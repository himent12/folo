//! [`PoseEstimator`]: objects and their keypoints.

use folo_core::Tensor;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::nms::NmsConfig;
use folo_vision::pose::{FoloPoseModel, PoseOutput, TASK, postprocess};
use folo_vision::{Prediction, Timing};
use serde::Serialize;

use super::runtime::{NetInfo, Outputs, TaskNet, TaskRuntime, detector_tensors};
use super::{TaskInfo, TaskOptions, TaskResult};
use crate::detector::{Instant, LoadOptions, err, ms};

/// A detected object with its keypoints. (JS: `FoloPoseBox`.)
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PoseBox {
    /// Class, score and box.
    #[serde(flatten)]
    pub detection: folo_api::ScoredBox,
    /// `[x, y, visibility]` per keypoint, in image pixels and inside the image. The visibility is the probability that
    /// the point is there, seen or hidden, and 1 for models that do not predict it.
    pub keypoints: Vec<[f32; 3]>,
}

/// What [`PoseEstimator::predict`] returns.
pub type PoseResult = TaskResult<PoseBox>;

/// A loaded pose model.
pub struct PoseEstimator(TaskRuntime<FoloPoseModel>);

impl TaskNet for FoloPoseModel {
    const TASK: &'static str = TASK;
    type Output = PoseOutput;

    fn read(file: &FoloFile) -> folo_vision::Result<Self> {
        let mut model = Self::from_file(file, Purpose::Inference)?;
        if !model.is_fused() {
            model.fuse()?;
        }
        Ok(model)
    }

    fn describe(&self) -> NetInfo {
        NetInfo {
            arch: self.detector.arch(),
            classes: self.detector.classes().to_vec(),
            imgsz: self.detector.imgsz(),
            kpt_shape: Some(self.layout().kpt_shape),
            ..Default::default()
        }
    }

    fn run(&self, input: &Tensor) -> folo_vision::Result<PoseOutput> {
        self.forward(input)
    }

    fn tensors(out: &mut PoseOutput) -> Vec<&mut Tensor> {
        detector_tensors(&mut out.detect).chain([&mut out.kpt_raw]).collect()
    }
}

impl PoseEstimator {
    /// Reads a `.folo` file with a pose model and places it on the chosen backend. The precision is `f32` or `f16`.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        TaskRuntime::load(bytes, opts).await.map(Self)
    }

    /// Backend, model and class details.
    pub fn info(&self) -> &TaskInfo {
        &self.0.info
    }

    /// Finds objects and their keypoints in an RGBA image (`width * height * 4` bytes, alpha ignored).
    pub async fn predict(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: TaskOptions,
    ) -> Result<PoseResult, String> {
        let nms = opts.nms(&self.info().classes, &NmsConfig::default())?;
        let Outputs { net, letterbox, preprocess_ms, inference_ms } =
            self.0.run(rgba, width, height, opts.rect()).await?;
        let start = Instant::now();
        let found = postprocess(&net, self.0.model.layout(), &[letterbox], &nms).map_err(err)?;
        let (detections, keypoints) = found.into_iter().flatten().map(|d| (d.detection, d.keypoints)).unzip();
        let timing = Timing::new(preprocess_ms, inference_ms, ms(start));
        let found = Prediction { width, height, detections, timing };
        Ok(TaskResult::new(self.info(), found, keypoints, |detection, points: Vec<_>| PoseBox {
            detection,
            keypoints: points.into_iter().map(|k| [k.x, k.y, k.score]).collect(),
        }))
    }
}

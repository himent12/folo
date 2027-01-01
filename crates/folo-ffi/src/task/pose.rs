//! Pose models: boxes with keypoints.

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Result;
use folo_vision::nms::NmsConfig;
use folo_vision::pose::{self, PoseDetection, PoseOutput};
use serde_json::json;

use super::{About, BoxSettings, RESULT_BYTES, Source, TaskHandle, TaskNet};
use crate::error::FfiResult;
use crate::options::TaskOptions;
use crate::results::{BOX_BYTES, Json, write_box};
use crate::types::{FoloPoseModel, FoloPoseResult, HandleTable, alloc_pose_result};

/// Bytes reserved for the JSON of one keypoint.
const KEYPOINT_BYTES: usize = 32;

pub(crate) type PoseHandle = TaskHandle<pose::FoloPoseModel>;
pub(crate) static POSE_MODELS: HandleTable<PoseHandle, FoloPoseModel> = HandleTable::new("pose model");

impl TaskNet for pose::FoloPoseModel {
    const TASK: &'static str = pose::TASK;
    type Output = PoseOutput;
    type Found = PoseDetection;
    type Settings = NmsConfig;

    fn read(file: &FoloFile) -> Result<Self> {
        Self::from_file(file, Purpose::Inference)
    }

    fn fuse(&mut self) -> Result<()> {
        pose::FoloPoseModel::fuse(self)
    }

    fn about(&self) -> Result<About> {
        Ok(About::on_detector(&self.detector, Self::TASK))
    }

    fn is_fused(&self) -> bool {
        self.detector.is_fused()
    }

    fn forward(&self, input: &Tensor) -> Result<PoseOutput> {
        pose::FoloPoseModel::forward(self, input)
    }

    fn finish(&self, out: PoseOutput, lb: Letterbox, nms: &NmsConfig) -> Result<Vec<Vec<PoseDetection>>> {
        pose::postprocess(&out, self.layout(), &[lb], nms)
    }
}

pub(crate) fn pose_info_json(handle: &PoseHandle) -> FfiResult<String> {
    handle.info_json(|m| json!(m.layout()))
}

/// Predicts one image. A keypoint of the result JSON is `[x, y, conf]`.
pub(crate) fn predict_pose(
    handle: &PoseHandle,
    source: Source<'_>,
    opts: &TaskOptions,
) -> FfiResult<*mut FoloPoseResult> {
    let nms = opts.pose()?;
    handle.predict(source, opts.call(), &nms, |model, found| {
        let ([width, height], objects) = (found.size, &found.objects);
        let kpt_count = model.layout().num_keypoints();
        let object_bytes = BOX_BYTES + kpt_count * KEYPOINT_BYTES;
        let mut out = Json::with_capacity(RESULT_BYTES + objects.len() * object_bytes);
        out.field("{\"image\":", &json!({ "width": width, "height": height }))?;
        out.text(",\"boxes\":[");
        out.list(objects, |out, d| {
            write_box(out, &d.detection, &handle.about.classes)?;
            out.text(",\"keypoints\":[");
            out.list(&d.keypoints, |out, k| out.field("", &[k.x, k.y, k.score]))?;
            out.text("]}");
            Ok(())
        })?;
        out.field("],\"kpt_count\":", &kpt_count)?;
        let json = handle.close(out, &found.timing, &BoxSettings::new(found.input, &nms, None))?;
        Ok(alloc_pose_result(found.size, objects, kpt_count, found.timing, json))
    })
}

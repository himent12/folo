//! Pose models: boxes with keypoints.

use folo_data::Letterbox;
use folo_vision::Result;
use folo_vision::nms::NmsConfig;
use folo_vision::pose::{self, PoseDetection, PoseOutput};
use serde_json::json;

use super::{About, BoxSettings, Source, TaskHandle, TaskNet, begin_json, task_net_io};
use crate::error::FfiResult;
use crate::options::TaskOptions;
use crate::results::{BOX_BYTES, write_box};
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
    task_net_io!(is_fused: |s| s.detector.is_fused(), forward: forward);

    fn about(&self) -> Result<About> {
        Ok(About::on_detector(&self.detector, Self::TASK))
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
        let objects = &found.objects;
        let kpt_count = model.layout().num_keypoints();
        let mut out = begin_json(found.size, objects.len() * (BOX_BYTES + kpt_count * KEYPOINT_BYTES))?;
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

//! Pose estimation: boxes with keypoints (`folo_vision::pose`).

use std::path::Path;

use folo_core::rng::Rng;
use folo_data::Image;
use folo_data::dataset::pose::{KeypointLayout, LoadedPose, open_pose};
use folo_data::synthetic::stick::STICK_LIMBS;
use folo_nn::io::{CustomMetadata, FoloFile, Purpose};
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::pose::{FoloPoseModel, PoseDetection, PoseReport, TASK};
use folo_vision::{Detector, InputSize, NmsConfig};
use serde_json::{Value, json};

use super::heads::{self, HeadTask, Names, measured};
use super::{Evaluation, FindTask, Measured, Task, draw};
use crate::cli::TrainArgs;
use crate::draw::annotate;
use crate::output::{CliError, Out};

/// The bones between COCO's 17 keypoints of a person.
const COCO_LIMBS: [[usize; 2]; 19] = [
    [15, 13],
    [13, 11],
    [16, 14],
    [14, 12],
    [11, 12],
    [5, 11],
    [6, 12],
    [5, 6],
    [5, 7],
    [6, 8],
    [7, 9],
    [8, 10],
    [1, 2],
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
];

/// Keypoints that are less likely to be there are not drawn.
const DRAWN_SCORE: f32 = 0.5;

pub(super) struct Pose;

impl Task for Pose {
    const NAME: &'static str = TASK;
    type Model = FoloPoseModel;

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<Self::Model> {
        FoloPoseModel::from_file(file, purpose)
    }

    fn fuse(model: &mut Self::Model) -> folo_vision::Result<()> {
        model.fuse()
    }

    fn evaluate(model: &Self::Model, on: &Evaluation<'_>) -> Result<Measured, CliError> {
        heads::evaluate::<Self>(model, on)
    }

    fn to_onnx(
        model: &Self::Model,
        opts: &OnnxOptions,
        axes: DynamicAxes,
    ) -> folo_vision::Result<OnnxExport> {
        model.to_onnx_with_axes(opts, axes)
    }
}

impl FindTask for Pose {
    type Found = PoseDetection;

    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
        heads::train::<Self>(args, out)
    }

    fn predict(
        model: &Self::Model,
        images: &[Image],
        size: InputSize,
        nms: &NmsConfig,
    ) -> folo_vision::Result<Vec<Vec<PoseDetection>>> {
        model.predict(images, size, nms)
    }

    fn label(found: &PoseDetection) -> (u32, f32) {
        (found.detection.class, found.detection.score)
    }

    fn place(found: &PoseDetection) -> Value {
        let b = found.detection.bbox;
        let keypoints: Vec<_> = found.keypoints.iter().map(|k| [k.x, k.y, k.score]).collect();
        json!({ "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "keypoints": keypoints })
    }

    fn draw(model: &Self::Model, canvas: &mut Image, found: &[PoseDetection]) {
        annotate(canvas, &found.iter().map(|f| f.detection).collect::<Vec<_>>());
        let limbs = limbs(model.layout().num_keypoints());
        for f in found.iter().rev() {
            let shown = f.keypoints.iter().map(|k| (k.score >= DRAWN_SCORE).then_some([k.x, k.y]));
            draw::skeleton(canvas, &shown.collect::<Vec<_>>(), limbs);
        }
    }
}

impl HeadTask for Pose {
    fn open(path: &Path) -> folo_data::Result<LoadedPose> {
        open_pose(path)
    }

    fn attach(
        detector: Detector,
        layout: &KeypointLayout,
        _: Option<&FoloPoseModel>,
        rng: &mut Rng,
    ) -> folo_vision::Result<FoloPoseModel> {
        FoloPoseModel::from_detector(detector, layout.clone(), rng)
    }

    fn redefines(source: &FoloPoseModel, model: &FoloPoseModel, name: &str) -> bool {
        let (a, b) = (source.layout(), model.layout());
        let order = matches!((&a.flip_idx, &b.flip_idx), (Some(a), Some(b)) if a != b);
        (a.kpt_shape != b.kpt_shape || order) && name.starts_with("kpt.") && name.contains(".out.")
    }

    fn metadata(model: &FoloPoseModel) -> folo_vision::Result<CustomMetadata> {
        model.metadata()
    }

    fn measured(report: PoseReport) -> Measured {
        const NAMES: Names =
            Names { key: "keypoints", fitness: "keypoints.map50_95", columns: ["OKS mAP50", "OKS mAP50-95"] };
        measured(&NAMES, &report.boxes, &report.keypoints, &report.unreadable)
    }
}

/// The limbs to draw. A dataset does not say which keypoints belong together, so this goes by their number: 17 are
/// taken for COCO's person, and 13 for the figures of `folo_data`'s synthetic datasets.
fn limbs(keypoints: usize) -> &'static [[usize; 2]] {
    match keypoints {
        17 => &COCO_LIMBS,
        13 => &STICK_LIMBS,
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limbs_join_keypoints_of_the_layout() {
        for n in 1..=20 {
            assert!(limbs(n).iter().flatten().all(|&k| k < n), "{n}");
        }
        assert!(!limbs(17).is_empty() && !limbs(13).is_empty() && limbs(5).is_empty());
    }
}

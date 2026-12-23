//! Inference preset profiling helpers shared by `RealStore` and `MockStore`.

use folo_api::{Head, InferenceProfileReport, InferenceProfileRequest, InferenceTask, Model, ModelSource};
use folo_data::Image;
use folo_vision::Predictor;
use folo_vision::model::HeadMode;
use folo_vision::preset::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ProfileConfig, is_coco_classes, profile_predictor,
};

use crate::engine::engine_error;
use crate::error::Result;
use crate::store::check_profile_request;

/// Runs [`profile_predictor`] for a store model using an [`InferenceProfileRequest`].
pub fn profile_predictor_for_api(
    predictor: &mut Predictor,
    model_id: &str,
    probe: Option<&Image>,
    req: &InferenceProfileRequest,
) -> Result<InferenceProfileReport> {
    check_profile_request(req)?;
    let cfg = ProfileConfig {
        budget_ms: req.budget_ms,
        override_preset: req.override_preset,
        task: req.task.unwrap_or(InferenceTask::Predict),
        overrides: PresetOverrides {
            imgsz: req.imgsz,
            rect: req.rect,
            conf: req.conf,
            max_det: req.max_det.map(|m| m as usize),
            multi_view: MultiViewMode::SinglePass,
            ..PresetOverrides::default()
        },
        warmup: req.warmup.map(|w| w as usize),
        repeats: req.repeats.map(|r| r as usize),
        model_id: Some(model_id.to_string()),
        device_label: None,
    };
    profile_predictor(predictor, probe.map(std::slice::from_ref), &cfg).map_err(engine_error)
}

/// Builds a [`CheckpointProfile`] from a [`Model`] record and exact architecture name (used by `MockStore`).
pub fn checkpoint_profile_for_model(model: &Model, arch_name: &str) -> CheckpointProfile {
    let is_v2 = arch_name.starts_with("folo2-");
    let scale = arch_name.rsplit_once('-').map_or("n", |(_, s)| s);
    let has_o2o = model.head == Head::O2o;
    let is_coco = is_coco_classes(&model.classes);
    CheckpointProfile {
        arch: arch_name.to_string(),
        family: if is_v2 { "folo2" } else { "folo" }.into(),
        scale: scale.to_string(),
        default_head: if has_o2o { HeadMode::O2o } else { HeadMode::O2m },
        has_o2o,
        has_iou_head: is_v2,
        reg_max: 16,
        in_channels: 3,
        strides: [8, 16, 32],
        imgsz: model.imgsz,
        is_coco_classes: is_coco,
        coco_fit: is_coco && model.source == Some(ModelSource::Published),
        is_int8: false,
    }
}

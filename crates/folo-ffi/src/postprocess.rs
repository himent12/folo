//! Box selection for a detector that another runtime ran, such as an exported ONNX model.
//!
//! Such a graph gives finished boxes and scores. The distribution behind each side of a box, which the presets weigh boxes
//! and scores with, stays inside it. So every box counts as equally sure for its stride, and dfl-loop takes the place of
//! dfl-rank.

use std::time::Instant;

use folo_api::{InferencePreset, InferenceTask};
use folo_vision::decode::side_precision;
use folo_vision::eval::validate_per_class_conf;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{DflInputs, NmsConfig, non_max_suppression_rows_with_inputs};
use folo_vision::preset::{
    CheckpointProfile, CheckpointTier, PresetOverrides, ResolvedInference, is_coco_classes, resolve_inference,
};
use folo_vision::{Prediction, Timing};

use crate::error::{FfiError, FfiResult, ensure_ffi, validate_imgsz};
use crate::options::{PostprocessModel, PostprocessOptions};
use crate::results::{Metadata, MetadataJson, prediction_json};
use crate::types::{FoloPrediction, alloc_prediction};

/// How many places a head with this stride has on the canvas.
fn places([width, height]: [u32; 2], stride: u32) -> usize {
    width.div_ceil(stride) as usize * height.div_ceil(stride) as usize
}

/// The stride of every row, in the order of a FOLO head: stride by stride, each from the top left.
fn row_strides(canvas: [u32; 2], strides: &[u32]) -> Vec<f32> {
    strides.iter().flat_map(|&stride| std::iter::repeat_n(stride as f32, places(canvas, stride))).collect()
}

fn profile(model: &PostprocessModel, imgsz: u32) -> FfiResult<CheckpointProfile> {
    let Some(reg_max) = model.reg_max else {
        return Err(FfiError::invalid_config("model_json needs `reg_max`"));
    };
    ensure_ffi! {
        !model.classes.is_empty() => FfiError::invalid_config("model_json needs the names of the `classes`");
        !model.strides.is_empty() && model.strides.iter().all(|s| (1..=8192).contains(s)) =>
            FfiError::invalid_config(format!("model_json needs `strides` in 1..=8192, got {:?}", model.strides));
    }
    let arch = model.arch.clone().unwrap_or_default();
    let (family, scale) = arch.split_once('-').unwrap_or((&arch, ""));
    Ok(CheckpointProfile {
        family: family.into(),
        scale: scale.into(),
        default_head: HeadMode::O2m,
        has_o2o: false,
        has_iou_head: model.iou_head,
        reg_max,
        in_channels: model.in_channels.unwrap_or(3),
        // Another number of strides must not pass for those of a COCO model.
        strides: model.strides.as_slice().try_into().unwrap_or([0; 3]),
        imgsz,
        is_coco_classes: is_coco_classes(&model.classes),
        coco_fit: model.coco_fit,
        is_int8: false,
        arch,
    })
}

/// The settings of the preset for this model, without what needs the box distribution.
fn resolve(profile: &CheckpointProfile, opts: &PostprocessOptions) -> FfiResult<ResolvedInference> {
    ensure_ffi! {
        opts.preset != Some(InferencePreset::Accurate) => FfiError::invalid_config(
            "preset `accurate` needs the picture and the box distribution: use fast or balanced");
        opts.fusion != Some(BoxFusion::Dfl) =>
            FfiError::invalid_config("fusion `dfl` needs the box distribution: use none, vote, sebf or w2");
        !matches!(opts.score, Some(ScoreRule::DflRank | ScoreRule::DflConsensus)) => FfiError::invalid_config(
            "scores `dfl-rank` and `dfl-consensus` need the box distribution: use dfl-loop or none");
    }
    let ov = PresetOverrides {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        multi_label: opts.multi_label,
        fusion: opts.fusion,
        fusion_iou: opts.fusion_iou,
        score: opts.score,
        ..PresetOverrides::default()
    };
    let preset = opts.preset.unwrap_or(InferencePreset::Balanced);
    let task = opts.task.unwrap_or(InferenceTask::Predict);
    let mut resolved = resolve_inference(profile, Some(preset), task, &ov).map_err(FfiError::from_vision)?;
    if preset == InferencePreset::Balanced && resolved.tier != CheckpointTier::NonStandard {
        // These say how to ask for dfl-rank, which does not work here.
        resolved.notes.retain(|note| !note.contains("dfl-rank"));
        if resolved.score == ScoreRule::DflRank {
            resolved.score = ScoreRule::DflLoop;
        }
        let scores = match resolved.tier {
            _ if opts.score.is_some() => "",
            CheckpointTier::CocoO2m => ": dfl-loop takes the place of dfl-rank",
            CheckpointTier::IouHeadO2m => ": the scores of the model's iou_head stay as they are",
            _ if profile.coco_mismatches().is_empty() => {
                ": scores stay as they are, because this model has the 80 COCO classes but is not marked as fitted to COCO (if it was trained on COCO, `folo weights tables FILE -o OUT --coco-fit` marks a copy of its weights to export)"
            }
            _ => ": scores stay as they are, because this model is not fitted to COCO",
        };
        resolved.notes.insert(0, format!("balanced ran without the box distribution{scores}"));
    }
    Ok(resolved)
}

/// Chooses the boxes of one picture from `rows` of `x1, y1, x2, y2` and a score for every class.
pub(crate) fn postprocess(
    rows: &[f32],
    width: u32,
    height: u32,
    model: &PostprocessModel,
    opts: &PostprocessOptions,
) -> FfiResult<*mut FoloPrediction> {
    let started = Instant::now();
    validate_imgsz(width, "width")?;
    validate_imgsz(height, "height")?;
    let profile = profile(model, width.max(height))?;
    let mut resolved = resolve(&profile, opts)?;
    resolved.rect = width != height;
    let per_class_conf = opts.per_class_conf.clone().filter(|map| !map.is_empty());
    if let Some(map) = &per_class_conf {
        validate_per_class_conf(map).map_err(FfiError::from_vision)?;
    }

    let num_classes = model.classes.len();
    // Before anything is allocated for these rows: the strides are the caller's. NMS numbers them with 32 bits.
    let count = model
        .strides
        .iter()
        .try_fold(0, |sum: usize, &s| sum.checked_add(places([width, height], s)))
        .filter(|&n| n <= u32::MAX as usize);
    ensure_ffi!(
        count.and_then(|n| n.checked_mul(4 + num_classes)) == Some(rows.len()),
        FfiError::invalid_config(format!(
            "rows_len is {}, but a {width}x{height} canvas with strides {:?} has {} rows of 4 + {num_classes} numbers",
            rows.len(),
            model.strides,
            count.map_or("too many".into(), |n| n.to_string()),
        )),
    );
    let strides = row_strides([width, height], &model.strides);
    let precision: Vec<_> = strides.iter().map(|&s| [side_precision(0.0, 0.0, s); 4]).collect();
    let dfl = DflInputs { precision: Some(&precision), strides: Some(&strides), ..DflInputs::default() };
    let nms = NmsConfig { per_class_conf, conf_inclusive: opts.conf_inclusive, ..resolved.nms_config() };
    let detections = non_max_suppression_rows_with_inputs(rows, dfl, num_classes, &nms);

    let timing = Timing::new(0.0, 0.0, started.elapsed().as_secs_f64() * 1e3);
    let pred = Prediction { width, height, detections, timing };
    let metadata = MetadataJson::new(&Metadata {
        device: "cpu".into(),
        precision: "f32",
        effective: resolved.to_api(),
        iou_rank_blend: None,
    })?;
    let json = prediction_json(&pred, &model.classes, &metadata)?;
    Ok(alloc_prediction(&pred, json))
}

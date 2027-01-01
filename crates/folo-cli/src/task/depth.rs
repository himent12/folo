//! Monocular depth: how far away each pixel is (`folo_vision::depth`).

mod train;

use std::path::Path;

use folo_api::json;
use folo_data::dataset::depth::{
    DepthFiles, DepthMap, DepthUnits, LoadedDepth, encode_depth, open_depth_splits,
};
use folo_data::{Image, Split};
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::InputSize;
use folo_vision::depth::{
    Colormap, DepthEvalConfig, DepthRange, DepthReport, FoloDepthModel, TASK, colorize,
};
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use serde_json::{Value, json};

use super::{Evaluation, MapTask, Measured, Task, setup};
use crate::bench::{rt_err, usage_err};
use crate::cli::{PredictArgs, TrainArgs, bounds};
use crate::engine::{engine_error, open_path};
use crate::infer::invalid_config;
use crate::output::{CliError, Out};

pub(super) struct Depth;

impl Task for Depth {
    const NAME: &'static str = TASK;
    const FLAGS: &'static [&'static str] = &["depth_scale", "median_scaling", "save_maps"];
    const TRAIN_FLAGS: &'static [&'static str] = &["min_depth", "max_depth", "depth_scale"];
    const DECODES: bool = false;
    type Model = FoloDepthModel;

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<FoloDepthModel> {
        FoloDepthModel::from_file(file, purpose)
    }

    fn fuse(model: &mut FoloDepthModel) -> folo_vision::Result<()> {
        model.fuse()
    }

    fn evaluate(model: &FoloDepthModel, on: &Evaluation<'_>) -> Result<Measured, CliError> {
        let data = open("val", on.data, on.depth_scale, &[on.split.into()])?;
        let files = setup::pick(on, [&data.train, &data.val, &data.test], &data.report, |split| {
            split.entries().len()
        })?;
        let normalized = normalized_maps(files, on.depth_scale)?;
        let scale = units("val", on.depth_scale)?.depth_scale;
        let cfg = DepthEvalConfig { range: model.range(), median_scaling: on.median_scaling };
        let report = model.validate(files, on.imgsz, on.batch, &cfg).map_err(|e| {
            let unusable = matches!(e, folo_vision::Error::Dataset(_));
            let e = engine_error("val", e);
            if !unusable {
                return e;
            }
            e.hint("if the 16-bit maps are not in millimetres, pass their steps per metre with --depth-scale")
        })?;
        // One such depth makes every metric NaN.
        if !report.metrics.abs_rel.is_finite() {
            return Err(not_finite(model));
        }
        let mut all = measured(&report, files, &cfg, scale);
        all.warnings.splice(..0, data.report.left_out_warning().into_iter().chain(normalized));
        all.metrics["skipped_images"] = json!(data.report.left_out() + report.unreadable.len());
        Ok(all)
    }

    fn to_onnx(
        model: &FoloDepthModel,
        opts: &OnnxOptions,
        axes: DynamicAxes,
    ) -> folo_vision::Result<OnnxExport> {
        model.to_onnx_with_axes(opts, axes)
    }
}

impl MapTask for Depth {
    type Map = DepthMap;

    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
        train::train(args, out)
    }

    /// A depth above 65,535 steps does not fit into a 16-bit PNG. The model never predicts more than its `max_depth`.
    fn check_files(model: &FoloDepthModel, args: &PredictArgs) -> Result<(), CliError> {
        let (scale, max) = (units("predict", args.depth_scale)?.depth_scale, model.range().max_depth);
        if (max * scale).round() <= f32::from(u16::MAX) {
            return Ok(());
        }
        let most = f32::from(u16::MAX) / max;
        let most = if most >= 1.0 { most.floor() } else { most };
        Err(usage_err(format!(
            "--save-maps cannot write depths up to {max}, the largest of this model, with {scale} steps per unit: a \
             16-bit PNG has {} steps",
            u16::MAX
        ))
        .hint(format!("pass --depth-scale {most} or less")))
    }

    fn predict(
        model: &FoloDepthModel,
        images: &[Image],
        size: InputSize,
    ) -> folo_vision::Result<Vec<DepthMap>> {
        model.predict(images, size)
    }

    fn check_map(model: &FoloDepthModel, map: &DepthMap) -> Result<(), CliError> {
        if map.data.iter().all(|d| d.is_finite()) { Ok(()) } else { Err(not_finite(model)) }
    }

    fn summary(map: &DepthMap) -> (Value, String) {
        let depths = || map.data.iter().copied();
        let (min, max) = (depths().fold(f32::INFINITY, f32::min), depths().fold(0.0, f32::max));
        let mean = depths().map(f64::from).sum::<f64>() / map.data.len().max(1) as f64;
        (json!({ "min": min, "mean": mean, "max": max }), format!("{min:.2} to {max:.2}, mean {mean:.2}"))
    }

    fn picture(map: &DepthMap) -> Image {
        colorize(map, Colormap::Turbo, None)
    }

    fn encode(map: &DepthMap, args: &PredictArgs) -> Result<Vec<u8>, CliError> {
        let scale = units("predict", args.depth_scale)?.depth_scale;
        encode_depth(map, scale).map_err(|e| engine_error("predict", e.into()))
    }

    fn report_files(args: &PredictArgs, record: &mut Value) {
        record["depth_scale"] = json!(args.depth_scale.unwrap_or(DepthUnits::default().depth_scale));
    }
}

/// The error of a model whose depths are no answer.
fn not_finite(model: &FoloDepthModel) -> CliError {
    let message = "the depths of the model are not finite numbers: its weights are damaged, or too large for";
    rt_err("internal", format!("{message} {}", model.dtype()))
}

/// The depth dataset of `--data` with only these splits filled.
fn open(
    command: &str,
    data: &str,
    depth_scale: Option<f32>,
    splits: &[Split],
) -> Result<LoadedDepth, CliError> {
    let (units, path, split) = (units(command, depth_scale)?, Path::new(data), splits[0]);
    let accepted = format!(
        "a folder with pictures in images/{split} and a PNG of the same name for each in depths/{split}"
    );
    open_path(path, data, &accepted, || open_depth_splits(path, &units, splits))
}

/// Says how many maps of `files` have 8 bits, if any do. They are depths from 0 to 1, so a `--depth-scale` is refused.
fn normalized_maps(files: &DepthFiles, depth_scale: Option<f32>) -> Result<Option<String>, CliError> {
    let coarse = || files.entries().iter().filter(|e| e.normalized);
    let Some(first) = coarse().next() else { return Ok(None) };
    let first = json::path(&first.depth);
    if depth_scale.is_some() {
        return Err(usage_err(format!("a depth scale is for 16-bit depth maps, and {first} has 8 bits"))
            .hint(
                "leave out --depth-scale, or --set depth_scale in `folo train`, to read 8-bit maps as depths from \
                 0 to 1, or save the distances with 16 bits",
            ));
    }
    Ok(Some(format!(
        "{} of {} depth maps have 8 bits and are read as depths from 0 to 1; the first: {first}",
        coarse().count(),
        files.entries().len()
    )))
}

/// The scores of a model on `files`, whose 16-bit maps have `scale` steps per unit, in the order of the records.
fn measured(report: &DepthReport, files: &DepthFiles, cfg: &DepthEvalConfig, scale: f32) -> Measured {
    let (m, &DepthEvalConfig { range, median_scaling }) = (report.metrics, cfg);
    let DepthRange { min_depth, max_depth } = range;
    // A set of 8-bit maps has no scale.
    let depth_scale = files.entries().iter().any(|e| !e.normalized).then_some(scale);
    let mut notes = vec![format!(
        "{:.1}% of the measured pixels count: those from {min_depth} to {max_depth}, the range of the model",
        100.0 * report.in_range_share
    )];
    if report.skipped > 0 {
        notes.push(format!("{} more images have no measured depth in that range", report.skipped));
    }
    if let Some(scale) = depth_scale {
        notes.push(format!("16-bit depth maps read with {scale} steps per unit (--depth-scale)"));
    }
    if median_scaling {
        notes.push("each prediction scaled to the median of its measured depths (--median-scaling)".into());
    }
    let unreadable = report.unreadable.first().map(|first| {
        let n = report.unreadable.len();
        format!("{n} image(s) could not be read and are left out: {}", first.reason)
    });
    Measured {
        images: report.images as u64,
        objects: None,
        metrics: json!({
            "images_without_depth": report.skipped,
            "abs_rel": m.abs_rel, "sq_rel": m.sq_rel, "rmse": m.rmse, "rmse_log": m.rmse_log,
            "silog": m.silog, "delta1": m.delta1, "delta2": m.delta2, "delta3": m.delta3,
            "min_depth": min_depth, "max_depth": max_depth, "in_range_share": report.in_range_share,
            "depth_scale": depth_scale, "median_scaling": median_scaling,
        }),
        fitness: ("delta1", m.delta1),
        columns: vec!["AbsRel", "SqRel", "RMSE", "RMSElog", "SILog", "<1.25", "<1.25^2", "<1.25^3"],
        overall: [m.abs_rel, m.sq_rel, m.rmse, m.rmse_log, m.silog, m.delta1, m.delta2, m.delta3]
            .map(|v| v as f32)
            .to_vec(),
        per_class: Vec::new(),
        notes,
        warnings: unreadable.into_iter().collect(),
    }
}

/// How to read and write 16-bit maps with this `--depth-scale`.
fn units(command: &str, depth_scale: Option<f32>) -> Result<DepthUnits, CliError> {
    let default = DepthUnits::default();
    let depth_scale = depth_scale.unwrap_or(default.depth_scale);
    if !bounds::POSITIVE_FLOAT.contains_f64(f64::from(depth_scale)) {
        return Err(invalid_config(command, format!("--depth-scale must be above 0, got {depth_scale}")));
    }
    Ok(DepthUnits { depth_scale, ..default })
}

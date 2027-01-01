//! `folo val` and `export` of a file of any [`Task`], and how `predict` loads it.

use std::time::Instant;

use folo_api::json;
use folo_core::Device;
use folo_nn::Module;
use folo_nn::io::{FileMetadata, Purpose};
use folo_vision::export::onnx::{OnnxOptions, graph_size};
use folo_vision::{NmsConfig, Precision};
use serde_json::{Value, json};

use super::{Evaluation, Measured, Task, TaskFile, check_flags};
use crate::bench::usage_err;
use crate::cli::{ExportArgs, ExportFormatArg, InferRuntimeArgs, PrecisionArg, SplitArg, ValArgs, bounds};
use crate::engine::engine_error;
use crate::infer::{
    ExportSource, ExportTarget, check_infer_args, check_infer_imgsz_usage, class_name, fused_source_error,
    place,
};
use crate::output::{CliError, Out};
use crate::output_file::{OutputFile, write_folo_to_output};

const VAL_FLAGS: [&str; 9] =
    ["model", "data", "split", "batch", "imgsz", "device", "half", "precision", "tensor_cores"];

/// Loads the model, fused, where and how the flags ask for.
pub(super) fn load<T: Task>(
    command: &str,
    file: &TaskFile,
    rt: &InferRuntimeArgs,
) -> Result<(T::Model, Device, Precision), CliError> {
    if rt.precision == Some(PrecisionArg::Int8) {
        return Err(usage_err(format!("--precision int8 is for detectors, not for {} models", T::NAME))
            .hint("leave it out for f32, or pass --half for f16 on a GPU"));
    }
    let (device, precision) = place(command, rt)?;
    let mut model = open::<T>(file, true).map_err(|e| engine_error(command, e))?;
    let nn = |e: folo_nn::Error| engine_error(command, e.into());
    model.to_dtype(precision.dtype()).map_err(nn)?;
    model.to_device(device).map_err(nn)?;
    Ok((model, device, precision))
}

/// Loads the model on the CPU in `f32`.
fn open<T: Task>(file: &TaskFile, fused: bool) -> folo_vision::Result<T::Model> {
    let mut model = T::load(&file.file, Purpose::Inference)?;
    if fused && !file.meta().fused {
        T::fuse(&mut model)?;
    }
    Ok(model)
}

pub(super) fn val<T: Task>(file: &TaskFile, args: &ValArgs, out: Out) -> Result<(), CliError> {
    check_flags("val", T::NAME, &args.explicit, &[&VAL_FLAGS[..], T::FLAGS].concat())?;
    let nms = NmsConfig::val();
    check_infer_args(
        "val",
        nms.conf,
        nms.iou,
        args.max_det,
        args.imgsz,
        bounds::VAL_IMGSZ,
        Some(args.batch),
    )?;
    let (model, device, precision) = load::<T>("val", file, &args.runtime)?;
    let imgsz = args.imgsz.unwrap_or(file.imgsz());
    let started = Instant::now();
    let on = Evaluation {
        data: &args.data,
        split: args.split,
        imgsz,
        batch: args.batch as usize,
        depth_scale: args.depth_scale,
        median_scaling: args.median_scaling,
    };
    let Measured { images, objects, mut metrics, columns, overall, per_class, notes, warnings, .. } =
        T::evaluate(&model, &on)?;
    let seconds = started.elapsed().as_secs_f64();
    let split = match args.split {
        SplitArg::Train => "train",
        SplitArg::Val => "val",
        SplitArg::Test => "test",
    };
    for warning in warnings {
        out.human(format!("warning: {warning}"));
    }
    let classes = file.classes();
    let mut record = json!({
        "task": T::NAME, "model": json::path(&args.model), "data": json::path(&args.data), "split": split,
        "imgsz": imgsz, "images": images,
    });
    if let Some(objects) = objects {
        record["boxes"] = json!(objects);
    }
    name_classes(&mut metrics, &classes);
    for (key, value) in metrics.as_object_mut().into_iter().flatten() {
        record[key] = value.take();
    }
    record["device"] = json!(device.to_string());
    record["dtype"] = json!(precision.as_str());
    record["seconds"] = json!(seconds);
    out.record(&record);

    let objects = objects.map_or(String::new(), |n| format!(", {n} objects"));
    out.human(format!(
        "{} on {split} ({images} images{objects}) at {imgsz}px on {device} ({}) in {seconds:.1}s",
        json::path(&args.model),
        precision.as_str(),
    ));
    let number = |v: &f32| if v.is_nan() { "-".into() } else { format!("{v:.3}") };
    let numbers = |values: &[f32]| values.iter().map(number).collect::<Vec<_>>();
    let line = |label: &str, cells: &[String]| {
        let cells = cells.iter().zip(&columns).zip(&overall);
        let cells =
            cells.map(|((c, name), v)| format!("  {c:>w$}", w = name.len().max(format!("{v:.3}").len())));
        out.human(format!("  {label:<16}{}", cells.collect::<String>()));
    };
    line(
        if classes.is_empty() { "" } else { "class" },
        &columns.iter().map(ToString::to_string).collect::<Vec<_>>(),
    );
    line("all", &numbers(&overall));
    for (class, values) in &per_class {
        line(&class_name(&classes, *class), &numbers(values));
    }
    notes.iter().for_each(|note| out.human(format!("  {note}")));
    Ok(())
}

/// Adds the class names wherever the metrics have a class id.
fn name_classes(metrics: &mut Value, classes: &[String]) {
    for (id, name) in [("class", "name"), ("predicted", "predicted_name")] {
        if let Some(class) = metrics.get(id).and_then(Value::as_u64) {
            metrics[name] = json!(class_name(classes, class as u32));
        }
    }
    match metrics {
        Value::Object(map) => map.values_mut().for_each(|value| name_classes(value, classes)),
        Value::Array(list) => list.iter_mut().for_each(|value| name_classes(value, classes)),
        _ => {}
    }
}

pub(super) fn export<T: Task>(
    file: &TaskFile,
    args: &ExportArgs,
    target: ExportTarget,
    out: Out,
) -> Result<(), CliError> {
    for (flag, given) in [("--head", args.head.is_some()), ("--project-neck", args.project_neck)] {
        usage_if!(given, "{flag} is for detectors: `folo export` does not use it for {} models", T::NAME);
    }
    for (flag, given) in [("--decode", args.decode), ("--max-det", args.max_det.is_some())] {
        usage_if!(
            given && !T::DECODES,
            "{flag} is for models that find objects: the graph of a {} model already gives its final values",
            T::NAME
        );
    }
    usage_if!(
        args.frame.is_some() && T::CROPS,
        "--frame does not apply: a {} model always sees a square part of the picture",
        T::NAME
    );
    let meta = file.meta();
    let fused = args.format != ExportFormatArg::Weights;
    if !fused && meta.fused {
        return Err(fused_source_error(&args.model));
    }
    let imgsz = args.imgsz.unwrap_or(file.imgsz());
    let onnx = args.format == ExportFormatArg::Onnx;
    if onnx {
        check_infer_imgsz_usage(imgsz, "--imgsz")?;
    }
    let output = OutputFile::new("export", &args.model, args.output.clone(), target.suffix, target.ext)?;
    let eng = |e| engine_error("export", e);
    let model = open::<T>(file, fused).map_err(eng)?;
    let classes = file.classes();
    let weights = if file.file.has_ema() { "ema" } else { "model" };
    let from = ExportSource { weights, arch: &meta.arch, classes: &classes, task: Some(T::NAME) };
    let mut meta = meta.for_weights();
    meta.fused = fused;
    if onnx {
        let [width, height] = graph_size(imgsz, args.frame);
        let opts = OnnxOptions {
            height,
            width,
            batch: args.batch.unwrap_or(1),
            dynamic: target.axes.batch && target.axes.hw,
            half: args.half,
            decode: args.decode,
            max_det: args.max_det.unwrap_or(bounds::EXPORT_MAX_DET),
            head: None,
            metadata: meta.to_map(),
        };
        let x = T::to_onnx(&model, &opts, target.axes).map_err(eng)?;
        return target.publish_onnx(args, &from, &opts, &x, output, out);
    }
    let (path, bytes) =
        write_folo_to_output(output, "export", &FileMetadata::Custom(meta), &model, target.dtype)?;
    target.report_folo(args, &from, (&path, bytes), out);
    Ok(())
}

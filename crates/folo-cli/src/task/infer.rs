//! `folo val`, `predict` and `export` of a file of any [`Task`].

use std::time::Instant;

use folo_api::json;
use folo_core::Device;
use folo_nn::Module;
use folo_nn::io::{FileMetadata, Purpose};
use folo_vision::export::onnx::{OnnxOptions, graph_size};
use folo_vision::{NmsConfig, Precision};
use serde_json::{Value, json};

use super::{Evaluation, Measured, RANKED, Task, TaskFile, check_flags, given};
use crate::bench::{rt_err, usage_err};
use crate::cli::{
    ExportArgs, ExportFormatArg, InferRuntimeArgs, PrecisionArg, PredictArgs, SplitArg, ValArgs, bounds,
};
use crate::engine::engine_error;
use crate::infer::{
    ExportSource, ExportTarget, Inputs, check_infer_args, check_infer_imgsz_usage, class_name,
    cut_off_warning, fused_source_error, image_line, place, problem_files, resolve_classes,
};
use crate::output::{CliError, Out, record_path};
use crate::output_file::{OutputFile, write_folo_to_output};

const VAL_FLAGS: [&str; 9] =
    ["model", "data", "split", "batch", "imgsz", "device", "half", "precision", "tensor_cores"];

const PREDICT_FLAGS: [&str; 13] = [
    "model",
    "sources",
    "max_det",
    "batch",
    "imgsz",
    // The input is always square.
    "square",
    "device",
    "half",
    "precision",
    "tensor_cores",
    "save",
    "vid_stride",
    "max_frames",
];
/// The flags of `predict` for a task that finds objects.
const OBJECT_FLAGS: [&str; 5] = ["conf", "iou", "agnostic_nms", "classes", "multi_label"];
/// The flags of `predict` for a task with label files.
const LABEL_FLAGS: [&str; 2] = ["save_txt", "save_conf"];

/// How many objects the line of an image lists.
const LISTED: usize = 6;

/// Loads the model, fused, where and how the flags ask for.
fn load<T: Task>(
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
    check_flags("val", T::NAME, &args.explicit, &VAL_FLAGS)?;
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
    let on = Evaluation { data: &args.data, split: args.split, imgsz, batch: args.batch as usize };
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
    let line = |label: &str, cells: Vec<String>| {
        let cells: String = cells.iter().map(|c| format!("  {c}")).collect();
        out.human(format!("  {label:<16}{cells}"));
    };
    let numbers = |values: &[f32]| {
        values.iter().zip(&columns).map(|(v, name)| format!("{v:>w$.3}", w = name.len())).collect()
    };
    line("class", columns.iter().map(ToString::to_string).collect());
    line("all", numbers(&overall));
    for (class, values) in &per_class {
        line(&class_name(&classes, *class), numbers(values));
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

pub(super) fn predict<T: Task>(file: &TaskFile, mut args: PredictArgs, out: Out) -> Result<(), CliError> {
    let object_flags = if T::RANKS { &[][..] } else { &OBJECT_FLAGS };
    let label_flags = if T::LABELS.is_some() { &LABEL_FLAGS[..] } else { &[] };
    let used = [&PREDICT_FLAGS, object_flags, label_flags].concat();
    check_flags("predict", T::NAME, &args.explicit, &used)?;
    let (iou, batch) = (args.iou.unwrap_or(T::IOU), args.batch);
    let max_det = if T::RANKS && !given(&args.explicit, "max_det") { RANKED } else { args.max_det };
    check_infer_args("predict", args.conf, iou, max_det, args.imgsz, bounds::INFER_IMGSZ, Some(batch))?;
    let classes = file.classes();
    let nms = NmsConfig {
        conf: args.conf,
        iou,
        max_det: max_det as usize,
        classes: resolve_classes(&args.classes, &classes)?,
        agnostic: args.agnostic_nms,
        multi_label: args.multi_label,
        ..Default::default()
    };
    let inputs = Inputs::open(&mut args, T::NAME)?;
    let (model, device, precision) = load::<T>("predict", file, &args.runtime)?;
    let imgsz = args.imgsz.unwrap_or(file.imgsz());

    let started = Instant::now();
    let (mut total, mut times, mut failed, mut cut_off) = (0, Vec::new(), 0, 0);
    for first in (0..inputs.len()).step_by(batch as usize) {
        let (decoded, decode_ms) = inputs.decode(first..(first + batch as usize).min(inputs.len()));
        let mut images = Vec::with_capacity(decoded.len());
        // Unreadable images are reported in their place, and are not in the batch.
        let mut keep = |(image, cut)| {
            images.push(image);
            cut
        };
        let slots: Vec<_> = decoded.into_iter().map(|r| r.map(&mut keep)).collect();
        let t = Instant::now();
        let found = T::predict(&model, &images, imgsz, &nms).map_err(|e| engine_error("predict", e))?;
        let time = [decode_ms, t.elapsed().as_secs_f64() * 1e3].map(|ms| ms / images.len().max(1) as f64);
        let mut results = images.into_iter().zip(found);
        for (i, slot) in (first..).zip(slots) {
            let name = inputs.record_path(i);
            let cut: bool = match slot {
                Ok(cut) => cut,
                Err(e) => {
                    failed += 1;
                    let error = json!({ "code": e.code, "message": e.message });
                    out.record(&json!({ "event": "error", "file": inputs.record_path(i), "error": error }));
                    out.human(format!("{name}: {}", e.message));
                    continue;
                }
            };
            cut_off += usize::from(cut);
            let (image, found) = results.next().expect("every read image has its result");
            let size = json!({ "width": image.width, "height": image.height });
            let labels = T::LABELS
                .filter(|_| args.save_txt)
                .map(|labels| labels(&found, (image.width, image.height), args.save_conf));
            let saved = inputs.save(i, image, labels, |canvas| T::draw(&model, canvas, &found))?;
            times.push(time);
            total += found.len();
            if out.json {
                let mut record = json!({
                    "event": "prediction", "task": T::NAME, "file": inputs.record_path(i), "image": size,
                    "timing": timing(time), "device": device.to_string(), "dtype": precision.as_str(),
                    "saved": saved.as_ref().map(|saved| record_path(saved.copy())),
                });
                if cut {
                    record["truncated"] = json!(true);
                }
                saved.iter().for_each(|saved| saved.record_labels(&mut record));
                record[T::FOUND] = found.iter().map(|f| object::<T>(f, &classes)).collect();
                out.record(&record);
            }
            let listed = found.iter().take(LISTED).map(|f| {
                let (class, score) = T::label(f);
                format!("{} {score:.2}", class_name(&classes, class))
            });
            let (listed, ms) = (listed.collect::<Vec<_>>(), time.iter().sum());
            out.human(if T::RANKS {
                format!("{name}: {} {ms:.1} ms", listed.join(", "))
            } else {
                image_line(&name, found.len(), &listed, ms)
            });
            if cut {
                out.human(cut_off_warning(&name));
            }
        }
    }

    // The first image includes the warm-up.
    let counted = if times.len() > 1 { &times[1..] } else { &times[..] };
    let mean = [0, 1].map(|k| counted.iter().map(|t| t[k]).sum::<f64>() / counted.len().max(1) as f64);
    let done = times.len();
    let mut record = json!({
        "event": "done", "task": T::NAME, "images": done, "failed": failed, "imgsz": imgsz,
        "mean_timing": timing(mean), "seconds": started.elapsed().as_secs_f64(),
        "saved_to": args.save.as_ref().map(record_path),
    });
    // A ranking is as long for every image.
    if !T::RANKS {
        record[T::FOUND] = json!(total);
    }
    if cut_off > 0 {
        record["truncated"] = json!(cut_off);
    }
    Inputs::report_labels(&args, &mut record);
    out.record(&record);
    let total = if T::RANKS { String::new() } else { format!(", {total} {}", T::FOUND) };
    let copies = args.save.as_ref().map_or(String::new(), |d| {
        format!("; annotated images in {}{}", json::path(d), Inputs::labels_note(&args))
    });
    let warm = if done > 1 { ", the first image, with warm-up, left out" } else { "" };
    out.human(format!(
        "{done} images{total}{}; mean {:.1} ms (decode {:.1}, predict {:.1}{warm}){copies}",
        problem_files(failed, cut_off),
        mean[0] + mean[1],
        mean[0],
        mean[1],
    ));
    if done == 0 {
        return Err(rt_err("image_decode_failed", "no image could be decoded"));
    }
    Ok(())
}

fn timing([decode, predict]: [f64; 2]) -> Value {
    let [decode_ms, predict_ms, total_ms] = [decode, predict, decode + predict].map(json::round_ms);
    json!({ "decode_ms": decode_ms, "predict_ms": predict_ms, "total_ms": total_ms })
}

fn object<T: Task>(found: &T::Found, classes: &[String]) -> Value {
    let (class, score) = T::label(found);
    let mut object = T::place(found);
    object["class"] = json!(class);
    object["name"] = json!(class_name(classes, class));
    object["score"] = json!(score);
    object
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
    usage_if!(
        args.frame.is_some() && T::RANKS,
        "--frame is for models that find objects: a {} model always sees a square part of the picture",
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
            max_det: args.max_det,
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

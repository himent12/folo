//! `folo export`: `.folo` (fused f16/f32, unfused weights) and ONNX (opset 17) export with independent
//! [`DynamicAxes`] (`--dynamic-batch` / `--dynamic-hw`) for both v1 (`folo-*`) and v2-Iso (`folo2-*`).

use std::time::Instant;

use folo_api::json;
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_vision::Detector;
use folo_vision::export::onnx::{self, DynamicAxes, OnnxOptions, OnnxValue, proto::Dim};
use folo_vision::model::v2::FoloV2Model;
use serde_json::json;

use crate::bench::usage_err;
use crate::cli::{ExportArgs, ExportFormatArg, bounds};
use crate::engine::engine_error;
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;

use super::{nn_error, weights_error};

fn check_onnx_imgsz(imgsz: u32) -> Result<(), CliError> {
    if bounds::INFER_IMGSZ.contains_u64(u64::from(imgsz)) {
        return Ok(());
    }
    Err(usage_err(format!("--imgsz {imgsz} must be a multiple of 32 in 32..={}", bounds::INFER_IMGSZ_MAX)))
}

pub fn export(mut args: ExportArgs, out: Out) -> Result<(), CliError> {
    let (eng, nn) = (|e| engine_error("export", e), |e| nn_error("export", e));
    let onnx = args.format == ExportFormatArg::Onnx;
    let axes = DynamicAxes::new(args.dynamic || args.dynamic_batch, args.dynamic || args.dynamic_hw);
    if !onnx {
        let onnx_only = [
            ("--imgsz", args.imgsz.is_some()),
            ("--batch", args.batch.is_some()),
            ("--dynamic", args.dynamic),
            ("--dynamic-batch", args.dynamic_batch),
            ("--dynamic-hw", args.dynamic_hw),
            ("--half", args.half),
            ("--project-neck", args.project_neck),
            ("--decode", args.decode),
            ("--head", args.head.is_some()),
        ];
        if let Some((flag, _)) = onnx_only.into_iter().find(|&(_, on)| on) {
            return Err(usage_err(format!("{flag} only applies to --format onnx"))
                .hint("`.folo` exports are size-independent; --format folo-f16 is the f16 one"));
        }
    }
    if axes.batch && args.batch.is_some() {
        return Err(usage_err("--batch and --dynamic / --dynamic-batch exclude each other")
            .hint("symbolic batch makes the batch dimension dynamic; leave out --batch"));
    }
    for (flag, val) in [("--batch", args.batch), ("--max-det", Some(args.max_det))] {
        if val.is_some_and(|v| !bounds::POSITIVE_INT.contains_u64(v as u64)) {
            return Err(usage_err(format!("{flag} must be at least 1")));
        }
    }
    if let Some(imgsz) = args.imgsz
        && onnx
    {
        check_onnx_imgsz(imgsz)?;
    }
    args.model = crate::weights::resolve(&args.model)?;
    let (fmt, dtype, suffix, ext) = match args.format {
        ExportFormatArg::FoloF16 => ("folo-f16", FloatDType::F16, "-f16", "folo"),
        ExportFormatArg::Folo => ("folo", FloatDType::F32, "-fused", "folo"),
        ExportFormatArg::Weights => ("weights", FloatDType::F32, "-weights", "folo"),
        ExportFormatArg::Onnx if args.half && args.decode => {
            ("onnx", FloatDType::F16, "-decoded-f16", "onnx")
        }
        ExportFormatArg::Onnx if args.half => ("onnx", FloatDType::F16, "-f16", "onnx"),
        ExportFormatArg::Onnx if args.project_neck && args.decode => {
            ("onnx", FloatDType::F32, "-decoded-projected", "onnx")
        }
        ExportFormatArg::Onnx if args.project_neck => ("onnx", FloatDType::F32, "-projected", "onnx"),
        ExportFormatArg::Onnx if args.decode => ("onnx", FloatDType::F32, "-decoded", "onnx"),
        ExportFormatArg::Onnx => ("onnx", FloatDType::F32, "", "onnx"),
    };
    let dtype_name = dtype.as_str().to_ascii_lowercase();

    let file = ModelFile::open(&args.model).map_err(|e| weights_error("export", &args.model, e))?;
    let meta = file.metadata();
    if args.format == ExportFormatArg::Weights && meta.fused {
        return Err(usage_err(format!(
            "{} is fused (Conv+BN folded): it cannot become unfused weights",
            json::path(&args.model)
        ))
        .hint(
            "export --format weights from the training checkpoint (best.folo) or an unfused weights file",
        ));
    }
    let imgsz = args.imgsz.unwrap_or(meta.imgsz);
    if onnx {
        check_onnx_imgsz(imgsz)?;
    }
    let mut output = OutputFile::new("export", &args.model, args.output.clone(), suffix, ext)?;
    let (t, source) = (Instant::now(), if file.has_ema() { "ema" } else { "model" });
    if onnx {
        let mut opts = OnnxOptions {
            height: imgsz,
            width: imgsz,
            batch: args.batch.unwrap_or(1),
            dynamic: axes.batch && axes.hw,
            half: args.half,
            decode: args.decode,
            max_det: args.max_det,
            head: args.head.map(Into::into),
            metadata: meta.for_weights().to_map(),
        };
        let x = if args.project_neck {
            onnx::export_projected_file(&file, &opts, axes).map_err(eng)?
        } else if meta.config.is_v2() {
            let names: std::collections::BTreeMap<_, _> =
                meta.classes.iter().enumerate().map(|(i, c)| (i.to_string(), c.as_str())).collect();
            if let Ok(json_names) = serde_json::to_string(&names) {
                opts.metadata.insert("names".into(), json_names);
            }
            let (mut model, _) = FoloV2Model::from_file(&file, Purpose::Inference).map_err(nn)?;
            if let Some(h) = args.head {
                model
                    .set_head_mode(h.into())
                    .map_err(|e| eng(folo_vision::Error::Config(format!("ONNX export: {e}"))))?;
            }
            model.fuse().map_err(nn)?;
            onnx::export_v2_with_axes(&model, &opts, axes).map_err(eng)?
        } else {
            onnx::export_file_with_axes(&file, &opts, axes).map_err(eng)?
        };
        output.write_bytes(&x.bytes)?;
        let out_path = output.publish()?;
        let val = |v: &OnnxValue| {
            let shape: Vec<_> = v
                .shape
                .iter()
                .map(|d| match d {
                    Dim::Value(n) => json!(n),
                    Dim::Param(p) => json!(p),
                })
                .collect();
            json!({ "name": v.name, "dtype": v.dtype, "shape": shape })
        };
        out.record(&json!({
            "path": json::path(&out_path), "bytes": x.bytes.len(), "format": "onnx", "dtype": dtype_name,
            "fused": true, "source": source, "arch": meta.arch, "classes": meta.classes, "opset": onnx::OPSET,
            "imgsz": imgsz, "batch": if axes.batch { json!("dynamic") } else { json!(opts.batch) },
            "dynamic": axes.is_any(), "dynamic_batch": axes.batch, "dynamic_hw": axes.hw, "decode": args.decode,
            "project_neck": args.project_neck,
            "head": x.metadata.get("folo.onnx.head"),
            "inputs": x.inputs.iter().map(val).collect::<Vec<_>>(),
            "outputs": x.outputs.iter().map(val).collect::<Vec<_>>(),
            "seconds": t.elapsed().as_secs_f64(),
        }));
        let shp = |v: &OnnxValue| v.shape.iter().map(ToString::to_string).collect::<Vec<_>>().join("x");
        let outs = x.outputs.iter().map(|o| format!("{} {}", o.name, shp(o))).collect::<Vec<_>>().join(", ");
        out.human(format!(
            "Exported the {source} weights of {} to {} (ONNX opset {}, {}, {:.1} MB): {} {} -> {outs}",
            json::path(&args.model),
            json::path(&out_path),
            onnx::OPSET,
            dtype_name,
            x.bytes.len() as f64 / 1e6,
            onnx::INPUT,
            shp(&x.inputs[0]),
        ));
        return Ok(());
    }
    let fused = args.format != ExportFormatArg::Weights;
    let mut out_meta = meta.clone();
    folo_vision::preset::propagate_coco_fit(&file, &mut out_meta);
    if fused && meta.config.is_v2() {
        let (mut model, _) = FoloV2Model::from_file(&file, Purpose::Inference).map_err(nn)?;
        model.fuse().map_err(nn)?;
        out_meta.fused = true;
        output.write_with(|w| folo_nn::io::write_export(w, &out_meta, model.state(), dtype).map_err(nn))?;
    } else if fused {
        let tensors = file.inference_tensors().map_err(nn)?;
        output.write_with(|w| folo_nn::io::write_export(w, &out_meta, tensors, dtype).map_err(nn))?;
    } else {
        let (model, _) = Detector::from_file(&file, Purpose::Inference).map_err(nn)?;
        output.write_with(|w| folo_nn::io::write_weights(w, &out_meta, &model).map_err(nn))?;
    }
    let out_path = output.publish()?;
    let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    out.record(&json!({
        "path": json::path(&out_path), "bytes": bytes, "format": fmt, "dtype": dtype_name,
        "fused": fused, "source": source, "arch": meta.arch, "classes": meta.classes,
        "seconds": t.elapsed().as_secs_f64(),
    }));
    out.human(format!(
        "Exported the {source} weights of {} ({}, {dtype_name}) to {} ({:.1} MB)",
        json::path(&args.model),
        if fused { "fused" } else { "unfused" },
        json::path(&out_path),
        bytes as f64 / 1e6
    ));
    Ok(())
}

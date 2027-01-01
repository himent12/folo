//! `folo export`: `.folo` (fused f16/f32, unfused weights) and ONNX (opset 17) export with independent
//! [`DynamicAxes`] (`--dynamic-batch` / `--dynamic-hw`) for both v1 (`folo-*`) and v2-Iso (`folo2-*`).

use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_vision::Detector;
use folo_vision::export::onnx::{self, DynamicAxes, OnnxExport, OnnxOptions, OnnxValue, proto::Dim};
use folo_vision::model::v2::FoloV2Model;
use folo_vision::train::{Reads, check_weights};
use serde_json::json;

use crate::bench::usage_err;
use crate::cli::{ExportArgs, ExportFormatArg, bounds};
use crate::engine::{engine_error, weights_error};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;

use super::{check_infer_imgsz_usage, nn_error};

fn write_folo_export_with(
    file: &ModelFile,
    format: ExportFormatArg,
    dtype: FloatDType,
    output: &mut OutputFile,
    propagate: impl FnOnce(&ModelFile, &mut folo_nn::io::Metadata),
) -> Result<(), CliError> {
    let nn = |e| nn_error("export", e);
    let meta = file.metadata();
    let fused = format != ExportFormatArg::Weights;
    let mut out_meta = meta.clone();
    propagate(file, &mut out_meta);
    if fused && meta.config.is_v2() {
        let (mut model, _) = FoloV2Model::from_file(file, Purpose::Inference).map_err(nn)?;
        model.fuse().map_err(nn)?;
        out_meta.fused = true;
        output.write_folo(|w| folo_nn::io::write_export(w, &out_meta, model.state(), dtype), nn)
    } else if fused {
        let tensors = file.inference_tensors().map_err(nn)?;
        output.write_folo(|w| folo_nn::io::write_export(w, &out_meta, tensors, dtype), nn)
    } else {
        let (model, _) = Detector::from_file(file, Purpose::Inference).map_err(nn)?;
        output.write_folo(|w| folo_nn::io::write_weights(w, &out_meta, &model), nn)
    }
}

/// What `--format` asks for.
pub(crate) struct ExportTarget {
    /// Its name in the records.
    pub(crate) format: &'static str,
    pub(crate) dtype: FloatDType,
    /// Suffix and extension of an output file that `--output` does not name.
    pub(crate) suffix: &'static str,
    pub(crate) ext: &'static str,
    pub(crate) axes: DynamicAxes,
    pub(crate) started: Instant,
}

/// The exported model in the records.
pub(crate) struct ExportSource<'a> {
    /// `ema` or `model`.
    pub(crate) weights: &'static str,
    pub(crate) arch: &'a str,
    pub(crate) classes: &'a [String],
    /// `folo.task` when it is not a detector.
    pub(crate) task: Option<&'static str>,
}

/// Fused weights cannot be split again.
pub(crate) fn fused_source_error(model: &Path) -> CliError {
    usage_err(format!("{} is fused (Conv+BN folded): it cannot become unfused weights", json::path(model)))
        .hint("export --format weights from the training checkpoint (best.folo) or an unfused weights file")
}

impl ExportTarget {
    fn dtype_name(&self) -> String {
        self.dtype.as_str().to_ascii_lowercase()
    }

    /// Writes an ONNX graph made with `opts` and reports it. `--max-det` is refused for a graph that does not select.
    pub(crate) fn publish_onnx(
        &self,
        args: &ExportArgs,
        from: &ExportSource<'_>,
        opts: &OnnxOptions,
        x: &OnnxExport,
        mut output: OutputFile,
        out: Out,
    ) -> Result<(), CliError> {
        // Not `folo.onnx.max_det`: a graph that does not select can have that key from the header of the model.
        if args.max_det.is_some() && x.metadata.get("folo.onnx.outputs").is_none_or(|kind| kind != "end2end")
        {
            return Err(usage_err("--max-det does not apply: this graph does not select boxes")
                .hint("only --decode with the one-to-one head of an o2o model selects boxes in the graph"));
        }
        output.write_bytes(&x.bytes)?;
        let (out_path, axes) = (output.publish()?, self.axes);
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
        let mut record = json!({
            "path": json::path(&out_path), "bytes": x.bytes.len(), "format": self.format, "dtype": self.dtype_name(),
            "fused": true, "source": from.weights, "arch": from.arch, "classes": from.classes,
            "opset": onnx::OPSET, "imgsz": opts.height.max(opts.width),
            "height": (!axes.hw).then_some(opts.height), "width": (!axes.hw).then_some(opts.width),
            "batch": if axes.batch { json!("dynamic") } else { json!(opts.batch) },
            "dynamic": axes.is_any(), "dynamic_batch": axes.batch, "dynamic_hw": axes.hw, "decode": args.decode,
            "project_neck": args.project_neck,
            "head": x.metadata.get("folo.onnx.head"),
            "inputs": x.inputs.iter().map(val).collect::<Vec<_>>(),
            "outputs": x.outputs.iter().map(val).collect::<Vec<_>>(),
            "seconds": self.started.elapsed().as_secs_f64(),
        });
        from.name_task(&mut record);
        out.record(&record);
        let shp = |v: &OnnxValue| v.shape.iter().map(ToString::to_string).collect::<Vec<_>>().join("x");
        let outs = x.outputs.iter().map(|o| format!("{} {}", o.name, shp(o))).collect::<Vec<_>>().join(", ");
        let canvas = args.frame.map_or(String::new(), |[w, h]| {
            format!("; {w}x{h} pictures go on a canvas of {}x{} (width x height)", opts.width, opts.height)
        });
        out.human(format!(
            "Exported the {} weights of {} to {} (ONNX opset {}, {}, {:.1} MB): {} {} -> {outs}{canvas}",
            from.weights,
            json::path(&args.model),
            json::path(&out_path),
            onnx::OPSET,
            self.dtype_name(),
            x.bytes.len() as f64 / 1e6,
            onnx::INPUT,
            shp(&x.inputs[0]),
        ));
        Ok(())
    }

    /// Reports a written `.folo` file.
    pub(crate) fn report_folo(
        &self,
        args: &ExportArgs,
        from: &ExportSource<'_>,
        (out_path, bytes): (&Path, u64),
        out: Out,
    ) {
        let (fused, dtype_name) = (args.format != ExportFormatArg::Weights, self.dtype_name());
        let mut record = json!({
            "path": json::path(out_path), "bytes": bytes, "format": self.format, "dtype": dtype_name,
            "fused": fused, "source": from.weights, "arch": from.arch, "classes": from.classes,
            "seconds": self.started.elapsed().as_secs_f64(),
        });
        from.name_task(&mut record);
        out.record(&record);
        out.human(format!(
            "Exported the {} weights of {} ({}, {dtype_name}) to {} ({:.1} MB)",
            from.weights,
            json::path(&args.model),
            if fused { "fused" } else { "unfused" },
            json::path(out_path),
            bytes as f64 / 1e6
        ));
    }
}

impl ExportSource<'_> {
    fn name_task(&self, record: &mut serde_json::Value) {
        if let Some(task) = self.task {
            record["task"] = json!(task);
        }
    }
}

pub fn export(mut args: ExportArgs, out: Out) -> Result<(), CliError> {
    let (eng, nn) = (|e| engine_error("export", e), |e| nn_error("export", e));
    let onnx = args.format == ExportFormatArg::Onnx;
    let axes = DynamicAxes::new(args.dynamic || args.dynamic_batch, args.dynamic || args.dynamic_hw);
    if !onnx {
        let onnx_only = [
            ("--imgsz", args.imgsz.is_some()),
            ("--frame", args.frame.is_some()),
            ("--batch", args.batch.is_some()),
            ("--dynamic", args.dynamic),
            ("--dynamic-batch", args.dynamic_batch),
            ("--dynamic-hw", args.dynamic_hw),
            ("--half", args.half),
            ("--project-neck", args.project_neck),
            ("--decode", args.decode),
            ("--max-det", args.max_det.is_some()),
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
    for (flag, val) in [("--batch", args.batch), ("--max-det", args.max_det)] {
        usage_if!(
            val.is_some_and(|v| !bounds::POSITIVE_INT.contains_u64(v as u64)),
            "{flag} must be at least 1"
        );
    }
    if let Some(imgsz) = args.imgsz
        && onnx
    {
        check_infer_imgsz_usage(imgsz, "--imgsz")?;
    }
    args.model = crate::weights::resolve(&args.model)?;
    let (format, dtype, suffix, ext) = match args.format {
        ExportFormatArg::FoloF16 => ("folo-f16", FloatDType::F16, "-f16", "folo"),
        ExportFormatArg::Folo => ("folo", FloatDType::F32, "-fused", "folo"),
        ExportFormatArg::Weights => ("weights", FloatDType::F32, "-weights", "folo"),
        ExportFormatArg::Onnx => {
            let (dt, suf) = match (args.half, args.project_neck, args.decode) {
                (true, _, true) => (FloatDType::F16, "-decoded-f16"),
                (true, _, false) => (FloatDType::F16, "-f16"),
                (false, true, true) => (FloatDType::F32, "-decoded-projected"),
                (false, true, false) => (FloatDType::F32, "-projected"),
                (false, false, true) => (FloatDType::F32, "-decoded"),
                (false, false, false) => (FloatDType::F32, ""),
            };
            ("onnx", dt, suf, "onnx")
        }
    };
    let target = ExportTarget { format, dtype, suffix, ext, axes, started: Instant::now() };
    if let Some(file) = crate::task::open(&args.model) {
        return file.export(&args, target, out);
    }

    let file = ModelFile::open(&args.model).map_err(|e| weights_error("export", &args.model, e))?;
    check_weights(&args.model, file.as_folo_file(), Reads::Averaged).map_err(eng)?;
    let meta = file.metadata();
    if args.format == ExportFormatArg::Weights && meta.fused {
        return Err(fused_source_error(&args.model));
    }
    let imgsz = args.imgsz.unwrap_or(meta.imgsz);
    if onnx {
        check_infer_imgsz_usage(imgsz, "--imgsz")?;
    }
    let mut output = OutputFile::new("export", &args.model, args.output.clone(), suffix, ext)?;
    let weights = if file.has_ema() { "ema" } else { "model" };
    let from = ExportSource { weights, arch: &meta.arch, classes: &meta.classes, task: None };
    if onnx {
        let [width, height] = onnx::graph_size(imgsz, args.frame);
        let mut marked = meta.for_weights();
        folo_vision::preset::propagate_coco_fit(&file, &mut marked);
        let mut opts = OnnxOptions {
            height,
            width,
            batch: args.batch.unwrap_or(1),
            dynamic: axes.batch && axes.hw,
            half: args.half,
            decode: args.decode,
            max_det: args.max_det.unwrap_or(bounds::EXPORT_MAX_DET),
            head: args.head.map(Into::into),
            metadata: marked.to_map(),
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
        return target.publish_onnx(&args, &from, &opts, &x, output, out);
    }
    write_folo_export_with(&file, args.format, dtype, &mut output, folo_vision::preset::propagate_coco_fit)?;
    let out_path = output.publish()?;
    let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    target.report_folo(&args, &from, (&out_path, bytes), out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use folo_nn::Module;
    use folo_nn::io::Metadata;
    use folo_test_support::TestDir;
    use folo_vision::model::v2::FoloV2Config;
    use folo_vision::model::{FoloModel, ModelConfig};
    use folo_vision::preset::{COCO_CLASSES, COCO_FIT_META_KEY, metadata_coco_fit};

    use super::*;

    fn save_unfused_keyless(path: &std::path::Path, v2: bool) {
        let classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
        let mut rng = folo_core::rng::Rng::seed(11);
        macro_rules! save_model {
            ($m:expr) => {{
                let mut m = $m;
                m.set_classes(classes).unwrap();
                m.set_imgsz(64);
                m.eval();
                m.save(path).unwrap();
            }};
        }
        if v2 {
            save_model!(FoloV2Model::with_rng(FoloV2Config::new("n", 80).unwrap(), &mut rng).unwrap());
        } else {
            save_model!(FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut rng).unwrap());
        }
    }

    #[test]
    fn folo_export_wires_coco_fit_propagation_for_keyless_v1_and_v2_across_formats() {
        let dir = TestDir::new("cli-export-coco-fit");
        let stamp_true = |_file: &ModelFile, meta: &mut Metadata| {
            meta.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
        };
        for (tag, v2) in [("v1", false), ("v2", true)] {
            let src = dir.join(format!("{tag}-src.folo"));
            save_unfused_keyless(&src, v2);
            let file = ModelFile::open(&src).unwrap();
            assert_eq!(metadata_coco_fit(file.metadata()), None);

            for (fmt, dtype, ext_tag) in [
                (ExportFormatArg::FoloF16, FloatDType::F16, "f16"),
                (ExportFormatArg::Folo, FloatDType::F32, "fused"),
                (ExportFormatArg::Weights, FloatDType::F32, "weights"),
            ] {
                for (kind, prop, want) in [
                    ("stamped", stamp_true as fn(&ModelFile, &mut Metadata), Some(true)),
                    (
                        "unmarked",
                        folo_vision::preset::propagate_coco_fit as fn(&ModelFile, &mut Metadata),
                        None,
                    ),
                ] {
                    let dst = dir.join(format!("{tag}-{ext_tag}-{kind}.folo"));
                    let mut out = OutputFile::new("export", &src, Some(dst.clone()), "", "folo").unwrap();
                    write_folo_export_with(&file, fmt, dtype, &mut out, prop).unwrap();
                    out.publish().unwrap();
                    let reopened = ModelFile::open(&dst).unwrap();
                    assert_eq!(metadata_coco_fit(reopened.metadata()), want, "{tag} {ext_tag} {kind}");
                }
            }
        }
    }
}

//! `folo weights soup`: weighted linear averaging of two or more compatible `.folo` files,
//! with opt-in SWA BatchNorm running-statistics recalibration (`--recalibrate-data`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::{DType, Device};
use folo_data::{Dataset, Split};
use folo_nn::Module;
use folo_nn::io::{
    FoloFile, Metadata, ModelFile, Purpose, SoupOptions, SoupSummary, save_weights, soup_files, soup_to_bytes,
};
use folo_vision::Detector;
use folo_vision::train::{BnRecalReport, can_place, default_workers, recalibrate_bn_stats, resolve_device};
use serde_json::json;

use crate::bench::{io_err, rt_err, usage_err};
use crate::cli::{FormatArg, WeightsSoupArgs, bounds};
use crate::engine::{engine_error, open_dataset_splits_path};
use crate::output::{CliError, Out};

const DEFAULT_RECAL_BATCHES: usize = 64;
const DEFAULT_RECAL_BATCH: u32 = 16;
const DEFAULT_RECAL_SEED: u64 = 0;

struct RecalInfo {
    layers: usize,
    batches: usize,
    images: usize,
    imgsz: u32,
    device: String,
}

fn soup_nn_err(e: folo_nn::Error) -> CliError {
    match e {
        folo_nn::Error::Io { path, source } => io_err(format!("{path}: {source}")),
        other => rt_err("invalid_weights", other.to_string()),
    }
}

fn check_recal_imgsz(imgsz: u32, from: &str) -> Result<(), CliError> {
    if bounds::RECAL_IMGSZ.contains_u64(u64::from(imgsz)) {
        return Ok(());
    }
    Err(usage_err(format!("{from} {imgsz} must be a multiple of 32 in 64..={}", bounds::INFER_IMGSZ_MAX)))
}

fn validate_device_syntax(s: &str) -> Result<(), CliError> {
    let norm = s.trim().to_ascii_lowercase();
    let valid = matches!(norm.as_str(), "cpu" | "auto" | "" | "gpu" | "cuda")
        || norm
            .strip_prefix("gpu:")
            .or_else(|| norm.strip_prefix("cuda:"))
            .and_then(|n| n.parse::<usize>().ok())
            .is_some();
    if valid {
        return Ok(());
    }
    Err(engine_error(
        "weights soup",
        folo_vision::Error::Config(format!("device must be auto, cpu or gpu:<n>, got `{s}`")),
    ))
}

fn precheck_unfused_detectors(resolved: &[PathBuf]) -> Result<(), CliError> {
    for path in resolved {
        let file = FoloFile::open(path).map_err(soup_nn_err)?;
        if file.is_packed() {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "{}: cannot average or recalibrate LUT-packed weights; model soup requires unpacked \
                     floating-point tensors",
                    json::path(path)
                ),
            )
            .hint("pass unpacked floating-point checkpoints or weights files"));
        }
        let meta = file.file_metadata();
        if meta.extra().contains_key("folo.quant") {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "{}: cannot average or recalibrate int8-quantized weights (`folo.quant` is present); \
                     model soup requires unquantized floating-point checkpoints or weights",
                    json::path(path)
                ),
            )
            .hint("pass unquantized floating-point checkpoints or weights files"));
        }
        if !meta.task().is_detect() {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "cannot recalibrate BatchNorm on `{}` model {}: --recalibrate-data only supports \
                     detection models",
                    meta.task(),
                    json::path(path)
                ),
            )
            .hint("omit --recalibrate-data when souping non-detector models"));
        }
        if meta.fused() {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "cannot recalibrate BatchNorm on fused weights {}: Conv+BN layers are already folded",
                    json::path(path)
                ),
            )
            .hint("pass unfused checkpoints or weights files, or omit --recalibrate-data"));
        }
    }
    Ok(())
}

fn update_soup_provenance(
    meta: &mut Metadata,
    fuse_bn: bool,
    report: &BnRecalReport,
    imgsz: u32,
    batch: u32,
    seed: u64,
) {
    let mut obj = meta
        .extra
        .get("folo.soup")
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .and_then(|v| match v {
            serde_json::Value::Object(m) => Some(m),
            _ => None,
        })
        .unwrap_or_default();
    obj.insert("fuse_bn".into(), json!(fuse_bn));
    obj.insert(
        "bn_recalibrate".into(),
        json!({
            "layers": report.layers,
            "batches": report.batches,
            "images": report.images,
            "imgsz": imgsz,
            "batch": batch,
            "seed": seed,
        }),
    );
    meta.extra.insert(
        "folo.soup".into(),
        serde_json::to_string(&serde_json::Value::Object(obj)).expect("soup provenance serializes"),
    );
}

#[allow(clippy::too_many_arguments)]
fn run_with_recalibration(
    weighted_inputs: &[(PathBuf, f32)],
    output: &Path,
    use_ema: bool,
    fuse_bn: bool,
    recal_data: &Path,
    format: FormatArg,
    recal_batches: usize,
    batch: u32,
    explicit_imgsz: Option<u32>,
    device: Device,
    workers: Option<usize>,
    seed: u64,
) -> Result<(SoupSummary, RecalInfo, f64), CliError> {
    let (ds, _) = open_dataset_splits_path(recal_data, crate::dataset::format_of(format), &[Split::Train])?;
    if ds.train.is_empty() {
        let hint = if !ds.report.issues.is_empty() {
            json::cli_command(
                "run `folo dataset check {data}` to inspect missing/corrupt images or malformed labels",
                &[("data", recal_data)],
            )
        } else {
            "pass a dataset with a non-empty `train` split".into()
        };
        return Err(rt_err(
            "invalid_dataset",
            format!("{} has no train images for BatchNorm recalibration", json::path(recal_data)),
        )
        .hint(hint));
    }

    let started = Instant::now();
    // Soup inputs unfused in memory so nothing is written to disk (and no input is overwritten)
    // until BatchNorm recalibration and optional fusion succeed.
    let unfused_opts = SoupOptions { use_ema, fuse_bn: false };
    let (soup_bytes, mut summary) = soup_to_bytes(weighted_inputs, &unfused_opts).map_err(soup_nn_err)?;

    let file = ModelFile::from_bytes(soup_bytes).map_err(soup_nn_err)?;
    if file.metadata().fused {
        return Err(rt_err(
            "invalid_weights",
            "cannot recalibrate BatchNorm on fused souped weights: Conv+BN layers are already folded",
        ));
    }
    let mut out_meta = file.metadata().clone();
    let (mut detector, _) = Detector::from_file(&file, Purpose::Inference).map_err(soup_nn_err)?;
    drop(file);
    if detector.is_fused() {
        return Err(rt_err(
            "invalid_weights",
            "cannot recalibrate BatchNorm on a fused detector: Conv+BN layers are already folded",
        ));
    }

    let imgsz = explicit_imgsz.unwrap_or(detector.imgsz());
    check_recal_imgsz(
        imgsz,
        if explicit_imgsz.is_some() { "--imgsz" } else { "the souped model's imgsz (pass --imgsz)" },
    )?;

    if !device.is_cpu() {
        detector.to_device(device).map_err(|e| engine_error("weights soup", e.into()))?;
    }

    let workers = workers.unwrap_or_else(default_workers);
    let train_ds: Arc<dyn Dataset> = Arc::new(ds.train);
    let report =
        recalibrate_bn_stats(&detector, train_ds, imgsz, batch as usize, workers, seed, recal_batches)
            .map_err(|e| engine_error("weights soup", e))?;

    if report.restored_on_nonfinite {
        return Err(rt_err(
            "invalid_weights",
            format!(
                "BatchNorm recalibration produced non-finite running statistics across {} layer(s) \
                 ({} batch(es), {} image(s)); output was not written",
                report.layers, report.batches, report.images
            ),
        )
        .hint(
            "inspect input checkpoints for diverging weights or try a different --recalibrate-data / --imgsz",
        ));
    }
    if report.images == 0 || report.batches == 0 {
        return Err(rt_err(
            "invalid_dataset",
            "BatchNorm recalibration processed 0 images from the training split; output was not written",
        )
        .hint("ensure the `train` split of --recalibrate-data contains readable images"));
    }
    if report.layers == 0 {
        return Err(rt_err(
            "invalid_weights",
            "no recalibratable BatchNorm layers were found in the souped detector; output was not written",
        ));
    }

    if !device.is_cpu() {
        detector.to_device(Device::Cpu).map_err(|e| engine_error("weights soup", e.into()))?;
    }

    if fuse_bn {
        detector.fuse().map_err(soup_nn_err)?;
    }

    let named = detector.named_tensors();
    for nt in &named {
        if nt.tensor.dtype() == DType::F32 {
            let host = nt.tensor.to_vec::<f32>().map_err(|e| rt_err("invalid_weights", e.to_string()))?;
            if !host.iter().all(|v| v.is_finite()) {
                return Err(rt_err(
                    "invalid_weights",
                    format!(
                        "{} tensor `{}` contains non-finite values after BatchNorm recalibration",
                        if fuse_bn { "fused" } else { "recalibrated" },
                        nt.name
                    ),
                ));
            }
        }
    }

    out_meta.fused = detector.is_fused();
    update_soup_provenance(&mut out_meta, fuse_bn, &report, imgsz, batch, seed);

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| io_err(format!("{}: {e}", json::path(parent))))?;
    }
    save_weights(output, &out_meta, &detector).map_err(soup_nn_err)?;
    let bytes = std::fs::metadata(output).map_err(|e| io_err(format!("{}: {e}", json::path(output))))?.len();

    summary.output = output.to_path_buf();
    summary.tensors_written = named.len();
    summary.fused = detector.is_fused();
    summary.bytes = bytes;
    let elapsed = started.elapsed().as_secs_f64();
    let recal = RecalInfo {
        layers: report.layers,
        batches: report.batches,
        images: report.images,
        imgsz,
        device: device.to_string(),
    };
    Ok((summary, recal, elapsed))
}

pub fn soup(args: WeightsSoupArgs, out: Out) -> Result<(), CliError> {
    if args.inputs.len() < 2 {
        return Err(usage_err(format!(
            "model soup requires at least 2 input .folo files, got {}",
            args.inputs.len()
        ))
        .hint("pass two or more compatible checkpoints or weights files: `folo weights soup a.folo b.folo -o soup.folo`"));
    }
    if args.output.as_os_str().is_empty() {
        return Err(usage_err("--output path must not be empty"));
    }
    if args.output.is_dir() {
        return Err(usage_err(format!(
            "{} is a directory, not an output .folo file",
            json::path(&args.output)
        )));
    }

    let raw_weights: Vec<f32> = match args.weights {
        Some(ws) => {
            if ws.len() != args.inputs.len() {
                return Err(usage_err(format!(
                    "--weights has {} value(s), but {} input files were given",
                    ws.len(),
                    args.inputs.len()
                ))
                .hint("pass one positive weight per input file, e.g. `--weights 0.6,0.4`"));
            }
            for &w in &ws {
                if !w.is_finite() || w <= 0.0 {
                    return Err(usage_err(format!("--weights values must be finite and > 0, got {w}")));
                }
            }
            ws
        }
        None => vec![1.0; args.inputs.len()],
    };

    let use_ema = !args.no_ema;
    let mut resolved = Vec::with_capacity(args.inputs.len());
    if let Some(recal_data) = args.recalibrate_data {
        // Validate recalibration CLI args upfront before resolving inputs or scanning the dataset.
        if recal_data.as_os_str().is_empty() {
            return Err(usage_err("--recalibrate-data path must not be empty"));
        }
        let recal_batches = args.recalibrate_batches.unwrap_or(DEFAULT_RECAL_BATCHES);
        if !bounds::POSITIVE_INT.contains_u64(recal_batches as u64) {
            return Err(usage_err("--recalibrate-batches must be at least 1"));
        }
        let batch = args.batch.unwrap_or(DEFAULT_RECAL_BATCH);
        if !bounds::POSITIVE_INT.contains_u64(u64::from(batch)) {
            return Err(usage_err("--batch must be at least 1"));
        }
        if let Some(sz) = args.imgsz {
            check_recal_imgsz(sz, "--imgsz")?;
        }
        let device_spec = args.device.as_deref().unwrap_or("auto");
        validate_device_syntax(device_spec)?;

        for input in &args.inputs {
            resolved.push(super::resolve(input)?);
        }
        precheck_unfused_detectors(&resolved)?;

        crate::engine::init_device(device_spec);
        let device = resolve_device(device_spec).map_err(|e| engine_error("weights soup", e))?;
        can_place(device).map_err(|e| engine_error("weights soup", e))?;

        let weighted_inputs: Vec<(PathBuf, f32)> = resolved.iter().cloned().zip(raw_weights).collect();
        let (summary, recal, elapsed) = run_with_recalibration(
            &weighted_inputs,
            &args.output,
            use_ema,
            args.fuse_bn,
            &recal_data,
            args.format.unwrap_or(FormatArg::Auto),
            recal_batches,
            batch,
            args.imgsz,
            device,
            args.workers,
            args.seed.unwrap_or(DEFAULT_RECAL_SEED),
        )?;
        emit_done(&resolved, &summary, use_ema, elapsed, Some(&recal), out);
        return Ok(());
    }

    for input in &args.inputs {
        resolved.push(super::resolve(input)?);
    }

    let weighted_inputs: Vec<(PathBuf, f32)> = resolved.iter().cloned().zip(raw_weights).collect();
    let opts = SoupOptions { use_ema, fuse_bn: args.fuse_bn };

    let started = Instant::now();
    let summary = soup_files(&weighted_inputs, &args.output, &opts).map_err(soup_nn_err)?;
    let elapsed = started.elapsed().as_secs_f64();

    emit_done(&resolved, &summary, use_ema, elapsed, None, out);
    Ok(())
}

fn emit_done(
    resolved: &[PathBuf],
    summary: &SoupSummary,
    use_ema: bool,
    elapsed: f64,
    recal: Option<&RecalInfo>,
    out: Out,
) {
    let resolved_paths: Vec<String> = resolved.iter().map(json::path).collect();
    let source_names: Vec<&'static str> = summary.sources.iter().map(|s| s.as_str()).collect();
    let mut rec = json!({
        "event": "done",
        "path": json::path(&summary.output),
        "inputs": resolved_paths,
        "weights": summary.weights,
        "sources": source_names,
        "arch": summary.arch,
        "task": summary.task.as_str(),
        "tensors": summary.tensors_written,
        "float_tensors": summary.float_tensors,
        "non_float_tensors": summary.non_float_tensors,
        "use_ema": use_ema,
        "fused": summary.fused,
        "bytes": summary.bytes,
        "seconds": elapsed,
    });
    if let Some(r) = recal {
        rec["recalibrated_layers"] = json!(r.layers);
        rec["recalibrated_batches"] = json!(r.batches);
        rec["recalibrated_images"] = json!(r.images);
        rec["device"] = json!(r.device);
    }
    out.record(&rec);

    let parts: Vec<String> = resolved
        .iter()
        .zip(&summary.weights)
        .zip(&summary.sources)
        .map(|((p, w), src)| format!("{} ({:.3}, {})", json::path(p), w, src.as_str()))
        .collect();
    let noun = |n: usize, s: &'static str, p: &'static str| if n == 1 { s } else { p };
    if let Some(r) = recal {
        out.human(format!(
            "Souped {} models → {} ({}, {}, {} tensors, {:.1} MB in {:.2}s)\n  inputs: {}\n  recalibrated: {} BN {} over {} {} ({} {}) at {}px on {}",
            resolved.len(),
            json::path(&summary.output),
            summary.arch,
            if summary.fused { "fused" } else { "unfused" },
            summary.tensors_written,
            summary.bytes as f64 / 1e6,
            elapsed,
            parts.join(" + "),
            r.layers,
            noun(r.layers, "layer", "layers"),
            r.batches,
            noun(r.batches, "batch", "batches"),
            r.images,
            noun(r.images, "image", "images"),
            r.imgsz,
            r.device,
        ));
    } else {
        out.human(format!(
            "Souped {} models → {} ({}, {}, {} tensors, {:.1} MB in {:.2}s)\n  inputs: {}",
            resolved.len(),
            json::path(&summary.output),
            summary.arch,
            if summary.fused { "fused" } else { "unfused" },
            summary.tensors_written,
            summary.bytes as f64 / 1e6,
            elapsed,
            parts.join(" + "),
        ));
    }
}

#[cfg(test)]
mod tests {
    use folo_nn::io::{FileKind, ModelConfig};

    use super::*;
    use crate::output::ExitCode;

    fn base_recal_args() -> WeightsSoupArgs {
        WeightsSoupArgs {
            inputs: vec![PathBuf::from("missing_a.folo"), PathBuf::from("missing_b.folo")],
            output: PathBuf::from("out.folo"),
            weights: None,
            no_ema: false,
            fuse_bn: false,
            recalibrate_data: Some(PathBuf::from("missing_dataset")),
            format: None,
            recalibrate_batches: None,
            batch: None,
            imgsz: None,
            device: Some("cpu".into()),
            workers: Some(0),
            seed: None,
        }
    }

    #[test]
    fn recalibration_validates_flags_upfront_before_opening_models_or_data() {
        for (mut args, want_exit, want_code, needle) in [
            (
                WeightsSoupArgs { recalibrate_data: Some(PathBuf::new()), ..base_recal_args() },
                ExitCode::Usage,
                "usage",
                "--recalibrate-data",
            ),
            (
                WeightsSoupArgs { recalibrate_batches: Some(0), ..base_recal_args() },
                ExitCode::Usage,
                "usage",
                "--recalibrate-batches",
            ),
            (WeightsSoupArgs { batch: Some(0), ..base_recal_args() }, ExitCode::Usage, "usage", "--batch"),
            (WeightsSoupArgs { imgsz: Some(32), ..base_recal_args() }, ExitCode::Usage, "usage", "--imgsz"),
            (WeightsSoupArgs { imgsz: Some(33), ..base_recal_args() }, ExitCode::Usage, "usage", "--imgsz"),
            (WeightsSoupArgs { imgsz: Some(0), ..base_recal_args() }, ExitCode::Usage, "usage", "--imgsz"),
            (WeightsSoupArgs { imgsz: Some(8224), ..base_recal_args() }, ExitCode::Usage, "usage", "--imgsz"),
            (
                WeightsSoupArgs { device: Some("bogus".into()), ..base_recal_args() },
                ExitCode::Usage,
                "invalid_config",
                "device",
            ),
        ] {
            args.inputs = vec![PathBuf::from("nonexistent_a.folo"), PathBuf::from("nonexistent_b.folo")];
            let err = soup(args, Out { json: true }).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (want_exit, want_code), "{err:?}");
            assert!(err.message.contains(needle), "expected `{needle}` in `{}`", err.message);
        }
    }

    #[test]
    fn update_soup_provenance_preserves_fields_and_records_recalibration() {
        let mut meta = Metadata::new(
            FileKind::Weights,
            ModelConfig::new("n", 2).unwrap(),
            vec!["cat".into(), "dog".into()],
            64,
        )
        .unwrap();
        meta.extra.insert(
            "folo.soup".into(),
            r#"{"inputs":["a.folo","b.folo"],"weights":[0.5,0.5],"sources":["ema","ema"],"use_ema":true,"fuse_bn":false}"#
                .into(),
        );
        let report = BnRecalReport { layers: 59, batches: 4, images: 32, restored_on_nonfinite: false };
        update_soup_provenance(&mut meta, true, &report, 64, 8, 7);
        let parsed: serde_json::Value = serde_json::from_str(&meta.extra["folo.soup"]).unwrap();
        assert_eq!(parsed["inputs"], json!(["a.folo", "b.folo"]));
        assert_eq!(parsed["weights"], json!([0.5, 0.5]));
        assert_eq!(parsed["sources"], json!(["ema", "ema"]));
        assert_eq!(parsed["use_ema"], json!(true));
        assert_eq!(parsed["fuse_bn"], json!(true));
        assert_eq!(
            parsed["bn_recalibrate"],
            json!({ "layers": 59, "batches": 4, "images": 32, "imgsz": 64, "batch": 8, "seed": 7 })
        );
    }
}

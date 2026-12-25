//! `folo weights soup`: weighted linear averaging of two or more compatible `.folo` files,
//! with opt-in SWA BatchNorm running-statistics recalibration (`--recalibrate-data`) and
//! opt-in Greedy Validation-Guided Model Soup (`--greedy-data`, Wortsman et al. ICML 2022).

mod greedy;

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
use serde_json::{Value, json};

use crate::bench::{io_err, rt_err, usage_err};
use crate::cli::{FormatArg, WeightsSoupArgs, bounds};
use crate::engine::{engine_error, open_dataset_splits_path};
use crate::output::{CliError, Out};

use greedy::{GreedyConfig, GreedyRecalConfig, GreedyReport};

pub(super) const DEFAULT_RECAL_BATCHES: usize = 64;
pub(super) const DEFAULT_SOUP_BATCH: u32 = 16;
pub(super) const DEFAULT_RECAL_SEED: u64 = 0;
pub(super) const DEFAULT_GREEDY_MIN_DELTA: f64 = 0.0;

pub(super) struct RecalInfo {
    pub(super) layers: usize,
    pub(super) batches: usize,
    pub(super) images: usize,
    pub(super) imgsz: u32,
    pub(super) device: String,
}

pub(super) struct RecalProvenance {
    pub(super) report: BnRecalReport,
    pub(super) imgsz: u32,
    pub(super) batch: u32,
    pub(super) seed: u64,
}

pub(super) fn soup_nn_err(e: folo_nn::Error) -> CliError {
    match e {
        folo_nn::Error::Io { path, source } => io_err(format!("{path}: {source}")),
        other => rt_err("invalid_weights", other.to_string()),
    }
}

pub(super) fn check_recal_imgsz(imgsz: u32, from: &str) -> Result<(), CliError> {
    if bounds::RECAL_IMGSZ.contains_u64(u64::from(imgsz)) {
        return Ok(());
    }
    Err(usage_err(format!("{from} {imgsz} must be a multiple of 32 in 64..={}", bounds::INFER_IMGSZ_MAX)))
}

pub(super) fn check_greedy_imgsz(imgsz: u32, from: &str) -> Result<(), CliError> {
    if bounds::INFER_IMGSZ.contains_u64(u64::from(imgsz)) {
        return Ok(());
    }
    Err(usage_err(format!("{from} {imgsz} must be a multiple of 32 in 32..={}", bounds::INFER_IMGSZ_MAX)))
}

pub(super) fn validate_device_syntax(s: &str) -> Result<(), CliError> {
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

/// Precheck that every resolved input is an unpacked, unquantized detection `.folo` file (and unfused when
/// `require_unfused` is set). Returns each file's stored `folo.imgsz` and drops all open handles before
/// returning.
pub(super) fn precheck_detectors(
    resolved: &[PathBuf],
    require_unfused: bool,
    mode_flag: &str,
) -> Result<Vec<u32>, CliError> {
    let mut stored_imgszs = Vec::with_capacity(resolved.len());
    for path in resolved {
        let file = FoloFile::open(path).map_err(soup_nn_err)?;
        if file.is_packed() {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "{}: cannot average or evaluate LUT-packed weights; model soup requires unpacked \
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
                    "{}: cannot average or evaluate int8-quantized weights (`folo.quant` is present); \
                     model soup requires unquantized floating-point checkpoints or weights",
                    json::path(path)
                ),
            )
            .hint("pass unquantized floating-point checkpoints or weights files"));
        }
        let Some(det_meta) = meta.as_detect() else {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "{mode_flag} only supports detection models, but {} has task `{}`",
                    json::path(path),
                    meta.task(),
                ),
            )
            .hint(format!("omit {mode_flag} when souping non-detector models")));
        };
        if require_unfused && det_meta.fused {
            return Err(rt_err(
                "invalid_weights",
                format!(
                    "cannot recalibrate BatchNorm on fused weights {}: Conv+BN layers are already folded",
                    json::path(path)
                ),
            )
            .hint("pass unfused checkpoints or weights files, or omit --recalibrate-data"));
        }
        stored_imgszs.push(det_meta.imgsz);
    }
    Ok(stored_imgszs)
}

pub(super) fn check_recal_report(report: &BnRecalReport) -> Result<(), CliError> {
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
    Ok(())
}

pub(super) fn update_soup_provenance(
    meta: &mut Metadata,
    fuse_bn: bool,
    recal: Option<&RecalProvenance>,
    greedy: Option<&Value>,
) {
    let mut obj = meta
        .extra
        .get("folo.soup")
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| match v {
            Value::Object(m) => Some(m),
            _ => None,
        })
        .unwrap_or_default();
    obj.insert("fuse_bn".into(), json!(fuse_bn));
    if let Some(r) = recal {
        obj.insert(
            "bn_recalibrate".into(),
            json!({
                "layers": r.report.layers,
                "batches": r.report.batches,
                "images": r.report.images,
                "imgsz": r.imgsz,
                "batch": r.batch,
                "seed": r.seed,
            }),
        );
    }
    if let Some(g) = greedy {
        obj.insert("greedy".into(), g.clone());
    }
    meta.extra.insert(
        "folo.soup".into(),
        serde_json::to_string(&Value::Object(obj)).expect("soup provenance serializes"),
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_and_save_detector(
    detector: &mut Detector,
    out_meta: &mut Metadata,
    summary: &mut SoupSummary,
    output: &Path,
    fuse_bn: bool,
    recal: Option<&RecalProvenance>,
    greedy: Option<&Value>,
    stage_label: &str,
) -> Result<(), CliError> {
    if !detector.device().is_cpu() {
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
                        "{} tensor `{}` contains non-finite values after {stage_label}",
                        if fuse_bn { "fused" } else { "souped" },
                        nt.name
                    ),
                ));
            }
        }
    }

    out_meta.fused = detector.is_fused();
    update_soup_provenance(out_meta, fuse_bn, recal, greedy);

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| io_err(format!("{}: {e}", json::path(parent))))?;
    }
    save_weights(output, out_meta, detector).map_err(soup_nn_err)?;
    let bytes = std::fs::metadata(output).map_err(|e| io_err(format!("{}: {e}", json::path(output))))?.len();

    summary.output = output.to_path_buf();
    summary.tensors_written = named.len();
    summary.fused = detector.is_fused();
    summary.bytes = bytes;
    Ok(())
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
    check_recal_report(&report)?;

    let recal_prov = RecalProvenance { report, imgsz, batch, seed };
    finalize_and_save_detector(
        &mut detector,
        &mut out_meta,
        &mut summary,
        output,
        fuse_bn,
        Some(&recal_prov),
        None,
        "BatchNorm recalibration",
    )?;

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

fn parse_raw_weights(weights: Option<Vec<f32>>, n_inputs: usize) -> Result<Vec<f32>, CliError> {
    match weights {
        Some(ws) => {
            if ws.len() != n_inputs {
                return Err(usage_err(format!(
                    "--weights has {} value(s), but {n_inputs} input files were given",
                    ws.len()
                ))
                .hint("pass one positive weight per input file, e.g. `--weights 0.6,0.4`"));
            }
            for &w in &ws {
                if !w.is_finite() || w <= 0.0 {
                    return Err(usage_err(format!("--weights values must be finite and > 0, got {w}")));
                }
            }
            Ok(ws)
        }
        None => Ok(vec![1.0; n_inputs]),
    }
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

    let use_ema = !args.no_ema;
    let mut resolved = Vec::with_capacity(args.inputs.len());

    if let Some(greedy_data) = args.greedy_data {
        // Validate greedy (and optional recalibration) flags upfront before resolving inputs or scanning data.
        if args.weights.is_some() {
            return Err(usage_err("--weights cannot be used with --greedy-data")
                .hint("greedy model soup always builds equal-weight subsets"));
        }
        if greedy_data.as_os_str().is_empty() {
            return Err(usage_err("--greedy-data path must not be empty"));
        }
        let min_delta = args.greedy_min_delta.unwrap_or(DEFAULT_GREEDY_MIN_DELTA);
        if !bounds::UNIT_INTERVAL.contains_f64(min_delta) {
            return Err(usage_err(format!("--greedy-min-delta must be finite in 0..=1, got {min_delta}")));
        }
        let recal_cfg = match args.recalibrate_data {
            Some(recal_data) => {
                if recal_data.as_os_str().is_empty() {
                    return Err(usage_err("--recalibrate-data path must not be empty"));
                }
                let batches = args.recalibrate_batches.unwrap_or(DEFAULT_RECAL_BATCHES);
                if !bounds::POSITIVE_INT.contains_u64(batches as u64) {
                    return Err(usage_err("--recalibrate-batches must be at least 1"));
                }
                Some(GreedyRecalConfig {
                    data: recal_data,
                    batches,
                    seed: args.seed.unwrap_or(DEFAULT_RECAL_SEED),
                })
            }
            None => None,
        };
        let batch = args.batch.unwrap_or(DEFAULT_SOUP_BATCH);
        if !bounds::POSITIVE_INT.contains_u64(u64::from(batch)) {
            return Err(usage_err("--batch must be at least 1"));
        }
        if let Some(sz) = args.imgsz {
            if recal_cfg.is_some() {
                check_recal_imgsz(sz, "--imgsz")?;
            } else {
                check_greedy_imgsz(sz, "--imgsz")?;
            }
        }
        let device_spec = args.device.as_deref().unwrap_or("auto");
        validate_device_syntax(device_spec)?;

        for input in &args.inputs {
            resolved.push(super::resolve(input)?);
        }

        let cfg = GreedyConfig {
            output: &args.output,
            use_ema,
            fuse_bn: args.fuse_bn,
            greedy_data: &greedy_data,
            min_delta,
            half: args.half,
            format: args.format.unwrap_or(FormatArg::Auto),
            batch,
            explicit_imgsz: args.imgsz,
            device_spec,
            workers: args.workers,
            recal: recal_cfg.as_ref(),
        };
        let outcome = greedy::run_greedy(&resolved, &cfg)?;
        emit_done(
            &outcome.selected_paths,
            &outcome.summary,
            use_ema,
            outcome.elapsed,
            outcome.recal.as_ref(),
            Some(&outcome.report),
            out,
        );
        return Ok(());
    }

    let raw_weights = parse_raw_weights(args.weights, args.inputs.len())?;

    if let Some(recal_data) = args.recalibrate_data {
        // Validate recalibration CLI args upfront before resolving inputs or scanning the dataset.
        if recal_data.as_os_str().is_empty() {
            return Err(usage_err("--recalibrate-data path must not be empty"));
        }
        let recal_batches = args.recalibrate_batches.unwrap_or(DEFAULT_RECAL_BATCHES);
        if !bounds::POSITIVE_INT.contains_u64(recal_batches as u64) {
            return Err(usage_err("--recalibrate-batches must be at least 1"));
        }
        let batch = args.batch.unwrap_or(DEFAULT_SOUP_BATCH);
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
        precheck_detectors(&resolved, true, "--recalibrate-data")?;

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
        emit_done(&resolved, &summary, use_ema, elapsed, Some(&recal), None, out);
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

    emit_done(&resolved, &summary, use_ema, elapsed, None, None, out);
    Ok(())
}

fn emit_done(
    included: &[PathBuf],
    summary: &SoupSummary,
    use_ema: bool,
    elapsed: f64,
    recal: Option<&RecalInfo>,
    greedy: Option<&GreedyReport>,
    out: Out,
) {
    let included_paths: Vec<String> = included.iter().map(json::path).collect();
    let source_names: Vec<&'static str> = summary.sources.iter().map(|s| s.as_str()).collect();
    let mut rec = json!({
        "event": "done",
        "path": json::path(&summary.output),
        "inputs": included_paths,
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
    if let Some(g) = greedy {
        rec["device"] = json!(g.device);
        rec["greedy"] = g.to_json();
    }
    out.record(&rec);

    let parts: Vec<String> = included
        .iter()
        .zip(&summary.weights)
        .zip(&summary.sources)
        .map(|((p, w), src)| format!("{} ({:.3}, {})", json::path(p), w, src.as_str()))
        .collect();
    let noun = |n: usize, s: &'static str, p: &'static str| if n == 1 { s } else { p };
    let recal_line = recal.map(|r| {
        format!(
            "\n  recalibrated: {} BN {} over {} {} ({} {}) at {}px on {}",
            r.layers,
            noun(r.layers, "layer", "layers"),
            r.batches,
            noun(r.batches, "batch", "batches"),
            r.images,
            noun(r.images, "image", "images"),
            r.imgsz,
            r.device,
        )
    });
    if let Some(g) = greedy {
        out.human(format!(
            "Greedy-souped {}/{} models → {} ({}, {}, {} tensors, {:.1} MB in {:.2}s)\n  selected: {}\n  greedy: mAP50-95 {:.4} → {:.4} ({:+.4}, min_delta={:.4}) across {} candidates on {} val {} at {}px ({} on {}){}",
            included.len(),
            g.candidates.len(),
            json::path(&summary.output),
            summary.arch,
            if summary.fused { "fused" } else { "unfused" },
            summary.tensors_written,
            summary.bytes as f64 / 1e6,
            elapsed,
            parts.join(" + "),
            g.best_single_map50_95,
            g.final_map50_95,
            g.delta_map50_95,
            g.min_delta,
            g.candidates.len(),
            g.val_images,
            noun(g.val_images, "image", "images"),
            g.imgsz,
            g.eval_dtype,
            g.device,
            recal_line.as_deref().unwrap_or(""),
        ));
    } else {
        out.human(format!(
            "Souped {} models → {} ({}, {}, {} tensors, {:.1} MB in {:.2}s)\n  inputs: {}{}",
            included.len(),
            json::path(&summary.output),
            summary.arch,
            if summary.fused { "fused" } else { "unfused" },
            summary.tensors_written,
            summary.bytes as f64 / 1e6,
            elapsed,
            parts.join(" + "),
            recal_line.as_deref().unwrap_or(""),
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
            greedy_data: None,
            greedy_min_delta: None,
            half: false,
            format: None,
            recalibrate_batches: None,
            batch: None,
            imgsz: None,
            device: Some("cpu".into()),
            workers: Some(0),
            seed: None,
        }
    }

    fn base_greedy_args() -> WeightsSoupArgs {
        WeightsSoupArgs {
            recalibrate_data: None,
            greedy_data: Some(PathBuf::from("missing_val_dataset")),
            ..base_recal_args()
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
    fn greedy_validates_flags_upfront_before_opening_models_or_data() {
        for (mut args, want_exit, want_code, needle) in [
            (
                WeightsSoupArgs { greedy_data: Some(PathBuf::new()), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--greedy-data",
            ),
            (
                WeightsSoupArgs { weights: Some(vec![0.5, 0.5]), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--weights",
            ),
            (
                WeightsSoupArgs { greedy_min_delta: Some(-0.01), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--greedy-min-delta",
            ),
            (
                WeightsSoupArgs { greedy_min_delta: Some(1.01), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--greedy-min-delta",
            ),
            (
                WeightsSoupArgs { greedy_min_delta: Some(f64::NAN), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--greedy-min-delta",
            ),
            (
                WeightsSoupArgs { greedy_min_delta: Some(f64::INFINITY), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--greedy-min-delta",
            ),
            (WeightsSoupArgs { batch: Some(0), ..base_greedy_args() }, ExitCode::Usage, "usage", "--batch"),
            (WeightsSoupArgs { imgsz: Some(0), ..base_greedy_args() }, ExitCode::Usage, "usage", "--imgsz"),
            (WeightsSoupArgs { imgsz: Some(33), ..base_greedy_args() }, ExitCode::Usage, "usage", "--imgsz"),
            (
                WeightsSoupArgs { imgsz: Some(8224), ..base_greedy_args() },
                ExitCode::Usage,
                "usage",
                "--imgsz",
            ),
            (
                WeightsSoupArgs {
                    recalibrate_data: Some(PathBuf::from("recal_ds")),
                    imgsz: Some(32),
                    ..base_greedy_args()
                },
                ExitCode::Usage,
                "usage",
                "--imgsz",
            ),
            (
                WeightsSoupArgs {
                    recalibrate_data: Some(PathBuf::from("recal_ds")),
                    recalibrate_batches: Some(0),
                    ..base_greedy_args()
                },
                ExitCode::Usage,
                "usage",
                "--recalibrate-batches",
            ),
            (
                WeightsSoupArgs { device: Some("bogus".into()), ..base_greedy_args() },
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
    fn update_soup_provenance_preserves_fields_and_records_recal_and_greedy() {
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
        let recal = RecalProvenance {
            report: BnRecalReport { layers: 59, batches: 4, images: 32, restored_on_nonfinite: false },
            imgsz: 64,
            batch: 8,
            seed: 7,
        };
        let greedy = json!({
            "min_delta": 0.0,
            "selected": ["a.folo", "b.folo"],
            "best_single_map50_95": 0.4,
            "final_map50_95": 0.45,
            "delta_map50_95": 0.05,
        });
        update_soup_provenance(&mut meta, true, Some(&recal), Some(&greedy));
        let parsed: Value = serde_json::from_str(&meta.extra["folo.soup"]).unwrap();
        assert_eq!(parsed["inputs"], json!(["a.folo", "b.folo"]));
        assert_eq!(parsed["weights"], json!([0.5, 0.5]));
        assert_eq!(parsed["sources"], json!(["ema", "ema"]));
        assert_eq!(parsed["use_ema"], json!(true));
        assert_eq!(parsed["fuse_bn"], json!(true));
        assert_eq!(
            parsed["bn_recalibrate"],
            json!({ "layers": 59, "batches": 4, "images": 32, "imgsz": 64, "batch": 8, "seed": 7 })
        );
        assert_eq!(parsed["greedy"], greedy);
    }
}

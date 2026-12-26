//! `folo profile`: measure `fast`, `balanced`, and `accurate` presets on the actual device and checkpoint
//! to recommend the best feasible preset for an optional latency budget.

use std::path::Path;

use folo_api::{EffectiveInference, InferenceProfileReport};
use folo_vision::Predictor;
use folo_vision::predict::PredictConfig;
use folo_vision::preset::{PresetOverrides, ProfileConfig, profile_predictor};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{ProfileArgs, bounds};
use crate::engine::engine_error;
use crate::output::{CliError, Out};

use super::{check_pos, check_unit, invalid_config, open_model};

/// A positive flag, its explicit negative counterpart, or no override.
pub(super) fn toggle(on: bool, off: bool) -> Option<bool> {
    if on {
        Some(true)
    } else if off {
        Some(false)
    } else {
        None
    }
}

pub(super) fn check_budget_ms(command: &str, v: f64) -> Result<(), CliError> {
    if bounds::POSITIVE_FLOAT.contains_f64(v) {
        return Ok(());
    }
    Err(invalid_config(command, format!("--budget-ms must be finite and > 0, got {v}")))
}

fn check_profile_args(args: &ProfileArgs) -> Result<(), CliError> {
    if let Some(b) = args.budget_ms {
        check_budget_ms("profile", b)?;
    }
    if let Some(c) = args.conf {
        check_unit("profile", "--conf", c)?;
    }
    if let Some(m) = args.max_det {
        check_pos("profile", "--max-det", u64::from(m))?;
    }
    super::check_imgsz("profile", args.imgsz, bounds::INFER_IMGSZ)?;
    if let Some(w) = args.warmup
        && !bounds::PROFILE_WARMUP.contains_u64(w as u64)
    {
        return Err(invalid_config(
            "profile",
            format!("--warmup must be in 0..={}, got {w}", folo_vision::preset::MAX_PROFILE_WARMUP),
        ));
    }
    if let Some(r) = args.repeats
        && !bounds::PROFILE_REPEATS.contains_u64(r as u64)
    {
        return Err(invalid_config(
            "profile",
            format!("--repeats must be in 1..={}, got {r}", folo_vision::preset::MAX_PROFILE_REPEATS),
        ));
    }
    for path in &args.images {
        check_probe_path(path)?;
    }
    Ok(())
}

fn check_probe_path(path: &Path) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Err(usage_err("--image path must not be empty"));
    }
    let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            not_found_err("path_not_found", format!("{} does not exist", folo_api::json::path(path)))
        }
        _ => io_err(format!("cannot read {}: {e}", folo_api::json::path(path))),
    })?;
    if !meta.is_file() {
        return Err(usage_err(format!("--image {} is not a file", folo_api::json::path(path)))
            .hint("pass one or more image files to --image"));
    }
    Ok(())
}

pub(super) fn format_effective_line(eff: &EffectiveInference) -> String {
    let preset = eff.preset.map_or("custom", |p| p.as_str());
    let canvas = if eff.rect { "rect" } else { "square" };
    let edges = if eff.refine_edges { "edges=on" } else { "edges=off" };
    let mut line = format!(
        "preset {preset} ({}, {canvas} {}px, head {}, conf {:.3}, iou {:.2}, fusion {}, score {}, {edges})",
        eff.checkpoint_profile, eff.imgsz, eff.head, eff.conf, eff.iou, eff.fusion, eff.score
    );
    if !eff.overrides.is_empty() {
        line.push_str(&format!(" [overrides: {}]", eff.overrides.join(", ")));
    }
    line
}

pub(super) fn print_effective_human(out: Out, eff: &EffectiveInference) {
    out.human(format_effective_line(eff));
    for note in &eff.notes {
        out.human(format!("note: {note}"));
    }
}

fn format_budget_ms(budget: f64) -> String {
    if budget >= 1.0 {
        let s = format!("{budget:.1}");
        if s.parse::<f64>() == Ok(budget) {
            return format!("{s} ms");
        }
    } else if budget >= 0.05 {
        let s = format!("{budget:.2}");
        if s.parse::<f64>() == Ok(budget) {
            return format!("{s} ms");
        }
    }
    format!("{budget} ms")
}

fn format_latency_ms(ms: f64, budget: Option<f64>) -> String {
    if ms >= 0.05 {
        let s = format!("{ms:.2}");
        let contradicts =
            budget.is_some_and(|b| s.parse::<f64>().is_ok_and(|displayed| (ms <= b) != (displayed <= b)));
        if !contradicts {
            return format!("{s}ms");
        }
    }
    format!("{ms}ms")
}

pub(super) fn print_profile_human(out: Out, report: &InferenceProfileReport) {
    let budget = report.budget_ms.map_or_else(|| "none".to_string(), format_budget_ms);
    out.human(format!(
        "profile {} on {} ({}, task {}, probe {}x{} {}, warmup {}, repeats {}, budget {budget})",
        report.arch,
        report.device,
        report.precision,
        report.task.as_str(),
        report.probe_size.width,
        report.probe_size.height,
        report.probe_source,
        report.warmup,
        report.repeats,
    ));
    out.human(format!(
        "  {:<10} {:>9} {:>9} {:>9} {:>7} {:>7} {:>7} {:>6} {:>6}  settings",
        "preset", "median", "p90", "p95", "pre", "inf", "post", "dets", "budget"
    ));
    for entry in &report.presets {
        let marker = if entry.preset == report.selected {
            "*"
        } else if entry.preset == report.recommended {
            "+"
        } else {
            " "
        };
        let label = format!("{marker}{}", entry.preset.as_str());
        let ok = match entry.meets_budget {
            Some(true) => "ok",
            Some(false) => "over",
            None => "-",
        };
        let eff = &entry.effective;
        let edges = if eff.refine_edges { "+edges" } else { "" };
        let settings =
            format!("head={} fusion={} score={} iou={:.2}{edges}", eff.head, eff.fusion, eff.score, eff.iou);
        let median = format_latency_ms(entry.median_ms, report.budget_ms);
        let p90 = format_latency_ms(entry.p90_ms, report.budget_ms);
        let p95 = format_latency_ms(entry.p95_ms, report.budget_ms);
        out.human(format!(
            "  {label:<10} {:>9} {:>9} {:>9} {:>5.2}ms {:>5.2}ms {:>5.2}ms {:>6.1} {:>6}  {settings}",
            median,
            p90,
            p95,
            entry.preprocess_ms,
            entry.inference_ms,
            entry.postprocess_ms,
            entry.mean_detections,
            ok,
        ));
    }
    if report.overridden {
        out.human(format!(
            "recommended: {} · selected: {} (overridden) — {}",
            report.recommended, report.selected, report.reason
        ));
    } else {
        out.human(format!("recommended: {} — {}", report.recommended, report.reason));
    }
    if let Some(selected) = report.presets.iter().find(|e| e.preset == report.selected) {
        for note in &selected.effective.notes {
            out.human(format!("note: {note}"));
        }
    }
}

/// Profile the loaded model and return the warmed predictor for budgeted prediction.
pub(super) fn profile_model(
    model: folo_vision::Detector,
    cfg: &ProfileConfig,
    images: Option<&[folo_data::Image]>,
) -> Result<(Predictor, InferenceProfileReport), folo_vision::Error> {
    let imgsz = cfg.overrides.imgsz.unwrap_or(model.imgsz());
    let mut predictor = Predictor::from_detector(model, PredictConfig { imgsz, ..Default::default() })?;
    let report = profile_predictor(&mut predictor, images, cfg)?;
    Ok((predictor, report))
}

pub fn profile(args: ProfileArgs, out: Out) -> Result<(), CliError> {
    let eng = |e| engine_error("profile", e);
    check_profile_args(&args)?;

    let probe_images = if args.images.is_empty() {
        None
    } else {
        let mut imgs = Vec::with_capacity(args.images.len());
        for path in &args.images {
            let img = folo_data::read_image(path).map_err(|e| {
                rt_err("image_decode_failed", format!("cannot decode {}: {e}", folo_api::json::path(path)))
            })?;
            imgs.push(img);
        }
        Some(imgs)
    };

    let shape = format!("profile imgsz {:?} head {:?} task {:?}", args.imgsz, args.head, args.task);
    let model = open_model("profile", &args.model, &args.runtime, &shape)?;
    let cfg = ProfileConfig {
        budget_ms: args.budget_ms,
        override_preset: args.preset.map(Into::into),
        task: args.task.into(),
        overrides: PresetOverrides {
            imgsz: args.imgsz,
            rect: toggle(args.rect, args.square),
            conf: args.conf,
            max_det: args.max_det.map(|m| m as usize),
            head: args.head.map(Into::into),
            ..PresetOverrides::default()
        },
        warmup: args.warmup,
        repeats: args.repeats,
        model_id: None,
        device_label: None,
    };

    let (_, report) = profile_model(model, &cfg, probe_images.as_deref()).map_err(eng)?;
    out.record(&report);
    print_profile_human(out, &report);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{format_budget_ms, format_latency_ms};

    #[test]
    fn format_budget_ms_preserves_sub_tenth_budgets() {
        assert_eq!(format_budget_ms(10.0), "10.0 ms");
        assert_eq!(format_budget_ms(0.25), "0.25 ms");
        assert_eq!(format_budget_ms(0.0001), "0.0001 ms");
        assert_eq!(format_budget_ms(0.9999999), "0.9999999 ms");
    }

    #[test]
    fn format_latency_ms_never_contradicts_budget() {
        assert_eq!(format_latency_ms(1.234, Some(10.0)), "1.23ms");
        assert_eq!(format_latency_ms(0.0045, Some(0.004)), "0.0045ms");
        assert_eq!(format_latency_ms(1.004, Some(1.0)), "1.004ms");
    }
}

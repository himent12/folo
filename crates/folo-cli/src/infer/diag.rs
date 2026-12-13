//! Per-image detection error diagnosis for `folo val --diagnostics` / `--worst <N>`, on top of
//! `folo_vision::eval::{diagnose_image, worst_images}`.

use std::path::Path;

use folo_data::FileDataset;
use folo_vision::eval::{ImageDiagnostics, diagnose_image, worst_images};
use folo_vision::{Detection, Truth, Xyxy};
use serde_json::{Value, json};

use crate::cli::ValArgs;
use crate::output::CliError;

use super::{check_pos, check_unit, invalid_config};

/// Defaults for per-image error diagnosis (`--worst` and `EvalConfig::default()` thresholds).
pub const DEFAULT_WORST: usize = 10;
pub const DEFAULT_DIAG_CONF: f32 = 0.25;
pub const DEFAULT_DIAG_TP_IOU: f32 = 0.50;
pub const DEFAULT_DIAG_BG_IOU: f32 = 0.10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DiagSettings {
    pub worst: usize,
    pub conf: f32,
    pub tp_iou: f32,
    pub bg_iou: f32,
    pub coco_compatible: bool,
}

/// Validates `--diagnostics` / `--worst` / `--diag-*` upfront before opening any model or dataset.
pub(super) fn check_diag_args(args: &ValArgs) -> Result<Option<DiagSettings>, CliError> {
    if !(args.diagnostics || args.worst.is_some()) {
        if args.diag_conf.is_some() || args.diag_tp_iou.is_some() || args.diag_bg_iou.is_some() {
            return Err(invalid_config(
                "val",
                "--diag-conf, --diag-tp-iou and --diag-bg-iou require --diagnostics or --worst",
            ));
        }
        return Ok(None);
    }
    let worst = args.worst.unwrap_or(DEFAULT_WORST);
    check_pos("val", "--worst", worst as u64)?;
    let (conf, tp_iou, bg_iou) = (
        args.diag_conf.unwrap_or(DEFAULT_DIAG_CONF),
        args.diag_tp_iou.unwrap_or(DEFAULT_DIAG_TP_IOU),
        args.diag_bg_iou.unwrap_or(DEFAULT_DIAG_BG_IOU),
    );
    for (flag, v) in [("--diag-conf", conf), ("--diag-tp-iou", tp_iou), ("--diag-bg-iou", bg_iou)] {
        check_unit("val", flag, v)?;
    }
    if bg_iou > tp_iou {
        return Err(invalid_config(
            "val",
            format!("--diag-bg-iou ({bg_iou}) must not exceed --diag-tp-iou ({tp_iou})"),
        ));
    }
    Ok(Some(DiagSettings { worst, conf, tp_iou, bg_iou, coco_compatible: args.coco }))
}

pub(super) struct DiagOutput {
    pub json: Value,
    pub lines: Vec<String>,
}

/// Diagnoses every evaluated image in `detections` against `part`'s ground truths in original-image pixel coords.
pub(super) fn compute(
    part: &FileDataset,
    root: &Path,
    detections: &[(usize, Vec<Detection>)],
    s: DiagSettings,
) -> DiagOutput {
    let entries = part.entries();
    let diags: Vec<ImageDiagnostics> = detections
        .iter()
        .filter_map(|(img_idx, preds)| {
            let entry = entries.get(*img_idx)?;
            let (w, h) = entry.size.or_else(|| folo_data::probe_size(&entry.image).ok()).unwrap_or((1, 1));
            let (fw, fh) = (w as f32, h as f32);
            let truths: Vec<Truth> = entry
                .boxes
                .iter()
                .map(|b| {
                    let (cx, cy, hw, hh) = (b.cx * fw, b.cy * fh, b.w * fw * 0.5, b.h * fh * 0.5);
                    Truth { bbox: Xyxy::new(cx - hw, cy - hh, cx + hw, cy + hh), class: b.class }
                })
                .collect();
            Some(diagnose_image(
                *img_idx as u64,
                Some(folo_data::paths::relative_to(&entry.image, root)),
                preds,
                &truths,
                s.conf,
                s.tp_iou,
                s.bg_iou,
                s.coco_compatible,
            ))
        })
        .collect();

    let (mut c, mut f1_sum, mut tp_iou_sum) = ([0u64; 10], 0.0f64, 0.0f64);
    for d in &diags {
        let vals = [
            d.num_truths,
            d.num_preds,
            d.tp,
            d.fp,
            d.fn_count,
            d.localization_errors,
            d.class_confusions,
            d.duplicate_errors,
            d.background_fp,
            u32::from(d.total_errors() > 0),
        ];
        for (acc, v) in c.iter_mut().zip(vals) {
            *acc += u64::from(v);
        }
        f1_sum += f64::from(d.f1);
        tp_iou_sum += f64::from(d.mean_tp_iou) * f64::from(d.tp);
    }
    let [num_truths, num_preds, tp, fp, fn_count, loc, cls, dup, bg, failing] = c;
    let mean_f1 = if diags.is_empty() { 1.0 } else { (f1_sum / diags.len() as f64) as f32 };
    let mean_tp_iou = if tp > 0 { (tp_iou_sum / tp as f64) as f32 } else { 0.0 };
    let worst = worst_images(&diags, s.worst);

    let json = json!({
        "conf": s.conf, "tp_iou": s.tp_iou, "bg_iou": s.bg_iou,
        "images_diagnosed": diags.len(), "failing_images": failing,
        "summary": {
            "num_truths": num_truths, "num_preds": num_preds, "tp": tp, "fp": fp, "fn_count": fn_count,
            "localization_errors": loc, "class_confusions": cls, "duplicate_errors": dup, "background_fp": bg,
            "mean_f1": mean_f1, "mean_tp_iou": mean_tp_iou,
        },
        "worst_images": worst,
    });
    let mut lines = vec![format!(
        "Error diagnostics (conf {:.2}, TP IoU {:.2}, bg IoU {:.2}): {failing} / {} images with errors — TP {tp}, FP {fp} \
         (loc {loc}, cls {cls}, dup {dup}, bg {bg}), FN {fn_count}, mean F1 {mean_f1:.3}, mean TP IoU {mean_tp_iou:.3}",
        s.conf,
        s.tp_iou,
        s.bg_iou,
        diags.len(),
    )];
    if worst.is_empty() {
        lines.push("  no failing images".into());
    } else {
        lines.push(format!(
            "  {:<32} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>5} {:>5}",
            "worst image", "err", "TP", "FP", "FN", "loc", "cls", "dup", "bg", "F1"
        ));
        for d in &worst {
            let name = d.image_id.as_deref().unwrap_or("<image>");
            let n = name.chars().count();
            let shown = if n <= 32 {
                name.to_string()
            } else {
                format!("…{}", name.chars().skip(n - 31).collect::<String>())
            };
            lines.push(format!(
                "  {shown:<32} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>5} {:>5.2}",
                d.total_errors(),
                d.tp,
                d.fp,
                d.fn_count,
                d.localization_errors,
                d.class_confusions,
                d.duplicate_errors,
                d.background_fp,
                d.f1,
            ));
        }
    }
    DiagOutput { json, lines }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::output::ExitCode;

    #[test]
    fn check_diag_args_validates_thresholds_and_worst() {
        let parse = |extra: &[&str]| {
            let argv =
                ["folo", "val", "--model", "m", "--data", "d"].into_iter().chain(extra.iter().copied());
            let crate::cli::Command::Val(v) = crate::cli::Cli::try_parse_from(argv).unwrap().command else {
                panic!()
            };
            v
        };
        assert!(check_diag_args(&parse(&[])).unwrap().is_none());
        let d = check_diag_args(&parse(&["--diagnostics"])).unwrap().unwrap();
        assert_eq!((d.worst, d.conf, d.tp_iou, d.bg_iou), (10, 0.25, 0.50, 0.10));
        assert_eq!(check_diag_args(&parse(&["--worst", "5"])).unwrap().unwrap().worst, 5);

        for extra in [
            &["--worst", "0"][..],
            &["--diagnostics", "--diag-conf", "1.5"],
            &["--diagnostics", "--diag-tp-iou", "0.3", "--diag-bg-iou", "0.5"],
        ] {
            let err = check_diag_args(&parse(extra)).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{extra:?}");
        }
    }
}

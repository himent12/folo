//! CLI thresholds and human output for per-image detection error diagnosis.

use folo_server::store::{ValDiagConfig, ValDiagnostics};

use crate::cli::ValArgs;
use crate::output::CliError;

use super::{check_pos, check_unit, invalid_config};

/// Validates `--diagnostics` / `--worst` / `--diag-*` upfront before opening any model or dataset.
pub(super) fn check_diag_args(args: &ValArgs) -> Result<Option<ValDiagConfig>, CliError> {
    if !(args.diagnostics || args.worst.is_some()) {
        if args.diag_conf.is_some() || args.diag_tp_iou.is_some() || args.diag_bg_iou.is_some() {
            return Err(invalid_config(
                "val",
                "--diag-conf, --diag-tp-iou and --diag-bg-iou require --diagnostics or --worst",
            ));
        }
        return Ok(None);
    }
    // The CLI accepts any positive count. The HTTP request limit does not apply here.
    let defaults = ValDiagConfig::default();
    let worst = args.worst.unwrap_or(defaults.worst);
    check_pos("val", "--worst", worst as u64)?;
    let (conf, tp_iou, bg_iou) = (
        args.diag_conf.unwrap_or(defaults.conf),
        args.diag_tp_iou.unwrap_or(defaults.tp_iou),
        args.diag_bg_iou.unwrap_or(defaults.bg_iou),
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
    Ok(Some(ValDiagConfig { worst, conf, tp_iou, bg_iou }))
}

pub(super) fn human_lines(d: &ValDiagnostics) -> Vec<String> {
    let s = &d.summary;
    let mut lines = vec![format!(
        "Error diagnostics (conf {:.2}, TP IoU {:.2}, bg IoU {:.2}): {} / {} images with errors — TP {}, FP {} \
         (loc {}, cls {}, dup {}, bg {}), FN {}, mean F1 {:.3}, mean TP IoU {:.3}",
        d.conf,
        d.tp_iou,
        d.bg_iou,
        d.failing_images,
        d.images_diagnosed,
        s.tp,
        s.fp,
        s.localization_errors,
        s.class_confusions,
        s.duplicate_errors,
        s.background_fp,
        s.fn_count,
        s.mean_f1,
        s.mean_tp_iou,
    )];
    if d.worst_images.is_empty() {
        lines.push("  no failing images".into());
    } else {
        lines.push(format!(
            "  {:<32} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>5} {:>5}",
            "worst image", "err", "TP", "FP", "FN", "loc", "cls", "dup", "bg", "F1"
        ));
        for d in &d.worst_images {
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
    lines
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

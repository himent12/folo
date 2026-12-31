//! Partial transfer into the seeded training detector, including the startup log entries.

use std::path::Path;

use folo_api::LogLevel;
use folo_nn::Module;
use folo_nn::io::{ModelFile, Source};

use super::TrainConfig;
use crate::error::Result;
use crate::model::Detector;

pub(super) fn load(
    model: &Detector,
    cfg: &TrainConfig,
    path: &Path,
    file: &ModelFile,
) -> Result<Vec<(LogLevel, String)>> {
    let mut logs = Vec::new();
    let (report, class_report) =
        model.transfer_from_with_options(file, cfg.transfer_load_ema, cfg.transfer_match_classes)?;
    if cfg.lora_rank > 0 {
        super::lora::check_transfer(&report.missing)?;
    }
    if cfg.gauge_norm {
        let gn = super::apply_floor_gauge_norm(model)?;
        let rep = if gn.rep_layers_visited > 0 {
            format!(" ({}/{} WS-QARepConv3x3)", gn.rep_layers_rescaled, gn.rep_layers_visited)
        } else {
            String::new()
        };
        logs.push((
            LogLevel::Info,
            format!(
                "floor gauge norm: rescaled {}/{} channels across {}/{} Conv+BN layers{rep}",
                gn.channels_rescaled, gn.total_channels, gn.layers_rescaled, gn.layers_visited
            ),
        ));
    }
    let (sliced, total) = (class_report.map_or(0, |cr| cr.tensors_sliced), model.named_tensors().len());
    let kept = total.saturating_sub(report.loaded.len()).saturating_sub(sliced);
    let unused = report.skipped.len().saturating_sub(sliced);
    let src_note = if report.source == Source::Ema { " (EMA)" } else { "" };
    let mut line = format!(
        "transferred {} of {total} tensors{src_note} from {}",
        report.loaded.len(),
        folo_api::json::path(path)
    );
    if sliced > 0 {
        line.push_str(&format!(
            "; partially transferred {sliced} classification output tensors by class name"
        ));
    }
    if kept > 0 {
        line.push_str(&format!("; the other {kept} keep their fresh initialisation"));
        if unused > 0 {
            line.push_str(&format!(
                " ({unused} of the file's tensors were not used: another shape, such as the class outputs of \
                 another class list, or not part of this model)"
            ));
        }
    }
    logs.push((LogLevel::Info, line));
    if let Some(cr) = class_report
        && (cr.tensors_sliced > 0 || file.metadata().classes != model.classes())
    {
        let suffix = if cr.tensors_sliced > 0 {
            format!(" across {} classification output tensors", cr.tensors_sliced)
        } else {
            "; classification output tensors keep their fresh initialisation".into()
        };
        logs.push((
            LogLevel::Info,
            format!("matched {} of {} classes by name{suffix}", cr.matched_classes, cr.target_classes),
        ));
    }
    Ok(logs)
}

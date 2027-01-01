//! Partial transfer into the seeded training detector, including the startup log entries.

use std::path::Path;

use folo_api::LogLevel;
use folo_nn::Module;
use folo_nn::io::{ModelFile, SkipReason, Skipped, Source, is_class_output};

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
        let unused = unused_by_reason(&report.skipped, sliced);
        if !unused.is_empty() {
            line.push_str(&format!(" (not used from the file: {unused})"));
        }
    }
    logs.push((LogLevel::Info, line));
    logs.extend(resized_class_branch(model, file, &report.skipped).map(|line| (LogLevel::Info, line)));
    if let Some(cr) = class_report
        && (cr.tensors_sliced > 0
            || cr.tensors_incompatible > 0
            || file.metadata().classes != model.classes())
    {
        let suffix = match (cr.tensors_sliced, cr.tensors_incompatible) {
            (0, 0) => "; classification output tensors keep their fresh initialisation".into(),
            (0, n) => format!(
                ", but copied none of their outputs: {n} classification output tensors do not fit this model and \
                 keep their fresh initialisation"
            ),
            (n, 0) => format!(" across {n} classification output tensors"),
            (n, rest) => format!(
                " across {n} classification output tensors; {rest} more do not fit this model and keep their \
                 fresh initialisation"
            ),
        };
        logs.push((
            LogLevel::Info,
            format!("matched {} of {} classes by name{suffix}", cr.matched_classes, cr.target_classes),
        ));
    }
    Ok(logs)
}

/// Why tensors of the file were left out, with counts, such as `45 of another shape, 6 class outputs of another class
/// list`. The `sliced` class outputs of which rows were copied by class name do not count.
fn unused_by_reason(skipped: &[Skipped], sliced: usize) -> String {
    let count = |is: fn(&SkipReason) -> bool| skipped.iter().filter(|s| is(&s.reason)).count();
    let reasons = [
        (count(|r| matches!(r, SkipReason::ShapeMismatch { .. })), "of another shape"),
        (
            count(|r| matches!(r, SkipReason::ClassMismatch)).saturating_sub(sliced),
            "class outputs of another class list",
        ),
        (count(|r| matches!(r, SkipReason::DTypeMismatch { .. })), "of another number type"),
        (count(|r| matches!(r, SkipReason::NotInModel)), "not part of this model"),
    ];
    let parts: Vec<_> = reasons.iter().filter(|(n, _)| *n > 0).map(|(n, why)| format!("{n} {why}")).collect();
    parts.join(", ")
}

/// Says that more than the class outputs starts fresh when the V1 class branch of `model` has another width than that
/// of `file`. On Nano the width follows the class count (docs/MODEL.md §6.1), so a new class list is enough for this.
fn resized_class_branch(model: &Detector, file: &ModelFile, skipped: &[Skipped]) -> Option<String> {
    let (dst, src) = (model.as_v1()?.config(), &file.metadata().config);
    if src.is_v2() || src.scale != dst.scale {
        return None;
    }
    let hidden = skipped.iter().filter_map(|s| match &s.reason {
        SkipReason::ShapeMismatch { file, model }
            if s.name.starts_with("head.") && s.name.contains("cls.") && !is_class_output(&s.name) =>
        {
            Some((&s.name, file[0], model[0]))
        }
        _ => None,
    });
    let (_, there, here) = hidden.clone().find(|(name, ..)| *name == "head.cls.p3.pw1.conv.weight")?;
    Some(format!(
        "the class branch is {here} channels wide in this model and {there} in the file, so {} tensors of its hidden \
         layers do not fit and those layers start fresh too; `--set cls_channels={there}` keeps the file's width and \
         loads them",
        hidden.count()
    ))
}

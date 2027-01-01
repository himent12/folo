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
        let unused = unused_by_reason(&report.skipped, class_report.map_or(0, |cr| cr.sources_sliced));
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
        // With the same class list, partial loading copies whole outputs.
        let copied = cr.tensors_sliced + report.loaded.iter().filter(|n| is_class_output(n)).count();
        let suffix = match (copied, cr.tensors_incompatible) {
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
/// list`. The `sliced` class outputs of the file whose rows were copied by class name do not count.
fn unused_by_reason(skipped: &[Skipped], sliced: usize) -> String {
    let count = |is: fn(&SkipReason) -> bool| skipped.iter().filter(|s| is(&s.reason)).count();
    let class_outputs = count(|r| matches!(r, SkipReason::ClassMismatch)).saturating_sub(sliced);
    let biases = count(|r| matches!(r, SkipReason::BiasWithoutWeight));
    let plural = |n: usize, one: &'static str, many: &'static str| if n == 1 { one } else { many };
    let reasons = [
        (count(|r| matches!(r, SkipReason::ShapeMismatch { .. })), "of another shape"),
        (
            class_outputs,
            plural(
                class_outputs,
                "class output of another class list",
                "class outputs of another class list",
            ),
        ),
        (biases, plural(biases, "class bias without its weight", "class biases without their weight")),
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
            Some((&s.name, file.as_slice(), model.as_slice()))
        }
        _ => None,
    });
    let (_, file, model) = hidden.clone().find(|(name, ..)| *name == "head.cls.p3.pw1.conv.weight")?;
    let ([there, _, 1, 1], [here, _, 1, 1]) = (file, model) else { return None };
    Some(format!(
        "the class branch is {here} channels wide in this model and {there} in the file, so {} tensors of its hidden \
         layers do not fit and those layers start fresh too; `--set cls_channels={there}` keeps the file's width and \
         loads them",
        hidden.count()
    ))
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_nn::io::{FileKind, Metadata, ModelConfig, safetensors};

    use super::*;
    use crate::model::FoloModel;

    fn skipped(name: &str, reason: SkipReason) -> Skipped {
        Skipped { name: name.into(), reason }
    }

    #[test]
    fn only_class_outputs_of_the_file_that_gave_rows_are_used() {
        // The O2O head got its rows from the same six tensors as the O2M head, so the last two gave none.
        let mut all = vec![skipped("head.cls.p3.out.weight", SkipReason::ClassMismatch); 8];
        all.push(skipped("head.cls.p3.out.bias", SkipReason::BiasWithoutWeight));
        let unused = |sliced| unused_by_reason(&all, sliced);
        assert_eq!(unused(6), "2 class outputs of another class list, 1 class bias without its weight");
        assert_eq!(unused(7), "1 class output of another class list, 1 class bias without its weight");
        assert_eq!(unused(8), "1 class bias without its weight");
    }

    #[test]
    fn the_width_of_a_malformed_layer_is_not_reported() {
        let dir = folo_test_support::TestDir::new("malformed-class-layer");
        let model = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(1)).unwrap();
        let (config, classes) = (model.config().clone(), model.classes().to_vec());
        let path = dir.join("weights.folo");
        let meta = Metadata::new(FileKind::Weights, config, classes, 64).unwrap();
        safetensors::write_file(&path, Some(&meta.to_map()), &[]).unwrap();
        let (file, model) = (ModelFile::open(&path).unwrap(), Detector::from(model));
        let line = |shape: &[usize]| {
            let reason = SkipReason::ShapeMismatch { file: shape.to_vec(), model: vec![64, 64, 1, 1] };
            resized_class_branch(&model, &file, &[skipped("head.cls.p3.pw1.conv.weight", reason)])
        };
        assert!(line(&[80, 80, 1, 1]).unwrap().contains("64 channels wide in this model and 80 in the file"));
        for shape in [&[][..], &[80], &[80, 80, 3, 3]] {
            assert_eq!(line(shape), None, "{shape:?}");
        }
    }
}

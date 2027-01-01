//! Edit detector calibration metadata without decoding or re-encoding weights.

use std::collections::BTreeMap;
use std::path::Path;

use folo_nn::io::{Metadata, ModelFile};
use folo_vision::model::HeadMode;
use folo_vision::preset::{COCO_FIT_META_KEY, CheckpointProfile, file_has_coco_fit, metadata_coco_fit};
use folo_vision::train::{Reads, check_weights};
use serde_json::{Value, json};

use crate::cli::WeightsTablesArgs;
use crate::engine::{engine_error, weights_error};
use crate::infer::{load_edge_table, load_rank_table};
use crate::output::{CliError, Out, invalid_config, record_path, usage_err};
use crate::output_file::OutputFile;

const COMMAND: &str = "weights tables";

/// How far the run of a training checkpoint got.
pub(crate) struct Epochs {
    completed: u64,
    planned: u64,
}

impl Epochs {
    /// `None` for a weights file. Its `folo.epoch` can count an epoch that is still running (`step.folo`), and it
    /// has no planned number.
    pub(crate) fn of(file: &ModelFile) -> Option<Self> {
        // The schedule always has the planned number. `folo.train` is informational and can be empty.
        file.checkpoint().map(|c| Self { completed: c.epoch, planned: c.sched.epochs })
    }

    /// Adds the names that `folo train` ends with.
    pub(crate) fn report(epochs: Option<&Self>, record: &mut Value) {
        if let Some(e) = epochs {
            record["epochs_completed"] = json!(e.completed);
            record["epochs"] = json!(e.planned);
        }
    }
}

impl std::fmt::Display for Epochs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} of {} epochs completed", self.completed, self.planned)
    }
}

pub(crate) fn inspect(path: &Path) -> Result<Value, CliError> {
    if let Some(summary) = crate::task::describe(path) {
        return Ok(summary);
    }
    let file = ModelFile::open(path).map_err(|e| weights_error("describe", path, e))?;
    let meta = file.metadata();
    let mut summary = json!({
        "path": record_path(path), "task": "detect", "arch": meta.arch, "kind": meta.kind.as_str(),
        "imgsz": meta.imgsz, "classes": meta.classes, "dtype": meta.dtype.as_str(),
        "fused": meta.fused, "packed": file.is_packed(), "ema": file.has_ema(),
        "rank_table": meta.rank_table_json().is_some(), "edge_table": meta.edge_table_json().is_some(),
        "coco_fit": file_has_coco_fit(&file),
    });
    if let Some(sha256) = meta.extra.get(Metadata::START_RECORD) {
        summary["start_record"] = json!(sha256);
    }
    Epochs::report(Epochs::of(&file).as_ref(), &mut summary);
    Ok(summary)
}

pub(super) fn run(args: WeightsTablesArgs, out: Out) -> Result<(), CliError> {
    let input = super::resolve(&args.input)?;
    let output = &args.output;
    if output.as_os_str().is_empty() || output.is_dir() {
        return Err(usage_err("--output must be a file path"));
    }
    let file = ModelFile::open(&input).map_err(|e| weights_error(COMMAND, &input, e))?;
    // The new file has every tensor of the old one.
    check_weights(&input, file.as_folo_file(), Reads::All).map_err(|e| engine_error(COMMAND, e))?;
    let meta = file.metadata();
    let rank = load_rank_table(COMMAND, args.rank_table.as_deref(), None, 0.0)?;
    let edge = load_edge_table(COMMAND, args.edge_table.as_deref(), true)?;
    if rank.as_ref().is_some_and(|t| t.is_iou_aware()) && !meta.config.iou_head.unwrap_or(false) {
        return Err(invalid_config("27-feature --rank-table requires a FOLO v2 model with an iou_head"));
    }
    if edge.is_some() && meta.config.in_channels != 3 {
        return Err(invalid_config("--edge-table requires a 3-channel RGB model"));
    }
    let profile = CheckpointProfile::from_file(&file);
    if args.coco_fit {
        let differs = profile.coco_mismatches();
        if !differs.is_empty() {
            return Err(invalid_config(format!(
                "--coco-fit: the rules fitted on COCO do not fit this model: {}",
                differs.join("; ")
            ))
            .hint("fit tables of its own and attach them with --rank-table and --edge-table"));
        }
    }

    let eng = |e| engine_error(COMMAND, e);
    let rank = rank.map(|t| t.to_compact_json_string()).transpose().map_err(eng)?;
    let edge = edge.map(|t| t.to_json_string()).transpose().map_err(eng)?;
    let has_rank = rank.is_some() || (!args.clear_rank_table && meta.rank_table_json().is_some());
    let has_edge = edge.is_some() || (!args.clear_edge_table && meta.edge_table_json().is_some());
    let has_fit = args.coco_fit || (profile.coco_fit && !args.clear_coco_fit);
    let notes = if has_fit { mark_notes(&profile, has_rank, has_edge) } else { Vec::new() };
    let protected = [Some(input.as_path()), args.rank_table.as_deref(), args.edge_table.as_deref()];
    OutputFile::write_explicit(COMMAND, output, args.overwrite, &protected, |w| {
        file.write_with_metadata_edits(w, |header| {
            // A published COCO release is known by its digest, which a header edit changes.
            let known_by_digest = profile.coco_fit && metadata_coco_fit(meta).is_none();
            if args.coco_fit || args.clear_coco_fit || known_by_digest {
                mark(header, has_fit, known_by_digest);
            }
            for (key, value, clear) in [
                (Metadata::RANK_TABLE, rank, args.clear_rank_table),
                (Metadata::EDGE_TABLE, edge, args.clear_edge_table),
            ] {
                if let Some(json) = value {
                    header.insert(key.into(), json);
                } else if clear {
                    header.remove(key);
                }
            }
        })
        .map_err(|e| eng(e.in_file(output).into()))
    })?;
    out.record(&json!({
        "input": record_path(&input), "output": record_path(output), "arch": meta.arch,
        "rank_table": has_rank, "edge_table": has_edge, "coco_fit": has_fit, "notes": notes,
    }));
    out.human(format!(
        "Wrote {} (rank_table={has_rank}, edge_table={has_edge}, coco_fit={has_fit})",
        record_path(output)
    ));
    out.human_lines(notes.iter().map(|n| format!("Note: {n}")));
    Ok(())
}

/// Writes or removes the mark. A model `known_by_digest` gets `"false"`, so that it stays unmarked even if its bytes
/// were to come out unchanged.
fn mark(header: &mut BTreeMap<String, String>, fit: bool, known_by_digest: bool) {
    if fit || known_by_digest {
        header.insert(COCO_FIT_META_KEY.into(), fit.to_string());
    } else {
        header.remove(COCO_FIT_META_KEY);
    }
}

/// What a marked model does that its owner may not expect.
fn mark_notes(profile: &CheckpointProfile, has_rank: bool, has_edge: bool) -> Vec<&'static str> {
    [
        (has_rank && !has_edge, "with the o2m head, the accurate preset refines boxes with the built-in COCO edge table, because the model has a score table but no edge table of its own"),
        (profile.default_head == HeadMode::O2o, "the model runs its NMS-free o2o head by default, where the mark has no effect; it counts with --head o2m"),
    ]
    .into_iter()
    .filter_map(|(applies, note)| applies.then_some(note))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cleared_mark_stays_cleared_for_a_model_known_by_its_digest() {
        for (before, fit, known, after) in [
            (None, true, false, Some("true")),
            (None, true, true, Some("true")),
            (Some("true"), false, false, None),
            (None, false, true, Some("false")),
            (None, false, false, None),
        ] {
            let mut header: BTreeMap<String, String> =
                before.map(|v: &str| (COCO_FIT_META_KEY.into(), v.into())).into_iter().collect();
            mark(&mut header, fit, known);
            assert_eq!(header.get(COCO_FIT_META_KEY).map(String::as_str), after, "{before:?} {fit} {known}");
        }
    }
}

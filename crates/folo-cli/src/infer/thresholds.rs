//! Inference calibration files and table reporting, including per-class F1 threshold persistence
//! (`folo val --save-thresholds`) and loading (`folo predict --thresholds`).

use std::path::Path;

use folo_api::{InferencePreset, json};
use folo_vision::ThresholdCalibration;
use folo_vision::fusion::ScoreRule;
use folo_vision::preset::ResolvedInference;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::output::{CliError, ExitCode, record_path};

use super::{class_name, ensure_parent, write_atomic};

const MAX_THRESHOLDS_BYTES: u64 = 4 * 1024 * 1024;
const SAVE_HINT: &str = "pass a JSON file path, e.g. --save-thresholds thresholds.json";
const LOAD_HINT: &str = "pass a JSON file saved by `folo val --save-thresholds <path>`";

const MAX_RANK_TABLE_BYTES: u64 = 4 * 1024 * 1024;
const RANK_TABLE_HINT: &str =
    "pass a 25- or 27-feature DFL-Rank JSON table emitted by `bench/fusion/train_rank.py`";
const MAX_EDGE_TABLE_BYTES: u64 = 1024 * 1024;
const EDGE_TABLE_HINT: &str =
    "pass a Box-Edges v1 JSON table emitted by `bench/fusion/train_edges.py --json`";

/// Bounded JSON inputs to inference. Thresholds have their own recovery hints.
pub(super) enum InputFile<'a> {
    Rank(&'a str),
    Edge(&'a str),
    Thresholds,
}

impl InputFile<'_> {
    /// Validate the supplied path before opening it and return its display name.
    pub(super) fn check(self, path: &Path) -> Result<String, CliError> {
        let (flag, hint, limit) = match self {
            Self::Rank(_) => ("--rank-table", RANK_TABLE_HINT, MAX_RANK_TABLE_BYTES),
            Self::Edge(_) => ("--edge-table", EDGE_TABLE_HINT, MAX_EDGE_TABLE_BYTES),
            Self::Thresholds => ("--thresholds", LOAD_HINT, MAX_THRESHOLDS_BYTES),
        };
        if path.as_os_str().is_empty() {
            return Err(usage_err(format!("{flag} file path must not be empty")).hint(hint));
        }
        let shown = json::path(path);
        let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => {
                let missing = match self {
                    Self::Thresholds => "generate one with `folo val --model <weights> --data <dataset> --save-thresholds <path>`",
                    _ => hint,
                };
                not_found_err("path_not_found", format!("{flag} {shown} does not exist")).hint(missing)
            }
            _ => io_err(format!("cannot read {shown}: {e}")),
        })?;
        if !meta.is_file() {
            return Err(usage_err(format!("{flag} {shown} is not a file")).hint(hint));
        }
        if meta.len() > limit {
            let msg = format!("{flag} {shown} is too large ({} bytes, max {limit})", meta.len());
            return Err(match self {
                Self::Thresholds => bad_cfg(msg, hint),
                Self::Rank(command) | Self::Edge(command) => super::invalid_config(command, msg),
            });
        }
        Ok(shown)
    }
}

/// Emit only the active tables, using the exact values resolved for the checkpoint.
pub(super) fn report_tables(
    record: &mut Value,
    resolved: &ResolvedInference,
    rank_path: Option<&Path>,
    edge_path: Option<&Path>,
) {
    if let (Some(path), Some(table)) = (rank_path, resolved.rank_table.as_deref()) {
        record["rank_table"] = json!(record_path(path));
        record["rank_table_features"] = json!(table.num_features());
    }
    if let Some(max_frac) = resolved.edge_max_area_frac {
        record["edge_max_area_frac"] = json!(max_frac);
    }
    if let (Some(path), Some(table)) = (edge_path, resolved.edge_table.as_deref()) {
        record["edge_table"] = json!(record_path(path));
        record["edge_table_fingerprint"] = json!(table.fingerprint());
    }
}

fn path_identity(path: &Path) -> String {
    let resolved = crate::dataset::canonical_target(path).unwrap_or_else(|| path.to_path_buf());
    let s = resolved.to_string_lossy().into_owned();
    if cfg!(windows) { s.to_lowercase() } else { s }
}

fn bad_cfg(msg: impl Into<String>, hint: &str) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", msg).hint(hint)
}

pub(super) fn create_parent(path: &Path) -> Result<(), CliError> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    ensure_parent(path)
        .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(parent.unwrap_or(path)))))
}

/// Rejects `--save-thresholds` or `--save-json` paths that resolve to a loaded input table file.
pub(super) fn check_table_output_collisions(
    flag: &str,
    table_path: Option<&Path>,
    save_thresholds: Option<&Path>,
    save_json: Option<&Path>,
) -> Result<(), CliError> {
    let Some(tp) = table_path.filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    let tp_id = path_identity(tp);
    if save_thresholds.is_some_and(|p| !p.as_os_str().is_empty() && path_identity(p) == tp_id) {
        return Err(usage_err(format!("--save-thresholds must differ from {flag}"))
            .hint("pass a separate JSON path, e.g. --save-thresholds thresholds.json"));
    }
    if save_json.is_some_and(|p| !p.as_os_str().is_empty() && path_identity(p) == tp_id) {
        return Err(usage_err(format!("--save-json must differ from {flag}"))
            .hint("pass a separate JSON path, e.g. --save-json detections.json"));
    }
    Ok(())
}

/// Checks `--save-thresholds <FILE>` upfront, rejecting collisions with `--model` or `--save-json`.
pub(super) fn check_save_thresholds_path(
    path: Option<&Path>,
    model: &Path,
    save_json: Option<&Path>,
) -> Result<(), CliError> {
    let Some(path) = path else { return Ok(()) };
    if path.as_os_str().is_empty() {
        return Err(usage_err("--save-thresholds file path must not be empty").hint(SAVE_HINT));
    }
    if std::fs::metadata(path).is_ok_and(|m| m.is_dir()) {
        return Err(usage_err(format!("--save-thresholds {} is a folder, not a file", json::path(path)))
            .hint(SAVE_HINT));
    }
    if path_identity(path) == path_identity(model) {
        return Err(usage_err("--save-thresholds must differ from --model")
            .hint("pass a separate JSON path, e.g. --save-thresholds thresholds.json"));
    }
    if save_json.is_some_and(|j| !j.as_os_str().is_empty() && path_identity(path) == path_identity(j)) {
        return Err(usage_err("--save-thresholds and --save-json must point to different files").hint(
            "pass distinct paths, e.g. --save-json detections.json --save-thresholds thresholds.json",
        ));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && std::fs::metadata(parent).is_ok_and(|m| !m.is_dir())
    {
        return Err(io_err(format!(
            "cannot create parent folder for {}: {} is not a folder",
            json::path(path),
            json::path(parent)
        )));
    }
    Ok(())
}

/// Resolved scoring context recorded alongside saved per-class F1 thresholds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ThresholdSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<InferencePreset>,
    pub head: String,
    pub fusion: String,
    pub score: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_table: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_table: Option<String>,
}

impl ThresholdSettings {
    pub(super) fn from_resolved(resolved: &ResolvedInference) -> Self {
        Self {
            preset: resolved.preset,
            head: resolved.head.as_str().into(),
            fusion: resolved.fusion.as_str().into(),
            score: resolved.score.as_str().into(),
            rank_table: resolved.rank_table.as_deref().map(folo_vision::LoadedRankTable::fingerprint),
            edge_table: resolved.edge_table.as_deref().map(folo_vision::LoadedEdgeTable::fingerprint),
        }
    }
}

/// A loaded thresholds file together with optional calibration settings metadata.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LoadedThresholds {
    pub calibration: ThresholdCalibration,
    pub settings: Option<ThresholdSettings>,
}

pub(super) fn thresholds_json(cal: &ThresholdCalibration, classes: &[String]) -> Value {
    json!({
        "global": {
            "best_conf": cal.global.best_conf, "best_f1": cal.global.best_f1,
            "precision": cal.global.precision, "recall": cal.global.recall,
        },
        "macro_f1": cal.macro_f1,
        "per_class": cal.per_class.iter().map(|c| json!({
            "class": c.class, "name": class_name(classes, c.class), "best_conf": c.best_conf,
            "best_f1": c.best_f1, "precision": c.precision, "recall": c.recall, "truths": c.truths, "preds": c.preds,
        })).collect::<Vec<_>>(),
    })
}

pub(super) fn save_thresholds(
    path: &Path,
    cal: &ThresholdCalibration,
    classes: &[String],
    settings: &ThresholdSettings,
) -> Result<(), CliError> {
    create_parent(path)?;
    let mut doc = thresholds_json(cal, classes);
    doc["calibration_settings"] = json!(settings);
    let mut bytes = serde_json::to_vec_pretty(&doc)
        .map_err(|e| rt_err("internal", format!("serializing thresholds JSON: {e}")))?;
    bytes.push(b'\n');
    write_atomic(path, &bytes).map_err(|e| io_err(format!("cannot write {}: {e}", json::path(path))))
}

pub(super) fn load_thresholds(path: &Path) -> Result<LoadedThresholds, CliError> {
    let shown = InputFile::Thresholds.check(path)?;
    let bytes = std::fs::read(path).map_err(|e| io_err(format!("cannot read {shown}: {e}")))?;
    let invalid_json = |e: serde_json::Error| {
        bad_cfg(format!("--thresholds {shown} is not valid ThresholdCalibration JSON: {e}"), LOAD_HINT)
    };
    let raw: Value = serde_json::from_slice(&bytes).map_err(invalid_json)?;
    let cal = serde_json::from_value::<ThresholdCalibration>(raw.clone()).map_err(invalid_json)?;
    cal.validate().map_err(|e| {
        bad_cfg(format!("--thresholds {shown}: {e}"), "regenerate with `folo val --save-thresholds <path>`")
    })?;
    let settings = match raw.get("calibration_settings") {
        Some(v) if !v.is_null() => {
            Some(serde_json::from_value::<ThresholdSettings>(v.clone()).map_err(|e| {
                bad_cfg(format!("--thresholds {shown} has invalid calibration_settings: {e}"), LOAD_HINT)
            })?)
        }
        _ => None,
    };
    Ok(LoadedThresholds { calibration: cal, settings })
}

pub(super) fn threshold_mismatch_note(
    loaded: &LoadedThresholds,
    resolved: &ResolvedInference,
) -> Option<String> {
    if loaded.calibration.is_empty() {
        return None;
    }
    match &loaded.settings {
        Some(saved) => {
            let (cur_head, cur_fusion, cur_score) =
                (resolved.head.as_str(), resolved.fusion.as_str(), resolved.score.as_str());
            let cur_rank_table =
                resolved.rank_table.as_deref().map(folo_vision::LoadedRankTable::fingerprint);
            let cur_edge_table =
                resolved.edge_table.as_deref().map(folo_vision::LoadedEdgeTable::fingerprint);
            if saved.score != cur_score || saved.head != cur_head || saved.fusion != cur_fusion {
                Some(format!(
                    "thresholds were calibrated with head `{}`, fusion `{}`, score `{}` (active: head `{cur_head}`, \
                     fusion `{cur_fusion}`, score `{cur_score}`); pass `--head {} --fusion {} --score {}` or \
                     re-run `folo val --save-thresholds`",
                    saved.head, saved.fusion, saved.score, saved.head, saved.fusion, saved.score
                ))
            } else if saved.rank_table != cur_rank_table {
                let saved_tbl = saved.rank_table.as_deref().unwrap_or("built-in");
                let cur_tbl = cur_rank_table.as_deref().unwrap_or("built-in");
                Some(format!(
                    "thresholds were calibrated with rank_table `{saved_tbl}` (active: `{cur_tbl}`); \
                     pass the matching `--rank-table` or re-run `folo val --save-thresholds`"
                ))
            } else if saved.edge_table != cur_edge_table {
                let saved_tbl = saved.edge_table.as_deref().unwrap_or("built-in");
                let cur_tbl = cur_edge_table.as_deref().unwrap_or("built-in");
                Some(format!(
                    "thresholds were calibrated with edge_table `{saved_tbl}` (active: `{cur_tbl}`); \
                     pass the matching `--edge-table` or re-run `folo val --save-thresholds`"
                ))
            } else {
                None
            }
        }
        None if resolved.score != ScoreRule::None => Some(format!(
            "thresholds file has no calibration_settings (likely calibrated before presets with plain NMS), \
             but active score rule is `{}`; pass `--preset fast` to match legacy plain-NMS scores or \
             re-run `folo val --save-thresholds`",
            resolved.score.as_str()
        )),
        None => None,
    }
}

pub(super) fn check_thresholds_for_model(
    path: &Path,
    cal: &ThresholdCalibration,
    num_classes: usize,
) -> Result<(), CliError> {
    if let Some(c) = cal.per_class.iter().find(|c| (c.class as usize) >= num_classes) {
        return Err(bad_cfg(
            format!(
                "--thresholds {}: class {} is out of range for model with {num_classes} classes (0..{num_classes})",
                json::path(path),
                c.class
            ),
            "use a thresholds file calibrated for this model's classes",
        ));
    }
    Ok(())
}

pub(super) fn human_val_lines(
    cal: &ThresholdCalibration,
    classes: &[String],
    saved: Option<&Path>,
) -> Vec<String> {
    let saved_note = saved.map(|p| format!("; saved to {}", json::path(p))).unwrap_or_default();
    if cal.is_empty() {
        return saved
            .map(|_| format!("calibrated thresholds: none (no ground-truth boxes){saved_note}"))
            .into_iter()
            .collect();
    }
    const MAX_SHOWN: usize = 8;
    let shown: Vec<String> = cal
        .per_class
        .iter()
        .take(MAX_SHOWN)
        .map(|c| format!("{} {:.3} (F1 {:.3})", class_name(classes, c.class), c.best_conf, c.best_f1))
        .collect();
    let extra = if cal.per_class.len() > MAX_SHOWN {
        format!(", +{} more", cal.per_class.len() - MAX_SHOWN)
    } else {
        String::new()
    };
    vec![
        format!(
            "calibrated thresholds: global conf {:.3} (F1 {:.3}), macro-F1 {:.3} ({} classes){saved_note}",
            cal.global.best_conf,
            cal.global.best_f1,
            cal.macro_f1,
            cal.per_class.len()
        ),
        format!("  per-class conf: {}{extra}", shown.join(", ")),
    ]
}

pub(super) fn predict_thresholds_json(
    path: &Path,
    loaded: &LoadedThresholds,
    mismatch: Option<&str>,
) -> Value {
    let cal = &loaded.calibration;
    let mut rec = json!({
        "path": crate::output::record_path(path), "active": !cal.is_empty(),
        "global_conf": cal.global.best_conf, "macro_f1": cal.macro_f1, "per_class_count": cal.per_class.len(),
    });
    if let Some(settings) = &loaded.settings {
        rec["calibration_settings"] = json!(settings);
    }
    if let Some(msg) = mismatch {
        rec["mismatch"] = json!(msg);
    }
    rec
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;
    use folo_vision::{ClassThreshold, OperatingPoint};

    use super::*;

    fn sample_calibration() -> ThresholdCalibration {
        let ct = |class, best_conf, best_f1, precision, recall, truths, preds| ClassThreshold {
            class,
            best_conf,
            best_f1,
            precision,
            recall,
            truths,
            preds,
        };
        ThresholdCalibration {
            global: OperatingPoint { best_conf: 0.35, best_f1: 0.85, precision: 0.88, recall: 0.82 },
            per_class: vec![ct(0, 0.25, 0.90, 0.91, 0.89, 12, 11), ct(1, 0.55, 0.80, 0.85, 0.76, 8, 7)],
            macro_f1: 0.85,
        }
    }

    #[test]
    fn save_and_load_round_trip_and_atomic_overwrite() {
        let dir = TestDir::new("cli-thresholds-roundtrip");
        let path = dir.join("nested/thresholds.json");
        let (cal, classes) = (sample_calibration(), vec!["circle".into(), "square".into()]);
        let settings = ThresholdSettings {
            preset: Some(InferencePreset::Balanced),
            head: "o2m".into(),
            fusion: "sebf".into(),
            score: "dfl-rank".into(),
            rank_table: None,
            edge_table: None,
        };
        save_thresholds(&path, &cal, &classes, &settings).unwrap();
        let loaded = load_thresholds(&path).unwrap();
        assert_eq!((loaded.calibration, loaded.settings), (cal.clone(), Some(settings.clone())));
        let raw: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            (
                &raw["per_class"][0]["name"],
                &raw["per_class"][1]["name"],
                &raw["calibration_settings"]["score"]
            ),
            (&json!("circle"), &json!("square"), &json!("dfl-rank"))
        );

        let mut updated = cal;
        updated.per_class[0].best_conf = 0.42;
        save_thresholds(&path, &updated, &classes, &settings).unwrap();
        assert_eq!(load_thresholds(&path).unwrap().calibration, updated);
        let names: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["thresholds.json"]);
    }

    #[test]
    fn load_and_bounds_checks_reject_bad_inputs() {
        let dir = TestDir::new("cli-thresholds-errors");
        let missing = load_thresholds(&dir.join("missing.json")).unwrap_err();
        assert_eq!((missing.exit, missing.code.as_str()), (ExitCode::NotFound, "path_not_found"));
        assert_eq!(
            (
                load_thresholds(Path::new("")).unwrap_err().code.as_str(),
                load_thresholds(dir.path()).unwrap_err().code.as_str()
            ),
            ("usage", "usage")
        );

        let model_file = dir.join("best.folo");
        std::fs::write(&model_file, b"weights").unwrap();
        let shared = dir.join("same.json");
        for (p, sj) in [
            (Path::new(""), None),
            (dir.path(), None),
            (model_file.as_path(), None),
            (shared.as_path(), Some(shared.as_path())),
        ] {
            assert_eq!(check_save_thresholds_path(Some(p), &model_file, sj).unwrap_err().code, "usage");
        }
        #[cfg(unix)]
        {
            let nested = dir.join("weights/nested");
            std::fs::create_dir_all(&nested).unwrap();
            let real_model = dir.join("weights/model.folo");
            std::fs::write(&real_model, b"weights").unwrap();
            let link = dir.join("link");
            std::os::unix::fs::symlink(&nested, &link).unwrap();
            assert_eq!(
                check_save_thresholds_path(Some(&link.join("../model.folo")), &real_model, None)
                    .unwrap_err()
                    .code,
                "usage"
            );
            assert_eq!(std::fs::read(&real_model).unwrap(), b"weights");
        }

        let bad_json = dir.join("bad.json");
        for (name, body) in [
            ("bad.json", b"{not json".as_slice()),
            ("oor.json", br#"{"global":{"best_conf":1.5,"best_f1":0.5,"precision":0.5,"recall":0.5},"per_class":[],"macro_f1":0.0}"#),
            ("dup.json", br#"{"global":{"best_conf":0.3,"best_f1":0.5,"precision":0.5,"recall":0.5},"per_class":[{"class":0,"best_conf":0.2,"best_f1":0.5,"precision":0.5,"recall":0.5,"truths":5,"preds":5},{"class":0,"best_conf":0.4,"best_f1":0.5,"precision":0.5,"recall":0.5,"truths":5,"preds":5}],"macro_f1":0.5}"#),
        ] {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            let e = load_thresholds(&p).unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "invalid_config"), "{name}");
        }

        let cal = sample_calibration();
        check_thresholds_for_model(&bad_json, &cal, 2).unwrap();
        let oob = check_thresholds_for_model(&bad_json, &cal, 1).unwrap_err();
        assert_eq!((oob.exit, oob.code.as_str()), (ExitCode::Usage, "invalid_config"));
        assert!(oob.message.contains("class 1"), "{}", oob.message);

        let rt = dir.join("rank.json");
        std::fs::write(&rt, b"{}").unwrap();
        let et = dir.join("edges.json");
        std::fs::write(&et, b"{}").unwrap();
        let other = dir.join("other.json");
        check_table_output_collisions("--rank-table", Some(&rt), Some(&other), None).unwrap();
        assert_eq!(
            check_table_output_collisions("--rank-table", Some(&rt), Some(&rt), None).unwrap_err().code,
            "usage"
        );
        assert_eq!(
            check_table_output_collisions("--rank-table", Some(&rt), None, Some(&rt)).unwrap_err().code,
            "usage"
        );
        check_table_output_collisions("--edge-table", Some(&et), Some(&other), None).unwrap();
        assert_eq!(
            check_table_output_collisions("--edge-table", Some(&et), Some(&et), None).unwrap_err().code,
            "usage"
        );
        assert_eq!(
            check_table_output_collisions("--edge-table", Some(&et), None, Some(&et)).unwrap_err().code,
            "usage"
        );
    }
}

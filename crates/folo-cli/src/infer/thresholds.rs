//! Calibrated per-class F1 threshold persistence (`folo val --save-thresholds`) and loading
//! (`folo predict --thresholds`).

use std::path::Path;

use folo_api::json;
use folo_vision::ThresholdCalibration;
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::output::{CliError, ExitCode};

use super::{class_name, write_atomic};

const MAX_THRESHOLDS_BYTES: u64 = 4 * 1024 * 1024;
const SAVE_HINT: &str = "pass a JSON file path, e.g. --save-thresholds thresholds.json";
const LOAD_HINT: &str = "pass a JSON file saved by `folo val --save-thresholds <path>`";

fn path_identity(path: &Path) -> String {
    let resolved = crate::dataset::canonical_target(path).unwrap_or_else(|| path.to_path_buf());
    let s = resolved.to_string_lossy().into_owned();
    if cfg!(windows) { s.to_lowercase() } else { s }
}

fn bad_cfg(msg: impl Into<String>, hint: &str) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", msg).hint(hint)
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

fn ensure_parent(path: &Path) -> Result<(), CliError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(parent))))?;
    }
    Ok(())
}

pub(super) fn prepare_save_thresholds(
    path: &Path,
    model: &Path,
    save_json: Option<&Path>,
) -> Result<(), CliError> {
    check_save_thresholds_path(Some(path), model, save_json)?;
    ensure_parent(path)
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
) -> Result<(), CliError> {
    ensure_parent(path)?;
    let mut bytes = serde_json::to_vec_pretty(&thresholds_json(cal, classes))
        .map_err(|e| rt_err("internal", format!("serializing thresholds JSON: {e}")))?;
    bytes.push(b'\n');
    write_atomic(path, &bytes).map_err(|e| io_err(format!("cannot write {}: {e}", json::path(path))))
}

pub(super) fn load_thresholds(path: &Path) -> Result<ThresholdCalibration, CliError> {
    if path.as_os_str().is_empty() {
        return Err(usage_err("--thresholds file path must not be empty").hint(LOAD_HINT));
    }
    let shown = json::path(path);
    let read_err = |e: std::io::Error| io_err(format!("cannot read {shown}: {e}"));
    let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            not_found_err("path_not_found", format!("--thresholds {shown} does not exist")).hint(
                "generate one with `folo val --model <weights> --data <dataset> --save-thresholds <path>`",
            )
        }
        _ => read_err(e),
    })?;
    if !meta.is_file() {
        return Err(usage_err(format!("--thresholds {shown} is not a file")).hint(LOAD_HINT));
    }
    if meta.len() > MAX_THRESHOLDS_BYTES {
        return Err(bad_cfg(
            format!("--thresholds {shown} is too large ({} bytes, max {MAX_THRESHOLDS_BYTES})", meta.len()),
            LOAD_HINT,
        ));
    }
    let bytes = std::fs::read(path).map_err(read_err)?;
    let cal: ThresholdCalibration = serde_json::from_slice(&bytes).map_err(|e| {
        bad_cfg(format!("--thresholds {shown} is not valid ThresholdCalibration JSON: {e}"), LOAD_HINT)
    })?;
    cal.validate().map_err(|e| {
        bad_cfg(format!("--thresholds {shown}: {e}"), "regenerate with `folo val --save-thresholds <path>`")
    })?;
    Ok(cal)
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

pub(super) fn predict_thresholds_json(path: &Path, cal: &ThresholdCalibration) -> Value {
    json!({
        "path": crate::output::record_path(path), "active": !cal.is_empty(),
        "global_conf": cal.global.best_conf, "macro_f1": cal.macro_f1, "per_class_count": cal.per_class.len(),
    })
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;
    use folo_vision::{ClassThreshold, OperatingPoint};

    use super::*;

    fn sample_calibration() -> ThresholdCalibration {
        ThresholdCalibration {
            global: OperatingPoint { best_conf: 0.35, best_f1: 0.85, precision: 0.88, recall: 0.82 },
            per_class: vec![
                ClassThreshold {
                    class: 0,
                    best_conf: 0.25,
                    best_f1: 0.90,
                    precision: 0.91,
                    recall: 0.89,
                    truths: 12,
                    preds: 11,
                },
                ClassThreshold {
                    class: 1,
                    best_conf: 0.55,
                    best_f1: 0.80,
                    precision: 0.85,
                    recall: 0.76,
                    truths: 8,
                    preds: 7,
                },
            ],
            macro_f1: 0.85,
        }
    }

    #[test]
    fn save_and_load_round_trip_and_atomic_overwrite() {
        let dir = TestDir::new("cli-thresholds-roundtrip");
        let path = dir.join("nested/thresholds.json");
        let (cal, classes) = (sample_calibration(), vec!["circle".into(), "square".into()]);
        save_thresholds(&path, &cal, &classes).unwrap();
        assert_eq!(load_thresholds(&path).unwrap(), cal);
        let raw: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            (&raw["per_class"][0]["name"], &raw["per_class"][1]["name"]),
            (&json!("circle"), &json!("square"))
        );

        let mut updated = cal;
        updated.per_class[0].best_conf = 0.42;
        save_thresholds(&path, &updated, &classes).unwrap();
        assert_eq!(load_thresholds(&path).unwrap(), updated);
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
    }
}

//! Playground per-class confidence threshold state, effective filtering, cross-model class
//! remapping, and JSON import/export compatible with `folo_vision::ThresholdCalibration`
//! (`folo val --save-thresholds` / `folo predict --thresholds`) and Studio (`folo.thresholds.v1`).

use std::collections::{BTreeMap, BTreeSet};

use folo_vision::{OperatingPoint, ThresholdCalibration};
use serde_json::Value;

use crate::api::ScoredBox;

/// Maximum JSON bytes accepted when importing a thresholds file from disk.
pub const MAX_THRESHOLDS_JSON_BYTES: u64 = 4 * 1024 * 1024;

/// Playground per-class confidence override state owned by `FoloApp`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayThresholdsState {
    /// Active per-class overrides keyed by Model A's class index (`0..classes.len()`).
    pub per_class: BTreeMap<u32, f32>,
    /// Whether the collapsible "Per-class thresholds" panel is expanded in the side rail.
    pub expanded: bool,
    /// Whether the inline JSON paste/file import form is currently open.
    pub import_open: bool,
    /// Validation error from the most recent JSON import attempt.
    pub import_error: Option<String>,
    /// Concise confirmation note after importing thresholds or handing off calibrated thresholds.
    pub import_note: Option<String>,
}

impl PlayThresholdsState {
    /// Number of active per-class overrides.
    pub fn override_count(&self) -> usize {
        self.per_class.len()
    }
    /// Resets overrides and transient UI state (used on backend switch).
    pub fn reset_for_backend(&mut self) {
        *self = Self::default();
    }
    /// Clears transient import status/error messages without disturbing overrides.
    pub fn clear_feedback(&mut self) {
        (self.import_error, self.import_note) = (None, None);
    }
}

fn valid_unit(v: f32) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}

/// Clamps `v` into `[0.0, 1.0]` and rounds to 4 decimal places.
pub fn round_conf(v: f32) -> f32 {
    if !v.is_finite() { 0.0 } else { ((v.clamp(0.0, 1.0) as f64) * 10_000.0).round() as f32 / 10_000.0 }
}

/// Formats a confidence threshold for badges and readouts (2–4 decimals).
pub fn fmt_threshold(v: f32) -> String {
    let r = round_conf(v) as f64;
    let two = (r * 100.0).round() / 100.0;
    if (r - two).abs() <= 1e-6 {
        return format!("{two:.2}");
    }
    let three = (r * 1000.0).round() / 1000.0;
    if (r - three).abs() <= 1e-6 { format!("{three:.3}") } else { format!("{r:.4}") }
}

/// Effective confidence threshold for `class_id`: its override if set, else `global_conf`.
#[inline]
pub fn effective_conf(global_conf: f32, per_class: &BTreeMap<u32, f32>, class_id: u32) -> f32 {
    per_class.get(&class_id).copied().unwrap_or(global_conf)
}

/// True when a cached prediction fetched with `(cached_floor, cached_per_class)` can safely serve
/// `(current_conf, current_per_class)` without risking `max_det` truncation mismatches.
pub fn thresholds_match(
    cached_pc: &BTreeMap<u32, f32>,
    cached_floor: f32,
    cur_conf: f32,
    cur_pc: &BTreeMap<u32, f32>,
) -> bool {
    if cached_pc.is_empty() && cur_pc.is_empty() {
        cur_conf >= cached_floor - 1e-6
    } else {
        (cur_conf - cached_floor).abs() <= 1e-6
            && cached_pc.len() == cur_pc.len()
            && cached_pc
                .iter()
                .zip(cur_pc.iter())
                .all(|((ka, va), (kb, vb))| ka == kb && (va - vb).abs() <= 1e-6)
    }
}

/// Filters `boxes` by effective per-class confidence thresholds and optional class index filter.
pub fn filter_detections_with_per_class<'a>(
    boxes: &'a [ScoredBox],
    global_conf: f32,
    per_class: &BTreeMap<u32, f32>,
    class: Option<u32>,
) -> Vec<&'a ScoredBox> {
    boxes
        .iter()
        .filter(|b| {
            b.score >= effective_conf(global_conf, per_class, b.class) && class.is_none_or(|c| b.class == c)
        })
        .collect()
}

/// Remaps per-class confidence overrides from one model's class list onto another by class name.
pub fn map_per_class_to_classes(
    per_class: &BTreeMap<u32, f32>,
    from: &[String],
    to: &[String],
) -> BTreeMap<u32, f32> {
    if per_class.is_empty() || from.is_empty() || to.is_empty() {
        return BTreeMap::new();
    }
    if from == to {
        return per_class
            .iter()
            .filter(|&(&id, &v)| (id as usize) < to.len() && valid_unit(v))
            .map(|(&id, &v)| (id, round_conf(v)))
            .collect();
    }
    let mut to_by_name: BTreeMap<&str, u32> = BTreeMap::new();
    for (idx, name) in to.iter().enumerate() {
        to_by_name.entry(name.as_str()).or_insert(idx as u32);
    }
    per_class
        .iter()
        .filter_map(|(&id, &v)| {
            Some((*to_by_name.get(valid_unit(v).then(|| from.get(id as usize))??.as_str())?, round_conf(v)))
        })
        .collect()
}

#[derive(serde::Serialize)]
struct ClassExport<'a> {
    class: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    best_conf: f32,
    best_f1: f32,
    precision: f32,
    recall: f32,
    truths: u64,
    preds: u64,
}

#[derive(serde::Serialize)]
struct ThresholdsPayload<'a> {
    schema: &'static str,
    default_conf: f32,
    global: OperatingPoint,
    macro_f1: f32,
    per_class: Vec<ClassExport<'a>>,
}

fn serialize_thresholds(
    global: OperatingPoint,
    macro_f1: f32,
    per_class: Vec<ClassExport<'_>>,
) -> anyhow::Result<String> {
    Ok(serde_json::to_string_pretty(&ThresholdsPayload {
        schema: "folo.thresholds.v1",
        default_conf: global.best_conf,
        global,
        macro_f1,
        per_class,
    })?)
}

/// Exports the active global and per-class thresholds as pretty-printed JSON compatible with
/// `folo_vision::ThresholdCalibration` and Studio (`folo.thresholds.v1`).
pub fn export_thresholds_json(
    global_conf: f32,
    per_class: &BTreeMap<u32, f32>,
    classes: &[String],
) -> anyhow::Result<String> {
    let g = round_conf(global_conf);
    let mk = |class: u32, val: f32| ClassExport {
        class,
        name: classes.get(class as usize).map(String::as_str),
        best_conf: round_conf(val),
        best_f1: 0.0,
        precision: 0.0,
        recall: 0.0,
        truths: 0,
        preds: 0,
    };
    let entries = if !per_class.is_empty() {
        per_class.iter().filter(|(_, v)| valid_unit(**v)).map(|(&c, &v)| mk(c, v)).collect()
    } else if !classes.is_empty() {
        (0..classes.len() as u32).map(|c| mk(c, g)).collect()
    } else {
        anyhow::bail!(
            "Select a model before exporting thresholds JSON (or pass --conf {} on CLI).",
            fmt_threshold(g)
        );
    };
    serialize_thresholds(OperatingPoint { best_conf: g, ..Default::default() }, 0.0, entries)
}

/// Exports a full calibrated `ThresholdCalibration` with human-readable class names.
pub fn export_calibration_json(cal: &ThresholdCalibration, classes: &[String]) -> anyhow::Result<String> {
    let entries = cal
        .per_class
        .iter()
        .map(|c| ClassExport {
            class: c.class,
            name: classes.get(c.class as usize).map(String::as_str),
            best_conf: c.best_conf,
            best_f1: c.best_f1,
            precision: c.precision,
            recall: c.recall,
            truths: c.truths,
            preds: c.preds,
        })
        .collect();
    serialize_thresholds(cal.global, cal.macro_f1, entries)
}

/// Parsed result from [`parse_thresholds_json`].
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedThresholds {
    /// Global confidence threshold in `[0, 1]` when supplied by the JSON, else `None`.
    pub global_conf: Option<f32>,
    /// Per-class confidence overrides keyed by resolved class ID.
    pub per_class: BTreeMap<u32, f32>,
    /// Non-fatal notes (for example, skipped unknown or out-of-range classes).
    pub warnings: Vec<String>,
}

fn is_canonical_uint(s: &str) -> bool {
    s == "0" || (!s.is_empty() && s.as_bytes()[0] != b'0' && s.bytes().all(|b| b.is_ascii_digit()))
}

fn looks_numeric(s: &str) -> bool {
    let rest = s.trim().strip_prefix(['+', '-']).unwrap_or(s.trim());
    let mut parts = rest.split('.');
    let digits = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
    parts.next().is_some_and(digits)
        && match (parts.next(), parts.next()) {
            (None, _) => true,
            (Some(f), None) => digits(f),
            _ => false,
        }
}

fn parse_unit_f32(v: &Value) -> Option<f32> {
    v.as_f64().filter(|n| n.is_finite() && (0.0..=1.0).contains(n)).map(|n| round_conf(n as f32))
}

fn req_unit(v: &Value, field: &str) -> Result<f32, String> {
    parse_unit_f32(v).ok_or_else(|| format!("{field} must be a finite number in [0, 1]."))
}

enum ClassLookup {
    Id(u32),
    Unknown(String),
    Ambiguous(String),
}

fn resolve_class_key(raw: &str, classes: &[String]) -> ClassLookup {
    if is_canonical_uint(raw)
        && let Ok(id) = raw.parse::<u32>()
    {
        return ClassLookup::Id(id);
    }
    if let Some(idx) = classes.iter().position(|c| c == raw) {
        return ClassLookup::Id(idx as u32);
    }
    let needle = raw.trim().to_ascii_lowercase();
    if !needle.is_empty() {
        let matches: Vec<u32> = classes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.trim().to_ascii_lowercase() == needle)
            .map(|(i, _)| i as u32)
            .collect();
        match matches.as_slice() {
            [only] => return ClassLookup::Id(*only),
            [_, _, ..] => return ClassLookup::Ambiguous(raw.into()),
            [] => {}
        }
    }
    ClassLookup::Unknown(raw.into())
}

/// Parses threshold JSON in any supported FOLO schema (`ThresholdCalibration`, `folo.thresholds.v1`,
/// `folo val --json`, or flat `{ "class": conf }` map).
pub fn parse_thresholds_json(raw: &str, classes: &[String]) -> Result<ParsedThresholds, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Paste or load a JSON threshold file.".into());
    }
    let parsed: Value = serde_json::from_str(trimmed).map_err(|e| format!("Invalid JSON: {e}"))?;
    let mut root = parsed
        .as_object()
        .ok_or("Expected a JSON object (ThresholdCalibration or { \"class\": conf } map).")?;
    if let Some(inner) = root.get("thresholds").and_then(Value::as_object)
        && ["per_class", "global", "default_conf"].iter().any(|k| inner.contains_key(*k))
    {
        root = inner;
    }

    let mut warnings = Vec::new();
    let is_val_metrics_only = root.get("best_f1_conf").is_some_and(Value::is_number)
        && !root.contains_key("global")
        && !root.contains_key("default_conf")
        && root.get("per_class").and_then(Value::as_array).is_some_and(|arr| {
            arr.iter().all(|e| {
                e.as_object().is_some_and(|o| !o.contains_key("best_conf") && !o.contains_key("conf"))
            })
        });
    if is_val_metrics_only {
        let g = req_unit(root.get("best_f1_conf").unwrap(), "best_f1_conf")?;
        warnings.push("No per-class best_conf entries found; applied global best_f1_conf only.".into());
        return Ok(ParsedThresholds { global_conf: Some(g), per_class: BTreeMap::new(), warnings });
    }

    if !root.contains_key("per_class")
        && !root.contains_key("default_conf")
        && !root.get("global").is_some_and(|v| v.is_object() || v.is_number())
    {
        let mut per_class = BTreeMap::new();
        parse_class_map(root, classes, &mut per_class, &mut warnings, true)?;
        return Ok(ParsedThresholds { global_conf: None, per_class, warnings });
    }

    if !root.contains_key("default_conf")
        && root.get("schema").and_then(Value::as_str) != Some("folo.thresholds.v1")
        && root.get("global").is_some_and(Value::is_object)
        && root.get("per_class").is_none_or(|v| v.as_array().is_some_and(Vec::is_empty))
        && serde_json::from_value::<ThresholdCalibration>(Value::Object(root.clone()))
            .is_ok_and(|cal| cal.is_empty())
    {
        return Err("This calibration file has no calibrated classes (no ground-truth boxes in the evaluated split). Existing thresholds were kept.".into());
    }

    let mut global_conf = match root.get("global").filter(|v| !v.is_null()) {
        Some(gv) if gv.is_number() => Some(req_unit(gv, "global threshold")?),
        Some(gv) if gv.is_object() => {
            let gobj = gv.as_object().unwrap();
            gobj.get("best_conf")
                .or_else(|| gobj.get("conf"))
                .filter(|v| !v.is_null())
                .map(|v| req_unit(v, "global.best_conf"))
                .transpose()?
        }
        Some(_) => return Err("global must be an object with best_conf or a number in [0, 1].".into()),
        None => None,
    };
    if global_conf.is_none()
        && let Some(dv) = root.get("default_conf").filter(|v| !v.is_null())
    {
        global_conf = Some(req_unit(dv, "default_conf")?);
    }

    let mut per_class = BTreeMap::new();
    if let Some(raw_pc) = root.get("per_class").filter(|v| !v.is_null()) {
        if let Some(arr) = raw_pc.as_array() {
            parse_class_array(arr, classes, &mut per_class, &mut warnings)?;
        } else if let Some(map) = raw_pc.as_object() {
            parse_class_map(map, classes, &mut per_class, &mut warnings, false)?;
        } else {
            return Err(
                "per_class must be an array of { class, best_conf } objects or a { class: conf } map.".into(),
            );
        }
    }
    if let Some(g) = global_conf
        && root.get("schema").and_then(Value::as_str) == Some("folo.thresholds.v1")
        && !classes.is_empty()
        && per_class.len() == classes.len()
        && per_class.values().all(|&v| (v - g).abs() <= 1e-6)
    {
        per_class.clear();
    }
    Ok(ParsedThresholds { global_conf, per_class, warnings })
}

fn parse_class_array(
    arr: &[Value],
    classes: &[String],
    out: &mut BTreeMap<u32, f32>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for (i, entry) in arr.iter().enumerate() {
        let rec = entry.as_object().ok_or_else(|| format!("per_class[{i}] must be an object."))?;
        let class_id = match rec.get("class") {
            Some(v) if v.is_u64() => u32::try_from(v.as_u64().unwrap())
                .map_err(|_| format!("per_class[{i}].class must be a non-negative integer."))?,
            Some(v) if v.is_string() => match resolve_class_key(v.as_str().unwrap(), classes) {
                ClassLookup::Id(id) => id,
                ClassLookup::Unknown(u) => {
                    warnings.push(format!("Skipped unknown class \"{u}\" in per_class[{i}]."));
                    continue;
                }
                ClassLookup::Ambiguous(a) => return Err(format!("Class name \"{a}\" is ambiguous.")),
            },
            Some(v) if v.is_number() => {
                return Err(format!("per_class[{i}].class must be a non-negative integer."));
            }
            _ => return Err(format!("per_class[{i}].class is required.")),
        };
        let resolved = if classes.is_empty() {
            class_id
        } else if let Some(name) = rec.get("name").and_then(Value::as_str) {
            if classes.get(class_id as usize).is_some_and(|c| c == name) {
                class_id
            } else if let Some(idx) = classes.iter().position(|c| c == name) {
                idx as u32
            } else {
                warnings.push(format!("Skipped class \"{name}\" (id {class_id}) not in this model."));
                continue;
            }
        } else if (class_id as usize) >= classes.len() {
            warnings.push(format!(
                "Skipped out-of-range class id {class_id} (model has {} classes).",
                classes.len()
            ));
            continue;
        } else {
            class_id
        };
        let conf = rec
            .get("best_conf")
            .or_else(|| rec.get("conf"))
            .and_then(parse_unit_f32)
            .ok_or_else(|| format!("per_class[{i}].best_conf must be a finite number in [0, 1]."))?;
        if !seen.insert(resolved) {
            return Err(format!("Duplicate per_class entry for class {resolved}."));
        }
        out.insert(resolved, conf);
    }
    Ok(())
}

fn parse_class_map(
    map: &serde_json::Map<String, Value>,
    classes: &[String],
    out: &mut BTreeMap<u32, f32>,
    warnings: &mut Vec<String>,
    require_match: bool,
) -> Result<(), String> {
    let (mut seen, mut unknown) = (BTreeSet::new(), Vec::new());
    for (k, v) in map {
        let conf = req_unit(v, &format!("Threshold for \"{k}\""))?;
        if !classes.iter().any(|c| c == k) && looks_numeric(k) && !is_canonical_uint(k) {
            return Err(format!("Invalid class ID \"{k}\": must be a non-negative integer or class name."));
        }
        let id = match resolve_class_key(k, classes) {
            ClassLookup::Id(id) if classes.is_empty() || (id as usize) < classes.len() => id,
            ClassLookup::Id(_) => {
                unknown.push(k.clone());
                continue;
            }
            ClassLookup::Unknown(u) => {
                unknown.push(u);
                continue;
            }
            ClassLookup::Ambiguous(a) => {
                return Err(format!("Class name \"{a}\" matches multiple classes; use numeric class IDs."));
            }
        };
        if !seen.insert(id) {
            return Err(format!("Duplicate threshold entry resolving to class {id} (\"{k}\")."));
        }
        out.insert(id, conf);
    }
    if !unknown.is_empty() {
        let sample = unknown.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
        if require_match && out.is_empty() {
            return Err(format!("No matching classes found in this model (unknown: {sample})."));
        }
        let suffix = if unknown.len() > 4 { "…" } else { "" };
        warnings.push(format!(
            "Skipped unknown {}: {sample}{suffix}.",
            if unknown.len() == 1 { "class" } else { "classes" }
        ));
    }
    Ok(())
}

/// Converts a `ThresholdCalibration` into `(global_conf, per_class_map)` filtered to `classes`.
pub fn calibration_to_overrides(
    cal: &ThresholdCalibration,
    classes: &[String],
) -> (Option<f32>, BTreeMap<u32, f32>) {
    if cal.is_empty() {
        return (None, BTreeMap::new());
    }
    let global = valid_unit(cal.global.best_conf).then(|| round_conf(cal.global.best_conf));
    let map = cal
        .per_class
        .iter()
        .filter(|c| valid_unit(c.best_conf) && (classes.is_empty() || (c.class as usize) < classes.len()))
        .map(|c| (c.class, round_conf(c.best_conf)))
        .collect();
    (global, map)
}

#[cfg(test)]
mod tests {
    use super::super::test_util::sbox;
    use super::*;

    #[test]
    fn effective_conf_filtering_and_min_floor_respect_overrides() {
        let ov = BTreeMap::from([(0, 0.70), (1, 0.02)]);
        assert_eq!(
            (effective_conf(0.25, &ov, 0), effective_conf(0.25, &ov, 1), effective_conf(0.25, &ov, 2)),
            (0.70, 0.02, 0.25)
        );
        assert!(
            thresholds_match(&BTreeMap::new(), 0.05, 0.25, &BTreeMap::new())
                && !thresholds_match(&BTreeMap::new(), 0.05, 0.25, &ov)
        );
        assert!(thresholds_match(&ov, 0.25, 0.25, &ov) && !thresholds_match(&ov, 0.25, 0.30, &ov));
        let boxes = [
            sbox(0, "circle", 0.50),
            sbox(0, "circle", 0.75),
            sbox(1, "square", 0.03),
            sbox(2, "triangle", 0.30),
        ];
        assert_eq!(
            filter_detections_with_per_class(&boxes, 0.25, &ov, None)
                .iter()
                .map(|b| (b.class, b.score))
                .collect::<Vec<_>>(),
            vec![(0, 0.75), (1, 0.03), (2, 0.30)]
        );
    }

    #[test]
    fn model_switch_remaps_by_class_name_and_drops_incompatible_classes() {
        let (from, to) = (
            vec!["circle".into(), "square".into(), "triangle".into()],
            vec!["triangle".into(), "circle".into(), "star".into()],
        );
        let ov = BTreeMap::from([(0, 0.40), (1, 0.60), (2, 0.15)]);
        assert_eq!(map_per_class_to_classes(&ov, &from, &to), BTreeMap::from([(0, 0.15), (1, 0.40)]));
        assert!(map_per_class_to_classes(&ov, &from, &["person".into(), "car".into()]).is_empty());
    }

    #[test]
    fn exported_json_deserializes_directly_into_folo_vision_threshold_calibration() {
        let (classes, ov) = (vec!["circle".into(), "square".into()], BTreeMap::from([(0, 0.375), (1, 0.62)]));
        let json = export_thresholds_json(0.30, &ov, &classes).unwrap();
        let cal: ThresholdCalibration = serde_json::from_str(&json).expect("valid ThresholdCalibration");
        cal.validate().expect("passes folo_vision validation");
        assert!(
            (cal.global.best_conf - 0.30).abs() < 1e-5
                && cal.per_class.len() == 2
                && cal.per_class[0].class == 0
                && (cal.per_class[0].best_conf - 0.375).abs() < 1e-5
        );
        let p = parse_thresholds_json(&json, &classes).expect("round-trip parse");
        assert_eq!((p.global_conf, p.per_class, p.warnings.is_empty()), (Some(0.30), ov, true));
    }

    #[test]
    fn parser_accepts_calibration_default_conf_val_json_and_flat_maps_and_rejects_bad_inputs() {
        let classes = vec!["circle".into(), "square".into(), "triangle".into()];
        for (raw, g, pc, w) in [
            (
                r#"{"thresholds":{"global":{"best_conf":0.42},"per_class":[{"class":9,"name":"square","best_conf":0.55},{"class":2,"name":"ghost","best_conf":0.3}]}}"#,
                Some(0.42),
                BTreeMap::from([(1, 0.55)]),
                1,
            ),
            (
                r#"{"default_conf": 0.33, "per_class": {"circle": 0.45, "2": 0.125}}"#,
                Some(0.33),
                BTreeMap::from([(0, 0.45), (2, 0.125)]),
                0,
            ),
            (r#"{"CIRCLE": 0.61, "1": 0.22}"#, None, BTreeMap::from([(0, 0.61), (1, 0.22)]), 0),
            (
                r#"{"best_f1_conf": 0.38, "per_class": [{"class": 0, "map50": 0.9}]}"#,
                Some(0.38),
                BTreeMap::new(),
                1,
            ),
            (r#"{"default_conf": 0}"#, Some(0.0), BTreeMap::new(), 0),
        ] {
            let r = parse_thresholds_json(raw, &classes).unwrap();
            assert_eq!((r.global_conf, r.per_class, r.warnings.len()), (g, pc, w));
        }
        let empty = serde_json::to_string(&ThresholdCalibration::default()).unwrap();
        let wrapped = format!(r#"{{"thresholds":{empty}}}"#);
        for bad in [
            "",
            "{bad",
            r#"{"global":{"best_conf":0,"best_f1":0,"precision":0,"recall":0},"macro_f1":0,"per_class":[]}"#,
            &empty,
            &wrapped,
            r#"{"0": 1.5}"#,
            r#"{"-1": 0.5}"#,
            r#"{"unknown_cls": 0.5}"#,
            r#"{"per_class":[{"class":0,"best_conf":0.2},{"class":0,"best_conf":0.4}]}"#,
        ] {
            assert!(parse_thresholds_json(bad, &classes).is_err(), "expected error for {bad}");
        }
    }

    #[test]
    fn fmt_threshold_preserves_fine_calibration_precision() {
        for (v, want) in [(0.25, "0.25"), (0.4, "0.40"), (0.375, "0.375"), (0.0025, "0.0025")] {
            assert_eq!(fmt_threshold(v), want);
        }
    }
}

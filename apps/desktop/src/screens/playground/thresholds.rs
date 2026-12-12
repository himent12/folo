//! Playground per-class confidence threshold state, effective filtering, cross-model class
//! remapping, JSON import/export (`folo_vision::ThresholdCalibration` / `folo.thresholds.v1`),
//! and collapsible side-rail threshold drawer UI.

use std::collections::{BTreeMap, BTreeSet};

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use folo_vision::{OperatingPoint, ThresholdCalibration};
use serde_json::Value;

use super::{
    BtnState, PlayDivExt, bar_4px, card_box, center_box, col, hover_bg, row, surface, tnum_xs, wrap_row,
};
use crate::api::ScoredBox;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

/// Maximum JSON bytes accepted when importing a thresholds file from disk.
pub const MAX_THRESHOLDS_JSON_BYTES: u64 = 4 * 1024 * 1024;

/// Playground per-class confidence override state owned by `FoloApp`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayThresholdsState {
    pub per_class: BTreeMap<u32, f32>,
    pub expanded: bool,
    pub import_open: bool,
    pub import_error: Option<String>,
    pub import_note: Option<String>,
}

impl PlayThresholdsState {
    pub fn override_count(&self) -> usize {
        self.per_class.len()
    }
    pub fn reset_for_backend(&mut self) {
        *self = Self::default();
    }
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

#[derive(Default, serde::Serialize)]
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
        ..Default::default()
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

/// Classes with no correct detections tie at every cutoff. They inherit the global
/// setting instead of getting the evaluator's arbitrary tie-break value.
pub(crate) fn calibrated_classes(
    cal: &ThresholdCalibration,
) -> impl Iterator<Item = &folo_vision::ClassThreshold> {
    cal.per_class.iter().filter(|c| valid_unit(c.best_conf) && valid_unit(c.best_f1) && c.best_f1 > 0.)
}

/// Exports measured global and per-class thresholds with human-readable class names.
pub fn export_calibration_json(cal: &ThresholdCalibration, classes: &[String]) -> anyhow::Result<String> {
    let entries = calibrated_classes(cal)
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
    pub global_conf: Option<f32>,
    pub per_class: BTreeMap<u32, f32>,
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
        if root.get("precision").and_then(Value::as_f64) == Some(0.)
            && root.get("recall").and_then(Value::as_f64) == Some(0.)
        {
            return Err(
                "Validation found no useful confidence threshold. Existing settings were kept.".into()
            );
        }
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
        Some(Value::Object(o)) => o
            .get("best_conf")
            .or_else(|| o.get("conf"))
            .filter(|v| !v.is_null())
            .map(|v| req_unit(v, "global.best_conf"))
            .transpose()?,
        Some(_) => return Err("global must be an object with best_conf or a number in [0, 1].".into()),
        None => None,
    };
    if global_conf.is_none()
        && let Some(dv) = root.get("default_conf").filter(|v| !v.is_null())
    {
        global_conf = Some(req_unit(dv, "default_conf")?);
    }

    // Desktop v1 manual exports use zero-valued measurement fields for CLI compatibility.
    let no_point = root.get("global").and_then(|g| g.get("best_f1")).and_then(Value::as_f64) == Some(0.);
    let manual = no_point
        && root.get("schema").and_then(Value::as_str) == Some("folo.thresholds.v1")
        && root.get("per_class").and_then(Value::as_array).is_some_and(|rows| {
            rows.iter().all(|r| r["truths"].as_u64() == Some(0) && r["preds"].as_u64() == Some(0))
        });
    if no_point && !manual {
        return Err("Validation found no useful confidence threshold. Existing settings were kept.".into());
    }
    let mut per_class = BTreeMap::new();
    match root.get("per_class").filter(|v| !v.is_null()) {
        Some(Value::Array(arr)) => parse_class_array(arr, classes, &mut per_class, &mut warnings, manual)?,
        Some(Value::Object(map)) => parse_class_map(map, classes, &mut per_class, &mut warnings, false)?,
        Some(_) => {
            return Err(
                "per_class must be an array of { class, best_conf } objects or a { class: conf } map.".into(),
            );
        }
        None => {}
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
    manual: bool,
) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    let mut tied = 0;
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
        let resolved = match (classes.is_empty(), rec.get("name").and_then(Value::as_str)) {
            (true, _) => class_id,
            (false, Some(name)) if classes.get(class_id as usize).is_some_and(|c| c == name) => class_id,
            (false, Some(name)) => match classes.iter().position(|c| c == name) {
                Some(idx) => idx as u32,
                None => {
                    warnings.push(format!("Skipped class \"{name}\" (id {class_id}) not in this model."));
                    continue;
                }
            },
            (false, None) if (class_id as usize) >= classes.len() => {
                warnings.push(format!(
                    "Skipped out-of-range class id {class_id} (model has {} classes).",
                    classes.len()
                ));
                continue;
            }
            (false, None) => class_id,
        };
        let conf = rec
            .get("best_conf")
            .or_else(|| rec.get("conf"))
            .and_then(parse_unit_f32)
            .ok_or_else(|| format!("per_class[{i}].best_conf must be a finite number in [0, 1]."))?;
        if !seen.insert(resolved) {
            return Err(format!("Duplicate per_class entry for class {resolved}."));
        }
        if !manual && rec.get("best_f1").and_then(Value::as_f64) == Some(0.) {
            tied += 1;
            continue;
        }
        out.insert(resolved, conf);
    }
    if tied > 0 {
        let label = if tied == 1 { "class uses" } else { "classes use" };
        warnings.push(format!(
            "{tied} {label} the global threshold because validation found no correct detections."
        ));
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
    let map = calibrated_classes(cal)
        .filter(|c| classes.is_empty() || (c.class as usize) < classes.len())
        .map(|c| (c.class, round_conf(c.best_conf)))
        .collect();
    (global, map)
}

fn thresh_step_btn(
    u: &mut super::PlayCtx<'_, '_, '_, '_>,
    t: &Theme,
    cid: u32,
    name: &str,
    delta: f32,
    off: bool,
) -> AnyElement {
    let (tag, glyph, tip_s) = if delta < 0.0 {
        ("dec", "−", format!("Lower {name} threshold (−0.05)"))
    } else {
        (
            "inc",
            "+",
            if off {
                "Already at maximum threshold (1.00)".into()
            } else {
                format!("Raise {name} threshold (+0.05)")
            },
        )
    };
    let key = format!("play-cls-thr-{tag}-{cid}");
    let b = surface(t.bg_raised, if off { t.line_subtle } else { t.line_control }, radius::SM)
        .id(SharedString::from(key.clone()))
        .size(px(20.))
        .flex()
        .items_center()
        .justify_center()
        .tooltip(crate::controls::tip(tip_s, None));
    if off {
        return b
            .opacity(0.45)
            .cursor_not_allowed()
            .child(text(ty::XS, t.text_tertiary).child(glyph))
            .into_any_element();
    }
    u.bind(
        hover_bg(t, b).child(text(ty::XS, t.text_primary).child(glyph)),
        &key,
        radius::SM,
        move |a, _, cx| {
            let cur = effective_conf(a.play_conf, &a.play_thresholds.per_class, cid);
            a.set_play_class_conf(cid, round_conf((cur + delta).clamp(0.0, 1.0)), cx);
        },
    )
    .into_any_element()
}

impl FoloApp {
    /// Compact inline toggle placed on the left of the row below the Confidence slider.
    pub(super) fn play_per_class_toggle(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (ov, expanded) = (self.play_thresholds.override_count(), self.play_thresholds.expanded);
        let el = hover_bg(t, row(4.).id("play-per-class-toggle").h(px(22.)).ml(px(-4.)).px(px(4.)))
            .tooltip(crate::controls::tip(
                "Adjust per-class confidence thresholds or import/export calibrated JSON",
                None,
            ))
            .child(icon(
                if expanded { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" },
                12.,
                t.text_tertiary,
            ))
            .child(
                text(ty::SM, if ov > 0 || expanded { t.text_primary } else { t.text_secondary })
                    .med()
                    .child("Per-class"),
            )
            .children((ov > 0).then(|| badge(t, ov.to_string(), Tone::Accent)));
        self.play_ctx(window, cx)
            .bind(el, "play-per-class-toggle", radius::SM, |a, _, cx| {
                a.play_thresholds.expanded = !a.play_thresholds.expanded;
                cx.notify();
            })
            .into_any_element()
    }

    /// Expanded per-class threshold drawer (actions, JSON import/export, class list).
    pub(super) fn play_per_class_drawer(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.play_thresholds.expanded {
            return None;
        }
        let classes: Vec<String> = self.play_shown_model().map(|m| m.classes.clone()).unwrap_or_default();
        let (ov, import_open) = (self.play_thresholds.override_count(), self.play_thresholds.import_open);

        let (actions, import_box) = {
            let (err_msg, input_el) =
                (self.play_thresholds.import_error.clone(), self.play_thresh_json.clone());
            let mut u = self.play_ctx(window, cx);
            let reset_st =
                if ov == 0 { BtnState::Off("No per-class overrides active") } else { BtnState::Plain };
            let import_lbl = if import_open { "Hide import" } else { "Import" };
            let actions = wrap_row(4.)
                .child(u.sec_tip(
                    "play-thr-import",
                    import_lbl,
                    "icons/file-text.svg",
                    "Paste or load ThresholdCalibration JSON from `folo val --save-thresholds`",
                    |a, w, cx| {
                        (a.play_thresholds.import_open, a.play_thresholds.import_error) =
                            (!a.play_thresholds.import_open, None);
                        if a.play_thresholds.import_open {
                            w.focus(&a.play_thresh_json.read(cx).focus_handle(cx));
                        }
                        cx.notify();
                    },
                ))
                .child(u.sec_tip(
                    "play-thr-copy",
                    "Copy",
                    "icons/copy.svg",
                    "Copy ThresholdCalibration JSON (compatible with `folo predict --thresholds`)",
                    |a, _, cx| a.copy_play_thresholds_json(cx),
                ))
                .child(u.sec_tip(
                    "play-thr-export",
                    "Export",
                    "icons/download.svg",
                    "Save ThresholdCalibration JSON file for `folo predict --thresholds`",
                    |a, _, cx| a.export_play_thresholds_json(cx),
                ))
                .child(u.sec_st(
                    "play-thr-reset-all",
                    "Reset all",
                    "icons/refresh-cw.svg",
                    reset_st,
                    |a, w, cx| {
                        a.reset_all_play_class_conf(cx);
                        a.focus_key("play-per-class-toggle", w, cx);
                    },
                ));
            let import_box = import_open.then(|| {
                let apply =
                    u.btn("play-thr-apply", "Apply", Btn::Primary, "", BtnState::Plain, |a, w, cx| {
                        let raw = a.play_thresh_json.read(cx).text();
                        if a.apply_play_thresholds_json(&raw, cx) {
                            a.focus_key("play-thr-import", w, cx);
                        }
                    });
                let load = u.sec("play-thr-load-file", "Load .json", "icons/folder-open.svg", |a, w, cx| {
                    a.pick_play_thresholds_file(w, cx)
                });
                let cancel = u.sec("play-thr-cancel", "Cancel", "", |a, w, cx| {
                    a.play_thresh_import_seq += 1;
                    (a.play_thresholds.import_open, a.play_thresholds.import_error) = (false, None);
                    a.focus_key("play-thr-import", w, cx);
                    cx.notify();
                });
                card_box(t.bg_inset, t.line_subtle, 8., 6.)
                    .child(input_el)
                    .when_some(err_msg, |d, msg| {
                        d.child(text(ty::XS, t.danger_text).whitespace_normal().child(msg))
                    })
                    .child(wrap_row(6.).child(apply).child(load).child(cancel))
            });
            (actions, import_box)
        };

        let note = self.play_thresholds.import_note.clone().map(|msg| {
            div()
                .pad_xy(8., 5.)
                .rounded(px(radius::SM))
                .bg(t.accent_muted)
                .child(text(ty::XS, t.accent_text).whitespace_normal().child(msg))
        });
        let legacy_note = (!self.play_thresholds.per_class.is_empty() && self.play_target.is_none() && !self.store.supports_threshold_calibration()).then(|| {
            surface(t.bg_raised, t.line_subtle, radius::SM)
                .pad_xy(8., 5.)
                .child(text(ty::XS, t.text_secondary).whitespace_normal().child("Desktop filters per-class overrides after the server's 300-box cap; switch to Local inference or update folo serve for exact pre-cap filtering."))
        });

        let filter_query = if classes.len() > 8 {
            self.play_thresh_filter.read(cx).text().trim().to_ascii_lowercase()
        } else {
            String::new()
        };
        let filter_box = (classes.len() > 8).then(|| div().child(self.play_thresh_filter.clone()));
        let mut class_ids: Vec<(u32, String)> =
            classes.iter().enumerate().map(|(i, n)| (i as u32, n.clone())).collect();
        class_ids.extend(
            self.play_thresholds
                .per_class
                .keys()
                .filter(|&&c| (c as usize) >= classes.len())
                .map(|&c| (c, format!("class {c}"))),
        );
        if !filter_query.is_empty() {
            class_ids.retain(|(cid, name)| {
                name.to_ascii_lowercase().contains(&filter_query) || cid.to_string() == filter_query
            });
        }

        let global_conf = self.play_conf;
        let rows: Vec<AnyElement> = class_ids
            .into_iter()
            .map(|(cid, name)| {
                let overridden = self.play_thresholds.per_class.contains_key(&cid);
                let eff = effective_conf(global_conf, &self.play_thresholds.per_class, cid);
                let at_max = eff >= 1.0 - 1e-6;
                let mut u = self.play_ctx(window, cx);
                let dec = thresh_step_btn(&mut u, t, cid, &name, -0.05, false);
                let inc = thresh_step_btn(&mut u, t, cid, &name, 0.05, at_max);
                let rst = overridden.then(|| {
                    let k = format!("play-cls-thr-rst-{cid}");
                    let el = hover_bg(t, center_box().id(SharedString::from(k.clone())).size(px(20.)))
                        .tooltip(crate::controls::tip(
                            format!("Reset {name} to global ({})", fmt_threshold(global_conf)),
                            None,
                        ))
                        .child(icon("icons/x.svg", 11., t.text_tertiary));
                    u.bind(el, &k, radius::SM, move |a, w, cx| {
                        a.clear_play_class_conf(cid, cx);
                        let p =
                            if a.play_conf >= 1.0 - 1e-6 { "play-cls-thr-dec" } else { "play-cls-thr-inc" };
                        a.focus_key(&format!("{p}-{cid}"), w, cx);
                    })
                });
                let bar_c =
                    if overridden { t.class_on(cid, crate::theme::Surface::Panel) } else { t.text_tertiary };
                row(6.)
                    .h(px(28.))
                    .px(px(6.))
                    .rounded(px(radius::SM))
                    .when(overridden, |d| d.bg(t.bg_inset))
                    .child(class_swatch(t, cid, 8.))
                    .child(
                        text(ty::XS, if overridden { t.text_primary } else { t.text_secondary })
                            .w_fix(68.)
                            .ellipsis()
                            .child(name),
                    )
                    .child(bar_4px(t.line_subtle, eff.clamp(0.0, 1.0), bar_c).min_w(px(24.)))
                    .child(dec)
                    .child(
                        tnum_xs(if overridden { t.accent_text } else { t.text_tertiary }, fmt_threshold(eff))
                            .w_fix(34.)
                            .text_right(),
                    )
                    .child(inc)
                    .children(rst)
                    .into_any_element()
            })
            .collect();

        let list_body = if rows.is_empty() {
            let msg = if classes.is_empty() {
                "Select a model to customize class thresholds."
            } else {
                "No classes match that filter."
            };
            div().pad(4.).child(text(ty::XS, t.text_tertiary).child(msg)).into_any_element()
        } else {
            col(2.)
                .id("play-thr-list")
                .max_h(px(210.))
                .overflow_y_scroll()
                .track_scroll(&self.play_thresh_scroll)
                .children(rows)
                .into_any_element()
        };

        Some(
            card_box(t.bg_inset, t.line_subtle, 8., 8.)
                .child(actions)
                .children(import_box)
                .children(note)
                .children(legacy_note)
                .children(filter_box)
                .child(list_body)
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::sbox;
    use super::*;

    #[test]
    fn zero_f1_classes_use_the_global_cutoff_in_playground_and_json() {
        use folo_vision::ClassThreshold;
        let classes = ["bolt".into(), "nut".into()];
        let cal = ThresholdCalibration {
            global: OperatingPoint { best_conf: 0.38, best_f1: 0.45, ..Default::default() },
            macro_f1: 0.45,
            per_class: vec![
                ClassThreshold { class: 0, best_conf: 0.28, best_f1: 0.9, truths: 10, ..Default::default() },
                ClassThreshold { class: 1, best_conf: 1., best_f1: 0., truths: 10, ..Default::default() },
            ],
        };
        let (global, overrides) = calibration_to_overrides(&cal, &classes);
        assert_eq!(overrides, BTreeMap::from([(0, 0.28)]));
        assert_eq!(effective_conf(global.unwrap(), &overrides, 1), 0.38);
        let raw = serde_json::to_string(&cal).unwrap();
        let measured = parse_thresholds_json(&raw, &classes).unwrap();
        assert_eq!(measured.global_conf, global);
        assert_eq!(measured.per_class, overrides);
        assert!(measured.warnings[0].contains("global threshold"));
        let explicit = BTreeMap::from([(1, 1.)]);
        let manual = export_thresholds_json(0.38, &explicit, &classes).unwrap();
        assert_eq!(parse_thresholds_json(&manual, &classes).unwrap().per_class, explicit);
        let json = export_calibration_json(&cal, &classes).unwrap();
        let restored = parse_thresholds_json(&json, &classes).unwrap();
        assert_eq!((restored.global_conf, restored.per_class), (global, overrides));
    }

    #[test]
    fn overrides_remapping_round_trip_parsing_and_formatting() {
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
            [(0, 0.75), (1, 0.03), (2, 0.30)]
        );

        let (from, to) = (
            vec!["circle".into(), "square".into(), "triangle".into()],
            vec!["triangle".into(), "circle".into(), "star".into()],
        );
        let remap = BTreeMap::from([(0, 0.40), (1, 0.60), (2, 0.15)]);
        assert_eq!(map_per_class_to_classes(&remap, &from, &to), BTreeMap::from([(0, 0.15), (1, 0.40)]));
        assert!(map_per_class_to_classes(&remap, &from, &["person".into(), "car".into()]).is_empty());

        let (classes2, ov2) =
            (vec!["circle".into(), "square".into()], BTreeMap::from([(0, 0.375), (1, 0.62)]));
        let json = export_thresholds_json(0.30, &ov2, &classes2).unwrap();
        let cal: ThresholdCalibration = serde_json::from_str(&json).expect("valid ThresholdCalibration");
        cal.validate().expect("passes folo_vision validation");
        assert!(
            (cal.global.best_conf - 0.30).abs() < 1e-5
                && cal.per_class.len() == 2
                && cal.per_class[0].class == 0
                && (cal.per_class[0].best_conf - 0.375).abs() < 1e-5
        );
        let p = parse_thresholds_json(&json, &classes2).expect("round-trip parse");
        assert_eq!((p.global_conf, p.per_class, p.warnings.is_empty()), (Some(0.30), ov2, true));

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
        for (v, want) in [(0.25, "0.25"), (0.4, "0.40"), (0.375, "0.375"), (0.0025, "0.0025")] {
            assert_eq!(fmt_threshold(v), want);
        }
    }
}

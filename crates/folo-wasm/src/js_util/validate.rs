//! Strict `f64`-range JSON option validators, omitted-field policies, and track-box JSON validation.

use serde_json::{Map, Value};

use crate::tracker::TrackInputBox;

pub(crate) fn is_int_in_range(f: f64, min: f64, max: f64, inclusive_max: bool) -> bool {
    let upper_ok = if inclusive_max { f <= max } else { f < max };
    f.is_finite() && f >= min && upper_ok && f.fract() == 0.0
}

const WORLD_PLAN_KEYS: &str = "strategy horizon branches numSamples budget beamWidth iterations elites numElites temperature discount terminalPenalty survivalWeighting warmStart actionRepeat initStd minStd momentum noiseMode seed solver denoiseSteps cfgScale";
const OMNI_PLAN_EXTRA_KEYS: &str = "objectives conf iou maxDet valueWeight policyPriorFraction policyPriorWeight fastFuturePrior fastFutureRlFeatures";

fn has_key(keys: &str, name: &str) -> bool {
    keys.split(' ').any(|k| k == name)
}

pub(crate) fn reject_omitted_js_field(
    parent_path: &str,
    name: &str,
    prop_is_undefined: bool,
) -> Result<(), String> {
    if parent_path == "perClassConf" {
        return Err(format!("invalid options: perClassConf[{name}] must be a finite number in [0, 1]"));
    }
    if parent_path.is_empty() && !prop_is_undefined {
        match name {
            "perClassConf" => {
                return Err(
                    "invalid options: perClassConf must be an object mapping class IDs to thresholds".into(),
                );
            }
            "fitMode" => return Err("invalid options: fitMode must be \"stretch\" or \"letterbox\"".into()),
            "classes" => return Err("invalid options: classes must be an array".into()),
            _ => {}
        }
    }
    Ok(())
}

fn reject_omitted_if(
    parent_path: &str,
    name: &str,
    prop_is_undefined: bool,
    matched: bool,
) -> Result<(), String> {
    if parent_path.is_empty() && !prop_is_undefined && matched {
        return Err(format!("invalid options: {name} cannot be a function, symbol, or undefined toJSON()"));
    }
    Ok(())
}

pub(crate) fn reject_omitted_world_plan_field(p: &str, n: &str, u: bool) -> Result<(), String> {
    reject_omitted_if(p, n, u, has_key(WORLD_PLAN_KEYS, n))
}

pub(crate) fn reject_omitted_omni_plan_field(p: &str, n: &str, u: bool) -> Result<(), String> {
    reject_omitted_if(p, n, u, has_key(WORLD_PLAN_KEYS, n) || has_key(OMNI_PLAN_EXTRA_KEYS, n))
}

fn map_f64(map: &Map<String, Value>, key: &str) -> Option<f64> {
    map.get(key).filter(|v| !v.is_null()).and_then(Value::as_f64)
}

fn check_f64_unit_closed(map: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    let Some(f) = map_f64(map, key) else { return Ok(None) };
    if !ok_unit(f) {
        return Err(format!("invalid options: {key} must be finite and in [0, 1], got {f}"));
    }
    Ok(Some(f))
}

fn check_f64_int(
    map: &Map<String, Value>,
    key: &str,
    min: f64,
    max: f64,
    inc: bool,
    desc: impl std::fmt::Display,
) -> Result<(), String> {
    if let Some(f) = map_f64(map, key)
        && !is_int_in_range(f, min, max, inc)
    {
        return Err(format!("invalid options: {key} must be {desc}, got {f}"));
    }
    Ok(())
}

pub(crate) fn check_bounded_int(map: &Map<String, Value>, key: &str, max: usize) -> Result<(), String> {
    check_f64_int(map, key, 1.0, max as f64, true, format_args!("an integer in 1..={max}"))
}

fn ok_pos_f32(f: f64) -> bool {
    f.is_finite() && f > 0.0 && (f as f32) > 0.0 && (f as f32).is_finite()
}
fn ok_unit(f: f64) -> bool {
    f.is_finite() && (0.0..=1.0).contains(&f)
}
fn ok_half_open(f: f64) -> bool {
    f.is_finite() && (0.0..1.0).contains(&f) && (f as f32) < 1.0
}
fn ok_nonneg_f32(f: f64) -> bool {
    f.is_finite() && f >= 0.0 && (f as f32).is_finite()
}

fn check_keys(
    map: &Map<String, Value>,
    keys: &[&str],
    pred: fn(f64) -> bool,
    desc: &str,
) -> Result<(), String> {
    for &key in keys {
        if let Some(f) = map_f64(map, key)
            && !pred(f)
        {
            return Err(format!("invalid options: {key} must be {desc}, got {f}"));
        }
    }
    Ok(())
}

pub(crate) fn validate_option_f64_ranges(map: &Map<String, Value>) -> Result<(), String> {
    check_keys(
        map,
        &[
            "conf",
            "iou",
            "fusionIou",
            "iouRankBlend",
            "mergeThreshold",
            "mergeIou",
            "maskThreshold",
            "opacity",
        ],
        ok_unit,
        "finite and in [0, 1]",
    )?;
    check_keys(map, &["overlap", "overlapX", "overlapY", "iouAlpha"], ok_half_open, "finite and in [0, 1)")?;
    if let Some(sigma) =
        map.get("nmsKind").and_then(Value::as_object).and_then(|o| o.get("sigma")).and_then(Value::as_f64)
        && !ok_pos_f32(sigma)
    {
        return Err(format!("invalid options: nmsKind.sigma must be finite and > 0, got {sigma}"));
    }
    check_keys(map, &["budgetMs"], |f| f.is_finite() && f > 0.0, "finite and > 0")?;
    let max_wu = folo_vision::preset::MAX_PROFILE_WARMUP;
    check_f64_int(map, "warmup", 0.0, max_wu as f64, true, format_args!("an integer in 0..={max_wu}"))?;
    check_bounded_int(map, "repeats", folo_vision::preset::MAX_PROFILE_REPEATS)?;
    if let Some(Value::Array(scales)) = map.get("scales") {
        for (i, item) in scales.iter().enumerate() {
            if let Some(f) = item.as_f64()
                && (!f.is_finite() || f <= 0.0 || (f as f32) <= 0.0)
            {
                return Err(format!("invalid options: scales[{i}] must be finite and positive, got {f}"));
            }
        }
    }
    if let Some(v) = map.get("classes").filter(|v| !v.is_null()) {
        let entries =
            v.as_array().ok_or("invalid options: classes must be an array of class IDs and names")?;
        let is_id = |v: &Value| v.as_f64().is_some_and(|f| is_int_in_range(f, 0.0, u32::MAX as f64, true));
        if let Some(i) = entries.iter().position(|v| !v.is_string() && !is_id(v)) {
            return Err(format!(
                "invalid options: classes[{i}] must be a class ID or a class name, got {}",
                entries[i]
            ));
        }
    }
    if let Some(v) = map.get("range").filter(|v| !v.is_null())
        && !v.as_array().is_some_and(|ends| ends.len() == 2 && ends.iter().all(Value::is_number))
    {
        return Err("invalid options: range must be [near, far], two numbers".into());
    }
    if let Some(v) = map.get("perClassConf").filter(|v| !v.is_null()) {
        let entries = v.as_object().ok_or_else(|| {
            "invalid options: perClassConf must be an object mapping class IDs to thresholds".to_string()
        })?;
        for (k, val) in entries {
            if crate::detector::parse_class_id_key(k).is_none() {
                return Err(format!(
                    "invalid options: perClassConf key `{k}` must be a non-negative integer class ID"
                ));
            }
            match val.as_f64() {
                Some(f) if ok_unit(f) => {}
                Some(f) => {
                    return Err(format!(
                        "invalid options: perClassConf[{k}] must be finite and in [0, 1], got {f}"
                    ));
                }
                None => {
                    return Err(format!(
                        "invalid options: perClassConf[{k}] must be a finite number in [0, 1]"
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_track_option_f64_ranges(map: &Map<String, Value>) -> Result<(), String> {
    let (high, low, new_tr) = (
        check_f64_unit_closed(map, "highThresh")?,
        check_f64_unit_closed(map, "lowThresh")?,
        check_f64_unit_closed(map, "newTrackThresh")?,
    );
    check_keys(
        map,
        &[
            "matchIou",
            "secondMatchIou",
            "tentativeMatchIou",
            "proximityIou",
            "appearanceDist",
            "appearanceMomentum",
            "duplicateIou",
            "inertia",
        ],
        ok_unit,
        "finite and in [0, 1]",
    )?;
    check_bounded_int(map, "deltaT", 1000)?;
    let eff_high = high.unwrap_or(0.5);
    if let Some(l) = low
        && l > eff_high
    {
        return Err(format!("invalid options: lowThresh ({l}) must not exceed highThresh ({eff_high})"));
    }
    if let Some(n) = new_tr
        && n < eff_high
    {
        return Err(format!("invalid options: newTrackThresh ({n}) must be >= highThresh ({eff_high})"));
    }
    Ok(())
}

pub(crate) fn validate_world_load_option_ranges(map: &Map<String, Value>) -> Result<(), String> {
    check_f64_int(map, "denoiseSteps", 1.0, u32::MAX as f64, true, "a positive integer")?;
    check_f64_int(map, "seed", 0.0, 18446744073709551616.0, false, "a non-negative integer")
}

pub(crate) fn validate_world_step_option_ranges(map: &Map<String, Value>) -> Result<(), String> {
    check_f64_int(map, "denoiseSteps", 1.0, u32::MAX as f64, true, "a positive integer")?;
    check_keys(map, &["cfgScale"], ok_nonneg_f32, "finite and >= 0")
}

pub(crate) fn validate_world_plan_option_ranges(map: &Map<String, Value>) -> Result<(), String> {
    for (key, max) in [
        ("horizon", crate::world::MAX_WORLD_PLAN_HORIZON),
        ("actionRepeat", crate::world::MAX_WORLD_PLAN_ACTION_REPEAT),
        ("iterations", crate::world::MAX_WORLD_PLAN_ITERATIONS),
    ] {
        check_bounded_int(map, key, max)?;
    }
    for key in ["branches", "numSamples", "budget", "beamWidth", "elites", "numElites"] {
        check_bounded_int(map, key, crate::world::MAX_WORLD_PLAN_BRANCHES)?;
    }
    check_bounded_int(map, "denoiseSteps", crate::world::MAX_WORLD_PLAN_DENOISE_STEPS as usize)?;
    check_f64_int(map, "seed", 0.0, 18446744073709551616.0, false, "a non-negative integer")?;
    check_keys(
        map,
        &["discount"],
        |f| f.is_finite() && f > 0.0 && f <= 1.0 && (f as f32) > 0.0 && (f as f32) <= 1.0,
        "finite and in (0, 1]",
    )?;
    check_keys(map, &["momentum"], ok_half_open, "finite and in [0, 1)")?;
    check_keys(map, &["temperature", "initStd", "minStd"], ok_pos_f32, "finite and > 0")?;
    check_keys(
        map,
        &["terminalPenalty", "cfgScale", "valueWeight", "policyPriorWeight"],
        ok_nonneg_f32,
        "finite and >= 0",
    )?;
    check_f64_unit_closed(map, "policyPriorFraction")?;
    let eff_init = map_f64(map, "initStd").unwrap_or(0.5);
    if let Some(min) = map_f64(map, "minStd")
        && min > eff_init
    {
        return Err(format!("invalid options: minStd ({min}) must not exceed initStd ({eff_init})"));
    }
    Ok(())
}

/// One element of the `FoloTracker.update` array.
pub(crate) enum ParsedBox {
    Ready(TrackInputBox),
    /// Not yet checked.
    Json(Value),
}

/// Check and convert the elements still in JSON form. The first non-object or overflowing element is reported before
/// any other error.
pub(crate) fn finish_track_boxes(items: Vec<ParsedBox>) -> Result<Vec<TrackInputBox>, String> {
    for (i, item) in items.iter().enumerate() {
        let ParsedBox::Json(item) = item else { continue };
        let Some(map) = item.as_object() else {
            return Err(format!("update: boxes[{i}] must be an object"));
        };
        for key in ["score", "x1", "y1", "x2", "y2"] {
            if let Some(f) = map.get(key).and_then(Value::as_f64)
                && (!f.is_finite() || !(f as f32).is_finite())
            {
                return Err(format!("update: boxes[{i}].{key} overflows f32 range, got {f}"));
            }
        }
    }
    items
        .into_iter()
        .map(|item| match item {
            ParsedBox::Ready(b) => Ok(b),
            ParsedBox::Json(v) => {
                serde_json::from_value(v).map_err(|e| format!("update: invalid detection boxes: {e}"))
            }
        })
        .collect()
}

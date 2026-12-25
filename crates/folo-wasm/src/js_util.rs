//! Safe JS reflection, strict numeric/options validation, typed-array copy, and JS object packing
//! helpers for `folo-wasm`.

use folo_data::world::Action;
use js_sys::{Float32Array, Object, Reflect, Uint8Array};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use wasm_bindgen::prelude::*;

use crate::tracker::{TrackInputBox, TrackerOptions};
use crate::world::{WorldLoadOptions, WorldPlanOptions, WorldStepOptions};

pub(crate) fn js_err(msg: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&msg.to_string()).into()
}

fn call_static1(ctor_name: &str, method_name: &str, arg: &JsValue) -> Result<JsValue, JsValue> {
    let ctor = Reflect::get(&js_sys::global(), &ctor_name.into())
        .map_err(|_| js_err(format!("missing global `{ctor_name}`")))?;
    let method = Reflect::get(&ctor, &method_name.into())
        .map_err(|_| js_err(format!("missing `{ctor_name}.{method_name}`")))?;
    let func = method
        .dyn_into::<js_sys::Function>()
        .map_err(|_| js_err(format!("`{ctor_name}.{method_name}` is not a function")))?;
    Reflect::apply(&func, &ctor, &js_sys::Array::of1(arg)).map_err(|_| js_err("options are not readable"))
}

pub(crate) fn is_js_array(v: &JsValue) -> Result<bool, JsValue> {
    Ok(call_static1("Array", "isArray", v)?.is_truthy())
}

pub(crate) fn own_enumerable_keys(v: &JsValue) -> Result<js_sys::Array, JsValue> {
    call_static1("Object", "keys", v)?
        .dyn_into::<js_sys::Array>()
        .map_err(|_| js_err("options must be an object"))
}

fn maybe_to_json(v: &JsValue) -> Result<Option<JsValue>, JsValue> {
    if !v.is_object() {
        return Ok(None);
    }
    let to_json = Reflect::get(v, &"toJSON".into())
        .map_err(|_| js_err("invalid options: cannot read property `toJSON`"))?;
    let Ok(func) = to_json.dyn_into::<js_sys::Function>() else {
        return Ok(None);
    };
    Reflect::apply(&func, v, &js_sys::Array::new())
        .map(Some)
        .map_err(|_| js_err("invalid options: `toJSON()` threw"))
}

pub(crate) fn read_js_array_len(
    v: &JsValue,
    prefix: &str,
    what: &str,
    min: f64,
    max: f64,
    range_err: &str,
) -> Result<u32, JsValue> {
    let len_val = Reflect::get(v, &"length".into())
        .map_err(|_| js_err(format!("{prefix}: cannot read {what}.length")))?;
    let Some(len_f) = len_val.as_f64() else {
        return Err(js_err(format!("{prefix}: {what}.length is not a number")));
    };
    if !len_f.is_finite() || !(min..=max).contains(&len_f) || len_f.fract() != 0.0 {
        return Err(js_err(format!("{prefix}: {range_err}")));
    }
    Ok(len_f as u32)
}

fn try_js_primitive(v: &JsValue, path: &str) -> Result<Option<Value>, JsValue> {
    if let Some(b) = v.as_bool() {
        return Ok(Some(Value::Bool(b)));
    }
    if let Some(s) = v.as_string() {
        return Ok(Some(Value::String(s)));
    }
    if let Some(f) = v.as_f64() {
        return json_number_from_f64(f, path).map(Some);
    }
    Ok(None)
}

pub(crate) fn js_to_json_value(v: &JsValue, path: &str, depth: usize) -> Result<Option<Value>, JsValue> {
    js_to_json_value_with(v, path, depth, reject_omitted_js_field)
}

pub(crate) fn js_to_json_value_with(
    v: &JsValue,
    path: &str,
    depth: usize,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<Option<Value>, JsValue> {
    if depth > 8 {
        return Err(js_err("invalid options: object nesting too deep"));
    }
    let owned = maybe_to_json(v)?;
    let cur = owned.as_ref().unwrap_or(v);

    if cur.is_undefined() || cur.is_function() || cur.is_symbol() {
        return Ok(None);
    }
    if cur.is_null() {
        return Ok(Some(Value::Null));
    }
    if let Some(prim) = try_js_primitive(cur, path)? {
        return Ok(Some(prim));
    }
    if cur.is_bigint() {
        return Err(js_err(format!("invalid options: {path} cannot be a BigInt")));
    }
    if !cur.is_object() {
        return Err(js_err("invalid options: unsupported JS value"));
    }
    if cur.is_instance_of::<js_sys::Number>()
        || cur.is_instance_of::<js_sys::JsString>()
        || cur.is_instance_of::<js_sys::Boolean>()
    {
        let unwrap_err = |_| js_err(format!("invalid options: cannot unwrap {path}"));
        let value_of = Reflect::get(cur, &"valueOf".into())
            .map_err(unwrap_err)?
            .dyn_into::<js_sys::Function>()
            .map_err(unwrap_err)?;
        let prim = Reflect::apply(&value_of, cur, &js_sys::Array::new()).map_err(unwrap_err)?;
        if let Some(val) = try_js_primitive(&prim, path)? {
            return Ok(Some(val));
        }
    }
    if is_js_array(cur)? {
        let len = read_js_array_len(
            cur,
            "invalid options",
            path,
            0.0,
            10_000.0,
            &format!("invalid array length for {path}"),
        )?;
        let mut items = Vec::with_capacity(len as usize);
        for i in 0..len {
            let item = Reflect::get_u32(cur, i)
                .map_err(|_| js_err(format!("invalid options: cannot read {path}[{i}]")))?;
            let val = js_to_json_value_with(&item, &format!("{path}[{i}]"), depth + 1, reject_omitted)?
                .unwrap_or(Value::Null);
            items.push(val);
        }
        return Ok(Some(Value::Array(items)));
    }
    let keys = own_enumerable_keys(cur)?;
    let mut map = Map::with_capacity(keys.length() as usize);
    for i in 0..keys.length() {
        let key = keys.get(i);
        let Some(name) = key.as_string() else { continue };
        let prop = Reflect::get(cur, &key)
            .map_err(|_| js_err(format!("invalid options: cannot read property `{name}`")))?;
        let child = if path.is_empty() { name.clone() } else { format!("{path}.{name}") };
        if let Some(val) = js_to_json_value_with(&prop, &child, depth + 1, reject_omitted)? {
            map.insert(name, val);
        } else {
            reject_omitted(path, &name, prop.is_undefined()).map_err(js_err)?;
        }
    }
    Ok(Some(Value::Object(map)))
}

const WORLD_PLAN_OPTION_KEYS: &[&str] = &[
    "strategy",
    "horizon",
    "branches",
    "numSamples",
    "budget",
    "beamWidth",
    "iterations",
    "elites",
    "numElites",
    "temperature",
    "discount",
    "terminalPenalty",
    "survivalWeighting",
    "warmStart",
    "actionRepeat",
    "initStd",
    "minStd",
    "momentum",
    "noiseMode",
    "seed",
    "solver",
    "denoiseSteps",
    "cfgScale",
];

const OMNI_PLAN_EXTRA_KEYS: &[&str] = &[
    "objectives",
    "conf",
    "iou",
    "maxDet",
    "valueWeight",
    "policyPriorFraction",
    "policyPriorWeight",
    "fastFuturePrior",
    "fastFutureRlFeatures",
];

pub(crate) fn reject_omitted_js_field(
    parent_path: &str,
    name: &str,
    prop_is_undefined: bool,
) -> Result<(), String> {
    if parent_path == "perClassConf" {
        return Err(format!("invalid options: perClassConf[{name}] must be a finite number in [0, 1]"));
    }
    if parent_path.is_empty() && name == "perClassConf" && !prop_is_undefined {
        return Err("invalid options: perClassConf must be an object mapping class IDs to thresholds".into());
    }
    if parent_path.is_empty() && name == "fitMode" && !prop_is_undefined {
        return Err("invalid options: fitMode must be \"stretch\" or \"letterbox\"".into());
    }
    Ok(())
}

pub(crate) fn reject_omitted_world_plan_field(
    parent_path: &str,
    name: &str,
    prop_is_undefined: bool,
) -> Result<(), String> {
    if parent_path.is_empty() && !prop_is_undefined && WORLD_PLAN_OPTION_KEYS.contains(&name) {
        return Err(format!("invalid options: {name} cannot be a function, symbol, or undefined toJSON()"));
    }
    Ok(())
}

pub(crate) fn reject_omitted_omni_plan_field(
    parent_path: &str,
    name: &str,
    prop_is_undefined: bool,
) -> Result<(), String> {
    if parent_path.is_empty()
        && !prop_is_undefined
        && (WORLD_PLAN_OPTION_KEYS.contains(&name) || OMNI_PLAN_EXTRA_KEYS.contains(&name))
    {
        return Err(format!("invalid options: {name} cannot be a function, symbol, or undefined toJSON()"));
    }
    Ok(())
}

fn json_number_from_f64(f: f64, path: &str) -> Result<Value, JsValue> {
    if !f.is_finite() {
        return Err(js_err(format!("invalid options: {path} must be finite, got {f}")));
    }
    if f.fract() == 0.0 && f >= 0.0 && f <= u64::MAX as f64 && (f as u64) as f64 == f {
        return Ok(Value::Number(serde_json::Number::from(f as u64)));
    }
    serde_json::Number::from_f64(f)
        .map(Value::Number)
        .ok_or_else(|| js_err(format!("invalid options: {path} must be finite, got {f}")))
}

fn map_f64(map: &Map<String, Value>, key: &str) -> Option<f64> {
    map.get(key).filter(|v| !v.is_null()).and_then(Value::as_f64)
}

fn check_f64_unit_closed(map: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    let Some(f) = map_f64(map, key) else { return Ok(None) };
    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
        return Err(format!("invalid options: {key} must be finite and in [0, 1], got {f}"));
    }
    Ok(Some(f))
}

fn check_f64_half_open(map: &Map<String, Value>, key: &str) -> Result<(), String> {
    if let Some(f) = map_f64(map, key)
        && (!f.is_finite() || !(0.0..1.0).contains(&f) || (f as f32) >= 1.0)
    {
        return Err(format!("invalid options: {key} must be finite and in [0, 1), got {f}"));
    }
    Ok(())
}

pub(crate) fn check_bounded_int(map: &Map<String, Value>, key: &str, max: usize) -> Result<(), String> {
    if let Some(f) = map_f64(map, key)
        && (!f.is_finite() || f < 1.0 || f > max as f64 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: {key} must be an integer in 1..={max}, got {f}"));
    }
    Ok(())
}

fn check_seed(map: &Map<String, Value>) -> Result<(), String> {
    if let Some(f) = map_f64(map, "seed")
        && (!f.is_finite() || f < 0.0 || f >= 18446744073709551616.0 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: seed must be a non-negative integer, got {f}"));
    }
    Ok(())
}

fn check_denoise_steps(map: &Map<String, Value>) -> Result<(), String> {
    if let Some(f) = map_f64(map, "denoiseSteps")
        && (!f.is_finite() || f < 1.0 || f > u32::MAX as f64 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: denoiseSteps must be a positive integer, got {f}"));
    }
    Ok(())
}

fn check_nonneg_f32_keys(map: &Map<String, Value>, keys: &[&str]) -> Result<(), String> {
    for &key in keys {
        if let Some(f) = map_f64(map, key)
            && (!f.is_finite() || f < 0.0 || !(f as f32).is_finite())
        {
            return Err(format!("invalid options: {key} must be finite and >= 0, got {f}"));
        }
    }
    Ok(())
}

pub(crate) fn validate_option_f64_ranges(map: &Map<String, Value>) -> Result<(), String> {
    for key in ["conf", "iou", "fusionIou", "iouRankBlend", "mergeThreshold", "mergeIou"] {
        check_f64_unit_closed(map, key)?;
    }
    for key in ["overlap", "overlapX", "overlapY", "iouAlpha"] {
        check_f64_half_open(map, key)?;
    }
    if let Some(sigma) =
        map.get("nmsKind").and_then(Value::as_object).and_then(|o| o.get("sigma")).and_then(Value::as_f64)
        && (!sigma.is_finite() || sigma <= 0.0 || (sigma as f32) <= 0.0 || !(sigma as f32).is_finite())
    {
        return Err(format!("invalid options: nmsKind.sigma must be finite and > 0, got {sigma}"));
    }
    if let Some(f) = map_f64(map, "budgetMs")
        && (!f.is_finite() || f <= 0.0)
    {
        return Err(format!("invalid options: budgetMs must be finite and > 0, got {f}"));
    }
    if let Some(f) = map_f64(map, "warmup")
        && (!f.is_finite()
            || f < 0.0
            || f > folo_vision::preset::MAX_PROFILE_WARMUP as f64
            || f.fract() != 0.0)
    {
        return Err(format!(
            "invalid options: warmup must be an integer in 0..={}, got {f}",
            folo_vision::preset::MAX_PROFILE_WARMUP
        ));
    }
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
    if let Some(v) = map.get("perClassConf").filter(|v| !v.is_null()) {
        let Some(entries) = v.as_object() else {
            return Err(
                "invalid options: perClassConf must be an object mapping class IDs to thresholds".into()
            );
        };
        for (k, val) in entries {
            if crate::detector::parse_class_id_key(k).is_none() {
                return Err(format!(
                    "invalid options: perClassConf key `{k}` must be a non-negative integer class ID"
                ));
            }
            let Some(f) = val.as_f64() else {
                return Err(format!("invalid options: perClassConf[{k}] must be a finite number in [0, 1]"));
            };
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(format!(
                    "invalid options: perClassConf[{k}] must be finite and in [0, 1], got {f}"
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_track_option_f64_ranges(map: &Map<String, Value>) -> Result<(), String> {
    let high = check_f64_unit_closed(map, "highThresh")?;
    let low = check_f64_unit_closed(map, "lowThresh")?;
    let new_tr = check_f64_unit_closed(map, "newTrackThresh")?;
    for key in ["matchIou", "secondMatchIou", "tentativeMatchIou"] {
        check_f64_unit_closed(map, key)?;
    }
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
    check_denoise_steps(map)?;
    check_seed(map)
}

pub(crate) fn validate_world_step_option_ranges(map: &Map<String, Value>) -> Result<(), String> {
    check_denoise_steps(map)?;
    check_nonneg_f32_keys(map, &["cfgScale"])
}

pub(crate) fn validate_world_plan_option_ranges(map: &Map<String, Value>) -> Result<(), String> {
    check_bounded_int(map, "horizon", crate::world::MAX_WORLD_PLAN_HORIZON)?;
    check_bounded_int(map, "actionRepeat", crate::world::MAX_WORLD_PLAN_ACTION_REPEAT)?;
    check_bounded_int(map, "iterations", crate::world::MAX_WORLD_PLAN_ITERATIONS)?;
    for key in ["branches", "numSamples", "budget", "beamWidth", "elites", "numElites"] {
        check_bounded_int(map, key, crate::world::MAX_WORLD_PLAN_BRANCHES)?;
    }
    check_bounded_int(map, "denoiseSteps", crate::world::MAX_WORLD_PLAN_DENOISE_STEPS as usize)?;
    check_seed(map)?;
    if let Some(f) = map_f64(map, "discount")
        && (!f.is_finite() || f <= 0.0 || f > 1.0 || (f as f32) <= 0.0 || (f as f32) > 1.0)
    {
        return Err(format!("invalid options: discount must be finite and in (0, 1], got {f}"));
    }
    check_f64_half_open(map, "momentum")?;
    for key in ["temperature", "initStd", "minStd"] {
        if let Some(f) = map_f64(map, key)
            && (!f.is_finite() || f <= 0.0 || (f as f32) <= 0.0 || !(f as f32).is_finite())
        {
            return Err(format!("invalid options: {key} must be finite and > 0, got {f}"));
        }
    }
    check_nonneg_f32_keys(map, &["terminalPenalty", "cfgScale", "valueWeight", "policyPriorWeight"])?;
    check_f64_unit_closed(map, "policyPriorFraction")?;
    let eff_init = map_f64(map, "initStd").unwrap_or(0.5);
    if let Some(min) = map_f64(map, "minStd")
        && min > eff_init
    {
        return Err(format!("invalid options: minStd ({min}) must not exceed initStd ({eff_init})"));
    }
    Ok(())
}

pub(crate) fn parse_options_with_policy<T: DeserializeOwned + Default>(
    v: Option<&JsValue>,
    validate: fn(&Map<String, Value>) -> Result<(), String>,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<T, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else { return Ok(T::default()) };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let Some(Value::Object(map)) = js_to_json_value_with(v, "", 0, reject_omitted)? else {
        return Err(js_err("options must be an object"));
    };
    validate(&map).map_err(js_err)?;
    serde_json::from_value(Value::Object(map)).map_err(|e| js_err(format!("invalid options: {e}")))
}

pub(crate) fn parse_options<T: DeserializeOwned + Default>(v: Option<&JsValue>) -> Result<T, JsValue> {
    parse_options_with_policy(v, validate_option_f64_ranges, reject_omitted_js_field)
}

pub(crate) fn parse_track_options(v: Option<&JsValue>) -> Result<TrackerOptions, JsValue> {
    parse_options_with_policy(v, validate_track_option_f64_ranges, reject_omitted_js_field)
}

/// Parse load options while extracting binary `vaeBytes` without element-by-element JSON traversal.
pub(crate) fn parse_load_options_with_vae<T: DeserializeOwned + Default>(
    v: Option<&JsValue>,
    allow_vae_bytes: bool,
    vae_op: &str,
    validate_map: fn(&Map<String, Value>) -> Result<(), String>,
) -> Result<(T, Option<Vec<u8>>), JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else {
        return Ok((T::default(), None));
    };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let owned = maybe_to_json(v)?;
    let cur = match owned.as_ref() {
        Some(o) => {
            if !o.is_object() || is_js_array(o)? {
                return Err(js_err("options must be an object"));
            }
            o
        }
        None => v,
    };
    let keys = own_enumerable_keys(cur)?;
    let mut map = Map::with_capacity(keys.length() as usize);
    let mut vae_bytes = None;
    for i in 0..keys.length() {
        let key = keys.get(i);
        let Some(name) = key.as_string() else { continue };
        let prop = Reflect::get(cur, &key)
            .map_err(|_| js_err(format!("invalid options: cannot read property `{name}`")))?;
        if name == "vaeBytes" {
            if !prop.is_undefined() && !prop.is_null() {
                if !allow_vae_bytes {
                    return Err(js_err(
                        "loadWithVae: pass VAE bytes via the vaeBytes argument, not options.vaeBytes",
                    ));
                }
                vae_bytes = Some(bytes_of(&prop, vae_op)?);
            }
            continue;
        }
        if let Some(val) = js_to_json_value(&prop, &name, 1)? {
            map.insert(name, val);
        }
    }
    validate_map(&map).map_err(js_err)?;
    let opts: T =
        serde_json::from_value(Value::Object(map)).map_err(|e| js_err(format!("invalid options: {e}")))?;
    Ok((opts, vae_bytes))
}

pub(crate) fn parse_world_load_options_with_vae(
    v: Option<&JsValue>,
    allow_vae_bytes: bool,
) -> Result<(WorldLoadOptions, Option<Vec<u8>>), JsValue> {
    let (opts, vae) = parse_load_options_with_vae::<WorldLoadOptions>(
        v,
        allow_vae_bytes,
        "load(options.vaeBytes)",
        validate_world_load_option_ranges,
    )?;
    opts.validate().map_err(js_err)?;
    Ok((opts, vae))
}

pub(crate) fn parse_world_step_options(v: Option<&JsValue>) -> Result<WorldStepOptions, JsValue> {
    let opts: WorldStepOptions =
        parse_options_with_policy(v, validate_world_step_option_ranges, reject_omitted_js_field)?;
    opts.validate().map_err(js_err)?;
    Ok(opts)
}

pub(crate) fn parse_world_plan_options(v: Option<&JsValue>) -> Result<WorldPlanOptions, JsValue> {
    parse_options_with_policy(v, validate_world_plan_option_ranges, reject_omitted_world_plan_field)
}

pub(crate) fn parse_required_world_step_options(v: &JsValue, op: &str) -> Result<WorldStepOptions, JsValue> {
    if v.is_undefined() || v.is_null() || !v.is_object() || is_js_array(v)? {
        return Err(js_err(format!("{op}: options must be an object")));
    }
    parse_world_step_options(Some(v))
}

pub(crate) fn parse_optional_seed(v: Option<&JsValue>, op: &str) -> Result<Option<u64>, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else { return Ok(None) };
    let Some(f) = v.as_f64() else {
        return Err(js_err(format!("{op}: seed must be a non-negative integer")));
    };
    if !f.is_finite() || f < 0.0 || f >= 18446744073709551616.0 || f.fract() != 0.0 {
        return Err(js_err(format!("{op}: seed must be a non-negative integer, got {f}")));
    }
    Ok(Some(f as u64))
}

pub(crate) fn parse_u32_handle(v: &JsValue, op: &str) -> Result<u32, JsValue> {
    let Some(f) = v.as_f64() else {
        return Err(js_err(format!("{op}: handle must be a non-negative integer")));
    };
    if !f.is_finite() || f < 0.0 || f > u32::MAX as f64 || f.fract() != 0.0 {
        return Err(js_err(format!("{op}: handle must be a non-negative integer, got {f}")));
    }
    Ok(f as u32)
}

pub(crate) fn parse_track_boxes_json(items: Vec<Value>) -> Result<Vec<TrackInputBox>, String> {
    for (i, item) in items.iter().enumerate() {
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
    serde_json::from_value(Value::Array(items)).map_err(|e| format!("update: invalid detection boxes: {e}"))
}

pub(crate) fn parse_track_boxes(v: &JsValue) -> Result<Vec<TrackInputBox>, JsValue> {
    if !v.is_object() || !is_js_array(v)? {
        return Err(js_err("update: expected an array of detection boxes"));
    }
    let Some(Value::Array(items)) = js_to_json_value(v, "boxes", 0)? else {
        return Err(js_err("update: expected an array of detection boxes"));
    };
    parse_track_boxes_json(items).map_err(js_err)
}

pub(crate) fn to_js(v: &impl Serialize) -> Result<JsValue, JsValue> {
    let s = serde_json::to_string(v).map_err(js_err)?;
    js_sys::JSON::parse(&s)
}

pub(crate) fn set_js_props(op: &str, props: &[(&str, JsValue)]) -> Result<JsValue, JsValue> {
    let obj = Object::new();
    for (key, val) in props {
        Reflect::set(&obj, &(*key).into(), val)
            .map_err(|_| js_err(format!("{op}: failed to set result field `{key}`")))?;
    }
    Ok(obj.into())
}

pub(crate) fn js_opt_f32(v: Option<f32>) -> JsValue {
    v.filter(|x| x.is_finite()).map_or(JsValue::NULL, |x| JsValue::from_f64(f64::from(x)))
}

pub(crate) fn js_opt_bool(v: Option<bool>) -> JsValue {
    v.map_or(JsValue::NULL, JsValue::from_bool)
}

pub(crate) fn js_opt_u8(v: Option<&Vec<u8>>) -> JsValue {
    v.map_or(JsValue::NULL, |b| Uint8Array::from(b.as_slice()).into())
}

fn num(v: &JsValue, key: &str) -> Option<f64> {
    Reflect::get(v, &key.into()).ok()?.as_f64()
}

pub(crate) fn parse_dim(v: Option<&JsValue>, op: &str, name: &str) -> Result<Option<u32>, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else { return Ok(None) };
    let Some(f) = v.as_f64() else {
        return Err(js_err(format!("{op}: {name} must be a positive integer")));
    };
    if !f.is_finite() || f < 1.0 || f > u32::MAX as f64 || f.fract() != 0.0 {
        return Err(js_err(format!("{op}: {name} must be a positive integer, got {f}")));
    }
    Ok(Some(f as u32))
}

fn object_dim(v: &JsValue, op: &str, key: &str) -> Result<Option<u32>, JsValue> {
    let prop = Reflect::get(v, &key.into())
        .map_err(|_| js_err(format!("{op}: expected ImageData or RGBA bytes")))?;
    parse_dim(Some(&prop), op, key)
}

pub(crate) fn checked_rgba_len(w: u32, h: u32, op: &str) -> Result<usize, JsValue> {
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| js_err(format!("{op}: image is too large ({w}x{h})")))
}

/// Extract `(rgba_data_js, width, height, expected_bytes)` from `ImageData`, `{ data, width, height }`,
/// or a raw `Uint8Array` / `Uint8ClampedArray` with explicit dimensions.
pub(crate) fn extract_rgba_source(
    image: &JsValue,
    width: Option<&JsValue>,
    height: Option<&JsValue>,
    op: &str,
) -> Result<(JsValue, u32, u32, usize), JsValue> {
    let w_arg = parse_dim(width, op, "width")?;
    let h_arg = parse_dim(height, op, "height")?;
    let (data, w, h) =
        if image.is_instance_of::<Uint8Array>() || image.is_instance_of::<js_sys::Uint8ClampedArray>() {
            (image.clone(), w_arg, h_arg)
        } else {
            let data = Reflect::get(image, &"data".into())
                .map_err(|_| js_err(format!("{op}: expected ImageData or RGBA bytes")))?;
            let w = if w_arg.is_some() { w_arg } else { object_dim(image, op, "width")? };
            let h = if h_arg.is_some() { h_arg } else { object_dim(image, op, "height")? };
            (data, w, h)
        };
    let (w, h) = w.zip(h).ok_or_else(|| js_err(format!("{op}: width and height are required")))?;
    let expected = checked_rgba_len(w, h, op)?;
    Ok((data, w, h, expected))
}

pub(crate) fn byte_view(v: &JsValue, what: &str) -> Result<(Option<Uint8Array>, usize), JsValue> {
    let bad = || js_err(format!("{what}: expected a Uint8Array, Uint8ClampedArray or ArrayBuffer"));
    let (buf, off, len) = if v.is_instance_of::<js_sys::ArrayBuffer>() {
        (v.clone(), 0.0, num(v, "byteLength").ok_or_else(bad)?)
    } else {
        let buf = Reflect::get(v, &"buffer".into()).map_err(|_| bad())?;
        if !buf.is_instance_of::<js_sys::ArrayBuffer>() {
            return Err(bad());
        }
        (buf, num(v, "byteOffset").ok_or_else(bad)?, num(v, "byteLength").ok_or_else(bad)?)
    };
    if Reflect::get(&buf, &"detached".into()).is_ok_and(|d| d.is_truthy()) {
        return Err(js_err(format!("{what}: the buffer is detached (it was transferred)")));
    }
    if !off.is_finite() || off < 0.0 || !len.is_finite() || len < 0.0 || len > isize::MAX as f64 {
        return Err(bad());
    }
    let byte_len = len as usize;
    if byte_len == 0 {
        return Ok((None, 0));
    }
    let ctor = Reflect::get(&js_sys::global(), &"Uint8Array".into())?.unchecked_into::<js_sys::Function>();
    let args = js_sys::Array::of3(&buf, &off.into(), &len.into());
    let view = Reflect::construct(&ctor, &args)?.unchecked_into::<Uint8Array>();
    Ok((Some(view), byte_len))
}

pub(crate) fn bytes_of(v: &JsValue, what: &str) -> Result<Vec<u8>, JsValue> {
    let (view, _) = byte_view(v, what)?;
    Ok(view.map_or_else(Vec::new, |v| v.to_vec()))
}

pub(crate) fn copy_exact_rgba(
    v: &JsValue,
    expected: usize,
    w: u32,
    h: u32,
    op: &str,
) -> Result<Vec<u8>, JsValue> {
    let (_, byte_len) = byte_view(v, op)?;
    if byte_len != expected {
        return Err(js_err(format!(
            "{op}: expected {expected} RGBA bytes for a {w}x{h} image, got {byte_len}"
        )));
    }
    // Allocate before re-acquiring the view so any wasm memory growth detaching `v` yields a clean JS Error.
    let mut out = vec![0u8; expected];
    let (view, post_len) = byte_view(v, op)?;
    let Some(view) = view else {
        return Err(js_err(format!("{op}: expected {expected} RGBA bytes for a {w}x{h} image, got 0")));
    };
    if post_len != expected || view.length() as usize != expected {
        return Err(js_err(format!(
            "{op}: buffer detached or resized during copy (expected {expected} bytes, got {})",
            view.length()
        )));
    }
    view.copy_to(&mut out);
    Ok(out)
}

pub(crate) fn parse_world_action(v: &JsValue, op: &str) -> Result<Action, JsValue> {
    if let Some(f) = v.as_f64() {
        if !f.is_finite() || f < 0.0 || f > u32::MAX as f64 || f.fract() != 0.0 {
            return Err(js_err(format!("{op}: discrete action must be a non-negative integer, got {f}")));
        }
        return Ok(Action::Discrete(f as u32));
    }
    if v.is_instance_of::<Float32Array>() {
        let (_, byte_len) = byte_view(v, op)?;
        if byte_len == 0 {
            return Ok(Action::Continuous(Vec::new()));
        }
        if !byte_len.is_multiple_of(4) || byte_len / 4 > 10_000 {
            return Err(js_err(format!(
                "{op}: invalid Float32Array action byte length {byte_len} (max 10000 floats)"
            )));
        }
        let mut raw = vec![0u8; byte_len];
        let (view, post_len) = byte_view(v, op)?;
        let Some(view) = view.filter(|vw| post_len == byte_len && vw.length() as usize == byte_len) else {
            return Err(js_err(format!("{op}: Float32Array buffer detached or resized during copy")));
        };
        view.copy_to(&mut raw);
        let vals = raw
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, chunk)| {
                let x = f32::from_le_bytes(*chunk);
                x.is_finite()
                    .then_some(x)
                    .ok_or_else(|| js_err(format!("{op}: continuous action[{i}] contains non-finite value")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Action::Continuous(vals));
    }
    if is_js_array(v)? {
        let len = read_js_array_len(v, op, "action", 0.0, 10_000.0, "invalid continuous action length")?;
        let mut vals = Vec::with_capacity(len as usize);
        for i in 0..len {
            let item =
                Reflect::get_u32(v, i).map_err(|_| js_err(format!("{op}: cannot read action[{i}]")))?;
            let Some(f) = item.as_f64() else {
                return Err(js_err(format!("{op}: action[{i}] must be a finite number")));
            };
            let f32_val = f as f32;
            if !f.is_finite() || !f32_val.is_finite() {
                return Err(js_err(format!("{op}: action[{i}] must be a finite f32, got {f}")));
            }
            vals.push(f32_val);
        }
        return Ok(Action::Continuous(vals));
    }
    Err(js_err(format!("{op}: action must be a non-negative integer, number[], or Float32Array")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::Tracker;

    fn map(s: &str) -> Map<String, Value> {
        match serde_json::from_str::<Value>(s).unwrap() {
            Value::Object(m) => m,
            _ => unreachable!(),
        }
    }

    #[test]
    fn option_validators_and_omitted_field_policies() {
        type ValidatorCase<'a> =
            (fn(&Map<String, Value>) -> Result<(), String>, &'a [&'a str], &'a [&'a str]);
        let cases: &[ValidatorCase<'_>] = &[
            (
                validate_option_f64_ranges,
                &[
                    r#"{"conf":1.0,"iou":0.0,"overlap":0.9999}"#,
                    r#"{"perClassConf":{"0":0.0,"2":0.65,"4294967295":1.0}}"#,
                    r#"{"perClassConf":{}}"#,
                    r#"{"perClassConf":null}"#,
                ],
                &[
                    r#"{"conf":1.00000001}"#,
                    r#"{"iou":-1e-12}"#,
                    r#"{"mergeThreshold":1.00000001}"#,
                    r#"{"mergeIou":1.00000001}"#,
                    r#"{"overlap":0.99999999}"#,
                    r#"{"scales":[1e-50]}"#,
                    r#"{"perClassConf":[]}"#,
                    r#"{"perClassConf":0.5}"#,
                    r#"{"perClassConf":{"-1":0.5}}"#,
                    r#"{"perClassConf":{"+0":0.5}}"#,
                    r#"{"perClassConf":{"00":0.5}}"#,
                    r#"{"perClassConf":{"01":0.5}}"#,
                    r#"{"perClassConf":{"1.5":0.5}}"#,
                    r#"{"perClassConf":{"abc":0.5}}"#,
                    r#"{"perClassConf":{"4294967296":0.5}}"#,
                    r#"{"perClassConf":{"0":1.00000001}}"#,
                    r#"{"perClassConf":{"0":-1e-12}}"#,
                    r#"{"perClassConf":{"0":"0.5"}}"#,
                    r#"{"perClassConf":{"0":null}}"#,
                    r#"{"iouRankBlend":1.00000001}"#,
                    r#"{"iouRankBlend":-1e-12}"#,
                    r#"{"nmsKind":{"kind":"soft_gaussian","sigma":0}}"#,
                    r#"{"nmsKind":{"kind":"soft_gaussian","sigma":1e-300}}"#,
                    r#"{"nmsKind":{"kind":"matrix_gaussian","sigma":1e300}}"#,
                ],
            ),
            (
                validate_track_option_f64_ranges,
                &[r#"{"highThresh":0.5,"lowThresh":0.1,"newTrackThresh":0.6,"matchIou":0.2}"#],
                &[
                    r#"{"highThresh":1.00000001}"#,
                    r#"{"lowThresh":-1e-12}"#,
                    r#"{"highThresh":0.5,"lowThresh":0.50000001}"#,
                    r#"{"highThresh":0.5,"newTrackThresh":0.49999999}"#,
                ],
            ),
            (
                validate_world_load_option_ranges,
                &[
                    r#"{"backend":"auto","precision":"auto","solver":"euler","denoiseSteps":4,"seed":0}"#,
                    r#"{"denoiseSteps":1,"seed":9007199254740991}"#,
                    r#"{"denoiseSteps":null,"seed":null}"#,
                ],
                &[
                    r#"{"denoiseSteps":0}"#,
                    r#"{"denoiseSteps":-1}"#,
                    r#"{"denoiseSteps":1.5}"#,
                    r#"{"denoiseSteps":4294967296}"#,
                    r#"{"seed":-1}"#,
                    r#"{"seed":1.25}"#,
                ],
            ),
            (
                validate_world_step_option_ranges,
                &[
                    r#"{"solver":"midpoint","denoiseSteps":2,"cfgScale":1.5}"#,
                    r#"{"cfgScale":0.0}"#,
                    r#"{"cfgScale":null}"#,
                ],
                &[
                    r#"{"denoiseSteps":0}"#,
                    r#"{"denoiseSteps":2.5}"#,
                    r#"{"cfgScale":-1e-12}"#,
                    r#"{"cfgScale":1e39}"#,
                ],
            ),
            (
                validate_world_plan_option_ranges,
                &[
                    r#"{"strategy":"beam","horizon":4,"branches":16,"beamWidth":4,"discount":0.99,"seed":42}"#,
                    r#"{"strategy":"cem","iterations":2,"elites":4,"momentum":0.25,"initStd":0.5,"minStd":0.05}"#,
                    r#"{"strategy":"mppi","temperature":0.5,"terminalPenalty":0.0,"actionRepeat":2,"discount":1.0}"#,
                    r#"{"valueWeight":1.5,"policyPriorFraction":1.0,"policyPriorWeight":0.25}"#,
                    r#"{"horizon":null,"valueWeight":null,"policyPriorFraction":null}"#,
                ],
                &[
                    r#"{"horizon":0}"#,
                    r#"{"horizon":1000000000}"#,
                    r#"{"branches":0}"#,
                    r#"{"beamWidth":1.5}"#,
                    r#"{"beamWidth":100000}"#,
                    r#"{"iterations":-1}"#,
                    r#"{"iterations":10000}"#,
                    r#"{"elites":0}"#,
                    r#"{"actionRepeat":0}"#,
                    r#"{"actionRepeat":100}"#,
                    r#"{"seed":-1}"#,
                    r#"{"discount":0.0}"#,
                    r#"{"discount":1.00000001}"#,
                    r#"{"discount":1e-50}"#,
                    r#"{"momentum":-1e-12}"#,
                    r#"{"momentum":0.99999999}"#,
                    r#"{"temperature":0.0}"#,
                    r#"{"temperature":1e39}"#,
                    r#"{"initStd":0.1,"minStd":0.2}"#,
                    r#"{"minStd":0.50000001}"#,
                    r#"{"terminalPenalty":-0.001}"#,
                    r#"{"cfgScale":-1e-12}"#,
                    r#"{"valueWeight":-1e-50}"#,
                    r#"{"valueWeight":1e39}"#,
                    r#"{"policyPriorFraction":1.00000001}"#,
                    r#"{"policyPriorFraction":-1e-50}"#,
                    r#"{"policyPriorWeight":-1e-50}"#,
                    r#"{"policyPriorWeight":1e39}"#,
                ],
            ),
        ];
        for (validator, goods, bads) in cases {
            for ok in *goods {
                assert!(validator(&map(ok)).is_ok(), "{ok}");
            }
            for bad in *bads {
                assert!(validator(&map(bad)).is_err(), "{bad}");
            }
        }

        assert!(reject_omitted_js_field("", "perClassConf", true).is_ok());
        assert!(reject_omitted_js_field("", "perClassConf", false).is_err());
        assert!(reject_omitted_js_field("perClassConf", "0", true).is_err());
        assert!(reject_omitted_js_field("", "onTrack", false).is_ok());
        assert!(reject_omitted_world_plan_field("", "onPlan", false).is_ok());
        assert!(reject_omitted_world_plan_field("", "horizon", true).is_ok());
        assert!(reject_omitted_world_plan_field("", "horizon", false).is_err());
        assert!(reject_omitted_omni_plan_field("", "onPlan", false).is_ok());
        for key in [
            "horizon",
            "objectives",
            "conf",
            "valueWeight",
            "policyPriorFraction",
            "policyPriorWeight",
            "fastFuturePrior",
            "fastFutureRlFeatures",
        ] {
            assert!(reject_omitted_omni_plan_field("", key, true).is_ok(), "{key}");
            assert!(reject_omitted_omni_plan_field("", key, false).is_err(), "{key}");
        }
    }

    #[test]
    fn parse_track_boxes_rejects_arrays_and_f32_overflow_without_advancing_tracker() {
        let mut trk = Tracker::default();
        let valid: Value = serde_json::from_str(
            r#"[{"class":0,"name":"person","score":0.9,"x1":10,"y1":10,"x2":50,"y2":60}]"#,
        )
        .unwrap();
        let out = trk.update(&parse_track_boxes_json(valid.as_array().unwrap().clone()).unwrap());
        assert_eq!((out.len(), trk.frame_id(), trk.active_tracks()), (1, 1, 1));

        for (bad_json, needle) in [
            (r#"[[0,"person",0.9,10,10,50,60]]"#, "must be an object"),
            (r#"[{"class":0,"score":1e39,"x1":10,"y1":10,"x2":50,"y2":60}]"#, "overflows f32"),
            (r#"[{"class":0,"score":0.9,"x1":-1e39,"y1":10,"x2":50,"y2":60}]"#, "overflows f32"),
        ] {
            let v: Value = serde_json::from_str(bad_json).unwrap();
            assert!(parse_track_boxes_json(v.as_array().unwrap().clone()).unwrap_err().contains(needle));
        }
        assert_eq!((trk.frame_id(), trk.active_tracks(), trk.lost_tracks()), (1, 1, 0));
    }
}

//! Safe JS reflection, strict numeric/options validation, and typed-array copy helpers for `folo-wasm`.
//!
//! Every property read and JS static call goes through catching [`js_sys::Reflect`] helpers so hostile or revoked
//! proxies, detached `ArrayBuffer`s, `NaN`/`±Infinity`, and `BigInt` values produce clean JS `Error`s rather than
//! panicking or throwing raw exceptions across the wasm boundary.

use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

use crate::tracker::{TrackInputBox, TrackerOptions};
use crate::world::{WorldLoadOptions, WorldPlanOptions, WorldStepOptions};

pub(crate) fn js_err(msg: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&msg.to_string()).into()
}

/// Call a global constructor's static method (`global[ctor][method](arg)`) through `Reflect::apply` so hostile
/// proxies / revoked proxies reject cleanly instead of throwing synchronously out of wasm.
fn call_static1(ctor_name: &str, method_name: &str, arg: &JsValue) -> Result<JsValue, JsValue> {
    let ctor = js_sys::Reflect::get(&js_sys::global(), &ctor_name.into())
        .map_err(|_| js_err(format!("missing global `{ctor_name}`")))?;
    let method = js_sys::Reflect::get(&ctor, &method_name.into())
        .map_err(|_| js_err(format!("missing `{ctor_name}.{method_name}`")))?;
    let func = method
        .dyn_into::<js_sys::Function>()
        .map_err(|_| js_err(format!("`{ctor_name}.{method_name}` is not a function")))?;
    let args = js_sys::Array::of1(arg);
    js_sys::Reflect::apply(&func, &ctor, &args).map_err(|_| js_err("options are not readable"))
}

/// Catching `Array.isArray(v)` (safe even on revoked proxies).
pub(crate) fn is_js_array(v: &JsValue) -> Result<bool, JsValue> {
    Ok(call_static1("Array", "isArray", v)?.is_truthy())
}

/// Catching `Object.keys(v)` (safe on proxies whose `ownKeys` / `getOwnPropertyDescriptor` trap throws).
pub(crate) fn own_enumerable_keys(v: &JsValue) -> Result<js_sys::Array, JsValue> {
    call_static1("Object", "keys", v)?
        .dyn_into::<js_sys::Array>()
        .map_err(|_| js_err("options must be an object"))
}

fn try_js_primitive(v: &JsValue, path: &str) -> Result<Option<serde_json::Value>, JsValue> {
    if let Some(b) = v.as_bool() {
        return Ok(Some(serde_json::Value::Bool(b)));
    }
    if let Some(s) = v.as_string() {
        return Ok(Some(serde_json::Value::String(s)));
    }
    if let Some(f) = v.as_f64() {
        return json_number_from_f64(f, path).map(Some);
    }
    Ok(None)
}

/// Read a single JS value into a [`serde_json::Value`] once via catching `Reflect` calls, honouring `toJSON()`,
/// unwrapping boxed primitives, and strictly rejecting `NaN` / `±Infinity` (unlike `JSON.stringify`, which turns
/// them into `null`).
pub(crate) fn js_to_json_value(
    v: &JsValue,
    path: &str,
    depth: usize,
) -> Result<Option<serde_json::Value>, JsValue> {
    js_to_json_value_with(v, path, depth, reject_omitted_js_field)
}

pub(crate) fn js_to_json_value_with(
    v: &JsValue,
    path: &str,
    depth: usize,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<Option<serde_json::Value>, JsValue> {
    if depth > 8 {
        return Err(js_err("invalid options: object nesting too deep"));
    }
    let owned;
    let cur = if v.is_object() {
        let to_json = js_sys::Reflect::get(v, &"toJSON".into())
            .map_err(|_| js_err("invalid options: cannot read property `toJSON`"))?;
        if let Ok(func) = to_json.dyn_into::<js_sys::Function>() {
            owned = js_sys::Reflect::apply(&func, v, &js_sys::Array::new())
                .map_err(|_| js_err("invalid options: `toJSON()` threw"))?;
            &owned
        } else {
            v
        }
    } else {
        v
    };

    if cur.is_undefined() || cur.is_function() || cur.is_symbol() {
        return Ok(None);
    }
    if cur.is_null() {
        return Ok(Some(serde_json::Value::Null));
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
    // Unwrap boxed JS primitives (`new Number(NaN)`, `new String(...)`, `new Boolean(...)`) safely.
    if cur.is_instance_of::<js_sys::Number>()
        || cur.is_instance_of::<js_sys::JsString>()
        || cur.is_instance_of::<js_sys::Boolean>()
    {
        let unwrap_err = |_| js_err(format!("invalid options: cannot unwrap {path}"));
        let value_of = js_sys::Reflect::get(cur, &"valueOf".into())
            .map_err(unwrap_err)?
            .dyn_into::<js_sys::Function>()
            .map_err(unwrap_err)?;
        let prim = js_sys::Reflect::apply(&value_of, cur, &js_sys::Array::new()).map_err(unwrap_err)?;
        if let Some(val) = try_js_primitive(&prim, path)? {
            return Ok(Some(val));
        }
    }
    if is_js_array(cur)? {
        let len_val = js_sys::Reflect::get(cur, &"length".into())
            .map_err(|_| js_err(format!("invalid options: cannot read {path}.length")))?;
        let Some(len_f) = len_val.as_f64() else {
            return Err(js_err(format!("invalid options: {path}.length is not a number")));
        };
        if !len_f.is_finite() || !(0.0..=10_000.0).contains(&len_f) || len_f.fract() != 0.0 {
            return Err(js_err(format!("invalid options: invalid array length for {path}")));
        }
        let len = len_f as u32;
        let mut items = Vec::with_capacity(len as usize);
        for i in 0..len {
            let item = js_sys::Reflect::get_u32(cur, i)
                .map_err(|_| js_err(format!("invalid options: cannot read {path}[{i}]")))?;
            let val = js_to_json_value_with(&item, &format!("{path}[{i}]"), depth + 1, reject_omitted)?
                .unwrap_or(serde_json::Value::Null);
            items.push(val);
        }
        return Ok(Some(serde_json::Value::Array(items)));
    }
    let keys = own_enumerable_keys(cur)?;
    let mut map = serde_json::Map::with_capacity(keys.length() as usize);
    for i in 0..keys.length() {
        let key = keys.get(i);
        let Some(name) = key.as_string() else {
            continue;
        };
        let prop = js_sys::Reflect::get(cur, &key)
            .map_err(|_| js_err(format!("invalid options: cannot read property `{name}`")))?;
        let child = if path.is_empty() { name.clone() } else { format!("{path}.{name}") };
        if let Some(val) = js_to_json_value_with(&prop, &child, depth + 1, reject_omitted)? {
            map.insert(name, val);
        } else {
            reject_omitted(path, &name, prop.is_undefined()).map_err(js_err)?;
        }
    }
    Ok(Some(serde_json::Value::Object(map)))
}

/// Recognized `WorldPlanOptions` keys where a supplied function, symbol, or `toJSON() -> undefined`
/// must be rejected rather than silently falling back to defaults.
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

/// Reject JS `undefined` / function / symbol (or `toJSON() -> undefined`) values where silently dropping them
/// would hide an invalid `perClassConf` entry or non-object `perClassConf` value. Unknown extra fields on
/// detector/tracker options (such as user callbacks) remain ignored as documented.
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
    Ok(())
}

/// Stricter variant of [`reject_omitted_js_field`] for `WorldPlanOptions`: rejects functions, symbols,
/// or `toJSON() -> undefined` on any recognized planner option key while still ignoring unknown extra
/// keys and treating explicit `undefined` as omitted.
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

/// Extra recognized top-level keys on `OmniPlanOptions` beyond [`WORLD_PLAN_OPTION_KEYS`].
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

/// Same policy as [`reject_omitted_world_plan_field`] extended with `OmniPlanOptions` keys
/// (`objectives`, `conf`, `iou`, `maxDet`, `valueWeight`, `policyPriorFraction`, `policyPriorWeight`,
/// `fastFuturePrior`, `fastFutureRlFeatures`).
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

fn json_number_from_f64(f: f64, path: &str) -> Result<serde_json::Value, JsValue> {
    if !f.is_finite() {
        return Err(js_err(format!("invalid options: {path} must be finite, got {f}")));
    }
    // Preserve exact integer representation when possible so serde integer fields accept JS integers cleanly.
    if f.fract() == 0.0 && f >= 0.0 && f <= u64::MAX as f64 && (f as u64) as f64 == f {
        return Ok(serde_json::Value::Number(serde_json::Number::from(f as u64)));
    }
    let num = serde_json::Number::from_f64(f)
        .ok_or_else(|| js_err(format!("invalid options: {path} must be finite, got {f}")))?;
    Ok(serde_json::Value::Number(num))
}

fn check_f64_unit_closed(
    map: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<f64>, String> {
    let Some(v) = map.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(f) = v.as_f64() else {
        return Ok(None);
    };
    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
        return Err(format!("invalid options: {key} must be finite and in [0, 1], got {f}"));
    }
    Ok(Some(f))
}

/// Validate `f64` detector option ranges BEFORE `serde` narrows them to `f32` (preventing values like
/// `1.00000001` or `-1e-12` from silently rounding into `[0, 1]` when cast to `f32`).
pub(crate) fn validate_option_f64_ranges(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    let check_half_open = |key: &str| -> Result<(), String> {
        if let Some(v) = map.get(key)
            && !v.is_null()
            && let Some(f) = v.as_f64()
            && (!f.is_finite() || !(0.0..1.0).contains(&f) || (f as f32) >= 1.0)
        {
            return Err(format!("invalid options: {key} must be finite and in [0, 1), got {f}"));
        }
        Ok(())
    };
    for key in ["conf", "iou", "mergeThreshold", "mergeIou"] {
        check_f64_unit_closed(map, key)?;
    }
    for key in ["overlap", "overlapX", "overlapY"] {
        check_half_open(key)?;
    }
    if let Some(serde_json::Value::Array(scales)) = map.get("scales") {
        for (i, item) in scales.iter().enumerate() {
            if let Some(f) = item.as_f64()
                && (!f.is_finite() || f <= 0.0 || (f as f32) <= 0.0)
            {
                return Err(format!("invalid options: scales[{i}] must be finite and positive, got {f}"));
            }
        }
    }
    if let Some(v) = map.get("perClassConf")
        && !v.is_null()
    {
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

/// Validate `f64` tracker option ranges and ordering BEFORE `serde` narrows them to `f32`.
pub(crate) fn validate_track_option_f64_ranges(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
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

fn parse_options_with_policy<T: serde::de::DeserializeOwned + Default>(
    v: Option<&JsValue>,
    validate: fn(&serde_json::Map<String, serde_json::Value>) -> Result<(), String>,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<T, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else { return Ok(T::default()) };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let Some(serde_json::Value::Object(map)) = js_to_json_value_with(v, "", 0, reject_omitted)? else {
        return Err(js_err("options must be an object"));
    };
    validate(&map).map_err(js_err)?;
    serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|e| js_err(format!("invalid options: {e}")))
}

fn parse_options_with<T: serde::de::DeserializeOwned + Default>(
    v: Option<&JsValue>,
    validate: fn(&serde_json::Map<String, serde_json::Value>) -> Result<(), String>,
) -> Result<T, JsValue> {
    parse_options_with_policy(v, validate, reject_omitted_js_field)
}

/// Parse a JS options object cleanly via single-pass catching `Reflect` traversal (undefined / null give defaults).
pub(crate) fn parse_options<T: serde::de::DeserializeOwned + Default>(
    v: Option<&JsValue>,
) -> Result<T, JsValue> {
    parse_options_with(v, validate_option_f64_ranges)
}

/// Parse and validate JS `FoloTrackOptions` (undefined / null give defaults).
pub(crate) fn parse_track_options(v: Option<&JsValue>) -> Result<TrackerOptions, JsValue> {
    parse_options_with(v, validate_track_option_f64_ranges)
}

/// Validate `f64` world-model load option ranges before `serde` deserialization.
pub(crate) fn validate_world_load_option_ranges(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    if let Some(v) = map.get("denoiseSteps").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || f < 1.0 || f > u32::MAX as f64 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: denoiseSteps must be a positive integer, got {f}"));
    }
    if let Some(v) = map.get("seed").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || f < 0.0 || f >= 18446744073709551616.0 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: seed must be a non-negative integer, got {f}"));
    }
    Ok(())
}

/// Validate `f64` world-model step option ranges BEFORE `serde` narrows `cfgScale` to `f32`.
pub(crate) fn validate_world_step_option_ranges(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    if let Some(v) = map.get("denoiseSteps").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || f < 1.0 || f > u32::MAX as f64 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: denoiseSteps must be a positive integer, got {f}"));
    }
    if let Some(v) = map.get("cfgScale").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || f < 0.0 || !(f as f32).is_finite())
    {
        return Err(format!("invalid options: cfgScale must be finite and >= 0, got {f}"));
    }
    Ok(())
}

/// Parse and validate JS `WorldLoadOptions`, optionally extracting a binary `vaeBytes` field
/// (`Uint8Array` / `Uint8ClampedArray` / `ArrayBuffer`) in a single pass before JSON traversal so large
/// typed arrays are never enumerated element-by-element.
pub(crate) fn parse_world_load_options_with_vae(
    v: Option<&JsValue>,
    allow_vae_bytes: bool,
) -> Result<(WorldLoadOptions, Option<Vec<u8>>), JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else {
        return Ok((WorldLoadOptions::default(), None));
    };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let owned;
    let cur = {
        let to_json = js_sys::Reflect::get(v, &"toJSON".into())
            .map_err(|_| js_err("invalid options: cannot read property `toJSON`"))?;
        if let Ok(func) = to_json.dyn_into::<js_sys::Function>() {
            owned = js_sys::Reflect::apply(&func, v, &js_sys::Array::new())
                .map_err(|_| js_err("invalid options: `toJSON()` threw"))?;
            if !owned.is_object() || is_js_array(&owned)? {
                return Err(js_err("options must be an object"));
            }
            &owned
        } else {
            v
        }
    };

    let keys = own_enumerable_keys(cur)?;
    let mut map = serde_json::Map::with_capacity(keys.length() as usize);
    let mut vae_bytes = None;
    for i in 0..keys.length() {
        let key = keys.get(i);
        let Some(name) = key.as_string() else {
            continue;
        };
        let prop = js_sys::Reflect::get(cur, &key)
            .map_err(|_| js_err(format!("invalid options: cannot read property `{name}`")))?;
        if name == "vaeBytes" {
            if !prop.is_undefined() && !prop.is_null() {
                if !allow_vae_bytes {
                    return Err(js_err(
                        "loadWithVae: pass VAE bytes via the vaeBytes argument, not options.vaeBytes",
                    ));
                }
                vae_bytes = Some(bytes_of(&prop, "load(options.vaeBytes)")?);
            }
            continue;
        }
        if let Some(val) = js_to_json_value(&prop, &name, 1)? {
            map.insert(name, val);
        }
    }
    validate_world_load_option_ranges(&map).map_err(js_err)?;
    let opts: WorldLoadOptions = serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|e| js_err(format!("invalid options: {e}")))?;
    opts.validate().map_err(js_err)?;
    Ok((opts, vae_bytes))
}

/// Parse and validate JS `WorldStepOptions` (undefined / null give defaults).
pub(crate) fn parse_world_step_options(v: Option<&JsValue>) -> Result<WorldStepOptions, JsValue> {
    let opts: WorldStepOptions = parse_options_with(v, validate_world_step_option_ranges)?;
    opts.validate().map_err(js_err)?;
    Ok(opts)
}

/// Validate `f64` world-model MPC planner option ranges BEFORE `serde` narrows floats to `f32` or
/// integers to `usize`/`u32`/`u64`.
pub(crate) fn validate_world_plan_option_ranges(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    let check_bounded_int = |key: &str, max: usize| -> Result<(), String> {
        if let Some(v) = map.get(key).filter(|v| !v.is_null())
            && let Some(f) = v.as_f64()
            && (!f.is_finite() || f < 1.0 || f > max as f64 || f.fract() != 0.0)
        {
            return Err(format!("invalid options: {key} must be an integer in 1..={max}, got {f}"));
        }
        Ok(())
    };
    check_bounded_int("horizon", crate::world::MAX_WORLD_PLAN_HORIZON)?;
    check_bounded_int("actionRepeat", crate::world::MAX_WORLD_PLAN_ACTION_REPEAT)?;
    check_bounded_int("iterations", crate::world::MAX_WORLD_PLAN_ITERATIONS)?;
    for key in ["branches", "numSamples", "budget", "beamWidth", "elites", "numElites"] {
        check_bounded_int(key, crate::world::MAX_WORLD_PLAN_BRANCHES)?;
    }
    check_bounded_int("denoiseSteps", crate::world::MAX_WORLD_PLAN_DENOISE_STEPS as usize)?;
    if let Some(v) = map.get("seed").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || f < 0.0 || f >= 18446744073709551616.0 || f.fract() != 0.0)
    {
        return Err(format!("invalid options: seed must be a non-negative integer, got {f}"));
    }
    if let Some(v) = map.get("discount").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || f <= 0.0 || f > 1.0 || (f as f32) <= 0.0 || (f as f32) > 1.0)
    {
        return Err(format!("invalid options: discount must be finite and in (0, 1], got {f}"));
    }
    if let Some(v) = map.get("momentum").filter(|v| !v.is_null())
        && let Some(f) = v.as_f64()
        && (!f.is_finite() || !(0.0..1.0).contains(&f) || (f as f32) >= 1.0)
    {
        return Err(format!("invalid options: momentum must be finite and in [0, 1), got {f}"));
    }
    for key in ["temperature", "initStd", "minStd"] {
        if let Some(v) = map.get(key).filter(|v| !v.is_null())
            && let Some(f) = v.as_f64()
            && (!f.is_finite() || f <= 0.0 || (f as f32) <= 0.0 || !(f as f32).is_finite())
        {
            return Err(format!("invalid options: {key} must be finite and > 0, got {f}"));
        }
    }
    for key in ["terminalPenalty", "cfgScale", "valueWeight", "policyPriorWeight"] {
        if let Some(v) = map.get(key).filter(|v| !v.is_null())
            && let Some(f) = v.as_f64()
            && (!f.is_finite() || f < 0.0 || !(f as f32).is_finite())
        {
            return Err(format!("invalid options: {key} must be finite and >= 0, got {f}"));
        }
    }
    check_f64_unit_closed(map, "policyPriorFraction")?;
    let eff_init = map.get("initStd").filter(|v| !v.is_null()).and_then(|v| v.as_f64()).unwrap_or(0.5);
    if let Some(min) = map.get("minStd").filter(|v| !v.is_null()).and_then(|v| v.as_f64())
        && min > eff_init
    {
        return Err(format!("invalid options: minStd ({min}) must not exceed initStd ({eff_init})"));
    }
    Ok(())
}

/// Parse and validate JS `WorldPlanOptions` (undefined / null give defaults).
pub(crate) fn parse_world_plan_options(v: Option<&JsValue>) -> Result<WorldPlanOptions, JsValue> {
    parse_options_with_policy(v, validate_world_plan_option_ranges, reject_omitted_world_plan_field)
}

/// Parse a required JS `WorldStepOptions` object (rejects `undefined`, `null`, arrays, and primitives).
pub(crate) fn parse_required_world_step_options(v: &JsValue, op: &str) -> Result<WorldStepOptions, JsValue> {
    if v.is_undefined() || v.is_null() || !v.is_object() || is_js_array(v)? {
        return Err(js_err(format!("{op}: options must be an object")));
    }
    parse_world_step_options(Some(v))
}

/// Parse an optional non-negative integer seed from JS (`undefined` / `null` -> `None`).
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

/// Parse a non-negative `u32` snapshot handle strictly (rejecting `NaN`, `Infinity`, negatives, fractions).
pub(crate) fn parse_u32_handle(v: &JsValue, op: &str) -> Result<u32, JsValue> {
    let Some(f) = v.as_f64() else {
        return Err(js_err(format!("{op}: handle must be a non-negative integer")));
    };
    if !f.is_finite() || f < 0.0 || f > u32::MAX as f64 || f.fract() != 0.0 {
        return Err(js_err(format!("{op}: handle must be a non-negative integer, got {f}")));
    }
    Ok(f as u32)
}

/// Validate parsed JSON box entries (each must be a JSON object, and every float field must remain finite when
/// narrowed to `f32`) before deserializing into [`TrackInputBox`]. Prevents positional arrays or `f64` overflows
/// like `1e39` (which narrow to `f32::INFINITY`) from silently passing validation and advancing tracker state.
pub(crate) fn parse_track_boxes_json(items: Vec<serde_json::Value>) -> Result<Vec<TrackInputBox>, String> {
    for (i, item) in items.iter().enumerate() {
        let Some(map) = item.as_object() else {
            return Err(format!("update: boxes[{i}] must be an object"));
        };
        for key in ["score", "x1", "y1", "x2", "y2"] {
            if let Some(v) = map.get(key)
                && let Some(f) = v.as_f64()
                && (!f.is_finite() || !(f as f32).is_finite())
            {
                return Err(format!("update: boxes[{i}].{key} overflows f32 range, got {f}"));
            }
        }
    }
    serde_json::from_value(serde_json::Value::Array(items))
        .map_err(|e| format!("update: invalid detection boxes: {e}"))
}

/// Parse a JS array of detection boxes (`FoloTrackInputBox[]`) for `FoloTracker.update`.
pub(crate) fn parse_track_boxes(v: &JsValue) -> Result<Vec<TrackInputBox>, JsValue> {
    if !v.is_object() || !is_js_array(v)? {
        return Err(js_err("update: expected an array of detection boxes"));
    }
    let Some(serde_json::Value::Array(items)) = js_to_json_value(v, "boxes", 0)? else {
        return Err(js_err("update: expected an array of detection boxes"));
    };
    parse_track_boxes_json(items).map_err(js_err)
}

pub(crate) fn to_js(v: &impl serde::Serialize) -> Result<JsValue, JsValue> {
    let s = serde_json::to_string(v).map_err(js_err)?;
    js_sys::JSON::parse(&s)
}

fn num(v: &JsValue, key: &str) -> Option<f64> {
    js_sys::Reflect::get(v, &key.into()).ok()?.as_f64()
}

/// Parse an optional JS pixel dimension, strictly rejecting `NaN`, `Infinity`, negatives, zero, fractions, or
/// non-numeric values rather than letting WebIDL `ToUint32` silently coerce them.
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

/// Read an image property (`width` or `height`) with the same strict validation as [`parse_dim`].
pub(crate) fn object_dim(v: &JsValue, op: &str, key: &str) -> Result<Option<u32>, JsValue> {
    let prop = js_sys::Reflect::get(v, &key.into())
        .map_err(|_| js_err(format!("{op}: expected ImageData or RGBA bytes")))?;
    parse_dim(Some(&prop), op, key)
}

/// Inspect a JS typed array or `ArrayBuffer`, validating that it is not detached and returning a `Uint8Array`
/// view along with its byte length.
pub(crate) fn byte_view(v: &JsValue, what: &str) -> Result<(Option<Uint8Array>, usize), JsValue> {
    let bad = || js_err(format!("{what}: expected a Uint8Array, Uint8ClampedArray or ArrayBuffer"));
    let (buf, off, len) = if v.is_instance_of::<js_sys::ArrayBuffer>() {
        (v.clone(), 0.0, num(v, "byteLength").ok_or_else(bad)?)
    } else {
        let buf = js_sys::Reflect::get(v, &"buffer".into()).map_err(|_| bad())?;
        if !buf.is_instance_of::<js_sys::ArrayBuffer>() {
            return Err(bad());
        }
        (buf, num(v, "byteOffset").ok_or_else(bad)?, num(v, "byteLength").ok_or_else(bad)?)
    };
    if js_sys::Reflect::get(&buf, &"detached".into()).is_ok_and(|d| d.is_truthy()) {
        return Err(js_err(format!("{what}: the buffer is detached (it was transferred)")));
    }
    if !off.is_finite() || off < 0.0 || !len.is_finite() || len < 0.0 || len > isize::MAX as f64 {
        return Err(bad());
    }
    let byte_len = len as usize;
    if byte_len == 0 {
        // Also what a detached buffer reports where `detached` is not implemented.
        return Ok((None, 0));
    }
    let ctor =
        js_sys::Reflect::get(&js_sys::global(), &"Uint8Array".into())?.unchecked_into::<js_sys::Function>();
    let args = js_sys::Array::of3(&buf, &off.into(), &len.into());
    let view = js_sys::Reflect::construct(&ctor, &args)?.unchecked_into::<Uint8Array>();
    Ok((Some(view), byte_len))
}

/// Copy the bytes of a typed array or an `ArrayBuffer`. Everything that can throw in JS goes through catching
/// calls (`Reflect`), so a detached buffer or a wrong type is an `Err`, never an exception through wasm (which
/// would leave a returned promise pending).
pub(crate) fn bytes_of(v: &JsValue, what: &str) -> Result<Vec<u8>, JsValue> {
    let (view, _) = byte_view(v, what)?;
    Ok(view.map_or_else(Vec::new, |v| v.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::{
        parse_track_boxes_json, reject_omitted_js_field, reject_omitted_omni_plan_field,
        reject_omitted_world_plan_field, validate_option_f64_ranges, validate_track_option_f64_ranges,
        validate_world_load_option_ranges, validate_world_plan_option_ranges,
        validate_world_step_option_ranges,
    };
    use crate::tracker::Tracker;

    fn parse_map(s: &str) -> serde_json::Map<String, serde_json::Value> {
        match serde_json::from_str::<serde_json::Value>(s).unwrap() {
            serde_json::Value::Object(m) => m,
            _ => unreachable!(),
        }
    }

    #[test]
    fn f64_range_validator_catches_precision_narrowing_overflows() {
        for ok in [
            r#"{"conf":1.0,"iou":0.0,"overlap":0.9999}"#,
            r#"{"perClassConf":{"0":0.0,"2":0.65,"4294967295":1.0}}"#,
            r#"{"perClassConf":{}}"#,
            r#"{"perClassConf":null}"#,
        ] {
            assert!(validate_option_f64_ranges(&parse_map(ok)).is_ok(), "{ok}");
        }
        for bad in [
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
        ] {
            assert!(validate_option_f64_ranges(&parse_map(bad)).is_err(), "{bad}");
        }

        assert!(reject_omitted_js_field("", "perClassConf", true).is_ok());
        assert!(reject_omitted_js_field("", "perClassConf", false).is_err());
        assert!(reject_omitted_js_field("perClassConf", "0", true).is_err());
        assert!(reject_omitted_js_field("perClassConf", "0", false).is_err());
        assert!(reject_omitted_js_field("", "conf", true).is_ok());
        // Unknown callbacks on detector/tracker options remain ignored; recognized planner keys reject.
        assert!(reject_omitted_js_field("", "onTrack", false).is_ok());
        assert!(reject_omitted_world_plan_field("", "onPlan", false).is_ok());
        assert!(reject_omitted_world_plan_field("", "horizon", true).is_ok());
        assert!(reject_omitted_world_plan_field("", "horizon", false).is_err());
        assert!(reject_omitted_omni_plan_field("", "onPlan", false).is_ok());
        assert!(reject_omitted_omni_plan_field("", "objectives", true).is_ok());
        assert!(reject_omitted_omni_plan_field("", "objectives", false).is_err());
        assert!(reject_omitted_omni_plan_field("", "conf", false).is_err());
        assert!(reject_omitted_omni_plan_field("", "horizon", false).is_err());
        for key in [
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
    fn track_f64_range_validator_catches_narrowing_and_ordering() {
        assert!(
            validate_track_option_f64_ranges(&parse_map(
                r#"{"highThresh":0.5,"lowThresh":0.1,"newTrackThresh":0.6,"matchIou":0.2}"#
            ))
            .is_ok()
        );
        for bad in [
            r#"{"highThresh":1.00000001}"#,
            r#"{"lowThresh":-1e-12}"#,
            r#"{"highThresh":0.5,"lowThresh":0.50000001}"#,
            r#"{"highThresh":0.5,"newTrackThresh":0.49999999}"#,
        ] {
            assert!(validate_track_option_f64_ranges(&parse_map(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn parse_track_boxes_rejects_positional_arrays_and_f32_overflow_without_advancing_tracker() {
        let mut trk = Tracker::default();
        let valid: serde_json::Value = serde_json::from_str(
            r#"[{"class":0,"name":"person","score":0.9,"x1":10,"y1":10,"x2":50,"y2":60}]"#,
        )
        .unwrap();
        let parsed = parse_track_boxes_json(valid.as_array().unwrap().clone()).unwrap();
        let out = trk.update(&parsed);
        assert_eq!((out.len(), trk.frame_id(), trk.active_tracks()), (1, 1, 1));

        // Positional array must be rejected (not coerced via serde's struct-from-seq).
        let seq_val: serde_json::Value = serde_json::from_str(r#"[[0,"person",0.9,10,10,50,60]]"#).unwrap();
        let err = parse_track_boxes_json(seq_val.as_array().unwrap().clone()).unwrap_err();
        assert!(err.contains("must be an object"), "{err}");

        // Finite f64 overflowing f32 (1e39 -> f32::INFINITY) must be rejected before Tracker::update runs.
        for bad_json in [
            r#"[{"class":0,"score":1e39,"x1":10,"y1":10,"x2":50,"y2":60}]"#,
            r#"[{"class":0,"score":0.9,"x1":10,"y1":10,"x2":1e39,"y2":60}]"#,
            r#"[{"class":0,"score":0.9,"x1":-1e39,"y1":10,"x2":50,"y2":60}]"#,
        ] {
            let v: serde_json::Value = serde_json::from_str(bad_json).unwrap();
            let err = parse_track_boxes_json(v.as_array().unwrap().clone()).unwrap_err();
            assert!(err.contains("overflows f32"), "{err}");
        }

        // Tracker frame_id and active tracks must remain completely untouched after rejected inputs.
        assert_eq!((trk.frame_id(), trk.active_tracks(), trk.lost_tracks()), (1, 1, 0));
    }

    #[test]
    fn world_option_range_validators_catch_invalid_values() {
        for ok in [
            r#"{"backend":"auto","precision":"auto","solver":"euler","denoiseSteps":4,"seed":0}"#,
            r#"{"backend":"webgpu","precision":"f16","denoiseSteps":1,"seed":9007199254740991}"#,
            r#"{"denoiseSteps":null,"seed":null}"#,
        ] {
            assert!(validate_world_load_option_ranges(&parse_map(ok)).is_ok(), "{ok}");
        }
        for bad in [
            r#"{"denoiseSteps":0}"#,
            r#"{"denoiseSteps":-1}"#,
            r#"{"denoiseSteps":1.5}"#,
            r#"{"denoiseSteps":4294967296}"#,
            r#"{"seed":-1}"#,
            r#"{"seed":1.25}"#,
        ] {
            assert!(validate_world_load_option_ranges(&parse_map(bad)).is_err(), "{bad}");
        }

        for ok in [
            r#"{"solver":"midpoint","denoiseSteps":2,"cfgScale":1.5}"#,
            r#"{"cfgScale":0.0}"#,
            r#"{"cfgScale":null,"denoiseSteps":null}"#,
        ] {
            assert!(validate_world_step_option_ranges(&parse_map(ok)).is_ok(), "{ok}");
        }
        for bad in [
            r#"{"denoiseSteps":0}"#,
            r#"{"denoiseSteps":2.5}"#,
            r#"{"cfgScale":-1e-12}"#,
            r#"{"cfgScale":1e39}"#,
        ] {
            assert!(validate_world_step_option_ranges(&parse_map(bad)).is_err(), "{bad}");
        }

        for ok in [
            r#"{"strategy":"beam","horizon":4,"branches":16,"beamWidth":4,"discount":0.99,"seed":42}"#,
            r#"{"strategy":"cem","iterations":2,"elites":4,"momentum":0.25,"initStd":0.5,"minStd":0.05}"#,
            r#"{"strategy":"mppi","temperature":0.5,"terminalPenalty":0.0,"actionRepeat":2,"discount":1.0}"#,
            r#"{"horizon":null,"discount":null,"temperature":null}"#,
            r#"{"valueWeight":0.0,"policyPriorFraction":0.0,"policyPriorWeight":0.0}"#,
            r#"{"valueWeight":1.5,"policyPriorFraction":1.0,"policyPriorWeight":0.25}"#,
            r#"{"valueWeight":null,"policyPriorFraction":null,"policyPriorWeight":null}"#,
        ] {
            assert!(validate_world_plan_option_ranges(&parse_map(ok)).is_ok(), "{ok}");
        }
        for bad in [
            r#"{"horizon":0}"#,
            r#"{"horizon":1000000000}"#,
            r#"{"branches":0}"#,
            r#"{"branches":1000000000}"#,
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
            r#"{"valueWeight":-1e-12}"#,
            r#"{"valueWeight":-1e-50}"#,
            r#"{"valueWeight":1e39}"#,
            r#"{"policyPriorFraction":1.00000001}"#,
            r#"{"policyPriorFraction":-1e-12}"#,
            r#"{"policyPriorFraction":-1e-50}"#,
            r#"{"policyPriorWeight":-1e-12}"#,
            r#"{"policyPriorWeight":-1e-50}"#,
            r#"{"policyPriorWeight":1e39}"#,
        ] {
            assert!(validate_world_plan_option_ranges(&parse_map(bad)).is_err(), "{bad}");
        }
    }
}

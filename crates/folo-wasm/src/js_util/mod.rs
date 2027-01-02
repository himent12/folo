//! JS values in and out of the bindings: safe reflection and JSON conversion of options (`validate.rs` checks them),
//! detection boxes (`track.rs`), image calls (`call.rs`), frame and byte-buffer copies, actions, and packing results
//! into JS objects.

mod call;
mod crash;
mod track;
mod validate;

use std::rc::Rc;

use folo_data::world::Action;
use js_sys::{Float32Array, Object, Reflect, Uint8Array};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use wasm_bindgen::prelude::*;

use crate::runtime::{PooledBytes, RgbaPool, with_len};
use crate::tasks::header_len;
use crate::tracker::TrackerOptions;
use crate::world::{WorldLoadOptions, WorldPlanOptions, WorldStepOptions};

pub(crate) use call::{ImageCall, class_mask_of, depth_map_of};
pub(crate) use crash::{catch_crash, promise};
pub(crate) use track::parse_track_boxes;
pub(crate) use validate::*;

delegate_methods! {
    /// Converts a displayable message into a JS `Error`.
    pub(crate) fn js_err(msg: impl std::fmt::Display) -> JsValue => js_sys::Error::new(&msg.to_string()).into();
    /// Returns `Some` when the JS value is neither `undefined` nor `null`.
    pub(crate) fn js_present(v: Option<&JsValue>) -> Option<&JsValue> => v.filter(|val| !val.is_undefined() && !val.is_null());
    /// Checks `Array.isArray(v)`.
    pub(crate) fn is_js_array(v: &JsValue) -> Result<bool, JsValue> => is_array(v).map_err(|_| js_err("options are not readable"));
    fn own_keys(cur: &JsValue) -> Result<js_sys::Array, JsValue> => object_keys(cur).map_err(|_| js_err("options are not readable"));
    fn unreadable_prop(name: &str) -> JsValue => js_err(format!("invalid options: cannot read property `{name}`"));
    fn is_boxed_primitive(v: &JsValue) -> bool => v.is_instance_of::<js_sys::Number>() || v.is_instance_of::<js_sys::JsString>() || v.is_instance_of::<js_sys::Boolean>();
    /// Converts a JS value to JSON using the default omitted-field policy.
    pub(crate) fn js_to_json_value(v: &JsValue, path: &str, depth: usize) -> Result<Option<Value>, JsValue> => js_to_json_value_with(v, path, depth, reject_omitted_js_field);
    fn js_content_to_json(cur: &JsValue, path: &str, depth: usize, reject_omitted: fn(&str, &str, bool) -> Result<(), String>) -> Result<Option<Value>, JsValue> => js_content_to_json_without(cur, &[], path, depth, reject_omitted);
    /// Parses generic options with f64 range checks.
    pub(crate) fn parse_options<T: DeserializeOwned + Default>(v: Option<&JsValue>) -> Result<T, JsValue> => parse_options_with_policy(v, validate_option_f64_ranges, reject_omitted_js_field);
    /// Parses tracker options with f64 range checks.
    pub(crate) fn parse_track_options(v: Option<&JsValue>) -> Result<TrackerOptions, JsValue> => parse_options_with_policy(v, validate_track_option_f64_ranges, reject_omitted_js_field);
    /// Parses world plan options with strict omitted-field checks.
    pub(crate) fn parse_world_plan_options(v: Option<&JsValue>) -> Result<WorldPlanOptions, JsValue> => parse_options_with_policy(v, validate_world_plan_option_ranges, reject_omitted_world_plan_field);
    /// Parses an optional non-negative integer seed.
    pub(crate) fn parse_optional_seed(v: Option<&JsValue>, op: &str) -> Result<Option<u64>, JsValue> => js_present(v).map(|val| parse_js_int(val, op, "seed", 0.0, 18446744073709551616.0, false, "a non-negative integer").map(|f| f as u64)).transpose();
    /// Parses an optional seed, defaulting to `default`.
    pub(crate) fn parse_seed_or(v: Option<&JsValue>, op: &str, default: u64) -> Result<u64, JsValue> => Ok(parse_optional_seed(v, op)?.unwrap_or(default));
    /// Parses a required `u32` JS argument.
    pub(crate) fn parse_u32_arg(v: &JsValue, op: &str, what: &str) -> Result<u32, JsValue> => parse_js_int(v, op, what, 0.0, u32::MAX as f64, true, "a non-negative integer").map(|f| f as u32);
    /// Parses a snapshot handle `u32`.
    pub(crate) fn parse_u32_handle(v: &JsValue, op: &str) -> Result<u32, JsValue> => parse_u32_arg(v, op, "handle");
    /// Parses a non-negative frame count `u32`.
    pub(crate) fn parse_frame_count(v: &JsValue, op: &str) -> Result<u32, JsValue> => parse_u32_arg(v, op, "frames");
    /// Parses a positive integer in `1..=max`.
    pub(crate) fn parse_bounded_usize(v: &JsValue, op: &str, name: &str, max: usize) -> Result<usize, JsValue> => parse_js_int(v, op, name, 1.0, max as f64, true, format_args!("an integer in 1..={max}")).map(|f| f as usize);
    /// Serializes a Rust value to a JS value via JSON.
    pub(crate) fn to_js(v: &impl Serialize) -> Result<JsValue, JsValue> => js_sys::JSON::parse(&serde_json::to_string(v).map_err(js_err)?);
    /// Packs `{ plan, step }` for `planAndStep`.
    pub(crate) fn plan_and_step_to_js(plan: &impl Serialize, step_js: JsValue) -> Result<JsValue, JsValue> => set_js_props("planAndStep", &[("plan", to_js(plan)?), ("step", step_js)]);
    /// Encodes an optional finite `f32` as a JS number or `null`.
    pub(crate) fn js_opt_f32(v: Option<f32>) -> JsValue => v.filter(|x| x.is_finite()).map_or(JsValue::NULL, |x| JsValue::from_f64(f64::from(x)));
    /// Encodes an optional `bool` as a JS boolean or `null`.
    pub(crate) fn js_opt_bool(v: Option<bool>) -> JsValue => v.map_or(JsValue::NULL, JsValue::from_bool);
    /// Encodes an optional byte slice as a `Uint8Array` or `null`.
    pub(crate) fn js_opt_u8(v: Option<&Vec<u8>>) -> JsValue => v.map_or(JsValue::NULL, |b| Uint8Array::from(b.as_slice()).into());
    fn num(v: &JsValue, key: &str) -> Option<f64> => Reflect::get(v, &key.into()).ok()?.as_f64();
    /// Parses an optional positive `u32` image dimension.
    pub(crate) fn parse_dim(v: Option<&JsValue>, op: &str, name: &str) -> Result<Option<u32>, JsValue> => js_present(v).map(|val| parse_js_int(val, op, name, 1.0, u32::MAX as f64, true, "a positive integer").map(|f| f as u32)).transpose();
    /// Copies bytes out of a typed array or `ArrayBuffer`.
    pub(crate) fn bytes_of(v: &JsValue, what: &str) -> Result<Vec<u8>, JsValue> => Ok(byte_view(v, what)?.0.map_or_else(Vec::new, |v| v.to_vec()));
    /// A new buffer for [`copy_exact_rgba`].
    pub(crate) fn zeroed(len: usize) -> Result<Vec<u8>, String> => with_len(Vec::new(), len);
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = Array, js_name = isArray, catch)]
    fn is_array(v: &JsValue) -> Result<bool, JsValue>;
    #[wasm_bindgen(js_namespace = Object, js_name = keys, catch)]
    fn object_keys(v: &JsValue) -> Result<js_sys::Array, JsValue>;

    /// Any JS object, for its `toJSON` property.
    type MaybeToJson;
    #[wasm_bindgen(method, getter, catch, js_name = toJSON)]
    fn to_json(this: &MaybeToJson) -> Result<JsValue, JsValue>;
}

/// Read the properties `keys[from..]` of `cur` in order, each once.
fn for_each_prop(
    cur: &JsValue,
    keys: &js_sys::Array,
    from: u32,
    mut f: impl FnMut(String, JsValue) -> Result<(), JsValue>,
) -> Result<(), JsValue> {
    for i in from..keys.length() {
        let key = keys.get(i);
        let Some(name) = key.as_string() else { continue };
        let prop = Reflect::get(cur, &key).map_err(|_| unreadable_prop(&name))?;
        f(name, prop)?;
    }
    Ok(())
}

fn maybe_to_json(v: &JsValue) -> Result<Option<JsValue>, JsValue> {
    if !v.is_object() {
        return Ok(None);
    }
    let to_json = v.unchecked_ref::<MaybeToJson>().to_json().map_err(|_| unreadable_prop("toJSON"))?;
    let Ok(func) = to_json.dyn_into::<js_sys::Function>() else {
        return Ok(None);
    };
    Reflect::apply(&func, v, &js_sys::Array::new())
        .map(Some)
        .map_err(|_| js_err("invalid options: `toJSON()` threw"))
}

fn parse_js_int(
    v: &JsValue,
    op: &str,
    what: &str,
    min: f64,
    max: f64,
    inclusive_max: bool,
    desc: impl std::fmt::Display,
) -> Result<f64, JsValue> {
    let f = v.as_f64().ok_or_else(|| js_err(format!("{op}: {what} must be {desc}")))?;
    bail_if!(
        !is_int_in_range(f, min, max, inclusive_max),
        js_err(format!("{op}: {what} must be {desc}, got {f}"))
    );
    Ok(f)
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
    bail_if!(!is_int_in_range(len_f, min, max, true), js_err(format!("{prefix}: {range_err}")));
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

pub(crate) fn js_to_json_value_with(
    v: &JsValue,
    path: &str,
    depth: usize,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<Option<Value>, JsValue> {
    bail_if!(depth > 8, js_err("invalid options: object nesting too deep"));
    let replaced = maybe_to_json(v)?;
    js_content_to_json(replaced.as_ref().unwrap_or(v), path, depth, reject_omitted)
}

/// [`js_content_to_json`] that leaves out the properties `skip` of `cur` itself.
fn js_content_to_json_without(
    cur: &JsValue,
    skip: &[&str],
    path: &str,
    depth: usize,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<Option<Value>, JsValue> {
    if cur.is_undefined() || cur.is_function() || cur.is_symbol() {
        return Ok(None);
    }
    if cur.is_null() {
        return Ok(Some(Value::Null));
    }
    if let Some(prim) = try_js_primitive(cur, path)? {
        return Ok(Some(prim));
    }
    bail_if!(cur.is_bigint(), js_err(format!("invalid options: {path} cannot be a BigInt")));
    bail_if!(!cur.is_object(), js_err("invalid options: unsupported JS value"));
    if is_boxed_primitive(cur) {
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
    let mut map = Map::new();
    for_each_prop(cur, &own_keys(cur)?, 0, |name, prop| {
        if skip.contains(&name.as_str()) {
            return Ok(());
        }
        insert_json_prop(&mut map, name, &prop, path, depth, reject_omitted)
    })?;
    Ok(Some(Value::Object(map)))
}

/// Convert property `name` of the object at `path` and add it to `map`, unless JSON omits it.
fn insert_json_prop(
    map: &mut Map<String, Value>,
    name: String,
    prop: &JsValue,
    path: &str,
    depth: usize,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<(), JsValue> {
    let child = if path.is_empty() { name.clone() } else { format!("{path}.{name}") };
    if let Some(val) = js_to_json_value_with(prop, &child, depth + 1, reject_omitted)? {
        map.insert(name, val);
    } else {
        reject_omitted(path, &name, prop.is_undefined()).map_err(js_err)?;
    }
    Ok(())
}

fn json_number_from_f64(f: f64, path: &str) -> Result<Value, JsValue> {
    bail_if!(!f.is_finite(), js_err(format!("invalid options: {path} must be finite, got {f}")));
    if f.fract() == 0.0 && f >= 0.0 && f <= u64::MAX as f64 && (f as u64) as f64 == f {
        return Ok(Value::Number(serde_json::Number::from(f as u64)));
    }
    serde_json::Number::from_f64(f)
        .map(Value::Number)
        .ok_or_else(|| js_err(format!("invalid options: {path} must be finite, got {f}")))
}

fn require_js_obj<'a>(v: &'a JsValue, msg: &str) -> Result<&'a JsValue, JsValue> {
    bail_if!(!v.is_object() || is_js_array(v)?, js_err(msg));
    Ok(v)
}

pub(crate) fn parse_options_with_policy<T: DeserializeOwned + Default>(
    v: Option<&JsValue>,
    validate: fn(&Map<String, Value>) -> Result<(), String>,
    reject_omitted: fn(&str, &str, bool) -> Result<(), String>,
) -> Result<T, JsValue> {
    let Some(v) = js_present(v) else { return Ok(T::default()) };
    require_js_obj(v, "options must be an object")?;
    let Some(Value::Object(map)) = js_to_json_value_with(v, "", 0, reject_omitted)? else {
        return Err(js_err("options must be an object"));
    };
    validate(&map).map_err(js_err)?;
    serde_json::from_value(Value::Object(map)).map_err(|e| js_err(format!("invalid options: {e}")))
}

/// Parse load options while extracting binary `vaeBytes` without element-by-element JSON traversal.
pub(crate) fn parse_load_options_with_vae<T: DeserializeOwned + Default>(
    v: Option<&JsValue>,
    allow_vae_bytes: bool,
    vae_op: &str,
    validate_map: fn(&Map<String, Value>) -> Result<(), String>,
) -> Result<(T, Option<Vec<u8>>), JsValue> {
    let Some(v) = js_present(v) else { return Ok((T::default(), None)) };
    require_js_obj(v, "options must be an object")?;
    let owned = maybe_to_json(v)?;
    let cur = match owned.as_ref() {
        Some(o) => require_js_obj(o, "options must be an object")?,
        None => v,
    };
    let mut map = Map::new();
    let mut vae_bytes = None;
    for_each_prop(cur, &own_keys(cur)?, 0, |name, prop| {
        if name == "vaeBytes" {
            if js_present(Some(&prop)).is_some() {
                bail_if!(
                    !allow_vae_bytes,
                    js_err("loadWithVae: pass VAE bytes via the vaeBytes argument, not options.vaeBytes",)
                );
                vae_bytes = Some(bytes_of(&prop, vae_op)?);
            }
            return Ok(());
        }
        if let Some(val) = js_to_json_value(&prop, &name, 1)? {
            map.insert(name, val);
        }
        Ok(())
    })?;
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

pub(crate) fn parse_required_world_step_options(v: &JsValue, op: &str) -> Result<WorldStepOptions, JsValue> {
    bail_if!(
        js_present(Some(v)).is_none() || !v.is_object() || is_js_array(v)?,
        js_err(format!("{op}: options must be an object"))
    );
    parse_world_step_options(Some(v))
}

/// Shared `wasm-bindgen` lifecycle & snapshot methods for [`crate::FoloWorld`] and [`crate::FoloOmni`].
macro_rules! impl_world_js_common {
    ($class:ident, $runtime:ty, restore: $restore:ident, info_type: $info_ty:literal, info_doc: $info_doc:literal) => {
        impl $class {
            fn run_gen<F: std::future::Future<Output = Result<JsValue, JsValue>> + 'static>(
                &self,
                f: impl FnOnce(std::rc::Rc<$runtime>, u64) -> F,
            ) -> js_sys::Promise {
                crate::js_util::promise(f(self.inner.clone(), self.inner.generation()))
            }
        }

        #[wasm_bindgen]
        impl $class {
            #[doc = $info_doc]
            #[wasm_bindgen(unchecked_return_type = $info_ty)]
            pub fn info(&self) -> Result<JsValue, JsValue> {
                crate::js_util::to_js(&self.inner.info())
            }

            /// Active execution backend (`"webgpu"` or `"cpu"`).
            #[wasm_bindgen(unchecked_return_type = "FoloBackend")]
            pub fn backend(&self) -> String {
                self.inner.backend().as_str().to_string()
            }

            /// Clear any cached MPC planner warm-start distribution and reset the planner step counter.
            #[wasm_bindgen(js_name = resetPlanner)]
            pub fn reset_planner(&self) {
                self.inner.reset_planner();
            }

            /// Restore a previously forked snapshot handle without consuming it. (TypeScript: declared in `TS_TYPES`.)
            #[wasm_bindgen(skip_typescript)]
            pub fn restore(&self, handle: JsValue) -> Result<(), JsValue> {
                self.inner
                    .$restore(crate::js_util::parse_u32_handle(&handle, "restore")?)
                    .map_err(crate::js_util::js_err)
            }

            /// Release a previously forked snapshot handle. (TypeScript: declared in `TS_TYPES`.)
            #[wasm_bindgen(js_name = dropSnapshot, skip_typescript)]
            pub fn drop_snapshot(&self, handle: JsValue) -> Result<(), JsValue> {
                self.inner.drop_snapshot(crate::js_util::parse_u32_handle(&handle, "dropSnapshot")?);
                Ok(())
            }

            /// Update the active default ODE sampling configuration. (TypeScript: declared in `TS_TYPES`.)
            #[wasm_bindgen(js_name = setSampleConfig, skip_typescript)]
            pub fn set_sample_config(&self, options: JsValue) -> Result<(), JsValue> {
                let opts = crate::js_util::parse_required_world_step_options(&options, "setSampleConfig")?;
                self.inner
                    .set_sample_config(opts.solver, opts.denoise_steps, opts.cfg_scale)
                    .map_err(crate::js_util::js_err)
            }
        }
    };
}
pub(crate) use impl_world_js_common;

pub(crate) fn set_js_props(op: &str, props: &[(&str, JsValue)]) -> Result<JsValue, JsValue> {
    let obj = Object::new();
    for (key, val) in props {
        Reflect::set(&obj, &(*key).into(), val)
            .map_err(|_| js_err(format!("{op}: failed to set result field `{key}`")))?;
    }
    Ok(obj.into())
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

pub(crate) fn prepare_rgba_input(
    image: &JsValue,
    width: Option<&JsValue>,
    height: Option<&JsValue>,
    op: &str,
    pool: &Rc<RgbaPool>,
) -> Result<(PooledBytes, u32, u32), JsValue> {
    let (data, w, h, expected) = extract_rgba_source(image, width, height, op)?;
    Ok((copy_exact_rgba(&data, expected, w, h, op, |len| pool.take(len))?, w, h))
}

/// Rejects a buffer that was transferred, for example to a worker.
fn check_attached(buffer: &JsValue, what: &str) -> Result<(), JsValue> {
    bail_if!(
        Reflect::get(buffer, &"detached".into()).is_ok_and(|d| d.is_truthy()),
        js_err(format!("{what}: the buffer is detached (it was transferred)"))
    );
    Ok(())
}

pub(crate) fn byte_view(v: &JsValue, what: &str) -> Result<(Option<Uint8Array>, usize), JsValue> {
    let bad = || js_err(format!("{what}: expected a Uint8Array, Uint8ClampedArray or ArrayBuffer"));
    let (buf, off, len) = if v.is_instance_of::<js_sys::ArrayBuffer>() {
        (v.clone(), 0.0, num(v, "byteLength").ok_or_else(bad)?)
    } else {
        let buf = Reflect::get(v, &"buffer".into()).map_err(|_| bad())?;
        bail_if!(!buf.is_instance_of::<js_sys::ArrayBuffer>(), bad());
        (buf, num(v, "byteOffset").ok_or_else(bad)?, num(v, "byteLength").ok_or_else(bad)?)
    };
    check_attached(&buf, what)?;
    bail_if!(
        !off.is_finite() || off < 0.0 || !len.is_finite() || len < 0.0 || len > isize::MAX as f64,
        bad()
    );
    if len as usize == 0 {
        return Ok((None, 0));
    }
    let ctor = Reflect::get(&js_sys::global(), &"Uint8Array".into())?.unchecked_into::<js_sys::Function>();
    let view = Reflect::construct(&ctor, &js_sys::Array::of3(&buf, &off.into(), &len.into()))?
        .unchecked_into::<Uint8Array>();
    Ok((Some(view), len as usize))
}

/// The start of a `.folo` file up to the end of its header, without copying the weights into wasm memory.
pub(crate) fn header_bytes_of(v: &JsValue, what: &str) -> Result<Vec<u8>, JsValue> {
    let (view, len) = byte_view(v, what)?;
    let start = |n: usize| view.as_ref().map_or_else(Vec::new, |v| v.subarray(0, n as u32).to_vec());
    let header = header_len(&start(8), len).map_err(|e| js_err(format!("{what}: {e}")))?;
    Ok(start(header))
}

/// Take an `expected`-byte buffer from `alloc` before re-acquiring the view so any wasm memory growth detaching `v`
/// yields a clean JS Error.
fn copy_detached_safe_bytes<B: AsMut<[u8]>>(
    v: &JsValue,
    expected: usize,
    op: &str,
    alloc: impl FnOnce(usize) -> Result<B, String>,
    empty_err: impl FnOnce() -> String,
    detach_err: impl FnOnce(usize) -> String,
) -> Result<B, JsValue> {
    let mut out = alloc(expected).map_err(|e| js_err(format!("{op}: {e}")))?;
    let (view, post_len) = byte_view(v, op)?;
    let view = view.ok_or_else(|| js_err(empty_err()))?;
    bail_if!(
        post_len != expected || view.length() as usize != expected,
        js_err(detach_err(view.length() as usize))
    );
    view.copy_to(out.as_mut());
    Ok(out)
}

pub(crate) fn copy_exact_rgba<B: AsMut<[u8]>>(
    v: &JsValue,
    expected: usize,
    w: u32,
    h: u32,
    op: &str,
    alloc: impl FnOnce(usize) -> Result<B, String>,
) -> Result<B, JsValue> {
    let (_, byte_len) = byte_view(v, op)?;
    bail_if!(
        byte_len != expected,
        js_err(format!("{op}: expected {expected} RGBA bytes for a {w}x{h} image, got {byte_len}"))
    );
    copy_detached_safe_bytes(
        v,
        expected,
        op,
        alloc,
        || format!("{op}: expected {expected} RGBA bytes for a {w}x{h} image, got 0"),
        |got| format!("{op}: buffer detached or resized during copy (expected {expected} bytes, got {got})"),
    )
}

pub(crate) fn parse_world_action(v: &JsValue, op: &str) -> Result<Action, JsValue> {
    if let Some(f) = v.as_f64() {
        bail_if!(
            !is_int_in_range(f, 0.0, u32::MAX as f64, true),
            js_err(format!("{op}: discrete action must be a non-negative integer, got {f}"))
        );
        return Ok(Action::Discrete(f as u32));
    }
    if v.is_instance_of::<Float32Array>() {
        let (_, byte_len) = byte_view(v, op)?;
        if byte_len == 0 {
            return Ok(Action::Continuous(Vec::new()));
        }
        bail_if!(
            !byte_len.is_multiple_of(4) || byte_len / 4 > 10_000,
            js_err(format!("{op}: invalid Float32Array action byte length {byte_len} (max 10000 floats)"))
        );
        let detach = || format!("{op}: Float32Array buffer detached or resized during copy");
        let raw = copy_detached_safe_bytes(v, byte_len, op, zeroed, detach, |_| detach())?;
        let vals = raw
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let x = f32::from_le_bytes(*c);
                x.is_finite()
                    .then_some(x)
                    .ok_or_else(|| js_err(format!("{op}: continuous action[{i}] contains non-finite value")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Action::Continuous(vals));
    }
    if is_js_array(v)? {
        let len = read_js_array_len(v, op, "action", 0.0, 10_000.0, "invalid continuous action length")?;
        let vals = (0..len)
            .map(|i| {
                let item =
                    Reflect::get_u32(v, i).map_err(|_| js_err(format!("{op}: cannot read action[{i}]")))?;
                let f = item
                    .as_f64()
                    .ok_or_else(|| js_err(format!("{op}: action[{i}] must be a finite number")))?;
                let x = f as f32;
                (f.is_finite() && x.is_finite())
                    .then_some(x)
                    .ok_or_else(|| js_err(format!("{op}: action[{i}] must be a finite f32, got {f}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Action::Continuous(vals));
    }
    Err(js_err(format!("{op}: action must be a non-negative integer, number[], or Float32Array")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::Tracker;

    fn map(s: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(s).unwrap().as_object().unwrap().clone()
    }

    fn parse_track_boxes_json(items: Vec<Value>) -> Result<Vec<crate::tracker::TrackInputBox>, String> {
        finish_track_boxes(items.into_iter().map(ParsedBox::Json).collect())
    }

    #[test]
    fn plan_validates_branch_count_before_denoise_steps() {
        let opts = map(r#"{"branches":0,"denoiseSteps":0}"#);
        assert_eq!(
            validate_world_plan_option_ranges(&opts).unwrap_err(),
            format!(
                "invalid options: branches must be an integer in 1..={}, got 0",
                crate::world::MAX_WORLD_PLAN_BRANCHES
            )
        );
    }

    #[test]
    fn option_validators_and_omitted_field_policies() {
        type Validator = fn(&Map<String, Value>) -> Result<(), String>;
        let check_pairs = |v: Validator, goods: &[&str], bads: &[&str]| {
            for ok in goods {
                assert!(v(&map(ok)).is_ok(), "{ok}");
            }
            for bad in bads {
                assert!(v(&map(bad)).is_err(), "{bad}");
            }
        };
        let check_kv_err = |v: Validator, groups: &[(&str, &str)]| {
            for &(k, vals) in groups {
                for val in vals.split_whitespace() {
                    let s = format!(r#"{{"{k}":{val}}}"#);
                    assert!(v(&map(&s)).is_err(), "{s}");
                }
            }
        };

        check_pairs(
            validate_option_f64_ranges,
            &[
                r#"{"conf":1.0,"iou":0.0,"overlap":0.9999}"#,
                r#"{"perClassConf":{"0":0.0,"2":0.65,"4294967295":1.0}}"#,
                r#"{"perClassConf":{}}"#,
                r#"{"perClassConf":null}"#,
                r#"{"classes":[0,4294967295,"person","3"],"agnosticNms":true}"#,
                r#"{"classes":[]}"#,
                r#"{"classes":null}"#,
            ],
            &[
                r#"{"scales":[1e-50]}"#,
                r#"{"perClassConf":[]}"#,
                r#"{"perClassConf":0.5}"#,
                r#"{"classes":"person"}"#,
                r#"{"classes":{"0":1}}"#,
                r#"{"nmsKind":{"kind":"soft_gaussian","sigma":0}}"#,
                r#"{"nmsKind":{"kind":"soft_gaussian","sigma":1e-300}}"#,
                r#"{"nmsKind":{"kind":"matrix_gaussian","sigma":1e300}}"#,
            ],
        );
        check_kv_err(
            validate_option_f64_ranges,
            &[
                ("conf", "1.00000001"),
                ("iou", "-1e-12"),
                ("mergeThreshold", "1.00000001"),
                ("mergeIou", "1.00000001"),
                ("overlap", "0.99999999"),
                ("iouRankBlend", "1.00000001 -1e-12"),
                ("maskThreshold", "1.00000001 -1e-12"),
                ("classes", "[-1] [1.5] [4294967296] [null] [[0]] [0,true]"),
            ],
        );
        for bad_k in "-1 +0 00 01 1.5 abc 4294967296".split_whitespace() {
            assert!(
                validate_option_f64_ranges(&map(&format!(r#"{{"perClassConf":{{"{bad_k}":0.5}}}}"#)))
                    .is_err()
            );
        }
        for bad_v in r#"1.00000001 -1e-12 "0.5" null"#.split_whitespace() {
            assert!(
                validate_option_f64_ranges(&map(&format!(r#"{{"perClassConf":{{"0":{bad_v}}}}}"#))).is_err()
            );
        }
        for (v, goods, bads, kvs) in [
            (
                validate_track_option_f64_ranges as Validator,
                &[r#"{"highThresh":0.5,"lowThresh":0.1,"newTrackThresh":0.6,"matchIou":0.2}"#][..],
                &[
                    r#"{"highThresh":1.00000001}"#,
                    r#"{"lowThresh":-1e-12}"#,
                    r#"{"highThresh":0.5,"lowThresh":0.50000001}"#,
                    r#"{"highThresh":0.5,"newTrackThresh":0.49999999}"#,
                ][..],
                &[
                    ("proximityIou", "1.00000001"),
                    ("appearanceDist", "-1e-12"),
                    ("appearanceMomentum", "1.00000001"),
                    ("duplicateIou", "-1e-12"),
                    ("inertia", "1.00000001"),
                    ("deltaT", "0 1.5 1001"),
                ][..],
            ),
            (
                validate_world_load_option_ranges,
                &[
                    r#"{"backend":"auto","precision":"auto","solver":"euler","denoiseSteps":4,"seed":0}"#,
                    r#"{"denoiseSteps":1,"seed":9007199254740991}"#,
                    r#"{"denoiseSteps":null,"seed":null}"#,
                ],
                &[],
                &[("denoiseSteps", "0 -1 1.5 4294967296"), ("seed", "-1 1.25")],
            ),
            (
                validate_world_step_option_ranges,
                &[
                    r#"{"solver":"midpoint","denoiseSteps":2,"cfgScale":1.5}"#,
                    r#"{"cfgScale":0.0}"#,
                    r#"{"cfgScale":null}"#,
                ],
                &[],
                &[("denoiseSteps", "0 2.5"), ("cfgScale", "-1e-12 1e39")],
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
                &[r#"{"initStd":0.1,"minStd":0.2}"#],
                &[
                    ("horizon", "0 1000000000"),
                    ("branches", "0"),
                    ("beamWidth", "1.5 100000"),
                    ("iterations", "-1 10000"),
                    ("elites", "0"),
                    ("actionRepeat", "0 100"),
                    ("seed", "-1"),
                    ("discount", "0.0 1.00000001 1e-50"),
                    ("momentum", "-1e-12 0.99999999"),
                    ("temperature", "0.0 1e39"),
                    ("minStd", "0.50000001"),
                    ("terminalPenalty", "-0.001"),
                    ("cfgScale", "-1e-12"),
                    ("valueWeight", "-1e-50 1e39"),
                    ("policyPriorFraction", "1.00000001 -1e-50"),
                    ("policyPriorWeight", "-1e-50 1e39"),
                ],
            ),
        ] {
            check_pairs(v, goods, bads);
            check_kv_err(v, kvs);
        }
        type RejectFn = fn(&str, &str, bool) -> Result<(), String>;
        for (f, p, k, u, ok) in [
            (reject_omitted_js_field as RejectFn, "", "perClassConf", true, true),
            (reject_omitted_js_field, "", "perClassConf", false, false),
            (reject_omitted_js_field, "perClassConf", "0", true, false),
            (reject_omitted_js_field, "", "classes", true, true),
            (reject_omitted_js_field, "", "classes", false, false),
            (reject_omitted_js_field, "", "onTrack", false, true),
            (reject_omitted_world_plan_field, "", "onPlan", false, true),
            (reject_omitted_world_plan_field, "", "horizon", true, true),
            (reject_omitted_world_plan_field, "", "horizon", false, false),
            (reject_omitted_omni_plan_field, "", "onPlan", false, true),
        ] {
            assert_eq!(f(p, k, u).is_ok(), ok, "{p}.{k} ({u})");
        }
        for key in "horizon objectives conf valueWeight policyPriorFraction policyPriorWeight fastFuturePrior fastFutureRlFeatures".split_whitespace() {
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

//! `wasm-bindgen` JS wrapper ([`FoloOmni`]) over [`crate::omni::OmniRuntime`].

use std::rc::Rc;

use js_sys::{Object, Promise, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::detector::DetectOptions;
use crate::js_util::{
    bytes_of, is_js_array, js_err, js_to_json_value, js_to_json_value_with, object_dim, own_enumerable_keys,
    parse_dim, parse_optional_seed, parse_options, parse_required_world_step_options, parse_u32_handle,
    reject_omitted_omni_plan_field, to_js, validate_option_f64_ranges, validate_world_load_option_ranges,
    validate_world_plan_option_ranges, validate_world_step_option_ranges,
};
use crate::omni::{
    MAX_OMNI_SNAPSHOTS_CAP, OmniLoadOptions, OmniPlanOptions, OmniPolicyInfo, OmniResetOutput, OmniRuntime,
    OmniStepOptions, OmniStepOutput, OmniTemporalOptions,
};
use crate::world::WorldActionValue;
use crate::world_js::{copy_exact_rgba, parse_world_action};

/// Unified FOLO-Omni Vision + World model (`folo-omni-*`) loaded from `.folo` (`folo.task = "omni"`)
/// bytes, running on WebGPU (`folo-gpu`) or the wasm CPU backend (`folo-core`, SIMD128).
///
/// Create with `FoloOmni.load(bytes, options?)`; call `free()` to release wasm and WebGPU buffers.
#[wasm_bindgen]
pub struct FoloOmni {
    inner: Rc<OmniRuntime>,
}

#[wasm_bindgen]
impl FoloOmni {
    /// Load a `.folo` (`folo.task = "omni"`) file (`Uint8Array` or `ArrayBuffer`) onto WebGPU or CPU.
    /// Pass `options.vaeBytes` when loading a latent-space (`latentSpace: true`) omni model.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloOmni, JsValue> {
        let bytes = bytes_of(&bytes, "FoloOmni.load")?;
        let opts = parse_omni_load_options(options_.as_ref())?;
        let rt = OmniRuntime::load(bytes, opts).await.map_err(js_err)?;
        Ok(FoloOmni { inner: Rc::new(rt) })
    }

    /// Model architecture, capability flags, action space, backend, precision, and diagnostics.
    #[wasm_bindgen(unchecked_return_type = "FoloOmniInfo")]
    pub fn info(&self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.info())
    }

    /// Active execution backend (`"webgpu"` or `"cpu"`).
    #[wasm_bindgen(unchecked_return_type = "FoloBackend")]
    pub fn backend(&self) -> String {
        self.inner.backend().as_str().to_string()
    }

    /// Single-frame object detection on `ImageData`, `{ data, width, height }`, or raw RGBA bytes
    /// with `width` and `height`. Resolves to `FoloOmniDetectResult`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn detect(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        let prepared = prepare_rgba_input(&image, width.as_ref(), height.as_ref(), "detect")
            .and_then(|(buf, w, h)| Ok((buf, w, h, parse_options::<DetectOptions>(options_.as_ref())?)));
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let (rgba, w, h, opts) = prepared?;
            let out = inner.detect_rgba(&rgba, w, h, opts).await.map_err(js_err)?;
            to_js(&out)
        })
    }

    /// Reset both rollout and temporal engines from a built-in environment (`"arena"`, `"breakout"`,
    /// or `"drive"`), retaining a shadow environment for Real vs Model split-screen.
    /// Returns `FoloOmniResetResult` with a tight RGBA `Uint8Array`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = resetEnv, skip_typescript)]
    pub fn reset_env(&self, env_name: &str, seed: Option<JsValue>) -> Result<JsValue, JsValue> {
        let seed =
            parse_optional_seed(seed.as_ref(), "resetEnv")?.unwrap_or_else(|| self.inner.default_seed());
        let out = self.inner.reset_env(env_name, seed).map_err(js_err)?;
        reset_output_to_js(out)
    }

    /// Reset both rollout and temporal engines from an RGBA image (`ImageData`, `{ data, width, height }`,
    /// or raw RGBA bytes with `width` and `height`), returning `FoloOmniResetResult`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = resetRgba, skip_typescript)]
    pub fn reset_rgba(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        seed: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let (rgba, w, h) = prepare_rgba_input(&image, width.as_ref(), height.as_ref(), "resetRgba")?;
        let seed =
            parse_optional_seed(seed.as_ref(), "resetRgba")?.unwrap_or_else(|| self.inner.default_seed());
        let out = self.inner.reset_rgba(&rgba, w, h, seed).map_err(js_err)?;
        reset_output_to_js(out)
    }

    /// Advance the autoregressive FOLO-Omni world model by one step with a discrete index (`number`)
    /// or continuous vector (`number[]` or `Float32Array`), resolving to `FoloOmniStepResult`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn step(&self, action: JsValue, options_: Option<JsValue>) -> Promise {
        let entry_gen = self.inner.generation();
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let act = parse_world_action(&action, "step")?;
            let opts = parse_omni_step_options(options_.as_ref())?;
            let out = inner.step_action_at(act, opts, Some(entry_gen)).await.map_err(js_err)?;
            omni_step_output_to_js(out)
        })
    }

    /// Run streaming temporal object detection on the next observed RGBA frame with optional
    /// `prevAction` and `usePredictiveFusion` toggle, resolving to `FoloOmniTemporalResult`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = detectNext, skip_typescript)]
    pub fn detect_next(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        prev_action: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        let entry_gen = self.inner.generation();
        let prepared = (|| -> Result<_, JsValue> {
            let (rgba, w, h) = prepare_rgba_input(&image, width.as_ref(), height.as_ref(), "detectNext")?;
            let prev_act = match prev_action.as_ref().filter(|v| !v.is_undefined() && !v.is_null()) {
                Some(v) => Some(parse_world_action(v, "detectNext")?),
                None => None,
            };
            let opts = parse_omni_temporal_options(options_.as_ref())?;
            Ok((rgba, w, h, prev_act, opts))
        })();
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let (rgba, w, h, prev_act, opts) = prepared?;
            let out =
                inner.detect_next_at(&rgba, w, h, prev_act, opts, Some(entry_gen)).await.map_err(js_err)?;
            to_js(&out)
        })
    }

    /// Snapshot the current rollout state (and shadow environment) in O(1), returning a handle for
    /// `restore` and `dropSnapshot`.
    pub fn fork(&self) -> Result<u32, JsValue> {
        self.inner.fork_snapshot().map_err(js_err)
    }

    /// Restore a previously forked snapshot handle without consuming it.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn restore(&self, id: JsValue) -> Result<(), JsValue> {
        let handle = parse_u32_handle(&id, "restore")?;
        self.inner.restore_snapshot(handle).map_err(js_err)
    }

    /// Release a previously forked snapshot handle. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = dropSnapshot, skip_typescript)]
    pub fn drop_snapshot(&self, id: JsValue) -> Result<(), JsValue> {
        let handle = parse_u32_handle(&id, "dropSnapshot")?;
        self.inner.drop_snapshot(handle);
        Ok(())
    }

    /// Plan from the current omni state using Object-Aware MPC (`NeuralReward`, `Approach`, `Avoid`,
    /// `AlignAxis`, `KeepVisible`) and execute the recommended action, resolving to
    /// `FoloOmniPlanAndStepResult`. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = planAndStep, skip_typescript)]
    pub fn plan_and_step(&self, options_: Option<JsValue>) -> Promise {
        let entry_gen = self.inner.generation();
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let opts = parse_omni_plan_options(options_.as_ref())?;
            let out = inner.plan_and_step_at(opts, Some(entry_gen)).await.map_err(js_err)?;
            let obj = Object::new();
            let plan_js = to_js(&out.plan)?;
            let step_js = omni_step_output_to_js(out.step)?;
            Reflect::set(&obj, &"plan".into(), &plan_js)
                .map_err(|_| js_err("planAndStep: failed to set result field `plan`"))?;
            Reflect::set(&obj, &"step".into(), &step_js)
                .map_err(|_| js_err("planAndStep: failed to set result field `step`"))?;
            Ok(obj.into())
        })
    }

    /// Clear any cached MPC planner warm-start distribution and reset the planner step counter.
    #[wasm_bindgen(js_name = resetPlanner)]
    pub fn reset_planner(&self) {
        self.inner.reset_planner();
    }

    /// Load a v1 (`LegacyPool + V-critic`) or v2 (`GeoSpatial + SimNorm + Q-critic`)
    /// `folo.task = "omni-rl"` policy from `.folo` bytes (`Uint8Array` or `ArrayBuffer`) and attach
    /// it to this runtime for `selectPolicyAction` and policy-guided `planAndStep`.
    /// Returns `FoloOmniPolicyInfo`. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = loadPolicyFromBytes, skip_typescript)]
    pub fn load_policy_from_bytes(&self, bytes: JsValue) -> Result<JsValue, JsValue> {
        let bytes = bytes_of(&bytes, "loadPolicyFromBytes")?;
        let meta = self.inner.load_policy_from_bytes(&bytes).map_err(js_err)?;
        to_js(&OmniPolicyInfo::from(&meta))
    }

    /// Detach any currently loaded `omni-rl` policy from this runtime and cached planner.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = clearPolicy, skip_typescript)]
    pub fn clear_policy(&self) {
        self.inner.clear_policy();
    }

    /// Whether an `omni-rl` policy is currently attached to this runtime.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = hasPolicy, skip_typescript)]
    pub fn has_policy(&self) -> bool {
        self.inner.has_policy()
    }

    /// Select an action directly from the attached `omni-rl` policy using the current rollout state,
    /// returning a `WorldActionValue` (`number` for discrete, `number[]` for continuous).
    /// `deterministic` defaults to `true` (greedy argmax / mean); pass `false` to sample stochastically
    /// with optional `seed` (defaults to load-time `seed`). (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = selectPolicyAction, skip_typescript)]
    pub fn select_policy_action(
        &self,
        deterministic: Option<JsValue>,
        seed: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let greedy = match deterministic.as_ref().filter(|v| !v.is_undefined() && !v.is_null()) {
            Some(v) => {
                v.as_bool().ok_or_else(|| js_err("selectPolicyAction: deterministic must be a boolean"))?
            }
            None => true,
        };
        let seed = parse_optional_seed(seed.as_ref(), "selectPolicyAction")?
            .unwrap_or_else(|| self.inner.default_seed());
        let action = self.inner.select_policy_action(greedy, seed).map_err(js_err)?;
        to_js(&WorldActionValue::from(&action))
    }

    /// Update the active default ODE sampling configuration (`solver`, `denoiseSteps`, `cfgScale`).
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = setSampleConfig, skip_typescript)]
    pub fn set_sample_config(&self, options: JsValue) -> Result<(), JsValue> {
        let opts = parse_required_world_step_options(&options, "setSampleConfig")?;
        self.inner.set_sample_config(opts.solver, opts.denoise_steps, opts.cfg_scale).map_err(js_err)
    }
}

fn prepare_rgba_input(
    image: &JsValue,
    width: Option<&JsValue>,
    height: Option<&JsValue>,
    op: &str,
) -> Result<(Vec<u8>, u32, u32), JsValue> {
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
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| js_err(format!("{op}: image is too large ({w}x{h})")))?;
    let buf = copy_exact_rgba(&data, expected, w, h, op)?;
    Ok((buf, w, h))
}

fn parse_omni_load_options(v: Option<&JsValue>) -> Result<OmniLoadOptions, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else {
        return Ok(OmniLoadOptions::default());
    };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let owned;
    let cur = {
        let to_json = Reflect::get(v, &"toJSON".into())
            .map_err(|_| js_err("invalid options: cannot read property `toJSON`"))?;
        if let Ok(func) = to_json.dyn_into::<js_sys::Function>() {
            owned = Reflect::apply(&func, v, &js_sys::Array::new())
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
        let Some(name) = key.as_string() else { continue };
        let prop = Reflect::get(cur, &key)
            .map_err(|_| js_err(format!("invalid options: cannot read property `{name}`")))?;
        if name == "vaeBytes" {
            if !prop.is_undefined() && !prop.is_null() {
                vae_bytes = Some(bytes_of(&prop, "FoloOmni.load(options.vaeBytes)")?);
            }
            continue;
        }
        if let Some(val) = js_to_json_value(&prop, &name, 1)? {
            map.insert(name, val);
        }
    }
    validate_world_load_option_ranges(&map).map_err(js_err)?;
    if let Some(val) = map.get("maxSnapshots").filter(|x| !x.is_null())
        && let Some(f) = val.as_f64()
        && (!f.is_finite() || f < 1.0 || f > MAX_OMNI_SNAPSHOTS_CAP as f64 || f.fract() != 0.0)
    {
        return Err(js_err(format!(
            "invalid options: maxSnapshots must be an integer in 1..={MAX_OMNI_SNAPSHOTS_CAP}, got {f}"
        )));
    }
    let mut opts: OmniLoadOptions = serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|e| js_err(format!("invalid options: {e}")))?;
    opts.vae_bytes = vae_bytes;
    opts.validate().map_err(js_err)?;
    Ok(opts)
}

fn parse_omni_step_options(v: Option<&JsValue>) -> Result<OmniStepOptions, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else {
        return Ok(OmniStepOptions::default());
    };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let Some(serde_json::Value::Object(map)) = js_to_json_value(v, "", 0)? else {
        return Err(js_err("options must be an object"));
    };
    validate_world_step_option_ranges(&map).map_err(js_err)?;
    validate_option_f64_ranges(&map).map_err(js_err)?;
    let opts: OmniStepOptions = serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|e| js_err(format!("invalid options: {e}")))?;
    opts.resolve_nms().map_err(js_err)?;
    Ok(opts)
}

fn parse_omni_temporal_options(v: Option<&JsValue>) -> Result<OmniTemporalOptions, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else {
        return Ok(OmniTemporalOptions::default());
    };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let Some(serde_json::Value::Object(map)) = js_to_json_value(v, "", 0)? else {
        return Err(js_err("options must be an object"));
    };
    validate_world_step_option_ranges(&map).map_err(js_err)?;
    validate_option_f64_ranges(&map).map_err(js_err)?;
    let opts: OmniTemporalOptions = serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|e| js_err(format!("invalid options: {e}")))?;
    opts.resolve_nms().map_err(js_err)?;
    Ok(opts)
}

fn parse_omni_plan_options(v: Option<&JsValue>) -> Result<OmniPlanOptions, JsValue> {
    let Some(v) = v.filter(|v| !v.is_undefined() && !v.is_null()) else {
        return Ok(OmniPlanOptions::default());
    };
    if !v.is_object() || is_js_array(v)? {
        return Err(js_err("options must be an object"));
    }
    let Some(serde_json::Value::Object(map)) =
        js_to_json_value_with(v, "", 0, reject_omitted_omni_plan_field)?
    else {
        return Err(js_err("options must be an object"));
    };
    validate_world_plan_option_ranges(&map).map_err(js_err)?;
    validate_option_f64_ranges(&map).map_err(js_err)?;
    serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|e| js_err(format!("invalid options: {e}")))
}

fn reset_output_to_js(out: OmniResetOutput) -> Result<JsValue, JsValue> {
    let obj = Object::new();
    let set = |key: &str, val: JsValue| -> Result<(), JsValue> {
        Reflect::set(&obj, &key.into(), &val)
            .map_err(|_| js_err(format!("reset: failed to set result field `{key}`")))?;
        Ok(())
    };
    set("width", JsValue::from_f64(out.width as f64))?;
    set("height", JsValue::from_f64(out.height as f64))?;
    set("rgba", Uint8Array::from(out.rgba.as_slice()).into())?;
    set("detections", to_js(&out.detections)?)?;
    set("anticipatedDetections", to_js(&out.anticipated_detections)?)?;
    set(
        "reward",
        out.reward.filter(|v| v.is_finite()).map_or(JsValue::NULL, |v| JsValue::from_f64(f64::from(v))),
    )?;
    set(
        "doneProb",
        out.done_prob.filter(|v| v.is_finite()).map_or(JsValue::NULL, |v| JsValue::from_f64(f64::from(v))),
    )?;
    set("shadowEnv", out.shadow_env.map_or(JsValue::NULL, JsValue::from))?;
    set("timingMs", JsValue::from_f64(out.timing_ms))?;
    Ok(obj.into())
}

fn omni_step_output_to_js(out: OmniStepOutput) -> Result<JsValue, JsValue> {
    let obj = Object::new();
    let set = |key: &str, val: JsValue| -> Result<(), JsValue> {
        Reflect::set(&obj, &key.into(), &val)
            .map_err(|_| js_err(format!("step: failed to set result field `{key}`")))?;
        Ok(())
    };
    set("step", JsValue::from_f64(out.step as f64))?;
    set("width", JsValue::from_f64(out.width as f64))?;
    set("height", JsValue::from_f64(out.height as f64))?;
    set("rgba", Uint8Array::from(out.rgba.as_slice()).into())?;
    set(
        "shadowRgba",
        out.shadow_rgba.as_ref().map_or(JsValue::NULL, |b| Uint8Array::from(b.as_slice()).into()),
    )?;
    set(
        "shadowReward",
        out.shadow_reward
            .filter(|v| v.is_finite())
            .map_or(JsValue::NULL, |v| JsValue::from_f64(f64::from(v))),
    )?;
    set("shadowDone", out.shadow_done.map_or(JsValue::NULL, JsValue::from_bool))?;
    set("anticipatedDetections", to_js(&out.anticipated_detections)?)?;
    set(
        "reward",
        out.reward.filter(|v| v.is_finite()).map_or(JsValue::NULL, |v| JsValue::from_f64(f64::from(v))),
    )?;
    set(
        "doneProb",
        out.done_prob.filter(|v| v.is_finite()).map_or(JsValue::NULL, |v| JsValue::from_f64(f64::from(v))),
    )?;
    set("done", out.done.map_or(JsValue::NULL, JsValue::from_bool))?;
    set("stepMs", JsValue::from_f64(out.step_ms))?;
    Ok(obj.into())
}

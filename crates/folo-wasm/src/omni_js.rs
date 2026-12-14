//! `wasm-bindgen` JS wrapper ([`FoloOmni`]) over [`crate::omni::OmniRuntime`].

use std::rc::Rc;

use js_sys::{Promise, Uint8Array};
use serde_json::{Map, Value};
use wasm_bindgen::prelude::*;

use crate::detector::DetectOptions;
use crate::js_util::{
    bytes_of, check_bounded_int, copy_exact_rgba, extract_rgba_source, js_err, js_opt_bool, js_opt_f32,
    js_opt_u8, parse_load_options_with_vae, parse_optional_seed, parse_options, parse_options_with_policy,
    parse_required_world_step_options, parse_u32_handle, parse_world_action, reject_omitted_js_field,
    reject_omitted_omni_plan_field, set_js_props, to_js, validate_option_f64_ranges,
    validate_world_load_option_ranges, validate_world_plan_option_ranges, validate_world_step_option_ranges,
};
use crate::omni::{
    MAX_OMNI_ANTICIPATE_HORIZON, MAX_OMNI_SNAPSHOTS_CAP, OmniAnticipateOptions, OmniLoadOptions,
    OmniPlanOptions, OmniPolicyInfo, OmniResetOutput, OmniRuntime, OmniStepOptions, OmniStepOutput,
    OmniTemporalOptions,
};
use crate::world::WorldActionValue;

/// Unified FOLO-Omni Vision + World model (`folo-omni-*`) loaded from `.folo` bytes.
#[wasm_bindgen]
pub struct FoloOmni {
    inner: Rc<OmniRuntime>,
}

#[wasm_bindgen]
impl FoloOmni {
    /// Load a `.folo` (`folo.task = "omni"`) file onto WebGPU or CPU. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloOmni, JsValue> {
        let bytes = bytes_of(&bytes, "FoloOmni.load")?;
        let (mut opts, vae_bytes) = parse_load_options_with_vae::<OmniLoadOptions>(
            options_.as_ref(),
            true,
            "FoloOmni.load(options.vaeBytes)",
            validate_omni_load_ranges,
        )?;
        opts.vae_bytes = vae_bytes;
        opts.validate().map_err(js_err)?;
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

    /// Single-frame object detection on RGBA pixels. (TypeScript: declared in `TS_TYPES`.)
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
            to_js(&inner.detect_rgba(&rgba, w, h, opts).await.map_err(js_err)?)
        })
    }

    /// Reset both rollout and temporal engines from a built-in environment. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = resetEnv, skip_typescript)]
    pub fn reset_env(&self, env_name: &str, seed: Option<JsValue>) -> Result<JsValue, JsValue> {
        let seed =
            parse_optional_seed(seed.as_ref(), "resetEnv")?.unwrap_or_else(|| self.inner.default_seed());
        reset_output_to_js(self.inner.reset_env(env_name, seed).map_err(js_err)?)
    }

    /// Reset both rollout and temporal engines from an RGBA image. (TypeScript: declared in `TS_TYPES`.)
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
        reset_output_to_js(self.inner.reset_rgba(&rgba, w, h, seed).map_err(js_err)?)
    }

    /// Advance the autoregressive FOLO-Omni world model by one step. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn step(&self, action: JsValue, options_: Option<JsValue>) -> Promise {
        let (entry_gen, inner) = (self.inner.generation(), self.inner.clone());
        wasm_bindgen_futures::future_to_promise(async move {
            let act = parse_world_action(&action, "step")?;
            let opts: OmniStepOptions = parse_options_with_policy(
                options_.as_ref(),
                validate_omni_step_ranges,
                reject_omitted_js_field,
            )?;
            opts.resolve_nms().map_err(js_err)?;
            omni_step_output_to_js(inner.step_action_at(act, opts, Some(entry_gen)).await.map_err(js_err)?)
        })
    }

    /// Run streaming temporal object detection on the next observed RGBA frame. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = detectNext, skip_typescript)]
    pub fn detect_next(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        prev_action: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        let (entry_gen, inner) = (self.inner.generation(), self.inner.clone());
        let prepared = (|| -> Result<_, JsValue> {
            let (rgba, w, h) = prepare_rgba_input(&image, width.as_ref(), height.as_ref(), "detectNext")?;
            let prev_act = prev_action
                .as_ref()
                .filter(|v| !v.is_undefined() && !v.is_null())
                .map(|v| parse_world_action(v, "detectNext"))
                .transpose()?;
            let opts: OmniTemporalOptions = parse_options_with_policy(
                options_.as_ref(),
                validate_omni_step_ranges,
                reject_omitted_js_field,
            )?;
            opts.resolve_nms().map_err(js_err)?;
            Ok((rgba, w, h, prev_act, opts))
        })();
        wasm_bindgen_futures::future_to_promise(async move {
            let (rgba, w, h, prev_act, opts) = prepared?;
            to_js(&inner.detect_next_at(&rgba, w, h, prev_act, opts, Some(entry_gen)).await.map_err(js_err)?)
        })
    }

    /// Passively forecast `horizon` (`1..=64`) future steps without actions or mutating live state.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = anticipatePassive, skip_typescript)]
    pub fn anticipate_passive(&self, horizon: JsValue, options_: Option<JsValue>) -> Promise {
        let (entry_gen, inner) = (self.inner.generation(), self.inner.clone());
        let prepared = (|| -> Result<_, JsValue> {
            let h = parse_horizon(&horizon, "anticipatePassive")?;
            let opts: OmniAnticipateOptions = parse_options_with_policy(
                options_.as_ref(),
                validate_omni_step_ranges,
                reject_omitted_js_field,
            )?;
            opts.resolve_nms().map_err(js_err)?;
            Ok((h, opts))
        })();
        wasm_bindgen_futures::future_to_promise(async move {
            let (h, opts) = prepared?;
            to_js(&inner.anticipate_passive_at(h, opts, Some(entry_gen)).await.map_err(js_err)?)
        })
    }

    /// Snapshot the current rollout state in O(1), returning a handle for `restore` and `dropSnapshot`.
    pub fn fork(&self) -> Result<u32, JsValue> {
        self.inner.fork_snapshot().map_err(js_err)
    }

    /// Restore a previously forked snapshot handle without consuming it. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn restore(&self, id: JsValue) -> Result<(), JsValue> {
        self.inner.restore_snapshot(parse_u32_handle(&id, "restore")?).map_err(js_err)
    }

    /// Release a previously forked snapshot handle. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = dropSnapshot, skip_typescript)]
    pub fn drop_snapshot(&self, id: JsValue) -> Result<(), JsValue> {
        self.inner.drop_snapshot(parse_u32_handle(&id, "dropSnapshot")?);
        Ok(())
    }

    /// Plan using Object-Aware MPC and execute the recommended action. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = planAndStep, skip_typescript)]
    pub fn plan_and_step(&self, options_: Option<JsValue>) -> Promise {
        let (entry_gen, inner) = (self.inner.generation(), self.inner.clone());
        wasm_bindgen_futures::future_to_promise(async move {
            let opts: OmniPlanOptions = parse_options_with_policy(
                options_.as_ref(),
                validate_omni_plan_ranges,
                reject_omitted_omni_plan_field,
            )?;
            let out = inner.plan_and_step_at(opts, Some(entry_gen)).await.map_err(js_err)?;
            set_js_props(
                "planAndStep",
                &[("plan", to_js(&out.plan)?), ("step", omni_step_output_to_js(out.step)?)],
            )
        })
    }

    /// Clear any cached MPC planner warm-start distribution and reset the planner step counter.
    #[wasm_bindgen(js_name = resetPlanner)]
    pub fn reset_planner(&self) {
        self.inner.reset_planner();
    }

    /// Load a v1 or v2 `folo.task = "omni-rl"` policy from `.folo` bytes. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = loadPolicyFromBytes, skip_typescript)]
    pub fn load_policy_from_bytes(&self, bytes: JsValue) -> Result<JsValue, JsValue> {
        let bytes = bytes_of(&bytes, "loadPolicyFromBytes")?;
        to_js(&OmniPolicyInfo::from(&self.inner.load_policy_from_bytes(&bytes).map_err(js_err)?))
    }

    /// Detach any currently loaded `omni-rl` policy. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = clearPolicy, skip_typescript)]
    pub fn clear_policy(&self) {
        self.inner.clear_policy();
    }

    /// Whether an `omni-rl` policy is currently attached. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = hasPolicy, skip_typescript)]
    pub fn has_policy(&self) -> bool {
        self.inner.has_policy()
    }

    /// Select an action directly from the attached `omni-rl` policy. (TypeScript: declared in `TS_TYPES`.)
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
        to_js(&WorldActionValue::from(&self.inner.select_policy_action(greedy, seed).map_err(js_err)?))
    }

    /// Update the active default ODE sampling configuration. (TypeScript: declared in `TS_TYPES`.)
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
    let (data, w, h, expected) = extract_rgba_source(image, width, height, op)?;
    Ok((copy_exact_rgba(&data, expected, w, h, op)?, w, h))
}

fn parse_horizon(v: &JsValue, op: &str) -> Result<usize, JsValue> {
    let Some(f) = v.as_f64() else {
        return Err(js_err(format!("{op}: horizon must be an integer in 1..={MAX_OMNI_ANTICIPATE_HORIZON}")));
    };
    if !f.is_finite() || f < 1.0 || f > MAX_OMNI_ANTICIPATE_HORIZON as f64 || f.fract() != 0.0 {
        return Err(js_err(format!(
            "{op}: horizon must be an integer in 1..={MAX_OMNI_ANTICIPATE_HORIZON}, got {f}"
        )));
    }
    Ok(f as usize)
}

fn validate_omni_load_ranges(map: &Map<String, Value>) -> Result<(), String> {
    validate_world_load_option_ranges(map)?;
    check_bounded_int(map, "maxSnapshots", MAX_OMNI_SNAPSHOTS_CAP)
}

fn validate_omni_step_ranges(map: &Map<String, Value>) -> Result<(), String> {
    validate_world_step_option_ranges(map)?;
    validate_option_f64_ranges(map)
}

fn validate_omni_plan_ranges(map: &Map<String, Value>) -> Result<(), String> {
    validate_world_plan_option_ranges(map)?;
    validate_option_f64_ranges(map)
}

fn reset_output_to_js(out: OmniResetOutput) -> Result<JsValue, JsValue> {
    set_js_props(
        "reset",
        &[
            ("width", JsValue::from_f64(out.width as f64)),
            ("height", JsValue::from_f64(out.height as f64)),
            ("rgba", Uint8Array::from(out.rgba.as_slice()).into()),
            ("detections", to_js(&out.detections)?),
            ("anticipatedDetections", to_js(&out.anticipated_detections)?),
            ("reward", js_opt_f32(out.reward)),
            ("doneProb", js_opt_f32(out.done_prob)),
            ("shadowEnv", out.shadow_env.map_or(JsValue::NULL, JsValue::from)),
            ("timingMs", JsValue::from_f64(out.timing_ms)),
        ],
    )
}

fn omni_step_output_to_js(out: OmniStepOutput) -> Result<JsValue, JsValue> {
    set_js_props(
        "step",
        &[
            ("step", JsValue::from_f64(out.step as f64)),
            ("width", JsValue::from_f64(out.width as f64)),
            ("height", JsValue::from_f64(out.height as f64)),
            ("rgba", Uint8Array::from(out.rgba.as_slice()).into()),
            ("shadowRgba", js_opt_u8(out.shadow_rgba.as_ref())),
            ("shadowReward", js_opt_f32(out.shadow_reward)),
            ("shadowDone", js_opt_bool(out.shadow_done)),
            ("anticipatedDetections", to_js(&out.anticipated_detections)?),
            ("reward", js_opt_f32(out.reward)),
            ("doneProb", js_opt_f32(out.done_prob)),
            ("done", js_opt_bool(out.done)),
            ("stepMs", JsValue::from_f64(out.step_ms)),
        ],
    )
}

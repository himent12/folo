//! `wasm-bindgen` JS wrapper ([`FoloWorld`]) over [`crate::world::WorldRuntime`].

use std::rc::Rc;

use folo_data::world::Action;
use js_sys::{Float32Array, Object, Promise, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::js_util::{
    byte_view, bytes_of, is_js_array, js_err, parse_dim, parse_optional_seed,
    parse_required_world_step_options, parse_u32_handle, parse_world_load_options_with_vae,
    parse_world_plan_options, parse_world_step_options, to_js,
};
use crate::world::{WorldRuntime, WorldStepOutput};

/// An interactive action-conditioned FOLO world model (`folo-world-*`) loaded from `.folo` bytes.
///
/// Create with `FoloWorld.load(bytes, options?)` for pixel-space models (or with `options.vaeBytes`), or
/// `FoloWorld.loadWithVae(modelBytes, vaeBytes, options?)` for VAE latent-space models; call `free()` to
/// release wasm and WebGPU buffers.
#[wasm_bindgen]
pub struct FoloWorld {
    inner: Rc<WorldRuntime>,
}

#[wasm_bindgen]
impl FoloWorld {
    /// Load a `.folo` (`folo.task = "world"`) file (`Uint8Array` or `ArrayBuffer`) onto WebGPU or the CPU.
    /// When `options.vaeBytes` is provided, loads a latent-space model paired with that `world-vae` `.folo`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloWorld, JsValue> {
        let bytes = bytes_of(&bytes, "load")?;
        let (opts, vae_bytes) = parse_world_load_options_with_vae(options_.as_ref(), true)?;
        let rt = match vae_bytes {
            Some(vae) => WorldRuntime::load_with_vae(&bytes, &vae, opts).await.map_err(js_err)?,
            None => WorldRuntime::load(bytes, opts).await.map_err(js_err)?,
        };
        Ok(FoloWorld { inner: Rc::new(rt) })
    }

    /// Load a latent-space `.folo` (`folo.task = "world"`) file paired with a `.folo`
    /// (`folo.task = "world-vae"`) VAE (`Uint8Array` or `ArrayBuffer`) onto WebGPU or the CPU.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = loadWithVae, skip_typescript)]
    pub async fn load_with_vae(
        model_bytes: JsValue,
        vae_bytes: JsValue,
        options_: Option<JsValue>,
    ) -> Result<FoloWorld, JsValue> {
        let model_bytes = bytes_of(&model_bytes, "loadWithVae(modelBytes)")?;
        let vae_bytes = bytes_of(&vae_bytes, "loadWithVae(vaeBytes)")?;
        let (opts, _) = parse_world_load_options_with_vae(options_.as_ref(), false)?;
        let rt = WorldRuntime::load_with_vae(&model_bytes, &vae_bytes, opts).await.map_err(js_err)?;
        Ok(FoloWorld { inner: Rc::new(rt) })
    }

    /// Reset the context window from one or more RGBA frames (`Uint8Array` / `Uint8ClampedArray` or an array
    /// of frames, each `width * height * 4` bytes). (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = resetRgba, skip_typescript)]
    pub fn reset_rgba(
        &self,
        rgba: JsValue,
        width: JsValue,
        height: JsValue,
        seed: Option<JsValue>,
    ) -> Result<(), JsValue> {
        let w = parse_dim(Some(&width), "resetRgba", "width")?
            .ok_or_else(|| js_err("resetRgba: width is required"))?;
        let h = parse_dim(Some(&height), "resetRgba", "height")?
            .ok_or_else(|| js_err("resetRgba: height is required"))?;
        let seed = parse_optional_seed(seed.as_ref(), "resetRgba")?;
        let expected = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or_else(|| js_err(format!("resetRgba: image is too large ({w}x{h})")))?;

        let owned_frames: Vec<Vec<u8>> = if is_js_array(&rgba)? {
            let len_val = Reflect::get(&rgba, &"length".into())
                .map_err(|_| js_err("resetRgba: cannot read frames.length"))?;
            let Some(len_f) = len_val.as_f64() else {
                return Err(js_err("resetRgba: frames.length is not a number"));
            };
            if !len_f.is_finite() || !(1.0..=256.0).contains(&len_f) || len_f.fract() != 0.0 {
                return Err(js_err("resetRgba: frames array must have 1..=256 entries"));
            }
            let n = len_f as u32;
            let mut frames = Vec::with_capacity(n as usize);
            for i in 0..n {
                let item = Reflect::get_u32(&rgba, i)
                    .map_err(|_| js_err(format!("resetRgba: cannot read frames[{i}]")))?;
                frames.push(copy_exact_rgba(&item, expected, w, h, "resetRgba")?);
            }
            frames
        } else {
            vec![copy_exact_rgba(&rgba, expected, w, h, "resetRgba")?]
        };
        let slices: Vec<&[u8]> = owned_frames.iter().map(Vec::as_slice).collect();
        self.inner.reset_rgba(&slices, w, h, seed).map_err(js_err)
    }

    /// Reset the context window from a built-in pure-Rust environment (`"arena"`, `"breakout"`, or `"drive"`),
    /// returning the initial frame as a tight RGBA `Uint8Array` (`width * height * 4`).
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = resetEnv, skip_typescript)]
    pub fn reset_env(&self, env_id: &str, seed: Option<JsValue>) -> Result<Uint8Array, JsValue> {
        let seed =
            parse_optional_seed(seed.as_ref(), "resetEnv")?.unwrap_or_else(|| self.inner.default_seed());
        let rgba = self.inner.reset_env(env_id, seed).map_err(js_err)?;
        Ok(Uint8Array::from(rgba.as_slice()))
    }

    /// Advance the world model by one step with a discrete index (`number`) or continuous vector
    /// (`number[]` or `Float32Array`), resolving to a `WorldStepJsResult` with a tight RGBA `Uint8Array`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn step(&self, action: JsValue, options_: Option<JsValue>) -> Promise {
        let entry_gen = self.inner.generation();
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let act = parse_world_action(&action, "step")?;
            let opts = parse_world_step_options(options_.as_ref())?;
            let out = inner.step_action_at(act, opts, Some(entry_gen)).await.map_err(js_err)?;
            step_output_to_js(out)
        })
    }

    /// Run GPU/CPU Model Predictive Control planning (`exhaustive`, `beam`, `cem`, or `mppi`) from the
    /// current rollout state without mutating the rollout state, resolving to `WorldPlanResult`.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn plan(&self, options_: Option<JsValue>) -> Promise {
        let entry_gen = self.inner.generation();
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let opts = parse_world_plan_options(options_.as_ref())?;
            let out = inner.plan_at(opts, Some(entry_gen)).await.map_err(js_err)?;
            to_js(&out)
        })
    }

    /// Plan from the current rollout state and immediately execute the recommended action, resolving to
    /// `{ plan: WorldPlanResult, step: WorldStepJsResult }`. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = planAndStep, skip_typescript)]
    pub fn plan_and_step(&self, plan_options: Option<JsValue>, step_options: Option<JsValue>) -> Promise {
        let entry_gen = self.inner.generation();
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let p_opts = parse_world_plan_options(plan_options.as_ref())?;
            let s_opts = parse_world_step_options(step_options.as_ref())?;
            let out = inner.plan_and_step_at(p_opts, s_opts, Some(entry_gen)).await.map_err(js_err)?;
            let obj = Object::new();
            let plan_js = to_js(&out.plan)?;
            let step_js = step_output_to_js(out.step)?;
            Reflect::set(&obj, &"plan".into(), &plan_js)
                .map_err(|_| js_err("planAndStep: failed to set result field `plan`"))?;
            Reflect::set(&obj, &"step".into(), &step_js)
                .map_err(|_| js_err("planAndStep: failed to set result field `step`"))?;
            Ok(obj.into())
        })
    }

    /// Clear any cached MPC warm-start distribution and reset the planner step counter.
    #[wasm_bindgen(js_name = resetPlanner)]
    pub fn reset_planner(&self) {
        self.inner.reset_planner();
    }

    /// Snapshot the current rollout state in O(1), returning a handle for `restore` / `dropSnapshot`.
    pub fn fork(&self) -> u32 {
        self.inner.fork()
    }

    /// Restore a previously forked snapshot handle without consuming it.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn restore(&self, handle: JsValue) -> Result<(), JsValue> {
        let id = parse_u32_handle(&handle, "restore")?;
        self.inner.restore(id).map_err(js_err)
    }

    /// Release a previously forked snapshot handle. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = dropSnapshot, skip_typescript)]
    pub fn drop_snapshot(&self, handle: JsValue) -> Result<(), JsValue> {
        let id = parse_u32_handle(&handle, "dropSnapshot")?;
        self.inner.drop_snapshot(id);
        Ok(())
    }

    /// Update the default sampling configuration (`solver`, `denoiseSteps`, `cfgScale`).
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = setSampleConfig, skip_typescript)]
    pub fn set_sample_config(&self, options: JsValue) -> Result<(), JsValue> {
        let opts = parse_required_world_step_options(&options, "setSampleConfig")?;
        self.inner.set_sample_config(opts.solver, opts.denoise_steps, opts.cfg_scale).map_err(js_err)
    }

    /// Model architecture, action space, backend, precision, and runtime diagnostics.
    #[wasm_bindgen(unchecked_return_type = "WorldInfo")]
    pub fn info(&self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.info())
    }

    /// Active backend (`"webgpu"` or `"cpu"`).
    #[wasm_bindgen(unchecked_return_type = "FoloBackend")]
    pub fn backend(&self) -> String {
        self.inner.backend().as_str().to_string()
    }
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
    // Allocate the destination BEFORE acquiring the final Uint8Array view so any wasm linear-memory growth
    // happens before validation; if `v` was backed by wasm memory and detached on growth, the re-check
    // below returns a clean JS Error instead of trapping inside `copy_to`.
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
        let Some(view) = view else {
            return Err(js_err(format!("{op}: Float32Array buffer detached during copy")));
        };
        if post_len != byte_len || view.length() as usize != byte_len {
            return Err(js_err(format!("{op}: Float32Array buffer detached or resized during copy")));
        }
        view.copy_to(&mut raw);
        let mut vals = Vec::with_capacity(byte_len / 4);
        let (chunks, _) = raw.as_chunks::<4>();
        for (i, chunk) in chunks.iter().enumerate() {
            let x = f32::from_le_bytes(*chunk);
            if !x.is_finite() {
                return Err(js_err(format!("{op}: continuous action[{i}] contains non-finite value")));
            }
            vals.push(x);
        }
        return Ok(Action::Continuous(vals));
    }
    if is_js_array(v)? {
        let len_val = Reflect::get(v, &"length".into())
            .map_err(|_| js_err(format!("{op}: cannot read action.length")))?;
        let Some(len_f) = len_val.as_f64() else {
            return Err(js_err(format!("{op}: action.length is not a number")));
        };
        if !len_f.is_finite() || !(0.0..=10_000.0).contains(&len_f) || len_f.fract() != 0.0 {
            return Err(js_err(format!("{op}: invalid continuous action length {len_f}")));
        }
        let len = len_f as u32;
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

fn step_output_to_js(out: WorldStepOutput) -> Result<JsValue, JsValue> {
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
        "reward",
        out.reward.filter(|v| v.is_finite()).map_or(JsValue::NULL, |v| JsValue::from_f64(v as f64)),
    )?;
    set("done", out.done.map_or(JsValue::NULL, JsValue::from_bool))?;
    set("latencyMs", JsValue::from_f64(out.latency_ms))?;
    set("realRgba", out.real_rgba.as_ref().map_or(JsValue::NULL, |b| Uint8Array::from(b.as_slice()).into()))?;
    set(
        "realReward",
        out.real_reward.filter(|v| v.is_finite()).map_or(JsValue::NULL, |v| JsValue::from_f64(v as f64)),
    )?;
    set("realDone", out.real_done.map_or(JsValue::NULL, JsValue::from_bool))?;
    Ok(obj.into())
}

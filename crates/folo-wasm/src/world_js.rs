//! `wasm-bindgen` JS wrapper ([`FoloWorld`]) over [`crate::world::WorldRuntime`].

use std::rc::Rc;

use js_sys::{Promise, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::js_util::{
    bytes_of, catch_crash, checked_rgba_len, copy_exact_rgba, is_js_array, js_err, js_opt_bool, js_opt_f32,
    js_opt_u8, parse_dim, parse_optional_seed, parse_required_world_step_options, parse_seed_or,
    parse_u32_handle, parse_world_action, parse_world_load_options_with_vae, parse_world_plan_options,
    parse_world_step_options, plan_and_step_to_js, promise, read_js_array_len, set_js_props, to_js, zeroed,
};
use crate::world::{WorldRuntime, WorldStepOutput};

/// An interactive action-conditioned FOLO world model (`folo-world-*`) loaded from `.folo` bytes.
#[wasm_bindgen]
pub struct FoloWorld {
    inner: Rc<WorldRuntime>,
}

impl FoloWorld {
    fn run_gen<F: std::future::Future<Output = Result<JsValue, JsValue>> + 'static>(
        &self,
        f: impl FnOnce(Rc<WorldRuntime>, u64) -> F,
    ) -> Promise {
        promise(f(self.inner.clone(), self.inner.generation()))
    }
}

#[wasm_bindgen]
impl FoloWorld {
    /// Load a `.folo` (`folo.task = "world"`) file (`Uint8Array` or `ArrayBuffer`) onto WebGPU or the CPU.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloWorld, JsValue> {
        catch_crash(async move {
            let bytes = bytes_of(&bytes, "load")?;
            let (opts, vae_bytes) = parse_world_load_options_with_vae(options_.as_ref(), true)?;
            let rt = match vae_bytes {
                Some(vae) => WorldRuntime::load_with_vae(&bytes, &vae, opts).await.map_err(js_err)?,
                None => WorldRuntime::load(bytes, opts).await.map_err(js_err)?,
            };
            Ok(FoloWorld { inner: Rc::new(rt) })
        })
        .await
    }

    /// Load a latent-space `.folo` model paired with a `world-vae` `.folo` VAE.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = loadWithVae, skip_typescript)]
    pub async fn load_with_vae(
        model_bytes: JsValue,
        vae_bytes: JsValue,
        options_: Option<JsValue>,
    ) -> Result<FoloWorld, JsValue> {
        catch_crash(async move {
            let model_bytes = bytes_of(&model_bytes, "loadWithVae(modelBytes)")?;
            let vae_bytes = bytes_of(&vae_bytes, "loadWithVae(vaeBytes)")?;
            let (opts, _) = parse_world_load_options_with_vae(options_.as_ref(), false)?;
            let rt = WorldRuntime::load_with_vae(&model_bytes, &vae_bytes, opts).await.map_err(js_err)?;
            Ok(FoloWorld { inner: Rc::new(rt) })
        })
        .await
    }

    /// Reset the context window from one or more RGBA frames. (TypeScript: declared in `TS_TYPES`.)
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
        let expected = checked_rgba_len(w, h, "resetRgba")?;

        let owned_frames = if is_js_array(&rgba)? {
            let n = read_js_array_len(
                &rgba,
                "resetRgba",
                "frames",
                1.0,
                256.0,
                "frames array must have 1..=256 entries",
            )?;
            (0..n)
                .map(|i| {
                    let item = Reflect::get_u32(&rgba, i)
                        .map_err(|_| js_err(format!("resetRgba: cannot read frames[{i}]")))?;
                    copy_exact_rgba(&item, expected, w, h, "resetRgba", zeroed)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            vec![copy_exact_rgba(&rgba, expected, w, h, "resetRgba", zeroed)?]
        };
        let slices: Vec<&[u8]> = owned_frames.iter().map(Vec::as_slice).collect();
        self.inner.reset_rgba(&slices, w, h, seed).map_err(js_err)
    }

    /// Reset the context window from a built-in pure-Rust environment, returning the initial RGBA frame.
    /// (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = resetEnv, skip_typescript)]
    pub fn reset_env(&self, env_id: &str, seed: Option<JsValue>) -> Result<Uint8Array, JsValue> {
        let seed = parse_seed_or(seed.as_ref(), "resetEnv", self.inner.default_seed())?;
        Ok(Uint8Array::from(self.inner.reset_env(env_id, seed).map_err(js_err)?.as_slice()))
    }

    /// Advance the world model by one step. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn step(&self, action: JsValue, options_: Option<JsValue>) -> Promise {
        self.run_gen(|inner, g| async move {
            let act = parse_world_action(&action, "step")?;
            let opts = parse_world_step_options(options_.as_ref())?;
            step_output_to_js(inner.step_action_at(act, opts, Some(g)).await.map_err(js_err)?)
        })
    }

    /// Run GPU/CPU MPC planning without mutating the rollout state. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn plan(&self, options_: Option<JsValue>) -> Promise {
        self.run_gen(|inner, g| async move {
            let opts = parse_world_plan_options(options_.as_ref())?;
            to_js(&inner.plan_at(opts, Some(g)).await.map_err(js_err)?)
        })
    }

    /// Plan and immediately execute the recommended action. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = planAndStep, skip_typescript)]
    pub fn plan_and_step(&self, plan_options: Option<JsValue>, step_options: Option<JsValue>) -> Promise {
        self.run_gen(|inner, g| async move {
            let (p_opts, s_opts) = (
                parse_world_plan_options(plan_options.as_ref())?,
                parse_world_step_options(step_options.as_ref())?,
            );
            let out = inner.plan_and_step_at(p_opts, s_opts, Some(g)).await.map_err(js_err)?;
            plan_and_step_to_js(&out.plan, step_output_to_js(out.step)?)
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

    /// Restore a previously forked snapshot handle without consuming it. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(skip_typescript)]
    pub fn restore(&self, handle: JsValue) -> Result<(), JsValue> {
        self.inner.restore(parse_u32_handle(&handle, "restore")?).map_err(js_err)
    }

    /// Release a previously forked snapshot handle. (TypeScript: declared in `TS_TYPES`.)
    #[wasm_bindgen(js_name = dropSnapshot, skip_typescript)]
    pub fn drop_snapshot(&self, handle: JsValue) -> Result<(), JsValue> {
        self.inner.drop_snapshot(parse_u32_handle(&handle, "dropSnapshot")?);
        Ok(())
    }

    /// Update the default sampling configuration. (TypeScript: declared in `TS_TYPES`.)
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

fn step_output_to_js(out: WorldStepOutput) -> Result<JsValue, JsValue> {
    set_js_props(
        "step",
        &[
            ("step", JsValue::from_f64(out.step as f64)),
            ("width", JsValue::from_f64(out.width as f64)),
            ("height", JsValue::from_f64(out.height as f64)),
            ("rgba", Uint8Array::from(out.rgba.as_slice()).into()),
            ("reward", js_opt_f32(out.reward)),
            ("done", js_opt_bool(out.done)),
            ("latencyMs", JsValue::from_f64(out.latency_ms)),
            ("realRgba", js_opt_u8(out.real_rgba.as_ref())),
            ("realReward", js_opt_f32(out.real_reward)),
            ("realDone", js_opt_bool(out.real_done)),
        ],
    )
}

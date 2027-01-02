//! Frame fitting, RGBA packing, GPU/CPU backend loading, shadow environments, and reward/done decoding.

use std::future::Future;

use folo_api::ScoredBox;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EnvConfig, Environment, ResizeMode, create_env, resize_frame};
use folo_data::{Image, Letterbox};
use folo_gpu::GpuContext;
use folo_vision::boxes::Xyxy;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldModel, symexp_f32};

use super::TensorDownloadBatch;
use crate::detector::{BackendChoice, err};
use crate::simd::{neg_one_planar_to_rgba, rgb_to_rgba};
use crate::world::{WorldPrecision, WorldPrecisionChoice};

delegate_methods! {
    /// Number of model velocity evaluations per ODE integration step for `solver`.
    #[inline]
    pub(crate) fn solver_evals_per_step(solver: OdeSolver) -> usize => match solver { OdeSolver::Euler | OdeSolver::UniPc2 => 1, OdeSolver::Midpoint | OdeSolver::Heun => 2 };
    /// Decode a host `f32` frame tensor (planar `[3, H, W]` in `[-1, 1]`) to opaque RGBA bytes, reading its storage in place.
    pub(crate) fn frame_tensor_to_rgba(frame: &Tensor, width: u32, height: u32) -> Result<Vec<u8>, String> => frame.with_f32_slice(|planar| neg_one_planar_to_rgba(planar, width, height)).map_err(err)?.map_err(err);
    /// Ensure `(frame, reward, done)` tensors are `f32` prior to host readback.
    pub(crate) fn prepare_step_triplet(frame: &Tensor, reward: Option<&Tensor>, done: Option<&Tensor>) -> Result<(Tensor, Option<Tensor>, Option<Tensor>), String> => Ok((ensure_f32(frame)?, reward.map(ensure_f32).transpose()?, done.map(ensure_f32).transpose()?));
    /// CPU thread count (`1` on wasm32).
    pub(crate) fn available_threads() -> usize => if cfg!(target_arch = "wasm32") { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
    /// Non-empty WebGPU adapter display name.
    pub(crate) fn gpu_adapter_name(gpu: Option<&GpuContext>) -> Option<String> => gpu.map(|g| g.summary().name.clone()).filter(|n| !n.is_empty());
    /// Casts `t` to `f32` when needed.
    pub(crate) fn ensure_f32(t: &Tensor) -> Result<Tensor, String> => if t.dtype() == DType::F32 { Ok(t.clone()) } else { let _ng = no_grad(); t.to_dtype(DType::F32).map_err(err) };
    fn fit_frame(img: Image, target_size: [u32; 2]) -> Image => if [img.width, img.height] == target_size { img } else { resize_frame(&img, target_size, ResizeMode::Stretch) };
    /// Returns `true` iff every floating-point field of `b` is finite (`!NaN` and `!Infinity`).
    #[inline]
    pub(crate) fn is_finite_scored_box(b: &ScoredBox) -> bool => b.score.is_finite() && b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite();
    /// Fallback explanation when `f16` was requested on the CPU backend.
    pub(crate) fn cpu_precision_fallback(precision: WorldPrecisionChoice) -> Option<String> => (precision == WorldPrecisionChoice::F16).then(|| "f16 inference requires GPU with shader-f16; running in f32".to_string());
    /// Whether `file` starts with a complete `.folo` header. Reads the header only, never the tensors.
    pub(crate) fn has_folo_header(file: &[u8]) -> bool => folo_nn::io::safetensors::Container::parse(file).is_ok();
    fn read_first_f32(t: Option<&Tensor>) -> Result<Option<f32>, String> => t.map(|t| Ok(t.to_vec::<f32>().map_err(err)?.first().copied().unwrap_or(0.0))).transpose();
    /// Decodes a symlog reward scalar from a host tensor.
    pub(crate) fn decode_reward_host(t: Option<&Tensor>) -> Result<Option<f32>, String> => Ok(read_first_f32(t)?.map(symexp_f32));
    /// World-model done flag matching native `RolloutStep::done()` (`done_logit > running`).
    pub(crate) fn decode_done_flag_host(t: Option<&Tensor>) -> Result<Option<bool>, String> => Ok(decode_done_logits_host(t)?.map(|(running, done_logit)| done_logit > running));
}

/// Validate `iou_raw` shape `[batch, 1, anchors]` and ensure `f32` dtype.
pub(crate) fn ensure_iou_f32(iou: &Tensor, batch: usize, anchors: usize) -> Result<Tensor, String> {
    bail_if!(
        iou.dims() != [batch, 1, anchors],
        format!("iou_raw {:?} does not match [{batch}, 1, {anchors}]", iou.dims())
    );
    ensure_f32(iou)
}

/// Download `(frame, reward, done)` tensors together in one async WebGPU round trip.
pub(crate) async fn download_step_triplet_gpu(
    ctx: &GpuContext,
    frame: &Tensor,
    reward: Option<&Tensor>,
    done: Option<&Tensor>,
) -> Result<(Tensor, Option<Tensor>, Option<Tensor>), String> {
    let mut batch = TensorDownloadBatch::with_capacity(3);
    let fi = batch.push(frame);
    let ri = batch.push_opt(reward);
    let di = batch.push_opt(done);
    let out = batch.download(ctx).await?;
    Ok((out[fi].clone(), ri.map(|i| out[i].clone()), di.map(|i| out[i].clone())))
}

/// Construct a rollout engine plus resolved metadata (`action_space`, `params`, `seed`).
pub(crate) fn build_runtime_engine<M, E, Err: std::fmt::Display>(
    model: M,
    params: usize,
    defaults: (OdeSolver, usize),
    overrides: (Option<OdeSolver>, Option<u32>, Option<u64>),
    explicit_space: Option<&ActionSpace>,
    model_act: &WorldActionConfig,
    make: impl FnOnce(super::SharedModel<M>, SampleConfig, u64) -> Result<E, Err>,
) -> Result<super::BuiltEngine<E>, String> {
    let sample_cfg =
        SampleConfig::new(overrides.0.unwrap_or(defaults.0), overrides.1.map_or(defaults.1, |s| s as usize));
    sample_cfg.validate().map_err(err)?;
    let seed = overrides.2.unwrap_or(0);
    let action_space = match (explicit_space, model_act) {
        (Some(space), _) => space.clone(),
        (None, WorldActionConfig::Discrete { num_actions }) => {
            ActionSpace::Discrete { names: (0..*num_actions).map(|i| format!("action_{i}")).collect() }
        }
        (None, WorldActionConfig::Continuous { dim }) => ActionSpace::Continuous {
            dim: *dim,
            names: (0..*dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; *dim],
            high: vec![1.0; *dim],
        },
    };
    let engine = make(super::SharedModel::new(model), sample_cfg, seed).map_err(err)?;
    Ok(super::BuiltEngine { engine, action_space, params, seed })
}

/// Shared WebGPU initialization, optional `f16` cast, engine construction, 1-step Euler async-readback
/// probe, and [`super::RuntimeMeta`] assembly for [`crate::world::WorldRuntime`] and
/// [`crate::omni::OmniRuntime`].
pub(crate) async fn load_gpu_runtime<M, E, S, StepErr>(
    mut model: M,
    precision_choice: WorldPrecisionChoice,
    has_named_action_space: bool,
    build: impl FnOnce(M) -> Result<super::BuiltEngine<E>, String>,
    fork: impl FnOnce(&E) -> S,
    probe: impl FnOnce(
        &mut E,
        &Action,
        &SampleConfig,
    ) -> Result<(Tensor, Option<Tensor>, Option<Tensor>), StepErr>,
    restore: impl FnOnce(&mut E, S) -> Result<(), StepErr>,
) -> Result<(E, super::RuntimeMeta), String>
where
    M: WorldModel + 'static,
    StepErr: std::fmt::Display,
{
    let device = folo_gpu::init_async().await.map_err(err)?;
    let ctx = GpuContext::shared().map_err(err)?;
    let (precision, precision_fallback) = match precision_choice {
        WorldPrecisionChoice::F16 if ctx.caps().shader_f16 => {
            model.to_dtype(DType::F16).map_err(err)?;
            (WorldPrecision::F16, None)
        }
        WorldPrecisionChoice::F16 => {
            (WorldPrecision::F32, Some("WebGPU adapter lacks shader-f16; running in f32".into()))
        }
        WorldPrecisionChoice::Auto | WorldPrecisionChoice::F32 => (WorldPrecision::F32, None),
    };
    model.to_device(device).map_err(err)?;
    model.eval();
    let probe_action = match model.config().action {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; dim]),
    };
    let mut built = build(model)?;
    let saved = fork(&built.engine);
    let (frame, reward, done) =
        probe(&mut built.engine, &probe_action, &SampleConfig::new(OdeSolver::Euler, 1))
            .map_err(|e| format!("test pass failed: {e}"))?;
    let (f, r, d) = prepare_step_triplet(&frame, reward.as_ref(), done.as_ref())
        .map_err(|e| format!("test pass failed: {e}"))?;
    download_step_triplet_gpu(&ctx, &f, r.as_ref(), d.as_ref())
        .await
        .map_err(|e| format!("test pass failed: {e}"))?;
    restore(&mut built.engine, saved).map_err(err)?;
    let rm = super::RuntimeMeta::from_built(
        Some((ctx, precision, precision_fallback)),
        precision_choice,
        None,
        has_named_action_space,
        &built,
    );
    Ok((built.engine, rm))
}

/// Load a latent-space model + `WorldVae` pair from raw `.folo` bytes.
pub(crate) fn load_latent_pair_generic<B, Meta, L, E1, E2>(
    model_bytes: &[u8],
    vae_bytes: &[u8],
    load_base: impl FnOnce(Vec<u8>) -> Result<(B, Meta), E1>,
    is_latent: impl FnOnce(&B) -> bool,
    pixel_err: &str,
    pair: impl FnOnce(B, folo_world::WorldVae) -> Result<L, E2>,
) -> Result<(L, Meta), String>
where
    E1: std::fmt::Display,
    E2: std::fmt::Display,
{
    let (base, meta) = load_base(model_bytes.to_vec()).map_err(err)?;
    bail_if!(!is_latent(&base), pixel_err.into());
    let (vae, _) = folo_world::load_world_vae_from_bytes(vae_bytes.to_vec()).map_err(err)?;
    Ok((pair(base, vae).map_err(err)?, meta))
}

/// Load a single-file pixel-space model with owned `bytes`, cloning only if `backend == Auto` needs a CPU fallback.
pub(crate) async fn load_owned_bytes_with_fallback<M, T, Parse, LoadGpu, Fut, BuildCpu>(
    bytes: Vec<u8>,
    backend: BackendChoice,
    mut parse: Parse,
    load_gpu: LoadGpu,
    build_cpu: BuildCpu,
) -> Result<T, String>
where
    Parse: FnMut(Vec<u8>) -> Result<M, String>,
    LoadGpu: FnOnce(M) -> Fut,
    Fut: Future<Output = Result<T, String>>,
    BuildCpu: FnOnce(M, Option<String>) -> Result<T, String>,
{
    let readable = has_folo_header(&bytes);
    let mut raw = Some(bytes);
    load_with_backend_fallback(
        backend,
        readable,
        |keep_source| {
            let buf = if keep_source {
                raw.as_ref().expect("bytes available for first load").clone()
            } else {
                raw.take().expect("bytes available for final load")
            };
            parse(buf)
        },
        load_gpu,
        build_cpu,
    )
    .await
}

/// Geometry of how an input RGBA frame was fitted into a model's `[width, height]`, enabling exact
/// box coordinate unmapping back to the caller's original `(width, height)`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FrameFit {
    Stretch { from: [u32; 2], to: [u32; 2] },
    Letterbox(Letterbox),
}

impl FrameFit {
    /// Original caller `[width, height]` corresponding to the unmapped box coordinates.
    pub(crate) fn output_size(&self) -> [u32; 2] {
        match *self {
            Self::Stretch { to, .. } => to,
            Self::Letterbox(lb) => lb.orig,
        }
    }

    /// Unmap model-space boxes back to caller image coordinates, clamping to `[0..width, 0..height]`
    /// and dropping any box with non-finite coordinates or score.
    pub(crate) fn unmap_boxes(&self, boxes: &mut Vec<ScoredBox>) {
        boxes.retain(is_finite_scored_box);
        match *self {
            Self::Stretch { from, to } if from != to && from[0] != 0 && from[1] != 0 => {
                let (sx, sy) = (to[0] as f32 / from[0] as f32, to[1] as f32 / from[1] as f32);
                let (max_x, max_y) = (to[0] as f32, to[1] as f32);
                for b in boxes.iter_mut() {
                    let c = Xyxy::new(
                        (b.x1 * sx).clamp(0.0, max_x),
                        (b.y1 * sy).clamp(0.0, max_y),
                        (b.x2 * sx).clamp(0.0, max_x),
                        (b.y2 * sy).clamp(0.0, max_y),
                    );
                    (b.x1, b.y1, b.x2, b.y2) = (c.x1, c.y1, c.x2, c.y2);
                }
            }
            Self::Letterbox(lb) => {
                for b in boxes.iter_mut() {
                    let [x1, y1, x2, y2] = lb.unmap_xyxy([b.x1, b.y1, b.x2, b.y2]);
                    let c = Xyxy::new(x1, y1, x2, y2);
                    (b.x1, b.y1, b.x2, b.y2) = (c.x1, c.y1, c.x2, c.y2);
                }
            }
            Self::Stretch { .. } => return,
        }
        boxes.retain(is_finite_scored_box);
    }
}

/// Try loading onto WebGPU when `backend != Cpu`, falling back to CPU on `BackendChoice::Auto`.
/// `parse` receives `keep_source`: `true` only when a second CPU fallback parse may still be needed. When not
/// `readable` ([`has_folo_header`]), `parse` is known to fail, so its error is returned without a WebGPU check first.
pub(crate) async fn load_with_backend_fallback<M, T, Parse, LoadGpu, Fut, BuildCpu>(
    backend: BackendChoice,
    readable: bool,
    parse: Parse,
    load_gpu: LoadGpu,
    build_cpu: BuildCpu,
) -> Result<T, String>
where
    Parse: FnMut(bool) -> Result<M, String>,
    LoadGpu: FnOnce(M) -> Fut,
    Fut: Future<Output = Result<T, String>>,
    BuildCpu: FnOnce(M, Option<String>) -> Result<T, String>,
{
    let probe = async || {
        bail_if!(!readable, "not a .folo file".into());
        folo_gpu::init_async().await.map(drop).map_err(err)
    };
    load_with_probe(backend, probe, parse, load_gpu, build_cpu).await
}

/// [`load_with_backend_fallback`] with the WebGPU device check as a parameter. `Auto` runs `probe` before the first
/// parse, so a browser without WebGPU builds the model once, for the CPU, from bytes nobody had to copy.
async fn load_with_probe<M, T, Parse, LoadGpu, Fut, BuildCpu>(
    backend: BackendChoice,
    probe: impl AsyncFnOnce() -> Result<(), String>,
    mut parse: Parse,
    load_gpu: LoadGpu,
    build_cpu: BuildCpu,
) -> Result<T, String>
where
    Parse: FnMut(bool) -> Result<M, String>,
    LoadGpu: FnOnce(M) -> Fut,
    Fut: Future<Output = Result<T, String>>,
    BuildCpu: FnOnce(M, Option<String>) -> Result<T, String>,
{
    if backend == BackendChoice::Auto
        && let Err(e) = probe().await
    {
        return build_cpu(parse(false)?, Some(e));
    }
    let model = parse(backend == BackendChoice::Auto)?;
    if backend == BackendChoice::Cpu {
        return build_cpu(model, None);
    }
    match load_gpu(model).await {
        Ok(rt) => Ok(rt),
        Err(e) if backend == BackendChoice::Auto => build_cpu(parse(false)?, Some(e)),
        Err(e) => Err(format!("WebGPU backend unavailable: {e}")),
    }
}

pub(crate) fn validate_step_action(
    action: &Action,
    model_act: &WorldActionConfig,
    shadow_env: Option<&dyn Environment>,
) -> Result<(), String> {
    match (model_act, action) {
        (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
            bail_if!(
                (*idx as usize) >= *num_actions,
                format!("step: discrete action {idx} is out of range 0..{num_actions}")
            );
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            bail_if!(
                vals.len() != *dim,
                format!("step: continuous action length {} does not match model dim {dim}", vals.len())
            );
            bail_if!(
                vals.iter().any(|x| !x.is_finite()),
                "step: continuous action contains non-finite value".into()
            );
        }
        _ => return Err(format!("step: action {action:?} does not match model action config {model_act:?}")),
    }
    if let Some(env) = shadow_env {
        let space = env.action_space();
        bail_if!(
            !space.contains(action),
            format!(
                "step: action {action:?} is outside active shadow environment `{}` action space {space:?}",
                env.name()
            )
        );
    }
    Ok(())
}

pub(crate) fn create_validated_shadow_env(
    env_id: &str,
    target_size: [u32; 2],
    model_action: &WorldActionConfig,
    named_space: Option<&ActionSpace>,
    policy_space: Option<&ActionSpace>,
    seed: u64,
) -> Result<(Box<dyn Environment>, Image), String> {
    let env_cfg = EnvConfig {
        resolution: [target_size[0].max(32), target_size[1].max(32)],
        continuous: Some(model_action.is_continuous()),
        ..EnvConfig::default()
    };
    let mut env = create_env(env_id, env_cfg).map_err(err)?;
    let env_space = env.action_space();
    if let Some(space) = named_space {
        bail_if!(
            env_space != *space,
            format!(
                "reset_env: environment `{env_id}` action space {env_space:?} does not match model action space {space:?}"
            )
        );
    } else {
        let env_act = WorldActionConfig::from_action_space(&env_space).map_err(err)?;
        bail_if!(
            env_act != *model_action,
            format!(
                "reset_env: environment `{env_id}` action config {env_act:?} does not match model {model_action:?}"
            )
        );
        if let Some(ps) = policy_space {
            bail_if!(
                env_space != *ps,
                format!(
                    "reset_env: environment `{env_id}` action space {env_space:?} does not match loaded policy action space {ps:?}"
                )
            );
        }
    }
    let init = env.reset(seed);
    Ok((env, fit_frame(init.frame, target_size)))
}

pub(crate) fn step_shadow_env(
    env: &mut dyn Environment,
    action: &Action,
    target_size: [u32; 2],
) -> (Vec<u8>, f32, bool) {
    let out = env.step(action);
    let fitted = fit_frame(out.frame, target_size);
    (rgb_to_rgba(&fitted.data), out.reward, out.done.is_done())
}

/// Strict Omni reward decoder inverting symlog and rejecting non-finite raw or inverted values.
pub(crate) fn decode_omni_reward_host(t: Option<&Tensor>) -> Result<Option<f32>, String> {
    let Some(raw) = read_first_f32(t)? else { return Ok(None) };
    bail_if!(!raw.is_finite(), format!("reward contains non-finite symlog value ({raw})"));
    validate_finite_opt_f32(Some(symexp_f32(raw)), "reward")
}

/// Validate an optional scalar float emitted by Omni is finite (`!NaN` and `!Infinity`).
pub(crate) fn validate_finite_opt_f32(v: Option<f32>, field: &str) -> Result<Option<f32>, String> {
    if let Some(x) = v {
        bail_if!(!x.is_finite(), format!("{field} contains non-finite value ({x})"));
    }
    Ok(v)
}

/// Validate an optional probability scalar emitted by Omni is finite and in `[0.0, 1.0]`.
pub(crate) fn validate_finite_opt_prob(v: Option<f32>, field: &str) -> Result<Option<f32>, String> {
    if let Some(x) = v {
        bail_if!(
            !x.is_finite() || !(0.0..=1.0).contains(&x),
            format!("{field} must be finite and in [0, 1], got {x}")
        );
    }
    Ok(v)
}

fn decode_done_logits_host(t: Option<&Tensor>) -> Result<Option<(f32, f32)>, String> {
    let Some(t) = t else { return Ok(None) };
    let v = t.to_vec::<f32>().map_err(err)?;
    bail_if!(v.len() < 2, format!("done_logits expected 2 values, got {}", v.len()));
    Ok(Some((v[0], v[1])))
}

/// Strict Omni done decoder returning `(done_prob, done_flag)` and rejecting non-finite logits.
pub(crate) fn decode_done_host(t: Option<&Tensor>) -> Result<(Option<f32>, Option<bool>), String> {
    let Some((running, done_logit)) = decode_done_logits_host(t)? else { return Ok((None, None)) };
    bail_if!(
        !running.is_finite() || !done_logit.is_finite(),
        format!("done_logits contains non-finite values ({running}, {done_logit})")
    );
    let prob = folo_omni::OmniRolloutStep::done_prob_from_logits(running, done_logit).map_err(err)?;
    validate_finite_opt_prob(Some(prob), "done_prob")?;
    Ok((Some(prob), Some(done_logit > running)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Loads a "model" that parses unless `parse` fails, on a machine whose WebGPU check returns `probe` and whose
    /// GPU build returns `gpu`; returns the result and the calls made, in order.
    fn load(
        backend: BackendChoice,
        probe: Result<(), String>,
        parse: Result<(), String>,
        gpu: Result<&'static str, String>,
    ) -> (Result<String, String>, Vec<String>) {
        let calls = RefCell::new(Vec::new());
        let log = |s: &str| calls.borrow_mut().push(s.to_string());
        let res = pollster::block_on(load_with_probe(
            backend,
            async || {
                log("probe");
                probe
            },
            |keep| {
                log(if keep { "parse+keep" } else { "parse" });
                parse.clone()
            },
            |()| {
                log("gpu");
                async { gpu.map(String::from) }
            },
            |(), reason| {
                log("cpu");
                Ok(format!("cpu {reason:?}"))
            },
        ));
        (res, calls.into_inner())
    }

    #[test]
    fn auto_parses_once_without_webgpu_and_twice_only_when_the_gpu_build_fails() {
        let bad = |s: &str| Err(s.to_string());
        for (backend, probe, parse, gpu, want, calls) in [
            (BackendChoice::Auto, Ok(()), Ok(()), Ok("gpu"), Ok("gpu"), "probe parse+keep gpu"),
            (
                BackendChoice::Auto,
                bad("none"),
                Ok(()),
                Ok("gpu"),
                Ok("cpu Some(\"none\")"),
                "probe parse cpu",
            ),
            (
                BackendChoice::Auto,
                Ok(()),
                Ok(()),
                Err("lost".to_string()),
                Ok("cpu Some(\"lost\")"),
                "probe parse+keep gpu parse cpu",
            ),
            (BackendChoice::Auto, bad("none"), bad("corrupt"), Ok("gpu"), Err("corrupt"), "probe parse"),
            (BackendChoice::Auto, Ok(()), bad("corrupt"), Ok("gpu"), Err("corrupt"), "probe parse+keep"),
            (BackendChoice::Cpu, Ok(()), Ok(()), Ok("gpu"), Ok("cpu None"), "parse cpu"),
            (BackendChoice::Webgpu, Ok(()), Ok(()), Ok("gpu"), Ok("gpu"), "parse gpu"),
            (
                BackendChoice::Webgpu,
                Ok(()),
                Ok(()),
                Err("lost".to_string()),
                Err("WebGPU backend unavailable: lost"),
                "parse gpu",
            ),
        ] {
            let (res, got) = load(backend, probe, parse, gpu);
            assert_eq!(res, want.map(String::from).map_err(String::from), "{backend:?}");
            assert_eq!(got.join(" "), calls, "{backend:?}");
        }
    }
}

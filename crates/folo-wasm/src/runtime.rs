//! Shared runtime helpers for `detector`, `world`, and `omni`: model weight sharing, pixel/latent
//! dispatch, bounded snapshot tables, async transaction guards, batched GPU tensor readback,
//! shadow-environment creation/stepping, and backend loading.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;

use folo_api::ScoredBox;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EnvConfig, Environment, ResizeMode, create_env, resize_frame};
use folo_data::{Image, Letterbox, LetterboxOptions, letterbox};
use folo_gpu::GpuContext;
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniModel};
use folo_vision::boxes::Xyxy;
use folo_world::{
    OdeSolver, SampleConfig, SpatialCodec, VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig,
    symexp_f32,
};

use crate::detector::{BackendChoice, FrameFitMode, err};
use crate::world::{WorldPrecision, WorldPrecisionChoice, rgb_image_to_rgba};

/// Dispatch identical method calls across a two-variant `Pixel` / `Latent` enum.
macro_rules! dispatch_pl {
    ($self:expr, $p:ident => $body:expr) => {
        match $self {
            Self::Pixel($p) => $body,
            Self::Latent($p) => $body,
        }
    };
}
pub(crate) use dispatch_pl;

/// Reference-counted model wrapper so rollout, temporal, batched, and planner engines share the
/// exact same CPU/WebGPU weights with zero buffer duplication.
pub(crate) struct SharedModel<W>(Arc<W>);

impl<W> SharedModel<W> {
    pub(crate) fn new(model: W) -> Self {
        Self(Arc::new(model))
    }
}

impl<W> Clone for SharedModel<W> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<W: WorldModel + 'static> Module for SharedModel<W> {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("", self.0.as_ref());
    }
}

impl<W: WorldModel + 'static> WorldModel for SharedModel<W> {
    fn config(&self) -> &WorldModelConfig {
        self.0.config()
    }
    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.0.predict_velocity(x_t, context, t, tau, action)
    }
    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.0.memory_shape(batch, latent_hw)
    }
    fn memory_dtype(&self, default_dtype: DType) -> DType {
        self.0.memory_dtype(default_dtype)
    }
    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> folo_world::Result<VelocityOutput> {
        self.0.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }
    fn native_sampler(&self) -> Option<folo_world::NativeSampler<'_>> {
        self.0.native_sampler()
    }
    fn supports_action_history(&self) -> bool {
        self.0.supports_action_history()
    }
    fn codec(&self) -> &dyn SpatialCodec {
        self.0.codec()
    }
    fn device(&self) -> Device {
        self.0.device()
    }
    fn weight_dtype(&self) -> DType {
        self.0.weight_dtype()
    }
}

impl<W: OmniModel + 'static> OmniModel for SharedModel<W> {
    #[inline]
    fn omni_model(&self) -> &FoloOmniModel {
        self.0.omni_model()
    }
}

/// Bounded snapshot table with oldest-entry FIFO eviction and wrapping non-zero `u32` handles.
pub(crate) struct SnapshotTable<S> {
    entries: VecDeque<(u32, S)>,
    max: usize,
    next_id: u32,
}

impl<S> SnapshotTable<S> {
    pub(crate) fn new(max: usize) -> Self {
        Self { entries: VecDeque::new(), max: max.max(1), next_id: 1 }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn get(&self, id: u32) -> Option<&S> {
        self.entries.iter().find(|(k, _)| *k == id).map(|(_, v)| v)
    }

    pub(crate) fn remove(&mut self, id: u32) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == id) {
            self.entries.remove(pos);
        }
    }

    pub(crate) fn insert(&mut self, snap: S) -> u32 {
        while self.entries.len() >= self.max {
            self.entries.pop_front();
        }
        let mut id = self.next_id;
        while id == 0 || self.entries.iter().any(|(k, _)| *k == id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        self.entries.push_back((id, snap));
        id
    }
}

/// Trait exposing the in-flight generation slot for [`TxnGuard`].
pub(crate) trait HasInFlightGen {
    fn in_flight_gen_mut(&mut self) -> &mut Option<u64>;
}

/// RAII guard clearing `in_flight_gen` if an async runtime call exits early or is cancelled.
pub(crate) struct TxnGuard<'a, T: HasInFlightGen> {
    inner: &'a RefCell<T>,
    generation: u64,
}

impl<'a, T: HasInFlightGen> TxnGuard<'a, T> {
    pub(crate) fn new(inner: &'a RefCell<T>, generation: u64) -> Self {
        Self { inner, generation }
    }
}

impl<T: HasInFlightGen> Drop for TxnGuard<'_, T> {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.try_borrow_mut()
            && *inner.in_flight_gen_mut() == Some(self.generation)
        {
            *inner.in_flight_gen_mut() = None;
        }
    }
}

/// Collects device tensors for a single async GPU readback (`download_async` or `download_many_async`).
#[derive(Default)]
pub(crate) struct TensorDownloadBatch<'a> {
    refs: Vec<&'a Tensor>,
}

impl<'a> TensorDownloadBatch<'a> {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self { refs: Vec::with_capacity(cap) }
    }

    pub(crate) fn push(&mut self, t: &'a Tensor) -> usize {
        let idx = self.refs.len();
        self.refs.push(t);
        idx
    }

    pub(crate) fn push_opt(&mut self, t: Option<&'a Tensor>) -> Option<usize> {
        t.map(|t| self.push(t))
    }

    pub(crate) async fn download(&self, ctx: &GpuContext) -> Result<Vec<Tensor>, String> {
        match self.refs.as_slice() {
            [] => Ok(Vec::new()),
            [one] => Ok(vec![folo_gpu::download_async(ctx, one).await.map_err(err)?]),
            many => folo_gpu::download_many_async(ctx, many).await.map_err(err),
        }
    }
}

pub(crate) fn available_threads() -> usize {
    if cfg!(target_arch = "wasm32") { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()) }
}

pub(crate) fn gpu_adapter_name(gpu: Option<&GpuContext>) -> Option<String> {
    gpu.map(|g| g.summary().name.clone()).filter(|n| !n.is_empty())
}

pub(crate) fn ensure_f32(t: &Tensor) -> Result<Tensor, String> {
    if t.dtype() == DType::F32 {
        Ok(t.clone())
    } else {
        let _ng = no_grad();
        t.to_dtype(DType::F32).map_err(err)
    }
}

pub(crate) fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::Stretch)
    }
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
            Self::Stretch { from, to } => {
                if from == to || from[0] == 0 || from[1] == 0 {
                    return;
                }
                let sx = to[0] as f32 / from[0] as f32;
                let sy = to[1] as f32 / from[1] as f32;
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
        }
        boxes.retain(is_finite_scored_box);
    }
}

/// Fit an RGB [`Image`] into `target_size` using [`FrameFitMode::Stretch`] or aspect-preserving
/// [`FrameFitMode::Letterbox`], returning the fitted image and the inverse [`FrameFit`] mapping.
pub(crate) fn fit_frame_with_mode(
    img: Image,
    target_size: [u32; 2],
    mode: FrameFitMode,
) -> (Image, FrameFit) {
    let orig = [img.width, img.height];
    match mode {
        FrameFitMode::Stretch => {
            let fitted = fit_frame(img, target_size);
            (fitted, FrameFit::Stretch { from: target_size, to: orig })
        }
        FrameFitMode::Letterbox => {
            if orig == target_size {
                (img, FrameFit::Letterbox(Letterbox::identity(orig[0], orig[1])))
            } else {
                let (fitted, lb) =
                    letterbox(&img, target_size[0], target_size[1], &LetterboxOptions::default());
                (fitted, FrameFit::Letterbox(lb))
            }
        }
    }
}

/// Returns `true` iff every floating-point field of `b` is finite (`!NaN` and `!Infinity`).
#[inline]
pub(crate) fn is_finite_scored_box(b: &ScoredBox) -> bool {
    b.score.is_finite() && b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

pub(crate) fn resolve_action_space(
    explicit: Option<&ActionSpace>,
    model_act: &WorldActionConfig,
) -> ActionSpace {
    if let Some(space) = explicit {
        return space.clone();
    }
    match *model_act {
        WorldActionConfig::Discrete { num_actions } => {
            ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => ActionSpace::Continuous {
            dim,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}

pub(crate) fn neutral_action(cfg: &WorldActionConfig) -> Action {
    match *cfg {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; dim]),
    }
}

pub(crate) fn sample_config_from(
    default_solver: OdeSolver,
    default_steps: usize,
    solver: Option<OdeSolver>,
    denoise_steps: Option<u32>,
) -> Result<SampleConfig, String> {
    let cfg = SampleConfig::new(
        solver.unwrap_or(default_solver),
        denoise_steps.map_or(default_steps, |s| s as usize),
    );
    cfg.validate().map_err(err)?;
    Ok(cfg)
}

pub(crate) fn cpu_precision_fallback(precision: WorldPrecisionChoice) -> Option<String> {
    (precision == WorldPrecisionChoice::F16)
        .then(|| "f16 inference requires GPU with shader-f16; running in f32".to_string())
}

pub(crate) fn apply_gpu_precision<F: FnOnce() -> Result<(), String>>(
    ctx: &GpuContext,
    choice: WorldPrecisionChoice,
    cast_f16: F,
) -> Result<(WorldPrecision, Option<String>), String> {
    match choice {
        WorldPrecisionChoice::F16 if ctx.caps().shader_f16 => {
            cast_f16()?;
            Ok((WorldPrecision::F16, None))
        }
        WorldPrecisionChoice::F16 => {
            Ok((WorldPrecision::F32, Some("WebGPU adapter lacks shader-f16; running in f32".to_string())))
        }
        WorldPrecisionChoice::Auto | WorldPrecisionChoice::F32 => Ok((WorldPrecision::F32, None)),
    }
}

/// Try loading onto WebGPU when `backend != Cpu`, falling back to CPU on `BackendChoice::Auto`.
/// `parse` receives `keep_source`: `true` only when a second CPU fallback parse may still be needed.
pub(crate) async fn load_with_backend_fallback<M, T, Parse, LoadGpu, Fut, BuildCpu>(
    backend: BackendChoice,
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
            if (*idx as usize) >= *num_actions {
                return Err(format!("step: discrete action {idx} is out of range 0..{num_actions}"));
            }
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            if vals.len() != *dim {
                return Err(format!(
                    "step: continuous action length {} does not match model dim {dim}",
                    vals.len()
                ));
            }
            if vals.iter().any(|x| !x.is_finite()) {
                return Err("step: continuous action contains non-finite value".into());
            }
        }
        _ => return Err(format!("step: action {action:?} does not match model action config {model_act:?}")),
    }
    if let Some(env) = shadow_env {
        let space = env.action_space();
        if !space.contains(action) {
            return Err(format!(
                "step: action {action:?} is outside active shadow environment `{}` action space {space:?}",
                env.name()
            ));
        }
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
        if env_space != *space {
            return Err(format!(
                "reset_env: environment `{env_id}` action space {env_space:?} does not match model action space {space:?}"
            ));
        }
    } else {
        let env_act = WorldActionConfig::from_action_space(&env_space).map_err(err)?;
        if env_act != *model_action {
            return Err(format!(
                "reset_env: environment `{env_id}` action config {env_act:?} does not match model {model_action:?}"
            ));
        }
        if let Some(ps) = policy_space
            && env_space != *ps
        {
            return Err(format!(
                "reset_env: environment `{env_id}` action space {env_space:?} does not match loaded policy action space {ps:?}"
            ));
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
    (rgb_image_to_rgba(&fitted), out.reward, out.done.is_done())
}

pub(crate) fn decode_reward_host(t: Option<&Tensor>) -> Result<Option<f32>, String> {
    let Some(t) = t else { return Ok(None) };
    let v = t.to_vec::<f32>().map_err(err)?;
    Ok(Some(symexp_f32(v.first().copied().unwrap_or(0.0))))
}

/// Strict Omni reward decoder inverting symlog and rejecting non-finite raw or inverted values.
pub(crate) fn decode_omni_reward_host(t: Option<&Tensor>) -> Result<Option<f32>, String> {
    let Some(t) = t else { return Ok(None) };
    let v = t.to_vec::<f32>().map_err(err)?;
    let raw = v.first().copied().unwrap_or(0.0);
    if !raw.is_finite() {
        return Err(format!("reward contains non-finite symlog value ({raw})"));
    }
    let reward = symexp_f32(raw);
    validate_finite_opt_f32(Some(reward), "reward")
}

/// Validate an optional scalar float emitted by Omni is finite (`!NaN` and `!Infinity`).
pub(crate) fn validate_finite_opt_f32(v: Option<f32>, field: &str) -> Result<Option<f32>, String> {
    if let Some(x) = v
        && !x.is_finite()
    {
        return Err(format!("{field} contains non-finite value ({x})"));
    }
    Ok(v)
}

/// Validate an optional probability scalar emitted by Omni is finite and in `[0.0, 1.0]`.
pub(crate) fn validate_finite_opt_prob(v: Option<f32>, field: &str) -> Result<Option<f32>, String> {
    if let Some(x) = v
        && (!x.is_finite() || !(0.0..=1.0).contains(&x))
    {
        return Err(format!("{field} must be finite and in [0, 1], got {x}"));
    }
    Ok(v)
}

fn decode_done_logits_host(t: Option<&Tensor>) -> Result<Option<(f32, f32)>, String> {
    let Some(t) = t else { return Ok(None) };
    let v = t.to_vec::<f32>().map_err(err)?;
    if v.len() < 2 {
        return Err(format!("done_logits expected 2 values, got {}", v.len()));
    }
    Ok(Some((v[0], v[1])))
}

/// World-model done flag matching native `RolloutStep::done()` (`done_logit > running`).
pub(crate) fn decode_done_flag_host(t: Option<&Tensor>) -> Result<Option<bool>, String> {
    Ok(decode_done_logits_host(t)?.map(|(running, done_logit)| done_logit > running))
}

/// Strict Omni done decoder returning `(done_prob, done_flag)` and rejecting non-finite logits.
pub(crate) fn decode_done_host(t: Option<&Tensor>) -> Result<(Option<f32>, Option<bool>), String> {
    let Some((running, done_logit)) = decode_done_logits_host(t)? else { return Ok((None, None)) };
    if !running.is_finite() || !done_logit.is_finite() {
        return Err(format!("done_logits contains non-finite values ({running}, {done_logit})"));
    }
    let prob = folo_omni::OmniRolloutStep::done_prob_from_logits(running, done_logit).map_err(err)?;
    validate_finite_opt_prob(Some(prob), "done_prob")?;
    Ok((Some(prob), Some(done_logit > running)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_table_evicts_oldest_across_u32_wraparound() {
        let mut table = SnapshotTable::new(2);
        table.next_id = u32::MAX;
        let oldest = table.insert("a");
        let newer = table.insert("b");
        assert_eq!((oldest, newer), (u32::MAX, 1));
        let newest = table.insert("c");
        assert_eq!(
            (newest, table.get(oldest), table.get(newer), table.get(newest)),
            (2, None, Some(&"b"), Some(&"c"))
        );
    }

    #[test]
    fn decode_done_flag_matches_native_for_infinite_logits() {
        let t = Tensor::from_slice(&[0.0f32, f32::INFINITY], [1, 2]).unwrap();
        assert_eq!(decode_done_flag_host(Some(&t)).unwrap(), Some(true));
        assert!(decode_done_host(Some(&t)).is_err());
    }

    #[test]
    fn strict_omni_reward_and_box_guards_reject_or_drop_non_finite() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 100.0] {
            let t = Tensor::from_slice(&[bad], [1, 1]).unwrap();
            assert!(decode_omni_reward_host(Some(&t)).is_err(), "expected err for {bad}");
        }
        let ok_t = Tensor::from_slice(&[0.5f32], [1, 1]).unwrap();
        assert!(decode_omni_reward_host(Some(&ok_t)).unwrap().unwrap().is_finite());
        assert!(validate_finite_opt_f32(Some(f32::NAN), "reward").is_err());
        assert!(validate_finite_opt_prob(Some(f32::INFINITY), "done_prob").is_err());
        assert!(validate_finite_opt_prob(Some(1.5), "done_prob").is_err());
        assert_eq!(validate_finite_opt_prob(Some(0.25), "done_prob").unwrap(), Some(0.25));

        let lb = Letterbox::compute(64, 32, 32, 32, &LetterboxOptions::default());
        let fit = FrameFit::Letterbox(lb);
        let mut boxes = vec![
            ScoredBox { class: 0, name: "a".into(), score: 0.9, x1: 8.0, y1: 12.0, x2: 16.0, y2: 20.0 },
            ScoredBox {
                class: 0,
                name: "nan".into(),
                score: f32::NAN,
                x1: 8.0,
                y1: 12.0,
                x2: 16.0,
                y2: 20.0,
            },
            ScoredBox {
                class: 0,
                name: "inf".into(),
                score: 0.8,
                x1: f32::INFINITY,
                y1: 12.0,
                x2: 16.0,
                y2: 20.0,
            },
        ];
        fit.unmap_boxes(&mut boxes);
        assert_eq!(boxes.len(), 1);
        assert_eq!((boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2), (16.0, 8.0, 32.0, 24.0));
    }
}

//! Shared runtime primitives for `detector`, `world`, and `omni`: model weight sharing,
//! pixel/latent dispatch, bounded snapshot tables, async transaction guards, and batched GPU readback.

mod codec;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace, Environment};
use folo_gpu::GpuContext;
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniModel};
use folo_world::{SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig};

use crate::detector::{Backend, err};
use crate::world::{WorldPrecision, WorldPrecisionChoice};

pub(crate) use codec::*;

/// Implement [`std::fmt::Display`] by delegating to `self.as_str()`.
macro_rules! impl_display_as_str {
    ($ty:ty) => {
        impl ::std::fmt::Display for $ty {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}
pub(crate) use impl_display_as_str;

/// Generate identical runtime accessor & lifecycle forwarding methods for `WorldRuntime` and `OmniRuntime`.
macro_rules! impl_runtime_accessors {
    ($rt:ty, $planner_reset:path) => {
        impl $rt {
            /// Active execution backend (`Backend::Webgpu` or `Backend::Cpu`).
            pub fn backend(&self) -> $crate::detector::Backend {
                self.meta.backend
            }

            /// Initial seed configured at load time (used as default when JS omits `seed`).
            pub fn default_seed(&self) -> u64 {
                self.meta.default_seed
            }

            /// Number of currently live counterfactual snapshot handles.
            pub fn snapshot_count(&self) -> usize {
                self.inner.borrow().rt.snapshots.len()
            }

            /// Monotonic state generation incremented by every `reset_*` and `restore*` call.
            pub fn generation(&self) -> u64 {
                self.inner.borrow().rt.generation
            }

            /// Update the active default sampling configuration (only `Some` fields are modified).
            pub fn set_sample_config(
                &self,
                solver: Option<::folo_world::OdeSolver>,
                denoise_steps: Option<u32>,
                cfg_scale: Option<f32>,
            ) -> Result<(), String> {
                let opts = $crate::world::WorldStepOptions { solver, denoise_steps, cfg_scale };
                let mut inner = self.inner.borrow_mut();
                let next = opts.apply_to(inner.engine.sample_config())?;
                inner.engine.set_sample_config(next).map_err($crate::detector::err)
            }

            /// Clear any cached MPC planner warm-start distribution and reset the planner step counter.
            pub fn reset_planner(&self) {
                let mut inner = self.inner.borrow_mut();
                let inner_ref = &mut *inner;
                inner_ref.rt.reset_planner_with(&mut inner_ref.planner, $planner_reset);
            }

            /// Release a previously forked snapshot handle (no-op if unknown or already dropped).
            pub fn drop_snapshot(&self, id: u32) {
                self.inner.borrow_mut().rt.snapshots.remove(id);
            }
        }
    };
}
pub(crate) use impl_runtime_accessors;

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

/// Construct a two-variant `Pixel` / `Latent` wrapper from another `Pixel` / `Latent` enum.
macro_rules! map_pl {
    ($self:expr, $out:ident, $e:ident => $body:expr) => {
        match $self {
            Self::Pixel($e) => Ok($out::Pixel($body)),
            Self::Latent($e) => Ok($out::Latent($body)),
        }
    };
}
pub(crate) use map_pl;

/// Generate forwarding methods across a two-variant `Pixel` / `Latent` enum.
macro_rules! delegate_pl {
    () => {};
    (
        $(#[$m:meta])*
        $vis:vis fn $name:ident(&self $(, $arg:ident : $ty:ty)*) $(-> $ret:ty)? => |$e:ident| $body:expr;
        $($rest:tt)*
    ) => {
        $(#[$m])*
        $vis fn $name(&self $(, $arg : $ty)*) $(-> $ret)? {
            $crate::runtime::dispatch_pl!(self, $e => $body)
        }
        $crate::runtime::delegate_pl!($($rest)*);
    };
    (
        $(#[$m:meta])*
        $vis:vis fn $name:ident(&mut self $(, $arg:ident : $ty:ty)*) $(-> $ret:ty)? => |$e:ident| $body:expr;
        $($rest:tt)*
    ) => {
        $(#[$m])*
        $vis fn $name(&mut self $(, $arg : $ty)*) $(-> $ret)? {
            $crate::runtime::dispatch_pl!(self, $e => $body)
        }
        $crate::runtime::delegate_pl!($($rest)*);
    };
}
pub(crate) use delegate_pl;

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

    pub(crate) async fn download_core(&self, ctx: &GpuContext) -> folo_core::Result<Vec<Tensor>> {
        match self.refs.as_slice() {
            [] => Ok(Vec::new()),
            [one] => Ok(vec![folo_gpu::download_async(ctx, one).await?]),
            many => folo_gpu::download_many_async(ctx, many).await,
        }
    }

    pub(crate) async fn download(&self, ctx: &GpuContext) -> Result<Vec<Tensor>, String> {
        self.download_core(ctx).await.map_err(err)
    }
}

/// Shared metadata fields owned by both [`crate::world::WorldRuntime`] and [`crate::omni::OmniRuntime`].
pub(crate) struct RuntimeMeta {
    pub(crate) backend: Backend,
    pub(crate) precision: WorldPrecision,
    pub(crate) gpu: Option<GpuContext>,
    pub(crate) fallback: Option<String>,
    pub(crate) precision_fallback: Option<String>,
    pub(crate) action_space: ActionSpace,
    pub(crate) has_named_action_space: bool,
    pub(crate) params: usize,
    pub(crate) default_seed: u64,
}

impl RuntimeMeta {
    pub(crate) fn from_built<E>(
        gpu: Option<(GpuContext, WorldPrecision, Option<String>)>,
        precision_choice: WorldPrecisionChoice,
        fallback: Option<String>,
        has_named_action_space: bool,
        built: &BuiltEngine<E>,
    ) -> Self {
        let (backend, precision, gpu_ctx, fallback, precision_fallback) = match gpu {
            Some((ctx, prec, pfb)) => (Backend::Webgpu, prec, Some(ctx), None, pfb),
            None => {
                (Backend::Cpu, WorldPrecision::F32, None, fallback, cpu_precision_fallback(precision_choice))
            }
        };
        Self {
            backend,
            precision,
            gpu: gpu_ctx,
            fallback,
            precision_fallback,
            action_space: built.action_space.clone(),
            has_named_action_space,
            params: built.params,
            default_seed: built.seed,
        }
    }

    pub(crate) fn adapter(&self) -> Option<String> {
        gpu_adapter_name(self.gpu.as_ref())
    }
}

/// Paired shadow environment instance and canonical lowercase environment name.
pub(crate) type ShadowEnv = (Box<dyn Environment>, String);

/// Result of constructing a rollout engine alongside resolved metadata during model load.
pub(crate) struct BuiltEngine<E> {
    pub(crate) engine: E,
    pub(crate) action_space: ActionSpace,
    pub(crate) params: usize,
    pub(crate) seed: u64,
}
/// Shared counterfactual snapshot entry pairing rollout state `S` with an optional shadow environment.
pub(crate) struct RuntimeSnapshot<S> {
    pub(crate) state: S,
    pub(crate) shadow_env: Option<Box<dyn Environment>>,
    pub(crate) shadow_env_id: Option<String>,
}

/// Shared mutable lifecycle, transaction, snapshot, and shadow-environment state for world/omni runtimes.
pub(crate) struct RuntimeState<S> {
    pub(crate) shadow_env: Option<Box<dyn Environment>>,
    pub(crate) shadow_env_id: Option<String>,
    pub(crate) snapshots: SnapshotTable<RuntimeSnapshot<S>>,
    pub(crate) generation: u64,
    pub(crate) in_flight_gen: Option<u64>,
    pub(crate) planner_reset_epoch: u64,
}

impl<S> RuntimeState<S> {
    pub(crate) fn new(max_snapshots: usize) -> Self {
        Self {
            shadow_env: None,
            shadow_env_id: None,
            snapshots: SnapshotTable::new(max_snapshots),
            generation: 0,
            in_flight_gen: None,
            planner_reset_epoch: 0,
        }
    }

    pub(crate) fn finish_transition_with<P>(
        &mut self,
        planner: &mut Option<P>,
        shadow: Option<ShadowEnv>,
        reset: impl FnOnce(&mut P),
    ) {
        if let Some(p) = planner.as_mut() {
            reset(p);
        }
        self.planner_reset_epoch = self.planner_reset_epoch.wrapping_add(1);
        let (env, id) = shadow.unzip();
        self.shadow_env = env;
        self.shadow_env_id = id;
        self.generation = self.generation.wrapping_add(1);
        self.in_flight_gen = None;
    }

    pub(crate) fn reset_planner_with<P>(&mut self, slot: &mut Option<P>, reset: impl FnOnce(&mut P)) {
        self.planner_reset_epoch = self.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = slot.as_mut() {
            reset(p);
        }
    }

    pub(crate) fn check_gen(&self, expected_gen: Option<u64>, cancel_op: &str) -> Result<u64, String> {
        if let Some(eg) = expected_gen
            && self.generation != eg
        {
            return Err(format!("{cancel_op} cancelled by concurrent reset or restore"));
        }
        Ok(self.generation)
    }

    pub(crate) fn check_entry(
        &self,
        expected_gen: Option<u64>,
        cancel_op: &str,
        in_flight_msg: &str,
    ) -> Result<u64, String> {
        let g = self.check_gen(expected_gen, cancel_op)?;
        if self.in_flight_gen.is_some() {
            return Err(in_flight_msg.to_string());
        }
        Ok(g)
    }

    pub(crate) fn fork(&mut self, state: S) -> u32 {
        let snap = RuntimeSnapshot {
            state,
            shadow_env: self.shadow_env.as_ref().map(|e| e.clone_box()),
            shadow_env_id: self.shadow_env_id.clone(),
        };
        self.snapshots.insert(snap)
    }

    pub(crate) fn get_restore<F>(&self, id: u32, check: F) -> Result<(S, Option<ShadowEnv>), String>
    where
        S: Clone,
        F: FnOnce(&RuntimeSnapshot<S>) -> Result<(), String>,
    {
        let snap = self.snapshots.get(id).ok_or_else(|| format!("unknown snapshot handle {id}"))?;
        check(snap)?;
        let shadow = snap
            .shadow_env
            .as_ref()
            .zip(snap.shadow_env_id.as_ref())
            .map(|(e, sid)| (e.clone_box(), sid.clone()));
        Ok((snap.state.clone(), shadow))
    }

    pub(crate) fn step_shadow_and_clear(
        &mut self,
        action: &Action,
        target_size: [u32; 2],
    ) -> (Option<Vec<u8>>, Option<f32>, Option<bool>) {
        let r = self.shadow_env.as_deref_mut().map(|env| step_shadow_env(env, action, target_size));
        self.in_flight_gen = None;
        match r {
            Some((px, rew, done)) => (Some(px), Some(rew), Some(done)),
            None => (None, None, None),
        }
    }
}

/// Reuse a cached planner when `matches` holds, restoring it into `slot` on reconfiguration failure;
/// otherwise construct a fresh planner with `build`.
pub(crate) fn take_or_build_planner<P>(
    slot: &mut Option<P>,
    matches: impl FnOnce(&P) -> bool,
    reconfigure: impl FnOnce(&mut P) -> Result<(), String>,
    build: impl FnOnce() -> Result<P, String>,
) -> Result<P, String> {
    match slot.take() {
        Some(mut p) if matches(&p) => match reconfigure(&mut p) {
            Ok(()) => Ok(p),
            Err(e) => {
                *slot = Some(p);
                Err(e)
            }
        },
        _ => build(),
    }
}

/// Complete a planner transaction: clear warm-start if reset or stale, return the cached planner,
/// and propagate cancellation on concurrent generation changes.
pub(crate) fn finish_planner_txn<P, S>(
    rt: &mut RuntimeState<S>,
    planner_slot: &mut Option<P>,
    mut planner: P,
    plan_gen: u64,
    reset_epoch: u64,
    reset_warm: impl FnOnce(&mut P),
) -> Result<(), String> {
    let stale = rt.generation != plan_gen;
    if stale || rt.planner_reset_epoch != reset_epoch {
        reset_warm(&mut planner);
    }
    if !stale {
        *planner_slot = Some(planner);
        rt.in_flight_gen = None;
    } else if planner_slot.is_none() && rt.in_flight_gen.is_none() {
        *planner_slot = Some(planner);
    }
    if stale {
        return Err("plan cancelled by concurrent reset or restore".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_api::ScoredBox;
    use folo_data::{Letterbox, LetterboxOptions};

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

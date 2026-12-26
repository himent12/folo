//! Shared deterministic test helpers, NaN-safe assertions, and composable `OmniEntry` wrapper
//! used across `folo-bench`'s integration test binaries.

#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::fmt::Debug;
use std::rc::Rc;

use folo_bench::omni::{OmniBenchError, OmniEntry, OmniStepOut, Result as OmniResult};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::Action;
use folo_vision::{Detection, TrackedDetection};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Runs `f` inside a dedicated rayon thread pool of `threads` threads.
pub fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Runs `f` with 1 rayon thread and verifies bit-identical equality across every count in `threads`,
/// returning the 1-thread result.
#[track_caller]
pub fn assert_thread_deterministic<T: PartialEq + Debug + Send>(
    threads: &[usize],
    f: &(dyn Fn() -> T + Sync),
) -> T {
    let first = in_pool(1, f);
    for &t in threads {
        assert_eq!(in_pool(t, f), first, "result differed with {t} rayon threads");
    }
    first
}

/// Verifies JSON serialize -> deserialize round-trip equality and returns the round-tripped value.
#[track_caller]
pub fn assert_json_roundtrip<T: Serialize + DeserializeOwned + PartialEq + Debug>(val: &T) -> T {
    let back: T = serde_json::from_str(&serde_json::to_string(val).unwrap()).unwrap();
    assert_eq!(&back, val, "JSON round-trip mismatch");
    back
}

/// NaN-safe approximate `f64` equality assertion (`|a - b| < tol`).
#[track_caller]
pub fn assert_close_f64(a: f64, b: f64, tol: f64, ctx: &str) {
    assert!(a.is_finite() && b.is_finite() && (a - b).abs() < tol, "{ctx}: {a} vs {b} (tol={tol})");
}

/// Asserts that an `omni::Result` failed with [`OmniBenchError::Config`].
#[track_caller]
pub fn assert_omni_config_err<T>(res: OmniResult<T>, ctx: &str) {
    assert!(
        matches!(res, Err(OmniBenchError::Config(_))),
        "{ctx}: expected Config error, got {:?}",
        res.err()
    );
}

/// Asserts that an `omni::Result` failed with [`OmniBenchError::Entry`].
#[track_caller]
pub fn assert_omni_entry_err<T>(res: OmniResult<T>, ctx: &str) {
    assert!(matches!(res, Err(OmniBenchError::Entry(_))), "{ctx}: expected Entry error, got {:?}", res.err());
}

/// Stable 64-bit FNV-1a digest over raw bytes.
pub fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
}

type Hook<F> = Option<Rc<RefCell<F>>>;
type DetectFn = dyn FnMut(&mut dyn OmniEntry, &Image) -> OmniResult<(Vec<Detection>, f64)>;
type ResetFn = dyn FnMut(&mut dyn OmniEntry, &WorldRolloutContext) -> OmniResult<()>;
type ObserveFn = dyn FnMut(&mut dyn OmniEntry, &Image, Option<&Action>) -> OmniResult<Vec<Detection>>;
type ObserveTrackedFn =
    dyn FnMut(&mut dyn OmniEntry, &Image, Option<&Action>) -> OmniResult<Option<Vec<TrackedDetection>>>;
type RolloutFn = dyn FnMut(&mut dyn OmniEntry, &Action) -> OmniResult<OmniStepOut>;
type AutoRolloutFn = dyn FnMut(&mut dyn OmniEntry) -> OmniResult<Option<OmniStepOut>>;
type PlanFn = dyn FnMut(&mut dyn OmniEntry, &WorldRolloutContext, &str) -> OmniResult<Option<(Action, f64)>>;

#[derive(Clone, Default)]
struct WrapOpts {
    name: Option<String>,
    detect_ms: Option<f64>,
    step_ms: Option<f64>,
    supports_passive: Option<bool>,
    last_unc: Option<Rc<Cell<Option<f64>>>>,
    on_detect: Hook<DetectFn>,
    on_reset: Hook<ResetFn>,
    on_reset_passive: Hook<ResetFn>,
    on_observe: Hook<ObserveFn>,
    on_observe_tracked: Hook<ObserveTrackedFn>,
    on_rollout: Hook<RolloutFn>,
    on_auto_rollout: Hook<AutoRolloutFn>,
    on_plan: Hook<PlanFn>,
}

/// Composable test wrapper around any [`OmniEntry`] allowing selective overrides without repeating
/// full trait boilerplate across test cases. Callbacks are reference-counted so `fork()` preserves them.
pub struct WrapOmni {
    pub inner: Box<dyn OmniEntry>,
    allow_fork: bool,
    opts: WrapOpts,
}

macro_rules! hook_setter {
    ($fn_name:ident, $field:ident, ($($arg:ty),*) -> $ret:ty) => {
        pub fn $fn_name(mut self, f: impl FnMut(&mut dyn OmniEntry, $($arg),*) -> $ret + 'static) -> Self {
            self.opts.$field = Some(Rc::new(RefCell::new(f)));
            self
        }
    };
}

impl WrapOmni {
    pub fn new(inner: impl OmniEntry + 'static) -> Self {
        Self { inner: Box::new(inner), allow_fork: true, opts: WrapOpts::default() }
    }
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.opts.name = Some(name.into());
        self
    }
    pub fn with_detect_ms(mut self, ms: f64) -> Self {
        self.opts.detect_ms = Some(ms);
        self
    }
    pub fn with_step_ms(mut self, ms: f64) -> Self {
        self.opts.step_ms = Some(ms);
        self
    }
    pub fn with_supports_passive(mut self, v: bool) -> Self {
        self.opts.supports_passive = Some(v);
        self
    }
    pub fn without_fork(mut self) -> Self {
        self.allow_fork = false;
        self
    }
    pub fn with_uncertainty(mut self, cell: Rc<Cell<Option<f64>>>) -> Self {
        self.opts.last_unc = Some(cell);
        self
    }
    hook_setter!(on_detect, on_detect, (&Image) -> OmniResult<(Vec<Detection>, f64)>);
    hook_setter!(on_reset, on_reset, (&WorldRolloutContext) -> OmniResult<()>);
    hook_setter!(on_reset_passive, on_reset_passive, (&WorldRolloutContext) -> OmniResult<()>);
    hook_setter!(on_observe, on_observe, (&Image, Option<&Action>) -> OmniResult<Vec<Detection>>);
    hook_setter!(
        on_observe_tracked,
        on_observe_tracked,
        (&Image, Option<&Action>) -> OmniResult<Option<Vec<TrackedDetection>>>
    );
    hook_setter!(on_rollout, on_rollout, (&Action) -> OmniResult<OmniStepOut>);
    hook_setter!(on_auto_rollout, on_auto_rollout, () -> OmniResult<Option<OmniStepOut>>);
    hook_setter!(on_plan, on_plan, (&WorldRolloutContext, &str) -> OmniResult<Option<(Action, f64)>>);
}

impl OmniEntry for WrapOmni {
    fn name(&self) -> &str {
        self.opts.name.as_deref().unwrap_or_else(|| self.inner.name())
    }
    fn detect_static(&mut self, frame: &Image) -> OmniResult<(Vec<Detection>, f64)> {
        let (dets, ms) = match &self.opts.on_detect {
            Some(f) => (f.borrow_mut())(self.inner.as_mut(), frame)?,
            None => self.inner.detect_static(frame)?,
        };
        Ok((dets, self.opts.detect_ms.unwrap_or(ms)))
    }
    fn reset(&mut self, ctx: &WorldRolloutContext) -> OmniResult<()> {
        match &self.opts.on_reset {
            Some(f) => (f.borrow_mut())(self.inner.as_mut(), ctx),
            None => self.inner.reset(ctx),
        }
    }
    fn reset_passive(&mut self, ctx: &WorldRolloutContext) -> OmniResult<()> {
        if let Some(f) = &self.opts.on_reset_passive {
            return (f.borrow_mut())(self.inner.as_mut(), ctx);
        }
        let mut passive = ctx.clone();
        passive.context_actions.clear();
        passive.prefix_actions.clear();
        self.reset(&passive)
    }
    fn supports_passive_stress(&self) -> bool {
        self.opts.supports_passive.unwrap_or_else(|| self.inner.supports_passive_stress())
    }
    fn step_observe(&mut self, frame: &Image, prev: Option<&Action>) -> OmniResult<Vec<Detection>> {
        match &self.opts.on_observe {
            Some(f) => (f.borrow_mut())(self.inner.as_mut(), frame, prev),
            None => self.inner.step_observe(frame, prev),
        }
    }
    fn step_observe_tracked(
        &mut self,
        frame: &Image,
        prev: Option<&Action>,
    ) -> OmniResult<Option<Vec<TrackedDetection>>> {
        match &self.opts.on_observe_tracked {
            Some(f) => (f.borrow_mut())(self.inner.as_mut(), frame, prev),
            None => self.inner.step_observe_tracked(frame, prev),
        }
    }
    fn step_rollout(&mut self, action: &Action) -> OmniResult<OmniStepOut> {
        let mut out = match &self.opts.on_rollout {
            Some(f) => (f.borrow_mut())(self.inner.as_mut(), action)?,
            None => self.inner.step_rollout(action)?,
        };
        if let Some(ms) = self.opts.step_ms {
            out.step_ms = ms;
        }
        Ok(out)
    }
    fn step_rollout_autonomous(&mut self) -> OmniResult<Option<OmniStepOut>> {
        match &self.opts.on_auto_rollout {
            Some(f) => (f.borrow_mut())(self.inner.as_mut()),
            None => self.inner.step_rollout_autonomous(),
        }
    }
    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.allow_fork.then(|| self.inner.fork()).flatten().map(|inner| {
            Box::new(Self { inner, allow_fork: true, opts: self.opts.clone() }) as Box<dyn OmniEntry>
        })
    }
    fn plan_action(
        &mut self,
        ctx: &WorldRolloutContext,
        env_name: &str,
    ) -> OmniResult<Option<(Action, f64)>> {
        match &self.opts.on_plan {
            Some(f) => (f.borrow_mut())(self.inner.as_mut(), ctx, env_name),
            None => self.inner.plan_action(ctx, env_name),
        }
    }
    fn last_uncertainty(&self) -> Option<f64> {
        self.opts.last_unc.as_ref().map_or_else(|| self.inner.last_uncertainty(), |c| c.get())
    }
}

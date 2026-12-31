//! Parallel background kernel precompilation ([`GpuContext::precompile`]) from recorded kernel lists.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports, unused_variables))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

use super::{GpuContext, Inner};
use crate::error::Result;
use crate::kernel_list::{self, Recording};
use crate::kernels::bounds::precompilable;
use crate::lock_unpoison;
use crate::pipeline::{Kernel, KernelDef, KernelKey};

const MAX_RECORDINGS: usize = 16;

#[derive(Default)]
pub(crate) struct Precompile {
    slots: Mutex<HashMap<KernelKey, Arc<Slot>>>,
    recordings: Mutex<Vec<Arc<Recording>>>,
    generation: AtomicU64,
    taken: AtomicU64,
}

impl Drop for Precompile {
    fn drop(&mut self) {
        let recs = self.recordings.get_mut().unwrap_or_else(|e| e.into_inner());
        for r in recs.drain(..) {
            r.retire();
        }
    }
}

#[derive(Default)]
struct Slot {
    state: Mutex<SlotState>,
    done: Condvar,
    #[cfg(test)]
    waiters: AtomicUsize,
}

#[derive(Default)]
enum SlotState {
    #[default]
    Queued,
    Running,
    Claimed,
    Done(Option<Arc<Kernel>>),
}

impl Slot {
    fn start(&self) -> bool {
        let mut s = lock_unpoison(&self.state);
        if matches!(*s, SlotState::Queued) {
            *s = SlotState::Running;
            true
        } else {
            false
        }
    }

    fn finish(&self, k: Option<Arc<Kernel>>) {
        *lock_unpoison(&self.state) = SlotState::Done(k);
        self.done.notify_all();
    }

    fn take(&self) -> (Option<Arc<Kernel>>, bool) {
        let mut s = lock_unpoison(&self.state);
        let mut waited = false;
        loop {
            match &*s {
                SlotState::Queued => {
                    *s = SlotState::Claimed;
                    drop(s);
                    self.done.notify_all();
                    return (None, false);
                }
                SlotState::Running => {
                    waited = true;
                    s = self.wait(s);
                }
                SlotState::Claimed => return (None, waited),
                SlotState::Done(k) => return (k.clone(), waited),
            }
        }
    }

    fn wait_settled(&self) {
        let mut s = lock_unpoison(&self.state);
        while matches!(*s, SlotState::Queued | SlotState::Running) {
            s = self.wait(s);
        }
    }

    fn wait<'a>(&self, s: MutexGuard<'a, SlotState>) -> MutexGuard<'a, SlotState> {
        #[cfg(test)]
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let s = self.done.wait(s).unwrap_or_else(|p| p.into_inner());
        #[cfg(test)]
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        s
    }

    fn is_done(&self) -> bool {
        matches!(*lock_unpoison(&self.state), SlotState::Done(_))
    }
}

impl GpuContext {
    /// Starts recording kernels for `(kind, shape)` and compiles previously recorded kernels on worker threads
    /// (native only; requires [`crate::set_pipeline_cache_dir`]). Returns how many kernels were queued.
    pub fn precompile(&self, kind: &str, shape: &str) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (kind, shape);
            0
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.precompile_native(kind, shape)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn precompile_native(&self, kind: &str, shape: &str) -> usize {
        let Some(dir) = self.inner.cache_dir.as_deref() else { return 0 };
        let info = self.inner.adapter.get_info();
        let tag = format!("{kind} | {shape}");
        let path = kernel_list::path_for(dir, &info, kind, shape);
        let identity = kernel_list::identity_for(&info, kind);
        let p = &self.inner.precompile;
        let list = {
            let mut recs = lock_unpoison(&p.recordings);
            if let Some(i) = recs.iter().position(|r| r.tag == tag) {
                let r = recs.remove(i);
                recs.push(r);
                return 0;
            }
            let own = kernel_list::read(&path, &identity);
            recs.push(Recording::open(&tag, path.clone(), identity.clone(), &own));
            p.generation.fetch_add(1, Ordering::Relaxed);
            let over = recs.len().saturating_sub(MAX_RECORDINGS);
            for r in recs.drain(..over) {
                r.retire();
            }
            if own.is_empty() {
                kernel_list::neighbours(dir, &info, kind, &path)
                    .iter()
                    .map(|n| kernel_list::read(n, &identity))
                    .find(|l| !l.is_empty())
                    .unwrap_or_default()
            } else {
                own
            }
        };
        let jobs: Vec<Job> = {
            let compiled = self.inner.kernels.read().expect("kernel lock");
            let mut slots = lock_unpoison(&p.slots);
            let mut jobs = Vec::new();
            for k in list {
                if !self.can_build(&k) || compiled.contains_key(&k) || slots.contains_key(&k) {
                    continue;
                }
                let Some(def) = crate::kernels::find_def(k.name, &k.spec) else { continue };
                if !precompilable(def.name, &k.spec) {
                    continue;
                }
                let slot = Arc::new(Slot::default());
                slots.insert(k.clone(), slot.clone());
                jobs.push((k, def, slot));
            }
            jobs
        };
        let n = jobs.len();
        if n > 0 {
            spawn_workers(Arc::downgrade(&self.inner), Arc::new(jobs));
        }
        n
    }

    fn can_build(&self, key: &KernelKey) -> bool {
        (!key.spec.is_f16() || self.inner.caps.shader_f16)
            && (!key.spec.is_coop() || self.inner.experimental)
            && (!key.spec.is_subgroups()
                || (self.inner.caps.subgroups && self.inner.caps.subgroup_size == (32, 32)))
    }

    pub(super) fn first_use(&self, def: &'static KernelDef, key: KernelKey) -> Result<Arc<Kernel>> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = crate::pipeline::trace::start();
        let slot = lock_unpoison(&self.inner.precompile.slots).remove(&key);
        let (ready, waited) = match slot.map(|s| s.take()) {
            Some((Some(k), w)) if k.storage == def.storage => (Some(k), w),
            Some((_, w)) => (None, w),
            None => (None, false),
        };
        let precompiled = ready.is_some();
        if precompiled {
            self.inner.precompile.taken.fetch_add(1, Ordering::Relaxed);
        }
        let kernel = match ready {
            Some(k) => k,
            None => Arc::new(compile_cached(&self.inner, def, &key.spec)?),
        };
        let kernel =
            self.inner.kernels.write().expect("kernel lock").entry(key.clone()).or_insert(kernel).clone();
        if !self.recorded(&kernel) {
            self.record_use(&key, &kernel);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t0) = t0 {
            use crate::pipeline::trace::FirstUse;
            let how = match (precompiled, waited) {
                (true, false) => FirstUse::Ready,
                (true, true) => FirstUse::Waited,
                (false, _) => FirstUse::Compiled,
            };
            crate::pipeline::trace::first_use(t0, how);
        }
        Ok(kernel)
    }

    #[inline]
    pub(super) fn recorded(&self, kernel: &Kernel) -> bool {
        kernel.recorded.load(Ordering::Relaxed) == self.inner.precompile.generation.load(Ordering::Relaxed)
    }

    pub(super) fn record_use(&self, key: &KernelKey, kernel: &Kernel) {
        let p = &self.inner.precompile;
        let recs = lock_unpoison(&p.recordings);
        for r in recs.iter() {
            r.used(key);
        }
        kernel.recorded.store(p.generation.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub(super) fn drop_finished_precompiles(&self) {
        lock_unpoison(&self.inner.precompile.slots).retain(|_, s| !s.is_done());
    }

    fn find_recording(&self, kind: &str, shape: &str) -> Option<Arc<Recording>> {
        let tag = format!("{kind} | {shape}");
        lock_unpoison(&self.inner.precompile.recordings).iter().find(|r| r.tag == tag).cloned()
    }

    #[cfg(test)]
    pub(crate) fn recorded_kernels(&self, kind: &str, shape: &str) -> Vec<&'static str> {
        self.find_recording(kind, shape).map_or_else(Vec::new, |r| r.keys().iter().map(|k| k.name).collect())
    }

    #[cfg(test)]
    pub(crate) fn precompile_slots(&self) -> usize {
        lock_unpoison(&self.inner.precompile.slots).len()
    }

    /// List file for `(kind, shape)` once [`GpuContext::precompile`] started one (tests).
    #[doc(hidden)]
    pub fn kernel_list_file(&self, kind: &str, shape: &str) -> Option<std::path::PathBuf> {
        self.find_recording(kind, shape).map(|r| r.path().to_path_buf())
    }

    /// Waits for all queued precompile worker slots to settle (tests).
    #[doc(hidden)]
    pub fn precompile_wait(&self) {
        let slots: Vec<_> = lock_unpoison(&self.inner.precompile.slots).values().cloned().collect();
        for slot in slots {
            slot.wait_settled();
        }
    }

    /// Precompile threads of every context that nothing has waited for, finished ones included (tests).
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn precompile_workers() -> usize {
        lock_unpoison(&WORKERS).len()
    }

    /// Number of first uses satisfied by a precompiled pipeline (tests).
    #[doc(hidden)]
    pub fn precompiled_taken(&self) -> u64 {
        self.inner.precompile.taken.load(Ordering::Relaxed)
    }

    /// Writes dirty recordings to disk now (tests).
    #[doc(hidden)]
    pub fn save_kernel_lists(&self) {
        let recs = lock_unpoison(&self.inner.precompile.recordings).clone();
        for r in recs {
            r.save();
        }
    }

    /// Kernels compiled in this context that are missing from the precompile registry or bounds (tests).
    #[doc(hidden)]
    pub fn kernels_without_registry(&self) -> Vec<String> {
        let map = self.inner.kernels.read().expect("kernel lock");
        let mut out: Vec<String> = map
            .iter()
            .filter(|(k, kernel)| {
                crate::kernels::find_def(k.name, &k.spec).is_none_or(|d| {
                    d.name != k.name || d.storage != kernel.storage || !precompilable(d.name, &k.spec)
                })
            })
            .map(|(k, _)| k.name.to_string())
            .collect();
        out.sort();
        out.dedup();
        out
    }
}

/// Environment variable setting precompile worker count (`FOLO_GPU_PRECOMPILE_THREADS=8`).
pub const ENV_PRECOMPILE_THREADS: &str = "FOLO_GPU_PRECOMPILE_THREADS";
/// Maximum default precompile worker threads.
pub const DEFAULT_MAX_PRECOMPILE_THREADS: usize = 12;

#[cfg(not(target_arch = "wasm32"))]
fn worker_count() -> usize {
    super::env_parse::<usize>(ENV_PRECOMPILE_THREADS)
        .unwrap_or_else(|| {
            let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
            (cores / 2).min(DEFAULT_MAX_PRECOMPILE_THREADS)
        })
        .max(1)
}

type Job = (KernelKey, &'static KernelDef, Arc<Slot>);

/// A thread of [`spawn_workers`] and the kernels it shares with the others, which end with the last of them.
#[cfg(not(target_arch = "wasm32"))]
struct Worker {
    jobs: Weak<Vec<Job>>,
    thread: std::thread::JoinHandle<()>,
}

/// The workers of every context.
#[cfg(not(target_arch = "wasm32"))]
static WORKERS: Mutex<Vec<Worker>> = Mutex::new(Vec::new());

/// Held while workers are stopped, so that another caller waits for them too.
#[cfg(not(target_arch = "wasm32"))]
static STOPPING: Mutex<()> = Mutex::new(());

/// Gives up the kernels no worker has started and waits for those being compiled. Called before the process exits:
/// the driver frees its state then, and a worker still compiling crashes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn stop_workers() {
    stop(&STOPPING, &WORKERS);
}

#[cfg(not(target_arch = "wasm32"))]
fn stop(stopping: &Mutex<()>, workers: &Mutex<Vec<Worker>>) {
    let _stopping = lock_unpoison(stopping);
    let workers = std::mem::take(&mut *lock_unpoison(workers));
    for jobs in workers.iter().filter_map(|w| w.jobs.upgrade()) {
        abort_slots(&jobs);
    }
    for w in workers {
        // A worker catches the panics of its compilations.
        let _ = w.thread.join();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn abort_slots(jobs: &[Job]) {
    for (_, _, s) in jobs {
        if s.start() {
            s.finish(None);
        }
    }
}

fn compile_cached(inner: &Inner, def: &'static KernelDef, spec: &crate::pipeline::Spec) -> Result<Kernel> {
    let disk = inner.pipeline_cache.as_deref();
    let k = Kernel::compile(&inner.device, def, spec, disk.map(|d| &d.cache))?;
    if let Some(d) = disk {
        d.compiled();
    }
    Ok(k)
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_workers(inner: Weak<Inner>, jobs: Arc<Vec<Job>>) {
    let threads = worker_count().min(jobs.len());
    let mut workers = lock_unpoison(&WORKERS);
    workers.retain(|w| !w.thread.is_finished());
    let next = Arc::new(AtomicUsize::new(0));
    for i in 0..threads {
        let (inner, jobs2, next) = (inner.clone(), jobs.clone(), next.clone());
        let work = move || loop {
            let j = next.fetch_add(1, Ordering::Relaxed);
            let Some((key, def, slot)) = jobs2.get(j) else { return };
            if !slot.start() {
                continue;
            }
            let Some(inner) = inner.upgrade() else {
                slot.finish(None);
                abort_slots(&jobs2[j + 1..]);
                return;
            };
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_cached(&inner, def, &key.spec)
            }));
            slot.finish(built.ok().and_then(Result::ok).map(Arc::new));
        };
        match std::thread::Builder::new().name(format!("folo-gpu-precompile-{i}")).spawn(work) {
            Ok(thread) => workers.push(Worker { jobs: Arc::downgrade(&jobs), thread }),
            Err(_) if i == 0 => {
                abort_slots(&jobs);
                return;
            }
            Err(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn parked<T: Send + 'static>(
        slot: &Arc<Slot>,
        f: impl FnOnce(&Slot) -> T + Send + 'static,
        wake: impl FnOnce(&Slot),
    ) -> T {
        let (tx, rx) = mpsc::channel();
        let s = slot.clone();
        let t = std::thread::spawn(move || tx.send(f(&s)).unwrap());
        while slot.waiters.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        wake(slot);
        let got = rx.recv_timeout(Duration::from_secs(30)).expect("the waiting thread was woken");
        t.join().unwrap();
        got
    }

    #[test]
    fn a_taker_waits_for_the_running_worker() {
        let slot = Arc::new(Slot::default());
        assert!(slot.start(), "a worker starts a queued slot");
        let (k, waited) = parked(&slot, Slot::take, |s| s.finish(None));
        assert!(k.is_none() && waited, "the worker's (failed) result, after waiting");
        assert!(!slot.start(), "a finished slot does not start again");
    }

    #[test]
    fn a_claim_wakes_precompile_wait() {
        let slot = Arc::new(Slot::default());
        parked(&slot, Slot::wait_settled, |s| assert!(!s.take().1, "claimed without waiting"));
        assert!(!slot.start(), "no worker compiles a claimed slot");
        assert!(matches!(slot.take(), (None, false)), "a claimed slot stays the claimer's");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn stopping_waits_for_the_running_kernel_and_gives_up_the_rest() {
        let spec = crate::pipeline::Spec::default();
        let def = crate::kernels::find_def("gemm", &spec).expect("a kernel");
        let job = || (KernelKey { name: def.name, spec: spec.clone() }, def, Arc::new(Slot::default()));
        let jobs = Arc::new(vec![job(), job()]);
        assert!(jobs[0].2.start(), "the worker compiles the first kernel");
        let (compiling, compiled) = mpsc::channel::<()>();
        let shared = jobs.clone();
        let thread = std::thread::spawn(move || {
            let _ = compiled.recv();
            shared[0].2.finish(None);
        });
        let workers = Mutex::new(vec![Worker { jobs: Arc::downgrade(&jobs), thread }]);
        let stopping = Mutex::new(());
        std::thread::scope(|s| {
            let stop_and_check = || {
                stop(&stopping, &workers);
                assert!(jobs[0].2.is_done(), "stopping waited for the running kernel");
            };
            s.spawn(stop_and_check);
            jobs[1].2.wait_settled();
            assert!(stopping.try_lock().is_err(), "another caller has to wait");
            s.spawn(stop_and_check);
            drop(compiling);
        });
        assert!(!jobs[1].2.start(), "no worker starts the other one");
    }

    #[test]
    fn precompile_wait_waits_for_the_worker() {
        let slot = Arc::new(Slot::default());
        assert!(slot.start());
        parked(&slot, Slot::wait_settled, |s| s.finish(None));
        assert!(slot.is_done());
    }
}

//! Persistent worker + collator thread pool reused across epochs of a [`super::DataLoader`].
//!
//! Keeping OS threads alive across epochs eliminates per-epoch thread spawn/join latency and retains
//! each worker's warm `buffers::pooled` TLS image/scratch pools across epochs without OS page
//! zero-fault storms. Every [`super::EpochIter`] checks out the loader's pool for the duration of an
//! epoch, synchronises all threads to an idle barrier on drop, and returns the pool to the loader;
//! dropping the [`super::DataLoader`] shuts down and joins every thread, releasing all TLS buffers.

use super::gate::Gate;
use super::{Batch, DoneSample, Shared, finish_batch, run_ring_collator_with_hook};
use crate::augment::TrainTransform;
use crate::buffers;
use crate::error::Result;
use crate::par;
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type SampleItem = (usize, Result<DoneSample>);
type CollatorIo = (Receiver<SampleItem>, Sender<Result<Batch>>);

#[cfg(test)]
pub(super) static INJECT_WORKER_PANIC_POS: AtomicUsize = AtomicUsize::new(usize::MAX);

struct EpochJob {
    shared: Arc<Shared>,
    transform: TrainTransform,
    order: Arc<Vec<usize>>,
    epoch: u32,
    num_batches: usize,
    offset: usize,
    total: usize,
    window: usize,
    gate: Arc<Gate>,
    worker_txs: Mutex<Vec<Sender<SampleItem>>>,
    collator_io: Mutex<Option<CollatorIo>>,
}

struct PoolState {
    generation: u64,
    active_job: Option<Arc<EpochJob>>,
    active_threads: usize,
    shutdown: bool,
    poisoned: bool,
}

struct PoolControl {
    mu: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

impl PoolControl {
    fn new() -> Self {
        PoolControl {
            mu: Mutex::new(PoolState {
                generation: 0,
                active_job: None,
                active_threads: 0,
                shutdown: false,
                poisoned: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        }
    }

    /// Blocks until a new generation `> *seen_gen` arrives or shutdown is requested.
    fn wait_for_job(&self, seen_gen: &mut u64) -> Option<Arc<EpochJob>> {
        let mut st = self.mu.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if st.generation > *seen_gen {
                *seen_gen = st.generation;
                return st.active_job.clone();
            }
            if st.shutdown {
                return None;
            }
            st = self.work_cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn mark_thread_done(&self, panicking: bool) {
        let mut st = self.mu.lock().unwrap_or_else(|p| p.into_inner());
        if panicking {
            st.poisoned = true;
        }
        st.active_threads = st.active_threads.saturating_sub(1);
        if st.active_threads == 0 {
            self.done_cv.notify_all();
        }
    }
}

/// Owns a thread's `Arc<EpochJob>` for one epoch execution and guarantees:
/// 1. On unexpected unwind, `job.gate.shutdown()` wakes any parked peer workers so the collator and
///    consumer never deadlock.
/// 2. `Arc<EpochJob>` (and thus its `Arc<Shared>`) is dropped strictly BEFORE `mark_thread_done`
///    decrements `active_threads` (while `PoolState::active_job` and `EpochIter` still hold strong
///    references), so a pool thread can never drop the final `Arc<Shared>` and self-join `WorkerPool`.
struct JobGuard<'a> {
    ctrl: &'a PoolControl,
    job: Option<Arc<EpochJob>>,
}

impl<'a> JobGuard<'a> {
    fn new(ctrl: &'a PoolControl, job: Arc<EpochJob>) -> Self {
        JobGuard { ctrl, job: Some(job) }
    }

    fn job(&self) -> &EpochJob {
        self.job.as_ref().expect("EpochJob present while JobGuard is live")
    }
}

impl Drop for JobGuard<'_> {
    fn drop(&mut self) {
        let panicking = std::thread::panicking();
        if let Some(job) = self.job.take() {
            if panicking {
                job.gate.shutdown();
            }
            drop(job);
        }
        self.ctrl.mark_thread_done(panicking);
    }
}

pub(super) struct WorkerPool {
    num_workers: usize,
    ctrl: Arc<PoolControl>,
    threads: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    pub(super) fn new(num_workers: usize) -> Self {
        debug_assert!(num_workers >= 1);
        let ctrl = Arc::new(PoolControl::new());
        // Construct the RAII `WorkerPool` before spawning so any partial-spawn failure cleanly shuts
        // down and joins already-created threads via `WorkerPool::drop`.
        let mut pool =
            WorkerPool { num_workers, ctrl: ctrl.clone(), threads: Vec::with_capacity(num_workers + 1) };
        for w in 0..num_workers {
            let ctrl = ctrl.clone();
            let handle = std::thread::Builder::new()
                .name(format!("folo-data-{w}"))
                .spawn(move || {
                    buffers::pooled(|| {
                        par::serial(|| {
                            let mut seen_gen = 0u64;
                            while let Some(job) = ctrl.wait_for_job(&mut seen_gen) {
                                let guard = JobGuard::new(&ctrl, job);
                                let job = guard.job();
                                let Some(tx) = job.worker_txs.lock().unwrap_or_else(|p| p.into_inner()).pop()
                                else {
                                    continue;
                                };
                                while let Some((pos, slot)) = job.gate.claim() {
                                    #[cfg(test)]
                                    if pos == INJECT_WORKER_PANIC_POS.load(Ordering::Acquire)
                                        && INJECT_WORKER_PANIC_POS
                                            .compare_exchange(
                                                pos,
                                                usize::MAX,
                                                Ordering::AcqRel,
                                                Ordering::Relaxed,
                                            )
                                            .is_ok()
                                    {
                                        panic!("injected worker unwind after claim at pos {pos}");
                                    }
                                    let out = if let Some(mut slot) = slot {
                                        job.shared
                                            .produce_into(
                                                &job.transform,
                                                slot.size(),
                                                job.epoch,
                                                job.offset + pos,
                                                job.order[pos],
                                                &mut slot.planar_dst(),
                                            )
                                            .map(|meta| DoneSample { meta, slot })
                                    } else {
                                        job.shared.produce_by_image(job.order[pos])
                                    };
                                    if tx.send((pos, out)).is_err() {
                                        break;
                                    }
                                }
                                // Drop `tx` before `guard` so the collator observes EOF before `active_threads` drops.
                                drop(tx);
                            }
                        })
                    })
                })
                .expect("failed to spawn a data loader thread");
            pool.threads.push(handle);
        }
        let collator = {
            let ctrl = ctrl.clone();
            std::thread::Builder::new()
                .name("folo-data-collate".into())
                .spawn(move || {
                    buffers::pooled(|| {
                        let mut seen_gen = 0u64;
                        while let Some(job) = ctrl.wait_for_job(&mut seen_gen) {
                            let guard = JobGuard::new(&ctrl, job);
                            let job = guard.job();
                            let Some((sample_rx, batch_tx)) =
                                job.collator_io.lock().unwrap_or_else(|p| p.into_inner()).take()
                            else {
                                continue;
                            };
                            run_ring_collator_with_hook(
                                job.num_batches,
                                job.shared.cfg.batch_size,
                                job.total,
                                job.window,
                                sample_rx,
                                batch_tx,
                                |b| job.gate.clear_batch(b),
                                |hi| job.gate.advance(hi),
                                finish_batch,
                            );
                        }
                    })
                })
                .expect("failed to spawn the data loader collator")
        };
        pool.threads.push(collator);
        pool
    }

    pub(super) fn is_healthy(&self) -> bool {
        !self.ctrl.mu.lock().unwrap_or_else(|p| p.into_inner()).poisoned
    }

    /// Dispatches a new epoch onto the persistent worker + collator threads.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_epoch(
        &mut self,
        shared: Arc<Shared>,
        transform: TrainTransform,
        order: Arc<Vec<usize>>,
        epoch: u32,
        num_batches: usize,
        offset: usize,
    ) -> (Receiver<Result<Batch>>, Arc<Gate>) {
        let cfg = &shared.cfg;
        let total = order.len();
        let window = cfg
            .batch_size
            .saturating_mul(cfg.prefetch_batches.saturating_add(1))
            .saturating_add(cfg.workers)
            .min(total.max(1))
            .max(1);
        let gate = Arc::new(Gate::new(shared.clone(), total, window, offset, epoch));
        let (sample_tx, sample_rx) = unbounded::<(usize, Result<DoneSample>)>();
        let worker_txs: Vec<_> = (0..self.num_workers).map(|_| sample_tx.clone()).collect();
        drop(sample_tx);
        let (batch_tx, batch_rx) = bounded::<Result<Batch>>(cfg.prefetch_batches.max(1));
        let job = Arc::new(EpochJob {
            shared,
            transform,
            order,
            epoch,
            num_batches,
            offset,
            total,
            window,
            gate: gate.clone(),
            worker_txs: Mutex::new(worker_txs),
            collator_io: Mutex::new(Some((sample_rx, batch_tx))),
        });
        {
            let mut st = self.ctrl.mu.lock().unwrap_or_else(|p| p.into_inner());
            debug_assert_eq!(st.active_threads, 0, "previous epoch must finish before starting a new one");
            st.active_job = Some(job);
            st.active_threads = self.num_workers + 1;
            st.generation += 1;
        }
        self.ctrl.work_cv.notify_all();
        (batch_rx, gate)
    }

    /// Waits until all worker threads and the collator have exited the current epoch and parked.
    pub(super) fn finish_epoch(&mut self, gate: &Gate) {
        gate.shutdown();
        let mut st = self.ctrl.mu.lock().unwrap_or_else(|p| p.into_inner());
        while st.active_threads > 0 {
            st = self.ctrl.done_cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        st.active_job = None;
        drop(st);
        gate.clear_all();
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.ctrl.mu.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(job) = &st.active_job {
                job.gate.shutdown();
            }
            st.shutdown = true;
        }
        self.ctrl.work_cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

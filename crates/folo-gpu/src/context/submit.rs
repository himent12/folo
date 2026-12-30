//! Ordered hand-off of full command batches to submission threads (native only).
//!
//! wgpu records a compute pass as a list and encodes it in `CommandEncoder::finish()`, so nearly all of a dispatch's
//! wgpu cost (validation, barriers, driver calls) lands on whoever closes the batch. When a batch fills up while the
//! caller still has work to encode, [`GpuContext::submit_behind`] queues it here and the caller goes on.
//!
//! A job has two stages. Finishing its encoder needs no order, so several threads do it at once. Submitting is
//! strictly first in, first out, one job at a time. Every other path to the queue (`flush`, `sync`, readbacks, writes,
//! [`GpuContext::queue`]) calls [`GpuContext::drain_submits`] first. A thread that drains advances the jobs itself, so
//! it never depends on a submission thread being scheduled.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use super::batch::LockedBatch;
use super::memory::recycle_staging;
use super::wait::{DeviceLoss, device_use, panic_message};
use super::{GpuContext, StagingFree};
use crate::lock_unpoison;

/// Submission threads of a context, on a machine with a core for each besides the caller's.
const THREADS: usize = 2;
/// Batches that may wait. A caller that is further ahead helps with them first.
const MAX_QUEUED: usize = 8;
/// How long a drain polls for other threads (each at most one batch from done) before it blocks.
const DRAIN_SPIN: Duration = Duration::from_micros(300);

enum Commands {
    Open(wgpu::CommandEncoder),
    /// A thread is finishing the encoder.
    Encoding,
    /// Ready to submit. `None` when there is nothing to submit: only staging buffers, or the device was lost.
    Finished(Option<wgpu::CommandBuffer>),
}

/// One closed batch, or only staging buffers to map again once the batches before it are submitted.
struct Job {
    commands: Commands,
    /// Parameter blocks of the batch, written just before it is submitted.
    uniforms: Vec<(wgpu::Buffer, Vec<u8>)>,
    /// `(buffer, generation)` of staging buffers the batch copies from.
    staging: Vec<(wgpu::Buffer, u64)>,
}

/// What a job needs. Holds no [`GpuContext`], so a queued job never keeps a context alive.
struct Target {
    device: wgpu::Device,
    queue: wgpu::Queue,
    lost: Arc<Mutex<DeviceLoss>>,
    staging: Arc<Mutex<StagingFree>>,
}

impl Target {
    /// Runs one stage of a job. Teardown of the device waits for it, and a lost device drops the work.
    fn guarded<R>(&self, stage: impl FnOnce() -> R) -> Option<R> {
        let run = || device_use(&self.device, &self.lost).ok().map(|_use| stage());
        catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|panic| {
            // The batch is gone, so report it to every later call instead of continuing with stale buffers.
            let msg = panic_message(panic, "submitting a batch panicked");
            lock_unpoison(&self.lost).reason.get_or_insert(msg);
            None
        })
    }

    fn submit(&self, commands: Option<wgpu::CommandBuffer>, job: Job) {
        if let Some(commands) = commands {
            for (buf, bytes) in &job.uniforms {
                self.queue.write_buffer(buf, 0, bytes);
            }
            self.queue.submit([commands]);
        }
        for (buf, generation) in job.staging {
            recycle_staging(&self.staging, &self.lost, buf, generation);
        }
    }
}

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Number of the front job. Jobs are numbered from 0 in the order they are queued.
    front: u64,
    /// The thread submitting a job. From a callback of that job, it may submit the next ones.
    submitting: Option<ThreadId>,
    stop: bool,
}

struct Shared {
    target: Target,
    state: Mutex<State>,
    /// Jobs ever queued, and jobs submitted, callbacks included. Both change under `state` and are read without it.
    pushed: AtomicU64,
    finished: AtomicU64,
    /// Wakes the submission threads: a job to advance, or a stop.
    work: Condvar,
    /// Signals waiting callers: a job finished one of its stages.
    done: Condvar,
    /// Tests hold this to keep jobs from being submitted, and stop the threads from taking any.
    #[cfg(test)]
    hold: Mutex<()>,
    #[cfg(test)]
    paused: std::sync::atomic::AtomicBool,
}

impl Shared {
    /// Runs one stage of one job on this thread: submits the oldest job if it is that job's turn, else finishes the
    /// oldest open encoder. Returns whether there was anything to do.
    fn advance<'a>(&'a self, mut s: MutexGuard<'a, State>) -> (MutexGuard<'a, State>, bool) {
        let me = std::thread::current().id();
        let my_turn = s.submitting.is_none_or(|t| t == me);
        if my_turn && matches!(s.jobs.front(), Some(Job { commands: Commands::Finished(_), .. })) {
            let mut job = s.jobs.pop_front().expect("checked");
            let Commands::Finished(commands) = std::mem::replace(&mut job.commands, Commands::Encoding)
            else {
                unreachable!("checked");
            };
            s.front += 1;
            let outer = s.submitting.replace(me);
            drop(s);
            #[cfg(test)]
            let held = outer.is_none().then(|| lock_unpoison(&self.hold));
            self.target.guarded(|| self.target.submit(commands, job));
            #[cfg(test)]
            drop(held);
            s = lock_unpoison(&self.state);
            s.submitting = outer;
            // A callback of this job may have submitted later ones. None of them counts before this one is through,
            // or a drain on another thread would return while the callback still runs.
            if outer.is_none() {
                self.finished.store(s.front, Ordering::Release);
            }
        } else {
            let Some(at) = s.jobs.iter().position(|j| matches!(j.commands, Commands::Open(_))) else {
                return (s, false);
            };
            let Commands::Open(encoder) = std::mem::replace(&mut s.jobs[at].commands, Commands::Encoding)
            else {
                unreachable!("checked");
            };
            let number = s.front + at as u64;
            drop(s);
            let commands = self.target.guarded(|| encoder.finish());
            s = lock_unpoison(&self.state);
            // Still queued: a job is not submitted before it is finished here.
            let at = (number - s.front) as usize;
            s.jobs[at].commands = Commands::Finished(commands);
        }
        self.done.notify_all();
        (s, true)
    }

    /// Jobs queued or running.
    fn pending(&self) -> u64 {
        // `finished` first: it never passes `pushed`.
        let finished = self.finished.load(Ordering::Acquire);
        self.pushed.load(Ordering::Acquire) - finished
    }

    fn serve(&self) {
        let mut s = lock_unpoison(&self.state);
        loop {
            #[cfg(test)]
            while self.paused.load(Ordering::SeqCst) && !s.stop {
                s = self.work.wait(s).unwrap_or_else(|p| p.into_inner());
            }
            let advanced;
            (s, advanced) = self.advance(s);
            if advanced {
                continue;
            }
            // The thread that has the last job also submits it, so an idle one can leave.
            if s.stop {
                return;
            }
            s = self.work.wait(s).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn push(&self, job: Job) {
        let mut s = lock_unpoison(&self.state);
        while s.jobs.len() >= MAX_QUEUED {
            let advanced;
            (s, advanced) = self.advance(s);
            if !advanced {
                s = self.done.wait(s).unwrap_or_else(|p| p.into_inner());
            }
        }
        s.jobs.push_back(job);
        self.pushed.fetch_add(1, Ordering::Release);
        drop(s);
        self.work.notify_one();
    }

    /// Returns once the jobs queued before this call are submitted (jobs other threads add meanwhile may not be).
    fn drain(&self) {
        let last = self.pushed.load(Ordering::Acquire);
        let settled = || self.finished.load(Ordering::Acquire) >= last;
        if settled() {
            return;
        }
        let start = Instant::now();
        let me = std::thread::current().id();
        let mut s = lock_unpoison(&self.state);
        // In a callback of the job this thread is submitting, that job is on the queue and only later ones count.
        while !(settled() || s.submitting == Some(me) && s.front >= last) {
            let advanced;
            (s, advanced) = self.advance(s);
            if advanced {
                continue;
            }
            if start.elapsed() < DRAIN_SPIN {
                drop(s);
                // Look at the counter only: taking the lock each time would hold up the threads that have it to do.
                for _ in 0..200 {
                    if settled() {
                        return;
                    }
                    std::hint::spin_loop();
                }
                s = lock_unpoison(&self.state);
            } else {
                s = self.done.wait(s).unwrap_or_else(|p| p.into_inner());
            }
        }
        // This thread may have encoded a later job that the submission threads, asleep since, were waiting for.
        if !s.jobs.is_empty() {
            self.work.notify_one();
        }
    }
}

/// Submission threads to start: up to [`THREADS`], leaving the caller a logical processor.
fn thread_count() -> usize {
    std::thread::available_parallelism().map_or(0, |n| n.get() - 1).min(THREADS)
}

/// The submission threads of one context. Dropping it submits what is queued and joins them.
pub(super) struct Submitter {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Submitter {
    /// `None` when the machine has no core to spare or refuses the first thread.
    fn spawn(target: Target) -> Option<Self> {
        let shared = Arc::new(Shared {
            target,
            state: Mutex::default(),
            pushed: AtomicU64::new(0),
            finished: AtomicU64::new(0),
            work: Condvar::new(),
            done: Condvar::new(),
            #[cfg(test)]
            hold: Mutex::default(),
            #[cfg(test)]
            paused: Default::default(),
        });
        let threads: Vec<_> = (0..thread_count())
            .map_while(|_| {
                let served = shared.clone();
                std::thread::Builder::new().name("folo-gpu submit".into()).spawn(move || served.serve()).ok()
            })
            .collect();
        (!threads.is_empty()).then_some(Self { shared, threads })
    }
}

impl Drop for Submitter {
    fn drop(&mut self) {
        // Not left to the threads: in a callback on one of them, the others cannot submit and it is not joined.
        self.shared.drain();
        lock_unpoison(&self.shared.state).stop = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            // A callback on a submission thread can drop the last context. That thread exits after it.
            if t.thread().id() != std::thread::current().id() {
                let _ = t.join();
            }
        }
    }
}

impl GpuContext {
    /// Whether full batches go to submission threads. Not on a machine with one logical processor, nor with
    /// profiling, which reads its queries back on every submission.
    pub fn submit_threads(&self) -> bool {
        self.wants_submit_threads()
            && self.inner.submitter.get().map_or_else(|| thread_count() > 0, Option::is_some)
    }

    fn wants_submit_threads(&self) -> bool {
        self.inner.submit_behind.load(Ordering::Relaxed) && !self.profiling()
    }

    /// Turns the submission threads on or off (for A/B runs). Results and submission order are the same either way.
    pub fn set_submit_threads(&self, on: bool) {
        self.inner.submit_behind.store(on, Ordering::Relaxed);
    }

    /// Starts the submission threads. `false` when this context has none, so tests of them have nothing to check.
    #[cfg(test)]
    pub(crate) fn start_submit_threads(&self) -> bool {
        self.submitter().is_some()
    }

    /// Keeps queued batches from being submitted while the guard lives.
    #[cfg(test)]
    pub(crate) fn hold_submits(&self) -> MutexGuard<'_, ()> {
        lock_unpoison(&self.submitter().expect("submission thread").shared.hold)
    }

    /// Leaves queued batches to the calling threads.
    #[cfg(test)]
    pub(crate) fn pause_submit_threads(&self, on: bool) {
        let shared = &self.submitter().expect("submission thread").shared;
        let _s = lock_unpoison(&shared.state);
        shared.paused.store(on, Ordering::SeqCst);
        shared.work.notify_all();
    }

    /// Batches (and staging returns) not yet on the queue.
    #[cfg(test)]
    pub(crate) fn queued_submits(&self) -> u64 {
        self.submitter().expect("submission thread").shared.pending()
    }

    /// Whether a batch is being submitted, and how many encoded ones wait behind it.
    #[cfg(test)]
    pub(crate) fn submit_stages(&self) -> (bool, usize) {
        let s = lock_unpoison(&self.submitter().expect("submission thread").shared.state);
        let encoded = s.jobs.iter().filter(|j| matches!(j.commands, Commands::Finished(_))).count();
        (s.submitting.is_some(), encoded)
    }

    fn submitter(&self) -> Option<&Submitter> {
        if !self.wants_submit_threads() {
            return None;
        }
        self.inner
            .submitter
            .get_or_init(|| {
                Submitter::spawn(Target {
                    device: self.inner.device.clone(),
                    queue: self.inner.queue.clone(),
                    lost: self.inner.lost.clone(),
                    staging: self.inner.staging.clone(),
                })
            })
            .as_ref()
    }

    /// Closes the open batch and queues it for the submission threads. Submits it here when there are none.
    /// Returns whether the batch was accepted (`false`: it was empty, or the device is lost).
    pub(super) fn submit_behind<'a>(&'a self, guard: &mut LockedBatch<'a>) -> bool {
        let Some(submitter) = self.submitter() else { return self.submit(guard).is_some() };
        let Some(closed) = self.close_batch(guard) else { return false };
        let staging = std::mem::take(&mut guard.pending_staging_remap);
        if self.is_lost() {
            return false;
        }
        let uniforms = guard
            .written_params(closed.chunk, closed.cursor)
            .map(|(buf, bytes)| (buf.clone(), bytes.to_vec()))
            .collect();
        self.inner.stats.submissions.fetch_add(1, Ordering::Relaxed);
        // Still under the batch lock, which is what puts jobs in stream order.
        submitter.shared.push(Job { commands: Commands::Open(closed.encoder), uniforms, staging });
        true
    }

    /// Returns once every batch handed to the submission threads is on the queue.
    pub(super) fn drain_submits(&self) {
        if let Some(Some(s)) = self.inner.submitter.get() {
            s.shared.drain();
        }
    }

    /// Recycles an uploaded staging buffer. The batch that copies from it can still wait for the submission
    /// thread, and mapping the buffer first would fail that batch, so the request then queues up behind it.
    pub(super) fn recycle_after_submits(&self, buf: wgpu::Buffer, generation: u64) {
        match self.inner.submitter.get() {
            Some(Some(s)) if s.shared.pending() > 0 => {
                s.shared.push(Job {
                    commands: Commands::Finished(None),
                    uniforms: Vec::new(),
                    staging: vec![(buf, generation)],
                });
            }
            _ => self.recycle_staging(buf, generation),
        }
    }
}

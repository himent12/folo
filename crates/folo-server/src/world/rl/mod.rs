//! Bounded, process-local Omni experiments. Admission and cancellation share the same state
//! as polling. No client-controlled directory, dataset, model or worker command is involved.

mod experiment;

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use folo_api::{
    WORLD_RL_MAX_ITERATIONS, WorldRlConfig, WorldRlExperiment, WorldRlPhase as Phase, WorldRlReport,
};

use crate::error::{Error, Result};

const CAPACITY: usize = 8;
const TTL: Duration = Duration::from_secs(30 * 60);
type Trial<T> = std::result::Result<T, &'static str>;

#[derive(Default)]
pub(super) struct Lab(Mutex<History>);

#[derive(Default)]
struct History {
    jobs: VecDeque<Arc<Job>>,
    closed: bool,
}

struct Job {
    state: Mutex<State>,
    settled: Condvar,
}

struct State {
    data: WorldRlExperiment,
    finished: Option<Instant>,
}

impl State {
    fn cancel(&mut self) {
        if !self.data.phase.is_terminal() {
            self.data.phase = Phase::Cancelling;
        }
    }
}

impl Job {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    // The worker never holds this lock across model, simulator or encoding calls.
    fn update(&self, edit: impl FnOnce(&mut WorldRlExperiment)) -> Trial<()> {
        let mut state = self.lock();
        if state.data.phase == Phase::Cancelling || state.data.phase.is_terminal() {
            return Err("Cancelled");
        }
        // Adjacent phases can round their common boundary to different f32s.
        let previous = state.data.progress;
        edit(&mut state.data);
        state.data.progress = state.data.progress.max(previous);
        Ok(())
    }

    fn finish(&self, result: Trial<WorldRlReport>) {
        let mut state = self.lock();
        let data = &mut state.data;
        if data.phase == Phase::Cancelling {
            data.phase = Phase::Cancelled;
        } else {
            match result {
                Ok(report) => {
                    data.report = Some(report);
                    data.progress = 1.;
                    data.phase = Phase::Completed;
                }
                Err(message) => {
                    data.error = Some(message.to_string());
                    data.phase = Phase::Failed;
                }
            }
        }
        state.finished = Some(Instant::now());
        self.settled.notify_all();
    }
}

impl History {
    fn expire(&mut self) {
        self.jobs.retain(|job| job.lock().finished.is_none_or(|at| at.elapsed() < TTL));
    }
}

impl Lab {
    fn history(&self) -> MutexGuard<'_, History> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    // Start the worker under the admission lock so shutdown cannot miss it. Publish the new
    // job and evict old results only after a successful spawn.
    fn submit<T>(
        &self,
        config: WorldRlConfig,
        requested: Option<&str>,
        start: impl FnOnce(&Arc<Job>) -> Result<T>,
    ) -> Result<T> {
        if !(1..=WORLD_RL_MAX_ITERATIONS).contains(&config.iterations) {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                format!("iterations must be between 1 and {WORLD_RL_MAX_ITERATIONS}"),
            ));
        }
        let mut history = self.history();
        if history.closed {
            return Err(super::runs::shutting_down());
        }
        history.expire();
        // An interrupted POST can be recovered via GET without repeating the training request.
        // Reject reuse even after completion so the recovery ID still identifies one snapshot.
        let id = if let Some(id) = requested {
            if id.len() != 32
                || !id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                || history.jobs.iter().any(|job| job.lock().data.id == id)
            {
                return Err(Error::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_config",
                    "Use a fresh request_id with 32 lowercase hexadecimal digits.",
                ));
            }
            id.to_owned()
        } else {
            let mut bytes = [0; 16];
            getrandom::fill(&mut bytes)
                .map_err(|_| Error::internal("Could not allocate an experiment ID."))?;
            URL_SAFE_NO_PAD.encode(bytes)
        };
        // There can only be one nonterminal job, and it is always the newest.
        if history.jobs.back().is_some_and(|job| job.lock().finished.is_none()) {
            return Err(Error::conflict("world_rl_busy", "Another RL experiment is still running."));
        }
        let data = WorldRlExperiment {
            id,
            config,
            phase: Phase::Collecting,
            progress: 0.,
            world_losses: vec![],
            curve: vec![],
            report: None,
            error: None,
        };
        let job =
            Arc::new(Job { state: Mutex::new(State { data, finished: None }), settled: Condvar::new() });
        let initial = start(&job)?;
        if history.jobs.len() == CAPACITY {
            history.jobs.pop_front();
        }
        history.jobs.push_back(job);
        Ok(initial)
    }

    pub(super) fn start(&self, config: WorldRlConfig) -> Result<WorldRlExperiment> {
        self.start_with_id(config, None)
    }

    pub(super) fn start_with_id(
        &self,
        config: WorldRlConfig,
        requested: Option<&str>,
    ) -> Result<WorldRlExperiment> {
        self.submit(config, requested, |job| {
            let initial = job.lock().data.clone();
            let worker = job.clone();
            std::thread::Builder::new()
                .name("folo-rl-lab".into())
                .spawn(move || {
                    let result = std::panic::catch_unwind(|| experiment::run(&worker, config))
                        .unwrap_or(Err("The RL worker stopped unexpectedly."));
                    worker.finish(result);
                })
                .map_err(|_| Error::internal("Could not start the RL worker."))?;
            Ok(initial)
        })
    }

    pub(super) fn snapshot(&self, id: &str, cancel: bool) -> Result<WorldRlExperiment> {
        let mut history = self.history();
        history.expire();
        let job = history.jobs.iter().find(|j| j.lock().data.id == id).cloned().ok_or_else(|| {
            Error::new(StatusCode::NOT_FOUND, "world_rl_not_found", "Experiment not found or expired.")
        })?;
        drop(history);
        let mut state = job.lock();
        if cancel {
            state.cancel();
        }
        Ok(state.data.clone())
    }

    pub(super) fn shutdown(&self, wait: Option<Duration>) {
        let mut history = self.history();
        history.closed = true;
        let Some(job) = history.jobs.back().cloned() else { return };
        drop(history);
        let mut state = job.lock();
        state.cancel();
        if let Some(wait) = wait {
            let _settled = job
                .settled
                .wait_timeout_while(state, wait, |s| s.finished.is_none())
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

impl Drop for Lab {
    fn drop(&mut self) {
        self.shutdown(None);
    }
}

#[cfg(test)]
mod tests;

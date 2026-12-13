//! Simulated RL training runs, live SSE event broadcasting, stop/delete, and policy creation.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::api::time;
use crate::api::*;
use crate::rl::action_spaces_compatible;
use crate::synth::hash;

use super::super::{ensure, err};
use super::{MockRl, MockRlRunEntry};

impl MockRl {
    pub(in crate::api::mock) fn runs(&self, empty: bool) -> ApiResult<Vec<RlRun>> {
        if empty {
            return Ok(Vec::new());
        }
        Ok(self.inner.lock().unwrap().runs.iter().map(|r| r.run.clone()).collect())
    }

    pub(in crate::api::mock) fn run(&self, id: &str) -> ApiResult<RlRun> {
        Ok(self.inner.lock().unwrap().run_entry(id)?.run.clone())
    }

    pub(in crate::api::mock) fn run_metrics(&self, id: &str) -> ApiResult<RlRunMetrics> {
        Ok(self.inner.lock().unwrap().run_entry(id)?.metrics.clone())
    }

    pub(in crate::api::mock) fn create_run(
        self: &Arc<Self>,
        cfg: &RlRunConfig,
        now: i64,
    ) -> ApiResult<RlRun> {
        ensure!(!cfg.env_ids.is_empty(), err("invalid_config", "Select at least one RL environment"));
        let mut g = self.inner.lock().unwrap();
        let base = g.base_model(&cfg.base_model_id)?.clone();
        let mut seen_envs = HashSet::with_capacity(cfg.env_ids.len());
        let mut shared_space: Option<WorldActionSpace> = None;
        let mut env_names = Vec::with_capacity(cfg.env_ids.len());
        for eid in &cfg.env_ids {
            ensure!(
                seen_envs.insert(eid.as_str()),
                err("invalid_config", format!("duplicate environment id '{eid}'"))
            );
            let env = g.env(eid)?;
            if let Some(ref first) = shared_space {
                ensure!(
                    action_spaces_compatible(first, &env.action_space),
                    err(
                        "invalid_config",
                        format!(
                            "all selected environments must share the same action space ('{eid}' differs from '{}')",
                            cfg.env_ids[0]
                        ),
                    )
                );
            } else {
                ensure!(
                    action_spaces_compatible(&env.action_space, &env.action_space),
                    err("invalid_config", format!("environment '{eid}' has an invalid action space"))
                );
                shared_space = Some(env.action_space.clone());
            }
            env_names.push(env.name.clone());
        }
        let env_space = shared_space.expect("env_ids validated non-empty");
        if let Some(ref base_sp) = base.action_space {
            ensure!(
                action_spaces_compatible(base_sp, &env_space),
                err(
                    "invalid_config",
                    format!(
                        "base model '{}' action space does not match selected environment action space",
                        base.id
                    ),
                )
            );
        }
        g.seq += 1;
        let run_id = format!("rlrun_{:04x}", (hash(&base.id) ^ g.seq) & 0xFFFF);
        let name = cfg
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}-rl", base.name));
        let transfer = match base.kind {
            RlBaseModelKind::Omni | RlBaseModelKind::OmniRl => RlTransferSummary {
                source_task: base.kind.as_str().into(),
                loaded_tensors: 58,
                total_tensors: 62,
                note: Some("Direct Omni weights loaded; actor-critic heads ready.".into()),
            },
            RlBaseModelKind::World => RlTransferSummary {
                source_task: "world".into(),
                loaded_tensors: 42,
                total_tensors: 62,
                note: Some(
                    "Auto-transferred world dynamics encoder; initialized policy & value heads.".into(),
                ),
            },
            RlBaseModelKind::Detect => RlTransferSummary {
                source_task: "detect".into(),
                loaded_tensors: 34,
                total_tensors: 62,
                note: Some(
                    "Auto-transferred detector visual backbone; initialized dynamics & actor-critic heads."
                        .into(),
                ),
            },
        };
        let total_iterations = cfg.iterations.clamp(1, 200);
        let created = time::format(now);
        let run = RlRun {
            id: run_id.clone(),
            name: name.clone(),
            status: RlRunStatus::Running,
            phase: RlRunPhase::PreparingBase,
            phase_detail: Some(format!("Preparing {} ({})", base.name, base.kind.label())),
            base_model_id: base.id.clone(),
            base_model_kind: base.kind,
            base_model_name: base.name.clone(),
            env_ids: cfg.env_ids.clone(),
            env_names: env_names.clone(),
            config: cfg.clone(),
            transfer: Some(transfer.clone()),
            iteration: 0,
            total_iterations,
            mean_return: None,
            best_return: None,
            env_scores: Vec::new(),
            policy_id: None,
            error: None,
            created: created.clone(),
            started: Some(created),
            finished: None,
        };
        let stop_flag = Arc::new(AtomicBool::new(false));
        g.runs.insert(
            0,
            MockRlRunEntry {
                run: run.clone(),
                metrics: RlRunMetrics {
                    run_id: run_id.clone(),
                    iterations: Vec::new(),
                    env_scores: Vec::new(),
                },
                subscribers: Vec::new(),
                stop_flag: stop_flag.clone(),
            },
        );
        drop(g);

        if !self.frozen {
            let store = Arc::clone(self);
            let sim_envs: Vec<(String, String)> = cfg.env_ids.iter().cloned().zip(env_names).collect();
            let action_space = env_space;
            let policy_name = format!("{name}-policy");
            std::thread::spawn(move || {
                Self::simulate_run(
                    store,
                    run_id,
                    stop_flag,
                    transfer,
                    total_iterations,
                    sim_envs,
                    action_space,
                    policy_name,
                    base,
                    now,
                );
            });
        }
        Ok(run)
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate_run(
        store: Arc<Self>,
        run_id: String,
        stop_flag: Arc<AtomicBool>,
        transfer: RlTransferSummary,
        total_iterations: u32,
        sim_envs: Vec<(String, String)>,
        action_space: WorldActionSpace,
        policy_name: String,
        base: RlBaseModel,
        now: i64,
    ) {
        let emit = |ev: RlEvent| {
            let mut g = store.inner.lock().unwrap();
            if let Ok(entry) = g.run_entry_mut(&run_id) {
                entry.subscribers.retain(|tx| tx.send(ev.clone()).is_ok());
            }
        };
        let step_wait = Duration::from_millis(18);
        let phases = [
            (RlRunPhase::PreparingBase, Some("Transferring weights".into()), Some(transfer)),
            (RlRunPhase::AdaptingDynamics, Some("Adapting world dynamics".into()), None),
            (RlRunPhase::CollectingEpisodes, Some("Rolling out episodes".into()), None),
            (RlRunPhase::TrainingRl, Some("Dyna actor-critic updates".into()), None),
        ];
        for (phase, detail, xfer) in phases {
            if stop_flag.load(Ordering::Relaxed) {
                return;
            }
            {
                let mut g = store.inner.lock().unwrap();
                if let Ok(entry) = g.run_entry_mut(&run_id) {
                    entry.run.phase = phase;
                    entry.run.phase_detail = detail.clone();
                }
            }
            emit(RlEvent::Phase(RlPhaseEvent { phase, detail, transfer: xfer }));
            std::thread::sleep(step_wait);
        }
        let mut best = f32::NEG_INFINITY;
        let mut last_ret = 0.0f32;
        let mut latest_scores = Vec::new();
        for it in 1..=total_iterations {
            if stop_flag.load(Ordering::Relaxed) {
                return;
            }
            let f = it as f32 / total_iterations as f32;
            let mean_return = 2.5 + 12.0 * f + (it as f32 * 0.7).sin() * 0.35;
            best = best.max(mean_return);
            last_ret = mean_return;
            let rec = RlRunIteration {
                iteration: it,
                total_iterations,
                actor_loss: 0.45 * (-1.3 * f).exp() + 0.04,
                critic_loss: 0.62 * (-1.5 * f).exp() + 0.07,
                entropy: (1.30 - 0.45 * f).max(0.25),
                mean_return,
                elapsed_s: it as f64 * 0.4,
            };
            let scores: Vec<RlEnvScore> = sim_envs
                .iter()
                .enumerate()
                .map(|(idx, (eid, ename))| RlEnvScore {
                    env_id: eid.clone(),
                    env_name: ename.clone(),
                    mean_return: mean_return + (idx as f32 - 0.5) * 0.9,
                    episodes: 4,
                })
                .collect();
            latest_scores = scores.clone();
            {
                let mut g = store.inner.lock().unwrap();
                if let Ok(entry) = g.run_entry_mut(&run_id) {
                    entry.run.iteration = it;
                    entry.run.mean_return = Some(mean_return);
                    entry.run.best_return = Some(best);
                    entry.run.env_scores = scores.clone();
                    entry.metrics.iterations.push(rec);
                    entry.metrics.env_scores = scores.clone();
                }
            }
            emit(RlEvent::Iteration(rec));
            if it == total_iterations || it % 4 == 0 {
                emit(RlEvent::EnvEval(RlEnvEvalEvent { iteration: it, scores }));
            }
            std::thread::sleep(step_wait);
        }
        if stop_flag.load(Ordering::Relaxed) {
            return;
        }
        let mut g = store.inner.lock().unwrap();
        g.seq += 1;
        let pid = format!("rlpol_{:04x}", (hash(&run_id) ^ g.seq) & 0xFFFF);
        let finished = time::format(now + total_iterations as i64);
        g.policies.insert(
            0,
            RlPolicy {
                id: pid.clone(),
                name: policy_name.clone(),
                run_id: Some(run_id.clone()),
                base_model_id: base.id.clone(),
                base_model_kind: base.kind,
                base_model_name: base.name.clone(),
                env_ids: sim_envs.iter().map(|(id, _)| id.clone()).collect(),
                action_space: action_space.clone(),
                mean_return: Some(last_ret),
                size_bytes: 17_480_000,
                created: finished.clone(),
            },
        );
        g.base_models.insert(
            0,
            RlBaseModel {
                id: format!("omni-rl:{pid}"),
                source_id: pid.clone(),
                kind: RlBaseModelKind::OmniRl,
                name: policy_name,
                arch: "folo-omni-rl-n".into(),
                classes: base.classes,
                resolution: base.resolution,
                action_space: Some(action_space),
                predict_reward_done: true,
                size_bytes: 17_480_000,
                created: finished.clone(),
                path: None,
                ready_for_direct_rl: true,
            },
        );
        if let Ok(entry) = g.run_entry_mut(&run_id) {
            entry.run.status = RlRunStatus::Done;
            entry.run.phase = RlRunPhase::Done;
            entry.run.phase_detail = Some(format!("Saved policy {pid}"));
            entry.run.policy_id = Some(pid.clone());
            entry.run.finished = Some(finished);
            entry.run.env_scores = latest_scores;
            let done = RlEvent::Done(RlRunDone {
                mean_return: Some(last_ret),
                best_return: Some(best),
                policy_id: Some(pid),
            });
            entry.subscribers.retain(|tx| tx.send(done.clone()).is_ok());
            entry.subscribers.clear();
        }
    }

    pub(in crate::api::mock) fn stop_run(&self, id: &str, now: i64) -> ApiResult<RlRun> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.run_entry_mut(id)?;
        ensure!(
            !entry.run.status.is_terminal(),
            err("run_not_active", format!("RL run '{id}' is not active"))
        );
        entry.stop_flag.store(true, Ordering::Relaxed);
        entry.run.status = RlRunStatus::Stopped;
        entry.run.phase = RlRunPhase::Stopped;
        entry.run.phase_detail = Some("Stopped on request".into());
        entry.run.finished = Some(time::format(now));
        entry.subscribers.retain(|tx| tx.send(RlEvent::Stopped).is_ok());
        entry.subscribers.clear();
        Ok(entry.run.clone())
    }

    pub(in crate::api::mock) fn delete_run(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let pos = g
            .runs
            .iter()
            .position(|r| r.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No RL run '{id}'")))?;
        ensure!(
            g.runs[pos].run.status.is_terminal(),
            err("run_active", format!("RL run '{id}' is still active"))
        );
        g.runs.remove(pos);
        Ok(())
    }

    pub(in crate::api::mock) fn run_events(&self, id: &str) -> ApiResult<RlSubscription> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.run_entry_mut(id)?;
        let (tx, rx) = channel();
        let (sub, _cancel) = EventStream::new(rx);
        let _ = tx.send(RlEvent::Phase(RlPhaseEvent {
            phase: entry.run.phase,
            detail: entry.run.phase_detail.clone(),
            transfer: entry.run.transfer.clone(),
        }));
        for it in &entry.metrics.iterations {
            let _ = tx.send(RlEvent::Iteration(*it));
        }
        if !entry.metrics.env_scores.is_empty() {
            let _ = tx.send(RlEvent::EnvEval(RlEnvEvalEvent {
                iteration: entry.run.iteration,
                scores: entry.metrics.env_scores.clone(),
            }));
        }
        match entry.run.status {
            RlRunStatus::Done => {
                let _ = tx.send(RlEvent::Done(RlRunDone {
                    mean_return: entry.run.mean_return,
                    best_return: entry.run.best_return,
                    policy_id: entry.run.policy_id.clone(),
                }));
            }
            RlRunStatus::Failed => {
                let _ = tx.send(RlEvent::Failed(RunFailed {
                    error: entry.run.error.clone().unwrap_or_else(|| "RL run failed".into()),
                }));
            }
            RlRunStatus::Stopped => {
                let _ = tx.send(RlEvent::Stopped);
            }
            RlRunStatus::Queued | RlRunStatus::Running => {
                entry.subscribers.push(tx);
            }
        }
        Ok(sub)
    }
}

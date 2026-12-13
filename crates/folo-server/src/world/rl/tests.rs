use std::sync::Barrier;

use folo_api::WorldRlEnvironment as Environment;

use super::*;

impl Lab {
    // Keep the worker under test control without sleeps or a timing-sensitive start race.
    fn reserve(&self, config: WorldRlConfig) -> Result<Arc<Job>> {
        self.submit(config, None, |job| Ok(job.clone()))
    }
}

fn config() -> WorldRlConfig {
    WorldRlConfig { environment: Environment::Arena, seed: 42, iterations: 2 }
}

#[test]
fn concurrent_starts_have_one_winner_until_cancellation_is_acknowledged() {
    let lab = Lab::default();
    let barrier = Barrier::new(4);
    let winner = std::thread::scope(|scope| {
        let handles = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    match lab.reserve(config()) {
                        Ok(job) => Some(job),
                        Err(e) => {
                            assert_eq!(e.body.code, "world_rl_busy");
                            None
                        }
                    }
                })
            })
            .collect::<Vec<_>>();
        let mut jobs = handles.into_iter().filter_map(|h| h.join().unwrap()).collect::<Vec<_>>();
        assert_eq!(jobs.len(), 1);
        jobs.pop().unwrap()
    });
    let id = winner.lock().data.id.clone();
    assert_eq!(lab.snapshot(&id, true).unwrap().phase, Phase::Cancelling);
    assert!(winner.update(|s| s.phase = Phase::Evaluating).is_err());
    assert!(lab.reserve(config()).is_err());
    winner.finish(Err("cancelled"));
    let snapshot = lab.snapshot(&id, true).unwrap();
    assert_eq!(snapshot.phase, Phase::Cancelled);
    assert!(snapshot.error.is_none() && snapshot.report.is_none());
    let next = lab.reserve(config()).unwrap();
    assert_ne!(next.lock().data.id, id);
    lab.shutdown(None);
    assert_eq!(next.lock().data.phase, Phase::Cancelling);
    assert_eq!(lab.start(config()).unwrap_err().body.code, "shutting_down");
}

#[test]
fn rejected_budgets_history_eviction_and_result_expiry() {
    let lab = Lab::default();
    for iterations in [0, WORLD_RL_MAX_ITERATIONS + 1] {
        let err = lab.start(WorldRlConfig { iterations, ..config() }).unwrap_err();
        assert_eq!(err.body.code, "invalid_config");
    }
    let mut ids = Vec::<String>::new();
    for _ in 0..=CAPACITY {
        if ids.len() == CAPACITY {
            let failed: Result<()> = lab.submit(config(), None, |_| Err(Error::internal("spawn rejected")));
            assert!(failed.is_err());
            assert_eq!(lab.history().jobs.len(), CAPACITY);
            assert!(lab.snapshot(&ids[0], false).is_ok());
        }
        let job = lab.reserve(config()).unwrap();
        ids.push(job.lock().data.id.clone());
        job.finish(Err("Example failure"));
    }
    assert_eq!(lab.snapshot(&ids[0], false).unwrap_err().body.code, "world_rl_not_found");
    let failed = lab.snapshot(&ids[1], true).unwrap();
    assert_eq!(failed.error.as_deref(), Some("Example failure"));
    assert_eq!(failed.phase, Phase::Failed);
    lab.history().jobs.front().unwrap().lock().finished = Some(Instant::now() - TTL);
    assert_eq!(lab.snapshot(&ids[1], false).unwrap_err().body.code, "world_rl_not_found");
    assert!(lab.snapshot(&ids[2], false).is_ok());
}

#[test]
fn shutdown_prevents_new_starts_and_waits_for_acknowledgement() {
    let lab = Lab::default();
    let job = lab
        .submit(config(), None, |job| {
            assert!(lab.0.try_lock().is_err(), "start and shutdown are serialized");
            Ok(job.clone())
        })
        .unwrap();
    lab.shutdown(Some(Duration::ZERO));
    assert_eq!(job.lock().data.phase, Phase::Cancelling);
    assert_eq!(lab.start(config()).unwrap_err().body.code, "shutting_down");
    std::thread::scope(|scope| {
        scope.spawn(|| job.finish(Err("stopped")));
        lab.shutdown(Some(Duration::from_secs(5)));
        assert_eq!(job.lock().data.phase, Phase::Cancelled);
    });
}

#[test]
fn progress_cannot_move_backwards_between_training_stages() {
    let job = Lab::default();
    let worker = job.reserve(config()).unwrap();
    worker.update(|s| s.progress = 0.35000002).unwrap();
    worker.update(|s| s.progress = 0.35).unwrap();
    assert_eq!(worker.lock().data.progress, 0.35000002);
}

#[test]
fn seeded_trial_trains_and_records_post_action_frames() {
    let lab = Lab::default();
    let cfg = config();
    let job = lab.reserve(cfg).unwrap();
    let report = experiment::run_trial(&job, cfg, 1, 1).unwrap();
    assert!(report.world_steps > 0 && report.actor_steps > 0 && report.critic_steps > 0);
    assert!(!report.replay.is_empty() && report.replay.len() <= report.max_steps as usize);
    assert!(report.replay.last().unwrap().done);
    for frame in &report.replay {
        assert!(
            frame.png_base64.starts_with("iVBOR") && frame.reward.is_finite() && !frame.action.is_empty()
        );
    }
    job.finish(Ok(report));
    let state = job.lock();
    let snapshot = &state.data;
    assert_eq!(snapshot.phase, Phase::Completed);
    assert_eq!(snapshot.progress, 1.);
    assert_eq!(snapshot.curve.len(), cfg.iterations as usize);
    assert_eq!(snapshot.curve[0].iteration, 1);
    assert_eq!(snapshot.world_losses.len(), snapshot.report.as_ref().unwrap().world_steps as usize);
    assert!(serde_json::to_vec(snapshot).unwrap().len() < 256 * 1024);
}

#[test]
fn seeded_breakout_reproduces_the_training_trace_and_the_full_first_episode() {
    let trial = || {
        let lab = Lab::default();
        let cfg = WorldRlConfig { environment: Environment::Breakout, seed: 42, iterations: 1 };
        let job = lab.reserve(cfg).unwrap();
        let report = experiment::run_trial(&job, cfg, 1, 1).unwrap();
        assert_eq!(report.world_steps, 1);
        assert!(report.actor_steps > 0 && report.critic_steps > 0);
        assert!(report.replay.len() > 12);
        assert!(report.replay.last().unwrap().done);
        let total: f32 = report.replay.iter().map(|f| f.reward).sum();
        assert_eq!(total, report.trained_return);
        let state = job.lock();
        serde_json::to_vec(&(&state.data.world_losses, &state.data.curve, &report)).unwrap()
    };
    assert_eq!(trial(), trial());
}

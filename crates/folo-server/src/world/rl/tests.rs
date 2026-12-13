use std::sync::Barrier;

use folo_api::WorldRlEnvironment as Environment;

use super::*;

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
    lab.shutdown();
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
    let mut ids = Vec::new();
    for _ in 0..=CAPACITY {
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
fn seeded_trial_trains_and_records_post_action_frames() {
    let lab = Lab::default();
    let cfg = config();
    let job = lab.reserve(cfg).unwrap();
    let report = experiment::run(&job, cfg).unwrap();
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

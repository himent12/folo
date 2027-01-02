//! `max_time_secs`: where a run stops, what it leaves behind, and that a resume gives the bits of a run without a limit.

use std::sync::atomic::AtomicU32;
use std::sync::mpsc::{Receiver, channel};

use folo_test_support::TestDir;

use super::*;

const EPOCHS: u32 = 3;

crate::short_fns!(
    fn cfg(limit: Option<f64>) -> TrainConfig => TrainConfig { epochs: EPOCHS, max_time_secs: limit, ..small_cfg(OptimizerChoice::Adamw) };
    fn data() -> TrainData => synthetic_data(10, &["circle", "square"], 3, 0.2);
    fn trainer(cfg: TrainConfig, dir: &Path) -> (Trainer, Receiver<RunEvent>) => { let (tx, rx) = channel(); let opts = TrainOptions { events: Some(channel_sink(tx)), ..opts_dir(dir) }; (Trainer::new(cfg, data(), opts).unwrap(), rx) } => "4 batches per epoch.";
    fn end_reason(rx: &Receiver<RunEvent>) -> Option<String> => { let last = rx.try_iter().filter_map(|e| if let RunEvent::Status(s) = e { Some(s) } else { None }).last(); let last = last.expect("a status event"); assert!(!last.status.is_active(), "{last:?}"); last.stopped_reason };
);

fn resumes_like_an_uninterrupted_run(dir: &Path) {
    let overrides = ResumeOverrides { max_time_secs: Some(1e9), ..ResumeOverrides::default() };
    let mut resumed =
        Trainer::resume(dir.join("weights/last.folo"), data(), TrainOptions::default(), overrides).unwrap();
    let summary = resumed.run().unwrap();
    assert_eq!((summary.status, summary.time_limit), (RunStatus::Completed, false));
    let mut whole = new_tr(cfg(None), data());
    whole.run().unwrap();
    assert!(snap_bytes(resumed.detector(), "") == snap_bytes(whole.detector(), ""));
    assert!(snap_bytes(resumed.ema_detector().unwrap(), "") == snap_bytes(whole.ema_detector().unwrap(), ""));
}

#[test]
fn time_limit_boundaries_resume_and_mid_epoch() {
    let tick_clock = || {
        let reads = AtomicU32::new(0);
        Box::new(move || f64::from(reads.fetch_add(1, Ordering::Relaxed) + 1) * 1000.0)
            as Box<dyn Fn() -> f64 + Send>
    };
    let dir = TestDir::new("time-limit-first");
    let (mut t, rx) = trainer(cfg(Some(1e-9)), &dir);
    let s = t.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 1));
    assert!(s.last.is_some() && s.best_weights.is_some());
    assert_eq!(end_reason(&rx).as_deref(), Some("time_limit"));
    resumes_like_an_uninterrupted_run(&dir);
    // Resumed run still finishes its first epoch when limit is stored.
    let mut tr = resume_plain(dir.join("weights/last.folo"), data(), opts_dir(&dir)).unwrap();
    let s = tr.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 2));
    resumes_like_an_uninterrupted_run(&dir);
    // Time running out inside epoch 2 leaves state after epoch 1.
    let dir2 = TestDir::new("time-limit-inside");
    let (mut t, rx) = trainer(cfg(Some(3500.0)), &dir2);
    t.time.clock = Some(tick_clock());
    let s = t.run().unwrap();
    assert_eq!(
        (s.status, s.time_limit, s.epochs_completed, t.sched.step()),
        (RunStatus::Stopped, true, 1, 7)
    );
    assert!(rx.try_iter().any(
        |e| matches!(e, RunEvent::Log(l) if l.message.contains("is over in epoch 2; the run ends with the state after epoch 1"))
    ));
    resumes_like_an_uninterrupted_run(&dir2);
    // Without run_dir, stops only between epochs where it can be saved.
    let mut t = new_tr(cfg(Some(1500.0)), data());
    t.time.clock = Some(tick_clock());
    let s = t.run().unwrap();
    assert_eq!(
        (s.status, s.time_limit, s.epochs_completed, s.last.is_none()),
        (RunStatus::Stopped, true, 2, true)
    );
    let dir3 = TestDir::new("time-limit-memory");
    std::fs::create_dir_all(dir3.join("weights")).unwrap();
    t.save_checkpoint(dir3.join("weights/last.folo")).unwrap();
    resumes_like_an_uninterrupted_run(&dir3);
    // Epoch predicted not to fit does not start.
    let dir4 = TestDir::new("time-limit-fit");
    let (mut t, rx) = trainer(cfg(Some(10.0 + 1e-6)), &dir4);
    t.time.clock = Some(Box::new(|| 10.0));
    let s = t.run().unwrap();
    assert_eq!(
        (s.status, s.time_limit, s.epochs_completed, t.sched.step()),
        (RunStatus::Stopped, true, 1, 4)
    );
    assert!(
        rx.try_iter()
            .any(|e| matches!(e, RunEvent::Log(l) if l.message.contains("the next epoch takes about")))
    );
}

#[test]
fn time_limit_estimate_completion_swarm_and_validation() {
    let t = new_tr(cfg(Some(1e9)), data());
    let mut clock = Clock::default();
    for (seconds, want) in [(80.0, 80.0), (4.0, 4.0), (6.0, 5.0)] {
        clock.batches = clock.batches.map(|n| n + 4);
        clock.wall = clock.wall.map(|s| s + seconds);
        clock.ended_epoch(0.0, 0.0);
        assert!((t.epoch_seconds(1, &clock) - want).abs() < 1e-9, "{seconds}");
    }
    for (limit, epochs) in [(1e-9, 1), (1e9, 2)] {
        let dir = TestDir::new("time-limit-done");
        let (mut t, rx) = trainer(TrainConfig { epochs, ..cfg(Some(limit)) }, &dir);
        let s = t.run().unwrap();
        assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Completed, false, epochs));
        assert_eq!(end_reason(&rx), None);
    }
    let dir = TestDir::new("time-limit-swarm");
    let mut swarm =
        LocalSwarmTrainer::new(cfg(Some(1e-9)), vec![Device::Cpu; 2], data(), opts_dir(&dir)).unwrap();
    let s = swarm.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 1));
    assert!(swarm.trainers().iter().all(|t| t.epochs_completed() == 1 && t.time.reached));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(cfg(Some(bad)).validate().unwrap_err().to_string().contains("max_time_secs"));
    }
    assert!(serde_json::to_value(cfg(None)).unwrap().get("max_time_secs").is_none());
}

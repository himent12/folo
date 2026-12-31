//! `max_time_secs`: where a run stops, what it leaves behind, and that a resume gives the bits of a run without a limit.

use std::sync::atomic::AtomicU32;
use std::sync::mpsc::{Receiver, channel};

use folo_test_support::TestDir;

use super::*;

const EPOCHS: u32 = 3;

fn cfg(limit: Option<f64>) -> TrainConfig {
    TrainConfig { epochs: EPOCHS, max_time_secs: limit, ..small_cfg(OptimizerChoice::Adamw) }
}

fn data() -> TrainData {
    synthetic_data(10, &["circle", "square"], 3, 0.2)
}

/// 4 batches per epoch.
fn trainer(cfg: TrainConfig, dir: &Path) -> (Trainer, Receiver<RunEvent>) {
    let (tx, rx) = channel();
    let opts = TrainOptions {
        run_dir: Some(dir.to_path_buf()),
        events: Some(channel_sink(tx)),
        ..TrainOptions::default()
    };
    (Trainer::new(cfg, data(), opts).unwrap(), rx)
}

fn end_reason(rx: &Receiver<RunEvent>) -> Option<String> {
    let last = rx.try_iter().filter_map(|e| if let RunEvent::Status(s) = e { Some(s) } else { None }).last();
    let last = last.expect("a status event");
    assert!(!last.status.is_active(), "{last:?}");
    last.stopped_reason
}

/// Resume with a limit that is long enough, and compare with a run that never stopped.
fn resumes_like_an_uninterrupted_run(dir: &Path) {
    let overrides = ResumeOverrides { max_time_secs: Some(1e9), ..ResumeOverrides::default() };
    let mut resumed =
        Trainer::resume(dir.join("weights/last.folo"), data(), TrainOptions::default(), overrides).unwrap();
    let summary = resumed.run().unwrap();
    assert_eq!((summary.status, summary.time_limit), (RunStatus::Completed, false));
    let mut whole = Trainer::new(cfg(None), data(), TrainOptions::default()).unwrap();
    whole.run().unwrap();
    assert!(snap_bytes(resumed.detector(), "") == snap_bytes(whole.detector(), ""));
    assert!(snap_bytes(resumed.ema_detector().unwrap(), "") == snap_bytes(whole.ema_detector().unwrap(), ""));
}

#[test]
fn the_first_epoch_ends_even_if_the_time_is_over() {
    let dir = TestDir::new("time-limit-first");
    let (mut t, rx) = trainer(cfg(Some(1e-9)), &dir);
    let s = t.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 1));
    assert!(s.last.is_some() && s.best_weights.is_some());
    assert_eq!(end_reason(&rx).as_deref(), Some("time_limit"));
    resumes_like_an_uninterrupted_run(&dir);
}

#[test]
fn time_that_runs_out_inside_an_epoch_leaves_the_last_whole_epoch() {
    let dir = TestDir::new("time-limit-inside");
    let (mut t, rx) = trainer(cfg(Some(3500.0)), &dir);
    // The time is read after epoch 1 and then after each batch: 1000 s, 2000 s, 3000 s, 4000 s.
    let reads = AtomicU32::new(0);
    t.time.clock = Some(Box::new(move || f64::from(reads.fetch_add(1, Ordering::Relaxed) + 1) * 1000.0));
    let s = t.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 1));
    let batches = |rx: &Receiver<RunEvent>| {
        let events: Vec<RunEvent> = rx.try_iter().collect();
        let logged =
            |text: &str| events.iter().any(|e| matches!(e, RunEvent::Log(l) if l.message.contains(text)));
        assert!(logged("is over in epoch 2; the run ends with the state after epoch 1"));
        t.sched.step()
    };
    assert_eq!(batches(&rx), 4 + 3);
    resumes_like_an_uninterrupted_run(&dir);
}

#[test]
fn a_resumed_run_ends_its_first_epoch_too() {
    let dir = TestDir::new("time-limit-resumed");
    trainer(cfg(Some(1e-9)), &dir).0.run().unwrap();
    // The limit is stored, so it is over again at once.
    let opts = || TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() };
    let last = dir.join("weights/last.folo");
    let mut t = Trainer::resume(&last, data(), opts(), ResumeOverrides::default()).unwrap();
    let s = t.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 2));
    resumes_like_an_uninterrupted_run(&dir);
}

#[test]
fn without_a_run_folder_a_run_stops_where_it_can_be_saved() {
    let mut t = Trainer::new(cfg(Some(1500.0)), data(), TrainOptions::default()).unwrap();
    // The time is read after each epoch, and never inside epoch 2, which would leave nothing to resume.
    let reads = AtomicU32::new(0);
    t.time.clock = Some(Box::new(move || f64::from(reads.fetch_add(1, Ordering::Relaxed) + 1) * 1000.0));
    let s = t.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 2));
    assert!(s.last.is_none());
    let dir = TestDir::new("time-limit-memory");
    std::fs::create_dir_all(dir.join("weights")).unwrap();
    t.save_checkpoint(dir.join("weights/last.folo")).unwrap();
    resumes_like_an_uninterrupted_run(&dir);
}

#[test]
fn an_epoch_that_does_not_fit_does_not_start() {
    let dir = TestDir::new("time-limit-fit");
    let (mut t, rx) = trainer(cfg(Some(10.0 + 1e-6)), &dir);
    t.time.clock = Some(Box::new(|| 10.0));
    let s = t.run().unwrap();
    assert_eq!(
        (s.status, s.time_limit, s.epochs_completed, t.sched.step()),
        (RunStatus::Stopped, true, 1, 4)
    );
    let logs: Vec<String> =
        rx.try_iter().filter_map(|e| if let RunEvent::Log(l) = e { Some(l.message) } else { None }).collect();
    assert!(logs.iter().any(|l| l.contains("the next epoch takes about")), "{logs:?}");
}

#[test]
fn the_time_of_an_epoch_leaves_out_the_first_one() {
    let t = Trainer::new(cfg(Some(1e9)), data(), TrainOptions::default()).unwrap();
    let mut clock = Clock::default();
    for (seconds, want) in [(80.0, 80.0), (4.0, 4.0), (6.0, 5.0)] {
        clock.batches = clock.batches.map(|n| n + 4);
        clock.wall = clock.wall.map(|s| s + seconds);
        clock.ended_epoch(0.0, 0.0);
        assert!((t.epoch_seconds(1, &clock) - want).abs() < 1e-9, "{seconds}");
    }
}

#[test]
fn a_run_that_ends_in_time_is_completed() {
    for (limit, epochs) in [(1e-9, 1), (1e9, 2)] {
        let dir = TestDir::new("time-limit-done");
        let (mut t, rx) = trainer(TrainConfig { epochs, ..cfg(Some(limit)) }, &dir);
        let s = t.run().unwrap();
        assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Completed, false, epochs));
        assert_eq!(end_reason(&rx), None);
    }
}

#[test]
fn a_swarm_stops_together() {
    let dir = TestDir::new("time-limit-swarm");
    let opts = TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() };
    let mut swarm =
        LocalSwarmTrainer::new(cfg(Some(1e-9)), vec![Device::Cpu, Device::Cpu], data(), opts).unwrap();
    let s = swarm.run().unwrap();
    assert_eq!((s.status, s.time_limit, s.epochs_completed), (RunStatus::Stopped, true, 1));
    assert!(swarm.trainers().iter().all(|t| t.epochs_completed() == 1 && t.time.reached));
}

#[test]
fn the_limit_is_checked_and_left_out_of_other_configs() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let e = cfg(Some(bad)).validate().unwrap_err().to_string();
        assert!(e.contains("max_time_secs"), "{e}");
    }
    assert!(serde_json::to_value(cfg(None)).unwrap().get("max_time_secs").is_none());
}

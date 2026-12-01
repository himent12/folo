//! Unit tests of the simulated runs: checkpoints of stopped runs, curves, live clock, stopping and cloud `ended_in`.

use folo_api::CloudPhase;

use super::*;
use crate::mock::cloud::{PHASE_S, offers};

fn config(epochs: u32) -> TrainConfig {
    serde_json::from_value(serde_json::json!({ "dataset_id": "ds", "epochs": epochs })).unwrap()
}

fn test_ds() -> Dataset {
    serde_json::from_value(serde_json::json!({
        "id": "ds", "name": "ds", "path": "mock://ds", "format": "yolo",
        "classes": ["a"], "created": "2026-10-01T00:00:00Z", "splits": { "train": 160, "val": 0, "test": 0 }
    }))
    .unwrap()
}

fn user_run(offset_s: f64) -> SimRun {
    let tl = Timeline::Live(Mutex::new(LiveClock::new(1.0, 0.0, 0.0, false, offset_s)));
    SimRun::for_dataset(
        "run_x".into(),
        config(10),
        &test_ds(),
        (3, 0.5),
        "cpu".into(),
        Some("m_x".into()),
        (true, tl, RunOptions::default(), None),
    )
}

#[test]
fn stopped_runs_keep_a_checkpoint_after_an_epoch() {
    let early = user_run(0.5);
    assert!(early.stop() && early.snap().status == RunStatus::Stopping);
    early.pass_time(Duration::from_secs_f64(STOP_S + 0.1));
    assert_eq!((early.snap().status, early.current_model(&early.snap())), (RunStatus::Stopped, None));

    let later = user_run(2.5);
    assert!(later.current_model(&later.snap()).is_none() && later.stop());
    later.pass_time(Duration::from_secs_f64(STOP_S + 0.1));
    assert_eq!((later.snap().status, later.to_api().model_id.as_deref()), (RunStatus::Stopped, Some("m_x")));
}

#[test]
fn curves_are_plausible() {
    let c = Curve::new(1, 0.7, 3, &config(100), 50);
    assert!(c.lr(1) < c.lr(100) && (c.lr(150) - 0.01).abs() < 1e-4 && c.lr(5000) < 0.0002);
    let (e1, e100) = (c.epoch(1, 1.0), c.epoch(100, 1.0));
    let l = &e100.train_loss;
    assert!(l.total < e1.train_loss.total * 0.6 && (l.total - (l.box_ + l.cls + l.dfl)).abs() < 1e-3);
    assert!(c.val(1).map50_95 < 0.1 && (c.val(100).map50_95 - 0.7).abs() < 0.04);
    assert!(
        c.val(100).map50 > c.val(100).map50_95
            && c.val(5).per_class.len() == 3
            && c.best(100).unwrap().epoch > 60
    );
}

#[test]
fn live_clock_phases_and_stop() {
    let curve = Curve::new(2, 0.5, 1, &config(10), 10);
    let mut clock = LiveClock::new(1.0, 2.0, 3.0, true, 0.0);
    let t0 = clock.origin;
    let at = |c: &mut LiveClock, s: f64| c.snap(&curve, t0 + Duration::from_secs_f64(s));
    assert_eq!(at(&mut clock, 1.0).status, RunStatus::Queued);
    let s = at(&mut clock, 4.55);
    assert_eq!((s.status, s.step), (RunStatus::Running, 25));
    assert_eq!(at(&mut clock, 12.5).status, RunStatus::Completed);
    let s = at(&mut clock, 15.5);
    assert_eq!((s.status, s.cycle), (RunStatus::Queued, 1));
    clock.stop_at = Some(0.5);
    assert_eq!(at(&mut clock, 18.0).status, RunStatus::Stopped);
    let s = at(&mut clock, 21.0);
    assert_eq!((s.status, s.cycle), (RunStatus::Queued, 2));
}

#[test]
fn stop_sequence() {
    let curve = Curve::new(2, 0.5, 1, &config(10), 10);
    let mut clock = LiveClock::new(1.0, 0.0, 100.0, false, 0.0);
    let t0 = clock.origin;
    clock.stop_at = Some(5.0);
    let s = clock.snap(&curve, t0 + Duration::from_secs_f64(5.5));
    assert_eq!((s.status, s.step), (RunStatus::Stopping, 50));
    let s = clock.snap(&curve, t0 + Duration::from_secs_f64(8.0));
    assert_eq!((s.status, s.step, s.finished.is_some()), (RunStatus::Stopped, 50, true));
}

fn cloud_end(stop: Option<f64>, lost: Option<f64>) -> (RunStatus, Vec<CloudPhase>) {
    let mut clock = LiveClock::new(6.0, 3.0 * PHASE_S, 0.0, false, 0.0).with_tail(2.0 * PHASE_S);
    (clock.stop_at, clock.lost_at) = (stop, lost);
    let t0 = clock.origin;
    let sc = SimCloud::new("run_x", "cc_x", offers().remove(0), 1.0);
    let run = SimRun::for_dataset(
        "run_x".into(),
        config(3),
        &test_ds(),
        (3, 0.5),
        "cpu".into(),
        None,
        (true, Timeline::Live(Mutex::new(clock)), RunOptions::default(), Some(sc)),
    );
    let Timeline::Live(c) = &run.timeline else { unreachable!() };
    let from = [stop, lost].into_iter().flatten().reduce(f64::min).unwrap_or(0.0);
    let (mut status, mut seen) = (RunStatus::Queued, Vec::new());
    for i in 0..400 {
        let snap = c.lock().unwrap().snap(&run.curve, t0 + Duration::from_secs_f64(from + i as f64 * 0.25));
        status = snap.status;
        if let Some(p) = run.cloud_at(&snap).unwrap().ended_in
            && seen.last() != Some(&p)
        {
            seen.push(p);
        }
    }
    (status, seen)
}

#[test]
fn a_cloud_run_ends_in_the_phase_its_end_was_decided_in() {
    use CloudPhase::*;
    use RunStatus::{Completed, Failed, Stopped};
    for (k, phase) in [Provisioning, Booting, Syncing].into_iter().enumerate() {
        let mid = (k as f64 + 0.5) * PHASE_S;
        assert_eq!(cloud_end(Some(mid), None), (Stopped, vec![phase]));
        assert_eq!(cloud_end(None, Some(mid)), (Failed, vec![phase]));
    }
    for (stop, lost, status, phase) in [
        (None, Some(10.0), Failed, Training),
        (Some(10.0), None, Stopped, Collecting),
        (Some(5.9), Some(6.5), Failed, Syncing),
        (Some(10.0), Some(10.5), Failed, Collecting),
        (None, Some(25.0), Failed, Collecting),
        (None, None, Completed, Collecting),
    ] {
        assert_eq!(cloud_end(stop, lost), (status, vec![phase]));
    }
}

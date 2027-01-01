//! Unit tests and shared test fixtures for `runs`.

use super::*;
use axum::http::StatusCode;
use folo_api::{Epoch, LogLevel, LogLine, StatusEvent, TrainConfig};
use folo_test_support::TestDir;
use serde_json::json;

use super::history::read_metrics;
use crate::store::{LogsQuery, MetricsQuery, QueueMove};

crate::util::delegate_methods! {
    pub(super) fn test_runs(tag: &str) -> (TestDir, Arc<Runs>) => { let dir = TestDir::new(tag); let runs = Runs::open(dir.to_path_buf(), Arc::new(Throughput::in_memory(Default::default()))); (dir, runs) };
    pub(super) fn sample_dataset() -> DatasetRef => DatasetRef { id: "ds_1".into(), name: "d".into(), path: "nowhere".into(), format: DatasetFormat::Yolo, classes: vec![] };
    pub(super) fn sample_run(runs: &Runs, name: &str) -> Arc<RunEntry> => runs.register(serde_json::from_value(json!({ "dataset_id": "ds_1", "name": name })).unwrap(), sample_dataset(), None, None, 0, "cpu".into(), None).unwrap();
    pub(super) fn make_step(epoch: u32, step: u64, total: f32) -> Step => serde_json::from_str(&format!(r#"{{"epoch":{epoch},"step":{step},"loss":{{"box":1,"cls":1,"dfl":1,"total":{total}}},"lr":0.01,"imgs_per_s":1,"eta_s":1}}"#)).unwrap();
    pub(super) fn make_epoch_map(epoch: u32, map50_95: f32) -> Epoch => serde_json::from_str(&format!(r#"{{"epoch":{epoch},"train_loss":{{"box":1,"cls":1,"dfl":1,"total":3}},"val":{{"map50":0.1,"map50_95":{map50_95},"precision":0.1,"recall":0.1,"per_class":[]}},"duration_s":1}}"#)).unwrap();
    pub(super) fn make_epoch(epoch: u32) -> Epoch => make_epoch_map(epoch, 0.05);
    pub(super) fn record_ev(ev: RunEvent) -> String => folo_vision::train::event_record(&ev).to_string();
    pub(super) fn step_ev(epoch: u32, step: u64, total: f32) -> String => record_ev(RunEvent::Step(make_step(epoch, step, total)));
    pub(super) fn epoch_ev(epoch: u32) -> String => record_ev(RunEvent::Epoch(make_epoch(epoch)));
    pub(super) fn status_ev(status: RunStatus) -> String => record_ev(RunEvent::Status(StatusEvent::new(status, None)));
    fn queued_file(id: &str, config: TrainConfig) -> RunFile => { let epochs = config.epochs; RunFile::queued(id.into(), config, sample_dataset(), None, false, epochs, None, 0, "cpu".into(), None, Default::default()) };
    fn step_ids(runs: &Runs, id: &str, q: MetricsQuery) -> Vec<u64> => runs.metrics(id, &q).unwrap().steps.into_iter().map(|s| s.step).collect();
}

pub(crate) fn write_valid_checkpoint(path: &Path, epoch: u64, best_epoch_zero_based: i64, best_fitness: f64) {
    use folo_core::rng::Rng;
    use folo_nn::io::{
        BestState, CheckpointParts, FileKind, Metadata, ModelConfig, RngState, save_checkpoint,
    };
    use folo_nn::optim::{Sgd, StandardGroups};
    use folo_nn::{DecayKind, Linear, LrSchedule};
    let mut rng = Rng::seed(0);
    let model = Linear::new(2, 2, true, &mut rng);
    let optim = Sgd::new(StandardGroups::from_module(&model).into_groups(0.01, 0.9, 5e-4)).unwrap();
    let sched = LrSchedule::new(DecayKind::Cosine, 5, 2, 0.01, 0.0, 0.1, 0.8).unwrap();
    let meta = Metadata::new(FileKind::Checkpoint, ModelConfig::new("n", 1).unwrap(), vec!["box".into()], 64)
        .unwrap();
    let rng_state = RngState { seed: 0, streams: [("data".to_string(), Rng::seed(0))].into() };
    let train_cfg = json!({ "epochs": 5 });
    let parts = CheckpointParts {
        model: &model,
        ema: None,
        optimizer: &optim,
        schedule: &sched,
        rng: &rng_state,
        epoch,
        best: BestState { fitness: Some(best_fitness), epoch: best_epoch_zero_based },
        train_config: &train_cfg,
    };
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    save_checkpoint(path, &meta, &parts).unwrap();
}

fn stop_after_epoch(e: &RunEntry, epochs_done: u32) {
    std::fs::create_dir_all(e.dir.join("weights")).unwrap();
    std::fs::write(e.dir.join("weights/last.folo"), b"stub").unwrap();
    let mut st = e.state.lock().unwrap();
    (st.file.epochs_done, st.file.run.started) = (epochs_done, Some(now()));
    e.finish(&mut st, RunStatus::Stopped, None);
}

#[test]
fn metrics_dedup_cursors_cache_and_streaming_logs() {
    let (_dir, runs) = test_runs("runs-metrics-logs");
    let e = sample_run(&runs, "m");

    // Repeated steps on resume are replaced, and cursors never skip gaps in live tail.
    std::fs::write(
        e.metrics_path(),
        [
            step_ev(1, 1, 3.0),
            step_ev(1, 2, 3.0),
            epoch_ev(1),
            step_ev(2, 3, 3.0),
            step_ev(2, 3, 3.0),
            step_ev(2, 4, 3.0),
            epoch_ev(2),
        ]
        .join("\n"),
    )
    .unwrap();
    let m = read_metrics(&e.metrics_path());
    assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 3, 4]);
    assert_eq!(m.epochs.iter().map(|ep| ep.epoch).collect::<Vec<_>>(), [1, 2]);

    // Incremental cache parse + reset on rewrite + cursor gap handling.
    let e2 = sample_run(&runs, "c");
    std::fs::write(e2.metrics_path(), format!("{}\n{}", step_ev(1, 1, 3.0), step_ev(1, 2, 2.5))).unwrap();
    assert_eq!(
        (step_ids(&runs, e2.id(), MetricsQuery::default()), e2.metrics_cache.lock().unwrap().full_parses),
        (vec![1, 2], 1)
    );
    append_line(&e2.metrics_path(), "");
    append_line(&e2.metrics_path(), &step_ev(1, 3, 2.0));
    assert_eq!(
        (
            step_ids(&runs, e2.id(), MetricsQuery { after_step: Some(1), ..Default::default() }),
            e2.metrics_cache.lock().unwrap().full_parses
        ),
        (vec![2, 3], 1)
    );
    std::fs::write(e2.metrics_path(), format!("{}\n{}\n", step_ev(1, 1, 7.5), step_ev(1, 2, 2.5))).unwrap();
    let m3 = runs.metrics(e2.id(), &MetricsQuery::default()).unwrap();
    assert_eq!(
        (m3.steps.len(), m3.steps[0].loss.total, e2.metrics_cache.lock().unwrap().full_parses),
        (2, 7.5, 2)
    );
    for s in [2, 3, 5] {
        e2.on_event(&RunEvent::Step(make_step(1, s, 3.0)));
    }
    assert_eq!(step_ids(&runs, e2.id(), MetricsQuery::default()), [1, 2, 3, 5]);
    assert_eq!(
        step_ids(&runs, e2.id(), MetricsQuery { after_step: Some(0), ..Default::default() }),
        [1, 2, 3]
    );
    assert_eq!(step_ids(&runs, e2.id(), MetricsQuery { after_step: Some(2), ..Default::default() }), [3]);

    // Streaming logs skip corrupt lines and handle cursors, tails, and empty ranges.
    let lj = |i: usize| {
        serde_json::to_string(&LogLine {
            t: format!("2026-01-01T00:00:{i:02}Z"),
            level: LogLevel::Info,
            message: format!("msg \"quoted\" #{i}"),
        })
        .unwrap()
    };
    let content = format!(
        "{}\n\nnot-json\n{}\r\n{{\"t\":123,\"level\":\"info\",\"message\":\"bad\"}}\n{}\n{}\n{}",
        lj(0),
        lj(1),
        lj(2),
        lj(3),
        lj(4)
    );
    std::fs::write(e.dir.join("log.jsonl"), content).unwrap();
    let tail = runs.logs(e.id(), &LogsQuery::last(2)).unwrap();
    assert_eq!(
        (tail.total, tail.lines.iter().map(|l| l.message.as_str()).collect::<Vec<_>>()),
        (5, vec!["msg \"quoted\" #3", "msg \"quoted\" #4"])
    );
    let page = runs.logs(e.id(), &LogsQuery { limit: 2, after: Some(1) }).unwrap();
    assert_eq!(
        (page.total, page.lines.iter().map(|l| l.message.as_str()).collect::<Vec<_>>()),
        (5, vec!["msg \"quoted\" #1", "msg \"quoted\" #2"])
    );
    assert_eq!(
        (
            runs.logs(e.id(), &LogsQuery::last(0)).unwrap().total,
            runs.logs(e.id(), &LogsQuery::last(0)).unwrap().lines.len()
        ),
        (5, 0)
    );
    let past = runs.logs(e.id(), &LogsQuery { limit: 10, after: Some(99) }).unwrap();
    assert_eq!((past.total, past.lines.len()), (5, 0));
}

#[test]
fn resumed_mid_epoch_metrics_prefer_live_tail_and_handle_torn_lines() {
    let (_dir, runs) = test_runs("runs-resumed-tail");
    let e = sample_run(&runs, "r");
    let config = e.run().config.clone();
    let initial = [
        status_ev(RunStatus::Running),
        step_ev(1, 1, 3.0),
        step_ev(1, 2, 2.5),
        epoch_ev(1),
        step_ev(2, 3, 9.0),
        step_ev(2, 4, 8.0),
        status_ev(RunStatus::Stopped),
    ];
    std::fs::write(e.metrics_path(), initial.join("\n") + "\n").unwrap();
    stop_after_epoch(&e, 1);
    let stopped = runs.metrics(e.id(), &MetricsQuery::default()).unwrap();
    assert_eq!(
        (stopped.steps.iter().map(|s| s.step).collect::<Vec<_>>(), stopped.steps[2].loss.total),
        (vec![1, 2, 3, 4], 9.0)
    );

    runs.restart(&e, config.clone(), None, None).unwrap();
    assert_eq!(step_ids(&runs, e.id(), MetricsQuery::default()), [1, 2]);

    append_line(&e.metrics_path(), &status_ev(RunStatus::Running));
    e.on_event(&RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
    e.on_event(&RunEvent::Step(make_step(2, 3, 2.0)));
    let full = runs.metrics(e.id(), &MetricsQuery::default()).unwrap();
    assert_eq!(
        (full.steps.iter().map(|s| s.step).collect::<Vec<_>>(), full.steps[2].loss.total),
        (vec![1, 2, 3], 2.0)
    );
    let polled = runs.metrics(e.id(), &MetricsQuery { after_step: Some(2), ..Default::default() }).unwrap();
    assert_eq!(
        (polled.steps.iter().map(|s| s.step).collect::<Vec<_>>(), polled.steps[0].loss.total),
        (vec![3], 2.0)
    );

    e.on_event(&RunEvent::Step(make_step(2, 5, 1.5)));
    let full = runs.metrics(e.id(), &MetricsQuery::default()).unwrap();
    assert_eq!(
        (full.steps.iter().map(|s| s.step).collect::<Vec<_>>(), full.steps[2].loss.total),
        (vec![1, 2, 3, 5], 2.0)
    );
    assert_eq!(step_ids(&runs, e.id(), MetricsQuery { after_step: Some(2), ..Default::default() }), [3]);

    for line in [step_ev(2, 3, 2.0), step_ev(2, 4, 1.8), epoch_ev(2)] {
        append_line(&e.metrics_path(), &line);
    }
    e.on_event(&RunEvent::Epoch(make_epoch(2)));
    let done = runs.metrics(e.id(), &MetricsQuery::default()).unwrap();
    assert_eq!(
        (done.steps.iter().map(|s| s.step).collect::<Vec<_>>(), done.steps[2].loss.total),
        (vec![1, 2, 3, 4], 2.0)
    );
    assert_eq!(done.epochs.iter().map(|ep| ep.epoch).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(step_ids(&runs, e.id(), MetricsQuery { after_step: Some(2), ..Default::default() }), [3, 4]);

    // Torn last line before resume marker is newline-safe.
    let e2 = sample_run(&runs, "torn");
    let torn = format!(
        "{}\n{}\n{}\n{}\n{{\"event\":\"step\",\"epoch\":2,\"step\":3",
        status_ev(RunStatus::Running),
        step_ev(1, 1, 3.0),
        epoch_ev(1),
        step_ev(2, 2, 9.0)
    );
    std::fs::write(e2.metrics_path(), torn).unwrap();
    stop_after_epoch(&e2, 1);
    runs.restart(&e2, config, None, None).unwrap();
    assert_eq!(step_ids(&runs, e2.id(), MetricsQuery::default()), [1]);
    append_line(&e2.metrics_path(), &status_ev(RunStatus::Running));
    e2.on_event(&RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
    e2.on_event(&RunEvent::Step(make_step(2, 2, 2.0)));
    let live = runs.metrics(e2.id(), &MetricsQuery::default()).unwrap();
    assert_eq!(
        (live.steps.iter().map(|s| s.step).collect::<Vec<_>>(), live.steps[1].loss.total),
        (vec![1, 2], 2.0)
    );
}

#[test]
fn enqueue_stop_lifecycle_and_concurrent_append_and_queue_snapshot() {
    // Concurrent appends stay whole JSON lines.
    let dir = TestDir::new("runs-append");
    let path = dir.join("log.jsonl");
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let path = path.clone();
            std::thread::spawn(move || {
                for i in 0..500 {
                    append_line(&path, &format!(r#"{{"thread":{t},"line":{i},"pad":"{}"}}"#, "x".repeat(64)));
                }
            })
        })
        .collect();
    hs.into_iter().for_each(|t| t.join().unwrap());
    let text = std::fs::read_to_string(&path).unwrap();
    let whole = text.lines().filter(|l| serde_json::from_str::<serde_json::Value>(l).is_ok()).count();
    assert_eq!((whole, text.lines().count()), (2000, 2000));

    // Late stop completes cleanly; stop before enqueue stays out of queue; enqueue after shutdown refuses.
    let (rdir, runs) = test_runs("runs-lifecycle");
    let e = sample_run(&runs, "late-stop");
    assert!(e.claim(0));
    e.on_event(&RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
    e.execute(|| {
        e.on_event(&RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
        assert_eq!(runs.stop(e.id()).unwrap().status, RunStatus::Stopping);
        Ended::Finished
    });
    assert_eq!(runs.snapshot(e.id()).unwrap().status, RunStatus::Completed);
    assert_eq!(
        runs.logs(e.id(), &LogsQuery::last(10)).unwrap().lines.last().unwrap().message,
        STOP_REQUESTED
    );

    let e2 = sample_run(&runs, "stop-before-enqueue");
    let cfg = e2.run().config.clone();
    runs.stop(e2.id()).unwrap();
    let (_, attempt) = runs.restart(&e2, cfg, None, None).unwrap();
    assert_eq!(runs.stop(e2.id()).unwrap().status, RunStatus::Stopped);
    runs.enqueue(&e2, attempt).unwrap();
    let run2 = runs.snapshot(e2.id()).unwrap();
    assert_eq!((run2.status, run2.queue_position), (RunStatus::Stopped, None));
    assert!(!runs.busy() && !*runs.worker.lock().unwrap());
    assert!(
        runs.logs(e2.id(), &LogsQuery::last(10))
            .unwrap()
            .lines
            .last()
            .unwrap()
            .message
            .contains("stopped before it started")
    );

    let late_cfg: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1","name":"late"}"#).unwrap();
    std::fs::create_dir_all(rdir.join("run_late")).unwrap();
    let late =
        Arc::new(RunEntry::new("run_late".into(), rdir.join("run_late"), queued_file("run_late", late_cfg)));
    runs.list.write().unwrap().push(late.clone());
    runs.shutdown(None);
    let err = runs.enqueue(&late, 0).unwrap_err();
    assert_eq!((err.status, err.body.code.as_str()), (StatusCode::SERVICE_UNAVAILABLE, "shutting_down"));
    assert_eq!(late.run().status, RunStatus::Stopped);
    assert!(runs.queue.lock().unwrap().runs.is_empty() && !*runs.worker.lock().unwrap());
    assert!(
        runs.logs("run_late", &LogsQuery::last(10))
            .unwrap()
            .lines
            .iter()
            .any(|l| l.message.contains("not queued"))
    );

    // Listed queue positions are a single consistent snapshot under concurrent moves.
    let (qdir, qruns) = test_runs("runs-list");
    let qcfg: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1","name":"q"}"#).unwrap();
    let ids: Vec<String> = (0..4).map(|i| format!("run_q{i}")).collect();
    for id in &ids {
        std::fs::create_dir_all(qdir.join(id)).unwrap();
        let entry = Arc::new(RunEntry::new(id.clone(), qdir.join(id), queued_file(id, qcfg.clone())));
        qruns.list.write().unwrap().push(entry.clone());
        qruns.queue.lock().unwrap().runs.push_back(QueuedRun { entry, attempt: 0 });
    }
    let stop = Arc::new(AtomicBool::new(false));
    let mover = {
        let (runs, ids, stop) = (qruns.clone(), ids.clone(), stop.clone());
        std::thread::spawn(move || {
            for i in 0usize.. {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                runs.move_queued(
                    &ids[i % ids.len()],
                    if i % 2 == 0 { QueueMove::Top } else { QueueMove::Bottom },
                )
                .unwrap();
            }
        })
    };
    for _ in 0..300 {
        let mut places: Vec<u32> = qruns.list().iter().filter_map(|r| r.queue_position).collect();
        places.sort_unstable();
        assert_eq!(places, [1, 2, 3, 4]);
    }
    stop.store(true, Ordering::Relaxed);
    mover.join().unwrap();
}

#[test]
fn throughput_sampling_formatting_model_ids_and_failed_epoch() {
    let tp = Arc::new(Throughput::in_memory(Default::default()));
    let mut m = Measure {
        throughput: tp.clone(),
        key: TrainKey {
            device: crate::throughput::DeviceId { device: "cpu".into(), device_name: "a cpu".into() },
            arch: folo_api::Arch::N,
            imgsz: 64,
            batch: 4,
            amp: false,
        },
        train_images: 10,
        val_images: 2,
        epochs: 4,
        mosaic: true,
        close_mosaic_epochs: 1,
        device: folo_core::Device::Cpu,
        first: None,
        last_step: None,
    };
    for (e, s, ips, d) in [(1, 3, 5.0, 4.0), (2, 5, 7.0, 1.5), (3, 9, 10.0, 1.2), (4, 12, 20.0, 0.7)] {
        m.last_step = Some(Step { imgs_per_s: ips, steps_per_epoch: 3, ..make_step(e, s, 3.0) });
        m.epoch(&Epoch { duration_s: d, ..make_epoch(e) });
    }
    let rows = tp.file().training;
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!((r.mosaic.values.as_slice(), r.close_mosaic.values.as_slice()), (&[10.0][..], &[20.0][..]));
    assert!(
        r.val.values.len() == 2
            && r.val.values.iter().all(|v| (v - 10.0).abs() < 1e-6)
            && r.startup.is_empty()
    );

    assert_eq!(
        (run_model_id("run_7d1e", false), run_model_id("run_7d1e", true)),
        ("m_7d1e".into(), "m_7d1e-last".into())
    );
    let mut ep = make_epoch_map(3, 0.0734);
    (ep.train_loss.total, ep.duration_s) = (3.21449, 15.24);
    assert_eq!(super::entry::epoch_line(&ep, 5), "epoch 3/5: loss 3.214, mAP50-95 0.073, 15.2 s");

    let (_dir, runs) = test_runs("runs-failed-epoch");
    let e = sample_run(&runs, "f");
    e.on_event(&RunEvent::Step(make_step(2, 25, 3.0)));
    for (status, epoch) in [(RunStatus::Failed, 2), (RunStatus::Stopped, 1)] {
        let mut st = e.state.lock().unwrap();
        (st.file.epochs_done, st.file.run.epoch) = (1, 2);
        e.finish(&mut st, status, None);
        assert_eq!(st.file.run.epoch, epoch, "{status:?}");
    }
}

#[test]
fn a_resumed_run_records_the_time_it_was_not_training() {
    let (_dir, runs) = test_runs("runs-paused");
    let e = sample_run(&runs, "p");
    let config = e.run().config.clone();
    let t = unix_now().floor();
    let ended = |started: Option<f64>, finished: f64| {
        let mut st = e.state.lock().unwrap();
        (st.file.run.status, st.file.run.started, st.file.run.finished) =
            (RunStatus::Stopped, started.map(rfc3339), Some(rfc3339(finished)));
    };
    let near = |got: Option<f64>, want: f64, adds: f64| {
        let got = got.expect("paused_s set");
        let late = adds * (unix_now().floor() - t);
        assert!((want..=want + late).contains(&got), "paused_s {got}, want {want}..={}", want + late);
    };

    ended(None, t - 100.0);
    runs.restart(&e, config.clone(), None, None).unwrap();
    assert_eq!((e.run().paused_s, serde_json::to_value(e.run()).unwrap().get("paused_s")), (None, None));

    ended(Some(t - 40_000.0), t - 36_000.0);
    runs.restart(&e, config.clone(), None, None).unwrap();
    near(e.run().paused_s, 36_000.0, 1.0);
    e.state.lock().unwrap().file.resumed_at = Some(t - 60.0);
    e.on_event(&RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
    near(e.run().paused_s, 36_060.0, 2.0);
    assert_eq!(e.state.lock().unwrap().file.resumed_at, None);

    ended(Some(t - 40_000.0), t - 50.0);
    runs.restart(&e, config.clone(), None, None).unwrap();
    e.state.lock().unwrap().file.resumed_at = Some(t - 500.0);
    ended(Some(t - 40_000.0), t - 100.0);
    runs.restart(&e, config.clone(), None, None).unwrap();
    near(e.run().paused_s, 36_060.0 + 50.0 + 500.0, 4.0);

    let training = || {
        let r = e.run();
        let secs = |s: &Option<String>| s.as_deref().and_then(parse_rfc3339);
        secs(&r.finished).unwrap_or_else(|| unix_now().floor())
            - secs(&r.started).unwrap()
            - r.paused_s.unwrap()
    };
    let sixty = |got: f64| {
        let late = 2.0 * (unix_now().floor() - t) + 1.0;
        assert!((60.0 - late..=60.0 + late).contains(&got), "trained {got} s, want 60");
    };
    ended(Some(t - 7200.0), t - 7140.0);
    e.state.lock().unwrap().file.run.paused_s = None;
    runs.restart(&e, config.clone(), None, None).unwrap();
    {
        let mut st = e.state.lock().unwrap();
        (st.file.run.paused_s, st.file.resumed_at) = (Some(3540.0), Some(t - 3600.0));
    }
    sixty(training());
    runs.stop(e.id()).unwrap();
    assert_eq!((e.run().status, e.state.lock().unwrap().file.resumed_at), (RunStatus::Stopped, None));
    sixty(training());
    near(e.run().paused_s, 7140.0, 2.0);
    runs.restart(&e, config, None, None).unwrap();
    sixty(training());
}

#[test]
fn open_reloads_cloud_guard_dedups_copies_backfills_ema_and_resumes_legacy_long_name() {
    let open =
        |dir: &Path| Runs::open(dir.to_path_buf(), Arc::new(Throughput::in_memory(Default::default())));

    // Cloud run followed elsewhere cannot be deleted.
    let dir = TestDir::new("runs-delete-cloud");
    let c_cfg: TrainConfig = serde_json::from_str(
        r#"{"dataset_id":"ds_1","name":"c","compute":{"connection_id":"cc_1","offer_id":"o"}}"#,
    )
    .unwrap();
    let run_dir = dir.join("run_c");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::write(run_dir.join("run.json"), serde_json::to_vec(&queued_file("run_c", c_cfg)).unwrap())
        .unwrap();
    let runs = open(dir.path());
    let e = runs.delete("run_c").unwrap_err();
    assert_eq!((e.status, e.body.code.as_str()), (StatusCode::CONFLICT, "run_active"));
    assert!(
        e.body.message.contains("another FOLO process")
            && run_dir.join("run.json").is_file()
            && runs.get("run_c").is_ok()
    );
    runs.shutdown(None);

    // Copied run folders load only the canonical folder.
    let dir = TestDir::new("runs-copied");
    let cfg: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1","name":"orig"}"#).unwrap();
    let bytes = serde_json::to_vec(&queued_file("run_a", cfg)).unwrap();
    for folder in ["run_0", "run_a", "run_a - Copy"] {
        std::fs::create_dir_all(dir.join(folder)).unwrap();
        std::fs::write(dir.join(folder).join("run.json"), &bytes).unwrap();
    }
    let runs = open(dir.path());
    let list = runs.entries();
    assert_eq!((list.len(), list[0].dir()), (1, dir.join("run_a").as_path()));
    assert_eq!(std::fs::read(dir.join("run_0/run.json")).unwrap(), bytes);
    runs.shutdown(None);

    // Legacy resolved EMA backfill from config.json + exact f64 preservation + legacy 80-char name resume.
    let dir = TestDir::new("runs-resolved-ema-long");
    let tuned = folo_vision::TrainConfig { transfer: true, epochs: 100, ..Default::default() };
    let mut old_resolved = serde_json::to_value(tuned.resolved_train(205, 3)).unwrap();
    old_resolved.as_object_mut().unwrap().retain(|k, _| !k.starts_with("ema_"));
    let mut old_train = serde_json::to_value(&tuned).unwrap();
    old_train.as_object_mut().unwrap().remove("ema_run_fraction");
    let cfg: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1"}"#).unwrap();
    for (id, close_mosaic) in [("run_cm", Some(7)), ("run_nocm", None)] {
        let mut file = queued_file(id, cfg.clone());
        let mut resolved = old_resolved.clone();
        resolved["close_mosaic"] = json!(close_mosaic);
        file.run.resolved = Some(serde_json::from_value(resolved).unwrap());
        let rd = dir.join(id);
        std::fs::create_dir_all(&rd).unwrap();
        std::fs::write(rd.join("run.json"), serde_json::to_vec(&file).unwrap()).unwrap();
        std::fs::write(
            rd.join("config.json"),
            json!({ "resolved": old_resolved, "train": old_train, "close_mosaic_epochs": 10 }).to_string(),
        )
        .unwrap();
    }
    let exact_resolved = folo_api::ResolvedTrain {
        ema_decay: Some(1.0 - 1.0 / 11.0),
        ema_tau: Some(2.2),
        ..folo_vision::TrainConfig { transfer: true, epochs: 11, ..Default::default() }.resolved_train(64, 3)
    };
    let mut short = queued_file("run_short", cfg);
    short.run.resolved = Some(exact_resolved.clone());
    std::fs::create_dir_all(dir.join("run_short")).unwrap();
    std::fs::write(dir.join("run_short/run.json"), serde_json::to_vec(&short).unwrap()).unwrap();

    let long_name = "n".repeat(80);
    let long_cfg: TrainConfig =
        serde_json::from_value(json!({ "dataset_id": "ds_1", "name": long_name })).unwrap();
    let mut long_file = queued_file("run_long", long_cfg.clone());
    long_file.dataset.path = dir.to_string_lossy().into_owned();
    std::fs::create_dir_all(dir.join("run_long")).unwrap();
    std::fs::write(dir.join("run_long/run.json"), serde_json::to_vec(&long_file).unwrap()).unwrap();

    let runs = open(dir.path());
    for (id, close_mosaic) in [("run_cm", 7), ("run_nocm", 10)] {
        let r = runs.get(id).unwrap().run().resolved.unwrap();
        assert_eq!(
            (r.ema_decay, r.ema_tau, r.close_mosaic),
            (Some(folo_nn::EMA_DECAY), Some(folo_nn::EMA_TAU), Some(close_mosaic))
        );
    }
    assert_eq!(
        runs.get("run_short").unwrap().run().resolved.unwrap().ema_decay.map(f64::to_bits),
        exact_resolved.ema_decay.map(f64::to_bits)
    );
    let fields = serde_json::to_value(&long_cfg).unwrap().as_object().unwrap().clone();
    let (e, wanted, max_retries) = runs.resume_config("run_long", &fields).unwrap();
    assert_eq!(wanted.name, long_name);
    assert_eq!(runs.restart(&e, wanted, None, max_retries).unwrap().0.name, long_name);
    runs.shutdown(None);
}

#[test]
fn a_run_left_training_ends_when_it_last_trained() {
    let dir = TestDir::new("runs-killed");
    let open = || Runs::open(dir.to_path_buf(), Arc::new(Throughput::in_memory(Default::default())));
    let runs = open();
    let e = sample_run(&runs, "k");
    let config = e.run().config.clone();
    let t = unix_now().floor();
    let running = |alive: Option<f64>, resumed: Option<f64>| {
        let mut st = e.state.lock().unwrap();
        (
            st.file.run.status,
            st.file.run.started,
            st.file.run.finished,
            st.file.alive_at,
            st.file.resumed_at,
        ) = (RunStatus::Running, Some(rfc3339(t - 1000.0)), None, alive, resumed);
        e.persist(&st);
    };
    let after_restart = || {
        let run = open().get(e.id()).unwrap().run();
        assert_eq!((run.status, run.error_code.as_deref()), (RunStatus::Stopped, Some("interrupted")));
        run
    };

    running(None, None);
    e.on_event(&RunEvent::Step(make_step(1, 1, 3.0)));
    let near_now = |at: f64| assert!((t..=unix_now()).contains(&at), "alive_at {at}, now {t}");
    near_now(e.state.lock().unwrap().file.alive_at.unwrap());

    let on_disk = || {
        serde_json::from_slice::<RunFile>(&std::fs::read(e.dir.join("run.json")).unwrap())
            .unwrap()
            .alive_at
            .unwrap()
    };
    let log = RunEvent::Log(LogLine { t: now(), level: LogLevel::Info, message: "validating".into() });
    {
        let mut st = e.state.lock().unwrap();
        st.file.alive_at = Some(t + 3600.0);
        e.persist(&st);
        st.alive_written = Instant::now().checked_sub(ALIVE_EVERY);
    }
    let before = Instant::now();
    e.on_event(&log);
    near_now(on_disk());
    {
        let mut st = e.state.lock().unwrap();
        let written = st.alive_written.unwrap();
        assert!(written >= before);
        (st.alive_written, st.file.alive_at) = (Some(written + Duration::from_secs(3600)), Some(t - 50.0));
        e.persist(&st);
    }
    e.on_event(&log);
    assert_eq!(on_disk(), t - 50.0);
    near_now(e.state.lock().unwrap().file.alive_at.unwrap());

    running(Some(t - 900.0), None);
    assert_eq!(after_restart().finished.as_deref(), Some(rfc3339(t - 900.0).as_str()));

    running(None, None);
    let then = std::time::UNIX_EPOCH + Duration::from_secs_f64(t - 700.0);
    for f in ["run.json", "log.jsonl"] {
        std::fs::File::options().write(true).open(e.dir.join(f)).unwrap().set_modified(then).unwrap();
    }
    assert_eq!(after_restart().finished.as_deref(), Some(rfc3339(t - 700.0).as_str()));

    running(Some(t - 400.0), Some(t - 300.0));
    e.state.lock().unwrap().file.run.paused_s = Some(100.0);
    e.persist(&e.state.lock().unwrap());
    let runs = open();
    let e2 = runs.get(e.id()).unwrap();
    assert_eq!(e2.run().finished.as_deref(), Some(rfc3339(t - 300.0).as_str()));
    runs.restart(&e2, config, None, None).unwrap();
    let paused = e2.run().paused_s.unwrap();
    assert!((400.0..=400.0 + (unix_now().floor() - t)).contains(&paused));
}

#[test]
fn a_shutdown_that_ends_before_the_active_run_does_still_interrupts_it() {
    let dir = TestDir::new("runs-shutdown-cut");
    // Every `open` is the next start of the server: nothing reports the end of a run that was stopping.
    let open = || Runs::open(dir.to_path_buf(), Arc::new(Throughput::in_memory(Default::default())));
    let train = |runs: &Runs, e: &Arc<RunEntry>| {
        *runs.active.lock().unwrap() = Some(e.clone());
        let attempt = e.state.lock().unwrap().attempt;
        assert!(e.claim(attempt));
        e.on_event(&RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
    };
    let ended = |runs: &Runs, id: &str| {
        let run = runs.snapshot(id).unwrap();
        assert_eq!(run.status, RunStatus::Stopped);
        (run.error_code, runs.logs(id, &LogsQuery::last(1)).unwrap().lines.pop().unwrap().message)
    };

    let runs = open();
    let (client, server) = (sample_run(&runs, "client"), sample_run(&runs, "server"));
    train(&runs, &client);
    runs.stop(client.id()).unwrap();
    train(&runs, &server);
    runs.shutdown(None);

    let runs = open();
    let (code, log) = ended(&runs, client.id());
    assert!(code.is_none() && log.contains("it is stopped now"), "{code:?} {log}");
    let (code, log) = ended(&runs, server.id());
    assert!(code.as_deref() == Some("interrupted") && log.contains("resume the run"), "{code:?} {log}");

    // Resumed, and this time a client stops it.
    let server = runs.get(server.id()).unwrap();
    runs.restart(&server, server.run().config, None, None).unwrap();
    train(&runs, &server);
    runs.stop(server.id()).unwrap();
    assert_eq!(ended(&open(), server.id()).0, None);
}

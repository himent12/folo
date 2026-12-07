//! Trainer, EMA, auto-batch, distillation, assigner, detection loss, Wave 7, and pipeline hardening tests.

mod assign_loss;
mod auto_batch;
#[path = "../common/mod.rs"]
mod common;
mod distill;
mod harden;
mod wave7;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use common::{
    EventLog, StopAfter, assert_ckpts_eq, assert_in_bounds, assert_sorted_scores, ckpt_tensors, epochs_of,
    f32s, log_messages, micro_train_cfg, patch_safetensors_meta, pcfg, run_and_assert_resume_bit_exact,
    shapes_cfg, synth_train_data, train_opts,
};
use folo_api::{LogLevel, RunEvent, RunStatus};
use folo_core::no_grad;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, InMemoryDataset, Split};
use folo_nn::io::{ModelFile, Namespace};
use folo_nn::{Module, RunningStats};
use folo_test_support::{TestDir, TestFile};
use folo_vision::model::{FoloModel, HeadMode};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::{Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

type ParamWatch = Arc<Mutex<Option<(folo_core::Tensor, Vec<f32>)>>>;

pub(crate) fn shapes(train: usize, val: usize, imgsz: u32) -> SyntheticConfig {
    shapes_cfg(train, val, imgsz, 3, &["circle", "square"])
}
pub(crate) fn data(cfg: &SyntheticConfig) -> TrainData {
    synth_train_data(cfg)
}
pub(crate) fn micro_config(epochs: u32) -> TrainConfig {
    micro_train_cfg(epochs)
}
pub(crate) fn run_dir(name: &str) -> TestDir {
    TestDir::new(&format!("train-{name}"))
}
pub(crate) fn resume(p: impl AsRef<Path>, td: TrainData, opts: TrainOptions) -> Trainer {
    Trainer::resume(p, td, opts, ResumeOverrides::default()).unwrap()
}

fn resume_config() -> TrainConfig {
    TrainConfig {
        batch: 2,
        nbs: 4,
        warmup_epochs: 1.0,
        augment: AugmentConfig { close_mosaic: 1, ..AugmentConfig::default() },
        ..micro_config(2)
    }
}

fn stop_after_first_epoch() -> TrainOptions {
    let (opts, _) = train_opts(None);
    let stop = opts.stop.clone();
    TrainOptions {
        events: Some(Box::new(move |e| {
            if matches!(e, RunEvent::Epoch(_)) {
                stop.store(true, Ordering::Relaxed);
            }
        })),
        ..opts
    }
}

fn step_events(log: &EventLog) -> Vec<folo_api::Step> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|e| if let RunEvent::Step(s) = e { Some(*s) } else { None })
        .collect()
}

fn nonfinite_warns(log: &EventLog) -> usize {
    log.lock().unwrap().iter().filter(|e| matches!(e, RunEvent::Log(l) if l.level == LogLevel::Warn && l.message.contains("non-finite"))).count()
}

fn nonfinite_opts(w: ParamWatch, stop_after_epoch: bool, poison_on_step1: bool) -> (TrainOptions, EventLog) {
    let (opts, log) = train_opts(None);
    let (stop, sink) = (opts.stop.clone(), log.clone());
    let opts = TrainOptions {
        events: Some(Box::new(move |e| {
            let mut slot = w.lock().unwrap();
            if poison_on_step1
                && let (RunEvent::Step(s), Some((t, _))) = (e, slot.as_ref())
                && s.step == 1
            {
                let _g = no_grad();
                t.fill_assign(f32::NAN).unwrap();
            }
            if let RunEvent::Log(l) = e
                && l.level == LogLevel::Warn
                && l.message.contains("non-finite")
                && let Some((t, clean)) = slot.take()
            {
                let _g = no_grad();
                t.copy_from(&folo_core::Tensor::from_vec(clean, t.shape()).unwrap()).unwrap();
            }
            if stop_after_epoch && matches!(e, RunEvent::Epoch(_)) {
                stop.store(true, Ordering::Relaxed);
            }
            sink.lock().unwrap().push(e.clone());
        })),
        ..opts
    };
    (opts, log)
}

fn start_weights(dir: &str) -> TestFile {
    let start = TestFile::new(dir, "start.folo");
    Trainer::new(micro_config(1), data(&shapes(2, 1, 64)), train_opts(None).0)
        .unwrap()
        .save_checkpoint(&start)
        .unwrap();
    start
}

#[test]
fn micro_run_learns_checkpoints_and_resumes_bit_exactly() {
    let (ds, dir_a, dir_b) = (shapes(9, 2, 64), run_dir("a"), run_dir("b"));
    let (opts, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(resume_config(), data(&ds), opts).unwrap();
    let c = a.schedule().contract();
    assert_eq!((a.batches_per_epoch(), a.accumulate(), c.steps_per_epoch, c.warmup_iters), (5, 2, 3, 3));
    let sum_a = a.run().unwrap();
    assert_eq!((sum_a.status, sum_a.epochs_completed, a.schedule().step()), (RunStatus::Completed, 2, 6));

    let events = log_a.lock().unwrap().clone();
    assert!(matches!(events.first(), Some(RunEvent::Status(s)) if s.status == RunStatus::Running));
    assert!(matches!(events.last(), Some(RunEvent::Status(s)) if s.status == RunStatus::Completed));
    let steps = step_events(&log_a);
    assert_eq!(steps.iter().map(|s| s.step).collect::<Vec<_>>(), (1..=10).collect::<Vec<u64>>());
    assert!(
        steps.iter().all(|s| s.loss.total.is_finite()
            && s.lr.is_finite()
            && s.eta_s.is_finite()
            && s.imgs_per_s > 0.0)
    );
    assert_eq!((steps[0].lr, steps[9].lr), (0.0, (0.002f64 * 0.01) as f32));
    let epochs = epochs_of(&log_a);
    assert!(
        epochs.len() == 2 && epochs.iter().all(|e| e.train_loss.total.is_finite() && e.val.map50.is_finite())
    );

    let read_json =
        |p| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap() };
    let cfg = read_json(dir_a.join("config.json"));
    assert_eq!(
        (&cfg["optimizer"]["type"], &cfg["accumulate"]),
        (&serde_json::json!("adamw"), &serde_json::json!(2))
    );
    let records: Vec<serde_json::Value> = std::fs::read_to_string(dir_a.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        (
            records.iter().filter(|r| r["event"] == "step").count(),
            records.iter().filter(|r| r["event"] == "epoch").count()
        ),
        (10, 2)
    );
    assert_eq!(read_json(dir_a.join("samples/epoch_002.json"))["samples"].as_array().unwrap().len(), 2);

    let last = dir_a.join("weights/last.folo");
    let file = ModelFile::open(&last).unwrap();
    let ck = file.checkpoint().expect("last.folo is a checkpoint");
    assert_eq!((ck.epoch, ck.optim.step, ck.sched.step, ck.ema_updates), (2, 6, 6, Some(6)));
    assert_eq!(ck.train[folo_vision::train::CLOSE_MOSAIC_KEY], 1);
    assert!(
        file.has_ema() && !file.names(Namespace::Optim).is_empty() && file.metadata().classes == ds.classes
    );
    assert!(dir_a.join("weights/best.folo").is_file() && file.metadata().metrics.is_some());
    let (loaded, _) = FoloModel::from_file(&file, folo_nn::io::Purpose::Inference).unwrap();
    let (lt, et) = (loaded.named_tensors(), a.ema_model().unwrap().named_tensors());
    assert_eq!(lt.len(), et.len());
    for (t1, t2) in lt.iter().zip(&et) {
        assert_eq!((&t1.name, f32s(&t1.tensor)), (&t2.name, f32s(&t2.tensor)));
    }

    // B: stop after epoch 1, resume from last.folo, compare bit-exact.
    let opts = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&dir_b)).0 };
    let sb1 = Trainer::new(resume_config(), data(&ds), opts).unwrap().run().unwrap();
    assert_eq!((sb1.status, sb1.epochs_completed), (RunStatus::Stopped, 1));
    let (opts, log_b2) = train_opts(Some(&dir_b));
    let mut b = resume(dir_b.join("weights/last.folo"), data(&ds), opts);
    assert_eq!((b.epochs_completed(), b.schedule().step()), (1, 3));
    let sb2 = b.run().unwrap();
    assert_eq!((sb2.status, sb2.epochs_completed), (RunStatus::Completed, 2));
    let (ea, eb) = (&epochs[1], &epochs_of(&log_b2)[0]);
    assert_eq!((ea.epoch, ea.train_loss, &ea.val), (eb.epoch, eb.train_loss, &eb.val));
    assert_ckpts_eq(&last, &dir_b.join("weights/last.folo"), "micro resume");

    let p = Predictor::open(dir_a.join("weights/best.folo"), pcfg(64, 0.001, 300)).unwrap();
    assert!(p.model().is_fused());
    let sample = folo_data::synthetic::generate(&ds, 0).unwrap().image;
    let single = p.predict(&sample).unwrap();
    assert_eq!((single.width, single.height), (64, 64));
    assert_in_bounds(&single.detections, 64, 64, 0.0);
    assert_sorted_scores(&single.detections);
    assert!(single.timing.total_ms > 0.0);
    let batch = p.predict_batch(&[sample.clone(), sample]).unwrap();
    assert_eq!(
        (batch.len(), &batch[0].detections, batch[0].detections.len()),
        (2, &batch[1].detections, single.detections.len())
    );
    for (x, y) in batch[0].detections.iter().zip(&single.detections) {
        assert!(
            x.class == y.class && (x.score - y.score).abs() < 1e-5 && (x.bbox.x1 - y.bbox.x1).abs() < 1e-3
        );
    }
}

#[test]
fn schedule_numbers_match_the_spec() {
    use folo_nn::optim::OptimKind;
    let img = folo_data::Image::new(64, 64, [0; 3]);
    let samples = (0..800).map(|_| folo_data::Sample { image: img.clone(), boxes: vec![] }).collect();
    let classes: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
    let ds = Arc::new(InMemoryDataset { samples, classes: classes.clone(), split: Split::Train });
    let cfg = TrainConfig { epochs: 30, batch: 16, imgsz: 64, workers: 0, ..TrainConfig::default() };
    let td = TrainData { train: ds.clone(), val: ds, classes };
    let mk = |c| Trainer::new(c, td.clone(), TrainOptions::default()).unwrap();
    let t = mk(cfg.clone());
    let c = t.schedule().contract();
    assert_eq!(
        (
            t.batches_per_epoch(),
            t.accumulate(),
            c.steps_per_epoch,
            t.schedule().total_iters(),
            c.warmup_iters
        ),
        (50, 4, 13, 390, 39)
    );
    let floored = mk(TrainConfig { warmup_floor: 100, ..cfg.clone() });
    assert!(
        floored.schedule().contract().warmup_iters == 100
            && t.warnings().is_empty()
            && t.config().augment.close_mosaic_epochs(30) == 10
    );

    let short = mk(TrainConfig { epochs: 10, ..cfg });
    assert_eq!(
        (
            short.schedule().total_iters(),
            short.schedule().contract().warmup_iters,
            short.config().augment.close_mosaic_epochs(10)
        ),
        (130, 39, 5)
    );
    assert!(
        short.warnings().len() == 1
            && short.warnings()[0].contains("130 optimizer steps")
            && short.warnings()[0].contains("16 epochs")
    );
    let o = t.optimizer();
    assert_eq!((o.kind, o.lr0, o.momentum, o.warmup_bias_lr), (OptimKind::MuSgd, 0.01, 0.937, 0.1));

    let r =
        TrainConfig { epochs: 30, batch: 16, auto_rule: 3, ..Default::default() }.resolve_optimizer(2000, 4);
    assert_eq!((r.kind, r.lr0), (OptimKind::AdamW, 0.00125));
    let long = TrainConfig { epochs: 300, ..Default::default() };
    assert_eq!(long.resolve_optimizer(118_287, 80).kind, OptimKind::MuSgd);
    assert_eq!(TrainConfig { auto_rule: 2, ..long }.resolve_optimizer(118_287, 80).kind, OptimKind::Sgd);
}

#[test]
fn non_finite_batches_are_skipped_then_fail_the_run() {
    let (opts, log) = train_opts(None);
    let mut t =
        Trainer::new(TrainConfig { batch: 1, nbs: 1, ..micro_config(1) }, data(&shapes(12, 2, 64)), opts)
            .unwrap();
    {
        let _g = no_grad();
        t.model().backbone.stem.conv.weight.fill_assign(f32::NAN).unwrap();
    }
    let bufs = |t: &Trainer| t.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect::<Vec<_>>();
    let before = bufs(&t);
    assert_eq!(t.run().unwrap_err().code(), "training_failed");
    assert_eq!((t.nonfinite_streak(), t.schedule().step()), (folo_vision::train::MAX_NONFINITE_BATCHES, 0));
    assert_eq!(t.run().unwrap_err().code(), "invalid_config");
    assert_eq!(
        t.save_checkpoint(TestFile::new("train-never", "never.folo")).unwrap_err().code(),
        "invalid_config"
    );
    assert!(RunningStats::all_finite(t.model()).unwrap() && before == bufs(&t));
    assert_eq!(nonfinite_warns(&log), folo_vision::train::MAX_NONFINITE_BATCHES);
    let events = log.lock().unwrap();
    assert!(!events.iter().any(|e| matches!(e, RunEvent::Step(_))));
    assert!(
        matches!(events.last(), Some(RunEvent::Status(s)) if s.status == RunStatus::Failed && s.error.is_some())
    );
}

#[test]
fn trainer_is_send() {
    fn send<T: Send>() {}
    send::<Trainer>();
    send::<Predictor>();
}

#[test]
fn invalid_configs_are_rejected() {
    let ds = shapes(4, 1, 64);
    for (cfg, what) in [
        (TrainConfig { imgsz: 48, ..micro_config(1) }, "imgsz"),
        (TrainConfig { epochs: 0, ..micro_config(1) }, "epochs"),
        (TrainConfig { arch: "folo-q".into(), ..micro_config(1) }, "arch"),
        (TrainConfig { device: "tpu".into(), ..micro_config(1) }, "device"),
    ] {
        let err = Trainer::new(cfg, data(&ds), TrainOptions::default()).err().expect(what);
        assert!(err.code() == "invalid_config" && err.to_string().contains(what), "{what}: {err}");
    }
    let err = Trainer::new(
        TrainConfig { device: "gpu:3".into(), ..micro_config(1) },
        data(&ds),
        TrainOptions::default(),
    )
    .err()
    .unwrap();
    assert!(err.code() == "device_not_found" && err.to_string().contains("FOLO can use cpu"));
    let empty = Arc::new(InMemoryDataset { samples: vec![], classes: vec!["a".into()], split: Split::Train });
    let err = Trainer::new(
        micro_config(1),
        TrainData { train: empty.clone(), val: empty, classes: vec!["a".into()] },
        TrainOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(err.code(), "invalid_dataset");
}

#[test]
fn micro_run_loss_decreases() {
    let (opts, log) = train_opts(None);
    Trainer::new(
        TrainConfig { nbs: 4, imgsz: 128, ema: false, ..micro_config(10) },
        data(&shapes(4, 1, 128)),
        opts,
    )
    .unwrap()
    .run()
    .unwrap();
    let losses: Vec<f32> = epochs_of(&log).iter().map(|e| e.train_loss.total).collect();
    assert!(
        losses[losses.len() - 3..].iter().sum::<f32>() / 3.0 < 0.6 * losses[0],
        "loss must fall: {losses:?}"
    );
}

#[test]
fn stop_inside_an_epoch() {
    let dir = run_dir("stop");
    let (opts, log) = train_opts(Some(&dir));
    let (stop, sink) = (opts.stop.clone(), log.clone());
    let opts = TrainOptions {
        events: Some(Box::new(move |e| {
            if matches!(e, RunEvent::Step(_)) {
                stop.store(true, Ordering::Relaxed);
            }
            sink.lock().unwrap().push(e.clone());
        })),
        ..opts
    };
    let mut t = Trainer::new(micro_config(2), data(&shapes(8, 2, 64)), opts).unwrap();
    let s = t.run().unwrap();
    assert_eq!(
        (s.status, s.epochs_completed, s.last.is_none(), dir.join("weights/last.folo").exists()),
        (RunStatus::Stopped, 0, true, false)
    );
    assert_eq!(
        (t.run().unwrap_err().code(), t.save_checkpoint(dir.join("mid.folo")).unwrap_err().code()),
        ("invalid_config", "invalid_config")
    );
    assert!(
        matches!(log.lock().unwrap().last(), Some(RunEvent::Status(s)) if s.status == RunStatus::Stopped)
    );
}

/// docs/MODEL.md §10.4 overfit: `cargo test --release -p folo-vision --test train -- --ignored overfit`.
#[test]
#[ignore]
fn overfit_eight_images() {
    let ds = SyntheticConfig {
        classes: ["circle", "square", "triangle", "star"].map(String::from).to_vec(),
        ..shapes(8, 0, 320)
    };
    let train = Arc::new(SyntheticDataset::new(ds.clone(), Split::Train).unwrap());
    let (opts, log) = train_opts(None);
    let cfg = TrainConfig { epochs: 300, batch: 8, nbs: 8, imgsz: 320, patience: 1000, ..micro_config(300) };
    let s = Trainer::new(cfg, TrainData { train: train.clone(), val: train, classes: ds.classes }, opts)
        .unwrap()
        .run()
        .unwrap();
    let steps: Vec<f32> = step_events(&log).into_iter().map(|s| s.loss.total).collect();
    let last = epochs_of(&log).last().unwrap().clone();
    assert!(s.epochs_completed == 300 && steps[steps.len() - 1] < 0.25 * steps[0] && last.val.map50 > 0.95);
}

#[test]
fn non_finite_batch_recovers_and_resumes() {
    let (ds, root) = (shapes(8, 2, 64), run_dir("nan"));
    let run = |stop_after_epoch: bool| {
        let w: ParamWatch = Arc::default();
        let (opts, log) = nonfinite_opts(w.clone(), stop_after_epoch, false);
        let mut t = Trainer::new(TrainConfig { nbs: 4, ..micro_config(2) }, data(&ds), opts).unwrap();
        let weight = t.model().backbone.stem.conv.weight.clone();
        *w.lock().unwrap() = Some((weight.clone(), f32s(&weight)));
        {
            let _g = no_grad();
            weight.fill_assign(f32::NAN).unwrap();
        }
        let s = t.run().unwrap();
        (t, s, log)
    };
    let (a, sa, log_a) = run(false);
    assert_eq!((sa.status, sa.epochs_completed, a.schedule().step()), (RunStatus::Completed, 2, 3));
    assert!(RunningStats::all_finite(a.model()).unwrap());
    let steps: Vec<u64> = step_events(&log_a).into_iter().map(|s| s.step).collect();
    assert_eq!((steps, nonfinite_warns(&log_a)), (vec![2, 3, 4], 1));
    let last_a = root.join("a.folo");
    a.save_checkpoint(&last_a).unwrap();
    assert_eq!(ModelFile::open(&last_a).unwrap().checkpoint().unwrap().ema_updates, Some(3));

    let (b, sb, _) = run(true);
    assert_eq!((sb.status, sb.epochs_completed), (RunStatus::Stopped, 1));
    let (ckpt, resumed) = (root.join("b1.folo"), root.join("b2.folo"));
    b.save_checkpoint(&ckpt).unwrap();
    assert_eq!(ModelFile::open(&ckpt).unwrap().checkpoint().unwrap().sched.step, 1);
    assert_eq!(
        Trainer::resume(&ckpt, data(&shapes(12, 2, 64)), TrainOptions::default(), ResumeOverrides::default())
            .err()
            .unwrap()
            .code(),
        "invalid_dataset"
    );
    let mut r = resume(&ckpt, data(&ds), TrainOptions::default());
    r.run().unwrap();
    r.save_checkpoint(&resumed).unwrap();
    assert_ckpts_eq(&last_a, &resumed, "nan recovery resume");
}

#[test]
fn nonfinite_streak_crosses_a_checkpoint() {
    let (ds, w) = (shapes(8, 2, 64), ParamWatch::default());
    let (opts, log) = nonfinite_opts(w.clone(), false, true);
    let mut t = Trainer::new(TrainConfig { nbs: 4, ..micro_config(1) }, data(&ds), opts).unwrap();
    let weight = t.model().backbone.stem.conv.weight.clone();
    *w.lock().unwrap() = Some((weight.clone(), f32s(&weight)));
    t.run().unwrap();
    assert_eq!((t.nonfinite_streak(), t.schedule().step()), (1, 1));
    let ckpt = TestFile::new("train-streak", "last.folo");
    t.save_checkpoint(&ckpt).unwrap();
    assert_eq!(
        ModelFile::open(&ckpt)
            .unwrap()
            .metadata()
            .extra
            .get(folo_vision::train::NONFINITE_STREAK_KEY)
            .map(String::as_str),
        Some("1")
    );
    let r = resume(&ckpt, data(&ds), TrainOptions::default());
    assert!(r.nonfinite_streak() == 1 && nonfinite_warns(&log) > 0);
}

#[test]
fn resuming_an_early_stopped_run_trains_no_further() {
    let ds = shapes(8, 2, 64);
    let mut t =
        Trainer::new(TrainConfig { patience: 1, ..micro_config(3) }, data(&ds), train_opts(None).0).unwrap();
    let s = t.run().unwrap();
    assert_eq!((s.epochs_completed, s.early_stopped), (2, true));
    let ckpt = TestFile::new("train-patience", "last.folo");
    t.save_checkpoint(&ckpt).unwrap();
    let (opts, log) = train_opts(None);
    let mut r = resume(&ckpt, data(&ds), opts);
    let step = r.schedule().step();
    let s = r.run().unwrap();
    assert_eq!(
        (s.status, s.epochs_completed, s.early_stopped, r.schedule().step()),
        (RunStatus::Completed, 2, true, step)
    );
    assert!(step_events(&log).is_empty());
}

#[test]
fn resume_preserves_unknown_metadata() {
    let (ds, dir) = (shapes(8, 2, 64), run_dir("meta"));
    let mut t = Trainer::new(micro_config(1), data(&ds), TrainOptions::default()).unwrap();
    t.run().unwrap();
    let (last, tagged, again) = (dir.join("last.folo"), dir.join("tagged.folo"), dir.join("again.folo"));
    t.save_checkpoint(&last).unwrap();
    patch_safetensors_meta(&last, &tagged, |m| {
        m.insert("folo.dataset_hash".into(), "abc123".into());
    });
    resume(&tagged, data(&ds), TrainOptions::default()).save_checkpoint(&again).unwrap();
    assert_eq!(
        ModelFile::open(&again).unwrap().metadata().extra.get("folo.dataset_hash").map(String::as_str),
        Some("abc123")
    );
}

#[test]
fn musgd_runs_train_checkpoint_and_resume_with_either_head() {
    use folo_vision::train::MUSGD_CLS_LR_FACTOR;
    let (ds, root) = (shapes(4, 2, 64), run_dir("musgd"));
    let cls = |n: &str| n.starts_with("head.cls.") || n.starts_with("head.o2o.cls.");
    for head in [HeadMode::O2m, HeadMode::O2o] {
        let cfg = TrainConfig { optimizer: OptimizerChoice::Musgd, lr0: 0.01, head, ..resume_config() };
        let (opts, log_a) = train_opts(None);
        let mut a = Trainer::new(cfg.clone(), data(&ds), opts).unwrap();
        let lr0 = a.optimizer().lr0;
        assert_eq!(
            a.param_groups().iter().map(|g| g.name.as_str()).collect::<Vec<_>>(),
            ["decay", "decay.cls", "bn", "bn.cls", "bias", "bias.cls"]
        );
        let mut muon = 0;
        for g in a.param_groups() {
            let boosted = g.name.ends_with(".cls");
            assert!((g.base_lr - if boosted { lr0 * MUSGD_CLS_LR_FACTOR } else { lr0 }).abs() < 1e-12);
            for (n, p) in &g.params {
                assert_eq!(cls(n), boosted, "{head:?}: {n} in {}", g.name);
                muon += usize::from(g.name.starts_with("decay") && matches!(p.rank(), 2 | 4));
            }
        }
        assert_eq!(
            a.param_groups().iter().flat_map(|g| &g.params).any(|(n, _)| n.starts_with("head.o2o.cls.")),
            head == HeadMode::O2o
        );
        let sum = a.run().unwrap();
        assert_eq!((sum.status, sum.epochs_completed), (RunStatus::Completed, 2));
        let epochs = epochs_of(&log_a);
        assert!(epochs.iter().all(|e| e.train_loss.total.is_finite() && e.train_loss.total > 0.0));
        let (last, ckpt, resumed) = (root.join("a.folo"), root.join("b1.folo"), root.join("b2.folo"));
        a.save_checkpoint(&last).unwrap();
        assert!(
            muon > 0
                && ckpt_tensors(&last).iter().filter(|(n, _)| n.ends_with(".muon_buffer")).count() == muon
        );

        let mut b = Trainer::new(cfg.clone(), data(&ds), stop_after_first_epoch()).unwrap();
        let s1 = b.run().unwrap();
        assert_eq!((s1.status, s1.epochs_completed), (RunStatus::Stopped, 1));
        b.save_checkpoint(&ckpt).unwrap();
        let (opts, log_b) = train_opts(None);
        let mut r = resume(&ckpt, data(&ds), opts);
        assert_eq!(
            (r.model().has_o2o(), r.optimizer().kind),
            (head == HeadMode::O2o, folo_nn::optim::OptimKind::MuSgd)
        );
        r.run().unwrap();
        let (ea, eb) = (&epochs[1], &epochs_of(&log_b)[0]);
        assert_eq!((ea.epoch, ea.train_loss, &ea.val), (eb.epoch, eb.train_loss, &eb.val), "{head:?}");
        r.save_checkpoint(&resumed).unwrap();
        assert_ckpts_eq(&last, &resumed, &format!("musgd {head:?}"));

        if head == HeadMode::O2o {
            assert_eq!(ModelFile::open(&last).unwrap().metadata().config.head, "o2o");
            let m = FoloModel::open(&last).unwrap();
            assert!(m.has_o2o() && m.head_mode() == HeadMode::O2o);
            let init =
                FoloModel::with_rng(m.config().clone(), &mut folo_core::rng::Rng::seed(cfg.seed)).unwrap();
            let get = |m: &FoloModel, n: &str| f32s(&m.state().into_iter().find(|(k, _)| k == n).unwrap().1);
            assert_ne!(get(&m, "head.o2o.cls.p3.out.weight"), get(&init, "head.o2o.cls.p3.out.weight"));
            let p = Predictor::open(&last, pcfg(64, 0.001, 300)).unwrap();
            assert_eq!(p.model().head_mode(), HeadMode::O2o);
            assert_sorted_scores(
                &p.predict(&folo_data::synthetic::generate(&ds, 0).unwrap().image).unwrap().detections,
            );
        }
    }
}

#[test]
fn o2o_attached_epochs_switch_at_the_boundary() {
    let ds = shapes(1, 1, 64);
    let cfg = TrainConfig {
        head: HeadMode::O2o,
        o2o_attached_epochs: 2,
        batch: 1,
        nbs: 1,
        ema: false,
        ..micro_config(3)
    };
    let ckpt = TestFile::new("train-o2o-attached", "last.folo");
    let mut t = Trainer::new(cfg, data(&ds), stop_after_first_epoch()).unwrap();
    assert!(t.run().unwrap().epochs_completed == 1 && !t.model().head.o2o_detach);
    t.save_checkpoint(&ckpt).unwrap();
    let mut t = resume(&ckpt, data(&ds), stop_after_first_epoch());
    assert!(
        t.model().head.o2o_detach && t.run().unwrap().epochs_completed == 2 && !t.model().head.o2o_detach
    );
    t.save_checkpoint(&ckpt).unwrap();
    let mut t = resume(&ckpt, data(&ds), train_opts(None).0);
    assert!(t.run().unwrap().epochs_completed == 3 && t.model().head.o2o_detach);
}

#[test]
fn o2o_branch_takes_the_runs_assigner_settings() {
    use folo_vision::assign::TalConfig;
    use folo_vision::loss::LossConfig;
    let ds = shapes(4, 1, 64);
    let base = TrainConfig {
        head: HeadMode::O2o,
        device: "cpu".into(),
        batch: 4,
        nbs: 4,
        ema: false,
        clip_grad_norm: 0.0,
        ..micro_config(1)
    };
    let o2o_w = |cfg: TrainConfig| {
        let mut t = Trainer::new(cfg, data(&ds), train_opts(None).0).unwrap();
        t.run().unwrap();
        t.model()
            .named_tensors()
            .into_iter()
            .filter(|x| x.name.starts_with("head.o2o."))
            .map(|x| f32s(&x.tensor))
            .collect::<Vec<_>>()
    };
    let custom = TrainConfig {
        loss: LossConfig { tal: TalConfig { beta: 0.0, ..TalConfig::default() }, ..base.loss },
        ..base.clone()
    };
    let plain = o2o_w(base);
    assert_ne!(o2o_w(custom.clone()), plain, "the branch ignored loss.tal.beta");
    assert_eq!(o2o_w(TrainConfig { o2o_keeps_tal: false, ..custom }), plain, "an old run's branch");
}

#[test]
fn auto_musgd_weights_follow_transfer_and_survive_resume() {
    use folo_nn::optim::{AUTO_MUSGD_SCRATCH_WEIGHTS, MuSgdWeights, OptimKind};
    let saved = |p: &Path| -> Option<MuSgdWeights> {
        let h = folo_nn::io::safetensors::Container::read_header(p).unwrap();
        let o: serde_json::Value = serde_json::from_str(&h.metadata.unwrap()["folo.optim"]).unwrap();
        o.get("musgd").map(|m| serde_json::from_value(m.clone()).unwrap())
    };
    let (ds, dir) = (shapes(2, 1, 64), run_dir("auto-transfer"));
    let cfg = TrainConfig { optimizer: OptimizerChoice::Auto, transfer: true, ..micro_config(2) };
    let check_ckpt = |t: &Trainer, name: &str, expect_transfer: bool, want_w: Option<MuSgdWeights>| {
        assert_eq!(t.config().transfer, expect_transfer);
        let (p, p2) = (dir.join(name), dir.join(format!("{name}.2")));
        t.save_checkpoint(&p).unwrap();
        assert_eq!(saved(&p), want_w);
        let r = resume(&p, data(&ds), train_opts(None).0);
        assert_eq!(r.config().transfer, expect_transfer);
        r.save_checkpoint(&p2).unwrap();
        assert_eq!(saved(&p2), want_w);
        p
    };
    let scratch = Trainer::new(cfg.clone(), data(&ds), train_opts(None).0).unwrap();
    assert_eq!(
        (scratch.optimizer().kind, scratch.optimizer().musgd),
        (OptimKind::MuSgd, AUTO_MUSGD_SCRATCH_WEIGHTS)
    );
    let start = check_ckpt(&scratch, "start.folo", false, Some(AUTO_MUSGD_SCRATCH_WEIGHTS));
    let opts = TrainOptions { weights: Some(start), ..train_opts(None).0 };
    let tuned = Trainer::new(TrainConfig { transfer: false, ..cfg }, data(&ds), opts).unwrap();
    assert_eq!(tuned.optimizer().musgd, MuSgdWeights::default());
    check_ckpt(&tuned, "tuned.folo", true, None);
}

#[test]
fn fine_tune_ema_window_follows_the_run_length() {
    let (start, ckpt) = (start_weights("train-ema-window"), TestFile::new("train-ema-window", "c.folo"));
    let saved = |t: &Trainer| -> (u64, u64) {
        t.save_checkpoint(&ckpt).unwrap();
        let c = ModelFile::open(&ckpt).unwrap().checkpoint().unwrap().ema.unwrap();
        (c.decay.to_bits(), c.tau.to_bits())
    };
    let build = |epochs: u32, weights: bool| {
        let opts =
            TrainOptions { weights: weights.then(|| start.path().to_path_buf()), ..train_opts(None).0 };
        Trainer::new(TrainConfig { epochs, nbs: 4, ..micro_config(1) }, data(&shapes(16, 1, 64)), opts)
            .unwrap()
    };
    let bits = |(d, t): (f64, f64)| (d.to_bits(), t.to_bits());
    let default = bits((folo_nn::EMA_DECAY, folo_nn::EMA_TAU));
    let short = build(100, true);
    assert_eq!((short.schedule().total_iters(), saved(&short)), (400, bits((0.99, 20.0))));
    let r = short.resolved_train();
    assert_eq!((r.ema_decay, r.ema_tau), (Some(0.99), Some(20.0)));
    let coco = build(10_000, true);
    assert_eq!((coco.schedule().total_iters(), saved(&coco)), (40_000, default));
    assert_eq!(saved(&build(100, false)), default);
}

#[test]
fn a_resumed_fine_tune_continues_its_ema() {
    let (start, ds) = (start_weights("train-ema-resume"), shapes(4, 1, 64));
    let cfg =
        TrainConfig { batch: 2, nbs: 2, ema_run_fraction: 4.0, device: "cpu".into(), ..micro_config(2) };
    let opts =
        |dir: &Path| TrainOptions { weights: Some(start.path().to_path_buf()), ..train_opts(Some(dir)).0 };
    let (dir_a, dir_b) = (run_dir("ema-a"), run_dir("ema-b"));
    assert_eq!(
        Trainer::new(cfg.clone(), data(&ds), opts(&dir_a)).unwrap().run().unwrap().status,
        RunStatus::Completed
    );
    let sum = Trainer::new(
        cfg,
        data(&ds),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..opts(&dir_b) },
    )
    .unwrap()
    .run()
    .unwrap();
    assert_eq!((sum.status, sum.epochs_completed), (RunStatus::Stopped, 1));

    // Strip `ema_run_fraction` from `folo.train` and confirm resume still reports the stored EMA pair.
    let knob = dir_b.join("knob.folo");
    patch_safetensors_meta(&dir_b.join("weights/last.folo"), &knob, |map| {
        let mut train: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        train.as_object_mut().unwrap().remove("ema_run_fraction");
        map.insert("folo.train".into(), train.to_string());
    });
    let k = resume(&knob, data(&ds), train_opts(None).0);
    assert_eq!((k.resolved_train().ema_decay, k.resolved_train().ema_tau), (Some(0.9375), Some(3.2)));
    drop(k);

    let (last_a, last_b) = (dir_a.join("weights/last.folo"), dir_b.join("weights/last.folo"));
    assert_eq!(
        resume(&last_b, data(&ds), train_opts(Some(&dir_b)).0).run().unwrap().status,
        RunStatus::Completed
    );
    let c = ModelFile::open(&last_a).unwrap().checkpoint().unwrap().ema.unwrap();
    assert_eq!((c.decay, c.tau), (0.9375, 3.2));
    assert!(ckpt_tensors(&last_a).iter().any(|(n, _)| n.starts_with("ema.")));
    assert_ckpts_eq(&last_a, &last_b, "ema resume");
    assert_eq!(ModelFile::open(&last_b).unwrap().checkpoint().unwrap().ema.unwrap(), c);
}

#[test]
fn pc_pema_resumes_bit_exactly() {
    let ds = shapes(4, 1, 64);
    let cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        ema_mode: folo_nn::EmaMode::Power,
        device: "cpu".into(),
        ..micro_config(2)
    };
    let (dir_a, dir_b) = (run_dir("pema-a"), run_dir("pema-b"));
    let (log_a, _) =
        run_and_assert_resume_bit_exact(cfg.clone(), &data(&ds), &dir_a, &dir_b, "pc-pema resume");
    assert!(log_messages(&log_a).iter().any(|m| m.contains("EMA PC-PEMA")));

    let tr = Trainer::new(cfg.clone(), data(&ds), train_opts(None).0).unwrap();
    let api_res = cfg.resolved_train(4, 1);
    assert_eq!(
        (tr.resolved_train().ema_decay, tr.resolved_train().ema_tau, api_res.ema_decay, api_res.ema_tau),
        (None, None, None, None)
    );
    let mut cfg_json =
        serde_json::json!({ "resolved": api_res, "train": serde_json::to_value(&cfg).unwrap() });
    let back = folo_vision::train::ResolvedOptim::from_run_config(&cfg_json).unwrap();
    assert_eq!((back.ema_decay, back.ema_tau), (None, None));
    cfg_json["resolved"].as_object_mut().unwrap().retain(|k, _| !k.starts_with("ema_"));
    let back2 = folo_vision::train::ResolvedOptim::from_run_config(&cfg_json).unwrap();
    assert_eq!((back2.ema_decay, back2.ema_tau), (None, None));

    let (last_a, last_b) = (dir_a.join("weights/last.folo"), dir_b.join("weights/last.folo"));
    let ca = ModelFile::open(&last_a).unwrap().checkpoint().unwrap().ema.unwrap();
    assert!(ca.power.is_some());
    assert_eq!(ModelFile::open(&last_b).unwrap().checkpoint().unwrap().ema.unwrap(), ca);
}

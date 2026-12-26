//! Trainer, EMA, auto-batch, distillation, assigner, detection loss, Wave 7, and pipeline hardening tests.

mod assign_loss;
mod auto_batch;
mod aux_head;
#[path = "../common/mod.rs"]
mod common;
mod distill;
mod distill_weights;
mod epoch_snapshots;
mod harden;
mod normuon_frontier;
mod rfs;
mod soft_weights;
mod wave7;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use common::{
    EventLog, StopAfter, assert_ckpts_eq, assert_in_bounds, assert_sorted_scores, ckpt_tensors, epochs_of,
    f32s, log_messages, micro_train_cfg, module_bits, patch_safetensors_meta, pcfg,
    run_and_assert_resume_bit_exact, shapes_cfg, synth_train_data, train_opts,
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

// Compare the initial parameters with the state restored after the first epoch.
fn check_training_module(
    cfg: TrainConfig,
    data: &TrainData,
    dir_a: &Path,
    dir_b: &Path,
    tag: &str,
    prefix: &str,
    module: impl Fn(&Trainer) -> &dyn Module,
) -> (Vec<String>, Vec<String>) {
    let initial = std::cell::OnceCell::new();
    let (full, resumed) = common::run_and_assert_resume_bit_exact_with(
        cfg,
        data,
        dir_a,
        dir_b,
        tag,
        |t| {
            let branch = module(t);
            let names: Vec<_> =
                t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n.as_str())).collect();
            for (name, _) in branch.named_parameters() {
                assert!(names.contains(&name.as_str()), "{tag}: missing {prefix} param {name} in optimizer");
            }
            if let Some(ema) = t.ema_detector() {
                assert!(
                    !ema.named_tensors().iter().any(|nt| nt.name.starts_with(prefix)),
                    "{tag}: {prefix} in EMA"
                );
            }
            initial.set((module_bits(branch), module_bits(t.detector()))).unwrap();
        },
        |t| {
            let branch = module(t);
            let (before, student) = initial.get().unwrap();
            assert_ne!(&module_bits(branch), before, "{tag}: {prefix} weights must update");
            assert_ne!(&module_bits(t.detector()), student, "{tag}: student weights must update");
        },
    );
    (log_messages(&full), log_messages(&resumed))
}

// Check the unfused checkpoint against a fresh detector, and both export paths against its logits.
fn check_exports(ckpt: &Path, v2: bool, seed: u64) -> (std::path::PathBuf, usize) {
    use folo_nn::io::{FileKind, FloatDType, FoloFile};
    use folo_vision::model::{
        Detector,
        v2::{FoloV2Config, FoloV2Model},
    };
    let mut baseline = if v2 {
        Detector::from(FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap())
    } else {
        Detector::from(folo_vision::FoloModel::new(folo_nn::io::ModelConfig::new("n", 2).unwrap()).unwrap())
    };
    let params = baseline.num_parameters();
    baseline.fuse().unwrap();
    let det = Detector::open(ckpt).unwrap();
    assert_eq!(det.num_parameters(), params, "{ckpt:?}");
    assert_eq!(det.is_v2(), v2, "{ckpt:?}");
    assert!(!det.named_tensors().iter().any(|nt| nt.name.contains("aux_head")));
    let probe = folo_core::Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut folo_core::rng::Rng::seed(seed));
    let logits = |m: &Detector| {
        m.set_training(false);
        m.forward(&probe).unwrap().head.cls_raw
    };
    let want = logits(&Detector::open(ckpt).unwrap());
    let fused = ckpt.with_extension("fused.folo");
    let unfused = ckpt.with_extension("unfused.folo");
    FoloFile::open(ckpt).unwrap().export(&unfused, FloatDType::F32, false).unwrap();
    match &det {
        Detector::V1(m) => m.export(&fused, FloatDType::F32).unwrap(),
        Detector::V2(m) => m.export(&fused, FloatDType::F32).unwrap(),
    }
    for (path, count) in [(&fused, baseline.num_parameters()), (&unfused, params)] {
        let wf = ModelFile::open(path).unwrap();
        assert_eq!(wf.metadata().kind, FileKind::Weights, "{path:?}");
        assert!(wf.names(Namespace::AuxHead).is_empty(), "{path:?}");
        for name in ["aux_head", "distill_adapter"] {
            assert!(!wf.tensor_infos().iter().any(|i| i.name.contains(name)), "{path:?}: unexpected {name}");
        }
        let model = Detector::open(path).unwrap();
        assert_eq!(model.num_parameters(), count, "{path:?}");
        let diff = common::max_abs_diff(&want, &logits(&model));
        assert!(diff < 1e-4, "{path:?}: inference output diverged ({diff})");
    }
    (unfused, baseline.num_parameters())
}

fn resume_config() -> TrainConfig {
    TrainConfig {
        batch: 2,
        nbs: 4,
        warmup_epochs: 1.0,
        augment: AugmentConfig { close_mosaic: 1, ..Default::default() },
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
    assert!(steps.iter().all(|s| s.loss.total.is_finite() && s.lr.is_finite() && s.imgs_per_s > 0.0));
    assert_eq!((steps[0].lr, steps[9].lr), (0.0, (0.002f64 * 0.01) as f32));
    let epochs = epochs_of(&log_a);
    assert!(
        epochs.len() == 2 && epochs.iter().all(|e| e.train_loss.total.is_finite() && e.val.map50.is_finite())
    );

    let read_json =
        |p| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap() };
    let cfg_j = read_json(dir_a.join("config.json"));
    assert_eq!(
        (&cfg_j["optimizer"]["type"], &cfg_j["accumulate"]),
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
    let ck = file.checkpoint().unwrap();
    assert_eq!(
        (
            ck.epoch,
            ck.optim.step,
            ck.sched.step,
            ck.ema_updates,
            ck.train[folo_vision::train::CLOSE_MOSAIC_KEY].as_u64()
        ),
        (2, 6, 6, Some(6), Some(1))
    );
    assert!(
        file.has_ema()
            && !file.names(Namespace::Optim).is_empty()
            && dir_a.join("weights/best.folo").is_file()
    );
    let (loaded, _) = FoloModel::from_file(&file, folo_nn::io::Purpose::Inference).unwrap();
    assert!(
        loaded
            .named_tensors()
            .iter()
            .zip(a.ema_model().unwrap().named_tensors())
            .all(|(t1, t2)| t1.name == t2.name && f32s(&t1.tensor) == f32s(&t2.tensor))
    );

    let opts = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&dir_b)).0 };
    assert_eq!(Trainer::new(resume_config(), data(&ds), opts).unwrap().run().unwrap().epochs_completed, 1);
    let (opts, log_b2) = train_opts(Some(&dir_b));
    let mut b = resume(dir_b.join("weights/last.folo"), data(&ds), opts);
    assert_eq!((b.epochs_completed(), b.schedule().step()), (1, 3));
    assert_eq!(b.run().unwrap().epochs_completed, 2);
    let (ea, eb) = (&epochs[1], &epochs_of(&log_b2)[0]);
    assert_eq!((ea.epoch, ea.train_loss, &ea.val), (eb.epoch, eb.train_loss, &eb.val));
    assert_ckpts_eq(&last, &dir_b.join("weights/last.folo"), "micro resume");

    let p = Predictor::open(dir_a.join("weights/best.folo"), pcfg(64, 0.001, 300)).unwrap();
    let sample = folo_data::synthetic::generate(&ds, 0).unwrap().image;
    let single = p.predict(&sample).unwrap();
    assert!(p.model().is_fused() && (single.width, single.height) == (64, 64));
    assert_in_bounds(&single.detections, 64, 64, 0.0);
    assert_sorted_scores(&single.detections);
    let batch = p.predict_batch(&[sample.clone(), sample]).unwrap();
    assert_eq!(
        (batch.len(), &batch[0].detections, batch[0].detections.len()),
        (2, &batch[1].detections, single.detections.len())
    );
}

#[test]
fn schedule_config_validation_stop_early_stop_and_metadata_preservation() {
    use folo_nn::optim::OptimKind;
    fn send<T: Send>() {}
    send::<Trainer>();
    send::<Predictor>();

    let img = folo_data::Image::new(64, 64, [0; 3]);
    let samples =
        (0..800).map(|_| folo_data::Sample { image: img.clone(), boxes: vec![], weights: None }).collect();
    let classes: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
    let ds = Arc::new(InMemoryDataset { samples, classes: classes.clone(), split: Split::Train });
    let cfg = TrainConfig { epochs: 30, batch: 16, imgsz: 64, workers: 0, ..TrainConfig::default() };
    let td = TrainData { train: ds.clone(), val: ds, classes };
    let t = Trainer::new(cfg.clone(), td.clone(), TrainOptions::default()).unwrap();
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
    assert_eq!(
        Trainer::new(TrainConfig { warmup_floor: 100, ..cfg.clone() }, td.clone(), TrainOptions::default())
            .unwrap()
            .schedule()
            .contract()
            .warmup_iters,
        100
    );
    let short = Trainer::new(TrainConfig { epochs: 10, ..cfg }, td, TrainOptions::default()).unwrap();
    assert!(short.warnings().len() == 1 && short.warnings()[0].contains("130 optimizer steps"));
    assert_eq!((t.optimizer().kind, t.optimizer().lr0), (OptimKind::MuSgd, 0.01));
    assert_eq!(
        TrainConfig { epochs: 30, batch: 16, auto_rule: 3, ..Default::default() }
            .resolve_optimizer(2000, 4)
            .kind,
        OptimKind::AdamW
    );
    assert_eq!(
        TrainConfig { epochs: 300, auto_rule: 2, ..Default::default() }.resolve_optimizer(118_287, 80).kind,
        OptimKind::Sgd
    );

    let dss = shapes(4, 1, 64);
    let reject = |cfg, data, code, case: &str| {
        let err = Trainer::new(cfg, data, TrainOptions::default()).err().expect(case);
        assert_eq!(err.code(), code, "{case}: {err}");
    };
    for (bad, what) in [
        (TrainConfig { imgsz: 48, ..micro_config(1) }, "imgsz"),
        (TrainConfig { epochs: 0, ..micro_config(1) }, "epochs"),
        (TrainConfig { arch: "folo-q".into(), ..micro_config(1) }, "arch"),
        (TrainConfig { device: "tpu".into(), ..micro_config(1) }, "device"),
    ] {
        reject(bad, data(&dss), "invalid_config", what);
    }
    let gpu = TrainConfig { device: "gpu:3".into(), ..micro_config(1) };
    reject(gpu, data(&dss), "device_not_found", "missing GPU");
    let empty = Arc::new(InMemoryDataset { samples: vec![], classes: vec!["a".into()], split: Split::Train });
    let empty_data = TrainData { train: empty.clone(), val: empty, classes: vec!["a".into()] };
    reject(micro_config(1), empty_data, "invalid_dataset", "empty training split");

    // Stop inside an epoch
    let dir = run_dir("stop");
    let (opts, log) = train_opts(Some(&dir));
    let (stop, sink) = (opts.stop.clone(), log.clone());
    let mut ts = Trainer::new(
        micro_config(2),
        data(&shapes(8, 2, 64)),
        TrainOptions {
            events: Some(Box::new(move |e| {
                if matches!(e, RunEvent::Step(_)) {
                    stop.store(true, Ordering::Relaxed);
                }
                sink.lock().unwrap().push(e.clone());
            })),
            ..opts
        },
    )
    .unwrap();
    let ss = ts.run().unwrap();
    assert_eq!(
        (ss.status, ss.epochs_completed, dir.join("weights/last.folo").exists()),
        (RunStatus::Stopped, 0, false)
    );
    assert_eq!(
        (ts.run().unwrap_err().code(), ts.save_checkpoint(dir.join("mid.folo")).unwrap_err().code()),
        ("invalid_config", "invalid_config")
    );

    // Early-stopped run resumes cleanly without extra steps + unknown metadata preserved
    let ds8 = shapes(8, 2, 64);
    let mut tp =
        Trainer::new(TrainConfig { patience: 1, ..micro_config(3) }, data(&ds8), train_opts(None).0).unwrap();
    let sp = tp.run().unwrap();
    assert_eq!((sp.epochs_completed, sp.early_stopped), (2, true));
    let (ckpt, tagged, again) = (dir.join("p.folo"), dir.join("tag.folo"), dir.join("again.folo"));
    tp.save_checkpoint(&ckpt).unwrap();
    patch_safetensors_meta(&ckpt, &tagged, |m| {
        m.insert("folo.dataset_hash".into(), "abc123".into());
    });
    let (opts_r, log_r) = train_opts(None);
    let mut r = resume(&tagged, data(&ds8), opts_r);
    let sr = r.run().unwrap();
    assert!(sr.status == RunStatus::Completed && sr.early_stopped && step_events(&log_r).is_empty());
    r.save_checkpoint(&again).unwrap();
    assert_eq!(
        ModelFile::open(&again).unwrap().metadata().extra.get("folo.dataset_hash").map(String::as_str),
        Some("abc123")
    );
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
    assert!(
        s.epochs_completed == 300
            && steps[steps.len() - 1] < 0.25 * steps[0]
            && epochs_of(&log).last().unwrap().val.map50 > 0.95
    );
}

#[test]
fn non_finite_batches_skip_fail_recover_and_carry_streak_across_resume() {
    // Persistent NaN fails after MAX_NONFINITE_BATCHES without corrupting BN stats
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
    assert_eq!(
        (t.nonfinite_streak(), t.schedule().step(), nonfinite_warns(&log)),
        (folo_vision::train::MAX_NONFINITE_BATCHES, 0, folo_vision::train::MAX_NONFINITE_BATCHES)
    );
    assert!(
        RunningStats::all_finite(t.model()).unwrap()
            && before == bufs(&t)
            && t.run().unwrap_err().code() == "invalid_config"
    );

    // Transient NaN recovers and resumes bit-exact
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
    assert_eq!((sa.epochs_completed, a.schedule().step(), nonfinite_warns(&log_a)), (2, 3, 1));
    let (last_a, ckpt, resumed) = (root.join("a.folo"), root.join("b1.folo"), root.join("b2.folo"));
    a.save_checkpoint(&last_a).unwrap();
    let (b, sb, _) = run(true);
    assert_eq!(sb.epochs_completed, 1);
    b.save_checkpoint(&ckpt).unwrap();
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

    // Non-finite streak persists across checkpoint
    let w = ParamWatch::default();
    let (opts, _) = nonfinite_opts(w.clone(), false, true);
    let mut ts = Trainer::new(TrainConfig { nbs: 4, ..micro_config(1) }, data(&ds), opts).unwrap();
    let wt = ts.model().backbone.stem.conv.weight.clone();
    *w.lock().unwrap() = Some((wt.clone(), f32s(&wt)));
    ts.run().unwrap();
    let sckpt = root.join("streak.folo");
    ts.save_checkpoint(&sckpt).unwrap();
    assert_eq!(resume(&sckpt, data(&ds), TrainOptions::default()).nonfinite_streak(), 1);
}

#[test]
fn musgd_o2o_branch_and_transfer_weights_resume_bit_exactly() {
    use folo_nn::optim::{AUTO_MUSGD_SCRATCH_WEIGHTS, MuSgdWeights, OptimKind};
    use folo_vision::assign::TalConfig;
    use folo_vision::loss::LossConfig;
    use folo_vision::train::MUSGD_CLS_LR_FACTOR;

    let (ds, root) = (shapes(4, 2, 64), run_dir("musgd"));
    let cls = |n: &str| n.starts_with("head.cls.") || n.starts_with("head.o2o.cls.");
    for head in [HeadMode::O2m, HeadMode::O2o] {
        let cfg = TrainConfig { optimizer: OptimizerChoice::Musgd, lr0: 0.01, head, ..resume_config() };
        let (opts, log_a) = train_opts(None);
        let mut a = Trainer::new(cfg.clone(), data(&ds), opts).unwrap();
        let lr0 = a.optimizer().lr0;
        let mut muon = 0;
        for g in a.param_groups() {
            let boosted = g.name.ends_with(".cls");
            assert!((g.base_lr - if boosted { lr0 * MUSGD_CLS_LR_FACTOR } else { lr0 }).abs() < 1e-12);
            for (n, p) in &g.params {
                assert_eq!(cls(n), boosted);
                muon += usize::from(g.name.starts_with("decay") && matches!(p.rank(), 2 | 4));
            }
        }
        assert_eq!(a.run().unwrap().epochs_completed, 2);
        let (last, ckpt, resumed) = (root.join("a.folo"), root.join("b1.folo"), root.join("b2.folo"));
        a.save_checkpoint(&last).unwrap();
        assert_eq!(ckpt_tensors(&last).iter().filter(|(n, _)| n.ends_with(".muon_buffer")).count(), muon);
        let mut b = Trainer::new(cfg, data(&ds), stop_after_first_epoch()).unwrap();
        assert_eq!(b.run().unwrap().epochs_completed, 1);
        b.save_checkpoint(&ckpt).unwrap();
        let (opts_b, log_b) = train_opts(None);
        let mut r = resume(&ckpt, data(&ds), opts_b);
        assert_eq!((r.model().has_o2o(), r.optimizer().kind), (head == HeadMode::O2o, OptimKind::MuSgd));
        r.run().unwrap();
        assert_eq!(epochs_of(&log_a)[1].train_loss, epochs_of(&log_b)[0].train_loss);
        r.save_checkpoint(&resumed).unwrap();
        assert_ckpts_eq(&last, &resumed, &format!("musgd {head:?}"));
        if head == HeadMode::O2o {
            let p = Predictor::open(&last, pcfg(64, 0.001, 300)).unwrap();
            assert_eq!(p.model().head_mode(), HeadMode::O2o);
            assert_sorted_scores(
                &p.predict(&folo_data::synthetic::generate(&ds, 0).unwrap().image).unwrap().detections,
            );
        }
    }

    // O2O attached epochs boundary + O2O branch respects loss.tal
    let ckpt_att = root.join("o2o-att.folo");
    let ds1 = shapes(1, 1, 64);
    let mut ta = Trainer::new(
        TrainConfig {
            head: HeadMode::O2o,
            o2o_attached_epochs: 2,
            batch: 1,
            nbs: 1,
            ema: false,
            ..micro_config(3)
        },
        data(&ds1),
        stop_after_first_epoch(),
    )
    .unwrap();
    assert!(ta.run().unwrap().epochs_completed == 1 && !ta.model().head.o2o_detach);
    ta.save_checkpoint(&ckpt_att).unwrap();
    let mut ta2 = resume(&ckpt_att, data(&ds1), stop_after_first_epoch());
    assert!(ta2.run().unwrap().epochs_completed == 2 && !ta2.model().head.o2o_detach);
    ta2.save_checkpoint(&ckpt_att).unwrap();
    let mut ta3 = resume(&ckpt_att, data(&ds1), train_opts(None).0);
    assert!(ta3.run().unwrap().epochs_completed == 3 && ta3.model().head.o2o_detach);

    let o2o_w = |cfg: TrainConfig| {
        let mut t = Trainer::new(cfg, data(&shapes(4, 1, 64)), train_opts(None).0).unwrap();
        t.run().unwrap();
        t.model()
            .named_tensors()
            .into_iter()
            .filter(|x| x.name.starts_with("head.o2o."))
            .map(|x| f32s(&x.tensor))
            .collect::<Vec<_>>()
    };
    let base_o2o = TrainConfig {
        head: HeadMode::O2o,
        batch: 4,
        nbs: 4,
        ema: false,
        clip_grad_norm: 0.0,
        ..micro_config(1)
    };
    let custom_tal = TrainConfig {
        loss: LossConfig { tal: TalConfig { beta: 0.0, ..Default::default() }, ..base_o2o.loss },
        ..base_o2o.clone()
    };
    let plain = o2o_w(base_o2o);
    assert!(
        o2o_w(custom_tal.clone()) != plain
            && o2o_w(TrainConfig { o2o_keeps_tal: false, ..custom_tal }) == plain
    );

    // Auto MuSGD scratch vs transfer weights survive resume
    let auto_cfg = TrainConfig { optimizer: OptimizerChoice::Auto, transfer: true, ..micro_config(2) };
    let scratch = Trainer::new(auto_cfg.clone(), data(&shapes(2, 1, 64)), train_opts(None).0).unwrap();
    assert_eq!(
        (scratch.optimizer().kind, scratch.optimizer().musgd, scratch.config().transfer),
        (OptimKind::MuSgd, AUTO_MUSGD_SCRATCH_WEIGHTS, false)
    );
    let sp = root.join("auto-start.folo");
    scratch.save_checkpoint(&sp).unwrap();
    let tuned = Trainer::new(
        TrainConfig { transfer: false, ..auto_cfg },
        data(&shapes(2, 1, 64)),
        TrainOptions { weights: Some(sp.clone()), ..train_opts(None).0 },
    )
    .unwrap();
    assert_eq!((tuned.optimizer().musgd, tuned.config().transfer), (MuSgdWeights::default(), true));
    let tp = root.join("auto-tuned.folo");
    tuned.save_checkpoint(&tp).unwrap();
    let r_sc = resume(&sp, data(&shapes(2, 1, 64)), train_opts(None).0);
    let r_tu = resume(&tp, data(&shapes(2, 1, 64)), train_opts(None).0);
    assert_eq!((r_sc.optimizer().musgd, r_sc.config().transfer), (AUTO_MUSGD_SCRATCH_WEIGHTS, false));
    assert_eq!((r_tu.optimizer().musgd, r_tu.config().transfer), (MuSgdWeights::default(), true));
}

#[test]
fn ema_window_resume_and_pc_pema_bit_exact_resume() {
    let (start, ds) = (start_weights("train-ema"), shapes(4, 1, 64));
    let ckpt = TestFile::new("train-ema", "c.folo");
    let saved_ema = |t: &Trainer| {
        t.save_checkpoint(&ckpt).unwrap();
        let c = ModelFile::open(&ckpt).unwrap().checkpoint().unwrap().ema.unwrap();
        (c.decay.to_bits(), c.tau.to_bits())
    };
    let build = |epochs: u32, weights: bool| {
        Trainer::new(
            TrainConfig { epochs, nbs: 4, ..micro_config(1) },
            data(&shapes(16, 1, 64)),
            TrainOptions { weights: weights.then(|| start.path().to_path_buf()), ..train_opts(None).0 },
        )
        .unwrap()
    };
    let default = (folo_nn::EMA_DECAY.to_bits(), folo_nn::EMA_TAU.to_bits());
    assert_eq!(saved_ema(&build(100, true)), (0.99f64.to_bits(), 20.0f64.to_bits()));
    assert_eq!((saved_ema(&build(10_000, true)), saved_ema(&build(100, false))), (default, default));

    // Fine-tune EMA resumes bit-exact even if ema_run_fraction is stripped from folo.train
    let cfg_ft = TrainConfig { batch: 2, nbs: 2, ema_run_fraction: 4.0, ..micro_config(2) };
    let opts =
        |dir: &Path| TrainOptions { weights: Some(start.path().to_path_buf()), ..train_opts(Some(dir)).0 };
    let (dir_a, dir_b) = (run_dir("ema-a"), run_dir("ema-b"));
    Trainer::new(cfg_ft.clone(), data(&ds), opts(&dir_a)).unwrap().run().unwrap();
    Trainer::new(
        cfg_ft,
        data(&ds),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..opts(&dir_b) },
    )
    .unwrap()
    .run()
    .unwrap();
    let knob = dir_b.join("knob.folo");
    patch_safetensors_meta(&dir_b.join("weights/last.folo"), &knob, |map| {
        let mut train: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        train.as_object_mut().unwrap().remove("ema_run_fraction");
        map.insert("folo.train".into(), train.to_string());
    });
    let r_knob = resume(&knob, data(&ds), train_opts(None).0);
    assert_eq!(
        (r_knob.resolved_train().ema_decay, r_knob.resolved_train().ema_tau),
        (Some(0.9375), Some(3.2))
    );
    resume(dir_b.join("weights/last.folo"), data(&ds), train_opts(Some(&dir_b)).0).run().unwrap();
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &dir_b.join("weights/last.folo"), "ema resume");

    // PC-PEMA bit-exact resume
    let pema_cfg = TrainConfig { batch: 2, nbs: 2, ema_mode: folo_nn::EmaMode::Power, ..micro_config(2) };
    let (pa, pb) = (run_dir("pema-a"), run_dir("pema-b"));
    let (log_p, _) = run_and_assert_resume_bit_exact(pema_cfg.clone(), &data(&ds), &pa, &pb, "pc-pema");
    assert!(log_messages(&log_p).iter().any(|m| m.contains("EMA PC-PEMA")));
    let ca = ModelFile::open(pa.join("weights/last.folo")).unwrap().checkpoint().unwrap().ema.unwrap();
    assert!(
        ca.power.is_some()
            && ModelFile::open(pb.join("weights/last.folo")).unwrap().checkpoint().unwrap().ema.unwrap()
                == ca
    );
    let back = folo_vision::train::ResolvedOptim::from_run_config(&serde_json::json!({ "resolved": pema_cfg.resolved_train(4, 1), "train": serde_json::to_value(&pema_cfg).unwrap() })).unwrap();
    assert_eq!((back.ema_decay, back.ema_tau), (None, None));
}

#[test]
fn mid_epoch_step_checkpointing_and_determinism() {
    use folo_nn::io::{FileKind, LoadOptions, Purpose, Source};
    use folo_vision::model::Detector;

    // 12 train images, batch 2, nbs 4 -> nb = 6 batches/epoch, accumulate = 2 -> 3 optimizer steps/epoch
    // (at batches 2, 4, 6). With save_every_steps = 2, only optimizer step 2 (batch 4/6) triggers.
    let ds = shapes(12, 2, 64);
    let base_cfg = TrainConfig { batch: 2, nbs: 4, ..micro_config(1) };
    let run = |dir: Option<&Path>, interval, ema| {
        let (opts, log) = train_opts(dir);
        let cfg = TrainConfig { save_every_steps: interval, ema, ..base_cfg.clone() };
        let mut t = Trainer::new(cfg, data(&ds), opts).unwrap();
        assert_eq!((t.batches_per_epoch(), t.accumulate()), (6, 2));
        let sum = t.run().unwrap();
        assert_eq!((sum.status, sum.epochs_completed, t.schedule().step()), (RunStatus::Completed, 1, 3));
        log
    };
    let dir_on = run_dir("step-ckpt-on");
    let dir_off = run_dir("step-ckpt-off");
    let log_on = run(Some(&dir_on), 2, base_cfg.ema);
    let log_off = run(Some(&dir_off), base_cfg.save_every_steps, base_cfg.ema);

    // save_every_steps = 0 writes no step.folo and emits no mid-epoch progress log.
    assert!(!dir_off.join("weights/step.folo").exists());
    assert!(!log_messages(&log_off).iter().any(|m| m.contains("saved weights/step.folo")));

    // Exactly one mid-epoch progress log at optimizer step 2 (batch 4/6), not raw micro-batch 2/6 or last batch 6/6.
    let progress = |log: &EventLog| {
        let messages: Vec<_> = log
            .lock()
            .unwrap()
            .iter()
            .filter_map(|e| match e {
                RunEvent::Log(l) if l.level == LogLevel::Info && l.message.contains("step 2:") => {
                    Some(l.message.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(messages.len(), 1, "logs: {:?}", log_messages(log));
        let msg = &messages[0];
        for needle in ["epoch 1 batch 4/6 step 2:", "loss box ", " cls ", " dfl ", "lr ", "img/s"] {
            assert!(msg.contains(needle), "missing {needle:?} in {msg:?}");
        }
        msg.contains("saved weights/step.folo")
    };
    assert!(progress(&log_on), "step 2 did not report saving weights");

    // weights/step.folo is a valid weights file with both live and ema.* tensors + metadata.
    let step_path = dir_on.join("weights/step.folo");
    assert!(step_path.is_file());
    let sf = ModelFile::open(&step_path).unwrap();
    assert_eq!(sf.metadata().kind, FileKind::Weights);
    assert!(sf.checkpoint().is_none() && sf.has_ema());
    assert!(sf.names(Namespace::Optim).is_empty() && sf.names(Namespace::Sched).is_empty());
    let meta = sf.metadata();
    for (key, value) in [("folo.epoch", "1"), (folo_vision::train::STEP_KEY, "2")] {
        assert_eq!(meta.extra.get(key).map(String::as_str), Some(value), "{key}");
    }
    assert_eq!(meta.classes, ["circle", "square"]);
    let det_open = Detector::open(&step_path).unwrap();
    assert_eq!(det_open.classes(), &["circle", "square"]);
    let (_, rep_inf) = Detector::from_file(&sf, Purpose::Inference).unwrap();
    let (det_tr, rep_tr) = Detector::from_file(&sf, Purpose::Training).unwrap();
    assert_eq!((rep_inf.source, rep_tr.source), (Source::Ema, Source::Model));
    det_tr.as_v1().unwrap().load(&sf, LoadOptions::strict(Purpose::Inference)).unwrap();

    // Transfer learning with `--weights weights/step.folo --set transfer_load_ema=true` loads EMA weights.
    let (xfer_opts, xfer_log) = train_opts(None);
    let xfer = Trainer::new(
        TrainConfig { transfer_load_ema: true, ..base_cfg.clone() },
        data(&ds),
        TrainOptions { weights: Some(step_path.clone()), ..xfer_opts },
    )
    .unwrap();
    drop(xfer);
    let _ = xfer_log;
    let xfer_det = Detector::new(&sf.metadata().config).unwrap();
    let xfer_rep = xfer_det.transfer_from_with_ema(&sf, true).unwrap();
    assert_eq!(xfer_rep.source, Source::Ema);

    // `--resume` refuses weights/step.folo while weights/last.folo stays a clean epoch-boundary checkpoint.
    assert_eq!(
        Trainer::resume(&step_path, data(&ds), TrainOptions::default(), ResumeOverrides::default())
            .err()
            .unwrap()
            .code(),
        "invalid_config"
    );
    let last_on = dir_on.join("weights/last.folo");
    let last_off = dir_off.join("weights/last.folo");
    assert_eq!(ModelFile::open(&last_on).unwrap().checkpoint().unwrap().sched.step, 3);

    // Bit-identical final metrics and weights/optimizer/EMA tensors vs save_every_steps = 0.
    let (ep_on, ep_off) = (&epochs_of(&log_on)[0], &epochs_of(&log_off)[0]);
    assert_eq!((ep_on.train_loss, &ep_on.val), (ep_off.train_loss, &ep_off.val));
    assert_eq!(ckpt_tensors(&last_on), ckpt_tensors(&last_off));

    // When save_every_steps lands only on the last batch of an epoch (step 3 == spe), step.folo is skipped.
    let dir_last = run_dir("step-ckpt-last-batch");
    run(Some(&dir_last), 3, base_cfg.ema);
    assert!(!dir_last.join("weights/step.folo").exists());

    // With EMA disabled, step.folo holds only model weights and still loads cleanly.
    let dir_no_ema = run_dir("step-ckpt-no-ema");
    run(Some(&dir_no_ema), 2, false);
    let nf = ModelFile::open(dir_no_ema.join("weights/step.folo")).unwrap();
    assert_eq!(nf.metadata().kind, FileKind::Weights);
    assert!(!nf.has_ema());
    Detector::open(dir_no_ema.join("weights/step.folo")).unwrap();

    // Without run_dir (opts_dir: None), progress log still fires without a `; saved weights/step.folo` suffix.
    assert!(!progress(&run(None, 2, base_cfg.ema)), "unexpected save without a run directory");
}

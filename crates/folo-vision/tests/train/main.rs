//! Trainer, EMA, auto-batch, distillation, assigner, loss, Wave 7, and pipeline hardening tests.

mod assign_loss;
mod auto_batch;
mod aux_head;
#[path = "../common/mod.rs"]
mod common;
mod distill;
mod distill_weights;
mod epoch_snapshots;
mod harden;
mod lora;
mod normuon_frontier;
mod rfs;
mod soft_weights;
mod wave7;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

pub(crate) use common::*;
use folo_api::{LogLevel, RunEvent, RunStatus};
use folo_core::no_grad;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, InMemoryDataset, Split};
use folo_nn::io::{FileKind, FloatDType, FoloFile, LoadOptions, ModelFile, Namespace, Purpose, Source};
use folo_nn::{Module, RunningStats};
pub(crate) use folo_test_support::{TestDir, TestFile};
use folo_vision::model::{Detector, FoloModel, HeadMode};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
pub(crate) use folo_vision::{Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

type ParamWatch = Arc<Mutex<Option<(folo_core::Tensor, Vec<f32>)>>>;

/// Synthetic 2-class (`circle`, `square`) dataset config with seed 3.
pub(crate) fn shapes(train: usize, val: usize, imgsz: u32) -> SyntheticConfig {
    shapes_cfg(train, val, imgsz, 3, &["circle", "square"])
}
/// Build a 2-class 64px [`TrainData`] with the given counts and seed.
pub(crate) fn shapes_data(train: usize, val: usize, seed: u64) -> TrainData {
    synth_train_data(&shapes_cfg(train, val, 64, seed, &["circle", "square"]))
}
/// Build a [`TrainData`] from a [`SyntheticConfig`].
pub(crate) fn data(cfg: &SyntheticConfig) -> TrainData {
    synth_train_data(cfg)
}
/// Tiny CPU training config for fast integration tests.
pub(crate) fn micro_config(epochs: u32) -> TrainConfig {
    micro_train_cfg(epochs)
}
/// Create a temporary test run directory scoped under `train-<name>`.
pub(crate) fn run_dir(name: &str) -> TestDir {
    TestDir::new(&format!("train-{name}"))
}
/// Resume a [`Trainer`] from checkpoint `p` with default overrides.
pub(crate) fn resume(p: impl AsRef<Path>, td: TrainData, opts: TrainOptions) -> Trainer {
    Trainer::resume(p, td, opts, ResumeOverrides::default()).unwrap()
}
/// Build and run a [`Trainer`] to completion.
pub(crate) fn run_tr(
    cfg: TrainConfig,
    td: TrainData,
    opts: TrainOptions,
) -> folo_vision::train::TrainSummary {
    Trainer::new(cfg, td, opts).unwrap().run().unwrap()
}
/// Open a `.folo` [`ModelFile`].
pub(crate) fn mf(p: impl AsRef<Path>) -> ModelFile {
    ModelFile::open(p).unwrap()
}
/// Build [`TrainOptions`] writing artifacts to `dir`.
pub(crate) fn dir_opts(dir: &Path) -> TrainOptions {
    TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() }
}
/// Build [`TrainOptions`] for `dir` that pauses cleanly after `after_epoch`.
pub(crate) fn opts_stop(dir: &Path, after_epoch: u32) -> TrainOptions {
    TrainOptions { after_epoch: Some(Box::new(StopAfter(after_epoch))), ..train_opts(Some(dir)).0 }
}
/// Read and parse a JSON file from disk.
pub(crate) fn read_json(p: impl AsRef<Path>) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

#[track_caller]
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
                assert!(names.contains(&name.as_str()), "{tag}: missing {prefix} param {name}");
            }
            if let Some(ema) = t.ema_detector() {
                assert!(!ema.named_tensors().iter().any(|nt| nt.name.starts_with(prefix)), "{tag}: EMA leak");
            }
            initial.set((module_bits(branch), module_bits(t.detector()))).unwrap();
        },
        |t| {
            let (before, student) = initial.get().unwrap();
            assert_ne!(&module_bits(module(t)), before, "{tag}: {prefix} must update");
            assert_ne!(&module_bits(t.detector()), student, "{tag}: student must update");
        },
    );
    (log_messages(&full), log_messages(&resumed))
}

#[track_caller]
fn check_exports(ckpt: &Path, v2: bool, seed: u64) -> (std::path::PathBuf, usize) {
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
    let mut baseline = if v2 {
        Detector::from(FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap())
    } else {
        Detector::from(FoloModel::new(folo_nn::io::ModelConfig::new("n", 2).unwrap()).unwrap())
    };
    let params = baseline.num_parameters();
    baseline.fuse().unwrap();
    let det = Detector::open(ckpt).unwrap();
    assert_eq!((det.num_parameters(), det.is_v2()), (params, v2));
    assert!(!det.named_tensors().iter().any(|nt| nt.name.contains("aux_head")));
    let probe = folo_core::Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut folo_core::rng::Rng::seed(seed));
    let logits = |m: &Detector| {
        m.set_training(false);
        m.forward(&probe).unwrap().head.cls_raw
    };
    let want = logits(&Detector::open(ckpt).unwrap());
    let (fused, unfused) = (ckpt.with_extension("fused.folo"), ckpt.with_extension("unfused.folo"));
    FoloFile::open(ckpt).unwrap().export(&unfused, FloatDType::F32, false).unwrap();
    match &det {
        Detector::V1(m) => m.export(&fused, FloatDType::F32).unwrap(),
        Detector::V2(m) => m.export(&fused, FloatDType::F32).unwrap(),
    }
    for (path, count) in [(&fused, baseline.num_parameters()), (&unfused, params)] {
        let wf = mf(path);
        assert!(wf.metadata().kind == FileKind::Weights && wf.names(Namespace::AuxHead).is_empty());
        assert!(
            !wf.tensor_infos()
                .iter()
                .any(|i| i.name.contains("aux_head") || i.name.contains("distill_adapter"))
        );
        let model = Detector::open(path).unwrap();
        assert_eq!(model.num_parameters(), count);
        assert!(max_abs_diff(&want, &logits(&model)) < 1e-4);
    }
    (unfused, baseline.num_parameters())
}

fn resume_config() -> TrainConfig {
    let augment = AugmentConfig { close_mosaic: 1, ..Default::default() };
    TrainConfig { batch: 2, nbs: 4, warmup_epochs: 1.0, augment, ..micro_config(2) }
}
fn stop_after_first_epoch() -> TrainOptions {
    let (opts, _) = train_opts(None);
    let stop = opts.stop.clone();
    let ev = move |e: &RunEvent| {
        if matches!(e, RunEvent::Epoch(_)) {
            stop.store(true, Ordering::Relaxed);
        }
    };
    TrainOptions { events: Some(Box::new(ev)), ..opts }
}
fn step_events(log: &EventLog) -> Vec<folo_api::Step> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|e| if let RunEvent::Step(s) = e { Some(*s) } else { None })
        .collect()
}
fn nonfinite_warns(log: &EventLog) -> usize {
    log.lock()
        .unwrap()
        .iter()
        .filter(|e| matches!(e, RunEvent::Log(l) if l.level == LogLevel::Warn && l.message.contains("non-finite")))
        .count()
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
fn large_scale_jitter_resumes_bit_exactly_during_decay() {
    let dir = run_dir("lsj-decay");
    let augment = AugmentConfig {
        scale_min: Some(0.2),
        scale_max: Some(2.0),
        mixup: 0.5,
        copy_paste: 0.25,
        decay_epochs: 2,
        close_mosaic: 1,
        ..Default::default()
    };
    run_and_assert_resume_bit_exact(
        TrainConfig { augment, ..common::cpu_tiny_train_cfg(3) },
        &data(&shapes(2, 1, 64)),
        &dir.join("full"),
        &dir.join("resumed"),
        "lsj decay",
    );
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

    let cfg_j = read_json(dir_a.join("config.json"));
    assert_eq!(
        (&cfg_j["optimizer"]["type"], &cfg_j["accumulate"]),
        (&serde_json::json!("adamw"), &serde_json::json!(2))
    );
    let recs: Vec<serde_json::Value> = std::fs::read_to_string(dir_a.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let ev_cnt = |k| recs.iter().filter(|r| r["event"] == k).count();
    assert_eq!((ev_cnt("step"), ev_cnt("epoch")), (10, 2));
    assert_eq!(read_json(dir_a.join("samples/epoch_002.json"))["samples"].as_array().unwrap().len(), 2);

    let last = dir_a.join("weights/last.folo");
    let file = mf(&last);
    let ck = file.checkpoint().unwrap();
    let cm = ck.train[folo_vision::train::CLOSE_MOSAIC_KEY].as_u64();
    assert_eq!((ck.epoch, ck.optim.step, ck.sched.step, ck.ema_updates, cm), (2, 6, 6, Some(6), Some(1)));
    assert!(
        file.has_ema()
            && !file.names(Namespace::Optim).is_empty()
            && dir_a.join("weights/best.folo").is_file()
    );
    let (loaded, _) = FoloModel::from_file(&file, Purpose::Inference).unwrap();
    let ema_t = a.ema_model().unwrap().named_tensors();
    assert!(
        loaded
            .named_tensors()
            .iter()
            .zip(ema_t)
            .all(|(x, y)| x.name == y.name && f32s(&x.tensor) == f32s(&y.tensor))
    );

    assert_eq!(run_tr(resume_config(), data(&ds), opts_stop(&dir_b, 1)).epochs_completed, 1);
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
    let mk = |c| Trainer::new(c, td.clone(), TrainOptions::default()).unwrap();
    let t = mk(cfg.clone());
    let c = t.schedule().contract();
    let got = (
        t.batches_per_epoch(),
        t.accumulate(),
        c.steps_per_epoch,
        t.schedule().total_iters(),
        c.warmup_iters,
    );
    assert_eq!(got, (50, 4, 13, 390, 39));
    assert_eq!(mk(TrainConfig { warmup_floor: 100, ..cfg.clone() }).schedule().contract().warmup_iters, 100);
    let short = mk(TrainConfig { epochs: 10, ..cfg });
    assert!(short.warnings().len() == 1 && short.warnings()[0].contains("130 optimizer steps"));
    assert_eq!((t.optimizer().kind, t.optimizer().lr0), (OptimKind::MuSgd, 0.01));
    let mut c3 = TrainConfig { epochs: 30, batch: 16, auto_rule: 3, ..Default::default() };
    assert_eq!(c3.resolve_optimizer(2000, 4).kind, OptimKind::AdamW);
    (c3.epochs, c3.batch, c3.auto_rule) = (300, TrainConfig::default().batch, 2);
    assert_eq!(c3.resolve_optimizer(118_287, 80).kind, OptimKind::Sgd);

    let dss = shapes(4, 1, 64);
    let reject = |cfg, data, code| {
        assert_eq!(Trainer::new(cfg, data, TrainOptions::default()).err().unwrap().code(), code)
    };
    for bad in [
        TrainConfig { imgsz: 48, ..micro_config(1) },
        TrainConfig { epochs: 0, ..micro_config(1) },
        TrainConfig { arch: "folo-q".into(), ..micro_config(1) },
        TrainConfig { device: "tpu".into(), ..micro_config(1) },
    ] {
        reject(bad, data(&dss), "invalid_config");
    }
    reject(TrainConfig { device: "gpu:3".into(), ..micro_config(1) }, data(&dss), "device_not_found");
    let empty = Arc::new(InMemoryDataset { samples: vec![], classes: vec!["a".into()], split: Split::Train });
    reject(
        micro_config(1),
        TrainData { train: empty.clone(), val: empty, classes: vec!["a".into()] },
        "invalid_dataset",
    );

    // Mid-epoch stop refuses second run and save_checkpoint.
    let dir = run_dir("stop");
    let (opts, log) = train_opts(Some(&dir));
    let (stop, sink) = (opts.stop.clone(), log.clone());
    let ev = move |e: &RunEvent| {
        if matches!(e, RunEvent::Step(_)) {
            stop.store(true, Ordering::Relaxed);
        }
        sink.lock().unwrap().push(e.clone());
    };
    let mut ts = Trainer::new(
        micro_config(2),
        data(&shapes(8, 2, 64)),
        TrainOptions { events: Some(Box::new(ev)), ..opts },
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

    // Early-stopped run resumes cleanly with unknown metadata preserved.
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
    assert_eq!(mf(&again).metadata().extra.get("folo.dataset_hash").map(String::as_str), Some("abc123"));
}

#[test]
fn micro_run_loss_decreases() {
    let (opts, log) = train_opts(None);
    run_tr(
        TrainConfig { nbs: 4, imgsz: 128, ema: false, ..micro_config(10) },
        data(&shapes(4, 1, 128)),
        opts,
    );
    let losses: Vec<f32> = epochs_of(&log).iter().map(|e| e.train_loss.total).collect();
    assert!(losses[losses.len() - 3..].iter().sum::<f32>() / 3.0 < 0.6 * losses[0], "{losses:?}");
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
    let s = run_tr(cfg, TrainData { train: train.clone(), val: train, classes: ds.classes }, opts);
    let steps: Vec<f32> = step_events(&log).into_iter().map(|s| s.loss.total).collect();
    assert!(
        s.epochs_completed == 300
            && steps[steps.len() - 1] < 0.25 * steps[0]
            && epochs_of(&log).last().unwrap().val.map50 > 0.95
    );
}

#[test]
fn non_finite_batches_skip_fail_recover_and_carry_streak_across_resume() {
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
        let (dir_a, dir_b, muon) =
            (root.join(format!("{head:?}-a")), root.join(format!("{head:?}-b")), std::cell::Cell::new(0));
        let (log_a, log_b) = common::run_and_assert_resume_bit_exact_with(
            cfg,
            &data(&ds),
            &dir_a,
            &dir_b,
            &format!("musgd {head:?}"),
            |a| {
                let (lr0, mut m) = (a.optimizer().lr0, 0);
                for g in a.param_groups() {
                    let boosted = g.name.ends_with(".cls");
                    assert!(
                        (g.base_lr - if boosted { lr0 * MUSGD_CLS_LR_FACTOR } else { lr0 }).abs() < 1e-12
                    );
                    for (n, p) in &g.params {
                        assert_eq!(cls(n), boosted);
                        m += usize::from(g.name.starts_with("decay") && matches!(p.rank(), 2 | 4));
                    }
                }
                muon.set(m);
            },
            |r| {
                assert_eq!(
                    (r.model().has_o2o(), r.optimizer().kind),
                    (head == HeadMode::O2o, OptimKind::MuSgd)
                )
            },
        );
        let last = dir_a.join("weights/last.folo");
        assert_eq!(
            ckpt_tensors(&last).iter().filter(|(n, _)| n.ends_with(".muon_buffer")).count(),
            muon.get()
        );
        assert_eq!(epochs_of(&log_a)[1].train_loss, epochs_of(&log_b)[0].train_loss);
        if head == HeadMode::O2o {
            let p = Predictor::open(&last, pcfg(64, 0.001, 300)).unwrap();
            assert_eq!(p.model().head_mode(), HeadMode::O2o);
            assert_sorted_scores(
                &p.predict(&folo_data::synthetic::generate(&ds, 0).unwrap().image).unwrap().detections,
            );
        }
    }

    let (ckpt_att, ds1) = (root.join("o2o-att.folo"), shapes(1, 1, 64));
    let mut att_cfg = micro_config(3);
    (att_cfg.head, att_cfg.o2o_attached_epochs, att_cfg.batch, att_cfg.nbs, att_cfg.ema) =
        (HeadMode::O2o, 2, 1, 1, false);
    let mut ta = Trainer::new(att_cfg, data(&ds1), stop_after_first_epoch()).unwrap();
    assert!(ta.run().unwrap().epochs_completed == 1 && !ta.model().head.o2o_detach);
    ta.save_checkpoint(&ckpt_att).unwrap();
    for (ep, det, opts) in [(2, false, stop_after_first_epoch()), (3, true, train_opts(None).0)] {
        let mut t = resume(&ckpt_att, data(&ds1), opts);
        assert!(t.run().unwrap().epochs_completed == ep && t.model().head.o2o_detach == det);
        if ep == 2 {
            t.save_checkpoint(&ckpt_att).unwrap();
        }
    }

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
    let mut base_o2o = micro_config(1);
    (base_o2o.head, base_o2o.batch, base_o2o.nbs, base_o2o.ema, base_o2o.clip_grad_norm) =
        (HeadMode::O2o, 4, 4, false, 0.0);
    let custom_tal = TrainConfig {
        loss: LossConfig { tal: TalConfig { beta: 0.0, ..Default::default() }, ..base_o2o.loss },
        ..base_o2o.clone()
    };
    let plain = o2o_w(base_o2o);
    assert!(
        o2o_w(custom_tal.clone()) != plain
            && o2o_w(TrainConfig { o2o_keeps_tal: false, ..custom_tal }) == plain
    );

    let auto_cfg = TrainConfig { optimizer: OptimizerChoice::Auto, transfer: true, ..micro_config(2) };
    let td2 = data(&shapes(2, 1, 64));
    let scratch = Trainer::new(auto_cfg.clone(), td2.clone(), train_opts(None).0).unwrap();
    assert_eq!(
        (scratch.optimizer().kind, scratch.optimizer().musgd, scratch.config().transfer),
        (OptimKind::MuSgd, AUTO_MUSGD_SCRATCH_WEIGHTS, false)
    );
    let (sp, tp) = (root.join("auto-start.folo"), root.join("auto-tuned.folo"));
    scratch.save_checkpoint(&sp).unwrap();
    let tuned = Trainer::new(
        TrainConfig { transfer: false, ..auto_cfg },
        td2.clone(),
        TrainOptions { weights: Some(sp.clone()), ..train_opts(None).0 },
    )
    .unwrap();
    assert_eq!((tuned.optimizer().musgd, tuned.config().transfer), (MuSgdWeights::default(), true));
    tuned.save_checkpoint(&tp).unwrap();
    for (p, want) in [(&sp, (AUTO_MUSGD_SCRATCH_WEIGHTS, false)), (&tp, (MuSgdWeights::default(), true))] {
        let r = resume(p, td2.clone(), train_opts(None).0);
        assert_eq!((r.optimizer().musgd, r.config().transfer), want);
    }
}

#[test]
fn ema_window_resume_and_pc_pema_bit_exact_resume() {
    let (start, ds, ckpt) =
        (start_weights("train-ema"), shapes(4, 1, 64), TestFile::new("train-ema", "c.folo"));
    let saved_ema = |t: &Trainer| {
        t.save_checkpoint(&ckpt).unwrap();
        let c = mf(&ckpt).checkpoint().unwrap().ema.unwrap();
        (c.decay.to_bits(), c.tau.to_bits())
    };
    let build = |epochs, w: bool| {
        let o = TrainOptions { weights: w.then(|| start.path().to_path_buf()), ..train_opts(None).0 };
        Trainer::new(TrainConfig { epochs, nbs: 4, ..micro_config(1) }, data(&shapes(16, 1, 64)), o).unwrap()
    };
    let def = (folo_nn::EMA_DECAY.to_bits(), folo_nn::EMA_TAU.to_bits());
    assert_eq!(saved_ema(&build(100, true)), (0.99f64.to_bits(), 20.0f64.to_bits()));
    assert_eq!((saved_ema(&build(10_000, true)), saved_ema(&build(100, false))), (def, def));

    let cfg_ft = TrainConfig { batch: 2, nbs: 2, ema_run_fraction: 4.0, ..micro_config(2) };
    let (dir_a, dir_b) = (run_dir("ema-a"), run_dir("ema-b"));
    let w_opt = |o| TrainOptions { weights: Some(start.path().to_path_buf()), ..o };
    run_tr(cfg_ft.clone(), data(&ds), w_opt(train_opts(Some(&dir_a)).0));
    run_tr(cfg_ft, data(&ds), w_opt(opts_stop(&dir_b, 1)));
    let knob = dir_b.join("knob.folo");
    patch_safetensors_meta(&dir_b.join("weights/last.folo"), &knob, |map| {
        let mut t: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        t.as_object_mut().unwrap().remove("ema_run_fraction");
        map.insert("folo.train".into(), t.to_string());
    });
    let rk = resume(&knob, data(&ds), train_opts(None).0);
    assert_eq!((rk.resolved_train().ema_decay, rk.resolved_train().ema_tau), (Some(0.9375), Some(3.2)));
    resume(dir_b.join("weights/last.folo"), data(&ds), train_opts(Some(&dir_b)).0).run().unwrap();
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &dir_b.join("weights/last.folo"), "ema resume");

    let pema_cfg = TrainConfig { batch: 2, nbs: 2, ema_mode: folo_nn::EmaMode::Power, ..micro_config(2) };
    let (pa, pb) = (run_dir("pema-a"), run_dir("pema-b"));
    let (log_p, _) = run_and_assert_resume_bit_exact(pema_cfg.clone(), &data(&ds), &pa, &pb, "pc-pema");
    assert!(log_messages(&log_p).iter().any(|m| m.contains("EMA PC-PEMA")));
    let ema_of = |d: &Path| mf(d.join("weights/last.folo")).checkpoint().unwrap().ema.unwrap();
    let ca = ema_of(&pa);
    assert!(ca.power.is_some() && ema_of(&pb) == ca);
    let rc = serde_json::json!({ "resolved": pema_cfg.resolved_train(4, 1), "train": serde_json::to_value(&pema_cfg).unwrap() });
    let back = folo_vision::train::ResolvedOptim::from_run_config(&rc).unwrap();
    assert_eq!((back.ema_decay, back.ema_tau), (None, None));
}

#[test]
fn mid_epoch_step_checkpointing_and_determinism() {
    let (ds, base_cfg) = (shapes(12, 2, 64), TrainConfig { batch: 2, nbs: 4, ..micro_config(1) });
    let run = |dir: Option<&Path>, interval, ema| {
        let (opts, log) = train_opts(dir);
        let cfg = TrainConfig { save_every_steps: interval, ema, ..base_cfg.clone() };
        let mut t = Trainer::new(cfg, data(&ds), opts).unwrap();
        assert_eq!((t.batches_per_epoch(), t.accumulate()), (6, 2));
        let sum = t.run().unwrap();
        assert_eq!((sum.status, sum.epochs_completed, t.schedule().step()), (RunStatus::Completed, 1, 3));
        log
    };
    let (dir_on, dir_off) = (run_dir("step-ckpt-on"), run_dir("step-ckpt-off"));
    let (log_on, log_off) =
        (run(Some(&dir_on), 2, base_cfg.ema), run(Some(&dir_off), base_cfg.save_every_steps, base_cfg.ema));
    assert!(
        !dir_off.join("weights/step.folo").exists()
            && !log_messages(&log_off).iter().any(|m| m.contains("saved weights/step.folo"))
    );

    let progress = |log: &EventLog| {
        let msgs: Vec<_> = log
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
        assert_eq!(msgs.len(), 1);
        for needle in ["epoch 1 batch 4/6 step 2:", "loss box ", " cls ", " dfl ", "lr ", "img/s"] {
            assert!(msgs[0].contains(needle));
        }
        msgs[0].contains("saved weights/step.folo")
    };
    assert!(progress(&log_on));

    let step_path = dir_on.join("weights/step.folo");
    let sf = mf(&step_path);
    let meta = sf.metadata();
    assert!(
        meta.kind == FileKind::Weights
            && sf.checkpoint().is_none()
            && sf.has_ema()
            && sf.names(Namespace::Optim).is_empty()
            && sf.names(Namespace::Sched).is_empty()
    );
    let extra = |k| meta.extra.get(k).map(String::as_str);
    assert_eq!((extra("folo.epoch"), extra(folo_vision::train::STEP_KEY)), (Some("1"), Some("2")));
    let want_cls = ["circle".to_string(), "square".to_string()];
    assert_eq!(meta.classes.as_slice(), want_cls.as_slice());
    assert_eq!(Detector::open(&step_path).unwrap().classes(), want_cls.as_slice());
    let (_, rep_inf) = Detector::from_file(&sf, Purpose::Inference).unwrap();
    let (det_tr, rep_tr) = Detector::from_file(&sf, Purpose::Training).unwrap();
    assert_eq!((rep_inf.source, rep_tr.source), (Source::Ema, Source::Model));
    det_tr.as_v1().unwrap().load(&sf, LoadOptions::strict(Purpose::Inference)).unwrap();

    let w_opts = TrainOptions { weights: Some(step_path.clone()), ..train_opts(None).0 };
    let _xfer =
        Trainer::new(TrainConfig { transfer_load_ema: true, ..base_cfg.clone() }, data(&ds), w_opts).unwrap();
    assert_eq!(
        Detector::new(&meta.config).unwrap().transfer_from_with_ema(&sf, true).unwrap().source,
        Source::Ema
    );
    let rerr = Trainer::resume(&step_path, data(&ds), TrainOptions::default(), ResumeOverrides::default());
    assert_eq!(rerr.err().unwrap().code(), "invalid_config");

    let (last_on, last_off) = (dir_on.join("weights/last.folo"), dir_off.join("weights/last.folo"));
    assert_eq!(mf(&last_on).checkpoint().unwrap().sched.step, 3);
    let (ep_on, ep_off) = (&epochs_of(&log_on)[0], &epochs_of(&log_off)[0]);
    assert_eq!((ep_on.train_loss, &ep_on.val), (ep_off.train_loss, &ep_off.val));
    assert_eq!(ckpt_tensors(&last_on), ckpt_tensors(&last_off));

    let (dir_last, dir_no_ema) = (run_dir("step-ckpt-last-batch"), run_dir("step-ckpt-no-ema"));
    run(Some(&dir_last), 3, base_cfg.ema);
    assert!(!dir_last.join("weights/step.folo").exists());
    run(Some(&dir_no_ema), 2, false);
    let nf = mf(dir_no_ema.join("weights/step.folo"));
    assert!(nf.metadata().kind == FileKind::Weights && !nf.has_ema());
    Detector::open(dir_no_ema.join("weights/step.folo")).unwrap();
    assert!(!progress(&run(None, 2, base_cfg.ema)));
}

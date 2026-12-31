//! LoRA fine-tuning runs (`lora_rank > 0`).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use folo_core::{Device, no_grad};
use folo_nn::io::{
    FileKind, FileMetadata, FloatDType, FoloFile, ModelFile, Namespace, Purpose, export_module_any,
};
use folo_nn::lora::{LoraFile, LoraTarget};
use folo_nn::{GradScaler, Module};
use folo_test_support::TestDir;
use folo_vision::model::{Detector, DetectorOutput};
use folo_vision::nms::NmsConfig;
use folo_vision::train::swarm::{Block, Boundary, Exchange, Swarm};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

use super::common::{
    StopAfter, assert_batch_det_bits_eq, assert_ckpts_eq, epochs_of, gpu_dev, gpu_lock, log_messages,
    micro_train_cfg, module_bits, rand_img_tensor, shapes_cfg, synth_train_data, train_opts,
};

type Bits = Vec<(String, Vec<usize>, Vec<u32>)>;

/// A checkpoint of a short run on circles and squares, written into `dir`.
fn pretrained(dir: &Path) -> PathBuf {
    static FILE: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = FILE.get_or_init(|| {
        let dir = TestDir::new("lora-pretrained");
        let data = synth_train_data(&shapes_cfg(64, 2, 64, 3, &["circle", "square"]));
        Trainer::new(micro_train_cfg(5), data, train_opts(Some(&dir)).0).unwrap().run().unwrap();
        std::fs::read(dir.join("weights/last.folo")).unwrap()
    });
    let path = dir.join("pretrained.folo");
    std::fs::write(&path, bytes).unwrap();
    path
}

fn new_domain() -> TrainData {
    synth_train_data(&shapes_cfg(8, 2, 64, 11, &["triangle", "ring", "cross"]))
}

fn lora_cfg(epochs: u32) -> TrainConfig {
    TrainConfig { lora_rank: 4, lora_alpha: 8.0, lr0: 0.005, nbs: 4, ..micro_train_cfg(epochs) }
}

fn with_weights(dir: &Path, weights: &Path) -> TrainOptions {
    TrainOptions { weights: Some(weights.to_path_buf()), ..train_opts(Some(dir)).0 }
}

fn without_head(bits: Bits) -> Bits {
    bits.into_iter().filter(|(n, ..)| !n.starts_with("head.")).collect()
}

/// The tensors of a detector that differ from `before`, without those of the head.
fn changed(before: &Bits, after: Bits) -> Vec<String> {
    let after = without_head(after);
    assert_eq!(before.len(), after.len());
    before.iter().zip(after).filter(|(a, b)| **a != *b).map(|(a, _)| a.0.clone()).collect()
}

/// Train on `device` and check every promise of a LoRA run.
fn check_run(device: &str, tag: &str) {
    let dir = TestDir::new(tag);
    let (base, run) = (pretrained(&dir), dir.join("run"));
    let (opts, log) = train_opts(Some(&run));
    let opts = TrainOptions { weights: Some(base.clone()), ..opts };
    let cfg = TrainConfig { device: device.into(), ..lora_cfg(3) };
    let mut t = Trainer::new(cfg, new_domain(), opts).unwrap();

    // The first forward is that of the pretrained model, and only the factors and the head are optimized.
    let before = without_head(module_bits(t.detector()));
    let file = ModelFile::open(&base).unwrap();
    for (name, dims, bits) in &before {
        let want = file.tensor(name).unwrap();
        assert_eq!((dims.as_slice(), bits), (want.dims(), &super::common::tensor_bits(&want)), "{name}");
    }
    let adapted: Vec<String> =
        t.lora_adapters().unwrap().factors().0.iter().map(|p| p.weight_name()).collect();
    assert!(adapted.len() > 20 && adapted.iter().all(|n| !n.starts_with("head.")), "{adapted:?}");
    let names: Vec<&String> = t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n)).collect();
    assert_eq!(names.iter().filter(|n| n.starts_with("lora.")).count(), 2 * adapted.len());
    assert!(names.iter().all(|n| n.starts_with("lora.") || n.starts_with("head.")), "{names:?}");
    let head = t.detector().named_parameters().iter().filter(|(n, _)| n.starts_with("head.")).count();
    assert_eq!(names.len(), 2 * adapted.len() + head);

    t.run().unwrap();
    assert!(log_messages(&log).iter().any(|m| m.starts_with("LoRA: rank 4, alpha 8 (scale 2)")));

    // All adapted weights moved. Everything else, BatchNorm statistics included, still has its pretrained bits.
    let ema = t.ema_detector().unwrap();
    assert_eq!(changed(&before, module_bits(t.detector())), adapted);
    assert_eq!(changed(&before, module_bits(ema)), adapted);

    // The checkpoint is a plain model file: it predicts exactly what the trainer's averaged model does.
    let mut last = Detector::open(run.join("weights/last.folo")).unwrap();
    let config = ModelFile::open(run.join("weights/last.folo")).unwrap().metadata().config.clone();
    let mut live = Detector::new(&config).unwrap();
    let _g = no_grad();
    for (to, from) in live.named_tensors().iter().zip(ema.named_tensors()) {
        assert_eq!(to.name, from.name);
        to.tensor.copy_from(&from.tensor.to_device(Device::Cpu).unwrap()).unwrap();
    }
    let x = rand_img_tensor(2, 64, 64, 5);
    let nms = NmsConfig { conf: 0.001, ..NmsConfig::default() };
    let predict = |m: &mut Detector| {
        m.eval();
        m.fuse().unwrap();
        m.forward(&x).unwrap().detections(&nms, DetectorOutput::default_iou_alpha()).unwrap()
    };
    let got = predict(&mut last);
    assert!(got.iter().any(|d| !d.is_empty()));
    assert_batch_det_bits_eq(&got, &predict(&mut live), "last.folo");

    // The pretrained file and the small adapter file make the same model as best.folo.
    let (best, adapter) = (run.join("weights/best.folo"), run.join("weights/best.lora.folo"));
    let full = ModelFile::open(&best).unwrap();
    assert!(!full.names(Namespace::Lora).is_empty());
    let from_adapter = Detector::open_with_lora(&base, &adapter).unwrap();
    let from_best = averaged(&full);
    assert_eq!(module_bits(&from_adapter), module_bits(&from_best));
    assert_eq!(from_adapter.classes(), ["triangle", "ring", "cross"]);
    let size = |p: &Path| std::fs::metadata(p).unwrap().len();
    assert!(size(&adapter) * 4 < size(&best), "{} of {}", size(&adapter), size(&best));

    // Any other base is refused: here the run's own result.
    let err = Detector::open_with_lora(&best, &adapter).err().expect("another base").to_string();
    assert!(err.contains("not the one this LoRA adapter was trained on"), "{err}");
    // So is a file that does not say what its base was.
    let mut file = LoraFile::open(&adapter).unwrap();
    file.base = None;
    file.save(dir.join("no-base.folo")).unwrap();
    let err =
        Detector::open_with_lora(&base, dir.join("no-base.folo")).err().expect("no fingerprint").to_string();
    assert!(err.contains("cannot be checked"), "{err}");
}

/// The averaged weights of a checkpoint in the unfused layout.
fn averaged(file: &ModelFile) -> Detector {
    Detector::from_file(file, Purpose::Inference).unwrap().0
}

#[test]
fn a_run_learns_new_classes() {
    let dir = TestDir::new("lora-learns");
    // Without a run directory, the many short epochs write no checkpoints.
    let (opts, log) = train_opts(None);
    let opts = TrainOptions { weights: Some(pretrained(&dir)), ..opts };
    let cfg = TrainConfig { lr0: 0.002, ..lora_cfg(50) };
    Trainer::new(cfg, new_domain(), opts).unwrap().run().unwrap();
    let loss: Vec<f32> = epochs_of(&log).iter().map(|e| e.train_loss.total).collect();
    let mean = |part: &[f32]| part.iter().sum::<f32>() / part.len() as f32;
    assert!(mean(&loss[40..]) < 0.6 * mean(&loss[..10]), "{loss:?}");
}

#[test]
fn a_run_trains_only_adapters_and_the_head() {
    check_run("cpu", "lora-run-cpu");
}

#[test]
fn a_run_trains_only_adapters_and_the_head_on_the_gpu() {
    let _g = gpu_lock();
    if gpu_dev().is_some() {
        check_run("gpu", "lora-run-gpu");
    }
}

/// Stop after the first epoch, resume, and compare the checkpoints with those of an uninterrupted run.
fn check_resume(cfg: TrainConfig, tag: &str) {
    let dir = TestDir::new(&format!("lora-resume-{tag}"));
    let base = pretrained(&dir);
    let (whole, parts) = (dir.join("whole"), dir.join("parts"));
    let mut t = Trainer::new(cfg.clone(), new_domain(), with_weights(&whole, &base)).unwrap();
    assert_eq!(t.run().unwrap().epochs_completed, cfg.epochs);
    let opts = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..with_weights(&parts, &base) };
    assert_eq!(Trainer::new(cfg.clone(), new_domain(), opts).unwrap().run().unwrap().epochs_completed, 1);
    let last = parts.join("weights/last.folo");
    // A resumed run does not need the pretrained file again.
    std::fs::remove_file(&base).unwrap();
    let opts = train_opts(Some(&parts)).0;
    Trainer::resume(&last, new_domain(), opts, ResumeOverrides::default()).unwrap().run().unwrap();
    for name in ["last.folo", "best.folo"] {
        assert_ckpts_eq(&whole.join("weights").join(name), &parts.join("weights").join(name), tag);
    }
    let adapter = |d: &Path| d.join("weights/best.lora.folo");
    if !cfg.lora_save_adapter {
        assert!(!adapter(&whole).exists() && !adapter(&parts).exists());
        return;
    }
    let read = |d: &Path| FoloFile::open(adapter(d)).unwrap();
    let (a, b) = (read(&whole), read(&parts));
    for name in a.names(Namespace::Model) {
        super::common::assert_bits_eq(&a.tensor(name).unwrap(), &b.tensor(name).unwrap(), name);
    }
}

#[test]
fn resume_is_bit_exact() {
    check_resume(lora_cfg(3), "adamw");
    let musgd = TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lora_train_bn: true,
        freeze_backbone_epochs: 1,
        ema: false,
        lora_save_adapter: false,
        ..lora_cfg(2)
    };
    check_resume(musgd, "musgd");
}

#[test]
fn batchnorm_trains_on_request() {
    let dir = TestDir::new("lora-bn");
    let base = pretrained(&dir);
    let run = dir.join("run");
    let cfg = TrainConfig { lora_train_bn: true, ..lora_cfg(2) };
    let mut t = Trainer::new(cfg, new_domain(), with_weights(&run, &base)).unwrap();
    let before = without_head(module_bits(t.detector()));
    t.run().unwrap();
    let changed = changed(&before, module_bits(t.detector()));
    for part in ["bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"] {
        let all = before.iter().filter(|(n, ..)| n.ends_with(part)).count();
        let moved = changed.iter().filter(|n| n.ends_with(part)).count();
        assert!(all > 0 && moved * 10 >= all * 9, "{part}: {moved} of {all} moved");
    }
    let rest: Vec<_> = changed.iter().filter(|n| !n.contains("bn.")).collect();
    assert_eq!(rest.len(), t.lora_adapters().unwrap().factors().0.len());
    // The adapter file has the BatchNorm weights and statistics too.
    let merged = Detector::open_with_lora(&base, run.join("weights/best.lora.folo")).unwrap();
    let best = ModelFile::open(run.join("weights/best.folo")).unwrap();
    assert_eq!(module_bits(&merged), module_bits(&averaged(&best)));
}

#[test]
fn targets_choose_layers_in_both_families() {
    let dir = TestDir::new("lora-targets");
    let layers = |cfg: &TrainConfig, base: &Path, target: LoraTarget| {
        let cfg = TrainConfig { lora_rank: 2, lora_target: target, ..cfg.clone() };
        let t = Trainer::new(cfg, new_domain(), with_weights(&dir.join("unused"), base)).unwrap();
        t.lora_adapters().unwrap().factors().0.iter().map(|p| p.layer.clone()).collect::<Vec<_>>()
    };
    let v1 = lora_cfg(1);
    let base = pretrained(&dir);
    let attention = layers(&v1, &base, LoraTarget::AttentionQkvProj);
    let all = layers(&v1, &base, LoraTarget::BackboneAndNeck);
    assert!(!attention.is_empty() && attention.len() * 4 < all.len(), "{attention:?}");
    assert!(attention.iter().all(|n| n.contains("attn") && all.contains(n)), "{attention:?}");

    // The second family, with a training-only head beside the model.
    let cfg = TrainConfig { lr0: 0.002, aux_head_gain: 0.3, ..super::common::tiny_v2(1, 2) };
    let (pre, run) = (dir.join("pre"), dir.join("run"));
    let data = |classes: &[&str]| synth_train_data(&shapes_cfg(2, 1, 64, 7, classes));
    Trainer::new(cfg.clone(), data(&["circle"]), train_opts(Some(&pre)).0).unwrap().run().unwrap();
    let base = pre.join("weights/last.folo");
    let all = layers(&cfg, &base, LoraTarget::BackboneAndNeck);
    let points = layers(&cfg, &base, LoraTarget::AllConv1x1);
    assert!(!points.is_empty() && points.len() < all.len() && points.iter().all(|n| all.contains(n)));

    let cfg = TrainConfig { lora_rank: 2, lora_target: LoraTarget::AllConv1x1, ..cfg };
    let mut t = Trainer::new(cfg, data(&["star"]), with_weights(&run, &base)).unwrap();
    let before = without_head(module_bits(t.detector()));
    t.run().unwrap();
    let want: Vec<String> = points.iter().map(|l| format!("{l}.weight")).collect();
    assert_eq!(changed(&before, module_bits(t.detector())), want);
    let merged = Detector::open_with_lora(&base, run.join("weights/best.lora.folo")).unwrap();
    let best = ModelFile::open(run.join("weights/best.folo")).unwrap();
    assert_eq!(module_bits(&merged), module_bits(&averaged(&best)));
}

/// Published weights are not in `F32`. Training converts them, and the adapter must find the same base again.
#[test]
fn a_half_precision_base_is_accepted() {
    let dir = TestDir::new("lora-f16");
    let full = averaged(&ModelFile::open(pretrained(&dir)).unwrap());
    let (base, run) = (dir.join("base-f16.folo"), dir.join("run"));
    let mut meta = full.metadata().unwrap();
    meta.kind = FileKind::Weights;
    let meta = FileMetadata::Detect(meta);
    export_module_any(&base, &meta, &full, FloatDType::F16, false).unwrap();
    Trainer::new(lora_cfg(1), new_domain(), with_weights(&run, &base)).unwrap().run().unwrap();
    let merged = Detector::open_with_lora(&base, run.join("weights/best.lora.folo")).unwrap();
    let best = ModelFile::open(run.join("weights/best.folo")).unwrap();
    assert_eq!(module_bits(&merged), module_bits(&averaged(&best)));
}

/// The averaged weights are brought up to date at the end of an epoch, and also when the run stops before it.
#[test]
fn a_stop_inside_an_epoch_leaves_an_averaged_model_that_fits_together() {
    let dir = TestDir::new("lora-mid-stop");
    let base = pretrained(&dir);
    let mut opts = with_weights(&dir.join("run"), &base);
    let stop = opts.stop.clone();
    opts.events = Some(Box::new(move |e| {
        if matches!(e, folo_api::RunEvent::Step(_)) {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }));
    let mut t = Trainer::new(lora_cfg(1), new_domain(), opts).unwrap();
    let before = without_head(module_bits(t.detector()));
    let summary = t.run().unwrap();
    assert_eq!(summary.epochs_completed, 0);
    let live = changed(&before, module_bits(t.detector()));
    assert!(!live.is_empty());
    assert_eq!(changed(&before, module_bits(t.ema_detector().unwrap())), live);
}

#[test]
fn adapters_larger_than_their_weights_are_warned_about() {
    let dir = TestDir::new("lora-large");
    let base = pretrained(&dir);
    for (rank, warns) in [(4, false), (1024, true)] {
        let (opts, log) = train_opts(Some(&dir.join("run")));
        let opts = TrainOptions { weights: Some(base.clone()), ..opts };
        opts.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let cfg = TrainConfig { lora_rank: rank, ..lora_cfg(1) };
        Trainer::new(cfg, new_domain(), opts).unwrap().run().unwrap();
        let warned = log_messages(&log).iter().any(|m| m.contains("a lower lora_rank needs less memory"));
        assert_eq!(warned, warns, "rank {rank}");
    }
}

struct NoPeer;
impl Exchange for NoPeer {
    fn average(&self, _: Block, _: &mut [f32], _: &AtomicBool) -> folo_vision::Result<()> {
        unreachable!()
    }
    fn peer_scalers(&self, _: u32, _: &AtomicBool) -> folo_vision::Result<Vec<GradScaler>> {
        unreachable!()
    }
    fn finish(&self, _: &mut Boundary, _: &AtomicBool) -> folo_vision::Result<()> {
        unreachable!()
    }
}

#[test]
fn impossible_runs_are_refused() {
    let dir = TestDir::new("lora-refused");
    let base = pretrained(&dir);
    let error = |cfg: TrainConfig, opts: TrainOptions| match Trainer::new(cfg, new_domain(), opts) {
        Ok(_) => panic!("the run was accepted"),
        Err(e) => e.to_string(),
    };
    let opts = || TrainOptions { weights: Some(base.clone()), ..TrainOptions::default() };
    let cfg = lora_cfg(1);
    let has = |e: String, part: &str| assert!(e.contains(part), "{e}");
    has(error(cfg.clone(), TrainOptions::default()), "start from weights");
    has(error(TrainConfig { gauge_norm: true, ..cfg.clone() }, opts()), "gauge_norm");
    has(error(TrainConfig { lora_rank: 1025, ..cfg.clone() }, opts()), "lora_rank");
    has(error(TrainConfig { lora_alpha: f32::NAN, ..cfg.clone() }, opts()), "lora_alpha");
    let none = LoraTarget::CustomPatterns(vec!["no_such_layer".into()]);
    has(error(TrainConfig { lora_target: none, ..cfg.clone() }, opts()), "no_such_layer");
    // The head is never adapted, because it trains in full.
    let head = LoraTarget::CustomPatterns(vec!["head*".into()]);
    has(error(TrainConfig { lora_target: head, ..cfg.clone() }, opts()), "head*");
    let swarm = Swarm::new(0, 2, Arc::new(NoPeer)).unwrap();
    has(error(cfg.clone(), TrainOptions { swarm: Some(swarm), ..opts() }), "swarm");
    // Weights of another size leave the frozen backbone partly at random values.
    has(error(TrainConfig { arch: "folo-s".into(), ..cfg }, opts()), "does not fill");
}

#[test]
fn a_config_without_lora_is_unchanged() {
    let json = serde_json::to_value(TrainConfig::default()).unwrap();
    let keys: Vec<_> = json.as_object().unwrap().keys().collect();
    assert!(!keys.iter().any(|k| k.starts_with("lora") || *k == "trackers"), "{keys:?}");
    let back: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!((back.lora_rank, back.lora_alpha, back.lora_save_adapter), (0, 16.0, true));

    let set = TrainConfig {
        lora_rank: 8,
        lora_alpha: 4.0,
        lora_target: LoraTarget::AllConv1x1,
        lora_train_bn: true,
        lora_save_adapter: false,
        ..TrainConfig::default()
    };
    let json = serde_json::to_value(&set).unwrap();
    assert_eq!(json["lora_target"], "all_conv1x1");
    let back: TrainConfig = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(back).unwrap(), json);
}

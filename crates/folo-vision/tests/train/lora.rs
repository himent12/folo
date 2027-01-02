//! LoRA fine-tuning runs (`lora_rank > 0`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::*;
use folo_core::{Device, no_grad};
use folo_nn::io::{
    FileKind, FileMetadata, FloatDType, FoloFile, ModelFile, Namespace, Purpose, export_module_any,
};
use folo_nn::lora::{LoraFile, LoraTarget};
use folo_nn::{GradScaler, Module};
use folo_vision::model::{Detector, DetectorOutput};
use folo_vision::nms::NmsConfig;
use folo_vision::train::OptimizerChoice;
use folo_vision::train::swarm::{Block, Boundary, Exchange, Swarm};

type Bits = Vec<(String, Vec<usize>, Vec<u32>)>;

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
fn averaged(file: &ModelFile) -> Detector {
    Detector::from_file(file, Purpose::Inference).unwrap().0
}
#[track_caller]
fn assert_adapter_matches_best(base: &Path, run: &Path) -> Detector {
    let merged = Detector::open_with_lora(base, run.join("weights/best.lora.folo")).unwrap();
    assert_eq!(
        module_bits(&merged),
        module_bits(&averaged(&ModelFile::open(run.join("weights/best.folo")).unwrap()))
    );
    merged
}
fn changed(before: &Bits, after: Bits) -> Vec<String> {
    let after = without_head(after);
    assert_eq!(before.len(), after.len());
    before.iter().zip(after).filter(|(a, b)| **a != *b).map(|(a, _)| a.0.clone()).collect()
}

fn check_run(device: &str, tag: &str) {
    let dir = TestDir::new(tag);
    let (base, run) = (pretrained(&dir), dir.join("run"));
    let (opts, log) = train_opts(Some(&run));
    let mut t = Trainer::new(
        TrainConfig { device: device.into(), ..lora_cfg(3) },
        new_domain(),
        TrainOptions { weights: Some(base.clone()), ..opts },
    )
    .unwrap();

    let before = without_head(module_bits(t.detector()));
    let file = ModelFile::open(&base).unwrap();
    for (name, dims, bits) in &before {
        let want = file.tensor(name).unwrap();
        assert_eq!((dims.as_slice(), bits), (want.dims(), &super::common::tensor_bits(&want)), "{name}");
    }
    let adapted: Vec<String> =
        t.lora_adapters().unwrap().factors().0.iter().map(|p| p.weight_name()).collect();
    assert!(adapted.len() > 20 && adapted.iter().all(|n| !n.starts_with("head.")));
    let names: Vec<&String> = t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n)).collect();
    let head = t.detector().named_parameters().iter().filter(|(n, _)| n.starts_with("head.")).count();
    assert_eq!(
        (names.iter().filter(|n| n.starts_with("lora.")).count(), names.len()),
        (2 * adapted.len(), 2 * adapted.len() + head)
    );
    assert!(names.iter().all(|n| n.starts_with("lora.") || n.starts_with("head.")));

    t.run().unwrap();
    assert!(log_messages(&log).iter().any(|m| m.starts_with("LoRA: rank 4, alpha 8 (scale 2)")));
    let ema = t.ema_detector().unwrap();
    assert_eq!(
        (changed(&before, module_bits(t.detector())), changed(&before, module_bits(ema))),
        (adapted.clone(), adapted)
    );

    let mut last = Detector::open(run.join("weights/last.folo")).unwrap();
    let mut live = Detector::new(&mf(run.join("weights/last.folo")).metadata().config).unwrap();
    let _g = no_grad();
    for (to, from) in live.named_tensors().iter().zip(ema.named_tensors()) {
        assert_eq!(to.name, from.name);
        to.tensor.copy_from(&from.tensor.to_device(Device::Cpu).unwrap()).unwrap();
    }
    let (x, nms) = (rand_img_tensor(2, 64, 64, 5), NmsConfig { conf: 0.001, ..NmsConfig::default() });
    let predict = |m: &mut Detector| {
        m.eval();
        m.fuse().unwrap();
        m.forward(&x).unwrap().detections(&nms, DetectorOutput::default_iou_alpha()).unwrap()
    };
    let got = predict(&mut last);
    assert!(got.iter().any(|d| !d.is_empty()));
    assert_batch_det_bits_eq(&got, &predict(&mut live), "last.folo");

    let (best, adapter) = (run.join("weights/best.folo"), run.join("weights/best.lora.folo"));
    assert!(!mf(&best).names(Namespace::Lora).is_empty());
    assert_eq!(assert_adapter_matches_best(&base, &run).classes(), ["triangle", "ring", "cross"]);
    assert!(std::fs::metadata(&adapter).unwrap().len() * 4 < std::fs::metadata(&best).unwrap().len());
    let wrong_base = Detector::open_with_lora(&best, &adapter).err().unwrap().to_string();
    assert!(wrong_base.contains("not the one this LoRA adapter was trained on"));
    let mut lf = LoraFile::open(&adapter).unwrap();
    lf.base = None;
    lf.save(dir.join("no-base.folo")).unwrap();
    let nb = Detector::open_with_lora(&base, dir.join("no-base.folo")).err().unwrap().to_string();
    assert!(nb.contains("cannot be checked"));
}

#[test]
fn lora_learns_and_trains_only_adapters_and_head_cpu_and_gpu() {
    let dir = TestDir::new("lora-learns");
    let (opts, log) = train_opts(None);
    let wopt = TrainOptions { weights: Some(pretrained(&dir)), ..opts };
    run_tr(TrainConfig { lr0: 0.002, ..lora_cfg(50) }, new_domain(), wopt);
    let loss: Vec<f32> = epochs_of(&log).iter().map(|e| e.train_loss.total).collect();
    let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
    assert!(mean(&loss[40..]) < 0.6 * mean(&loss[..10]), "{loss:?}");

    check_run("cpu", "lora-run-cpu");
    let _g = gpu_lock();
    if gpu_dev().is_some() {
        check_run("gpu", "lora-run-gpu");
    }
}

#[test]
fn lora_resume_bn_targets_f16_base_mid_stop_and_validation() {
    // 1. Bit-exact resume for AdamW & MuSGD (with lora_train_bn, freeze, no EMA, no adapter file)
    let dir = TestDir::new("lora-all");
    let base = pretrained(&dir);
    let mut musgd_cfg = lora_cfg(2);
    (musgd_cfg.optimizer, musgd_cfg.lora_train_bn, musgd_cfg.freeze_backbone_epochs) =
        (OptimizerChoice::Musgd, true, 1);
    (musgd_cfg.ema, musgd_cfg.lora_save_adapter) = (false, false);
    for (tag, cfg) in [("adamw", lora_cfg(3)), ("musgd", musgd_cfg)] {
        let (whole, parts, bcopy) = (
            dir.join(format!("{tag}-w")),
            dir.join(format!("{tag}-p")),
            dir.join(format!("{tag}-base.folo")),
        );
        std::fs::copy(&base, &bcopy).unwrap();
        assert_eq!(
            run_tr(cfg.clone(), new_domain(), with_weights(&whole, &bcopy)).epochs_completed,
            cfg.epochs
        );
        let p_opts = TrainOptions { weights: Some(bcopy.clone()), ..opts_stop(&parts, 1) };
        assert_eq!(run_tr(cfg.clone(), new_domain(), p_opts).epochs_completed, 1);
        std::fs::remove_file(&bcopy).unwrap();
        resume(parts.join("weights/last.folo"), new_domain(), train_opts(Some(&parts)).0).run().unwrap();
        for name in ["last.folo", "best.folo"] {
            assert_ckpts_eq(&whole.join("weights").join(name), &parts.join("weights").join(name), tag);
        }
        let ad = |d: &Path| d.join("weights/best.lora.folo");
        if !cfg.lora_save_adapter {
            assert!(!ad(&whole).exists() && !ad(&parts).exists());
        } else {
            let (a, b) = (FoloFile::open(ad(&whole)).unwrap(), FoloFile::open(ad(&parts)).unwrap());
            for name in a.names(Namespace::Model) {
                assert_bits_eq(&a.tensor(name).unwrap(), &b.tensor(name).unwrap(), name);
            }
        }
    }

    // 2. BatchNorm trains on request
    let bn_run = dir.join("bn-run");
    let bn_cfg = TrainConfig { lora_train_bn: true, ..lora_cfg(2) };
    let mut t_bn = Trainer::new(bn_cfg, new_domain(), with_weights(&bn_run, &base)).unwrap();
    let before = without_head(module_bits(t_bn.detector()));
    t_bn.run().unwrap();
    let ch = changed(&before, module_bits(t_bn.detector()));
    for part in ["bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"] {
        let all = before.iter().filter(|(n, ..)| n.ends_with(part)).count();
        let moved = ch.iter().filter(|n| n.ends_with(part)).count();
        assert!(all > 0 && moved * 10 >= all * 9, "{part}: {moved}/{all}");
    }
    assert_eq!(
        ch.iter().filter(|n| !n.contains("bn.")).count(),
        t_bn.lora_adapters().unwrap().factors().0.len()
    );
    assert_adapter_matches_best(&base, &bn_run);

    // 3. Targets choose layers in v1 & v2 (with aux_head)
    let layers = |cfg: &TrainConfig, w: &Path, target: LoraTarget| {
        let c = TrainConfig { lora_rank: 2, lora_target: target, ..cfg.clone() };
        let tr = Trainer::new(c, new_domain(), with_weights(&dir.join("unused"), w)).unwrap();
        tr.lora_adapters().unwrap().factors().0.iter().map(|p| p.layer.clone()).collect::<Vec<_>>()
    };
    let attn = layers(&lora_cfg(1), &base, LoraTarget::AttentionQkvProj);
    let all_v1 = layers(&lora_cfg(1), &base, LoraTarget::BackboneAndNeck);
    assert!(
        !attn.is_empty()
            && attn.len() * 4 < all_v1.len()
            && attn.iter().all(|n| n.contains("attn") && all_v1.contains(n))
    );

    let v2_cfg = TrainConfig { lr0: 0.002, aux_head_gain: 0.3, ..tiny_v2(1, 2) };
    let (v2_pre, v2_run) = (dir.join("v2-pre"), dir.join("v2-run"));
    let v2_data = |cls: &[&str]| synth_train_data(&shapes_cfg(2, 1, 64, 7, cls));
    run_tr(v2_cfg.clone(), v2_data(&["circle"]), train_opts(Some(&v2_pre)).0);
    let v2_base = v2_pre.join("weights/last.folo");
    let all_v2 = layers(&v2_cfg, &v2_base, LoraTarget::BackboneAndNeck);
    let pts_v2 = layers(&v2_cfg, &v2_base, LoraTarget::AllConv1x1);
    assert!(!pts_v2.is_empty() && pts_v2.len() < all_v2.len() && pts_v2.iter().all(|n| all_v2.contains(n)));
    let c2 = TrainConfig { lora_rank: 2, lora_target: LoraTarget::AllConv1x1, ..v2_cfg };
    let mut t_v2 = Trainer::new(c2, v2_data(&["star"]), with_weights(&v2_run, &v2_base)).unwrap();
    let b_v2 = without_head(module_bits(t_v2.detector()));
    t_v2.run().unwrap();
    assert_eq!(
        changed(&b_v2, module_bits(t_v2.detector())),
        pts_v2.iter().map(|l| format!("{l}.weight")).collect::<Vec<_>>()
    );
    assert_adapter_matches_best(&v2_base, &v2_run);

    // 4. F16 base accepted + mid-epoch stop syncs EMA + large-rank warning
    let full = averaged(&mf(&base));
    let (f16_base, f16_run) = (dir.join("base-f16.folo"), dir.join("f16-run"));
    let mut meta = full.metadata().unwrap();
    meta.kind = FileKind::Weights;
    export_module_any(&f16_base, &FileMetadata::Detect(meta), &full, FloatDType::F16, false).unwrap();
    run_tr(lora_cfg(1), new_domain(), with_weights(&f16_run, &f16_base));
    assert_adapter_matches_best(&f16_base, &f16_run);

    let mut stop_opts = with_weights(&dir.join("mid-stop"), &base);
    let stop_flag = stop_opts.stop.clone();
    stop_opts.events = Some(Box::new(move |e| {
        if matches!(e, folo_api::RunEvent::Step(_)) {
            stop_flag.store(true, Ordering::Relaxed);
        }
    }));
    let mut t_stop = Trainer::new(lora_cfg(1), new_domain(), stop_opts).unwrap();
    let b_stop = without_head(module_bits(t_stop.detector()));
    assert_eq!(t_stop.run().unwrap().epochs_completed, 0);
    let live = changed(&b_stop, module_bits(t_stop.detector()));
    assert!(!live.is_empty() && changed(&b_stop, module_bits(t_stop.ema_detector().unwrap())) == live);

    for (rank, warns) in [(4, false), (1024, true)] {
        let (opts, log) = train_opts(Some(&dir.join("large")));
        opts.stop.store(true, Ordering::Relaxed);
        let wopt = TrainOptions { weights: Some(base.clone()), ..opts };
        run_tr(TrainConfig { lora_rank: rank, ..lora_cfg(1) }, new_domain(), wopt);
        assert_eq!(
            log_messages(&log).iter().any(|m| m.contains("a lower lora_rank needs less memory")),
            warns
        );
    }

    // 5. Refused runs + default config JSON omission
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
    let opts = || TrainOptions { weights: Some(base.clone()), ..TrainOptions::default() };
    let cfg = lora_cfg(1);
    let pat = |p: &str| LoraTarget::CustomPatterns(vec![p.into()]);
    let swarm_o = TrainOptions { swarm: Some(Swarm::new(0, 2, Arc::new(NoPeer)).unwrap()), ..opts() };
    for (c, o, part) in [
        (cfg.clone(), TrainOptions::default(), "start from weights"),
        (TrainConfig { gauge_norm: true, ..cfg.clone() }, opts(), "gauge_norm"),
        (TrainConfig { lora_rank: 1025, ..cfg.clone() }, opts(), "lora_rank"),
        (TrainConfig { lora_alpha: f32::NAN, ..cfg.clone() }, opts(), "lora_alpha"),
        (TrainConfig { lora_target: pat("no_such_layer"), ..cfg.clone() }, opts(), "no_such_layer"),
        (TrainConfig { lora_target: pat("head*"), ..cfg.clone() }, opts(), "head*"),
        (cfg.clone(), swarm_o, "swarm"),
        (TrainConfig { arch: "folo-s".into(), ..cfg }, opts(), "does not fill"),
    ] {
        assert!(Trainer::new(c, new_domain(), o).err().unwrap().to_string().contains(part));
    }
    let def_json = serde_json::to_value(TrainConfig::default()).unwrap();
    assert!(!def_json.as_object().unwrap().keys().any(|k| k.starts_with("lora") || k == "trackers"));
}

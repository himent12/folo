//! End-to-end tests of training-only auxiliary backbone supervision (`aux_head_gain`) for FOLO v2.

use folo_nn::Module;
use folo_nn::io::{FileKind, FloatDType, FoloFile, ModelFile, Namespace};
use folo_test_support::TestDir;
use folo_vision::model::Detector;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::OptimizerChoice;
use folo_vision::{Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

use super::common::{
    assert_ckpts_eq, f32s, gpu_dev, gpu_lock, log_messages, pcfg, run_and_assert_resume_bit_exact_with,
    shapes_cfg, synth_train_data, train_opts,
};

fn tiny_v2_data() -> TrainData {
    synth_train_data(&shapes_cfg(2, 1, 64, 5, &["circle", "square"]))
}

fn tiny_v2_cfg(epochs: u32, aux_head_gain: f32) -> TrainConfig {
    let mut cfg = TrainConfig::for_arch("folo2-n");
    cfg.epochs = epochs;
    cfg.batch = 2;
    cfg.nbs = 2;
    cfg.imgsz = 64;
    cfg.device = "cpu".into();
    cfg.workers = 0;
    cfg.optimizer = OptimizerChoice::Musgd;
    cfg.lr0 = 0.01;
    cfg.warmup_epochs = 0.0;
    cfg.seed = 11;
    cfg.augment = folo_data::AugmentConfig::none();
    cfg.aux_head_gain = aux_head_gain;
    cfg
}

fn module_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, f32s(&nt.tensor).into_iter().map(f32::to_bits).collect()))
        .collect()
}

#[test]
fn aux_head_trains_resumes_bit_exact_and_has_zero_inference_overhead() {
    let dir = TestDir::new("v2-aux-head");
    let data = tiny_v2_data();

    let baseline_n = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    let baseline_params = baseline_n.num_parameters();
    let mut baseline_fused = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    baseline_fused.fuse().unwrap();
    let baseline_fused_params = baseline_fused.num_parameters();

    // 1. Scratch 2-epoch run with `aux_head_gain = 0.3`: trains, updates aux_head & backbone, resumes bit-exact.
    let init_aux_bits = std::cell::RefCell::new(Vec::new());
    let init_model_bits = std::cell::RefCell::new(Vec::new());
    let (dir_a, dir_b) = (dir.join("a"), dir.join("b"));
    let (log_a, _) = run_and_assert_resume_bit_exact_with(
        tiny_v2_cfg(2, 0.3),
        &data,
        &dir_a,
        &dir_b,
        "folo2-n aux_head_gain=0.3",
        |t| {
            let aux = t.aux_head().expect("AuxBackboneHead must be attached");
            let opt_names: Vec<&str> =
                t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n.as_str())).collect();
            for (name, _) in aux.named_parameters() {
                assert!(opt_names.contains(&name.as_str()), "missing aux_head param {name} in optimizer");
            }
            if let Some(ema) = t.ema_detector() {
                assert!(!ema.named_tensors().iter().any(|nt| nt.name.starts_with("aux_head.")));
            }
            *init_aux_bits.borrow_mut() = module_bits(aux);
            *init_model_bits.borrow_mut() = module_bits(t.detector());
        },
        |resumed| {
            let aux = resumed.aux_head().expect("resumed trainer keeps AuxBackboneHead");
            assert_ne!(module_bits(aux), *init_aux_bits.borrow(), "aux_head must update during epoch 1");
            assert_ne!(module_bits(resumed.detector()), *init_model_bits.borrow(), "detector must update");
        },
    );
    assert!(log_messages(&log_a).iter().any(|m| m.contains("aux backbone head")));

    // 2. Checkpoint (`last.folo`) has `aux_head.*` and ZERO `ema.aux_head.*`.
    let last = dir_a.join("weights/last.folo");
    let best = dir_a.join("weights/best.folo");
    let ckpt_file = ModelFile::open(&last).unwrap();
    assert!(!ckpt_file.names(Namespace::AuxHead).is_empty());
    assert!(!ckpt_file.names(Namespace::Ema).iter().any(|n| n.starts_with("ema.aux_head.")));

    // 3. Loading `best.folo` for inference and exporting to `FileKind::Weights` (fused & unfused) has
    //    ZERO `aux_head.*` tensors and the EXACT same parameter count as baseline `folo2-n`.
    let best_det = Detector::open(&best).unwrap();
    assert_eq!(best_det.num_parameters(), baseline_params);
    assert!(!best_det.named_tensors().iter().any(|nt| nt.name.contains("aux_head")));
    let pred = Predictor::open(&best, pcfg(64, 0.001, 300)).unwrap();
    assert_eq!(pred.detector().num_parameters(), baseline_fused_params);

    let fused_weights = dir.join("best-exported-fused.folo");
    best_det.as_v2().unwrap().export(&fused_weights, FloatDType::F32).unwrap();
    let unfused_weights = dir.join("best-exported-unfused.folo");
    FoloFile::open(&best).unwrap().export(&unfused_weights, FloatDType::F32, false).unwrap();
    for (tag, path, want_params) in [
        ("fused weights", &fused_weights, baseline_fused_params),
        ("unfused weights", &unfused_weights, baseline_params),
    ] {
        let wf = ModelFile::open(path).unwrap();
        assert_eq!(wf.metadata().kind, FileKind::Weights, "{tag} must be FileKind::Weights");
        assert!(wf.names(Namespace::AuxHead).is_empty(), "{tag} must contain ZERO aux_head.* tensors");
        assert!(
            !wf.tensor_infos().iter().any(|i| i.name.contains("aux_head")),
            "{tag} must not mention aux_head anywhere"
        );
        let det = Detector::open(path).unwrap();
        assert_eq!(det.num_parameters(), want_params, "{tag} parameter count mismatch");
    }

    // 4. `aux_head_gain = 0.0` produces bit-identical checkpoint to a baseline run with default `aux_head_gain`.
    let (dir_zero_a, dir_zero_b) = (dir.join("zero-a"), dir.join("zero-b"));
    let cfg_zero = tiny_v2_cfg(1, 0.0);
    Trainer::new(cfg_zero.clone(), data.clone(), train_opts(Some(&dir_zero_a)).0).unwrap().run().unwrap();
    let mut t_zero = Trainer::new(cfg_zero, data.clone(), train_opts(Some(&dir_zero_b)).0).unwrap();
    assert!(t_zero.aux_head().is_none());
    t_zero.run().unwrap();
    assert_ckpts_eq(
        &dir_zero_a.join("weights/last.folo"),
        &dir_zero_b.join("weights/last.folo"),
        "aux_head_gain=0.0 baseline parity",
    );
    assert!(
        ModelFile::open(dir_zero_a.join("weights/last.folo")).unwrap().names(Namespace::AuxHead).is_empty()
    );
    // And `aux_head_gain = 0.3` actually changes the learned backbone weights relative to `aux_head_gain = 0.0`
    // under the exact same 1-epoch schedule, seed, and data.
    let dir_aux_1 = dir.join("aux-1ep");
    Trainer::new(tiny_v2_cfg(1, 0.3), data.clone(), train_opts(Some(&dir_aux_1)).0).unwrap().run().unwrap();
    let det_zero = Detector::open(dir_zero_a.join("weights/last.folo")).unwrap();
    let det_aux_1 = Detector::open(dir_aux_1.join("weights/last.folo")).unwrap();
    assert_ne!(
        module_bits(&det_zero),
        module_bits(&det_aux_1),
        "aux_head_gain=0.3 must change learned weights over an equal 1-epoch baseline"
    );
    let backbone_bits = |d: &Detector| -> Vec<(String, Vec<u32>)> {
        module_bits(d).into_iter().filter(|(n, _)| n.starts_with("backbone.")).collect()
    };
    assert_ne!(
        backbone_bits(&det_zero),
        backbone_bits(&det_aux_1),
        "aux_head_gain=0.3 must change learned backbone weights over an equal 1-epoch baseline"
    );

    // 5. Transfer learning (`--weights`) with `aux_head_gain = 0.3` attaches fresh AuxBackboneHead cleanly.
    let xfer_dir = dir.join("transfer");
    let mut xfer = Trainer::new(
        tiny_v2_cfg(1, 0.3),
        data.clone(),
        TrainOptions { weights: Some(unfused_weights), ..train_opts(Some(&xfer_dir)).0 },
    )
    .unwrap();
    assert!(xfer.aux_head().is_some());
    assert_eq!(xfer.run().unwrap().epochs_completed, 1);

    // 6. GPU pipelined-step smoke test when a GPU adapter is available.
    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut gpu_cfg = tiny_v2_cfg(1, 0.3);
        gpu_cfg.device = dev.to_string();
        let mut gpu_trainer = Trainer::new(gpu_cfg, data, train_opts(None).0).unwrap();
        assert!(gpu_trainer.aux_head().is_some());
        assert_eq!(gpu_trainer.run().unwrap().epochs_completed, 1);
    }
}

#[test]
fn aux_head_composes_with_dual_scale_vfm_p4_p5() {
    use folo_data::{Dataset, ImageFormat, Split};
    use folo_vision::loss::DistillConfig;

    let dir = TestDir::new("v2-aux-head-vfm-p4-p5");
    let ds_dir = dir.join("ds");
    folo_data::synthetic::write_yolo(
        &shapes_cfg(2, 1, 64, 19, &["circle", "square"]),
        &ds_dir,
        ImageFormat::Png,
    )
    .unwrap();
    let loaded = folo_data::open(&ds_dir).unwrap();
    let train_split = std::sync::Arc::new(loaded.split(Split::Train).clone());
    let val_split = std::sync::Arc::new(loaded.split(Split::Val).clone());
    let data = TrainData { train: train_split.clone(), val: val_split, classes: loaded.classes.clone() };

    let vfm_dir = dir.join("vfm");
    std::fs::create_dir_all(&vfm_dir).unwrap();
    let files: Vec<String> = (0..train_split.len())
        .map(|i| train_split.image_path(i).unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let (gh, gw, ch, scale) = (4usize, 4usize, 8usize, 1.0f32 / 64.0);
    let rec_bytes = 4 + gh * gw * ch;
    let mut bin = Vec::with_capacity(files.len() * rec_bytes);
    for (slot, _) in files.iter().enumerate() {
        bin.extend_from_slice(&scale.to_le_bytes());
        for i in 0..gh * gw * ch {
            let v = (((slot + 1) * 7 + i * 13) % 97) as f32 / 96.0 - 0.5;
            bin.push(((v / scale).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    let meta = serde_json::json!({
        "version": 1, "model": "dinov2-test", "license": "Apache-2.0",
        "grid_h": gh, "grid_w": gw, "channels": ch, "dtype": "i8", "layout": "hwc",
        "count": files.len(), "record_bytes": rec_bytes, "files": files,
    });
    std::fs::write(vfm_dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    std::fs::write(vfm_dir.join("features.bin"), bin).unwrap();

    let mut cfg = tiny_v2_cfg(1, 0.3);
    cfg.distill = Some(DistillConfig::new_vfm_dual(vfm_dir.to_string_lossy(), 1.0, 0.5));
    let (opts, log) = train_opts(None);
    let mut trainer = Trainer::new(cfg, data, opts).unwrap();
    let before_aux = module_bits(trainer.aux_head().expect("aux_head attached"));
    let before_p5 = module_bits(trainer.distill_adapters().unwrap().vfm_p5.as_ref().unwrap());
    let before_p4 = module_bits(trainer.distill_adapters().unwrap().vfm_p4.as_ref().unwrap());
    let sum = trainer.run().unwrap();
    assert_eq!(sum.epochs_completed, 1);
    assert_ne!(module_bits(trainer.aux_head().unwrap()), before_aux, "aux_head must update");
    assert_ne!(
        module_bits(trainer.distill_adapters().unwrap().vfm_p5.as_ref().unwrap()),
        before_p5,
        "vfm_p5 must update under aux_head branch"
    );
    assert_ne!(
        module_bits(trainer.distill_adapters().unwrap().vfm_p4.as_ref().unwrap()),
        before_p4,
        "vfm_p4 must update under aux_head branch"
    );
    assert!(
        log_messages(&log)
            .iter()
            .any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 ")),
        "logs={:?}",
        log_messages(&log)
    );
}

//! End-to-end tests of training-only auxiliary backbone supervision (`aux_head_gain`) for FOLO v2.

use folo_nn::Module;
use folo_nn::io::{ModelFile, Namespace};
use folo_test_support::TestDir;
use folo_vision::model::Detector;
use folo_vision::train::OptimizerChoice;
use folo_vision::{Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

use super::common::{
    assert_ckpts_eq, gpu_dev, gpu_lock, log_messages, module_bits, pcfg, shapes_cfg, synth_train_data,
    train_opts,
};

fn tiny_v2_data() -> TrainData {
    synth_train_data(&shapes_cfg(2, 1, 64, 5, &["circle", "square"]))
}

fn tiny_v2_cfg(epochs: u32, aux_head_gain: f32) -> TrainConfig {
    TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.01,
        aux_head_gain,
        seed: 11,
        ..crate::common::tiny_v2(epochs, 2)
    }
}

#[test]
fn aux_head_trains_resumes_bit_exact_and_has_zero_inference_overhead() {
    let dir = TestDir::new("v2-aux-head");
    let data = tiny_v2_data();

    // Both the detector and training-only head update during epoch one.
    let (log_a, _) = super::check_training_module(
        tiny_v2_cfg(2, 0.3),
        &data,
        &dir.join("a"),
        &dir.join("b"),
        "folo2-n aux_head_gain=0.3",
        "aux_head.",
        |t| t.aux_head().expect("AuxBackboneHead attached"),
    );
    assert!(log_a.iter().any(|m| m.contains("aux backbone head")));
    let dir_a = dir.join("a");

    // 2. Checkpoint (`last.folo`) has `aux_head.*` and ZERO `ema.aux_head.*`.
    let last = dir_a.join("weights/last.folo");
    let best = dir_a.join("weights/best.folo");
    let ckpt_file = ModelFile::open(&last).unwrap();
    assert!(!ckpt_file.names(Namespace::AuxHead).is_empty());
    assert!(!ckpt_file.names(Namespace::Ema).iter().any(|n| n.starts_with("ema.aux_head.")));

    // 3. Loading `best.folo` for inference and exporting to `FileKind::Weights` (fused & unfused) has
    //    ZERO `aux_head.*` tensors and the EXACT same parameter count as baseline `folo2-n`.
    let (unfused_weights, baseline_fused_params) = super::check_exports(&best, true, 99);
    let pred = Predictor::open(&best, pcfg(64, 0.001, 300)).unwrap();
    assert_eq!(pred.detector().num_parameters(), baseline_fused_params);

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
    let backbone_bits = |d: &Detector| {
        module_bits(d).into_iter().filter(|(n, _, _)| n.starts_with("backbone.")).collect::<Vec<_>>()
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
    use crate::common::{write_vfm_bank, yolo_data};
    use folo_vision::loss::DistillConfig;

    let dir = TestDir::new("v2-aux-head-vfm-p4-p5");
    let cfg = shapes_cfg(2, 1, 64, 19, &["circle", "square"]);
    let (data, files) = yolo_data(&dir, cfg);
    let vfm = write_vfm_bank(&dir.join("vfm"), "dinov2-test", 8, &files, |slot, i| {
        (((slot + 1) * 7 + i * 13) % 97) as f32 / 96.0 - 0.5
    });

    let mut cfg = tiny_v2_cfg(1, 0.3);
    cfg.distill = Some(DistillConfig::new_vfm_dual(vfm, 1.0, 0.5));
    let (opts, log) = train_opts(None);
    let mut trainer = Trainer::new(cfg, data, opts).unwrap();
    let branches = |t: &Trainer| {
        let ad = t.distill_adapters().unwrap();
        [
            module_bits(t.aux_head().expect("aux_head attached")),
            module_bits(ad.vfm_p5.as_ref().unwrap()),
            module_bits(ad.vfm_p4.as_ref().unwrap()),
        ]
    };
    let before = branches(&trainer);
    assert_eq!(trainer.run().unwrap().epochs_completed, 1);
    let after = branches(&trainer);
    for (i, name) in ["aux_head", "vfm_p5", "vfm_p4"].into_iter().enumerate() {
        assert_ne!(before[i], after[i], "{name} must update under aux_head branch");
    }
    assert!(
        log_messages(&log)
            .iter()
            .any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 ")),
        "logs={:?}",
        log_messages(&log)
    );
}

//! End-to-end tests of training-only auxiliary backbone supervision (`aux_head_gain`) for FOLO v1 and v2.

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

    let (dir_zero_a, dir_zero_b, dir_aux_1) = (dir.join("zero-a"), dir.join("zero-b"), dir.join("aux-1ep"));
    let run1 = |gain: f32, d: &std::path::Path| {
        let mut t = Trainer::new(tiny_v2_cfg(1, gain), data.clone(), train_opts(Some(d)).0).unwrap();
        assert_eq!(t.aux_head().is_some(), gain > 0.0);
        t.run().unwrap();
        d.join("weights/last.folo")
    };
    let (za, zb, a1) = (run1(0.0, &dir_zero_a), run1(0.0, &dir_zero_b), run1(0.3, &dir_aux_1));
    assert_ckpts_eq(&za, &zb, "aux_head_gain=0.0 baseline parity");
    assert!(ModelFile::open(&za).unwrap().names(Namespace::AuxHead).is_empty());
    let (det_zero, det_aux_1) = (Detector::open(&za).unwrap(), Detector::open(&a1).unwrap());
    let bb = |d: &Detector| {
        module_bits(d).into_iter().filter(|(n, _, _)| n.starts_with("backbone.")).collect::<Vec<_>>()
    };
    assert!(module_bits(&det_zero) != module_bits(&det_aux_1) && bb(&det_zero) != bb(&det_aux_1));

    let xfer_opts =
        TrainOptions { weights: Some(unfused_weights), ..train_opts(Some(&dir.join("transfer"))).0 };
    let mut xfer = Trainer::new(tiny_v2_cfg(1, 0.3), data.clone(), xfer_opts).unwrap();
    assert!(xfer.aux_head().is_some() && xfer.run().unwrap().epochs_completed == 1);

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut gpu_trainer = Trainer::new(
            TrainConfig { device: dev.to_string(), ..tiny_v2_cfg(1, 0.3) },
            data,
            train_opts(None).0,
        )
        .unwrap();
        assert!(gpu_trainer.aux_head().is_some() && gpu_trainer.run().unwrap().epochs_completed == 1);
    }
}

#[test]
fn aux_head_composes_with_dual_scale_vfm_p4_p5() {
    use crate::common::{write_vfm_bank, yolo_data};
    use folo_vision::loss::DistillConfig;

    let dir = TestDir::new("v2-aux-head-vfm-p4-p5");
    let (data, files) = yolo_data(&dir, shapes_cfg(2, 1, 64, 19, &["circle", "square"]));
    let vfm = write_vfm_bank(&dir.join("vfm"), "dinov2-test", 8, &files, |slot, i| {
        (((slot + 1) * 7 + i * 13) % 97) as f32 / 96.0 - 0.5
    });

    let (opts, log) = train_opts(None);
    let mut trainer = Trainer::new(
        TrainConfig { distill: Some(DistillConfig::new_vfm_dual(vfm, 1.0, 0.5)), ..tiny_v2_cfg(1, 0.3) },
        data,
        opts,
    )
    .unwrap();
    let branches = |t: &Trainer| {
        let ad = t.distill_adapters().unwrap();
        [
            module_bits(t.aux_head().unwrap()),
            module_bits(ad.vfm_p5.as_ref().unwrap()),
            module_bits(ad.vfm_p4.as_ref().unwrap()),
        ]
    };
    let before = branches(&trainer);
    assert_eq!(trainer.run().unwrap().epochs_completed, 1);
    assert!(before.iter().zip(branches(&trainer)).all(|(b, a)| b != &a));
    assert!(
        log_messages(&log)
            .iter()
            .any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 "))
    );
}

#[test]
fn v1_compact_aux_head_composes_with_cross_kd_resumes_and_has_zero_export_cost() {
    use folo_vision::loss::DistillConfig;

    let dir = TestDir::new("v1-aux-head-cross-kd");
    let data = tiny_v2_data();
    let teacher = crate::distill::fused_teacher(&dir, "s", 131, false);
    let mut distill = DistillConfig::new(&teacher);
    distill.cross_kd_gain = 0.5;
    let cfg = TrainConfig {
        arch: "folo-n".into(),
        compact_box: Some(true),
        aux_head_gain: 0.3,
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.01,
        seed: 13,
        distill: Some(distill),
        ..crate::common::tiny_v2(2, 2)
    };
    let (log_a, _) = super::check_training_module(
        cfg,
        &data,
        &dir.join("a"),
        &dir.join("b"),
        "folo-n compact aux_head + CrossKD",
        "aux_head.",
        |t| t.aux_head().expect("AuxBackboneHead attached"),
    );
    assert!(log_a.iter().any(|m| m.contains("aux backbone head")));
    assert!(log_a.iter().any(|m| m.contains("cross_kd_gain 0.5 (1x1 adapted)")));

    let ckpt = dir.join("a/weights/last.folo");
    let ckpt_file = ModelFile::open(&ckpt).unwrap();
    assert!(!ckpt_file.names(Namespace::AuxHead).is_empty());
    assert!(!ckpt_file.names(Namespace::DistillAdapter).is_empty());
    assert!(!ckpt_file.names(Namespace::Ema).iter().any(|n| n.starts_with("ema.aux_head.")));

    let exported = dir.join("v1_compact_exported.folo");
    folo_nn::io::FoloFile::open(&ckpt)
        .unwrap()
        .export(&exported, folo_nn::io::FloatDType::F32, false)
        .unwrap();
    let ef = ModelFile::open(&exported).unwrap();
    assert!(ef.names(Namespace::AuxHead).is_empty() && ef.names(Namespace::DistillAdapter).is_empty());
    let mut ref_mc = folo_nn::io::ModelConfig::new("n", 2).unwrap();
    ref_mc.compact_box = true;
    let ref_model = folo_vision::FoloModel::new(ref_mc).unwrap();
    assert_eq!(Detector::open(&exported).unwrap().num_parameters(), ref_model.num_parameters());
}

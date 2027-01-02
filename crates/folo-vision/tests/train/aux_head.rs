//! End-to-end tests of training-only auxiliary backbone supervision (`aux_head_gain`) for v1 & v2.

use folo_nn::Module;
use folo_nn::io::{ModelFile, Namespace};
use folo_test_support::TestDir;
use folo_vision::loss::DistillConfig;
use folo_vision::model::Detector;
use folo_vision::train::OptimizerChoice;
use folo_vision::{Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

use super::common::{
    assert_ckpts_eq, gpu_dev, gpu_lock, log_messages, module_bits, pcfg, shapes_cfg, synth_train_data,
    train_opts, write_vfm_bank, yolo_data,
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
    let (dir, data) = (TestDir::new("v2-aux-head"), tiny_v2_data());
    let (log_a, _) = super::check_training_module(
        tiny_v2_cfg(2, 0.3),
        &data,
        &dir.join("a"),
        &dir.join("b"),
        "folo2-n aux_head_gain=0.3",
        "aux_head.",
        |t| t.aux_head().expect("AuxBackboneHead"),
    );
    assert!(log_a.iter().any(|m| m.contains("aux backbone head")));
    let (last, best) = (dir.join("a/weights/last.folo"), dir.join("a/weights/best.folo"));
    let ckpt_file = ModelFile::open(&last).unwrap();
    assert!(
        !ckpt_file.names(Namespace::AuxHead).is_empty()
            && !ckpt_file.names(Namespace::Ema).iter().any(|n| n.starts_with("ema.aux_head."))
    );

    let (unfused_weights, baseline_fused_params) = super::check_exports(&best, true, 99);
    assert_eq!(
        Predictor::open(&best, pcfg(64, 0.001, 300)).unwrap().detector().num_parameters(),
        baseline_fused_params
    );

    let run1 = |gain: f32, sub: &str| {
        let d = dir.join(sub);
        let mut t = Trainer::new(tiny_v2_cfg(1, gain), data.clone(), train_opts(Some(&d)).0).unwrap();
        assert_eq!(t.aux_head().is_some(), gain > 0.0);
        t.run().unwrap();
        d.join("weights/last.folo")
    };
    let (za, zb, a1) = (run1(0.0, "zero-a"), run1(0.0, "zero-b"), run1(0.3, "aux-1ep"));
    assert_ckpts_eq(&za, &zb, "aux_head_gain=0.0 parity");
    assert!(ModelFile::open(&za).unwrap().names(Namespace::AuxHead).is_empty());
    let (det_zero, det_aux) = (Detector::open(&za).unwrap(), Detector::open(&a1).unwrap());
    let bb = |d: &Detector| {
        module_bits(d).into_iter().filter(|(n, ..)| n.starts_with("backbone.")).collect::<Vec<_>>()
    };
    assert!(module_bits(&det_zero) != module_bits(&det_aux) && bb(&det_zero) != bb(&det_aux));

    let xfer_opts =
        TrainOptions { weights: Some(unfused_weights), ..train_opts(Some(&dir.join("transfer"))).0 };
    let mut xfer = Trainer::new(tiny_v2_cfg(1, 0.3), data.clone(), xfer_opts).unwrap();
    assert!(xfer.aux_head().is_some() && xfer.run().unwrap().epochs_completed == 1);

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut gpu = Trainer::new(
            TrainConfig { device: dev.to_string(), ..tiny_v2_cfg(1, 0.3) },
            data,
            train_opts(None).0,
        )
        .unwrap();
        assert!(gpu.aux_head().is_some() && gpu.run().unwrap().epochs_completed == 1);
    }
}

#[test]
fn aux_head_composes_with_vfm_dual_and_v1_compact_cross_kd() {
    let dir = TestDir::new("aux-head-compose");
    let (vfm_data, files) = yolo_data(&dir, shapes_cfg(2, 1, 64, 19, &["circle", "square"]));
    let vfm = write_vfm_bank(&dir.join("vfm"), "dinov2-test", 8, &files, |slot, i| {
        (((slot + 1) * 7 + i * 13) % 97) as f32 / 96.0 - 0.5
    });
    let (opts, log) = train_opts(None);
    let mut tr = Trainer::new(
        TrainConfig { distill: Some(DistillConfig::new_vfm_dual(vfm, 1.0, 0.5)), ..tiny_v2_cfg(1, 0.3) },
        vfm_data,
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
    let before = branches(&tr);
    assert_eq!(tr.run().unwrap().epochs_completed, 1);
    assert!(before.iter().zip(branches(&tr)).all(|(b, a)| b != &a));
    assert!(
        log_messages(&log)
            .iter()
            .any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 "))
    );

    let teacher = crate::distill::fused_teacher(&dir, "s", 131, false);
    let cfg = TrainConfig {
        arch: "folo-n".into(),
        compact_box: Some(true),
        aux_head_gain: 0.3,
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.01,
        seed: 13,
        distill: Some(DistillConfig { cross_kd_gain: 0.5, ..DistillConfig::new(&teacher) }),
        ..crate::common::tiny_v2(2, 2)
    };
    let (log_a, _) = super::check_training_module(
        cfg,
        &tiny_v2_data(),
        &dir.join("v1-a"),
        &dir.join("v1-b"),
        "folo-n compact aux_head + CrossKD",
        "aux_head.",
        |t| t.aux_head().expect("AuxBackboneHead"),
    );
    assert!(log_a.iter().any(|m| m.contains("aux backbone head")));
    assert!(log_a.iter().any(|m| m.contains("cross_kd_gain 0.5 (1x1 adapted)")));

    let ckpt = dir.join("v1-a/weights/last.folo");
    let cf = ModelFile::open(&ckpt).unwrap();
    assert!(
        !cf.names(Namespace::AuxHead).is_empty()
            && !cf.names(Namespace::DistillAdapter).is_empty()
            && !cf.names(Namespace::Ema).iter().any(|n| n.starts_with("ema.aux_head."))
    );
    let exported = dir.join("v1_compact_exported.folo");
    folo_nn::io::FoloFile::open(&ckpt)
        .unwrap()
        .export(&exported, folo_nn::io::FloatDType::F32, false)
        .unwrap();
    let ef = ModelFile::open(&exported).unwrap();
    assert!(ef.names(Namespace::AuxHead).is_empty() && ef.names(Namespace::DistillAdapter).is_empty());
    let mut ref_mc = folo_nn::io::ModelConfig::new("n", 2).unwrap();
    ref_mc.compact_box = true;
    assert_eq!(
        Detector::open(&exported).unwrap().num_parameters(),
        folo_vision::FoloModel::new(ref_mc).unwrap().num_parameters()
    );
}

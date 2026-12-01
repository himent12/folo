//! Backbone-freezing, differential `backbone_lr_scale`, GPU AMP freeze, and legacy AdamW freeze-resume tests.

use folo_nn::Module;
use folo_test_support::TestDir;

use super::super::*;
use super::{
    assert_bit_exact_resume, gpu_device_or_skip, rewrite_checkpoint_meta, small_cfg, snap_bytes,
    synthetic_data,
};

#[test]
fn freeze_backbone_epochs_freezes_unfreezes_and_resumes() {
    let data = synthetic_data(6, &["circle", "square"], 7, 0.34);
    let cfg = TrainConfig { epochs: 1, freeze_backbone_epochs: 1, ..small_cfg(OptimizerChoice::Musgd) };
    let dir = TestDir::new("train-freeze-bb");
    let mut t = Trainer::new(
        cfg.clone(),
        data.clone(),
        TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() },
    )
    .unwrap();
    let (bb_before, head_before) = (snap_bytes(t.model(), "backbone."), snap_bytes(t.model(), "head."));
    t.model().backbone.stem.conv.weight.set_requires_grad(false);
    assert_eq!(t.run().unwrap().epochs_completed, 1);
    assert_eq!(snap_bytes(t.model(), "backbone."), bb_before);
    assert_ne!(snap_bytes(t.model(), "head."), head_before);
    assert!(!t.model().backbone.stem.conv.weight.requires_grad());
    assert!(
        t.model().backbone.parameters().iter().skip(1).all(|p| p.requires_grad())
            && !t.ema_model().unwrap().is_fused()
    );
    let cont =
        assert_bit_exact_resume(TrainConfig { epochs: 2, ..cfg }, data, "train-freeze-bb-resume", |_| {});
    assert_ne!(snap_bytes(cont.model(), "backbone."), bb_before);
}

#[test]
fn backbone_lr_scale_splits_groups_scales_warmup_and_resumes() {
    let data = synthetic_data(6, &["circle", "square"], 11, 0.34);
    for opt in [OptimizerChoice::Sgd, OptimizerChoice::Adamw, OptimizerChoice::Musgd] {
        let cfg =
            TrainConfig { warmup_epochs: 1.0, warmup_bias_lr: 0.1, backbone_lr_scale: 0.1, ..small_cfg(opt) };
        let t = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
        let groups = t.param_groups();
        for base in ["decay", "bn", "bias"] {
            let gb = groups.iter().find(|g| g.name == base).expect("base");
            let gbb = groups.iter().find(|g| g.name == format!("{base}.backbone")).expect("backbone");
            assert!(gb.params.iter().all(|(n, _)| !n.starts_with("backbone.")));
            assert!(gbb.params.iter().all(|(n, _)| n.starts_with("backbone.")));
            assert!((gbb.base_lr - gb.base_lr * 0.1).abs() < 1e-12);
        }
    }
    let check_bias = |t: &Trainer| {
        let g = t.param_groups();
        let b = g.iter().find(|x| x.name == "bias").unwrap().lr;
        let bb = g.iter().find(|x| x.name == "bias.backbone").unwrap().lr;
        assert!((bb - b * 0.1).abs() < 1e-12);
    };
    let cfg = TrainConfig {
        warmup_epochs: 1.5,
        warmup_bias_lr: 0.1,
        backbone_lr_scale: 0.1,
        ..small_cfg(OptimizerChoice::Musgd)
    };
    let cont = assert_bit_exact_resume(cfg, data, "train-diff-lr-resume", check_bias);
    check_bias(&cont);
}

#[test]
fn freeze_backbone_epochs_works_with_gpu_amp() {
    let Some(dev) = gpu_device_or_skip() else { return };
    if amp_support(dev).is_err() {
        return eprintln!("note: skipping GPU AMP test, no F16 tensor cores");
    }
    let cfg = TrainConfig {
        epochs: 1,
        device: "gpu:0".into(),
        amp: true,
        freeze_backbone_epochs: 1,
        backbone_lr_scale: 0.1,
        ..small_cfg(OptimizerChoice::Musgd)
    };
    let mut t =
        Trainer::new(cfg, synthetic_data(6, &["circle", "square"], 19, 0.34), TrainOptions::default())
            .unwrap();
    let (bb_before, head_before) = (snap_bytes(t.model(), "backbone."), snap_bytes(t.model(), "head."));
    assert_eq!(t.run().unwrap().epochs_completed, 1);
    assert_eq!(snap_bytes(t.model(), "backbone."), bb_before);
    assert_ne!(snap_bytes(t.model(), "head."), head_before);
}

#[test]
fn adamw_freeze_backbone_checkpoint_and_legacy_resume() {
    let dir = TestDir::new("adamw-freeze-resume");
    let make_data = || synthetic_data(4, &["circle", "square"], 13, 0.5);
    let cfg = TrainConfig { freeze_backbone_epochs: 1, ..small_cfg(OptimizerChoice::Adamw) };
    let mut t = Trainer::new(
        cfg,
        make_data(),
        TrainOptions { run_dir: Some(dir.join("run")), ..TrainOptions::default() },
    )
    .unwrap();
    t.train_epoch(0, &mut super::super::epoch::Clock::default()).unwrap();
    t.epoch = 1;
    let ckpt = dir.join("epoch1.folo");
    t.save_checkpoint(&ckpt).unwrap();

    let f = folo_nn::io::ModelFile::open(&ckpt).unwrap();
    let oc = &f.checkpoint().unwrap().optim;
    assert!(
        oc.step > 0
            && !oc.param_steps.is_empty()
            && oc.param_steps.iter().all(|(k, &v)| k.starts_with("backbone.") && v == 0)
    );
    drop(f);

    let legacy_ckpt = dir.join("legacy-epoch1.folo");
    rewrite_checkpoint_meta(&ckpt, &legacy_ckpt, |meta, hdr| {
        let mut optim_v: serde_json::Value = serde_json::from_str(&meta.extra["folo.optim"]).unwrap();
        optim_v.as_object_mut().unwrap().remove("param_steps");
        hdr.insert("folo.optim".into(), optim_v.to_string());
    });
    let t_res =
        Trainer::resume(&legacy_ckpt, make_data(), TrainOptions::default(), ResumeOverrides::default())
            .unwrap();
    let res_oc = t_res.opt.contract();
    assert!(
        !res_oc.param_steps.is_empty()
            && res_oc.param_steps.iter().all(|(k, &v)| k.starts_with("backbone.") && v == 0)
    );
}

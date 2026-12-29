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
    assert!(
        snap_bytes(t.model(), "backbone.") == bb_before
            && snap_bytes(t.model(), "head.") != head_before
            && !t.model().backbone.stem.conv.weight.requires_grad()
            && t.model().backbone.parameters().iter().skip(1).all(|p| p.requires_grad())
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
            assert!(
                gb.params.iter().all(|(n, _)| !n.starts_with("backbone."))
                    && gbb.params.iter().all(|(n, _)| n.starts_with("backbone."))
                    && (gbb.base_lr - gb.base_lr * 0.1).abs() < 1e-12
            );
        }
    }
    let check_bias = |t: &Trainer| {
        let g = t.param_groups();
        let lr = |name| g.iter().find(|x| x.name == name).unwrap().lr;
        assert!((lr("bias.backbone") - lr("bias") * 0.1).abs() < 1e-12);
    };
    let cfg = TrainConfig {
        warmup_epochs: 1.5,
        warmup_bias_lr: 0.1,
        backbone_lr_scale: 0.1,
        ..small_cfg(OptimizerChoice::Musgd)
    };
    check_bias(&assert_bit_exact_resume(cfg, data, "train-diff-lr-resume", check_bias));
}

#[test]
fn layer_decay_preserves_base_groups_across_detector_families() {
    for (arch, optimizer) in [
        ("folo-n", OptimizerChoice::Sgd),
        ("folo2-s", OptimizerChoice::Adamw),
        ("folo2-l", OptimizerChoice::Musgd),
    ] {
        let cfg = TrainConfig {
            arch: arch.into(),
            ema: false,
            backbone_lr_scale: 0.5,
            backbone_layer_decay: 0.75,
            v2_area_attn: arch.starts_with("folo2").then_some(true),
            v2_aifi_layers: arch.starts_with("folo2").then_some(1),
            ..small_cfg(optimizer)
        };
        let t = Trainer::new(cfg, synthetic_data(4, &["circle"], 1, 0.5), TrainOptions::default()).unwrap();
        let expected = folo_nn::optim::StandardGroups::from_module(t.detector());
        let mut seen = std::collections::HashSet::new();
        let mut depths = [false; 5];
        for g in t.param_groups() {
            for (i, (name, _)) in g.params.iter().enumerate() {
                assert!(seen.insert(name));
                let Some(path) = name.strip_prefix("backbone.") else {
                    assert!(!g.name.contains(".backbone"));
                    let factor = if g.name.ends_with(".cls") { t.config().musgd.cls_lr } else { 1.0 };
                    assert_eq!(g.base_lr, t.optimizer().lr0 * factor);
                    continue;
                };
                let depth = match path.split('.').next().unwrap() {
                    "stem" | "down2" | "stage2" => 0,
                    "down3" | "stage3" => 1,
                    "down4" | "stage4" | "area_attn" => 2,
                    "down5" | "stage5" | "sppf" => 3,
                    "psa" | "hyper" | "aifi0" => 4,
                    _ => panic!("unexpected {name}"),
                };
                depths[depth] = true;
                assert_eq!(g.base_lr, t.optimizer().lr0 * (0.5 * 0.75_f64.powi(4 - depth as i32)), "{name}");
                assert_eq!(g.is_depthwise(i), expected.depthwise.contains(name));
                let base = if expected.decay.iter().any(|(n, _)| n == name) {
                    "decay"
                } else if expected.bn.iter().any(|(n, _)| n == name) {
                    "bn"
                } else {
                    "bias"
                };
                assert_eq!(g.name, format!("{base}.backbone.{}", 4 - depth));
                assert_eq!(g.weight_decay > 0.0, base == "decay");
            }
        }
        assert!(depths.into_iter().all(|x| x));
        assert_eq!(seen.len(), t.detector().parameters().len());
    }
}

#[test]
fn flat_backbone_groups_keep_checkpoint_order_and_parameter_order() {
    for scale in [1.0, 0.5] {
        let cfg = TrainConfig { backbone_lr_scale: scale, ..small_cfg(OptimizerChoice::Sgd) };
        let t = Trainer::new(cfg, synthetic_data(4, &["circle"], 1, 0.5), TrainOptions::default()).unwrap();
        let original = folo_nn::optim::StandardGroups::from_module(t.detector()).into_groups(0.01, 0.9, 0.0);
        let mut groups = t.param_groups().iter();
        for base in original {
            for bb in [false, true] {
                if bb && scale == 1.0 {
                    continue;
                }
                let group = groups.next().unwrap();
                assert_eq!(group.name, format!("{}{}", base.name, if bb { ".backbone" } else { "" }));
                let names =
                    base.params.iter().filter(|(n, _)| scale == 1.0 || n.starts_with("backbone.") == bb);
                assert!(group.params.iter().map(|p| &p.0).eq(names.map(|p| &p.0)));
            }
        }
        assert!(groups.next().is_none());
    }
}

#[test]
fn layer_decay_scales_bias_warmup_and_resumes_exactly() {
    let cfg = TrainConfig {
        warmup_epochs: 1.5,
        warmup_bias_lr: 0.1,
        backbone_lr_scale: 0.5,
        backbone_layer_decay: 0.75,
        ..small_cfg(OptimizerChoice::Musgd)
    };
    let data = synthetic_data(6, &["circle", "square"], 11, 0.34);
    let check = |t: &Trainer| {
        let lr = |name: &str| t.param_groups().iter().find(|g| g.name == name).unwrap().lr;
        for n in 0..=4 {
            let expected = lr("bias") * 0.5 * 0.75_f64.powi(n);
            assert!((lr(&format!("bias.backbone.{n}")) - expected).abs() < 1e-12);
        }
    };
    check(&assert_bit_exact_resume(cfg, data, "train-layer-lr", check));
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
    assert!(snap_bytes(t.model(), "backbone.") == bb_before && snap_bytes(t.model(), "head.") != head_before);
}

#[test]
fn adamw_freeze_backbone_checkpoint_and_legacy_resume() {
    let (dir, make_data) =
        (TestDir::new("adamw-freeze-resume"), || synthetic_data(4, &["circle", "square"], 13, 0.5));
    let cfg = TrainConfig { freeze_backbone_epochs: 1, ..small_cfg(OptimizerChoice::Adamw) };
    let mut t =
        Trainer::new(cfg, make_data(), TrainOptions { run_dir: Some(dir.join("run")), ..Default::default() })
            .unwrap();
    t.train_epoch(0, &mut super::super::epoch::Clock::default()).unwrap();
    t.epoch = 1;
    let (ckpt, legacy_ckpt) = (dir.join("epoch1.folo"), dir.join("legacy-epoch1.folo"));
    t.save_checkpoint(&ckpt).unwrap();

    let check_frozen = |oc: &folo_nn::optim::OptimContract| {
        assert!(
            !oc.param_steps.is_empty()
                && oc.param_steps.iter().all(|(k, &v)| k.starts_with("backbone.") && v == 0)
        );
    };
    let f = folo_nn::io::ModelFile::open(&ckpt).unwrap();
    assert!(f.checkpoint().unwrap().optim.step > 0);
    check_frozen(&f.checkpoint().unwrap().optim);
    drop(f);

    rewrite_checkpoint_meta(&ckpt, &legacy_ckpt, |meta, hdr| {
        let mut optim_v: serde_json::Value = serde_json::from_str(&meta.extra["folo.optim"]).unwrap();
        optim_v.as_object_mut().unwrap().remove("param_steps");
        hdr.insert("folo.optim".into(), optim_v.to_string());
    });
    let t_res =
        Trainer::resume(&legacy_ckpt, make_data(), TrainOptions::default(), ResumeOverrides::default())
            .unwrap();
    check_frozen(&t_res.opt.contract());
}

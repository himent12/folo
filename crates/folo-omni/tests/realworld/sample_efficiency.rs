//! PR-11 sample-efficiency integration tests:
//! detector pseudo-labeling pipeline, stage-safe `vision_transfer`, and parameter-efficient
//! `OmniAdaptScope` bitwise freezing & bit-exact checkpoint resume.

use std::path::Path;
use std::sync::Arc;

use crate::common::*;
use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{WorldImportConfig, import_frames_passive, open_world};
use folo_data::{Image, ImageFormat, write_image};
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_omni::{
    OmniAdaptScope, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer, PseudoLabelConfig,
    PseudoLabelTeacher, filter_temporal_boxes, pseudo_label_world_dataset, transfer_from_world_or_vision,
};
use folo_test_support::TestDir;
use folo_vision::model::FoloModel;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldOptimizerChoice};

fn write_synthetic_frame(path: &Path, phase: u8) {
    let mut img = Image::new(32, 32, [20, 30, 40]);
    let (ox, oy) = (((phase as i64 * 3) % 16) + 4, ((phase as i64 * 2) % 14) + 4);
    img.fill_rect(ox, oy, ox + 10, oy + 10, [220, 80, 40]);
    write_image(&img, path, ImageFormat::Png).unwrap();
}

fn joint_training(epochs: u32, seed: u64) -> OmniTrainConfig {
    OmniTrainConfig {
        lr0: 3e-4,
        weight_decay: 1e-2,
        self_forcing_prob: 0.2,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        ..joint_cfg(epochs, 2, seed)
    }
}

#[test]
fn pseudo_label_v2_omni_temporal_filter_and_joint_smoke() {
    let persistent = |x: f32| mk_box(0, x, 0.5, 0.24, 0.24);
    let flicker_fp = mk_box(1, 0.85, 0.15, 0.12, 0.12);
    let seq = vec![
        vec![persistent(0.30)],
        vec![persistent(0.32)],
        vec![persistent(0.34), flicker_fp],
        vec![persistent(0.36)],
        vec![persistent(0.38)],
    ];
    let (filtered, dropped) = filter_temporal_boxes(&seq, 0.35, 1);
    assert!(dropped == 1 && filtered[2] == vec![persistent(0.34)] && filtered.iter().all(|f| f.len() == 1));

    let (raw_dir, ds_dir) = (TestDir::new("p11-passive-raw"), TestDir::new("p11-passive-ds"));
    for ep in 0..2 {
        let ep_dir = raw_dir.path().join(format!("clip_{ep}"));
        std::fs::create_dir_all(&ep_dir).unwrap();
        for fi in 0..4u8 {
            write_synthetic_frame(&ep_dir.join(format!("frame_{fi:03}.png")), ep as u8 * 7 + fi);
        }
    }
    let imp = import_frames_passive(
        raw_dir.path(),
        ds_dir.path(),
        &WorldImportConfig { val_fraction: 0.0, test_fraction: 0.0, ..Default::default() },
    )
    .unwrap();
    assert!(imp.episodes == [2, 0, 0] && imp.inferred_flip_action_map.is_some());

    let mut v2 = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut Rng::seed(701)).unwrap();
    let cls3 = vec!["agent".into(), "target".into(), "wall".into()];
    v2.set_classes(cls3.clone()).unwrap();
    v2.set_imgsz(64);
    {
        let _ng = no_grad();
        let b = v2.head.levels[0].cls_branch.out.bias.as_ref().unwrap();
        b.copy_from(&Tensor::from_vec(vec![0.8f32; b.numel()], b.dims()).unwrap()).unwrap();
    }
    let pl_cfg = PseudoLabelConfig {
        conf_threshold: 0.35,
        iou_threshold: 0.55,
        max_boxes_per_frame: 4,
        min_box_area_frac: 0.0,
        temporal_iou_confirm: 0.0,
        temporal_window: 1,
        device: Device::Cpu,
    };
    let rep_v2 =
        pseudo_label_world_dataset(ds_dir.path(), PseudoLabelTeacher::Vision(v2.into()), &pl_cfg).unwrap();
    assert_eq!(
        (&rep_v2.splits_written, rep_v2.episodes_processed, rep_v2.frames_processed, &rep_v2.classes),
        (&vec!["train".to_string()], 2, 8, &cls3)
    );
    assert!(rep_v2.raw_boxes == rep_v2.kept_boxes + rep_v2.temporal_filtered_boxes && rep_v2.kept_boxes > 0);

    let loaded = open_world(ds_dir.path()).unwrap();
    let sidecar = loaded.train.load_boxes().unwrap().unwrap();
    assert_eq!((&sidecar.classes, sidecar.episodes.len()), (&cls3, 2));

    let mcfg = tiny_disc_cfg([32, 32], 3, 2, 1).with_class_names(cls3).with_reward_done(false);
    let mut trainer =
        new_world_tr(mcfg, 703, Arc::new(loaded.train), None, joint_training(1, 702), None).unwrap();
    let ep0 = trainer.train_epoch(0, None).unwrap().unwrap();
    assert!(ep0.train_loss.total.is_finite() && ep0.train_loss.flow > 0.0 && ep0.train_loss.det > 0.0);

    let omni_ds_dir = TestDir::new("p11-omni-teacher-ds");
    write_arena(&omni_ds_dir, 2, 0.5, [32, 32], 3, false, 704);
    let teacher_omni = new_model(
        tiny_disc_cfg([32, 32], 2, 2, 9).with_class_names(vec!["player".into(), "star".into()]),
        705,
    );
    {
        let _ng = no_grad();
        let b = teacher_omni.detect_head.levels[0].cls_branch.out.bias.as_ref().unwrap();
        b.copy_from(&Tensor::from_vec(vec![0.8f32; b.numel()], b.dims()).unwrap()).unwrap();
    }
    let rep_omni = pseudo_label_world_dataset(
        omni_ds_dir.path(),
        PseudoLabelTeacher::Omni(Box::new(teacher_omni)),
        &PseudoLabelConfig {
            conf_threshold: 0.35,
            iou_threshold: 0.55,
            max_boxes_per_frame: 4,
            temporal_iou_confirm: 0.1,
            temporal_window: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (&rep_omni.splits_written, rep_omni.episodes_processed, rep_omni.frames_processed),
        (&vec!["train".into(), "val".into()], 2, 8)
    );
    assert!(
        rep_omni.raw_boxes > 0
            && rep_omni.raw_boxes == rep_omni.kept_boxes + rep_omni.temporal_filtered_boxes
    );
    let loaded_omni = open_world(omni_ds_dir.path()).unwrap();
    assert!(
        loaded_omni.train.load_boxes().unwrap().is_some() && loaded_omni.val.load_boxes().unwrap().is_some()
    );
}

#[test]
fn vision_transfer_is_stage_safe_transfers_lazy_align_head_and_preserves_bn_bias() {
    let dir = TestDir::new("p11-vision-transfer");

    let v1 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(801)).unwrap();
    perturb_bn_and_gamma(&v1, 802);
    let v1_path = dir.path().join("v1.folo");
    v1.save(&v1_path).unwrap();

    let tiny = new_model(tiny_disc_cfg([32, 32], 4, 2, 4), 803);
    let tiny_before = tensor_bits_map(&tiny);
    let rep_v1 = transfer_from_world_or_vision(&tiny, &v1_path).unwrap();
    for forbidden in [
        "encoder.stem_conv.conv.weight",
        "encoder.stem_res.conv1.weight",
        "encoder.stem_res.conv2.weight",
        "encoder.stage2.conv1.weight",
        "encoder.stage2.conv2.weight",
    ] {
        assert!(!rep_v1.loaded_names.iter().any(|n| n == forbidden));
        assert_eq!(tensor_bits_map(&tiny)[forbidden], tiny_before[forbidden]);
    }

    let v2_cfg = FoloV2Config::new("n", 4).unwrap().with_iou_head(true).with_spd_stem(false);
    let v2_u = FoloV2Model::with_rng(v2_cfg, &mut Rng::seed(804)).unwrap();
    perturb_bn_and_gamma(&v2_u, 805);
    let v2_f = v2_u.fused_eval_clone().unwrap();
    let (v2_up, v2_fp) = (dir.path().join("v2_u.folo"), dir.path().join("v2_f.folo"));
    v2_u.save(&v2_up).unwrap();
    v2_f.save(&v2_fp).unwrap();

    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_iou_head(true);
    let (o_u, o_f) = (new_model(nano_cfg.clone(), 806), new_model(nano_cfg.clone(), 806));
    let nano_before = tensor_bits_map(&o_u);
    let (rep_u, rep_f) = (
        transfer_from_world_or_vision(&o_u, &v2_up).unwrap(),
        transfer_from_world_or_vision(&o_f, &v2_fp).unwrap(),
    );
    assert!(rep_u.loaded_names == rep_f.loaded_names && rep_u.loaded >= 24);

    for forbidden in
        ["encoder.stem_conv.conv.weight", "encoder.stem_res.conv1.weight", "encoder.stage2.conv1.weight"]
    {
        assert!(
            !rep_u.loaded_names.iter().any(|n| n == forbidden)
                && tensor_bits_map(&o_u)[forbidden] == nano_before[forbidden]
        );
    }
    for expected in [
        "encoder.down5.conv.weight",
        "neck.td4_proj.conv.weight",
        "detect_head.box.p3.conv1.conv.weight",
        "detect_head.box.p3.out.weight",
        "detect_head.box.p3.out.bias",
        "detect_head.box.p3.iou_out.weight",
        "detect_head.box.p3.iou_out.bias",
        "detect_head.box.p4.conv0.conv.weight",
        "detect_head.box.p5.conv0.conv.weight",
        "detect_head.cls.p3.conv1.conv.weight",
        "detect_head.cls.p3.out.weight",
        "detect_head.cls.p3.out.bias",
        "detect_head.cls.p4.conv1.conv.weight",
        "detect_head.cls.p5.conv1.conv.weight",
    ] {
        assert!(rep_u.loaded_names.iter().any(|n| n == expected), "missing `{expected}`");
    }

    for name in &rep_u.loaded_names {
        assert!(max_abs_diff(&tensor_f32(&o_u, name), &tensor_f32(&o_f, name)) < 1e-4);
    }
    assert!(
        max_abs_diff(
            &tensor_f32(&v2_f, "head.cls.p3.out.bias"),
            &tensor_f32(&o_u, "detect_head.cls.p3.out.bias")
        ) < 1e-4
    );
    let nano_after = tensor_bits_map(&o_u);
    for (n, bv) in &nano_before {
        if [".norm.weight", ".norm.bias", ".norm1.weight", ".norm1.bias", ".norm2.weight", ".norm2.bias"]
            .iter()
            .any(|s| n.ends_with(s))
        {
            assert_eq!(&nano_after[n], bv, "GroupNorm `{n}` must stay untouched");
        }
    }

    {
        let _ng = no_grad();
        let bn_shifted = FoloV2Model::with_rng(
            FoloV2Config::new("n", 4).unwrap().with_iou_head(true).with_spd_stem(false),
            &mut Rng::seed(807),
        )
        .unwrap();
        for (name, val) in [
            ("backbone.down5.bn.running_mean", 2.0f32),
            ("backbone.down5.bn.running_var", 0.04),
            ("backbone.down5.bn.bias", 0.0),
        ] {
            let t = bn_shifted.named_tensors().into_iter().find(|nt| nt.name == name).unwrap().tensor;
            t.copy_from(&Tensor::from_vec(vec![val; t.numel()], t.dims()).unwrap()).unwrap();
        }
        let shifted_p = dir.path().join("v2_bn_shifted.folo");
        bn_shifted.save(&shifted_p).unwrap();
        let o_s = new_model(nano_cfg, 808);
        let _ = transfer_from_world_or_vision(&o_s, &shifted_p).unwrap();
        let p5 =
            o_s.encoder.forward(&Tensor::randn([1, 3, 64, 64], 0.5, 0.5, &mut Rng::seed(809))).unwrap().p5;
        assert!(to_cpu_f32(&p5).into_iter().fold(f32::NEG_INFINITY, f32::max) > 0.25);
    }

    let v2_named_p = dir.path().join("v2_named.folo");
    let v2_named = FoloV2Model::with_rng(
        FoloV2Config::new("n", 2).unwrap().with_iou_head(true).with_spd_stem(false),
        &mut Rng::seed(810),
    )
    .unwrap();
    let v2_named_meta = folo_nn::io::Metadata::new(
        folo_nn::io::FileKind::Weights,
        v2_named.config().to_model_config().unwrap(),
        vec!["player".into(), "wall".into()],
        64,
    )
    .unwrap();
    folo_nn::io::save_weights(&v2_named_p, &v2_named_meta, &v2_named).unwrap();
    let o_swapped = new_model(
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 2, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_iou_head(true)
            .with_class_names(vec!["wall".into(), "player".into()]),
        811,
    );
    let rep_swapped = transfer_from_world_or_vision(&o_swapped, &v2_named_p).unwrap();
    assert!(
        !rep_swapped.loaded_names.iter().any(|n| n.starts_with("detect_head.cls.") && n.contains(".out."))
    );
    assert!(rep_swapped.loaded_names.iter().any(|n| n == "detect_head.box.p3.out.weight"));

    let o_latent = new_model(
        OmniModelConfig::new(
            OmniScale::Nano,
            [128, 128],
            4,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_latent(4, 4)
        .with_iou_head(true),
        812,
    );
    if let Ok(rep_lat) = transfer_from_world_or_vision(&o_latent, &v2_up) {
        assert!(!rep_lat.loaded_names.iter().any(|n| n.starts_with("detect_head.")));
    }
}

#[test]
fn adapt_scope_bitwise_freezes_excluded_params_and_resumes_bit_exactly() {
    let ds_dir = TestDir::new("p11-adapt-ds");
    let ds = make_arena_world_ds(&ds_dir, 2, 4, true, 901);
    let mcfg = tiny_disc_cfg([32, 32], 4, 2, 9)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);

    let nano = new_model(
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 2, WorldActionConfig::Discrete { num_actions: 9 }),
        902,
    );
    let (peft_n, total_n) = nano.named_parameters().into_iter().fold((0usize, 0usize), |(p, t), (n, x)| {
        (
            p + if OmniAdaptScope::DynamicsNormAndBridges.trains_param(&n) { x.numel() } else { 0 },
            t + x.numel(),
        )
    });
    assert!((0.05..=0.30).contains(&(peft_n as f64 / total_n as f64)));

    for (scope, opt) in [
        (OmniAdaptScope::DynamicsNormAndBridges, WorldOptimizerChoice::AdamW),
        (OmniAdaptScope::DynamicsAndBridgesOnly, WorldOptimizerChoice::AdamW),
        (OmniAdaptScope::BridgesAndHeadOnly, WorldOptimizerChoice::MuSgd),
    ] {
        let model = new_model(mcfg.clone(), 903);
        let before = snapshot_param_bits(&model);
        let tcfg =
            OmniTrainConfig { optimizer: opt, lr0: 2e-3, adapt_scope: scope, ..joint_training(2, 904) };
        let mut trainer = OmniTrainer::new_world(model, ds.clone(), None, tcfg, None).unwrap();
        assert_eq!(trainer.run(None, None).unwrap().epochs_completed, 2);
        let after = snapshot_param_bits(&trainer.into_model());
        let updated =
            assert_only_matching_params_changed(&before, &after, |n| scope.trains_param(n), "scope");
        let frozen = before.iter().filter(|(n, _)| !scope.trains_param(n)).count();
        assert!(frozen > 20 && updated > 5);
    }

    let run_dir = TestDir::new("p11-adapt-resume");
    let base_cfg = OmniTrainConfig {
        lr0: 2e-3,
        adapt_scope: OmniAdaptScope::DynamicsNormAndBridges,
        use_ema: true,
        ..joint_training(2, 905)
    };
    let mut ref_tr = new_world_tr(mcfg.clone(), 906, ds.clone(), None, base_cfg.clone(), None).unwrap();
    ref_tr.run(None, None).unwrap();
    let ref_bits = tensor_bits_map(&ref_tr.into_model());

    let mut split_tr = new_world_tr(mcfg, 906, ds.clone(), None, base_cfg, Some(&run_dir)).unwrap();
    split_tr.train_epoch(0, None).unwrap().unwrap();
    drop(split_tr);

    let mut resumed = OmniTrainer::resume(
        run_dir.path().join("weights/last.folo"),
        ds,
        None,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    resumed.run(None, None).unwrap();
    assert_eq!(tensor_bits_map(&resumed.into_model()), ref_bits);

    let no_prior_cfg = tiny_disc_cfg([32, 32], 4, 2, 9).with_object_prior(false);
    let mut bad_ws = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        adapt_scope: OmniAdaptScope::BridgesAndHeadOnly,
        ..OmniTrainConfig::default()
    };
    bad_ws.objective.future_feat_weight = 0.0;
    assert!(bad_ws.validate(&no_prior_cfg).is_err());
    assert!(
        OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            adapt_scope: OmniAdaptScope::DynamicsAndBridgesOnly,
            aux_vision_every: 1,
            ..OmniTrainConfig::default()
        }
        .validate(&no_prior_cfg)
        .is_err()
    );
}

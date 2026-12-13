//! Freeze-encoder epochs, differential LR groups, World + Vision co-training cadence/resume,
//! and rectangular (`[128, 64]`, `[64, 32]`) VisionOnly & Joint aux-vision integration tests.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_data::world::{
    FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldBoxSidecar, WorldDataset, WorldSynthConfig, open_world, write_world_synth,
};
use folo_data::{
    AugmentConfig, BBox, DataLoader, Dataset, Image, InMemoryDataset, LoaderConfig, Sample, Split,
};
use folo_omni::{FoloOmniModel, OmniBestMetric, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer};
use folo_test_support::TestDir;
use folo_world::{WorldActionConfig, WorldOptimizerChoice};

use crate::{
    RenamedVisionDs, WrapWorldDs, joint_cfg, make_arena_world_ds, make_tiny_vision_ds, snapshot_param_bits,
    tiny_arena_model_cfg, vision_cfg,
};

#[test]
fn freeze_encoder_differential_lr_co_training_and_rectangular_vision() {
    // 1. Differential LR groups for AdamW & MuSgd + freeze_encoder_epochs across epochs, resume & standalone steps.
    let mcfg = tiny_arena_model_cfg(2, 0).with_predictive_fusion(true).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(3401)).unwrap();
    for choice in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let opt = OmniTrainConfig {
            optimizer: choice,
            lr0: 4e-4,
            head_lr_scale: 3.0,
            encoder_lr_scale: 0.25,
            dynamics_lr_scale: 1.5,
            weight_decay: 1e-2,
            ..OmniTrainConfig::default()
        }
        .build_optimizer(&model)
        .unwrap();
        let find = |n: &str| opt.groups().iter().find(|g| g.name == n).unwrap();
        assert!((find("decay.head").base_lr - 1.2e-3).abs() < 1e-12);
        assert!((find("decay.encoder").base_lr - 1.0e-4).abs() < 1e-12);
        assert!((find("decay.dynamics").base_lr - 6.0e-4).abs() < 1e-12);
        assert!(
            find("decay.encoder")
                .params
                .iter()
                .all(|(n, _)| n.starts_with("encoder.") || n.starts_with("neck."))
        );
    }

    let wdir = TestDir::new("omni-freeze-ds");
    let frun = TestDir::new("omni-freeze-run");
    let train_ds = make_arena_world_ds(&wdir, 2, 4, true, 3402);
    let init_bits = snapshot_param_bits(&model);
    let fcfg = OmniTrainConfig {
        encoder_lr_scale: 0.5,
        dynamics_lr_scale: 1.5,
        freeze_encoder_epochs: 1,
        weight_decay: 1e-2,
        ..joint_cfg(2, 2, 3403)
    };
    let mut ftr =
        OmniTrainer::new_world(model, train_ds.clone(), None, fcfg.clone(), Some(frun.path().to_path_buf()))
            .unwrap();
    assert!(ftr.train_epoch(0, None).unwrap().unwrap().train_loss.is_finite());
    let e0_bits = snapshot_param_bits(ftr.model());
    assert!(
        init_bits
            .iter()
            .zip(&e0_bits)
            .filter(|((n, a), (_, b))| {
                if n.starts_with("encoder.") || n.starts_with("neck.") {
                    assert_eq!(a, b, "frozen `{n}` changed");
                    true
                } else {
                    false
                }
            })
            .count()
            > 10
    );
    drop(ftr);
    let mut fres = OmniTrainer::resume(
        frun.path().join("weights/last.folo"),
        train_ds.clone(),
        None,
        Some(frun.path().to_path_buf()),
    )
    .unwrap();
    fres.train_epoch(1, None).unwrap().unwrap();
    let e1_bits = snapshot_param_bits(fres.model());
    assert!(
        e0_bits
            .iter()
            .zip(&e1_bits)
            .filter(|((n, a), (_, b))| (n.starts_with("encoder.") || n.starts_with("neck.")) && a != b)
            .count()
            > 10
    );

    // Standalone step_world_batch & step_vision_batch also honor freeze_encoder_epochs.
    let m_sw = FoloOmniModel::new(mcfg, &mut Rng::seed(6402)).unwrap();
    let sw_init = snapshot_param_bits(&m_sw);
    let mut sw_tr = OmniTrainer::new_world(m_sw, train_ds.clone(), None, fcfg, None).unwrap();
    let w_batch = SequenceLoader::new(
        train_ds,
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            load_boxes: true,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap()
    .epoch(0)
    .next()
    .unwrap()
    .unwrap();
    assert!(sw_tr.step_world_batch(&w_batch).unwrap().is_finite());
    for ((n, a), (_, b)) in sw_init.iter().zip(snapshot_param_bits(sw_tr.model())) {
        if n.starts_with("encoder.") || n.starts_with("neck.") {
            assert_eq!(*a, b, "step_world_batch mutated frozen `{n}`");
        }
    }
    let vdir = TestDir::new("omni-step-freeze-vis");
    let (vds, _, vmcfg) = make_tiny_vision_ds(&vdir, 4, 32, 6404);
    let m_sv = FoloOmniModel::new(vmcfg, &mut Rng::seed(6405)).unwrap();
    let sv_init = snapshot_param_bits(&m_sv);
    let mut sv_tr = OmniTrainer::new_vision(
        m_sv,
        vds.clone(),
        None,
        OmniTrainConfig { freeze_encoder_epochs: 1, weight_decay: 1e-2, ..vision_cfg(2, 2, 6406) },
        None,
    )
    .unwrap();
    let v_batch = DataLoader::new(
        vds.clone(),
        LoaderConfig { batch_size: 2, imgsz: 32, workers: 0, augment: None, ..LoaderConfig::default() },
    )
    .unwrap()
    .epoch(0)
    .next()
    .unwrap()
    .unwrap();
    assert!(sv_tr.step_vision_batch(&v_batch).unwrap().is_finite());
    for ((n, a), (_, b)) in sv_init.iter().zip(snapshot_param_bits(sv_tr.model())) {
        if n.starts_with("encoder.") || n.starts_with("neck.") {
            assert_eq!(*a, b, "step_vision_batch mutated frozen `{n}`");
        }
    }

    // 2. Co-training: class mismatch rejection (including empty model.class_names), convergence,
    //    resume reattach requirement + bit-exact resume + standalone cadence.
    let ct_wdir = TestDir::new("omni-cotrain-w");
    let ct_vdir = TestDir::new("omni-cotrain-v");
    let ct_run = TestDir::new("omni-cotrain-run");
    let unboxed_w = make_arena_world_ds(&ct_wdir, 2, 4, false, 6101);
    let (ct_vis, _, ct_vmcfg) = make_tiny_vision_ds(&ct_vdir, 6, 32, 6102);

    // Pixel Joint rejects swapped aux classes even when model.class_names is empty.
    let ep0_id = unboxed_w.episode_id(0).to_string();
    let sidecar = WorldBoxSidecar {
        classes: vec!["a".into(), "b".into()],
        episodes: std::collections::BTreeMap::from([(
            ep0_id,
            vec![vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }]; unboxed_w.episode_len(0)],
        )]),
    };
    let one_ep_dir = TestDir::new("omni-1ep");
    let one_ep_w = make_arena_world_ds(&one_ep_dir, 1, 4, false, 6201);
    let boxed_w: Arc<dyn WorldDataset> = Arc::new(WrapWorldDs {
        inner: one_ep_w,
        episode_ids: None,
        sidecar: Some(sidecar),
        action_space_override: None,
    });
    let empty_mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(false);
    let swapped_v: Arc<dyn Dataset> =
        Arc::new(RenamedVisionDs { inner: ct_vis.clone(), classes: vec!["b".into(), "a".into()] });
    let match_v: Arc<dyn Dataset> =
        Arc::new(RenamedVisionDs { inner: ct_vis.clone(), classes: vec!["a".into(), "b".into()] });
    let ct_jcfg = OmniTrainConfig { aux_vision_every: 1, ..joint_cfg(1, 2, 6204) };
    assert!(
        OmniTrainer::new_world(
            FoloOmniModel::new(empty_mcfg.clone(), &mut Rng::seed(1)).unwrap(),
            boxed_w.clone(),
            None,
            ct_jcfg.clone(),
            None
        )
        .unwrap()
        .with_aux_vision_dataset(swapped_v, None)
        .is_err()
    );
    assert!(
        OmniTrainer::new_world(
            FoloOmniModel::new(empty_mcfg, &mut Rng::seed(1)).unwrap(),
            boxed_w,
            None,
            ct_jcfg,
            None
        )
        .unwrap()
        .with_aux_vision_dataset(match_v, None)
        .is_ok()
    );

    // WorldSelfSupervised + aux vision: convergence & bit-exact resume across mid-cadence boundary.
    let ct_mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        ct_vmcfg.num_classes,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(ct_vmcfg.class_names)
    .with_reward_done(false);
    let init_m = FoloOmniModel::new(ct_mcfg.clone(), &mut Rng::seed(6103)).unwrap();
    let ct_cfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 3,
        lr0: 2e-3,
        aux_vision_every: 3,
        aux_vision_weight: 0.5,
        ..joint_cfg(3, 2, 6104)
    };
    let aug = Some(AugmentConfig {
        mosaic: 0.0,
        mixup: 0.0,
        copy_paste: 0.0,
        fliplr: 0.5,
        ..AugmentConfig::default()
    });
    let mut full = OmniTrainer::new_world(
        init_m.clone_weights().unwrap(),
        unboxed_w.clone(),
        None,
        ct_cfg.clone(),
        None,
    )
    .unwrap()
    .with_aux_vision_dataset(ct_vis.clone(), aug)
    .unwrap();
    let fsum = full.run(None, None).unwrap();
    assert!(
        fsum.epoch_reports[0].train_loss.det > 0.0
            && fsum.epoch_reports[2].train_loss.flow < fsum.epoch_reports[0].train_loss.flow
    );

    let mut split = OmniTrainer::new_world(
        init_m,
        unboxed_w.clone(),
        None,
        ct_cfg.clone(),
        Some(ct_run.path().to_path_buf()),
    )
    .unwrap()
    .with_aux_vision_dataset(ct_vis.clone(), aug)
    .unwrap();
    split.train_epoch(0, None).unwrap().unwrap();
    drop(split);
    let ckpt = ct_run.path().join("weights/last.folo");
    let mut unatt =
        OmniTrainer::resume(&ckpt, unboxed_w.clone(), None, Some(ct_run.path().to_path_buf())).unwrap();
    let wb_u = SequenceLoader::new(
        unboxed_w.clone(),
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            normalize: FrameNormalize::NegOneToOne,
            shuffle: false,
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            workers: 0,
            load_boxes: false,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap()
    .epoch(0)
    .next()
    .unwrap()
    .unwrap();
    let vb_u = DataLoader::new(
        ct_vis.clone(),
        LoaderConfig { batch_size: 2, imgsz: 32, workers: 0, augment: None, ..LoaderConfig::default() },
    )
    .unwrap()
    .epoch(0)
    .next()
    .unwrap()
    .unwrap();
    assert!(
        unatt.train_epoch(1, None).is_err()
            && unatt.run_steps(1, None, None).is_err()
            && unatt.run(None, None).is_err()
            && unatt.step_world_batch(&wb_u).is_err()
            && unatt.step_vision_batch(&vb_u).is_err()
    );
    assert!(
        OmniTrainer::resume(&ckpt, unboxed_w.clone(), None, None)
            .unwrap()
            .with_aux_vision_dataset(ct_vis.clone(), None)
            .is_err()
    );
    let mut res = unatt.with_aux_vision_dataset(ct_vis.clone(), aug).unwrap();
    let rsum = res.run(None, None).unwrap();
    assert_eq!(
        rsum.epoch_reports[1].train_loss.total.to_bits(),
        fsum.epoch_reports[2].train_loss.total.to_bits()
    );
    assert_eq!(snapshot_param_bits(res.model()), snapshot_param_bits(full.model()));

    // Standalone step_world_batch honors aux_vision_every=2 cadence.
    let cad_cfg = OmniTrainConfig { aux_vision_every: 2, ..ct_cfg };
    let mut t_aux = OmniTrainer::new_world(
        FoloOmniModel::new(ct_mcfg.clone(), &mut Rng::seed(7206)).unwrap(),
        unboxed_w.clone(),
        None,
        cad_cfg.clone(),
        None,
    )
    .unwrap()
    .with_aux_vision_dataset(ct_vis, None)
    .unwrap();
    let mut t_pl = OmniTrainer::new_world(
        FoloOmniModel::new(ct_mcfg, &mut Rng::seed(7206)).unwrap(),
        unboxed_w,
        None,
        cad_cfg,
        None,
    )
    .unwrap();
    t_aux.step_world_batch(&wb_u).unwrap();
    t_pl.step_world_batch(&wb_u).unwrap();
    assert_eq!(snapshot_param_bits(t_aux.model()), snapshot_param_bits(t_pl.model()));
    t_aux.step_world_batch(&wb_u).unwrap();
    t_pl.step_world_batch(&wb_u).unwrap();
    assert_ne!(snapshot_param_bits(t_aux.model()), snapshot_param_bits(t_pl.model()));

    // 3. Rectangular [128, 64] VisionOnly train+val+resume + [64, 32] Joint with aux vision.
    let mk_rect_ds = |split: Split| -> Arc<dyn Dataset> {
        let mk = |w: u32, h: u32, r: [u32; 4], cls: u32| {
            let mut img = Image::new(w, h, [20, 25, 30]);
            img.fill_rect(r[0] as i64, r[1] as i64, r[2] as i64, r[3] as i64, [230, 60, 40]);
            Sample { image: img, boxes: vec![BBox::from_pixel_xyxy(cls, r.map(|v| v as f32), w, h)] }
        };
        Arc::new(InMemoryDataset {
            samples: vec![
                mk(160, 90, [40, 20, 100, 70], 0),
                mk(96, 96, [24, 24, 72, 72], 1),
                mk(64, 128, [16, 32, 48, 96], 0),
                mk(192, 64, [48, 12, 144, 52], 1),
            ],
            classes: vec!["enemy".into(), "loot".into()],
            split,
        })
    };
    let rdir = TestDir::new("omni-rect-vision");
    let (r_tr, r_va) = (mk_rect_ds(Split::Train), mk_rect_ds(Split::Val));
    let rmcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 64],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["enemy".into(), "loot".into()]);
    let rtcfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 2,
        val_every: 1,
        best_metric: OmniBestMetric::joint_balanced(),
        vision_augment: Some(AugmentConfig {
            mosaic: 0.75,
            mixup: 0.25,
            copy_paste: 0.25,
            fliplr: 0.5,
            flipud: 0.25,
            degrees: 5.0,
            scale: 0.25,
            translate: 0.1,
            erasing_prob: 0.25,
            ..AugmentConfig::default()
        }),
        cache_ram: true,
        loader_workers: 2,
        seed: 4242,
        ..OmniTrainConfig::default()
    };
    let ref_s = OmniTrainer::new_vision(
        FoloOmniModel::new(rmcfg.clone(), &mut Rng::seed(11)).unwrap(),
        r_tr.clone(),
        Some(r_va.clone()),
        rtcfg.clone(),
        None,
    )
    .unwrap()
    .run(None, None)
    .unwrap();
    let mut sp_r = OmniTrainer::new_vision(
        FoloOmniModel::new(rmcfg, &mut Rng::seed(11)).unwrap(),
        r_tr.clone(),
        Some(r_va.clone()),
        rtcfg.clone(),
        Some(rdir.path().to_path_buf()),
    )
    .unwrap();
    sp_r.train_epoch(0, None).unwrap().unwrap();
    let ep2 = OmniTrainer::resume_vision_with_config(
        rdir.path().join("weights/last.folo"),
        rtcfg,
        r_tr,
        Some(r_va),
        Some(rdir.path().to_path_buf()),
    )
    .unwrap()
    .train_epoch(1, None)
    .unwrap()
    .unwrap();
    assert_eq!(ep2.train_loss.det.to_bits(), ref_s.epoch_reports[1].train_loss.det.to_bits());
    assert_eq!(ep2.val_det_loss.unwrap().to_bits(), ref_s.epoch_reports[1].val_det_loss.unwrap().to_bits());

    let aux_dir = TestDir::new("omni-rect-aux");
    write_world_synth(
        &WorldSynthConfig {
            environment: "arena".into(),
            episodes: 2,
            val_fraction: 0.0,
            resolution: [64, 32],
            max_steps: 6,
            include_boxes: true,
            seed: 901,
            ..WorldSynthConfig::default()
        },
        aux_dir.path(),
    )
    .unwrap();
    let aux_w: Arc<dyn WorldDataset> = Arc::new(open_world(aux_dir.path()).unwrap().train);
    let a_cls = aux_w.load_boxes().unwrap().unwrap().classes;
    let mut a_img = Image::new(160, 90, [10, 10, 10]);
    a_img.fill_rect(20, 10, 60, 50, [220, 40, 40]);
    let aux_v: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: vec![
            Sample { image: a_img.clone(), boxes: vec![BBox::new(0, 0.25, 0.33, 0.25, 0.44)] },
            Sample { image: a_img, boxes: vec![BBox::new(0, 0.5, 0.5, 0.2, 0.3)] },
        ],
        classes: a_cls.clone(),
        split: Split::Train,
    });
    let amcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [64, 32],
        a_cls.len(),
        2,
        WorldActionConfig::from_action_space(aux_w.action_space()).unwrap(),
    )
    .with_class_names(a_cls);
    let rep = OmniTrainer::new_world(
        FoloOmniModel::new(amcfg, &mut Rng::seed(19)).unwrap(),
        aux_w,
        None,
        OmniTrainConfig { aux_vision_every: 1, aux_vision_weight: 0.5, ..joint_cfg(1, 2, 902) },
        None,
    )
    .unwrap()
    .with_aux_vision_dataset(aux_v, Some(AugmentConfig { fliplr: 0.5, ..AugmentConfig::none() }))
    .unwrap()
    .train_epoch(0, None)
    .unwrap()
    .unwrap();
    assert!(rep.train_loss.is_finite());
}

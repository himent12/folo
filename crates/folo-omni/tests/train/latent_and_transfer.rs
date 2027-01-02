//! Latent-space `OmniTrainer` integration tests (Joint, WorldSelfSupervised, `flip_lr`, VAE
//! fingerprint & F16 cache guards, sidecar & rare-class parity, aux vision class checks) and
//! `transfer_from_world_or_vision` tests (`omni`, `FlowWorldModel`, `FoloModel` v1, `FoloV2Model` v2,
//! EMA preference, atomic rollback, and low-coverage warning).

use std::collections::BTreeMap;

use folo_data::Dataset;
use folo_data::world::{FlipActionMap, SequenceLoader, WorldBoxSidecar};
use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FileMetadata, FoloFile, save_checkpoint_any, save_weights,
};
use folo_nn::optim::{AdamW, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma};
use folo_vision::model::FoloModel;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_world::{
    FlowWorldModel, LatentEpisodeCache, WorldModelConfig, WorldScale, WorldVae, WorldWeightsMeta,
    save_world_weights,
};

use crate::prelude::*;
use crate::{common, set_fields, *};

#[test]
fn latent_trainer_joint_self_supervised_flip_lr_val_and_resume() {
    let (tr_dir, va_dir, run_dir) =
        (TestDir::new("omni-lat-j-tr"), TestDir::new("omni-lat-j-va"), TestDir::new("omni-lat-j-run"));
    let (tr_ds, va_ds) =
        (make_arena_128_ds(&tr_dir, 2, 4, true, 4101), make_arena_128_ds(&va_dir, 1, 4, true, 4102));
    let vae = tiny_d4_vae(4103);
    let vae_res = vae.clone_weights().unwrap();
    let sample1 = SampleConfig { num_steps: 1, ..SampleConfig::default() };
    let tcfg = set_fields!(joint_cfg(4, 2, 4105);
        lr0 = 2e-3, best_metric = OmniBestMetric::joint_balanced(), val_every = 2, val_episodes = 1,
        val_horizon = 2, sample = sample1,
        objective = set_fields!(clean_obj_cfg(); t_zero_prob = 1.0, motion_flow_weight = 1.5, jepa_cosine_weight = 0.5),
    );
    let mut tr = new_latent_tr(
        tiny_latent_arena_cfg(),
        4104,
        vae,
        tr_ds.clone(),
        Some(va_ds.clone()),
        tcfg,
        Some(&run_dir),
    )
    .unwrap();
    let (rep1, rep2) = (run_epoch(&mut tr, 0), run_epoch(&mut tr, 1));
    assert!(
        rep1.train_loss.flow > 0.0
            && rep1.train_loss.det > 0.0
            && rep2.val_psnr_1step.is_some_and(f32::is_finite)
            && rep2.val_map50.is_some_and(|v| (0.0..=1.0).contains(&v))
    );
    drop(tr);

    let mut res = OmniTrainer::resume_latent(
        run_dir.join("weights/last.folo"),
        vae_res,
        tr_ds,
        Some(va_ds.clone()),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum = res.run(None, None).unwrap();
    assert!(sum.epochs_completed == 4 && sum.final_train_loss.total < rep1.train_loss.total);
    let lm = res.into_best_latent_model().unwrap();
    let f0 = va_ds.get_frame(0, 0).unwrap();
    assert!(lm.detect_image(&f0, &NmsConfig::val(), 0.5).unwrap().iter().all(|d| d.score.is_finite()));
    let mut eng = OmniRolloutEngine::new(lm, sample1, 7).unwrap();
    eng.reset_frames(&[f0.clone(), f0], Some(7)).unwrap();
    assert_eq!(eng.step(&act_d(0)).unwrap().frame.dims(), [1, 3, 128, 128]);

    // WorldSelfSupervised + flip_lr + pixel HSV rejection.
    let ss_dir = TestDir::new("omni-lat-ss");
    let (ss_ds, ss_vae) = (make_arena_128_ds(&ss_dir, 2, 4, false, 4201), tiny_d4_vae(4202));
    let ss_m = new_model(tiny_latent_arena_cfg().with_reward_done(false), 4203);
    let bad_hsv = set_fields!(OmniTrainConfig::default(); mode = OmniTrainMode::WorldSelfSupervised, augment.hsv = [0.02, 0.0, 0.0]);
    assert!(
        OmniTrainer::new_latent(
            clone_w(&ss_m),
            ss_vae.clone_weights().unwrap(),
            ss_ds.clone(),
            None,
            bad_hsv,
            None
        )
        .is_err()
    );
    let ss_cfg = set_fields!(joint_cfg(4, 2, 4204);
        mode = OmniTrainMode::WorldSelfSupervised, lr0 = 2e-3, augment.flip_lr = 0.5,
        augment.flip_action_map = Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
        objective = set_fields!(clean_obj_cfg(); t_zero_prob = 1.0, motion_flow_weight = 2.0, jepa_cosine_weight = 0.5),
    );
    let mut ss_tr = OmniTrainer::new_latent(ss_m, ss_vae, ss_ds, None, ss_cfg, None).unwrap();
    assert!(ss_tr.latent_cache().unwrap().has_flipped());
    let ssum = ss_tr.run(None, None).unwrap();
    assert!(
        ssum.epoch_reports[3].train_loss.flow < ssum.epoch_reports[0].train_loss.flow
            && ssum.epoch_reports[0].train_loss.det == 0.0
    );
}

#[test]
fn latent_guards_vae_fingerprint_sidecar_rare_class_aux_and_f16_cache() {
    let dir = TestDir::new("omni-lat-guards");
    let ds = make_arena_128_ds(&dir, 2, 4, true, 4301);
    let sidecar = ds.load_boxes().unwrap().unwrap();
    let (vae_a, vae_b) = (tiny_d4_vae(4302), tiny_d4_vae(4303));
    let cache_a = Arc::new(LatentEpisodeCache::build(ds.as_ref(), &vae_a, [128, 128], 4).unwrap());
    let model = new_model(tiny_latent_arena_cfg().with_reward_done(false), 4304);
    let tcfg = joint_cfg(2, 2, 4305);
    let lat_a = |v: &WorldVae, sc: Option<WorldBoxSidecar>, d: Option<&TestDir>| {
        new_latent_cached_tr(
            clone_w(&model),
            v.clone_weights().unwrap(),
            cache_a.clone(),
            sc,
            None,
            tcfg.clone(),
            d,
        )
    };

    // 1. VAE fingerprint mismatch + pixel<->latent resume mismatch.
    assert!(lat_a(&vae_b, Some(sidecar.clone()), None).is_err());
    let lrun = TestDir::new("omni-lat-fp-run");
    let mut ltr = lat_a(&vae_a, Some(sidecar.clone()), Some(&lrun)).unwrap();
    ltr.train_epoch(0, None).unwrap();
    drop(ltr);
    let lckpt = lrun.join("weights/last.folo");
    assert!(
        OmniTrainer::resume_latent(&lckpt, vae_b, ds.clone(), None, None).is_err()
            && OmniTrainer::resume(&lckpt, ds.clone(), None, None).is_err()
    );

    // 2. Sidecar missing episode ID rejected; explicit empty frames allowed.
    let mut miss_sc = sidecar.clone();
    let rem_id = ds.episode_id(1).to_string();
    miss_sc.episodes.remove(&rem_id);
    assert!(lat_a(&vae_a, Some(miss_sc), None).is_err());
    let mut bg_sc = sidecar;
    bg_sc.episodes.insert(rem_id, vec![Vec::new(); ds.episode_len(1)]);
    assert!(lat_a(&vae_a, Some(bg_sc), None).is_ok());

    // 3. Latent rare-class repeat parity + swapped aux vision class rejection + F16 cache guard.
    let rdir = TestDir::new("omni-lat-rare");
    let rbase = make_arena_128_ds(&rdir, 1, 5, false, 4501);
    let bx = |c: u32| mk_box(c, 0.5, 0.5, 0.2, 0.2);
    let rsc = WorldBoxSidecar {
        classes: vec!["maj".into(), "mid".into(), "rare".into()],
        episodes: BTreeMap::from([(
            rbase.episode_id(0).to_string(),
            vec![vec![bx(1)], vec![bx(0)], vec![bx(0)], vec![bx(0)], vec![bx(2)], vec![bx(1)]],
        )]),
    };
    let pl = SequenceLoader::new(wrap_world(rbase.clone(), Some(rsc.clone()), None, None), set_fields!(seq_loader_cfg(1, true, 4502); size = [128, 128], terminal_oversample = 1, rare_class_oversample = 8)).unwrap();
    let rvae = tiny_d4_vae(4503);
    let rcache = Arc::new(LatentEpisodeCache::build(rbase.as_ref(), &rvae, [128, 128], 4).unwrap());
    let rmcfg = tiny_disc_cfg([128, 128], 3, 2, 9).with_latent(4, 4).with_reward_done(false);
    let rtr = new_latent_cached_tr(
        new_model(rmcfg, 4504),
        rvae.clone_weights().unwrap(),
        rcache.clone(),
        Some(rsc),
        None,
        set_fields!(joint_cfg(1, 1, 4502); rare_class_oversample = 8),
        None,
    )
    .unwrap();
    assert_eq!(rtr.batches_per_epoch(), pl.batches_per_epoch());

    let vdir = TestDir::new("omni-lat-aux-v");
    let (vbase, _, _) = make_tiny_vision_ds(&vdir, 2, 128, 4602);
    let ab_sc = WorldBoxSidecar {
        classes: vec!["a".into(), "b".into()],
        episodes: BTreeMap::from([(
            rbase.episode_id(0).to_string(),
            vec![vec![bx(0)]; rbase.episode_len(0)],
        )]),
    };
    let e2_cfg = tiny_disc_cfg([128, 128], 2, 2, 9).with_latent(4, 4).with_reward_done(false);
    let aux_cfg = set_fields!(joint_cfg(1, 2, 4604); aux_vision_every = 1);
    for (classes, ok) in [(vec!["b".into(), "a".into()], false), (vec!["a".into(), "b".into()], true)] {
        let v: Arc<dyn Dataset> = Arc::new(RenamedVisionDs { inner: vbase.clone(), classes });
        assert_eq!(
            new_latent_cached_tr(
                new_model(e2_cfg.clone(), 1),
                rvae.clone_weights().unwrap(),
                rcache.clone(),
                Some(ab_sc.clone()),
                None,
                aux_cfg.clone(),
                None
            )
            .unwrap()
            .with_aux_vision_dataset(v, None)
            .is_ok(),
            ok
        );
    }

    if let Some(gpu_dev) = common::gpu()
        && gpu_supports_f16(gpu_dev)
    {
        let mut v_f16 = tiny_d4_vae(7102);
        v_f16.to_device(gpu_dev).unwrap();
        v_f16.to_dtype(DType::F16).unwrap();
        let f16_cache = Arc::new(LatentEpisodeCache::build(rbase.as_ref(), &v_f16, [128, 128], 2).unwrap());
        let ss_cfg = set_fields!(joint_cfg(1, 2, 7103); mode = OmniTrainMode::WorldSelfSupervised);
        assert!(
            new_latent_cached_tr(new_model(e2_cfg, 1), v_f16, f16_cache, None, None, ss_cfg, None).is_err()
        );
    }
}

#[test]
fn transfer_from_omni_world_folo_v1_v2_ema_crc_and_atomic_rollback() {
    let dir = TestDir::new("omni-transfer-all");

    // 1. Omni -> Omni partial transfer + FlowWorldModel -> Omni + incompatible world rollback.
    let src_cfg = tiny_disc_cfg([32, 32], 4, 2, 9);
    let src_m = new_model(src_cfg.clone(), 40);
    let src_p = dir.path().join("src_omni.folo");
    save_omni_euler(&src_p, &src_m, 4);
    let dst_m = new_model(tiny_disc_cfg([32, 32], 6, 2, 9).with_memory_channels(8), 41);
    let rep_o = transfer_from_world_or_vision(&dst_m, &src_p).unwrap();
    assert!(
        rep_o.source_task == "omni"
            && rep_o.loaded > 20
            && tensor_f32(&src_m, "encoder.stem_conv.conv.weight")
                == tensor_f32(&dst_m, "encoder.stem_conv.conv.weight")
    );

    let wcfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, disc_act(9));
    let wm = FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(70)).unwrap();
    let wp = dir.path().join("world.folo");
    save_world_weights(&wp, &wm, &WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 4, None).unwrap(), None)
        .unwrap();
    let om = new_model(src_cfg, 71);
    let rep_w = transfer_from_world_or_vision(&om, &wp).unwrap();
    assert!(
        rep_w.source_task == "world"
            && rep_w.loaded > 20
            && tensor_f32(&wm, "in_conv.weight") == tensor_f32(&om, "dynamics.in_conv.weight")
    );

    // 2. FoloModel v1 unfused vs fused BN folding + low-coverage warning + EMA checkpoint preference & CRC.
    let mut v1_cfg = folo_nn::io::ModelConfig::new("n", 80).unwrap();
    v1_cfg.bn_eps = 1e-2;
    let v1_u = FoloModel::with_rng(v1_cfg, &mut Rng::seed(11)).unwrap();
    perturb_bn_and_gamma(&v1_u, 12);
    let (v1_up, v1_fp) = (dir.path().join("v1_u.folo"), dir.path().join("v1_f.folo"));
    v1_u.save(&v1_up).unwrap();
    v1_u.fused_eval_clone().unwrap().save(&v1_fp).unwrap();
    let (o_u, o_f) = (new_model(tiny_arena_model_cfg(2, 0), 20), new_model(tiny_arena_model_cfg(2, 0), 20));
    let (ru, rf) = (
        transfer_from_world_or_vision(&o_u, &v1_up).unwrap(),
        transfer_from_world_or_vision(&o_f, &v1_fp).unwrap(),
    );
    assert!(ru.source_task == "detect" && ru.loaded >= 8 && ru.loaded_names == rf.loaded_names);
    let (gu, gf) = (
        tensor_f32(&o_u, "encoder.stage5.0.conv1.weight"),
        tensor_f32(&o_f, "encoder.stage5.0.conv1.weight"),
    );
    assert!(gu.iter().zip(&gf).all(|(a, b)| (a - b).abs() < 1e-5));
    assert_omni_forward_finite(&o_u);

    let mk_v1 =
        |s| FoloModel::with_rng(folo_nn::io::ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(s)).unwrap();
    let (live, dist) = (mk_v1(30), mk_v1(99));
    perturb_bn_and_gamma(&live, 31);
    perturb_bn_and_gamma(&dist, 100);
    let ema = ModelEma::new(mk_v1(30), &live).unwrap();
    for (d, s) in ema.module().named_tensors().iter().zip(dist.named_tensors()) {
        common::copy_no_grad(&d.tensor, &s.tensor);
    }
    let opt = AdamW::new(StandardGroups::from_module(&live).into_groups(1e-3, 0.9, 1e-4)).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 10, 1, 0.1, 1.0, 0.0, 0.9).unwrap();
    let mut cmeta = live.metadata().unwrap();
    cmeta.kind = FileKind::Checkpoint;
    let (cp, cmeta) = (dir.path().join("v1_ckpt.folo"), FileMetadata::Detect(cmeta));
    let save = |tc: serde_json::Value| {
        save_checkpoint_any(
            &cp,
            &cmeta,
            &CheckpointParts {
                model: &live,
                ema: Some(&ema),
                optimizer: &opt,
                schedule: &sched,
                rng: &folo_nn::io::RngState { seed: 7, streams: BTreeMap::new() },
                epoch: 3,
                best: BestState::default(),
                train_config: &tc,
            },
        )
        .unwrap();
    };
    save(serde_json::json!({"epochs": 10}));
    let o_ema = new_model(tiny_arena_model_cfg(2, 0), 32);
    transfer_from_world_or_vision(&o_ema, &cp).unwrap();
    assert!(
        tensor_f32(&o_ema, "encoder.stage5.0.conv1.weight")
            .iter()
            .zip(tensor_f32(
                &ema.module().fused_eval_clone().unwrap(),
                "backbone.stage5.block0.block0.cv1.conv.weight"
            ))
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
    let (whole, ema_whole) = {
        let f = FoloFile::open(&cp).unwrap();
        (f.data_crc32(), f.ema_crc32().unwrap())
    };
    save(serde_json::json!({"epochs": 10, "data_crc32": whole, "ema_crc32": ema_whole}));
    let at = FoloFile::open(&cp).unwrap().info("ema.backbone.stem.conv.weight").unwrap().offsets.0;
    let mut bytes = std::fs::read(&cp).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes[data + at] ^= 1;
    std::fs::write(&cp, bytes).unwrap();
    let before = tensor_bits_map(&o_ema);
    assert!(transfer_from_world_or_vision(&o_ema, &cp).is_err() && tensor_bits_map(&o_ema) == before);

    // 3. FoloV2Model unfused vs fused parity + low-coverage warning + atomic rollback on corrupt source.
    let nano_cfg = OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, disc_act(4));
    let o_nano = new_model(nano_cfg.clone(), 62);
    let rep_low = transfer_from_world_or_vision(&o_nano, &v1_up).unwrap();
    assert!(
        rep_low.coverage() < 0.25 && rep_low.low_coverage_warning.as_deref().unwrap().contains("GroupNorm")
    );

    let v2_u =
        FoloV2Model::with_rng(FoloV2Config::new("n", 10).unwrap().with_spd_stem(false), &mut Rng::seed(40))
            .unwrap();
    perturb_bn_and_gamma(&v2_u, 41);
    let (v2_up, v2_fp) = (dir.path().join("v2_u.folo"), dir.path().join("v2_f.folo"));
    v2_u.save(&v2_up).unwrap();
    v2_u.fused_eval_clone().unwrap().save(&v2_fp).unwrap();
    let (ov2_u, ov2_f) = (new_model(nano_cfg.clone(), 42), new_model(nano_cfg, 42));
    let (rv2u, rv2f) = (
        transfer_from_world_or_vision(&ov2_u, &v2_up).unwrap(),
        transfer_from_world_or_vision(&ov2_f, &v2_fp).unwrap(),
    );
    assert_eq!(rv2u.loaded_names, rv2f.loaded_names);
    for n in &rv2u.loaded_names {
        assert!(tensor_f32(&ov2_u, n).iter().zip(tensor_f32(&ov2_f, n)).all(|(a, b)| (a - b).abs() < 1e-4));
    }
    let bad_p = dir.path().join("mbn.folo");
    save_weights(
        &bad_p,
        &v1_u.metadata().unwrap(),
        &FilteredTensors::from_module(&v1_u, |n| !n.starts_with("backbone.stem.bn.")),
    )
    .unwrap();
    let b_before = tensor_bits_map(&o_u);
    assert!(transfer_from_world_or_vision(&o_u, &bad_p).is_err() && tensor_bits_map(&o_u) == b_before);
}

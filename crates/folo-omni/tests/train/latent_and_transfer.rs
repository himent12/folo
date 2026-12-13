//! Latent-space `OmniTrainer` integration tests (Joint, WorldSelfSupervised, `flip_lr`, VAE
//! fingerprint & F16 cache guards, sidecar & rare-class parity, aux vision class checks) and
//! `transfer_from_world_or_vision` tests (`omni`, `FlowWorldModel`, `FoloModel` v1, `FoloV2Model` v2,
//! EMA preference, atomic rollback, and low-coverage warning).

use std::collections::BTreeMap;
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::Dataset;
use folo_data::world::{
    ActionSpace, FlipActionMap, FrameBox, FrameNormalize, SequenceAugmentConfig, SequenceLoader,
    SequenceLoaderConfig, StartPadding, WindowSampling, WorldBoxSidecar, WorldDataset,
};
use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FileMetadata, FloatDType, Metadata, ModelConfig, RngState,
    save_checkpoint_any, save_weights,
};
use folo_nn::optim::{AdamW, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, DecayKind, LrSchedule, ModelEma, Module, TensorKind};
use folo_omni::{
    FoloOmniModel, OmniBestMetric, OmniModelConfig, OmniObjectiveConfig, OmniRolloutEngine, OmniScale,
    OmniTrainConfig, OmniTrainer, OmniWeightsMeta, save_omni_weights, transfer_from_world_or_vision,
};
use folo_test_support::TestDir;
use folo_vision::model::FoloModel;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::nms::NmsConfig;
use folo_world::{
    FlowWorldModel, LatentEpisodeCache, OdeSolver, SampleConfig, WorldActionConfig, WorldModelConfig,
    WorldScale, WorldVae, WorldVaeConfig, WorldWeightsMeta, save_world_weights,
};

use crate::{
    RenamedVisionDs, WrapWorldDs, common, joint_cfg, make_arena_128_ds, make_arena_world_ds,
    make_tiny_vision_ds, tensor_bits_map, tiny_arena_model_cfg, tiny_d4_vae, tiny_latent_arena_cfg,
};

struct FilteredTensors(Vec<(String, Tensor, TensorKind)>);
impl FilteredTensors {
    fn from_module(m: &dyn Module, keep: impl Fn(&str) -> bool) -> Self {
        Self(
            m.named_tensors()
                .into_iter()
                .filter(|nt| keep(&nt.name))
                .map(|nt| (nt.name, nt.tensor, nt.kind))
                .collect(),
        )
    }
}
impl Module for FilteredTensors {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (n, t, k) in &self.0 {
            f(n, t, *k);
        }
    }
}

fn perturb_bn_and_gamma(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for nt in m.named_tensors() {
        let len = nt.tensor.numel();
        let vals: Option<Vec<f32>> = if nt.name.ends_with(".bn.weight") {
            Some((0..len).map(|i| if i % 2 == 0 { 0.7 } else { -1.3 } + 0.1 * rng.next_f32()).collect())
        } else if nt.name.ends_with(".bn.bias") {
            Some((0..len).map(|_| (rng.next_f32() - 0.5) * 0.8).collect())
        } else if nt.name.ends_with(".bn.running_mean") {
            Some((0..len).map(|_| (rng.next_f32() - 0.5) * 1.2).collect())
        } else if nt.name.ends_with(".bn.running_var") {
            Some((0..len).map(|_| 0.25 + rng.next_f32() * 2.5).collect())
        } else if nt.name.ends_with(".gamma_id") {
            Some((0..len).map(|i| 0.35 + (i % 5) as f32 * 0.35).collect())
        } else {
            None
        };
        if let Some(v) = vals {
            nt.tensor.copy_from(&Tensor::from_vec(v, nt.tensor.dims()).unwrap()).unwrap();
        }
    }
}

fn tensor_f32(m: &dyn Module, name: &str) -> Vec<f32> {
    m.named_tensors().into_iter().find(|nt| nt.name == name).unwrap().tensor.to_vec::<f32>().unwrap()
}

fn assert_omni_forward_finite(model: &FoloOmniModel) {
    let _ng = no_grad();
    let cfg = model.config();
    let ([w, h], c, l) = (cfg.image_size, cfg.latent_channels, cfg.context_len);
    let mut rng = Rng::seed(1234);
    let x = Tensor::randn([1, c, h, w], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let (head, neck, cls) = model.forward_vision(&x).unwrap();
    for t in [&head.box_raw, &head.cls_raw, &neck.n3, &neck.n4, &neck.n5, &cls[0]] {
        assert!(t.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    }
    let ctx = Tensor::randn([1, c * l, h, w], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let out = model
        .predict_velocity_omni(
            &x,
            &ctx,
            &Tensor::from_vec(vec![0.5f32], [1]).unwrap(),
            &Tensor::zeros([1]),
            &Tensor::from_vec(vec![0u32; l], [1, l]).unwrap(),
            None,
            None,
            true,
        )
        .unwrap();
    assert!(out.velocity.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    assert!(out.future_pyramid.unwrap().f3.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn latent_trainer_joint_self_supervised_flip_lr_val_and_resume() {
    // 1. Joint convergence + pixel-space PSNR + latent val_det_loss/val_map50 + resume + into_best_latent_model.
    let (tr_dir, va_dir, run_dir) =
        (TestDir::new("omni-lat-j-tr"), TestDir::new("omni-lat-j-va"), TestDir::new("omni-lat-j-run"));
    let (tr_ds, va_ds) =
        (make_arena_128_ds(&tr_dir, 2, 4, true, 4101), make_arena_128_ds(&va_dir, 1, 4, true, 4102));
    let vae = tiny_d4_vae(4103);
    let vae_res = vae.clone_weights().unwrap();
    let tcfg = OmniTrainConfig {
        lr0: 2e-3,
        best_metric: OmniBestMetric::joint_balanced(),
        val_every: 2,
        val_episodes: 1,
        val_horizon: 2,
        sample: SampleConfig { num_steps: 1, ..SampleConfig::default() },
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            motion_flow_weight: 1.5,
            jepa_cosine_weight: 0.5,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(4, 2, 4105)
    };
    let mut tr = OmniTrainer::new_latent(
        FoloOmniModel::new(tiny_latent_arena_cfg(), &mut Rng::seed(4104)).unwrap(),
        vae,
        tr_ds.clone(),
        Some(va_ds.clone()),
        tcfg,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    assert_eq!(
        (tr.latent_cache().unwrap().latent_hw(), tr.latent_cache().unwrap().latent_channels()),
        ([32, 32], 4)
    );
    let rep1 = tr.train_epoch(0, None).unwrap().unwrap();
    let rep2 = tr.train_epoch(1, None).unwrap().unwrap();
    assert!(
        rep1.train_loss.flow > 0.0
            && rep1.train_loss.det > 0.0
            && rep2.val_psnr_1step.is_some_and(f32::is_finite)
            && rep2.val_det_loss.is_some_and(f32::is_finite)
            && rep2.val_map50.is_some_and(|v| (0.0..=1.0).contains(&v))
    );
    drop(tr);

    let mut res = OmniTrainer::resume_latent(
        run_dir.path().join("weights/last.folo"),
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
    let mut eng =
        OmniRolloutEngine::new(lm, SampleConfig { num_steps: 1, ..SampleConfig::default() }, 7).unwrap();
    eng.reset_frames(&[f0.clone(), f0], Some(7)).unwrap();
    assert_eq!(eng.step(&folo_data::world::Action::Discrete(0)).unwrap().frame.dims(), [1, 3, 128, 128]);

    // 2. WorldSelfSupervised + flip_lr convergence + pixel HSV rejection.
    let ss_dir = TestDir::new("omni-lat-ss");
    let ss_ds = make_arena_128_ds(&ss_dir, 2, 4, false, 4201);
    let ss_vae = tiny_d4_vae(4202);
    let ss_m =
        FoloOmniModel::new(tiny_latent_arena_cfg().with_reward_done(false), &mut Rng::seed(4203)).unwrap();
    assert!(
        OmniTrainer::new_latent(
            ss_m.clone_weights().unwrap(),
            ss_vae.clone_weights().unwrap(),
            ss_ds.clone(),
            None,
            OmniTrainConfig {
                mode: OmniTrainMode::WorldSelfSupervised,
                augment: SequenceAugmentConfig { hsv: [0.02, 0.0, 0.0], ..SequenceAugmentConfig::default() },
                ..OmniTrainConfig::default()
            },
            None
        )
        .is_err()
    );
    let mut ss_tr = OmniTrainer::new_latent(
        ss_m,
        ss_vae,
        ss_ds,
        None,
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            lr0: 2e-3,
            augment: SequenceAugmentConfig {
                hsv: [0.0; 3],
                flip_lr: 0.5,
                flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
            },
            objective: OmniObjectiveConfig {
                t_zero_prob: 1.0,
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                motion_flow_weight: 2.0,
                jepa_cosine_weight: 0.5,
                ..OmniObjectiveConfig::default()
            },
            ..joint_cfg(4, 2, 4204)
        },
        None,
    )
    .unwrap();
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
    let mcfg = tiny_latent_arena_cfg().with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(4304)).unwrap();
    let tcfg = joint_cfg(2, 2, 4305);

    // 1. VAE weight fingerprint & pixel<->latent resume mismatch.
    assert!(
        OmniTrainer::new_latent_from_cache(
            model.clone_weights().unwrap(),
            vae_b.clone_weights().unwrap(),
            cache_a.clone(),
            Some(sidecar.clone()),
            None,
            tcfg.clone(),
            None
        )
        .is_err()
    );
    let lrun = TestDir::new("omni-lat-fp-run");
    let mut ltr = OmniTrainer::new_latent_from_cache(
        model.clone_weights().unwrap(),
        vae_a.clone_weights().unwrap(),
        cache_a.clone(),
        Some(sidecar.clone()),
        None,
        tcfg.clone(),
        Some(lrun.path().to_path_buf()),
    )
    .unwrap();
    ltr.train_epoch(0, None).unwrap();
    drop(ltr);
    let lckpt = lrun.path().join("weights/last.folo");
    assert!(OmniTrainer::resume_latent(&lckpt, vae_b, ds.clone(), None, None).is_err());
    assert!(OmniTrainer::resume(&lckpt, ds.clone(), None, None).is_err());

    let (pds_dir, prun) = (TestDir::new("omni-pix-ds"), TestDir::new("omni-pix-run"));
    let pds = make_arena_world_ds(&pds_dir, 2, 4, true, 4307);
    let mut ptr = OmniTrainer::new_world(
        FoloOmniModel::new(tiny_arena_model_cfg(2, 0).with_reward_done(false), &mut Rng::seed(4306)).unwrap(),
        pds.clone(),
        None,
        tcfg.clone(),
        Some(prun.path().to_path_buf()),
    )
    .unwrap();
    ptr.train_epoch(0, None).unwrap();
    drop(ptr);
    assert!(
        OmniTrainer::resume_latent(
            prun.path().join("weights/last.folo"),
            vae_a.clone_weights().unwrap(),
            pds,
            None,
            None
        )
        .is_err()
    );

    // 2. Sidecar missing episode ID / duplicate episode ID rejected; explicit empty frames allowed.
    let mut miss_sc = sidecar.clone();
    let rem_id = ds.episode_id(1).to_string();
    miss_sc.episodes.remove(&rem_id);
    assert!(
        OmniTrainer::new_latent_from_cache(
            model.clone_weights().unwrap(),
            vae_a.clone_weights().unwrap(),
            cache_a.clone(),
            Some(miss_sc.clone()),
            None,
            tcfg.clone(),
            None
        )
        .is_err()
    );
    assert!(
        OmniTrainer::new_latent(
            model.clone_weights().unwrap(),
            vae_a.clone_weights().unwrap(),
            Arc::new(WrapWorldDs {
                inner: ds.clone(),
                episode_ids: None,
                sidecar: Some(miss_sc),
                action_space_override: None
            }),
            None,
            tcfg.clone(),
            None
        )
        .is_err()
    );
    let dup_id = ds.episode_id(0).to_string();
    assert!(
        OmniTrainer::new_latent(
            model.clone_weights().unwrap(),
            vae_a.clone_weights().unwrap(),
            Arc::new(WrapWorldDs {
                inner: ds.clone(),
                episode_ids: Some(vec![dup_id.clone(), dup_id]),
                sidecar: Some(sidecar.clone()),
                action_space_override: None
            }),
            None,
            tcfg.clone(),
            None
        )
        .is_err()
    );
    let mut bg_sc = sidecar;
    bg_sc.episodes.insert(rem_id, vec![Vec::new(); ds.episode_len(1)]);
    assert!(
        OmniTrainer::new_latent_from_cache(model, vae_a, cache_a, Some(bg_sc), None, tcfg.clone(), None)
            .is_ok()
    );

    // 3. Latent rare-class unique-frame integer repeat matches pixel SequenceLoader (9 windows).
    let rdir = TestDir::new("omni-lat-rare");
    let rbase = make_arena_128_ds(&rdir, 1, 5, false, 4501);
    let bx = |c: u32| FrameBox { class_id: c, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 };
    let rsc = WorldBoxSidecar {
        classes: vec!["maj".into(), "mid".into(), "rare".into()],
        episodes: BTreeMap::from([(
            rbase.episode_id(0).to_string(),
            vec![vec![bx(1)], vec![bx(0)], vec![bx(0)], vec![bx(0)], vec![bx(2)], vec![bx(1)]],
        )]),
    };
    let rds: Arc<dyn WorldDataset> = Arc::new(WrapWorldDs {
        inner: rbase.clone(),
        episode_ids: None,
        sidecar: Some(rsc.clone()),
        action_space_override: None,
    });
    let pl = SequenceLoader::new(
        rds,
        SequenceLoaderConfig {
            batch_size: 1,
            context_len: 2,
            rollout_len: 1,
            frame_stride: 1,
            size: [128, 128],
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            shuffle: true,
            seed: 4502,
            terminal_oversample: 1,
            rare_class_oversample: 8,
            load_boxes: true,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    assert_eq!(pl.batches_per_epoch(), 9);
    let rvae = tiny_d4_vae(4503);
    let rcache = Arc::new(LatentEpisodeCache::build(rbase.as_ref(), &rvae, [128, 128], 4).unwrap());
    let rmcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent(4, 4)
    .with_reward_done(false);
    let rtr = OmniTrainer::new_latent_from_cache(
        FoloOmniModel::new(rmcfg, &mut Rng::seed(4504)).unwrap(),
        rvae.clone_weights().unwrap(),
        rcache.clone(),
        Some(rsc),
        None,
        OmniTrainConfig { rare_class_oversample: 8, ..joint_cfg(1, 1, 4502) },
        None,
    )
    .unwrap();
    assert_eq!(rtr.batches_per_epoch(), pl.batches_per_epoch());

    // 4. Latent Joint rejects swapped aux vision classes (empty model.class_names) & bad val_ds action space.
    let vdir = TestDir::new("omni-lat-aux-v");
    let (vbase, _, _) = make_tiny_vision_ds(&vdir, 2, 128, 4602);
    let ab_sc = WorldBoxSidecar {
        classes: vec!["a".into(), "b".into()],
        episodes: BTreeMap::from([(
            rbase.episode_id(0).to_string(),
            vec![vec![bx(0)]; rbase.episode_len(0)],
        )]),
    };
    let e2_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent(4, 4)
    .with_reward_done(false);
    let aux_cfg = OmniTrainConfig { aux_vision_every: 1, ..joint_cfg(1, 2, 4604) };
    let sw_v: Arc<dyn Dataset> =
        Arc::new(RenamedVisionDs { inner: vbase.clone(), classes: vec!["b".into(), "a".into()] });
    let ok_v: Arc<dyn Dataset> =
        Arc::new(RenamedVisionDs { inner: vbase, classes: vec!["a".into(), "b".into()] });
    assert!(
        OmniTrainer::new_latent_from_cache(
            FoloOmniModel::new(e2_cfg.clone(), &mut Rng::seed(1)).unwrap(),
            rvae.clone_weights().unwrap(),
            rcache.clone(),
            Some(ab_sc.clone()),
            None,
            aux_cfg.clone(),
            None
        )
        .unwrap()
        .with_aux_vision_dataset(sw_v, None)
        .is_err()
    );
    assert!(
        OmniTrainer::new_latent_from_cache(
            FoloOmniModel::new(e2_cfg.clone(), &mut Rng::seed(1)).unwrap(),
            rvae.clone_weights().unwrap(),
            rcache,
            Some(ab_sc.clone()),
            None,
            aux_cfg.clone(),
            None
        )
        .unwrap()
        .with_aux_vision_dataset(ok_v, None)
        .is_ok()
    );
    let bad_val: Arc<dyn WorldDataset> = Arc::new(WrapWorldDs {
        inner: rbase.clone(),
        episode_ids: None,
        sidecar: None,
        action_space_override: Some(ActionSpace::Discrete {
            names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()],
        }),
    });
    let tr_box: Arc<dyn WorldDataset> = Arc::new(WrapWorldDs {
        inner: rbase.clone(),
        episode_ids: None,
        sidecar: Some(ab_sc),
        action_space_override: None,
    });
    assert!(
        OmniTrainer::new_latent(
            FoloOmniModel::new(e2_cfg.clone(), &mut Rng::seed(1)).unwrap(),
            rvae,
            tr_box,
            Some(bad_val),
            aux_cfg,
            None
        )
        .is_err()
    );

    // 5. F16-encoded LatentEpisodeCache rejected by new_latent_from_cache (both F16 & promoted F32 VAE).
    if let Some(gpu_dev) = common::gpu()
        && let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.caps().shader_f16
    {
        let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
        let mut v_f16 = WorldVae::new(vcfg.clone(), &mut Rng::seed(7102)).unwrap();
        v_f16.to_device(gpu_dev).unwrap();
        v_f16.to_dtype(DType::F16).unwrap();
        let f16_cache = Arc::new(LatentEpisodeCache::build(rbase.as_ref(), &v_f16, [128, 128], 2).unwrap());
        let ss_cfg = OmniTrainConfig { mode: OmniTrainMode::WorldSelfSupervised, ..joint_cfg(1, 2, 7103) };
        let e1 = OmniTrainer::new_latent_from_cache(
            FoloOmniModel::new(e2_cfg.clone(), &mut Rng::seed(1)).unwrap(),
            v_f16,
            f16_cache.clone(),
            None,
            None,
            ss_cfg.clone(),
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e1.contains("F32-encoded"), "{e1}");
        let mut v_prom = WorldVae::new(vcfg, &mut Rng::seed(7102)).unwrap();
        v_prom.to_dtype(DType::F16).unwrap();
        v_prom.to_dtype(DType::F32).unwrap();
        let e2 = OmniTrainer::new_latent_from_cache(
            FoloOmniModel::new(e2_cfg, &mut Rng::seed(2)).unwrap(),
            v_prom,
            f16_cache,
            None,
            None,
            ss_cfg,
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e2.contains("F32-encoded"), "{e2}");
    }
}

#[test]
fn transfer_from_omni_world_folo_v1_v2_ema_atomic_rollback_and_low_coverage() {
    let dir = TestDir::new("omni-transfer-all");

    // 1. Omni -> Omni (partial transfer across different num_classes & memory_channels) & FlowWorldModel -> Omni.
    let src_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let src_m = FoloOmniModel::new(src_cfg.clone(), &mut Rng::seed(40)).unwrap();
    let src_p = dir.path().join("src_omni.folo");
    save_omni_weights(
        &src_p,
        &src_m,
        &OmniWeightsMeta::new(src_cfg.clone(), OdeSolver::Euler, 4, None).unwrap(),
        None,
    )
    .unwrap();
    let dst_m = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            6,
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_memory_channels(8),
        &mut Rng::seed(41),
    )
    .unwrap();
    let rep_o = transfer_from_world_or_vision(&dst_m, &src_p).unwrap();
    assert!(
        rep_o.source_task == "omni"
            && rep_o.loaded > 20
            && rep_o.skipped_names.iter().any(|n| n.contains("detect_head.cls.p3.out"))
            && rep_o.skipped_names.iter().any(|n| n.contains("dynamics.mid.memory"))
    );
    assert_eq!(
        tensor_f32(&src_m, "encoder.stem_conv.conv.weight"),
        tensor_f32(&dst_m, "encoder.stem_conv.conv.weight")
    );

    let wcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let wm = FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(70)).unwrap();
    let wp = dir.path().join("world.folo");
    save_world_weights(&wp, &wm, &WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 4, None).unwrap(), None)
        .unwrap();
    let om = FoloOmniModel::new(src_cfg, &mut Rng::seed(71)).unwrap();
    let rep_w = transfer_from_world_or_vision(&om, &wp).unwrap();
    assert!(
        rep_w.source_task == "world"
            && rep_w.loaded > 20
            && rep_w.skipped_names.iter().any(|n| n == "encoder.stem_conv.conv.weight")
    );
    assert_eq!(tensor_f32(&wm, "in_conv.weight"), tensor_f32(&om, "dynamics.in_conv.weight"));

    let bad_wcfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Continuous { dim: 7 })
            .with_latent_channels(4)
            .with_reward_done(false);
    let bad_wp = dir.path().join("bad_world.folo");
    save_world_weights(
        &bad_wp,
        &FlowWorldModel::new(bad_wcfg.clone(), &mut Rng::seed(72)).unwrap(),
        &WorldWeightsMeta::new(bad_wcfg, OdeSolver::Euler, 4, None).unwrap(),
        None,
    )
    .unwrap();
    let om_before = tensor_bits_map(&om);
    assert!(transfer_from_world_or_vision(&om, &bad_wp).is_err() && tensor_bits_map(&om) == om_before);

    // 2. FoloModel v1 unfused (custom bn_eps) vs fused vs F16 + Nano warm-start + EMA checkpoint preference.
    let mut v1_cfg = ModelConfig::new("n", 80).unwrap();
    v1_cfg.bn_eps = 1e-2;
    let v1_u = FoloModel::with_rng(v1_cfg, &mut Rng::seed(11)).unwrap();
    perturb_bn_and_gamma(&v1_u, 12);
    let (v1_up, v1_fp, v1_16p) =
        (dir.path().join("v1_u.folo"), dir.path().join("v1_f.folo"), dir.path().join("v1_16.folo"));
    v1_u.save(&v1_up).unwrap();
    v1_u.fused_eval_clone().unwrap().save(&v1_fp).unwrap();
    v1_u.export(&v1_16p, FloatDType::F16).unwrap();

    let (o_u, o_f, o_16) = (
        FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(20)).unwrap(),
        FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(20)).unwrap(),
        FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(20)).unwrap(),
    );
    let before = tensor_bits_map(&o_u);
    let (ru, rf, r16) = (
        transfer_from_world_or_vision(&o_u, &v1_up).unwrap(),
        transfer_from_world_or_vision(&o_f, &v1_fp).unwrap(),
        transfer_from_world_or_vision(&o_16, &v1_16p).unwrap(),
    );
    assert!(
        ru.source_task == "detect"
            && ru.loaded >= 10
            && ru.loaded_names == rf.loaded_names
            && r16.loaded_names == rf.loaded_names
    );
    let (rw, bg, rv) = (
        tensor_f32(&v1_u, "backbone.stem.conv.weight"),
        tensor_f32(&v1_u, "backbone.stem.bn.weight"),
        tensor_f32(&v1_u, "backbone.stem.bn.running_var"),
    );
    let (gu, gf, g16) = (
        tensor_f32(&o_u, "encoder.stem_conv.conv.weight"),
        tensor_f32(&o_f, "encoder.stem_conv.conv.weight"),
        tensor_f32(&o_16, "encoder.stem_conv.conv.weight"),
    );
    let pch = rw.len() / bg.len();
    for (c, (&g, &v)) in bg.iter().zip(&rv).enumerate() {
        let k = g / (v + 1e-2f32).sqrt();
        for j in 0..pch {
            let i = c * pch + j;
            assert!(
                (gu[i] - rw[i] * k).abs() < 1e-5
                    && (gf[i] - rw[i] * k).abs() < 1e-5
                    && (g16[i] - gf[i]).abs() < 2e-2
            );
        }
    }
    let after = tensor_bits_map(&o_u);
    for (n, bv) in &before {
        if n.contains(".norm")
            || n.starts_with("detect_head.")
            || n.starts_with("dynamics.")
            || n.starts_with("predictive_gate.")
            || n.starts_with("object_prior.")
            || n.starts_with("future_adapter.")
        {
            assert_eq!(&after[n], bv, "untouched `{n}` mutated");
        }
    }
    assert_omni_forward_finite(&o_u);

    // Checkpoint prefers EMA over live weights.
    let live = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(30)).unwrap();
    perturb_bn_and_gamma(&live, 31);
    let ema = ModelEma::new(
        FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(30)).unwrap(),
        &live,
    )
    .unwrap();
    {
        let dist = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(99)).unwrap();
        perturb_bn_and_gamma(&dist, 100);
        let _ng = no_grad();
        for (d, s) in ema.module().named_tensors().iter().zip(dist.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    let opt = AdamW::new(StandardGroups::from_module(&live).into_groups(1e-3, 0.9, 1e-4)).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 10, 1, 0.1, 1.0, 0.0, 0.9).unwrap();
    let mut cmeta = live.metadata().unwrap();
    cmeta.kind = FileKind::Checkpoint;
    let cp = dir.path().join("v1_ckpt.folo");
    save_checkpoint_any(
        &cp,
        &FileMetadata::Detect(cmeta),
        &CheckpointParts {
            model: &live,
            ema: Some(&ema),
            optimizer: &opt,
            schedule: &sched,
            rng: &RngState { seed: 7, streams: BTreeMap::new() },
            epoch: 3,
            best: BestState::default(),
            train_config: &serde_json::json!({"epochs": 10}),
        },
    )
    .unwrap();
    let o_ema = FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(32)).unwrap();
    transfer_from_world_or_vision(&o_ema, &cp).unwrap();
    let got_e = tensor_f32(&o_ema, "encoder.stem_conv.conv.weight");
    let want_e = tensor_f32(&ema.module().fused_eval_clone().unwrap(), "backbone.stem.conv.weight");
    assert!(got_e.iter().zip(&want_e).all(|(a, b)| (a - b).abs() < 1e-5));

    // Low-coverage warning triggers < 25% (folo-n -> Nano) and stays None on >= 25% (full omni -> Nano).
    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, WorldActionConfig::Discrete { num_actions: 4 });
    let mut o_nano = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(62)).unwrap();
    let rep_low = transfer_from_world_or_vision(&o_nano, &v1_up).unwrap();
    assert!(
        rep_low.coverage() < 0.25 && rep_low.low_coverage_warning.as_deref().unwrap().contains("GroupNorm")
    );
    let full_p = dir.path().join("omni_nano.folo");
    save_omni_weights(
        &full_p,
        &FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(63)).unwrap(),
        &OmniWeightsMeta::new(nano_cfg.clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    let rep_hi = transfer_from_world_or_vision(&o_nano, &full_p).unwrap();
    assert!(rep_hi.coverage() >= 0.25 && rep_hi.low_coverage_warning.is_none());

    // 3. FoloV2Model unfused vs fused (WS-QARep + BN) + SPD stem skip.
    let v2_u =
        FoloV2Model::with_rng(FoloV2Config::new("n", 10).unwrap().with_spd_stem(false), &mut Rng::seed(40))
            .unwrap();
    perturb_bn_and_gamma(&v2_u, 41);
    let (v2_up, v2_fp) = (dir.path().join("v2_u.folo"), dir.path().join("v2_f.folo"));
    v2_u.save(&v2_up).unwrap();
    v2_u.fused_eval_clone().unwrap().save(&v2_fp).unwrap();
    let (ov2_u, ov2_f) = (
        FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(42)).unwrap(),
        FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(42)).unwrap(),
    );
    let (rv2u, rv2f) = (
        transfer_from_world_or_vision(&ov2_u, &v2_up).unwrap(),
        transfer_from_world_or_vision(&ov2_f, &v2_fp).unwrap(),
    );
    assert_eq!(rv2u.loaded_names, rv2f.loaded_names);
    for n in &rv2u.loaded_names {
        assert!(tensor_f32(&ov2_u, n).iter().zip(tensor_f32(&ov2_f, n)).all(|(a, b)| (a - b).abs() < 1e-4));
    }
    assert_omni_forward_finite(&ov2_u);

    let v2_spd = FoloV2Model::with_rng(FoloV2Config::new("n", 10).unwrap(), &mut Rng::seed(43)).unwrap();
    let spd_p = dir.path().join("v2_spd.folo");
    v2_spd.save(&spd_p).unwrap();
    let o_spd = FoloOmniModel::new(nano_cfg, &mut Rng::seed(45)).unwrap();
    let stem_b = tensor_f32(&o_spd, "encoder.stem_conv.conv.weight");
    let r_spd = transfer_from_world_or_vision(&o_spd, &spd_p).unwrap();
    assert!(
        !r_spd.loaded_names.iter().any(|n| n == "encoder.stem_conv.conv.weight")
            && tensor_f32(&o_spd, "encoder.stem_conv.conv.weight") == stem_b
            && r_spd.loaded >= 6
    );

    // 4. Atomic rollback on zero-match, negative running_var, NaN bn.bias, missing BN, missing gamma_id,
    //    orphaned unfused w1x3, malformed w3x3, and broadcast-view destination.
    struct DummyConv(Conv2d);
    impl Module for DummyConv {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            f("backbone.weird.conv", &self.0);
        }
    }
    let mut dm =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 2).unwrap(), vec!["a".into(), "b".into()], 64)
            .unwrap();
    dm.fused = true;
    let zm_p = dir.path().join("zm.folo");
    save_weights(
        &zm_p,
        &dm,
        &DummyConv(Conv2d::new(Conv2dConfig::new(7, 7, 5).padding(2).bias(false), &mut Rng::seed(50))),
    )
    .unwrap();
    let o_at = FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(51)).unwrap();
    let at_before = tensor_bits_map(&o_at);
    assert!(transfer_from_world_or_vision(&o_at, &zm_p).is_err() && tensor_bits_map(&o_at) == at_before);

    for (tag, tname, bad_val) in
        [("neg_rv", "neck.down3.bn.running_var", -1.0f32), ("nan_b", "backbone.stem.bn.bias", f32::NAN)]
    {
        let bv = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(52)).unwrap();
        {
            let _ng = no_grad();
            let t = bv.named_tensors().into_iter().find(|nt| nt.name == tname).unwrap().tensor;
            t.copy_from(&Tensor::from_vec(vec![bad_val; t.numel()], t.dims()).unwrap()).unwrap();
        }
        let p = dir.path().join(format!("{tag}.folo"));
        bv.save(&p).unwrap();
        assert!(transfer_from_world_or_vision(&o_at, &p).is_err() && tensor_bits_map(&o_at) == at_before);
    }

    let v1_m = v1_u.metadata().unwrap();
    let mbn_p = dir.path().join("mbn.folo");
    save_weights(
        &mbn_p,
        &v1_m,
        &FilteredTensors::from_module(&v1_u, |n| !n.starts_with("backbone.stem.bn.")),
    )
    .unwrap();
    assert!(
        transfer_from_world_or_vision(&o_at, &mbn_p).unwrap_err().to_string().contains("missing BatchNorm")
            && tensor_bits_map(&o_at) == at_before
    );

    let v2_m = v2_u.metadata().unwrap();
    let nano_before = tensor_bits_map(&o_nano);
    let tg = v2_u
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name.starts_with("backbone.stage3.") && nt.name.ends_with(".gamma_id"))
        .unwrap()
        .name;
    let mg_p = dir.path().join("mg.folo");
    save_weights(&mg_p, &v2_m, &FilteredTensors::from_module(&v2_u, |n| n != tg)).unwrap();
    assert!(
        transfer_from_world_or_vision(&o_nano, &mg_p).unwrap_err().to_string().contains("gamma_id")
            && tensor_bits_map(&o_nano) == nano_before
    );

    let v2_f = v2_u.fused_eval_clone().unwrap();
    let mut orph: Vec<_> = v2_f.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor, nt.kind)).collect();
    orph.push(("backbone.stage3.rep0.w1x3".into(), Tensor::zeros([16, 16, 1, 3]), TensorKind::Parameter));
    let orph_p = dir.path().join("orph.folo");
    save_weights(&orph_p, &v2_f.metadata().unwrap(), &FilteredTensors(orph)).unwrap();
    assert!(
        transfer_from_world_or_vision(&o_nano, &orph_p).unwrap_err().to_string().contains("unfused tensor")
            && tensor_bits_map(&o_nano) == nano_before
    );

    let tw3 = v2_u
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name.starts_with("backbone.stage3.") && nt.name.ends_with(".w3x3"))
        .unwrap()
        .name;
    for (tag, shp) in [("r3", vec![16usize, 16, 3]), ("s5", vec![16, 16, 5, 5])] {
        let ents: Vec<_> = v2_u
            .named_tensors()
            .into_iter()
            .map(|nt| {
                if nt.name == tw3 {
                    (nt.name, Tensor::zeros(shp.as_slice()), nt.kind)
                } else {
                    (nt.name, nt.tensor, nt.kind)
                }
            })
            .collect();
        let bp = dir.path().join(format!("bw3_{tag}.folo"));
        save_weights(&bp, &v2_m, &FilteredTensors(ents)).unwrap();
        assert!(
            transfer_from_world_or_vision(&o_nano, &bp).unwrap_err().to_string().contains(".w3x3")
                && tensor_bits_map(&o_nano) == nano_before
        );
    }

    let v1_s_p = dir.path().join("v1_s.folo");
    FoloModel::with_rng(ModelConfig::new("s", 80).unwrap(), &mut Rng::seed(57))
        .unwrap()
        .save(&v1_s_p)
        .unwrap();
    let d4_shape = o_nano.neck.down4.conv.weight.shape().clone();
    o_nano.neck.down4.conv.weight = Tensor::ones([1, 1, 1, 1]).broadcast_to(&d4_shape).unwrap();
    let stem_b2 = tensor_bits_map(&o_nano)["encoder.stem_conv.conv.weight"].clone();
    assert!(
        transfer_from_world_or_vision(&o_nano, &v1_s_p)
            .unwrap_err()
            .to_string()
            .contains("broadcast/overlapping view")
    );
    assert_eq!(tensor_bits_map(&o_nano)["encoder.stem_conv.conv.weight"], stem_b2);
}

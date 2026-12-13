//! Unit & integration tests for [`WorldVae`], [`VaeLoss`], `.folo` VAE IO, [`WorldVaeTrainer`],
//! [`LatentFlowWorldModel`], and CPU/GPU latent [`RolloutEngine`] parity + `ForwardPlans::run_many`.

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod sota;
mod trainer;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::{assert_close, bits, copy_module_tensors, f32s, gpu, perturb_layers, record_env_dataset};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{Action, InMemoryWorldDataset};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelFile};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig, SpatialCodec, VaeLoss, VaeLossConfig, WORLD_VAE_FAMILY, WORLD_VAE_FORMAT_SPEC,
    WorldActionConfig, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer, WorldWeightsMeta,
    export_world_vae_f16, inspect_world_vae_meta, load_world_vae, load_world_vae_from_bytes,
    load_world_weights, load_world_weights_from_bytes, sample_next_frame_from_noise, save_world_vae,
    save_world_weights, world_vae_task_kind, write_world_vae_to_bytes, write_world_weights_to_bytes,
};

pub(crate) fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

pub(crate) fn synth_arena_dataset(
    episodes: usize,
    steps: usize,
    size: u32,
    seed: u64,
) -> Arc<InMemoryWorldDataset> {
    record_env_dataset("arena", size, episodes, steps, seed, Split::Train)
}

#[test]
fn vae_config_shapes_autograd_and_folo_io_roundtrip() {
    // WorldModelConfig latent_channels serde compat.
    let pixel_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    let pj = serde_json::to_string(&pixel_cfg).unwrap();
    assert!(!pj.contains("latent_channels"));
    let back: WorldModelConfig = serde_json::from_str(&pj).unwrap();
    assert_eq!((back.latent_channels, back.in_channels(), back.context_channels()), (3, 15, 12));
    let lcfg = pixel_cfg.clone().with_latent_channels(8);
    assert!(!lcfg.same_architecture(&pixel_cfg) && lcfg.in_channels() == 40 && lcfg.context_channels() == 32);
    assert_eq!(
        serde_json::from_str::<WorldModelConfig>(&serde_json::to_string(&lcfg).unwrap()).unwrap(),
        lcfg
    );
    assert!(pixel_cfg.with_latent_channels(0).validate().is_err());

    let def = WorldVaeConfig::default();
    def.validate().unwrap();
    for bad in [
        WorldVaeConfig { downsample: 2, ..def.clone() },
        WorldVaeConfig { downsample: 16, ..def.clone() },
        WorldVaeConfig { latent_channels: 0, ..def.clone() },
        WorldVaeConfig { base_channels: 30, groups: 8, ..def.clone() },
        WorldVaeConfig { groups: 0, ..def.clone() },
        WorldVaeConfig { latent_scale: 0.0, ..def.clone() },
        WorldVaeConfig { latent_scale: -1.0, ..def.clone() },
        WorldVaeConfig { latent_scale: f32::NAN, ..def.clone() },
        WorldVaeConfig::new(usize::MAX / 2 + 1, 8),
        WorldVaeConfig::new(8, 8).with_base_channels(2048).with_groups(8),
    ] {
        assert!(bad.validate().is_err());
    }

    let mut rng = Rng::seed(101);
    for (ds, c_z) in [(4usize, 4usize), (8, 8)] {
        let vae = WorldVae::new(
            WorldVaeConfig::new(c_z, ds).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
            &mut rng,
        )
        .unwrap();
        assert!(!vae.is_pixel_identity() && vae.latent_channels() == c_z && vae.spatial_downsample() == ds);
        let rgb = Tensor::randn([2, 3, 32, 32], 0.5, 0.1, &mut rng).clamp(0.0, 1.0).unwrap();
        let (mu, lv) = vae.encode_dist(&rgb).unwrap();
        assert_eq!(mu.dims(), &[2, c_z, 32 / ds, 32 / ds]);
        assert_eq!(lv.dims(), mu.dims());
        let z = vae.encode(&rgb).unwrap();
        assert_close(&z, &mu.mul_scalar(0.5).unwrap(), 1e-6, 1e-6, "scaled");
        let rec = vae.decode(&z).unwrap();
        assert_close(&rec, &vae.decode_unscaled(&mu).unwrap(), 1e-6, 1e-6, "scale inv");
        assert!(f32s(&rec).iter().all(|v| (0.0..=1.0).contains(v)));
    }

    // Autograd flow through every parameter.
    let vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut Rng::seed(7))
            .unwrap();
    let rgb = Tensor::randn([2, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
    let (mu, lv) = vae.encode_dist(&rgb).unwrap();
    let recon = vae.decode_unscaled(&vae.reparameterize(&mu, &lv, &mut rng).unwrap()).unwrap();
    let loss = VaeLoss::compute(&VaeLossConfig::default(), &recon, &rgb, &mu, &lv).unwrap();
    assert!(loss.total_value.is_finite() && loss.total_value > 0.0 && loss.psnr.is_finite());
    let grads = loss.total.backward().unwrap();
    for (name, p) in vae.named_parameters() {
        let vals = f32s(grads.get(&p).unwrap());
        assert!(vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 0.0), "{name}");
    }

    // .folo IO: bytes, disk, F16 export, cross-task rejection, and latent_scale guard.
    let dir = TestDir::new("world-vae-io");
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4).with_latent_scale(0.25);
    let mut src = WorldVae::new(vcfg.clone(), &mut Rng::seed(23)).unwrap();
    let meta = WorldVaeMeta::new(vcfg).unwrap();
    assert_eq!((meta.family.as_str(), meta.spec), (WORLD_VAE_FAMILY, WORLD_VAE_FORMAT_SPEC));
    let (fb, fbm) = load_world_vae_from_bytes(
        write_world_vae_to_bytes(&src, &meta, Some(serde_json::json!({"psnr": 31.5}))).unwrap(),
    )
    .unwrap();
    assert_eq!((fbm, state_bits(&fb)), (meta.clone(), state_bits(&src)));

    let f32_path = dir.join("vae-f32.folo");
    save_world_vae(&f32_path, &src, &meta, None).unwrap();
    assert!(ModelFile::open(&f32_path).is_err() && load_world_weights(&f32_path).is_err());
    assert_eq!(FoloFile::open(&f32_path).unwrap().task(), world_vae_task_kind());
    assert_eq!(inspect_world_vae_meta(&f32_path).unwrap(), meta);
    let (loaded, lmeta) = load_world_vae(&f32_path).unwrap();
    assert_eq!((lmeta, state_bits(&loaded)), (meta.clone(), state_bits(&src)));

    let flow_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let flow = FlowWorldModel::new(flow_cfg.clone(), &mut rng).unwrap();
    let fp = dir.join("flow.folo");
    save_world_weights(
        &fp,
        &flow,
        &WorldWeightsMeta::new(flow_cfg, OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    assert!(load_world_vae(&fp).is_err());

    let f16_path = dir.join("vae-f16.folo");
    export_world_vae_f16(&f16_path, &src, &meta, None).unwrap();
    let (lf16, _) = load_world_vae(&f16_path).unwrap();
    {
        let _g = no_grad();
        let x = Tensor::randn([1, 3, 32, 32], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
        let ys = src.decode(&src.encode(&x).unwrap()).unwrap();
        assert_eq!(bits(&loaded.decode(&loaded.encode(&x).unwrap()).unwrap()), bits(&ys));
        assert_close(&lf16.decode(&lf16.encode(&x).unwrap()).unwrap(), &ys, 1e-2, 1e-2, "f16 vae");
    }

    // Stale latent_scale rejected on save; updated scale round-trips identically.
    assert!(src.set_latent_scale(1e-40).is_err());
    src.set_latent_scale(0.5).unwrap();
    assert!(write_world_vae_to_bytes(&src, &meta, None).is_err());
    let fmeta = WorldVaeMeta::from_model(&src).unwrap();
    let (ls, lsm) = load_world_vae_from_bytes(write_world_vae_to_bytes(&src, &fmeta, None).unwrap()).unwrap();
    assert_eq!((lsm.vae.latent_scale, ls.config().latent_scale), (0.5, 0.5));
    let _g = no_grad();
    let z = Tensor::randn([1, 8, 4, 4], 0.0, 1.0, &mut rng);
    assert_close(&ls.decode(&z).unwrap(), &src.decode(&z).unwrap(), 1e-6, 1e-6, "updated scale");
}

#[test]
fn cpu_vae_trainer_converges_and_latent_flow_model_contracts() {
    let dir = TestDir::new("world-vae-train");
    let train_ds = synth_arena_dataset(3, 6, 32, 42);
    let val_ds = synth_arena_dataset(1, 4, 32, 99);
    let cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        loss: VaeLossConfig {
            l1_weight: 1.0,
            mse_weight: 2.0,
            grad_weight: 0.25,
            kl_weight: 1e-5,
            ..Default::default()
        },
        image_size: [32, 32],
        epochs: 8,
        batch_size: 6,
        lr0: 5e-3,
        lrf: 0.1,
        weight_decay: 0.0,
        warmup_iters: 3,
        use_ema: true,
        seed: 17,
        device: Device::Cpu,
        eval_every: 4,
        eval_max_batches: 4,
        save_dir: Some(dir.path().to_path_buf()),
        ..WorldVaeTrainConfig::default()
    };
    let sum = WorldVaeTrainer::new(cfg, train_ds, Some(val_ds)).unwrap().train().unwrap();
    assert!(sum.epochs_completed == 8 && !sum.stopped && sum.steps_completed >= 8);
    assert!(
        sum.final_train_loss < sum.initial_train_loss * 0.75
            && sum.final_train_psnr > sum.initial_train_psnr + 2.0
    );
    assert!(sum.best_val_psnr.is_some_and(|p| p.is_finite() && p > 10.0));
    let (loaded, _) = load_world_vae(dir.join("weights/vae_best.folo")).unwrap();
    assert_eq!((loaded.latent_channels(), loaded.spatial_downsample()), (4, 4));

    // LatentFlowWorldModel validation, unclamped latent sampling, fork determinism, and bare-latent guards.
    let mut rng = Rng::seed(314);
    let vae_c8 =
        WorldVae::new(WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4), &mut rng).unwrap();
    let fcfg_8 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 64],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_latent_channels(8);
    let bare_c3 = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [64, 64],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        ),
        &mut rng,
    )
    .unwrap();
    let bare_small = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_latent_channels(8),
        &mut rng,
    )
    .unwrap();
    assert!(LatentFlowWorldModel::new(bare_c3, vae_c8.clone_weights().unwrap()).is_err());
    assert!(LatentFlowWorldModel::new(bare_small, vae_c8).is_err());

    let bare_8 = FlowWorldModel::new(fcfg_8.clone(), &mut rng).unwrap();
    let bare_3_lat = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [64, 64],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_latent_channels(3),
        &mut rng,
    )
    .unwrap();
    assert!(RolloutEngine::new(bare_8, SampleConfig::new(OdeSolver::Euler, 1), 1).is_err());
    assert!(RolloutEngine::new(bare_3_lat, SampleConfig::new(OdeSolver::Euler, 1), 1).is_err());

    // FlowObjective trains on latent_channels=8; .folo bytes preserve latent_space=true; pixel WorldTrainer rejects latent model.
    let flow_8 = FlowWorldModel::new(fcfg_8.clone(), &mut rng).unwrap();
    let fl = FlowObjective::new(FlowObjectiveConfig::default())
        .unwrap()
        .compute_loss(
            &flow_8,
            &Tensor::randn([2, 8, 8, 8], 0.0, 1.0, &mut rng),
            &Tensor::randn([2, 16, 8, 8], 0.0, 1.0, &mut rng),
            &Tensor::from_slice(&[1u32, 2, 3, 4], [2, 2]).unwrap(),
            None,
            None,
            &mut rng,
        )
        .unwrap();
    assert!(fl.total_value.is_finite() && !fl.total.backward().unwrap().is_empty());
    let (lf8, lm8) = load_world_weights_from_bytes(
        write_world_weights_to_bytes(
            &flow_8,
            &WorldWeightsMeta::new(fcfg_8.clone(), OdeSolver::Euler, 1, None).unwrap(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(
        lm8.model.latent_channels == 8
            && lm8.model.latent_space
            && RolloutEngine::new(lf8, SampleConfig::new(OdeSolver::Euler, 1), 1).is_err()
    );

    let ds2 = synth_arena_dataset(1, 1, 32, 33);
    assert!(
        WorldTrainer::new(
            WorldTrainConfig { model: fcfg_8, ..WorldTrainConfig::default() },
            ds2.clone(),
            None
        )
        .is_err()
    );
    // 2-frame episode covers both frames + AMP + stop flag.
    let vae_tcfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs: 1,
        batch_size: 1,
        lr0: 1e-3,
        amp: true,
        use_ema: true,
        seed: 5,
        device: Device::Cpu,
        eval_every: 1,
        save_dir: Some(dir.join("vae_amp")),
        ..WorldVaeTrainConfig::default()
    };
    let s2 = WorldVaeTrainer::new(vae_tcfg.clone(), ds2.clone(), Some(ds2.clone())).unwrap().train().unwrap();
    assert!(
        s2.steps_completed == 2
            && s2.best_val_psnr.is_some_and(f32::is_finite)
            && dir.join("vae_amp/weights/vae_best.folo").is_file()
    );
    let st = WorldVaeTrainer::new(vae_tcfg, ds2, None)
        .unwrap()
        .with_stop_flag(Arc::new(AtomicBool::new(true)))
        .train()
        .unwrap();
    assert!(st.stopped && st.epochs_completed == 0);

    // Valid d4c4 & d8c8 latent rollout: unclamped latents + fork/restore determinism.
    for (ds, c_z) in [(4usize, 4usize), (8, 8)] {
        let vae = WorldVae::new(WorldVaeConfig::new(c_z, ds).with_base_channels(8).with_groups(4), &mut rng)
            .unwrap();
        let flow = FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [64, 64],
                2,
                WorldActionConfig::Discrete { num_actions: 5 },
            )
            .with_latent_channels(c_z)
            .with_reward_done(true),
            &mut rng,
        )
        .unwrap();
        let latent = LatentFlowWorldModel::new(flow, vae).unwrap();
        let (hz, wz) = (64 / ds, 64 / ds);
        {
            let _g = no_grad();
            let sampled = sample_next_frame_from_noise(
                &latent,
                &Tensor::full([1, c_z * 2, hz, wz], 2.5),
                &Tensor::from_slice(&[1u32], [1]).unwrap(),
                &Tensor::zeros([1, c_z, hz, wz]),
                &SampleConfig::new(OdeSolver::Euler, 1),
            )
            .unwrap();
            assert!(f32s(&sampled.frame).into_iter().fold(f32::NEG_INFINITY, f32::max) > 2.0);
        }
        let mut eng = RolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 2), 77).unwrap();
        let ds_f = synth_arena_dataset(1, 3, 64, 11);
        eng.reset_frames(&ds_f.episodes[0].frames[..2], Some(77)).unwrap();
        assert_eq!(eng.state().context.dims(), &[1, c_z * 2, hz, wz]);
        let s1 = eng.step(&Action::Discrete(1)).unwrap();
        assert!(
            s1.frame.dims() == [1, 3, 64, 64]
                && s1.raw_latent.dims() == [1, c_z, hz, wz]
                && s1.frame_image_checked().unwrap().is_some()
                && s1.reward().unwrap().is_some()
                && s1.done().unwrap().is_some()
        );
        let snap = eng.fork_state();
        let (a2, a3) = (eng.step(&Action::Discrete(3)).unwrap(), eng.step(&Action::Discrete(4)).unwrap());
        eng.restore_state(snap).unwrap();
        let (b2, b3) = (eng.step(&Action::Discrete(3)).unwrap(), eng.step(&Action::Discrete(4)).unwrap());
        assert_eq!(
            (bits(&a2.frame), bits(&a3.frame), bits(&a3.raw_latent)),
            (bits(&b2.frame), bits(&b3.frame), bits(&b3.raw_latent))
        );
    }
}

#[test]
fn gpu_latent_vae_and_rollout_parity_with_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);

    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(55)).unwrap();
    let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(55)).unwrap();
    gpu_vae.to_device(dev).unwrap();

    let rgb_c = Tensor::randn([2, 3, 64, 64], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
    let rgb_g = rgb_c.to_device(dev).unwrap();
    let ((mu_c, lv_c), (mu_g, lv_g)) =
        (cpu_vae.encode_dist(&rgb_c).unwrap(), gpu_vae.encode_dist(&rgb_g).unwrap());
    assert_close(&mu_g, &mu_c, 3e-3, 3e-3, "mu");
    assert_close(&lv_g, &lv_c, 3e-3, 3e-3, "lv");
    let (rec_c, rec_g) = (cpu_vae.decode_unscaled(&mu_c).unwrap(), gpu_vae.decode_unscaled(&mu_g).unwrap());
    assert_close(&rec_g, &rec_c, 3e-3, 3e-3, "dec");
    let (lc, lg) = (
        VaeLoss::compute(&VaeLossConfig::default(), &rec_c, &rgb_c, &mu_c, &lv_c).unwrap(),
        VaeLoss::compute(&VaeLossConfig::default(), &rec_g, &rgb_g, &mu_g, &lv_g).unwrap(),
    );
    assert!((lg.total_value - lc.total_value).abs() < 3e-3);
    let (gc, gg) = (lc.total.backward().unwrap(), lg.total.backward().unwrap());
    for ((n, pc), (_, pg)) in cpu_vae.named_parameters().into_iter().zip(gpu_vae.named_parameters()) {
        assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 1e-2, 1e-2, &n);
    }

    // 64x64 latent GPU-vs-CPU rollout parity + ForwardPlans replays >= 2.
    let fcfg_64 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 64],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_latent_channels(8)
    .with_reward_done(true);
    let cpu_flow = FlowWorldModel::new(fcfg_64.clone(), &mut Rng::seed(88)).unwrap();
    perturb_layers(&cpu_flow, 2027, 0.1, &["out_conv.", "film.proj."]);
    let mut gpu_flow = FlowWorldModel::new(fcfg_64, &mut Rng::seed(99)).unwrap();
    copy_module_tensors(&gpu_flow, &cpu_flow);
    gpu_flow.to_device(dev).unwrap();
    let init_ctx = Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng);
    let mut ce = RolloutEngine::new(
        LatentFlowWorldModel::new(cpu_flow, cpu_vae).unwrap(),
        SampleConfig::new(OdeSolver::Euler, 2),
        900,
    )
    .unwrap();
    let mut ge = RolloutEngine::new(
        LatentFlowWorldModel::new(gpu_flow, gpu_vae).unwrap(),
        SampleConfig::new(OdeSolver::Euler, 2),
        900,
    )
    .unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(900)).unwrap();
    ge.reset_tensor(init_ctx, Some(900)).unwrap();
    for a in [1, 2, 3, 4] {
        let (sc, sg) = (ce.step(&Action::Discrete(a)).unwrap(), ge.step(&Action::Discrete(a)).unwrap());
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, "64x64 frame");
        assert_close(&sg.raw_latent, &sc.raw_latent, 5e-3, 5e-3, "64x64 raw");
    }
    assert!(ge.plan_replays() >= 2, "refusal={:?}", ge.plan_refusal());

    // 256x256 latent GPU ForwardPlans vs eager (F32 & F16, L=4 & L=1, clamp true & false) + fork/restore.
    let f16_ok = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    for &dt in if f16_ok { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        for (l, clamp) in [(4usize, true), (1, false)] {
            let vae = WorldVae::new(
                WorldVaeConfig::new(8, 8).with_base_channels(16).with_groups(8),
                &mut Rng::seed(12),
            )
            .unwrap();
            let fcfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [256, 256],
                l,
                WorldActionConfig::Discrete { num_actions: 9 },
            )
            .with_latent_channels(8)
            .with_reward_done(true);
            let mut planned = LatentFlowWorldModel::new(
                FlowWorldModel::new(fcfg.clone(), &mut Rng::seed(13)).unwrap(),
                vae,
            )
            .unwrap();
            let mut eager = LatentFlowWorldModel::new(
                FlowWorldModel::new(fcfg, &mut Rng::seed(13)).unwrap(),
                planned.vae().clone_weights().unwrap(),
            )
            .unwrap();
            for m in [&mut planned, &mut eager] {
                if dt != DType::F32 {
                    m.to_dtype(dt).unwrap();
                }
                m.to_device(dev).unwrap();
                m.eval();
            }
            let mut scfg = SampleConfig::new(OdeSolver::Euler, 1);
            scfg.clamp_output = clamp;
            let (mut ep, mut ee) = (
                RolloutEngine::new(planned, scfg, 1234).unwrap(),
                RolloutEngine::new(eager, scfg, 1234).unwrap(),
            );
            ee.set_plans_enabled(false);
            let init = Tensor::randn([1, 8 * l, 32, 32], 0.0, 0.5, &mut rng);
            ep.reset_tensor(init.clone(), Some(1234)).unwrap();
            ee.reset_tensor(init, Some(1234)).unwrap();
            let tol = if dt == DType::F16 { 1e-2 } else { 1e-4 };
            for i in 0..4 {
                let (op, oe) =
                    (ep.step(&Action::Discrete(i % 9)).unwrap(), ee.step(&Action::Discrete(i % 9)).unwrap());
                assert_close(&op.frame, &oe.frame, tol, tol, "256 frame");
                assert_close(&op.raw_latent, &oe.raw_latent, tol, tol, "256 raw");
                assert_close(&ep.state().context, &ee.state().context, tol, tol, "256 ctx");
                assert_close(
                    op.reward_tensor.as_ref().unwrap(),
                    oe.reward_tensor.as_ref().unwrap(),
                    tol,
                    tol,
                    "256 rew",
                );
                assert_close(
                    op.done_logits.as_ref().unwrap(),
                    oe.done_logits.as_ref().unwrap(),
                    tol,
                    tol,
                    "256 done",
                );
            }
            assert!(ep.plan_replays() >= 2, "dt={dt} L={l} refusal={:?}", ep.plan_refusal());
            let snap = ep.fork_state();
            let r1 = ep.step(&Action::Discrete(5)).unwrap();
            let ctx1 = ep.state().context.clone();
            ep.restore_state(snap).unwrap();
            let r2 = ep.step(&Action::Discrete(5)).unwrap();
            assert_close(&r1.frame, &r2.frame, 1e-5, 1e-5, "fork frame");
            assert_close(&r1.raw_latent, &r2.raw_latent, 1e-5, 1e-5, "fork raw");
            assert_close(&ctx1, &ep.state().context, 1e-5, 1e-5, "fork ctx");
        }
    }

    if f16_ok {
        let ds = synth_arena_dataset(1, 3, 32, 51);
        let sum = WorldVaeTrainer::new(
            WorldVaeTrainConfig {
                vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
                image_size: [32, 32],
                epochs: 1,
                batch_size: 2,
                lr0: 1e-3,
                amp: true,
                use_ema: true,
                seed: 51,
                device: dev,
                eval_every: 1,
                ..WorldVaeTrainConfig::default()
            },
            ds.clone(),
            Some(ds),
        )
        .unwrap()
        .train()
        .unwrap();
        assert!(
            sum.steps_completed >= 1
                && sum.final_train_loss.is_finite()
                && sum.best_val_psnr.is_some_and(f32::is_finite)
        );
    }
}

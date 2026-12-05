//! Unit & integration tests for [`WorldVae`], [`VaeLoss`], `.folo` VAE IO, [`WorldVaeTrainer`],
//! [`LatentFlowWorldModel`], and CPU/GPU latent [`RolloutEngine`] parity + `ForwardPlans::run_many`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy,
    PolicyKind, ScriptedPolicy, WorldDataset, create_env,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelFile};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig, SpatialCodec, VaeLoss, VaeLossConfig, WORLD_VAE_FAMILY, WORLD_VAE_FORMAT_SPEC,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, WorldVaeEpochEvent, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer, WorldWeightsMeta,
    export_world_vae_f16, inspect_world_vae_meta, load_world_vae, load_world_vae_from_bytes,
    load_world_weights, load_world_weights_from_bytes, sample_next_frame_from_noise, save_world_vae,
    save_world_weights, world_vae_task_kind, write_world_vae_to_bytes, write_world_weights_to_bytes,
};

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = f32s(got);
    let w = f32s(want);
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

fn synth_arena_dataset(
    episodes: usize,
    steps: usize,
    resolution: [u32; 2],
    seed: u64,
) -> Arc<InMemoryWorldDataset> {
    let env_cfg = EnvConfig { resolution, fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let mut eps = Vec::with_capacity(episodes);
    let mut action_space = None;
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let space = env.action_space();
        action_space = Some(space.clone());
        let mut rng = folo_data::Rng::derive(&[seed, ep as u64]);
        let mut pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
        pol.reset();

        let init = env.reset(seed + ep as u64);
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        frames.push(init.frame);
        let mut info = init.info;
        for _ in 0..steps {
            let a = pol.act("arena", &space, &info, &mut rng);
            let out = env.step(&a);
            actions.push(a.as_discrete().unwrap());
            frames.push(out.frame);
            info = out.info;
        }
        eps.push(InMemoryEpisode {
            id: format!("ep_{ep:03}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards: None,
                dones: None,
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: action_space.unwrap(),
        fps: 15.0,
        resolution,
        has_rewards: false,
        has_dones: false,
        episodes: eps,
    })
}

#[test]
fn vae_config_validation_shapes_and_world_config_latent_compat() {
    // WorldModelConfig omits `latent_channels` on serialize when == 3 (byte-compat with existing .folo).
    let pixel_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    let pixel_json = serde_json::to_string(&pixel_cfg).unwrap();
    assert!(
        !pixel_json.contains("latent_channels"),
        "default latent_channels=3 must be omitted: {pixel_json}"
    );
    let back: WorldModelConfig = serde_json::from_str(&pixel_json).unwrap();
    assert_eq!(back.latent_channels, 3);
    assert_eq!(back.in_channels(), 15);
    assert_eq!(back.context_channels(), 12);

    // Non-default latent_channels serializes and affects in_channels / same_architecture.
    let latent_cfg = pixel_cfg.clone().with_latent_channels(8);
    assert!(!latent_cfg.same_architecture(&pixel_cfg));
    assert_eq!(latent_cfg.in_channels(), 40);
    assert_eq!(latent_cfg.context_channels(), 32);
    let latent_json = serde_json::to_string(&latent_cfg).unwrap();
    assert!(latent_json.contains("\"latent_channels\":8"));
    let latent_back: WorldModelConfig = serde_json::from_str(&latent_json).unwrap();
    assert_eq!(latent_back, latent_cfg);
    assert!(pixel_cfg.clone().with_latent_channels(0).validate().is_err());

    // WorldVaeConfig validation rejects invalid fields.
    let cfg = WorldVaeConfig::default();
    cfg.validate().unwrap();
    assert!(WorldVaeConfig { downsample: 2, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { downsample: 16, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { latent_channels: 0, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { base_channels: 30, groups: 8, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { groups: 0, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { latent_scale: 0.0, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { latent_scale: -1.0, ..cfg.clone() }.validate().is_err());
    assert!(WorldVaeConfig { latent_scale: f32::NAN, ..cfg.clone() }.validate().is_err());

    // Forward shapes for 4x and 8x downsampling + latent_scale round-trip invariance.
    let mut rng = Rng::seed(101);
    for (ds, c_z) in [(4usize, 4usize), (8, 8)] {
        let vcfg = WorldVaeConfig::new(c_z, ds).with_base_channels(8).with_groups(4).with_latent_scale(0.5);
        let vae = WorldVae::new(vcfg, &mut rng).unwrap();
        assert!(!vae.is_pixel_identity());
        assert_eq!(vae.latent_channels(), c_z);
        assert_eq!(vae.spatial_downsample(), ds);

        let rgb = Tensor::randn([2, 3, 32, 32], 0.5, 0.1, &mut rng).clamp(0.0, 1.0).unwrap();
        let (mu, logvar) = vae.encode_dist(&rgb).unwrap();
        assert_eq!(mu.dims(), &[2, c_z, 32 / ds, 32 / ds]);
        assert_eq!(logvar.dims(), &[2, c_z, 32 / ds, 32 / ds]);

        let z_scaled = vae.encode(&rgb).unwrap();
        assert_close(&z_scaled, &mu.mul_scalar(0.5).unwrap(), 1e-6, 1e-6, "scaled encode");

        let recon_codec = vae.decode(&z_scaled).unwrap();
        let recon_direct = vae.decode_unscaled(&mu).unwrap();
        assert_eq!(recon_codec.dims(), &[2, 3, 32, 32]);
        assert_close(&recon_codec, &recon_direct, 1e-6, 1e-6, "latent_scale decode invariance");
        for &v in &f32s(&recon_codec) {
            assert!((0.0..=1.0).contains(&v), "decoded RGB out of [0, 1]: {v}");
        }
    }
}

#[test]
fn vae_autograd_gradient_flow_all_parameters() {
    let mut rng = Rng::seed(7);
    let cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(cfg, &mut rng).unwrap();
    let rgb = Tensor::randn([2, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();

    let (mu, logvar) = vae.encode_dist(&rgb).unwrap();
    let z = vae.reparameterize(&mu, &logvar, &mut rng).unwrap();
    let recon = vae.decode_unscaled(&z).unwrap();
    let loss = VaeLoss::compute(&VaeLossConfig::default(), &recon, &rgb, &mu, &logvar).unwrap();

    assert!(loss.total_value.is_finite() && loss.total_value > 0.0);
    assert!(loss.l1.is_finite() && loss.mse.is_finite() && loss.grad.is_finite() && loss.kl.is_finite());
    assert!(loss.psnr.is_finite());

    let grads = loss.total.backward().unwrap();
    for (name, p) in vae.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for VAE parameter `{name}`"));
        let vals = f32s(g);
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad in `{name}`");
        let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_abs > 0.0, "zero grad in `{name}`");
    }
}

#[test]
fn vae_folo_io_bytes_disk_and_f16_export_roundtrip() {
    let dir = TestDir::new("world-vae-io");
    let mut rng = Rng::seed(23);
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4).with_latent_scale(0.25);
    let src = WorldVae::new(vcfg.clone(), &mut rng).unwrap();
    let meta = WorldVaeMeta::new(vcfg).unwrap();
    assert_eq!(meta.family, WORLD_VAE_FAMILY);
    assert_eq!(meta.spec, WORLD_VAE_FORMAT_SPEC);

    // Bytes round-trip (`wasm32`-clean path).
    let bytes = write_world_vae_to_bytes(&src, &meta, Some(serde_json::json!({ "psnr": 31.5 }))).unwrap();
    let (from_bytes, from_bytes_meta) = load_world_vae_from_bytes(bytes).unwrap();
    assert_eq!(from_bytes_meta, meta);
    assert_eq!(state_bits(&from_bytes), state_bits(&src));

    // Disk save / inspect / load.
    let f32_path = dir.join("vae-f32.folo");
    save_world_vae(&f32_path, &src, &meta, Some(serde_json::json!({ "psnr": 31.5 }))).unwrap();

    // Detection `ModelFile::open` and flow `load_world_weights` must refuse VAE files.
    assert!(ModelFile::open(&f32_path).is_err());
    assert!(load_world_weights(&f32_path).is_err());

    let ff = FoloFile::open(&f32_path).unwrap();
    assert_eq!(ff.task(), world_vae_task_kind());
    drop(ff);

    assert_eq!(inspect_world_vae_meta(&f32_path).unwrap(), meta);
    let (loaded, loaded_meta) = load_world_vae(&f32_path).unwrap();
    assert_eq!(loaded_meta, meta);
    assert_eq!(state_bits(&loaded), state_bits(&src));

    // Verify `load_world_vae` refuses a FlowWorldModel `.folo` file.
    let flow_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let flow = FlowWorldModel::new(flow_cfg.clone(), &mut rng).unwrap();
    let flow_meta = WorldWeightsMeta::new(flow_cfg, OdeSolver::Euler, 1, None).unwrap();
    let flow_path = dir.join("flow.folo");
    save_world_weights(&flow_path, &flow, &flow_meta, None).unwrap();
    assert!(load_world_vae(&flow_path).is_err());

    // F16 export round-trip.
    let f16_path = dir.join("vae-f16.folo");
    export_world_vae_f16(&f16_path, &src, &meta, None).unwrap();
    let (loaded_f16, meta_f16) = load_world_vae(&f16_path).unwrap();
    assert_eq!(meta_f16, meta);

    let _g = no_grad();
    let x = Tensor::randn([1, 3, 32, 32], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
    let y_src = src.decode(&src.encode(&x).unwrap()).unwrap();
    let y_disk = loaded.decode(&loaded.encode(&x).unwrap()).unwrap();
    let y_f16 = loaded_f16.decode(&loaded_f16.encode(&x).unwrap()).unwrap();
    assert_eq!(bits(&y_disk), bits(&y_src));
    assert_close(&y_f16, &y_src, 1e-2, 1e-2, "f16 vae recon parity");
}

#[test]
fn cpu_vae_trainer_converges_fast() {
    let t0 = Instant::now();
    let dir = TestDir::new("world-vae-train");
    let train_ds = synth_arena_dataset(3, 6, [32, 32], 42);
    let val_ds = synth_arena_dataset(1, 4, [32, 32], 99);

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

    let mut trainer = WorldVaeTrainer::new(cfg, train_ds, Some(val_ds)).unwrap();
    let sum = trainer.train().unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "CPU VAE trainer ({elapsed:.2}s): loss {:.4} -> {:.4}, train PSNR {:.2} -> {:.2} dB, best val PSNR {:?}",
        sum.initial_train_loss,
        sum.final_train_loss,
        sum.initial_train_psnr,
        sum.final_train_psnr,
        sum.best_val_psnr
    );

    assert_eq!(sum.epochs_completed, 8);
    assert!(!sum.stopped);
    assert!(sum.steps_completed >= 8);
    assert!(
        sum.final_train_loss < sum.initial_train_loss * 0.75,
        "expected VAE loss drop: {:.4} -> {:.4}",
        sum.initial_train_loss,
        sum.final_train_loss
    );
    assert!(
        sum.final_train_psnr > sum.initial_train_psnr + 2.0,
        "expected VAE PSNR gain: {:.2} -> {:.2} dB",
        sum.initial_train_psnr,
        sum.final_train_psnr
    );
    assert!(sum.best_val_psnr.is_some_and(|p| p.is_finite() && p > 10.0));

    let best_path = dir.join("weights/vae_best.folo");
    assert!(best_path.is_file());
    let (loaded, _) = load_world_vae(&best_path).unwrap();
    assert_eq!(loaded.latent_channels(), 4);
    assert_eq!(loaded.spatial_downsample(), 4);
}

#[test]
fn latent_flow_world_model_validation_unclamped_latents_and_fork_determinism() {
    let mut rng = Rng::seed(314);

    // Mismatched latent channels rejected.
    let vae_c8 =
        WorldVae::new(WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4), &mut rng).unwrap();
    let flow_c3 = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [64, 64],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        ),
        &mut rng,
    )
    .unwrap();
    assert!(LatentFlowWorldModel::new(flow_c3, vae_c8.clone_weights().unwrap()).is_err());

    // Image size whose latent grid is < 8 (32 / 8 = 4) rejected.
    let flow_small = FlowWorldModel::new(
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
    assert!(LatentFlowWorldModel::new(flow_small, vae_c8).is_err());

    // Valid 64x64 (downsample=8 -> 8x8x8) and 64x64 (downsample=4 -> 16x16x4) rollouts + unclamped latents.
    for (img_size, ds, c_z) in [([64u32, 64], 4usize, 4usize), ([64, 64], 8, 8)] {
        let vae = WorldVae::new(WorldVaeConfig::new(c_z, ds).with_base_channels(8).with_groups(4), &mut rng)
            .unwrap();
        let flow = FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                img_size,
                2,
                WorldActionConfig::Discrete { num_actions: 5 },
            )
            .with_latent_channels(c_z)
            .with_reward_done(true),
            &mut rng,
        )
        .unwrap();
        let latent = LatentFlowWorldModel::new(flow, vae).unwrap();

        // Sampler MUST NOT clip latent outputs to [-1, 1] even when clamp_output=true.
        {
            let _g = no_grad();
            let hz = (img_size[1] as usize) / ds;
            let wz = (img_size[0] as usize) / ds;
            let ctx = Tensor::full([1, c_z * 2, hz, wz], 2.5);
            let z0 = Tensor::zeros([1, c_z, hz, wz]);
            let act = Tensor::from_slice(&[1u32], [1]).unwrap();
            let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
            assert!(sample_cfg.clamp_output);
            let sampled = sample_next_frame_from_noise(&latent, &ctx, &act, &z0, &sample_cfg).unwrap();
            let max_val = f32s(&sampled.frame).into_iter().fold(f32::NEG_INFINITY, f32::max);
            assert!(max_val > 2.0, "latent sampler clipped values > 1.0 (max={max_val})");
        }

        // RolloutEngine reset_frames -> step -> fork_state -> restore_state bit-exact determinism.
        let mut engine = RolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 2), 77).unwrap();
        let ds_frames = synth_arena_dataset(1, 3, img_size, 11);
        let init_frames =
            vec![ds_frames.episodes[0].frames[0].clone(), ds_frames.episodes[0].frames[1].clone()];
        engine.reset_frames(&init_frames, Some(77)).unwrap();
        assert_eq!(
            engine.state().context.dims(),
            &[1, c_z * 2, (img_size[1] as usize) / ds, (img_size[0] as usize) / ds]
        );

        let s1 = engine.step(&Action::Discrete(1)).unwrap();
        assert_eq!(s1.frame.dims(), &[1, 3, img_size[1] as usize, img_size[0] as usize]);
        assert_eq!(s1.raw_latent.dims(), &[1, c_z, (img_size[1] as usize) / ds, (img_size[0] as usize) / ds]);
        assert!(s1.frame_image_checked().unwrap().is_some());
        assert!(s1.reward().unwrap().is_some());
        assert!(s1.done().unwrap().is_some());

        let snap = engine.fork_state();
        let a2 = engine.step(&Action::Discrete(3)).unwrap();
        let a3 = engine.step(&Action::Discrete(4)).unwrap();

        engine.restore_state(snap).unwrap();
        let b2 = engine.step(&Action::Discrete(3)).unwrap();
        let b3 = engine.step(&Action::Discrete(4)).unwrap();
        assert_eq!(bits(&a2.frame), bits(&b2.frame));
        assert_eq!(bits(&a3.frame), bits(&b3.frame));
        assert_eq!(bits(&a3.raw_latent), bits(&b3.raw_latent));
    }
}

#[test]
fn gpu_latent_vae_and_rollout_parity_with_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);

    // 1. WorldVae forward & backward GPU-vs-CPU parity.
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(55)).unwrap();
    let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(55)).unwrap();
    gpu_vae.to_device(dev).unwrap();

    let rgb_cpu = Tensor::randn([2, 3, 64, 64], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
    let rgb_gpu = rgb_cpu.to_device(dev).unwrap();

    let (mu_c, lv_c) = cpu_vae.encode_dist(&rgb_cpu).unwrap();
    let (mu_g, lv_g) = gpu_vae.encode_dist(&rgb_gpu).unwrap();
    assert_close(&mu_g, &mu_c, 3e-3, 3e-3, "gpu vae mu");
    assert_close(&lv_g, &lv_c, 3e-3, 3e-3, "gpu vae logvar");

    let rec_c = cpu_vae.decode_unscaled(&mu_c).unwrap();
    let rec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
    assert_close(&rec_g, &rec_c, 3e-3, 3e-3, "gpu vae decode");

    let lc = VaeLoss::compute(&VaeLossConfig::default(), &rec_c, &rgb_cpu, &mu_c, &lv_c).unwrap();
    let lg = VaeLoss::compute(&VaeLossConfig::default(), &rec_g, &rgb_gpu, &mu_g, &lv_g).unwrap();
    assert!(
        (lg.total_value - lc.total_value).abs() < 3e-3,
        "vae loss parity: gpu={} cpu={}",
        lg.total_value,
        lc.total_value
    );
    let gc = lc.total.backward().unwrap();
    let gg = lg.total.backward().unwrap();
    for ((name, pc), (_, pg)) in cpu_vae.named_parameters().into_iter().zip(gpu_vae.named_parameters()) {
        assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 1e-2, 1e-2, &format!("gpu vae grad {name}"));
    }

    // 2. LatentFlowWorldModel + RolloutEngine GPU-vs-CPU parity at 64x64 (d8c8) + ForwardPlans replays >= 2.
    let fcfg_64 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 64],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_latent_channels(8)
    .with_reward_done(true);
    let cpu_flow = FlowWorldModel::new(fcfg_64.clone(), &mut Rng::seed(88)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in cpu_flow.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.1, &mut rng)).unwrap();
            }
        }
    }
    let mut gpu_flow = FlowWorldModel::new(fcfg_64, &mut Rng::seed(99)).unwrap();
    {
        let _g = no_grad();
        for (d, s) in gpu_flow.named_tensors().iter().zip(cpu_flow.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    gpu_flow.to_device(dev).unwrap();

    let cpu_latent = LatentFlowWorldModel::new(cpu_flow, cpu_vae).unwrap();
    let gpu_latent = LatentFlowWorldModel::new(gpu_flow, gpu_vae).unwrap();

    let init_ctx = Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng);
    let mut cpu_eng = RolloutEngine::new(cpu_latent, SampleConfig::new(OdeSolver::Euler, 2), 900).unwrap();
    let mut gpu_eng = RolloutEngine::new(gpu_latent, SampleConfig::new(OdeSolver::Euler, 2), 900).unwrap();
    cpu_eng.reset_tensor(init_ctx.clone(), Some(900)).unwrap();
    gpu_eng.reset_tensor(init_ctx, Some(900)).unwrap();

    for (i, a) in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(4)]
        .iter()
        .enumerate()
    {
        let sc = cpu_eng.step(a).unwrap();
        let sg = gpu_eng.step(a).unwrap();
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, &format!("gpu latent 64x64 step {i}"));
        assert_close(&sg.raw_latent, &sc.raw_latent, 5e-3, 5e-3, &format!("gpu latent raw {i}"));
    }
    assert!(
        gpu_eng.plan_replays() >= 2,
        "expected ForwardPlans replays >= 2 on 64x64 latent rollout (replays={}, refusal={:?})",
        gpu_eng.plan_replays(),
        gpu_eng.plan_refusal()
    );

    // 3. 256x256 GPU latent rollout (downsample=8, latent_channels=8 -> 32x32x8, context_len=4 AND context_len=1)
    //    verifying ForwardPlans::run_many replays, both clamp settings, and retained latent/context/frame parity
    //    against eager execution in F32 and (when supported) F16.
    let f16_ok = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    let dtypes: &[DType] = if f16_ok { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dtypes {
        for context_len in [4usize, 1usize] {
            for clamp_output in [true, false] {
                let vae_256 = WorldVae::new(
                    WorldVaeConfig::new(8, 8).with_base_channels(16).with_groups(8),
                    &mut Rng::seed(12),
                )
                .unwrap();
                let flow_256 = FlowWorldModel::new(
                    WorldModelConfig::new(
                        WorldScale::TinyTest,
                        [256, 256],
                        context_len,
                        WorldActionConfig::Discrete { num_actions: 9 },
                    )
                    .with_latent_channels(8)
                    .with_reward_done(true),
                    &mut Rng::seed(13),
                )
                .unwrap();
                let mut latent_planned = LatentFlowWorldModel::new(flow_256, vae_256).unwrap();
                let mut latent_eager = LatentFlowWorldModel::new(
                    FlowWorldModel::new(latent_planned.config().clone(), &mut Rng::seed(13)).unwrap(),
                    latent_planned.vae().clone_weights().unwrap(),
                )
                .unwrap();
                if dt != DType::F32 {
                    latent_planned.to_dtype(dt).unwrap();
                    latent_eager.to_dtype(dt).unwrap();
                }
                latent_planned.to_device(dev).unwrap();
                latent_eager.to_device(dev).unwrap();
                latent_planned.eval();
                latent_eager.eval();

                let mut scfg = SampleConfig::new(OdeSolver::Euler, 1);
                scfg.clamp_output = clamp_output;
                let mut eng = RolloutEngine::new(latent_planned, scfg, 1234).unwrap();
                let mut eager = RolloutEngine::new(latent_eager, scfg, 1234).unwrap();
                eager.set_plans_enabled(false);

                let init_256 = Tensor::randn([1, 8 * context_len, 32, 32], 0.0, 0.5, &mut rng);
                eng.reset_tensor(init_256.clone(), Some(1234)).unwrap();
                eager.reset_tensor(init_256, Some(1234)).unwrap();

                let tol = if dt == DType::F16 { 1e-2 } else { 1e-4 };
                for i in 0..4 {
                    let act = Action::Discrete((i % 9) as u32);
                    let out = eng.step(&act).unwrap();
                    let eref = eager.step(&act).unwrap();
                    assert_eq!(out.frame.dims(), &[1, 3, 256, 256]);
                    assert_eq!(out.raw_latent.dims(), &[1, 8, 32, 32]);
                    assert_close(&out.frame, &eref.frame, tol, tol, "planned vs eager frame");
                    assert_close(&out.raw_latent, &eref.raw_latent, tol, tol, "planned vs eager raw_latent");
                    assert_close(
                        &eng.state().context,
                        &eager.state().context,
                        tol,
                        tol,
                        "planned vs eager context",
                    );
                    assert_close(
                        out.reward_tensor.as_ref().expect("planned reward"),
                        eref.reward_tensor.as_ref().expect("eager reward"),
                        tol,
                        tol,
                        "planned vs eager reward",
                    );
                    assert_close(
                        out.done_logits.as_ref().expect("planned done_logits"),
                        eref.done_logits.as_ref().expect("eager done_logits"),
                        tol,
                        tol,
                        "planned vs eager done_logits",
                    );
                }
                assert!(
                    eng.plan_replays() >= 2,
                    "expected ForwardPlans replays >= 2 ({dt}, L={context_len}, clamp={clamp_output}; replays={}, refusal={:?})",
                    eng.plan_replays(),
                    eng.plan_refusal()
                );

                let snap = eng.fork_state();
                let r1 = eng.step(&Action::Discrete(5)).unwrap();
                let ctx1 = eng.state().context.clone();
                eng.restore_state(snap).unwrap();
                let r2 = eng.step(&Action::Discrete(5)).unwrap();
                assert_close(&r1.frame, &r2.frame, 1e-5, 1e-5, "fork/restore frame");
                assert_close(&r1.raw_latent, &r2.raw_latent, 1e-5, 1e-5, "fork/restore raw_latent");
                assert_close(&ctx1, &eng.state().context, 1e-5, 1e-5, "fork/restore context");
                assert_close(
                    r1.reward_tensor.as_ref().expect("r1 reward"),
                    r2.reward_tensor.as_ref().expect("r2 reward"),
                    1e-5,
                    1e-5,
                    "fork/restore reward",
                );
                assert_close(
                    r1.done_logits.as_ref().expect("r1 done_logits"),
                    r2.done_logits.as_ref().expect("r2 done_logits"),
                    1e-5,
                    1e-5,
                    "fork/restore done_logits",
                );
            }
        }
    }

    // 4. GPU AMP WorldVaeTrainer step on an F16-capable adapter verifies real mixed-precision forward/backward.
    if f16_ok {
        let amp_ds = synth_arena_dataset(1, 3, [32, 32], 51);
        let amp_cfg = WorldVaeTrainConfig {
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
        };
        let mut amp_tr = WorldVaeTrainer::new(amp_cfg, amp_ds.clone(), Some(amp_ds)).unwrap();
        let sum = amp_tr.train().unwrap();
        assert!(sum.steps_completed >= 1, "GPU AMP VAE trainer must advance optimizer");
        assert!(sum.final_train_loss.is_finite());
        assert!(sum.best_val_psnr.is_some_and(f32::is_finite));
    }
}

#[test]
fn pr949_r1_review_regressions_scale_guard_latent_loss_header_frames_and_amp() {
    let dir = TestDir::new("world-vae-r1-reg");
    let mut rng = Rng::seed(2026);

    // 1. Stale latent_scale rejected on save; updated latent_scale round-trips identically on both fixed
    //    latent decode and RGB encode. Subnormal uninvertible latent_scale rejected.
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let mut vae = WorldVae::new(vcfg.clone(), &mut rng).unwrap();
    assert!(vae.set_latent_scale(1e-40).is_err());
    let stale_meta = WorldVaeMeta::new(vcfg).unwrap();
    vae.set_latent_scale(0.5).unwrap();
    assert!(write_world_vae_to_bytes(&vae, &stale_meta, None).is_err());

    let fresh_meta = WorldVaeMeta::from_model(&vae).unwrap();
    let bytes = write_world_vae_to_bytes(&vae, &fresh_meta, None).unwrap();
    let (loaded, loaded_meta) = load_world_vae_from_bytes(bytes.clone()).unwrap();
    assert_eq!(loaded_meta.vae.latent_scale, 0.5);
    assert_eq!(loaded.config().latent_scale, 0.5);
    let fixed_z = Tensor::randn([1, 4, 8, 8], 0.0, 1.0, &mut rng);
    let fixed_rgb = Tensor::full([1, 3, 32, 32], 0.4);
    {
        let _g = no_grad();
        assert_close(
            &loaded.decode(&fixed_z).unwrap(),
            &vae.decode(&fixed_z).unwrap(),
            1e-6,
            1e-6,
            "fixed z",
        );
        assert_close(
            &loaded.encode(&fixed_rgb).unwrap(),
            &vae.encode(&fixed_rgb).unwrap(),
            1e-6,
            1e-6,
            "rgb",
        );
    }

    // 2. Oversized config rejected by validation (no overflow / huge allocation).
    assert!(WorldVaeConfig::new(usize::MAX / 2 + 1, 8).validate().is_err());
    assert!(WorldVaeConfig::new(8, 8).with_base_channels(2048).with_groups(8).validate().is_err());

    // 3. Latent FlowWorldModel (both 8-ch and 3-ch with latent_space=true) cannot enter RolloutEngine
    //    unwrapped, and cannot enter pixel-only WorldTrainer; FlowObjective trains on latent_channels=8;
    //    latent FlowWorldModel round-trips via .folo bytes preserving latent_space=true.
    let fcfg_8 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 64],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_latent_channels(8);
    let fcfg_3_lat = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 64],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_latent_channels(3);
    let bare_8 = FlowWorldModel::new(fcfg_8.clone(), &mut rng).unwrap();
    let bare_3_lat = FlowWorldModel::new(fcfg_3_lat.clone(), &mut rng).unwrap();
    assert!(RolloutEngine::new(bare_8, SampleConfig::new(OdeSolver::Euler, 1), 1).is_err());
    assert!(RolloutEngine::new(bare_3_lat, SampleConfig::new(OdeSolver::Euler, 1), 1).is_err());

    let flow_8 = FlowWorldModel::new(fcfg_8.clone(), &mut rng).unwrap();
    let obj = FlowObjective::new(FlowObjectiveConfig::default()).unwrap();
    let x1_lat = Tensor::randn([2, 8, 8, 8], 0.0, 1.0, &mut rng);
    let ctx_lat = Tensor::randn([2, 16, 8, 8], 0.0, 1.0, &mut rng);
    let act = Tensor::from_slice(&[1u32, 2, 3, 4], [2, 2]).unwrap();
    let fl = obj.compute_loss(&flow_8, &x1_lat, &ctx_lat, &act, None, None, &mut rng).unwrap();
    assert!(fl.total_value.is_finite());
    let grads = fl.total.backward().unwrap();
    assert!(!grads.is_empty());

    let meta_8 = WorldWeightsMeta::new(fcfg_8.clone(), OdeSolver::Euler, 1, None).unwrap();
    let wbytes = write_world_weights_to_bytes(&flow_8, &meta_8, None).unwrap();
    let (loaded_flow_8, loaded_meta_8) = load_world_weights_from_bytes(wbytes).unwrap();
    assert_eq!(loaded_meta_8.model.latent_channels, 8);
    assert!(loaded_meta_8.model.latent_space);
    assert!(RolloutEngine::new(loaded_flow_8, SampleConfig::new(OdeSolver::Euler, 1), 1).is_err());

    let ds2 = synth_arena_dataset(1, 1, [32, 32], 33);
    assert_eq!(ds2.episodes[0].frames.len(), 2);
    let bad_wt = WorldTrainConfig { model: fcfg_8, ..WorldTrainConfig::default() };
    assert!(WorldTrainer::new(bad_wt, ds2.clone(), None).is_err());

    // 4. WorldVaeTrainer covers BOTH frames of a 2-frame episode (batch_size=1 => 2 steps per epoch),
    //    supports AMP + stop flag cleanly, and saves valid weights.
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
        save_dir: Some(dir.join("vae_amp_run")),
        ..WorldVaeTrainConfig::default()
    };
    let mut trainer = WorldVaeTrainer::new(vae_tcfg.clone(), ds2.clone(), Some(ds2.clone())).unwrap();
    let sum = trainer.train().unwrap();
    assert_eq!(sum.steps_completed, 2, "both frames of a 2-frame episode must contribute");
    assert!(sum.best_val_psnr.is_some_and(f32::is_finite));
    assert!(dir.join("vae_amp_run/weights/vae_best.folo").is_file());

    let stop = Arc::new(AtomicBool::new(true));
    let mut stopped_tr = WorldVaeTrainer::new(vae_tcfg, ds2, None).unwrap().with_stop_flag(stop);
    let stop_sum = stopped_tr.train().unwrap();
    assert!(stop_sum.stopped);
    assert_eq!(stop_sum.epochs_completed, 0);
}

struct CountingWorldDataset {
    inner: Arc<InMemoryWorldDataset>,
    frame_reads: AtomicUsize,
}

impl WorldDataset for CountingWorldDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn action_space(&self) -> &ActionSpace {
        self.inner.action_space()
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.inner.episode_id(ep)
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
        self.frame_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.get_frame(ep, frame)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
        self.inner.get_transitions(ep)
    }
    fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
        self.inner.get_meta_json(ep)
    }
}

fn dataset_frames_tensor(ds: &InMemoryWorldDataset) -> Tensor {
    let [w, h] = ds.resolution;
    let hw = (w as usize) * (h as usize);
    let mut all = Vec::new();
    let mut n = 0usize;
    for ep in &ds.episodes {
        for img in &ep.frames {
            n += 1;
            let base = all.len();
            all.resize(base + 3 * hw, 0.0f32);
            for p in 0..hw {
                all[base + p] = (img.data[p * 3] as f32) * (1.0 / 255.0);
                all[base + hw + p] = (img.data[p * 3 + 1] as f32) * (1.0 / 255.0);
                all[base + 2 * hw + p] = (img.data[p * 3 + 2] as f32) * (1.0 / 255.0);
            }
        }
    }
    Tensor::from_vec(all, [n, 3, h as usize, w as usize]).unwrap()
}

fn global_std_f64(t: &Tensor) -> f64 {
    let vals = f32s(t);
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = vals.iter().map(|&v| ((v as f64) - mean).powi(2)).sum::<f64>() / n;
    var.sqrt()
}

#[test]
fn vae_trainer_scale_calibration_epoch_events_and_ram_cache_parity() {
    let dir = TestDir::new("world-vae-scale-events-cache");

    // 1. Legacy serde JSON missing the new knobs deserializes with backward-compatible defaults.
    let legacy: WorldVaeTrainConfig = serde_json::from_str("{}").unwrap();
    assert!(legacy.calibrate_latent_scale);
    assert_eq!(legacy.calibrate_max_batches, 16);
    assert!(!legacy.cache_ram);

    let train_raw = synth_arena_dataset(3, 4, [32, 32], 123);
    let val_ds = synth_arena_dataset(1, 3, [32, 32], 456);
    let total_frames: usize = train_raw.episodes.iter().map(|e| e.frames.len()).sum();
    let all_frames = dataset_frames_tensor(&train_raw);

    let base_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs: 3,
        batch_size: 5,
        lr0: 3e-3,
        use_ema: true,
        seed: 77,
        device: Device::Cpu,
        eval_every: 1,
        eval_max_batches: 4,
        calibrate_latent_scale: true,
        calibrate_max_batches: 0,
        cache_ram: false,
        save_dir: Some(dir.join("uncached")),
        ..WorldVaeTrainConfig::default()
    };

    // 2. Uncached run: verify epoch events + latent_scale calibration accuracy on best, last & into_best_model.
    let events = Arc::new(Mutex::new(Vec::<WorldVaeEpochEvent>::new()));
    let ev_sink = events.clone();
    let mut tr_uncached = WorldVaeTrainer::new(base_cfg.clone(), train_raw.clone(), Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| ev_sink.lock().unwrap().push(ev));
    let sum_uncached = tr_uncached.train().unwrap();

    let recorded = events.lock().unwrap().clone();
    assert_eq!(recorded.len(), 3);
    for (i, ev) in recorded.iter().enumerate() {
        assert_eq!(ev.epoch, (i + 1) as u32);
        assert_eq!(ev.epochs, 3);
        assert!(ev.train_loss.is_finite() && ev.train_psnr.is_finite());
        assert!(ev.val_psnr.is_some_and(f32::is_finite));
        assert!(ev.duration_s >= 0.0 && ev.duration_s.is_finite());
    }

    assert!(sum_uncached.latent_scale.is_finite());
    assert!((0.05..=20.0).contains(&sum_uncached.latent_scale));
    assert!((sum_uncached.latent_scale - 1.0).abs() > 1e-3);

    let (best_loaded, best_meta) = load_world_vae(dir.join("uncached/weights/vae_best.folo")).unwrap();
    let (last_loaded, last_meta) = load_world_vae(dir.join("uncached/weights/vae_last.folo")).unwrap();
    assert_eq!(best_meta.vae.latent_scale.to_bits(), sum_uncached.latent_scale.to_bits());
    assert!((0.05..=20.0).contains(&last_meta.vae.latent_scale));
    let best_in_mem = tr_uncached.into_best_model();
    {
        let _g = no_grad();
        let std_best = global_std_f64(&best_loaded.encode(&all_frames).unwrap());
        let std_last = global_std_f64(&last_loaded.encode(&all_frames).unwrap());
        let std_mem = global_std_f64(&best_in_mem.encode(&all_frames).unwrap());
        assert!((std_best - 1.0).abs() < 1e-3, "best.folo scaled latent std = {std_best}");
        assert!((std_last - 1.0).abs() < 1e-3, "last.folo scaled latent std = {std_last}");
        assert!((std_mem - 1.0).abs() < 1e-3, "into_best_model scaled latent std = {std_mem}");
    }

    // 3. Cached run (`cache_ram: true`): bit-exact parity + each training frame decoded exactly once.
    let counting =
        Arc::new(CountingWorldDataset { inner: train_raw.clone(), frame_reads: AtomicUsize::new(0) });
    let cached_cfg =
        WorldVaeTrainConfig { cache_ram: true, save_dir: Some(dir.join("cached")), ..base_cfg.clone() };
    let mut tr_cached = WorldVaeTrainer::new(cached_cfg, counting.clone(), Some(val_ds.clone())).unwrap();
    let sum_cached = tr_cached.train().unwrap();
    assert_eq!(
        counting.frame_reads.load(Ordering::Relaxed),
        total_frames,
        "cache_ram must decode each training frame exactly once across all epochs + calibration"
    );
    assert_eq!(sum_cached.final_train_loss.to_bits(), sum_uncached.final_train_loss.to_bits());
    assert_eq!(sum_cached.latent_scale.to_bits(), sum_uncached.latent_scale.to_bits());
    let (cached_best, cached_meta) = load_world_vae(dir.join("cached/weights/vae_best.folo")).unwrap();
    assert_eq!(cached_meta, best_meta);
    assert_eq!(state_bits(&cached_best), state_bits(&best_loaded));

    // 4. Opt-out `calibrate_latent_scale: false` preserves configured latent_scale = 1.0.
    let nocal_cfg = WorldVaeTrainConfig {
        epochs: 1,
        calibrate_latent_scale: false,
        save_dir: Some(dir.join("nocal")),
        ..base_cfg.clone()
    };
    let mut tr_nocal = WorldVaeTrainer::new(nocal_cfg, train_raw.clone(), None).unwrap();
    let sum_nocal = tr_nocal.train().unwrap();
    assert_eq!(sum_nocal.latent_scale, 1.0);
    assert_eq!(
        inspect_world_vae_meta(dir.join("nocal/weights/vae_best.folo")).unwrap().vae.latent_scale,
        1.0
    );

    // 5. Calibration clamps extreme latent std values into [0.05, 20.0].
    let mut tr_clamp = WorldVaeTrainer::new(
        WorldVaeTrainConfig { use_ema: false, save_dir: None, ..base_cfg },
        train_raw,
        None,
    )
    .unwrap();
    {
        let _g = no_grad();
        let (_, w) =
            tr_clamp.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap();
        w.mul_scalar_assign(1e-4).unwrap();
    }
    assert_eq!(tr_clamp.calibrate_latent_scale().unwrap(), 20.0);
    {
        let _g = no_grad();
        let (_, w) =
            tr_clamp.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap();
        w.mul_scalar_assign(1e7).unwrap();
    }
    assert_eq!(tr_clamp.calibrate_latent_scale().unwrap(), 0.05);
}

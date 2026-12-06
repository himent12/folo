//! GPU benchmark for 256×256 latent-space interactive world rollout (`folo-world-n` + `WorldVae`
//! `downsample = 8, latent_channels = 8` → `32×32×8` latent, 1-step & 3-step Euler, 2-step Midpoint,
//! eager vs `ForwardPlans::run_many`, F32 & F16) plus 256×256 VAE reconstruction PSNR measurement.

use std::sync::Arc;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec,
    VaeLossConfig, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
    WorldVaeTrainConfig, WorldVaeTrainer,
};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

fn bench_mode(
    label: &str,
    upsample: VaeUpsample,
    dtype: DType,
    sample: SampleConfig,
    use_plans: bool,
    dev: Device,
    iters: usize,
) {
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8).with_upsample(upsample);
    let fcfg = WorldModelConfig::new(
        WorldScale::Nano,
        [256, 256],
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(8);

    let vae = WorldVae::new(vcfg, &mut Rng::seed(11)).unwrap();
    let flow = FlowWorldModel::new(fcfg, &mut Rng::seed(42)).unwrap();
    let mut model = LatentFlowWorldModel::new(flow, vae).unwrap();
    if dtype != DType::F32 {
        model.to_dtype(dtype).unwrap();
    }
    model.to_device(dev).unwrap();
    model.eval();

    let mut engine = RolloutEngine::new(model, sample, 123).unwrap();
    engine.set_plans_enabled(use_plans);

    let init_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    engine.reset_tensor(init_ctx, Some(123)).unwrap();

    let warmup = 4usize;
    for i in 0..warmup {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);

    let replays_before = engine.plan_replays();
    let t0 = Instant::now();
    for i in 0..iters {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = elapsed_ms / (iters as f64);
    let fps = 1000.0 / ms_per_step;
    let replays = engine.plan_replays() - replays_before;
    let refusal = engine.plan_refusal();

    println!(
        "{label:<44} | {ms_per_step:7.3} ms/step | {fps:7.1} FPS | replays={replays}/{iters}{}",
        refusal.map_or_else(String::new, |r| format!(" | refusal={r}"))
    );
}

fn synth_arena_256(episodes: usize, steps: usize, seed: u64) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [256, 256], fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let mut eps = Vec::with_capacity(episodes);
    let mut space = None;
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let sp = env.action_space();
        space = Some(sp.clone());
        let mut rng = folo_data::Rng::derive(&[seed, ep as u64]);
        let mut pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
        pol.reset();

        let init = env.reset(seed + ep as u64);
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        frames.push(init.frame);
        let mut info = init.info;
        for _ in 0..steps {
            let a = pol.act("arena", &sp, &info, &mut rng);
            let out = env.step(&a);
            actions.push(a.as_discrete().unwrap());
            frames.push(out.frame);
            info = out.info;
        }
        eps.push(InMemoryEpisode {
            id: format!("arena256_{ep:03}"),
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
        action_space: space.unwrap(),
        fps: 15.0,
        resolution: [256, 256],
        has_rewards: false,
        has_dones: false,
        episodes: eps,
    })
}

fn bench_vae_decode(upsample: VaeUpsample, dtype: DType, dev: Device, iters: usize) {
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8).with_upsample(upsample);
    let mut vae = WorldVae::new(vcfg, &mut Rng::seed(11)).unwrap();
    let params = vae.num_parameters();
    if dtype != DType::F32 {
        vae.to_dtype(dtype).unwrap();
    }
    vae.to_device(dev).unwrap();
    vae.eval();

    let mut z = Tensor::randn([1, 8, 32, 32], 0.0, 0.5, &mut Rng::seed(19));
    if dtype != DType::F32 {
        z = z.to_dtype(dtype).unwrap();
    }
    z = z.to_device(dev).unwrap();

    let _g = folo_core::no_grad();
    for _ in 0..4 {
        let _ = vae.decode(&z).unwrap();
    }
    sync(dev);

    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = vae.decode(&z).unwrap();
    }
    sync(dev);
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!(
        "WorldVae decode 256x256 ({upsample:?}, {dtype}, {params} params) | {ms:7.3} ms/decode | {:7.1} FPS",
        1000.0 / ms
    );
}

fn bench_vae_train_step(
    label: &str,
    upsample: VaeUpsample,
    loss: VaeLossConfig,
    amp: bool,
    dev: Device,
    iters: usize,
) {
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8).with_upsample(upsample);
    let mut vae = WorldVae::new(vcfg, &mut Rng::seed(42)).unwrap();
    vae.to_device(dev).unwrap();
    vae.train();

    let mut rng = Rng::seed(99);
    let frames =
        Tensor::randn([8, 3, 256, 256], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap().to_device(dev).unwrap();

    let run_one = |vae: &WorldVae, rng: &mut Rng| {
        let l = {
            let _amp = amp.then(folo_core::autocast);
            let (mu, logvar) = vae.encode_dist(&frames).unwrap();
            let z = vae.reparameterize(&mu, &logvar, rng).unwrap();
            let recon = vae.decode_unscaled(&z).unwrap();
            folo_world::VaeLoss::compute(&loss, &recon, &frames, &mu, &logvar).unwrap()
        };
        let _grads = l.total.backward().unwrap();
    };

    for _ in 0..2 {
        run_one(&vae, &mut rng);
    }
    sync(dev);

    let t0 = Instant::now();
    for _ in 0..iters {
        run_one(&vae, &mut rng);
    }
    sync(dev);
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("{label:<46} | {ms:7.2} ms/step (batch=8, 256x256)");
}

fn bench_vae_recon_psnr(dev: Device, f16_ok: bool) {
    let legacy_loss = VaeLossConfig {
        l1_weight: 1.0,
        mse_weight: 2.0,
        grad_weight: 0.5,
        ssim_weight: 0.0,
        laplacian_weight: 0.0,
        kl_weight: 1e-5,
        ..Default::default()
    };
    let sota_loss = VaeLossConfig {
        l1_weight: 1.0,
        mse_weight: 2.0,
        grad_weight: 0.5,
        ssim_weight: 0.25,
        laplacian_weight: 0.25,
        kl_weight: 1e-5,
        ..Default::default()
    };

    let step_iters = 8usize;
    bench_vae_train_step(
        "Nearest + legacy loss (F32)",
        VaeUpsample::Nearest,
        legacy_loss,
        false,
        dev,
        step_iters,
    );
    bench_vae_train_step(
        "Nearest + SOTA SSIM/Lap loss (F32)",
        VaeUpsample::Nearest,
        sota_loss.clone(),
        false,
        dev,
        step_iters,
    );
    bench_vae_train_step(
        "PixelShuffle + SOTA SSIM/Lap loss (F32)",
        VaeUpsample::PixelShuffle,
        sota_loss.clone(),
        false,
        dev,
        step_iters,
    );
    if f16_ok {
        bench_vae_train_step(
            "PixelShuffle + SOTA SSIM/Lap loss (AMP)",
            VaeUpsample::PixelShuffle,
            sota_loss.clone(),
            true,
            dev,
            step_iters,
        );
    }

    let train_ds: Arc<dyn folo_data::world::WorldDataset> = synth_arena_256(4, 16, 100);
    let val_ds: Arc<dyn folo_data::world::WorldDataset> = synth_arena_256(2, 12, 200);
    let cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8),
        loss: sota_loss.clone(),
        image_size: [256, 256],
        epochs: 16,
        batch_size: 8,
        lr0: 2e-3,
        lrf: 0.05,
        weight_decay: 1e-4,
        warmup_iters: 10,
        kl_warmup_epochs: 2,
        use_ema: true,
        amp: false,
        seed: 42,
        device: dev,
        eval_every: 4,
        eval_max_batches: 8,
        save_dir: None,
        ..WorldVaeTrainConfig::default()
    };
    let t0 = Instant::now();
    let mut trainer = WorldVaeTrainer::new(cfg, Arc::clone(&train_ds), Some(Arc::clone(&val_ds))).unwrap();
    let sum = trainer.train().unwrap();
    sync(dev);
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "256x256 WorldVae (d8c8, base=32, Nearest + SOTA loss, F32) 16-epoch train ({elapsed:.2}s): \
         loss {:.4} -> {:.4}, train PSNR {:.2} -> {:.2} dB, best val PSNR {:.2} dB (epoch {:?})",
        sum.initial_train_loss,
        sum.final_train_loss,
        sum.initial_train_psnr,
        sum.final_train_psnr,
        sum.best_val_psnr.unwrap_or(0.0),
        sum.best_epoch,
    );

    let ps_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(8, 8)
            .with_base_channels(32)
            .with_groups(8)
            .with_upsample(VaeUpsample::PixelShuffle),
        loss: sota_loss,
        image_size: [256, 256],
        epochs: 16,
        batch_size: 8,
        lr0: 2e-3,
        lrf: 0.05,
        weight_decay: 1e-4,
        warmup_iters: 10,
        kl_warmup_epochs: 2,
        use_ema: true,
        amp: f16_ok,
        seed: 42,
        device: dev,
        eval_every: 4,
        eval_max_batches: 8,
        save_dir: None,
        ..WorldVaeTrainConfig::default()
    };
    let t1 = Instant::now();
    let mut ps_trainer = WorldVaeTrainer::new(ps_cfg, train_ds, Some(val_ds)).unwrap();
    let ps_sum = ps_trainer.train().unwrap();
    sync(dev);
    let ps_elapsed = t1.elapsed().as_secs_f64();
    println!(
        "256x256 WorldVae (d8c8, base=32, PixelShuffle + SOTA loss, {}) 16-epoch train ({ps_elapsed:.2}s): \
         loss {:.4} -> {:.4}, train PSNR {:.2} -> {:.2} dB, best val PSNR {:.2} dB (epoch {:?})",
        if f16_ok { "AMP" } else { "F32" },
        ps_sum.initial_train_loss,
        ps_sum.final_train_loss,
        ps_sum.initial_train_psnr,
        ps_sum.final_train_psnr,
        ps_sum.best_val_psnr.unwrap_or(0.0),
        ps_sum.best_epoch,
    );
}

fn main() {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("no GPU adapter available: {e}");
            return;
        }
    };
    let dev = folo_gpu::init().expect("init folo-gpu");
    let sum = ctx.summary();

    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8);
    let fcfg = WorldModelConfig::new(
        WorldScale::Nano,
        [256, 256],
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(8);
    let vae_params = WorldVae::new(vcfg, &mut Rng::seed(0)).unwrap().num_parameters();
    let flow_params = FlowWorldModel::new(fcfg, &mut Rng::seed(0)).unwrap().num_parameters();

    println!(
        "=== Latent folo-world-n + WorldVae @ 256x256 -> 32x32x8 (context=4, flow={flow_params}, vae={vae_params}, total={} params) ===",
        flow_params + vae_params
    );
    println!("Adapter: {} ({}, shader_f16={})", sum.name, sum.backend, ctx.caps().shader_f16);
    println!("{:-<96}", "");

    let iters = 30usize;
    for (dtype_name, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        for (solver_name, solver, steps) in [
            ("1-step Euler", OdeSolver::Euler, 1),
            ("3-step Euler", OdeSolver::Euler, 3),
            ("2-step Midpoint", OdeSolver::Midpoint, 2),
        ] {
            let sample = SampleConfig::new(solver, steps);
            bench_mode(
                &format!("{dtype_name} {solver_name} (eager)"),
                VaeUpsample::Nearest,
                dtype,
                sample,
                false,
                dev,
                iters,
            );
            bench_mode(
                &format!("{dtype_name} {solver_name} (ForwardPlans)"),
                VaeUpsample::Nearest,
                dtype,
                sample,
                true,
                dev,
                iters,
            );
        }
        bench_mode(
            &format!("{dtype_name} 1-step Euler PixelShuffle (ForwardPlans)"),
            VaeUpsample::PixelShuffle,
            dtype,
            SampleConfig::new(OdeSolver::Euler, 1),
            true,
            dev,
            iters,
        );
    }

    println!("{:-<96}", "");
    for &dt in &[DType::F32, DType::F16] {
        if dt == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        bench_vae_decode(VaeUpsample::Nearest, dt, dev, iters);
        bench_vae_decode(VaeUpsample::PixelShuffle, dt, dev, iters);
    }

    println!("{:-<96}", "");
    bench_vae_recon_psnr(dev, ctx.caps().shader_f16);
}

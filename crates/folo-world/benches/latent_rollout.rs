//! GPU benchmark for 256×256 latent-space interactive world rollout (`folo-world-n` + `WorldVae`
//! `downsample = 8, latent_channels = 8` → `32×32×8` latent, 1-step & 3-step Euler, 2-step Midpoint,
//! eager vs `ForwardPlans::run_many`, F32 & F16) plus 256×256 VAE reconstruction PSNR measurement.

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{
    GpuBenchEnv, bench_single_rollout, build_latent_flow, d8c8_vae_cfg, nano_latent_cfg, prep_eval, sync,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Split;
use folo_data::world::{
    EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind, ScriptedPolicy,
    WorldDataset, create_env,
};
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{
    FlowWorldModel, OdeSolver, SampleConfig, SpatialCodec, VaeLossConfig, WorldVae, WorldVaeTrainConfig,
    WorldVaeTrainer,
};

fn synth_arena_256(episodes: usize, steps: usize, seed: u64) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [256, 256], fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let (mut eps, mut space) = (Vec::with_capacity(episodes), None);
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let sp = env.action_space();
        space = Some(sp.clone());
        let (mut rng, mut pol) = (
            folo_data::Rng::derive(&[seed, ep as u64]),
            ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 }),
        );
        pol.reset();
        let init = env.reset(seed + ep as u64);
        let (mut frames, mut actions, mut info) = (vec![init.frame], Vec::with_capacity(steps), init.info);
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
    let vae = prep_eval(WorldVae::new(d8c8_vae_cfg(upsample), &mut Rng::seed(11)).unwrap(), dtype, dev);
    let mut z = Tensor::randn([1, 8, 32, 32], 0.0, 0.5, &mut Rng::seed(19));
    if dtype != DType::F32 {
        z = z.to_dtype(dtype).unwrap();
    }
    let z = z.to_device(dev).unwrap();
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
        "WorldVae decode 256x256 ({upsample:?}, {dtype}, {} params) | {ms:7.3} ms/decode | {:7.1} FPS",
        vae.num_parameters(),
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
    let mut vae = WorldVae::new(d8c8_vae_cfg(upsample), &mut Rng::seed(42)).unwrap();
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
        let _ = l.total.backward().unwrap();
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
    println!(
        "{label:<46} | {:7.2} ms/step (batch=8, 256x256)",
        t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
    );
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
    let sota_loss = VaeLossConfig { ssim_weight: 0.25, laplacian_weight: 0.25, ..legacy_loss.clone() };
    bench_vae_train_step("Nearest + legacy loss (F32)", VaeUpsample::Nearest, legacy_loss, false, dev, 8);
    bench_vae_train_step(
        "Nearest + SOTA SSIM/Lap loss (F32)",
        VaeUpsample::Nearest,
        sota_loss.clone(),
        false,
        dev,
        8,
    );
    bench_vae_train_step(
        "PixelShuffle + SOTA SSIM/Lap loss (F32)",
        VaeUpsample::PixelShuffle,
        sota_loss.clone(),
        false,
        dev,
        8,
    );
    if f16_ok {
        bench_vae_train_step(
            "PixelShuffle + SOTA SSIM/Lap loss (AMP)",
            VaeUpsample::PixelShuffle,
            sota_loss.clone(),
            true,
            dev,
            8,
        );
    }

    let train_ds: Arc<dyn WorldDataset> = synth_arena_256(4, 16, 100);
    let val_ds: Arc<dyn WorldDataset> = synth_arena_256(2, 12, 200);
    for (upsample, amp, tag) in [
        (VaeUpsample::Nearest, false, "Nearest + SOTA loss, F32"),
        (
            VaeUpsample::PixelShuffle,
            f16_ok,
            if f16_ok { "PixelShuffle + SOTA loss, AMP" } else { "PixelShuffle + SOTA loss, F32" },
        ),
    ] {
        let cfg = WorldVaeTrainConfig {
            vae: d8c8_vae_cfg(upsample),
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
            amp,
            seed: 42,
            device: dev,
            eval_every: 4,
            eval_max_batches: 8,
            save_dir: None,
            ..WorldVaeTrainConfig::default()
        };
        let t0 = Instant::now();
        let sum = WorldVaeTrainer::new(cfg, Arc::clone(&train_ds), Some(Arc::clone(&val_ds)))
            .unwrap()
            .train()
            .unwrap();
        sync(dev);
        println!(
            "256x256 WorldVae (d8c8, base=32, {tag}) 16-epoch train ({:.2}s): loss {:.4} -> {:.4}, train PSNR {:.2} -> {:.2} dB, best val PSNR {:.2} dB (epoch {:?})",
            t0.elapsed().as_secs_f64(),
            sum.initial_train_loss,
            sum.final_train_loss,
            sum.initial_train_psnr,
            sum.final_train_psnr,
            sum.best_val_psnr.unwrap_or(0.0),
            sum.best_epoch,
        );
    }
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    let vae_p =
        WorldVae::new(d8c8_vae_cfg(VaeUpsample::Nearest), &mut Rng::seed(0)).unwrap().num_parameters();
    let flow_p = FlowWorldModel::new(nano_latent_cfg(9, false), &mut Rng::seed(0)).unwrap().num_parameters();
    println!(
        "=== Latent folo-world-n + WorldVae @ 256x256 -> 32x32x8 (context=4, flow={flow_p}, vae={vae_p}, total={} params) ===",
        flow_p + vae_p
    );
    env.print_adapter();
    println!("{:-<96}", "");

    let (iters, init_ctx) = (30usize, Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7)));
    let modes = [
        ("1-step Euler", OdeSolver::Euler, 1),
        ("3-step Euler", OdeSolver::Euler, 3),
        ("2-step Midpoint", OdeSolver::Midpoint, 2),
    ];
    for (dt_name, dtype) in env.dtypes() {
        for (sname, solver, steps) in modes {
            for (tag, plans) in [("eager", false), ("ForwardPlans", true)] {
                bench_single_rollout(
                    &format!("{dt_name} {sname} ({tag})"),
                    build_latent_flow(9, false, VaeUpsample::Nearest, dtype, env.dev),
                    init_ctx.clone(),
                    SampleConfig::new(solver, steps),
                    plans,
                    env.dev,
                    iters,
                );
            }
        }
        bench_single_rollout(
            &format!("{dt_name} 1-step Euler PixelShuffle (ForwardPlans)"),
            build_latent_flow(9, false, VaeUpsample::PixelShuffle, dtype, env.dev),
            init_ctx.clone(),
            SampleConfig::new(OdeSolver::Euler, 1),
            true,
            env.dev,
            iters,
        );
    }

    println!("{:-<96}", "");
    for (_, dtype) in env.dtypes() {
        bench_vae_decode(VaeUpsample::Nearest, dtype, env.dev, iters);
        bench_vae_decode(VaeUpsample::PixelShuffle, dtype, env.dev, iters);
    }
    println!("{:-<96}", "");
    bench_vae_recon_psnr(env.dev, env.f16_ok);
}

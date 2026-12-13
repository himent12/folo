#![allow(dead_code)]

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{
    BatchedRolloutEngine, FlowWorldModel, LatentFlowWorldModel, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
};

pub struct GpuBenchEnv {
    pub dev: Device,
    pub f16_ok: bool,
    pub name: String,
    pub backend: String,
}

impl GpuBenchEnv {
    pub fn init() -> Option<Self> {
        let ctx = match folo_gpu::GpuContext::shared() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("no GPU adapter available: {e}");
                return None;
            }
        };
        let dev = folo_gpu::init().expect("init folo-gpu");
        let sum = ctx.summary();
        Some(Self {
            dev,
            f16_ok: ctx.caps().shader_f16,
            name: sum.name.clone(),
            backend: sum.backend.clone(),
        })
    }

    pub fn print_adapter(&self) {
        println!("Adapter: {} ({}, shader_f16={})", self.name, self.backend, self.f16_ok);
    }

    pub fn dtypes(&self) -> Vec<(&'static str, DType)> {
        if self.f16_ok { vec![("F32", DType::F32), ("F16", DType::F16)] } else { vec![("F32", DType::F32)] }
    }
}

pub fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

pub fn prep_eval<M: Module>(mut m: M, dtype: DType, dev: Device) -> M {
    if dtype != DType::F32 {
        m.to_dtype(dtype).unwrap();
    }
    m.to_device(dev).unwrap();
    m.eval();
    m
}

pub fn nano_pixel_cfg(num_actions: usize, reward_done: bool, mem: usize) -> WorldModelConfig {
    WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions })
        .with_reward_done(reward_done)
        .with_memory_channels(mem)
}

pub fn nano_latent_cfg(num_actions: usize, reward_done: bool) -> WorldModelConfig {
    WorldModelConfig::new(WorldScale::Nano, [256, 256], 4, WorldActionConfig::Discrete { num_actions })
        .with_latent_channels(8)
        .with_reward_done(reward_done)
}

pub fn d8c8_vae_cfg(upsample: VaeUpsample) -> WorldVaeConfig {
    WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8).with_upsample(upsample)
}

pub fn build_pixel_flow(
    num_actions: usize,
    reward_done: bool,
    mem: usize,
    dtype: DType,
    dev: Device,
) -> FlowWorldModel {
    prep_eval(
        FlowWorldModel::new(nano_pixel_cfg(num_actions, reward_done, mem), &mut Rng::seed(42)).unwrap(),
        dtype,
        dev,
    )
}

pub fn build_latent_flow(
    num_actions: usize,
    reward_done: bool,
    upsample: VaeUpsample,
    dtype: DType,
    dev: Device,
) -> LatentFlowWorldModel {
    let flow = FlowWorldModel::new(nano_latent_cfg(num_actions, reward_done), &mut Rng::seed(42)).unwrap();
    let vae = WorldVae::new(d8c8_vae_cfg(upsample), &mut Rng::seed(11)).unwrap();
    prep_eval(LatentFlowWorldModel::new(flow, vae).unwrap(), dtype, dev)
}

pub fn fmt_refusal(r: Option<String>) -> String {
    r.map_or_else(String::new, |s| format!(" | refusal={s}"))
}

pub fn bench_single_rollout<W: WorldModel>(
    label: &str,
    model: W,
    init_ctx: Tensor,
    sample: SampleConfig,
    use_plans: bool,
    dev: Device,
    iters: usize,
) {
    let mut engine = RolloutEngine::new(model, sample, 123).unwrap();
    engine.set_plans_enabled(use_plans);
    engine.reset_tensor(init_ctx, Some(123)).unwrap();
    for i in 0..4 {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let rep0 = engine.plan_replays();
    let t0 = Instant::now();
    for i in 0..iters {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!(
        "{label:<44} | {ms:7.3} ms/step | {:7.1} FPS | replays={}/{iters}{}",
        1000.0 / ms,
        engine.plan_replays() - rep0,
        fmt_refusal(engine.plan_refusal())
    );
}

pub fn time_seq_batch<W: WorldModel>(
    model: W,
    init_ctx: Tensor,
    sample: SampleConfig,
    batch: usize,
    dev: Device,
    iters: usize,
) -> (f64, u64) {
    let mut eng = RolloutEngine::new(model, sample, 123).unwrap();
    eng.reset_tensor(init_ctx, Some(123)).unwrap();
    for i in 0..4 {
        let _ = eng.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let rep0 = eng.plan_replays();
    let t0 = Instant::now();
    for s in 0..iters {
        for b in 0..batch {
            let _ = eng.step(&Action::Discrete(((s + b) % 9) as u32)).unwrap();
        }
    }
    sync(dev);
    (t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64), eng.plan_replays() - rep0)
}

pub fn time_batched_steps<W: WorldModel>(
    eng: &mut BatchedRolloutEngine<W>,
    actions: &[Action],
    latents_only: bool,
    dev: Device,
    iters: usize,
) -> (f64, u64, Option<String>) {
    let run = |e: &mut BatchedRolloutEngine<W>| {
        if latents_only {
            let _ = e.step_batch_latents(actions).unwrap();
        } else {
            let _ = e.step_batch(actions).unwrap();
        }
    };
    for _ in 0..4 {
        run(eng);
    }
    sync(dev);
    let rep0 = eng.plan_replays();
    let t0 = Instant::now();
    for _ in 0..iters {
        run(eng);
    }
    sync(dev);
    (t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64), eng.plan_replays() - rep0, eng.plan_refusal())
}

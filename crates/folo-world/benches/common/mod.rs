#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_nn::{Module, io::FoloFile};
use folo_world::vae::VaeUpsample;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, FlowWorldModel, LatentFlowWorldModel,
    RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldVae,
    WorldVaeConfig,
};

pub struct GpuBenchEnv {
    pub dev: Device,
    pub f16_ok: bool,
    pub name: String,
    pub backend: String,
}

impl GpuBenchEnv {
    pub fn init() -> Option<Self> {
        let ctx =
            folo_gpu::GpuContext::shared().map_err(|e| eprintln!("no GPU adapter available: {e}")).ok()?;
        let sum = ctx.summary();
        Some(Self {
            dev: folo_gpu::init().expect("init folo-gpu"),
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

pub fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n % 2 == 1 { vals[n / 2] } else { 0.5 * (vals[n / 2 - 1] + vals[n / 2]) }
}

pub fn to_cpu_f32(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
}

pub fn perturb_named(m: &dyn Module, patterns: &[&str], std: f32, rng: &mut Rng) {
    let _ng = no_grad();
    for (name, p) in m.named_parameters() {
        if patterns.iter().any(|s| name.contains(s)) {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, std, rng)).unwrap();
        }
    }
}

pub fn clone_eval_flow(model: &FlowWorldModel, seed: u64, dev: Option<Device>) -> FlowWorldModel {
    let out = model.clone_structure(seed).unwrap();
    {
        let _ng = no_grad();
        for (d, s) in out.named_tensors().iter().zip(model.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    if let Some(d) = dev { prep_eval(out, DType::F32, d) } else { out }
}

pub fn load_dit_weights(path: impl AsRef<Path>, rng: &mut Rng) -> DiTWorldModel {
    #[derive(serde::Deserialize)]
    struct Config {
        dit: DiTWorldConfig,
    }
    let file = FoloFile::open(path).unwrap();
    let cfg: Config = file.as_custom_metadata().unwrap().parse_config().unwrap();
    let model = DiTWorldModel::new(cfg.dit, rng).unwrap();
    file.load_for_inference(&model).unwrap();
    model
}

pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

pub fn fnv_bits(hash: &mut u64, bits: impl IntoIterator<Item = u32>) {
    for b in bits {
        *hash = (*hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

pub fn fnv_f32s(hash: &mut u64, vals: impl IntoIterator<Item = f32>, check_finite: bool) {
    fnv_bits(
        hash,
        vals.into_iter().map(|v| {
            if check_finite {
                assert!(v.is_finite());
            }
            v.to_bits()
        }),
    );
}

pub fn fnv_module(hash: &mut u64, m: &dyn Module) {
    m.named_tensors().iter().for_each(|nt| fnv_f32s(hash, to_cpu_f32(&nt.tensor), false));
}

pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    to_cpu_f32(a).into_iter().zip(to_cpu_f32(b)).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn init_ctx(c: usize, h: usize, w: usize) -> Tensor {
    Tensor::randn([1, c, h, w], 0.0, 0.5, &mut Rng::seed(7))
}

pub fn hash_rollout_step<W: WorldModel>(
    hash: &mut u64,
    out: folo_world::RolloutStep,
    engine: &RolloutEngine<W>,
    mut on_frame: impl FnMut(&[f32]),
) {
    let ts = [
        Some(out.frame),
        Some(out.raw_latent),
        out.reward_tensor,
        out.done_logits,
        engine.state().memory.clone(),
    ];
    for (kind, t) in ts.into_iter().enumerate() {
        let Some(t) = t else { continue };
        let vals = to_cpu_f32(&t);
        if kind == 0 {
            on_frame(&vals);
        }
        fnv_f32s(hash, vals, true);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn synth_arena_dataset(
    split: Split,
    size: u32,
    fps: f32,
    episodes: usize,
    steps: usize,
    base_seed: u64,
    with_rd: bool,
    policy_kind: PolicyKind,
) -> Arc<InMemoryWorldDataset> {
    let mut env = create_env(
        "arena",
        EnvConfig { resolution: [size, size], fps, max_steps: steps as u32 + 4, continuous: Some(false) },
    )
    .unwrap();
    let space = env.action_space();
    let mut policy = ScriptedPolicy::new(policy_kind);
    let mut rng = folo_data::Rng::new(base_seed ^ 0xA1E4);
    let eps = (0..episodes)
        .map(|ep| {
            let init = env.reset(base_seed + ep as u64 * if with_rd { 97 } else { 1 });
            let (mut frames, mut actions, mut info) =
                (vec![init.frame], Vec::with_capacity(steps), init.info);
            let (mut rewards, mut dones) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
            policy.reset();
            for _ in 0..steps {
                let act = policy.act("arena", &space, &info, &mut rng);
                let tr = env.step(&act);
                actions.push(act.as_discrete().unwrap());
                if with_rd {
                    rewards.push(tr.reward);
                    dones.push(tr.done);
                }
                frames.push(tr.frame);
                info = tr.info;
            }
            InMemoryEpisode {
                id: format!("arena_{ep:03}"),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: actions,
                    actions_continuous: Vec::new(),
                    rewards: with_rd.then_some(rewards),
                    dones: with_rd.then_some(dones),
                },
                meta_json: None,
            }
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split,
        action_space: space,
        fps,
        resolution: [size, size],
        has_rewards: with_rd,
        has_dones: with_rd,
        episodes: eps,
    })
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

#[allow(clippy::too_many_arguments)]
pub fn bench_single_rounds<W: WorldModel>(
    label: &str,
    col_w: usize,
    model: W,
    init_ctx: Tensor,
    sample: SampleConfig,
    use_plans: bool,
    dev: Device,
    rounds: usize,
    iters: usize,
) {
    let mut engine = RolloutEngine::new(model, sample, 123).unwrap();
    engine.set_plans_enabled(use_plans);
    engine.reset_tensor(init_ctx, Some(123)).unwrap();
    let step_n = |eng: &mut RolloutEngine<W>, off: usize, n: usize| {
        for i in 0..n {
            let _ = eng.step(&Action::Discrete(((off + i) % 9) as u32)).unwrap();
        }
    };
    step_n(&mut engine, 0, 4);
    sync(dev);
    let rep0 = engine.plan_replays();
    let mut round_ms: Vec<f64> = (0..rounds)
        .map(|r| {
            let t0 = Instant::now();
            step_n(&mut engine, r * iters, iters);
            sync(dev);
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        })
        .collect();
    let ms = median_f64(&mut round_ms);
    println!(
        "{label:<col_w$} | {ms:7.3} ms/step | {:7.1} FPS | replays={}/{}{}",
        1000.0 / ms,
        engine.plan_replays() - rep0,
        rounds * iters,
        fmt_refusal(engine.plan_refusal())
    );
}

pub fn bench_single_modes<W: WorldModel>(
    dt_name: &str,
    modes: &[(&str, folo_world::OdeSolver, usize)],
    init_ctx: &Tensor,
    dev: Device,
    iters: usize,
    mut build: impl FnMut() -> W,
) {
    for &(sname, solver, steps) in modes {
        for (tag, plans) in [("eager", false), ("ForwardPlans", true)] {
            bench_single_rollout(
                &format!("{dt_name} {sname} ({tag})"),
                build(),
                init_ctx.clone(),
                SampleConfig::new(solver, steps),
                plans,
                dev,
                iters,
            );
        }
    }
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
    bench_single_rounds(label, 44, model, init_ctx, sample, use_plans, dev, 1, iters);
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
    let rep0 = {
        for i in 0..4 {
            let _ = eng.step(&Action::Discrete((i % 9) as u32)).unwrap();
        }
        sync(dev);
        eng.plan_replays()
    };
    let ms = time_ms(dev, 0, iters, |s| {
        for b in 0..batch {
            let _ = eng.step(&Action::Discrete(((s + b) % 9) as u32)).unwrap();
        }
    });
    (ms, eng.plan_replays() - rep0)
}

pub fn time_batched_rounds<W: WorldModel>(
    eng: &mut BatchedRolloutEngine<W>,
    actions: &[Action],
    latents_only: bool,
    dev: Device,
    rounds: usize,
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
    let mut round_ms: Vec<f64> = (0..rounds).map(|_| time_ms(dev, 0, iters, |_| run(eng))).collect();
    (median_f64(&mut round_ms), eng.plan_replays() - rep0, eng.plan_refusal())
}

pub fn env_flag(key: &str) -> bool {
    std::env::var_os(key).is_some()
}

pub fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T
where
    T::Err: std::fmt::Debug,
{
    std::env::var(key).map_or(default, |s| s.parse().unwrap())
}

pub fn trace_ops<T>(dev: Device, f: impl FnOnce() -> T) -> (T, usize) {
    let ctx = folo_gpu::context_for(dev).unwrap();
    ctx.trace_begin();
    let out = f();
    (out, ctx.trace_end().len())
}

pub fn discrete_actions(n: usize, num_actions: usize) -> Vec<Action> {
    (0..n).map(|i| Action::Discrete((i % num_actions) as u32)).collect()
}

pub fn time_ms(dev: Device, warmup: usize, iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..warmup {
        f(i);
    }
    sync(dev);
    let t0 = Instant::now();
    for i in 0..iters {
        f(i);
    }
    sync(dev);
    t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
}

pub fn alternating_timed(rounds: usize, mut run: impl FnMut(usize, usize) -> f64) -> [Vec<f64>; 2] {
    let mut vals = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
    for r in 0..rounds {
        for i in [r % 2, 1 - r % 2] {
            vals[i].push(run(r, i));
        }
    }
    vals
}

pub fn alternating_rounds(
    dev: Device,
    rounds: usize,
    iters: usize,
    scale: f64,
    mut run: impl FnMut(usize, usize),
) -> [Vec<f64>; 2] {
    sync(dev);
    alternating_timed(rounds, |r, i| {
        let start = Instant::now();
        for j in 0..iters {
            run(i, r * iters + j);
        }
        sync(dev);
        start.elapsed().as_secs_f64() * scale / iters as f64
    })
}

pub fn dit_cfg(
    scale: DiTScale,
    size: [u32; 2],
    patch: usize,
    latent_ch: Option<usize>,
    rd: bool,
) -> DiTWorldConfig {
    let c = DiTWorldConfig::from_scale(scale, size, 4, WorldActionConfig::Discrete { num_actions: 9 })
        .with_patch_size(patch)
        .with_reward_done(rd);
    latent_ch.map_or(c.clone(), |ch| c.with_latent_channels(ch))
}

pub fn time_batched_steps<W: WorldModel>(
    eng: &mut BatchedRolloutEngine<W>,
    actions: &[Action],
    latents_only: bool,
    dev: Device,
    iters: usize,
) -> (f64, u64, Option<String>) {
    time_batched_rounds(eng, actions, latents_only, dev, 1, iters)
}

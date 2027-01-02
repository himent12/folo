#![allow(dead_code)]

use std::sync::Arc;
use std::time::Instant;

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{
    Action, ActionSpace, EnvConfig, WorldDataset, WorldSynthConfig, create_env, env_entity_classes,
    open_world, write_world_synth,
};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::WorldActionConfig;

pub fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().expect("GPU sync");
    }
}

/// GPU work and peak memory since [`WorkMeter::start`]. Reports nothing on the CPU.
pub struct WorkMeter(Option<(folo_gpu::GpuContext, folo_gpu::WorkStats)>);

impl WorkMeter {
    pub fn start(dev: Device) -> Self {
        sync(dev);
        Self(folo_gpu::context_for(dev).map(|ctx| {
            ctx.reset_peak_memory();
            let _ = ctx.profile_take();
            let stats = ctx.work_stats();
            (ctx, stats)
        }))
    }

    /// Waits, submissions and dispatches per call, with the peak of the memory lent out by the pool.
    /// `FOLO_GPU_PROFILE=1` also prints the slowest kernels to standard error.
    pub fn report(self, calls: u64) -> String {
        let Some((ctx, b)) = self.0 else { return String::new() };
        let a = ctx.work_stats();
        let per = |n: u64| n as f64 / calls.max(1) as f64;
        let rows = ctx.profile_take();
        if !rows.is_empty() {
            let total: f64 = rows.iter().map(|r| r.ms).sum();
            eprintln!("  GPU {:.3} ms per call in {} kernels", total / calls.max(1) as f64, rows.len());
        }
        for r in rows.iter().take(30) {
            eprintln!("  {:8.3} ms x{:<6.1} {}", r.ms / calls.max(1) as f64, per(r.count), r.label);
        }
        format!(
            " waits={:.1} submits={:.1} dispatches={:.0} peak={:.1}MiB",
            per(a.spin_waits + a.blocked_waits - b.spin_waits - b.blocked_waits),
            per(a.submissions - b.submissions),
            per(a.dispatches - b.dispatches),
            ctx.take_peak_memory().peak_live_bytes as f64 / (1 << 20) as f64
        )
    }
}

/// FNV-style hash of raw bits. Equal hashes mean two revisions computed bit-identical results.
pub fn mix(hash: &mut u64, bits: u64) {
    *hash = (*hash ^ bits).wrapping_mul(0x100_0000_01b3);
}

/// [`mix`] over every named tensor of `module`.
pub fn module_hash(module: &dyn Module) -> u64 {
    let mut hash = 0;
    for t in module.named_tensors() {
        to_f32_vec(&t.tensor).into_iter().for_each(|v| mix(&mut hash, u64::from(v.to_bits())));
    }
    hash
}

pub fn measure_ms(dev: Device, warmup: usize, iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..warmup {
        f(i);
    }
    sync(dev);
    let t0 = Instant::now();
    for i in 0..iters {
        f(warmup + i);
    }
    sync(dev);
    t0.elapsed().as_secs_f64() * 1000.0 / (iters.max(1) as f64)
}

pub fn measure_replays<T>(
    dev: Device,
    warmup: usize,
    iters: usize,
    state: &mut T,
    replays: impl Fn(&T) -> u64,
    mut step: impl FnMut(&mut T, usize),
) -> (f64, u64) {
    for i in 0..warmup {
        step(state, i);
    }
    let r0 = replays(state);
    let ms = measure_ms(dev, 0, iters, |i| step(state, warmup + i));
    (ms, replays(state) - r0)
}

pub fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Alternate the first measurement of each pair to balance ordering effects.
pub fn paired_medians(pairs: usize, mut run: impl FnMut(bool) -> f64) -> (f64, f64) {
    let mut base = Vec::with_capacity(pairs);
    let mut cand = Vec::with_capacity(pairs);
    for i in 0..pairs {
        if i % 2 == 0 {
            base.push(run(false));
            cand.push(run(true));
        } else {
            cand.push(run(true));
            base.push(run(false));
        }
    }
    (median_ms(&mut base), median_ms(&mut cand))
}

pub fn place_eval<M: Module>(mut m: M, dtype: DType, dev: Device) -> M {
    if dtype != DType::F32 {
        m.to_dtype(dtype).expect("to_dtype");
    }
    if !dev.is_cpu() {
        m.to_device(dev).expect("to_device");
    }
    m.eval();
    m
}

pub fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

pub fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    to_f32_vec(a).into_iter().zip(to_f32_vec(b)).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

pub fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

pub fn continuous_space(names: &[&str]) -> ActionSpace {
    ActionSpace::Continuous {
        dim: names.len(),
        low: vec![-1.0; names.len()],
        high: vec![1.0; names.len()],
        names: names.iter().map(|s| (*s).to_string()).collect(),
    }
}

pub fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

pub fn perturb_params(m: &dyn Module, std: f32, rng: &mut Rng, mut pred: impl FnMut(&str) -> bool) {
    let _ng = no_grad();
    for (name, p) in m.named_parameters() {
        if pred(&name) {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, std, rng)).unwrap();
        }
    }
}

pub fn arena_objectives(object_aware: bool, target_hazard: Option<(&str, &str)>) -> Vec<OmniPlanObjective> {
    let mut out = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    if object_aware {
        let c = arena_classes();
        let (target, hazard) = target_hazard.unwrap_or((c[1].as_str(), c[2].as_str()));
        out.push(OmniPlanObjective::Approach {
            actor_class: c[0].clone(),
            target_class: target.to_owned(),
            weight: 0.5,
        });
        out.push(OmniPlanObjective::Avoid {
            actor_class: c[0].clone(),
            hazard_class: hazard.to_owned(),
            min_dist_norm: 0.2,
            penalty: 1.0,
        });
    }
    out
}

pub fn gpu_dtypes(dev: Device) -> Vec<(&'static str, DType)> {
    if folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16) {
        vec![("F32", DType::F32), ("F16", DType::F16)]
    } else {
        vec![("F32", DType::F32)]
    }
}

pub fn default_nms() -> NmsConfig {
    NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() }
}

pub fn opt_refusal(label: &str, r: Option<String>) -> String {
    r.map_or_else(String::new, |s| format!(" | {label}={s}"))
}

pub fn zero_action(cfg: &WorldActionConfig) -> Action {
    match *cfg {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; dim]),
    }
}

pub fn make_arena_frames(size: u32, count: usize) -> Vec<Image> {
    let env_cfg = EnvConfig {
        resolution: [size, size],
        fps: 15.0,
        max_steps: (count + 8) as u32,
        continuous: Some(false),
    };
    let mut env = create_env("arena", env_cfg).expect("create arena");
    let mut frames = Vec::with_capacity(count);
    frames.push(env.reset(42).frame);
    for i in 1..count {
        frames.push(env.step(&Action::Discrete((i % 9) as u32)).frame);
    }
    frames
}

pub fn make_synth_arena(
    dir: &TestDir,
    size: u32,
    episodes: usize,
    val_fraction: f32,
    max_steps: u32,
    seed: u64,
) -> (Arc<dyn WorldDataset>, Option<Arc<dyn WorldDataset>>) {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction,
        resolution: [size, size],
        max_steps,
        seed,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir.path()).expect("write_world_synth");
    let loaded = open_world(dir.path()).expect("open_world");
    let val = (!loaded.val.is_empty()).then(|| Arc::new(loaded.val) as Arc<dyn WorldDataset>);
    (Arc::new(loaded.train), val)
}

#[allow(clippy::too_many_arguments)]
pub fn make_arena_omni(
    scale: OmniScale,
    size: usize,
    context_len: usize,
    num_actions: usize,
    memory_channels: usize,
    iou_head: bool,
    seed: u64,
) -> FoloOmniModel {
    let classes = arena_classes();
    let cfg = OmniModelConfig::new(
        scale,
        [size, size],
        classes.len(),
        context_len,
        WorldActionConfig::Discrete { num_actions },
    )
    .with_class_names(classes)
    .with_memory_channels(memory_channels)
    .with_reward_done(true)
    .with_iou_head(iou_head)
    .with_predictive_fusion(true);
    FoloOmniModel::new(cfg, &mut Rng::seed(seed)).expect("FoloOmniModel::new")
}

/// Parse `--cpu` / `--tensor-cores` and return `(Device, dtypes)`.
pub fn init_bench_device(
    args: &[String],
    title: Option<&str>,
    prefer_single_f16: bool,
) -> (Device, Vec<(&'static str, DType)>) {
    let force_cpu = args.iter().any(|a| a == "--cpu");
    if args.iter().any(|a| a == "--tensor-cores") && !force_cpu {
        println!("Requested tensor cores (coop_f16): accepted={}", folo_gpu::request_tensor_cores());
    }
    if force_cpu {
        if let Some(t) = title {
            println!("=== {t} (CPU mode) ===");
        }
        return (Device::Cpu, vec![("F32", DType::F32)]);
    }
    if let Ok(ctx) = folo_gpu::GpuContext::shared() {
        let dev = folo_gpu::init().expect("init folo-gpu");
        let sum = ctx.summary();
        if let Some(t) = title {
            println!("=== {t} (GPU mode) ===");
        }
        println!(
            "Adapter: {} ({}, shader_f16={}, tensor_cores={})",
            sum.name,
            sum.backend,
            ctx.caps().shader_f16,
            ctx.tensor_cores_status(),
        );
        let dtypes = if prefer_single_f16 {
            vec![if ctx.caps().shader_f16 { ("F16", DType::F16) } else { ("F32", DType::F32) }]
        } else {
            gpu_dtypes(dev)
        };
        (dev, dtypes)
    } else {
        eprintln!("No GPU adapter available; falling back to CPU (F32).");
        (Device::Cpu, vec![("F32", DType::F32)])
    }
}

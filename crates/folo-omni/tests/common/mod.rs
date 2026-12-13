//! Shared test fixtures, assertions, and GPU helpers for `folo-omni` integration tests.
#![allow(dead_code)]

use std::sync::{Arc, Mutex, MutexGuard};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{
    ActionSpace, WorldDataset, WorldSynthConfig, env_entity_classes, open_world, write_world_synth,
};
use folo_nn::{Module, NamedTensor};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, SampleConfig, SymlogTwoHot, WorldActionConfig, WorldVae, WorldVaeConfig};

use folo_omni::{
    FoloOmniModel, FuturePyramid, LatentOmniModel, OmniActorCriticConfig, OmniError, OmniModelConfig,
    OmniScale,
};

/// Serialize GPU tests that assert exact `ForwardPlans` replay counts against the process-global
/// `GpuContext` plan store (`MAX_PLANS = 8`, single active recorder).
pub fn gpu_plan_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn gpu() -> Option<Device> {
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

pub fn private_gpu(ord: usize) -> Option<(Device, folo_gpu::GpuContext)> {
    let ctx = match folo_gpu::GpuContext::with_options(&folo_gpu::GpuOptions::from_env()) {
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
    let dev = Device::Gpu(ord);
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, ctx))
}

pub fn to_cpu_f32(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = to_cpu_f32(got);
    let w = to_cpu_f32(want);
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

pub fn assert_bits_eq(a: &Tensor, b: &Tensor, label: &str) {
    assert_eq!(a.dims(), b.dims(), "{label}: shape mismatch");
    let av = to_cpu_f32(a);
    let bv = to_cpu_f32(b);
    for (i, (x, y)) in av.iter().zip(&bv).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: {x} != {y} (not bit-identical)");
    }
}

pub fn assert_named_tensors_close(a: &[NamedTensor], b: &[NamedTensor], atol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: tensor count mismatch");
    for (ta, tb) in a.iter().zip(b) {
        assert_eq!(ta.name, tb.name, "{label}: tensor name mismatch");
        let diff = max_abs_diff(&to_cpu_f32(&ta.tensor), &to_cpu_f32(&tb.tensor));
        assert!(diff < atol, "{label} `{}` drifted by {diff} (atol={atol})", ta.name);
    }
}

pub fn assert_grads_close(
    m_a: &dyn Module,
    g_a: &Grads,
    m_b: &dyn Module,
    g_b: &Grads,
    atol: f32,
    rtol: f32,
    label: &str,
) {
    for ((name, pa), (_, pb)) in m_a.named_parameters().into_iter().zip(m_b.named_parameters()) {
        match (g_a.get(&pa), g_b.get(&pb)) {
            (Some(ga), Some(gb)) => assert_close(ga, gb, atol, rtol, &format!("{label} grad `{name}`")),
            (None, None) => {}
            (a, b) => {
                panic!("{label}: grad presence mismatch on `{name}`: a={}, b={}", a.is_some(), b.is_some())
            }
        }
    }
}

pub fn sq_mean_sum(tensors: &[&Tensor]) -> Tensor {
    tensors
        .iter()
        .map(|t| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
        .reduce(|acc, x| acc.add(&x).unwrap())
        .expect("non-empty tensor slice")
}

pub fn map_err(op: &'static str, e: OmniError) -> folo_core::Error {
    folo_core::Error::InvalidArgument { op, msg: e.to_string() }
}

pub fn perturb_zero_inits(model: &FoloOmniModel, rng: &mut Rng) {
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, rng)).unwrap();
        }
    }
}

pub fn make_test_image(w: u32, h: u32, phase: u8) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
            data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
            data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
        }
    }
    Image { width: w, height: h, data }
}

pub fn make_future_pyramid(b: usize, h_px: usize, w_px: usize, std: f32, rng: &mut Rng) -> FuturePyramid {
    let spec = OmniScale::TinyTest.spec();
    let mk = |c: usize, s: usize, r: &mut Rng| {
        if std == 0.0 {
            Tensor::zeros([b, c, h_px / s, w_px / s])
        } else {
            Tensor::randn([b, c, h_px / s, w_px / s], 0.0, std, r)
        }
    };
    FuturePyramid {
        f3: mk(spec.neck[0], 8, rng),
        f4: mk(spec.neck[1], 16, rng),
        f5: mk(spec.neck[2], 32, rng),
    }
}

pub fn tiny_cfg(w: usize, h: usize, nc: usize, ctx_len: usize) -> OmniModelConfig {
    tiny_disc_cfg([w, h], nc, ctx_len, 5)
}

pub fn tiny_disc_cfg(hw: [usize; 2], nc: usize, ctx_len: usize, num_actions: usize) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, hw, nc, ctx_len, WorldActionConfig::Discrete { num_actions })
}

pub fn disc_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

pub fn cont_space(dim: usize, lo: f32, hi: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        low: vec![lo; dim],
        high: vec![hi; dim],
        names: (0..dim).map(|i| format!("c{i}")).collect(),
    }
}

pub fn sample_euler(steps: usize, det: bool) -> SampleConfig {
    SampleConfig::new(OdeSolver::Euler, steps).with_deterministic_init(det)
}

pub fn small_ac_cfg(
    mcfg: &OmniModelConfig,
    hidden: usize,
    layers: usize,
    critics: usize,
    bins: usize,
) -> OmniActorCriticConfig {
    OmniActorCriticConfig::for_model(mcfg)
        .with_hidden_dim(hidden)
        .with_num_layers(layers)
        .with_num_critics(critics)
        .with_twohot(SymlogTwoHot::new(bins, 10.0).unwrap())
}

pub fn small_sota_ac_cfg(
    mcfg: &OmniModelConfig,
    hidden: usize,
    layers: usize,
    critics: usize,
    bins: usize,
) -> OmniActorCriticConfig {
    OmniActorCriticConfig::sota_for_model(mcfg)
        .with_hidden_dim(hidden)
        .with_num_layers(layers)
        .with_num_critics(critics)
        .with_twohot(SymlogTwoHot::new(bins, 10.0).unwrap())
}

pub fn clone_eval_on(base: &FoloOmniModel, dev: Device, dt: DType) -> FoloOmniModel {
    let mut m = base.clone_weights().unwrap();
    if dt != DType::F32 {
        m.to_dtype(dt).unwrap();
    }
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

pub fn with_named_params(m: &dyn Module, mut f: impl FnMut(&str, &Tensor)) {
    let _ng = no_grad();
    for (name, p) in m.named_parameters() {
        f(&name, &p);
    }
}

pub fn make_tiny_model(
    action: WorldActionConfig,
    context_len: usize,
    memory_channels: usize,
    o2o_head: bool,
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, context_len, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(memory_channels)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_o2o_head(o2o_head);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    model
}

pub fn make_tiny_latent_model(seed: u64) -> LatentOmniModel {
    let mut rng = Rng::seed(seed);
    let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
    .with_latent(4, 4)
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);
    let omni = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&omni, &mut rng);
    let latent = LatentOmniModel::new(omni, vae).unwrap();
    latent.eval();
    latent
}

pub fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

pub fn tiny_arena_model_cfg(context_len: usize, memory_channels: usize) -> OmniModelConfig {
    let classes = arena_classes();
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        classes.len(),
        context_len,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_memory_channels(memory_channels)
}

pub fn make_tiny_arena_model(seed: u64, context_len: usize) -> FoloOmniModel {
    let cfg = tiny_arena_model_cfg(context_len, 0)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    perturb_zero_inits(&model, &mut Rng::seed(seed ^ 0x55AA));
    model
}

pub fn make_arena_world_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir.path()).expect("write synthetic arena dataset");
    Arc::new(open_world(dir.path()).expect("open synthetic arena dataset").train)
}

//! Compact tensor, config, model, action, and mock-world builders shared across `folo-world` tests.
#![allow(dead_code)]

use folo_core::rng::Rng;
use folo_core::{DType, Device, Shape, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, RolloutState, SampleConfig,
    VelocityOutput, WorldActionConfig, WorldEvalConfig, WorldModel, WorldModelConfig, WorldScale, WorldVae,
    WorldVaeConfig, WorldValueHead, WorldValueHeadConfig,
};

use super::asserts::f32s;
use super::gpu::prep_gpu;

pub fn t_f32(vals: &[f32], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}
pub fn t_u32(vals: &[u32], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}
pub fn t_u8(vals: &[u8], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}
pub fn t_i64(vals: &[i64], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

pub fn to_dev(t: &Tensor, dev: Device) -> Tensor {
    if t.device() == dev { t.clone() } else { t.to_device(dev).unwrap() }
}

pub fn to_gpu_dt(t: &Tensor, dev: Device, dt: DType, req_grad: bool) -> Tensor {
    let mut g = t.detach().to_device(dev).unwrap();
    if dt != g.dtype() {
        g = g.to_dtype(dt).unwrap();
    }
    if req_grad { g.detach().requires_grad_() } else { g }
}

pub fn disc_acts(xs: &[u32]) -> Vec<Action> {
    xs.iter().map(|&a| Action::Discrete(a)).collect()
}
pub fn cont_acts(xs: &[&[f32]]) -> Vec<Action> {
    xs.iter().map(|v| Action::Continuous(v.to_vec())).collect()
}
pub fn flow_raw(cfg: WorldModelConfig, seed: u64) -> FlowWorldModel {
    FlowWorldModel::new(cfg, &mut Rng::seed(seed)).unwrap()
}
pub fn dit_raw(cfg: DiTWorldConfig, seed: u64) -> DiTWorldModel {
    DiTWorldModel::new(cfg, &mut Rng::seed(seed)).unwrap()
}
pub fn rollout_e<W: WorldModel>(model: W, sc: SampleConfig, seed: u64) -> RolloutEngine<W> {
    RolloutEngine::new(model, sc, seed).unwrap()
}
pub fn batched_e<W: WorldModel>(
    model: W,
    sc: SampleConfig,
    batch: usize,
    seed: u64,
) -> BatchedRolloutEngine<W> {
    BatchedRolloutEngine::new(model, sc, batch, seed).unwrap()
}
pub fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

pub fn continuous_space_range(dim: usize, low: f32, high: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        names: (0..dim).map(|d| format!("axis_{d}")).collect(),
        low: vec![low; dim],
        high: vec![high; dim],
    }
}

pub fn continuous_space(dim: usize) -> ActionSpace {
    continuous_space_range(dim, -1.0, 1.0)
}

pub fn copy_module_tensors(dst: &impl Module, src: &impl Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        let mut t = to_dev(&s.tensor, d.tensor.device());
        if t.dtype() != d.tensor.dtype() {
            t = t.to_dtype(d.tensor.dtype()).unwrap();
        }
        d.tensor.copy_from(&t).unwrap();
    }
}

fn finish_clone<M: Module>(dst: M, src: &M, dev: Device) -> M {
    copy_module_tensors(&dst, src);
    prep_gpu(dst, dev, DType::F32, false)
}

pub fn clone_flow_model(src: &FlowWorldModel, dev: Device) -> FlowWorldModel {
    finish_clone(flow_raw(src.config().clone(), 999), src, dev)
}
pub fn clone_dit_model(src: &DiTWorldModel, dev: Device) -> DiTWorldModel {
    finish_clone(dit_raw(src.dit_config().clone(), 999), src, dev)
}

pub fn clone_latent_model(src: &LatentFlowWorldModel, dev: Device) -> LatentFlowWorldModel {
    let dst = LatentFlowWorldModel::new(
        clone_flow_model(src.flow(), Device::Cpu),
        src.vae().clone_weights().unwrap(),
    )
    .unwrap();
    prep_gpu(dst, dev, DType::F32, false)
}

pub fn perturb_layers(model: &impl Module, seed: u64, std: f32, patterns: &[&str]) {
    let (mut rng, _g) = (Rng::seed(seed), no_grad());
    for (name, p) in model.named_parameters() {
        if patterns.iter().any(|pat| name.contains(pat)) {
            let init = Tensor::randn(p.dims(), 0.0, std, &mut rng)
                .to_dtype(p.dtype())
                .unwrap()
                .to_device(p.device())
                .unwrap();
            p.copy_from(&init).unwrap();
        }
    }
}

pub fn randomize_zero_init_layers(model: &impl Module, seed: u64, std: f32) {
    perturb_layers(
        model,
        seed,
        std,
        &["out_conv.", "film.proj.", "fuse_out.", "reward_head.", "done_head.", "final_proj.", "adaln.proj."],
    );
}

pub fn tiny_cfg(size: u32, ctx_len: usize, num_actions: usize) -> WorldModelConfig {
    WorldModelConfig::new(
        WorldScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}
pub fn tiny_cont_cfg(size: u32, ctx_len: usize, dim: usize) -> WorldModelConfig {
    WorldModelConfig::new(WorldScale::TinyTest, [size, size], ctx_len, WorldActionConfig::Continuous { dim })
}
pub fn tiny_dit_cfg(size: u32, ctx_len: usize, num_actions: usize) -> DiTWorldConfig {
    DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}
pub fn tiny_vae_cfg(downsample: usize, latent_ch: usize) -> WorldVaeConfig {
    WorldVaeConfig::new(latent_ch, downsample).with_base_channels(8).with_groups(4)
}
pub fn tiny_vae(downsample: usize, latent_ch: usize, seed: u64) -> WorldVae {
    WorldVae::new(tiny_vae_cfg(downsample, latent_ch), &mut Rng::seed(seed)).unwrap()
}
pub fn tiny_vae_eval(downsample: usize, latent_ch: usize, scale: f32, seed: u64) -> WorldVae {
    let vae =
        WorldVae::new(tiny_vae_cfg(downsample, latent_ch).with_latent_scale(scale), &mut Rng::seed(seed))
            .unwrap();
    vae.eval();
    vae
}
pub fn tiny_value_cfg(
    in_ch: usize,
    channels: Vec<usize>,
    hidden_dim: usize,
    num_bins: usize,
    max_symlog: f32,
) -> WorldValueHeadConfig {
    WorldValueHeadConfig::new(in_ch)
        .with_channels(channels)
        .with_hidden_dim(hidden_dim)
        .with_groups(4)
        .with_num_bins(num_bins)
        .with_max_symlog(max_symlog)
}

pub fn test_eval_cfg(
    sample: SampleConfig,
    horizon: usize,
    max_episodes: usize,
    cf: usize,
    cf_h: usize,
    seed: u64,
) -> WorldEvalConfig {
    WorldEvalConfig {
        sample,
        horizon,
        max_episodes,
        counterfactual_pairs: cf,
        counterfactual_horizon: cf_h,
        entity_color_tol: 36,
        seed,
        eval_batch_size: 1,
    }
}

pub fn make_flow(cfg: WorldModelConfig, seed: u64, dev: Device) -> FlowWorldModel {
    let m = flow_raw(cfg, seed);
    randomize_zero_init_layers(&m, seed ^ 0xA5A5, 0.15);
    prep_gpu(m, dev, DType::F32, true)
}

pub fn make_latent(fcfg: WorldModelConfig, seed: u64, dev: Device) -> LatentFlowWorldModel {
    let m =
        LatentFlowWorldModel::new(make_flow(fcfg, seed, Device::Cpu), tiny_vae(4, 4, seed ^ 0x5A5A)).unwrap();
    prep_gpu(m, dev, DType::F32, true)
}

pub fn flow_without_cfg_dropout(context_noise_prob: f32) -> FlowObjective {
    flow_obj(FlowObjectiveConfig { context_noise_prob, cfg_drop_prob: 0.0, ..Default::default() })
}

pub fn sq_mean_sum(tensors: &[&Tensor]) -> Tensor {
    let mut iter =
        tensors.iter().map(|t| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap());
    let first = iter.next().expect("sq_mean_sum requires at least one tensor");
    iter.fold(first, |acc, x| acc.add(&x).unwrap())
}

pub fn done_logit(p: f32, clamp: f32) -> f32 {
    if p <= 1e-6 {
        -clamp
    } else if p >= 1.0 - 1e-6 {
        clamp
    } else {
        (p / (1.0 - p)).ln()
    }
}

pub fn sample_stats_f64(vals: &[f32]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let std = (vals.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n).sqrt();
    (mean, std)
}

pub fn sample_std_f32(vals: &[f32]) -> f32 {
    let mean = vals.iter().copied().sum::<f32>() / (vals.len() as f32);
    (vals.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (vals.len() as f32)).sqrt()
}

pub fn global_std_f64(t: &Tensor) -> f64 {
    sample_stats_f64(&f32s(t)).1
}

pub fn make_singles<W: WorldModel>(
    clone_fn: impl Fn() -> W,
    batch: usize,
    sc: SampleConfig,
    frames: &[Image],
    init_a: &[Action],
    seed: u64,
) -> Vec<RolloutEngine<W>> {
    (0..batch)
        .map(|_| {
            let mut e = rollout_e(clone_fn(), sc, seed);
            e.reset_frames_with_actions(frames, init_a, Some(seed)).unwrap();
            e
        })
        .collect()
}

pub fn rand_rgb(shape: [usize; 4], std: f32, rng: &mut Rng) -> Tensor {
    Tensor::randn(shape, 0.5, std, rng).clamp(0.0, 1.0).unwrap()
}

pub fn images_to_rgb01_tensor(frames: &[Image], flip: bool, dev: Device) -> Tensor {
    let (h, w) = (frames[0].height as usize, frames[0].width as usize);
    let mut rgb = Vec::with_capacity(frames.len() * 3 * h * w);
    for frame in frames {
        for (c, y, x) in (0..3).flat_map(|c| (0..h).flat_map(move |y| (0..w).map(move |x| (c, y, x)))) {
            let sx = if flip { w - 1 - x } else { x };
            rgb.push(f32::from(frame.data[(y * w + sx) * 3 + c]) * (1.0 / 255.0));
        }
    }
    to_dev(&Tensor::from_vec(rgb, [frames.len(), 3, h, w]).unwrap(), dev)
}

pub fn step_world_velocity(
    x_t: &Tensor,
    [b, c, h, w]: [usize; 4],
    next_frames: Vec<f32>,
    rewards: Option<Vec<f32>>,
    done_logits: Option<Vec<f32>>,
) -> folo_world::Result<VelocityOutput> {
    let dev = x_t.device();
    let mv = |t: Tensor| if dev.is_cpu() { Ok(t) } else { t.to_device(dev) };
    Ok(VelocityOutput {
        velocity: mv(Tensor::from_vec(next_frames, [b, c, h, w])?)?.sub(x_t)?,
        reward: rewards.map(|r| mv(Tensor::from_vec(r, [b, 1])?)).transpose()?,
        done_logits: done_logits.map(|d| mv(Tensor::from_vec(d, [b, 2])?)).transpose()?,
        memory_out: None,
    })
}

/// Build an Euler [`SampleConfig`] with `steps` denoising steps.
pub fn euler(steps: usize) -> SampleConfig {
    SampleConfig::new(OdeSolver::Euler, steps)
}

/// Construct a tiny [`DiTWorldConfig`] with continuous actions of dimension `dim`.
pub fn tiny_dit_cont_cfg(size: u32, ctx_len: usize, dim: usize) -> DiTWorldConfig {
    DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Continuous { dim },
    )
}

/// Sample a random `(x, ctx)` pair `[b, c, h, w]` and `[b, c * ctx_len, h, w]` with standard deviation `std`.
pub fn rand_x_ctx(
    b: usize,
    c: usize,
    ctx_len: usize,
    h: usize,
    w: usize,
    std: f32,
    rng: &mut Rng,
) -> (Tensor, Tensor) {
    (Tensor::randn([b, c, h, w], 0.0, std, rng), Tensor::randn([b, c * ctx_len, h, w], 0.0, std, rng))
}

/// Extract batch row `idx` as a `[1, ..]` slice.
pub fn row(t: &Tensor, idx: usize) -> Tensor {
    t.narrow(0, idx, 1).unwrap()
}

/// Construct a [`WorldValueHead`], optionally perturbing `out.` weights with `(seed, std)` and switching to eval mode.
pub fn make_value_head(
    cfg: WorldValueHeadConfig,
    seed: u64,
    perturb: Option<(u64, f32)>,
    eval: bool,
) -> WorldValueHead {
    let head = WorldValueHead::new(cfg, &mut Rng::seed(seed)).unwrap();
    if let Some((pseed, std)) = perturb {
        perturb_layers(&head, pseed, std, &["out."]);
    }
    if eval {
        head.eval();
    }
    head
}

/// Build a [`FlowObjectiveConfig`] with context noise and CFG dropout disabled, optionally zeroing L1/edge losses.
pub fn flow_clean(mse_only: bool) -> FlowObjectiveConfig {
    let mut c = FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() };
    if mse_only {
        (c.l1_loss_weight, c.edge_loss_weight) = (0.0, 0.0);
    }
    c
}

/// Construct a validated [`FlowObjective`] from `cfg`.
pub fn flow_obj(cfg: FlowObjectiveConfig) -> FlowObjective {
    FlowObjective::new(cfg).unwrap()
}

/// Build a [`RolloutState`] initialized with a zero context tensor of shape `[1, C_z * L, size, size]`.
pub fn zero_rollout_state_for<W: WorldModel>(model: W, size: usize, seed: u64) -> RolloutState {
    let ch = model.config().context_channels();
    let mut eng = rollout_e(model, euler(1), seed);
    eng.reset_tensor(Tensor::zeros([1, ch, size, size]), Some(seed)).unwrap();
    eng.fork_state()
}

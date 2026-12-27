//! Compact tensor, config, model, action, and mock-world builders shared across `folo-world` tests.
#![allow(dead_code)]

use folo_core::rng::Rng;
use folo_core::{DType, Device, Shape, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig, FlowWorldModel,
    LatentFlowWorldModel, RolloutEngine, SampleConfig, VelocityOutput, WorldActionConfig, WorldEvalConfig,
    WorldModel, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, WorldValueHeadConfig,
};

use super::asserts::f32s;

/// Builds a CPU `F32` tensor from a slice and shape.
pub fn t_f32(vals: &[f32], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

/// Builds a CPU `U32` tensor from a slice and shape.
pub fn t_u32(vals: &[u32], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

/// Builds a CPU `U8` tensor from a slice and shape.
pub fn t_u8(vals: &[u8], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

/// Builds a CPU `I64` tensor from a slice and shape.
pub fn t_i64(vals: &[i64], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

/// Moves `t` to `dev` (no-op if already on `dev`).
pub fn to_dev(t: &Tensor, dev: Device) -> Tensor {
    if t.device() == dev { t.clone() } else { t.to_device(dev).unwrap() }
}

/// Detaches `t`, transfers it to `dev`, casts to `dt` if needed, and optionally enables gradients.
pub fn to_gpu_dt(t: &Tensor, dev: Device, dt: DType, req_grad: bool) -> Tensor {
    let mut g = t.detach().to_device(dev).unwrap();
    if dt != g.dtype() {
        g = g.to_dtype(dt).unwrap();
    }
    if req_grad { g.detach().requires_grad_() } else { g }
}

/// Converts a slice of discrete indices into `Vec<Action>`.
pub fn disc_acts(xs: &[u32]) -> Vec<Action> {
    xs.iter().map(|&a| Action::Discrete(a)).collect()
}

/// Converts a slice of continuous action vectors into `Vec<Action>`.
pub fn cont_acts(xs: &[&[f32]]) -> Vec<Action> {
    xs.iter().map(|v| Action::Continuous(v.to_vec())).collect()
}

/// Builds a discrete action space with `n` named actions (`a0`, `a1`, ...).
pub fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

/// Builds a continuous action space of dimension `dim` with uniform `[low, high]` bounds.
pub fn continuous_space_range(dim: usize, low: f32, high: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        names: (0..dim).map(|d| format!("axis_{d}")).collect(),
        low: vec![low; dim],
        high: vec![high; dim],
    }
}

/// Builds a continuous action space of dimension `dim` with `[-1.0, 1.0]` bounds.
pub fn continuous_space(dim: usize) -> ActionSpace {
    continuous_space_range(dim, -1.0, 1.0)
}

/// Copies all named tensors from `src` into `dst`, converting device/dtype as needed.
pub fn copy_module_tensors(dst: &impl Module, src: &impl Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        let mut t = s.tensor.to_device(Device::Cpu).unwrap();
        if t.device() != d.tensor.device() {
            t = t.to_device(d.tensor.device()).unwrap();
        }
        if t.dtype() != d.tensor.dtype() {
            t = t.to_dtype(d.tensor.dtype()).unwrap();
        }
        d.tensor.copy_from(&t).unwrap();
    }
}

fn finish_clone<M: Module>(mut dst: M, src: &M, dev: Device) -> M {
    copy_module_tensors(&dst, src);
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

/// Clones a `FlowWorldModel` onto `dev`.
pub fn clone_flow_model(src: &FlowWorldModel, dev: Device) -> FlowWorldModel {
    finish_clone(FlowWorldModel::new(src.config().clone(), &mut Rng::seed(999)).unwrap(), src, dev)
}

/// Clones a `DiTWorldModel` onto `dev`.
pub fn clone_dit_model(src: &DiTWorldModel, dev: Device) -> DiTWorldModel {
    finish_clone(DiTWorldModel::new(src.dit_config().clone(), &mut Rng::seed(999)).unwrap(), src, dev)
}

/// Clones a `LatentFlowWorldModel` onto `dev`.
pub fn clone_latent_model(src: &LatentFlowWorldModel, dev: Device) -> LatentFlowWorldModel {
    let mut dst = LatentFlowWorldModel::new(
        clone_flow_model(src.flow(), Device::Cpu),
        src.vae().clone_weights().unwrap(),
    )
    .unwrap();
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

/// Randomizes parameters whose names match any substring in `patterns` with `N(0, std)`.
pub fn perturb_layers(model: &impl Module, seed: u64, std: f32, patterns: &[&str]) {
    let mut rng = Rng::seed(seed);
    let _g = no_grad();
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

/// Randomizes all standard zero-initialized residual/FiLM/AdaLN/head projections with `N(0, std)`.
pub fn randomize_zero_init_layers(model: &impl Module, seed: u64, std: f32) {
    perturb_layers(
        model,
        seed,
        std,
        &["out_conv.", "film.proj.", "fuse_out.", "reward_head.", "done_head.", "final_proj.", "adaln.proj."],
    );
}

/// Builds a square `TinyTest` discrete `WorldModelConfig`.
pub fn tiny_cfg(size: u32, ctx_len: usize, num_actions: usize) -> WorldModelConfig {
    WorldModelConfig::new(
        WorldScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}

/// Builds a square `TinyTest` continuous `WorldModelConfig`.
pub fn tiny_cont_cfg(size: u32, ctx_len: usize, dim: usize) -> WorldModelConfig {
    WorldModelConfig::new(WorldScale::TinyTest, [size, size], ctx_len, WorldActionConfig::Continuous { dim })
}

/// Builds a square `TinyTest` discrete `DiTWorldConfig`.
pub fn tiny_dit_cfg(size: u32, ctx_len: usize, num_actions: usize) -> DiTWorldConfig {
    DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}

/// Builds a compact `WorldVaeConfig` with `base_channels = 8` and `groups = 4`.
pub fn tiny_vae_cfg(downsample: usize, latent_ch: usize) -> WorldVaeConfig {
    WorldVaeConfig::new(latent_ch, downsample).with_base_channels(8).with_groups(4)
}

/// Builds a compact `WorldVae` seeded with `seed`.
pub fn tiny_vae(downsample: usize, latent_ch: usize, seed: u64) -> WorldVae {
    WorldVae::new(tiny_vae_cfg(downsample, latent_ch), &mut Rng::seed(seed)).unwrap()
}

/// Builds a compact eval-mode `WorldVae` with explicit `latent_scale`.
pub fn tiny_vae_eval(downsample: usize, latent_ch: usize, scale: f32, seed: u64) -> WorldVae {
    let vae = WorldVae::new(tiny_vae_cfg(downsample, latent_ch).with_latent_scale(scale), &mut Rng::seed(seed))
        .unwrap();
    vae.eval();
    vae
}

/// Builds a compact `WorldValueHeadConfig` with `groups = 4`.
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

/// Builds a `WorldEvalConfig` with `eval_batch_size = 1` and default entity color tolerance.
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

/// Builds an eval-mode `FlowWorldModel` with randomized zero-init layers on `dev`.
pub fn make_flow(cfg: WorldModelConfig, seed: u64, dev: Device) -> FlowWorldModel {
    let mut m = FlowWorldModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    randomize_zero_init_layers(&m, seed ^ 0xA5A5, 0.15);
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

/// Builds an eval-mode `LatentFlowWorldModel` pairing `make_flow` with `tiny_vae(4, 4)` on `dev`.
pub fn make_latent(fcfg: WorldModelConfig, seed: u64, dev: Device) -> LatentFlowWorldModel {
    let mut m = LatentFlowWorldModel::new(make_flow(fcfg, seed, Device::Cpu), tiny_vae(4, 4, seed ^ 0x5A5A))
        .unwrap();
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

/// Builds a `FlowObjective` with `cfg_drop_prob = 0.0` and the requested `context_noise_prob`.
pub fn flow_without_cfg_dropout(context_noise_prob: f32) -> FlowObjective {
    FlowObjective::new(FlowObjectiveConfig { context_noise_prob, cfg_drop_prob: 0.0, ..Default::default() })
        .unwrap()
}

/// Builds a pure velocity-MSE `FlowObjectiveConfig` (no context noise, CFG dropout, x1 weighting, L1, or edge loss).
pub fn clean_flow_cfg() -> FlowObjectiveConfig {
    FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        x1_loss_weighting: false,
        l1_loss_weight: 0.0,
        edge_loss_weight: 0.0,
        ..Default::default()
    }
}

/// Sum of `F32` mean-squared norms across a non-empty slice of tensors.
pub fn sq_mean_sum(tensors: &[&Tensor]) -> Tensor {
    let mut iter = tensors.iter().map(|t| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap());
    let first = iter.next().expect("sq_mean_sum requires at least one tensor");
    iter.fold(first, |acc, x| acc.add(&x).unwrap())
}

/// Converts a probability in `[0, 1]` to a clamped log-odds logit (for binary `[0.0, logit]` done logits).
pub fn done_logit(p: f32, clamp: f32) -> f32 {
    if p <= 1e-6 {
        -clamp
    } else if p >= 1.0 - 1e-6 {
        clamp
    } else {
        (p / (1.0 - p)).ln()
    }
}

/// Returns `(mean, std)` of a slice computed in `f64`.
pub fn sample_stats_f64(vals: &[f32]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let std = (vals.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n).sqrt();
    (mean, std)
}

/// Returns the population standard deviation of a slice in `f32`.
pub fn sample_std_f32(vals: &[f32]) -> f32 {
    let mean = vals.iter().copied().sum::<f32>() / (vals.len() as f32);
    (vals.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (vals.len() as f32)).sqrt()
}

/// Computes the global `f64` standard deviation of a tensor.
pub fn global_std_f64(t: &Tensor) -> f64 {
    sample_stats_f64(&f32s(t)).1
}

/// Creates `batch` independent `RolloutEngine` instances reset with identical `(frames, init_a, seed)`.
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
            let mut e = RolloutEngine::new(clone_fn(), sc, seed).unwrap();
            e.reset_frames_with_actions(frames, init_a, Some(seed)).unwrap();
            e
        })
        .collect()
}

/// Assembles a mock `VelocityOutput` targeting `next_frames` from `x_t` with optional symlog rewards and done logits.
pub fn step_world_velocity(
    x_t: &Tensor,
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    next_frames: Vec<f32>,
    rewards: Option<Vec<f32>>,
    done_logits: Option<Vec<f32>>,
) -> folo_world::Result<VelocityOutput> {
    Ok(VelocityOutput {
        velocity: Tensor::from_vec(next_frames, [b, c, h, w])?.sub(x_t)?,
        reward: rewards.map(|r| Tensor::from_vec(r, [b, 1])).transpose()?,
        done_logits: done_logits.map(|d| Tensor::from_vec(d, [b, 2])).transpose()?,
        memory_out: None,
    })
}

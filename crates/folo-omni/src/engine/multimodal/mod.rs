//! First-class multimodal future forecasting runtime ([`MultiFutureForecaster`]) with antithetic
//! `(z0, -z0)` noise pairing, resolved-frame `x_1` detection decoding, deterministic trajectory
//! medoid clustering, and per-horizon ensemble consensus statistics.

pub mod cluster;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{BatchedNoiseMode, OdeSolver, SampleConfig};
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result, builder_setters, check_prob_f32, ensure_omni};
use crate::model::fast_infer::host_tensor_to_f32_vec;

use super::batched::{BatchedOmniRolloutEngine, BatchedPriorMode};
use super::helpers::{check_wasm_gpu_readback, done_and_alive_probs_f64, ensure_tight_dense, neg_one_to_u8};
use super::rollout::OmniRolloutState;
use super::{OmniModel, decode_symlog_rewards};

pub use cluster::{
    ClassHorizonConsensus, FutureBranch, FutureStepSample, HorizonConsensus, OutcomeMode,
    cluster_trajectories, compute_horizon_consensus, compute_latent_spread, trajectory_distance,
};

/// Initial noise sampling strategy across the `K` parallel futures of [`MultiFutureForecaster`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FutureNoiseStrategy {
    /// Independent standard normal draws `z0 ~ N(0, I)` for every branch `0..K`.
    Independent,
    /// Antithetic variate pairing `(z_i, -z_i)` for branch pairs `(2i, 2i + 1)` (with an
    /// independent draw on the final branch when `K` is odd). Guarantees exact symmetry in initial
    /// noise space, reducing Monte Carlo variance for monotone/odd functionals of `z0` (note: if
    /// outcome selection depends only on `|z0|`, paired draws can enter the same basin and have
    /// higher variance than independent draws).
    #[default]
    Antithetic,
}

/// Source features decoded into per-branch future object detections by [`MultiFutureForecaster`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FutureDecodeSource {
    /// Extract each branch's committed ODE output `x_1` (`c_last`, `[K, C_z, H_op, W_op]`) and run
    /// ONE batched `FoloOmniModel::forward_vision_inner(&c_last, None, true)` pass — eliminating
    /// `t <= 0.5` half-commitment blur on multimodal branches while working identically for both
    /// pixel-space and latent-space models.
    #[default]
    ResolvedFrame,
    /// Decode detections directly from the dynamics `FuturePyramid` tapped at `t <= 0.5` via
    /// [`BatchedOmniRolloutEngine::decode_branch_detections`] (zero vision encoder re-encode).
    FuturePyramid,
}

/// Configuration for [`MultiFutureForecaster`].
#[derive(Debug, Clone)]
pub struct MultiFutureConfig {
    /// Number of parallel stochastic future trajectories `K >= 1` (default `8`).
    pub num_futures: usize,
    /// Rectified Flow ODE sampling config (default: 4-step Euler with `deterministic_init = false`).
    pub sample: SampleConfig,
    /// Noise pairing strategy across the `K` branches (default [`FutureNoiseStrategy::Antithetic`]).
    pub noise_strategy: FutureNoiseStrategy,
    /// Feature source used for per-branch future detection decoding (default [`FutureDecodeSource::ResolvedFrame`]).
    pub decode_source: FutureDecodeSource,
    /// Allow `sample.num_steps == 1` when `num_futures > 1` (default `false` to prevent silent
    /// 1-step `t = 0` conditional-expectation mode collapse).
    pub allow_one_step: bool,
    /// Maximum average normalized trajectory distance for merging branches into the same
    /// [`OutcomeMode`] (default `0.15`, finite and `>= 0.0`).
    pub cluster_distance_threshold: f64,
    /// NMS post-processing config for per-branch future detections.
    pub nms: NmsConfig,
    /// IoU quality score fusion exponent in `[0.0, 1.0]` (default `0.5`).
    pub iou_alpha: f32,
    /// When `true`, also decode RGB [`Image`]s for every branch and horizon step (default `false`).
    pub decode_frames: bool,
    /// Base Philox seed for stochastic noise draws (default `0`).
    pub seed: u64,
}

impl Default for MultiFutureConfig {
    fn default() -> Self {
        Self {
            num_futures: 8,
            sample: SampleConfig::new(OdeSolver::Euler, 4).with_deterministic_init(false),
            noise_strategy: FutureNoiseStrategy::Antithetic,
            decode_source: FutureDecodeSource::ResolvedFrame,
            allow_one_step: false,
            cluster_distance_threshold: 0.15,
            nms: NmsConfig::default(),
            iou_alpha: 0.5,
            decode_frames: false,
            seed: 0,
        }
    }
}

impl MultiFutureConfig {
    /// Create a [`MultiFutureConfig`] with `num_futures` parallel branches and stochastic 4-step
    /// Euler defaults.
    pub fn new(num_futures: usize) -> Self {
        Self { num_futures, ..Self::default() }
    }

    builder_setters! {
        /// Set the number of parallel future branches `K >= 1`.
        with_num_futures(num_futures: usize);
        /// Set the Rectified Flow ODE sampling config.
        with_sample(sample: SampleConfig);
        /// Set the initial noise strategy (`Independent` or `Antithetic`).
        with_noise_strategy(noise_strategy: FutureNoiseStrategy);
        /// Set the detection decode source (`ResolvedFrame` or `FuturePyramid`).
        with_decode_source(decode_source: FutureDecodeSource);
        /// Override the 1-step conditional-mean guard when `num_futures > 1`.
        with_allow_one_step(allow_one_step: bool);
        /// Set the normalized trajectory distance threshold for mode clustering.
        with_cluster_distance_threshold(cluster_distance_threshold: f64);
        /// Set the NMS config for per-branch detections.
        with_nms(nms: NmsConfig);
        /// Set the IoU score fusion exponent in `[0.0, 1.0]`.
        with_iou_alpha(iou_alpha: f32);
        /// Enable or disable RGB frame decoding for every branch step.
        with_decode_frames(decode_frames: bool);
        /// Set the base RNG seed for stochastic branch draws.
        with_seed(seed: u64);
    }

    /// Strictly validate every configuration invariant, rejecting deterministic collapse configs.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "MultiFutureConfig";
        self.sample.validate()?;
        ensure_omni!(self.num_futures >= 1, "{C}: num_futures must be >= 1, got {}", self.num_futures);
        ensure_omni!(
            !self.sample.deterministic_init,
            "{C}: sample.deterministic_init must be false (z0 = 0 collapses all K futures to a single conditional mean)"
        );
        ensure_omni!(
            self.num_futures == 1
                || !self.sample.antithetic_mean
                || self.noise_strategy != FutureNoiseStrategy::Antithetic,
            "{C}: antithetic_mean would duplicate opposite future branches. Choose independent futures or disable averaging"
        );
        ensure_omni!(
            self.num_futures == 1 || self.sample.num_steps >= 2 || self.allow_one_step,
            "{C}: num_futures ({}) > 1 requires sample.num_steps >= 2 (got {}) to prevent 1-step conditional-mean collapse; set allow_one_step = true to override",
            self.num_futures,
            self.sample.num_steps
        );
        ensure_omni!(
            self.cluster_distance_threshold.is_finite() && self.cluster_distance_threshold >= 0.0,
            "{C}: cluster_distance_threshold must be finite and >= 0.0, got {}",
            self.cluster_distance_threshold
        );
        check_prob_f32(C, "iou_alpha", self.iou_alpha)?;
        Ok(())
    }
}

/// Complete multimodal forecast produced by [`MultiFutureForecaster::forecast`].
#[derive(Debug, Clone)]
pub struct MultiFutureForecast {
    /// Number of sampled parallel futures `K`.
    pub num_futures: usize,
    /// Number of forecasted future steps `H`.
    pub horizon: usize,
    /// Pixel resolution `[width, height]` of decoded detections.
    pub resolution: [u32; 2],
    /// All `K` sampled trajectory branches (`len == num_futures`).
    pub branches: Vec<FutureBranch>,
    /// Clustered plausible outcome modes sorted by descending probability.
    pub modes: Vec<OutcomeMode>,
    /// Per-horizon ensemble consensus and uncertainty summaries (`len == horizon`).
    pub consensus: Vec<HorizonConsensus>,
}

/// Deterministically sample a `[num_futures, c_z, h, w]` initial Gaussian noise tensor `z0`
/// following [`FutureNoiseStrategy`].
///
/// Under [`FutureNoiseStrategy::Antithetic`], branches `2 * i` and `2 * i + 1` satisfy exact
/// negation `z0[2*i + 1] == -z0[2*i]` (with an independent final draw when `num_futures` is odd).
#[allow(clippy::too_many_arguments)]
pub fn sample_initial_noise(
    strategy: FutureNoiseStrategy,
    num_futures: usize,
    c_z: usize,
    h: usize,
    w: usize,
    dtype: DType,
    device: Device,
    rng: &mut Rng,
) -> Result<Tensor> {
    ensure_omni!(num_futures >= 1, "sample_initial_noise: num_futures must be >= 1");
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        match strategy {
            FutureNoiseStrategy::Independent => {
                Ok(Tensor::randn_on([num_futures, c_z, h, w], 0.0, 1.0, dtype, device, rng)?)
            }
            FutureNoiseStrategy::Antithetic => {
                let half = num_futures / 2;
                if half == 0 {
                    return Ok(Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, rng)?);
                }
                let pos = Tensor::randn_on([half, c_z, h, w], 0.0, 1.0, dtype, device, rng)?;
                let neg = pos.mul_scalar(-1.0)?;
                // Concatenate along channel axis then reshape to interleave `[z_0, -z_0, z_1, -z_1, ...]`.
                let paired = Tensor::cat(&[pos, neg], 1)?.reshape([2 * half, c_z, h, w])?;
                if num_futures.is_multiple_of(2) {
                    Ok(paired)
                } else {
                    let extra = Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, rng)?;
                    Ok(Tensor::cat(&[paired, extra], 0)?)
                }
            }
        }
    })
}

struct StepScalarTelemetry {
    rewards: Option<Vec<f32>>,
    done_probs: Option<Vec<f32>>,
    latent_spread: f64,
}

fn decode_step_scalars_and_spread(
    raw_latents: &Tensor,
    reward_tensor: Option<&Tensor>,
    done_logits: Option<&Tensor>,
    k: usize,
    horizon: usize,
) -> Result<StepScalarTelemetry> {
    if !raw_latents.device().is_cpu()
        && let Some(ctx) = folo_gpu::context_for(raw_latents.device())
    {
        // Reduce finiteness (`mean(|z|)`) and across-branch variance on-device in F32 and batch
        // all small scalar readbacks into ONE `download_many` transfer instead of pulling full
        // `[K, C_z, H_op, W_op]` latents back to host RAM.
        let (abs_mean_t, var_mean_t) = with_autocast(false, || -> Result<(Tensor, Option<Tensor>)> {
            let lat_f32 = raw_latents.to_dtype(DType::F32)?;
            let abs_mean = lat_f32.abs()?.mean_all()?;
            let var_mean = if k > 1 {
                let mean_k = lat_f32.mean(0, true)?;
                let diff = lat_f32.sub(&mean_k)?;
                Some(diff.square()?.mean_all()?)
            } else {
                None
            };
            Ok((abs_mean, var_mean))
        })?;

        let mut to_download: Vec<&Tensor> = Vec::with_capacity(4);
        let rew_slot = reward_tensor.map(|t| {
            let i = to_download.len();
            to_download.push(t);
            i
        });
        let done_slot = done_logits.map(|t| {
            let i = to_download.len();
            to_download.push(t);
            i
        });
        let abs_slot = to_download.len();
        to_download.push(&abs_mean_t);
        let var_slot = var_mean_t.as_ref().map(|t| {
            let i = to_download.len();
            to_download.push(t);
            i
        });

        let host = folo_gpu::download_many(&ctx, &to_download)?;
        let abs_vals = host_tensor_to_f32_vec(&host[abs_slot])?;
        let abs_mean = abs_vals.first().copied().unwrap_or(f32::NAN);
        ensure_omni!(
            abs_mean.is_finite(),
            "MultiFutureForecaster: non-finite latent value at horizon {horizon}"
        );
        let latent_spread = if let Some(slot) = var_slot {
            let var_vals = host_tensor_to_f32_vec(&host[slot])?;
            let var_mean = var_vals.first().copied().unwrap_or(f32::NAN);
            ensure_omni!(
                var_mean.is_finite(),
                "MultiFutureForecaster: non-finite latent variance at horizon {horizon}"
            );
            (var_mean as f64).max(0.0).sqrt()
        } else {
            0.0
        };
        let rew_host = rew_slot.map(|i| host_tensor_to_f32_vec(&host[i])).transpose()?;
        let done_host = done_slot.map(|i| host_tensor_to_f32_vec(&host[i])).transpose()?;
        let (rewards, done_probs) = decode_rewards_and_dones_host(rew_host, done_host, k)?;
        return Ok(StepScalarTelemetry { rewards, done_probs, latent_spread });
    }

    let raw_vals = raw_latents.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
    ensure_omni!(
        raw_vals.iter().all(|v| v.is_finite()),
        "MultiFutureForecaster: non-finite latent value at horizon {horizon}"
    );
    let latent_spread = compute_latent_spread(&raw_vals, k);
    let rew_host = reward_tensor.map(|t| host_tensor_to_f32_vec(&t.to_device(Device::Cpu)?)).transpose()?;
    let done_host = done_logits.map(|t| host_tensor_to_f32_vec(&t.to_device(Device::Cpu)?)).transpose()?;
    let (rewards, done_probs) = decode_rewards_and_dones_host(rew_host, done_host, k)?;
    Ok(StepScalarTelemetry { rewards, done_probs, latent_spread })
}

fn decode_rewards_and_dones_host(
    rew_host: Option<Vec<f32>>,
    done_host: Option<Vec<f32>>,
    k: usize,
) -> Result<super::OptF32Pair> {
    let rewards = rew_host
        .map(|vals| {
            ensure_omni!(
                vals.len() == k,
                "MultiFutureForecaster: reward_tensor len {} != num_futures {k}",
                vals.len()
            );
            decode_symlog_rewards(&vals, "MultiFutureForecaster")
        })
        .transpose()?;
    let done_probs = done_host
        .map(|vals| {
            ensure_omni!(
                vals.len() == 2 * k,
                "MultiFutureForecaster: done_logits len {} != 2 * num_futures ({})",
                vals.len(),
                2 * k
            );
            vals.as_chunks::<2>()
                .0
                .iter()
                .map(|&[l0, l1]| Ok(done_and_alive_probs_f64(l0, l1, "MultiFutureForecaster")?.0 as f32))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    Ok((rewards, done_probs))
}

fn tensor_neg_one_batch_to_images(frames: &Tensor) -> Result<Vec<Image>> {
    let (b, c, h, w) = frames.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "MultiFutureForecaster: expected decoded frames [K, 3, H, W], got {:?}",
            frames.dims()
        ))
    })?;
    ensure_omni!(
        b > 0 && c == 3 && h > 0 && w > 0,
        "MultiFutureForecaster: invalid frames [{b}, {c}, {h}, {w}]"
    );
    let vals = frames.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
    let plane = h * w;
    let stride = 3 * plane;
    Ok(vals
        .chunks_exact(stride)
        .map(|chunk| {
            let (r, rest) = chunk.split_at(plane);
            let (g, bl) = rest.split_at(plane);
            let mut rgb = vec![0u8; stride];
            for i in 0..plane {
                rgb[i * 3] = neg_one_to_u8(r[i]);
                rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
                rgb[i * 3 + 2] = neg_one_to_u8(bl[i]);
            }
            Image { width: w as u32, height: h as u32, data: rgb }
        })
        .collect())
}

/// First-class stochastic multimodal future forecaster over any [`OmniModel`] (`FoloOmniModel` or
/// `LatentOmniModel`).
///
/// Wraps [`BatchedOmniRolloutEngine`] to roll out `K` stochastic futures in parallel (defaulting to
/// antithetic `(z0, -z0)` pairing and committed `x_1` [`FutureDecodeSource::ResolvedFrame`]
/// detection decoding), then deterministically clusters trajectories into [`OutcomeMode`]s and
/// computes per-horizon [`HorizonConsensus`] uncertainty statistics.
pub struct MultiFutureForecaster<M: OmniModel> {
    engine: BatchedOmniRolloutEngine<M>,
    cfg: MultiFutureConfig,
}

impl<M: OmniModel> MultiFutureForecaster<M> {
    /// Validate `cfg` and construct a [`MultiFutureForecaster`] in eval mode.
    pub fn new(model: M, cfg: MultiFutureConfig) -> Result<Self> {
        cfg.validate()?;
        let mut engine = BatchedOmniRolloutEngine::new(model, cfg.sample, cfg.num_futures, cfg.seed)?;
        engine.set_noise_mode(BatchedNoiseMode::Independent);
        Ok(Self { engine, cfg })
    }

    /// Active multimodal forecasting configuration.
    pub fn config(&self) -> &MultiFutureConfig {
        &self.cfg
    }

    /// Update the active configuration and propagate `cfg.seed` as the active engine seed (note:
    /// `cfg.num_futures` must match the engine's fixed batch size `K`).
    ///
    /// Seed precedence:
    /// - `set_config(cfg)` sets the active seed to `cfg.seed`.
    /// - `reset_broadcast(..., Some(s))` / `reset_tensor_broadcast(..., Some(s))` overrides the
    ///   active seed to `s` for subsequent forecasts; passing `None` uses `self.cfg.seed`.
    /// - `reset_from_rollout_state(state)` / `forecast_from_rollout_state(state, actions)`
    ///   inherits `state.seed` and `state.philox_counter` from the live rollout state without
    ///   mutating `self.cfg.seed`.
    pub fn set_config(&mut self, cfg: MultiFutureConfig) -> Result<()> {
        cfg.validate()?;
        ensure_omni!(
            cfg.num_futures == self.engine.batch_size(),
            "MultiFutureForecaster::set_config: num_futures {} != engine batch_size {}",
            cfg.num_futures,
            self.engine.batch_size()
        );
        self.engine.set_sample_config(cfg.sample)?;
        self.engine.set_seed(cfg.seed);
        self.cfg = cfg;
        Ok(())
    }

    /// Borrow the underlying [`BatchedOmniRolloutEngine`].
    pub fn engine(&self) -> &BatchedOmniRolloutEngine<M> {
        &self.engine
    }

    /// Mutably borrow the underlying [`BatchedOmniRolloutEngine`].
    pub fn engine_mut(&mut self) -> &mut BatchedOmniRolloutEngine<M> {
        &mut self.engine
    }

    /// Borrow the underlying [`OmniModel`].
    pub fn model(&self) -> &M {
        self.engine.model()
    }

    /// Consume the forecaster and return the underlying [`OmniModel`].
    pub fn into_model(self) -> M {
        self.engine.into_model()
    }

    /// Enable or disable GPU [`folo_gpu::ForwardPlans`] caching.
    pub fn set_plans_enabled(&self, on: bool) {
        self.engine.set_plans_enabled(on);
    }

    /// Number of dynamics ODE steps answered from a cached GPU [`folo_gpu::ForwardPlans`] replay.
    pub fn plan_replays(&self) -> u64 {
        self.engine.plan_replays()
    }

    /// Number of Stage-1 perception/prior passes answered from a cached GPU plan replay.
    pub fn perception_plan_replays(&self) -> u64 {
        self.engine.perception_plan_replays()
    }

    /// Number of `FuturePyramid` detection head passes answered from a cached GPU plan replay.
    pub fn future_head_plan_replays(&self) -> u64 {
        self.engine.future_head_plan_replays()
    }

    /// Encode shared `frames` (oldest to newest) and chronological `context_actions` once and
    /// broadcast across all `K` branches on device.
    ///
    /// When `seed` is `Some(s)`, the active forecast seed is set to `s`; when `None`, it resets
    /// to `self.config().seed`.
    pub fn reset_broadcast(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        self.engine.reset_broadcast(frames, context_actions, Some(seed.unwrap_or(self.cfg.seed)))
    }

    /// Broadcast a single-stream [`OmniRolloutState`] across all `K` branches on device with zero
    /// pixel re-encoding and zero mutation of `state`, inheriting `state.seed` and
    /// `state.philox_counter`.
    pub fn reset_from_rollout_state(&mut self, state: &OmniRolloutState) -> Result<()> {
        self.engine.reset_from_rollout_state(state)
    }

    /// Reset from a single `[1, C_z * L, H_op, W_op]` context tensor by tiling across all `K` branches.
    ///
    /// When `seed` is `Some(s)`, the active forecast seed is set to `s`; when `None`, it resets
    /// to `self.config().seed`.
    pub fn reset_tensor_broadcast(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        self.engine.reset_tensor_broadcast(context, Some(seed.unwrap_or(self.cfg.seed)))
    }

    /// Reset from `state` (without mutating `state`) and produce a multimodal [`MultiFutureForecast`]
    /// over `actions`.
    pub fn forecast_from_rollout_state(
        &mut self,
        state: &OmniRolloutState,
        actions: &[Action],
    ) -> Result<MultiFutureForecast> {
        self.engine.reset_from_rollout_state(state)?;
        self.forecast(actions)
    }

    /// Roll out `K` stochastic future trajectories over `actions` (`len == H`), decode per-branch
    /// detections according to [`FutureDecodeSource`], cluster trajectories into [`OutcomeMode`]s,
    /// and compute per-horizon [`HorizonConsensus`] statistics.
    ///
    /// Forks and restores the engine's root state on completion (including on error) so repeated
    /// queries from the same observed context are non-destructive.
    pub fn forecast(&mut self, actions: &[Action]) -> Result<MultiFutureForecast> {
        check_wasm_gpu_readback(self.engine.device(), "MultiFutureForecaster::forecast")?;
        let k = self.cfg.num_futures;
        let h_steps = actions.len();
        let (_, _, op_h, op_w) = self.engine.state().context.dims4()?;
        let ds = self.engine.omni_model().config().effective_downsample();
        let resolution = [(op_w * ds) as u32, (op_h * ds) as u32];

        if h_steps == 0 {
            let branches: Vec<FutureBranch> =
                (0..k).map(|branch_id| FutureBranch { branch_id, steps: Vec::new() }).collect();
            let modes = cluster_trajectories(&branches, resolution, self.cfg.cluster_distance_threshold);
            return Ok(MultiFutureForecast {
                num_futures: k,
                horizon: 0,
                resolution,
                branches,
                modes,
                consensus: Vec::new(),
            });
        }

        let saved = self.engine.fork_state();
        let result = self.forecast_inner(actions, resolution);
        let _ = self.engine.restore_state(&saved);
        result
    }

    fn forecast_inner(&mut self, actions: &[Action], resolution: [u32; 2]) -> Result<MultiFutureForecast> {
        let k = self.cfg.num_futures;
        let h_steps = actions.len();
        let device = self.engine.device();
        let dtype = self.engine.dtype();
        let c_z = self.engine.model().codec().latent_channels();
        let context_len = self.engine.omni_model().config().context_len;
        let (_, _, op_h, op_w) = self.engine.state().context.dims4()?;
        let emit_future = self.cfg.decode_source == FutureDecodeSource::FuturePyramid
            || self.engine.prior_mode() == BatchedPriorMode::FuturePyramidReuse;

        let mut branches: Vec<FutureBranch> =
            (0..k).map(|branch_id| FutureBranch { branch_id, steps: Vec::with_capacity(h_steps) }).collect();
        let mut latent_spreads = Vec::with_capacity(h_steps);
        let mut action_batch = Vec::with_capacity(k);

        let _ng = no_grad();
        for (step_idx, action) in actions.iter().enumerate() {
            action_batch.clear();
            for _ in 0..k {
                action_batch.push(action.clone());
            }
            let st = self.engine.state();
            let mut step_rng = Rng::seed(folo_data::mix_seed(&[st.seed, st.philox_counter, 0x4D55_4C54]));
            let z0 = sample_initial_noise(
                self.cfg.noise_strategy,
                k,
                c_z,
                op_h,
                op_w,
                dtype,
                device,
                &mut step_rng,
            )?;

            let step_cfg = self.cfg.sample;
            let step = self.engine.step_batch_latents_with_z0(&action_batch, &step_cfg, &z0, emit_future)?;

            let latest_frame = || self.engine.state().context.narrow(1, c_z * (context_len - 1), c_z);
            let dets_per_branch: Vec<Vec<Detection>> = match self.cfg.decode_source {
                FutureDecodeSource::ResolvedFrame => {
                    with_autocast(false, || -> Result<Vec<Vec<Detection>>> {
                        let c_last = ensure_tight_dense(&latest_frame()?)?;
                        let (head, _, _) =
                            self.engine.omni_model().forward_vision_inner(&c_last, None, true)?;
                        Ok(head.detections(&self.cfg.nms, self.cfg.iou_alpha)?)
                    })?
                }
                FutureDecodeSource::FuturePyramid => {
                    let fp = step.future_pyramid.as_ref().ok_or_else(|| {
                        OmniError::Invalid(
                            "MultiFutureForecaster: FuturePyramid decode source requested but step omitted future_pyramid"
                                .into(),
                        )
                    })?;
                    self.engine.decode_branch_detections(fp, &self.cfg.nms, self.cfg.iou_alpha)?
                }
            };
            ensure_omni!(
                dets_per_branch.len() == k,
                "MultiFutureForecaster: decoded {} branch detection sets, expected {k}",
                dets_per_branch.len()
            );

            let telemetry = decode_step_scalars_and_spread(
                &step.raw_latents,
                step.reward_tensor.as_ref(),
                step.done_logits.as_ref(),
                k,
                step_idx + 1,
            )?;

            let decoded_frames = if self.cfg.decode_frames {
                // The raw endpoint is still needed for spread. The correction
                // also needs history, so use the frame already fed back.
                let frames_t = if step_cfg.uses_rgb_feedback() {
                    latest_frame()?
                } else {
                    self.engine.decode_latents_with_config(&step.raw_latents, &step_cfg)?
                };
                Some(tensor_neg_one_batch_to_images(&frames_t)?)
            } else {
                None
            };

            latent_spreads.push(telemetry.latent_spread);

            let mut frame_iter = decoded_frames.map(Vec::into_iter);
            for (b_idx, dets) in dets_per_branch.into_iter().enumerate() {
                branches[b_idx].steps.push(FutureStepSample {
                    horizon: step_idx + 1,
                    detections: dets,
                    reward: telemetry.rewards.as_ref().map(|r| r[b_idx]),
                    done_prob: telemetry.done_probs.as_ref().map(|d| d[b_idx]),
                    frame: frame_iter.as_mut().and_then(Iterator::next),
                });
            }
        }

        let modes = cluster_trajectories(&branches, resolution, self.cfg.cluster_distance_threshold);
        let consensus = compute_horizon_consensus(&branches, &latent_spreads, resolution);
        Ok(MultiFutureForecast { num_futures: k, horizon: h_steps, resolution, branches, modes, consensus })
    }
}

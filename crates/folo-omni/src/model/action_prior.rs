//! Optional causal [`ActionPriorHead`] predicting the next action distribution from pooled
//! [`OmniPerceptionContext`], optional spatial memory, and strictly *past-only* action history
//! (`0..L-1`, zero leakage of the current action slot `L-1`).
//!
//! 100% `wasm32-unknown-unknown`-clean, pure `folo_core` + `folo_nn`, zero BatchNorm (`LayerNorm` + `SiLU`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::{Embedding, Forward, LayerNorm, Linear, Module};
use folo_world::WorldActionConfig;

use super::bridge::OmniPerceptionContext;
use super::ops::{match_dtype, spatial_max_safe};
use crate::config::OmniModelConfig;
use crate::engine::helpers::check_wasm_gpu_readback;
use crate::error::{OmniError, Result, bail_omni, ensure_omni};

/// Lower clamp bound on continuous `log_std` for numerically stable NLL and sampling.
pub(crate) const ACTION_PRIOR_LOG_STD_MIN: f32 = -5.0;
/// Upper clamp bound on continuous `log_std` for numerically stable NLL and sampling.
pub(crate) const ACTION_PRIOR_LOG_STD_MAX: f32 = 2.0;
/// Small output projection initialization std so step-0 action priors start near-uniform / zero-mean.
const ACTION_PRIOR_OUT_INIT_STD: f32 = 0.01;

/// Sampling strategy for converting an [`ActionPriorOutput`] into a concrete next action.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum ActionForecastSampling {
    /// Deterministic argmax (discrete) or predicted mean (continuous).
    #[default]
    Greedy,
    /// Stochastic sampling with positive finite `temperature > 0.0` (Gumbel-Max on-device for
    /// discrete; Gaussian `mean + temperature * exp(clamped_log_std) * eps` for continuous).
    Sample {
        /// Positive sampling temperature (`> 0.0`, finite).
        temperature: f32,
    },
}

impl ActionForecastSampling {
    /// Validate that any sampling temperature is finite, strictly positive, and safely bounded
    /// against float overflow in both discrete and continuous sampling.
    pub fn validate(self, caller: &str) -> Result<()> {
        if let Self::Sample { temperature } = self {
            ensure_omni!(
                temperature.is_finite()
                    && temperature > 0.0
                    && (1.0 / temperature).is_finite()
                    && (temperature * ACTION_PRIOR_LOG_STD_MAX.exp()).is_finite()
                    && temperature <= 1e6,
                "{caller}: temperature must be finite, positive, and in supported range (<= 1e6), got {temperature}"
            );
        }
        Ok(())
    }
}

/// Causal next-action distribution emitted by [`ActionPriorHead::forward`].
#[derive(Debug, Clone)]
pub enum ActionPriorOutput {
    /// Unnormalized categorical logits `[B, num_actions]` in `F32`.
    Discrete {
        /// Raw action logits `[B, num_actions]` in `F32`.
        logits: Tensor,
    },
    /// Diagonal Gaussian action prior in `F32`.
    Continuous {
        /// Predicted action mean `[B, dim]` in `F32`.
        mean: Tensor,
        /// Unclamped log standard deviation `[B, dim]` in `F32`.
        log_std: Tensor,
    },
}

impl ActionPriorOutput {
    /// Batch size `B`.
    pub fn batch_size(&self) -> usize {
        match self {
            Self::Discrete { logits } => logits.dims()[0],
            Self::Continuous { mean, .. } => mean.dims()[0],
        }
    }

    /// Device holding the output tensors.
    pub fn device(&self) -> Device {
        match self {
            Self::Discrete { logits } => logits.device(),
            Self::Continuous { mean, .. } => mean.device(),
        }
    }

    /// Convert this distribution into a device-resident single-step action tensor ready for
    /// [`crate::OmniRolloutEngine`] or [`crate::BatchedOmniRolloutEngine`]:
    /// - Discrete: `[B, 1]` `U32` when `use_history == true`, else `[B]` `U32`.
    /// - Continuous: `[B, 1, dim + 1]` `target_dtype` (with trailing `cond_flag = 1.0`) when
    ///   `use_history == true`, else `[B, dim]` `target_dtype`.
    ///
    /// Runs 100% on-device with zero GPU→CPU readbacks.
    pub fn to_action_step_tensor(
        &self,
        sampling: ActionForecastSampling,
        use_history: bool,
        target_dtype: DType,
        rng: Option<&mut Rng>,
    ) -> Result<Tensor> {
        const C: &str = "ActionPriorOutput::to_action_step_tensor";
        sampling.validate(C)?;
        let _ng = no_grad();
        with_autocast(false, || match self {
            Self::Discrete { logits } => {
                let (_, _) = logits.dims2()?;
                let dev = logits.device();
                let scores = match sampling {
                    ActionForecastSampling::Greedy => logits.clone(),
                    ActionForecastSampling::Sample { temperature } => {
                        let r = rng
                            .ok_or_else(|| OmniError::Invalid(format!("{C}: Sample mode requires an Rng")))?;
                        let u = Tensor::rand_uniform_on(logits.dims(), 1e-6, 1.0 - 1e-6, DType::F32, dev, r)?;
                        let gumbel = u.log()?.neg()?.log()?.neg()?;
                        // `argmax(logits + T * g)` is mathematically identical to `argmax(logits / T + g)`
                        // for all `T > 0` while avoiding `1.0 / T` overflow at tiny temperatures.
                        let noise = if (temperature - 1.0).abs() > 1e-7 {
                            gumbel.mul_scalar(temperature)?
                        } else {
                            gumbel
                        };
                        logits.add(&noise)?
                    }
                };
                Ok(scores.argmax(1, use_history)?.to_dtype(DType::U32)?)
            }
            Self::Continuous { mean, log_std } => {
                let (b, dim) = mean.dims2()?;
                let dev = mean.device();
                let act_f32 = match sampling {
                    ActionForecastSampling::Greedy => mean.clone(),
                    ActionForecastSampling::Sample { temperature } => {
                        let r = rng
                            .ok_or_else(|| OmniError::Invalid(format!("{C}: Sample mode requires an Rng")))?;
                        let std = log_std
                            .clamp(ACTION_PRIOR_LOG_STD_MIN, ACTION_PRIOR_LOG_STD_MAX)?
                            .exp()?
                            .mul_scalar(temperature)?;
                        let eps = Tensor::randn_on([b, dim], 0.0, 1.0, DType::F32, dev, r)?;
                        mean.add(&std.mul(&eps)?)?
                    }
                };
                let act = match_dtype(&act_f32, target_dtype)?;
                if use_history {
                    let flag = Tensor::full_with([b, 1], 1.0, target_dtype, dev)?;
                    Ok(Tensor::cat(&[act, flag], 1)?.reshape([b, 1, dim + 1])?)
                } else {
                    Ok(act)
                }
            }
        })
    }

    /// Decode a batch of host [`Action`]s (`len == B`) from this distribution (guarded against
    /// synchronous `wasm32` WebGPU readbacks).
    pub fn to_actions(&self, sampling: ActionForecastSampling, rng: Option<&mut Rng>) -> Result<Vec<Action>> {
        const C: &str = "ActionPriorOutput::to_actions";
        check_wasm_gpu_readback(self.device(), C)?;
        let action_cfg = match self {
            Self::Discrete { logits } => WorldActionConfig::Discrete { num_actions: logits.dims()[1] },
            Self::Continuous { mean, .. } => WorldActionConfig::Continuous { dim: mean.dims()[1] },
        };
        let step_t = self.to_action_step_tensor(sampling, false, DType::F32, rng)?;
        decode_action_step_tensor(&step_t, &action_cfg, C)
    }

    /// Decode a single host [`Action`] from a `B == 1` distribution (guarded against synchronous
    /// `wasm32` WebGPU readbacks).
    pub fn to_action(&self, sampling: ActionForecastSampling, rng: Option<&mut Rng>) -> Result<Action> {
        const C: &str = "ActionPriorOutput::to_action";
        ensure_omni!(self.batch_size() == 1, "{C}: expected batch size 1, got {}", self.batch_size());
        check_wasm_gpu_readback(self.device(), C)?;
        Ok(self.to_actions(sampling, rng)?.pop().expect("single action"))
    }
}

/// Decode a single-step action tensor (discrete `[B]` / `[B, 1]` `U32`, or continuous `[B, dim]` /
/// `[B, 1, dim + 1]`) into host [`Action`] values, guarded against `wasm32` WebGPU readbacks.
pub(crate) fn decode_action_step_tensor(
    step_tensor: &Tensor,
    action_cfg: &WorldActionConfig,
    caller: &str,
) -> Result<Vec<Action>> {
    check_wasm_gpu_readback(step_tensor.device(), caller)?;
    let _ng = no_grad();
    with_autocast(false, || match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let cpu = if step_tensor.device().is_cpu() {
                step_tensor.clone()
            } else {
                step_tensor.to_device(Device::Cpu)?
            };
            let ids = match cpu.dtype() {
                DType::U32 => cpu.to_vec::<u32>()?,
                DType::I64 => cpu
                    .to_vec::<i64>()?
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| {
                        u32::try_from(v).map_err(|_| {
                            OmniError::Invalid(format!(
                                "{caller}: decoded discrete action[{i}] = {v} out of range 0..{num_actions}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<u32>>>()?,
                dt => bail_omni!("{caller}: unexpected discrete action tensor dtype {dt}"),
            };
            for (i, &id) in ids.iter().enumerate() {
                ensure_omni!(
                    (id as usize) < num_actions,
                    "{caller}: decoded discrete action[{i}] = {id} out of range 0..{num_actions}"
                );
            }
            Ok(ids.into_iter().map(Action::Discrete).collect())
        }
        WorldActionConfig::Continuous { dim } => {
            let cpu_f32 = match_dtype(step_tensor, DType::F32)?.to_device(Device::Cpu)?;
            let vals = cpu_f32.to_vec::<f32>()?;
            match *cpu_f32.dims() {
                [b, d] if d == dim => {
                    Ok(vals.chunks_exact(dim).take(b).map(|row| Action::Continuous(row.to_vec())).collect())
                }
                [b, 1, d] if d == dim + 1 => Ok(vals
                    .chunks_exact(dim + 1)
                    .take(b)
                    .map(|row| Action::Continuous(row[..dim].to_vec()))
                    .collect()),
                ref dims => {
                    bail_omni!("{caller}: unexpected continuous step action shape {dims:?} for dim={dim}")
                }
            }
        }
    })
}

enum PastActionEncoder {
    Discrete { emb: Embedding, proj: Linear, num_actions: usize, past_len: usize, slot_dim: usize },
    Continuous { fc1: Linear, fc2: Linear, dim: usize, past_len: usize, slot_dim: usize },
}

impl PastActionEncoder {
    fn new(
        action: &WorldActionConfig,
        context_len: usize,
        cond_dim: usize,
        past_out_dim: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let past_len = context_len - 1;
        let slot_dim = (cond_dim / context_len).max(16);
        let flat_dim = past_len * slot_dim;
        Ok(match *action {
            WorldActionConfig::Discrete { num_actions } => {
                let weight = folo_nn::init::normal([num_actions + 1, slot_dim], 0.5, rng).requires_grad_();
                let emb = Embedding::from_tensor(weight)?;
                let proj = Linear::new(flat_dim, past_out_dim, true, rng);
                Self::Discrete { emb, proj, num_actions, past_len, slot_dim }
            }
            WorldActionConfig::Continuous { dim } => {
                let fc1 = Linear::new(dim + 1, slot_dim, true, rng);
                let fc2 = Linear::new(flat_dim, past_out_dim, true, rng);
                Self::Continuous { fc1, fc2, dim, past_len, slot_dim }
            }
        })
    }

    fn forward(
        &self,
        past_actions: Option<&Tensor>,
        batch: usize,
        context_len: usize,
        target_dtype: DType,
        device: Device,
    ) -> Result<Tensor> {
        match self {
            Self::Discrete { emb, proj, num_actions, past_len, slot_dim } => {
                let seq = match past_actions {
                    None => Tensor::full_with([batch, *past_len], *num_actions as f64, DType::U32, device)?,
                    Some(a) => {
                        ensure_omni!(
                            matches!(a.dtype(), DType::U32 | DType::I64),
                            "ActionPriorHead: discrete past_actions must be U32 or I64, got {}",
                            a.dtype()
                        );
                        let a_dev = if a.device() == device { a.clone() } else { a.to_device(device)? };
                        match a_dev.dims() {
                            [b, l] if *b == batch && *l == *past_len => a_dev,
                            // Strictly slice prefix `0..L-1` so slot `L-1` can never leak.
                            [b, l] if *b == batch && *l == context_len => a_dev.narrow(1, 0, *past_len)?,
                            [b] if *b == batch => Tensor::full_with(
                                [batch, *past_len],
                                *num_actions as f64,
                                DType::U32,
                                device,
                            )?,
                            dims => bail_omni!(
                                "ActionPriorHead: discrete past_actions shape {dims:?} incompatible with batch={batch}, past_len={past_len}, context_len={context_len}"
                            ),
                        }
                    }
                };
                let embedded = emb
                    .forward(&seq.contiguous()?.reshape([batch * past_len])?)?
                    .reshape([batch, past_len * slot_dim])?;
                let out = proj.forward(&embedded)?;
                match_dtype(&out, target_dtype)
            }
            Self::Continuous { fc1, fc2, dim, past_len, slot_dim } => {
                let dt = fc1.weight.dtype();
                let seq = match past_actions {
                    None => Tensor::zeros_with([batch, *past_len, dim + 1], dt, device)?,
                    Some(a) => {
                        let a_dev = if a.device() == device { a.clone() } else { a.to_device(device)? };
                        let a_dt = match_dtype(&a_dev, dt)?;
                        match *a_dt.dims() {
                            [b, l, d] if b == batch && l == *past_len && (d == *dim || d == dim + 1) => {
                                if d == *dim {
                                    let flag = Tensor::full_with([batch, *past_len, 1], 1.0, dt, device)?;
                                    Tensor::cat(&[a_dt, flag], 2)?
                                } else {
                                    a_dt
                                }
                            }
                            // Strictly slice prefix `0..L-1` so slot `L-1` can never leak.
                            [b, l, d] if b == batch && l == context_len && (d == *dim || d == dim + 1) => {
                                let prefix = a_dt.narrow(1, 0, *past_len)?;
                                if d == *dim {
                                    let flag = Tensor::full_with([batch, *past_len, 1], 1.0, dt, device)?;
                                    Tensor::cat(&[prefix, flag], 2)?
                                } else {
                                    prefix
                                }
                            }
                            [b, d] if b == batch && (d == *dim || d == dim + 1) => {
                                Tensor::zeros_with([batch, *past_len, dim + 1], dt, device)?
                            }
                            ref dims => bail_omni!(
                                "ActionPriorHead: continuous past_actions shape {dims:?} incompatible with batch={batch}, past_len={past_len}, dim={dim}"
                            ),
                        }
                    }
                };
                let flat = seq.contiguous()?.reshape([batch * past_len, dim + 1])?;
                let h = fc1.forward(&flat)?.silu()?.reshape([batch, past_len * slot_dim])?;
                let out = fc2.forward(&h)?;
                match_dtype(&out, target_dtype)
            }
        }
    }
}

impl Module for PastActionEncoder {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::Discrete { emb, proj, .. } => {
                f("emb", emb);
                f("proj", proj);
            }
            Self::Continuous { fc1, fc2, .. } => {
                f("fc1", fc1);
                f("fc2", fc2);
            }
        }
    }
}

enum ActionPriorOut {
    Discrete { logits_out: Linear },
    Continuous { mean_out: Linear, log_std_out: Linear },
}

fn small_out_linear(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Result<Linear> {
    let w = Tensor::randn([out_dim, in_dim], 0.0, ACTION_PRIOR_OUT_INIT_STD, rng).requires_grad_();
    let b = Tensor::zeros([out_dim]).requires_grad_();
    Ok(Linear::from_tensors(w, Some(b))?)
}

/// Optional causal action-prior head predicting the next action distribution from pooled
/// [`OmniPerceptionContext`] (`GAP(n3)`, `GMP(n3)`, `GAP(s3)`, `GMP(s3)`, `GAP(|delta_n3|)`,
/// `scene_vec`), optional `GAP(memory)`, and encoded *past-only* action history (`0..L-1`).
pub struct ActionPriorHead {
    /// First MLP projection (`in_dim -> cond_dim`).
    pub fc1: Linear,
    /// First LayerNorm (`cond_dim`).
    pub norm1: LayerNorm,
    /// Second MLP projection (`cond_dim -> cond_dim`).
    pub fc2: Linear,
    /// Second LayerNorm (`cond_dim`).
    pub norm2: LayerNorm,
    past_enc: Option<PastActionEncoder>,
    out: ActionPriorOut,
    neck_c3: usize,
    num_classes: usize,
    scene_dim: usize,
    memory_channels: usize,
    context_len: usize,
}

impl ActionPriorHead {
    /// Exact input feature width of `fc1` for a given [`OmniModelConfig`].
    pub const fn input_dim(config: &OmniModelConfig) -> usize {
        let spec = config.scale.spec();
        let perc_dim = 3 * spec.neck[0] + 2 * config.num_classes + 2 * spec.encoder[5];
        let past_len = config.context_len.saturating_sub(1);
        let past_out_dim = if past_len > 0 {
            let half = spec.cond_dim / 2;
            if half > 16 { half } else { 16 }
        } else {
            0
        };
        perc_dim + config.memory_channels + past_out_dim
    }

    /// Construct a new [`ActionPriorHead`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let neck_c3 = spec.neck[0];
        let scene_dim = 2 * spec.encoder[5];
        let hidden_dim = spec.cond_dim;
        let past_len = config.context_len.saturating_sub(1);
        let past_out_dim = if past_len > 0 { (spec.cond_dim / 2).max(16) } else { 0 };
        let past_enc = if past_len > 0 {
            Some(PastActionEncoder::new(
                &config.action,
                config.context_len,
                spec.cond_dim,
                past_out_dim,
                rng,
            )?)
        } else {
            None
        };
        let in_dim = Self::input_dim(config);
        let fc1 = Linear::new(in_dim, hidden_dim, true, rng);
        let norm1 = LayerNorm::new(hidden_dim)?;
        let fc2 = Linear::new(hidden_dim, hidden_dim, true, rng);
        let norm2 = LayerNorm::new(hidden_dim)?;
        let out = match config.action {
            WorldActionConfig::Discrete { num_actions } => {
                ActionPriorOut::Discrete { logits_out: small_out_linear(num_actions, hidden_dim, rng)? }
            }
            WorldActionConfig::Continuous { dim } => ActionPriorOut::Continuous {
                mean_out: small_out_linear(dim, hidden_dim, rng)?,
                log_std_out: small_out_linear(dim, hidden_dim, rng)?,
            },
        };
        Ok(Self {
            fc1,
            norm1,
            fc2,
            norm2,
            past_enc,
            out,
            neck_c3,
            num_classes: config.num_classes,
            scene_dim,
            memory_channels: config.memory_channels,
            context_len: config.context_len,
        })
    }

    /// Floating weight dtype of this head (`F32` or `F16`).
    pub fn weight_dtype(&self) -> DType {
        self.fc1.weight.dtype()
    }

    /// Predict the causal next-action distribution from shared `ctx`, optional spatial `memory`,
    /// and optional *past-only* action history (`0..L-1`).
    pub fn forward(
        &self,
        ctx: &OmniPerceptionContext,
        memory: Option<&Tensor>,
        past_actions: Option<&Tensor>,
    ) -> Result<ActionPriorOutput> {
        let (b, cn3, h3, w3) = ctx.n3.dims4()?;
        let (bs3, cs3, hs3, ws3) = ctx.s3.dims4()?;
        let (bd3, cd3, hd3, wd3) = ctx.delta_n3.dims4()?;
        let (bsv, dsv) = ctx.scene_vec.dims2()?;
        ensure_omni!(
            cn3 == self.neck_c3
                && cs3 == self.num_classes
                && cd3 == self.neck_c3
                && (bs3, hs3, ws3) == (b, h3, w3)
                && (bd3, hd3, wd3) == (b, h3, w3)
                && bsv == b
                && dsv == self.scene_dim,
            "ActionPriorHead: perception context mismatch (n3={:?}, s3={:?}, delta_n3={:?}, scene_vec={:?})",
            ctx.n3.dims(),
            ctx.s3.dims(),
            ctx.delta_n3.dims(),
            ctx.scene_vec.dims()
        );

        let dev = ctx.n3.device();
        let w_dt = self.weight_dtype();
        let gap_n3 = match_dtype(&ctx.n3.mean([2, 3], false)?, w_dt)?;
        let gmp_n3 = spatial_max_safe(&ctx.n3, w_dt)?;
        let gap_s3 = match_dtype(&ctx.s3.mean([2, 3], false)?, w_dt)?;
        let gmp_s3 = spatial_max_safe(&ctx.s3, w_dt)?;
        let gap_dn3 = match_dtype(&ctx.delta_n3.abs()?.mean([2, 3], false)?, w_dt)?;
        let scene = match_dtype(&ctx.scene_vec, w_dt)?;

        let mut parts: Vec<Tensor> = Vec::with_capacity(8);
        parts.extend([gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, scene]);

        if self.memory_channels > 0 {
            let mem_gap = match memory {
                Some(m) => {
                    let (bm, cm, _, _) = m.dims4()?;
                    ensure_omni!(
                        bm == b && cm == self.memory_channels,
                        "ActionPriorHead: memory shape {:?} incompatible with batch={b}, memory_channels={}",
                        m.dims(),
                        self.memory_channels
                    );
                    match_dtype(&m.mean([2, 3], false)?, w_dt)?
                }
                None => Tensor::zeros_with([b, self.memory_channels], w_dt, dev)?,
            };
            parts.push(mem_gap);
        } else if let Some(m) = memory {
            bail_omni!(
                "ActionPriorHead: unexpected memory tensor {:?} for stateless model (memory_channels = 0)",
                m.dims()
            );
        }

        if let Some(ref enc) = self.past_enc {
            parts.push(enc.forward(past_actions, b, self.context_len, w_dt, dev)?);
        }

        let feat = Tensor::cat(&parts, 1)?;
        let h = self.norm1.forward(&self.fc1.forward(&feat)?)?.silu()?;
        let h = self.norm2.forward(&self.fc2.forward(&h)?)?.silu()?;

        match &self.out {
            ActionPriorOut::Discrete { logits_out } => {
                let logits = logits_out.forward(&h)?;
                let logits_f32 = with_autocast(false, || match_dtype(&logits, DType::F32))?;
                Ok(ActionPriorOutput::Discrete { logits: logits_f32 })
            }
            ActionPriorOut::Continuous { mean_out, log_std_out } => {
                let mean = mean_out.forward(&h)?;
                let log_std = log_std_out.forward(&h)?;
                let (mean_f32, log_std_f32) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
                    Ok((match_dtype(&mean, DType::F32)?, match_dtype(&log_std, DType::F32)?))
                })?;
                Ok(ActionPriorOutput::Continuous { mean: mean_f32, log_std: log_std_f32 })
            }
        }
    }
}

impl Module for ActionPriorHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("fc1", &self.fc1);
        f("norm1", &self.norm1);
        f("fc2", &self.fc2);
        f("norm2", &self.norm2);
        if let Some(ref enc) = self.past_enc {
            f("past_enc", enc);
        }
        match &self.out {
            ActionPriorOut::Discrete { logits_out } => {
                f("logits_out", logits_out);
            }
            ActionPriorOut::Continuous { mean_out, log_std_out } => {
                f("mean_out", mean_out);
                f("log_std_out", log_std_out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_temperature_extremes_and_i64_decode_range_checks() {
        for bad_t in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e7] {
            assert!(
                ActionForecastSampling::Sample { temperature: bad_t }.validate("test").is_err(),
                "temperature {bad_t} must be rejected"
            );
        }

        // Tiny positive temperature (1e-20) must not overflow `1.0 / T` and must stay finite.
        let logits = Tensor::from_slice(&[0.2f32, 1.5, -0.3, 0.1, 0.9, -0.2], [2, 3]).unwrap();
        let disc_out = ActionPriorOutput::Discrete { logits };
        let step_d = disc_out
            .to_action_step_tensor(
                ActionForecastSampling::Sample { temperature: 1e-20 },
                false,
                DType::F32,
                Some(&mut Rng::seed(7)),
            )
            .unwrap();
        assert_eq!(step_d.to_vec::<u32>().unwrap(), vec![1, 1]);

        let mean = Tensor::from_slice(&[0.25f32, -0.5], [1, 2]).unwrap();
        let log_std = Tensor::from_slice(&[0.0f32, 0.0], [1, 2]).unwrap();
        let cont_out = ActionPriorOutput::Continuous { mean, log_std };
        let step_c = cont_out
            .to_action_step_tensor(
                ActionForecastSampling::Sample { temperature: 1e-20 },
                false,
                DType::F32,
                Some(&mut Rng::seed(8)),
            )
            .unwrap();
        assert!(step_c.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

        // `decode_action_step_tensor` must validate `I64` range strictly (no silent wraparound).
        let disc_cfg = WorldActionConfig::Discrete { num_actions: 4 };
        let ok_i64 = Tensor::from_vec(vec![0i64, 3i64], [2]).unwrap();
        assert_eq!(
            decode_action_step_tensor(&ok_i64, &disc_cfg, "test").unwrap(),
            vec![Action::Discrete(0), Action::Discrete(3)]
        );
        for bad in [vec![-1i64, 0], vec![0, 4], vec![i64::MAX, 0], vec![i64::MIN, 0]] {
            let t = Tensor::from_vec(bad.clone(), [2]).unwrap();
            assert!(
                decode_action_step_tensor(&t, &disc_cfg, "test").is_err(),
                "out-of-range I64 {bad:?} must fail"
            );
        }
    }
}

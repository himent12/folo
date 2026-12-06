//! Shared single-stream [`RolloutState`] initialization, stepping, and closed-loop observation
//! grounding helpers used by `play` and `dream` without duplicating model weights.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::{Image, mix_seed, world::Action};
use folo_world::{
    Result, RolloutState, RolloutStep, SampleConfig, WorldActionConfig, WorldError, WorldModel,
    image_to_neg_one_tensor, images_to_context_tensor, neg_one_tensor_to_image,
    sample_next_frame_from_noise_with_memory, symexp_f32,
};

/// Decoded single-step prediction returned by [`step_rollout_state`].
pub struct DecodedStep {
    pub frame: Image,
    pub reward: Option<f32>,
    pub done_prob: Option<f32>,
}

fn encode_single_frame<W: WorldModel>(
    model: &W,
    img: &Image,
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let codec = model.codec();
    let rgb = image_to_neg_one_tensor(img, device, dtype)?;
    if codec.is_pixel_identity() {
        return Ok(rgb);
    }
    let _ng = no_grad();
    let pixels_01 = rgb.add_scalar(1.0)?.mul_scalar(0.5)?;
    codec.encode(&pixels_01)
}

fn build_action_slot(
    cfg: &WorldActionConfig,
    action: &Action,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    match (cfg, action) {
        (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
            if (*idx as usize) >= *num_actions {
                return Err(WorldError::Invalid(format!(
                    "discrete action {idx} out of range 0..{num_actions}"
                )));
            }
            let shape = if use_history { vec![1, 1] } else { vec![1] };
            Ok(Tensor::full_with(shape, f64::from(*idx), DType::U32, device)?)
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            if vals.len() != *dim {
                return Err(WorldError::Invalid(format!(
                    "continuous action len {} != model dim {dim}",
                    vals.len()
                )));
            }
            let mut t = if use_history {
                let mut v = Vec::with_capacity(*dim + 1);
                v.extend_from_slice(vals);
                v.push(1.0);
                Tensor::from_vec(v, [1, 1, *dim + 1])?
            } else {
                Tensor::from_slice(vals, [1, *dim])?
            };
            if dtype != DType::F32 {
                t = t.to_dtype(dtype)?;
            }
            if !device.is_cpu() {
                t = t.to_device(device)?;
            }
            Ok(t)
        }
        (c, a) => Err(WorldError::Invalid(format!("action {a:?} incompatible with model config {c:?}"))),
    }
}

/// Build an initial [`RolloutState`] from chronological RGB `frames` and `context_actions`.
pub fn init_rollout_state<W: WorldModel>(
    model: &W,
    frames: &[Image],
    context_actions: &[Action],
    seed: u64,
) -> Result<RolloutState> {
    let device = model.device();
    let dtype = model.weight_dtype();
    let cfg = model.config();
    let codec = model.codec();
    let c_z = codec.latent_channels();
    let ds = codec.spatial_downsample();
    let [w, h] = cfg.image_size;
    let lh = (h as usize) / ds;
    let lw = (w as usize) / ds;

    let ctx_rgb = images_to_context_tensor(frames, cfg.context_len, cfg.image_size, device, dtype)?;
    let context = if codec.is_pixel_identity() {
        ctx_rgb
    } else {
        let _ng = no_grad();
        let pixels_01 = ctx_rgb
            .reshape([cfg.context_len, 3, h as usize, w as usize])?
            .add_scalar(1.0)?
            .mul_scalar(0.5)?;
        codec.encode(&pixels_01)?.reshape([1, c_z * cfg.context_len, lh, lw])?
    };

    let mut action_history = match cfg.action {
        WorldActionConfig::Discrete { num_actions } => {
            Tensor::full_with([1, cfg.context_len], num_actions as f64, DType::U32, device)?
        }
        WorldActionConfig::Continuous { dim } => {
            Tensor::zeros_with([1, cfg.context_len, dim + 1], dtype, device)?
        }
    };
    let keep = context_actions.len().min(cfg.context_len.saturating_sub(1));
    if keep > 0 {
        let tail_start = context_actions.len() - keep;
        for a in &context_actions[tail_start..] {
            let slot = build_action_slot(&cfg.action, a, true, dtype, device)?;
            let tail = action_history.narrow(1, 1, cfg.context_len - 1)?;
            action_history = Tensor::cat(&[tail, slot], 1)?;
        }
    }

    let memory = match model.memory_shape(1, [lh, lw]) {
        Some(shape) => Some(Tensor::zeros_with(shape, dtype, device)?),
        None => None,
    };

    Ok(RolloutState { context, action_history, memory, step: 0, seed, rng_counter: 0 })
}

/// Advance `state` by one imagined world-model step under `action`, decoding the RGB frame,
/// predicted scalar reward, and predicted termination probability.
pub fn step_rollout_state<W: WorldModel>(
    model: &W,
    state: &mut RolloutState,
    action: &Action,
    sample_cfg: &SampleConfig,
) -> Result<DecodedStep> {
    let _ng = no_grad();
    with_autocast(false, || -> Result<DecodedStep> {
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let codec = model.codec();
        let c_z = codec.latent_channels();
        let (_, _, h, w) = state.context.dims4()?;

        let z0 = if sample_cfg.deterministic_init {
            Tensor::zeros_with([1, c_z, h, w], dtype, device)?
        } else {
            let mut rng = Rng::seed(mix_seed(&[state.seed, state.rng_counter, 0x574F_524C]));
            Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng)?
        };
        let use_history = model.supports_action_history() && cfg.context_len > 1;
        let act_slot = build_action_slot(&cfg.action, action, use_history, dtype, device)?;
        let full_action = if use_history {
            let tail = state.action_history.narrow(1, 1, cfg.context_len - 1)?;
            Tensor::cat(&[tail, act_slot], 1)?
        } else {
            act_slot
        };

        let sampled = sample_next_frame_from_noise_with_memory(
            model,
            &state.context,
            &full_action,
            &z0,
            state.memory.as_ref(),
            sample_cfg,
        )?;
        let rgb = if codec.is_pixel_identity() {
            sampled.frame.clone()
        } else {
            codec.decode(&sampled.frame)?.mul_scalar(2.0)?.sub_scalar(1.0)?
        };
        let frame = neg_one_tensor_to_image(&rgb)?;

        let reward = match sampled.reward {
            Some(ref r) => {
                let v = r.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
                Some(symexp_f32(v.first().copied().unwrap_or(0.0)))
            }
            None => None,
        };
        let done_prob = match sampled.done_logits {
            Some(ref d) => {
                let v = d.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
                if v.len() == 2 { RolloutStep::done_prob_from_logits(v[0], v[1]).ok() } else { None }
            }
            None => None,
        };

        state.context = if cfg.context_len > 1 {
            let tail = state.context.narrow(1, c_z, c_z * (cfg.context_len - 1))?;
            Tensor::cat(&[tail, sampled.frame], 1)?
        } else {
            sampled.frame
        };
        if use_history {
            state.action_history = full_action;
        }
        state.memory = sampled.memory;
        state.step += 1;
        state.rng_counter += 1;

        Ok(DecodedStep { frame, reward, done_prob })
    })
}

/// Advance recurrent spatial memory for one action without running VAE pixel decoding or host RGB
/// readbacks (used by closed-loop `play` when `--html-out` is unset on stateful ConvGRU models).
pub fn advance_state_memory_only<W: WorldModel>(
    model: &W,
    state: &RolloutState,
    action: &Action,
    sample_cfg: &SampleConfig,
) -> Result<Option<Tensor>> {
    if state.memory.is_none() {
        return Ok(None);
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Option<Tensor>> {
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let c_z = model.codec().latent_channels();
        let (_, _, h, w) = state.context.dims4()?;
        let z0 = if sample_cfg.deterministic_init {
            Tensor::zeros_with([1, c_z, h, w], dtype, device)?
        } else {
            let mut rng = Rng::seed(mix_seed(&[state.seed, state.rng_counter, 0x574F_524C]));
            Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng)?
        };
        let use_history = model.supports_action_history() && cfg.context_len > 1;
        let act_slot = build_action_slot(&cfg.action, action, use_history, dtype, device)?;
        let full_action = if use_history {
            let tail = state.action_history.narrow(1, 1, cfg.context_len - 1)?;
            Tensor::cat(&[tail, act_slot], 1)?
        } else {
            act_slot
        };
        let sampled = sample_next_frame_from_noise_with_memory(
            model,
            &state.context,
            &full_action,
            &z0,
            state.memory.as_ref(),
            sample_cfg,
        )?;
        Ok(sampled.memory)
    })
}

/// Ground `state` with a real observation `real_frame`, the `taken_action`, and an optional updated
/// recurrent spatial `next_memory` for closed-loop MPC play.
pub fn sync_state_with_real_observation<W: WorldModel>(
    model: &W,
    state: &mut RolloutState,
    real_frame: &Image,
    taken_action: &Action,
    next_memory: Option<Tensor>,
) -> Result<()> {
    let device = model.device();
    let dtype = model.weight_dtype();
    let cfg = model.config();
    let c_z = model.codec().latent_channels();
    let encoded = encode_single_frame(model, real_frame, device, dtype)?;
    state.context = if cfg.context_len > 1 {
        let tail = state.context.narrow(1, c_z, c_z * (cfg.context_len - 1))?;
        Tensor::cat(&[tail, encoded], 1)?
    } else {
        encoded
    };
    if cfg.context_len > 1 {
        let slot = build_action_slot(&cfg.action, taken_action, true, dtype, device)?;
        let tail = state.action_history.narrow(1, 1, cfg.context_len - 1)?;
        state.action_history = Tensor::cat(&[tail, slot], 1)?;
    }
    if state.memory.is_some() && next_memory.is_some() {
        state.memory = next_memory;
    }
    state.step += 1;
    state.rng_counter += 1;
    Ok(())
}

//! Sequence-batch unpacking and multi-step autoregressive Self-Forcing context substitution for
//! [`super::WorldTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::SequenceBatch;

use crate::config::{WorldActionConfig, WorldModelConfig};
use crate::error::{Result, WorldError};
use crate::model::WorldModel;

/// Unpacked `(x1, context, action, reward, done)` tensors for one training microbatch.
pub(super) type UnpackedBatch = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

/// Preceding-step context/action inputs and per-sample eligibility masks for `K`-step Self-Forcing
/// (`1 <= K <= context_len`).
pub(super) struct SelfForcingChain {
    /// Initial context `[B, C_z * L, H, W]` at the start of the `K`-step chain (`K = actions.len()`).
    pub init_ctx: Tensor,
    /// Action history tensor `[B, L]` / `[B, L, dim + 1]` for each autoregressive step `0..K`.
    pub actions: Vec<Tensor>,
    /// Per-sample eligibility weights `[B]` for each step `0..K` (`1.0` = valid non-boundary step).
    pub masks: Vec<Vec<f32>>,
}

/// Unpack the target transition `(x1, ctx, act, rew, done)` starting at `prefix_offset` from `batch`.
///
/// Supports both pixel-space batches (`C == 3`) and pre-encoded latent batches (`C == cfg.latent_channels`).
/// Direct callers (`prefix_offset = 0`) always supervise the first target frame (`frames[L]`),
/// preserving backwards compatibility for arbitrary `T >= L + 1` batches. When the trainer-owned
/// loader requests `prefix_offset` preceding context frames (`1..=L`, keeping `rollout_len = 1`
/// so episode-final terminal transitions remain included), `want_sf = true` also extracts the
/// preceding `K = prefix_offset.min(L)` Self-Forcing chain.
#[allow(clippy::too_many_arguments)]
pub(super) fn unpack_batch(
    batch: &SequenceBatch,
    cfg: &WorldModelConfig,
    prefix_offset: usize,
    has_rewards: bool,
    has_dones: bool,
    want_sf: bool,
    device: Device,
) -> Result<(UnpackedBatch, Option<SelfForcingChain>)> {
    let [b, t, c, h, w] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    if c != c_z || t < prefix_offset + l + 1 {
        return Err(WorldError::Invalid(format!(
            "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, prefix_offset={prefix_offset}",
            batch.shape
        )));
    }
    if batch.frames.is_empty() {
        return Err(WorldError::Invalid("WorldTrainer requires float frames (`u8_frames = false`)".into()));
    }

    let offset = prefix_offset;
    let steps = t - 1;
    let frame_elems = c_z * h * w;
    let ctx_elems = l * frame_elems;
    let act_step = offset + l - 1;

    let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
    let mut x1_buf = Vec::with_capacity(b * frame_elems);
    for bi in 0..b {
        let base = bi * t * frame_elems + offset * frame_elems;
        ctx_buf.extend_from_slice(&batch.frames[base..base + ctx_elems]);
        let x1_off = base + ctx_elems;
        x1_buf.extend_from_slice(&batch.frames[x1_off..x1_off + frame_elems]);
    }

    let mut ctx = Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, c_z, h, w])?;
    let mut act = pack_action_window(batch, &cfg.action, b, l, steps, offset, true)?;

    let mut rew = if cfg.predict_reward_done && has_rewards {
        let mut r = Vec::with_capacity(b);
        for bi in 0..b {
            r.push(batch.rewards[bi * steps + act_step]);
        }
        Some(Tensor::from_vec(r, [b])?)
    } else {
        None
    };
    let mut done = if cfg.predict_reward_done && has_dones {
        let mut d = Vec::with_capacity(b);
        for bi in 0..b {
            d.push(u8::from(batch.dones[bi * steps + act_step] == 1));
        }
        Some(Tensor::from_vec(d, [b])?)
    } else {
        None
    };

    let sf_steps = if want_sf { offset.min(l) } else { 0 };
    let sf_chain = if sf_steps >= 1 {
        let start_off = offset - sf_steps;
        let mut masks = vec![vec![0.0f32; b]; sf_steps];
        let mut any_valid = false;
        // Propagate validity backward from the most recent chain step (`sf_steps - 1`) down to `0`
        // so any left-padded (`step_mask == 0`) or episode-boundary (`dones != 0`) transition masks
        // out all earlier chain steps on that lane, ensuring the self-forced suffix is always a
        // contiguous valid non-boundary span ending at slot `L - 1`.
        let mut lane_valid = vec![true; b];
        for k in (0..sf_steps).rev() {
            let step_idx = start_off + k + l - 1;
            for bi in 0..b {
                let idx = bi * steps + step_idx;
                let step_ok = batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                let not_done = batch.dones.get(idx).copied().unwrap_or(0) == 0;
                if !(step_ok && not_done) {
                    lane_valid[bi] = false;
                }
                if lane_valid[bi] {
                    masks[k][bi] = 1.0f32;
                    any_valid = true;
                }
            }
        }
        if any_valid {
            let mut init_buf = Vec::with_capacity(b * ctx_elems);
            for bi in 0..b {
                let base = bi * t * frame_elems + start_off * frame_elems;
                init_buf.extend_from_slice(&batch.frames[base..base + ctx_elems]);
            }
            let mut init_ctx = Tensor::from_vec(init_buf, [b, c_z * l, h, w])?;
            if !device.is_cpu() {
                init_ctx = init_ctx.to_device(device)?;
            }
            let mut actions = Vec::with_capacity(sf_steps);
            for k in 0..sf_steps {
                let mut a_k = pack_action_window(batch, &cfg.action, b, l, steps, start_off + k, false)?;
                if !device.is_cpu() {
                    a_k = a_k.to_device(device)?;
                }
                actions.push(a_k);
            }
            Some(SelfForcingChain { init_ctx, actions, masks })
        } else {
            None
        }
    } else {
        None
    };

    if !device.is_cpu() {
        ctx = ctx.to_device(device)?;
        x1 = x1.to_device(device)?;
        act = act.to_device(device)?;
        rew = rew.map(|t| t.to_device(device)).transpose()?;
        done = done.map(|t| t.to_device(device)).transpose()?;
    }
    Ok(((x1, ctx, act, rew, done), sf_chain))
}

/// Roll out `chain` (`1..=L` detached `no_grad` 1-step `t = 0` predictions) and substitute the
/// final `K` context slots `[L - K .. L]` of `gt_ctx` for every eligible sample (`mask[bi] == 1.0`).
///
/// When `K == 1`, preserves exact bit-for-bit single-step RNG and tensor behavior. When `K > 1`,
/// compacts each chain step to its eligible non-boundary lanes (skipping steps with zero eligible
/// lanes) and feeds each step's predicted frame into the sliding context window so the model trains
/// directly on `K`-step compounding autoregressive drift.
///
/// Pixel-space predictions (`!model.config().latent_space`) are clamped to `[-1, 1]`; latent-space
/// Gaussian latents (`model.config().latent_space == true`) remain unclamped.
pub(super) fn apply_self_forcing<W: WorldModel + ?Sized>(
    model: &W,
    gt_ctx: &Tensor,
    chain: &SelfForcingChain,
    amp: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    let k_steps = chain.actions.len();
    debug_assert_eq!(cc, c_z * l);
    debug_assert!(k_steps >= 1 && k_steps <= l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let mut cur_ctx = chain.init_ctx.clone();

    if k_steps == 1 {
        let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let tau_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let z0 = Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let pred = {
            let _amp = amp.then(folo_core::autocast);
            model.predict_velocity(&z0, &cur_ctx, &t_zero, &tau_zero, &chain.actions[0])?
        };
        let v_f32 = if pred.velocity.dtype() == DType::F32 {
            pred.velocity
        } else {
            pred.velocity.to_dtype(DType::F32)?
        };
        // At t = 0, 1-step Euler integrates x1_hat = z0 + 1.0 * v_theta(z0, cur_ctx, 0, 0, act).
        // Latent-space Gaussian latents must remain unclamped; only pixel-space frames live in [-1, 1].
        let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };
        let gt_frame = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
        let mask_cpu = Tensor::from_slice(&chain.masks[0], [b, 1, 1, 1])?;
        let mask_4d = if device.is_cpu() { mask_cpu } else { mask_cpu.to_device(device)? };
        let keep_gt = mask_4d.rsub_scalar(1.0)?;
        let next_frame = x_self.mul(&mask_4d)?.add(&gt_frame.mul(&keep_gt)?)?;

        return if l == 1 {
            Ok(next_frame)
        } else {
            let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
            Ok(Tensor::cat(&[tail, next_frame], 1)?)
        };
    }

    for step in 0..k_steps {
        // Ground-truth frame corresponding to this step lives at slot `l - k_steps + step` of `gt_ctx`.
        let gt_slot = l - k_steps + step;
        let gt_frame = gt_ctx.narrow(1, c_z * gt_slot, c_z)?;
        let selected_lanes: Vec<u32> = chain.masks[step]
            .iter()
            .enumerate()
            .filter_map(|(bi, &m)| (m > 0.0).then_some(bi as u32))
            .collect();

        let next_frame = if selected_lanes.is_empty() {
            gt_frame
        } else {
            let k_sel = selected_lanes.len();
            let all_selected = k_sel == b;
            let (in_ctx, in_act) = if all_selected {
                (cur_ctx.clone(), chain.actions[step].clone())
            } else {
                let sel_cpu = Tensor::from_slice(&selected_lanes, [k_sel])?;
                let sel_idx = if device.is_cpu() { sel_cpu } else { sel_cpu.to_device(device)? };
                (cur_ctx.index_select(0, &sel_idx)?, chain.actions[step].index_select(0, &sel_idx)?)
            };
            let t_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
            let tau_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
            let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
            let pred = {
                let _amp = amp.then(folo_core::autocast);
                model.predict_velocity(&z0, &in_ctx, &t_zero, &tau_zero, &in_act)?
            };
            let v_f32 = if pred.velocity.dtype() == DType::F32 {
                pred.velocity
            } else {
                pred.velocity.to_dtype(DType::F32)?
            };
            // At t = 0, 1-step Euler integrates x1_hat = z0 + 1.0 * v_theta(z0, cur_ctx, 0, 0, act).
            // Latent-space Gaussian latents must remain unclamped; only pixel-space frames live in [-1, 1].
            let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

            if all_selected {
                x_self
            } else {
                let gt_f32 =
                    if gt_frame.dtype() == DType::F32 { gt_frame } else { gt_frame.to_dtype(DType::F32)? };
                let mut merge: Vec<u32> = (0..b as u32).collect();
                for (pos, &lane) in selected_lanes.iter().enumerate() {
                    merge[lane as usize] = (b + pos) as u32;
                }
                let merge_cpu = Tensor::from_slice(&merge, [b])?;
                let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
                Tensor::cat(&[gt_f32, x_self], 0)?.index_select(0, &merge_idx)?
            }
        };

        cur_ctx = if l == 1 {
            next_frame
        } else {
            let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
            Tensor::cat(&[tail, next_frame], 1)?
        };
    }

    Ok(cur_ctx)
}

fn pack_action_window(
    batch: &SequenceBatch,
    action_cfg: &WorldActionConfig,
    b: usize,
    l: usize,
    steps: usize,
    offset: usize,
    force_last_valid: bool,
) -> Result<Tensor> {
    match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for bi in 0..b {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    let valid = (force_last_valid && slot + 1 == l)
                        || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx });
                }
            }
            Ok(Tensor::from_vec(a, [b, l])?)
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for bi in 0..b {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    let valid = (force_last_valid && slot + 1 == l)
                        || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    if valid {
                        let off = idx * dim;
                        a.extend_from_slice(&batch.actions_continuous[off..off + dim]);
                        a.push(1.0);
                    } else {
                        a.extend(std::iter::repeat_n(0.0f32, dim + 1));
                    }
                }
            }
            Ok(Tensor::from_vec(a, [b, l, dim + 1])?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{WorldModelConfig, WorldScale};
    use crate::model::FlowWorldModel;

    #[test]
    fn unpack_batch_masks_padded_step_mask_slots_to_null_tokens() {
        let frames = vec![0.0f32; 4 * 3 * 8 * 8];
        let step_mask = vec![0u8, 1, 1];
        let batch_disc = SequenceBatch {
            frames: frames.clone(),
            frames_u8: Vec::new(),
            shape: [1, 4, 3, 8, 8],
            actions_discrete: vec![2, 1, 3],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: vec![0.0; 3],
            dones: vec![0u8; 3],
            frame_mask: vec![0, 1, 1, 1],
            step_mask: step_mask.clone(),
            meta: Vec::new(),
        };
        let cfg_d = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            3,
            WorldActionConfig::Discrete { num_actions: 5 },
        );
        let ((_, _, act_d, _, _), prev_d) =
            unpack_batch(&batch_disc, &cfg_d, 0, false, false, true, Device::Cpu).unwrap();
        assert!(prev_d.is_none());
        assert_eq!(act_d.dims(), [1, 3]);
        assert_eq!(act_d.to_vec::<u32>().unwrap(), vec![5, 1, 3]);

        let batch_cont = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [1, 4, 3, 8, 8],
            actions_discrete: Vec::new(),
            actions_continuous: vec![0.9, -0.8, 0.25, -0.5, 0.1, 0.2],
            action_dim: 2,
            rewards: vec![0.0; 3],
            dones: vec![0u8; 3],
            frame_mask: vec![0, 1, 1, 1],
            step_mask,
            meta: Vec::new(),
        };
        let cfg_c =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 3, WorldActionConfig::Continuous { dim: 2 });
        let ((_, _, act_c, _, _), _) =
            unpack_batch(&batch_cont, &cfg_c, 0, false, false, false, Device::Cpu).unwrap();
        assert_eq!(act_c.dims(), [1, 3, 3]);
        assert_eq!(act_c.to_vec::<f32>().unwrap(), vec![0.0, 0.0, 0.0, 0.25, -0.5, 1.0, 0.1, 0.2, 1.0]);
    }

    #[test]
    fn self_forcing_two_step_chain_preserves_terminal_and_skips_padded_steps() {
        // L = 2, T = L + 3 = 5 frames per sample (`prefix_offset = 2`, 2-step chain), B = 2:
        // sample 0: all steps valid, target step terminates (dones[3] = 1) -> both steps eligible!
        // sample 1: only final step valid (step_mask = [0, 0, 0, 1]) -> both chain steps masked to 0.0!
        let plane = 3 * 8 * 8;
        let mut frames = Vec::with_capacity(2 * 5 * plane);
        for bi in 0..2 {
            for fi in 0..5 {
                frames.extend(std::iter::repeat_n((bi * 5 + fi) as f32 * 0.1, plane));
            }
        }
        let batch = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [2, 5, 3, 8, 8],
            actions_discrete: vec![0, 1, 2, 3, 0, 0, 0, 2],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: vec![0.0, 0.0, 0.5, -1.0, 0.0, 0.0, 0.0, 1.0],
            dones: vec![0, 0, 0, 1, 0, 0, 0, 0],
            frame_mask: vec![1, 1, 1, 1, 1, 0, 0, 0, 1, 1],
            step_mask: vec![1, 1, 1, 1, 0, 0, 0, 1],
            meta: Vec::new(),
        };
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_reward_done(true);

        // Direct caller (`prefix_offset = 0`) on a T = 5 rollout batch supervises the first target (f2 = 0.2).
        let ((x1_p0, _, act_p0, rew_p0, done_p0), chain_p0) =
            unpack_batch(&batch, &cfg, 0, true, true, true, Device::Cpu).unwrap();
        assert!(chain_p0.is_none());
        assert!((x1_p0.to_vec::<f32>().unwrap()[0] - 0.2).abs() < 1e-6);
        assert_eq!(act_p0.to_vec::<u32>().unwrap(), vec![0, 1, 4, 0]);
        assert_eq!(rew_p0.unwrap().to_vec::<f32>().unwrap(), vec![0.0, 0.0]);
        assert_eq!(done_p0.unwrap().to_vec::<u8>().unwrap(), vec![0, 0]);

        let ((x1, ctx, act, rew, done), chain) =
            unpack_batch(&batch, &cfg, 2, true, true, true, Device::Cpu).unwrap();
        let chain = chain.expect("sample 0 is eligible for 2-step self-forcing");
        assert_eq!(chain.actions.len(), 2);
        assert_eq!(chain.masks, vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
        assert_eq!(act.to_vec::<u32>().unwrap(), vec![2, 3, 4, 2]);
        assert_eq!(chain.actions[0].to_vec::<u32>().unwrap(), vec![0, 1, 4, 4]);
        assert_eq!(chain.actions[1].to_vec::<u32>().unwrap(), vec![1, 2, 4, 4]);
        assert_eq!(rew.unwrap().to_vec::<f32>().unwrap(), vec![-1.0, 1.0]);
        assert_eq!(done.unwrap().to_vec::<u8>().unwrap(), vec![1, 0]);
        assert!((x1.to_vec::<f32>().unwrap()[0] - 0.4).abs() < 1e-6);

        // Zero-init model predicts copy-last (f1 = 0.1) for both steps of sample 0 -> ctx becomes [0.1, 0.1].
        let model = FlowWorldModel::new(cfg, &mut Rng::seed(1)).unwrap();
        let sf_ctx = apply_self_forcing(&model, &ctx, &chain, false, &mut Rng::seed(2)).unwrap();
        let orig = ctx.to_vec::<f32>().unwrap();
        let got = sf_ctx.to_vec::<f32>().unwrap();
        assert!((got[0] - 0.1).abs() < 1e-5, "sample 0 slot 0 should be replaced by step-1 x_self=0.1");
        assert!((got[plane] - 0.1).abs() < 1e-5, "sample 0 slot 1 should be replaced by step-2 x_self=0.1");
        assert!(
            (got[2 * plane] - orig[2 * plane]).abs() < 1e-6
                && (got[3 * plane] - orig[3 * plane]).abs() < 1e-6,
            "sample 1 (masked out) must remain exact ground truth"
        );
    }

    #[test]
    fn self_forcing_latent_space_stays_unclamped() {
        // Zero-init latent FlowWorldModel copies its last context frame (`2.75 > 1.0`).
        // Latent Self-Forcing must preserve values outside [-1, 1] rather than clamping to [-1, 1].
        let c_z = 4usize;
        let plane = c_z * 8 * 8;
        let mut frames = Vec::with_capacity(4 * plane);
        for v in [2.75f32, 2.75, 2.75, 2.75] {
            frames.extend(std::iter::repeat_n(v, plane));
        }
        let batch = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [1, 4, c_z, 8, 8],
            actions_discrete: vec![0, 1, 2],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: vec![0.0; 3],
            dones: vec![0; 3],
            frame_mask: vec![1; 4],
            step_mask: vec![1; 3],
            meta: Vec::new(),
        };
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_latent_channels(c_z);
        let ((_, ctx, _, _, _), chain) =
            unpack_batch(&batch, &cfg, 1, false, false, true, Device::Cpu).unwrap();
        let chain = chain.expect("latent self-forcing chain present");
        let model = FlowWorldModel::new(cfg, &mut Rng::seed(13)).unwrap();
        let sf_ctx = apply_self_forcing(&model, &ctx, &chain, false, &mut Rng::seed(14)).unwrap();
        let got = sf_ctx.to_vec::<f32>().unwrap();
        let last_slot_val = got[plane];
        assert!(
            (last_slot_val - 2.75).abs() < 1e-4,
            "latent Self-Forcing must not clamp to [-1, 1], got {last_slot_val}"
        );
    }

    #[test]
    fn self_forcing_three_step_chain_feeds_previous_predictions_and_masks_boundaries() {
        use std::sync::Mutex;

        use crate::model::VelocityOutput;
        use folo_core::is_grad_enabled;
        use folo_nn::Module;

        struct ShiftAddSpy {
            cfg: WorldModelConfig,
            delta: f32,
            calls: Mutex<Vec<(usize, bool, Vec<f32>)>>,
        }

        impl Module for ShiftAddSpy {}

        impl WorldModel for ShiftAddSpy {
            fn config(&self) -> &WorldModelConfig {
                &self.cfg
            }
            fn predict_velocity(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                _t: &Tensor,
                _tau: &Tensor,
                _action: &Tensor,
            ) -> Result<VelocityOutput> {
                let (b, c_z, h, w) = x_t.dims4()?;
                let l = self.cfg.context_len;
                let last_slot = context.narrow(1, c_z * (l - 1), c_z)?;
                let vals = last_slot.to_vec::<f32>()?;
                let plane = c_z * h * w;
                let last_per_lane: Vec<f32> = (0..b).map(|bi| vals[bi * plane]).collect();
                self.calls.lock().unwrap().push((b, is_grad_enabled(), last_per_lane));
                // At t = 0: x1_hat = z0 + v = last_slot + delta (proves step k reads step k-1's output!).
                let target = last_slot.add_scalar(self.delta)?;
                let velocity = target.sub(x_t)?;
                Ok(VelocityOutput { velocity, reward: None, done_logits: None, memory_out: None })
            }
        }

        // L = 4, K = 3 (`prefix_offset = 3`), T = 8, steps = 7, B = 3 (continuous actions dim = 2):
        // lane 0: all steps valid -> masks = [1, 1, 1] -> slots [1, 2, 3] become [f3+0.1, f3+0.2, f3+0.3].
        // lane 1: left-padded (`step_mask[0..5] = 0`, `step_mask[5..7] = 1`) -> masks = [0, 0, 1]
        //         (only k = 2 runs, reading GT slot at k = 2 and producing gt + 0.1 in slot 3).
        // lane 2: interior done at k = 1 (`dones[4] = 1`) -> backward propagation masks k = 0 and k = 1
        //         to 0.0 while k = 2 stays 1.0!
        let l = 4usize;
        let k = 3usize;
        let t = l + k + 1;
        let steps = t - 1;
        let c_z = 3usize;
        let plane = c_z * 8 * 8;
        let mut frames = Vec::with_capacity(3 * t * plane);
        for bi in 0..3 {
            for fi in 0..t {
                let v = -0.5 + (bi as f32) * 0.2 + (fi as f32) * 0.05;
                frames.extend(std::iter::repeat_n(v, plane));
            }
        }
        let batch = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [3, t, c_z, 8, 8],
            actions_discrete: Vec::new(),
            actions_continuous: vec![0.25f32; 3 * steps * 2],
            action_dim: 2,
            rewards: vec![0.0; 3 * steps],
            dones: vec![
                0, 0, 0, 0, 0, 0, 0, // lane 0: running
                0, 0, 0, 0, 0, 0, 0, // lane 1: running (left-padded)
                0, 0, 0, 0, 1, 0, 0, // lane 2: done at step_idx = 4 (k = 1)
            ],
            frame_mask: vec![1; 3 * t],
            step_mask: vec![
                1, 1, 1, 1, 1, 1, 1, // lane 0
                0, 0, 0, 0, 0, 1, 1, // lane 1: only step 5 (k = 2) and target step 6 valid
                1, 1, 1, 1, 1, 1, 1, // lane 2
            ],
            meta: Vec::new(),
        };
        let cfg =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], l, WorldActionConfig::Continuous { dim: 2 });
        let ((_, ctx, _, _, _), chain) =
            unpack_batch(&batch, &cfg, k, false, false, true, Device::Cpu).unwrap();
        let chain = chain.expect("3-step chain present");
        assert_eq!(chain.actions.len(), 3);
        assert_eq!(chain.masks, vec![vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0], vec![1.0, 1.0, 1.0]]);

        let spy = ShiftAddSpy { cfg, delta: 0.1, calls: Mutex::new(Vec::new()) };
        let sf_ctx = apply_self_forcing(&spy, &ctx, &chain, false, &mut Rng::seed(21)).unwrap();
        let calls = spy.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        // Compacted batches: k=0 -> B=1, k=1 -> B=1, k=2 -> B=3; all strictly no_grad.
        assert_eq!(calls[0].0, 1);
        assert_eq!(calls[1].0, 1);
        assert_eq!(calls[2].0, 3);
        assert!(calls.iter().all(|c| !c.1), "all SF chain forwards must run under no_grad");

        let orig = ctx.to_vec::<f32>().unwrap();
        let got = sf_ctx.to_vec::<f32>().unwrap();
        // Lane 0: slot 0 unchanged (f3 = -0.35), slots 1..4 chained: -0.35 + 0.1, +0.2, +0.3!
        let f0_3 = -0.5 + 3.0 * 0.05;
        assert!((got[0] - orig[0]).abs() < 1e-6);
        assert!((got[plane] - (f0_3 + 0.1)).abs() < 1e-5);
        assert!((got[2 * plane] - (f0_3 + 0.2)).abs() < 1e-5);
        assert!((got[3 * plane] - (f0_3 + 0.3)).abs() < 1e-5);

        // Lane 1 & Lane 2: slots 0..3 exact GT, slot 3 = GT(slot 2) + 0.1!
        for bi in [1usize, 2usize] {
            let base = bi * l * plane;
            for s in 0..3 {
                assert!(
                    (got[base + s * plane] - orig[base + s * plane]).abs() < 1e-6,
                    "lane {bi} slot {s} must stay GT"
                );
            }
            let expected_last = orig[base + 2 * plane] + 0.1;
            assert!(
                (got[base + 3 * plane] - expected_last).abs() < 1e-5,
                "lane {bi} slot 3 must be self-forced from GT slot 2"
            );
        }
    }
}

//! Native TD(λ) + slow EMA target network trainer ([`ValueHeadTrainer`]) for [`WorldValueHead`].

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::world::{DoneFlag, WorldDataset};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, Module};

use super::encode::encode_dataset_episodes;
use super::{
    ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig, ValueHeadTrainReport, compute_lambda_returns,
};
use crate::codec::{PIXEL_IDENTITY_CODEC, SpatialCodec, tensor_to_cpu_f32, to_device_if_needed};
use crate::error::{Result, WorldError, check_divisible_hw};
use crate::model::WorldValueHead;
use crate::train::latent::LatentEpisodeCache;
use crate::train::{backward_and_step, shuffle_slice};

fn check_in_channels(cfg: &ValueHeadTrainConfig, frame_ch: usize, label: &str) -> Result<()> {
    let expected = frame_ch.checked_mul(cfg.context_len).ok_or_else(|| {
        WorldError::Invalid(format!("ValueHeadTrainer: {label} ({frame_ch}) * context_len overflow"))
    })?;
    if cfg.model.in_channels != expected {
        return Err(WorldError::Invalid(format!(
            "ValueHeadTrainer: model.in_channels ({}) != {label} ({frame_ch}) * context_len ({})",
            cfg.model.in_channels, cfg.context_len
        )));
    }
    Ok(())
}

/// Native TD(λ) + slow EMA target network trainer for [`WorldValueHead`].
pub struct ValueHeadTrainer {
    cfg: ValueHeadTrainConfig,
    model: WorldValueHead,
    target_model: WorldValueHead,
    optimizer: AdamW,
    schedule: LrSchedule,
    acc: GradAccumulator,
    scaler: Option<GradScaler>,
    episodes: Vec<ValueEpisode>,
    frame_shape: [usize; 3],
    rng: Rng,
}

impl ValueHeadTrainer {
    /// Construct a [`ValueHeadTrainer`] directly over a [`WorldDataset`] and optional
    /// [`SpatialCodec`] (defaulting to [`PIXEL_IDENTITY_CODEC`] when `codec` is `None`).
    ///
    /// Pre-encodes every episode once in `no_grad` chunks so each epoch executes TD(λ) target
    /// rollups and minibatch SGD without re-decoding images or re-running the encoder.
    pub fn new(
        cfg: ValueHeadTrainConfig,
        ds: &dyn WorldDataset,
        codec: Option<&dyn SpatialCodec>,
    ) -> Result<Self> {
        cfg.validate()?;
        if ds.is_empty() {
            return Err(WorldError::Invalid("ValueHeadTrainer: dataset has zero episodes".into()));
        }
        let codec_ref: &dyn SpatialCodec = codec.unwrap_or(&PIXEL_IDENTITY_CODEC);
        check_in_channels(&cfg, codec_ref.latent_channels(), "codec.latent_channels")?;
        check_divisible_hw(cfg.image_size, codec_ref.spatial_downsample(), "ValueHeadTrainer: image_size")?;

        let episodes = encode_dataset_episodes(ds, codec_ref, &cfg)?;
        Self::from_episodes(cfg, episodes)
    }

    /// Construct a [`ValueHeadTrainer`] reusing an existing [`LatentEpisodeCache`] with zero
    /// re-encoding.
    pub fn from_latent_cache(cfg: ValueHeadTrainConfig, cache: &LatentEpisodeCache) -> Result<Self> {
        cfg.validate()?;
        if cache.is_empty() {
            return Err(WorldError::Invalid("ValueHeadTrainer: latent cache has zero episodes".into()));
        }
        let c_z = cache.latent_channels();
        let [hz, wz] = cache.latent_hw();
        check_in_channels(&cfg, c_z, "cache.latent_channels")?;

        let mut episodes = Vec::with_capacity(cache.len());
        for i in 0..cache.len() {
            let Some(ep) = cache.episode(i) else {
                continue;
            };
            let t_len = ep.num_frames.saturating_sub(1);
            let rewards = ep.transitions.rewards.clone().ok_or_else(|| {
                WorldError::Invalid(format!(
                    "ValueHeadTrainer: cached episode `{}` is missing rewards",
                    ep.id
                ))
            })?;
            let dones = ep.transitions.dones.clone().unwrap_or_else(|| vec![DoneFlag::Running; t_len]);
            episodes.push(ValueEpisode {
                num_frames: ep.num_frames,
                frame_shape: [c_z, hz, wz],
                frames: ep.latents.clone(),
                rewards,
                dones,
            });
        }
        Self::from_episodes(cfg, episodes)
    }

    /// Construct a [`ValueHeadTrainer`] from pre-encoded [`ValueEpisode`]s.
    pub fn from_episodes(cfg: ValueHeadTrainConfig, episodes: Vec<ValueEpisode>) -> Result<Self> {
        cfg.validate()?;
        if episodes.is_empty() {
            return Err(WorldError::Invalid("ValueHeadTrainer: episodes cannot be empty".into()));
        }
        let frame_shape = episodes[0].frame_shape;
        check_in_channels(&cfg, frame_shape[0], "frame channels")?;
        let mut total_transitions = 0usize;
        for (i, ep) in episodes.iter().enumerate() {
            ep.validate()?;
            if ep.frame_shape != frame_shape {
                return Err(WorldError::Invalid(format!(
                    "ValueHeadTrainer: episode {i} frame_shape {:?} != {:?}",
                    ep.frame_shape, frame_shape
                )));
            }
            total_transitions = total_transitions
                .checked_add(ep.num_frames - 1)
                .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: transition count overflow".into()))?;
        }
        if total_transitions == 0 {
            return Err(WorldError::Invalid("ValueHeadTrainer: dataset has zero transitions".into()));
        }

        let mut init_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4C01]));
        let mut model = WorldValueHead::new(cfg.model.clone(), &mut init_rng)?;
        if !cfg.device.is_cpu() {
            model.to_device(cfg.device)?;
        }
        model.train();

        let target_model = model.clone_weights()?;
        target_model.eval();
        for nt in target_model.named_tensors() {
            nt.tensor.set_requires_grad(false);
        }

        let steps_per_epoch = total_transitions.div_ceil(cfg.batch_size).max(1) as u64;
        let groups = StandardGroups::from_module(&model).into_groups(
            f64::from(cfg.lr),
            0.9,
            f64::from(cfg.weight_decay),
        );
        let optimizer = AdamW::new(groups)?;
        let (decay_kind, lrf) = match cfg.lr_schedule {
            ValueHeadLrSchedule::Cosine => (DecayKind::Cosine, f64::from(cfg.lrf)),
            ValueHeadLrSchedule::Constant => (DecayKind::Linear, 1.0),
        };
        let schedule =
            LrSchedule::with_warmup_iters(decay_kind, cfg.epochs as u64, steps_per_epoch, lrf, 0, 0.0, 0.9)?;
        let acc = GradAccumulator::new(&model.parameters());
        let scaler = cfg.amp.then(GradScaler::new);
        let rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4C02]));

        Ok(Self { cfg, model, target_model, optimizer, schedule, acc, scaler, episodes, frame_shape, rng })
    }

    /// Borrow the live [`WorldValueHead`].
    pub fn model(&self) -> &WorldValueHead {
        &self.model
    }

    /// Borrow the slow EMA target [`WorldValueHead`].
    pub fn target_model(&self) -> &WorldValueHead {
        &self.target_model
    }

    /// Consume the trainer and return the trained live [`WorldValueHead`] in eval mode.
    pub fn into_model(self) -> WorldValueHead {
        self.model.eval();
        self.model
    }

    /// Consume the trainer and return the slow EMA target [`WorldValueHead`] in eval mode.
    pub fn into_target_model(self) -> WorldValueHead {
        self.target_model.eval();
        self.target_model
    }

    fn transition_coords(&self) -> Vec<(usize, usize)> {
        let total: usize = self.episodes.iter().map(|e| e.num_frames - 1).sum();
        let mut coords = Vec::with_capacity(total);
        for (ep_idx, ep) in self.episodes.iter().enumerate() {
            for t in 0..(ep.num_frames - 1) {
                coords.push((ep_idx, t));
            }
        }
        coords
    }

    /// Run `cfg.epochs` epochs of episode-aware TD(λ) distributional value training and return
    /// [`ValueHeadTrainReport`].
    pub fn train(&mut self) -> Result<ValueHeadTrainReport> {
        let mut epoch_losses = Vec::with_capacity(self.cfg.epochs);
        let mut coords = self.transition_coords();

        for _epoch in 0..self.cfg.epochs {
            // Recompute exact episode-aware TD(λ) targets using the slow EMA target network.
            let ep_targets = self.compute_all_episode_targets()?;

            // Shuffle transition coordinates deterministically across all episodes.
            shuffle_slice(&mut coords, &mut self.rng);

            self.model.train();
            let mut sum_loss = 0.0f64;
            let mut count = 0usize;

            for chunk in coords.chunks(self.cfg.batch_size) {
                let batch_x = self.pack_state_batch(chunk)?;
                let target_vals: Vec<f32> = chunk.iter().map(|&(ep_idx, t)| ep_targets[ep_idx][t]).collect();
                let batch_y =
                    to_device_if_needed(Tensor::from_vec(target_vals, [chunk.len()])?, self.cfg.device)?;

                let loss_val = self.step_batch(&batch_x, &batch_y)?;
                if loss_val.is_finite() {
                    sum_loss += f64::from(loss_val) * (chunk.len() as f64);
                    count += chunk.len();
                }
            }

            let mean_loss = if count > 0 { (sum_loss / count as f64) as f32 } else { f32::NAN };
            epoch_losses.push(mean_loss);
        }

        self.model.eval();
        let final_targets = self.compute_all_episode_targets()?;
        let (final_twohot_ce, final_mse, final_mae, mean_predicted_value, mean_target_value) =
            self.evaluate_against_targets(&final_targets)?;

        Ok(ValueHeadTrainReport {
            epoch_losses,
            steps_completed: self.optimizer.step_count(),
            final_twohot_ce,
            final_mse,
            final_mae,
            mean_predicted_value,
            mean_target_value,
        })
    }

    fn compute_all_episode_targets(&self) -> Result<Vec<Vec<f32>>> {
        let _ng = no_grad();
        self.target_model.eval();
        let eval_bs = self.cfg.batch_size.max(self.cfg.encode_batch_size);
        let mut all_targets = Vec::with_capacity(self.episodes.len());

        with_autocast(false, || -> Result<()> {
            for (ep_idx, ep) in self.episodes.iter().enumerate() {
                let mut boot_vals = Vec::with_capacity(ep.num_frames);
                let frame_coords: Vec<(usize, usize)> = (0..ep.num_frames).map(|t| (ep_idx, t)).collect();
                for chunk in frame_coords.chunks(eval_bs) {
                    let x = self.pack_state_batch(chunk)?;
                    boot_vals.extend(tensor_to_cpu_f32(&self.target_model.predict_value(&x)?)?);
                }
                let returns = compute_lambda_returns(
                    &ep.rewards,
                    &ep.dones,
                    &boot_vals,
                    self.cfg.gamma,
                    self.cfg.lambda,
                )?;
                all_targets.push(returns);
            }
            Ok(())
        })?;
        Ok(all_targets)
    }

    fn evaluate_against_targets(&self, ep_targets: &[Vec<f32>]) -> Result<(f32, f32, f32, f32, f32)> {
        let _ng = no_grad();
        self.model.eval();
        let eval_bs = self.cfg.batch_size.max(self.cfg.encode_batch_size);
        let coords = self.transition_coords();

        let (mut sum_ce, mut sum_mse, mut sum_mae, mut sum_pred, mut sum_tgt) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
        let mut count = 0usize;

        with_autocast(false, || -> Result<()> {
            for chunk in coords.chunks(eval_bs) {
                let x = self.pack_state_batch(chunk)?;
                let tgt_vec: Vec<f32> = chunk.iter().map(|&(ep_idx, t)| ep_targets[ep_idx][t]).collect();
                let y =
                    to_device_if_needed(Tensor::from_vec(tgt_vec.clone(), [chunk.len()])?, self.cfg.device)?;
                // Single forward pass per minibatch, reusing logits for both two-hot CE and expectation
                // decoding, packed into one host transfer.
                let logits = self.model.forward_logits(&x)?;
                let ce = self.model.loss_from_logits(&logits, &y)?;
                let pred = self.model.decode_logits(&logits)?;
                let packed_vals = tensor_to_cpu_f32(&Tensor::cat(&[ce.reshape([1])?, pred], 0)?)?;
                let ce_val = packed_vals[0];
                let pred_vec = &packed_vals[1..];

                let n = chunk.len();
                sum_ce += f64::from(ce_val) * (n as f64);
                for (&p, &t) in pred_vec.iter().zip(&tgt_vec) {
                    let diff = f64::from(p) - f64::from(t);
                    sum_mse += diff * diff;
                    sum_mae += diff.abs();
                    sum_pred += f64::from(p);
                    sum_tgt += f64::from(t);
                }
                count += n;
            }
            Ok(())
        })?;

        let denom = count.max(1) as f64;
        Ok((
            (sum_ce / denom) as f32,
            (sum_mse / denom) as f32,
            (sum_mae / denom) as f32,
            (sum_pred / denom) as f32,
            (sum_tgt / denom) as f32,
        ))
    }

    fn pack_state_batch(&self, coords: &[(usize, usize)]) -> Result<Tensor> {
        let b = coords.len();
        let [c_z, hz, wz] = self.frame_shape;
        let l = self.cfg.context_len;
        let frame_elems = c_z * hz * wz;
        let state_elems = l * frame_elems;
        let mut buf = Vec::with_capacity(b * state_elems);

        for &(ep_idx, t) in coords {
            let ep = &self.episodes[ep_idx];
            if l == 1 {
                buf.extend_from_slice(ep.frame_slice(t));
            } else {
                // Clamp the context window at the most recent interior episode reset boundary
                // (`DoneFlag::Terminated` or `DoneFlag::Truncated`) within the preceding `L - 1`
                // transitions and repeat its first frame so multi-frame critic inputs never leak
                // across episode resets. For the final frame `t == num_frames - 1` (evaluated only
                // as the bootstrap target `V(s_T)` of transition `t - 1`), skip `k = t - 1` so a
                // terminal/truncated final observation retains its ending episode's real history.
                let window_start = t.saturating_sub(l - 1);
                let scan_end = if t + 1 == ep.num_frames { t.saturating_sub(1) } else { t };
                let mut ep_start = window_start;
                for k in (window_start..scan_end).rev() {
                    if ep.dones[k] != DoneFlag::Running {
                        ep_start = k + 1;
                        break;
                    }
                }
                for slot in 0..l {
                    let back = (l - 1) - slot;
                    let fi = t.saturating_sub(back).max(ep_start);
                    buf.extend_from_slice(ep.frame_slice(fi));
                }
            }
        }
        to_device_if_needed(Tensor::from_vec(buf, [b, c_z * l, hz, wz])?, self.cfg.device)
    }

    fn step_batch(&mut self, batch_x: &Tensor, batch_y: &Tensor) -> Result<f32> {
        let loss_tensor = with_autocast(self.cfg.amp, || -> Result<Tensor> {
            let logits = self.model.forward_logits(batch_x)?;
            self.model.loss_from_logits(&logits, batch_y)
        })?;
        let loss_val = to_device_if_needed(loss_tensor.clone(), Device::Cpu)?.item::<f32>()?;
        let model = &self.model;
        let target_model = &self.target_model;
        let decay = self.cfg.target_ema_decay;
        backward_and_step(
            &loss_tensor,
            loss_val.is_finite(),
            &mut self.acc,
            self.scaler.as_mut(),
            &mut self.optimizer,
            &mut self.schedule,
            f64::from(self.cfg.grad_clip),
            |_| ema_update_target(target_model, model, decay),
        )?;
        Ok(loss_val)
    }
}

/// Update `target` parameters in place: `theta_target <- decay * theta_target + (1 - decay) * theta_live`.
fn ema_update_target(target: &WorldValueHead, live: &WorldValueHead, decay: f32) -> Result<()> {
    if decay == 1.0 {
        return Ok(());
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<()> {
        let one_minus_decay = 1.0 - decay;
        for (dst, src) in target.named_tensors().iter().zip(live.named_tensors()) {
            let blended = if decay == 0.0 {
                src.tensor.clone()
            } else {
                dst.tensor.mul_scalar(decay)?.add(&src.tensor.mul_scalar(one_minus_decay)?)?
            };
            dst.tensor.copy_from(&blended)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::WorldValueHeadConfig;

    fn make_const_frame_trainer(vals: [f32; 3], dones: Vec<DoneFlag>, ctx_len: usize) -> ValueHeadTrainer {
        let frames = vals.into_iter().flat_map(|v| std::iter::repeat_n(v, 3 * 16)).collect();
        let ep =
            ValueEpisode { num_frames: 3, frame_shape: [3, 4, 4], frames, rewards: vec![0.0, 1.0], dones };
        let cfg = ValueHeadTrainConfig::new(
            WorldValueHeadConfig::new(3 * ctx_len).with_channels(vec![4]).with_hidden_dim(8).with_groups(4),
            [4, 4],
        )
        .with_context_len(ctx_len);
        ValueHeadTrainer::from_episodes(cfg, vec![ep]).unwrap()
    }

    #[test]
    fn pack_state_batch_clamps_context_at_terminated_and_truncated_resets() {
        for boundary in [DoneFlag::Terminated, DoneFlag::Truncated] {
            let t_a = make_const_frame_trainer([-9.0, 0.25, 0.75], vec![boundary, DoneFlag::Running], 2);
            let t_b = make_const_frame_trainer([9.0, 0.25, 0.75], vec![boundary, DoneFlag::Running], 2);
            // State 1 immediately follows the reset boundary on transition 0: changing `f0` must not
            // alter the packed `[f1, f1]` input!
            let s1_a = t_a.pack_state_batch(&[(0, 1)]).unwrap().to_vec::<f32>().unwrap();
            let s1_b = t_b.pack_state_batch(&[(0, 1)]).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(s1_a, s1_b, "post-reset state 1 leaked pre-reset frame across {boundary:?}");
            assert!(s1_a.iter().all(|&v| v == 0.25), "post-reset state 1 must repeat f1");

            // State 2 follows Running transition 1: packs `[f1, f2]`, unaffected by `f0`.
            let s2_a = t_a.pack_state_batch(&[(0, 2)]).unwrap().to_vec::<f32>().unwrap();
            let s2_b = t_b.pack_state_batch(&[(0, 2)]).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(s2_a, s2_b);
            assert!(s2_a[..3 * 16].iter().all(|&v| v == 0.25));
            assert!(s2_a[3 * 16..].iter().all(|&v| v == 0.75));
        }

        // Final time-limit observation (`dones = [Running, Truncated]`, `t = 2 = num_frames - 1`)
        // must retain its real ending-episode history `[f1, f2]` (never `[f2, f2]`) for V(s_T).
        let t_trunc =
            make_const_frame_trainer([0.1, 0.25, 0.75], vec![DoneFlag::Running, DoneFlag::Truncated], 2);
        let s_final = t_trunc.pack_state_batch(&[(0, 2)]).unwrap().to_vec::<f32>().unwrap();
        assert!(s_final[..3 * 16].iter().all(|&v| v == 0.25), "final truncated frame must retain f1 history");
        assert!(s_final[3 * 16..].iter().all(|&v| v == 0.75), "final truncated frame must end with f2");

        // Final truncated frame preceded by an earlier interior reset (`[Terminated, Truncated]`, L=3)
        // clamps at `ep_start = 1`, packing `[f1, f1, f2]` without leaking `f0`.
        let t_reset_trunc =
            make_const_frame_trainer([0.1, 0.25, 0.75], vec![DoneFlag::Terminated, DoneFlag::Truncated], 3);
        let s_rt = t_reset_trunc.pack_state_batch(&[(0, 2)]).unwrap().to_vec::<f32>().unwrap();
        assert!(s_rt[..3 * 16].iter().all(|&v| v == 0.25), "slot 0 must clamp to f1");
        assert!(s_rt[3 * 16..6 * 16].iter().all(|&v| v == 0.25), "slot 1 must be f1");
        assert!(s_rt[6 * 16..].iter().all(|&v| v == 0.75), "slot 2 must be f2");
    }
}

//! Native Rectified-Flow training loop for [`DiTWorldModel`] (pixel or latent via
//! [`LatentEpisodeCache`]) with WSD LR schedule, `PC-PEMA`, optional AMP/`GradScaler`,
//! streaming minibatch iteration, truncated BPTT (`bptt_steps`), and Self-Forcing
//! (`self_forcing_prob` for both `bptt == 1` and `bptt > 1`).

use std::sync::Arc;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{
    mix_seed,
    world::{
        FrameNormalize, SequenceBatch, SequenceLoader, SequenceLoaderConfig, StartPadding, WorldDataset,
    },
};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{DecayKind, EmaPowerConfig, LrSchedule, ModelEma, Module, WsdTail};
use folo_world::{
    DEFAULT_LATENT_ENCODE_BATCH, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    LatentEpisodeCache, Result, SpatialCodec, WorldError, WorldModel, WorldVae,
};

use crate::dit_batch::{
    SelfForcePrefix, build_latent_windows, collate_latent_batch, unpack_self_force_prefix, unpack_step,
};

/// Hyperparameters for [`train_dit_world_model`].
#[derive(Debug, Clone)]
pub struct DitTrainParams {
    pub config: DiTWorldConfig,
    pub flow: FlowObjectiveConfig,
    pub epochs: u32,
    pub batch_size: usize,
    pub lr0: f64,
    pub lrf: f64,
    pub weight_decay: f64,
    pub grad_clip: f32,
    pub bptt_steps: usize,
    pub self_forcing_prob: f32,
    pub amp: bool,
    pub use_ema: bool,
    pub seed: u64,
    pub device: Device,
}

impl DitTrainParams {
    /// Strictly validate every DiT training hyperparameter before allocating models or caches.
    pub fn validate(&self) -> Result<()> {
        self.config.validate()?;
        self.flow.validate()?;
        if self.epochs == 0 {
            return Err(WorldError::Invalid("DiT training requires epochs >= 1".into()));
        }
        if self.batch_size == 0 {
            return Err(WorldError::Invalid("DiT training requires batch_size >= 1".into()));
        }
        if self.bptt_steps == 0 {
            return Err(WorldError::Invalid("DiT training requires bptt_steps >= 1".into()));
        }
        if !self.lr0.is_finite() || self.lr0 <= 0.0 {
            return Err(WorldError::Invalid(format!("DiT lr0 must be finite and > 0, got {}", self.lr0)));
        }
        if !self.lrf.is_finite() || self.lrf <= 0.0 || self.lrf > 1.0 {
            return Err(WorldError::Invalid(format!("DiT lrf must be in (0, 1], got {}", self.lrf)));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(WorldError::Invalid(format!(
                "DiT weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.grad_clip.is_finite() || self.grad_clip < 0.0 {
            return Err(WorldError::Invalid(format!(
                "DiT grad_clip must be finite and >= 0, got {}",
                self.grad_clip
            )));
        }
        if !self.self_forcing_prob.is_finite() || !(0.0..=1.0).contains(&self.self_forcing_prob) {
            return Err(WorldError::Invalid(format!(
                "DiT self_forcing_prob must be in [0.0, 1.0], got {}",
                self.self_forcing_prob
            )));
        }
        Ok(())
    }
}

/// Summary returned by [`train_dit_world_model`].
pub struct DitTrainResult {
    pub model: DiTWorldModel,
    pub epochs_completed: u32,
    pub steps_completed: u64,
    pub final_flow_loss: f32,
    pub final_reward_loss: f32,
    pub final_done_loss: f32,
    pub final_total_loss: f32,
}

enum DitBatchSource {
    Pixel(SequenceLoader),
    Latent { cache: LatentEpisodeCache, windows: Vec<(usize, usize)>, c_z: usize, h_z: usize, w_z: usize },
}

impl DitBatchSource {
    fn batches_per_epoch(&self, batch_size: usize) -> usize {
        match self {
            Self::Pixel(loader) => loader.batches_per_epoch(),
            Self::Latent { windows, .. } => windows.len().div_ceil(batch_size),
        }
    }
}

pub(crate) fn self_force_step(
    model: &DiTWorldModel,
    prev_ctx: &Tensor,
    prev_act: &Tensor,
    prev_mem: Option<&Tensor>,
    amp: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, _, h, w) = prev_ctx.dims4()?;
    let c_z = model.config().latent_channels;
    let device = prev_ctx.device();
    let _ng = no_grad();
    let z0 = Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
    let t0 = Tensor::zeros_with([b], DType::F32, device)?;
    let tau0 = Tensor::zeros_with([b], DType::F32, device)?;
    let pred = {
        let _amp = amp.then(folo_core::autocast);
        model.predict_velocity_with_memory(&z0, prev_ctx, &t0, &tau0, prev_act, prev_mem)?
    };
    let v = if pred.velocity.dtype() == DType::F32 {
        pred.velocity
    } else {
        pred.velocity.to_dtype(DType::F32)?
    };
    let x_hat = z0.add(&v)?;
    Ok(if model.config().latent_space { x_hat } else { x_hat.clamp(-1.0, 1.0)? })
}

/// Apply 1-step preceding Self-Forcing to `gt_ctx`, replacing the newest context slot for eligible
/// samples (`prefix.mask[i] == 1.0`) with a detached `t = 0` prediction.
pub(crate) fn apply_step1_self_forcing(
    model: &DiTWorldModel,
    gt_ctx: &Tensor,
    prefix: &SelfForcePrefix,
    amp: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, _, _, _) = gt_ctx.dims4()?;
    let l = model.config().context_len;
    let c_z = model.config().latent_channels;
    let device = gt_ctx.device();
    let x_sf = self_force_step(model, &prefix.prev_ctx, &prefix.prev_act, None, amp, rng)?;
    let gt_last = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
    let mask_cpu = Tensor::from_slice(&prefix.mask, [b, 1, 1, 1])?;
    let mask_4d = if device.is_cpu() { mask_cpu } else { mask_cpu.to_device(device)? };
    let zero = Tensor::zeros_with([1, 1, 1, 1], DType::F32, device)?;
    let take_sf = mask_4d.gt(&zero)?.broadcast_to(gt_last.dims())?;
    let blended = take_sf.where_cond(&x_sf, &gt_last)?;
    if l == 1 { Ok(blended) } else { Ok(Tensor::cat(&[gt_ctx.narrow(1, 0, c_z * (l - 1))?, blended], 1)?) }
}

fn shuffle_indices(indices: &mut [usize], seed: u64) {
    let mut rng = folo_data::Rng::new(seed);
    for i in (1..indices.len()).rev() {
        let j = rng.below(i + 1);
        indices.swap(i, j);
    }
}

struct EpochAccum {
    sum_flow: f64,
    sum_rew: f64,
    sum_done: f64,
    sum_tot: f64,
    n_batches: u64,
}

#[allow(clippy::too_many_arguments)]
fn train_one_batch(
    batch: &SequenceBatch,
    prefix_offset: usize,
    params: &DitTrainParams,
    model: &DiTWorldModel,
    objective: &FlowObjective,
    optimizer: &mut AdamW,
    schedule: &mut LrSchedule,
    acc: &mut GradAccumulator,
    scaler: &mut Option<GradScaler>,
    ema: &mut Option<ModelEma<DiTWorldModel>>,
    flow_rng: &mut Rng,
    steps_completed: &mut u64,
    ep_acc: &mut EpochAccum,
) -> Result<()> {
    let bptt = params.bptt_steps;
    let mut mem: Option<Tensor> = None;
    let (mut prev_ctx_opt, mut prev_act_opt, mut prev_mem_opt) = (None, None, None);
    let mut total_loss: Option<Tensor> = None;
    let (mut step_flow, mut step_rew, mut step_done, mut step_tot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut finite = true;

    for k in 0..bptt {
        let (x1, mut ctx, act, rew, done) =
            unpack_step(batch, prefix_offset + k, model.config(), params.device)?;
        if bptt == 1
            && prefix_offset == 1
            && params.self_forcing_prob > 0.0
            && flow_rng.next_f32() < params.self_forcing_prob
            && let Some(prefix) = unpack_self_force_prefix(batch, model.config(), params.device)?
        {
            ctx = apply_step1_self_forcing(model, &ctx, &prefix, params.amp, flow_rng)?;
        } else if k > 0
            && params.self_forcing_prob > 0.0
            && flow_rng.next_f32() < params.self_forcing_prob
            && let (Some(p_ctx), Some(p_act)) = (&prev_ctx_opt, &prev_act_opt)
        {
            let x_sf = self_force_step(model, p_ctx, p_act, prev_mem_opt.as_ref(), params.amp, flow_rng)?;
            let l = model.config().context_len;
            let c_z = model.config().latent_channels;
            ctx = if l == 1 { x_sf } else { Tensor::cat(&[ctx.narrow(1, 0, c_z * (l - 1))?, x_sf], 1)? };
        }

        let mem_before = mem.as_ref().map(Tensor::detach);
        let (fl, mem_out) = {
            let _amp = params.amp.then(folo_core::autocast);
            objective.compute_loss_with_memory(
                model,
                &x1,
                &ctx,
                &act,
                rew.as_ref(),
                done.as_ref(),
                mem.as_ref(),
                flow_rng,
            )?
        };
        if !fl.total_value.is_finite() {
            finite = false;
            break;
        }
        step_flow += fl.velocity;
        step_rew += fl.reward;
        step_done += fl.done;
        step_tot += fl.total_value;
        total_loss = Some(match total_loss {
            Some(acc_t) => acc_t.add(&fl.total)?,
            None => fl.total,
        });
        prev_ctx_opt = Some(ctx.detach());
        prev_act_opt = Some(act.clone());
        prev_mem_opt = mem_before;
        mem = mem_out;
    }

    if finite && let Some(mut loss_t) = total_loss {
        let inv_k = 1.0f32 / (bptt as f32);
        if bptt > 1 {
            loss_t = loss_t.mul_scalar(inv_k)?;
        }
        if let Some(sc) = scaler.as_ref() {
            loss_t = loss_t.mul_scalar(sc.scale() as f32)?;
        }
        acc.add(&loss_t.backward()?)?;
        let ok = if let Some(sc) = scaler.as_mut() {
            let g_ok = acc.unscale_clip(sc.inv_scale(), params.grad_clip as f64)?;
            sc.update(!g_ok);
            g_ok
        } else {
            acc.unscale_clip(1.0, params.grad_clip as f64)?
        };
        if ok {
            schedule.apply(optimizer);
            optimizer.step(acc)?;
            let lf = schedule.effective_lf(schedule.step());
            if let Some(ema_m) = ema.as_mut() {
                ema_m.update_with_lf(model, lf)?;
            }
            schedule.advance();
            *steps_completed += 1;
        }
        acc.zero();
        ep_acc.sum_flow += f64::from(step_flow * inv_k);
        ep_acc.sum_rew += f64::from(step_rew * inv_k);
        ep_acc.sum_done += f64::from(step_done * inv_k);
        ep_acc.sum_tot += f64::from(step_tot * inv_k);
        ep_acc.n_batches += 1;
    } else {
        acc.zero();
        if let Some(sc) = scaler.as_mut() {
            sc.update(true);
        }
    }
    Ok(())
}

/// Train a [`DiTWorldModel`] (pixel-space or latent-space with a frozen [`WorldVae`]).
pub fn train_dit_world_model(
    params: &DitTrainParams,
    train_ds: Arc<dyn WorldDataset>,
    vae: Option<&WorldVae>,
) -> Result<DitTrainResult> {
    params.validate()?;
    let bptt = params.bptt_steps;
    let prefix_offset = usize::from(bptt == 1 && params.self_forcing_prob > 0.0);

    let source = match vae {
        Some(v) => {
            let ds = v.spatial_downsample();
            let [w, h] = params.config.base.image_size;
            let cache = LatentEpisodeCache::build(
                train_ds.as_ref(),
                v,
                [w, h],
                DEFAULT_LATENT_ENCODE_BATCH.min(params.batch_size.max(4)),
            )?;
            let windows = build_latent_windows(&cache, bptt);
            if windows.is_empty() {
                return Err(WorldError::Invalid(
                    "DiT latent training: no valid windows for configured rollout_len".into(),
                ));
            }
            DitBatchSource::Latent {
                cache,
                windows,
                c_z: v.latent_channels(),
                h_z: (h as usize) / ds,
                w_z: (w as usize) / ds,
            }
        }
        None => {
            let loader_cfg = SequenceLoaderConfig {
                batch_size: params.batch_size,
                context_len: params.config.base.context_len + prefix_offset,
                rollout_len: bptt,
                size: params.config.base.image_size,
                start_padding: StartPadding::RepeatFirst,
                normalize: FrameNormalize::NegOneToOne,
                workers: 0,
                shuffle: true,
                drop_last: false,
                seed: params.seed,
                ..SequenceLoaderConfig::default()
            };
            let loader =
                SequenceLoader::new(train_ds, loader_cfg).map_err(|e| WorldError::Invalid(e.to_string()))?;
            DitBatchSource::Pixel(loader)
        }
    };

    let mut init_rng = Rng::seed(mix_seed(&[params.seed, 0xD170_0001]));
    let mut model = DiTWorldModel::new(params.config.clone(), &mut init_rng)?;
    if !params.device.is_cpu() {
        model.to_device(params.device)?;
    }
    model.train();

    let mut ema = if params.use_ema {
        let shadow = model.clone_structure(params.seed.wrapping_add(1))?;
        Some(ModelEma::with_power(shadow, &model, EmaPowerConfig::new(0.0))?)
    } else {
        None
    };

    let groups = StandardGroups::from_module(&model).into_groups(params.lr0, 0.9, params.weight_decay);
    let mut optimizer = AdamW::new(groups)?;
    let steps_per_epoch = source.batches_per_epoch(params.batch_size).max(1) as u64;
    let total_steps = (params.epochs as u64).saturating_mul(steps_per_epoch);
    let warmup = (total_steps / 10).min(50).min(total_steps);
    let mut schedule = LrSchedule::with_warmup_iters(
        DecayKind::Wsd,
        params.epochs as u64,
        steps_per_epoch,
        params.lrf,
        warmup,
        0.0,
        0.9,
    )?
    .with_wsd(0.2, WsdTail::Cosine)?;

    let mut acc = GradAccumulator::new(&model.parameters());
    let mut scaler = params.amp.then(GradScaler::new);
    let objective = FlowObjective::new(params.flow.clone())?;
    let mut flow_rng = Rng::seed(mix_seed(&[params.seed, 0xD170_0002]));

    let mut steps_completed = 0u64;
    let (mut last_flow, mut last_rew, mut last_done, mut last_tot) = (f32::NAN, f32::NAN, f32::NAN, f32::NAN);

    for epoch in 0..params.epochs {
        let ep_t0 = Instant::now();
        let mut ep_acc =
            EpochAccum { sum_flow: 0.0, sum_rew: 0.0, sum_done: 0.0, sum_tot: 0.0, n_batches: 0 };

        match &source {
            DitBatchSource::Pixel(loader) => {
                for batch_res in loader.epoch(epoch) {
                    let batch = batch_res.map_err(|e| WorldError::Invalid(e.to_string()))?;
                    train_one_batch(
                        &batch,
                        prefix_offset,
                        params,
                        &model,
                        &objective,
                        &mut optimizer,
                        &mut schedule,
                        &mut acc,
                        &mut scaler,
                        &mut ema,
                        &mut flow_rng,
                        &mut steps_completed,
                        &mut ep_acc,
                    )?;
                }
            }
            DitBatchSource::Latent { cache, windows, c_z, h_z, w_z } => {
                let mut order: Vec<usize> = (0..windows.len()).collect();
                shuffle_indices(&mut order, mix_seed(&[params.seed, epoch as u64, 0xD170_0003]));
                for chunk in order.chunks(params.batch_size) {
                    let coords: Vec<(usize, usize)> = chunk.iter().map(|&idx| windows[idx]).collect();
                    let batch = collate_latent_batch(
                        cache,
                        &coords,
                        params.config.base.context_len,
                        prefix_offset,
                        bptt,
                        *c_z,
                        *h_z,
                        *w_z,
                    )?;
                    train_one_batch(
                        &batch,
                        prefix_offset,
                        params,
                        &model,
                        &objective,
                        &mut optimizer,
                        &mut schedule,
                        &mut acc,
                        &mut scaler,
                        &mut ema,
                        &mut flow_rng,
                        &mut steps_completed,
                        &mut ep_acc,
                    )?;
                }
            }
        }

        if ep_acc.n_batches > 0 {
            let denom = ep_acc.n_batches as f64;
            last_flow = (ep_acc.sum_flow / denom) as f32;
            last_rew = (ep_acc.sum_rew / denom) as f32;
            last_done = (ep_acc.sum_done / denom) as f32;
            last_tot = (ep_acc.sum_tot / denom) as f32;
        } else {
            last_flow = f32::NAN;
            last_rew = f32::NAN;
            last_done = f32::NAN;
            last_tot = f32::NAN;
        }

        let ep1 = epoch + 1;
        if ep1 == 1 || ep1 % 5 == 0 || ep1 == params.epochs {
            println!(
                "   [dit] epoch {:3}/{}: flow={:.4} reward={:.4} done={:.4} ({:.2}s)",
                ep1,
                params.epochs,
                last_flow,
                last_rew,
                last_done,
                ep_t0.elapsed().as_secs_f64()
            );
        }
    }

    let final_model = match ema {
        Some(ema_m) => {
            let shadow = ema_m.module().clone_structure(params.seed)?;
            let _ng = no_grad();
            for (dst, src) in shadow.named_tensors().iter().zip(ema_m.module().named_tensors()) {
                dst.tensor.copy_from(&src.tensor)?;
            }
            shadow.eval();
            shadow
        }
        None => {
            model.eval();
            model
        }
    };

    Ok(DitTrainResult {
        model: final_model,
        epochs_completed: params.epochs,
        steps_completed,
        final_flow_loss: last_flow,
        final_reward_loss: last_rew,
        final_done_loss: last_done,
        final_total_loss: last_tot,
    })
}

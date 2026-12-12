//! Interactive rollout stepping, async GPU readback, RGBA frame encoding, and shadow environment sync.

use folo_core::Tensor;
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::GpuContext;
use folo_world::RolloutStep;

use super::WorldRuntime;
use super::options::{WorldStepOptions, WorldStepOutput};
use crate::detector::{Instant, err, ms};
use crate::runtime::{
    TensorDownloadBatch, TxnGuard, decode_done_flag_host, decode_reward_host, ensure_f32, step_shadow_env,
    validate_step_action,
};

impl WorldRuntime {
    /// Advance the rollout by one step with a discrete action index (`0..num_actions`).
    pub async fn step_discrete(
        &self,
        action: u32,
        opts: WorldStepOptions,
    ) -> Result<WorldStepOutput, String> {
        self.step_action_at(Action::Discrete(action), opts, None).await
    }

    /// Advance the rollout by one step with a continuous action vector (`action.len() == dim`).
    pub async fn step_continuous(
        &self,
        action: &[f32],
        opts: WorldStepOptions,
    ) -> Result<WorldStepOutput, String> {
        self.step_action_at(Action::Continuous(action.to_vec()), opts, None).await
    }

    /// Same as [`Self::step_discrete`] / [`Self::step_continuous`], verifying that the runtime is still
    /// at `expected_gen` (captured synchronously at JS call entry) before applying the action.
    pub(crate) async fn step_action_at(
        &self,
        action: Action,
        opts: WorldStepOptions,
        expected_gen: Option<u64>,
    ) -> Result<WorldStepOutput, String> {
        let t0 = Instant::now();
        let (step_gen, next_state, step_num, width, height, frame_t, reward_t, done_t) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err(
                    "step: another step is already in flight; await it before calling step() again".into()
                );
            }
            let sample_cfg = opts.apply_to(inner.engine.sample_config())?;
            validate_step_action(&action, &inner.engine.config().action, inner.shadow_env.as_deref())?;
            let [w, h] = inner.engine.config().image_size;
            let prev_state = inner.engine.fork_state();
            let step_out = inner.engine.step_with_config(&action, &sample_cfg).map_err(err)?;
            let next_state = inner.engine.fork_state();
            inner.engine.restore_state(prev_state).map_err(err)?;
            let (frame_t, reward_t, done_t) = prepare_step_tensors(&step_out)?;
            let step_gen = inner.generation;
            inner.in_flight_gen = Some(step_gen);
            (step_gen, next_state, step_out.step, w, h, frame_t, reward_t, done_t)
        };
        let txn = TxnGuard::new(&self.inner, step_gen);

        let (frame_h, reward_h, done_h) = if let Some(ctx) = &self.gpu {
            download_step_tensors_gpu(ctx, &frame_t, reward_t.as_ref(), done_t.as_ref()).await?
        } else {
            (frame_t, reward_t, done_t)
        };

        let rgba = neg_one_planar_to_rgba(&frame_h.to_vec::<f32>().map_err(err)?, width, height)?;
        let reward = decode_reward_host(reward_h.as_ref())?;
        let done = decode_done_flag_host(done_h.as_ref())?;

        let real = {
            let mut inner = self.inner.borrow_mut();
            if inner.generation != step_gen {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            inner.engine.restore_state(next_state).map_err(err)?;
            let r = inner.shadow_env.as_deref_mut().map(|env| step_shadow_env(env, &action, [width, height]));
            inner.in_flight_gen = None;
            r
        };
        drop(txn);

        let (real_rgba, real_reward, real_done) = match real {
            Some((px, r, d)) => (Some(px), Some(r), Some(d)),
            None => (None, None, None),
        };
        Ok(WorldStepOutput {
            step: step_num,
            width,
            height,
            rgba,
            reward,
            done,
            latency_ms: ms(t0),
            real_rgba,
            real_reward,
            real_done,
        })
    }
}

fn prepare_step_tensors(step: &RolloutStep) -> Result<(Tensor, Option<Tensor>, Option<Tensor>), String> {
    Ok((
        ensure_f32(&step.frame)?,
        step.reward_tensor.as_ref().map(ensure_f32).transpose()?,
        step.done_logits.as_ref().map(ensure_f32).transpose()?,
    ))
}

async fn download_step_tensors_gpu(
    ctx: &GpuContext,
    frame: &Tensor,
    reward: Option<&Tensor>,
    done: Option<&Tensor>,
) -> Result<(Tensor, Option<Tensor>, Option<Tensor>), String> {
    let mut batch = TensorDownloadBatch::with_capacity(3);
    let fi = batch.push(frame);
    let ri = batch.push_opt(reward);
    let di = batch.push_opt(done);
    let out = batch.download(ctx).await?;
    Ok((out[fi].clone(), ri.map(|i| out[i].clone()), di.map(|i| out[i].clone())))
}

pub(super) async fn download_rollout_step_gpu(ctx: &GpuContext, step: &RolloutStep) -> Result<(), String> {
    let (frame, reward, done) = prepare_step_tensors(step)?;
    download_step_tensors_gpu(ctx, &frame, reward.as_ref(), done.as_ref()).await?;
    Ok(())
}

/// Convert planar `[3, H, W]` `f32` pixels in `[-1.0, 1.0]` to tight RGBA `[R, G, B, 255]` bytes,
/// matching `folo_world::codec::neg_one_tensor_to_image` bit for bit on the RGB channels.
pub(crate) fn neg_one_planar_to_rgba(planar: &[f32], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let plane = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("frame dimensions overflow: {width}x{height}"))?;
    let expected =
        plane.checked_mul(3).ok_or_else(|| format!("frame element count overflow: {width}x{height}x3"))?;
    if planar.len() != expected {
        return Err(format!(
            "expected {expected} planar frame values for {width}x{height}, got {}",
            planar.len()
        ));
    }
    let (r, rest) = planar.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let mut rgba = vec![255u8; plane * 4];
    for i in 0..plane {
        let base = i * 4;
        rgba[base] = neg_one_to_u8(r[i]);
        rgba[base + 1] = neg_one_to_u8(g[i]);
        rgba[base + 2] = neg_one_to_u8(b[i]);
    }
    Ok(rgba)
}

#[inline]
fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor()).clamp(0.0, 255.0) as u8
}

/// Pack an interleaved RGB [`Image`] into tight RGBA (`[R, G, B, 255]`) bytes.
pub(crate) fn rgb_image_to_rgba(img: &Image) -> Vec<u8> {
    let mut rgba = vec![255u8; img.width as usize * img.height as usize * 4];
    for (dst, src) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(img.data.as_chunks::<3>().0) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    rgba
}

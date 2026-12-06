//! Interactive rollout stepping, async GPU readback, RGBA frame encoding, and shadow environment sync.

use std::cell::RefCell;

use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, Environment, ResizeMode, resize_frame};
use folo_gpu::GpuContext;
use folo_world::{RolloutStep, WorldActionConfig, symexp_f32};

use super::options::{WorldStepOptions, WorldStepOutput};
use super::{WorldInner, WorldRuntime};
use crate::detector::{Instant, err, ms};

pub(super) struct StepTxnGuard<'a> {
    pub(super) inner: &'a RefCell<WorldInner>,
    pub(super) generation: u64,
}

impl Drop for StepTxnGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.try_borrow_mut()
            && inner.in_flight_gen == Some(self.generation)
        {
            inner.in_flight_gen = None;
        }
    }
}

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
        let (step_gen, next_state, step_num, width, height, prepared) = {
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
            // Stage the next model state and immediately restore `prev_state` before any fallible prep
            // or async GPU readback, so `fork()` always sees a synchronized `(engine, shadow_env)` pair
            // and errors leave zero residual mutation.
            let next_state = inner.engine.fork_state();
            inner.engine.restore_state(prev_state).map_err(err)?;
            let prepared = prepare_download_tensors(&step_out)?;
            let step_gen = inner.generation;
            inner.in_flight_gen = Some(step_gen);
            (step_gen, next_state, step_out.step, w, h, prepared)
        };
        // Guard is constructed AFTER `inner` is released so `Drop` can always acquire `self.inner`.
        let txn = StepTxnGuard { inner: &self.inner, generation: step_gen };

        let downloaded =
            if let Some(ctx) = &self.gpu { download_tensors_gpu(ctx, &prepared).await? } else { prepared };

        let frame_vals = downloaded.frame.to_vec::<f32>().map_err(err)?;
        let rgba = neg_one_planar_to_rgba(&frame_vals, width, height)?;
        let reward = match downloaded.reward {
            Some(ref t) => {
                let v = t.to_vec::<f32>().map_err(err)?;
                let raw = v.first().copied().unwrap_or(0.0);
                Some(symexp_f32(raw))
            }
            None => None,
        };
        let done = match downloaded.done {
            Some(ref t) => {
                let v = t.to_vec::<f32>().map_err(err)?;
                if v.len() < 2 {
                    return Err(format!("done_logits expected 2 values, got {}", v.len()));
                }
                Some(v[1] > v[0])
            }
            None => None,
        };

        // Commit the staged model state and shadow environment atomically once readback & decoding succeed.
        let real = {
            let mut inner = self.inner.borrow_mut();
            if inner.generation != step_gen {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            inner.engine.restore_state(next_state).map_err(err)?;
            let r = if let Some(env) = inner.shadow_env.as_mut() {
                let out = env.step(&action);
                let fitted = if [out.frame.width, out.frame.height] == [width, height] {
                    out.frame
                } else {
                    resize_frame(&out.frame, [width, height], ResizeMode::Stretch)
                };
                Some((rgb_image_to_rgba(&fitted), out.reward, out.done.is_done()))
            } else {
                None
            };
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

fn validate_step_action(
    action: &Action,
    model_act: &WorldActionConfig,
    shadow_env: Option<&dyn Environment>,
) -> Result<(), String> {
    match (model_act, action) {
        (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
            if (*idx as usize) >= *num_actions {
                return Err(format!("step: discrete action {idx} is out of range 0..{num_actions}"));
            }
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            if vals.len() != *dim {
                return Err(format!(
                    "step: continuous action length {} does not match model dim {dim}",
                    vals.len()
                ));
            }
            if vals.iter().any(|x| !x.is_finite()) {
                return Err("step: continuous action contains non-finite value".into());
            }
        }
        _ => {
            return Err(format!("step: action {action:?} does not match model action config {model_act:?}"));
        }
    }
    if let Some(env) = shadow_env {
        let space = env.action_space();
        if !space.contains(action) {
            return Err(format!(
                "step: action {action:?} is outside active shadow environment `{}` action space {space:?}",
                env.name()
            ));
        }
    }
    Ok(())
}

pub(super) struct StepDownloadTensors {
    frame: Tensor,
    reward: Option<Tensor>,
    done: Option<Tensor>,
}

fn ensure_f32(t: &Tensor) -> Result<Tensor, String> {
    if t.dtype() == DType::F32 {
        Ok(t.clone())
    } else {
        let _g = no_grad();
        t.to_dtype(DType::F32).map_err(err)
    }
}

pub(super) fn prepare_download_tensors(step: &RolloutStep) -> Result<StepDownloadTensors, String> {
    Ok(StepDownloadTensors {
        frame: ensure_f32(&step.frame)?,
        reward: step.reward_tensor.as_ref().map(ensure_f32).transpose()?,
        done: step.done_logits.as_ref().map(ensure_f32).transpose()?,
    })
}

pub(super) async fn download_tensors_gpu(
    ctx: &GpuContext,
    prepared: &StepDownloadTensors,
) -> Result<StepDownloadTensors, String> {
    if prepared.reward.is_none() && prepared.done.is_none() {
        let frame = folo_gpu::download_async(ctx, &prepared.frame).await.map_err(err)?;
        return Ok(StepDownloadTensors { frame, reward: None, done: None });
    }
    let mut refs: Vec<&Tensor> = Vec::with_capacity(3);
    refs.push(&prepared.frame);
    if let Some(ref r) = prepared.reward {
        refs.push(r);
    }
    if let Some(ref d) = prepared.done {
        refs.push(d);
    }
    let mut downloaded = folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?.into_iter();
    let frame = downloaded.next().expect("downloaded frame");
    let reward = prepared.reward.as_ref().map(|_| downloaded.next().expect("downloaded reward"));
    let done = prepared.done.as_ref().map(|_| downloaded.next().expect("downloaded done"));
    Ok(StepDownloadTensors { frame, reward, done })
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
    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor();
    u.clamp(0.0, 255.0) as u8
}

/// Pack an interleaved RGB [`Image`] into tight RGBA (`[R, G, B, 255]`) bytes.
pub(crate) fn rgb_image_to_rgba(img: &Image) -> Vec<u8> {
    let plane = img.width as usize * img.height as usize;
    let mut rgba = vec![255u8; plane * 4];
    for (dst, src) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(img.data.as_chunks::<3>().0) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    rgba
}

//! Action-free passive multi-step anticipation ([`super::OmniRuntime::anticipate_passive_async`])
//! from a cloned live temporal state using null action tokens, supporting both CPU and non-blocking
//! WebGPU batched readback without mutating live temporal or rollout state.

use folo_core::{Tensor, no_grad, with_autocast};
use folo_world::batched_rollout::null_action_step_tensor;

use super::OmniRuntime;
use super::options::{
    MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON, OmniAnticipateOptions, OmniAnticipateOutput,
    OmniAnticipatedStep,
};
use super::step::{PreparedHead, decode_future_for_backend, detections_to_scored_boxes};
use super::temporal::{cast_memory, sample_null_prior, slide_context};
use crate::detector::{Instant, err, ms};
use crate::runtime::{
    FrameFit, TensorDownloadBatch, decode_done_host, decode_omni_reward_host, ensure_f32,
    solver_evals_per_step,
};

fn build_anticipated_step(
    horizon: usize,
    dets: &[folo_vision::nms::Detection],
    reward_t: Option<&Tensor>,
    done_t: Option<&Tensor>,
    class_names: &[String],
    out_fit: FrameFit,
) -> Result<OmniAnticipatedStep, String> {
    let reward = decode_omni_reward_host(reward_t)?;
    let (done_prob, _) = decode_done_host(done_t)?;
    let mut detections = detections_to_scored_boxes(dets, class_names);
    out_fit.unmap_boxes(&mut detections);
    Ok(OmniAnticipatedStep { horizon, detections, reward, done_prob })
}

struct GpuPassiveStep {
    horizon: usize,
    head: Option<PreparedHead>,
    reward: Option<Tensor>,
    done: Option<Tensor>,
}

impl OmniRuntime {
    /// Forecast `horizon` (`1..=MAX_OMNI_ANTICIPATE_HORIZON`) future steps passively using null
    /// action tokens on a cloned snapshot of the live temporal state, without mutating live
    /// temporal or rollout state.
    pub async fn anticipate_passive_async(
        &self,
        horizon: usize,
        opts: OmniAnticipateOptions,
    ) -> Result<OmniAnticipateOutput, String> {
        self.anticipate_passive_at(horizon, opts, None).await
    }

    pub(crate) async fn anticipate_passive_at(
        &self,
        horizon: usize,
        opts: OmniAnticipateOptions,
        expected_gen: Option<u64>,
    ) -> Result<OmniAnticipateOutput, String> {
        let t0 = Instant::now();
        if horizon == 0 || horizon > MAX_OMNI_ANTICIPATE_HORIZON {
            return Err(format!(
                "anticipate_passive_async: horizon must be in 1..={MAX_OMNI_ANTICIPATE_HORIZON}, got {horizon}"
            ));
        }
        let nms = opts.resolve_nms()?;

        let (step_gen, out_fit, class_names, cpu_steps, gpu_steps) = {
            let inner = self.inner.borrow();
            inner.rt.check_gen(expected_gen, "anticipatePassive")?;

            let sample_cfg = opts.resolve_sample_config(&inner.engine.temporal_sample_config())?;
            let total_evals = horizon
                .saturating_mul(sample_cfg.num_steps)
                .saturating_mul(solver_evals_per_step(sample_cfg.solver));
            if total_evals > MAX_OMNI_ANTICIPATE_EVALS {
                return Err(format!(
                    "anticipate_passive_async: total ODE evaluations ({total_evals} = horizon {horizon} * denoise_steps {} * solver evals) exceeds browser cap {MAX_OMNI_ANTICIPATE_EVALS}",
                    sample_cfg.num_steps
                ));
            }
            const NEED_RESET: &str = "anticipate_passive_async: call reset_env or reset_rgba before calling anticipate_passive_async";
            let is_gpu = self.meta.gpu.is_some();
            let (mut context, mut action_history, mut memory, seed, mut counter) = if is_gpu {
                let gs = inner.gpu_temporal.as_ref().ok_or(NEED_RESET)?;
                (gs.context.clone(), gs.action_history.clone(), gs.memory.clone(), gs.seed, gs.philox_counter)
            } else {
                if !inner.temporal_initialized {
                    return Err(NEED_RESET.into());
                }
                let st = inner.engine.temporal_rollout_state();
                (st.context.clone(), st.action_history.clone(), st.memory.clone(), st.seed, st.philox_counter)
            };

            let model_size = inner.engine.world_config().image_size;
            let out_fit =
                inner.last_temporal_fit.unwrap_or(FrameFit::Stretch { from: model_size, to: model_size });
            let pixel_hw = [model_size[1] as usize, model_size[0] as usize];
            let class_names = inner.engine.omni_config().class_names.clone();
            let dtype = inner.engine.dtype();
            let c_z = inner.engine.codec().latent_channels();
            let context_len = inner.engine.omni_config().context_len;
            let use_history = inner.engine.supports_action_history() && context_len > 1;

            let null_step = null_action_step_tensor(
                &inner.engine.omni_config().action,
                use_history,
                dtype,
                inner.engine.device(),
            )
            .map_err(err)?;
            let mut cpu_steps = Vec::with_capacity(if is_gpu { 0 } else { horizon });
            let mut gpu_steps = Vec::with_capacity(if is_gpu { horizon } else { 0 });

            let _ng = no_grad();
            with_autocast(false, || -> Result<(), String> {
                for idx in 0..horizon {
                    let (sampled, full_action) = sample_null_prior(
                        &inner.engine,
                        Some(&null_step),
                        &context,
                        &action_history,
                        memory.as_ref(),
                        None,
                        seed,
                        counter,
                        &sample_cfg,
                    )?;
                    let reward = sampled.reward.as_ref().map(ensure_f32).transpose()?;
                    let done = sampled.done_logits.as_ref().map(ensure_f32).transpose()?;
                    let (dets, head) = decode_future_for_backend(
                        inner.engine.omni_model(),
                        sampled.future_pyramid.as_ref(),
                        pixel_hw,
                        is_gpu,
                        &nms,
                    )?;
                    if is_gpu {
                        gpu_steps.push(GpuPassiveStep { horizon: idx + 1, head, reward, done });
                    } else {
                        cpu_steps.push(build_anticipated_step(
                            idx + 1,
                            &dets,
                            reward.as_ref(),
                            done.as_ref(),
                            &class_names,
                            out_fit,
                        )?);
                    }
                    if idx + 1 < horizon {
                        context = slide_context(&context, sampled.frame, c_z, context_len)?;
                        if use_history {
                            action_history = full_action;
                        }
                        memory =
                            cast_memory(sampled.memory, memory.is_some(), dtype, "anticipate_passive_async")?;
                        counter += 1;
                    }
                }
                Ok(())
            })?;

            (inner.rt.generation, out_fit, class_names, cpu_steps, gpu_steps)
        };

        let steps = if let Some(ctx) = self.meta.gpu.as_ref() {
            let mut batch = TensorDownloadBatch::with_capacity(gpu_steps.len() * 4);
            let indices: Vec<_> = gpu_steps
                .iter()
                .map(|s| {
                    (
                        s.head.as_ref().map(|h| h.push_to(&mut batch)),
                        batch.push_opt(s.reward.as_ref()),
                        batch.push_opt(s.done.as_ref()),
                    )
                })
                .collect();
            let dl = batch.download(ctx).await?;

            let mut steps = Vec::with_capacity(gpu_steps.len());
            for (s, (hi, ri, di)) in gpu_steps.iter().zip(indices) {
                let dets = PreparedHead::decode_opt(s.head.as_ref(), hi, &dl, &nms)?;
                steps.push(build_anticipated_step(
                    s.horizon,
                    &dets,
                    ri.map(|i| &dl[i]),
                    di.map(|i| &dl[i]),
                    &class_names,
                    out_fit,
                )?);
            }
            self.inner.borrow().rt.check_gen(Some(step_gen), "anticipatePassive")?;
            steps
        } else {
            cpu_steps
        };

        let [width, height] = out_fit.output_size();
        Ok(OmniAnticipateOutput { width, height, steps, timing_ms: ms(t0) })
    }
}

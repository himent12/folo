//! Action-free passive multi-step anticipation ([`super::OmniRuntime::anticipate_passive_async`])
//! from a cloned live temporal state using null action tokens, supporting both CPU and non-blocking
//! WebGPU batched readback without mutating live temporal or rollout state.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad, with_autocast};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_world::OdeSolver;

use super::OmniRuntime;
use super::options::{
    MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON, OmniAnticipateOptions, OmniAnticipateOutput,
    OmniAnticipatedStep,
};
use super::step::{PreparedHead, detections_to_scored_boxes};
use super::temporal::{cast_memory, null_action_step_tensor};
use crate::detector::{Instant, err, ms};
use crate::runtime::{FrameFit, TensorDownloadBatch, decode_done_host, decode_omni_reward_host, ensure_f32};

fn solver_evals_per_step(solver: OdeSolver) -> usize {
    match solver {
        OdeSolver::Euler | OdeSolver::UniPc2 => 1,
        OdeSolver::Midpoint | OdeSolver::Heun => 2,
    }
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
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("anticipatePassive cancelled by concurrent reset or restore".into());
            }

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
            let (mut context, mut action_history, mut memory, seed, mut counter) = if self.gpu.is_some() {
                let gs = inner.gpu_temporal.as_ref().ok_or_else(|| {
                    "anticipate_passive_async: call reset_env or reset_rgba before calling anticipate_passive_async"
                        .to_string()
                })?;
                (gs.context.clone(), gs.action_history.clone(), gs.memory.clone(), gs.seed, gs.philox_counter)
            } else {
                if !inner.temporal_initialized {
                    return Err(
                        "anticipate_passive_async: call reset_env or reset_rgba before calling anticipate_passive_async"
                            .into(),
                    );
                }
                let st = inner.engine.temporal_rollout_state();
                (st.context.clone(), st.action_history.clone(), st.memory.clone(), st.seed, st.philox_counter)
            };

            let model_size = inner.engine.world_config().image_size;
            let out_fit =
                inner.last_temporal_fit.unwrap_or(FrameFit::Stretch { from: model_size, to: model_size });
            let pixel_hw = [model_size[1] as usize, model_size[0] as usize];
            let class_names = inner.engine.omni_config().class_names.clone();
            let (device, dtype) = (inner.engine.device(), inner.engine.dtype());
            let c_z = inner.engine.codec().latent_channels();
            let context_len = inner.engine.omni_config().context_len;
            let use_history = inner.engine.supports_action_history() && context_len > 1;
            let (_, _, h, w) = context.dims4().map_err(err)?;
            let null_step =
                null_action_step_tensor(&inner.engine.omni_config().action, use_history, dtype, device)?;

            let mut cpu_steps = if self.gpu.is_none() { Vec::with_capacity(horizon) } else { Vec::new() };
            let mut gpu_steps = if self.gpu.is_some() { Vec::with_capacity(horizon) } else { Vec::new() };

            let _ng = no_grad();
            with_autocast(false, || -> Result<(), String> {
                for idx in 0..horizon {
                    let z0 = if sample_cfg.deterministic_init {
                        Tensor::zeros_with([1, c_z, h, w], dtype, device).map_err(err)?
                    } else {
                        let mut rng = Rng::seed(folo_data::mix_seed(&[seed, counter, 0x5445_4D50]));
                        Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng).map_err(err)?
                    };
                    let full_action = if use_history {
                        let tail = action_history.narrow(1, 1, context_len - 1).map_err(err)?;
                        Tensor::cat(&[tail, null_step.clone()], 1).map_err(err)?
                    } else {
                        null_step.clone()
                    };
                    let sampled = inner
                        .engine
                        .sample_next_frame(
                            &context,
                            &full_action,
                            &z0,
                            memory.as_ref(),
                            None,
                            &sample_cfg,
                            true,
                        )
                        .map_err(err)?;
                    let reward_t = sampled.reward.as_ref().map(ensure_f32).transpose()?;
                    let done_t = sampled.done_logits.as_ref().map(ensure_f32).transpose()?;
                    let omni = inner.engine.omni_model();

                    if self.gpu.is_some() {
                        let head = sampled
                            .future_pyramid
                            .as_ref()
                            .map(|fp| {
                                PreparedHead::from_head_v2(
                                    omni.decode_future_head_eval(fp, pixel_hw).map_err(err)?,
                                )
                            })
                            .transpose()?;
                        gpu_steps.push(GpuPassiveStep {
                            horizon: idx + 1,
                            head,
                            reward: reward_t,
                            done: done_t,
                        });
                    } else {
                        let dets = match &sampled.future_pyramid {
                            Some(fp) => omni
                                .decode_future_head_eval(fp, pixel_hw)
                                .map_err(err)?
                                .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                                .map_err(err)?
                                .pop()
                                .unwrap_or_default(),
                            None => Vec::new(),
                        };
                        let reward = decode_omni_reward_host(reward_t.as_ref())?;
                        let (done_prob, _) = decode_done_host(done_t.as_ref())?;
                        let mut detections = detections_to_scored_boxes(&dets, &class_names);
                        out_fit.unmap_boxes(&mut detections);
                        cpu_steps.push(OmniAnticipatedStep {
                            horizon: idx + 1,
                            detections,
                            reward,
                            done_prob,
                        });
                    }

                    if idx + 1 < horizon {
                        context = if context_len > 1 {
                            let tail = context.narrow(1, c_z, c_z * (context_len - 1)).map_err(err)?;
                            Tensor::cat(&[tail, sampled.frame], 1).map_err(err)?
                        } else {
                            sampled.frame
                        };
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

            if self.gpu.is_none() {
                let [out_w, out_h] = out_fit.output_size();
                return Ok(OmniAnticipateOutput {
                    width: out_w,
                    height: out_h,
                    steps: cpu_steps,
                    timing_ms: ms(t0),
                });
            }

            let step_gen = inner.generation;
            (step_gen, out_fit, class_names, cpu_steps, gpu_steps)
        };
        let _ = cpu_steps;
        let ctx = self.gpu.as_ref().expect("gpu context present");

        let mut batch = TensorDownloadBatch::with_capacity(gpu_steps.len() * 4);
        let indices: Vec<_> = gpu_steps
            .iter()
            .map(|s| {
                let hi = s.head.as_ref().map(|h| h.push_to(&mut batch));
                let ri = batch.push_opt(s.reward.as_ref());
                let di = batch.push_opt(s.done.as_ref());
                (hi, ri, di)
            })
            .collect();
        let dl = batch.download(ctx).await?;

        let mut steps = Vec::with_capacity(gpu_steps.len());
        for (s, (hi, ri, di)) in gpu_steps.iter().zip(indices) {
            let dets = match (&s.head, hi) {
                (Some(prep), Some((hdi, hii))) => prep.decode_host(&dl[hdi], hii.map(|i| &dl[i]), &nms)?,
                _ => Vec::new(),
            };
            let reward = decode_omni_reward_host(ri.map(|i| &dl[i]))?;
            let (done_prob, _) = decode_done_host(di.map(|i| &dl[i]))?;
            let mut detections = detections_to_scored_boxes(&dets, &class_names);
            out_fit.unmap_boxes(&mut detections);
            steps.push(OmniAnticipatedStep { horizon: s.horizon, detections, reward, done_prob });
        }

        if self.inner.borrow().generation != step_gen {
            return Err("anticipatePassive cancelled by concurrent reset or restore".into());
        }

        let [out_w, out_h] = out_fit.output_size();
        Ok(OmniAnticipateOutput { width: out_w, height: out_h, steps, timing_ms: ms(t0) })
    }
}

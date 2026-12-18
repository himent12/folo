//! Batched step execution (`step_batch_inner`) for [`super::BatchedOmniRolloutEngine`]:
//! - Stage 1: Perception + `ObjectPriorInjector` in its own cached [`folo_gpu::ForwardPlans`]
//!   slot — either `FullEncode` (with `B = 1` + tile on broadcast roots) or zero-encoder
//!   `FuturePyramidReuse` directly from `state.last_future` on imagination steps `h >= 1`.
//! - Stage 2: Dynamics ODE integration + optional latent decoding in `self.plans`.

use std::cell::Cell;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, SampleConfig, WorldActionConfig};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{ActionForecastSampling, PreparedObjectPrior};

use super::super::helpers::{
    canonical_f32_bits, ensure_tight_dense, make_prev_n3_tag, prepare_action_batch_tensor, tile_batch,
};
use super::super::sampler::sample_next_frame_omni_prepared_opts;
use super::super::{
    OmniModel, cast_dtype, push_opt_input, resolve_slot_mask, take_future_pyramid, take_slot,
};
use super::BatchedOmniRolloutEngine;
use super::helpers::{
    make_broadcast_root_tag, run_batched_future_prior_planned, run_batched_perception_planned,
};
use super::state::{BatchedOmniStep, BatchedPriorMode, FuturePyramidTag, PrevFutureF3Tag};

impl<M: OmniModel> BatchedOmniRolloutEngine<M> {
    pub(super) fn null_action_batch_tensor(&self, batch_size: usize, use_history: bool) -> Result<Tensor> {
        match &self.model.config().action {
            WorldActionConfig::Discrete { num_actions } => {
                if use_history {
                    Ok(Tensor::full_with([batch_size, 1], *num_actions as f64, DType::U32, self.device)?)
                } else {
                    Ok(Tensor::full_with([batch_size], *num_actions as f64, DType::U32, self.device)?)
                }
            }
            WorldActionConfig::Continuous { dim } => {
                if use_history {
                    Ok(Tensor::zeros_with([batch_size, 1, *dim + 1], self.dtype, self.device)?)
                } else {
                    Ok(Tensor::zeros_with([batch_size, *dim + 1], self.dtype, self.device)?)
                }
            }
        }
    }

    pub(super) fn predict_batch_autonomous_action_tensor(
        &self,
        sampling: ActionForecastSampling,
    ) -> Result<Tensor> {
        let _ng = no_grad();
        with_autocast(false, || -> Result<Tensor> {
            let omni = self.model.omni_model();
            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;
            let prev_n3_valid = self.state.prev_n3.is_some()
                && self.state.prev_n3_tag
                    == Some(make_prev_n3_tag(self.engine_id, &self.state.context, omni));
            let active_prev_n3 = if prev_n3_valid { self.state.prev_n3.as_ref() } else { None };
            let pctx = omni.extract_perception_context_with_prev_n3(&self.state.context, active_prev_n3)?;
            let past_actions = if context_len > 1 {
                Some(self.state.action_history.narrow(1, 1, context_len - 1)?)
            } else {
                None
            };
            let prior_out =
                omni.predict_action_prior(&pctx, self.state.memory.as_ref(), past_actions.as_ref())?;
            let mut act_rng =
                Rng::seed(folo_data::mix_seed(&[self.state.seed, self.state.philox_counter, 0x4241_4354]));
            let step_t =
                prior_out.to_action_step_tensor(sampling, use_history, self.dtype, Some(&mut act_rng))?;
            ensure_tight_dense(&step_t)
        })
    }

    /// Advance all `B` trajectories in latent space using a caller-supplied initial noise tensor
    /// `z0_override` (`[B, C_z, H_op, W_op]`), reusing `self.plans` (`z0_input` is `ins[1]`) with
    /// 100% GPU plan replays.
    pub(crate) fn step_batch_latents_with_z0(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        z0_override: &Tensor,
        emit_future: bool,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, false, emit_future, Some(z0_override))
    }

    pub(super) fn step_batch_inner(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        decode_frames: bool,
        emit_future: bool,
        z0_override: Option<&Tensor>,
    ) -> Result<BatchedOmniStep> {
        let model_cfg = self.model.config();
        let use_history = self.model.supports_action_history() && model_cfg.context_len > 1;
        let action_tensor = prepare_action_batch_tensor(
            &model_cfg.action,
            actions,
            self.state.batch_size,
            use_history,
            self.dtype,
            self.device,
            "BatchedOmniRolloutEngine::step_batch",
        )?;
        self.step_batch_tensor_inner(action_tensor, cfg, decode_frames, emit_future, true, z0_override)
    }

    pub(super) fn step_batch_tensor_inner(
        &mut self,
        action_tensor: Tensor,
        cfg: &SampleConfig,
        decode_frames: bool,
        emit_future: bool,
        allow_cfg: bool,
        z0_override: Option<&Tensor>,
    ) -> Result<BatchedOmniStep> {
        cfg.validate_for_codec(self.model.codec())?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<BatchedOmniStep> {
            let (batch_size, _, h, w) = self.state.context.dims4()?;
            ensure_omni!(
                batch_size == self.state.batch_size,
                "BatchedOmniRolloutEngine::step_batch: context batch {batch_size} != engine batch_size {}",
                self.state.batch_size
            );
            let codec = self.model.codec();
            let c_z = codec.latent_channels();
            let is_pixel_identity = codec.is_pixel_identity();
            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;

            let (tile_z0, z0_input) = if let Some(z0) = z0_override {
                ensure_omni!(
                    z0.dims() == [batch_size, c_z, h, w]
                        && z0.device() == self.device
                        && z0.dtype() == self.dtype,
                    "BatchedOmniRolloutEngine::step_batch_latents_with_z0: z0 ({:?}, {:?}, {}) != expected ([{batch_size}, {c_z}, {h}, {w}], {:?}, {})",
                    z0.dims(),
                    z0.device(),
                    z0.dtype(),
                    self.device,
                    self.dtype
                );
                (false, ensure_tight_dense(z0)?)
            } else {
                let tile = !cfg.deterministic_init
                    && matches!(self.noise_mode, BatchedNoiseMode::Shared)
                    && batch_size > 1;
                let z0 = if cfg.deterministic_init {
                    Tensor::zeros_with([batch_size, c_z, h, w], self.dtype, self.device)?
                } else {
                    let mut step_rng = Rng::seed(folo_data::mix_seed(&[
                        self.state.seed,
                        self.state.philox_counter,
                        0x574F_524C,
                    ]));
                    match self.noise_mode {
                        BatchedNoiseMode::Shared => Tensor::randn_on(
                            [1, c_z, h, w],
                            0.0,
                            1.0,
                            self.dtype,
                            self.device,
                            &mut step_rng,
                        )?,
                        BatchedNoiseMode::Independent => Tensor::randn_on(
                            [batch_size, c_z, h, w],
                            0.0,
                            1.0,
                            self.dtype,
                            self.device,
                            &mut step_rng,
                        )?,
                    }
                };
                (tile, z0)
            };

            let has_rd = model_cfg.predict_reward_done;
            let expected_mem_shape = self.model.memory_shape(batch_size, [h, w]);
            let has_memory = expected_mem_shape.is_some();
            ensure_omni!(
                has_memory == self.state.memory.is_some(),
                "BatchedOmniRolloutEngine::step_batch: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
                self.state.memory.is_some()
            );

            let engine_device = self.device;
            let engine_dtype = self.dtype;
            let want_future_prior_check = self.prior_mode == BatchedPriorMode::FuturePyramidReuse
                && self.model.omni_model().object_prior.is_some()
                && self.model.omni_model().can_reuse_future_pyramid_as_prior();
            let mut future_sig_once =
                if want_future_prior_check { Some(self.cached_future_weights_sig()) } else { None };
            let omni = self.model.omni_model();
            let live_ctx_tag = make_broadcast_root_tag(self.engine_id, &self.state.context);
            let broadcast_valid =
                self.state.broadcast_root && self.state.broadcast_root_tag == Some(live_ctx_tag);
            let use_broadcast_root = broadcast_valid && batch_size > 1 && omni.object_prior.is_some();
            let prev_n3_valid = self.state.prev_n3.is_some()
                && self.state.prev_n3_tag
                    == Some(make_prev_n3_tag(self.engine_id, &self.state.context, omni));
            let active_exact_prev_n3 = if prev_n3_valid { self.state.prev_n3.as_ref() } else { None };
            let want_grounding = omni.dynamics.has_reward_done();

            // Skip `last_future_valid` & `prev_future_f3_valid` checks completely unless
            // `FuturePyramidReuse` is active and eligible on this model.
            let (use_future_prior, future_prev_n3) = if let Some(sig) = future_sig_once {
                let active_prev_future_f3 = self
                    .state
                    .has_valid_prev_future_f3(self.engine_id, Some(sig))
                    .then_some(self.state.prev_future_f3.as_ref())
                    .flatten();
                let last_future_valid = self.state.has_valid_last_future(self.engine_id, Some(sig));
                let fp_prev = active_exact_prev_n3.or(active_prev_future_f3);
                (last_future_valid && (context_len < 2 || fp_prev.is_some()), fp_prev)
            } else {
                (false, None)
            };

            // Stage 1: Perception + ObjectPriorInjector + grounding in its own cached ForwardPlans.
            // Under `FuturePyramidReuse` on steps `h >= 1`, build priors directly from
            // `state.last_future` (skipping `OmniPerceptionEncoder` + `OmniNeck` completely!).
            let (prepared_prior, next_prev_feature) =
                if use_future_prior && let Some(ref last_fp) = self.state.last_future {
                    run_batched_future_prior_planned(
                        omni,
                        &self.perception_plans,
                        &self.externals,
                        last_fp,
                        future_prev_n3,
                        batch_size,
                        want_grounding,
                    )?
                } else {
                    run_batched_perception_planned(
                        &self.model,
                        &self.perception_plans,
                        &self.externals,
                        &self.state.context,
                        active_exact_prev_n3,
                        batch_size,
                        use_broadcast_root,
                        want_grounding,
                    )?
                };

            let has_prior = prepared_prior.is_some();
            let has_grounding = prepared_prior.as_ref().is_some_and(|p| p.grounding.is_some());
            let (sched_tag, sched_param_bits) = cfg.schedule.plan_key_parts();
            let eff_cfg_scale = if allow_cfg { cfg.cfg_scale } else { 1.0 };
            let eff_cfg_rescale = if allow_cfg { cfg.cfg_rescale } else { 0.0 };
            let plan_key = [
                cfg.solver.plan_tag(),
                cfg.num_steps as u64,
                canonical_f32_bits(eff_cfg_scale) as u64,
                canonical_f32_bits(cfg.context_noise_level) as u64,
                u64::from(cfg.clamp_output)
                    | (u64::from(cfg.color_feedback) << 1)
                    | (u64::from(cfg.motion_feedback) << 2),
                sched_tag,
                sched_param_bits,
                canonical_f32_bits(eff_cfg_rescale) as u64,
                u64::from(cfg.deterministic_init)
                    | (u64::from(cfg.antithetic_mean) << 1)
                    | (u64::from(crate::model::fused_omni_ops_enabled()) << 2),
                context_len as u64,
                u64::from(has_rd),
                u64::from(use_history),
                u64::from(has_memory),
                u64::from(decode_frames),
                u64::from(tile_z0),
                u64::from(emit_future),
                (u64::from(has_prior)) | (u64::from(has_grounding) << 1),
            ];
            let slot_key = (plan_key, batch_size, h, w);

            let externals = &self.externals;
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                for t in externals {
                    f(t);
                }
            };

            const SLOT_RGB_FRAME: u16 = 1 << 0;
            const SLOT_NEXT_CTX: u16 = 1 << 1;
            const SLOT_RAW_LATENT: u16 = 1 << 2;
            const SLOT_REWARD: u16 = 1 << 3;
            const SLOT_DONE: u16 = 1 << 4;
            const SLOT_NEXT_ACT_HIST: u16 = 1 << 5;
            const SLOT_NEXT_MEMORY: u16 = 1 << 6;
            const SLOT_FUTURE_PYRAMID: u16 = 1 << 7;
            let recorded_mask = Cell::new(None::<u16>);

            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(8);
            active_inputs.extend([&self.state.context, &z0_input, &action_tensor]);
            let hist_idx =
                push_opt_input(&mut active_inputs, use_history.then_some(&self.state.action_history));
            let mem_idx = push_opt_input(&mut active_inputs, self.state.memory.as_ref());
            let prior_idxs = prepared_prior.as_ref().map(|pp| {
                (
                    push_opt_input(&mut active_inputs, Some(&pp.spatial)).unwrap(),
                    push_opt_input(&mut active_inputs, Some(&pp.cond)).unwrap(),
                    push_opt_input(&mut active_inputs, pp.grounding.as_ref()),
                )
            });

            let model = &self.model;
            let outs = self.plans.run_many::<OmniError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let z0_batch = if tile_z0 { tile_batch(ins[1], batch_size)? } else { ins[1].clone() };
                let full_action = if let Some(hi) = hist_idx {
                    let tail = ins[hi].narrow(1, 1, context_len - 1)?;
                    Tensor::cat(&[tail, ins[2].clone()], 1)?
                } else {
                    ins[2].clone()
                };
                let mem_in = mem_idx.map(|mi| ins[mi]);
                let prior_in = prior_idxs.map(|(si, ci, gi)| PreparedObjectPrior {
                    spatial: ins[si].clone(),
                    cond: ins[ci].clone(),
                    grounding: gi.map(|i| ins[i].clone()),
                });
                let sampled = sample_next_frame_omni_prepared_opts(
                    model,
                    ins[0],
                    &full_action,
                    &z0_batch,
                    mem_in,
                    prior_in.as_ref(),
                    cfg,
                    emit_future,
                    true,
                    allow_cfg,
                )?;

                let mut mask = 0u16;
                let mut out = Vec::with_capacity(11);
                if decode_frames {
                    let rgb_frame = if is_pixel_identity {
                        sampled.frame.clone()
                    } else {
                        model.codec().decode(&sampled.frame)?.mul_scalar(2.0)?.sub_scalar(1.0)?
                    };
                    out.push(rgb_frame);
                    mask |= SLOT_RGB_FRAME;
                }

                let next_ctx_aliases_rgb = decode_frames && is_pixel_identity && context_len == 1;
                if !next_ctx_aliases_rgb {
                    if context_len > 1 {
                        let tail = ins[0].narrow(1, c_z, c_z * (context_len - 1))?;
                        let next_ctx = Tensor::cat(&[tail, sampled.frame], 1)?;
                        out.push(next_ctx);
                    } else {
                        out.push(sampled.frame);
                    }
                    mask |= SLOT_NEXT_CTX;
                }

                let clamped_distinct = is_pixel_identity && cfg.clamp_output;
                let sampled_frame_already_emitted = (decode_frames && is_pixel_identity) || context_len == 1;
                if clamped_distinct || !sampled_frame_already_emitted {
                    out.push(sampled.raw_frame);
                    mask |= SLOT_RAW_LATENT;
                }

                if let Some(r) = sampled.reward {
                    out.push(r);
                    mask |= SLOT_REWARD;
                }
                if let Some(d) = sampled.done_logits {
                    out.push(d);
                    mask |= SLOT_DONE;
                }
                if use_history {
                    out.push(full_action);
                    mask |= SLOT_NEXT_ACT_HIST;
                }
                match (expected_mem_shape, sampled.memory) {
                    (Some(exp_shape), Some(next_mem)) => {
                        if next_mem.dims() != exp_shape || next_mem.device() != engine_device {
                            return Err(OmniError::Invalid(format!(
                                "BatchedOmniRolloutEngine::step_batch: model returned memory ({:?}, {:?}), expected ({exp_shape:?}, {:?})",
                                next_mem.dims(),
                                next_mem.device(),
                                engine_device,
                            )));
                        }
                        let mem_dt = super::super::helpers::memory_dtype(model, engine_dtype);
                        out.push(cast_dtype(next_mem, mem_dt)?);
                        mask |= SLOT_NEXT_MEMORY;
                    }
                    (Some(exp_shape), None) => {
                        return Err(OmniError::Invalid(format!(
                            "BatchedOmniRolloutEngine::step_batch: stateful model omitted memory_out (expected {exp_shape:?})"
                        )));
                    }
                    (None, Some(next_mem)) => {
                        return Err(OmniError::Invalid(format!(
                            "BatchedOmniRolloutEngine::step_batch: stateless model unexpectedly returned memory_out {:?}",
                            next_mem.dims()
                        )));
                    }
                    (None, None) => {}
                }
                if let Some(fp) = sampled.future_pyramid {
                    out.push(fp.f3);
                    out.push(fp.f4);
                    out.push(fp.f5);
                    mask |= SLOT_FUTURE_PYRAMID;
                }
                recorded_mask.set(Some(mask));
                Ok(out)
            })?;

            let slot_mask = resolve_slot_mask(
                recorded_mask.get(),
                &mut self.slot_masks,
                slot_key,
                "BatchedOmniRolloutEngine",
            )?;
            let mut iter = outs.into_iter();
            let frames = take_slot(slot_mask, SLOT_RGB_FRAME, &mut iter);
            let next_context = take_slot(slot_mask, SLOT_NEXT_CTX, &mut iter).unwrap_or_else(|| {
                frames.as_ref().expect("frames output when next_context aliases frames").clone()
            });
            let raw_latents = take_slot(slot_mask, SLOT_RAW_LATENT, &mut iter).unwrap_or_else(|| {
                if decode_frames && is_pixel_identity {
                    frames.as_ref().expect("frames output when raw_latents aliases frames").clone()
                } else {
                    next_context.clone()
                }
            });
            let reward_tensor = take_slot(slot_mask, SLOT_REWARD, &mut iter);
            let done_logits = take_slot(slot_mask, SLOT_DONE, &mut iter);
            if let Some(ah) = take_slot(slot_mask, SLOT_NEXT_ACT_HIST, &mut iter) {
                self.state.action_history = ah;
            }
            if let Some(mem) = take_slot(slot_mask, SLOT_NEXT_MEMORY, &mut iter) {
                self.state.memory = Some(mem);
            }
            let future_pyramid = take_future_pyramid(slot_mask, SLOT_FUTURE_PYRAMID, &mut iter);
            self.state.context = next_context;
            let need_future_sig =
                future_pyramid.is_some() || (use_future_prior && next_prev_feature.is_some());
            if need_future_sig && future_sig_once.is_none() {
                future_sig_once = Some(self.cached_future_weights_sig());
            }
            let omni = self.model.omni_model();
            if use_future_prior {
                // Never stamp approximate `FuturePyramid::f3` into exact `state.prev_n3`; keep
                // exact `prev_n3` clear so any subsequent `FullEncode` or exact RL extraction
                // computes exact `n3_encoder - n3_encoder`.
                self.state.prev_n3 = None;
                self.state.prev_n3_tag = None;
                self.state.prev_future_f3 = next_prev_feature;
                self.state.prev_future_f3_tag = self.state.prev_future_f3.as_ref().map(|pf3| {
                    PrevFutureF3Tag::new_with_sig(
                        self.engine_id,
                        &self.state.context,
                        pf3,
                        future_sig_once.expect("future_sig_once computed"),
                    )
                });
            } else {
                self.state.prev_n3 = next_prev_feature;
                self.state.prev_n3_tag = self
                    .state
                    .prev_n3
                    .as_ref()
                    .map(|_| make_prev_n3_tag(self.engine_id, &self.state.context, omni));
                self.state.prev_future_f3 = None;
                self.state.prev_future_f3_tag = None;
            }
            self.state.broadcast_root = false;
            self.state.broadcast_root_tag = None;
            self.state.last_future = future_pyramid.clone();
            self.state.last_future_tag = self.state.last_future.as_ref().map(|fp| {
                FuturePyramidTag::new_with_sig(
                    self.engine_id,
                    &self.state.context,
                    fp,
                    future_sig_once.expect("future_sig_once computed"),
                )
            });
            self.state.step += 1;
            self.state.philox_counter += 1;

            Ok(BatchedOmniStep {
                frames,
                raw_latents,
                reward_tensor,
                done_logits,
                future_pyramid,
                step: self.state.step,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_data::world::Action;
    use folo_nn::Module;
    use folo_world::{OdeSolver, SampleConfig};

    use crate::engine::{BatchedOmniRolloutEngine, BatchedPriorMode};
    use crate::model::FoloOmniModel;
    use crate::test_util::{make_img, perturb_zero_inits, tiny_disc_cfg};

    fn make_perturbed_model(seed: u64) -> FoloOmniModel {
        let mut rng = Rng::seed(seed);
        let cfg = tiny_disc_cfg(3).with_memory_channels(8).with_reward_done(true).with_object_prior(true);
        let m = FoloOmniModel::new(cfg, &mut rng).unwrap();
        perturb_zero_inits(&m, 0.15, false, &mut rng);
        m.eval();
        m
    }

    #[test]
    fn future_reuse_tags_identical_select_and_weight_mutation_invalidation() {
        let model = make_perturbed_model(9011);
        let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frames = [make_img(3), make_img(9)];
        let acts4 = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];

        let mut eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, 4, 7)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        eng.reset_broadcast(&frames, &[], Some(7)).unwrap();
        assert!(
            eng.state().prev_n3.is_some()
                && eng.state().prev_future_f3.is_none()
                && eng.state().last_future_tag.is_none()
        );
        let _ = eng.step_batch_latents(&acts4).unwrap();
        assert!(eng.state().prev_n3.is_some() && eng.state().last_future_tag.is_some());
        let _ = eng.step_batch_latents(&acts4).unwrap();
        assert!(eng.state().prev_n3.is_none() && eng.state().prev_future_f3.is_some());

        eng.select_branches(&[2, 2, 2, 2]).unwrap();
        assert!(eng.state().broadcast_root && eng.state().prev_future_f3.is_some());
        let _ = eng.step_batch_latents(&acts4).unwrap();
        assert!(eng.state().prev_n3.is_none() && eng.state().prev_future_f3.is_some());

        eng.set_prior_mode(BatchedPriorMode::FullEncode);
        let _ = eng.step_batch_latents(&acts4).unwrap();
        assert!(eng.state().prev_n3.is_some() && eng.state().prev_future_f3.is_none());

        let mut e1 = BatchedOmniRolloutEngine::new(model, scfg, 1, 13)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        e1.reset_broadcast(&frames, &[], Some(13)).unwrap();
        let _ = e1.step_batch_latents(&[Action::Discrete(1)]).unwrap();
        e1.select_branches(&[0]).unwrap();
        let _ = e1.step_batch_latents(&[Action::Discrete(2)]).unwrap();
        assert!(e1.state().prev_n3.is_none() && e1.state().prev_future_f3.is_some());
        let ctx1 = e1.state().context.clone();
        e1.reset_tensor(ctx1.clone(), Some(13)).unwrap();
        assert!(e1.state().prev_future_f3.is_none() && e1.state().last_future_tag.is_none());
        e1.reset_tensor_broadcast(ctx1, Some(13)).unwrap();
        assert!(e1.state().prev_future_f3.is_none() && e1.state().last_future_tag.is_none());

        // In-place future_adapter weight mutation refreshes O(1) sig and forces FullEncode fallback.
        let m2 = make_perturbed_model(9044);
        let fw = m2.named_parameters().into_iter().find(|(n, _)| n.starts_with("future_adapter.")).unwrap().1;
        let mut e2 = BatchedOmniRolloutEngine::new(m2, scfg, 2, 19)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let sig0 = e2.cached_future_weights_sig();
        assert_eq!(sig0, crate::engine::helpers::future_pyramid_weights_sig(e2.omni_model()));
        e2.reset_broadcast(&frames, &[], Some(19)).unwrap();
        let _ = e2.step_batch_latents(&acts4[..2]).unwrap();
        {
            let _ng = no_grad();
            fw.copy_from(&Tensor::zeros_like(&fw).unwrap()).unwrap();
        }
        let sig1 = e2.cached_future_weights_sig();
        assert!(sig1 != sig0 && sig1 == crate::engine::helpers::future_pyramid_weights_sig(e2.omni_model()));
        let _ = e2.step_batch_latents(&acts4[..2]).unwrap();
        assert!(e2.state().prev_future_f3.is_none() && e2.state().prev_n3.is_some());
    }
}

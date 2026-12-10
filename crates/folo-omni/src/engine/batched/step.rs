//! Batched step execution (`step_batch_inner`) for [`super::BatchedOmniRolloutEngine`]:
//! - Stage 1: Perception + `ObjectPriorInjector` in its own cached [`folo_gpu::ForwardPlans`]
//!   slot — either `FullEncode` (with `B = 1` + tile on broadcast roots) or zero-encoder
//!   `FuturePyramidReuse` directly from `state.last_future` on imagination steps `h >= 1`.
//! - Stage 2: Dynamics ODE integration + optional latent decoding in `self.plans`.

use std::cell::Cell;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, SampleConfig};

use crate::error::{OmniError, Result};
use crate::model::{FuturePyramid, PreparedObjectPrior};

use super::super::OmniModel;
use super::super::helpers::{canonical_f32_bits, make_prev_n3_tag, prepare_action_batch_tensor, tile_batch};
use super::super::sampler::sample_next_frame_omni_prepared;
use super::BatchedOmniRolloutEngine;
use super::helpers::{
    make_broadcast_root_tag, run_batched_future_prior_planned, run_batched_perception_planned,
};
use super::state::{BatchedOmniStep, BatchedPriorMode, FuturePyramidTag, PrevFutureF3Tag};

impl<M: OmniModel> BatchedOmniRolloutEngine<M> {
    pub(super) fn step_batch_inner(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        decode_frames: bool,
        emit_future: bool,
    ) -> Result<BatchedOmniStep> {
        cfg.validate()?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<BatchedOmniStep> {
            let (batch_size, _, h, w) = self.state.context.dims4()?;
            if batch_size != self.state.batch_size {
                return Err(OmniError::Invalid(format!(
                    "BatchedOmniRolloutEngine::step_batch: context batch {batch_size} != engine batch_size {}",
                    self.state.batch_size
                )));
            }
            let codec = self.model.codec();
            let c_z = codec.latent_channels();
            let is_pixel_identity = codec.is_pixel_identity();
            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;
            let action_tensor = prepare_action_batch_tensor(
                &model_cfg.action,
                actions,
                batch_size,
                use_history,
                self.dtype,
                self.device,
                "BatchedOmniRolloutEngine::step_batch",
            )?;

            let tile_z0 = !cfg.deterministic_init
                && matches!(self.noise_mode, BatchedNoiseMode::Shared)
                && batch_size > 1;
            let z0_input = if cfg.deterministic_init {
                Tensor::zeros_with([batch_size, c_z, h, w], self.dtype, self.device)?
            } else {
                let mut step_rng = Rng::seed(folo_data::mix_seed(&[
                    self.state.seed,
                    self.state.philox_counter,
                    0x574F_524C,
                ]));
                match self.noise_mode {
                    BatchedNoiseMode::Shared => {
                        Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, self.dtype, self.device, &mut step_rng)?
                    }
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

            let has_rd = model_cfg.predict_reward_done;
            let expected_mem_shape = self.model.memory_shape(batch_size, [h, w]);
            let has_memory = expected_mem_shape.is_some();
            if has_memory != self.state.memory.is_some() {
                return Err(OmniError::Invalid(format!(
                    "BatchedOmniRolloutEngine::step_batch: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
                    self.state.memory.is_some()
                )));
            }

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
                let prev_future_f3_valid = match (&self.state.prev_future_f3, self.state.prev_future_f3_tag) {
                    (Some(pf3), Some(tag)) => {
                        tag == PrevFutureF3Tag::new_with_sig(self.engine_id, &self.state.context, pf3, sig)
                    }
                    _ => false,
                };
                let active_prev_future_f3 =
                    if prev_future_f3_valid { self.state.prev_future_f3.as_ref() } else { None };
                let last_future_valid = match (&self.state.last_future, self.state.last_future_tag) {
                    (Some(fp), Some(tag)) => {
                        tag == FuturePyramidTag::new_with_sig(self.engine_id, &self.state.context, fp, sig)
                    }
                    _ => false,
                };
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
                        omni,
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
            let plan_key = [
                cfg.solver.plan_tag(),
                cfg.num_steps as u64,
                canonical_f32_bits(cfg.cfg_scale) as u64,
                canonical_f32_bits(cfg.context_noise_level) as u64,
                u64::from(cfg.clamp_output),
                sched_tag,
                sched_param_bits,
                canonical_f32_bits(cfg.cfg_rescale) as u64,
                u64::from(cfg.deterministic_init),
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
            active_inputs.push(&self.state.context);
            active_inputs.push(&z0_input);
            active_inputs.push(&action_tensor);
            let hist_idx = if use_history {
                let idx = active_inputs.len();
                active_inputs.push(&self.state.action_history);
                Some(idx)
            } else {
                None
            };
            let mem_idx = if let Some(ref mem) = self.state.memory {
                let idx = active_inputs.len();
                active_inputs.push(mem);
                Some(idx)
            } else {
                None
            };
            let prior_idxs = if let Some(ref pp) = prepared_prior {
                let si = active_inputs.len();
                active_inputs.push(&pp.spatial);
                let ci = active_inputs.len();
                active_inputs.push(&pp.cond);
                let gi = if let Some(ref g) = pp.grounding {
                    let idx = active_inputs.len();
                    active_inputs.push(g);
                    Some(idx)
                } else {
                    None
                };
                Some((si, ci, gi))
            } else {
                None
            };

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
                let sampled = sample_next_frame_omni_prepared(
                    model,
                    ins[0],
                    &full_action,
                    &z0_batch,
                    mem_in,
                    prior_in.as_ref(),
                    cfg,
                    emit_future,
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
                        let next_mem = if next_mem.dtype() == engine_dtype {
                            next_mem
                        } else {
                            next_mem.to_dtype(engine_dtype)?
                        };
                        out.push(next_mem);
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

            let slot_mask = match recorded_mask.get() {
                Some(m) => {
                    self.slot_masks.insert(slot_key, m);
                    m
                }
                None => self.slot_masks.get(&slot_key).copied().ok_or_else(|| {
                    OmniError::Invalid(
                        "BatchedOmniRolloutEngine: missing cached output slot mask for replayed plan".into(),
                    )
                })?,
            };

            let mut iter = outs.into_iter();
            let frames = if (slot_mask & SLOT_RGB_FRAME) != 0 {
                Some(iter.next().expect("frames output"))
            } else {
                None
            };
            let next_context = if (slot_mask & SLOT_NEXT_CTX) != 0 {
                iter.next().expect("shifted context output")
            } else {
                frames.as_ref().expect("frames output when next_context aliases frames").clone()
            };
            let raw_latents = if (slot_mask & SLOT_RAW_LATENT) != 0 {
                iter.next().expect("raw latents output")
            } else if decode_frames && is_pixel_identity {
                frames.as_ref().expect("frames output when raw_latents aliases frames").clone()
            } else {
                next_context.clone()
            };
            let reward_tensor = if (slot_mask & SLOT_REWARD) != 0 { iter.next() } else { None };
            let done_logits = if (slot_mask & SLOT_DONE) != 0 { iter.next() } else { None };
            if (slot_mask & SLOT_NEXT_ACT_HIST) != 0 {
                self.state.action_history = iter.next().expect("shifted action history output");
            }
            if (slot_mask & SLOT_NEXT_MEMORY) != 0 {
                self.state.memory = Some(iter.next().expect("next memory output"));
            }
            let future_pyramid = if (slot_mask & SLOT_FUTURE_PYRAMID) != 0 {
                let f3 = iter.next().expect("future f3");
                let f4 = iter.next().expect("future f4");
                let f5 = iter.next().expect("future f5");
                Some(FuturePyramid { f3, f4, f5 })
            } else {
                None
            };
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
    use folo_data::Image;
    use folo_data::world::Action;
    use folo_nn::Module;
    use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

    use crate::config::{OmniModelConfig, OmniScale};
    use crate::engine::{BatchedOmniRolloutEngine, BatchedPriorMode};
    use crate::model::FoloOmniModel;

    fn make_img(phase: u8) -> Image {
        let mut data = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32u32 {
            for x in 0..32u32 {
                data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
                data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
                data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
            }
        }
        Image { width: 32, height: 32, data }
    }

    fn make_perturbed_model(seed: u64) -> FoloOmniModel {
        let mut rng = Rng::seed(seed);
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true);
        let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for (name, p) in model.named_parameters() {
                if name.contains("spatial_proj.")
                    || name.contains("cond_fc2.")
                    || name.contains("out_conv.")
                    || name.contains("film.proj.")
                    || name.contains("fuse_out.")
                    || name.ends_with(".gamma")
                {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
                }
            }
        }
        model.eval();
        model
    }

    #[test]
    fn future_reuse_separates_prev_future_f3_and_triggers_after_identical_select_branches() {
        let model = make_perturbed_model(9011);
        let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frames = [make_img(3), make_img(9)];
        let acts_b4 = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];

        let mut eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 4, 7)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        eng.reset_broadcast(&frames, &[], Some(7)).unwrap();
        assert!(eng.state().prev_n3.is_some() && eng.state().prev_n3_tag.is_some());
        assert!(eng.state().prev_future_f3.is_none() && eng.state().prev_future_f3_tag.is_none());
        assert!(eng.state().last_future_tag.is_none());

        // Step 0 runs FullEncode (broadcast root) -> populates exact prev_n3 and last_future_tag.
        let _ = eng.step_batch_latents(&acts_b4).unwrap();
        assert!(eng.state().prev_n3.is_some() && eng.state().prev_n3_tag.is_some());
        assert!(eng.state().prev_future_f3.is_none() && eng.state().prev_future_f3_tag.is_none());
        assert!(eng.state().last_future_tag.is_some());

        // Step 1 runs FuturePyramidReuse -> clears exact prev_n3, sets authenticated prev_future_f3.
        let _ = eng.step_batch_latents(&acts_b4).unwrap();
        assert!(eng.state().prev_n3.is_none() && eng.state().prev_n3_tag.is_none());
        assert!(eng.state().prev_future_f3.is_some() && eng.state().prev_future_f3_tag.is_some());
        assert!(eng.state().last_future_tag.is_some());

        // Identical-index select_branches (`beam_width == 1` pattern) keeps authenticated tags and
        // MUST still trigger FuturePyramidReuse on the next step (`h >= 1`)!
        eng.select_branches(&[2, 2, 2, 2]).unwrap();
        assert!(eng.state().broadcast_root);
        assert!(eng.state().prev_n3.is_none() && eng.state().prev_n3_tag.is_none());
        assert!(eng.state().prev_future_f3.is_some() && eng.state().prev_future_f3_tag.is_some());
        assert!(eng.state().last_future_tag.is_some());

        let _ = eng.step_batch_latents(&acts_b4).unwrap();
        assert!(
            eng.state().prev_n3.is_none() && eng.state().prev_future_f3.is_some(),
            "FuturePyramidReuse must trigger after identical-index select_branches at h >= 1"
        );

        // Switching back to FullEncode clears prev_future_f3 and restores exact prev_n3.
        eng.set_prior_mode(BatchedPriorMode::FullEncode);
        let _ = eng.step_batch_latents(&acts_b4).unwrap();
        assert!(eng.state().prev_n3.is_some() && eng.state().prev_n3_tag.is_some());
        assert!(eng.state().prev_future_f3.is_none() && eng.state().prev_future_f3_tag.is_none());

        // Verify `batch_size == 1` (`select_branches(&[0])` at `h >= 1`) also triggers FuturePyramidReuse.
        let mut eng_b1 = BatchedOmniRolloutEngine::new(model, sample_cfg, 1, 13)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        eng_b1.reset_broadcast(&frames, &[], Some(13)).unwrap();
        let _ = eng_b1.step_batch_latents(&[Action::Discrete(1)]).unwrap();
        assert!(eng_b1.state().prev_n3.is_some() && eng_b1.state().prev_future_f3.is_none());
        eng_b1.select_branches(&[0]).unwrap();
        assert!(eng_b1.state().last_future_tag.is_some());
        let _ = eng_b1.step_batch_latents(&[Action::Discrete(2)]).unwrap();
        assert!(
            eng_b1.state().prev_n3.is_none() && eng_b1.state().prev_future_f3.is_some(),
            "B = 1 FuturePyramidReuse must trigger after select_branches(&[0]) at h >= 1"
        );

        // All reset_* methods clear prev_future_f3 and last_future_tag.
        let ctx_b1 = eng_b1.state().context.clone();
        eng_b1.reset_tensor(ctx_b1.clone(), Some(13)).unwrap();
        assert!(eng_b1.state().prev_future_f3.is_none() && eng_b1.state().prev_future_f3_tag.is_none());
        assert!(eng_b1.state().last_future_tag.is_none());

        eng_b1.reset_tensor_broadcast(ctx_b1, Some(13)).unwrap();
        assert!(eng_b1.state().prev_future_f3.is_none() && eng_b1.state().prev_future_f3_tag.is_none());
        assert!(eng_b1.state().last_future_tag.is_none());
    }

    #[test]
    fn cached_future_weights_sig_matches_full_walk_and_invalidates_on_in_place_weight_mutation() {
        let model = make_perturbed_model(9044);
        let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frames = [make_img(2), make_img(7)];
        let acts = [Action::Discrete(0), Action::Discrete(1)];

        // Keep an external handle to a dynamics weight so we can mutate it in-place after step 0.
        let dyn_weight = model
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n.starts_with("future_adapter."))
            .expect("future_adapter weight")
            .1;

        let mut eng = BatchedOmniRolloutEngine::new(model, sample_cfg, 2, 19)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let sig0 = eng.cached_future_weights_sig();
        assert_eq!(sig0, crate::engine::helpers::future_pyramid_weights_sig(eng.omni_model()));

        eng.reset_broadcast(&frames, &[], Some(19)).unwrap();
        let _ = eng.step_batch_latents(&acts).unwrap();
        assert!(eng.state().last_future_tag.is_some());
        assert_eq!(eng.cached_future_weights_sig(), sig0);

        // Mutate weight in-place: `storage_write_epoch()` bumps, O(1) cache refreshes cleanly,
        // matches full walk bit-for-bit, and forces step 1 to fall back to `FullEncode` (leaving
        // `prev_future_f3 = None` and `prev_n3 = Some`).
        {
            let _ng = no_grad();
            let zeros = Tensor::zeros_like(&dyn_weight).unwrap();
            dyn_weight.copy_from(&zeros).unwrap();
        }
        let sig1 = eng.cached_future_weights_sig();
        assert_ne!(sig1, sig0, "in-place weight mutation must change cached future_weights_sig");
        assert_eq!(sig1, crate::engine::helpers::future_pyramid_weights_sig(eng.omni_model()));

        let _ = eng.step_batch_latents(&acts).unwrap();
        assert!(
            eng.state().prev_future_f3.is_none() && eng.state().prev_n3.is_some(),
            "stale FuturePyramidTag after weight mutation must fall back to FullEncode"
        );
    }
}

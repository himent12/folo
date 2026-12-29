//! Batched step execution (`step_batch_inner`) for [`super::BatchedOmniRolloutEngine`]:
//! - Stage 1: Perception + `ObjectPriorInjector` in its own cached [`folo_gpu::ForwardPlans`]
//!   slot — either `FullEncode` (with `B = 1` + tile on broadcast roots) or zero-encoder
//!   `FuturePyramidReuse` directly from `state.last_future` on imagination steps `h >= 1`.
//! - Stage 2: Dynamics ODE integration + optional latent decoding in `self.plans`.

use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, SampleConfig};

use crate::error::{Result, ensure_omni};

#[cfg(not(target_arch = "wasm32"))]
use super::super::helpers::{PreparedPriorTag, make_prepared_prior_tag};
use super::super::helpers::{
    ensure_tight_dense, make_prev_n3_tag, prepare_action_batch_tensor, rollout_noise,
};
use super::super::{OmniModel, RolloutPlan, RolloutSource};
use super::BatchedOmniRolloutEngine;
use super::helpers::make_broadcast_root_tag;
use super::state::{BatchedOmniStep, BatchedPriorMode, FuturePyramidTag, PrevFutureF3Tag};

/// Single-use result of encoding an intermediate imagination state. Keep only
/// the dynamics inputs and exact P3 across actor sampling, never the pyramid.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct ImaginationPrior {
    engine_id: u64,
    prior: Result<crate::model::PreparedObjectPrior>,
    next_n3: Option<Tensor>,
    tag: PreparedPriorTag,
    prev: Option<(folo_core::TensorId, u64)>,
}

pub(super) enum StepOverride<'a> {
    Noise(&'a Tensor),
    #[cfg(not(target_arch = "wasm32"))]
    Perception(ImaginationPrior),
}

impl<M: OmniModel> BatchedOmniRolloutEngine<M> {
    pub(super) fn active_prev_n3(&self) -> Option<&Tensor> {
        self.state.prev_n3.as_ref().filter(|_| {
            self.state.prev_n3_tag
                == Some(make_prev_n3_tag(self.engine_id, &self.state.context, self.model.omni_model()))
        })
    }

    /// Share a full-batch policy encoding with the immediately following step.
    /// The trainer holds no_grad and has already committed this state's memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prepare_imagination(
        &self,
        mode: crate::OmniRlFeatureMode,
    ) -> Result<Option<(crate::OmniRlFeatures, ImaginationPrior)>> {
        // A custom OmniModel may have observable accessors, even for a pixel codec.
        let Some(omni) = (&self.model as &dyn std::any::Any).downcast_ref::<crate::FoloOmniModel>() else {
            return Ok(None);
        };
        let Some(injector) = &omni.object_prior else {
            return Ok(None);
        };
        if !self.device.is_cpu()
            || self.dtype != folo_core::DType::F32
            || folo_core::is_grad_enabled()
            || folo_core::autocast_dtype().is_some()
            || self.prior_mode != BatchedPriorMode::FullEncode
            || self.state.broadcast_root
            || omni.config().latent_space
            || omni.config().pixel_perception
        {
            return Ok(None);
        }
        let tag = make_prepared_prior_tag(&self.state.context, omni);
        let prev = self.active_prev_n3();
        // Leave missing/invalid P3 to the normal paired-frame extraction path.
        if omni.config().context_len >= 2 && prev.is_none() {
            return Ok(None);
        }
        let prev_sig = prev.map(super::state::tensor_sig);
        let ctx = omni.extract_perception_context_with_prev_n3(&self.state.context, prev)?;
        let features = crate::extract_rl_features_from_ctx_mode(&ctx, self.state.memory.as_ref(), mode)?;
        // Surface a prior error at its original point, after sampling the action.
        let prior = injector.prepare(&ctx, omni.dynamics.has_reward_done());
        let next_n3 = (omni.config().context_len >= 2).then_some(ctx.n3);
        Ok(Some((
            features,
            ImaginationPrior { engine_id: self.engine_id, prior, next_n3, tag, prev: prev_sig },
        )))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn step_imagination(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        emit_future: bool,
        prior: Option<ImaginationPrior>,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, false, emit_future, prior.map(StepOverride::Perception))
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
        self.step_batch_inner(actions, cfg, false, emit_future, Some(StepOverride::Noise(z0_override)))
    }

    pub(super) fn step_batch_inner(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        decode_frames: bool,
        emit_future: bool,
        input: Option<StepOverride<'_>>,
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
        self.step_batch_tensor_inner(action_tensor, cfg, decode_frames, emit_future, true, input)
    }

    pub(super) fn step_batch_tensor_inner(
        &mut self,
        action_tensor: Tensor,
        cfg: &SampleConfig,
        decode_frames: bool,
        emit_future: bool,
        allow_cfg: bool,
        input: Option<StepOverride<'_>>,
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
            let c_z = self.model.codec().latent_channels();
            let context_len = self.model.config().context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;

            let (tile_z0, z0_input) = if let Some(StepOverride::Noise(z0)) = input {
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
                let noise_batch = if tile { 1 } else { batch_size };
                let z0 = rollout_noise(
                    [noise_batch, c_z, h, w],
                    cfg.deterministic_init,
                    self.state.seed,
                    self.state.philox_counter,
                    self.dtype,
                    self.device,
                )?;
                (tile, z0)
            };

            let expected_mem_shape = self.model.memory_shape(batch_size, [h, w]);
            let has_memory = expected_mem_shape.is_some();
            ensure_omni!(
                has_memory == self.state.memory.is_some(),
                "BatchedOmniRolloutEngine::step_batch: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
                self.state.memory.is_some()
            );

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
            let active_exact_prev_n3 = self.active_prev_n3();

            // Skip `last_future_valid` & `prev_future_f3_valid` checks completely unless
            // `FuturePyramidReuse` is active and eligible on this model.
            let (future, prev) = if let Some(sig) = future_sig_once {
                let active_prev_future_f3 = self
                    .state
                    .has_valid_prev_future_f3(self.engine_id, Some(sig))
                    .then_some(self.state.prev_future_f3.as_ref())
                    .flatten();
                let last_future_valid = self.state.has_valid_last_future(self.engine_id, Some(sig));
                let fp_prev = active_exact_prev_n3.or(active_prev_future_f3);
                if last_future_valid && (context_len < 2 || fp_prev.is_some()) {
                    (self.state.last_future.as_ref(), fp_prev)
                } else {
                    (None, active_exact_prev_n3)
                }
            } else {
                (None, active_exact_prev_n3)
            };
            let use_future_prior = future.is_some();
            let (prepared_prior, next_prev_feature) = {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    match input {
                        Some(StepOverride::Perception(p))
                            if p.engine_id == self.engine_id
                                && self.prior_mode == BatchedPriorMode::FullEncode
                                && !use_broadcast_root
                                && p.prev == prev.map(super::state::tensor_sig)
                                && p.tag == make_prepared_prior_tag(&self.state.context, omni) =>
                        {
                            #[cfg(test)]
                            {
                                self.shared_perception_hits += 1;
                            }
                            (Some(p.prior?), p.next_n3)
                        }
                        _ => self.plan_perception(future, prev, use_broadcast_root)?,
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = input;
                    self.plan_perception(future, prev, use_broadcast_root)?
                }
            };

            let plan = RolloutPlan {
                model: &self.model,
                cfg,
                allow_cfg,
                source: RolloutSource::Batch {
                    prior: prepared_prior.as_ref(),
                    tile_noise: tile_z0,
                    decode_frames,
                    emit_future,
                },
                context: &self.state.context,
                history: use_history.then_some(&self.state.action_history),
                memory: self.state.memory.as_ref(),
                expected_memory: expected_mem_shape,
                device: self.device,
                dtype: self.dtype,
            };
            let out =
                plan.run(&self.plans, &mut self.slot_masks, &self.externals, &z0_input, &action_tensor)?;
            if let Some(ah) = out.history {
                self.state.action_history = ah;
            }
            self.state.memory = out.memory;
            self.state.context = out.context;
            let future_pyramid = out.future;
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
                frames: out.frames,
                raw_latents: out.raw_latents,
                reward_tensor: out.reward,
                done_logits: out.done_logits,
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn imagination_shares_exact_p3_and_matches_separate_policy_and_dynamics() {
        use folo_core::with_autocast;

        use crate::test_util::tensor_bits;
        use crate::{OmniRlFeatureMode, extract_rl_features_from_batched_state_mode};

        let cfg = SampleConfig::new(OdeSolver::Euler, 2);
        let actions = [Action::Discrete(1), Action::Discrete(3)];
        let mut eng = BatchedOmniRolloutEngine::new(make_perturbed_model(47), cfg, 2, 13).unwrap();
        eng.reset_broadcast(&[make_img(1), make_img(3)], &[], None).unwrap();
        // Broadcast roots bypass sharing even under no_grad; enabled grad bypasses non-broadcast states.
        assert!(
            folo_core::with_no_grad(|| eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial))
                .unwrap()
                .is_none()
        );
        eng.step_batch_latents(&actions).unwrap();
        assert!(eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().is_none());

        let _ng = no_grad();
        assert!(
            with_autocast(true, || eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial)).unwrap().is_none()
        );
        eng.set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        assert!(eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().is_none());
        eng.set_prior_mode(BatchedPriorMode::FullEncode);

        let state = eng.state().clone();
        for mode in
            [OmniRlFeatureMode::LegacyPool, OmniRlFeatureMode::GeoSpatial, OmniRlFeatureMode::ObjectRelations]
        {
            eng.restore_state(&state).unwrap();
            let features =
                extract_rl_features_from_batched_state_mode(eng.omni_model(), &state, Some(2), mode).unwrap();
            let expected = eng.step_batch_latents(&actions).unwrap();
            let after = eng.state().clone();

            eng.restore_state(&state).unwrap();
            let hits_before = eng.shared_perception_hits;
            let (shared, prior) = eng.prepare_imagination(mode).unwrap().unwrap();
            assert_eq!(tensor_bits(&shared.tensor), tensor_bits(&features.tensor));
            let p3_id = prior.next_n3.as_ref().unwrap().id();
            let actual = eng.step_imagination(&actions, &cfg, true, Some(prior)).unwrap();
            assert_eq!(eng.shared_perception_hits, hits_before + 1);
            assert_eq!(eng.active_prev_n3().unwrap().id(), p3_id);
            for (a, b) in [
                (&actual.raw_latents, &expected.raw_latents),
                (actual.reward_tensor.as_ref().unwrap(), expected.reward_tensor.as_ref().unwrap()),
                (actual.done_logits.as_ref().unwrap(), expected.done_logits.as_ref().unwrap()),
                (&eng.state().context, &after.context),
                (eng.active_prev_n3().unwrap(), after.prev_n3.as_ref().unwrap()),
                (eng.state().memory.as_ref().unwrap(), after.memory.as_ref().unwrap()),
            ] {
                assert_eq!(tensor_bits(a), tensor_bits(b));
            }
            assert_eq!(eng.state().philox_counter, after.philox_counter);
        }

        // Changing only engine_id isolates provenance rejection with identical context/prev/tag.
        let snap = eng.state().clone();
        let expected_id = eng.step_batch_latents(&actions).unwrap();
        eng.restore_state(&snap).unwrap();
        let (_, mut bad_id) = eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().unwrap();
        bad_id.engine_id ^= 1;
        let bad_p3_id = bad_id.next_n3.as_ref().unwrap().id();
        let hits_before = eng.shared_perception_hits;
        let actual_id = eng.step_imagination(&actions, &cfg, true, Some(bad_id)).unwrap();
        assert_eq!(eng.shared_perception_hits, hits_before);
        assert_ne!(eng.active_prev_n3().unwrap().id(), bad_p3_id);
        assert_eq!(tensor_bits(&actual_id.raw_latents), tensor_bits(&expected_id.raw_latents));

        // Switching prior_mode after prepare_imagination rejects the FullEncode handoff.
        eng.restore_state(&snap).unwrap();
        let (_, stale_mode) = eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().unwrap();
        eng.set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let expected_fp = eng.step_batch_latents(&actions).unwrap();
        eng.restore_state(&snap).unwrap();
        let hits_before = eng.shared_perception_hits;
        let actual_fp = eng.step_imagination(&actions, &cfg, true, Some(stale_mode)).unwrap();
        assert_eq!(eng.shared_perception_hits, hits_before);
        assert_eq!(tensor_bits(&actual_fp.raw_latents), tensor_bits(&expected_fp.raw_latents));
        eng.set_prior_mode(BatchedPriorMode::FullEncode);

        // In-place context mutation after prepare_imagination invalidates the handoff via storage_version.
        eng.restore_state(&snap).unwrap();
        let (_, stale_ctx) = eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().unwrap();
        let stale_ctx_p3 = stale_ctx.next_n3.as_ref().unwrap().id();
        let mutated = Tensor::randn(eng.state().context.dims(), 0.0, 0.3, &mut Rng::seed(61));
        eng.state().context.copy_from(&mutated).unwrap();
        let mut ref_ctx =
            BatchedOmniRolloutEngine::new(eng.omni_model().clone_weights().unwrap(), cfg, 2, 13).unwrap();
        ref_ctx.restore_state(eng.state()).unwrap();
        let expected_ctx = ref_ctx.step_batch_latents(&actions).unwrap();
        let hits_before = eng.shared_perception_hits;
        let actual_ctx = eng.step_imagination(&actions, &cfg, true, Some(stale_ctx)).unwrap();
        assert_eq!(eng.shared_perception_hits, hits_before);
        assert_ne!(eng.active_prev_n3().unwrap().id(), stale_ctx_p3);
        assert_eq!(tensor_bits(&actual_ctx.raw_latents), tensor_bits(&expected_ctx.raw_latents));

        // Injector writes leave the encoder's P3 valid but invalidate the prepared prior.
        let (_, stale) = eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().unwrap();
        let stale_id = stale.next_n3.as_ref().unwrap().id();
        let weight = &eng.omni_model().object_prior.as_ref().unwrap().parameters()[0];
        weight.copy_from(&Tensor::zeros_like(weight).unwrap()).unwrap();
        assert!(eng.active_prev_n3().is_some());
        let mut ref_eng =
            BatchedOmniRolloutEngine::new(eng.omni_model().clone_weights().unwrap(), cfg, 2, 13).unwrap();
        ref_eng.restore_state(eng.state()).unwrap();
        let expected_mut = ref_eng.step_batch_latents(&actions).unwrap();
        let hits_before = eng.shared_perception_hits;
        let actual_mut = eng.step_imagination(&actions, &cfg, true, Some(stale)).unwrap();
        assert_eq!(eng.shared_perception_hits, hits_before);
        assert_ne!(eng.active_prev_n3().unwrap().id(), stale_id);
        assert_eq!(tensor_bits(&actual_mut.raw_latents), tensor_bits(&expected_mut.raw_latents));

        // Context length 1 shares perception without tracking prev_n3, and no-prior models opt out.
        let mut rng = Rng::seed(83);
        let mut cfg1 =
            tiny_disc_cfg(3).with_memory_channels(4).with_reward_done(true).with_object_prior(true);
        cfg1.context_len = 1;
        let m1 = FoloOmniModel::new(cfg1.clone(), &mut rng).unwrap();
        perturb_zero_inits(&m1, 0.15, false, &mut rng);
        m1.eval();
        let mut e1 = BatchedOmniRolloutEngine::new(m1, cfg, 2, 29).unwrap();
        e1.reset_broadcast(&[make_img(5)], &[], None).unwrap();
        e1.step_batch_latents(&actions).unwrap();
        let s1 = e1.state().clone();
        let f1 = extract_rl_features_from_batched_state_mode(
            e1.omni_model(),
            &s1,
            Some(2),
            OmniRlFeatureMode::LegacyPool,
        )
        .unwrap();
        let exp1 = e1.step_batch_latents(&actions).unwrap();
        e1.restore_state(&s1).unwrap();
        let (sh1, pr1) = e1.prepare_imagination(OmniRlFeatureMode::LegacyPool).unwrap().unwrap();
        assert!(pr1.next_n3.is_none());
        assert_eq!(tensor_bits(&sh1.tensor), tensor_bits(&f1.tensor));
        let act1 = e1.step_imagination(&actions, &cfg, true, Some(pr1)).unwrap();
        assert!(e1.state().prev_n3.is_none());
        assert_eq!(tensor_bits(&act1.raw_latents), tensor_bits(&exp1.raw_latents));

        let m_no_prior = FoloOmniModel::new(cfg1.with_object_prior(false), &mut rng).unwrap();
        let mut e_np = BatchedOmniRolloutEngine::new(m_no_prior, cfg, 2, 31).unwrap();
        e_np.reset_broadcast(&[make_img(5)], &[], None).unwrap();
        e_np.step_batch_latents(&actions).unwrap();
        assert!(e_np.prepare_imagination(OmniRlFeatureMode::LegacyPool).unwrap().is_none());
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

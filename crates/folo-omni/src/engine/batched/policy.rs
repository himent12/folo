//! One perception pass shared by the policy's features and the dynamics step that follows.
//!
//! A closed-loop rollout reads the same state twice: the actor pools features from it, then the dynamics
//! model takes its object prior from it. [`BatchedOmniRolloutEngine::prepare_imagination`] computes both and
//! [`BatchedOmniRolloutEngine::step_imagination`] uses the prior if the state is still the one it describes.

use folo_core::{DType, Tensor};
use folo_data::world::Action;
use folo_world::SampleConfig;

use crate::error::{OmniError, Result};
#[cfg(not(target_arch = "wasm32"))]
use crate::model::FuturePyramid;
use crate::model::PreparedObjectPrior;
#[cfg(not(target_arch = "wasm32"))]
use crate::rl::features::extract_rl_features_from_future_mode;
use crate::rl::features::{extract_rl_features_from_ctx_mode, geospatial_static_externals};
use crate::rl::{OmniRlFeatureMode, OmniRlFeatures};

use super::super::helpers::{PreparedPriorTag, make_prepared_prior_tag};
use super::super::{OmniModel, push_opt_input};
use super::BatchedOmniRolloutEngine;
use super::state::{BatchedOmniStep, BatchedPriorMode};
use super::step::StepOverride;

/// Single-use result of encoding an intermediate imagination state. Keep only
/// the dynamics inputs and exact P3 across actor sampling, never the pyramid.
pub(crate) struct ImaginationPrior {
    pub(super) engine_id: u64,
    pub(super) prior: Result<PreparedObjectPrior>,
    pub(super) next_n3: Option<Tensor>,
    pub(super) tag: PreparedPriorTag,
    pub(super) prev: Option<(folo_core::TensorId, u64)>,
}

impl<M: OmniModel> BatchedOmniRolloutEngine<M> {
    /// Encode every branch once for the policy and for the immediately following step. Returns `None` when
    /// the two would not read the same encoding. The caller holds no_grad and has already committed this
    /// state's memory.
    pub(crate) fn prepare_imagination(
        &self,
        mode: OmniRlFeatureMode,
    ) -> Result<Option<(OmniRlFeatures, ImaginationPrior)>> {
        // A custom OmniModel may have observable accessors, even for a pixel codec.
        let Some(omni) = (&self.model as &dyn std::any::Any).downcast_ref::<crate::FoloOmniModel>() else {
            return Ok(None);
        };
        let Some(injector) = &omni.object_prior else {
            return Ok(None);
        };
        if (self.device.is_cpu() && self.dtype != DType::F32)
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
        let (features, prior, next_n3) = if self.device.is_cpu() {
            let ctx = omni.extract_perception_context_with_prev_n3(&self.state.context, prev)?;
            let features = extract_rl_features_from_ctx_mode(&ctx, self.state.memory.as_ref(), mode)?;
            // Surface a prior error at its original point, after sampling the action.
            let prior = injector.prepare(&ctx, omni.dynamics.has_reward_done());
            (features, prior, (omni.config().context_len >= 2).then_some(ctx.n3))
        } else {
            let (features, prior, next_n3) = self.plan_shared_perception(omni, prev, mode)?;
            (features, Ok(prior), next_n3)
        };
        Ok(Some((
            features,
            ImaginationPrior { engine_id: self.engine_id, prior, next_n3, tag, prev: prev_sig },
        )))
    }

    /// GPU form of the shared pass. Recording it replaces an unplanned encoder pass per policy decision.
    fn plan_shared_perception(
        &self,
        omni: &crate::FoloOmniModel,
        prev_n3: Option<&Tensor>,
        mode: OmniRlFeatureMode,
    ) -> Result<(OmniRlFeatures, PreparedObjectPrior, Option<Tensor>)> {
        let context = &self.state.context;
        let (_, _, h, w) = context.dims4()?;
        let grounding = omni.dynamics.has_reward_done();
        let track_p3 = omni.config().context_len >= 2;
        // Object relations read class maps only.
        let memory = self.state.memory.as_ref().filter(|_| mode != OmniRlFeatureMode::ObjectRelations);
        let mut inputs = vec![context];
        let prev_idx = push_opt_input(&mut inputs, prev_n3);
        let memory_idx = push_opt_input(&mut inputs, memory);
        // Other perception keys start below 4.
        let key = [
            4 | (u64::from(crate::model::fused_omni_ops_enabled()) << 1),
            mode as u64,
            u64::from(prev_idx.is_some()),
            u64::from(memory_idx.is_some()),
            u64::from(grounding),
        ];
        // Plain pooling reads no coordinate grids.
        let geometry = if mode == OmniRlFeatureMode::LegacyPool {
            Vec::new()
        } else {
            geospatial_static_externals(h / 8, w / 8, omni.config().num_classes, self.device, mode)?
        };
        let list_ext = |f: &mut dyn FnMut(&Tensor)| self.externals.iter().chain(&geometry).for_each(f);
        let outs = self.perception_plans.run_many::<OmniError>(&key, &inputs, &list_ext, |ins| {
            let ctx = omni.extract_perception_context_with_prev_n3(ins[0], prev_idx.map(|i| ins[i]))?;
            let features = extract_rl_features_from_ctx_mode(&ctx, memory_idx.map(|i| ins[i]), mode)?;
            let prior = omni
                .prepare_object_prior(&ctx, grounding)?
                .ok_or_else(|| OmniError::Invalid("missing object_prior".into()))?;
            let mut out = vec![features.tensor];
            out.extend(super::helpers::pack_prior_outputs(prior, track_p3.then_some(ctx.n3)));
            Ok(out)
        })?;
        let mut outs = outs.into_iter();
        let features = outs.next().ok_or_else(|| OmniError::Invalid("missing policy features".into()))?;
        let (prior, next_n3) = super::helpers::unpack_prior_outputs(
            outs.collect(),
            grounding,
            track_p3,
            "BatchedOmniRolloutEngine::prepare_imagination",
        )?;
        Ok((OmniRlFeatures::new(features)?, prior, next_n3))
    }

    /// [`extract_rl_features_from_future_mode`] on the current memory. On a GPU the pooling is one recorded
    /// plan, since a closed-loop rollout repeats it at every step.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn future_policy_features(
        &self,
        future: &FuturePyramid,
        prev_n3: Option<&Tensor>,
        mode: OmniRlFeatureMode,
    ) -> Result<OmniRlFeatures> {
        let omni = self.model.omni_model();
        let relations = mode == OmniRlFeatureMode::ObjectRelations;
        let memory = self.state.memory.as_ref();
        let (_, _, h3, w3) = future.f3.dims4()?;
        if self.device.is_cpu() {
            return extract_rl_features_from_future_mode(omni, future, prev_n3, memory, mode);
        }
        // Object relations read class maps only, and only they read the middle level.
        let mut inputs = vec![&future.f3, &future.f5];
        let f4_idx = push_opt_input(&mut inputs, relations.then_some(&future.f4));
        let prev_idx = push_opt_input(&mut inputs, prev_n3.filter(|_| !relations));
        let memory_idx = push_opt_input(&mut inputs, memory.filter(|_| !relations));
        let key = [
            8 | (u64::from(crate::model::fused_omni_ops_enabled()) << 1),
            mode as u64,
            u64::from(prev_idx.is_some()),
            u64::from(memory_idx.is_some()),
        ];
        // Plain pooling reads no coordinate grids.
        let geometry = if mode == OmniRlFeatureMode::LegacyPool {
            Vec::new()
        } else {
            geospatial_static_externals(h3, w3, omni.config().num_classes, self.device, mode)?
        };
        let list_ext = |f: &mut dyn FnMut(&Tensor)| self.externals.iter().chain(&geometry).for_each(f);
        let mut outs = self.perception_plans.run_many::<OmniError>(&key, &inputs, &list_ext, |ins| {
            // Tensors that are not inputs are checked but never read.
            let fp = FuturePyramid {
                f3: ins[0].clone(),
                f4: f4_idx.map_or(&future.f4, |i| ins[i]).clone(),
                f5: ins[1].clone(),
            };
            let prev = prev_idx.map_or(prev_n3, |i| Some(ins[i]));
            let memory = memory_idx.map_or(memory, |i| Some(ins[i]));
            Ok(vec![extract_rl_features_from_future_mode(omni, &fp, prev, memory, mode)?.tensor])
        })?;
        OmniRlFeatures::new(outs.pop().ok_or_else(|| OmniError::Invalid("missing policy features".into()))?)
    }

    pub(crate) fn step_imagination(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        emit_future: bool,
        prior: Option<ImaginationPrior>,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, false, emit_future, prior.map(StepOverride::Perception))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Tensor, no_grad};
    use folo_data::world::Action;
    use folo_nn::Module;
    use folo_world::{OdeSolver, SampleConfig};

    use crate::engine::BatchedOmniRolloutEngine;
    use crate::model::FoloOmniModel;
    use crate::test_util::{
        make_img, max_diff, perturb_zero_inits, private_gpu_with, tensor_bits, tiny_disc_cfg,
    };
    use crate::{
        OmniRlFeatureMode, extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
    };

    /// The CPU form is covered next to the dynamics step.
    #[test]
    fn gpu_shared_perception_matches_separate_policy_and_dynamics() {
        let Some((dev, ctx)) = private_gpu_with(250, None) else { return };
        let _ng = no_grad();
        let sample = SampleConfig::new(OdeSolver::Euler, 1);
        let actions = [0, 3, 1].map(Action::Discrete);
        for dtype in [DType::F32, DType::F16] {
            if dtype == DType::F16 && !ctx.caps().shader_f16 {
                continue;
            }
            for (memory, context_len) in [(8, 2), (0, 1)] {
                let mut rng = Rng::seed(47);
                let mut cfg = tiny_disc_cfg(3)
                    .with_memory_channels(memory)
                    .with_reward_done(true)
                    .with_object_prior(true);
                cfg.context_len = context_len;
                let mut model = FoloOmniModel::new(cfg, &mut rng).unwrap();
                perturb_zero_inits(&model, 0.15, false, &mut rng);
                model.to_dtype(dtype).unwrap();
                model.to_device(dev).unwrap();
                model.eval();
                let mut eng = BatchedOmniRolloutEngine::new(model, sample, 3, 13).unwrap();
                eng.reset_broadcast(&vec![make_img(1); context_len], &[], None).unwrap();
                assert!(eng.prepare_imagination(OmniRlFeatureMode::GeoSpatial).unwrap().is_none());
                eng.step_batch_latents(&actions).unwrap();
                let start = eng.state().clone();
                for mode in [
                    OmniRlFeatureMode::LegacyPool,
                    OmniRlFeatureMode::GeoSpatial,
                    OmniRlFeatureMode::ObjectRelations,
                ] {
                    eng.restore_state(&start).unwrap();
                    let (omni, state) = (eng.omni_model(), eng.state());
                    let want_features =
                        extract_rl_features_from_batched_state_mode(omni, state, None, mode).unwrap();
                    let want = eng.step_batch_latents(&actions).unwrap();
                    // Eager, recorded, then replayed.
                    for pass in 0..3 {
                        eng.restore_state(&start).unwrap();
                        let hits = eng.shared_perception_hits;
                        let (features, prior) = eng.prepare_imagination(mode).unwrap().unwrap();
                        let got = eng.step_imagination(&actions, &sample, true, Some(prior)).unwrap();
                        let label = format!("{dtype} memory {memory} {mode:?} pass {pass}");
                        assert_eq!(eng.shared_perception_hits, hits + 1, "{label}");
                        assert!(max_diff(&features.tensor, &want_features.tensor) < 1e-5, "{label}");
                        let bits = |t: &Option<Tensor>| tensor_bits(t.as_ref().unwrap());
                        assert_eq!(tensor_bits(&got.raw_latents), tensor_bits(&want.raw_latents), "{label}");
                        assert_eq!(bits(&got.reward_tensor), bits(&want.reward_tensor), "{label}");
                        assert_eq!(bits(&got.done_logits), bits(&want.done_logits), "{label}");
                    }
                }
                assert_eq!(eng.perception_plan_refusal(), None);
            }
        }
    }

    #[test]
    fn gpu_future_policy_features_match_unplanned_pooling() {
        let Some((dev, ctx)) = private_gpu_with(249, None) else { return };
        let _ng = no_grad();
        let sample = SampleConfig::new(OdeSolver::Euler, 1);
        let actions = [2, 0].map(Action::Discrete);
        for dtype in [DType::F32, DType::F16] {
            if dtype == DType::F16 && !ctx.caps().shader_f16 {
                continue;
            }
            for memory_channels in [8, 0] {
                let mut rng = Rng::seed(48);
                let cfg = tiny_disc_cfg(3).with_memory_channels(memory_channels).with_reward_done(true);
                let mut model = FoloOmniModel::new(cfg, &mut rng).unwrap();
                perturb_zero_inits(&model, 0.15, false, &mut rng);
                model.to_dtype(dtype).unwrap();
                model.to_device(dev).unwrap();
                model.eval();
                let mut eng = BatchedOmniRolloutEngine::new(model, sample, 2, 13).unwrap();
                eng.reset_broadcast(&[make_img(1), make_img(3)], &[], None).unwrap();
                let mut prev = None;
                // Each mode runs unplanned, recorded, then replayed on different frames.
                for step in 0..4 {
                    let out = eng.step_imagination(&actions, &sample, true, None).unwrap();
                    let future = out.future_pyramid.unwrap();
                    let before = eng.perception_plan_replays();
                    for mode in [
                        OmniRlFeatureMode::LegacyPool,
                        OmniRlFeatureMode::GeoSpatial,
                        OmniRlFeatureMode::ObjectRelations,
                    ] {
                        let memory = eng.state().memory.as_ref();
                        let want = extract_rl_features_from_future_mode(
                            eng.omni_model(),
                            &future,
                            prev.as_ref(),
                            memory,
                            mode,
                        )
                        .unwrap();
                        let got = eng.future_policy_features(&future, prev.as_ref(), mode).unwrap();
                        assert_eq!(
                            tensor_bits(&got.tensor),
                            tensor_bits(&want.tensor),
                            "{dtype} memory {memory_channels} {mode:?} step {step}"
                        );
                    }
                    // The first step has no previous pyramid, so its plans differ from the later ones. Object
                    // relations ignore the previous pyramid, so theirs replays one step sooner. Nothing replays
                    // when plans are off (`FOLO_GPU_NO_PLAN=1`) or the kernels are being profiled.
                    let planned = ctx.forward_plans() && !ctx.profiling();
                    let replays = if planned { [0, 0, 1, 3][step] } else { 0 };
                    assert_eq!(eng.perception_plan_replays() - before, replays);
                    prev = Some(future.f3.detach());
                }
                assert_eq!(eng.perception_plan_refusal(), None);
            }
        }
    }
}

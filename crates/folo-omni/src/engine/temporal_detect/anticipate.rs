//! Multi-step anticipation (`anticipate`, `anticipate_unconditioned`, `anticipate_autonomous`)
//! and eager prior/memory transition helpers for [`TemporalDetectEngine`].

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::{Letterbox, world::Action};

use crate::error::{Result, ensure_omni};
use crate::model::dynamics::DynamicsInput;
use crate::model::{FuturePyramid, PreparedObjectPrior};
use crate::uncertainty::calibration::calibrate_rollout_step;

use super::super::helpers::{
    check_wasm_gpu_readback, ensure_tight_dense, extract_perception_context_for_model, frame_for_perception,
    future_pyramid_pixel_hw, make_prepared_prior_tag, memory_dtype,
};
use super::super::multimodal::{MultiFutureForecast, MultiFutureForecaster};
use super::super::preprocess::unmap_detections;
use super::super::rollout::OmniRolloutState;
use super::super::{
    AutonomousForecastMode, OmniModel, cast_dtype, download_reward_and_done_scalar, validate_memory_out,
};
use super::{AnticipatedStep, PriorStepOut, TemporalDetectEngine, eval_prior_step};

pub(super) fn sample_prior_z0(
    seed: u64,
    philox_counter: u64,
    c_z: usize,
    hw: [usize; 2],
    dtype: folo_core::DType,
    device: folo_core::Device,
    deterministic: bool,
) -> Result<Tensor> {
    if deterministic {
        Ok(Tensor::zeros_with([1, c_z, hw[0], hw[1]], dtype, device)?)
    } else {
        let mut rng = Rng::seed(folo_data::mix_seed(&[seed, philox_counter, 0x5445_4D50]));
        Ok(Tensor::randn_on([1, c_z, hw[0], hw[1]], 0.0, 1.0, dtype, device, &mut rng)?)
    }
}

impl<M: OmniModel> TemporalDetectEngine<M> {
    fn run_anticipated_fork<T>(&mut self, caller: &str, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        ensure_omni!(self.initialized, "{caller}: call reset(initial_frame, seed) first");
        check_wasm_gpu_readback(self.rollout.device(), caller)?;
        let saved = self.rollout.fork_state();
        let res = f(self);
        let _ = self.rollout.restore_state(&saved);
        res
    }

    fn build_anticipated_step(
        &self,
        step: &super::super::rollout::OmniRolloutStep,
        horizon: usize,
        lb: Option<&Letterbox>,
    ) -> Result<AnticipatedStep> {
        let mut detections =
            step.anticipated_detections(self.rollout.omni_model(), &self.nms, self.iou_alpha)?;
        if lb.is_some() {
            unmap_detections(&mut detections, lb);
        }
        let (reward, done_prob) = step.reward_and_done_prob()?;
        Ok(AnticipatedStep { horizon, detections, reward, done_prob, uncertainty: None })
    }

    /// Fork live state O(1), roll out `actions.len()` imagined future steps, decode
    /// [`FuturePyramid`] detections at every horizon `h = 1..=H`, and restore the live state
    /// completely untouched (even on error).
    pub fn anticipate(&mut self, actions: &[Action]) -> Result<Vec<AnticipatedStep>> {
        let lb = self.last_letterbox;
        self.run_anticipated_fork("TemporalDetectEngine::anticipate", |this| {
            actions
                .iter()
                .enumerate()
                .map(|(idx, act)| {
                    let step = this.rollout.step(act)?;
                    this.build_anticipated_step(&step, idx + 1, lb.as_ref())
                })
                .collect()
        })
    }

    /// Like [`Self::anticipate`], applying [`Self::calibration`] temperature scaling (`cls_temperature`,
    /// `done_temperature`) and exponential horizon reliability decay `exp(-lambda * (h - 1))` while
    /// populating [`AnticipatedStep::uncertainty`].
    pub fn anticipate_calibrated(&mut self, actions: &[Action]) -> Result<Vec<AnticipatedStep>> {
        self.calibration.validate()?;
        let cal = self.calibration;
        let lb = self.last_letterbox;
        self.run_anticipated_fork("TemporalDetectEngine::anticipate_calibrated", |this| {
            actions
                .iter()
                .enumerate()
                .map(|(idx, act)| {
                    let step = this.rollout.step(act)?;
                    let mut out = calibrate_rollout_step(
                        &step,
                        this.rollout.omni_model(),
                        &this.nms,
                        this.iou_alpha,
                        &cal,
                        idx + 1,
                    )?;
                    unmap_detections(&mut out.detections, lb.as_ref());
                    Ok(out)
                })
                .collect()
        })
    }

    /// Fork the live streaming state into an external [`MultiFutureForecaster`] (zero weight
    /// cloning, zero mutation of `self`) and produce a clustered multimodal [`MultiFutureForecast`]
    /// over `actions`.
    pub fn anticipate_multimodal_with_engine(
        &self,
        forecaster: &mut MultiFutureForecaster<M>,
        actions: &[Action],
    ) -> Result<MultiFutureForecast> {
        ensure_omni!(
            self.initialized,
            "TemporalDetectEngine::anticipate_multimodal_with_engine: call reset(initial_frame, seed) first"
        );
        check_wasm_gpu_readback(
            self.rollout.device(),
            "TemporalDetectEngine::anticipate_multimodal_with_engine",
        )?;
        forecaster.forecast_from_rollout_state(self.rollout.state(), actions)
    }

    /// Fork live state O(1), roll out `horizon` unconditioned future steps (using the CFG null
    /// action token), decode [`FuturePyramid`] detections at every horizon `h = 1..=horizon`, and
    /// restore the live state completely untouched (even on error).
    pub fn anticipate_unconditioned(&mut self, horizon: usize) -> Result<Vec<AnticipatedStep>> {
        self.anticipate_autonomous(horizon, AutonomousForecastMode::Unconditioned)
    }

    /// Fork live state O(1), roll out `horizon` autonomous action-free future steps under `mode`,
    /// decode [`FuturePyramid`] detections at every horizon `h = 1..=horizon`, and restore the
    /// live state completely untouched (even on error).
    pub fn anticipate_autonomous(
        &mut self,
        horizon: usize,
        mode: AutonomousForecastMode,
    ) -> Result<Vec<AnticipatedStep>> {
        let _ = mode.resolve(
            self.rollout.omni_model().action_prior.is_some(),
            "TemporalDetectEngine::anticipate_autonomous",
        )?;
        self.run_anticipated_fork("TemporalDetectEngine::anticipate_autonomous", |this| {
            (0..horizon)
                .map(|idx| {
                    let (step, _) = this.rollout.step_autonomous_on_device(mode)?;
                    this.build_anticipated_step(&step, idx + 1, None)
                })
                .collect()
        })
    }

    pub(super) fn resolve_prev_n3(&self, prev_context: &Tensor) -> Result<Option<Tensor>> {
        let omni = self.rollout.omni_model();
        let context_len = omni.config().context_len;
        if omni.object_prior.is_none() || context_len < 2 {
            return Ok(None);
        }
        let expected_tag = self.rollout.make_prev_n3_tag(prev_context);
        if let Some(pn3) = self.prev_n3.as_ref()
            && self.prev_n3_tag == Some(expected_tag)
        {
            return Ok(Some(pn3.clone()));
        }
        let c_z = self.rollout.model().codec().latent_channels();
        let c_last = prev_context.narrow(1, c_z * (context_len - 1), c_z)?;
        let frame_in = frame_for_perception(self.rollout.model(), &c_last)?;
        let n3 = cast_dtype(omni.encode_frame_n3(&frame_in)?, self.rollout.dtype())?;
        Ok(Some(ensure_tight_dense(&n3)?))
    }

    pub(super) fn resolve_prev_prepared_prior(
        &self,
        prev_context: &Tensor,
    ) -> Result<Option<PreparedObjectPrior>> {
        let omni = self.rollout.omni_model();
        if omni.object_prior.is_none() {
            return Ok(None);
        }
        let expected_tag = make_prepared_prior_tag(prev_context, omni);
        if let Some(pp) = self.prev_prepared_prior.as_ref()
            && self.prev_prepared_prior_tag == Some(expected_tag)
        {
            return Ok(Some(pp.clone()));
        }
        let prev_state = self.rollout.state();
        let valid_state_prev_n3 = (prev_state.prev_n3.is_some()
            && prev_state.prev_n3_tag == Some(self.rollout.make_prev_n3_tag(prev_context)))
        .then_some(prev_state.prev_n3.as_ref())
        .flatten();
        let pctx =
            extract_perception_context_for_model(self.rollout.model(), prev_context, valid_state_prev_n3)?;
        let Some(fresh) = omni.prepare_object_prior(&pctx, false)? else {
            return Ok(None);
        };
        Ok(Some(PreparedObjectPrior {
            spatial: ensure_tight_dense(&fresh.spatial)?,
            cond: ensure_tight_dense(&fresh.cond)?,
            grounding: None,
        }))
    }

    pub(super) fn advance_action_transition(
        &self,
        prev_context: &Tensor,
        full_prev_action: &Tensor,
        prev_memory: Option<&Tensor>,
        prev_prepared_prior: Option<&PreparedObjectPrior>,
        emit_future: bool,
    ) -> Result<(Option<FuturePyramid>, Option<Tensor>)> {
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let c_z = self.rollout.model().codec().latent_channels();
        let (_, _, h, w) = prev_context.dims4()?;
        let z0 = Tensor::zeros_with([1, c_z, h, w], dtype, device)?;
        let t0 = Tensor::zeros_with([1], dtype, device)?;
        let tau_val = self.rollout.sample_config().context_noise_level;
        let tau = Tensor::full_with([1], if tau_val == 0.0 { 0.0 } else { tau_val as f64 }, dtype, device)?;
        let (fp, mem_out) = self.rollout.omni_model().predict_future_and_memory_only(
            DynamicsInput {
                x_t: &z0,
                context: prev_context,
                t: &t0,
                tau: &tau,
                action: full_prev_action,
                memory: prev_memory,
            },
            prev_prepared_prior,
            emit_future,
        )?;
        let mem_dt = memory_dtype(self.rollout.model(), dtype);
        let next_mem = validate_memory_out(
            prev_memory.is_some(),
            mem_out,
            mem_dt,
            true,
            "TemporalDetectEngine::detect_next: stateful model omitted memory_out during memory transition",
        )?;
        Ok((fp, next_mem))
    }

    pub(super) fn compute_next_prior(
        &self,
        state: &OmniRolloutState,
        prepared_prior: Option<&PreparedObjectPrior>,
    ) -> Result<PriorStepOut> {
        let cfg = *self.rollout.sample_config();
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let c_z = self.rollout.model().codec().latent_channels();
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let (_, _, h, w) = state.context.dims4()?;

        let z0 = sample_prior_z0(
            state.seed,
            state.philox_counter,
            c_z,
            [h, w],
            dtype,
            device,
            cfg.deterministic_init,
        )?;
        let null_step = self.rollout.null_action_step_tensor(use_history)?;
        let full_action = if use_history {
            Tensor::cat(&[state.action_history.narrow(1, 1, context_len - 1)?, null_step], 1)?
        } else {
            null_step
        };

        let compute_rd = self.emit_reward_done && self.rollout.omni_model().dynamics.has_reward_done();
        let (future_pyramid, mem_out, reward_t, done_t) = eval_prior_step(
            self.rollout.model(),
            &state.context,
            &full_action,
            &z0,
            state.memory.as_ref(),
            prepared_prior,
            &cfg,
            compute_rd,
            dtype,
            device,
        )?;
        let mem_dt = memory_dtype(self.rollout.model(), dtype);
        let next_memory = validate_memory_out(
            state.memory.is_some(),
            mem_out,
            mem_dt,
            true,
            "TemporalDetectEngine: stateful model omitted memory_out during prior step",
        )?;
        let anticipated_detections = match &future_pyramid {
            Some(fp) => {
                let omni = self.rollout.omni_model();
                let input_hw = future_pyramid_pixel_hw(fp, omni)?;
                omni.decode_future_detections_planned(fp, input_hw, &self.nms, self.iou_alpha, None)?
                    .pop()
                    .unwrap_or_default()
            }
            None => Vec::new(),
        };
        let (reward, done_prob) =
            download_reward_and_done_scalar(reward_t.as_ref(), done_t.as_ref(), "TemporalDetectEngine")?;
        Ok(PriorStepOut { future_pyramid, next_memory, anticipated_detections, reward, done_prob })
    }
}

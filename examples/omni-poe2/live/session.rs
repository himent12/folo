//! Stateful real-time FOLO-Omni live inference session ([`LiveSession`]) coordinating
//! System-1 60+ Hz [`OmniReflexRunner`], System-2 [`TemporalDetectEngine`], lazy 8-action
//! [`BatchedOmniRolloutEngine`], and continuous [`CursorController`] synthesis.

use std::collections::VecDeque;
use std::time::Instant;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FoloOmniModel, FuturePyramid, OmniActorCritic,
    OmniReflexRunner, TemporalDetectEngine,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::codec::{neg_one_tensor_to_image_checked, tensor_all_finite};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldValueHead};
use image::{ImageBuffer, Rgb, imageops::FilterType};

use crate::{
    ACTION_NAMES, DT_SEC, NUM_ACTIONS, argmax_finite, eval_batched_critic_values, finite_f32, finite_f64,
    prior_mode_label, rl_mode_label,
};

use super::LiveMode;
use super::control::CursorController;
use super::protocol::{
    DEFAULT_HP_PCT, DEFAULT_MANA_PCT, LiveActionBranch, LiveBoxOut, LiveReadyResponse, LiveTickResponse,
    MAX_HORIZON, MAX_SAMPLE_STEPS, sanitize_action_id, sanitize_flow_f32, sanitize_unit_f32,
};
use super::scoring::{
    build_live_callout_banner, dets_threat_risk, dets_to_live_boxes, life_flask_gate,
    score_heuristic_fallback, score_mpc_branches,
};

/// Runtime options passed to [`LiveSession::new`].
#[derive(Clone, Debug)]
pub struct LiveSessionOptions {
    pub prior_mode: BatchedPriorMode,
    pub precision: String,
    pub default_mode: LiveMode,
    pub reflex_stride: usize,
    pub default_horizon: usize,
    pub default_sample_steps: usize,
    pub default_fast_actor_only: bool,
    pub no_imagined_rgb: bool,
}

impl Default for LiveSessionOptions {
    fn default() -> Self {
        Self {
            prior_mode: BatchedPriorMode::FuturePyramidReuse,
            precision: "F32".into(),
            default_mode: LiveMode::Mpc,
            reflex_stride: 0,
            default_horizon: 2,
            default_sample_steps: 2,
            default_fast_actor_only: false,
            no_imagined_rgb: false,
        }
    }
}

/// Per-frame inference overrides and causal telemetry supplied with each live RGB frame.
#[derive(Clone, Copy, Debug)]
pub struct LiveInferParams {
    pub want_imagined_rgb: bool,
    pub fast_actor_only: bool,
    pub reflex_only: bool,
    /// `0` = session default, else `1..=4`.
    pub horizon: u8,
    /// `0` = session default, else `1..=8`.
    pub sample_steps: u8,
    pub hp_pct: f32,
    pub mana_pct: f32,
    pub obs_action: u32,
    pub obs_flow: f32,
}

impl Default for LiveInferParams {
    fn default() -> Self {
        Self {
            want_imagined_rgb: true,
            fast_actor_only: false,
            reflex_only: false,
            horizon: 0,
            sample_steps: 0,
            hp_pct: DEFAULT_HP_PCT,
            mana_pct: DEFAULT_MANA_PCT,
            obs_action: 0,
            obs_flow: 0.0,
        }
    }
}

/// Convert raw `RGB8` bytes (`width × height × 3`) to a model-sized [`Image`], resizing with
/// `FilterType::Triangle` when `(width, height) != (target_w, target_h)`.
pub fn resize_rgb_if_needed(
    width: u32,
    height: u32,
    rgb: Vec<u8>,
    target_w: u32,
    target_h: u32,
) -> Result<Image, Box<dyn std::error::Error>> {
    if width == target_w && height == target_h {
        return Ok(Image::from_raw(width, height, rgb)?);
    }
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgb)
        .ok_or_else(|| format!("RGB payload length does not match {width}x{height}x3"))?;
    let resized = image::imageops::resize(&buf, target_w, target_h, FilterType::Triangle);
    Ok(Image::from_raw(target_w, target_h, resized.into_raw())?)
}

/// Raw `RGB8` imagined future frame returned alongside a [`LiveTickResponse`].
#[derive(Clone, Debug)]
pub struct ImaginedRgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Persistent real-time FOLO-Omni live inference session.
pub struct LiveSession {
    pub(super) td: TemporalDetectEngine<FoloOmniModel>,
    pub(super) reflex: OmniReflexRunner,
    /// Lazily initialized on the first MPC tick so `reflex`/`hybrid`/`fast_actor` avoid 2x VRAM.
    pub(super) batched: Option<BatchedOmniRolloutEngine<FoloOmniModel>>,
    prior_mode: BatchedPriorMode,
    pub(super) ac_opt: Option<OmniActorCritic>,
    vh_opt: Option<WorldValueHead>,
    cursor: CursorController,
    all_acts: Vec<Action>,
    nms_fut: NmsConfig,
    pub(super) frame_ring: VecDeque<Image>,
    pub(super) act_ring: VecDeque<Action>,
    context_len: usize,
    res_w: u32,
    res_h: u32,
    memory_channels: usize,
    model_arch: String,
    model_params: u64,
    precision: String,
    rl_mode: String,
    prior_mode_str: String,
    default_mode: LiveMode,
    reflex_stride: usize,
    default_horizon: usize,
    default_sample_steps: usize,
    default_fast_actor_only: bool,
    no_imagined_rgb: bool,
    pub(super) td_initialized: bool,
    pub(super) td_bootstrapped: bool,
    pub(super) td_in_sync: bool,
    pub(super) tick_idx: u64,
    reset_epoch: u64,
}

impl LiveSession {
    /// Build a live inference session from a loaded `FoloOmniModel` and optional F32 critic.
    pub fn new(
        model: FoloOmniModel,
        ac_opt: Option<OmniActorCritic>,
        vh_opt: Option<WorldValueHead>,
        opts: LiveSessionOptions,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let cfg = model.config().clone();
        if let Some(ref ac) = ac_opt {
            validate_live_discrete_ac(ac)?;
        }
        let [res_w_usize, res_h_usize] = cfg.image_size;
        let res_w = u32::try_from(res_w_usize)?;
        let res_h = u32::try_from(res_h_usize)?;
        let context_len = cfg.context_len.max(1);
        let memory_channels = cfg.memory_channels;
        let model_arch = cfg.scale.as_str().to_string();
        let model_params = model.num_parameters() as u64;
        let rl_mode = rl_mode_label(ac_opt.as_ref(), vh_opt.as_ref());
        let prior_mode_str = prior_mode_label(opts.prior_mode);

        let nms_det = NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() };
        let nms_fut = NmsConfig { conf: 0.22, iou: 0.50, max_det: 20, ..NmsConfig::default() };

        let mut td = TemporalDetectEngine::with_sample_config(
            model,
            SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true),
            nms_det.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )?;
        td.set_use_predictive_fusion(true);
        td.set_emit_reward_done(false);
        td.set_emit_anticipated(false);

        let reflex = OmniReflexRunner::new(nms_det, DEFAULT_IOU_FUSION_ALPHA)?;
        let default_horizon = opts.default_horizon.clamp(1, MAX_HORIZON as usize);
        let default_sample_steps = opts.default_sample_steps.clamp(1, MAX_SAMPLE_STEPS as usize);
        let default_mode = if opts.default_mode == LiveMode::Mpc && opts.default_fast_actor_only {
            LiveMode::FastActor
        } else {
            opts.default_mode
        };
        let reflex_stride = if default_mode == LiveMode::Hybrid { opts.reflex_stride.max(2) } else { 0 };
        let all_acts: Vec<Action> = (0..NUM_ACTIONS as u32).map(Action::Discrete).collect();

        Ok(Self {
            td,
            reflex,
            batched: None,
            prior_mode: opts.prior_mode,
            ac_opt,
            vh_opt,
            cursor: CursorController::new(),
            all_acts,
            nms_fut,
            frame_ring: VecDeque::with_capacity(context_len + 1),
            act_ring: VecDeque::with_capacity(context_len + 1),
            context_len,
            res_w,
            res_h,
            memory_channels,
            model_arch,
            model_params,
            precision: opts.precision,
            rl_mode,
            prior_mode_str,
            default_mode,
            reflex_stride,
            default_horizon,
            default_sample_steps,
            default_fast_actor_only: default_mode == LiveMode::FastActor,
            no_imagined_rgb: opts.no_imagined_rgb,
            td_initialized: false,
            td_bootstrapped: false,
            td_in_sync: true,
            tick_idx: 0,
            reset_epoch: 0,
        })
    }

    /// Model input/output resolution `(width, height)`.
    #[inline]
    pub fn resolution(&self) -> (u32, u32) {
        (self.res_w, self.res_h)
    }

    /// Cached GPU [`OmniReflexRunner`] plan replay counter.
    #[inline]
    pub fn reflex_plan_replays(&self) -> u64 {
        self.reflex.plan_replays()
    }

    /// Last GPU [`OmniReflexRunner`] plan refusal reason, if any.
    #[inline]
    pub fn reflex_plan_refusal(&self) -> Option<String> {
        self.reflex.plan_refusal()
    }

    /// Construct the startup handshake JSON payload.
    pub fn ready_response(&self) -> LiveReadyResponse {
        LiveReadyResponse {
            ready: true,
            read_only: true,
            resolution: [self.res_w, self.res_h],
            model_arch: self.model_arch.clone(),
            model_params: self.model_params,
            precision: self.precision.clone(),
            rl_mode: self.rl_mode.clone(),
            prior_mode: self.prior_mode_str.clone(),
            memory_channels: self.memory_channels,
            default_horizon: self.default_horizon,
            default_sample_steps: self.default_sample_steps,
            default_fast_actor_only: self.default_fast_actor_only,
            default_want_imagined_rgb: !self.no_imagined_rgb,
            default_mode: self.default_mode.as_str().to_string(),
            reflex_stride: self.reflex_stride,
        }
    }

    /// Reset recurrent temporal detection state, reflex cache, cursor smoother, and rolling buffers.
    pub fn reset(&mut self) {
        self.frame_ring.clear();
        self.act_ring.clear();
        self.reflex.reset();
        self.cursor.reset();
        self.td_initialized = false;
        self.td_bootstrapped = false;
        self.td_in_sync = true;
        self.tick_idx = 0;
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
    }

    fn ensure_batched_engine(
        &mut self,
    ) -> Result<&mut BatchedOmniRolloutEngine<FoloOmniModel>, Box<dyn std::error::Error>> {
        if self.batched.is_none() {
            let model_copy = self.td.model().clone_weights()?;
            let sample_cfg =
                SampleConfig::new(OdeSolver::Euler, self.default_sample_steps).with_deterministic_init(true);
            let eng = BatchedOmniRolloutEngine::new(model_copy, sample_cfg, NUM_ACTIONS, 42)?
                .with_prior_mode(self.prior_mode);
            self.batched = Some(eng);
        }
        Ok(self.batched.as_mut().expect("batched initialized"))
    }

    fn push_ring_frame(&mut self, frame: Image, prev_action: Option<Action>) {
        if let Some(prev_act) = prev_action {
            if self.context_len > 1 {
                if self.frame_ring.len() >= self.context_len {
                    self.frame_ring.pop_front();
                    self.act_ring.pop_front();
                }
                self.act_ring.push_back(prev_act);
                self.frame_ring.push_back(frame);
            } else {
                self.frame_ring.clear();
                self.act_ring.clear();
                self.frame_ring.push_back(frame);
            }
        } else {
            self.frame_ring.clear();
            self.act_ring.clear();
            self.frame_ring.push_back(frame);
        }
    }

    fn score_policy_vector(
        scores_vec: &[f32],
        v_opt: Option<f64>,
        is_q: bool,
        cur_boxes: &[LiveBoxOut],
        cur_risk: f64,
        hp_pct: f32,
        mana_pct: f32,
    ) -> Result<(Vec<LiveActionBranch>, usize, bool), Box<dyn std::error::Error>> {
        if scores_vec.len() != NUM_ACTIONS {
            return Err(format!(
                "OmniActorCritic returned {} action scores (expected {NUM_ACTIONS})",
                scores_vec.len()
            )
            .into());
        }
        let hp = sanitize_unit_f32(hp_pct, DEFAULT_HP_PCT);
        let mut branches = Vec::with_capacity(NUM_ACTIONS);
        let mut argmax_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
        let mut any_valid = false;
        for a in 0..NUM_ACTIONS {
            let sc_a = f64::from(scores_vec[a]);
            let tv = if is_q { sc_a } else { v_opt.unwrap_or(f64::NAN) };
            let raw = sc_a + life_flask_gate(a, hp);
            let valid = raw.is_finite() && tv.is_finite();
            if valid {
                argmax_scores[a] = raw;
                any_valid = true;
            }
            branches.push(LiveActionBranch {
                action_id: a as u32,
                action_name: ACTION_NAMES[a].to_string(),
                cum_reward: 0.0,
                threat_risk: finite_f64(cur_risk),
                max_done_prob: 0.0,
                terminal_value: finite_f64(tv),
                rl_score: if valid { raw } else { 0.0 },
                valid,
            });
        }
        if any_valid {
            return Ok((branches, argmax_finite(&argmax_scores), true));
        }
        let (_, fb_best) = score_heuristic_fallback(cur_boxes, cur_risk, hp_pct, mana_pct, 0.0);
        Ok((branches, fb_best, false))
    }

    fn eval_fast_actor_from_td_state(
        &self,
        cur_boxes: &[LiveBoxOut],
        cur_risk: f64,
        hp_pct: f32,
        mana_pct: f32,
    ) -> Result<(Vec<LiveActionBranch>, usize, bool), Box<dyn std::error::Error>> {
        if let Some(ref ac) = self.ac_opt {
            let _ng = no_grad();
            let (scores_vec, v_opt, is_q) = folo_core::with_autocast(false, || -> folo_omni::Result<_> {
                let feats = ac.extract_features_from_state(self.td.model(), self.td.rollout_state())?;
                if ac.config().use_q_critic {
                    let q_vals = ac
                        .predict_q_values(feats.as_tensor())?
                        .to_dtype(DType::F32)?
                        .to_device(Device::Cpu)?
                        .to_vec::<f32>()?;
                    Ok((q_vals, None::<f64>, true))
                } else {
                    let dist = ac.forward_actor(feats.as_tensor())?;
                    let log_probs = dist
                        .discrete_log_probs()?
                        .to_dtype(DType::F32)?
                        .to_device(Device::Cpu)?
                        .to_vec::<f32>()?;
                    let v_vec = ac
                        .predict_value(feats.as_tensor())?
                        .to_dtype(DType::F32)?
                        .to_device(Device::Cpu)?
                        .to_vec::<f32>()?;
                    let vs = v_vec.first().copied().map(f64::from).unwrap_or(f64::NAN);
                    Ok((log_probs, Some(vs), false))
                }
            })?;
            return Self::score_policy_vector(
                &scores_vec,
                v_opt,
                is_q,
                cur_boxes,
                cur_risk,
                hp_pct,
                mana_pct,
            );
        }
        let base_val = if let Some(ref vh) = self.vh_opt {
            let _ng = no_grad();
            folo_core::with_autocast(false, || -> Result<f64, Box<dyn std::error::Error>> {
                let v = vh.predict_value(&self.td.rollout_state().context)?;
                let vals = v.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
                Ok(finite_f64(vals.first().copied().map(f64::from).unwrap_or(0.0)))
            })?
        } else {
            0.0
        };
        let (branches, best_idx) = score_heuristic_fallback(cur_boxes, cur_risk, hp_pct, mana_pct, base_val);
        Ok((branches, best_idx, true))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn plan_mpc_tick(
        &mut self,
        params: LiveInferParams,
        cur_boxes: &[LiveBoxOut],
        cur_risk: f64,
        hp_pct: f32,
        mana_pct: f32,
    ) -> Result<
        (Vec<LiveActionBranch>, usize, bool, Vec<LiveBoxOut>, Option<ImaginedRgb>, usize, usize),
        Box<dyn std::error::Error>,
    > {
        let wf = self.res_w as f32;
        let hf = self.res_h as f32;
        let eff_horizon = if params.horizon == 0 {
            self.default_horizon
        } else {
            (params.horizon as usize).clamp(1, MAX_HORIZON as usize)
        };
        let eff_sample_steps = if params.sample_steps == 0 {
            self.default_sample_steps
        } else {
            (params.sample_steps as usize).clamp(1, MAX_SAMPLE_STEPS as usize)
        };
        let want_imag = !self.no_imagined_rgb && params.want_imagined_rgb;

        let rollout_seed = self.reset_epoch.wrapping_mul(10_000).wrapping_add(self.tick_idx).wrapping_add(42);
        let _ = self.ensure_batched_engine()?;
        let batched = self.batched.as_mut().expect("batched initialized");
        if batched.sample_config().num_steps != eff_sample_steps {
            let sc = SampleConfig::new(OdeSolver::Euler, eff_sample_steps).with_deterministic_init(true);
            batched.set_sample_config(sc)?;
        }
        let ctx_frames = self.frame_ring.make_contiguous();
        let ctx_acts = self.act_ring.make_contiguous();
        batched.reset_broadcast(ctx_frames, ctx_acts, Some(rollout_seed))?;

        let mut cum_r = [0.0f64; NUM_ACTIONS];
        let mut max_d = [0.0f64; NUM_ACTIONS];
        let mut mean_risk = [0.0f64; NUM_ACTIONS];
        let mut branch_ok = [true; NUM_ACTIONS];
        let mut disc = 1.0f64;
        let mut prev_future_f3: Option<Tensor> = None;
        let mut last_future: Option<FuturePyramid> = None;
        let mut final_dets = vec![Vec::new(); NUM_ACTIONS];
        let mut final_raw_latents: Option<Tensor> = None;

        for step in 1..=eff_horizon {
            let bstep = batched.step_batch_latents(&self.all_acts)?;
            let rews = bstep.rewards()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
            let dones = bstep.done_probs()?.unwrap_or_else(|| vec![0.0; NUM_ACTIONS]);
            if rews.len() != NUM_ACTIONS || dones.len() != NUM_ACTIONS {
                return Err(format!(
                    "batched rollout returned {} rewards / {} done_probs (expected {NUM_ACTIONS})",
                    rews.len(),
                    dones.len()
                )
                .into());
            }
            let dets_all = if let Some(ref fp) = bstep.future_pyramid {
                batched.decode_branch_detections(fp, &self.nms_fut, DEFAULT_IOU_FUSION_ALPHA)?
            } else {
                vec![Vec::new(); NUM_ACTIONS]
            };
            for a in 0..NUM_ACTIONS {
                let r = f64::from(rews[a]);
                if r.is_finite() {
                    cum_r[a] += disc * r;
                } else {
                    branch_ok[a] = false;
                }
                let d = f64::from(dones[a]);
                if d.is_finite() {
                    max_d[a] = max_d[a].max(d.clamp(0.0, 1.0));
                } else {
                    branch_ok[a] = false;
                }
                mean_risk[a] += dets_threat_risk(&dets_all[a], wf, hf, hp_pct) / (eff_horizon as f64);
            }
            disc *= 0.95;
            prev_future_f3 = last_future.as_ref().map(|fp| fp.f3.clone());
            last_future = bstep.future_pyramid.clone();
            if step == eff_horizon {
                final_dets = dets_all;
                if want_imag {
                    final_raw_latents = Some(bstep.raw_latents);
                }
            }
        }

        let term_vals = eval_batched_critic_values(
            self.ac_opt.as_ref(),
            self.vh_opt.as_ref(),
            batched,
            last_future.as_ref(),
            prev_future_f3.as_ref(),
        )?;
        if term_vals.len() != NUM_ACTIONS {
            return Err(format!(
                "batched critic returned {} values (expected {NUM_ACTIONS})",
                term_vals.len()
            )
            .into());
        }

        let (branches, mpc_best_idx, rec_valid) =
            score_mpc_branches(&cum_r, &max_d, &mean_risk, &term_vals, &branch_ok, disc, hp_pct);
        let (best_idx, fut_boxes, imag_rgb) = if rec_valid {
            let fut_boxes = dets_to_live_boxes(&final_dets[mpc_best_idx], wf, hf);
            let imag_rgb = if let Some(ref latents) = final_raw_latents {
                let _ng = no_grad();
                let chosen_latent = latents.narrow(0, mpc_best_idx, 1)?;
                if tensor_all_finite(&chosen_latent)? {
                    let rgb_t = batched.decode_latents(&chosen_latent)?;
                    neg_one_tensor_to_image_checked(&rgb_t)?.map(|im| ImaginedRgb {
                        width: im.width,
                        height: im.height,
                        data: im.data,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            (mpc_best_idx, fut_boxes, imag_rgb)
        } else {
            let (_, fb_best) = score_heuristic_fallback(cur_boxes, cur_risk, hp_pct, mana_pct, 0.0);
            (fb_best, Vec::new(), None)
        };
        Ok((branches, best_idx, rec_valid, fut_boxes, imag_rgb, eff_horizon, eff_sample_steps))
    }

    fn resolve_tick_mode(&self, params: LiveInferParams) -> LiveMode {
        if params.reflex_only {
            LiveMode::Reflex
        } else if params.fast_actor_only {
            LiveMode::FastActor
        } else {
            self.default_mode
        }
    }

    fn reset_uninitialized(&mut self) {
        self.frame_ring.clear();
        self.act_ring.clear();
        self.reflex.reset();
        self.cursor.reset();
        self.td_initialized = false;
        self.td_bootstrapped = false;
        self.td_in_sync = true;
    }

    fn resync_td_from_ring(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let seed = self.reset_epoch.wrapping_mul(1009).wrapping_add(7);
        self.td.set_emit_anticipated(false);
        let ring = self.frame_ring.make_contiguous();
        let acts = self.act_ring.make_contiguous();
        if ring.is_empty() {
            return Ok(());
        }
        let _ = self.td.reset(&ring[0], seed)?;
        for (i, ring_frame) in ring.iter().enumerate().skip(1) {
            let act_opt = acts.get(i - 1);
            let _ = self.td.detect_next(ring_frame, act_opt)?;
        }
        self.td_bootstrapped = true;
        self.td_in_sync = true;
        Ok(())
    }

    /// Process one live frame and return `(LiveTickResponse, Option<ImaginedRgb>)`.
    pub fn infer_frame(
        &mut self,
        frame: Image,
        params: LiveInferParams,
    ) -> Result<(LiveTickResponse, Option<ImaginedRgb>), Box<dyn std::error::Error>> {
        let tick_start = Instant::now();
        let hp_pct = sanitize_unit_f32(params.hp_pct, DEFAULT_HP_PCT);
        let mana_pct = sanitize_unit_f32(params.mana_pct, DEFAULT_MANA_PCT);
        let obs_action_id = sanitize_action_id(params.obs_action);
        let obs_flow = sanitize_flow_f32(params.obs_flow);
        let wf = self.res_w as f32;
        let hf = self.res_h as f32;
        let was_initialized = self.td_initialized;
        let eff_mode = self.resolve_tick_mode(params);

        let use_single_plan_reflex = match eff_mode {
            LiveMode::Reflex => true,
            LiveMode::FastActor => self.ac_opt.is_some() || self.vh_opt.is_none(),
            LiveMode::Hybrid => {
                self.reflex_stride >= 2
                    && self.td_bootstrapped
                    && !self.tick_idx.is_multiple_of(self.reflex_stride as u64)
            }
            LiveMode::Mpc => false,
        };

        let (
            detect_ms,
            plan_ms,
            used_prior,
            cur_boxes,
            cur_risk,
            branches,
            best_idx,
            rec_valid,
            fut_boxes,
            imag_rgb,
            eff_horizon,
            eff_sample_steps,
            mode_str,
        ) = if use_single_plan_reflex {
            let r_start = Instant::now();
            if let Some(ref ac) = self.ac_opt
                && let Err(e) = validate_live_discrete_ac(ac)
            {
                if !was_initialized {
                    self.reset_uninitialized();
                }
                return Err(e);
            }
            let reflex_out = match self.reflex.step(self.td.model(), self.ac_opt.as_ref(), &frame) {
                Ok(out) => out,
                Err(e) => {
                    if !was_initialized {
                        self.reset_uninitialized();
                    }
                    return Err(e.into());
                }
            };
            let det_ms = r_start.elapsed().as_secs_f64() * 1000.0;
            let cur_boxes = dets_to_live_boxes(&reflex_out.detections, wf, hf);
            let cur_risk = dets_threat_risk(&reflex_out.detections, wf, hf, hp_pct);

            let p_start = Instant::now();
            let (branches, best_idx, rec_valid) = match reflex_out.policy_scores {
                Some(ref scores) => match Self::score_policy_vector(
                    scores,
                    reflex_out.state_value.map(f64::from),
                    reflex_out.is_q_values,
                    &cur_boxes,
                    cur_risk,
                    hp_pct,
                    mana_pct,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        if !was_initialized {
                            self.reset_uninitialized();
                        }
                        return Err(e);
                    }
                },
                None => {
                    let (b, idx) = score_heuristic_fallback(&cur_boxes, cur_risk, hp_pct, mana_pct, 0.0);
                    (b, idx, true)
                }
            };
            let p_ms = p_start.elapsed().as_secs_f64() * 1000.0;
            self.push_ring_frame(frame, was_initialized.then_some(Action::Discrete(obs_action_id)));
            self.td_initialized = true;
            self.td_in_sync = false;
            (
                det_ms,
                p_ms,
                reflex_out.used_prior,
                cur_boxes,
                cur_risk,
                branches,
                best_idx,
                rec_valid,
                Vec::new(),
                None,
                0usize,
                0usize,
                eff_mode.as_str().to_string(),
            )
        } else {
            let want_anticipated = eff_mode == LiveMode::Hybrid;
            let td_start = Instant::now();
            let td_out = if eff_mode == LiveMode::Hybrid {
                self.td.set_emit_anticipated(true);
                if !self.td_bootstrapped {
                    let seed = self.reset_epoch.wrapping_mul(1009).wrapping_add(7);
                    let out = self.td.reset(&frame, seed)?;
                    self.td_bootstrapped = true;
                    self.td_in_sync = true;
                    out
                } else if !self.td_in_sync {
                    // Strided Hybrid refresh: advance temporal state without applying a mismatched
                    // single-frame action from `t-1 -> t` to the previous strided anchor. Keep
                    // `td_in_sync = false` because intervening reflex frames were skipped, so a
                    // subsequent non-hybrid MPC/ValueHead tick replays the contiguous ring.
                    self.td.detect_next(&frame, None)?
                } else {
                    let prev_act = Action::Discrete(obs_action_id);
                    self.td.detect_next(&frame, Some(&prev_act))?
                }
            } else {
                // Non-hybrid System-2 (`mpc` or `vh_opt` fast-actor): if earlier reflex ticks
                // advanced `frame_ring` ahead of `self.td`, replay the ring so `td` and `frame_ring`
                // stay 100% causally aligned before stepping `frame`.
                if (!self.td_bootstrapped || !self.td_in_sync) && !self.frame_ring.is_empty() {
                    self.resync_td_from_ring()?;
                }
                self.td.set_emit_anticipated(want_anticipated);
                if !self.td_bootstrapped {
                    let seed = self.reset_epoch.wrapping_mul(1009).wrapping_add(7);
                    let out = self.td.reset(&frame, seed)?;
                    self.td_bootstrapped = true;
                    self.td_in_sync = true;
                    out
                } else {
                    let prev_act = Action::Discrete(obs_action_id);
                    let out = self.td.detect_next(&frame, Some(&prev_act))?;
                    self.td_in_sync = true;
                    out
                }
            };
            let det_ms = td_start.elapsed().as_secs_f64() * 1000.0;
            let cur_boxes = dets_to_live_boxes(&td_out.detections, wf, hf);
            let cur_risk = dets_threat_risk(&td_out.detections, wf, hf, hp_pct);

            // Keep Reflex prior, memory, and `prev_n3` synced after ANY System-2 temporal tick so
            // switching from Hybrid or MPC back to Reflex preserves exact `delta_n3` continuity.
            self.reflex.set_world_prior(self.td.pending_prior().cloned(), self.td.latest_memory().cloned());
            if let Some(pn3) = self.td.latest_prev_n3() {
                self.reflex.set_prev_n3(Some(pn3.clone()));
            } else if self.context_len >= 2
                && let Err(e) = self.reflex.seed_prev_n3_from_frame(self.td.model(), &frame)
            {
                if !was_initialized {
                    self.reset_uninitialized();
                }
                return Err(e.into());
            }
            self.reflex.advance_external_frame();
            self.push_ring_frame(frame, was_initialized.then_some(Action::Discrete(obs_action_id)));
            self.td_initialized = true;

            let p_start = Instant::now();
            let plan_res = if eff_mode == LiveMode::Mpc {
                self.plan_mpc_tick(params, &cur_boxes, cur_risk, hp_pct, mana_pct)
            } else {
                self.eval_fast_actor_from_td_state(&cur_boxes, cur_risk, hp_pct, mana_pct).map(
                    |(branches, best_idx, rec_valid)| {
                        let fut = dets_to_live_boxes(&td_out.anticipated_detections, wf, hf);
                        (branches, best_idx, rec_valid, fut, None, 0usize, 0usize)
                    },
                )
            };
            let (branches, best_idx, rec_valid, fut_boxes, imag_rgb, eff_h, eff_s) = match plan_res {
                Ok(v) => v,
                Err(e) => {
                    if !was_initialized {
                        self.reset_uninitialized();
                    }
                    return Err(e);
                }
            };
            let p_ms = p_start.elapsed().as_secs_f64() * 1000.0;
            (
                det_ms,
                p_ms,
                td_out.used_prior,
                cur_boxes,
                cur_risk,
                branches,
                best_idx,
                rec_valid,
                fut_boxes,
                imag_rgb,
                eff_h,
                eff_s,
                eff_mode.as_str().to_string(),
            )
        };

        let chosen = &branches[best_idx];
        let control = self.cursor.update(
            chosen.action_id,
            &cur_boxes,
            &branches,
            cur_risk,
            hp_pct,
            mana_pct,
            rec_valid,
        );
        let total_ms = tick_start.elapsed().as_secs_f64() * 1000.0;
        let lookahead_sec = finite_f64(eff_horizon as f64 * DT_SEC);
        let callout_banner = build_live_callout_banner(
            chosen.action_id,
            hp_pct,
            cur_risk,
            &fut_boxes,
            lookahead_sec,
            rec_valid,
        );
        let observed_action = if !was_initialized {
            "N/A".to_string()
        } else {
            ACTION_NAMES.get(obs_action_id as usize).copied().unwrap_or("Unknown").to_string()
        };

        let resp = LiveTickResponse {
            read_only: true,
            tick_idx: self.tick_idx,
            detect_ms: finite_f64(detect_ms),
            plan_ms: finite_f64(plan_ms),
            total_ms: finite_f64(total_ms),
            cur_threat_risk: finite_f64(cur_risk),
            hp_pct: finite_f32(hp_pct),
            mana_pct: finite_f32(mana_pct),
            observed_action,
            observed_flow_speed: finite_f32(obs_flow),
            used_prior,
            cur_boxes,
            fut_boxes,
            chosen_action_id: chosen.action_id,
            chosen_action_name: chosen.action_name.clone(),
            chosen_value: if rec_valid { chosen.terminal_value } else { 0.0 },
            chosen_reward: if rec_valid { chosen.cum_reward } else { 0.0 },
            chosen_done_prob: if rec_valid { chosen.max_done_prob } else { 0.0 },
            chosen_risk: if rec_valid { chosen.threat_risk } else { finite_f64(cur_risk) },
            recommendation_valid: rec_valid,
            callout_banner,
            action_branches: branches,
            model_arch: self.model_arch.clone(),
            model_params: self.model_params,
            resolution: [self.res_w, self.res_h],
            precision: self.precision.clone(),
            rl_mode: self.rl_mode.clone(),
            prior_mode: self.prior_mode_str.clone(),
            memory_channels: self.memory_channels,
            horizon: eff_horizon,
            sample_steps: eff_sample_steps,
            lookahead_sec,
            mode: mode_str,
            control: Some(control),
        };
        self.tick_idx += 1;
        Ok((resp, imag_rgb))
    }
}

fn validate_live_discrete_ac(ac: &OmniActorCritic) -> Result<(), Box<dyn std::error::Error>> {
    match ac.config().action {
        WorldActionConfig::Discrete { num_actions } if num_actions == NUM_ACTIONS => Ok(()),
        ref other => {
            Err(format!("LiveSession requires a Discrete({NUM_ACTIONS}) OmniActorCritic, got {other:?}")
                .into())
        }
    }
}

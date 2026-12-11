//! Real-time read-only PoE2 Co-Pilot live inference engine (`omni-poe2 live`).
//!
//! Runs a persistent `TemporalDetectEngine` (carrying recurrent `SpatialMemoryCell` & predictive
//! fusion across live ticks) paired with an 8-action counterfactual `BatchedOmniRolloutEngine`
//! (default `FuturePyramidReuse`) and optional F32 `OmniActorCritic` / `WorldValueHead`.
//!
//! Strictly read-only: performs screen-frame perception, imagination, and tactical recommendation
//! ONLY (zero OS input injection, zero game memory reading). Supports both binary-framed
//! stdin/stdout RPC (`--stdin-frames`, keeping `stdout` 100% pure `FLR1` packets and logs on
//! `stderr`) and synthetic latency benchmarking (`--benchmark-ticks <N>`).

mod bench;
pub mod protocol;
mod scoring;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::time::Instant;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FoloOmniModel, FuturePyramid, OmniActorCritic,
    TemporalDetectEngine, load_omni_actor_critic,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::codec::{neg_one_tensor_to_image_checked, tensor_all_finite};
use folo_world::{OdeSolver, SampleConfig, WorldValueHead};
use image::{ImageBuffer, Rgb, imageops::FilterType};

use crate::{
    ACTION_NAMES, CriticPath, DT_SEC, NUM_ACTIONS, argmax_finite, eval_batched_critic_values, finite_f32,
    finite_f64, format_vram_stats, has_flag, init_device, load_omni_model_on_device, parse_arg,
    parse_arg_str, precision_label, prior_mode_label, resolve_critic_path, rl_mode_label,
    validate_known_flags, validate_subdir_name, work_dir_from_args,
};

use self::bench::run_benchmark_ticks;
use self::protocol::{
    DEFAULT_HP_PCT, DEFAULT_MANA_PCT, LiveActionBranch, LiveBoxOut, LiveCommand, LiveControlResponse,
    LiveErrorResponse, LiveReadyResponse, LiveTickResponse, MAX_HORIZON, MAX_SAMPLE_STEPS, read_request,
    sanitize_action_id, sanitize_flow_f32, sanitize_unit_f32, write_json_response,
};
use self::scoring::{
    build_live_callout_banner, dets_threat_risk, dets_to_live_boxes, life_flask_gate,
    score_heuristic_fallback, score_mpc_branches,
};

const LIVE_VALUE_FLAGS: &[&str] = &[
    "--work-dir",
    "--device",
    "--out-subdir",
    "--actor-critic",
    "--value-head",
    "--horizon",
    "--sample-steps",
    "--benchmark-ticks",
];

const LIVE_BOOL_FLAGS: &[&str] = &[
    "--tensor-cores",
    "--f16",
    "--full-encode-prior",
    "--stdin-frames",
    "--fast-actor-only",
    "--no-imagined-rgb",
];

/// Parsed and validated CLI arguments for `omni-poe2 live`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveCliConfig {
    pub work_dir: std::path::PathBuf,
    pub device_str: String,
    pub out_subdir: String,
    pub horizon: usize,
    pub sample_steps: usize,
    pub benchmark_ticks: usize,
    pub tensor_cores: bool,
    pub want_f16: bool,
    pub full_encode_prior: bool,
    pub stdin_frames: bool,
    pub fast_actor_only: bool,
    pub no_imagined_rgb: bool,
}

/// Validate and parse `omni-poe2 live` CLI arguments before touching devices or files.
pub fn parse_live_cli(args: &[String]) -> Result<LiveCliConfig, Box<dyn std::error::Error>> {
    validate_known_flags(args, LIVE_VALUE_FLAGS, LIVE_BOOL_FLAGS)?;
    let work_dir = work_dir_from_args(args)?;
    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    if device_str != "gpu" && device_str != "cpu" {
        return Err(format!("invalid --device `{device_str}` (expected `gpu` or `cpu`)").into());
    }
    let out_subdir = validate_subdir_name(
        "--out-subdir",
        &parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".to_string()),
    )?;
    let horizon: usize = parse_arg(args, "--horizon", 2usize)?;
    if !(1..=MAX_HORIZON as usize).contains(&horizon) {
        return Err(format!("invalid --horizon `{horizon}` (expected 1..={MAX_HORIZON})").into());
    }
    let sample_steps: usize = parse_arg(args, "--sample-steps", 2usize)?;
    if !(1..=MAX_SAMPLE_STEPS as usize).contains(&sample_steps) {
        return Err(
            format!("invalid --sample-steps `{sample_steps}` (expected 1..={MAX_SAMPLE_STEPS})").into()
        );
    }
    let benchmark_ticks: usize = parse_arg(args, "--benchmark-ticks", 0usize)?;
    let stdin_frames = has_flag(args, "--stdin-frames");
    if !stdin_frames && benchmark_ticks == 0 {
        return Err(
            "omni-poe2 live requires either `--stdin-frames` (binary RPC) or `--benchmark-ticks <N>` (N >= 1)"
                .into(),
        );
    }
    if stdin_frames && benchmark_ticks > 0 {
        return Err("`--stdin-frames` and `--benchmark-ticks > 0` are mutually exclusive".into());
    }
    Ok(LiveCliConfig {
        work_dir,
        device_str,
        out_subdir,
        horizon,
        sample_steps,
        benchmark_ticks,
        tensor_cores: has_flag(args, "--tensor-cores"),
        want_f16: has_flag(args, "--f16"),
        full_encode_prior: has_flag(args, "--full-encode-prior"),
        stdin_frames,
        fast_actor_only: has_flag(args, "--fast-actor-only"),
        no_imagined_rgb: has_flag(args, "--no-imagined-rgb"),
    })
}

/// Runtime options passed to [`LiveSession::new`].
#[derive(Clone, Debug)]
pub struct LiveSessionOptions {
    pub prior_mode: BatchedPriorMode,
    pub precision: String,
    pub default_horizon: usize,
    pub default_sample_steps: usize,
    pub default_fast_actor_only: bool,
    pub no_imagined_rgb: bool,
}

/// Per-frame inference overrides and causal telemetry supplied with each live RGB frame.
#[derive(Clone, Copy, Debug)]
pub struct LiveInferParams {
    pub want_imagined_rgb: bool,
    pub fast_actor_only: bool,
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

/// Persistent real-time read-only FOLO-Omni live inference session.
pub struct LiveSession {
    td: TemporalDetectEngine<FoloOmniModel>,
    batched: BatchedOmniRolloutEngine<FoloOmniModel>,
    ac_opt: Option<OmniActorCritic>,
    vh_opt: Option<WorldValueHead>,
    all_acts: Vec<Action>,
    nms_fut: NmsConfig,
    frame_ring: VecDeque<Image>,
    act_ring: VecDeque<Action>,
    context_len: usize,
    res_w: u32,
    res_h: u32,
    memory_channels: usize,
    model_arch: String,
    model_params: u64,
    precision: String,
    rl_mode: String,
    prior_mode_str: String,
    default_horizon: usize,
    default_sample_steps: usize,
    default_fast_actor_only: bool,
    no_imagined_rgb: bool,
    td_initialized: bool,
    tick_idx: u64,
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
        let [res_w_usize, res_h_usize] = cfg.image_size;
        let res_w = u32::try_from(res_w_usize)?;
        let res_h = u32::try_from(res_h_usize)?;
        let context_len = cfg.context_len.max(1);
        let memory_channels = cfg.memory_channels;
        let model_arch = cfg.scale.as_str().to_string();
        let model_params = model.num_parameters() as u64;
        let rl_mode = rl_mode_label(ac_opt.as_ref(), vh_opt.as_ref());
        let prior_mode_str = prior_mode_label(opts.prior_mode);

        let model_td = model.clone_weights()?;
        let nms_det = NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() };
        let nms_fut = NmsConfig { conf: 0.22, iou: 0.50, max_det: 20, ..NmsConfig::default() };

        let mut td = TemporalDetectEngine::with_sample_config(
            model_td,
            SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true),
            nms_det,
            DEFAULT_IOU_FUSION_ALPHA,
        )?;
        td.set_use_predictive_fusion(true);
        td.set_emit_reward_done(false);

        let default_horizon = opts.default_horizon.clamp(1, MAX_HORIZON as usize);
        let default_sample_steps = opts.default_sample_steps.clamp(1, MAX_SAMPLE_STEPS as usize);
        let sample_cfg =
            SampleConfig::new(OdeSolver::Euler, default_sample_steps).with_deterministic_init(true);
        let batched = BatchedOmniRolloutEngine::new(model, sample_cfg, NUM_ACTIONS, 42)?
            .with_prior_mode(opts.prior_mode);
        let all_acts: Vec<Action> = (0..NUM_ACTIONS as u32).map(Action::Discrete).collect();

        Ok(Self {
            td,
            batched,
            ac_opt,
            vh_opt,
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
            default_horizon,
            default_sample_steps,
            default_fast_actor_only: opts.default_fast_actor_only,
            no_imagined_rgb: opts.no_imagined_rgb,
            td_initialized: false,
            tick_idx: 0,
            reset_epoch: 0,
        })
    }

    /// Model input/output resolution `(width, height)`.
    #[inline]
    pub fn resolution(&self) -> (u32, u32) {
        (self.res_w, self.res_h)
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
        }
    }

    /// Reset recurrent temporal detection state and rolling frame/action ring buffers.
    pub fn reset(&mut self) {
        self.frame_ring.clear();
        self.act_ring.clear();
        self.td_initialized = false;
        self.tick_idx = 0;
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
    }

    fn eval_fast_actor_scores(
        &self,
        cur_boxes: &[LiveBoxOut],
        cur_risk: f64,
        hp_pct: f32,
        mana_pct: f32,
    ) -> Result<(Vec<LiveActionBranch>, usize, bool), Box<dyn std::error::Error>> {
        let hp = sanitize_unit_f32(hp_pct, DEFAULT_HP_PCT);
        if let Some(ref ac) = self.ac_opt {
            let _ng = no_grad();
            let raw_out = folo_core::with_autocast(false, || -> folo_omni::Result<_> {
                let feats = ac.extract_features_from_state(self.td.model(), self.td.rollout_state())?;
                if ac.config().use_q_critic {
                    // Q-critic fast path: 1 forward pass & 1 GPU->CPU readback only.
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
            let (scores_vec, v_opt, is_q) = raw_out;
            if scores_vec.len() != NUM_ACTIONS {
                return Err(format!(
                    "OmniActorCritic returned {} action scores (expected {NUM_ACTIONS})",
                    scores_vec.len()
                )
                .into());
            }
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
            return Ok((branches, fb_best, false));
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
    fn plan_tick(
        &mut self,
        params: LiveInferParams,
        cur_boxes: &[LiveBoxOut],
        cur_risk: f64,
        anticipated_dets: &[folo_vision::nms::Detection],
        hp_pct: f32,
        mana_pct: f32,
    ) -> Result<
        (Vec<LiveActionBranch>, usize, bool, Vec<LiveBoxOut>, Option<ImaginedRgb>, usize, usize, String),
        Box<dyn std::error::Error>,
    > {
        let wf = self.res_w as f32;
        let hf = self.res_h as f32;
        let fast_actor = self.default_fast_actor_only || params.fast_actor_only;
        if fast_actor {
            let (branches, best_idx, rec_valid) =
                self.eval_fast_actor_scores(cur_boxes, cur_risk, hp_pct, mana_pct)?;
            let fut_boxes = dets_to_live_boxes(anticipated_dets, wf, hf);
            return Ok((branches, best_idx, rec_valid, fut_boxes, None, 0, 0, "fast_actor".to_string()));
        }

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

        if self.batched.sample_config().num_steps != eff_sample_steps {
            let sc = SampleConfig::new(OdeSolver::Euler, eff_sample_steps).with_deterministic_init(true);
            self.batched.set_sample_config(sc)?;
        }

        let rollout_seed = self.reset_epoch.wrapping_mul(10_000).wrapping_add(self.tick_idx).wrapping_add(42);
        let ctx_frames = self.frame_ring.make_contiguous();
        let ctx_acts = self.act_ring.make_contiguous();
        self.batched.reset_broadcast(ctx_frames, ctx_acts, Some(rollout_seed))?;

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
            let bstep = self.batched.step_batch_latents(&self.all_acts)?;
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
                self.batched.decode_branch_detections(fp, &self.nms_fut, DEFAULT_IOU_FUSION_ALPHA)?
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
            &self.batched,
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
                    let rgb_t = self.batched.decode_latents(&chosen_latent)?;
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
        Ok((
            branches,
            best_idx,
            rec_valid,
            fut_boxes,
            imag_rgb,
            eff_horizon,
            eff_sample_steps,
            "mpc".to_string(),
        ))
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

        // 1. Streaming temporal detection (carries persistent SpatialMemoryCell & predictive fusion).
        let td_start = Instant::now();
        let td_out = if !was_initialized {
            let seed = self.reset_epoch.wrapping_mul(1009).wrapping_add(7);
            let out = self.td.reset(&frame, seed)?;
            self.frame_ring.clear();
            self.act_ring.clear();
            self.frame_ring.push_back(frame);
            self.td_initialized = true;
            out
        } else {
            let prev_act = Action::Discrete(obs_action_id);
            let out = self.td.detect_next(&frame, Some(&prev_act))?;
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
            out
        };
        let detect_ms = td_start.elapsed().as_secs_f64() * 1000.0;
        let cur_boxes = dets_to_live_boxes(&td_out.detections, wf, hf);
        let cur_risk = dets_threat_risk(&td_out.detections, wf, hf, hp_pct);

        // 2. Planning: ultra-low-latency Fast-Actor-Only OR 8-Action Counterfactual Lookahead MPC.
        // If tick 0 fails during planning, roll back initialization so `td_initialized == (tick_idx > 0)`
        // stays strictly consistent on the next frame.
        let plan_start = Instant::now();
        let plan_res =
            self.plan_tick(params, &cur_boxes, cur_risk, &td_out.anticipated_detections, hp_pct, mana_pct);
        let (branches, best_idx, rec_valid, fut_boxes, imag_rgb, eff_horizon, eff_sample_steps, mode_str) =
            match plan_res {
                Ok(v) => v,
                Err(e) => {
                    if !was_initialized {
                        self.frame_ring.clear();
                        self.act_ring.clear();
                        self.td_initialized = false;
                    }
                    return Err(e);
                }
            };
        let plan_ms = plan_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = tick_start.elapsed().as_secs_f64() * 1000.0;

        let lookahead_sec = finite_f64(eff_horizon as f64 * DT_SEC);
        let chosen = &branches[best_idx];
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
            used_prior: td_out.used_prior,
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
        };
        self.tick_idx += 1;
        Ok((resp, imag_rgb))
    }
}

fn is_broken_pipe_err(err: &(dyn std::error::Error + 'static)) -> bool {
    err.downcast_ref::<io::Error>().is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
}

/// Serve binary `FLV1` -> `FLR1` RPC frames over `(reader, writer)` until EOF or `Shutdown`.
pub fn serve_stdin_rpc<R: Read, W: Write>(
    session: &mut LiveSession,
    reader: &mut R,
    writer: &mut W,
) -> Result<u64, Box<dyn std::error::Error>> {
    let ready = session.ready_response();
    write_json_response(writer, 0, &ready, None)?;

    let mut processed = 0u64;
    loop {
        let req = match read_request(reader) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(e) => {
                let err_resp = LiveErrorResponse { ok: false, read_only: true, error: e.to_string() };
                let _ = write_json_response(writer, 1, &err_resp, None);
                return Err(e);
            }
        };
        match req.cmd {
            LiveCommand::Shutdown => {
                let ack = LiveControlResponse { ok: true, read_only: true, event: "shutdown".into() };
                if let Err(e) = write_json_response(writer, 0, &ack, None)
                    && !is_broken_pipe_err(e.as_ref())
                {
                    return Err(e);
                }
                break;
            }
            LiveCommand::Reset => {
                session.reset();
                let ack = LiveControlResponse { ok: true, read_only: true, event: "reset".into() };
                write_json_response(writer, 0, &ack, None)?;
            }
            LiveCommand::Infer => {
                let (tw, th) = session.resolution();
                let params = LiveInferParams {
                    want_imagined_rgb: req.want_imagined_rgb(),
                    fast_actor_only: req.fast_actor_only(),
                    horizon: req.horizon,
                    sample_steps: req.sample_steps,
                    hp_pct: req.hp_pct,
                    mana_pct: req.mana_pct,
                    obs_action: req.obs_action,
                    obs_flow: req.obs_flow,
                };
                match resize_rgb_if_needed(req.width, req.height, req.rgb_payload, tw, th)
                    .and_then(|img| session.infer_frame(img, params))
                {
                    Ok((tick_resp, imag_opt)) => {
                        let imag_ref = imag_opt.as_ref().map(|im| (im.width, im.height, im.data.as_slice()));
                        write_json_response(writer, 0, &tick_resp, imag_ref)?;
                        processed += 1;
                    }
                    Err(e) => {
                        let err_resp = LiveErrorResponse { ok: false, read_only: true, error: e.to_string() };
                        write_json_response(writer, 1, &err_resp, None)?;
                    }
                }
            }
        }
    }
    Ok(processed)
}

/// Entrypoint for `omni-poe2 live`.
pub fn run_live(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_live_cli(args)?;
    let out_dir = cli.work_dir.join(&cli.out_subdir);
    let critic_path = resolve_critic_path(args, &out_dir)?;

    let device = init_device(&cli.device_str, cli.tensor_cores)?;
    let model_path = out_dir.join("omni_poe2.folo");
    let (model, using_f16) = load_omni_model_on_device(&model_path, device, cli.want_f16, true)?;
    let (ac_opt, vh_opt) = match critic_path {
        CriticPath::ActorCritic(p) => (Some(load_omni_actor_critic(&p, device)?.0), None),
        CriticPath::ValueHead(p) => (None, Some(WorldValueHead::load_folo(&p, device)?)),
        CriticPath::None => (None, None),
    };
    let precision = precision_label(using_f16, device);
    let prior_mode = if cli.full_encode_prior {
        BatchedPriorMode::FullEncode
    } else {
        BatchedPriorMode::FuturePyramidReuse
    };

    let mut session = LiveSession::new(
        model,
        ac_opt,
        vh_opt,
        LiveSessionOptions {
            prior_mode,
            precision,
            default_horizon: cli.horizon,
            default_sample_steps: cli.sample_steps,
            default_fast_actor_only: cli.fast_actor_only,
            no_imagined_rgb: cli.no_imagined_rgb,
        },
    )?;

    let ready = session.ready_response();
    eprintln!(
        "[omni-poe2 live] READ-ONLY CO-PILOT ready: {} ({:.2}M @ {}x{}, {}, {}, mem={}ch, prior={}, h={}, steps={}, fast_actor={})",
        ready.model_arch,
        ready.model_params as f64 / 1e6,
        ready.resolution[0],
        ready.resolution[1],
        ready.precision,
        ready.rl_mode,
        ready.memory_channels,
        ready.prior_mode,
        ready.default_horizon,
        ready.default_sample_steps,
        ready.default_fast_actor_only,
    );
    if let Some(vram) = format_vram_stats(device) {
        eprintln!("[omni-poe2 live] {vram}");
    }

    if cli.benchmark_ticks > 0 {
        run_benchmark_ticks(&mut session, cli.benchmark_ticks, device)?;
        return Ok(());
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let n = serve_stdin_rpc(&mut session, &mut reader, &mut writer)?;
    eprintln!("[omni-poe2 live] shutdown cleanly after {n} live ticks.");
    Ok(())
}

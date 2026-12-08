//! Built-in reference contestants (`OmniOracleEntry`, `CopyLastOmniEntry`, `StatelessOracleVisionEntry`)
//! and normalized-to-pixel box conversion helpers for `folo-bench::omni`.

use std::collections::HashMap;

use folo_data::Image;
use folo_data::world::{
    Action, DoneFlag, Environment, FrameBox, create_env, env_entity_classes, expert_action,
};
use folo_vision::{Detection, Truth, Xyxy};

use super::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::WorldRolloutContext;

/// Converts a normalized `[0, 1]` [`FrameBox`] into pixel-space [`Xyxy`] coordinates clamped to `resolution`.
#[inline]
pub fn frame_box_to_xyxy(fb: &FrameBox, resolution: [u32; 2]) -> Xyxy {
    let wf = resolution[0] as f32;
    let hf = resolution[1] as f32;
    let x1 = ((fb.cx - fb.w * 0.5) * wf).clamp(0.0, wf);
    let y1 = ((fb.cy - fb.h * 0.5) * hf).clamp(0.0, hf);
    let x2 = ((fb.cx + fb.w * 0.5) * wf).clamp(0.0, wf);
    let y2 = ((fb.cy + fb.h * 0.5) * hf).clamp(0.0, hf);
    Xyxy::new(x1, y1, x2, y2)
}

/// Converts normalized [`FrameBox`]es into pixel-space [`Truth`] boxes for [`folo_vision::Evaluator`].
pub fn frame_boxes_to_truths(boxes: &[FrameBox], resolution: [u32; 2]) -> Vec<Truth> {
    let mut out = Vec::with_capacity(boxes.len());
    for fb in boxes {
        let bbox = frame_box_to_xyxy(fb, resolution);
        if bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1 {
            out.push(Truth { bbox, class: fb.class_id });
        }
    }
    out
}

/// Converts normalized [`FrameBox`]es into exact pixel-space [`Detection`]s with confidence `1.0`.
pub fn frame_boxes_to_detections(boxes: &[FrameBox], resolution: [u32; 2]) -> Vec<Detection> {
    let mut out = Vec::with_capacity(boxes.len());
    for fb in boxes {
        let bbox = frame_box_to_xyxy(fb, resolution);
        if bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1 {
            out.push(Detection { bbox, score: 1.0, class: fb.class_id });
        }
    }
    out
}

/// Deterministic 128-bit FNV-1a digest of an RGB frame's dimensions and pixel bytes.
pub(crate) fn frame_digest_128(frame: &Image) -> (u64, u64) {
    let mut lo: u64 = 0xAF63_DC4C_8601_EC8C;
    let mut hi: u64 = 0xCBF2_9CE4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            lo = (lo ^ b as u64).wrapping_mul(0x0100_0000_01B3);
            hi = (hi ^ ((b as u64) << 1) ^ (lo >> 56)).wrapping_mul(0x0100_0000_01B3);
        }
    };
    feed(&frame.width.to_le_bytes());
    feed(&frame.height.to_le_bytes());
    feed(&frame.data);
    (hi, lo)
}

/// Filters detections to those not hidden under a blackout occlusion patch in `observed` relative to `clean`.
///
/// A box is considered occluded (and therefore invisible to a stateless single-frame detector) when at least
/// 50% of its non-black interior pixels (`max(r, g, b) >= 16` in `clean`) were blacked out to `[0, 0, 0]` in
/// `observed`. Zero-`libm` integer arithmetic only.
pub(crate) fn visible_under_occlusion(observed: &Image, clean: &Image, dets: &[Detection]) -> Vec<Detection> {
    if observed.width != clean.width
        || observed.height != clean.height
        || observed.data.len() != clean.data.len()
    {
        return Vec::new();
    }
    let (w, h) = (clean.width as usize, clean.height as usize);
    let mut kept = Vec::with_capacity(dets.len());
    for det in dets {
        let x0 = (det.bbox.x1.floor().max(0.0) as usize).min(w);
        let y0 = (det.bbox.y1.floor().max(0.0) as usize).min(h);
        let x1 = (det.bbox.x2.ceil().clamp(0.0, w as f32) as usize).min(w);
        let y1 = (det.bbox.y2.ceil().clamp(0.0, h as f32) as usize).min(h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let mut nonblack = 0u64;
        let mut blacked = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * w + x) * 3;
                let cr = clean.data[idx];
                let cg = clean.data[idx + 1];
                let cb = clean.data[idx + 2];
                if cr.max(cg).max(cb) >= 16 {
                    nonblack += 1;
                    if observed.data[idx] == 0 && observed.data[idx + 1] == 0 && observed.data[idx + 2] == 0 {
                        blacked += 1;
                    }
                }
            }
        }
        let occluded = nonblack > 0 && blacked * 100 >= nonblack * 50;
        if !occluded {
            kept.push(*det);
        }
    }
    kept
}

/// Exact ground-truth simulator oracle implementing [`OmniEntry`].
///
/// Serves as the upper-bound reference entry:
/// - Clean detection: `map50 == 1.0`, `map50_95 == 1.0`. Clean frames seen during [`Self::reset`],
///   [`Self::step_rollout`], and [`Self::step_observe`] are indexed by 128-bit pixel digest in `clean_cache`.
/// - Stressed detection: `step_observe` recovers occluded objects via world state (`temporal_map50 == 1.0`,
///   `temporal_map50_95 == 1.0`) while recording the exact 128-bit digest of the observed stressed frame and its
///   occlusion-filtered detections in `last_observed`. Subsequent `detect_static` calls match `last_observed`
///   only when the input frame's 128-bit digest equals the observed stressed frame's digest, so stale stress
///   state never leaks to unrelated images and `"occlusion"` yields a positive `recovery_delta_map50`.
/// - Forecast detection: `map50 == 1.0`, `map50_95 == 1.0` at every configured horizon.
/// - World fidelity: `psnr_1 == Some(100.0)`, `ssim_1 == 1.0`, `acs_accuracy == Some(1.0)`,
///   `object_acs_accuracy == Some(1.0)`, `reward_mae == Some(0.0)`.
/// - Closed-loop MPC: delegates to [`folo_data::world::expert_action`].
pub struct OmniOracleEntry {
    name: String,
    env: Option<Box<dyn Environment>>,
    clean_cache: HashMap<(u64, u64), Vec<Detection>>,
    /// `(observed_frame_digest_128, occlusion_filtered_detections)` for the latest `step_observe` frame only.
    last_observed: Option<((u64, u64), Vec<Detection>)>,
}

impl Default for OmniOracleEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl OmniOracleEntry {
    /// Creates an oracle entry named `"omni-oracle"`.
    pub fn new() -> Self {
        Self { name: "omni-oracle".into(), env: None, clean_cache: HashMap::new(), last_observed: None }
    }

    /// Creates an oracle entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), env: None, clean_cache: HashMap::new(), last_observed: None }
    }

    fn cache_current(cache: &mut HashMap<(u64, u64), Vec<Detection>>, env: &dyn Environment, frame: &Image) {
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        cache.insert(frame_digest_128(frame), dets);
    }
}

impl OmniEntry for OmniOracleEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let digest = frame_digest_128(frame);
        if let Some(dets) = self.clean_cache.get(&digest) {
            return Ok((dets.clone(), 0.1));
        }
        if let Some((obs_digest, visible_dets)) = &self.last_observed
            && *obs_digest == digest
        {
            return Ok((visible_dets.clone(), 0.1));
        }
        Ok((Vec::new(), 0.1))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| OmniBenchError::Env(e.to_string()))?;
        let init = env.reset(ctx.episode_seed);
        Self::cache_current(&mut self.clean_cache, env.as_ref(), &init.frame);
        for action in &ctx.prefix_actions {
            let out = env.step(action);
            Self::cache_current(&mut self.clean_cache, env.as_ref(), &out.frame);
        }
        self.env = Some(env);
        self.last_observed = None;
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let env = self.env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry("OmniOracleEntry::step_observe called before reset".into())
        })?;
        let clean_frame = if let Some(action) = prev_action { env.step(action).frame } else { env.render() };
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        self.clean_cache.insert(frame_digest_128(&clean_frame), dets.clone());
        let visible = visible_under_occlusion(observed_frame, &clean_frame, &dets);
        self.last_observed = Some((frame_digest_128(observed_frame), visible));
        Ok(dets)
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let env = self.env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry("OmniOracleEntry::step_rollout called before reset".into())
        })?;
        let out = env.step(action);
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        self.clean_cache.insert(frame_digest_128(&out.frame), dets.clone());
        self.last_observed = None;
        Ok(OmniStepOut {
            frame: Some(out.frame),
            detections: dets.clone(),
            anticipated_detections: dets,
            reward: Some(out.reward),
            done: Some(out.done),
            step_ms: 0.25,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.env.as_ref().map(|env| {
            Box::new(Self {
                name: self.name.clone(),
                env: Some(env.clone_box()),
                clean_cache: self.clean_cache.clone(),
                last_observed: self.last_observed.clone(),
            }) as Box<dyn OmniEntry>
        })
    }

    fn plan_action(&mut self, ctx: &WorldRolloutContext, env_name: &str) -> Result<Option<(Action, f64)>> {
        if env_entity_classes(env_name).is_none() {
            return Err(OmniBenchError::Env(format!("unknown environment {env_name:?}")));
        }
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| OmniBenchError::Env(e.to_string()))?;
        env.reset(ctx.episode_seed);
        for action in &ctx.prefix_actions {
            env.step(action);
        }
        let info = env.state_info();
        let action = expert_action(env_name, &ctx.action_space, &info);
        Ok(Some((action, 0.5)))
    }
}

/// Naive copy-last-frame baseline implementing [`OmniEntry`].
///
/// Emits empty detections on every axis, repeats the final context frame verbatim, and emits `reward = 0.0`
/// and `done = Running`. Guarantees `detection.map50 == 0.0`, `copy_last_delta_psnr == Some(0.0)`, and
/// `acs_divergence == 0.0`.
#[derive(Clone, Debug)]
pub struct CopyLastOmniEntry {
    name: String,
    last_frame: Option<Image>,
}

impl Default for CopyLastOmniEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyLastOmniEntry {
    /// Creates a copy-last baseline named `"copy-last-omni"`.
    pub fn new() -> Self {
        Self { name: "copy-last-omni".into(), last_frame: None }
    }

    /// Creates a copy-last baseline with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), last_frame: None }
    }
}

impl OmniEntry for CopyLastOmniEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, _frame: &Image) -> Result<(Vec<Detection>, f64)> {
        Ok((Vec::new(), 0.05))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let frame = ctx.context_frames.last().cloned().ok_or_else(|| {
            OmniBenchError::Entry("CopyLastOmniEntry::reset received empty context_frames".into())
        })?;
        self.last_frame = Some(frame);
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        _prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        self.last_frame = Some(observed_frame.clone());
        Ok(Vec::new())
    }

    fn step_rollout(&mut self, _action: &Action) -> Result<OmniStepOut> {
        let frame = self.last_frame.clone().ok_or_else(|| {
            OmniBenchError::Entry("CopyLastOmniEntry::step_rollout called before reset".into())
        })?;
        Ok(OmniStepOut {
            frame: Some(frame),
            detections: Vec::new(),
            anticipated_detections: Vec::new(),
            reward: Some(0.0),
            done: Some(DoneFlag::Running),
            step_ms: 0.05,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        Some(Box::new(self.clone()))
    }
}

/// Ideal single-frame stateless vision detector reference entry implementing [`OmniEntry`].
///
/// Demonstrates why Axis 2 (temporal occlusion recovery) and Axis 3 (anticipatory forecasting) separate
/// unified Vision-World models from pure stateless object detectors:
/// - Clean frames (Axis 1): exact detections (`map50 == 1.0`, `map50_95 == 1.0`), indexed by 128-bit pixel
///   digest in `clean_cache`.
/// - Stressed frames (Axis 2): drops boxes hidden under occlusion patches in both `detect_static` and
///   `step_observe` (`stateless_map50 < 1.0`, `temporal_map50 == stateless_map50`, `recovery_delta_map50 == 0.0`).
///   `last_observed` is keyed by the exact 128-bit digest of the observed stressed frame so `detect_static`
///   never leaks stale detections onto unrelated images.
/// - Future rollout (Axis 3 & 4): cannot imagine future frames or forecast future boxes (`forecast map50 == 0.0`,
///   `psnr_1 == None`, `rollout_fps == 0.0`).
pub struct StatelessOracleVisionEntry {
    name: String,
    shadow_env: Option<Box<dyn Environment>>,
    clean_cache: HashMap<(u64, u64), Vec<Detection>>,
    /// `(observed_frame_digest_128, occlusion_filtered_detections)` for the latest `step_observe` frame only.
    last_observed: Option<((u64, u64), Vec<Detection>)>,
}

impl Default for StatelessOracleVisionEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl StatelessOracleVisionEntry {
    /// Creates a stateless oracle vision entry named `"stateless-oracle-vision"`.
    pub fn new() -> Self {
        Self {
            name: "stateless-oracle-vision".into(),
            shadow_env: None,
            clean_cache: HashMap::new(),
            last_observed: None,
        }
    }

    /// Creates a stateless oracle vision entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), shadow_env: None, clean_cache: HashMap::new(), last_observed: None }
    }

    fn cache_current(cache: &mut HashMap<(u64, u64), Vec<Detection>>, env: &dyn Environment, frame: &Image) {
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        cache.insert(frame_digest_128(frame), dets);
    }
}

impl OmniEntry for StatelessOracleVisionEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let digest = frame_digest_128(frame);
        if let Some(dets) = self.clean_cache.get(&digest) {
            return Ok((dets.clone(), 0.1));
        }
        if let Some((obs_digest, visible_dets)) = &self.last_observed
            && *obs_digest == digest
        {
            return Ok((visible_dets.clone(), 0.1));
        }
        Ok((Vec::new(), 0.1))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| OmniBenchError::Env(e.to_string()))?;
        let init = env.reset(ctx.episode_seed);
        Self::cache_current(&mut self.clean_cache, env.as_ref(), &init.frame);
        for action in &ctx.prefix_actions {
            let out = env.step(action);
            Self::cache_current(&mut self.clean_cache, env.as_ref(), &out.frame);
        }
        self.shadow_env = Some(env);
        self.last_observed = None;
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let env = self.shadow_env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry("StatelessOracleVisionEntry::step_observe called before reset".into())
        })?;
        let clean_frame = if let Some(action) = prev_action { env.step(action).frame } else { env.render() };
        let gt_dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        self.clean_cache.insert(frame_digest_128(&clean_frame), gt_dets.clone());
        let visible = visible_under_occlusion(observed_frame, &clean_frame, &gt_dets);
        self.last_observed = Some((frame_digest_128(observed_frame), visible.clone()));
        Ok(visible)
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let env = self.shadow_env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry("StatelessOracleVisionEntry::step_rollout called before reset".into())
        })?;
        let out = env.step(action);
        Self::cache_current(&mut self.clean_cache, env.as_ref(), &out.frame);
        self.last_observed = None;
        Ok(OmniStepOut {
            frame: None,
            detections: Vec::new(),
            anticipated_detections: Vec::new(),
            reward: None,
            done: None,
            step_ms: 0.0,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.shadow_env.as_ref().map(|env| {
            Box::new(Self {
                name: self.name.clone(),
                shadow_env: Some(env.clone_box()),
                clean_cache: self.clean_cache.clone(),
                last_observed: self.last_observed.clone(),
            }) as Box<dyn OmniEntry>
        })
    }
}

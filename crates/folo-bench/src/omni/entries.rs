//! Built-in reference contestants (`OmniOracleEntry`, `CopyLastOmniEntry`, `StatelessOracleVisionEntry`)
//! and normalized-to-pixel box conversion helpers for `folo-bench::omni`.

use std::collections::HashMap;

use folo_data::Image;
use folo_data::world::{
    Action, DoneFlag, Environment, FrameBox, StepOut, create_env, env_entity_classes, expert_action,
};
use folo_vision::track::TrackedDetection;
use folo_vision::{Detection, Truth, Xyxy};

use super::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::{WorldRolloutContext, replay_env};

/// Converts a normalized `[0, 1]` [`FrameBox`] into pixel-space [`Xyxy`] coordinates clamped to `resolution`.
#[inline]
pub fn frame_box_to_xyxy(fb: &FrameBox, resolution: [u32; 2]) -> Xyxy {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    Xyxy::new(
        ((fb.cx - fb.w * 0.5) * wf).clamp(0.0, wf),
        ((fb.cy - fb.h * 0.5) * hf).clamp(0.0, hf),
        ((fb.cx + fb.w * 0.5) * wf).clamp(0.0, wf),
        ((fb.cy + fb.h * 0.5) * hf).clamp(0.0, hf),
    )
}

/// Converts normalized [`FrameBox`]es into pixel-space [`Truth`] boxes for [`folo_vision::Evaluator`].
pub fn frame_boxes_to_truths(boxes: &[FrameBox], resolution: [u32; 2]) -> Vec<Truth> {
    boxes
        .iter()
        .filter_map(|fb| {
            let bbox = frame_box_to_xyxy(fb, resolution);
            (bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1).then_some(Truth { bbox, class: fb.class_id })
        })
        .collect()
}

/// Converts normalized [`FrameBox`]es into exact pixel-space [`Detection`]s with confidence `1.0`.
pub fn frame_boxes_to_detections(boxes: &[FrameBox], resolution: [u32; 2]) -> Vec<Detection> {
    boxes
        .iter()
        .filter_map(|fb| {
            let bbox = frame_box_to_xyxy(fb, resolution);
            (bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1).then_some(Detection {
                bbox,
                score: 1.0,
                class: fb.class_id,
            })
        })
        .collect()
}

/// Deterministic 128-bit FNV-1a digest of an RGB frame's dimensions and pixel bytes.
pub(crate) fn frame_digest_128(frame: &Image) -> (u64, u64) {
    let (mut hi, mut lo) = (0xCBF2_9CE4_8422_2325u64, 0xAF63_DC4C_8601_EC8Cu64);
    for slice in [&frame.width.to_le_bytes()[..], &frame.height.to_le_bytes()[..], &frame.data] {
        for &b in slice {
            lo = (lo ^ b as u64).wrapping_mul(0x0100_0000_01B3);
            hi = (hi ^ ((b as u64) << 1) ^ (lo >> 56)).wrapping_mul(0x0100_0000_01B3);
        }
    }
    (hi, lo)
}

/// Filters detections to those not hidden under a blackout occlusion patch in `observed` relative to `clean`.
pub(crate) fn visible_under_occlusion(observed: &Image, clean: &Image, dets: &[Detection]) -> Vec<Detection> {
    if (observed.width, observed.height, observed.data.len()) != (clean.width, clean.height, clean.data.len())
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
        let (mut nonblack, mut blacked) = (0u64, 0u64);
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * w + x) * 3;
                if clean.data[idx].max(clean.data[idx + 1]).max(clean.data[idx + 2]) >= 16 {
                    nonblack += 1;
                    if observed.data[idx..idx + 3] == [0, 0, 0] {
                        blacked += 1;
                    }
                }
            }
        }
        if !(nonblack > 0 && blacked * 100 >= nonblack * 50) {
            kept.push(*det);
        }
    }
    kept
}

/// Shared simulator-backed detection cache used by [`OmniOracleEntry`], [`StatelessOracleVisionEntry`],
/// and [`super::OracleDetectorTrackerEntry`].
pub(super) struct OracleVisionCore {
    pub(super) name: String,
    env: Option<Box<dyn Environment>>,
    env_name: String,
    clean_cache: HashMap<(u64, u64), Vec<Detection>>,
    last_observed: Option<((u64, u64), Vec<Detection>)>,
    prev_unmatched_gt: Vec<(u64, u32, Xyxy)>,
    next_synth_gt_id: u64,
}

impl OracleVisionCore {
    pub(super) fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            env: None,
            env_name: String::new(),
            clean_cache: HashMap::new(),
            last_observed: None,
            prev_unmatched_gt: Vec::new(),
            next_synth_gt_id: 1_000_000,
        }
    }

    fn cache_current(&mut self, env: &dyn Environment, frame: &Image) {
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        self.clean_cache.insert(frame_digest_128(frame), dets);
    }

    pub(super) fn detect_static(&self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let digest = frame_digest_128(frame);
        if let Some(dets) = self.clean_cache.get(&digest) {
            return Ok((dets.clone(), 0.1));
        }
        if let Some((obs_digest, visible)) = &self.last_observed
            && *obs_digest == digest
        {
            return Ok((visible.clone(), 0.1));
        }
        Ok((Vec::new(), 0.1))
    }

    pub(super) fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| OmniBenchError::Env(e.to_string()))?;
        let init = env.reset(ctx.episode_seed);
        self.cache_current(env.as_ref(), &init.frame);
        for action in &ctx.prefix_actions {
            let out = env.step(action);
            self.cache_current(env.as_ref(), &out.frame);
        }
        self.env = Some(env);
        self.env_name = ctx.env_name.clone();
        self.last_observed = None;
        self.prev_unmatched_gt.clear();
        self.next_synth_gt_id = 1_000_000;
        Ok(())
    }

    pub(super) fn observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
        stateless: bool,
        label: &str,
    ) -> Result<Vec<Detection>> {
        if prev_action.is_none() {
            let obs_digest = frame_digest_128(observed_frame);
            if let Some(dets) = self.clean_cache.get(&obs_digest) {
                let dets = dets.clone();
                self.last_observed = Some((obs_digest, dets.clone()));
                return Ok(dets);
            }
        }
        let env = self
            .env
            .as_mut()
            .ok_or_else(|| OmniBenchError::Entry(format!("{label}::step_observe called before reset")))?;
        let clean_frame = if let Some(action) = prev_action {
            env.step(action).frame
        } else {
            let neutral = env.action_space().default_action();
            env.step(&neutral).frame
        };
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        self.clean_cache.insert(frame_digest_128(&clean_frame), dets.clone());
        let visible = visible_under_occlusion(observed_frame, &clean_frame, &dets);
        if prev_action.is_some() {
            self.last_observed = Some((frame_digest_128(observed_frame), visible.clone()));
        }
        Ok(if stateless { visible } else { dets })
    }

    pub(super) fn observe_tracked(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
        label: &str,
    ) -> Result<Vec<TrackedDetection>> {
        let env = self.env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry(format!("{label}::step_observe_tracked called before reset"))
        })?;
        let (clean_frame, info) = if let Some(action) = prev_action {
            let out = env.step(action);
            (out.frame, out.info)
        } else {
            (env.render(), env.state_info())
        };
        let boxes = env.render_boxes();
        let res = env.resolution();
        let dets = frame_boxes_to_detections(&boxes, res);
        self.clean_cache.insert(frame_digest_128(&clean_frame), dets.clone());
        let visible = visible_under_occlusion(observed_frame, &clean_frame, &dets);
        self.last_observed = Some((frame_digest_128(observed_frame), visible));
        let classes = env_entity_classes(&self.env_name).unwrap_or(&[]);
        let gt_tracked = super::tracker_entry::assign_gt_ids(
            &boxes,
            &info.entities,
            classes,
            res,
            &mut self.prev_unmatched_gt,
            &mut self.next_synth_gt_id,
        );
        Ok(gt_tracked
            .into_iter()
            .map(|(track_id, class_id, bbox)| TrackedDetection {
                track_id,
                age: 1,
                hits: 1,
                class_id,
                score: 1.0,
                bbox,
            })
            .collect())
    }

    pub(super) fn step_sim(
        &mut self,
        action: &Action,
        label: &str,
        return_dets: bool,
    ) -> Result<(StepOut, Vec<Detection>)> {
        let env = self
            .env
            .as_mut()
            .ok_or_else(|| OmniBenchError::Entry(format!("{label}::step_rollout called before reset")))?;
        let out = env.step(action);
        let dets = frame_boxes_to_detections(&env.render_boxes(), env.resolution());
        let returned = if return_dets {
            self.clean_cache.insert(frame_digest_128(&out.frame), dets.clone());
            dets
        } else {
            self.clean_cache.insert(frame_digest_128(&out.frame), dets);
            Vec::new()
        };
        self.last_observed = None;
        Ok((out, returned))
    }

    pub(super) fn fork_core(&self) -> Option<Self> {
        self.env.as_ref().map(|env| Self {
            name: self.name.clone(),
            env: Some(env.clone_box()),
            env_name: self.env_name.clone(),
            clean_cache: self.clean_cache.clone(),
            last_observed: self.last_observed.clone(),
            prev_unmatched_gt: self.prev_unmatched_gt.clone(),
            next_synth_gt_id: self.next_synth_gt_id,
        })
    }
}

/// Exact ground-truth simulator oracle implementing [`OmniEntry`].
pub struct OmniOracleEntry(OracleVisionCore);

impl Default for OmniOracleEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl OmniOracleEntry {
    /// Creates an oracle entry named `"omni-oracle"`.
    pub fn new() -> Self {
        Self::named("omni-oracle")
    }

    /// Creates an oracle entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self(OracleVisionCore::new(name))
    }
}

impl OmniEntry for OmniOracleEntry {
    fn name(&self) -> &str {
        &self.0.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        self.0.detect_static(frame)
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.0.reset(ctx)
    }

    fn supports_passive_stress(&self) -> bool {
        false
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        self.0.observe(observed_frame, prev_action, false, "OmniOracleEntry")
    }

    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Option<Vec<TrackedDetection>>> {
        self.0.observe_tracked(observed_frame, prev_action, "OmniOracleEntry").map(Some)
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let (out, dets) = self.0.step_sim(action, "OmniOracleEntry", true)?;
        Ok(OmniStepOut {
            frame: Some(out.frame),
            detections: dets.clone(),
            anticipated_detections: dets,
            reward: Some(out.reward),
            done: Some(out.done),
            predicted_action: None,
            step_ms: 0.25,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.0.fork_core().map(|c| Box::new(Self(c)) as Box<dyn OmniEntry>)
    }

    fn plan_action(&mut self, ctx: &WorldRolloutContext, env_name: &str) -> Result<Option<(Action, f64)>> {
        if env_entity_classes(env_name).is_none() {
            return Err(OmniBenchError::Env(format!("unknown environment {env_name:?}")));
        }
        let env = replay_env(ctx).map_err(OmniBenchError::Env)?;
        Ok(Some((expert_action(env_name, &ctx.action_space, &env.state_info()), 0.5)))
    }
}

/// Naive copy-last-frame baseline implementing [`OmniEntry`].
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
        Self::named("copy-last-omni")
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
        self.last_frame = Some(ctx.context_frames.last().cloned().ok_or_else(|| {
            OmniBenchError::Entry("CopyLastOmniEntry::reset received empty context_frames".into())
        })?);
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
            predicted_action: None,
            step_ms: 0.05,
        })
    }

    fn step_rollout_autonomous(&mut self) -> Result<Option<OmniStepOut>> {
        let frame = self.last_frame.clone().ok_or_else(|| {
            OmniBenchError::Entry("CopyLastOmniEntry::step_rollout_autonomous called before reset".into())
        })?;
        Ok(Some(OmniStepOut {
            frame: Some(frame),
            detections: Vec::new(),
            anticipated_detections: Vec::new(),
            reward: Some(0.0),
            done: Some(DoneFlag::Running),
            predicted_action: None,
            step_ms: 0.05,
        }))
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        Some(Box::new(self.clone()))
    }
}

/// Ideal single-frame stateless vision detector reference entry implementing [`OmniEntry`].
pub struct StatelessOracleVisionEntry(OracleVisionCore);

impl Default for StatelessOracleVisionEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl StatelessOracleVisionEntry {
    /// Creates a stateless oracle vision entry named `"stateless-oracle-vision"`.
    pub fn new() -> Self {
        Self::named("stateless-oracle-vision")
    }

    /// Creates a stateless oracle vision entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self(OracleVisionCore::new(name))
    }
}

impl OmniEntry for StatelessOracleVisionEntry {
    fn name(&self) -> &str {
        &self.0.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        self.0.detect_static(frame)
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.0.reset(ctx)
    }

    fn supports_passive_stress(&self) -> bool {
        false
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        self.0.observe(observed_frame, prev_action, true, "StatelessOracleVisionEntry")
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let _ = self.0.step_sim(action, "StatelessOracleVisionEntry", false)?;
        Ok(OmniStepOut {
            frame: None,
            detections: Vec::new(),
            anticipated_detections: Vec::new(),
            reward: None,
            done: None,
            predicted_action: None,
            step_ms: 0.0,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.0.fork_core().map(|c| Box::new(Self(c)) as Box<dyn OmniEntry>)
    }
}

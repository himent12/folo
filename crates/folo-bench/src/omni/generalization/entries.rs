//! Reference contestants ([`ProceduralOracleOmniEntry`] and [`ProceduralCopyLastEntry`]) for
//! testing [`super::evaluate_omni_generalization`] upper/lower bounds and separation.

use std::collections::HashMap;

use folo_data::Image;
use folo_data::world::{Action, DoneFlag, Environment, FrameBox, ProceduralEnv, StepOut};
use folo_vision::Detection;

use super::build_venue_env;
use super::venues::{
    CameraShift, LightingShift, OmniGeneralizationConfig, OmniVenueSpec, transform_venue_observation,
};
use crate::omni::entries::{frame_boxes_to_detections, frame_digest_128};
use crate::omni::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::WorldRolloutContext;

/// Ground-truth procedural simulator oracle implementing [`OmniEntry`] for testing
/// [`super::evaluate_omni_generalization`] upper bounds (`clean_map50 == 1.0`, `gap == 0.0`).
pub struct ProceduralOracleOmniEntry {
    name: String,
    venues: HashMap<String, OmniVenueSpec>,
    active_env: Option<(ProceduralEnv, LightingShift, CameraShift)>,
    clean_cache: HashMap<(u64, u64), Vec<Detection>>,
}

impl ProceduralOracleOmniEntry {
    /// Builds a procedural oracle covering every venue in `cfg`.
    pub fn from_config(cfg: &OmniGeneralizationConfig) -> Self {
        Self::named_from_config("procedural-oracle-omni", cfg)
    }

    /// Builds a procedural oracle with a custom display name covering every venue in `cfg`.
    pub fn named_from_config(name: impl Into<String>, cfg: &OmniGeneralizationConfig) -> Self {
        let venues = cfg.all_venues().map(|v| (v.venue_name.clone(), v.clone())).collect();
        Self { name: name.into(), venues, active_env: None, clean_cache: HashMap::new() }
    }

    fn cache_obs(&mut self, frame: &Image, boxes: &[FrameBox], resolution: [u32; 2]) -> Vec<Detection> {
        let dets = frame_boxes_to_detections(boxes, resolution);
        self.clean_cache.insert(frame_digest_128(frame), dets.clone());
        dets
    }
}

impl OmniEntry for ProceduralOracleOmniEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let dets = self.clean_cache.get(&frame_digest_128(frame)).cloned().unwrap_or_default();
        Ok((dets, 0.1))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let venue = self.venues.get(&ctx.env_name).cloned().ok_or_else(|| {
            OmniBenchError::Entry(format!("ProceduralOracleOmniEntry: unknown venue {:?}", ctx.env_name))
        })?;
        let mut env = build_venue_env(&venue.env_spec, ctx.env_config.max_steps)?;
        let res = env.resolution();
        let init = env.reset(ctx.episode_seed);
        let (init_f, init_b) =
            transform_venue_observation(&init.frame, &env.render_boxes(), venue.lighting, venue.camera)?;
        self.cache_obs(&init_f, &init_b, res);
        for action in &ctx.prefix_actions {
            let out = env.step(action);
            let (f, b) =
                transform_venue_observation(&out.frame, &env.render_boxes(), venue.lighting, venue.camera)?;
            self.cache_obs(&f, &b, res);
        }
        self.active_env = Some((env, venue.lighting, venue.camera));
        Ok(())
    }

    fn step_observe(
        &mut self,
        _observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let (env, lighting, camera) = self.active_env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry("ProceduralOracleOmniEntry::step_observe called before reset".into())
        })?;
        let res = env.resolution();
        let raw_frame = if let Some(act) = prev_action { env.step(act).frame } else { env.render() };
        let (frame, boxes) =
            transform_venue_observation(&raw_frame, &env.render_boxes(), *lighting, *camera)?;
        let dets = frame_boxes_to_detections(&boxes, res);
        self.clean_cache.insert(frame_digest_128(&frame), dets.clone());
        Ok(dets)
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let (env, lighting, camera) = self.active_env.as_mut().ok_or_else(|| {
            OmniBenchError::Entry("ProceduralOracleOmniEntry::step_rollout called before reset".into())
        })?;
        let res = env.resolution();
        let out: StepOut = env.step(action);
        let (frame, boxes) =
            transform_venue_observation(&out.frame, &env.render_boxes(), *lighting, *camera)?;
        let dets = frame_boxes_to_detections(&boxes, res);
        self.clean_cache.insert(frame_digest_128(&frame), dets.clone());
        Ok(OmniStepOut {
            frame: Some(frame),
            detections: dets.clone(),
            anticipated_detections: dets,
            reward: Some(out.reward),
            done: Some(out.done),
            predicted_action: None,
            step_ms: 0.25,
        })
    }
}

/// Naive copy-last-frame baseline implementing [`OmniEntry`] for testing
/// [`super::evaluate_omni_generalization`] lower-bound separation (`0.0` detections & lower PSNR).
#[derive(Clone, Debug)]
pub struct ProceduralCopyLastEntry {
    name: String,
    last_frame: Option<Image>,
}

impl Default for ProceduralCopyLastEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl ProceduralCopyLastEntry {
    /// Creates a procedural copy-last baseline named `"procedural-copy-last"`.
    pub fn new() -> Self {
        Self::named("procedural-copy-last")
    }

    /// Creates a procedural copy-last baseline with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), last_frame: None }
    }
}

impl OmniEntry for ProceduralCopyLastEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, _frame: &Image) -> Result<(Vec<Detection>, f64)> {
        Ok((Vec::new(), 0.05))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.last_frame = Some(ctx.context_frames.last().cloned().ok_or_else(|| {
            OmniBenchError::Entry("ProceduralCopyLastEntry::reset received empty context_frames".into())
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
            OmniBenchError::Entry("ProceduralCopyLastEntry::step_rollout called before reset".into())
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
}

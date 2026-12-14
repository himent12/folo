//! Data-driven, deterministic, IEEE-exact, WASM-safe procedural RL environment engine.
//!
//! A [`ProceduralEnvSpec`] describes an arbitrary 2D visual RL task (discrete or continuous action spaces,
//! custom backdrop, walls, multi-archetype entities with autonomous motions, projectiles, dense reward
//! shaping, and contact/goal rules) in pure JSON. [`ProceduralEnv`] compiles the validated specification into
//! a zero-`libm`, SplitMix64-seeded [`Environment`] with exact screen-space [`FrameBox`] output matching
//! [`ProceduralEnv::class_names`].

pub mod domain_rand;
pub mod physics;
pub mod render;
pub mod sim;
pub mod spec;
mod validate;

#[cfg(test)]
mod tests;

pub use domain_rand::ProceduralDomainRandConfig;
pub use spec::{
    ContinuousControlMode, MAX_PROCEDURAL_DIM, MAX_PROCEDURAL_ENTITIES, MAX_PROCEDURAL_STEPS,
    MAX_PROCEDURAL_WALLS, MIN_PROCEDURAL_DIM, MIN_PROCEDURAL_STEPS, ProceduralActionBinding,
    ProceduralBackdrop, ProceduralContactEffect, ProceduralContactRule, ProceduralEntitySpec,
    ProceduralEnvSpec, ProceduralMotion, ProceduralPlayerSpec, ProceduralRole, ProceduralRules,
    ProceduralShape, ProceduralSpawnRegion, ProceduralTheme, ProceduralWall,
};

use crate::error::{DataError, Result};
use crate::image::Image;
use crate::synthetic::raster::Canvas;
use crate::world::boxes::FrameBox;
use crate::world::env::{Environment, entity, push_box};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut};
use domain_rand::EpisodeDomainRand;
use sim::SimState;
use std::sync::Arc;

/// Deterministic, data-driven 2D procedural RL environment implementing [`Environment`].
#[derive(Clone)]
pub struct ProceduralEnv {
    spec: ProceduralEnvSpec,
    bindings: Vec<ProceduralActionBinding>,
    class_names: Vec<String>,
    state: SimState,
    bg_cache: Arc<Canvas>,
    episode_rand: Option<EpisodeDomainRand>,
}

impl ProceduralEnv {
    /// Validates `spec` and constructs a deterministic [`ProceduralEnv`] initialized at seed `0`.
    pub fn new(spec: ProceduralEnvSpec) -> Result<Self> {
        spec.validate()?;
        let bindings = spec.effective_bindings();
        let class_names = spec.class_names();
        let (episode_rand, bg_cache, state) = if let Some(ref dr_cfg) = spec.domain_rand {
            let ep_rand = domain_rand::sample_episode_rand(&spec, dr_cfg, 0);
            let bg_cache = Arc::new(render::build_bg_cache(&ep_rand.spec));
            let state = SimState::new(&ep_rand.spec);
            (Some(ep_rand), bg_cache, state)
        } else {
            let bg_cache = Arc::new(render::build_bg_cache(&spec));
            let state = SimState::new(&spec);
            (None, bg_cache, state)
        };
        Ok(Self { spec, bindings, class_names, state, bg_cache, episode_rand })
    }

    /// Returns the validated base [`ProceduralEnvSpec`] backing this environment.
    pub fn spec(&self) -> &ProceduralEnvSpec {
        &self.spec
    }

    /// Returns the active per-episode [`ProceduralEnvSpec`] (reflecting domain randomization when enabled).
    pub fn active_spec(&self) -> &ProceduralEnvSpec {
        self.episode_rand.as_ref().map_or(&self.spec, |ep| &ep.spec)
    }

    /// Returns the deterministic deduplicated semantic class list (`FrameBox::class_id` indexes into this slice).
    pub fn class_names(&self) -> &[String] {
        &self.class_names
    }

    /// Runs a deterministic end-to-end smoke check: resets at `seed`, steps `steps` times cycling valid actions,
    /// and verifies finite rewards/scores, exact frame dimensions, and valid finite [`FrameBox`]es at every step.
    pub fn smoke_test(&mut self, seed: u64, steps: u32) -> Result<()> {
        let initial = self.reset(seed);
        self.verify_step_out(&initial, "reset")?;

        let actions = sample_valid_actions(&self.spec.action_space);
        if actions.is_empty() {
            return Err(DataError::Config("procedural smoke_test: no valid actions available".into()));
        }

        let mut next_seed = seed.wrapping_add(1);
        for s in 0..steps {
            let act = &actions[(s as usize) % actions.len()];
            let out = self.step(act);
            self.verify_step_out(&out, "step")?;
            if out.done.is_done() && s + 1 < steps {
                let r = self.reset(next_seed);
                next_seed = next_seed.wrapping_add(1);
                self.verify_step_out(&r, "reset_after_done")?;
            }
        }
        Ok(())
    }

    fn verify_step_out(&self, out: &StepOut, phase: &str) -> Result<()> {
        let [w, h] = self.spec.resolution;
        if out.frame.width != w || out.frame.height != h {
            return Err(DataError::Config(format!(
                "procedural smoke_test ({phase}): frame size {}x{} != expected {w}x{h}",
                out.frame.width, out.frame.height
            )));
        }
        let expected_bytes = (w as usize) * (h as usize) * 3;
        if out.frame.data.len() != expected_bytes {
            return Err(DataError::Config(format!(
                "procedural smoke_test ({phase}): frame byte len {} != {expected_bytes}",
                out.frame.data.len()
            )));
        }
        if !out.reward.is_finite() || !out.info.score.is_finite() {
            return Err(DataError::Config(format!(
                "procedural smoke_test ({phase}): non-finite reward ({}) or score ({})",
                out.reward, out.info.score
            )));
        }
        let boxes = self.render_boxes();
        let nc = self.class_names.len();
        const SLACK: f32 = 1e-4;
        for (i, b) in boxes.iter().enumerate() {
            if (b.class_id as usize) >= nc {
                return Err(DataError::Config(format!(
                    "procedural smoke_test ({phase}): box[{i}] class_id {} out of range ({nc} classes)",
                    b.class_id
                )));
            }
            if !(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite())
                || b.w <= 0.0
                || b.h <= 0.0
                || b.cx - b.w * 0.5 < -SLACK
                || b.cx + b.w * 0.5 > 1.0 + SLACK
                || b.cy - b.h * 0.5 < -SLACK
                || b.cy + b.h * 0.5 > 1.0 + SLACK
            {
                return Err(DataError::Config(format!(
                    "procedural smoke_test ({phase}): box[{i}] has invalid normalized geometry {b:?}"
                )));
            }
        }
        Ok(())
    }
}

fn sample_valid_actions(space: &ActionSpace) -> Vec<Action> {
    match space {
        ActionSpace::Discrete { names } => (0..names.len() as u32).map(Action::Discrete).collect(),
        ActionSpace::Continuous { dim, low, high, .. } => {
            let mut out = Vec::with_capacity(5);
            out.push(space.default_action());
            out.push(Action::Continuous(low.clone()));
            out.push(Action::Continuous(high.clone()));
            out.push(Action::Continuous(
                (0..*dim).map(|i| if i % 2 == 0 { high[i] } else { low[i] }).collect(),
            ));
            out.push(Action::Continuous((0..*dim).map(|i| 0.5 * (low[i] + high[i])).collect()));
            out
        }
    }
}

impl Environment for ProceduralEnv {
    fn name(&self) -> &'static str {
        "procedural"
    }

    fn resolution(&self) -> [u32; 2] {
        self.spec.resolution
    }

    fn fps(&self) -> f32 {
        self.spec.fps
    }

    fn action_space(&self) -> ActionSpace {
        self.spec.action_space.clone()
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        if let Some(ref dr_cfg) = self.spec.domain_rand {
            let ep_rand = domain_rand::sample_episode_rand(&self.spec, dr_cfg, seed);
            self.bg_cache = Arc::new(render::build_bg_cache(&ep_rand.spec));
            self.state.reset(&ep_rand.spec, seed);
            self.episode_rand = Some(ep_rand);
        } else {
            self.episode_rand = None;
            self.state.reset(&self.spec, seed);
        }
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        let active = self.episode_rand.as_ref().map_or(&self.spec, |ep| &ep.spec);
        let reward = self.state.step(active, &self.bindings, action);
        StepOut { frame: self.render(), reward, done: self.state.done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        let active = self.active_spec();
        let lut = self.episode_rand.as_ref().and_then(|ep| ep.lighting_lut.as_ref());
        render::render_frame(active, &self.state, &self.bg_cache, lut)
    }

    fn state_info(&self) -> StepInfo {
        let active = self.active_spec();
        let lut = self.episode_rand.as_ref().and_then(|ep| ep.lighting_lut.as_ref());
        let map_rgb = |c: [u8; 3]| -> [u8; 3] {
            match lut {
                Some(l) => [l[0][c[0] as usize], l[1][c[1] as usize], l[2][c[2] as usize]],
                None => c,
            }
        };
        let (wf, hf) = (active.resolution[0] as f32, active.resolution[1] as f32);
        let scale = wf.min(hf);
        let mut entities = Vec::with_capacity(1 + self.state.entities.len() + self.state.projectiles.len());

        entities.push(entity(
            0,
            &active.player.class_name,
            [self.state.player_x * wf, self.state.player_y * hf],
            [self.state.player_vx * wf, self.state.player_vy * hf],
            active.player.radius * scale,
            map_rgb(active.player.color),
            true,
        ));

        for e in &self.state.entities {
            let ent_spec = &active.entities[e.spec_idx];
            entities.push(entity(
                e.id,
                &ent_spec.class_name,
                [e.x * wf, e.y * hf],
                [e.vx * wf, e.vy * hf],
                ent_spec.radius * scale,
                map_rgb(ent_spec.color),
                e.active,
            ));
        }

        for p in &self.state.projectiles {
            entities.push(entity(
                p.id,
                "projectile",
                [p.x * wf, p.y * hf],
                [p.vx * wf, p.vy * hf],
                p.r * scale,
                map_rgb([245, 240, 95]),
                true,
            ));
        }

        StepInfo {
            step: self.state.step_count,
            score: self.state.score,
            events: self.state.last_events,
            entities,
        }
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let active = self.active_spec();
        let res = active.resolution;
        if res[0] == 0 || res[1] == 0 || self.class_names.is_empty() {
            return Vec::new();
        }
        let class_refs: Vec<&str> = self.class_names.iter().map(String::as_str).collect();
        let mut boxes = Vec::with_capacity(1 + self.state.entities.len() + self.state.projectiles.len());

        let player_rect = render::shape_pixel_bounds(
            active.player.shape,
            self.state.player_x,
            self.state.player_y,
            active.player.radius,
            render::PLAYER_MIN_RENDER_RADIUS,
            self.state.player_facing,
            true,
            res,
        );
        push_box(&mut boxes, &class_refs, &active.player.class_name, player_rect, res);

        for e in self.state.entities.iter().filter(|e| e.active) {
            let ent_spec = &active.entities[e.spec_idx];
            let rect = render::shape_pixel_bounds(
                ent_spec.shape,
                e.x,
                e.y,
                ent_spec.radius,
                render::ENTITY_MIN_RENDER_RADIUS,
                e.facing,
                false,
                res,
            );
            push_box(&mut boxes, &class_refs, &ent_spec.class_name, rect, res);
        }

        for p in &self.state.projectiles {
            let rect = render::shape_pixel_bounds(
                ProceduralShape::Circle,
                p.x,
                p.y,
                p.r,
                render::PROJECTILE_MIN_RENDER_RADIUS,
                [1.0, 0.0],
                false,
                res,
            );
            push_box(&mut boxes, &class_refs, "projectile", rect, res);
        }

        boxes
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

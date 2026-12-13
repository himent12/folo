//! Data-driven, deterministic, IEEE-exact, WASM-safe procedural RL environment engine.
//!
//! A [`ProceduralEnvSpec`] describes an arbitrary 2D visual RL task (discrete or continuous action spaces,
//! custom backdrop, walls, multi-archetype entities with autonomous motions, projectiles, dense reward
//! shaping, and contact/goal rules) in pure JSON. [`ProceduralEnv`] compiles the validated specification into
//! a zero-`libm`, SplitMix64-seeded [`Environment`] with exact screen-space [`FrameBox`] output matching
//! [`ProceduralEnv::class_names`].

pub mod physics;
pub mod render;
pub mod sim;
pub mod spec;
mod validate;

#[cfg(test)]
mod tests;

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
}

impl ProceduralEnv {
    /// Validates `spec` and constructs a deterministic [`ProceduralEnv`] initialized at seed `0`.
    pub fn new(spec: ProceduralEnvSpec) -> Result<Self> {
        spec.validate()?;
        let bindings = spec.effective_bindings();
        let class_names = spec.class_names();
        let bg_cache = Arc::new(render::build_bg_cache(&spec));
        let state = SimState::new(&spec);
        Ok(Self { spec, bindings, class_names, state, bg_cache })
    }

    /// Returns the validated [`ProceduralEnvSpec`] backing this environment.
    pub fn spec(&self) -> &ProceduralEnvSpec {
        &self.spec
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
        self.state.reset(&self.spec, seed);
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        let reward = self.state.step(&self.spec, &self.bindings, action);
        StepOut { frame: self.render(), reward, done: self.state.done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        render::render_frame(&self.spec, &self.state, &self.bg_cache)
    }

    fn state_info(&self) -> StepInfo {
        let (wf, hf) = (self.spec.resolution[0] as f32, self.spec.resolution[1] as f32);
        let scale = wf.min(hf);
        let mut entities = Vec::with_capacity(1 + self.state.entities.len() + self.state.projectiles.len());

        entities.push(entity(
            0,
            &self.spec.player.class_name,
            [self.state.player_x * wf, self.state.player_y * hf],
            [self.state.player_vx * wf, self.state.player_vy * hf],
            self.spec.player.radius * scale,
            self.spec.player.color,
            true,
        ));

        for e in &self.state.entities {
            let ent_spec = &self.spec.entities[e.spec_idx];
            entities.push(entity(
                e.id,
                &ent_spec.class_name,
                [e.x * wf, e.y * hf],
                [e.vx * wf, e.vy * hf],
                ent_spec.radius * scale,
                ent_spec.color,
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
                [245, 240, 95],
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
        let res = self.spec.resolution;
        if res[0] == 0 || res[1] == 0 || self.class_names.is_empty() {
            return Vec::new();
        }
        let class_refs: Vec<&str> = self.class_names.iter().map(String::as_str).collect();
        let mut boxes = Vec::with_capacity(1 + self.state.entities.len() + self.state.projectiles.len());

        let player_rect = render::shape_pixel_bounds(
            self.spec.player.shape,
            self.state.player_x,
            self.state.player_y,
            self.spec.player.radius,
            render::PLAYER_MIN_RENDER_RADIUS,
            self.state.player_facing,
            true,
            res,
        );
        push_box(&mut boxes, &class_refs, &self.spec.player.class_name, player_rect, res);

        for e in self.state.entities.iter().filter(|e| e.active) {
            let ent_spec = &self.spec.entities[e.spec_idx];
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

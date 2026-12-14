//! Deterministic, IEEE-exact (zero-`libm`) synthetic world environments: core suite (`arena`, `breakout`, `drive`),
//! 2D arcade game suite (`pong`, `snake`, `shooter`, `pacman`), and 3D game suite (`fps3d`, `flight3d`, `racer3d`).

pub mod arena;
pub mod breakout;
pub mod drive;
pub mod flight3d;
pub mod fps3d;
pub mod pacman;
pub mod pong;
pub mod procedural;
pub mod racer3d;
pub mod shooter;
pub mod snake;

use crate::error::{DataError, Result};
use crate::image::Image;
use crate::synthetic::raster::Canvas;
use crate::world::boxes::{FrameBox, entities_to_frame_boxes, env_entity_classes, rect_to_frame_box};
use crate::world::types::{Action, ActionSpace, EntityState, StepInfo, StepOut};
use serde::{Deserialize, Serialize};

pub use procedural::{
    ContinuousControlMode, ProceduralActionBinding, ProceduralBackdrop, ProceduralContactEffect,
    ProceduralContactRule, ProceduralDomainRandConfig, ProceduralEntitySpec, ProceduralEnv,
    ProceduralEnvSpec, ProceduralMotion, ProceduralPlayerSpec, ProceduralRole, ProceduralRules,
    ProceduralShape, ProceduralSpawnRegion, ProceduralTheme, ProceduralWall,
};

/// Core benchmark built-in synthetic world environment names.
pub const ENV_NAMES: [&str; 3] = ["arena", "breakout", "drive"];

/// Built-in 2D arcade game world environment names.
pub const ARCADE_ENV_NAMES: [&str; 4] = ["pong", "snake", "shooter", "pacman"];

/// Built-in 3D game world environment names.
pub const GAME_3D_ENV_NAMES: [&str; 3] = ["fps3d", "flight3d", "racer3d"];

/// All built-in synthetic world environment names (core + 2D arcade + 3D game suite).
pub const ALL_ENV_NAMES: [&str; 10] =
    ["arena", "breakout", "drive", "pong", "snake", "shooter", "pacman", "fps3d", "flight3d", "racer3d"];

/// Shared configuration for built-in synthetic world environments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvConfig {
    /// Output frame `[width, height]` in pixels (minimum `32x32`).
    pub resolution: [u32; 2],
    /// Nominal frames per second.
    pub fps: f32,
    /// Maximum steps per episode before [`crate::world::types::DoneFlag::Truncated`].
    pub max_steps: u32,
    /// Override continuous (`Some(true)`) vs discrete (`Some(false)`) action space; `None` uses the env's default.
    pub continuous: Option<bool>,
}

impl Default for EnvConfig {
    fn default() -> Self {
        EnvConfig { resolution: [128, 128], fps: 15.0, max_steps: 128, continuous: None }
    }
}

/// Maximum frame width or height accepted by [`EnvConfig::validate`] (`4096x4096` RGB24 = 48 MiB).
pub const MAX_ENV_DIM: u32 = 4096;

impl EnvConfig {
    /// Validates the environment config.
    pub fn validate(&self) -> Result<()> {
        if self.resolution[0] < 32 || self.resolution[1] < 32 {
            return Err(DataError::Config(format!(
                "environment resolution must be at least 32x32, got {:?}",
                self.resolution
            )));
        }
        if self.resolution[0] > MAX_ENV_DIM || self.resolution[1] > MAX_ENV_DIM {
            return Err(DataError::Config(format!(
                "environment resolution must be at most {MAX_ENV_DIM}x{MAX_ENV_DIM}, got {:?}",
                self.resolution
            )));
        }
        let Some(_) = (self.resolution[0] as usize)
            .checked_mul(self.resolution[1] as usize)
            .and_then(|px| px.checked_mul(3))
        else {
            return Err(DataError::Config(format!(
                "environment resolution {:?} overflows RGB buffer size",
                self.resolution
            )));
        };
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(DataError::Config(format!("environment fps must be positive, got {}", self.fps)));
        }
        if self.max_steps == 0 {
            return Err(DataError::Config("environment max_steps must be at least 1".into()));
        }
        Ok(())
    }
}

/// Interactive deterministic synthetic world environment supporting exact counterfactual branching via [`clone_box`].
pub trait Environment: Send {
    /// Canonical environment name (any entry in [`ALL_ENV_NAMES`]).
    fn name(&self) -> &'static str;

    /// Frame `[width, height]` in pixels.
    fn resolution(&self) -> [u32; 2];

    /// Nominal simulation framerate in frames per second.
    fn fps(&self) -> f32;

    /// Action space accepted by [`step`].
    fn action_space(&self) -> ActionSpace;

    /// Resets the environment to a deterministic initial state for `seed` and returns the initial observation.
    fn reset(&mut self, seed: u64) -> StepOut;

    /// Advances the simulation by one step using `action` and returns the new frame, reward, done flag, and state info.
    fn step(&mut self, action: &Action) -> StepOut;

    /// Renders the current state to an RGB [`Image`].
    fn render(&self) -> Image;

    /// Returns the current [`StepInfo`] without re-rendering pixels.
    fn state_info(&self) -> StepInfo;

    /// Returns exact screen-space normalized [`FrameBox`]es matching the currently rendered frame.
    ///
    /// The default implementation converts [`Self::state_info`] entities using `x ± radius` × `y ± radius`;
    /// environments with non-square primitives or 3D camera projection override this to match [`Self::render`].
    fn render_boxes(&self) -> Vec<FrameBox> {
        entities_to_frame_boxes(
            &self.state_info().entities,
            self.resolution(),
            env_entity_classes(self.name()).unwrap_or(&[]),
        )
    }

    /// Deep-clones the complete environment state (including internal RNG and cached background) for counterfactual branching.
    fn clone_box(&self) -> Box<dyn Environment>;
}

/// Instantiates a built-in synthetic environment by name (any entry in [`ALL_ENV_NAMES`]).
pub fn create_env(name: &str, cfg: EnvConfig) -> Result<Box<dyn Environment>> {
    cfg.validate()?;
    match name.to_ascii_lowercase().as_str() {
        "arena" => Ok(Box::new(arena::ArenaEnv::new(cfg))),
        "breakout" => Ok(Box::new(breakout::BreakoutEnv::new(cfg))),
        "drive" => Ok(Box::new(drive::DriveEnv::new(cfg))),
        "pong" => Ok(Box::new(pong::PongEnv::new(cfg))),
        "snake" => Ok(Box::new(snake::SnakeEnv::new(cfg))),
        "shooter" => Ok(Box::new(shooter::ShooterEnv::new(cfg))),
        "pacman" => Ok(Box::new(pacman::PacmanEnv::new(cfg))),
        "fps3d" => Ok(Box::new(fps3d::Fps3dEnv::new(cfg))),
        "flight3d" => Ok(Box::new(flight3d::Flight3dEnv::new(cfg))),
        "racer3d" => Ok(Box::new(racer3d::Racer3dEnv::new(cfg))),
        _ => Err(DataError::Config(format!(
            "unknown world environment {name:?}; available: {}",
            ALL_ENV_NAMES.join(", ")
        ))),
    }
}

/// Shared helper: fills an axis-aligned rectangle `[x0, x1) x [y0, y1)` on a [`Canvas`] in normalized `[0, 1]` RGB.
pub(crate) fn fill_canvas_rect(
    canvas: &mut Canvas,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    rgb: [f32; 3],
) {
    let x0 = x0.min(canvas.w);
    let x1 = x1.min(canvas.w);
    let y0 = y0.min(canvas.h);
    let y1 = y1.min(canvas.h);
    for y in y0..y1 {
        let row = &mut canvas.px[y * canvas.w + x0..y * canvas.w + x1];
        for px in row {
            *px = rgb;
        }
    }
}

/// Converts an `[u8; 3]` RGB colour to `[f32; 3]` in `[0, 1]`.
#[inline]
pub(crate) fn rgb_f32(c: [u8; 3]) -> [f32; 3] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
}

/// Axis-aligned rectangle primitive `[x0, x1] x [y0, y1]`.
#[inline]
pub(crate) fn rect_prim(x0: f32, y0: f32, x1: f32, y1: f32) -> crate::synthetic::raster::Prim {
    crate::synthetic::raster::Prim::Poly(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

/// Standard shaded paint for arcade entities.
#[inline]
pub(crate) fn entity_paint(c: [u8; 3], shade: f32) -> crate::synthetic::raster::Paint {
    crate::synthetic::raster::Paint { color: rgb_f32(c), shade, shadow: ([0.6, 0.6], 0.15), rim: shade }
}

/// Flat unshaded paint for HUD accents, bullets, pellets, and eyes.
#[inline]
pub(crate) fn flat_paint(color: [f32; 3]) -> crate::synthetic::raster::Paint {
    crate::synthetic::raster::Paint { color, shade: 0.0, shadow: ([0.0, 0.0], 0.0), rim: 0.0 }
}

/// Fills an axis-aligned rectangle `[x0, y0, x1, y1]` directly in a tightly packed RGB24 byte buffer.
pub(crate) fn fill_rect_u8(data: &mut [u8], dims: [usize; 2], rect: [usize; 4], rgb: [u8; 3]) {
    let [w, h] = dims;
    let x0 = rect[0].min(w);
    let y0 = rect[1].min(h);
    let x1 = rect[2].min(w);
    let y1 = rect[3].min(h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        let row = &mut data[(y * w + x0) * 3..(y * w + x1) * 3];
        for px in row.as_chunks_mut::<3>().0 {
            *px = rgb;
        }
    }
}

/// Linearly interpolates two RGB24 colours using IEEE basic ops only.
#[inline]
pub(crate) fn lerp_rgb_u8(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    [
        (a[0] as f32 * inv + b[0] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a[1] as f32 * inv + b[1] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a[2] as f32 * inv + b[2] as f32 * t).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Concise constructor for [`EntityState`].
#[inline]
pub(crate) fn entity(
    id: u32,
    kind: &str,
    pos: [f32; 2],
    vel: [f32; 2],
    radius: f32,
    color_rgb: [u8; 3],
    active: bool,
) -> EntityState {
    EntityState {
        id,
        kind: kind.into(),
        x: pos[0],
        y: pos[1],
        vx: vel[0],
        vy: vel[1],
        radius,
        color_rgb,
        active,
    }
}

/// Pushes a clamped normalized [`FrameBox`] for `name` if present in `classes` and non-empty.
#[inline]
pub(crate) fn push_box(
    boxes: &mut Vec<FrameBox>,
    classes: &[&str],
    name: &str,
    rect: [f32; 4],
    res: [u32; 2],
) {
    if let Some(cid) = classes.iter().position(|&c| c == name).map(|i| i as u32)
        && let Some(fb) = rect_to_frame_box(cid, rect[0], rect[1], rect[2], rect[3], res)
    {
        boxes.push(fb);
    }
}

/// Squared 2D Euclidean distance.
#[inline]
pub(crate) fn dist2(x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let (dx, dy) = (x0 - x1, y0 - y1);
    dx * dx + dy * dy
}

/// Builds a discrete [`ActionSpace`] from static names.
pub(crate) fn discrete_space(names: &[&str]) -> ActionSpace {
    ActionSpace::Discrete { names: names.iter().map(|&s| s.into()).collect() }
}

/// Builds a continuous [`ActionSpace`] from static names and bounds.
pub(crate) fn continuous_space(names: &[&str], low: &[f32], high: &[f32]) -> ActionSpace {
    ActionSpace::Continuous {
        dim: names.len(),
        names: names.iter().map(|&s| s.into()).collect(),
        low: low.to_vec(),
        high: high.to_vec(),
    }
}

/// Reads finite continuous axis `idx` clamped to `[-1, 1]`, defaulting to `0.0`.
#[inline]
pub(crate) fn clamp_axis(v: &[f32], idx: usize) -> f32 {
    v.get(idx).copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0)
}

/// Maps standard 4-way discrete (`1=up, 2=down, 3=left, 4=right`) or 2D continuous action to a grid step.
#[inline]
pub(crate) fn parse_4dir(action: &Action) -> Option<(i32, i32)> {
    match action {
        Action::Discrete(1) => Some((0, -1)),
        Action::Discrete(2) => Some((0, 1)),
        Action::Discrete(3) => Some((-1, 0)),
        Action::Discrete(4) => Some((1, 0)),
        Action::Discrete(_) => None,
        Action::Continuous(v) => {
            let dx = v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0);
            let dy = v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
            if dx.abs() < 0.25 && dy.abs() < 0.25 {
                None
            } else if dx.abs() >= dy.abs() {
                Some((if dx > 0.0 { 1 } else { -1 }, 0))
            } else {
                Some((0, if dy > 0.0 { 1 } else { -1 }))
            }
        }
    }
}

/// Draws a left-aligned horizontal HUD progress bar `[x0, y0, w, h]` onto a [`Canvas`].
pub(crate) fn draw_hud_bar(canvas: &mut Canvas, rect: [usize; 4], frac: f32, bg: [f32; 3], fg: [f32; 3]) {
    let [x0, y0, w, h] = rect;
    fill_canvas_rect(canvas, x0, y0, x0 + w, y0 + h, bg);
    let fill_w = (w as f32 * frac.clamp(0.0, 1.0)).round() as usize;
    if fill_w > 0 {
        fill_canvas_rect(canvas, x0, y0, x0 + fill_w, y0 + h, fg);
    }
}

/// Draws a left-aligned horizontal HUD progress bar `[x0, y0, bar_w, y1]` directly into an RGB24 buffer.
pub(crate) fn draw_hud_bar_u8(
    data: &mut [u8],
    dims: [usize; 2],
    rect: [usize; 4],
    frac: f32,
    bg: [u8; 3],
    fg: [u8; 3],
) {
    let [x0, y0, bar_w, y1] = rect;
    fill_rect_u8(data, dims, [x0, y0, x0 + bar_w, y1], bg);
    let fill_w = (bar_w as f32 * frac.clamp(0.0, 1.0)).round() as usize;
    if fill_w > 0 {
        fill_rect_u8(data, dims, [x0, y0, x0 + fill_w, y1], fg);
    }
}

/// Draws vertical damage-flash borders below the top HUD strip into an RGB24 buffer.
pub(crate) fn draw_flash_borders_u8(data: &mut [u8], dims: [usize; 2], hud_h: usize, rgb: [u8; 3]) {
    let [w, h] = dims;
    let b = (w.min(h) / 24).max(1);
    fill_rect_u8(data, dims, [0, hud_h + 2, b, h], rgb);
    fill_rect_u8(data, dims, [w.saturating_sub(b), hud_h + 2, w, h], rgb);
}

/// Converts floating pixel interval `[lo, hi]` into clamped `[0..lim]` integer bounds (`floor`..`ceil`).
#[inline]
pub(crate) fn px_range(lo: f32, hi: f32, lim: usize) -> (usize, usize) {
    ((lo.floor() as isize).max(0) as usize, (hi.ceil() as isize).min(lim as isize).max(0) as usize)
}

/// Implements the trivial `name`, `resolution`, `fps`, and `clone_box` methods of [`Environment`].
macro_rules! impl_env_common {
    ($name:literal) => {
        fn name(&self) -> &'static str {
            $name
        }
        fn resolution(&self) -> [u32; 2] {
            self.cfg.resolution
        }
        fn fps(&self) -> f32 {
            self.cfg.fps
        }
        fn clone_box(&self) -> Box<dyn Environment> {
            Box::new(self.clone())
        }
    };
}
pub(crate) use impl_env_common;

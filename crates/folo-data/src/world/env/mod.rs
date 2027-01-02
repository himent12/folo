//! Deterministic, IEEE-exact (zero-`libm`) synthetic world environments: core suite (`arena`, `breakout`, `drive`),
//! 2D arcade game suite (`pong`, `snake`, `shooter`, `pacman`), and 3D game suite (`fps3d`, `flight3d`, `racer3d`).

pub mod arena;
pub mod breakout;
pub mod drive;
pub mod flight3d;
pub mod fps3d;
pub(crate) mod frame;
pub mod pacman;
pub mod pong;
pub mod procedural;
pub mod racer3d;
pub mod shooter;
pub mod snake;

use crate::error::{DataError, Result};
use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::raster::{Canvas, Surface, round_u8};
use crate::world::boxes::{FrameBox, entities_to_frame_boxes, env_entity_classes, rect_to_frame_box};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

pub(crate) use frame::{Backdrop, FrameCanvas};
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

crate::data_structs! {
    /// Shared configuration for built-in synthetic world environments.
    #[serde(default)]
    @default EnvConfig {
        pub resolution: [u32; 2] = [128, 128] => "Output frame `[width, height]` in pixels (minimum `32x32`).",
        pub fps: f32 = 15.0 => "Nominal frames per second.",
        pub max_steps: u32 = 128 => "Maximum steps per episode before [`crate::world::types::DoneFlag::Truncated`].",
        pub continuous: Option<bool> => "Override continuous (`Some(true)`) vs discrete (`Some(false)`) action space; `None` uses the env's default.",
    }
}

/// Maximum frame width or height accepted by [`EnvConfig::validate`] (`4096x4096` RGB24 = 48 MiB).
pub const MAX_ENV_DIM: u32 = 4096;

impl EnvConfig {
    /// Validates the environment config.
    pub fn validate(&self) -> Result<()> {
        let [w, h] = self.resolution;
        if w < 32 || h < 32 {
            crate::world::bail_cfg!(
                "environment resolution must be at least 32x32, got {:?}",
                self.resolution
            );
        }
        if w > MAX_ENV_DIM || h > MAX_ENV_DIM {
            crate::world::bail_cfg!(
                "environment resolution must be at most {MAX_ENV_DIM}x{MAX_ENV_DIM}, got {:?}",
                self.resolution
            );
        }
        if crate::world::checked_rgb_bytes(w, h).is_none() {
            crate::world::bail_cfg!("environment resolution {:?} overflows RGB buffer size", self.resolution);
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            crate::world::bail_cfg!("environment fps must be positive, got {}", self.fps);
        }
        if self.max_steps == 0 {
            crate::world::bail_cfg!("environment max_steps must be at least 1");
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

/// Shared helper: fills an axis-aligned rectangle `[x0, x1) x [y0, y1)` on a [`Surface`] in normalized `[0, 1]` RGB.
pub(crate) fn fill_canvas_rect(
    canvas: &mut impl Surface,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    rgb: [f32; 3],
) {
    let (w, h) = canvas.size();
    let (x0, x1) = (x0.min(w), x1.min(w));
    for y in y0.min(h)..y1.min(h) {
        canvas.span(y, x0, x1).fill(rgb);
    }
}

#[inline]
pub(crate) fn empty_bg() -> std::sync::Arc<Backdrop> {
    std::sync::Arc::new(Backdrop::new(Canvas::new(0, 0)))
}

#[derive(Clone, Copy)]
pub(crate) struct GridBoard {
    pub(crate) x0: f32,
    pub(crate) y0: f32,
    pub(crate) x1: f32,
    pub(crate) y1: f32,
    pub(crate) cw: f32,
    pub(crate) ch: f32,
}

impl GridBoard {
    #[inline]
    pub(crate) fn new(x0: f32, y0: f32, x1: f32, y1: f32, cols: usize, rows: usize) -> Self {
        Self { x0, y0, x1, y1, cw: (x1 - x0) / cols as f32, ch: (y1 - y0) / rows as f32 }
    }
    #[inline]
    pub(crate) fn center(self, gx: i32, gy: i32) -> (f32, f32) {
        (self.x0 + (gx as f32 + 0.5) * self.cw, self.y0 + (gy as f32 + 0.5) * self.ch)
    }
    #[inline]
    pub(crate) fn cmin(self) -> f32 {
        self.cw.min(self.ch)
    }
    #[inline]
    pub(crate) fn cell_rect_px(self, gx: usize, gy: usize, w: usize, h: usize) -> [usize; 4] {
        [
            (self.x0 + gx as f32 * self.cw).round() as usize,
            (self.y0 + gy as f32 * self.ch).round() as usize,
            (self.x0 + (gx + 1) as f32 * self.cw).round().min(w as f32) as usize,
            (self.y0 + (gy + 1) as f32 * self.ch).round().min(h as f32) as usize,
        ]
    }
}

#[derive(Clone)]
pub(crate) struct EnvBase {
    pub(crate) cfg: EnvConfig,
    pub(crate) rng: Rng,
    pub(crate) step_count: u32,
    pub(crate) score: f32,
    pub(crate) last_events: u32,
    pub(crate) done: DoneFlag,
}

impl EnvBase {
    pub(crate) fn new(cfg: EnvConfig) -> Self {
        Self {
            cfg,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            last_events: event::NONE,
            done: DoneFlag::Running,
        }
    }
    pub(crate) fn reset(&mut self, seed: u64, tag: u64) {
        (self.rng, self.step_count, self.score, self.last_events, self.done) =
            (Rng::derive(&[seed, tag]), 0, 0.0, event::NONE, DoneFlag::Running);
    }
    #[inline]
    pub(crate) fn award(&mut self, reward: &mut f32, events: &mut u32, delta: f32, ev: u32) {
        *reward += delta;
        self.score += delta;
        *events |= ev;
    }
    /// Decrements `hp`, records collision/termination flags, and awards `hit_pen` or `fatal_pen`.
    #[inline]
    pub(crate) fn damage(
        &mut self,
        hp: &mut u32,
        hit_pen: f32,
        fatal_pen: f32,
        reward: &mut f32,
        events: &mut u32,
        done: &mut DoneFlag,
    ) {
        *hp = hp.saturating_sub(1);
        let (pen, ev) = if *hp == 0 {
            *done = DoneFlag::Terminated;
            (fatal_pen, event::COLLISION | event::MISS)
        } else {
            (hit_pen, event::COLLISION)
        };
        self.award(reward, events, pen, ev);
    }
    #[inline]
    pub(crate) fn finish(&mut self, events: u32, mut done: DoneFlag) -> DoneFlag {
        if done == DoneFlag::Running && self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }
        (self.last_events, self.done) = (events, done);
        done
    }
    #[inline]
    pub(crate) fn step_info(&self, entities: Vec<EntityState>) -> StepInfo {
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }
    #[inline]
    pub(crate) fn res_f32(&self) -> (f32, f32) {
        (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32)
    }
    #[inline]
    pub(crate) fn res_usize(&self) -> (usize, usize) {
        (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize)
    }
    #[inline]
    pub(crate) fn min_dim(&self) -> f32 {
        self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32
    }
    #[inline]
    pub(crate) fn render_box_classes(&self, name: &str) -> Option<&'static [&'static str]> {
        (self.cfg.resolution[0] > 0 && self.cfg.resolution[1] > 0)
            .then(|| env_entity_classes(name))
            .flatten()
            .filter(|c| !c.is_empty())
    }
}

pub(crate) fn gradient_canvas(w: usize, h: usize, base: [f32; 3], slope: [f32; 3]) -> Canvas {
    let mut c = Canvas::new(w, h);
    for y in 0..h {
        let t = y as f32 / h.max(1) as f32;
        c.px[y * w..(y + 1) * w].fill(std::array::from_fn(|i| base[i] + slope[i] * t));
    }
    c
}

#[inline]
pub(crate) fn parse_1d_paddle(action: &Action, sanitize_nan: bool) -> f32 {
    match action {
        Action::Discrete(1) => -1.0,
        Action::Discrete(2) => 1.0,
        Action::Discrete(_) => 0.0,
        Action::Continuous(v) if sanitize_nan => clamp_axis(v, 0),
        Action::Continuous(v) => v.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0),
    }
}

#[inline]
pub(crate) fn circle_aabb_hit_normal(
    cx: f32,
    cy: f32,
    r: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
) -> Option<(f32, f32)> {
    let (dx, dy) = (cx - cx.clamp(x0, x1), cy - cy.clamp(y0, y1));
    let d2 = dx * dx + dy * dy;
    (d2 <= r * r).then(|| {
        if d2 > 1e-6 {
            let d = d2.sqrt();
            (dx / d, dy / d)
        } else {
            [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
                [nearest_aabb_face_f32(cx, cy, x0, y0, x1, y1).unwrap_or(3) as usize]
        }
    })
}

pub(crate) fn draw_top_hud_bar(
    canvas: &mut impl Surface,
    w: usize,
    hud_h: usize,
    frac: f32,
    bg: [f32; 3],
    fg: [f32; 3],
) {
    let (bar_h, pad_x) = ((hud_h / 3).max(2), (w / 14).max(2));
    let max_w = w.saturating_sub(pad_x * 2);
    if max_w >= 2 {
        draw_hud_bar(canvas, [pad_x, hud_h.saturating_sub(bar_h) / 2, max_w, bar_h], frac, bg, fg);
    }
}

#[inline]
pub(crate) fn rect_centered(cx: f32, cy: f32, hw: f32, hh: f32) -> [f32; 4] {
    [cx - hw, cy - hh, cx + hw, cy + hh]
}

#[inline]
pub(crate) fn parse_car_action(
    action: &Action,
    brake: f32,
    turn_throttle: f32,
    sanitize_nan: bool,
) -> (f32, f32) {
    match action {
        Action::Continuous(v) if sanitize_nan => (clamp_axis(v, 0), clamp_axis(v, 1)),
        Action::Continuous(v) => (
            v.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0),
            v.get(1).copied().unwrap_or(0.0).clamp(-1.0, 1.0),
        ),
        Action::Discrete(1) => (0.0, 1.0),
        Action::Discrete(2) => (0.0, brake),
        Action::Discrete(3) => (-0.85, turn_throttle),
        Action::Discrete(4) => (0.85, turn_throttle),
        Action::Discrete(_) => (0.0, 0.0),
    }
}

#[inline]
pub(crate) fn alloc_rgb_frame(w: usize, h: usize, ctx: &str) -> Vec<u8> {
    crate::buffers::scratch(w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect(ctx))
}

#[inline]
pub(crate) fn put_px_u8(data: &mut [u8], w: usize, x: usize, y: usize, rgb: [u8; 3]) {
    let off = (y * w + x) * 3;
    data[off..off + 3].copy_from_slice(&rgb);
}

#[inline]
pub(crate) fn step_out(env: &impl Environment, reward: f32, done: DoneFlag) -> StepOut {
    StepOut { frame: env.render(), reward, done, info: env.state_info() }
}

#[inline]
pub(crate) fn alloc_next_id(next: &mut u32, floor: u32) -> u32 {
    let id = *next;
    *next = next.checked_add(1).unwrap_or(floor);
    id
}

#[inline]
pub(crate) fn rgb_f32(c: [u8; 3]) -> [f32; 3] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
}

#[inline]
pub(crate) fn rect_prim(x0: f32, y0: f32, x1: f32, y1: f32) -> crate::synthetic::raster::Prim {
    crate::synthetic::raster::Prim::Poly(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

#[inline]
pub(crate) fn shaded_paint(
    c: [u8; 3],
    shade: f32,
    shadow: ([f32; 2], f32),
    rim: f32,
) -> crate::synthetic::raster::Paint {
    crate::synthetic::raster::Paint { color: rgb_f32(c), shade, shadow, rim }
}

#[inline]
pub(crate) fn entity_paint(c: [u8; 3], shade: f32) -> crate::synthetic::raster::Paint {
    shaded_paint(c, shade, ([0.6, 0.6], 0.15), shade)
}

#[inline]
pub(crate) fn flat_paint(color: [f32; 3]) -> crate::synthetic::raster::Paint {
    crate::synthetic::raster::Paint { color, shade: 0.0, shadow: ([0.0, 0.0], 0.0), rim: 0.0 }
}

/// Fills a row (or part of one) of whole RGB24 pixels.
#[inline]
pub(crate) fn fill_rgb(row: &mut [u8], rgb: [u8; 3]) {
    let block = [rgb; 16];
    let block = block.as_flattened();
    if let Some(last) = row.len().checked_sub(block.len()) {
        row.as_chunks_mut::<48>().0.iter_mut().for_each(|b| b.copy_from_slice(block));
        // Overlaps the block before, in step with it: rows are whole pixels.
        row[last..].copy_from_slice(block);
    } else {
        row.as_chunks_mut::<3>().0.fill(rgb);
    }
}

pub(crate) fn fill_rect_u8(data: &mut [u8], [w, h]: [usize; 2], r: [usize; 4], rgb: [u8; 3]) {
    let (x0, y0, x1, y1) = (r[0].min(w), r[1].min(h), r[2].min(w), r[3].min(h));
    for y in y0..y1 {
        if x0 < x1 {
            fill_rgb(&mut data[(y * w + x0) * 3..(y * w + x1) * 3], rgb);
        }
    }
}

/// From this magnitude on, every `f32` is a whole number.
const WHOLE_F32: f32 = 8_388_608.0;

/// `x as i32`. The compiler does not vectorise the saturating cast, but it does these selects.
#[inline(always)]
fn trunc_i32(x: f32) -> i32 {
    const TOP: f32 = 2_147_483_520.0;
    let c = if x > -2_147_483_648.0 { x } else { -2_147_483_648.0 };
    let c = if c < TOP { c } else { TOP };
    // SAFETY: `c` is a number in `i32`'s range: a NaN fails `x > ..`.
    let t = unsafe { c.to_int_unchecked::<i32>() };
    let t = if x > TOP { i32::MAX } else { t };
    if x.is_nan() { 0 } else { t }
}

/// `x.floor() as i32`. `f32::floor` is a library call on x86-64 without SSE4.1, too slow for every pixel.
#[inline(always)]
pub(crate) fn floor_i32(x: f32) -> i32 {
    let t = trunc_i32(x);
    t - i32::from((t as f32 > x) & (x.abs() < WHOLE_F32))
}

/// `x.rem_euclid(1.0)` for finite `x`, without the library call. A zero may have the other sign.
#[inline(always)]
pub(crate) fn fract_euclid(x: f32) -> f32 {
    let small = if x.abs() < WHOLE_F32 { x } else { 0.0 };
    // SAFETY: `small` is a number far inside `i32`'s range.
    let r = small - unsafe { small.to_int_unchecked::<i32>() } as f32;
    if r < 0.0 { r + 1.0 } else { r }
}

#[inline]
pub(crate) fn lerp_rgb_u8(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    std::array::from_fn(|i| round_u8(a[i] as f32 * inv + b[i] as f32 * t))
}

#[inline]
pub(crate) fn entity(
    id: u32,
    kind: &str,
    [x, y]: [f32; 2],
    [vx, vy]: [f32; 2],
    radius: f32,
    color_rgb: [u8; 3],
    active: bool,
) -> EntityState {
    EntityState { id, kind: kind.into(), x, y, vx, vy, radius, color_rgb, active }
}

#[inline]
pub(crate) fn clamp_vel(
    [sx, sy]: [f32; 2],
    [w, h]: [f32; 2],
    prev: Option<(f32, f32)>,
) -> ([f32; 2], [f32; 2]) {
    let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
    ([cx, cy], prev.map_or([0.0, 0.0], |(px, py)| [cx - px, cy - py]))
}

#[inline]
pub(crate) fn class_id_of(classes: &[&str], name: &str) -> Option<u32> {
    classes.iter().position(|&c| c == name).map(|i| i as u32)
}

#[inline]
pub(crate) fn push_box(boxes: &mut Vec<FrameBox>, classes: &[&str], name: &str, r: [f32; 4], res: [u32; 2]) {
    if let Some(fb) =
        class_id_of(classes, name).and_then(|c| rect_to_frame_box(c, r[0], r[1], r[2], r[3], res))
    {
        boxes.push(fb);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PxBounds {
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
}

impl PxBounds {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self { min_x: usize::MAX, min_y: usize::MAX, max_x: 0, max_y: 0 }
    }
    #[inline]
    pub(crate) fn include(&mut self, x: usize, y: usize) {
        (self.min_x, self.min_y, self.max_x, self.max_y) =
            (self.min_x.min(x), self.min_y.min(y), self.max_x.max(x), self.max_y.max(y));
    }
    #[inline]
    pub(crate) fn include_span(&mut self, x0: usize, x1: usize, y: usize) {
        if x0 < x1 {
            (self.min_x, self.max_x, self.min_y, self.max_y) =
                (self.min_x.min(x0), self.max_x.max(x1 - 1), self.min_y.min(y), self.max_y.max(y));
        }
    }
    #[inline]
    pub(crate) fn push_to(&self, boxes: &mut Vec<FrameBox>, cid: u32, res: [u32; 2]) {
        if self.min_x <= self.max_x
            && self.min_y <= self.max_y
            && let Some(fb) = rect_to_frame_box(
                cid,
                self.min_x as f32,
                self.min_y as f32,
                (self.max_x + 1) as f32,
                (self.max_y + 1) as f32,
                res,
            )
        {
            boxes.push(fb);
        }
    }
}

#[inline]
fn nearest_face_4(d: [f64; 4]) -> Option<u8> {
    let m = d[0].min(d[1]).min(d[2]).min(d[3]);
    d.into_iter().position(|v| v == m).map(|i| i as u8)
}

#[inline]
pub(crate) fn nearest_aabb_face_f32(cx: f32, cy: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> Option<u8> {
    nearest_face_4([
        (cx - x0).abs() as f64,
        (x1 - cx).abs() as f64,
        (cy - y0).abs() as f64,
        (y1 - cy).abs() as f64,
    ])
}

#[inline]
pub(crate) fn nearest_aabb_face_f64(cx: f64, cy: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> u8 {
    nearest_face_4([(cx - x0).abs(), (x1 - cx).abs(), (cy - y0).abs(), (y1 - cy).abs()]).unwrap_or(3)
}

#[inline]
pub(crate) fn bounce_in_bounds(
    x: &mut f32,
    y: &mut f32,
    vx: &mut f32,
    vy: &mut f32,
    r: f32,
    [x0, y0, x1, y1]: [f32; 4],
    rest: f32,
) -> bool {
    let mut hit = false;
    for ((p, v), (lo, hi)) in [((x, vx), (x0 + r, x1 - r)), ((y, vy), (y0 + r, y1 - r))] {
        if *p < lo {
            (*p, *v, hit) = (lo, v.abs() * rest, true);
        } else if *p > hi {
            (*p, *v, hit) = (hi, -v.abs() * rest, true);
        }
    }
    hit
}

#[inline]
pub(crate) fn dist2(x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let (dx, dy) = (x0 - x1, y0 - y1);
    dx * dx + dy * dy
}

pub(crate) fn discrete_space(names: &[&str]) -> ActionSpace {
    ActionSpace::Discrete { names: names.iter().map(|&s| s.into()).collect() }
}

pub(crate) fn unit_continuous_space(names: &[&str]) -> ActionSpace {
    ActionSpace::Continuous {
        dim: names.len(),
        names: names.iter().map(|&s| s.into()).collect(),
        low: vec![-1.0; names.len()],
        high: vec![1.0; names.len()],
    }
}

#[inline]
pub(crate) fn clamp_axis(v: &[f32], idx: usize) -> f32 {
    v.get(idx).copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0)
}

#[inline]
pub(crate) fn parse_4dir(action: &Action) -> Option<(i32, i32)> {
    match action {
        Action::Discrete(1) => Some((0, -1)),
        Action::Discrete(2) => Some((0, 1)),
        Action::Discrete(3) => Some((-1, 0)),
        Action::Discrete(4) => Some((1, 0)),
        Action::Discrete(_) => None,
        Action::Continuous(v) => {
            let (dx, dy) = (
                v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0),
                v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0),
            );
            (dx.abs() >= 0.25 || dy.abs() >= 0.25).then(|| {
                if dx.abs() >= dy.abs() {
                    (if dx > 0.0 { 1 } else { -1 }, 0)
                } else {
                    (0, if dy > 0.0 { 1 } else { -1 })
                }
            })
        }
    }
}

pub(crate) fn draw_hud_bar(
    canvas: &mut impl Surface,
    [x0, y0, w, h]: [usize; 4],
    frac: f32,
    bg: [f32; 3],
    fg: [f32; 3],
) {
    fill_canvas_rect(canvas, x0, y0, x0 + w, y0 + h, bg);
    let fill_w = (w as f32 * frac.clamp(0.0, 1.0)).round() as usize;
    if fill_w > 0 {
        fill_canvas_rect(canvas, x0, y0, x0 + fill_w, y0 + h, fg);
    }
}

pub(crate) fn draw_hud_bar_u8(
    data: &mut [u8],
    dims: [usize; 2],
    [x0, y0, bar_w, y1]: [usize; 4],
    frac: f32,
    bg: [u8; 3],
    fg: [u8; 3],
) {
    fill_rect_u8(data, dims, [x0, y0, x0 + bar_w, y1], bg);
    let fill_w = (bar_w as f32 * frac.clamp(0.0, 1.0)).round() as usize;
    if fill_w > 0 {
        fill_rect_u8(data, dims, [x0, y0, x0 + fill_w, y1], fg);
    }
}

pub(crate) fn draw_hud_strip_u8(data: &mut [u8], dims: [usize; 2], rgb: [u8; 3]) -> (usize, usize) {
    let (hud_h, pad) = ((dims[1] / 16).max(3), (dims[0] / 32).max(2));
    fill_rect_u8(data, dims, [0, 0, dims[0], hud_h + 2], rgb);
    (hud_h, pad)
}

pub(crate) fn draw_hud_pips_u8(
    data: &mut [u8],
    dims: [usize; 2],
    pad: usize,
    hud_h: usize,
    pip_w: usize,
    count: usize,
    rgb: [u8; 3],
) {
    for i in 0..count {
        let x0 = pad + i * (pip_w + 2);
        fill_rect_u8(data, dims, [x0, 1, x0 + pip_w, hud_h], rgb);
    }
}

pub(crate) fn draw_flash_borders_u8(data: &mut [u8], dims: [usize; 2], hud_h: usize, rgb: [u8; 3]) {
    let b = (dims[0].min(dims[1]) / 24).max(1);
    fill_rect_u8(data, dims, [0, hud_h + 2, b, dims[1]], rgb);
    fill_rect_u8(data, dims, [dims[0].saturating_sub(b), hud_h + 2, dims[0], dims[1]], rgb);
}

#[inline]
pub(crate) fn fog_factor(d: f32, k: f32) -> f32 {
    1.0 / (1.0 + d * d * k)
}

#[inline]
pub(crate) fn px_range(lo: f32, hi: f32, lim: usize) -> (usize, usize) {
    ((lo.floor() as isize).max(0) as usize, (hi.ceil() as isize).min(lim as isize).max(0) as usize)
}

/// Defines a built-in environment struct and its `pub fn new(cfg: EnvConfig) -> Self` constructor.
macro_rules! define_env {
    (@bg $name:ident, $state:ident, $sdoc:literal, $ndoc:literal) => {
        #[doc = $sdoc]
        #[derive(Clone)]
        pub struct $name {
            base: $crate::world::env::EnvBase,
            s: $state,
            bg_cache: std::sync::Arc<$crate::world::env::Backdrop>,
        }
        impl $name {
            #[doc = $ndoc]
            pub fn new(cfg: $crate::world::env::EnvConfig) -> Self {
                let mut e = Self {
                    base: $crate::world::env::EnvBase::new(cfg),
                    s: $state::default(),
                    bg_cache: $crate::world::env::empty_bg(),
                };
                e.reset(0);
                e
            }
        }
    };
    (@bg $name:ident, $state:ident, cont = $c:expr, $sdoc:literal, $ndoc:literal) => {
        #[doc = $sdoc]
        #[derive(Clone)]
        pub struct $name {
            base: $crate::world::env::EnvBase,
            continuous: bool,
            s: $state,
            bg_cache: std::sync::Arc<$crate::world::env::Backdrop>,
        }
        impl $name {
            #[doc = $ndoc]
            pub fn new(cfg: $crate::world::env::EnvConfig) -> Self {
                let continuous = cfg.continuous.unwrap_or($c);
                let mut e = Self {
                    base: $crate::world::env::EnvBase::new(cfg),
                    continuous,
                    s: $state::default(),
                    bg_cache: $crate::world::env::empty_bg(),
                };
                e.reset(0);
                e
            }
        }
    };
    (@pub $name:ident, $state:ident, cont = $c:expr, $sdoc:literal, $ndoc:literal) => {
        #[doc = $sdoc]
        #[derive(Clone)]
        pub struct $name {
            pub(super) base: $crate::world::env::EnvBase,
            continuous: bool,
            pub(super) s: $state,
        }
        impl $name {
            #[doc = $ndoc]
            pub fn new(cfg: $crate::world::env::EnvConfig) -> Self {
                let continuous = cfg.continuous.unwrap_or($c);
                let mut e =
                    Self { base: $crate::world::env::EnvBase::new(cfg), continuous, s: $state::default() };
                e.reset(0);
                e
            }
        }
    };
}
pub(crate) use define_env;

/// Implements `name`, `resolution`, `fps`, `clone_box`, `action_space`, and optional 3D `render`/`render_boxes` on [`Environment`].
macro_rules! impl_env_common {
    ($name:literal) => {
        fn name(&self) -> &'static str { $name }
        fn resolution(&self) -> [u32; 2] { self.base.cfg.resolution }
        fn fps(&self) -> f32 { self.base.cfg.fps }
        fn clone_box(&self) -> Box<dyn Environment> { Box::new(self.clone()) }
    };
    ($name:literal, disc: [$($d:literal),+ $(,)?]) => {
        impl_env_common!($name);
        fn action_space(&self) -> ActionSpace { $crate::world::env::discrete_space(&[$($d),+]) }
    };
    ($name:literal, disc: [$($d:literal),+ $(,)?], cont: [$($c:literal),+ $(,)?]) => {
        impl_env_common!($name);
        fn action_space(&self) -> ActionSpace {
            if self.continuous { $crate::world::env::unit_continuous_space(&[$($c),+]) } else { $crate::world::env::discrete_space(&[$($d),+]) }
        }
    };
    ($name:literal, @render3d, disc: [$($d:literal),+ $(,)?], cont: [$($c:literal),+ $(,)?]) => {
        impl_env_common!($name, disc: [$($d),+], cont: [$($c),+]);
        fn render(&self) -> Image { self.render_frame() }
        fn render_boxes(&self) -> Vec<FrameBox> { self.compute_render_boxes() }
    };
}
pub(crate) use impl_env_common;

/// Guards frozen-on-done environments at the start of [`Environment::step`] and advances `step_count`.
macro_rules! begin_step {
    ($self:ident) => {
        if $self.base.done.is_done() {
            return $crate::world::env::step_out($self, 0.0, $self.base.done);
        }
        $self.base.step_count += 1;
    };
}
pub(crate) use begin_step;

/// Finalises `events` / `done` on `self.base` and builds the [`StepOut`].
macro_rules! finish_step {
    ($self:ident, $reward:expr, $events:expr, $done:expr) => {{
        let done = $self.base.finish($events, $done);
        $crate::world::env::step_out($self, $reward, done)
    }};
}
pub(crate) use finish_step;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libm_free_floor_and_fract_match_std() {
        let near = (-3000..3000).flat_map(|i| {
            let v = i as f32 * 0.125;
            [v, v.next_up(), v.next_down()]
        });
        let far = [8_388_607.5, 8_388_608.0, 2_147_483_648.0, 3e9, 1e30, 1e-40, 0.0];
        for v in near.chain(far.into_iter().flat_map(|v: f32| [v, -v])) {
            assert_eq!(floor_i32(v), v.floor() as i32, "floor {v}");
            assert_eq!(fract_euclid(v), v.rem_euclid(1.0), "fract {v}");
        }
        assert_eq!((floor_i32(f32::NAN), floor_i32(f32::INFINITY)), (0, i32::MAX));
        for w in [0, 1, 15, 16, 17, 40] {
            let mut row = vec![0u8; w * 3];
            fill_rgb(&mut row, [1, 2, 3]);
            assert!(row.as_chunks::<3>().0.iter().all(|&p| p == [1, 2, 3]));
        }
    }
}

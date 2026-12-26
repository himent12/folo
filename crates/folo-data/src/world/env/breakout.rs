//! `breakout` synthetic environment: cyan paddle, swept circle-vs-AABB white-gold ball, and a persistent
//! 4×6 colour-coded brick grid (`+1.0`/brick, `-1.0` miss termination, `+5.0` clear termination).
//!
//! Zero `libm` calls: uses only IEEE basic ops.

use crate::image::Image;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::boxes::{FrameBox, env_entity_classes};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, circle_aabb_hit_normal, clone_bg, continuous_space, discrete_space,
    empty_bg, entity, fill_canvas_rect, impl_env_common, parse_1d_paddle, push_box, rect_centered, rect_prim,
    rgb_f32, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};

const PADDLE_RGB: [u8; 3] = [30, 220, 240];
const BALL_RGB: [u8; 3] = [250, 240, 180];
const ROW_RGBS: [[u8; 3]; 4] = [
    [235, 65, 75],  // crimson
    [245, 155, 45], // amber
    [65, 215, 115], // emerald
    [75, 145, 245], // sky
];

const BRICK_ROWS: usize = 4;
const BRICK_COLS: usize = 6;

#[derive(Clone)]
struct Brick {
    id: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [u8; 3],
    active: bool,
}

#[derive(Clone, Default)]
struct BreakoutState {
    paddle_x: f32,
    paddle_y: f32,
    paddle_hw: f32,
    paddle_hh: f32,
    paddle_vx: f32,
    ball_x: f32,
    ball_y: f32,
    ball_vx: f32,
    ball_vy: f32,
    ball_r: f32,
    ball_speed: f32,
    bricks: Vec<Brick>,
}

/// Interactive arcade brick-breaker environment with swept circle-vs-AABB collisions.
#[derive(Clone)]
pub struct BreakoutEnv {
    base: EnvBase,
    continuous: bool,
    s: BreakoutState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl BreakoutEnv {
    /// Creates a new `breakout` environment (default: 3-way discrete action space).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env = BreakoutEnv {
            base: EnvBase::new(cfg),
            continuous,
            s: BreakoutState::default(),
            bg_cache: empty_bg(),
        };
        env.reset(0);
        env
    }

    fn wall_margin(&self) -> f32 {
        (self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32 * 0.035).max(2.0)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        for y in 0..h {
            let t = y as f32 / h.max(1) as f32;
            c.px[y * w..(y + 1) * w].fill([0.06 + 0.02 * t, 0.07 + 0.03 * t, 0.12 + 0.04 * t]);
        }
        let m = self.wall_margin().round() as usize;
        let rail = [0.24, 0.29, 0.38];
        fill_canvas_rect(&mut c, 0, 0, w, m, rail);
        fill_canvas_rect(&mut c, 0, 0, m, h, rail);
        fill_canvas_rect(&mut c, w.saturating_sub(m), 0, w, h, rail);
        self.bg_cache = std::sync::Arc::new(c);
    }
}

impl Environment for BreakoutEnv {
    impl_env_common!("breakout");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["paddle_vel"], &[-1.0], &[1.0])
        } else {
            discrete_space(&["stay", "left", "right"])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0xB8EA_0001);
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let m = self.wall_margin();
        let (paddle_hw, paddle_hh) = ((w * 0.115).max(5.0), (h * 0.025).max(2.0));
        let (paddle_x, paddle_y) = (w * 0.5 + self.base.rng.uniform(-w * 0.12, w * 0.12), h * 0.88);
        let (ball_r, ball_speed) = ((w.min(h) * 0.032).max(2.0), (w.min(h) * 0.044).max(1.5));
        let vx_frac = if self.base.rng.chance(0.5) { 1.0 } else { -1.0 } * self.base.rng.uniform(0.35, 0.7);
        let vy_frac = -(1.0 - vx_frac * vx_frac).sqrt();

        let (grid_left, grid_right, grid_top, grid_bot) =
            (m + w * 0.04, w - m - w * 0.04, m + h * 0.08, h * 0.40);
        let (gap_x, gap_y) = ((w * 0.015).max(1.5), (h * 0.018).max(1.5));
        let cell_w = (grid_right - grid_left - gap_x * (BRICK_COLS as f32 - 1.0)) / BRICK_COLS as f32;
        let cell_h = (grid_bot - grid_top - gap_y * (BRICK_ROWS as f32 - 1.0)) / BRICK_ROWS as f32;
        let mut bricks = Vec::with_capacity(BRICK_ROWS * BRICK_COLS);
        let mut id = 10u32;
        for row in 0..BRICK_ROWS {
            for col in 0..BRICK_COLS {
                let (x0, y0) =
                    (grid_left + col as f32 * (cell_w + gap_x), grid_top + row as f32 * (cell_h + gap_y));
                bricks.push(Brick {
                    id,
                    x0,
                    y0,
                    x1: x0 + cell_w,
                    y1: y0 + cell_h,
                    color: ROW_RGBS[row % ROW_RGBS.len()],
                    active: true,
                });
                id += 1;
            }
        }
        self.s = BreakoutState {
            paddle_x,
            paddle_y,
            paddle_hw,
            paddle_hh,
            paddle_vx: 0.0,
            ball_x: paddle_x,
            ball_y: paddle_y - paddle_hh - ball_r - 2.0,
            ball_vx: vx_frac * ball_speed,
            ball_vy: vy_frac * ball_speed,
            ball_r,
            ball_speed,
            bricks,
        };
        self.build_bg_cache();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let m = self.wall_margin();
        let cmd = parse_1d_paddle(action, false);
        let s = &mut self.s;
        let prev_px = s.paddle_x;
        s.paddle_x = (s.paddle_x + cmd * (w * 0.065)).clamp(m + s.paddle_hw, w - m - s.paddle_hw);
        s.paddle_vx = s.paddle_x - prev_px;

        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);
        const SUBSTEPS: usize = 4;
        let dt = 1.0 / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            s.ball_x += s.ball_vx * dt;
            s.ball_y += s.ball_vy * dt;

            if s.ball_x - s.ball_r < m {
                s.ball_x = m + s.ball_r;
                s.ball_vx = s.ball_vx.abs();
                events |= event::WALL_BOUNCE;
            } else if s.ball_x + s.ball_r > w - m {
                s.ball_x = w - m - s.ball_r;
                s.ball_vx = -s.ball_vx.abs();
                events |= event::WALL_BOUNCE;
            }
            if s.ball_y - s.ball_r < m {
                s.ball_y = m + s.ball_r;
                s.ball_vy = s.ball_vy.abs();
                events |= event::WALL_BOUNCE;
            }

            if s.ball_vy > 0.0
                && circle_aabb_hit_normal(
                    s.ball_x,
                    s.ball_y,
                    s.ball_r,
                    s.paddle_x - s.paddle_hw,
                    s.paddle_y - s.paddle_hh,
                    s.paddle_x + s.paddle_hw,
                    s.paddle_y + s.paddle_hh,
                )
                .is_some()
            {
                let rel = ((s.ball_x - s.paddle_x) / s.paddle_hw).clamp(-0.95, 0.95);
                let vx_dir = rel * 0.82;
                let vy_dir = -(1.0 - vx_dir * vx_dir).max(0.1).sqrt();
                (s.ball_vx, s.ball_vy) = (vx_dir * s.ball_speed, vy_dir * s.ball_speed);
                s.ball_y = s.paddle_y - s.paddle_hh - s.ball_r - 0.1;
                events |= event::COLLISION;
            }

            for brick in &mut s.bricks {
                if !brick.active {
                    continue;
                }
                if let Some((nx, ny)) = circle_aabb_hit_normal(
                    s.ball_x, s.ball_y, s.ball_r, brick.x0, brick.y0, brick.x1, brick.y1,
                ) {
                    brick.active = false;
                    if nx.abs() >= ny.abs() {
                        s.ball_vx = if nx < 0.0 { -s.ball_vx.abs() } else { s.ball_vx.abs() };
                    } else {
                        s.ball_vy = if ny < 0.0 { -s.ball_vy.abs() } else { s.ball_vy.abs() };
                    }
                    self.base.award(&mut reward, &mut events, 1.0, event::BRICK_BREAK);
                    break;
                }
            }

            if s.ball_y - s.ball_r > h {
                self.base.award(&mut reward, &mut events, -1.0, event::MISS);
                done = DoneFlag::Terminated;
                break;
            }
            if s.bricks.iter().all(|b| !b.active) {
                self.base.award(&mut reward, &mut events, 5.0, event::GOAL);
                done = DoneFlag::Terminated;
                break;
            }
        }

        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);
        for b in s.bricks.iter().filter(|b| b.active) {
            canvas.draw(
                &[rect_prim(b.x0, b.y0, b.x1, b.y1)],
                &Paint { color: rgb_f32(b.color), shade: 0.06, shadow: ([0.8, 0.8], 0.15), rim: 0.06 },
            );
        }
        canvas.draw(
            &[rect_prim(
                s.paddle_x - s.paddle_hw,
                s.paddle_y - s.paddle_hh,
                s.paddle_x + s.paddle_hw,
                s.paddle_y + s.paddle_hh,
            )],
            &Paint { color: rgb_f32(PADDLE_RGB), shade: 0.06, shadow: ([0.8, 1.0], 0.18), rim: 0.06 },
        );
        canvas.draw(
            &[Prim::Disc { c: [s.ball_x, s.ball_y], r: s.ball_r }],
            &Paint { color: rgb_f32(BALL_RGB), shade: 0.04, shadow: ([0.8, 0.8], 0.18), rim: 0.04 },
        );
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let mut entities = Vec::with_capacity(2 + s.bricks.len());
        entities.push(entity(
            0,
            "paddle",
            [s.paddle_x, s.paddle_y],
            [s.paddle_vx, 0.0],
            s.paddle_hw,
            PADDLE_RGB,
            true,
        ));
        entities.push(entity(
            1,
            "ball",
            [s.ball_x, s.ball_y],
            [s.ball_vx, s.ball_vy],
            s.ball_r,
            BALL_RGB,
            s.ball_y - s.ball_r <= self.base.cfg.resolution[1] as f32,
        ));
        for b in &s.bricks {
            entities.push(entity(
                b.id,
                "brick",
                [(b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5],
                [0.0, 0.0],
                ((b.x1 - b.x0) * 0.5).min((b.y1 - b.y0) * 0.5),
                b.color,
                b.active,
            ));
        }
        self.base.step_info(entities)
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let s = &self.s;
        let res = self.base.cfg.resolution;
        let classes = env_entity_classes(self.name()).unwrap_or(&[]);
        let mut boxes = Vec::with_capacity(2 + s.bricks.len());
        push_box(
            &mut boxes,
            classes,
            "paddle",
            rect_centered(s.paddle_x, s.paddle_y, s.paddle_hw, s.paddle_hh),
            res,
        );
        if s.ball_y - s.ball_r <= res[1] as f32 {
            push_box(&mut boxes, classes, "ball", rect_centered(s.ball_x, s.ball_y, s.ball_r, s.ball_r), res);
        }
        for b in s.bricks.iter().filter(|b| b.active) {
            push_box(&mut boxes, classes, "brick", [b.x0, b.y0, b.x1, b.y1], res);
        }
        boxes
    }
}

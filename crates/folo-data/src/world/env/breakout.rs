//! `breakout` synthetic environment: cyan paddle, swept circle-vs-AABB white-gold ball, and a persistent
//! 4×6 colour-coded brick grid (`+1.0`/brick, `-1.0` miss termination, `+5.0` clear termination).
//!
//! Zero `libm` calls: uses only IEEE basic ops.

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::boxes::{FrameBox, env_entity_classes, rect_to_frame_box};
use crate::world::env::{EnvConfig, Environment, fill_canvas_rect, rgb_f32};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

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

/// Interactive arcade brick-breaker environment with swept circle-vs-AABB collisions.
#[derive(Clone)]
pub struct BreakoutEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    last_events: u32,
    done: DoneFlag,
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
    bg_cache: std::sync::Arc<Canvas>,
}

impl BreakoutEnv {
    /// Creates a new `breakout` environment (default: 3-way discrete action space).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let [w, h] = cfg.resolution;
        let mut env = BreakoutEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            paddle_x: w as f32 * 0.5,
            paddle_y: h as f32 * 0.88,
            paddle_hw: w as f32 * 0.11,
            paddle_hh: (h as f32 * 0.025).max(2.0),
            paddle_vx: 0.0,
            ball_x: w as f32 * 0.5,
            ball_y: h as f32 * 0.65,
            ball_vx: 0.0,
            ball_vy: 0.0,
            ball_r: (w.min(h) as f32 * 0.032).max(2.0),
            ball_speed: (w.min(h) as f32 * 0.042).max(1.5),
            bricks: Vec::new(),
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn wall_margin(&self) -> f32 {
        (self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32 * 0.035).max(2.0)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        for y in 0..h {
            let t = y as f32 / h.max(1) as f32;
            let row_col = [0.06 + 0.02 * t, 0.07 + 0.03 * t, 0.12 + 0.04 * t];
            for x in 0..w {
                c.px[y * w + x] = row_col;
            }
        }
        let m = self.wall_margin().round() as usize;
        let rail = [0.24, 0.29, 0.38];
        fill_canvas_rect(&mut c, 0, 0, w, m, rail);
        fill_canvas_rect(&mut c, 0, 0, m, h, rail);
        fill_canvas_rect(&mut c, w.saturating_sub(m), 0, w, h, rail);
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn parse_paddle_cmd(&self, action: &Action) -> f32 {
        match action {
            Action::Discrete(a) => match a {
                1 => -1.0,
                2 => 1.0,
                _ => 0.0,
            },
            Action::Continuous(v) => v.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0),
        }
    }
}

fn circle_aabb_hit(cx: f32, cy: f32, r: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> Option<(f32, f32)> {
    let qx = cx.clamp(x0, x1);
    let qy = cy.clamp(y0, y1);
    let (dx, dy) = (cx - qx, cy - qy);
    let d2 = dx * dx + dy * dy;
    if d2 > r * r {
        return None;
    }
    // Determine dominant separation normal.
    if d2 > 1e-6 {
        let d = d2.sqrt();
        Some((dx / d, dy / d))
    } else {
        let dl = (cx - x0).abs();
        let dr = (x1 - cx).abs();
        let dt = (cy - y0).abs();
        let db = (y1 - cy).abs();
        let m = dl.min(dr).min(dt).min(db);
        if m == dl {
            Some((-1.0, 0.0))
        } else if m == dr {
            Some((1.0, 0.0))
        } else if m == dt {
            Some((0.0, -1.0))
        } else {
            Some((0.0, 1.0))
        }
    }
}

fn rect_prim(x0: f32, y0: f32, x1: f32, y1: f32) -> Prim {
    Prim::Poly(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

impl Environment for BreakoutEnv {
    fn name(&self) -> &'static str {
        "breakout"
    }

    fn resolution(&self) -> [u32; 2] {
        self.cfg.resolution
    }

    fn fps(&self) -> f32 {
        self.cfg.fps
    }

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            ActionSpace::Continuous {
                dim: 1,
                names: vec!["paddle_vel".into()],
                low: vec![-1.0],
                high: vec![1.0],
            }
        } else {
            ActionSpace::Discrete { names: vec!["stay".into(), "left".into(), "right".into()] }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0xB8EA_0001]);
        self.step_count = 0;
        self.score = 0.0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;

        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let m = self.wall_margin();
        self.paddle_hw = (w * 0.115).max(5.0);
        self.paddle_hh = (h * 0.025).max(2.0);
        self.paddle_x = w * 0.5 + self.rng.uniform(-w * 0.12, w * 0.12);
        self.paddle_y = h * 0.88;
        self.paddle_vx = 0.0;

        self.ball_r = (w.min(h) * 0.032).max(2.0);
        self.ball_speed = (w.min(h) * 0.044).max(1.5);
        self.ball_x = self.paddle_x;
        self.ball_y = self.paddle_y - self.paddle_hh - self.ball_r - 2.0;
        let vx_frac = if self.rng.chance(0.5) { 1.0 } else { -1.0 } * self.rng.uniform(0.35, 0.7);
        let vy_frac = -(1.0 - vx_frac * vx_frac).sqrt();
        self.ball_vx = vx_frac * self.ball_speed;
        self.ball_vy = vy_frac * self.ball_speed;

        // 4x6 brick grid.
        self.bricks.clear();
        let grid_left = m + w * 0.04;
        let grid_right = w - m - w * 0.04;
        let grid_top = m + h * 0.08;
        let grid_bot = h * 0.40;
        let gap_x = (w * 0.015).max(1.5);
        let gap_y = (h * 0.018).max(1.5);
        let cell_w = (grid_right - grid_left - gap_x * (BRICK_COLS as f32 - 1.0)) / BRICK_COLS as f32;
        let cell_h = (grid_bot - grid_top - gap_y * (BRICK_ROWS as f32 - 1.0)) / BRICK_ROWS as f32;
        let mut id = 10u32;
        for row in 0..BRICK_ROWS {
            for col in 0..BRICK_COLS {
                let x0 = grid_left + col as f32 * (cell_w + gap_x);
                let y0 = grid_top + row as f32 * (cell_h + gap_y);
                self.bricks.push(Brick {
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

        self.build_bg_cache();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let m = self.wall_margin();
        let cmd = self.parse_paddle_cmd(action);
        let paddle_speed = w * 0.065;
        let prev_px = self.paddle_x;
        self.paddle_x =
            (self.paddle_x + cmd * paddle_speed).clamp(m + self.paddle_hw, w - m - self.paddle_hw);
        self.paddle_vx = self.paddle_x - prev_px;

        let mut events = event::NONE;
        let mut reward = 0.0f32;
        let mut done = DoneFlag::Running;

        // 4 substeps per step for swept circle-vs-AABB collision without tunneling.
        const SUBSTEPS: usize = 4;
        let dt = 1.0 / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.ball_x += self.ball_vx * dt;
            self.ball_y += self.ball_vy * dt;

            // Left / right / top wall bounce.
            if self.ball_x - self.ball_r < m {
                self.ball_x = m + self.ball_r;
                self.ball_vx = self.ball_vx.abs();
                events |= event::WALL_BOUNCE;
            } else if self.ball_x + self.ball_r > w - m {
                self.ball_x = w - m - self.ball_r;
                self.ball_vx = -self.ball_vx.abs();
                events |= event::WALL_BOUNCE;
            }
            if self.ball_y - self.ball_r < m {
                self.ball_y = m + self.ball_r;
                self.ball_vy = self.ball_vy.abs();
                events |= event::WALL_BOUNCE;
            }

            // Paddle bounce.
            if self.ball_vy > 0.0
                && circle_aabb_hit(
                    self.ball_x,
                    self.ball_y,
                    self.ball_r,
                    self.paddle_x - self.paddle_hw,
                    self.paddle_y - self.paddle_hh,
                    self.paddle_x + self.paddle_hw,
                    self.paddle_y + self.paddle_hh,
                )
                .is_some()
            {
                let rel = ((self.ball_x - self.paddle_x) / self.paddle_hw).clamp(-0.95, 0.95);
                let vx_dir = rel * 0.82;
                let vy_dir = -(1.0 - vx_dir * vx_dir).max(0.1).sqrt();
                self.ball_vx = vx_dir * self.ball_speed;
                self.ball_vy = vy_dir * self.ball_speed;
                self.ball_y = self.paddle_y - self.paddle_hh - self.ball_r - 0.1;
                events |= event::COLLISION;
            }

            // Brick collisions (break at most one brick per substep).
            for brick in &mut self.bricks {
                if !brick.active {
                    continue;
                }
                if let Some((nx, ny)) = circle_aabb_hit(
                    self.ball_x,
                    self.ball_y,
                    self.ball_r,
                    brick.x0,
                    brick.y0,
                    brick.x1,
                    brick.y1,
                ) {
                    brick.active = false;
                    if nx.abs() >= ny.abs() {
                        self.ball_vx = if nx < 0.0 { -self.ball_vx.abs() } else { self.ball_vx.abs() };
                    } else {
                        self.ball_vy = if ny < 0.0 { -self.ball_vy.abs() } else { self.ball_vy.abs() };
                    }
                    reward += 1.0;
                    self.score += 1.0;
                    events |= event::BRICK_BREAK;
                    break;
                }
            }

            // Check miss (exited bottom).
            if self.ball_y - self.ball_r > h {
                reward -= 1.0;
                self.score -= 1.0;
                events |= event::MISS;
                done = DoneFlag::Terminated;
                break;
            }

            // Check all bricks cleared.
            if self.bricks.iter().all(|b| !b.active) {
                reward += 5.0;
                self.score += 5.0;
                events |= event::GOAL;
                done = DoneFlag::Terminated;
                break;
            }
        }

        if done == DoneFlag::Running && self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }
        self.last_events = events;
        self.done = done;
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        let mut canvas = Canvas::new(0, 0);
        canvas.copy_from(&self.bg_cache);

        // Active bricks.
        for b in &self.bricks {
            if !b.active {
                continue;
            }
            canvas.draw(
                &[rect_prim(b.x0, b.y0, b.x1, b.y1)],
                &Paint { color: rgb_f32(b.color), shade: 0.06, shadow: ([0.8, 0.8], 0.15), rim: 0.06 },
            );
        }

        // Paddle.
        canvas.draw(
            &[rect_prim(
                self.paddle_x - self.paddle_hw,
                self.paddle_y - self.paddle_hh,
                self.paddle_x + self.paddle_hw,
                self.paddle_y + self.paddle_hh,
            )],
            &Paint { color: rgb_f32(PADDLE_RGB), shade: 0.06, shadow: ([0.8, 1.0], 0.18), rim: 0.06 },
        );

        // Ball.
        canvas.draw(
            &[Prim::Disc { c: [self.ball_x, self.ball_y], r: self.ball_r }],
            &Paint { color: rgb_f32(BALL_RGB), shade: 0.04, shadow: ([0.8, 0.8], 0.18), rim: 0.04 },
        );

        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let mut entities = Vec::with_capacity(2 + self.bricks.len());
        entities.push(EntityState {
            id: 0,
            kind: "paddle".into(),
            x: self.paddle_x,
            y: self.paddle_y,
            vx: self.paddle_vx,
            vy: 0.0,
            radius: self.paddle_hw,
            color_rgb: PADDLE_RGB,
            active: true,
        });
        entities.push(EntityState {
            id: 1,
            kind: "ball".into(),
            x: self.ball_x,
            y: self.ball_y,
            vx: self.ball_vx,
            vy: self.ball_vy,
            radius: self.ball_r,
            color_rgb: BALL_RGB,
            active: self.ball_y - self.ball_r <= self.cfg.resolution[1] as f32,
        });
        for b in &self.bricks {
            entities.push(EntityState {
                id: b.id,
                kind: "brick".into(),
                x: (b.x0 + b.x1) * 0.5,
                y: (b.y0 + b.y1) * 0.5,
                vx: 0.0,
                vy: 0.0,
                radius: ((b.x1 - b.x0) * 0.5).min((b.y1 - b.y0) * 0.5),
                color_rgb: b.color,
                active: b.active,
            });
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let res = self.cfg.resolution;
        let classes = env_entity_classes(self.name()).unwrap_or(&[]);
        let class_id = |name: &str| classes.iter().position(|&c| c == name).map(|i| i as u32);
        let mut boxes = Vec::with_capacity(2 + self.bricks.len());

        if let Some(cid) = class_id("paddle")
            && let Some(fb) = rect_to_frame_box(
                cid,
                self.paddle_x - self.paddle_hw,
                self.paddle_y - self.paddle_hh,
                self.paddle_x + self.paddle_hw,
                self.paddle_y + self.paddle_hh,
                res,
            )
        {
            boxes.push(fb);
        }
        if let Some(cid) = class_id("ball")
            && self.ball_y - self.ball_r <= res[1] as f32
            && let Some(fb) = rect_to_frame_box(
                cid,
                self.ball_x - self.ball_r,
                self.ball_y - self.ball_r,
                self.ball_x + self.ball_r,
                self.ball_y + self.ball_r,
                res,
            )
        {
            boxes.push(fb);
        }
        if let Some(cid) = class_id("brick") {
            for b in &self.bricks {
                if !b.active {
                    continue;
                }
                if let Some(fb) = rect_to_frame_box(cid, b.x0, b.y0, b.x1, b.y1, res) {
                    boxes.push(fb);
                }
            }
        }
        boxes
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

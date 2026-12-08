//! `pong` synthetic arcade environment: cyan player paddle (left) vs magenta AI opponent paddle (right),
//! bouncing bright-yellow ball with spin/angle physics, dashed center divider, and score HUD bar.
//!
//! Rewards: `+1.0` player rally hit, `+2.0` opponent miss (score + re-serve), `-2.0` player miss
//! ([`DoneFlag::Terminated`]). Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`).

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::boxes::{FrameBox, env_entity_classes, rect_to_frame_box};
use crate::world::env::{EnvConfig, Environment, entity_paint, fill_canvas_rect, rect_prim};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

const PLAYER_RGB: [u8; 3] = [30, 225, 245];
const OPPONENT_RGB: [u8; 3] = [235, 65, 195];
const BALL_RGB: [u8; 3] = [250, 235, 65];
const HUD_PLAYER_PIP: [f32; 3] = [0.68, 0.82, 0.90];
const HUD_AI_PIP: [f32; 3] = [0.84, 0.72, 0.88];

/// Interactive 2D arcade Pong environment (player left vs deterministic AI opponent right).
#[derive(Clone)]
pub struct PongEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    ai_points: u32,
    last_events: u32,
    done: DoneFlag,
    player_x: f32,
    player_y: f32,
    player_vy: f32,
    ai_x: f32,
    ai_y: f32,
    ai_vy: f32,
    paddle_hw: f32,
    paddle_hh: f32,
    ball_x: f32,
    ball_y: f32,
    ball_vx: f32,
    ball_vy: f32,
    ball_r: f32,
    base_ball_speed: f32,
    ball_speed: f32,
    bg_cache: std::sync::Arc<Canvas>,
}

impl PongEnv {
    /// Creates a new `pong` environment (default: 3-way discrete action space `["noop", "up", "down"]`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let [w, h] = cfg.resolution;
        let mut env = PongEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            ai_points: 0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            player_x: 0.0,
            player_y: 0.0,
            player_vy: 0.0,
            ai_x: 0.0,
            ai_y: 0.0,
            ai_vy: 0.0,
            paddle_hw: 2.0,
            paddle_hh: 5.0,
            ball_x: 0.0,
            ball_y: 0.0,
            ball_vx: 0.0,
            ball_vy: 0.0,
            ball_r: 2.0,
            base_ball_speed: 2.0,
            ball_speed: 2.0,
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn wall_margin(&self) -> f32 {
        (self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32 * 0.035).max(2.0)
    }

    fn play_y_bounds(&self) -> (f32, f32) {
        let h = self.cfg.resolution[1] as f32;
        let m = self.wall_margin();
        let top = (h * 0.11).max(m + 4.0);
        (top, (h - m).max(top + 8.0))
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        for y in 0..h {
            let t = y as f32 / h.max(1) as f32;
            c.px[y * w..(y + 1) * w].fill([0.05 + 0.02 * t, 0.07 + 0.02 * t, 0.12 + 0.03 * t]);
        }
        let (top_f, bot_f) = self.play_y_bounds();
        let (top, bot) = (top_f.round() as usize, bot_f.round() as usize);
        let m = self.wall_margin().round().max(1.0) as usize;
        let rail = [0.24, 0.29, 0.39];

        fill_canvas_rect(&mut c, 0, 0, w, top, [0.04, 0.05, 0.09]);
        fill_canvas_rect(&mut c, 0, top.saturating_sub(m.min(2)), w, top, rail);
        fill_canvas_rect(&mut c, 0, bot, w, h, rail);

        // Center dashed vertical divider.
        let (cx, dash_w, dash_h) = (w / 2, (w / 64).max(1), (h / 18).max(2));
        let mut y = top + dash_h / 2;
        while y < bot {
            let x0 = cx.saturating_sub(dash_w / 2);
            let x1 = (cx + dash_w.div_ceil(2)).min(w);
            fill_canvas_rect(&mut c, x0, y, x1, (y + dash_h).min(bot), [0.22, 0.27, 0.36]);
            y += dash_h * 2;
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn serve_ball(&mut self) {
        let w = self.cfg.resolution[0] as f32;
        let (top, bot) = self.play_y_bounds();
        self.ball_speed = self.base_ball_speed;
        self.ball_x = w * 0.5;
        self.ball_y = top + (bot - top) * (0.5 + self.rng.uniform(-0.18, 0.18));
        let vy_frac = if self.rng.chance(0.5) { 1.0 } else { -1.0 } * self.rng.uniform(0.24, 0.58);
        let vx_frac = -(1.0 - vy_frac * vy_frac).sqrt();
        self.ball_vx = vx_frac * self.ball_speed;
        self.ball_vy = vy_frac * self.ball_speed;
    }

    fn parse_paddle_cmd(&self, action: &Action) -> f32 {
        match action {
            Action::Discrete(1) => -1.0,
            Action::Discrete(2) => 1.0,
            Action::Discrete(_) => 0.0,
            Action::Continuous(v) => {
                v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0)
            }
        }
    }
}

fn circle_aabb_hit(cx: f32, cy: f32, r: f32, px: f32, py: f32, hw: f32, hh: f32) -> bool {
    let dx = cx - cx.clamp(px - hw, px + hw);
    let dy = cy - cy.clamp(py - hh, py + hh);
    dx * dx + dy * dy <= r * r
}

impl Environment for PongEnv {
    fn name(&self) -> &'static str {
        "pong"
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
            ActionSpace::Discrete { names: vec!["noop".into(), "up".into(), "down".into()] }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0x90A6_0001]);
        self.step_count = 0;
        self.score = 0.0;
        self.ai_points = 0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;

        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let (top, bot) = self.play_y_bounds();
        let play_h = bot - top;

        self.paddle_hw = (w * 0.024).max(1.6);
        self.paddle_hh = (play_h * 0.135).max(4.5);
        self.player_x = (w * 0.08 + self.paddle_hw).min(w * 0.18);
        self.ai_x = (w * 0.92 - self.paddle_hw).max(w * 0.82);

        let (min_y, max_y) = (top + self.paddle_hh, (bot - self.paddle_hh).max(top + self.paddle_hh));
        let mid_y = (min_y + max_y) * 0.5;
        self.player_y = (mid_y + self.rng.uniform(-play_h * 0.12, play_h * 0.12)).clamp(min_y, max_y);
        self.ai_y = (mid_y + self.rng.uniform(-play_h * 0.12, play_h * 0.12)).clamp(min_y, max_y);
        self.player_vy = 0.0;
        self.ai_vy = 0.0;

        self.ball_r = (w.min(h) * 0.032).max(2.0);
        self.base_ball_speed = (w.min(h) * 0.046).max(1.6);
        self.serve_ball();
        self.build_bg_cache();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        let w = self.cfg.resolution[0] as f32;
        let (top, bot) = self.play_y_bounds();
        let play_h = bot - top;
        let (min_y, max_y) = (top + self.paddle_hh, (bot - self.paddle_hh).max(top + self.paddle_hh));

        let player_speed = play_h * 0.072;
        let prev_py = self.player_y;
        self.player_y = (self.player_y + self.parse_paddle_cmd(action) * player_speed).clamp(min_y, max_y);
        self.player_vy = self.player_y - prev_py;

        // Deterministic AI opponent paddle with capped speed and gentle tracking error.
        let ai_speed = play_h * 0.048;
        let ai_target = if self.ball_vx > 0.0 {
            self.ball_y + ((self.step_count % 16) as f32 - 7.5) * (self.paddle_hh * 0.04)
        } else {
            (min_y + max_y) * 0.5
        };
        let prev_ay = self.ai_y;
        self.ai_y = (self.ai_y + (ai_target - self.ai_y).clamp(-ai_speed, ai_speed)).clamp(min_y, max_y);
        self.ai_vy = self.ai_y - prev_ay;

        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);
        let max_ball_speed = self.base_ball_speed * 1.45;

        const SUBSTEPS: usize = 4;
        let dt = 1.0 / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.ball_x += self.ball_vx * dt;
            self.ball_y += self.ball_vy * dt;

            if self.ball_y - self.ball_r < top {
                self.ball_y = top + self.ball_r;
                self.ball_vy = self.ball_vy.abs();
                events |= event::WALL_BOUNCE;
            } else if self.ball_y + self.ball_r > bot {
                self.ball_y = bot - self.ball_r;
                self.ball_vy = -self.ball_vy.abs();
                events |= event::WALL_BOUNCE;
            }

            // Player (left) paddle hit with angle + spin.
            if self.ball_vx < 0.0
                && circle_aabb_hit(
                    self.ball_x,
                    self.ball_y,
                    self.ball_r,
                    self.player_x,
                    self.player_y,
                    self.paddle_hw,
                    self.paddle_hh,
                )
            {
                let rel = ((self.ball_y - self.player_y) / self.paddle_hh).clamp(-0.95, 0.95);
                let spin = (self.player_vy / player_speed.max(1e-3)).clamp(-1.0, 1.0) * 0.22;
                let vy_dir = (rel * 0.72 + spin).clamp(-0.84, 0.84);
                let vx_dir = (1.0 - vy_dir * vy_dir).max(0.1).sqrt();
                self.ball_speed = (self.ball_speed * 1.04).min(max_ball_speed);
                self.ball_vx = vx_dir * self.ball_speed;
                self.ball_vy = vy_dir * self.ball_speed;
                self.ball_x = self.player_x + self.paddle_hw + self.ball_r + 0.1;
                reward += 1.0;
                self.score += 1.0;
                events |= event::COLLISION;
            }

            // AI opponent (right) paddle hit.
            if self.ball_vx > 0.0
                && circle_aabb_hit(
                    self.ball_x,
                    self.ball_y,
                    self.ball_r,
                    self.ai_x,
                    self.ai_y,
                    self.paddle_hw,
                    self.paddle_hh,
                )
            {
                let rel = ((self.ball_y - self.ai_y) / self.paddle_hh).clamp(-0.95, 0.95);
                let spin = (self.ai_vy / ai_speed.max(1e-3)).clamp(-1.0, 1.0) * 0.16;
                let vy_dir = (rel * 0.70 + spin).clamp(-0.82, 0.82);
                let vx_dir = -(1.0 - vy_dir * vy_dir).max(0.1).sqrt();
                self.ball_speed = (self.ball_speed * 1.03).min(max_ball_speed);
                self.ball_vx = vx_dir * self.ball_speed;
                self.ball_vy = vy_dir * self.ball_speed;
                self.ball_x = self.ai_x - self.paddle_hw - self.ball_r - 0.1;
                events |= event::COLLISION;
            }

            if self.ball_x + self.ball_r < 0.0 {
                reward -= 2.0;
                self.score -= 2.0;
                self.ai_points += 1;
                events |= event::MISS;
                done = DoneFlag::Terminated;
                break;
            }
            if self.ball_x - self.ball_r > w {
                reward += 2.0;
                self.score += 2.0;
                events |= event::GOAL;
                self.serve_ball();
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

        let w = self.cfg.resolution[0] as usize;
        let hud_h = self.play_y_bounds().0.round() as usize;
        let bar_h = (hud_h / 3).max(2);
        let bar_y0 = hud_h.saturating_sub(bar_h) / 2;
        let pad_x = (w / 14).max(2);
        let half_w = (w / 2).saturating_sub(pad_x + 2);
        if half_w >= 2 {
            fill_canvas_rect(&mut canvas, pad_x, bar_y0, pad_x + half_w, bar_y0 + bar_h, [0.14, 0.17, 0.24]);
            let p_fill = (half_w as f32 * (self.score.max(0.0) / 10.0).clamp(0.0, 1.0)).round() as usize;
            if p_fill > 0 {
                fill_canvas_rect(&mut canvas, pad_x, bar_y0, pad_x + p_fill, bar_y0 + bar_h, HUD_PLAYER_PIP);
            }
            let rx0 = w / 2 + 2;
            fill_canvas_rect(&mut canvas, rx0, bar_y0, rx0 + half_w, bar_y0 + bar_h, [0.14, 0.17, 0.24]);
            let a_fill = (half_w as f32 * (self.ai_points as f32 / 5.0).clamp(0.0, 1.0)).round() as usize;
            if a_fill > 0 {
                let ax0 = rx0 + half_w.saturating_sub(a_fill);
                fill_canvas_rect(&mut canvas, ax0, bar_y0, rx0 + half_w, bar_y0 + bar_h, HUD_AI_PIP);
            }
        }

        let (hw, hh) = (self.paddle_hw, self.paddle_hh);
        canvas.draw(
            &[rect_prim(self.player_x - hw, self.player_y - hh, self.player_x + hw, self.player_y + hh)],
            &entity_paint(PLAYER_RGB, 0.05),
        );
        canvas.draw(
            &[rect_prim(self.ai_x - hw, self.ai_y - hh, self.ai_x + hw, self.ai_y + hh)],
            &entity_paint(OPPONENT_RGB, 0.05),
        );
        canvas.draw(
            &[Prim::Disc { c: [self.ball_x, self.ball_y], r: self.ball_r }],
            &entity_paint(BALL_RGB, 0.04),
        );
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let ball_vis =
            self.ball_x + self.ball_r >= 0.0 && self.ball_x - self.ball_r <= self.cfg.resolution[0] as f32;
        let entities = vec![
            EntityState {
                id: 0,
                kind: "paddle".into(),
                x: self.player_x,
                y: self.player_y,
                vx: 0.0,
                vy: self.player_vy,
                radius: self.paddle_hh,
                color_rgb: PLAYER_RGB,
                active: true,
            },
            EntityState {
                id: 1,
                kind: "opponent".into(),
                x: self.ai_x,
                y: self.ai_y,
                vx: 0.0,
                vy: self.ai_vy,
                radius: self.paddle_hh,
                color_rgb: OPPONENT_RGB,
                active: true,
            },
            EntityState {
                id: 2,
                kind: "ball".into(),
                x: self.ball_x,
                y: self.ball_y,
                vx: self.ball_vx,
                vy: self.ball_vy,
                radius: self.ball_r,
                color_rgb: BALL_RGB,
                active: ball_vis,
            },
        ];
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let res = self.cfg.resolution;
        let classes = env_entity_classes(self.name()).unwrap_or(&[]);
        let class_id = |name: &str| classes.iter().position(|&c| c == name).map(|i| i as u32);
        let mut boxes = Vec::with_capacity(3);
        let (hw, hh) = (self.paddle_hw, self.paddle_hh);

        if let Some(cid) = class_id("paddle")
            && let Some(fb) = rect_to_frame_box(
                cid,
                self.player_x - hw,
                self.player_y - hh,
                self.player_x + hw,
                self.player_y + hh,
                res,
            )
        {
            boxes.push(fb);
        }
        if let Some(cid) = class_id("opponent")
            && let Some(fb) =
                rect_to_frame_box(cid, self.ai_x - hw, self.ai_y - hh, self.ai_x + hw, self.ai_y + hh, res)
        {
            boxes.push(fb);
        }
        let ball_vis = self.ball_x + self.ball_r >= 0.0 && self.ball_x - self.ball_r <= res[0] as f32;
        if ball_vis
            && let Some(cid) = class_id("ball")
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
        boxes
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

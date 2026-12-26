//! `pong` synthetic arcade environment: cyan player paddle (left) vs magenta AI opponent paddle (right),
//! bouncing bright-yellow ball with spin/angle physics, dashed center divider, and score HUD bar.
//!
//! Rewards: `+1.0` player rally hit, `+2.0` opponent miss (score + re-serve), `-2.0` player miss
//! ([`DoneFlag::Terminated`]). Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`).

use crate::image::Image;
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::boxes::{FrameBox, env_entity_classes};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, circle_aabb_hit_normal, clone_bg, continuous_space, discrete_space,
    draw_hud_bar, empty_bg, entity, entity_paint, fill_canvas_rect, impl_env_common, parse_1d_paddle,
    push_box, rect_centered, rect_prim, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};

const PLAYER_RGB: [u8; 3] = [30, 225, 245];
const OPPONENT_RGB: [u8; 3] = [235, 65, 195];
const BALL_RGB: [u8; 3] = [250, 235, 65];
const HUD_PLAYER_PIP: [f32; 3] = [0.68, 0.82, 0.90];
const HUD_AI_PIP: [f32; 3] = [0.84, 0.72, 0.88];

#[derive(Clone, Default)]
struct PongState {
    ai_points: u32,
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
}

/// Interactive 2D arcade Pong environment (player left vs deterministic AI opponent right).
#[derive(Clone)]
pub struct PongEnv {
    base: EnvBase,
    continuous: bool,
    s: PongState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl PongEnv {
    /// Creates a new `pong` environment (default: 3-way discrete action space `["noop", "up", "down"]`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env =
            PongEnv { base: EnvBase::new(cfg), continuous, s: PongState::default(), bg_cache: empty_bg() };
        env.reset(0);
        env
    }

    fn wall_margin(&self) -> f32 {
        (self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32 * 0.035).max(2.0)
    }

    fn play_y_bounds(&self) -> (f32, f32) {
        let h = self.base.cfg.resolution[1] as f32;
        let m = self.wall_margin();
        let top = (h * 0.11).max(m + 4.0);
        (top, (h - m).max(top + 8.0))
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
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

        let (cx, dash_w, dash_h) = (w / 2, (w / 64).max(1), (h / 18).max(2));
        let mut y = top + dash_h / 2;
        while y < bot {
            fill_canvas_rect(
                &mut c,
                cx.saturating_sub(dash_w / 2),
                y,
                (cx + dash_w.div_ceil(2)).min(w),
                (y + dash_h).min(bot),
                [0.22, 0.27, 0.36],
            );
            y += dash_h * 2;
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn serve_ball(&mut self) {
        let w = self.base.cfg.resolution[0] as f32;
        let (top, bot) = self.play_y_bounds();
        let s = &mut self.s;
        s.ball_speed = s.base_ball_speed;
        s.ball_x = w * 0.5;
        s.ball_y = top + (bot - top) * (0.5 + self.base.rng.uniform(-0.18, 0.18));
        let vy_frac = if self.base.rng.chance(0.5) { 1.0 } else { -1.0 } * self.base.rng.uniform(0.24, 0.58);
        let vx_frac = -(1.0 - vy_frac * vy_frac).sqrt();
        (s.ball_vx, s.ball_vy) = (vx_frac * s.ball_speed, vy_frac * s.ball_speed);
    }
}

impl Environment for PongEnv {
    impl_env_common!("pong");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["paddle_vel"], &[-1.0], &[1.0])
        } else {
            discrete_space(&["noop", "up", "down"])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0x90A6_0001);
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let (top, bot) = self.play_y_bounds();
        let play_h = bot - top;
        let (paddle_hw, paddle_hh) = ((w * 0.024).max(1.6), (play_h * 0.135).max(4.5));
        let (min_y, max_y) = (top + paddle_hh, (bot - paddle_hh).max(top + paddle_hh));
        let mid_y = (min_y + max_y) * 0.5;
        let player_y = (mid_y + self.base.rng.uniform(-play_h * 0.12, play_h * 0.12)).clamp(min_y, max_y);
        let ai_y = (mid_y + self.base.rng.uniform(-play_h * 0.12, play_h * 0.12)).clamp(min_y, max_y);
        self.s = PongState {
            paddle_hw,
            paddle_hh,
            player_x: (w * 0.08 + paddle_hw).min(w * 0.18),
            ai_x: (w * 0.92 - paddle_hw).max(w * 0.82),
            player_y,
            ai_y,
            ball_r: (w.min(h) * 0.032).max(2.0),
            base_ball_speed: (w.min(h) * 0.046).max(1.6),
            ..Default::default()
        };
        self.serve_ball();
        self.build_bg_cache();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        let w = self.base.cfg.resolution[0] as f32;
        let (top, bot) = self.play_y_bounds();
        let play_h = bot - top;
        let cmd = parse_1d_paddle(action, true);
        let step_count = self.base.step_count;
        let s = &mut self.s;
        let (min_y, max_y) = (top + s.paddle_hh, (bot - s.paddle_hh).max(top + s.paddle_hh));

        let (player_speed, prev_py) = (play_h * 0.072, s.player_y);
        s.player_y = (s.player_y + cmd * player_speed).clamp(min_y, max_y);
        s.player_vy = s.player_y - prev_py;

        let (ai_speed, prev_ay) = (play_h * 0.048, s.ai_y);
        let ai_target = if s.ball_vx > 0.0 {
            s.ball_y + ((step_count % 16) as f32 - 7.5) * (s.paddle_hh * 0.04)
        } else {
            (min_y + max_y) * 0.5
        };
        s.ai_y = (s.ai_y + (ai_target - s.ai_y).clamp(-ai_speed, ai_speed)).clamp(min_y, max_y);
        s.ai_vy = s.ai_y - prev_ay;

        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);
        let max_ball_speed = s.base_ball_speed * 1.45;
        let mut need_serve = false;

        const SUBSTEPS: usize = 4;
        let dt = 1.0 / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            s.ball_x += s.ball_vx * dt;
            s.ball_y += s.ball_vy * dt;

            if s.ball_y - s.ball_r < top {
                s.ball_y = top + s.ball_r;
                s.ball_vy = s.ball_vy.abs();
                events |= event::WALL_BOUNCE;
            } else if s.ball_y + s.ball_r > bot {
                s.ball_y = bot - s.ball_r;
                s.ball_vy = -s.ball_vy.abs();
                events |= event::WALL_BOUNCE;
            }

            let try_hit = |s: &mut PongState,
                           px: f32,
                           py: f32,
                           pvy: f32,
                           spd: f32,
                           sign: f32,
                           sp_k: f32,
                           rel_k: f32,
                           lim: f32,
                           boost: f32| {
                if s.ball_vx * sign < 0.0
                    && circle_aabb_hit_normal(
                        s.ball_x,
                        s.ball_y,
                        s.ball_r,
                        px - s.paddle_hw,
                        py - s.paddle_hh,
                        px + s.paddle_hw,
                        py + s.paddle_hh,
                    )
                    .is_some()
                {
                    let rel = ((s.ball_y - py) / s.paddle_hh).clamp(-0.95, 0.95);
                    let spin = (pvy / spd.max(1e-3)).clamp(-1.0, 1.0) * sp_k;
                    let vy_dir = (rel * rel_k + spin).clamp(-lim, lim);
                    let vx_dir = sign * (1.0 - vy_dir * vy_dir).max(0.1).sqrt();
                    s.ball_speed = (s.ball_speed * boost).min(max_ball_speed);
                    (s.ball_vx, s.ball_vy) = (vx_dir * s.ball_speed, vy_dir * s.ball_speed);
                    s.ball_x = px + sign * s.paddle_hw + sign * s.ball_r + sign * 0.1;
                    true
                } else {
                    false
                }
            };
            if try_hit(s, s.player_x, s.player_y, s.player_vy, player_speed, 1.0, 0.22, 0.72, 0.84, 1.04) {
                self.base.award(&mut reward, &mut events, 1.0, event::COLLISION);
            }
            if try_hit(s, s.ai_x, s.ai_y, s.ai_vy, ai_speed, -1.0, 0.16, 0.70, 0.82, 1.03) {
                events |= event::COLLISION;
            }

            if s.ball_x + s.ball_r < 0.0 {
                self.base.award(&mut reward, &mut events, -2.0, event::MISS);
                s.ai_points += 1;
                done = DoneFlag::Terminated;
                break;
            }
            if s.ball_x - s.ball_r > w {
                self.base.award(&mut reward, &mut events, 2.0, event::GOAL);
                need_serve = true;
                break;
            }
        }
        if need_serve {
            self.serve_ball();
        }

        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);

        let w = self.base.cfg.resolution[0] as usize;
        let hud_h = self.play_y_bounds().0.round() as usize;
        let bar_h = (hud_h / 3).max(2);
        let (bar_y0, pad_x) = (hud_h.saturating_sub(bar_h) / 2, (w / 14).max(2));
        let half_w = (w / 2).saturating_sub(pad_x + 2);
        if half_w >= 2 {
            draw_hud_bar(
                &mut canvas,
                [pad_x, bar_y0, half_w, bar_h],
                self.base.score.max(0.0) / 10.0,
                [0.14, 0.17, 0.24],
                HUD_PLAYER_PIP,
            );
            let rx0 = w / 2 + 2;
            fill_canvas_rect(&mut canvas, rx0, bar_y0, rx0 + half_w, bar_y0 + bar_h, [0.14, 0.17, 0.24]);
            let a_fill = (half_w as f32 * (s.ai_points as f32 / 5.0).clamp(0.0, 1.0)).round() as usize;
            if a_fill > 0 {
                fill_canvas_rect(
                    &mut canvas,
                    rx0 + half_w.saturating_sub(a_fill),
                    bar_y0,
                    rx0 + half_w,
                    bar_y0 + bar_h,
                    HUD_AI_PIP,
                );
            }
        }

        let (hw, hh) = (s.paddle_hw, s.paddle_hh);
        canvas.draw(
            &[rect_prim(s.player_x - hw, s.player_y - hh, s.player_x + hw, s.player_y + hh)],
            &entity_paint(PLAYER_RGB, 0.05),
        );
        canvas.draw(
            &[rect_prim(s.ai_x - hw, s.ai_y - hh, s.ai_x + hw, s.ai_y + hh)],
            &entity_paint(OPPONENT_RGB, 0.05),
        );
        canvas.draw(&[Prim::Disc { c: [s.ball_x, s.ball_y], r: s.ball_r }], &entity_paint(BALL_RGB, 0.04));
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let ball_vis =
            s.ball_x + s.ball_r >= 0.0 && s.ball_x - s.ball_r <= self.base.cfg.resolution[0] as f32;
        self.base.step_info(vec![
            entity(0, "paddle", [s.player_x, s.player_y], [0.0, s.player_vy], s.paddle_hh, PLAYER_RGB, true),
            entity(1, "opponent", [s.ai_x, s.ai_y], [0.0, s.ai_vy], s.paddle_hh, OPPONENT_RGB, true),
            entity(2, "ball", [s.ball_x, s.ball_y], [s.ball_vx, s.ball_vy], s.ball_r, BALL_RGB, ball_vis),
        ])
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let s = &self.s;
        let res = self.base.cfg.resolution;
        let classes = env_entity_classes(self.name()).unwrap_or(&[]);
        let (hw, hh, r) = (s.paddle_hw, s.paddle_hh, s.ball_r);
        let mut boxes = Vec::with_capacity(3);
        push_box(&mut boxes, classes, "paddle", rect_centered(s.player_x, s.player_y, hw, hh), res);
        push_box(&mut boxes, classes, "opponent", rect_centered(s.ai_x, s.ai_y, hw, hh), res);
        if s.ball_x + r >= 0.0 && s.ball_x - r <= res[0] as f32 {
            push_box(&mut boxes, classes, "ball", rect_centered(s.ball_x, s.ball_y, r, r), res);
        }
        boxes
    }
}

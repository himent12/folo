//! `shooter` synthetic arcade environment: top-down Space Shooter with a cyan starship,
//! descending waves of crimson/orange alien invaders, player laser bolts, enemy projectiles,
//! starfield background, and lives/score HUD.
//!
//! Discrete actions: `["noop", "left", "right", "fire", "left_fire", "right_fire"]`.
//! Rewards: `+1.0` destroying an alien, `+1.0` clearing a wave, `-0.5` non-fatal hit,
//! `-2.0` ship destroyed / alien breach ([`DoneFlag::Terminated`]). Zero `libm` calls.

use crate::image::Image;
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::boxes::{FrameBox, env_entity_classes};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, alloc_next_id, clamp_axis, clone_bg, discrete_space, dist2,
    draw_hud_bar, empty_bg, entity, entity_paint, fill_canvas_rect, flat_paint, impl_env_common, push_box,
    rect_centered, rect_prim, rgb_f32, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};

const PLAYER_RGB: [u8; 3] = [30, 225, 245];
const ENEMY_TOP_RGB: [u8; 3] = [235, 55, 75];
const ENEMY_BOT_RGB: [u8; 3] = [245, 145, 35];
const PLAYER_BOLT_RGB: [u8; 3] = [215, 245, 55];
const ENEMY_BOLT_RGB: [u8; 3] = [240, 65, 225];
const HUD_LIFE_RGB: [f32; 3] = [0.74, 0.80, 0.88];
const HUD_SCORE_RGB: [f32; 3] = [0.35, 0.56, 0.72];

const INITIAL_LIVES: u32 = 2;
const WAVE_ROWS: usize = 2;
const WAVE_COLS: usize = 4;

#[derive(Clone)]
struct Alien {
    id: u32,
    x: f32,
    y: f32,
    r: f32,
    color: [u8; 3],
    active: bool,
}

#[derive(Clone)]
struct Bullet {
    id: u32,
    x: f32,
    y: f32,
    vy: f32,
    r: f32,
}

#[derive(Clone, Default)]
struct ShooterState {
    lives: u32,
    wave: u32,
    player_x: f32,
    player_y: f32,
    player_vx: f32,
    player_r: f32,
    fire_cooldown: u32,
    enemy_dir: f32,
    enemy_speed: f32,
    last_enemy_vx: f32,
    last_enemy_vy: f32,
    enemy_fire_timer: u32,
    next_entity_id: u32,
    aliens: Vec<Alien>,
    player_bullets: Vec<Bullet>,
    enemy_bullets: Vec<Bullet>,
}

/// Interactive top-down Space Shooter arcade environment.
#[derive(Clone)]
pub struct ShooterEnv {
    base: EnvBase,
    s: ShooterState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl ShooterEnv {
    /// Creates a new `shooter` environment (discrete-only 6-way action space; `cfg.continuous` is ignored).
    pub fn new(cfg: EnvConfig) -> Self {
        let mut env =
            ShooterEnv { base: EnvBase::new(cfg), s: ShooterState::default(), bg_cache: empty_bg() };
        env.reset(0);
        env
    }

    fn hud_height(&self) -> f32 {
        (self.base.cfg.resolution[1] as f32 * 0.11).max(6.0)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        for y in 0..h {
            let t = y as f32 / h.max(1) as f32;
            c.px[y * w..(y + 1) * w].fill([0.02 + 0.02 * t, 0.03 + 0.02 * t, 0.07 + 0.03 * t]);
        }
        let hud_h = self.hud_height().round() as usize;
        fill_canvas_rect(&mut c, 0, 0, w, hud_h, [0.05, 0.06, 0.12]);
        fill_canvas_rect(&mut c, 0, hud_h.saturating_sub(1), w, hud_h, [0.18, 0.22, 0.34]);

        let n_stars = ((w * h) / 260).clamp(10, 80);
        for _ in 0..n_stars {
            let sx = self.base.rng.below(w);
            let sy = (hud_h + self.base.rng.below(h.saturating_sub(hud_h).max(1))).min(h - 1);
            let b = self.base.rng.uniform(0.24, 0.42);
            c.px[sy * w + sx] = [b * 0.85, b * 0.92, b * 1.10];
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn spawn_wave(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let alien_r = (w.min(h) * 0.044).max(2.2);
        let (left, right, top) = (w * 0.18, w * 0.82, self.hud_height() + h * 0.09);
        let (row_step, col_step) = ((h * 0.12).max(alien_r * 2.5), (right - left) / (WAVE_COLS as f32 - 1.0));

        let s = &mut self.s;
        s.aliens.clear();
        for row in 0..WAVE_ROWS {
            let color = if row == 0 { ENEMY_TOP_RGB } else { ENEMY_BOT_RGB };
            for col in 0..WAVE_COLS {
                let id = alloc_next_id(&mut s.next_entity_id, 10);
                s.aliens.push(Alien {
                    id,
                    x: left + col as f32 * col_step,
                    y: top + row as f32 * row_step,
                    r: alien_r,
                    color,
                    active: true,
                });
            }
        }
        s.enemy_dir = if self.base.rng.chance(0.5) { 1.0 } else { -1.0 };
        let boost = 1.0 + 0.14 * (s.wave.saturating_sub(1) as f32).min(4.0);
        s.enemy_speed = (w * 0.020 * boost).max(0.8);
        (s.last_enemy_vx, s.last_enemy_vy) = (0.0, 0.0);
    }

    fn parse_action(&self, action: &Action) -> (f32, bool) {
        const DISC: [(f32, bool); 6] =
            [(0.0, false), (-1.0, false), (1.0, false), (0.0, true), (-1.0, true), (1.0, true)];
        match action {
            Action::Discrete(a) => DISC.get(*a as usize).copied().unwrap_or(DISC[0]),
            Action::Continuous(v) => {
                (clamp_axis(v, 0), v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0) > 0.25)
            }
        }
    }
}

fn player_bolt_half_extents(r: f32) -> (f32, f32) {
    ((r * 0.65).max(1.0), (r * 1.65).max(2.0))
}

fn diamond_poly(cx: f32, cy: f32, rx: f32, ry: f32) -> Prim {
    Prim::Poly(vec![
        [cx, cy - ry],
        [cx + rx, cy - ry * 0.1],
        [cx + rx * 0.65, cy + ry],
        [cx - rx * 0.65, cy + ry],
        [cx - rx, cy - ry * 0.1],
    ])
}

impl Environment for ShooterEnv {
    impl_env_common!("shooter");

    fn action_space(&self) -> ActionSpace {
        discrete_space(&["noop", "left", "right", "fire", "left_fire", "right_fire"])
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0x5400_7E81);
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let player_x = w * 0.5 + self.base.rng.uniform(-w * 0.14, w * 0.14);
        let enemy_fire_timer = 4 + self.base.rng.below(4) as u32;
        self.s = ShooterState {
            lives: INITIAL_LIVES,
            wave: 1,
            player_x,
            player_y: h * 0.88,
            player_r: (w.min(h) * 0.052).max(2.6),
            enemy_fire_timer,
            next_entity_id: 10,
            ..Default::default()
        };
        self.build_bg_cache();
        self.spawn_wave();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let (hud, margin) = (self.hud_height(), (w * 0.04).max(2.0));
        let (mv, want_fire) = self.parse_action(action);
        let s = &mut self.s;
        let prev_px = s.player_x;
        let ship_speed = (w * 0.058).max(1.8);
        s.player_x = (s.player_x + mv * ship_speed).clamp(margin + s.player_r, w - margin - s.player_r);
        s.player_vx = s.player_x - prev_px;

        s.fire_cooldown = s.fire_cooldown.saturating_sub(1);
        if want_fire && s.fire_cooldown == 0 && s.player_bullets.len() < 4 {
            let r = (w.min(h) * 0.022).max(1.5);
            let id = alloc_next_id(&mut s.next_entity_id, 10);
            s.player_bullets.push(Bullet {
                id,
                x: s.player_x,
                y: s.player_y - s.player_r - r,
                vy: -(h * 0.088).max(2.5),
                r,
            });
            s.fire_cooldown = 3;
        }

        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        let mut kept_pb = Vec::with_capacity(s.player_bullets.len());
        for mut b in s.player_bullets.drain(..) {
            let prev_y = b.y;
            b.y += b.vy;
            let mut best_hit: Option<(usize, f32)> = None;
            for (i, a) in s.aliens.iter().enumerate() {
                if !a.active {
                    continue;
                }
                let hr = a.r + b.r * 1.15;
                let rem = hr * hr - (b.x - a.x) * (b.x - a.x);
                if rem < 0.0 {
                    continue;
                }
                let dy_span = rem.sqrt();
                if a.y + dy_span >= b.y && a.y - dy_span <= prev_y {
                    let hit_y = (a.y + dy_span).min(prev_y);
                    if best_hit.is_none_or(|(_, best_y)| hit_y > best_y) {
                        best_hit = Some((i, hit_y));
                    }
                }
            }
            if let Some((idx, _)) = best_hit {
                s.aliens[idx].active = false;
                self.base.award(&mut reward, &mut events, 1.0, event::BRICK_BREAK | event::COLLECT);
            } else if b.y + b.r >= hud {
                kept_pb.push(b);
            }
        }
        s.player_bullets = kept_pb;

        let hit_edge = s.aliens.iter().filter(|a| a.active).any(|a| {
            let nx = a.x + s.enemy_dir * s.enemy_speed;
            nx - a.r < margin || nx + a.r > w - margin
        });
        if hit_edge {
            s.enemy_dir = -s.enemy_dir;
            let descent = (h * 0.048).max(1.8);
            s.aliens.iter_mut().filter(|a| a.active).for_each(|a| a.y += descent);
            (s.last_enemy_vx, s.last_enemy_vy) = (0.0, descent);
            events |= event::WALL_BOUNCE;
        } else {
            let dx = s.enemy_dir * s.enemy_speed;
            s.aliens.iter_mut().filter(|a| a.active).for_each(|a| a.x += dx);
            (s.last_enemy_vx, s.last_enemy_vy) = (dx, 0.0);
        }

        if s.enemy_fire_timer > 0 {
            s.enemy_fire_timer -= 1;
        } else if s.enemy_bullets.len() < 4 {
            let active: Vec<usize> =
                s.aliens.iter().enumerate().filter(|(_, a)| a.active).map(|(i, _)| i).collect();
            if !active.is_empty() {
                let si = if self.base.rng.chance(0.55) {
                    *active
                        .iter()
                        .min_by(|&&i, &&j| {
                            (s.aliens[i].x - s.player_x).abs().total_cmp(&(s.aliens[j].x - s.player_x).abs())
                        })
                        .unwrap()
                } else {
                    active[self.base.rng.below(active.len())]
                };
                let (sx, sy, sr) = (s.aliens[si].x, s.aliens[si].y, s.aliens[si].r);
                let r = (w.min(h) * 0.024).max(1.5);
                let id = alloc_next_id(&mut s.next_entity_id, 10);
                s.enemy_bullets.push(Bullet { id, x: sx, y: sy + sr + r, vy: (h * 0.052).max(1.8), r });
                s.enemy_fire_timer = 7u32.saturating_sub(s.wave.min(3)) + self.base.rng.below(4) as u32;
            }
        }

        let mut kept_eb = Vec::with_capacity(s.enemy_bullets.len());
        for mut b in s.enemy_bullets.drain(..) {
            let prev_y = b.y;
            b.y += b.vy;
            let hr = s.player_r + b.r;
            let cy = s.player_y.clamp(prev_y, b.y);
            if done == DoneFlag::Running && dist2(b.x, cy, s.player_x, s.player_y) <= hr * hr {
                s.lives = s.lives.saturating_sub(1);
                let (pen, ev) = if s.lives == 0 {
                    done = DoneFlag::Terminated;
                    (-2.0, event::COLLISION | event::MISS)
                } else {
                    (-0.5, event::COLLISION)
                };
                self.base.award(&mut reward, &mut events, pen, ev);
            } else if b.y - b.r <= h {
                kept_eb.push(b);
            }
        }
        s.enemy_bullets = kept_eb;

        if done == DoneFlag::Running
            && s.aliens.iter().any(|a| a.active && a.y + a.r >= s.player_y - s.player_r)
        {
            s.lives = 0;
            self.base.award(&mut reward, &mut events, -2.0, event::MISS);
            done = DoneFlag::Terminated;
        }
        if done == DoneFlag::Running && s.aliens.iter().all(|a| !a.active) {
            self.base.award(&mut reward, &mut events, 1.0, event::GOAL);
            s.wave += 1;
            self.spawn_wave();
        }
        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);

        let w = self.base.cfg.resolution[0] as usize;
        let hud_h = self.hud_height().round() as usize;
        let (pip_h, pip_w, pad_x) = ((hud_h / 2).max(2), (w / 18).max(2), (w / 24).max(2));
        let pip_y0 = hud_h.saturating_sub(pip_h) / 2;
        for i in 0..s.lives as usize {
            let x0 = pad_x + i * (pip_w + 2);
            fill_canvas_rect(&mut canvas, x0, pip_y0, (x0 + pip_w).min(w), pip_y0 + pip_h, HUD_LIFE_RGB);
        }
        let (bar_x0, bar_w) = (w / 3, w.saturating_sub(w / 3 + pad_x));
        if bar_w >= 4 {
            draw_hud_bar(
                &mut canvas,
                [bar_x0, pip_y0, bar_w, pip_h],
                self.base.score.max(0.0) / 16.0,
                [0.12, 0.14, 0.22],
                HUD_SCORE_RGB,
            );
        }

        for a in s.aliens.iter().filter(|a| a.active) {
            canvas.draw(&[diamond_poly(a.x, a.y, a.r * 1.1, a.r * 0.9)], &entity_paint(a.color, 0.06));
        }
        let p_bolt_paint = flat_paint(rgb_f32(PLAYER_BOLT_RGB));
        for b in &s.player_bullets {
            let (hw, hh) = player_bolt_half_extents(b.r);
            canvas.draw(&[rect_prim(b.x - hw, b.y - hh, b.x + hw, b.y + hh)], &p_bolt_paint);
        }
        let e_bolt_paint = flat_paint(rgb_f32(ENEMY_BOLT_RGB));
        for b in &s.enemy_bullets {
            canvas.draw(&[Prim::Disc { c: [b.x, b.y], r: b.r }], &e_bolt_paint);
        }

        if s.lives > 0 {
            let r = s.player_r;
            let ship = Prim::Poly(vec![
                [s.player_x, s.player_y - r * 1.15],
                [s.player_x + r * 1.10, s.player_y + r * 0.85],
                [s.player_x, s.player_y + r * 0.45],
                [s.player_x - r * 1.10, s.player_y + r * 0.85],
            ]);
            canvas.draw(&[ship], &entity_paint(PLAYER_RGB, 0.05));
        }
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let mut entities =
            Vec::with_capacity(1 + s.aliens.len() + s.player_bullets.len() + s.enemy_bullets.len());
        entities.push(entity(
            0,
            "player",
            [s.player_x, s.player_y],
            [s.player_vx, 0.0],
            s.player_r,
            PLAYER_RGB,
            s.lives > 0,
        ));
        for a in &s.aliens {
            let vel = if a.active { [s.last_enemy_vx, s.last_enemy_vy] } else { [0.0, 0.0] };
            entities.push(entity(a.id, "enemy", [a.x, a.y], vel, a.r, a.color, a.active));
        }
        for b in &s.player_bullets {
            entities.push(entity(b.id, "player_bullet", [b.x, b.y], [0.0, b.vy], b.r, PLAYER_BOLT_RGB, true));
        }
        for b in &s.enemy_bullets {
            entities.push(entity(b.id, "enemy_bullet", [b.x, b.y], [0.0, b.vy], b.r, ENEMY_BOLT_RGB, true));
        }
        self.base.step_info(entities)
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let s = &self.s;
        let res = self.base.cfg.resolution;
        let classes = env_entity_classes(self.name()).unwrap_or(&[]);
        if res[0] == 0 || res[1] == 0 || classes.is_empty() {
            return Vec::new();
        }
        let mut boxes =
            Vec::with_capacity(1 + s.aliens.len() + s.player_bullets.len() + s.enemy_bullets.len());
        if s.lives > 0 {
            let r = s.player_r;
            push_box(
                &mut boxes,
                classes,
                "player",
                [s.player_x - r * 1.10, s.player_y - r * 1.15, s.player_x + r * 1.10, s.player_y + r * 0.85],
                res,
            );
        }
        for a in s.aliens.iter().filter(|a| a.active) {
            push_box(&mut boxes, classes, "enemy", rect_centered(a.x, a.y, a.r * 1.1, a.r * 0.9), res);
        }
        for b in &s.player_bullets {
            let (hw, hh) = player_bolt_half_extents(b.r);
            push_box(&mut boxes, classes, "player_bullet", rect_centered(b.x, b.y, hw, hh), res);
        }
        for b in &s.enemy_bullets {
            push_box(&mut boxes, classes, "enemy_bullet", rect_centered(b.x, b.y, b.r, b.r), res);
        }
        boxes
    }
}

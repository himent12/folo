//! `shooter` synthetic arcade environment: top-down Space Shooter with a cyan starship,
//! descending waves of crimson/orange alien invaders, player laser bolts, enemy projectiles,
//! starfield background, and lives/score HUD.
//!
//! Discrete actions: `["noop", "left", "right", "fire", "left_fire", "right_fire"]`.
//! Rewards: `+1.0` destroying an alien, `+1.0` clearing a wave, `-0.5` non-fatal hit,
//! `-2.0` ship destroyed / alien breach ([`DoneFlag::Terminated`]). Zero `libm` calls.

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::boxes::{FrameBox, env_entity_classes, rect_to_frame_box};
use crate::world::env::{
    EnvConfig, Environment, entity_paint, fill_canvas_rect, flat_paint, rect_prim, rgb_f32,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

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

/// Interactive top-down Space Shooter arcade environment.
#[derive(Clone)]
pub struct ShooterEnv {
    cfg: EnvConfig,
    rng: Rng,
    step_count: u32,
    score: f32,
    lives: u32,
    wave: u32,
    last_events: u32,
    done: DoneFlag,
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
    bg_cache: std::sync::Arc<Canvas>,
}

impl ShooterEnv {
    /// Creates a new `shooter` environment (discrete-only 6-way action space; `cfg.continuous` is ignored).
    pub fn new(cfg: EnvConfig) -> Self {
        let [w, h] = cfg.resolution;
        let mut env = ShooterEnv {
            cfg,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            lives: INITIAL_LIVES,
            wave: 1,
            last_events: event::NONE,
            done: DoneFlag::Running,
            player_x: 0.0,
            player_y: 0.0,
            player_vx: 0.0,
            player_r: 3.0,
            fire_cooldown: 0,
            enemy_dir: 1.0,
            enemy_speed: 1.0,
            last_enemy_vx: 0.0,
            last_enemy_vy: 0.0,
            enemy_fire_timer: 5,
            next_entity_id: 10,
            aliens: Vec::new(),
            player_bullets: Vec::new(),
            enemy_bullets: Vec::new(),
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn hud_height(&self) -> f32 {
        (self.cfg.resolution[1] as f32 * 0.11).max(6.0)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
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
            let sx = self.rng.below(w);
            let sy = (hud_h + self.rng.below(h.saturating_sub(hud_h).max(1))).min(h - 1);
            let b = self.rng.uniform(0.24, 0.42);
            c.px[sy * w + sx] = [b * 0.85, b * 0.92, b * 1.10];
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn spawn_wave(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let alien_r = (w.min(h) * 0.044).max(2.2);
        let (left, right, top) = (w * 0.18, w * 0.82, self.hud_height() + h * 0.09);
        let row_step = (h * 0.12).max(alien_r * 2.5);
        let col_step = (right - left) / (WAVE_COLS as f32 - 1.0);

        self.aliens.clear();
        for row in 0..WAVE_ROWS {
            let color = if row == 0 { ENEMY_TOP_RGB } else { ENEMY_BOT_RGB };
            for col in 0..WAVE_COLS {
                let id = self.alloc_entity_id();
                let (x, y) = (left + col as f32 * col_step, top + row as f32 * row_step);
                self.aliens.push(Alien { id, x, y, r: alien_r, color, active: true });
            }
        }
        self.enemy_dir = if self.rng.chance(0.5) { 1.0 } else { -1.0 };
        let boost = 1.0 + 0.14 * (self.wave.saturating_sub(1) as f32).min(4.0);
        self.enemy_speed = (w * 0.020 * boost).max(0.8);
        self.last_enemy_vx = 0.0;
        self.last_enemy_vy = 0.0;
    }

    fn alloc_entity_id(&mut self) -> u32 {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.checked_add(1).unwrap_or(10);
        id
    }

    fn parse_action(&self, action: &Action) -> (f32, bool) {
        match action {
            Action::Discrete(1) => (-1.0, false),
            Action::Discrete(2) => (1.0, false),
            Action::Discrete(3) => (0.0, true),
            Action::Discrete(4) => (-1.0, true),
            Action::Discrete(5) => (1.0, true),
            Action::Discrete(_) => (0.0, false),
            Action::Continuous(v) => {
                let mv = v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
                let fire = v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0) > 0.25;
                (mv, fire)
            }
        }
    }
}

fn dist2(x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let (dx, dy) = (x0 - x1, y0 - y1);
    dx * dx + dy * dy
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
    fn name(&self) -> &'static str {
        "shooter"
    }

    fn resolution(&self) -> [u32; 2] {
        self.cfg.resolution
    }

    fn fps(&self) -> f32 {
        self.cfg.fps
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete {
            names: vec![
                "noop".into(),
                "left".into(),
                "right".into(),
                "fire".into(),
                "left_fire".into(),
                "right_fire".into(),
            ],
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0x5400_7E81]);
        self.step_count = 0;
        self.score = 0.0;
        self.lives = INITIAL_LIVES;
        self.wave = 1;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;

        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        self.player_r = (w.min(h) * 0.052).max(2.6);
        self.player_x = w * 0.5 + self.rng.uniform(-w * 0.14, w * 0.14);
        self.player_y = h * 0.88;
        self.player_vx = 0.0;
        self.fire_cooldown = 0;
        self.enemy_fire_timer = 4 + self.rng.below(4) as u32;
        self.next_entity_id = 10;
        self.player_bullets.clear();
        self.enemy_bullets.clear();

        self.build_bg_cache();
        self.spawn_wave();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let (hud, margin) = (self.hud_height(), (w * 0.04).max(2.0));

        let (mv, want_fire) = self.parse_action(action);
        let prev_px = self.player_x;
        let ship_speed = (w * 0.058).max(1.8);
        self.player_x =
            (self.player_x + mv * ship_speed).clamp(margin + self.player_r, w - margin - self.player_r);
        self.player_vx = self.player_x - prev_px;

        self.fire_cooldown = self.fire_cooldown.saturating_sub(1);
        if want_fire && self.fire_cooldown == 0 && self.player_bullets.len() < 4 {
            let r = (w.min(h) * 0.022).max(1.5);
            let id = self.alloc_entity_id();
            let vy = -(h * 0.088).max(2.5);
            self.player_bullets.push(Bullet {
                id,
                x: self.player_x,
                y: self.player_y - self.player_r - r,
                vy,
                r,
            });
            self.fire_cooldown = 3;
        }

        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        // Move player bullets upward with swept vertical segment hit detection (first hit along flight).
        let mut kept_pb = Vec::with_capacity(self.player_bullets.len());
        for mut b in self.player_bullets.drain(..) {
            let prev_y = b.y;
            b.y += b.vy;
            let mut best_hit: Option<(usize, f32)> = None;
            for (i, a) in self.aliens.iter().enumerate() {
                if !a.active {
                    continue;
                }
                let hr = a.r + b.r * 1.15;
                let dx = b.x - a.x;
                let rem = hr * hr - dx * dx;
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
                self.aliens[idx].active = false;
                reward += 1.0;
                self.score += 1.0;
                events |= event::BRICK_BREAK | event::COLLECT;
            } else if b.y + b.r >= hud {
                kept_pb.push(b);
            }
        }
        self.player_bullets = kept_pb;

        // March alien wave left/right and descend on side wall hits.
        let hit_edge = self.aliens.iter().filter(|a| a.active).any(|a| {
            let nx = a.x + self.enemy_dir * self.enemy_speed;
            nx - a.r < margin || nx + a.r > w - margin
        });
        if hit_edge {
            self.enemy_dir = -self.enemy_dir;
            let descent = (h * 0.048).max(1.8);
            for a in self.aliens.iter_mut().filter(|a| a.active) {
                a.y += descent;
            }
            self.last_enemy_vx = 0.0;
            self.last_enemy_vy = descent;
            events |= event::WALL_BOUNCE;
        } else {
            let dx = self.enemy_dir * self.enemy_speed;
            for a in self.aliens.iter_mut().filter(|a| a.active) {
                a.x += dx;
            }
            self.last_enemy_vx = dx;
            self.last_enemy_vy = 0.0;
        }

        // Periodic enemy firing from active aliens.
        if self.enemy_fire_timer > 0 {
            self.enemy_fire_timer -= 1;
        } else if self.enemy_bullets.len() < 4 {
            let active: Vec<usize> =
                self.aliens.iter().enumerate().filter(|(_, a)| a.active).map(|(i, _)| i).collect();
            if !active.is_empty() {
                let si = if self.rng.chance(0.55) {
                    *active
                        .iter()
                        .min_by(|&&i, &&j| {
                            (self.aliens[i].x - self.player_x)
                                .abs()
                                .total_cmp(&(self.aliens[j].x - self.player_x).abs())
                        })
                        .unwrap()
                } else {
                    active[self.rng.below(active.len())]
                };
                let (sx, sy, sr) = (self.aliens[si].x, self.aliens[si].y, self.aliens[si].r);
                let r = (w.min(h) * 0.024).max(1.5);
                let id = self.alloc_entity_id();
                self.enemy_bullets.push(Bullet { id, x: sx, y: sy + sr + r, vy: (h * 0.052).max(1.8), r });
                self.enemy_fire_timer = 7u32.saturating_sub(self.wave.min(3)) + self.rng.below(4) as u32;
            }
        }

        // Move enemy bullets downward with swept vertical segment hit detection.
        let mut kept_eb = Vec::with_capacity(self.enemy_bullets.len());
        for mut b in self.enemy_bullets.drain(..) {
            let prev_y = b.y;
            b.y += b.vy;
            let hr = self.player_r + b.r;
            let cy = self.player_y.clamp(prev_y, b.y);
            if done == DoneFlag::Running && dist2(b.x, cy, self.player_x, self.player_y) <= hr * hr {
                self.lives = self.lives.saturating_sub(1);
                events |= event::COLLISION;
                let pen = if self.lives == 0 {
                    events |= event::MISS;
                    done = DoneFlag::Terminated;
                    2.0
                } else {
                    0.5
                };
                reward -= pen;
                self.score -= pen;
            } else if b.y - b.r <= h {
                kept_eb.push(b);
            }
        }
        self.enemy_bullets = kept_eb;

        // Alien breach check.
        if done == DoneFlag::Running
            && self.aliens.iter().any(|a| a.active && a.y + a.r >= self.player_y - self.player_r)
        {
            self.lives = 0;
            reward -= 2.0;
            self.score -= 2.0;
            events |= event::MISS;
            done = DoneFlag::Terminated;
        }
        // Wave clear -> spawn faster wave.
        if done == DoneFlag::Running && self.aliens.iter().all(|a| !a.active) {
            reward += 1.0;
            self.score += 1.0;
            self.wave += 1;
            events |= event::GOAL;
            self.spawn_wave();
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
        let hud_h = self.hud_height().round() as usize;
        let (pip_h, pip_w, pad_x) = ((hud_h / 2).max(2), (w / 18).max(2), (w / 24).max(2));
        let pip_y0 = hud_h.saturating_sub(pip_h) / 2;
        for i in 0..self.lives as usize {
            let x0 = pad_x + i * (pip_w + 2);
            fill_canvas_rect(&mut canvas, x0, pip_y0, (x0 + pip_w).min(w), pip_y0 + pip_h, HUD_LIFE_RGB);
        }
        let bar_x0 = w / 3;
        let bar_w = w.saturating_sub(bar_x0 + pad_x);
        if bar_w >= 4 {
            fill_canvas_rect(&mut canvas, bar_x0, pip_y0, bar_x0 + bar_w, pip_y0 + pip_h, [0.12, 0.14, 0.22]);
            let fill_w = (bar_w as f32 * (self.score.max(0.0) / 16.0).clamp(0.0, 1.0)).round() as usize;
            if fill_w > 0 {
                fill_canvas_rect(&mut canvas, bar_x0, pip_y0, bar_x0 + fill_w, pip_y0 + pip_h, HUD_SCORE_RGB);
            }
        }

        for a in self.aliens.iter().filter(|a| a.active) {
            canvas.draw(&[diamond_poly(a.x, a.y, a.r * 1.1, a.r * 0.9)], &entity_paint(a.color, 0.06));
        }
        let p_bolt_paint = flat_paint(rgb_f32(PLAYER_BOLT_RGB));
        for b in &self.player_bullets {
            let (hw, hh) = player_bolt_half_extents(b.r);
            canvas.draw(&[rect_prim(b.x - hw, b.y - hh, b.x + hw, b.y + hh)], &p_bolt_paint);
        }
        let e_bolt_paint = flat_paint(rgb_f32(ENEMY_BOLT_RGB));
        for b in &self.enemy_bullets {
            canvas.draw(&[Prim::Disc { c: [b.x, b.y], r: b.r }], &e_bolt_paint);
        }

        if self.lives > 0 {
            let r = self.player_r;
            let ship = Prim::Poly(vec![
                [self.player_x, self.player_y - r * 1.15],
                [self.player_x + r * 1.10, self.player_y + r * 0.85],
                [self.player_x, self.player_y + r * 0.45],
                [self.player_x - r * 1.10, self.player_y + r * 0.85],
            ]);
            canvas.draw(&[ship], &entity_paint(PLAYER_RGB, 0.05));
        }
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let mut entities =
            Vec::with_capacity(1 + self.aliens.len() + self.player_bullets.len() + self.enemy_bullets.len());
        entities.push(EntityState {
            id: 0,
            kind: "player".into(),
            x: self.player_x,
            y: self.player_y,
            vx: self.player_vx,
            vy: 0.0,
            radius: self.player_r,
            color_rgb: PLAYER_RGB,
            active: self.lives > 0,
        });
        for a in &self.aliens {
            let (vx, vy) = if a.active { (self.last_enemy_vx, self.last_enemy_vy) } else { (0.0, 0.0) };
            entities.push(EntityState {
                id: a.id,
                kind: "enemy".into(),
                x: a.x,
                y: a.y,
                vx,
                vy,
                radius: a.r,
                color_rgb: a.color,
                active: a.active,
            });
        }
        for b in &self.player_bullets {
            entities.push(EntityState {
                id: b.id,
                kind: "player_bullet".into(),
                x: b.x,
                y: b.y,
                vx: 0.0,
                vy: b.vy,
                radius: b.r,
                color_rgb: PLAYER_BOLT_RGB,
                active: true,
            });
        }
        for b in &self.enemy_bullets {
            entities.push(EntityState {
                id: b.id,
                kind: "enemy_bullet".into(),
                x: b.x,
                y: b.y,
                vx: 0.0,
                vy: b.vy,
                radius: b.r,
                color_rgb: ENEMY_BOLT_RGB,
                active: true,
            });
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        let res = self.cfg.resolution;
        let classes = env_entity_classes(self.name()).unwrap_or(&[]);
        if res[0] == 0 || res[1] == 0 || classes.is_empty() {
            return Vec::new();
        }
        let class_id = |name: &str| classes.iter().position(|&c| c == name).map(|i| i as u32);
        let mut boxes =
            Vec::with_capacity(1 + self.aliens.len() + self.player_bullets.len() + self.enemy_bullets.len());

        if self.lives > 0
            && let Some(cid) = class_id("player")
        {
            let r = self.player_r;
            if let Some(fb) = rect_to_frame_box(
                cid,
                self.player_x - r * 1.10,
                self.player_y - r * 1.15,
                self.player_x + r * 1.10,
                self.player_y + r * 0.85,
                res,
            ) {
                boxes.push(fb);
            }
        }
        if let Some(cid) = class_id("enemy") {
            for a in self.aliens.iter().filter(|a| a.active) {
                if let Some(fb) = rect_to_frame_box(
                    cid,
                    a.x - a.r * 1.1,
                    a.y - a.r * 0.9,
                    a.x + a.r * 1.1,
                    a.y + a.r * 0.9,
                    res,
                ) {
                    boxes.push(fb);
                }
            }
        }
        if let Some(cid) = class_id("player_bullet") {
            for b in &self.player_bullets {
                let (hw, hh) = player_bolt_half_extents(b.r);
                if let Some(fb) = rect_to_frame_box(cid, b.x - hw, b.y - hh, b.x + hw, b.y + hh, res) {
                    boxes.push(fb);
                }
            }
        }
        if let Some(cid) = class_id("enemy_bullet") {
            for b in &self.enemy_bullets {
                if let Some(fb) = rect_to_frame_box(cid, b.x - b.r, b.y - b.r, b.x + b.r, b.y + b.r, res) {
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

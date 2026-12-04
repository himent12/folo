//! `arena` synthetic environment: controllable cyan player disc with thrust chevron, elastic bouncing shapes,
//! collectible golden stars (`+1.0` + respawn), static obstacles, and top HUD score bar.
//!
//! Zero `libm` calls: uses only IEEE basic ops and `synthetic::math::sin_cos`.

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::math;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::env::{EnvConfig, Environment, fill_canvas_rect, rgb_f32};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};
use std::f32::consts::PI;

const PLAYER_RGB: [u8; 3] = [30, 225, 245];
const STAR_RGB: [u8; 3] = [250, 210, 35];
const OBSTACLE_RGB: [u8; 3] = [115, 130, 150];
const BOUNCER_RGBS: [[u8; 3]; 4] = [
    [235, 65, 175], // magenta
    [75, 225, 90],  // lime
    [245, 115, 55], // coral
    [155, 95, 245], // violet
];

#[derive(Clone)]
struct Body {
    id: u32,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    r: f32,
    color: [u8; 3],
    shape_sides: u8,
}

#[derive(Clone)]
struct Star {
    id: u32,
    x: f32,
    y: f32,
    r: f32,
}

#[derive(Clone)]
struct Obstacle {
    id: u32,
    x: f32,
    y: f32,
    r: f32,
}

/// Interactive 2D physics arena with elastic collisions and star collection.
#[derive(Clone)]
pub struct ArenaEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    last_events: u32,
    player_x: f32,
    player_y: f32,
    player_vx: f32,
    player_vy: f32,
    player_r: f32,
    thrust_dir: [f32; 2],
    bouncers: Vec<Body>,
    stars: Vec<Star>,
    obstacles: Vec<Obstacle>,
    bg_cache: std::sync::Arc<Canvas>,
}

impl ArenaEnv {
    /// Creates a new `arena` environment (default: 9-way discrete action space).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let [w, h] = cfg.resolution;
        let mut env = ArenaEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            last_events: event::NONE,
            player_x: w as f32 * 0.5,
            player_y: h as f32 * 0.5,
            player_vx: 0.0,
            player_vy: 0.0,
            player_r: (w.min(h) as f32 * 0.065).max(3.5),
            thrust_dir: [1.0, 0.0],
            bouncers: Vec::new(),
            stars: Vec::new(),
            obstacles: Vec::new(),
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn play_bounds(&self) -> (f32, f32, f32, f32) {
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let margin = (w.min(h) * 0.04).max(3.0);
        let top = (h * 0.09).max(margin + 4.0);
        (margin, top, w - margin, h - margin)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        // Subtle checkerboard slate arena floor.
        let tile = (w.min(h) / 8).max(4);
        for y in 0..h {
            for x in 0..w {
                let dark = ((x / tile) + (y / tile)).is_multiple_of(2);
                c.px[y * w + x] = if dark { [0.11, 0.13, 0.17] } else { [0.14, 0.16, 0.21] };
            }
        }
        // Border walls and top HUD header strip.
        let (x0, y0, x1, y1) = self.play_bounds();
        let (ix0, iy0, ix1, iy1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let wall = [0.22, 0.26, 0.33];
        fill_canvas_rect(&mut c, 0, 0, w, iy0, [0.08, 0.10, 0.13]);
        fill_canvas_rect(&mut c, 0, iy0, ix0, h, wall);
        fill_canvas_rect(&mut c, ix1, iy0, w, h, wall);
        fill_canvas_rect(&mut c, 0, iy1, w, h, wall);
        fill_canvas_rect(&mut c, ix0, iy0.saturating_sub(2), ix1, iy0, wall);
        // Draw static obstacles directly into the background cache for fast per-step rendering.
        for obs in &self.obstacles {
            c.draw(
                &[Prim::Disc { c: [obs.x, obs.y], r: obs.r }],
                &Paint { color: rgb_f32(OBSTACLE_RGB), shade: 0.08, shadow: ([1.5, 1.5], 0.2), rim: 0.12 },
            );
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn spawn_clear_pos(&mut self, r: f32) -> (f32, f32) {
        let (x0, y0, x1, y1) = self.play_bounds();
        let pad = r + 3.0;
        let (lo_x, hi_x) = (x0 + pad, (x1 - pad).max(x0 + pad + 1.0));
        let (lo_y, hi_y) = (y0 + pad, (y1 - pad).max(y0 + pad + 1.0));
        for _ in 0..32 {
            let x = self.rng.uniform(lo_x, hi_x);
            let y = self.rng.uniform(lo_y, hi_y);
            let dp = r + self.player_r + 6.0;
            let clear_p = dist2(x, y, self.player_x, self.player_y) > dp * dp;
            let clear_o = self.obstacles.iter().all(|o| {
                let d = r + o.r + 4.0;
                dist2(x, y, o.x, o.y) > d * d
            });
            let clear_b = self.bouncers.iter().all(|b| {
                let d = r + b.r + 4.0;
                dist2(x, y, b.x, b.y) > d * d
            });
            let clear_s = self.stars.iter().all(|s| {
                let d = r + s.r + 6.0;
                dist2(x, y, s.x, s.y) > d * d
            });
            if clear_p && clear_o && clear_b && clear_s {
                return (x, y);
            }
        }
        (self.rng.uniform(lo_x, hi_x), self.rng.uniform(lo_y, hi_y))
    }

    fn parse_accel(&self, action: &Action) -> (f32, f32) {
        match action {
            Action::Discrete(a) => {
                const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
                match a {
                    1 => (0.0, -1.0),
                    2 => (0.0, 1.0),
                    3 => (-1.0, 0.0),
                    4 => (1.0, 0.0),
                    5 => (-D, -D),
                    6 => (D, -D),
                    7 => (-D, D),
                    8 => (D, D),
                    _ => (0.0, 0.0),
                }
            }
            Action::Continuous(v) => {
                let ax = v.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                let ay = v.get(1).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                let mag = (ax * ax + ay * ay).sqrt();
                if mag > 1.0 { (ax / mag, ay / mag) } else { (ax, ay) }
            }
        }
    }
}

#[inline]
fn dist2(x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let (dx, dy) = (x0 - x1, y0 - y1);
    dx * dx + dy * dy
}

fn star_poly(cx: f32, cy: f32, r: f32) -> Prim {
    let mut pts = Vec::with_capacity(10);
    for i in 0..10 {
        let (s, c) = math::sin_cos(-PI * 0.5 + PI * i as f32 / 5.0);
        let rr = if i % 2 == 0 { r } else { r * 0.45 };
        pts.push([cx + rr * c, cy + rr * s]);
    }
    Prim::Poly(pts)
}

fn reg_poly(cx: f32, cy: f32, r: f32, sides: u8, phase: f32) -> Prim {
    let n = sides as usize;
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let (s, c) = math::sin_cos(phase + 2.0 * PI * i as f32 / n as f32);
        pts.push([cx + r * c, cy + r * s]);
    }
    Prim::Poly(pts)
}

struct CircleMut<'a> {
    x: &'a mut f32,
    y: &'a mut f32,
    vx: &'a mut f32,
    vy: &'a mut f32,
    r: f32,
}

fn bounce_circle_circle(a: CircleMut<'_>, b: CircleMut<'_>) -> bool {
    let (dx, dy) = (*b.x - *a.x, *b.y - *a.y);
    let min_d = a.r + b.r;
    let d2 = dx * dx + dy * dy;
    if d2 >= min_d * min_d {
        return false;
    }
    let d = d2.sqrt().max(1e-4);
    let (nx, ny) = (dx / d, dy / d);
    let overlap = 0.5 * (min_d - d) + 0.05;
    *a.x -= nx * overlap;
    *a.y -= ny * overlap;
    *b.x += nx * overlap;
    *b.y += ny * overlap;
    let rvx = *b.vx - *a.vx;
    let rvy = *b.vy - *a.vy;
    let vn = rvx * nx + rvy * ny;
    if vn < 0.0 {
        *a.vx += vn * nx;
        *a.vy += vn * ny;
        *b.vx -= vn * nx;
        *b.vy -= vn * ny;
    }
    true
}

fn bounce_static_obs(x: &mut f32, y: &mut f32, vx: &mut f32, vy: &mut f32, r: f32, obs: &Obstacle) -> bool {
    let (dx, dy) = (*x - obs.x, *y - obs.y);
    let min_d = r + obs.r;
    let d2 = dx * dx + dy * dy;
    if d2 >= min_d * min_d {
        return false;
    }
    let d = d2.sqrt().max(1e-4);
    let (nx, ny) = (dx / d, dy / d);
    *x = obs.x + nx * (min_d + 0.05);
    *y = obs.y + ny * (min_d + 0.05);
    let vn = *vx * nx + *vy * ny;
    if vn < 0.0 {
        *vx -= 2.0 * vn * nx;
        *vy -= 2.0 * vn * ny;
    }
    true
}

impl Environment for ArenaEnv {
    fn name(&self) -> &'static str {
        "arena"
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
                dim: 2,
                names: vec!["ax".into(), "ay".into()],
                low: vec![-1.0, -1.0],
                high: vec![1.0, 1.0],
            }
        } else {
            ActionSpace::Discrete {
                names: vec![
                    "noop".into(),
                    "up".into(),
                    "down".into(),
                    "left".into(),
                    "right".into(),
                    "up_left".into(),
                    "up_right".into(),
                    "down_left".into(),
                    "down_right".into(),
                ],
            }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0xA8E4_A001]);
        self.step_count = 0;
        self.score = 0.0;
        self.last_events = event::NONE;
        self.bouncers.clear();
        self.stars.clear();
        self.obstacles.clear();

        let scale = self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32;
        self.player_r = (scale * 0.065).max(3.5);
        let (x0, y0, x1, y1) = self.play_bounds();
        self.player_x = (x0 + x1) * 0.5;
        self.player_y = (y0 + y1) * 0.5;
        self.player_vx = 0.0;
        self.player_vy = 0.0;
        self.thrust_dir = [1.0, 0.0];

        // 1-2 static obstacles.
        let n_obs = 1 + self.rng.below(2);
        let obs_r = (scale * 0.06).max(3.5);
        for i in 0..n_obs {
            let (ox, oy) = self.spawn_clear_pos(obs_r);
            self.obstacles.push(Obstacle { id: 20 + i as u32, x: ox, y: oy, r: obs_r });
        }

        // 2-4 bouncing colored shapes.
        let n_bouncers = 2 + self.rng.below(3);
        let br = (scale * 0.055).max(3.0);
        let speed = scale * 0.028;
        for i in 0..n_bouncers {
            let (bx, by) = self.spawn_clear_pos(br);
            let ang = self.rng.uniform(0.0, 2.0 * PI);
            let (s, c) = math::sin_cos(ang);
            self.bouncers.push(Body {
                id: 1 + i as u32,
                x: bx,
                y: by,
                vx: c * speed,
                vy: s * speed,
                r: br,
                color: BOUNCER_RGBS[i % BOUNCER_RGBS.len()],
                shape_sides: [0, 4, 3, 6][i % 4],
            });
        }

        // 1-2 golden collectible stars.
        let n_stars = 1 + self.rng.below(2);
        let sr = (scale * 0.058).max(3.5);
        for i in 0..n_stars {
            let (sx, sy) = self.spawn_clear_pos(sr);
            self.stars.push(Star { id: 10 + i as u32, x: sx, y: sy, r: sr });
        }

        self.build_bg_cache();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        self.step_count += 1;
        let scale = self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32;
        let accel_gain = scale * 0.015;
        let max_speed = scale * 0.055;
        let (ax, ay) = self.parse_accel(action);
        if ax * ax + ay * ay > 1e-4 {
            let m = (ax * ax + ay * ay).sqrt();
            self.thrust_dir = [ax / m, ay / m];
        }
        self.player_vx = (self.player_vx + ax * accel_gain) * 0.86;
        self.player_vy = (self.player_vy + ay * accel_gain) * 0.86;
        let p_spd = (self.player_vx * self.player_vx + self.player_vy * self.player_vy).sqrt();
        if p_spd > max_speed {
            self.player_vx *= max_speed / p_spd;
            self.player_vy *= max_speed / p_spd;
        }
        self.player_x += self.player_vx;
        self.player_y += self.player_vy;

        let mut events = event::NONE;
        let mut reward = 0.0f32;
        let (x0, y0, x1, y1) = self.play_bounds();

        // Player wall bounce.
        if self.player_x - self.player_r < x0 {
            self.player_x = x0 + self.player_r;
            self.player_vx = self.player_vx.abs() * 0.7;
            events |= event::WALL_BOUNCE;
        } else if self.player_x + self.player_r > x1 {
            self.player_x = x1 - self.player_r;
            self.player_vx = -self.player_vx.abs() * 0.7;
            events |= event::WALL_BOUNCE;
        }
        if self.player_y - self.player_r < y0 {
            self.player_y = y0 + self.player_r;
            self.player_vy = self.player_vy.abs() * 0.7;
            events |= event::WALL_BOUNCE;
        } else if self.player_y + self.player_r > y1 {
            self.player_y = y1 - self.player_r;
            self.player_vy = -self.player_vy.abs() * 0.7;
            events |= event::WALL_BOUNCE;
        }

        // Player vs obstacles.
        for obs in &self.obstacles {
            if bounce_static_obs(
                &mut self.player_x,
                &mut self.player_y,
                &mut self.player_vx,
                &mut self.player_vy,
                self.player_r,
                obs,
            ) {
                events |= event::WALL_BOUNCE;
            }
        }

        // Advance bouncers + walls + obstacles.
        for b in &mut self.bouncers {
            b.x += b.vx;
            b.y += b.vy;
            if b.x - b.r < x0 {
                b.x = x0 + b.r;
                b.vx = b.vx.abs();
                events |= event::WALL_BOUNCE;
            } else if b.x + b.r > x1 {
                b.x = x1 - b.r;
                b.vx = -b.vx.abs();
                events |= event::WALL_BOUNCE;
            }
            if b.y - b.r < y0 {
                b.y = y0 + b.r;
                b.vy = b.vy.abs();
                events |= event::WALL_BOUNCE;
            } else if b.y + b.r > y1 {
                b.y = y1 - b.r;
                b.vy = -b.vy.abs();
                events |= event::WALL_BOUNCE;
            }
            for obs in &self.obstacles {
                if bounce_static_obs(&mut b.x, &mut b.y, &mut b.vx, &mut b.vy, b.r, obs) {
                    events |= event::WALL_BOUNCE;
                }
            }
        }

        // Elastic collisions: player vs bouncers & bouncer vs bouncer.
        for b in &mut self.bouncers {
            if bounce_circle_circle(
                CircleMut {
                    x: &mut self.player_x,
                    y: &mut self.player_y,
                    vx: &mut self.player_vx,
                    vy: &mut self.player_vy,
                    r: self.player_r,
                },
                CircleMut { x: &mut b.x, y: &mut b.y, vx: &mut b.vx, vy: &mut b.vy, r: b.r },
            ) {
                events |= event::COLLISION;
            }
        }
        for i in 0..self.bouncers.len() {
            for j in (i + 1)..self.bouncers.len() {
                let (left, right) = self.bouncers.split_at_mut(j);
                let (a, b) = (&mut left[i], &mut right[0]);
                if bounce_circle_circle(
                    CircleMut { x: &mut a.x, y: &mut a.y, vx: &mut a.vx, vy: &mut a.vy, r: a.r },
                    CircleMut { x: &mut b.x, y: &mut b.y, vx: &mut b.vx, vy: &mut b.vy, r: b.r },
                ) {
                    events |= event::COLLISION;
                }
            }
        }

        // Collect stars (+1.0 & respawn).
        let mut collected = Vec::new();
        for (i, s) in self.stars.iter().enumerate() {
            let collect_r = self.player_r + s.r;
            if dist2(self.player_x, self.player_y, s.x, s.y) <= collect_r * collect_r {
                collected.push(i);
            }
        }
        for i in collected {
            reward += 1.0;
            self.score += 1.0;
            events |= event::COLLECT;
            let sr = self.stars[i].r;
            let (nx, ny) = self.spawn_clear_pos(sr);
            self.stars[i].x = nx;
            self.stars[i].y = ny;
        }

        self.last_events = events;
        let done =
            if self.step_count >= self.cfg.max_steps { DoneFlag::Truncated } else { DoneFlag::Running };
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        let mut canvas = Canvas::new(0, 0);
        canvas.copy_from(&self.bg_cache);

        // Top HUD score bar.
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let bar_h = (h / 24).max(2);
        let bar_y0 = ((h as f32 * 0.045) as usize).saturating_sub(bar_h / 2).max(1);
        let bar_x0 = (w / 16).max(3);
        let bar_max_w = w.saturating_sub(bar_x0 * 2);
        fill_canvas_rect(&mut canvas, bar_x0, bar_y0, bar_x0 + bar_max_w, bar_y0 + bar_h, [0.18, 0.21, 0.27]);
        let frac = (self.score / 10.0).clamp(0.0, 1.0);
        let fill_w = (bar_max_w as f32 * frac).round() as usize;
        if fill_w > 0 {
            fill_canvas_rect(&mut canvas, bar_x0, bar_y0, bar_x0 + fill_w, bar_y0 + bar_h, rgb_f32(STAR_RGB));
        }

        // Stars.
        for s in &self.stars {
            canvas.draw(
                &[star_poly(s.x, s.y, s.r)],
                &Paint { color: rgb_f32(STAR_RGB), shade: 0.06, shadow: ([1.0, 1.0], 0.15), rim: 0.06 },
            );
        }

        // Bouncers.
        for b in &self.bouncers {
            let prim = if b.shape_sides == 0 {
                Prim::Disc { c: [b.x, b.y], r: b.r }
            } else {
                reg_poly(b.x, b.y, b.r, b.shape_sides, 0.4)
            };
            canvas.draw(
                &[prim],
                &Paint { color: rgb_f32(b.color), shade: 0.06, shadow: ([1.0, 1.0], 0.18), rim: 0.06 },
            );
        }

        // Player disc + thrust chevron.
        canvas.draw(
            &[Prim::Disc { c: [self.player_x, self.player_y], r: self.player_r }],
            &Paint { color: rgb_f32(PLAYER_RGB), shade: 0.06, shadow: ([1.0, 1.5], 0.2), rim: 0.06 },
        );
        let (dx, dy) = (self.thrust_dir[0], self.thrust_dir[1]);
        let (px, py) = (-dy, dx);
        let r = self.player_r;
        let tip = [self.player_x + dx * r * 0.72, self.player_y + dy * r * 0.72];
        let left =
            [self.player_x - dx * r * 0.35 + px * r * 0.42, self.player_y - dy * r * 0.35 + py * r * 0.42];
        let right =
            [self.player_x - dx * r * 0.35 - px * r * 0.42, self.player_y - dy * r * 0.35 - py * r * 0.42];
        canvas.draw(
            &[Prim::Poly(vec![tip, left, right])],
            &Paint { color: [0.95, 0.99, 1.0], shade: 0.0, shadow: ([0.0, 0.0], 0.0), rim: 0.0 },
        );

        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let mut entities =
            Vec::with_capacity(1 + self.bouncers.len() + self.stars.len() + self.obstacles.len());
        entities.push(EntityState {
            id: 0,
            kind: "player".into(),
            x: self.player_x,
            y: self.player_y,
            vx: self.player_vx,
            vy: self.player_vy,
            radius: self.player_r,
            color_rgb: PLAYER_RGB,
            active: true,
        });
        for b in &self.bouncers {
            entities.push(EntityState {
                id: b.id,
                kind: "bouncer".into(),
                x: b.x,
                y: b.y,
                vx: b.vx,
                vy: b.vy,
                radius: b.r,
                color_rgb: b.color,
                active: true,
            });
        }
        for s in &self.stars {
            entities.push(EntityState {
                id: s.id,
                kind: "star".into(),
                x: s.x,
                y: s.y,
                vx: 0.0,
                vy: 0.0,
                radius: s.r,
                color_rgb: STAR_RGB,
                active: true,
            });
        }
        for o in &self.obstacles {
            entities.push(EntityState {
                id: o.id,
                kind: "obstacle".into(),
                x: o.x,
                y: o.y,
                vx: 0.0,
                vy: 0.0,
                radius: o.r,
                color_rgb: OBSTACLE_RGB,
                active: true,
            });
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

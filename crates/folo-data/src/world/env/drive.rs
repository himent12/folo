//! `drive` synthetic environment: winding closed track on grass, rotated red-orange car (IEEE `math::sin_cos`),
//! sequential cyan checkpoint gates (`+1.0`), and a patrolling yellow hazard (`-0.5`).
//!
//! Default action space: continuous 2D `[steer, throttle]` in `[-1.0, 1.0]` (optional 5-way discrete).
//! Zero `libm` calls: uses only IEEE basic ops and `synthetic::math::sin_cos`.

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::math;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::env::{EnvConfig, Environment, rgb_f32};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};
use std::f32::consts::TAU;

const CAR_RGB: [u8; 3] = [245, 85, 40];
const GATE_ACTIVE_RGB: [u8; 3] = [35, 225, 235];
const GATE_INACTIVE_RGB: [u8; 3] = [65, 105, 120];
const HAZARD_RGB: [u8; 3] = [245, 215, 35];

const TRACK_SAMPLES: usize = 72;
const NUM_GATES: usize = 6;

#[derive(Clone, Copy)]
struct TrackParams {
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    wobble2: f32,
    wobble3: f32,
    phase: f32,
    half_width: f32,
}

impl TrackParams {
    fn eval(&self, theta: f32) -> [f32; 2] {
        let (s1, c1) = math::sin_cos(theta);
        let (s2, c2) = math::sin_cos(2.0 * theta + self.phase);
        let (s3, _) = math::sin_cos(3.0 * theta - self.phase * 0.5);
        let rx = self.rx * (1.0 + self.wobble2 * c2 + self.wobble3 * s3);
        let ry = self.ry * (1.0 + self.wobble2 * s2);
        [self.cx + rx * c1, self.cy + ry * s1]
    }

    fn tangent(&self, theta: f32) -> [f32; 2] {
        let eps = 0.02;
        let a = self.eval(theta - eps);
        let b = self.eval(theta + eps);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = (dx * dx + dy * dy).sqrt().max(1e-4);
        [dx / len, dy / len]
    }
}

/// Interactive top-down driving environment with continuous or discrete steering and throttle.
#[derive(Clone)]
pub struct DriveEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    last_events: u32,
    track: TrackParams,
    centerline: Vec<[f32; 2]>,
    car_x: f32,
    car_y: f32,
    car_heading: f32,
    car_speed: f32,
    car_r: f32,
    gates: Vec<[f32; 2]>,
    next_gate: usize,
    hazard_theta: f32,
    hazard_x: f32,
    hazard_y: f32,
    hazard_vx: f32,
    hazard_vy: f32,
    hazard_r: f32,
    bg_cache: std::sync::Arc<Canvas>,
}

impl DriveEnv {
    /// Creates a new `drive` environment (default: continuous 2D `[steer, throttle]`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(true);
        let [w, h] = cfg.resolution;
        let track = TrackParams {
            cx: w as f32 * 0.5,
            cy: h as f32 * 0.5,
            rx: w as f32 * 0.34,
            ry: h as f32 * 0.32,
            wobble2: 0.12,
            wobble3: 0.07,
            phase: 0.0,
            half_width: (w.min(h) as f32 * 0.105).max(6.0),
        };
        let mut env = DriveEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            last_events: event::NONE,
            track,
            centerline: Vec::new(),
            car_x: w as f32 * 0.5,
            car_y: h as f32 * 0.5,
            car_heading: 0.0,
            car_speed: 0.0,
            car_r: (w.min(h) as f32 * 0.045).max(3.0),
            gates: Vec::new(),
            next_gate: 0,
            hazard_theta: std::f32::consts::PI,
            hazard_x: 0.0,
            hazard_y: 0.0,
            hazard_vx: 0.0,
            hazard_vy: 0.0,
            hazard_r: (w.min(h) as f32 * 0.042).max(3.0),
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn dist_to_centerline(&self, x: f32, y: f32) -> f32 {
        let mut best_d2 = f32::MAX;
        let n = self.centerline.len();
        for i in 0..n {
            let a = self.centerline[i];
            let b = self.centerline[(i + 1) % n];
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let ee = (ex * ex + ey * ey).max(1e-6);
            let t = (((x - a[0]) * ex + (y - a[1]) * ey) / ee).clamp(0.0, 1.0);
            let (px, py) = (a[0] + ex * t, a[1] + ey * t);
            let d2 = (x - px) * (x - px) + (y - py) * (y - py);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        best_d2.sqrt()
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        let hw = self.track.half_width;
        let curb_outer = hw + (w.min(h) as f32 * 0.022).max(1.5);
        for y in 0..h {
            let fy = y as f32 + 0.5;
            for x in 0..w {
                let fx = x as f32 + 0.5;
                let d = self.dist_to_centerline(fx, fy);
                let col = if d <= hw {
                    // Asphalt road with faint centre strip.
                    if d <= (hw * 0.12).max(0.7) && ((x + y) / 4).is_multiple_of(2) {
                        [0.42, 0.44, 0.48]
                    } else {
                        [0.24, 0.26, 0.29]
                    }
                } else if d <= curb_outer {
                    // Subtle light/dark track border.
                    if ((x + y) / 5).is_multiple_of(2) { [0.72, 0.74, 0.76] } else { [0.45, 0.47, 0.50] }
                } else {
                    // Grass field with mild stripe variation.
                    let stripe = if (y / 8).is_multiple_of(2) { 0.02 } else { 0.0 };
                    [0.16 + stripe, 0.42 + stripe, 0.20 + stripe]
                };
                c.px[y * w + x] = col;
            }
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn parse_control(&self, action: &Action) -> (f32, f32) {
        match action {
            Action::Continuous(v) => {
                let steer = v.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                let throttle = v.get(1).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                (steer, throttle)
            }
            Action::Discrete(a) => match a {
                1 => (0.0, 1.0),   // accel
                2 => (0.0, -0.7),  // brake
                3 => (-0.85, 0.6), // left
                4 => (0.85, 0.6),  // right
                _ => (0.0, 0.0),   // coast
            },
        }
    }
}

fn rotated_rect(cx: f32, cy: f32, half_len: f32, half_wid: f32, heading: f32) -> Prim {
    let (s, c) = math::sin_cos(heading);
    let corners =
        [[half_len, -half_wid], [half_len, half_wid], [-half_len, half_wid], [-half_len, -half_wid]];
    Prim::Poly(corners.iter().map(|p| [cx + p[0] * c - p[1] * s, cy + p[0] * s + p[1] * c]).collect())
}

impl Environment for DriveEnv {
    fn name(&self) -> &'static str {
        "drive"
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
                names: vec!["steer".into(), "throttle".into()],
                low: vec![-1.0, -1.0],
                high: vec![1.0, 1.0],
            }
        } else {
            ActionSpace::Discrete {
                names: vec!["coast".into(), "accel".into(), "brake".into(), "left".into(), "right".into()],
            }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0xD817_E001]);
        self.step_count = 0;
        self.score = 0.0;
        self.last_events = event::NONE;

        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let min_s = w.min(h);
        self.track = TrackParams {
            cx: w * 0.5,
            cy: h * 0.5,
            rx: w * self.rng.uniform(0.31, 0.35),
            ry: h * self.rng.uniform(0.30, 0.34),
            wobble2: self.rng.uniform(0.08, 0.15),
            wobble3: self.rng.uniform(-0.07, 0.07),
            phase: self.rng.uniform(0.0, TAU),
            half_width: (min_s * 0.105).max(6.0),
        };
        self.centerline =
            (0..TRACK_SAMPLES).map(|i| self.track.eval(TAU * i as f32 / TRACK_SAMPLES as f32)).collect();

        self.car_r = (min_s * 0.048).max(3.0);
        self.hazard_r = (min_s * 0.044).max(3.0);

        // Place car at theta = 0 pointing along the track tangent.
        let start = self.track.eval(0.0);
        let tang = self.track.tangent(0.0);
        self.car_x = start[0];
        self.car_y = start[1];
        // Approximate angle from unit tangent via binary search / quadrant without atan2?
        // Even simpler: compute heading using IEEE-exact `approx_atan2(tang[1], tang[0])`!
        self.car_heading = ieee_atan2(tang[1], tang[0]);
        self.car_speed = min_s * 0.015;

        // Place 6 sequential checkpoint gates around the track.
        self.gates =
            (0..NUM_GATES).map(|i| self.track.eval(TAU * (i + 1) as f32 / NUM_GATES as f32)).collect();
        self.next_gate = 0;

        // Place patrolling hazard opposite the car.
        self.hazard_theta = std::f32::consts::PI;
        let hp = self.track.eval(self.hazard_theta);
        self.hazard_x = hp[0];
        self.hazard_y = hp[1];
        self.hazard_vx = 0.0;
        self.hazard_vy = 0.0;

        self.build_bg_cache();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        self.step_count += 1;
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let min_s = w.min(h);
        let (steer, throttle) = self.parse_control(action);

        let max_spd = min_s * 0.048;
        let accel = min_s * 0.011;
        self.car_speed = (self.car_speed + throttle * accel).clamp(-max_spd * 0.35, max_spd);
        let on_track = self.dist_to_centerline(self.car_x, self.car_y) <= self.track.half_width;
        let drag = if on_track { 0.94 } else { 0.80 };
        self.car_speed *= drag;

        let turn_rate = 0.24 * steer * (0.45 + 0.55 * (self.car_speed.abs() / max_spd.max(1e-4)));
        self.car_heading = (self.car_heading + turn_rate).rem_euclid(TAU);
        let (sh, ch) = math::sin_cos(self.car_heading);
        self.car_x = (self.car_x + ch * self.car_speed).clamp(self.car_r, w - self.car_r);
        self.car_y = (self.car_y + sh * self.car_speed).clamp(self.car_r, h - self.car_r);

        let mut events = event::NONE;
        let mut reward = 0.0f32;

        if !on_track {
            reward -= 0.05;
            events |= event::WALL_BOUNCE;
        }

        // Advance patrolling hazard counter-clockwise along the centerline.
        let prev_hx = self.hazard_x;
        let prev_hy = self.hazard_y;
        self.hazard_theta = (self.hazard_theta - 0.055).rem_euclid(TAU);
        let hp = self.track.eval(self.hazard_theta);
        self.hazard_x = hp[0];
        self.hazard_y = hp[1];
        self.hazard_vx = self.hazard_x - prev_hx;
        self.hazard_vy = self.hazard_y - prev_hy;

        // Hazard collision.
        let (hdx, hdy) = (self.car_x - self.hazard_x, self.car_y - self.hazard_y);
        let min_d = self.car_r + self.hazard_r;
        let hd2 = hdx * hdx + hdy * hdy;
        if hd2 < min_d * min_d {
            let d = hd2.sqrt().max(1e-4);
            let (nx, ny) = (hdx / d, hdy / d);
            self.car_x = (self.hazard_x + nx * (min_d + 1.0)).clamp(self.car_r, w - self.car_r);
            self.car_y = (self.hazard_y + ny * (min_d + 1.0)).clamp(self.car_r, h - self.car_r);
            self.car_speed *= 0.35;
            reward -= 0.5;
            self.score -= 0.5;
            events |= event::COLLISION;
        }

        // Checkpoint gate collection.
        let gate = self.gates[self.next_gate];
        let gdx = self.car_x - gate[0];
        let gdy = self.car_y - gate[1];
        let hit_r = self.track.half_width * 0.85 + self.car_r;
        if gdx * gdx + gdy * gdy <= hit_r * hit_r {
            reward += 1.0;
            self.score += 1.0;
            events |= event::COLLECT;
            self.next_gate = (self.next_gate + 1) % self.gates.len();
            if self.next_gate == 0 {
                events |= event::GOAL;
            }
        }

        self.last_events = events;
        let done =
            if self.step_count >= self.cfg.max_steps { DoneFlag::Truncated } else { DoneFlag::Running };
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        let mut canvas = Canvas::new(0, 0);
        canvas.copy_from(&self.bg_cache);

        let gate_r = (self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32 * 0.044).max(3.0);
        for (i, &g) in self.gates.iter().enumerate() {
            let is_next = i == self.next_gate;
            let col = if is_next { GATE_ACTIVE_RGB } else { GATE_INACTIVE_RGB };
            let r = if is_next { gate_r * 1.15 } else { gate_r * 0.75 };
            canvas.draw(
                &[Prim::Annulus { c: g, mid: r * 0.72, half: (r * 0.32).max(1.2) }],
                &Paint { color: rgb_f32(col), shade: 0.04, shadow: ([0.0, 0.0], 0.0), rim: 0.04 },
            );
        }

        // Moving yellow hazard.
        canvas.draw(
            &[Prim::Disc { c: [self.hazard_x, self.hazard_y], r: self.hazard_r }],
            &Paint { color: rgb_f32(HAZARD_RGB), shade: 0.06, shadow: ([1.0, 1.0], 0.2), rim: 0.06 },
        );

        // Rotated red-orange car + front windshield.
        let half_len = self.car_r * 1.3;
        let half_wid = self.car_r * 0.8;
        canvas.draw(
            &[rotated_rect(self.car_x, self.car_y, half_len, half_wid, self.car_heading)],
            &Paint { color: rgb_f32(CAR_RGB), shade: 0.06, shadow: ([1.2, 1.2], 0.22), rim: 0.06 },
        );
        let (sh, ch) = math::sin_cos(self.car_heading);
        let wx = self.car_x + ch * half_len * 0.32;
        let wy = self.car_y + sh * half_len * 0.32;
        canvas.draw(
            &[rotated_rect(wx, wy, half_len * 0.25, half_wid * 0.65, self.car_heading)],
            &Paint { color: [0.15, 0.20, 0.28], shade: 0.0, shadow: ([0.0, 0.0], 0.0), rim: 0.0 },
        );

        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let (sh, ch) = math::sin_cos(self.car_heading);
        let gate_r = (self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32 * 0.044).max(3.0);
        let mut entities = Vec::with_capacity(2 + self.gates.len());
        entities.push(EntityState {
            id: 0,
            kind: "car".into(),
            x: self.car_x,
            y: self.car_y,
            vx: ch * self.car_speed,
            vy: sh * self.car_speed,
            radius: self.car_r,
            color_rgb: CAR_RGB,
            active: true,
        });
        for (i, &g) in self.gates.iter().enumerate() {
            let is_next = i == self.next_gate;
            entities.push(EntityState {
                id: 1 + i as u32,
                kind: "checkpoint".into(),
                x: g[0],
                y: g[1],
                vx: 0.0,
                vy: 0.0,
                radius: if is_next { gate_r * 1.15 } else { gate_r * 0.75 },
                color_rgb: if is_next { GATE_ACTIVE_RGB } else { GATE_INACTIVE_RGB },
                active: is_next,
            });
        }
        entities.push(EntityState {
            id: 10,
            kind: "hazard".into(),
            x: self.hazard_x,
            y: self.hazard_y,
            vx: self.hazard_vx,
            vy: self.hazard_vy,
            radius: self.hazard_r,
            color_rgb: HAZARD_RGB,
            active: true,
        });
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

/// IEEE-exact (zero-`libm`) `atan2(y, x)` in `[0, TAU)` using a rational minimax approximation over `|t| <= 1`.
fn ieee_atan2(y: f32, x: f32) -> f32 {
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }
    let ax = x.abs() as f64;
    let ay = y.abs() as f64;
    let (a, swap) = if ay <= ax { (ay / ax, false) } else { (ax / ay, true) };
    // Minimax rational polynomial on [0, 1] accurate to < 1e-6 rad.
    let a2 = a * a;
    let mut r = a
        * (0.999_999_332_9
            + a2 * (-0.333_298_560_5
                + a2 * (0.199_465_359_9
                    + a2 * (-0.139_085_335_1
                        + a2 * (0.096_420_044_1
                            + a2 * (-0.055_909_886_1 + a2 * (0.021_861_228_8 - 0.004_054_058_0 * a2)))))));
    if swap {
        r = std::f64::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = std::f64::consts::PI - r;
    }
    if y < 0.0 {
        r = -r;
    }
    (r as f32).rem_euclid(TAU)
}

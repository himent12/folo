//! `drive` synthetic environment: winding closed track on grass, rotated red-orange car (IEEE `math::sin_cos`),
//! sequential cyan checkpoint gates (`+1.0`), and a patrolling yellow hazard (`-0.5`).
//!
//! Default action space: continuous 2D `[steer, throttle]` in `[-1.0, 1.0]` (optional 5-way discrete).
//! Zero `libm` calls: uses only IEEE basic ops and `synthetic::math::sin_cos`.

use crate::image::Image;
use crate::synthetic::math;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, clone_bg, continuous_space, discrete_space, empty_bg, entity,
    flat_paint, impl_env_common, parse_car_action, rgb_f32, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};
use std::f32::consts::TAU;

const CAR_RGB: [u8; 3] = [245, 85, 40];
const GATE_ACTIVE_RGB: [u8; 3] = [35, 225, 235];
const GATE_INACTIVE_RGB: [u8; 3] = [65, 105, 120];
const HAZARD_RGB: [u8; 3] = [245, 215, 35];

const TRACK_SAMPLES: usize = 72;
const NUM_GATES: usize = 6;

#[derive(Clone, Copy, Default)]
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

#[derive(Clone, Default)]
struct DriveState {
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
}

/// Interactive top-down driving environment with continuous or discrete steering and throttle.
#[derive(Clone)]
pub struct DriveEnv {
    base: EnvBase,
    continuous: bool,
    s: DriveState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl DriveEnv {
    /// Creates a new `drive` environment (default: continuous 2D `[steer, throttle]`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(true);
        let mut env =
            DriveEnv { base: EnvBase::new(cfg), continuous, s: DriveState::default(), bg_cache: empty_bg() };
        env.reset(0);
        env
    }

    fn dist_to_centerline(&self, x: f32, y: f32) -> f32 {
        let mut best_d2 = f32::MAX;
        let cl = &self.s.centerline;
        let n = cl.len();
        for i in 0..n {
            let (a, b) = (cl[i], cl[(i + 1) % n]);
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let t = (((x - a[0]) * ex + (y - a[1]) * ey) / (ex * ex + ey * ey).max(1e-6)).clamp(0.0, 1.0);
            let (px, py) = (a[0] + ex * t, a[1] + ey * t);
            best_d2 = best_d2.min((x - px) * (x - px) + (y - py) * (y - py));
        }
        best_d2.sqrt()
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        let hw = self.s.track.half_width;
        let curb_outer = hw + (w.min(h) as f32 * 0.022).max(1.5);
        for y in 0..h {
            let fy = y as f32 + 0.5;
            for x in 0..w {
                let d = self.dist_to_centerline(x as f32 + 0.5, fy);
                c.px[y * w + x] = if d <= hw {
                    if d <= (hw * 0.12).max(0.7) && ((x + y) / 4).is_multiple_of(2) {
                        [0.42, 0.44, 0.48]
                    } else {
                        [0.24, 0.26, 0.29]
                    }
                } else if d <= curb_outer {
                    if ((x + y) / 5).is_multiple_of(2) { [0.72, 0.74, 0.76] } else { [0.45, 0.47, 0.50] }
                } else {
                    let stripe = if (y / 8).is_multiple_of(2) { 0.02 } else { 0.0 };
                    [0.16 + stripe, 0.42 + stripe, 0.20 + stripe]
                };
            }
        }
        self.bg_cache = std::sync::Arc::new(c);
    }
}

fn rotated_rect(cx: f32, cy: f32, half_len: f32, half_wid: f32, heading: f32) -> Prim {
    let (s, c) = math::sin_cos(heading);
    let corners =
        [[half_len, -half_wid], [half_len, half_wid], [-half_len, half_wid], [-half_len, -half_wid]];
    Prim::Poly(corners.iter().map(|p| [cx + p[0] * c - p[1] * s, cy + p[0] * s + p[1] * c]).collect())
}

impl Environment for DriveEnv {
    impl_env_common!("drive");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["steer", "throttle"], &[-1.0, -1.0], &[1.0, 1.0])
        } else {
            discrete_space(&["coast", "accel", "brake", "left", "right"])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0xD817_E001);
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let min_s = w.min(h);
        let track = TrackParams {
            cx: w * 0.5,
            cy: h * 0.5,
            rx: w * self.base.rng.uniform(0.31, 0.35),
            ry: h * self.base.rng.uniform(0.30, 0.34),
            wobble2: self.base.rng.uniform(0.08, 0.15),
            wobble3: self.base.rng.uniform(-0.07, 0.07),
            phase: self.base.rng.uniform(0.0, TAU),
            half_width: (min_s * 0.105).max(6.0),
        };
        let (start, tang) = (track.eval(0.0), track.tangent(0.0));
        let hazard_theta = std::f32::consts::PI;
        let hp = track.eval(hazard_theta);
        self.s = DriveState {
            centerline: (0..TRACK_SAMPLES)
                .map(|i| track.eval(TAU * i as f32 / TRACK_SAMPLES as f32))
                .collect(),
            gates: (0..NUM_GATES).map(|i| track.eval(TAU * (i + 1) as f32 / NUM_GATES as f32)).collect(),
            track,
            car_x: start[0],
            car_y: start[1],
            car_heading: ieee_atan2(tang[1], tang[0]),
            car_speed: min_s * 0.015,
            car_r: (min_s * 0.048).max(3.0),
            hazard_theta,
            hazard_x: hp[0],
            hazard_y: hp[1],
            hazard_r: (min_s * 0.044).max(3.0),
            ..Default::default()
        };
        self.build_bg_cache();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        self.base.step_count += 1;
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let min_s = w.min(h);
        let (steer, throttle) = parse_car_action(action, -0.7, 0.6, false);

        let (max_spd, accel) = (min_s * 0.048, min_s * 0.011);
        let on_track = self.dist_to_centerline(self.s.car_x, self.s.car_y) <= self.s.track.half_width;
        let s = &mut self.s;
        s.car_speed = (s.car_speed + throttle * accel).clamp(-max_spd * 0.35, max_spd)
            * if on_track { 0.94 } else { 0.80 };

        let turn_rate = 0.24 * steer * (0.45 + 0.55 * (s.car_speed.abs() / max_spd.max(1e-4)));
        s.car_heading = (s.car_heading + turn_rate).rem_euclid(TAU);
        let (sh, ch) = math::sin_cos(s.car_heading);
        s.car_x = (s.car_x + ch * s.car_speed).clamp(s.car_r, w - s.car_r);
        s.car_y = (s.car_y + sh * s.car_speed).clamp(s.car_r, h - s.car_r);

        let (mut events, mut reward) = (event::NONE, 0.0f32);
        if !on_track {
            reward -= 0.05;
            events |= event::WALL_BOUNCE;
        }

        let (prev_hx, prev_hy) = (s.hazard_x, s.hazard_y);
        s.hazard_theta = (s.hazard_theta - 0.055).rem_euclid(TAU);
        let hp = s.track.eval(s.hazard_theta);
        (s.hazard_x, s.hazard_y, s.hazard_vx, s.hazard_vy) = (hp[0], hp[1], hp[0] - prev_hx, hp[1] - prev_hy);

        let (hdx, hdy, min_d) = (s.car_x - s.hazard_x, s.car_y - s.hazard_y, s.car_r + s.hazard_r);
        let hd2 = hdx * hdx + hdy * hdy;
        if hd2 < min_d * min_d {
            let d = hd2.sqrt().max(1e-4);
            let (nx, ny) = (hdx / d, hdy / d);
            s.car_x = (s.hazard_x + nx * (min_d + 1.0)).clamp(s.car_r, w - s.car_r);
            s.car_y = (s.hazard_y + ny * (min_d + 1.0)).clamp(s.car_r, h - s.car_r);
            s.car_speed *= 0.35;
            self.base.award(&mut reward, &mut events, -0.5, event::COLLISION);
        }

        let gate = s.gates[s.next_gate];
        let (gdx, gdy, hit_r) = (s.car_x - gate[0], s.car_y - gate[1], s.track.half_width * 0.85 + s.car_r);
        if gdx * gdx + gdy * gdy <= hit_r * hit_r {
            s.next_gate = (s.next_gate + 1) % s.gates.len();
            let ev = if s.next_gate == 0 { event::COLLECT | event::GOAL } else { event::COLLECT };
            self.base.award(&mut reward, &mut events, 1.0, ev);
        }

        let done = self.base.finish(events, DoneFlag::Running);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);
        let gate_r = (self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32 * 0.044).max(3.0);
        for (i, &g) in s.gates.iter().enumerate() {
            let (col, r) = if i == s.next_gate {
                (GATE_ACTIVE_RGB, gate_r * 1.15)
            } else {
                (GATE_INACTIVE_RGB, gate_r * 0.75)
            };
            canvas.draw(
                &[Prim::Annulus { c: g, mid: r * 0.72, half: (r * 0.32).max(1.2) }],
                &Paint { color: rgb_f32(col), shade: 0.04, shadow: ([0.0, 0.0], 0.0), rim: 0.04 },
            );
        }
        canvas.draw(
            &[Prim::Disc { c: [s.hazard_x, s.hazard_y], r: s.hazard_r }],
            &Paint { color: rgb_f32(HAZARD_RGB), shade: 0.06, shadow: ([1.0, 1.0], 0.2), rim: 0.06 },
        );
        let (half_len, half_wid) = (s.car_r * 1.3, s.car_r * 0.8);
        canvas.draw(
            &[rotated_rect(s.car_x, s.car_y, half_len, half_wid, s.car_heading)],
            &Paint { color: rgb_f32(CAR_RGB), shade: 0.06, shadow: ([1.2, 1.2], 0.22), rim: 0.06 },
        );
        let (sh, ch) = math::sin_cos(s.car_heading);
        canvas.draw(
            &[rotated_rect(
                s.car_x + ch * half_len * 0.32,
                s.car_y + sh * half_len * 0.32,
                half_len * 0.25,
                half_wid * 0.65,
                s.car_heading,
            )],
            &flat_paint([0.15, 0.20, 0.28]),
        );
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let (sh, ch) = math::sin_cos(s.car_heading);
        let gate_r = (self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32 * 0.044).max(3.0);
        let mut entities = Vec::with_capacity(2 + s.gates.len());
        entities.push(entity(
            0,
            "car",
            [s.car_x, s.car_y],
            [ch * s.car_speed, sh * s.car_speed],
            s.car_r,
            CAR_RGB,
            true,
        ));
        for (i, &g) in s.gates.iter().enumerate() {
            let is_next = i == s.next_gate;
            let (r, col) =
                if is_next { (gate_r * 1.15, GATE_ACTIVE_RGB) } else { (gate_r * 0.75, GATE_INACTIVE_RGB) };
            entities.push(entity(1 + i as u32, "checkpoint", g, [0.0, 0.0], r, col, is_next));
        }
        entities.push(entity(
            10,
            "hazard",
            [s.hazard_x, s.hazard_y],
            [s.hazard_vx, s.hazard_vy],
            s.hazard_r,
            HAZARD_RGB,
            true,
        ));
        self.base.step_info(entities)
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

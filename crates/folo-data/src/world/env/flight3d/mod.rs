//! `flight3d` synthetic 3D environment: first-person perspective canyon / trench run flight game
//! (Star Fox / Trench Run style) with 3D perspective canyon walls, scrolling floor grid, banking
//! horizon roll and pitch, glowing 3D rings to fly through, oncoming 3D obstacle pillars and
//! destructible asteroids, twin blaster fire, and crash termination.
//!
//! Default action space: 6-way discrete (`["noop", "left", "right", "up", "down", "fire"]`);
//! 3D continuous (`["yaw", "pitch", "fire"]`) when `cfg.continuous == Some(true)`.
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt floor ceil round`) and
//! `synthetic::math::sin_cos`.

mod render;

use crate::image::Image;
use crate::world::boxes::FrameBox;
use crate::world::env::{
    EnvBase, EnvConfig, Environment, alloc_next_id, clamp_axis, continuous_space, discrete_space, entity,
    impl_env_common, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};

pub(super) const TRENCH_HALF_W: f32 = 4.6;
pub(super) const TRENCH_H: f32 = 5.8;
const SHIP_MIN_X: f32 = -3.7;
const SHIP_MAX_X: f32 = 3.7;
const SHIP_MIN_Y: f32 = 0.7;
const SHIP_MAX_Y: f32 = 5.0;
const SHIP_RADIUS: f32 = 0.45;
const FORWARD_SPEED: f32 = 1.45;
pub(super) const NEAR_Z: f32 = 0.35;
pub(super) const VIEW_DIST: f32 = 62.0;
const INITIAL_SHIELDS: u32 = 2;

pub(super) const PLAYER_RGB: [u8; 3] = [40, 225, 245];
pub(super) const RING_RGB: [u8; 3] = [45, 245, 230];
pub(super) const PILLAR_RGB: [u8; 3] = [235, 85, 45];
pub(super) const ASTEROID_RGB: [u8; 3] = [245, 175, 50];
pub(super) const BOLT_RGB: [u8; 3] = [215, 250, 65];

#[derive(Clone)]
pub(super) struct Ring {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) z: f32,
    pub(super) r: f32,
    pub(super) passed: bool,
    pub(super) prev_screen: Option<(f32, f32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HazardKind {
    Pillar,
    Asteroid,
}

#[derive(Clone)]
pub(super) struct Hazard {
    pub(super) id: u32,
    pub(super) kind: HazardKind,
    pub(super) x: f32,
    pub(super) y: f32, // for Pillar: height from floor; for Asteroid: center y
    pub(super) z: f32,
    pub(super) r: f32, // half-width for Pillar, radius for Asteroid
    pub(super) active: bool,
    pub(super) passed: bool,
    pub(super) prev_screen: Option<(f32, f32)>,
}

#[derive(Clone)]
pub(super) struct Bolt {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) z: f32,
    pub(super) vz: f32,
    pub(super) prev_screen: Option<(f32, f32)>,
}

#[derive(Clone, Default)]
pub(super) struct FlightState {
    pub(super) shields: u32,
    pub(super) ship_x: f32,
    pub(super) ship_y: f32,
    pub(super) ship_z: f32,
    ship_vx: f32,
    ship_vy: f32,
    pub(super) roll: f32,
    pub(super) pitch: f32,
    fire_cd: u32,
    pub(super) muzzle_flash: u8,
    pub(super) ring_flash: u8,
    pub(super) hit_flash: u8,
    next_ring_z: f32,
    next_hazard_z: f32,
    next_entity_id: u32,
    pub(super) rings: Vec<Ring>,
    pub(super) hazards: Vec<Hazard>,
    pub(super) bolts: Vec<Bolt>,
    pub(super) stars: Vec<(f32, f32, u8)>,
}

/// Interactive first-person 3D canyon / trench flight environment.
#[derive(Clone)]
pub struct Flight3dEnv {
    pub(super) base: EnvBase,
    continuous: bool,
    pub(super) s: FlightState,
}

impl Flight3dEnv {
    /// Creates a new `flight3d` environment (default: 6-way discrete; 3D continuous if `cfg.continuous == Some(true)`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env = Flight3dEnv { base: EnvBase::new(cfg), continuous, s: FlightState::default() };
        env.reset(0);
        env
    }

    fn alloc_id(&mut self) -> u32 {
        alloc_next_id(&mut self.s.next_entity_id, 10)
    }

    fn spawn_ahead(&mut self) {
        while self.s.next_ring_z < self.s.ship_z + VIEW_DIST {
            let z = self.s.next_ring_z;
            let (x, y) = (self.base.rng.uniform(-2.6, 2.6), self.base.rng.uniform(1.6, 4.1));
            let id = self.alloc_id();
            self.s.rings.push(Ring { id, x, y, z, r: 1.30, passed: false, prev_screen: None });
            self.s.next_ring_z += self.base.rng.uniform(15.0, 19.0);
        }

        while self.s.next_hazard_z < self.s.ship_z + VIEW_DIST {
            let z = self.s.next_hazard_z;
            if !self.s.rings.iter().any(|r| (r.z - z).abs() < 4.0) {
                let is_pillar = self.base.rng.chance(0.45);
                let x = if self.base.rng.chance(0.45) {
                    self.base.rng.uniform(-0.85, 0.85)
                } else {
                    self.base.rng.uniform(-3.0, 3.0)
                };
                let id = self.alloc_id();
                let (kind, y, r) = if is_pillar {
                    (HazardKind::Pillar, self.base.rng.uniform(2.8, 4.4), 0.62)
                } else {
                    let y = if x.abs() < 0.9 {
                        self.base.rng.uniform(1.9, 3.3)
                    } else {
                        self.base.rng.uniform(1.3, 4.2)
                    };
                    (HazardKind::Asteroid, y, 0.72)
                };
                self.s.hazards.push(Hazard {
                    id,
                    kind,
                    x,
                    y,
                    z,
                    r,
                    active: true,
                    passed: false,
                    prev_screen: None,
                });
            }
            self.s.next_hazard_z += self.base.rng.uniform(9.5, 13.5);
        }
    }

    fn parse_action(&self, action: &Action) -> (f32, f32, bool) {
        match action {
            Action::Discrete(1) => (-1.0, 0.0, false), // left
            Action::Discrete(2) => (1.0, 0.0, false),  // right
            Action::Discrete(3) => (0.0, 1.0, false),  // up
            Action::Discrete(4) => (0.0, -1.0, false), // down
            Action::Discrete(5) => (0.0, 0.0, true),   // fire
            Action::Discrete(_) => (0.0, 0.0, false),  // noop
            Action::Continuous(v) => (
                clamp_axis(v, 0),
                clamp_axis(v, 1),
                v.get(2).copied().filter(|x| x.is_finite()).unwrap_or(0.0) > 0.25,
            ),
        }
    }
}

impl Environment for Flight3dEnv {
    impl_env_common!("flight3d");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["yaw", "pitch", "fire"], &[-1.0; 3], &[1.0; 3])
        } else {
            discrete_space(&["noop", "left", "right", "up", "down", "fire"])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0xF116_473D);
        let ship_x = self.base.rng.uniform(-0.6, 0.6);
        let ship_y = 2.6 + self.base.rng.uniform(-0.3, 0.3);
        let stars = (0..28)
            .map(|_| {
                (
                    self.base.rng.uniform(0.0, 1.0),
                    self.base.rng.uniform(0.04, 0.48),
                    self.base.rng.uniform(130.0, 235.0) as u8,
                )
            })
            .collect();
        self.s = FlightState {
            shields: INITIAL_SHIELDS,
            ship_x,
            ship_y,
            next_ring_z: 16.0,
            next_hazard_z: 11.5,
            next_entity_id: 10,
            stars,
            ..Default::default()
        };
        self.spawn_ahead();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        let (cmd_x, cmd_y, want_fire) = self.parse_action(action);

        let res = self.base.cfg.resolution;
        let (wf, hf, focal) = (res[0] as f32, res[1] as f32, self.focal());
        let s = &mut self.s;
        let cam = [s.ship_x, s.ship_y, s.ship_z, s.roll, s.pitch];
        let proj_clamped = |p: [f32; 3]| {
            Self::project_point(res, focal, cam, p).map(|(sx, sy, _)| (sx.clamp(0.0, wf), sy.clamp(0.0, hf)))
        };
        for r in &mut s.rings {
            r.prev_screen = proj_clamped([r.x, r.y, r.z]);
        }
        for hz in &mut s.hazards {
            let hy = if hz.kind == HazardKind::Pillar { hz.y * 0.5 } else { hz.y };
            hz.prev_screen = proj_clamped([hz.x, hy, hz.z]);
        }
        for b in &mut s.bolts {
            b.prev_screen = proj_clamped([b.x, b.y, b.z]);
        }

        let (mut events, mut reward, mut done) = (event::NONE, 0.03f32, DoneFlag::Running);

        s.ship_vx = (s.ship_vx * 0.62 + cmd_x * 0.34).clamp(-0.62, 0.62);
        s.ship_vy = (s.ship_vy * 0.62 + cmd_y * 0.30).clamp(-0.54, 0.54);
        let (prev_x, prev_y, prev_z) = (s.ship_x, s.ship_y, s.ship_z);
        s.ship_x += s.ship_vx;
        s.ship_y += s.ship_vy;
        s.ship_z += FORWARD_SPEED;

        let mut wall_hit = false;
        for (pos, vel, lo, hi) in [
            (&mut s.ship_x, &mut s.ship_vx, SHIP_MIN_X, SHIP_MAX_X),
            (&mut s.ship_y, &mut s.ship_vy, SHIP_MIN_Y, SHIP_MAX_Y),
        ] {
            if *pos < lo {
                *pos = lo;
                *vel = vel.max(0.0);
                wall_hit = true;
            } else if *pos > hi {
                *pos = hi;
                *vel = vel.min(0.0);
                wall_hit = true;
            }
        }
        if wall_hit {
            reward -= 0.12;
            events |= event::WALL_BOUNCE;
        }

        let target_roll = (-s.ship_vx * 0.58).clamp(-0.32, 0.32);
        let target_pitch = (s.ship_vy * 0.28).clamp(-0.16, 0.16);
        s.roll += (target_roll - s.roll) * 0.45;
        s.pitch += (target_pitch - s.pitch) * 0.45;
        s.fire_cd = s.fire_cd.saturating_sub(1);
        s.muzzle_flash = s.muzzle_flash.saturating_sub(1);
        s.ring_flash = s.ring_flash.saturating_sub(1);
        s.hit_flash = s.hit_flash.saturating_sub(1);

        if want_fire && s.fire_cd == 0 && s.bolts.len() < 8 {
            for dx in [-0.35f32, 0.35] {
                let id = alloc_next_id(&mut s.next_entity_id, 10);
                s.bolts.push(Bolt {
                    id,
                    x: s.ship_x + dx,
                    y: s.ship_y - 0.12,
                    z: s.ship_z + 1.2,
                    vz: 3.4,
                    prev_screen: None,
                });
            }
            s.fire_cd = 2;
            s.muzzle_flash = 2;
        }

        let mut kept_bolts = Vec::with_capacity(s.bolts.len());
        for mut b in s.bolts.drain(..) {
            let z0 = b.z;
            b.z += b.vz;
            let hit_idx = s.hazards.iter().position(|hz| {
                hz.active && hz.kind == HazardKind::Asteroid && hz.z >= z0 - 0.5 && hz.z <= b.z + 0.5 && {
                    let (dx, dy, hr) = (b.x - hz.x, b.y - hz.y, hz.r + 0.52);
                    dx * dx + dy * dy <= hr * hr
                }
            });
            if let Some(i) = hit_idx {
                s.hazards[i].active = false;
                self.base.award(&mut reward, &mut events, 1.0, event::BRICK_BREAK | event::COLLECT);
            } else if b.z - s.ship_z < VIEW_DIST {
                kept_bolts.push(b);
            }
        }
        s.bolts = kept_bolts;

        let (z_lo, z_hi) = (prev_z + NEAR_Z, s.ship_z + NEAR_Z);
        let z_span = (z_hi - z_lo).max(1e-4);
        let interp = |z: f32| {
            let t = ((z - z_lo) / z_span).clamp(0.0, 1.0);
            (prev_x + (s.ship_x - prev_x) * t, prev_y + (s.ship_y - prev_y) * t)
        };

        for r in &mut s.rings {
            if !r.passed && r.z > z_lo && r.z <= z_hi {
                r.passed = true;
                let (cx, cy) = interp(r.z);
                let (dx, dy, hr) = (cx - r.x, cy - r.y, r.r + SHIP_RADIUS * 0.65);
                if dx * dx + dy * dy <= hr * hr {
                    s.ring_flash = 3;
                    self.base.award(&mut reward, &mut events, 2.0, event::COLLECT | event::GOAL);
                }
            }
        }

        for hz in &mut s.hazards {
            if !hz.active || hz.passed || done != DoneFlag::Running || !(hz.z > z_lo && hz.z <= z_hi) {
                continue;
            }
            hz.passed = true;
            let (cx, cy) = interp(hz.z);
            let collided = match hz.kind {
                HazardKind::Pillar => {
                    (cx - hz.x).abs() <= hz.r + SHIP_RADIUS && cy <= hz.y + SHIP_RADIUS * 0.7
                }
                HazardKind::Asteroid => {
                    let (dx, dy, hr) = (cx - hz.x, cy - hz.y, hz.r + SHIP_RADIUS);
                    dx * dx + dy * dy <= hr * hr
                }
            };
            if collided {
                hz.active = false;
                s.shields = s.shields.saturating_sub(1);
                s.hit_flash = 3;
                let (pen, ev) = if s.shields == 0 {
                    done = DoneFlag::Terminated;
                    (-2.0, event::COLLISION | event::MISS)
                } else {
                    (-0.75, event::COLLISION)
                };
                self.base.award(&mut reward, &mut events, pen, ev);
            }
        }

        s.rings.retain(|r| r.z > z_hi && !r.passed);
        s.hazards.retain(|hz| hz.z > z_hi && hz.active && !hz.passed);
        self.spawn_ahead();

        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        self.render_frame()
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        self.compute_render_boxes()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let (w, h, focal) =
            (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32, self.focal());
        let mut entities = Vec::with_capacity(1 + s.rings.len() + s.hazards.len() + s.bolts.len());
        entities.push(entity(
            0,
            "player",
            [w * 0.5, h * 0.5],
            [0.0, 0.0],
            (w.min(h) * 0.045).max(2.0),
            PLAYER_RGB,
            s.shields > 0,
        ));
        let mut push_proj =
            |id, kind, pos: [f32; 3], prev: Option<(f32, f32)>, r_scale: f32, max_r: f32, col, active| {
                if let Some((sx, sy, dz)) = self.project(pos[0], pos[1], pos[2]) {
                    let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                    let (vx, vy) = prev.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                    entities.push(entity(
                        id,
                        kind,
                        [cx, cy],
                        [vx, vy],
                        (r_scale * focal / dz).clamp(1.0, max_r),
                        col,
                        active,
                    ));
                }
            };
        for r in &s.rings {
            push_proj(r.id, "ring", [r.x, r.y, r.z], r.prev_screen, r.r, w.max(h), RING_RGB, !r.passed);
        }
        for hz in &s.hazards {
            let (hy, kind, col) = match hz.kind {
                HazardKind::Pillar => (hz.y * 0.5, "pillar", PILLAR_RGB),
                HazardKind::Asteroid => (hz.y, "asteroid", ASTEROID_RGB),
            };
            push_proj(
                hz.id,
                kind,
                [hz.x, hy, hz.z],
                hz.prev_screen,
                hz.r,
                w.max(h),
                col,
                hz.active && !hz.passed,
            );
        }
        for b in &s.bolts {
            push_proj(b.id, "bolt", [b.x, b.y, b.z], b.prev_screen, 0.18, 6.0, BOLT_RGB, true);
        }
        self.base.step_info(entities)
    }
}

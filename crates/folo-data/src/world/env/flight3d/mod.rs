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
use crate::rng::Rng;
use crate::world::boxes::FrameBox;
use crate::world::env::{EnvConfig, Environment};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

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

/// Interactive first-person 3D canyon / trench flight environment.
#[derive(Clone)]
pub struct Flight3dEnv {
    pub(super) cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    pub(super) score: f32,
    pub(super) shields: u32,
    last_events: u32,
    done: DoneFlag,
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

impl Flight3dEnv {
    /// Creates a new `flight3d` environment (default: 6-way discrete; 3D continuous if `cfg.continuous == Some(true)`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env = Flight3dEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            shields: INITIAL_SHIELDS,
            last_events: event::NONE,
            done: DoneFlag::Running,
            ship_x: 0.0,
            ship_y: 2.6,
            ship_z: 0.0,
            ship_vx: 0.0,
            ship_vy: 0.0,
            roll: 0.0,
            pitch: 0.0,
            fire_cd: 0,
            muzzle_flash: 0,
            ring_flash: 0,
            hit_flash: 0,
            next_ring_z: 18.0,
            next_hazard_z: 14.0,
            next_entity_id: 10,
            rings: Vec::new(),
            hazards: Vec::new(),
            bolts: Vec::new(),
            stars: Vec::new(),
        };
        env.reset(0);
        env
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.checked_add(1).unwrap_or(10);
        id
    }

    fn spawn_ahead(&mut self) {
        while self.next_ring_z < self.ship_z + VIEW_DIST {
            let z = self.next_ring_z;
            let x = self.rng.uniform(-2.6, 2.6);
            let y = self.rng.uniform(1.6, 4.1);
            let id = self.alloc_id();
            self.rings.push(Ring { id, x, y, z, r: 1.30, passed: false, prev_screen: None });
            self.next_ring_z += self.rng.uniform(15.0, 19.0);
        }

        while self.next_hazard_z < self.ship_z + VIEW_DIST {
            let z = self.next_hazard_z;
            // Avoid spawning directly inside a ring plane.
            let near_ring = self.rings.iter().any(|r| (r.z - z).abs() < 4.0);
            if !near_ring {
                let is_pillar = self.rng.chance(0.45);
                // Bias some hazards toward central lanes so idle/noop flight faces genuine threats.
                let x = if self.rng.chance(0.45) {
                    self.rng.uniform(-0.85, 0.85)
                } else {
                    self.rng.uniform(-3.0, 3.0)
                };
                let id = self.alloc_id();
                if is_pillar {
                    let h = self.rng.uniform(2.8, 4.4);
                    self.hazards.push(Hazard {
                        id,
                        kind: HazardKind::Pillar,
                        x,
                        y: h,
                        z,
                        r: 0.62,
                        active: true,
                        passed: false,
                        prev_screen: None,
                    });
                } else {
                    let y =
                        if x.abs() < 0.9 { self.rng.uniform(1.9, 3.3) } else { self.rng.uniform(1.3, 4.2) };
                    self.hazards.push(Hazard {
                        id,
                        kind: HazardKind::Asteroid,
                        x,
                        y,
                        z,
                        r: 0.72,
                        active: true,
                        passed: false,
                        prev_screen: None,
                    });
                }
            }
            self.next_hazard_z += self.rng.uniform(9.5, 13.5);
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
            Action::Continuous(v) => {
                let sx = v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
                let sy = v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
                let fire = v.get(2).copied().filter(|x| x.is_finite()).unwrap_or(0.0) > 0.25;
                (sx, sy, fire)
            }
        }
    }
}

impl Environment for Flight3dEnv {
    fn name(&self) -> &'static str {
        "flight3d"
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
                dim: 3,
                names: vec!["yaw".into(), "pitch".into(), "fire".into()],
                low: vec![-1.0, -1.0, -1.0],
                high: vec![1.0, 1.0, 1.0],
            }
        } else {
            ActionSpace::Discrete {
                names: vec![
                    "noop".into(),
                    "left".into(),
                    "right".into(),
                    "up".into(),
                    "down".into(),
                    "fire".into(),
                ],
            }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0xF116_473D]);
        self.step_count = 0;
        self.score = 0.0;
        self.shields = INITIAL_SHIELDS;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;
        self.ship_x = self.rng.uniform(-0.6, 0.6);
        self.ship_y = 2.6 + self.rng.uniform(-0.3, 0.3);
        self.ship_z = 0.0;
        self.ship_vx = 0.0;
        self.ship_vy = 0.0;
        self.roll = 0.0;
        self.pitch = 0.0;
        self.fire_cd = 0;
        self.muzzle_flash = 0;
        self.ring_flash = 0;
        self.hit_flash = 0;
        self.next_ring_z = 16.0;
        self.next_hazard_z = 11.5;
        self.next_entity_id = 10;
        self.rings.clear();
        self.hazards.clear();
        self.bolts.clear();

        self.stars.clear();
        for _ in 0..28 {
            let sx = self.rng.uniform(0.0, 1.0);
            let sy = self.rng.uniform(0.04, 0.48);
            let b = (self.rng.uniform(130.0, 235.0)) as u8;
            self.stars.push((sx, sy, b));
        }

        self.spawn_ahead();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        let (cmd_x, cmd_y, want_fire) = self.parse_action(action);

        // Save prior clamped screen projections so entities report accurate frame-to-frame velocities.
        let res = self.cfg.resolution;
        let (wf, hf) = (res[0] as f32, res[1] as f32);
        let focal = self.focal();
        let cam = [self.ship_x, self.ship_y, self.ship_z, self.roll, self.pitch];
        for r in &mut self.rings {
            r.prev_screen = Self::project_point(res, focal, cam, [r.x, r.y, r.z])
                .map(|(sx, sy, _)| (sx.clamp(0.0, wf), sy.clamp(0.0, hf)));
        }
        for hz in &mut self.hazards {
            let hy = if hz.kind == HazardKind::Pillar { hz.y * 0.5 } else { hz.y };
            hz.prev_screen = Self::project_point(res, focal, cam, [hz.x, hy, hz.z])
                .map(|(sx, sy, _)| (sx.clamp(0.0, wf), sy.clamp(0.0, hf)));
        }
        for b in &mut self.bolts {
            b.prev_screen = Self::project_point(res, focal, cam, [b.x, b.y, b.z])
                .map(|(sx, sy, _)| (sx.clamp(0.0, wf), sy.clamp(0.0, hf)));
        }

        let mut events = event::NONE;
        let mut reward = 0.03f32; // small survival progress reward
        let mut done = DoneFlag::Running;

        // Smooth responsive ship kinematics + banking roll & pitch.
        self.ship_vx = (self.ship_vx * 0.62 + cmd_x * 0.34).clamp(-0.62, 0.62);
        self.ship_vy = (self.ship_vy * 0.62 + cmd_y * 0.30).clamp(-0.54, 0.54);
        let (prev_x, prev_y, prev_z) = (self.ship_x, self.ship_y, self.ship_z);
        self.ship_x += self.ship_vx;
        self.ship_y += self.ship_vy;
        self.ship_z += FORWARD_SPEED;

        // Canyon wall / floor boundary bounce.
        let mut wall_hit = false;
        if self.ship_x < SHIP_MIN_X {
            self.ship_x = SHIP_MIN_X;
            self.ship_vx = self.ship_vx.max(0.0);
            wall_hit = true;
        } else if self.ship_x > SHIP_MAX_X {
            self.ship_x = SHIP_MAX_X;
            self.ship_vx = self.ship_vx.min(0.0);
            wall_hit = true;
        }
        if self.ship_y < SHIP_MIN_Y {
            self.ship_y = SHIP_MIN_Y;
            self.ship_vy = self.ship_vy.max(0.0);
            wall_hit = true;
        } else if self.ship_y > SHIP_MAX_Y {
            self.ship_y = SHIP_MAX_Y;
            self.ship_vy = self.ship_vy.min(0.0);
            wall_hit = true;
        }
        if wall_hit {
            reward -= 0.12;
            events |= event::WALL_BOUNCE;
        }

        let target_roll = (-self.ship_vx * 0.58).clamp(-0.32, 0.32);
        let target_pitch = (self.ship_vy * 0.28).clamp(-0.16, 0.16);
        self.roll += (target_roll - self.roll) * 0.45;
        self.pitch += (target_pitch - self.pitch) * 0.45;

        self.fire_cd = self.fire_cd.saturating_sub(1);
        self.muzzle_flash = self.muzzle_flash.saturating_sub(1);
        self.ring_flash = self.ring_flash.saturating_sub(1);
        self.hit_flash = self.hit_flash.saturating_sub(1);

        // Twin blaster firing.
        if want_fire && self.fire_cd == 0 && self.bolts.len() < 8 {
            let id_l = self.alloc_id();
            let id_r = self.alloc_id();
            self.bolts.push(Bolt {
                id: id_l,
                x: self.ship_x - 0.35,
                y: self.ship_y - 0.12,
                z: self.ship_z + 1.2,
                vz: 3.4,
                prev_screen: None,
            });
            self.bolts.push(Bolt {
                id: id_r,
                x: self.ship_x + 0.35,
                y: self.ship_y - 0.12,
                z: self.ship_z + 1.2,
                vz: 3.4,
                prev_screen: None,
            });
            self.fire_cd = 2;
            self.muzzle_flash = 2;
        }

        // Advance blaster bolts and check swept Z hits against destructible asteroids.
        let mut kept_bolts = Vec::with_capacity(self.bolts.len());
        for mut b in self.bolts.drain(..) {
            let z0 = b.z;
            b.z += b.vz;
            let mut hit_idx = None;
            for (i, hz) in self.hazards.iter().enumerate() {
                if !hz.active || hz.kind != HazardKind::Asteroid {
                    continue;
                }
                if hz.z >= z0 - 0.5 && hz.z <= b.z + 0.5 {
                    let dx = b.x - hz.x;
                    let dy = b.y - hz.y;
                    let hr = hz.r + 0.52;
                    if dx * dx + dy * dy <= hr * hr {
                        hit_idx = Some(i);
                        break;
                    }
                }
            }
            if let Some(i) = hit_idx {
                self.hazards[i].active = false;
                reward += 1.0;
                self.score += 1.0;
                events |= event::BRICK_BREAK | event::COLLECT;
            } else if b.z - self.ship_z < VIEW_DIST {
                kept_bolts.push(b);
            }
        }
        self.bolts = kept_bolts;

        // Non-overlapping swept crossing interval aligned with the camera near-plane (`NEAR_Z`).
        let z_lo = prev_z + NEAR_Z;
        let z_hi = self.ship_z + NEAR_Z;
        let z_span = (z_hi - z_lo).max(1e-4);

        // Check rings crossed during `(z_lo, z_hi]` at exact interpolated lateral position.
        for r in &mut self.rings {
            if !r.passed && r.z > z_lo && r.z <= z_hi {
                r.passed = true;
                let t = ((r.z - z_lo) / z_span).clamp(0.0, 1.0);
                let cx = prev_x + (self.ship_x - prev_x) * t;
                let cy = prev_y + (self.ship_y - prev_y) * t;
                let dx = cx - r.x;
                let dy = cy - r.y;
                let hr = r.r + SHIP_RADIUS * 0.65;
                if dx * dx + dy * dy <= hr * hr {
                    reward += 2.0;
                    self.score += 2.0;
                    self.ring_flash = 3;
                    events |= event::COLLECT | event::GOAL;
                }
            }
        }

        // Check hazard collisions crossed during `(z_lo, z_hi]` at exact interpolated lateral position.
        for hz in &mut self.hazards {
            if !hz.active || hz.passed || done != DoneFlag::Running {
                continue;
            }
            if hz.z > z_lo && hz.z <= z_hi {
                hz.passed = true;
                let t = ((hz.z - z_lo) / z_span).clamp(0.0, 1.0);
                let cx = prev_x + (self.ship_x - prev_x) * t;
                let cy = prev_y + (self.ship_y - prev_y) * t;
                let collided = match hz.kind {
                    HazardKind::Pillar => {
                        (cx - hz.x).abs() <= hz.r + SHIP_RADIUS && cy <= hz.y + SHIP_RADIUS * 0.7
                    }
                    HazardKind::Asteroid => {
                        let dx = cx - hz.x;
                        let dy = cy - hz.y;
                        let hr = hz.r + SHIP_RADIUS;
                        dx * dx + dy * dy <= hr * hr
                    }
                };
                if collided {
                    hz.active = false;
                    self.shields = self.shields.saturating_sub(1);
                    self.hit_flash = 3;
                    events |= event::COLLISION;
                    if self.shields == 0 {
                        reward -= 2.0;
                        self.score -= 2.0;
                        events |= event::MISS;
                        done = DoneFlag::Terminated;
                    } else {
                        reward -= 0.75;
                        self.score -= 0.75;
                    }
                }
            }
        }

        // Prune passed objects strictly at the near plane so nothing behind the camera can persist.
        self.rings.retain(|r| r.z > z_hi && !r.passed);
        self.hazards.retain(|hz| hz.z > z_hi && hz.active && !hz.passed);
        self.spawn_ahead();

        if done == DoneFlag::Running && self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }
        self.last_events = events;
        self.done = done;
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        self.render_frame()
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        self.compute_render_boxes()
    }

    fn state_info(&self) -> StepInfo {
        let w = self.cfg.resolution[0] as f32;
        let h = self.cfg.resolution[1] as f32;
        let focal = self.focal();
        let mut entities = Vec::with_capacity(1 + self.rings.len() + self.hazards.len() + self.bolts.len());

        entities.push(EntityState {
            id: 0,
            kind: "player".into(),
            x: w * 0.5,
            y: h * 0.5,
            vx: 0.0,
            vy: 0.0,
            radius: (w.min(h) * 0.045).max(2.0),
            color_rgb: PLAYER_RGB,
            active: self.shields > 0,
        });

        for r in &self.rings {
            if let Some((sx, sy, dz)) = self.project(r.x, r.y, r.z) {
                let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                let (vx, vy) = r.prev_screen.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                entities.push(EntityState {
                    id: r.id,
                    kind: "ring".into(),
                    x: cx,
                    y: cy,
                    vx,
                    vy,
                    radius: (r.r * focal / dz).clamp(1.0, w.max(h)),
                    color_rgb: RING_RGB,
                    active: !r.passed,
                });
            }
        }

        for hz in &self.hazards {
            let hy = if hz.kind == HazardKind::Pillar { hz.y * 0.5 } else { hz.y };
            if let Some((sx, sy, dz)) = self.project(hz.x, hy, hz.z) {
                let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                let (vx, vy) = hz.prev_screen.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                let (kind, col) = match hz.kind {
                    HazardKind::Pillar => ("pillar", PILLAR_RGB),
                    HazardKind::Asteroid => ("asteroid", ASTEROID_RGB),
                };
                entities.push(EntityState {
                    id: hz.id,
                    kind: kind.into(),
                    x: cx,
                    y: cy,
                    vx,
                    vy,
                    radius: (hz.r * focal / dz).clamp(1.0, w.max(h)),
                    color_rgb: col,
                    active: hz.active && !hz.passed,
                });
            }
        }

        for b in &self.bolts {
            if let Some((sx, sy, dz)) = self.project(b.x, b.y, b.z) {
                let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                let (vx, vy) = b.prev_screen.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                entities.push(EntityState {
                    id: b.id,
                    kind: "bolt".into(),
                    x: cx,
                    y: cy,
                    vx,
                    vy,
                    radius: (0.18 * focal / dz).clamp(1.0, 6.0),
                    color_rgb: BOLT_RGB,
                    active: true,
                });
            }
        }

        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

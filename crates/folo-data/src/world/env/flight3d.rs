//! `flight3d` synthetic 3D environment: first-person perspective canyon / trench run flight game
//! (Star Fox / Trench Run style) with 3D perspective canyon walls, scrolling floor grid, banking
//! horizon roll and pitch, glowing 3D rings to fly through, oncoming 3D obstacle pillars and
//! destructible asteroids, twin blaster fire, and crash termination.
//!
//! Default action space: 6-way discrete (`["noop", "left", "right", "up", "down", "fire"]`);
//! 3D continuous (`["yaw", "pitch", "fire"]`) when `cfg.continuous == Some(true)`.
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt floor ceil round`) and
//! `synthetic::math::sin_cos`.

use crate::buffers;
use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::math;
use crate::world::env::{EnvConfig, Environment, fill_rect_u8 as fill_rect, lerp_rgb_u8 as lerp_rgb};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

const TRENCH_HALF_W: f32 = 4.6;
const TRENCH_H: f32 = 5.8;
const SHIP_MIN_X: f32 = -3.7;
const SHIP_MAX_X: f32 = 3.7;
const SHIP_MIN_Y: f32 = 0.7;
const SHIP_MAX_Y: f32 = 5.0;
const SHIP_RADIUS: f32 = 0.45;
const FORWARD_SPEED: f32 = 1.45;
const NEAR_Z: f32 = 0.35;
const VIEW_DIST: f32 = 62.0;
const INITIAL_SHIELDS: u32 = 2;

const PLAYER_RGB: [u8; 3] = [40, 225, 245];
const RING_RGB: [u8; 3] = [45, 245, 230];
const PILLAR_RGB: [u8; 3] = [235, 85, 45];
const ASTEROID_RGB: [u8; 3] = [245, 175, 50];
const BOLT_RGB: [u8; 3] = [215, 250, 65];

#[derive(Clone)]
struct Ring {
    id: u32,
    x: f32,
    y: f32,
    z: f32,
    r: f32,
    passed: bool,
    prev_screen: Option<(f32, f32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HazardKind {
    Pillar,
    Asteroid,
}

#[derive(Clone)]
struct Hazard {
    id: u32,
    kind: HazardKind,
    x: f32,
    y: f32, // for Pillar: height from floor; for Asteroid: center y
    z: f32,
    r: f32, // half-width for Pillar, radius for Asteroid
    active: bool,
    passed: bool,
    prev_screen: Option<(f32, f32)>,
}

#[derive(Clone)]
struct Bolt {
    id: u32,
    x: f32,
    y: f32,
    z: f32,
    vz: f32,
    prev_screen: Option<(f32, f32)>,
}

/// Interactive first-person 3D canyon / trench flight environment.
#[derive(Clone)]
pub struct Flight3dEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    shields: u32,
    last_events: u32,
    done: DoneFlag,
    ship_x: f32,
    ship_y: f32,
    ship_z: f32,
    ship_vx: f32,
    ship_vy: f32,
    roll: f32,
    pitch: f32,
    fire_cd: u32,
    muzzle_flash: u8,
    ring_flash: u8,
    hit_flash: u8,
    next_ring_z: f32,
    next_hazard_z: f32,
    next_entity_id: u32,
    rings: Vec<Ring>,
    hazards: Vec<Hazard>,
    bolts: Vec<Bolt>,
    stars: Vec<(f32, f32, u8)>,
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

    fn focal(&self) -> f32 {
        (self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32) * 0.78
    }

    fn project_point(res: [u32; 2], focal: f32, cam: [f32; 5], pt: [f32; 3]) -> Option<(f32, f32, f32)> {
        let [sx_c, sy_c, sz_c, roll, pitch] = cam;
        let dz = pt[2] - sz_c;
        if dz <= NEAR_Z {
            return None;
        }
        let (w, h) = (res[0] as f32, res[1] as f32);
        let (dx, dy) = (pt[0] - sx_c, pt[1] - sy_c);
        let (sr, cr) = math::sin_cos(roll);
        let (rx, ry) = (dx * cr - dy * sr, dx * sr + dy * cr);
        Some((w * 0.5 + (rx / dz) * focal, h * 0.5 - ((ry / dz) - pitch) * focal, dz))
    }

    /// Projects a 3D world point `(wx, wy, wz)` into screen pixels `(sx, sy, dz)`.
    fn project(&self, wx: f32, wy: f32, wz: f32) -> Option<(f32, f32, f32)> {
        Self::project_point(
            self.cfg.resolution,
            self.focal(),
            [self.ship_x, self.ship_y, self.ship_z, self.roll, self.pitch],
            [wx, wy, wz],
        )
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
        let w = self.cfg.resolution[0] as usize;
        let h = self.cfg.resolution[1] as usize;
        let wf = w as f32;
        let hf = h as f32;
        let cx = wf * 0.5;
        let cy = hf * 0.5;
        let focal = self.focal();
        let inv_focal = 1.0 / focal;
        let (sr, cr) = math::sin_cos(self.roll);
        let fog_col = [26u8, 22, 44];

        let len = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("flight3d image size overflow");
        let mut data = buffers::scratch(len);

        // 1. Exact analytical 3D ray-vs-canyon background (sky, terraced walls, scrolling perspective floor grid).
        for y in 0..h {
            let ny = (cy - (y as f32 + 0.5)) * inv_focal + self.pitch;
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let nx = (x as f32 + 0.5 - cx) * inv_focal;
                // Un-roll camera ray into world-aligned trench space.
                let dx = nx * cr + ny * sr;
                let dy = -nx * sr + ny * cr;

                let t_floor = if dy < -1e-4 { self.ship_y / (-dy) } else { f32::INFINITY };
                let t_wall = if dx < -1e-4 {
                    (-TRENCH_HALF_W - self.ship_x) / dx
                } else if dx > 1e-4 {
                    (TRENCH_HALF_W - self.ship_x) / dx
                } else {
                    f32::INFINITY
                };

                let wall_y = if t_wall.is_finite() { self.ship_y + t_wall * dy } else { -1.0 };
                let hits_wall = t_wall < t_floor && t_wall < VIEW_DIST && (0.0..=TRENCH_H).contains(&wall_y);
                let hits_floor = !hits_wall && t_floor < VIEW_DIST;

                *px = if hits_floor {
                    let wx = self.ship_x + t_floor * dx;
                    let wz = self.ship_z + t_floor;
                    let gx = (wx * 0.5).rem_euclid(1.0);
                    let gz = (wz * 0.28).rem_euclid(1.0);
                    let is_grid = gx < 0.07 || gx > 0.93 || gz < 0.08 || gz > 0.92;
                    let base = if is_grid {
                        [52, 165, 195]
                    } else if ((wx.floor() as i32 + (wz * 0.28).floor() as i32) & 1) == 0 {
                        [32, 28, 52]
                    } else {
                        [24, 21, 42]
                    };
                    let fog = 1.0 / (1.0 + t_floor * t_floor * 0.0022);
                    lerp_rgb(fog_col, base, fog)
                } else if hits_wall {
                    let wz = self.ship_z + t_wall;
                    let band = (wall_y * 1.15).floor() as i32;
                    let rib = (wz * 0.22).rem_euclid(1.0) < 0.09;
                    let rim_beacon = wall_y > TRENCH_H - 0.32 && (wz * 0.22).rem_euclid(1.0) < 0.35;
                    let base = if rim_beacon {
                        [248, 178, 68]
                    } else if rib {
                        [98, 50, 44]
                    } else if band & 1 == 0 {
                        [156, 78, 56]
                    } else {
                        [126, 62, 50]
                    };
                    let side_k = if dx > 0.0 { 1.0 } else { 0.84 };
                    let fog = (1.0 / (1.0 + t_wall * t_wall * 0.0020)) * side_k;
                    lerp_rgb(fog_col, base, fog.clamp(0.0, 1.0))
                } else {
                    // Twilight canyon sky gradient above the trench horizon.
                    let sky_t = (dy * 1.8).clamp(0.0, 1.0);
                    lerp_rgb([62, 38, 86], [10, 14, 34], sky_t)
                };
            }
        }

        // Faint starfield in upper sky.
        for &(ux, uy, b) in &self.stars {
            let sx = ((ux * wf) as usize).min(w.saturating_sub(1));
            let sy = ((uy * hf) as usize).min(h.saturating_sub(1));
            let off = (sy * w + sx) * 3;
            if data[off] < 65 && data[off + 1] < 50 {
                data[off] = b.saturating_sub(25);
                data[off + 1] = b.saturating_sub(12);
                data[off + 2] = b;
            }
        }

        // 2. Depth-sort 3D objects back-to-front by Z distance.
        #[derive(Clone, Copy)]
        enum Obj {
            Ring(usize),
            Hazard(usize),
            Bolt(usize),
        }
        let mut draw_list: Vec<(f32, Obj)> =
            Vec::with_capacity(self.rings.len() + self.hazards.len() + self.bolts.len());
        for (i, r) in self.rings.iter().enumerate() {
            if !r.passed && r.z > self.ship_z + NEAR_Z {
                draw_list.push((r.z - self.ship_z, Obj::Ring(i)));
            }
        }
        for (i, hz) in self.hazards.iter().enumerate() {
            if hz.active && !hz.passed && hz.z > self.ship_z + NEAR_Z {
                draw_list.push((hz.z - self.ship_z, Obj::Hazard(i)));
            }
        }
        for (i, b) in self.bolts.iter().enumerate() {
            if b.z > self.ship_z + NEAR_Z {
                draw_list.push((b.z - self.ship_z, Obj::Bolt(i)));
            }
        }
        draw_list.sort_by(|a, b| b.0.total_cmp(&a.0));

        for &(_, obj) in &draw_list {
            match obj {
                Obj::Ring(idx) => {
                    let r = &self.rings[idx];
                    let Some((sx, sy, dz)) = self.project(r.x, r.y, r.z) else {
                        continue;
                    };
                    let outer_r = (r.r * focal / dz).clamp(2.0, wf.max(hf));
                    let inner_r = outer_r * 0.72;
                    let fog = 1.0 / (1.0 + dz * dz * 0.0018);
                    let ring_col = lerp_rgb(fog_col, RING_RGB, fog);
                    let rim_col = lerp_rgb(fog_col, [250, 240, 125], fog);
                    let x0 = ((sx - outer_r - 1.0).floor() as isize).max(0) as usize;
                    let x1 = ((sx + outer_r + 1.0).ceil() as isize).min(w as isize).max(0) as usize;
                    let y0 = ((sy - outer_r - 1.0).floor() as isize).max(0) as usize;
                    let y1 = ((sy + outer_r + 1.0).ceil() as isize).min(h as isize).max(0) as usize;
                    let outer2 = outer_r * outer_r;
                    let inner2 = inner_r * inner_r;
                    let mid2 = (outer_r * 0.86) * (outer_r * 0.86);
                    for py in y0..y1 {
                        let dy = py as f32 + 0.5 - sy;
                        for px in x0..x1 {
                            let dx = px as f32 + 0.5 - sx;
                            let d2 = dx * dx + dy * dy;
                            if d2 <= outer2 && d2 >= inner2 {
                                let col = if d2 >= mid2 { rim_col } else { ring_col };
                                let off = (py * w + px) * 3;
                                data[off] = col[0];
                                data[off + 1] = col[1];
                                data[off + 2] = col[2];
                            }
                        }
                    }
                }
                Obj::Hazard(idx) => {
                    let hz = &self.hazards[idx];
                    match hz.kind {
                        HazardKind::Pillar => {
                            let Some((bx, by, dz)) = self.project(hz.x, 0.0, hz.z) else {
                                continue;
                            };
                            let Some((tx, ty, _)) = self.project(hz.x, hz.y, hz.z) else {
                                continue;
                            };
                            let hw = (hz.r * focal / dz).max(1.5);
                            let fog = 1.0 / (1.0 + dz * dz * 0.0020);
                            let col_a = lerp_rgb(fog_col, PILLAR_RGB, fog);
                            let col_b = lerp_rgb(fog_col, [120, 36, 32], fog);
                            let col_hi = lerp_rgb(fog_col, [252, 200, 75], fog);
                            let y_top = ty.min(by);
                            let y_bot = ty.max(by);
                            let y0 = (y_top.floor() as isize).max(0) as usize;
                            let y1 = (y_bot.ceil() as isize).min(h as isize).max(0) as usize;
                            let span_y = (y_bot - y_top).max(1.0);
                            for py in y0..y1 {
                                let t = ((py as f32 + 0.5 - y_top) / span_y).clamp(0.0, 1.0);
                                let cx_row = tx + (bx - tx) * t;
                                let x0 = ((cx_row - hw).floor() as isize).max(0) as usize;
                                let x1 = ((cx_row + hw).ceil() as isize).min(w as isize).max(0) as usize;
                                let stripe = ((t * 6.0).floor() as i32) & 1 == 0;
                                for px in x0..x1 {
                                    let u = ((px as f32 + 0.5 - (cx_row - hw)) / (2.0 * hw)).clamp(0.0, 1.0);
                                    let col = if u < 0.14 || u > 0.86 {
                                        col_b
                                    } else if t < 0.12 {
                                        col_hi
                                    } else if stripe {
                                        col_a
                                    } else {
                                        col_b
                                    };
                                    let off = (py * w + px) * 3;
                                    data[off] = col[0];
                                    data[off + 1] = col[1];
                                    data[off + 2] = col[2];
                                }
                            }
                        }
                        HazardKind::Asteroid => {
                            let Some((sx, sy, dz)) = self.project(hz.x, hz.y, hz.z) else {
                                continue;
                            };
                            let rad = (hz.r * focal / dz).clamp(2.0, wf.max(hf) * 0.6);
                            let fog = 1.0 / (1.0 + dz * dz * 0.0020);
                            let body = lerp_rgb(fog_col, ASTEROID_RGB, fog);
                            let shade = lerp_rgb(fog_col, [145, 76, 30], fog);
                            let core = lerp_rgb(fog_col, [255, 75, 55], fog);
                            let x0 = ((sx - rad).floor() as isize).max(0) as usize;
                            let x1 = ((sx + rad).ceil() as isize).min(w as isize).max(0) as usize;
                            let y0 = ((sy - rad).floor() as isize).max(0) as usize;
                            let y1 = ((sy + rad).ceil() as isize).min(h as isize).max(0) as usize;
                            for py in y0..y1 {
                                let dy = (py as f32 + 0.5 - sy) / rad;
                                for px in x0..x1 {
                                    let dx = (px as f32 + 0.5 - sx) / rad;
                                    // Octahedral diamond silhouette for crisp 3D asteroid/drone look.
                                    let oct = dx.abs() + dy.abs();
                                    let r2 = dx * dx + dy * dy;
                                    if oct <= 1.24 && r2 <= 1.0 {
                                        let col = if r2 < 0.16 {
                                            core
                                        } else if dx + dy > 0.25 {
                                            shade
                                        } else {
                                            body
                                        };
                                        let off = (py * w + px) * 3;
                                        data[off] = col[0];
                                        data[off + 1] = col[1];
                                        data[off + 2] = col[2];
                                    }
                                }
                            }
                        }
                    }
                }
                Obj::Bolt(idx) => {
                    let b = &self.bolts[idx];
                    let Some((sx, sy, dz)) = self.project(b.x, b.y, b.z) else {
                        continue;
                    };
                    let rad = (0.18 * focal / dz).clamp(1.0, 5.0);
                    let x0 = ((sx - rad).floor() as isize).max(0) as usize;
                    let x1 = ((sx + rad).ceil() as isize).min(w as isize).max(0) as usize;
                    let y0 = ((sy - rad).floor() as isize).max(0) as usize;
                    let y1 = ((sy + rad).ceil() as isize).min(h as isize).max(0) as usize;
                    fill_rect(&mut data, [w, h], [x0, y0, x1, y1], BOLT_RGB);
                }
            }
        }

        // 3. First-person targeting reticle + subtle cockpit wing tips + HUD.
        let dims = [w, h];
        let (cxi, cyi) = (w / 2, h / 2);
        let ret_r = (w.min(h) / 14).max(3);
        let ret_col = if self.ring_flash > 0 { [120, 255, 210] } else { PLAYER_RGB };
        fill_rect(
            &mut data,
            dims,
            [cxi.saturating_sub(ret_r), cyi, cxi.saturating_sub(ret_r / 2), cyi + 1],
            ret_col,
        );
        fill_rect(&mut data, dims, [cxi + (ret_r / 2).max(1), cyi, cxi + ret_r + 1, cyi + 1], ret_col);
        fill_rect(
            &mut data,
            dims,
            [cxi, cyi.saturating_sub(ret_r), cxi + 1, cyi.saturating_sub(ret_r / 2)],
            ret_col,
        );
        fill_rect(&mut data, dims, [cxi, cyi + (ret_r / 2).max(1), cxi + 1, cyi + ret_r + 1], ret_col);

        // Cockpit nose/wing struts at bottom corners (banked subtly with roll).
        let (strut_w, strut_h) = ((w / 6).max(4), (h / 10).max(3));
        let bank_px = (self.roll * hf * 0.10).round() as isize;
        let ly = (h as isize - strut_h as isize + bank_px).clamp(0, h as isize) as usize;
        let ry = (h as isize - strut_h as isize - bank_px).clamp(0, h as isize) as usize;
        fill_rect(&mut data, dims, [0, ly, strut_w, h], [32, 40, 56]);
        fill_rect(&mut data, dims, [w.saturating_sub(strut_w), ry, w, h], [32, 40, 56]);
        if self.muzzle_flash > 0 {
            fill_rect(
                &mut data,
                dims,
                [strut_w.saturating_sub(2), ly, strut_w + 2, (ly + 3).min(h)],
                BOLT_RGB,
            );
            fill_rect(
                &mut data,
                dims,
                [
                    w.saturating_sub(strut_w + 2),
                    ry,
                    w.saturating_sub(strut_w.saturating_sub(2)),
                    (ry + 3).min(h),
                ],
                BOLT_RGB,
            );
        }

        // Top HUD: shield pips + score progress bar.
        let (hud_h, pad) = ((h / 16).max(3), (w / 32).max(2));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [10, 12, 22]);
        let pip_w = (w / 14).max(3);
        for i in 0..self.shields as usize {
            let x0 = pad + i * (pip_w + 2);
            fill_rect(&mut data, dims, [x0, 1, x0 + pip_w, hud_h], PLAYER_RGB);
        }
        let bar_x0 = w / 3;
        let bar_w = w.saturating_sub(bar_x0 + pad);
        if bar_w >= 4 {
            fill_rect(&mut data, dims, [bar_x0, 1, bar_x0 + bar_w, hud_h], [28, 34, 48]);
            let fill = (bar_w as f32 * (self.score.max(0.0) / 14.0).clamp(0.0, 1.0)).round() as usize;
            fill_rect(&mut data, dims, [bar_x0, 1, bar_x0 + fill, hud_h], RING_RGB);
        }

        if self.hit_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            fill_rect(&mut data, dims, [0, hud_h + 2, b, h], [235, 55, 55]);
            fill_rect(&mut data, dims, [w.saturating_sub(b), hud_h + 2, w, h], [235, 55, 55]);
        }

        Image { width: w as u32, height: h as u32, data }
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

//! `fps3d` synthetic 3D environment: first-person Doom/Wolfenstein-style DDA raycaster in a multi-room
//! corridor arena with textured depth-fogged walls, perspective-tiled floor, Z-buffered 3D billboard
//! enemies, plasma projectiles, health/ammo pickups, blaster viewmodel, crosshair, and minimal HUD.
//!
//! Default action space: 8-way discrete (`["noop", "forward", "back", "turn_left", "turn_right",
//! "strafe_left", "strafe_right", "fire"]`); continuous 4D (`["forward", "strafe", "turn", "fire"]`)
//! when `cfg.continuous == Some(true)`.
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt floor ceil round rem_euclid`) and
//! `synthetic::math::sin_cos`.

use crate::buffers;
use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::math;
use crate::world::env::{EnvConfig, Environment, fill_rect_u8 as fill_rect, lerp_rgb_u8 as lerp_rgb};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};
use std::f32::consts::TAU;

/// Map grid width in cells.
pub const MAP_W: usize = 12;
/// Map grid height in cells.
pub const MAP_H: usize = 12;
/// Player collision radius in map units.
pub const PLAYER_RADIUS: f32 = 0.25;

/// Multi-room corridor arena: `0` = open, `1` = slate panel, `2` = rust industrial, `3` = teal bulkhead.
const MAP_GRID: [[u8; MAP_W]; MAP_H] = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 1],
    [1, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 1],
    [1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 1],
    [1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
];

/// Returns `true` if cell `(gx, gy)` is inside the `fps3d` arena and walkable.
#[inline]
pub fn is_map_open(gx: i32, gy: i32) -> bool {
    gx >= 0 && gy >= 0 && gx < MAP_W as i32 && gy < MAP_H as i32 && MAP_GRID[gy as usize][gx as usize] == 0
}

#[inline]
fn wall_at(gx: i32, gy: i32) -> u8 {
    if gx < 0 || gy < 0 || gx >= MAP_W as i32 || gy >= MAP_H as i32 {
        1
    } else {
        MAP_GRID[gy as usize][gx as usize]
    }
}

const FOV_PLANE: f32 = 0.66;
const ENEMY_RADIUS: f32 = 0.30;
const PROJ_RADIUS: f32 = 0.14;
const PICKUP_RADIUS: f32 = 0.24;
const MAX_HP: i32 = 100;
const MAX_AMMO: u32 = 24;
const TURN_STEP: f32 = 0.18;

const PLAYER_RGB: [u8; 3] = [45, 220, 245];
const ENEMY_RGB: [u8; 3] = [235, 55, 65];
const PROJ_RGB: [u8; 3] = [245, 70, 235];
const HEALTH_RGB: [u8; 3] = [55, 235, 110];
const AMMO_RGB: [u8; 3] = [60, 210, 250];
const FOG_RGB: [u8; 3] = [14, 18, 28];

#[derive(Clone)]
struct Enemy {
    id: u32,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    hp: i32,
    fire_cd: u32,
    contact_cd: u32,
    flash: u8,
    strafe_sign: f32,
}

impl Enemy {
    fn new(id: u32, (x, y): (f32, f32), fire_cd: u32, strafe_sign: f32) -> Self {
        Enemy { id, x, y, vx: 0.0, vy: 0.0, hp: 2, fire_cd, contact_cd: 0, flash: 0, strafe_sign }
    }
}

#[derive(Clone)]
struct Projectile {
    id: u32,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PickupKind {
    Health,
    Ammo,
}

#[derive(Clone)]
struct Pickup {
    id: u32,
    kind: PickupKind,
    x: f32,
    y: f32,
    active: bool,
}

#[derive(Clone, Copy)]
enum SpriteKind {
    Enemy { hp: i32, flash: bool },
    Projectile,
    Health,
    Ammo,
}

/// Interactive first-person 3D DDA raycaster environment.
#[derive(Clone)]
pub struct Fps3dEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    last_events: u32,
    done: DoneFlag,
    px: f32,
    py: f32,
    pvx: f32,
    pvy: f32,
    yaw: f32,
    prev_aim_x: f32,
    prev_aim_y: f32,
    hp: i32,
    ammo: u32,
    ammo_regen_tick: u32,
    fire_cd: u32,
    muzzle_timer: u8,
    damage_flash: u8,
    next_entity_id: u32,
    enemies: Vec<Enemy>,
    projectiles: Vec<Projectile>,
    pickups: Vec<Pickup>,
}

impl Fps3dEnv {
    /// Creates a new `fps3d` environment (default: 8-way discrete; 4D continuous if `cfg.continuous == Some(true)`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env = Fps3dEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            px: 2.5,
            py: 5.5,
            pvx: 0.0,
            pvy: 0.0,
            yaw: 0.0,
            prev_aim_x: 3.0,
            prev_aim_y: 5.5,
            hp: MAX_HP,
            ammo: 16,
            ammo_regen_tick: 0,
            fire_cd: 0,
            muzzle_timer: 0,
            damage_flash: 0,
            next_entity_id: 30,
            enemies: Vec::new(),
            projectiles: Vec::new(),
            pickups: Vec::new(),
        };
        env.reset(0);
        env
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.checked_add(1).unwrap_or(30);
        id
    }

    fn collides_wall(x: f32, y: f32, r: f32) -> bool {
        for gy in (y - r).floor() as i32..=(y + r).floor() as i32 {
            for gx in (x - r).floor() as i32..=(x + r).floor() as i32 {
                if !is_map_open(gx, gy) {
                    return true;
                }
            }
        }
        false
    }

    fn try_move(x: f32, y: f32, dx: f32, dy: f32, r: f32) -> (f32, f32, bool) {
        let (mut nx, mut ny, mut bumped) = (x, y, false);
        if !Self::collides_wall(x + dx, y, r) {
            nx = x + dx;
        } else if dx.abs() > 1e-5 {
            bumped = true;
        }
        if !Self::collides_wall(nx, y + dy, r) {
            ny = y + dy;
        } else if dy.abs() > 1e-5 {
            bumped = true;
        }
        (nx, ny, bumped)
    }

    /// Casts a DDA ray from `(ox, oy)` along `(rdx, rdy)` and returns `(perp_dist, wall_id, side, wall_u)`.
    fn cast_ray(ox: f32, oy: f32, rdx: f32, rdy: f32) -> (f32, u8, u8, f32) {
        let (mut map_x, mut map_y) = (ox.floor() as i32, oy.floor() as i32);
        let delta_x = if rdx.abs() < 1e-7 { 1e30 } else { (1.0 / rdx).abs() };
        let delta_y = if rdy.abs() < 1e-7 { 1e30 } else { (1.0 / rdy).abs() };
        let (step_x, mut side_x) = if rdx < 0.0 {
            (-1, (ox - map_x as f32) * delta_x)
        } else {
            (1, (map_x as f32 + 1.0 - ox) * delta_x)
        };
        let (step_y, mut side_y) = if rdy < 0.0 {
            (-1, (oy - map_y as f32) * delta_y)
        } else {
            (1, (map_y as f32 + 1.0 - oy) * delta_y)
        };
        let (mut side, mut wall) = (0u8, 1u8);
        for _ in 0..32 {
            if side_x < side_y {
                side_x += delta_x;
                map_x += step_x;
                side = 0;
            } else {
                side_y += delta_y;
                map_y += step_y;
                side = 1;
            }
            let cell = wall_at(map_x, map_y);
            if cell != 0 {
                wall = cell;
                break;
            }
        }
        let dist = if side == 0 { (side_x - delta_x).max(0.05) } else { (side_y - delta_y).max(0.05) };
        let hit_pos = if side == 0 { oy + dist * rdy } else { ox + dist * rdx };
        (dist, wall, side, hit_pos - hit_pos.floor())
    }

    pub(crate) fn cast_ray_dist(ox: f32, oy: f32, rdx: f32, rdy: f32) -> f32 {
        Self::cast_ray(ox, oy, rdx, rdy).0
    }

    pub(crate) fn has_line_of_sight(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
        let (dx, dy) = (bx - ax, by - ay);
        let dist = (dx * dx + dy * dy).sqrt();
        dist < 1e-4 || Self::cast_ray(ax, ay, dx / dist, dy / dist).0 + 0.02 >= dist
    }

    fn parse_action(&self, action: &Action) -> (f32, f32, f32, bool) {
        match action {
            Action::Discrete(1) => (1.0, 0.0, 0.0, false),
            Action::Discrete(2) => (-1.0, 0.0, 0.0, false),
            Action::Discrete(3) => (0.0, 0.0, -1.0, false),
            Action::Discrete(4) => (0.0, 0.0, 1.0, false),
            Action::Discrete(5) => (0.0, -1.0, 0.0, false),
            Action::Discrete(6) => (0.0, 1.0, 0.0, false),
            Action::Discrete(7) => (0.0, 0.0, 0.0, true),
            Action::Discrete(_) => (0.0, 0.0, 0.0, false),
            Action::Continuous(v) => {
                let get = |i: usize| v.get(i).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
                (get(0).clamp(-1.0, 1.0), get(1).clamp(-1.0, 1.0), get(2).clamp(-1.0, 1.0), get(3) > 0.25)
            }
        }
    }

    fn sample_open_spot(&mut self, min_dist: f32, existing: &[(f32, f32)]) -> (f32, f32) {
        for _ in 0..80 {
            let gx = 1 + self.rng.below(MAP_W - 2) as i32;
            let gy = 1 + self.rng.below(MAP_H - 2) as i32;
            if !is_map_open(gx, gy) {
                continue;
            }
            let x = gx as f32 + 0.5 + self.rng.uniform(-0.14, 0.14);
            let y = gy as f32 + 0.5 + self.rng.uniform(-0.14, 0.14);
            if Self::collides_wall(x, y, ENEMY_RADIUS + 0.04) {
                continue;
            }
            if (x - self.px) * (x - self.px) + (y - self.py) * (y - self.py) < min_dist * min_dist {
                continue;
            }
            if existing.iter().any(|&(ex, ey)| (x - ex) * (x - ex) + (y - ey) * (y - ey) < 2.2) {
                continue;
            }
            return (x, y);
        }
        (6.5, 5.5)
    }

    fn target_in_crosshair(&self) -> Option<usize> {
        let (sy, cy) = math::sin_cos(self.yaw);
        let wall_dist = Self::cast_ray_dist(self.px, self.py, cy, sy);
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.enemies.iter().enumerate() {
            if e.hp <= 0 {
                continue;
            }
            let (dx, dy) = (e.x - self.px, e.y - self.py);
            let fwd = dx * cy + dy * sy;
            if fwd <= 0.15 || fwd >= wall_dist + 0.12 {
                continue;
            }
            let lat = (-dx * sy + dy * cy).abs();
            // Aim cone strictly exceeds half a discrete turn step (`0.09` rad) at every distance.
            let hit_half = ENEMY_RADIUS + 0.12 + fwd * 0.105;
            if lat <= hit_half
                && Self::has_line_of_sight(self.px, self.py, e.x, e.y)
                && best.is_none_or(|(_, bd)| fwd < bd)
            {
                best = Some((i, fwd));
            }
        }
        best.map(|(i, _)| i)
    }
}

#[inline]
fn shade_rgb(base: [u8; 3], factor: f32) -> [u8; 3] {
    let k = factor.clamp(0.0, 1.35);
    [
        (base[0] as f32 * k).round().clamp(0.0, 255.0) as u8,
        (base[1] as f32 * k).round().clamp(0.0, 255.0) as u8,
        (base[2] as f32 * k).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn sprite_pixel(kind: SpriteKind, ax: f32, v: f32) -> Option<[u8; 3]> {
    match kind {
        SpriteKind::Enemy { hp, flash } => {
            let in_body = (v < 0.28 && ax < 0.48)
                || ((0.26..0.76).contains(&v) && ax < 0.84)
                || (v >= 0.74 && ax > 0.14 && ax < 0.68);
            if !in_body {
                None
            } else if flash {
                Some([255, 245, 220])
            } else if (0.10..0.20).contains(&v) && ax > 0.08 && ax < 0.36 {
                Some([255, 232, 68])
            } else if (0.42..0.58).contains(&v) && ax < 0.26 {
                Some(if hp > 1 { [255, 195, 55] } else { [255, 95, 40] })
            } else if ax > 0.72 || v > 0.72 {
                Some([120, 28, 36])
            } else {
                Some(ENEMY_RGB)
            }
        }
        SpriteKind::Projectile => {
            let dy_n = (v - 0.5) * 2.0;
            let r2 = ax * ax + dy_n * dy_n;
            if r2 > 1.0 {
                None
            } else if r2 < 0.32 {
                Some([255, 235, 255])
            } else {
                Some(PROJ_RGB)
            }
        }
        SpriteKind::Health => {
            let cross = (ax < 0.22 && (0.20..0.80).contains(&v)) || ((0.40..0.60).contains(&v) && ax < 0.62);
            if cross {
                Some(HEALTH_RGB)
            } else if ax > 0.85 || v < 0.10 || v > 0.90 {
                Some([28, 72, 46])
            } else {
                Some([225, 240, 230])
            }
        }
        SpriteKind::Ammo => {
            if ax > 0.85 || v < 0.12 || v > 0.88 {
                Some([26, 62, 86])
            } else if (0.30..0.46).contains(&v) || (0.60..0.74).contains(&v) {
                Some(AMMO_RGB)
            } else {
                Some([44, 92, 128])
            }
        }
    }
}

impl Environment for Fps3dEnv {
    fn name(&self) -> &'static str {
        "fps3d"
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
                dim: 4,
                names: vec!["forward".into(), "strafe".into(), "turn".into(), "fire".into()],
                low: vec![-1.0, -1.0, -1.0, -1.0],
                high: vec![1.0, 1.0, 1.0, 1.0],
            }
        } else {
            ActionSpace::Discrete {
                names: vec![
                    "noop".into(),
                    "forward".into(),
                    "back".into(),
                    "turn_left".into(),
                    "turn_right".into(),
                    "strafe_left".into(),
                    "strafe_right".into(),
                    "fire".into(),
                ],
            }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0xF953_D001]);
        self.step_count = 0;
        self.score = 0.0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;
        self.hp = MAX_HP;
        self.ammo = 16;
        self.ammo_regen_tick = 0;
        self.fire_cd = 0;
        self.muzzle_timer = 0;
        self.damage_flash = 0;
        self.next_entity_id = 30;
        self.projectiles.clear();

        const SPAWNS: [(f32, f32, f32); 4] = [
            (2.5, 6.2, 0.0),
            (9.5, 5.5, std::f32::consts::PI),
            (5.5, 2.5, std::f32::consts::FRAC_PI_2),
            (5.5, 9.5, 3.0 * std::f32::consts::FRAC_PI_2),
        ];
        let sp = SPAWNS[self.rng.below(SPAWNS.len())];
        self.px = sp.0 + self.rng.uniform(-0.18, 0.18);
        self.py = sp.1 + self.rng.uniform(-0.18, 0.18);
        self.pvx = 0.0;
        self.pvy = 0.0;
        self.yaw = (sp.2 + self.rng.uniform(-0.22, 0.22)).rem_euclid(TAU);
        let (sy0, cy0) = math::sin_cos(self.yaw);
        self.prev_aim_x = self.px + cy0 * 0.5;
        self.prev_aim_y = self.py + sy0 * 0.5;

        // Spawn 4 enemies: the first in the player's opening sightline so frame 0 is vivid & action-ready.
        self.enemies.clear();
        let mut placed: Vec<(f32, f32)> = Vec::new();
        let (sy, cy) = math::sin_cos(self.yaw);
        let lead_dist = self.rng.uniform(3.0, 4.2);
        let (lx, ly) = (self.px + cy * lead_dist, self.py + sy * lead_dist);
        let first_pos = if !Self::collides_wall(lx, ly, ENEMY_RADIUS + 0.05)
            && Self::has_line_of_sight(self.px, self.py, lx, ly)
        {
            (lx, ly)
        } else {
            self.sample_open_spot(3.0, &placed)
        };
        placed.push(first_pos);
        let s0 = if self.rng.chance(0.5) { 1.0 } else { -1.0 };
        let cd0 = 6 + self.rng.below(4) as u32;
        self.enemies.push(Enemy::new(10, first_pos, cd0, s0));
        for i in 1..4u32 {
            let pos = self.sample_open_spot(3.2, &placed);
            placed.push(pos);
            let s = if self.rng.chance(0.5) { 1.0 } else { -1.0 };
            let cd = 8 + self.rng.below(6) as u32;
            self.enemies.push(Enemy::new(10 + i, pos, cd, s));
        }

        // Spawn 2 health pickups and 2 ammo pickups.
        self.pickups.clear();
        for i in 0..4u32 {
            let pos = self.sample_open_spot(1.8, &placed);
            placed.push(pos);
            let kind = if i % 2 == 0 { PickupKind::Health } else { PickupKind::Ammo };
            self.pickups.push(Pickup { id: 20 + i, kind, x: pos.0, y: pos.1, active: true });
        }

        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        let (fwd, strafe, turn, want_fire) = self.parse_action(action);
        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        // Rotate and move player with wall sliding, recording true per-step displacement.
        let (prev_px, prev_py) = (self.px, self.py);
        let (prev_sy, prev_cy) = math::sin_cos(self.yaw);
        self.prev_aim_x = prev_px + prev_cy * 0.5;
        self.prev_aim_y = prev_py + prev_sy * 0.5;
        self.yaw = (self.yaw + turn * TURN_STEP).rem_euclid(TAU);
        let (sy, cy) = math::sin_cos(self.yaw);
        let (nx, ny, bumped) = Self::try_move(
            self.px,
            self.py,
            cy * fwd * 0.22 - sy * strafe * 0.18,
            sy * fwd * 0.22 + cy * strafe * 0.18,
            PLAYER_RADIUS,
        );
        self.px = nx;
        self.py = ny;
        self.pvx = self.px - prev_px;
        self.pvy = self.py - prev_py;
        if bumped {
            events |= event::WALL_BOUNCE;
        }

        // Timers & passive ammo trickle so player is never permanently soft-locked.
        self.fire_cd = self.fire_cd.saturating_sub(1);
        self.muzzle_timer = self.muzzle_timer.saturating_sub(1);
        self.damage_flash = self.damage_flash.saturating_sub(1);
        self.ammo_regen_tick += 1;
        if self.ammo_regen_tick >= 8 {
            self.ammo_regen_tick = 0;
            if self.ammo < MAX_AMMO {
                self.ammo += 1;
            }
        }

        // Player hitscan blaster fire (1-step cooldown between shots).
        if want_fire && self.fire_cd == 0 && self.ammo > 0 {
            self.ammo -= 1;
            self.fire_cd = 2;
            self.muzzle_timer = 2;
            if let Some(ei) = self.target_in_crosshair() {
                self.enemies[ei].hp -= 1;
                self.enemies[ei].flash = 3;
                if self.enemies[ei].hp <= 0 {
                    reward += 2.0;
                    self.score += 2.0;
                    events |= event::BRICK_BREAK | event::COLLECT;
                } else {
                    reward += 0.5;
                    self.score += 0.5;
                    events |= event::COLLISION;
                }
            }
        }

        // Collect nearby pickups.
        let pick_r2 = (PLAYER_RADIUS + PICKUP_RADIUS + 0.12) * (PLAYER_RADIUS + PICKUP_RADIUS + 0.12);
        for p in &mut self.pickups {
            if !p.active || (self.px - p.x) * (self.px - p.x) + (self.py - p.y) * (self.py - p.y) > pick_r2 {
                continue;
            }
            match p.kind {
                PickupKind::Health if self.hp < MAX_HP => {
                    self.hp = (self.hp + 35).min(MAX_HP);
                    p.active = false;
                    reward += 0.4;
                    self.score += 0.4;
                    events |= event::COLLECT;
                }
                PickupKind::Ammo if self.ammo < MAX_AMMO => {
                    self.ammo = (self.ammo + 8).min(MAX_AMMO);
                    p.active = false;
                    reward += 0.4;
                    self.score += 0.4;
                    events |= event::COLLECT;
                }
                _ => {}
            }
        }

        // Update enemies: advance/strafe, fire plasma orbs, apply contact damage.
        let mut spawned: Vec<(f32, f32, f32, f32)> = Vec::new();
        for e in &mut self.enemies {
            if e.hp <= 0 {
                e.vx = 0.0;
                e.vy = 0.0;
                continue;
            }
            e.flash = e.flash.saturating_sub(1);
            e.contact_cd = e.contact_cd.saturating_sub(1);
            let (dx, dy) = (self.px - e.x, self.py - e.y);
            let d = (dx * dx + dy * dy).sqrt().max(1e-4);
            let (ux, uy) = (dx / d, dy / d);
            let los = Self::has_line_of_sight(e.x, e.y, self.px, self.py);
            let (prev_x, prev_y) = (e.x, e.y);
            let (wdx, wdy) = if los {
                let app = if d > 2.0 {
                    0.08
                } else if d < 0.9 {
                    -0.04
                } else {
                    0.02
                };
                let strf = 0.04 * e.strafe_sign;
                (ux * app - uy * strf, uy * app + ux * strf)
            } else {
                (ux * 0.055 - uy * 0.03 * e.strafe_sign, uy * 0.055 + ux * 0.03 * e.strafe_sign)
            };
            let (enx, eny, hit_w) = Self::try_move(e.x, e.y, wdx, wdy, ENEMY_RADIUS);
            e.x = enx;
            e.y = eny;
            e.vx = e.x - prev_x;
            e.vy = e.y - prev_y;
            if hit_w {
                e.strafe_sign = -e.strafe_sign;
            }
            if self.hp > 0 && d < PLAYER_RADIUS + ENEMY_RADIUS + 0.14 && e.contact_cd == 0 {
                self.hp = (self.hp - 20).max(0);
                self.damage_flash = 3;
                e.contact_cd = 6;
                reward -= 0.5;
                self.score -= 0.5;
                events |= event::COLLISION;
            }
            if e.fire_cd > 0 {
                e.fire_cd -= 1;
            } else if los && d < 8.5 && self.projectiles.len() + spawned.len() < 6 {
                spawned.push((e.x + ux * 0.32, e.y + uy * 0.32, ux * 0.24, uy * 0.24));
                e.fire_cd = 12 + self.rng.below(6) as u32;
            }
        }
        for (x, y, vx, vy) in spawned {
            let id = self.alloc_id();
            self.projectiles.push(Projectile { id, x, y, vx, vy });
        }

        // Advance enemy plasma projectiles with swept segment hit check against player.
        let mut kept = Vec::with_capacity(self.projectiles.len());
        let hit_r2 = (PLAYER_RADIUS + PROJ_RADIUS) * (PLAYER_RADIUS + PROJ_RADIUS);
        for mut pr in self.projectiles.drain(..) {
            let (prev_x, prev_y) = (pr.x, pr.y);
            pr.x += pr.vx;
            pr.y += pr.vy;
            if Self::collides_wall(pr.x, pr.y, 0.05) {
                continue;
            }
            let (sdx, sdy) = (pr.x - prev_x, pr.y - prev_y);
            let slen2 = (sdx * sdx + sdy * sdy).max(1e-6);
            let t = (((self.px - prev_x) * sdx + (self.py - prev_y) * sdy) / slen2).clamp(0.0, 1.0);
            let (cx, cy) = (prev_x + sdx * t, prev_y + sdy * t);
            if self.hp > 0 && (cx - self.px) * (cx - self.px) + (cy - self.py) * (cy - self.py) <= hit_r2 {
                self.hp = (self.hp - 15).max(0);
                self.damage_flash = 3;
                reward -= 0.5;
                self.score -= 0.5;
                events |= event::COLLISION;
            } else {
                kept.push(pr);
            }
        }
        self.projectiles = kept;

        if self.hp <= 0 {
            reward -= 2.0;
            self.score -= 2.0;
            events |= event::MISS;
            done = DoneFlag::Terminated;
        } else if self.enemies.iter().all(|e| e.hp <= 0) {
            reward += 3.0;
            self.score += 3.0;
            events |= event::GOAL;
            done = DoneFlag::Terminated;
        } else if self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }
        self.last_events = events;
        self.done = done;
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let len = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("fps3d image size overflow");
        let mut data = buffers::scratch(len);
        let (sy, cy) = math::sin_cos(self.yaw);
        let (dir_x, dir_y) = (cy, sy);
        let (plane_x, plane_y) = (-dir_y * FOV_PLANE, dir_x * FOV_PLANE);
        let horizon = h / 2;

        // 1. Ceiling gradient & perspective floor casting with subtle tiled grid + depth fog.
        for y in 0..h {
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            if y < horizon {
                let col = lerp_rgb([24, 30, 50], FOG_RGB, y as f32 / horizon.max(1) as f32 * 0.85);
                for px in row.as_chunks_mut::<3>().0 {
                    *px = col;
                }
            } else {
                let row_dist = (0.5 * h as f32) / ((y - horizon) as f32 + 0.5);
                let fog = 1.0 / (1.0 + row_dist * row_dist * 0.055);
                let (rlx, rly) = (dir_x - plane_x, dir_y - plane_y);
                let step_x = row_dist * (2.0 * plane_x) / w as f32;
                let step_y = row_dist * (2.0 * plane_y) / w as f32;
                let (mut fx, mut fy) = (self.px + row_dist * rlx, self.py + row_dist * rly);
                for px in row.as_chunks_mut::<3>().0 {
                    let (tx, ty) = (fx.floor() as i32, fy.floor() as i32);
                    let base = if (fx - tx as f32) < 0.05 || (fy - ty as f32) < 0.05 {
                        [52, 62, 82]
                    } else if (tx + ty) & 1 == 0 {
                        [38, 44, 58]
                    } else {
                        [31, 36, 48]
                    };
                    *px = lerp_rgb(FOG_RGB, base, fog);
                    fx += step_x;
                    fy += step_y;
                }
            }
        }

        // 2. DDA raycast walls column-by-column and populate Z-buffer.
        let mut z_buf = vec![1e6f32; w];
        for (x, z_slot) in z_buf.iter_mut().enumerate() {
            let cam_x = 2.0 * (x as f32 + 0.5) / w as f32 - 1.0;
            let (dist, wall, side, wall_u) =
                Self::cast_ray(self.px, self.py, dir_x + plane_x * cam_x, dir_y + plane_y * cam_x);
            *z_slot = dist;
            let line_h = (h as f32 / dist).max(1.0);
            let y_top = horizon as f32 - line_h * 0.5;
            let y0 = (y_top.floor() as isize).max(0) as usize;
            let y1 = ((horizon as f32 + line_h * 0.5).ceil() as isize).min(h as isize).max(0) as usize;
            let base_col = match wall {
                2 => [178, 94, 58],
                3 => [54, 148, 134],
                _ => [78, 108, 158],
            };
            let side_shade = if side == 1 { 0.74 } else { 1.0 };
            let fog = 1.0 / (1.0 + dist * dist * 0.055);
            let seam_x = wall_u < 0.06 || wall_u > 0.94;
            let mid_rib = (wall_u - 0.5).abs() < 0.035;
            for y in y0..y1 {
                let v = ((y as f32 - y_top) / line_h).clamp(0.0, 1.0);
                let mut k = side_shade;
                if seam_x || v < 0.07 || v > 0.93 {
                    k *= 0.62;
                } else if wall == 3 && (v - 0.5).abs() < 0.07 {
                    k *= 1.28;
                } else if wall == 2 && mid_rib {
                    k *= 0.78;
                } else if wall == 1 && ((v * 4.0).floor() as i32) & 1 == 0 {
                    k *= 0.92;
                }
                let col = lerp_rgb(FOG_RGB, shade_rgb(base_col, k), fog);
                let off = (y * w + x) * 3;
                data[off..off + 3].copy_from_slice(&col);
            }
        }

        // 3. Z-buffered 3D billboards sorted back-to-front.
        let mut sprites: Vec<(f32, f32, f32, SpriteKind)> = Vec::with_capacity(16);
        for e in self.enemies.iter().filter(|e| e.hp > 0) {
            let (dx, dy) = (e.x - self.px, e.y - self.py);
            sprites.push((dx * dx + dy * dy, e.x, e.y, SpriteKind::Enemy { hp: e.hp, flash: e.flash > 0 }));
        }
        for pr in &self.projectiles {
            let (dx, dy) = (pr.x - self.px, pr.y - self.py);
            sprites.push((dx * dx + dy * dy, pr.x, pr.y, SpriteKind::Projectile));
        }
        for pk in self.pickups.iter().filter(|p| p.active) {
            let (dx, dy) = (pk.x - self.px, pk.y - self.py);
            let k = if pk.kind == PickupKind::Health { SpriteKind::Health } else { SpriteKind::Ammo };
            sprites.push((dx * dx + dy * dy, pk.x, pk.y, k));
        }
        sprites.sort_by(|a, b| b.0.total_cmp(&a.0));

        let inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y);
        for &(_, sx_w, sy_w, kind) in &sprites {
            let (dx, dy) = (sx_w - self.px, sy_w - self.py);
            let tx = inv_det * (dir_y * dx - dir_x * dy);
            let ty = inv_det * (-plane_y * dx + plane_x * dy);
            if ty <= 0.14 {
                continue;
            }
            let screen_x = (w as f32 * 0.5) * (1.0 + tx / ty);
            let (sh, sw, vs) = match kind {
                SpriteKind::Enemy { .. } => (0.86, 0.66, 0.07),
                SpriteKind::Projectile => (0.30, 0.30, 0.0),
                SpriteKind::Health | SpriteKind::Ammo => (0.40, 0.42, 0.30),
            };
            let (sp_h, sp_w) = ((h as f32 / ty * sh).max(2.0), (h as f32 / ty * sw).max(2.0));
            let cy_s = horizon as f32 + (h as f32 / ty) * vs;
            let y0 = ((cy_s - sp_h * 0.5).floor() as isize).max(0) as usize;
            let y1 = ((cy_s + sp_h * 0.5).ceil() as isize).min(h as isize).max(0) as usize;
            let x0 = ((screen_x - sp_w * 0.5).floor() as isize).max(0) as usize;
            let x1 = ((screen_x + sp_w * 0.5).ceil() as isize).min(w as isize).max(0) as usize;
            let fog = 1.0 / (1.0 + ty * ty * 0.045);
            for (x, &z_wall) in z_buf.iter().enumerate().take(x1).skip(x0) {
                if ty >= z_wall {
                    continue;
                }
                let u = ((x as f32 + 0.5 - (screen_x - sp_w * 0.5)) / sp_w).clamp(0.0, 1.0);
                let ax = (u - 0.5).abs() * 2.0;
                for y in y0..y1 {
                    let v = ((y as f32 + 0.5 - (cy_s - sp_h * 0.5)) / sp_h).clamp(0.0, 1.0);
                    if let Some(col) = sprite_pixel(kind, ax, v) {
                        let off = (y * w + x) * 3;
                        data[off..off + 3].copy_from_slice(&lerp_rgb(FOG_RGB, col, fog));
                    }
                }
            }
        }

        // 4. Blaster viewmodel, muzzle flash, crosshair, and minimal top HUD.
        let dims = [w, h];
        let (cx, cy_px) = (w / 2, h / 2);
        let (gun_w, gun_h) = ((w / 7).max(6), (h / 5).max(6));
        let recoil = if self.muzzle_timer > 0 { (h / 32).max(1) } else { 0 };
        let (gx0, gy0) = (cx.saturating_sub(gun_w / 2), h.saturating_sub(gun_h) + recoil);
        if self.muzzle_timer > 0 {
            let fl = (w.min(h) / 14).max(3);
            fill_rect(
                &mut data,
                dims,
                [cx.saturating_sub(fl), gy0.saturating_sub(fl), cx + fl, gy0 + 1],
                [255, 235, 115],
            );
            fill_rect(
                &mut data,
                dims,
                [cx.saturating_sub(fl / 2), gy0.saturating_sub(fl / 2), cx + (fl / 2).max(1), gy0],
                [255, 255, 235],
            );
            fill_rect(&mut data, dims, [cx, cy_px, (cx + 1).min(w), gy0], [145, 245, 255]);
        }
        fill_rect(&mut data, dims, [gx0, gy0, gx0 + gun_w, h], [42, 48, 62]);
        let rail_w = (gun_w / 4).max(2);
        fill_rect(
            &mut data,
            dims,
            [cx.saturating_sub(rail_w / 2), gy0, cx + rail_w.div_ceil(2), h],
            [65, 210, 235],
        );

        let aim_col = if self.target_in_crosshair().is_some() { [255, 85, 55] } else { [220, 248, 255] };
        let arm = (w.min(h) / 28).max(2);
        fill_rect(&mut data, dims, [cx.saturating_sub(arm), cy_px, cx + arm + 1, cy_px + 1], aim_col);
        fill_rect(&mut data, dims, [cx, cy_px.saturating_sub(arm), cx + 1, cy_px + arm + 1], aim_col);

        let (hud_h, pad, bar_w) = ((h / 16).max(3), (w / 32).max(2), (w / 3).max(8));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [12, 15, 24]);
        let hp_frac = (self.hp as f32 / MAX_HP as f32).clamp(0.0, 1.0);
        let hp_col = if hp_frac > 0.5 {
            [55, 225, 115]
        } else if hp_frac > 0.25 {
            [245, 195, 45]
        } else {
            [240, 60, 60]
        };
        fill_rect(&mut data, dims, [pad, 1, pad + bar_w, hud_h], [36, 42, 54]);
        fill_rect(&mut data, dims, [pad, 1, pad + (bar_w as f32 * hp_frac).round() as usize, hud_h], hp_col);
        let ammo_x0 = w.saturating_sub(pad + bar_w);
        let ammo_fill =
            (bar_w as f32 * (self.ammo as f32 / MAX_AMMO as f32).clamp(0.0, 1.0)).round() as usize;
        fill_rect(&mut data, dims, [ammo_x0, 1, ammo_x0 + bar_w, hud_h], [36, 42, 54]);
        fill_rect(&mut data, dims, [ammo_x0, 1, ammo_x0 + ammo_fill, hud_h], AMMO_RGB);
        if self.damage_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            fill_rect(&mut data, dims, [0, hud_h + 2, b, h], [215, 45, 45]);
            fill_rect(&mut data, dims, [w.saturating_sub(b), hud_h + 2, w, h], [215, 45, 45]);
        }

        Image { width: w as u32, height: h as u32, data }
    }

    fn state_info(&self) -> StepInfo {
        let scale = self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32 / MAP_W as f32;
        let (sin_y, cos_y) = math::sin_cos(self.yaw);
        let (aim_x, aim_y) = (self.px + cos_y * 0.5, self.py + sin_y * 0.5);
        let mut entities =
            Vec::with_capacity(2 + self.enemies.len() + self.projectiles.len() + self.pickups.len());
        let mk = |id, kind: &str, x, y, vx, vy, r, color_rgb, active| EntityState {
            id,
            kind: kind.into(),
            x,
            y,
            vx,
            vy,
            radius: r,
            color_rgb,
            active,
        };
        entities.push(mk(
            0,
            "player",
            self.px * scale,
            self.py * scale,
            self.pvx * scale,
            self.pvy * scale,
            PLAYER_RADIUS * scale,
            PLAYER_RGB,
            self.hp > 0,
        ));
        entities.push(mk(
            1,
            "aim",
            aim_x * scale,
            aim_y * scale,
            (aim_x - self.prev_aim_x) * scale,
            (aim_y - self.prev_aim_y) * scale,
            1.0,
            PLAYER_RGB,
            self.hp > 0,
        ));
        for e in &self.enemies {
            entities.push(mk(
                e.id,
                "enemy",
                e.x * scale,
                e.y * scale,
                e.vx * scale,
                e.vy * scale,
                ENEMY_RADIUS * scale,
                ENEMY_RGB,
                e.hp > 0,
            ));
        }
        for pr in &self.projectiles {
            entities.push(mk(
                pr.id,
                "enemy_projectile",
                pr.x * scale,
                pr.y * scale,
                pr.vx * scale,
                pr.vy * scale,
                PROJ_RADIUS * scale,
                PROJ_RGB,
                true,
            ));
        }
        for pk in &self.pickups {
            let (kind, col) = if pk.kind == PickupKind::Health {
                ("health_pickup", HEALTH_RGB)
            } else {
                ("ammo_pickup", AMMO_RGB)
            };
            entities.push(mk(
                pk.id,
                kind,
                pk.x * scale,
                pk.y * scale,
                0.0,
                0.0,
                PICKUP_RADIUS * scale,
                col,
                pk.active,
            ));
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

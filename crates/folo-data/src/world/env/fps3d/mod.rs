//! `fps3d` synthetic 3D environment: first-person Doom/Wolfenstein-style DDA raycaster in a multi-room
//! corridor arena with textured depth-fogged walls, perspective-tiled floor, Z-buffered 3D billboard
//! enemies, plasma projectiles, health/ammo pickups, blaster viewmodel, crosshair, and minimal HUD.
//!
//! Default action space: 8-way discrete (`["noop", "forward", "back", "turn_left", "turn_right",
//! "strafe_left", "strafe_right", "fire"]`); continuous 4D (`["forward", "strafe", "turn", "fire"]`)
//! when `cfg.continuous == Some(true)`.
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt floor ceil round rem_euclid`) and
//! `synthetic::math::sin_cos`.

mod render;

use crate::image::Image;
use crate::synthetic::math;
use crate::world::boxes::FrameBox;
use crate::world::env::{
    EnvBase, EnvConfig, Environment, alloc_next_id, continuous_space, discrete_space, dist2, entity,
    impl_env_common, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};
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

pub(super) const FOV_PLANE: f32 = 0.66;
const ENEMY_RADIUS: f32 = 0.30;
const PROJ_RADIUS: f32 = 0.14;
const PICKUP_RADIUS: f32 = 0.24;
pub(super) const MAX_HP: i32 = 100;
pub(super) const MAX_AMMO: u32 = 24;
const TURN_STEP: f32 = 0.18;

const PLAYER_RGB: [u8; 3] = [45, 220, 245];
pub(super) const ENEMY_RGB: [u8; 3] = [235, 55, 65];
pub(super) const PROJ_RGB: [u8; 3] = [245, 70, 235];
pub(super) const HEALTH_RGB: [u8; 3] = [55, 235, 110];
pub(super) const AMMO_RGB: [u8; 3] = [60, 210, 250];
pub(super) const FOG_RGB: [u8; 3] = [14, 18, 28];

#[derive(Clone)]
pub(super) struct Enemy {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) vx: f32,
    pub(super) vy: f32,
    pub(super) hp: i32,
    pub(super) fire_cd: u32,
    pub(super) contact_cd: u32,
    pub(super) flash: u8,
    pub(super) strafe_sign: f32,
}

impl Enemy {
    fn new(id: u32, (x, y): (f32, f32), fire_cd: u32, strafe_sign: f32) -> Self {
        Enemy { id, x, y, vx: 0.0, vy: 0.0, hp: 2, fire_cd, contact_cd: 0, flash: 0, strafe_sign }
    }
}

#[derive(Clone)]
pub(super) struct Projectile {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) vx: f32,
    pub(super) vy: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PickupKind {
    Health,
    Ammo,
}

#[derive(Clone)]
pub(super) struct Pickup {
    pub(super) id: u32,
    pub(super) kind: PickupKind,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) active: bool,
}

#[derive(Clone, Copy)]
pub(super) enum SpriteKind {
    Enemy { hp: i32, flash: bool },
    Projectile,
    Health,
    Ammo,
}

impl SpriteKind {
    pub(super) fn class_name(self) -> &'static str {
        match self {
            SpriteKind::Enemy { .. } => "enemy",
            SpriteKind::Projectile => "enemy_projectile",
            SpriteKind::Health => "health_pickup",
            SpriteKind::Ammo => "ammo_pickup",
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct FpsState {
    pub(super) px: f32,
    pub(super) py: f32,
    pvx: f32,
    pvy: f32,
    pub(super) yaw: f32,
    prev_aim_x: f32,
    prev_aim_y: f32,
    pub(super) hp: i32,
    pub(super) ammo: u32,
    ammo_regen_tick: u32,
    fire_cd: u32,
    pub(super) muzzle_timer: u8,
    pub(super) damage_flash: u8,
    next_entity_id: u32,
    pub(super) enemies: Vec<Enemy>,
    pub(super) projectiles: Vec<Projectile>,
    pub(super) pickups: Vec<Pickup>,
}

/// Interactive first-person 3D DDA raycaster environment.
#[derive(Clone)]
pub struct Fps3dEnv {
    pub(super) base: EnvBase,
    continuous: bool,
    pub(super) s: FpsState,
}

impl Fps3dEnv {
    /// Creates a new `fps3d` environment (default: 8-way discrete; 4D continuous if `cfg.continuous == Some(true)`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env = Fps3dEnv { base: EnvBase::new(cfg), continuous, s: FpsState::default() };
        env.reset(0);
        env
    }

    fn alloc_id(&mut self) -> u32 {
        alloc_next_id(&mut self.s.next_entity_id, 30)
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
    pub(super) fn cast_ray(ox: f32, oy: f32, rdx: f32, rdy: f32) -> (f32, u8, u8, f32) {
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
        const DISC: [(f32, f32, f32, bool); 8] = [
            (0.0, 0.0, 0.0, false),
            (1.0, 0.0, 0.0, false),
            (-1.0, 0.0, 0.0, false),
            (0.0, 0.0, -1.0, false),
            (0.0, 0.0, 1.0, false),
            (0.0, -1.0, 0.0, false),
            (0.0, 1.0, 0.0, false),
            (0.0, 0.0, 0.0, true),
        ];
        match action {
            Action::Discrete(a) => DISC.get(*a as usize).copied().unwrap_or(DISC[0]),
            Action::Continuous(v) => {
                let get = |i: usize| v.get(i).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
                (get(0).clamp(-1.0, 1.0), get(1).clamp(-1.0, 1.0), get(2).clamp(-1.0, 1.0), get(3) > 0.25)
            }
        }
    }

    fn sample_open_spot(&mut self, min_dist: f32, existing: &[(f32, f32)]) -> (f32, f32) {
        for _ in 0..80 {
            let gx = 1 + self.base.rng.below(MAP_W - 2) as i32;
            let gy = 1 + self.base.rng.below(MAP_H - 2) as i32;
            if !is_map_open(gx, gy) {
                continue;
            }
            let x = gx as f32 + 0.5 + self.base.rng.uniform(-0.14, 0.14);
            let y = gy as f32 + 0.5 + self.base.rng.uniform(-0.14, 0.14);
            if Self::collides_wall(x, y, ENEMY_RADIUS + 0.04)
                || dist2(x, y, self.s.px, self.s.py) < min_dist * min_dist
                || existing.iter().any(|&(ex, ey)| dist2(x, y, ex, ey) < 2.2)
            {
                continue;
            }
            return (x, y);
        }
        (6.5, 5.5)
    }

    pub(super) fn target_in_crosshair(&self) -> Option<usize> {
        let s = &self.s;
        let (sy, cy) = math::sin_cos(s.yaw);
        let wall_dist = Self::cast_ray_dist(s.px, s.py, cy, sy);
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in s.enemies.iter().enumerate() {
            if e.hp <= 0 {
                continue;
            }
            let (dx, dy) = (e.x - s.px, e.y - s.py);
            let fwd = dx * cy + dy * sy;
            if fwd <= 0.15 || fwd >= wall_dist + 0.12 {
                continue;
            }
            let lat = (-dx * sy + dy * cy).abs();
            // Aim cone strictly exceeds half a discrete turn step (`0.09` rad) at every distance.
            let hit_half = ENEMY_RADIUS + 0.12 + fwd * 0.105;
            if lat <= hit_half
                && Self::has_line_of_sight(s.px, s.py, e.x, e.y)
                && best.is_none_or(|(_, bd)| fwd < bd)
            {
                best = Some((i, fwd));
            }
        }
        best.map(|(i, _)| i)
    }
}

impl Environment for Fps3dEnv {
    impl_env_common!("fps3d");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["forward", "strafe", "turn", "fire"], &[-1.0; 4], &[1.0; 4])
        } else {
            discrete_space(&[
                "noop",
                "forward",
                "back",
                "turn_left",
                "turn_right",
                "strafe_left",
                "strafe_right",
                "fire",
            ])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0xF953_D001);
        self.s = FpsState { hp: MAX_HP, ammo: 16, next_entity_id: 30, ..Default::default() };

        const SPAWNS: [(f32, f32, f32); 4] = [
            (2.5, 6.2, 0.0),
            (9.5, 5.5, std::f32::consts::PI),
            (5.5, 2.5, std::f32::consts::FRAC_PI_2),
            (5.5, 9.5, 3.0 * std::f32::consts::FRAC_PI_2),
        ];
        let sp = SPAWNS[self.base.rng.below(SPAWNS.len())];
        self.s.px = sp.0 + self.base.rng.uniform(-0.18, 0.18);
        self.s.py = sp.1 + self.base.rng.uniform(-0.18, 0.18);
        self.s.yaw = (sp.2 + self.base.rng.uniform(-0.22, 0.22)).rem_euclid(TAU);
        let (sy0, cy0) = math::sin_cos(self.s.yaw);
        (self.s.prev_aim_x, self.s.prev_aim_y) = (self.s.px + cy0 * 0.5, self.s.py + sy0 * 0.5);

        // Spawn 4 enemies: the first in the player's opening sightline so frame 0 is vivid & action-ready.
        let mut placed: Vec<(f32, f32)> = Vec::new();
        let (sy, cy) = math::sin_cos(self.s.yaw);
        let lead_dist = self.base.rng.uniform(3.0, 4.2);
        let (lx, ly) = (self.s.px + cy * lead_dist, self.s.py + sy * lead_dist);
        let first_pos = if !Self::collides_wall(lx, ly, ENEMY_RADIUS + 0.05)
            && Self::has_line_of_sight(self.s.px, self.s.py, lx, ly)
        {
            (lx, ly)
        } else {
            self.sample_open_spot(3.0, &placed)
        };
        placed.push(first_pos);
        let s0 = if self.base.rng.chance(0.5) { 1.0 } else { -1.0 };
        let cd0 = 6 + self.base.rng.below(4) as u32;
        self.s.enemies.push(Enemy::new(10, first_pos, cd0, s0));
        for i in 1..4u32 {
            let pos = self.sample_open_spot(3.2, &placed);
            placed.push(pos);
            let st = if self.base.rng.chance(0.5) { 1.0 } else { -1.0 };
            let cd = 8 + self.base.rng.below(6) as u32;
            self.s.enemies.push(Enemy::new(10 + i, pos, cd, st));
        }

        // Spawn 2 health pickups and 2 ammo pickups.
        for i in 0..4u32 {
            let pos = self.sample_open_spot(1.8, &placed);
            placed.push(pos);
            let kind = if i % 2 == 0 { PickupKind::Health } else { PickupKind::Ammo };
            self.s.pickups.push(Pickup { id: 20 + i, kind, x: pos.0, y: pos.1, active: true });
        }

        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        let (fwd, strafe, turn, want_fire) = self.parse_action(action);
        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        // Rotate and move player with wall sliding, recording true per-step displacement.
        let (prev_px, prev_py) = (self.s.px, self.s.py);
        let (prev_sy, prev_cy) = math::sin_cos(self.s.yaw);
        (self.s.prev_aim_x, self.s.prev_aim_y) = (prev_px + prev_cy * 0.5, prev_py + prev_sy * 0.5);
        self.s.yaw = (self.s.yaw + turn * TURN_STEP).rem_euclid(TAU);
        let (sy, cy) = math::sin_cos(self.s.yaw);
        let (nx, ny, bumped) = Self::try_move(
            self.s.px,
            self.s.py,
            cy * fwd * 0.22 - sy * strafe * 0.18,
            sy * fwd * 0.22 + cy * strafe * 0.18,
            PLAYER_RADIUS,
        );
        (self.s.px, self.s.py, self.s.pvx, self.s.pvy) = (nx, ny, nx - prev_px, ny - prev_py);
        if bumped {
            events |= event::WALL_BOUNCE;
        }

        // Timers & passive ammo trickle so player is never permanently soft-locked.
        self.s.fire_cd = self.s.fire_cd.saturating_sub(1);
        self.s.muzzle_timer = self.s.muzzle_timer.saturating_sub(1);
        self.s.damage_flash = self.s.damage_flash.saturating_sub(1);
        self.s.ammo_regen_tick += 1;
        if self.s.ammo_regen_tick >= 8 {
            self.s.ammo_regen_tick = 0;
            if self.s.ammo < MAX_AMMO {
                self.s.ammo += 1;
            }
        }

        // Player hitscan blaster fire (1-step cooldown between shots).
        if want_fire && self.s.fire_cd == 0 && self.s.ammo > 0 {
            self.s.ammo -= 1;
            (self.s.fire_cd, self.s.muzzle_timer) = (2, 2);
            if let Some(ei) = self.target_in_crosshair() {
                self.s.enemies[ei].hp -= 1;
                self.s.enemies[ei].flash = 3;
                let (dr, ev) = if self.s.enemies[ei].hp <= 0 {
                    (2.0, event::BRICK_BREAK | event::COLLECT)
                } else {
                    (0.5, event::COLLISION)
                };
                self.base.award(&mut reward, &mut events, dr, ev);
            }
        }

        // Collect nearby pickups.
        let (px, py) = (self.s.px, self.s.py);
        let pick_r2 = (PLAYER_RADIUS + PICKUP_RADIUS + 0.12).powi(2);
        for p in &mut self.s.pickups {
            if !p.active || dist2(px, py, p.x, p.y) > pick_r2 {
                continue;
            }
            let picked = match p.kind {
                PickupKind::Health if self.s.hp < MAX_HP => {
                    self.s.hp = (self.s.hp + 35).min(MAX_HP);
                    true
                }
                PickupKind::Ammo if self.s.ammo < MAX_AMMO => {
                    self.s.ammo = (self.s.ammo + 8).min(MAX_AMMO);
                    true
                }
                _ => false,
            };
            if picked {
                p.active = false;
                self.base.award(&mut reward, &mut events, 0.4, event::COLLECT);
            }
        }

        // Update enemies: advance/strafe, fire plasma orbs, apply contact damage.
        let mut spawned: Vec<(f32, f32, f32, f32)> = Vec::new();
        for e in &mut self.s.enemies {
            if e.hp <= 0 {
                (e.vx, e.vy) = (0.0, 0.0);
                continue;
            }
            e.flash = e.flash.saturating_sub(1);
            e.contact_cd = e.contact_cd.saturating_sub(1);
            let (dx, dy) = (px - e.x, py - e.y);
            let d = (dx * dx + dy * dy).sqrt().max(1e-4);
            let (ux, uy) = (dx / d, dy / d);
            let los = Self::has_line_of_sight(e.x, e.y, px, py);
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
            (e.x, e.y, e.vx, e.vy) = (enx, eny, enx - prev_x, eny - prev_y);
            if hit_w {
                e.strafe_sign = -e.strafe_sign;
            }
            if self.s.hp > 0 && d < PLAYER_RADIUS + ENEMY_RADIUS + 0.14 && e.contact_cd == 0 {
                self.s.hp = (self.s.hp - 20).max(0);
                (self.s.damage_flash, e.contact_cd) = (3, 6);
                self.base.award(&mut reward, &mut events, -0.5, event::COLLISION);
            }
            if e.fire_cd > 0 {
                e.fire_cd -= 1;
            } else if los && d < 8.5 && self.s.projectiles.len() + spawned.len() < 6 {
                spawned.push((e.x + ux * 0.32, e.y + uy * 0.32, ux * 0.24, uy * 0.24));
                e.fire_cd = 12 + self.base.rng.below(6) as u32;
            }
        }
        for (x, y, vx, vy) in spawned {
            let id = self.alloc_id();
            self.s.projectiles.push(Projectile { id, x, y, vx, vy });
        }

        // Advance enemy plasma projectiles with swept segment hit check against player.
        let mut kept = Vec::with_capacity(self.s.projectiles.len());
        let hit_r2 = (PLAYER_RADIUS + PROJ_RADIUS) * (PLAYER_RADIUS + PROJ_RADIUS);
        for mut pr in self.s.projectiles.drain(..) {
            let (prev_x, prev_y) = (pr.x, pr.y);
            pr.x += pr.vx;
            pr.y += pr.vy;
            if Self::collides_wall(pr.x, pr.y, 0.05) {
                continue;
            }
            let (sdx, sdy) = (pr.x - prev_x, pr.y - prev_y);
            let slen2 = (sdx * sdx + sdy * sdy).max(1e-6);
            let t = (((px - prev_x) * sdx + (py - prev_y) * sdy) / slen2).clamp(0.0, 1.0);
            let (cx, cy) = (prev_x + sdx * t, prev_y + sdy * t);
            if self.s.hp > 0 && dist2(cx, cy, px, py) <= hit_r2 {
                self.s.hp = (self.s.hp - 15).max(0);
                self.s.damage_flash = 3;
                self.base.award(&mut reward, &mut events, -0.5, event::COLLISION);
            } else {
                kept.push(pr);
            }
        }
        self.s.projectiles = kept;

        if self.s.hp <= 0 {
            self.base.award(&mut reward, &mut events, -2.0, event::MISS);
            done = DoneFlag::Terminated;
        } else if self.s.enemies.iter().all(|e| e.hp <= 0) {
            self.base.award(&mut reward, &mut events, 3.0, event::GOAL);
            done = DoneFlag::Terminated;
        }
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
        let sc = self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32 / MAP_W as f32;
        let (sin_y, cos_y) = math::sin_cos(s.yaw);
        let (aim_x, aim_y) = (s.px + cos_y * 0.5, s.py + sin_y * 0.5);
        let mut entities = Vec::with_capacity(2 + s.enemies.len() + s.projectiles.len() + s.pickups.len());
        entities.push(entity(
            0,
            "player",
            [s.px * sc, s.py * sc],
            [s.pvx * sc, s.pvy * sc],
            PLAYER_RADIUS * sc,
            PLAYER_RGB,
            s.hp > 0,
        ));
        entities.push(entity(
            1,
            "aim",
            [aim_x * sc, aim_y * sc],
            [(aim_x - s.prev_aim_x) * sc, (aim_y - s.prev_aim_y) * sc],
            1.0,
            PLAYER_RGB,
            s.hp > 0,
        ));
        for e in &s.enemies {
            entities.push(entity(
                e.id,
                "enemy",
                [e.x * sc, e.y * sc],
                [e.vx * sc, e.vy * sc],
                ENEMY_RADIUS * sc,
                ENEMY_RGB,
                e.hp > 0,
            ));
        }
        for pr in &s.projectiles {
            entities.push(entity(
                pr.id,
                "enemy_projectile",
                [pr.x * sc, pr.y * sc],
                [pr.vx * sc, pr.vy * sc],
                PROJ_RADIUS * sc,
                PROJ_RGB,
                true,
            ));
        }
        for pk in &s.pickups {
            let (kind, col) = if pk.kind == PickupKind::Health {
                ("health_pickup", HEALTH_RGB)
            } else {
                ("ammo_pickup", AMMO_RGB)
            };
            entities.push(entity(
                pk.id,
                kind,
                [pk.x * sc, pk.y * sc],
                [0.0, 0.0],
                PICKUP_RADIUS * sc,
                col,
                pk.active,
            ));
        }
        self.base.step_info(entities)
    }
}

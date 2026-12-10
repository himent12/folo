//! Deterministic pure-Rust **Path of Exile 2 Boss Arena Tactical Simulator** implementing
//! [`folo_data::world::Environment`].
//!
//! Models center-tracked isometric ARPG boss combat matching the real PoE2 dataset's exact
//! 5 entity classes (`player`, `enemy`, `aoe_hazard`, `projectile`, `loot`) and 8 tactical
//! actions (`Hold/Attack`, `Move/Kite North`, `Move/Kite South`, `Move/Kite West`,
//! `Move/Kite East`, `Dodge Roll`, `Skill Burst`, `Life Flask`):
//!
//! - **Center-tracked isometric camera**: dark gothic stone floor tiles, boss, melee adds,
//!   telegraphed expanding AoE slam rings, aimed projectile volleys, and loot drops move in
//!   screen space inversely to hero movement — identical to PoE2.
//! - **Authentic PoE2 HUD**: bottom-left crimson Life Orb, bottom-right sapphire Mana Orb,
//!   flask charge pips, and top-center crimson Boss HP bar.
//! - **Complex tactical mechanics**: multi-tick expanding AoE slam telegraphs, i-frame Dodge
//!   Rolls with cooldown, post-slam Boss Stagger windows for amplified Skill Bursts, melee add
//!   spawns, Life Flask charges, and collectible loot plates.

mod render;

use folo_data::world::boxes::FrameBox;
use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, Environment, StepInfo, StepOut, event};
use folo_data::{Image, Rng};

use crate::{ACTION_NAMES, FPS, IMG_SIZE};

pub(super) const ARENA_HALF: f32 = 1.65;
const HERO_SPEED: f32 = 0.145;
const DODGE_DIST: f32 = 0.34;
const HERO_ATTACK_RANGE: f32 = 0.62;
pub(super) const SKILL_BURST_RANGE: f32 = 0.78;
const SKILL_MANA_COST: f32 = 0.28;

#[derive(Clone, Debug)]
pub(super) struct Enemy {
    pub(super) id: u32,
    pub(super) is_boss: bool,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) vx: f32,
    pub(super) vy: f32,
    pub(super) hp: f32,
    pub(super) max_hp: f32,
    pub(super) radius: f32,
    pub(super) attack_cd: u32,
    pub(super) stagger_ticks: u32,
}

#[derive(Clone, Debug)]
pub(super) struct AoeHazard {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) radius: f32,
    pub(super) age: u32,
    pub(super) detonate_tick: u32,
    pub(super) detonated: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Projectile {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) vx: f32,
    pub(super) vy: f32,
    pub(super) radius: f32,
    pub(super) ttl: u32,
}

#[derive(Clone, Debug)]
pub(super) struct LootDrop {
    pub(super) id: u32,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) tier: u8,
}

/// Diagnostic combat counters tracked per episode for stress-test reporting.
#[derive(Clone, Debug, Default)]
pub struct SimCombatStats {
    pub hero_hp: f32,
    pub hero_mana: f32,
    pub boss_hp_frac: f32,
    pub boss_killed: bool,
    pub hero_died: bool,
    pub damage_dealt: f32,
    pub damage_taken: f32,
    pub dodges_executed: u32,
    pub clutch_dodges: u32,
    pub flasks_used: u32,
    pub bursts_used: u32,
    pub loot_collected: u32,
}

/// Deterministic PoE2 Boss Arena environment implementing [`Environment`].
#[derive(Clone)]
pub struct Poe2BossArenaEnv {
    pub(super) cfg: EnvConfig,
    rng: Rng,
    pub(super) step_count: u32,
    next_entity_id: u32,
    pub(super) score: f32,
    pub(super) last_events: u32,
    // Hero state in world coordinates (camera smoothly tracks hero at screen center).
    pub(super) hero_x: f32,
    pub(super) hero_y: f32,
    pub(super) hero_vx: f32,
    pub(super) hero_vy: f32,
    pub(super) hero_dir: [f32; 2],
    pub(super) hero_hp: f32,
    pub(super) hero_mana: f32,
    pub(super) flask_charges: u32,
    dodge_cd: u32,
    pub(super) iframe_ticks: u32,
    burst_cd: u32,
    pub(super) burst_flash: u32,
    pub(super) flask_flash: u32,
    pub(super) hurt_flash: u32,
    pub(super) attack_flash: u32,
    pub(super) enemies: Vec<Enemy>,
    pub(super) hazards: Vec<AoeHazard>,
    pub(super) projectiles: Vec<Projectile>,
    pub(super) loot: Vec<LootDrop>,
    pub stats: SimCombatStats,
}

impl Poe2BossArenaEnv {
    /// Construct a new PoE2 Boss Arena simulator with `cfg` (defaulting to `192x192 @ 4 Hz`).
    pub fn new(cfg: EnvConfig) -> Self {
        let mut env = Self {
            cfg,
            rng: Rng::new(0),
            step_count: 0,
            next_entity_id: 10,
            score: 0.0,
            last_events: event::NONE,
            hero_x: 0.0,
            hero_y: 0.0,
            hero_vx: 0.0,
            hero_vy: 0.0,
            hero_dir: [0.0, -1.0],
            hero_hp: 1.0,
            hero_mana: 1.0,
            flask_charges: 4,
            dodge_cd: 0,
            iframe_ticks: 0,
            burst_cd: 0,
            burst_flash: 0,
            flask_flash: 0,
            hurt_flash: 0,
            attack_flash: 0,
            enemies: Vec::new(),
            hazards: Vec::new(),
            projectiles: Vec::new(),
            loot: Vec::new(),
            stats: SimCombatStats::default(),
        };
        env.reset(0);
        env
    }

    /// Standard default `EnvConfig` for PoE2 Boss Arena (`resolution`, `4 Hz`, `max_steps`).
    pub fn default_config(size: u32, max_steps: u32) -> EnvConfig {
        EnvConfig { resolution: [size, size], fps: FPS as f32, max_steps, continuous: Some(false) }
    }

    /// Current hero HP fraction in `[0.0, 1.0]`.
    pub fn hero_hp(&self) -> f32 {
        self.hero_hp
    }

    /// Current hero Mana fraction in `[0.0, 1.0]`.
    pub fn hero_mana(&self) -> f32 {
        self.hero_mana
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.wrapping_add(1);
        id
    }

    /// Project a world position `(wx, wy)` into normalized screen coordinates `(sx, sy)` where
    /// the center-tracked hero sits at `(0.50, 0.46)`.
    pub(super) fn world_to_norm(&self, wx: f32, wy: f32) -> (f32, f32) {
        let scale = 0.42;
        let sx = 0.50 + (wx - self.hero_x) * scale;
        let sy = 0.46 + (wy - self.hero_y) * scale * 0.88; // subtle isometric foreshortening
        (sx, sy)
    }

    fn spawn_add(&mut self) {
        let angle = self.rng.uniform(0.0, std::f32::consts::TAU);
        let dist = self.rng.uniform(0.65, 1.05);
        let ax = (self.hero_x + dist * angle.cos()).clamp(-ARENA_HALF + 0.15, ARENA_HALF - 0.15);
        let ay = (self.hero_y + dist * angle.sin()).clamp(-ARENA_HALF + 0.15, ARENA_HALF - 0.15);
        let id = self.alloc_id();
        self.enemies.push(Enemy {
            id,
            is_boss: false,
            x: ax,
            y: ay,
            vx: 0.0,
            vy: 0.0,
            hp: 0.35,
            max_hp: 0.35,
            radius: 0.085,
            attack_cd: 3,
            stagger_ticks: 0,
        });
    }

    fn spawn_boss_slam(&mut self, tx: f32, ty: f32, radius: f32, detonate_tick: u32) {
        let id = self.alloc_id();
        self.hazards.push(AoeHazard {
            id,
            x: tx.clamp(-ARENA_HALF + 0.2, ARENA_HALF - 0.2),
            y: ty.clamp(-ARENA_HALF + 0.2, ARENA_HALF - 0.2),
            radius,
            age: 0,
            detonate_tick,
            detonated: false,
        });
    }

    fn spawn_projectile_fan(&mut self, bx: f32, by: f32, count: usize) {
        let base_ang = (self.hero_y - by).atan2(self.hero_x - bx);
        let spread = 0.30f32;
        let half = (count as f32 - 1.0) * 0.5;
        let speed = 0.21;
        for i in 0..count {
            let ang = base_ang + (i as f32 - half) * spread;
            let id = self.alloc_id();
            self.projectiles.push(Projectile {
                id,
                x: bx + 0.12 * ang.cos(),
                y: by + 0.12 * ang.sin(),
                vx: speed * ang.cos(),
                vy: speed * ang.sin(),
                radius: 0.045,
                ttl: 11,
            });
        }
    }

    fn spawn_loot(&mut self, x: f32, y: f32, tier: u8) {
        let id = self.alloc_id();
        self.loot.push(LootDrop { id, x, y, tier });
    }

    fn nearest_enemy_idx(&self) -> Option<usize> {
        self.enemies
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.x - self.hero_x).hypot(a.y - self.hero_y);
                let db = (b.x - self.hero_x).hypot(b.y - self.hero_y);
                da.total_cmp(&db)
            })
            .map(|(i, _)| i)
    }

    fn hero_in_danger_zone(&self) -> bool {
        for hz in &self.hazards {
            if !hz.detonated && (self.hero_x - hz.x).hypot(self.hero_y - hz.y) <= hz.radius + 0.08 {
                return true;
            }
        }
        for pr in &self.projectiles {
            let d = (self.hero_x - pr.x).hypot(self.hero_y - pr.y);
            if d < 0.28 {
                return true;
            }
        }
        false
    }

    /// Tactical oracle choosing a strong PoE2 combat action (used for dataset generation and as
    /// the closed-loop upper-bound reference policy).
    pub fn oracle_action(&self) -> Action {
        // 1. Critical HP -> pop Life Flask if available.
        if self.hero_hp < 0.52 && self.flask_charges > 0 {
            return Action::Discrete(7);
        }

        // 2. Inside imminent AoE slam or close projectile -> Dodge Roll or kite out!
        let mut danger_vec = [0.0f32; 2];
        let mut imminent_hit = false;
        for hz in &self.hazards {
            if hz.detonated {
                continue;
            }
            let dx = self.hero_x - hz.x;
            let dy = self.hero_y - hz.y;
            let d = dx.hypot(dy);
            if d < hz.radius + 0.14 {
                let urg = if hz.age + 1 >= hz.detonate_tick { 2.5 } else { 1.3 };
                if hz.age + 1 >= hz.detonate_tick && d < hz.radius + 0.04 {
                    imminent_hit = true;
                }
                let (nx, ny) = if d > 1e-4 { (dx / d, dy / d) } else { (1.0, 0.0) };
                danger_vec[0] += nx * urg;
                danger_vec[1] += ny * urg;
            }
        }
        for pr in &self.projectiles {
            let dx = self.hero_x - pr.x;
            let dy = self.hero_y - pr.y;
            let d = dx.hypot(dy);
            if d < 0.34 {
                // Dodge perpendicular to projectile velocity.
                let spd = pr.vx.hypot(pr.vy).max(1e-4);
                let px = -pr.vy / spd;
                let py = pr.vx / spd;
                let side = if dx * px + dy * py >= 0.0 { 1.0 } else { -1.0 };
                danger_vec[0] += side * px * 1.6;
                danger_vec[1] += side * py * 1.6;
                if d < 0.18 {
                    imminent_hit = true;
                }
            }
        }
        if imminent_hit && self.dodge_cd == 0 {
            return Action::Discrete(5);
        }
        let d_mag = danger_vec[0].hypot(danger_vec[1]);
        if d_mag > 0.35 {
            return dir_to_move_action(danger_vec[0], danger_vec[1]);
        }

        // 3. Staggered boss or close pack -> Skill Burst if mana & CD ready!
        if self.burst_cd == 0 && self.hero_mana >= SKILL_MANA_COST {
            let boss_staggered = self.enemies.iter().any(|e| {
                e.is_boss
                    && e.stagger_ticks > 0
                    && (e.x - self.hero_x).hypot(e.y - self.hero_y) <= SKILL_BURST_RANGE
            });
            let near_count = self
                .enemies
                .iter()
                .filter(|e| (e.x - self.hero_x).hypot(e.y - self.hero_y) <= SKILL_BURST_RANGE)
                .count();
            if boss_staggered || near_count >= 2 {
                return Action::Discrete(6);
            }
        }

        // 4. Collect nearby loot if safe.
        if let Some(lt) = self.loot.first() {
            let dx = lt.x - self.hero_x;
            let dy = lt.y - self.hero_y;
            if dx.hypot(dy) < 0.55 {
                return dir_to_move_action(dx, dy);
            }
        }

        // 5. Maintain ideal kiting band vs nearest enemy, attacking when in range.
        if let Some(idx) = self.nearest_enemy_idx() {
            let e = &self.enemies[idx];
            let dx = e.x - self.hero_x;
            let dy = e.y - self.hero_y;
            let dist = dx.hypot(dy);
            if dist < 0.24 {
                return dir_to_move_action(-dx, -dy);
            }
            if dist > HERO_ATTACK_RANGE * 0.85 {
                return dir_to_move_action(dx, dy);
            }
            return Action::Discrete(0);
        }
        Action::Discrete(0)
    }

    fn compute_escape_dir(&self) -> [f32; 2] {
        let mut ex = 0.0f32;
        let mut ey = 0.0f32;
        for hz in &self.hazards {
            if hz.detonated {
                continue;
            }
            let dx = self.hero_x - hz.x;
            let dy = self.hero_y - hz.y;
            let d = dx.hypot(dy);
            if d < hz.radius + 0.25 {
                let (nx, ny) = if d > 1e-4 { (dx / d, dy / d) } else { (self.hero_dir[0], self.hero_dir[1]) };
                ex += nx * 1.5;
                ey += ny * 1.5;
            }
        }
        for pr in &self.projectiles {
            let dx = self.hero_x - pr.x;
            let dy = self.hero_y - pr.y;
            let d = dx.hypot(dy);
            if d < 0.35 {
                let spd = pr.vx.hypot(pr.vy).max(1e-4);
                let px = -pr.vy / spd;
                let py = pr.vx / spd;
                let side = if dx * px + dy * py >= 0.0 { 1.0 } else { -1.0 };
                ex += side * px;
                ey += side * py;
            }
        }
        let mag = ex.hypot(ey);
        if mag > 1e-3 { [ex / mag, ey / mag] } else { self.hero_dir }
    }
}

fn dir_to_move_action(dx: f32, dy: f32) -> Action {
    if dx.abs() >= dy.abs() {
        if dx < 0.0 { Action::Discrete(3) } else { Action::Discrete(4) }
    } else if dy < 0.0 {
        Action::Discrete(1)
    } else {
        Action::Discrete(2)
    }
}

impl Environment for Poe2BossArenaEnv {
    fn name(&self) -> &'static str {
        "poe2_boss_arena"
    }

    fn resolution(&self) -> [u32; 2] {
        self.cfg.resolution
    }

    fn fps(&self) -> f32 {
        self.cfg.fps
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete { names: ACTION_NAMES.iter().map(|s| (*s).to_string()).collect() }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::new(seed ^ 0x504F_4532_B055);
        self.step_count = 0;
        self.next_entity_id = 10;
        self.score = 0.0;
        self.last_events = event::NONE;
        self.hero_x = self.rng.uniform(-0.25, 0.25);
        self.hero_y = self.rng.uniform(0.15, 0.45);
        self.hero_vx = 0.0;
        self.hero_vy = 0.0;
        self.hero_dir = [0.0, -1.0];
        self.hero_hp = 1.0;
        self.hero_mana = 1.0;
        self.flask_charges = 4;
        self.dodge_cd = 0;
        self.iframe_ticks = 0;
        self.burst_cd = 0;
        self.burst_flash = 0;
        self.flask_flash = 0;
        self.hurt_flash = 0;
        self.attack_flash = 0;

        self.enemies.clear();
        self.hazards.clear();
        self.projectiles.clear();
        self.loot.clear();

        let boss_ang = self.rng.uniform(-2.4, -0.7);
        let boss_dist = self.rng.uniform(0.55, 0.85);
        let boss_id = self.alloc_id();
        self.enemies.push(Enemy {
            id: boss_id,
            is_boss: true,
            x: (self.hero_x + boss_dist * boss_ang.cos()).clamp(-1.1, 1.1),
            y: (self.hero_y + boss_dist * boss_ang.sin()).clamp(-1.1, 1.1),
            vx: 0.0,
            vy: 0.0,
            hp: 4.2,
            max_hp: 4.2,
            radius: 0.145,
            attack_cd: 2,
            stagger_ticks: 0,
        });
        self.spawn_add();
        self.stats =
            SimCombatStats { hero_hp: 1.0, hero_mana: 1.0, boss_hp_frac: 1.0, ..SimCombatStats::default() };

        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        let act = action.as_discrete().unwrap_or(0).min(7);
        self.step_count += 1;
        self.last_events = event::NONE;
        self.dodge_cd = self.dodge_cd.saturating_sub(1);
        self.iframe_ticks = self.iframe_ticks.saturating_sub(1);
        self.burst_cd = self.burst_cd.saturating_sub(1);
        self.burst_flash = self.burst_flash.saturating_sub(1);
        self.flask_flash = self.flask_flash.saturating_sub(1);
        self.hurt_flash = self.hurt_flash.saturating_sub(1);
        self.attack_flash = self.attack_flash.saturating_sub(1);

        let was_in_danger = self.hero_in_danger_zone();
        let prev_x = self.hero_x;
        let prev_y = self.hero_y;
        let mut reward = 0.02f32; // tiny survival tick

        // Passive mana regeneration.
        self.hero_mana = (self.hero_mana + 0.055).min(1.0);

        // Execute hero action.
        match act {
            0 => {
                // Hold/Attack: fire bolt at nearest enemy if within range.
                self.attack_flash = 1;
                if let Some(idx) = self.nearest_enemy_idx() {
                    let e = &mut self.enemies[idx];
                    let dist = (e.x - self.hero_x).hypot(e.y - self.hero_y);
                    if dist <= HERO_ATTACK_RANGE {
                        let dmg = if e.stagger_ticks > 0 { 0.34 } else { 0.22 };
                        e.hp -= dmg;
                        self.stats.damage_dealt += dmg;
                        reward += 0.28 * (dmg / 0.22);
                    }
                }
            }
            1 => {
                self.hero_y -= HERO_SPEED;
                self.hero_dir = [0.0, -1.0];
            }
            2 => {
                self.hero_y += HERO_SPEED;
                self.hero_dir = [0.0, 1.0];
            }
            3 => {
                self.hero_x -= HERO_SPEED;
                self.hero_dir = [-1.0, 0.0];
            }
            4 => {
                self.hero_x += HERO_SPEED;
                self.hero_dir = [1.0, 0.0];
            }
            5 => {
                // Dodge Roll: fast dash + 2 ticks i-frames.
                if self.dodge_cd == 0 {
                    let dir = self.compute_escape_dir();
                    self.hero_x += dir[0] * DODGE_DIST;
                    self.hero_y += dir[1] * DODGE_DIST;
                    self.hero_dir = dir;
                    self.dodge_cd = 4;
                    self.iframe_ticks = 2;
                    self.stats.dodges_executed += 1;
                    if was_in_danger {
                        self.stats.clutch_dodges += 1;
                        reward += 0.42;
                    } else {
                        reward -= 0.03;
                    }
                } else {
                    reward -= 0.05;
                }
            }
            6 => {
                // Skill Burst: high-damage AoE around hero (bonus during Boss Stagger!).
                if self.burst_cd == 0 && self.hero_mana >= SKILL_MANA_COST {
                    self.hero_mana -= SKILL_MANA_COST;
                    self.burst_cd = 3;
                    self.burst_flash = 2;
                    self.stats.bursts_used += 1;
                    let mut hit_any = false;
                    for e in &mut self.enemies {
                        let dist = (e.x - self.hero_x).hypot(e.y - self.hero_y);
                        if dist <= SKILL_BURST_RANGE {
                            let mult = if e.stagger_ticks > 0 { 1.6 } else { 1.0 };
                            let dmg = 0.62 * mult;
                            e.hp -= dmg;
                            self.stats.damage_dealt += dmg;
                            reward += 0.55 * mult;
                            hit_any = true;
                        }
                    }
                    if !hit_any {
                        reward -= 0.12;
                    }
                } else {
                    reward -= 0.06;
                }
            }
            7 => {
                // Life Flask: restores HP if charges > 0.
                if self.flask_charges > 0 {
                    self.flask_charges -= 1;
                    self.flask_flash = 2;
                    self.stats.flasks_used += 1;
                    let before = self.hero_hp;
                    self.hero_hp = (self.hero_hp + 0.38).min(1.0);
                    let healed = self.hero_hp - before;
                    if before < 0.65 {
                        reward += 0.35 * (healed / 0.35).clamp(0.2, 1.2);
                    } else {
                        reward -= 0.10;
                    }
                } else {
                    reward -= 0.08;
                }
            }
            _ => {}
        }

        // Clamp hero to arena bounds.
        let clamped_x = self.hero_x.clamp(-ARENA_HALF, ARENA_HALF);
        let clamped_y = self.hero_y.clamp(-ARENA_HALF, ARENA_HALF);
        if (clamped_x - self.hero_x).abs() > 1e-5 || (clamped_y - self.hero_y).abs() > 1e-5 {
            self.last_events |= event::WALL_BOUNCE;
        }
        self.hero_x = clamped_x;
        self.hero_y = clamped_y;
        self.hero_vx = self.hero_x - prev_x;
        self.hero_vy = self.hero_y - prev_y;

        // Collect loot drops when hero walks near them.
        let hx = self.hero_x;
        let hy = self.hero_y;
        let mut collected = 0u32;
        self.loot.retain(|lt| {
            if (lt.x - hx).hypot(lt.y - hy) <= 0.20 {
                collected += 1;
                false
            } else {
                true
            }
        });
        if collected > 0 {
            self.stats.loot_collected += collected;
            self.flask_charges = (self.flask_charges + collected).min(5);
            self.last_events |= event::COLLECT;
            reward += 0.45 * collected as f32;
        }

        // Remove dead adds and spawn loot drops; check boss kill!
        let mut loot_to_spawn = Vec::new();
        let mut boss_killed = false;
        self.enemies.retain(|e| {
            if e.hp <= 0.0 {
                if e.is_boss {
                    boss_killed = true;
                    loot_to_spawn.push((e.x, e.y, 2u8));
                } else {
                    loot_to_spawn.push((e.x, e.y, 1u8));
                }
                false
            } else {
                true
            }
        });
        for (lx, ly, tier) in loot_to_spawn {
            self.spawn_loot(lx, ly, tier);
            reward += if tier == 2 { 2.5 } else { 0.45 };
        }
        if boss_killed {
            self.stats.boss_killed = true;
            self.last_events |= event::GOAL;
        }

        // Update AoE slam hazards (telegraph -> detonate -> fade).
        let mut damage_taken = 0.0f32;
        for hz in &mut self.hazards {
            hz.age += 1;
            if !hz.detonated && hz.age >= hz.detonate_tick {
                hz.detonated = true;
                let d = (self.hero_x - hz.x).hypot(self.hero_y - hz.y);
                if d <= hz.radius + 0.05 && self.iframe_ticks == 0 {
                    damage_taken += 0.34;
                }
            }
        }
        self.hazards.retain(|hz| hz.age <= hz.detonate_tick + 1);

        // Update projectiles.
        let mut next_proj = Vec::with_capacity(self.projectiles.len());
        for mut pr in self.projectiles.drain(..) {
            pr.x += pr.vx;
            pr.y += pr.vy;
            pr.ttl = pr.ttl.saturating_sub(1);
            let d = (self.hero_x - pr.x).hypot(self.hero_y - pr.y);
            if d <= pr.radius + 0.075 {
                if self.iframe_ticks == 0 {
                    damage_taken += 0.20;
                }
                continue;
            }
            if pr.ttl > 0 && pr.x.abs() <= ARENA_HALF + 0.4 && pr.y.abs() <= ARENA_HALF + 0.4 {
                next_proj.push(pr);
            }
        }
        self.projectiles = next_proj;

        // Update enemies (boss AI + melee adds).
        let mut new_slams = Vec::new();
        let mut new_fans = Vec::new();
        for e in &mut self.enemies {
            e.stagger_ticks = e.stagger_ticks.saturating_sub(1);
            let dx = self.hero_x - e.x;
            let dy = self.hero_y - e.y;
            let dist = dx.hypot(dy).max(1e-4);
            let (nx, ny) = (dx / dist, dy / dist);
            let spd = if e.is_boss { if e.stagger_ticks > 0 { 0.02 } else { 0.075 } } else { 0.095 };
            let desired = if e.is_boss { 0.38 } else { 0.14 };
            if dist > desired {
                e.vx = nx * spd;
                e.vy = ny * spd;
                e.x = (e.x + e.vx).clamp(-ARENA_HALF + 0.1, ARENA_HALF - 0.1);
                e.y = (e.y + e.vy).clamp(-ARENA_HALF + 0.1, ARENA_HALF - 0.1);
            } else {
                e.vx = 0.0;
                e.vy = 0.0;
            }

            // Melee contact hit from adds or boss.
            if dist <= e.radius + 0.08 && self.iframe_ticks == 0 {
                damage_taken += if e.is_boss { 0.18 } else { 0.12 };
            }

            e.attack_cd = e.attack_cd.saturating_sub(1);
            if e.is_boss && e.attack_cd == 0 {
                let roll = self.rng.uniform(0.0, 1.0);
                if roll < 0.56 {
                    // Telegraphed AoE Slam predicting hero's short-term position!
                    let tx = self.hero_x + self.hero_vx * 1.1;
                    let ty = self.hero_y + self.hero_vy * 1.1;
                    new_slams.push((tx, ty, 0.34f32, 3u32));
                    e.attack_cd = 6;
                    e.stagger_ticks = 3; // recovery window after slam
                } else {
                    // Aimed 3-way projectile volley!
                    new_fans.push((e.x, e.y, 3usize));
                    e.attack_cd = 5;
                }
            }
        }
        for (tx, ty, rad, dt) in new_slams {
            self.spawn_boss_slam(tx, ty, rad, dt);
        }
        for (bx, by, cnt) in new_fans {
            self.spawn_projectile_fan(bx, by, cnt);
        }

        // Periodically reinforce adds if boss is alive.
        let add_count = self.enemies.iter().filter(|e| !e.is_boss).count();
        if !boss_killed && add_count < 2 && self.step_count.is_multiple_of(14) {
            self.spawn_add();
        }

        if damage_taken > 0.0 {
            self.hero_hp = (self.hero_hp - damage_taken).max(0.0);
            self.hurt_flash = 2;
            self.stats.damage_taken += damage_taken;
            self.last_events |= event::COLLISION;
            reward -= 2.4 * damage_taken;
        }

        let mut done = DoneFlag::Running;
        if self.hero_hp <= 0.01 {
            self.hero_hp = 0.0;
            self.stats.hero_died = true;
            reward -= 2.5;
            done = DoneFlag::Terminated;
        } else if boss_killed {
            done = DoneFlag::Terminated;
        } else if self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }

        self.score += reward;
        self.stats.hero_hp = self.hero_hp;
        self.stats.hero_mana = self.hero_mana;
        self.stats.boss_hp_frac =
            self.enemies.iter().find(|e| e.is_boss).map_or(0.0, |b| (b.hp / b.max_hp).clamp(0.0, 1.0));

        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        self.render_frame()
    }

    fn state_info(&self) -> StepInfo {
        self.build_state_info()
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        self.build_render_boxes()
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

/// Choose a mixed exploratory-oracle action for generating rich training episodes covering
/// all 8 PoE2 tactical actions, clutch dodges, bursts, flasks, and occasional failures.
pub fn mixed_training_action(env: &Poe2BossArenaEnv, rng: &mut Rng, eps_random: f32) -> Action {
    if rng.uniform(0.0, 1.0) < eps_random {
        Action::Discrete(rng.below(ACTION_NAMES.len()) as u32)
    } else {
        env.oracle_action()
    }
}

/// Convenience factory for a standard PoE2 Boss Arena simulator at `IMG_SIZE x IMG_SIZE`.
#[allow(dead_code)]
pub fn default_poe2_sim(max_steps: u32) -> Poe2BossArenaEnv {
    Poe2BossArenaEnv::new(Poe2BossArenaEnv::default_config(IMG_SIZE, max_steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detonated_hazard_does_not_trigger_dodge_or_bias_escape_dir() {
        let mut env = Poe2BossArenaEnv::new(Poe2BossArenaEnv::default_config(64, 24));
        env.hero_x = 0.0;
        env.hero_y = 0.0;
        env.hero_dir = [0.0, -1.0];
        env.hero_hp = 1.0;
        env.hero_mana = 0.0;
        env.dodge_cd = 0;
        env.projectiles.clear();
        env.loot.clear();
        env.enemies = vec![Enemy {
            id: 99,
            is_boss: true,
            x: 0.0,
            y: -0.40,
            vx: 0.0,
            vy: 0.0,
            hp: 4.0,
            max_hp: 4.0,
            radius: 0.145,
            attack_cd: 5,
            stagger_ticks: 0,
        }];
        env.hazards = vec![AoeHazard {
            id: 100,
            x: 0.05,
            y: 0.0,
            radius: 0.34,
            age: 2,
            detonate_tick: 3,
            detonated: false,
        }];

        // Active imminent hazard right on the hero MUST trigger Dodge Roll and Westward escape.
        assert_eq!(env.oracle_action(), Action::Discrete(5));
        let active_dir = env.compute_escape_dir();
        assert!(active_dir[0] < -0.5, "expected Westward escape away from active hazard, got {active_dir:?}");

        // Once detonated (fading visual tick), the hazard must be ignored by both oracle & escape_dir.
        env.hazards[0].detonated = true;
        env.hazards[0].age = 3;
        assert_eq!(
            env.oracle_action(),
            Action::Discrete(0),
            "already-detonated hazard must not trigger a wasted Dodge Roll"
        );
        assert_eq!(
            env.compute_escape_dir(),
            [0.0, -1.0],
            "already-detonated hazard must not bias compute_escape_dir away from hero_dir"
        );
    }
}

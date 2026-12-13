//! Deterministic, zero-`libm` simulation state, SplitMix64 RNG, action handling, and shaping for [`super::ProceduralEnv`].

use super::physics::{
    SweptWallHit, circle_hits_wall, clamp_speed, push_circle_outside_wall, resolve_circle_wall,
    resolve_contacts, rotate_unit, step_entities, step_projectiles, swept_circle_wall,
};
use super::spec::{
    ContinuousControlMode, ProceduralActionBinding, ProceduralEntitySpec, ProceduralEnvSpec,
    ProceduralMotion, ProceduralSpawnRegion,
};
use crate::rng::splitmix64;
use crate::synthetic::math;
use crate::world::env::dist2;
use crate::world::types::{Action, ActionSpace, DoneFlag, event};
use std::f32::consts::TAU;

const MAX_PROJECTILES: usize = 16;
const PROJECTILE_TTL: u32 = 40;
const FIRE_COOLDOWN_STEPS: u32 = 2;

/// Self-contained SplitMix64 deterministic PRNG (zero OS entropy, WASM-safe).
#[derive(Clone, Debug)]
pub(crate) struct SmRng {
    state: u64,
}

impl SmRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x5052_4F43_454E_5631 }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    #[inline]
    pub(crate) fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    #[inline]
    pub(crate) fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    #[inline]
    pub(crate) fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

/// Live simulated entity instance in normalized `[0, 1]` world coordinates.
#[derive(Clone, Debug)]
pub(crate) struct SimEntity {
    pub id: u32,
    pub spec_idx: usize,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub facing: [f32; 2],
    pub home_x: f32,
    pub home_y: f32,
    pub orbit_radius: f32,
    pub orbit_angle: f32,
    pub phase: f32,
    pub active: bool,
}

/// Live player-fired projectile in normalized `[0, 1]` world coordinates.
#[derive(Clone, Debug)]
pub(crate) struct Projectile {
    pub id: u32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub r: f32,
    pub ttl: u32,
}

/// Complete mutable simulation state for [`super::ProceduralEnv`].
#[derive(Clone, Debug)]
pub(crate) struct SimState {
    pub rng: SmRng,
    pub step_count: u32,
    pub score: f32,
    pub last_events: u32,
    pub done: DoneFlag,
    pub player_x: f32,
    pub player_y: f32,
    pub player_vx: f32,
    pub player_vy: f32,
    pub player_facing: [f32; 2],
    pub player_hp: u32,
    pub fire_cooldown: u32,
    pub next_id: u32,
    pub entities: Vec<SimEntity>,
    pub projectiles: Vec<Projectile>,
}

impl SimState {
    pub(crate) fn new(spec: &ProceduralEnvSpec) -> Self {
        let mut s = Self {
            rng: SmRng::new(0),
            step_count: 0,
            score: 0.0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            player_x: spec.player.start_pos[0],
            player_y: spec.player.start_pos[1],
            player_vx: 0.0,
            player_vy: 0.0,
            player_facing: [0.0, -1.0],
            player_hp: spec.player.hp,
            fire_cooldown: 0,
            next_id: 1,
            entities: Vec::new(),
            projectiles: Vec::new(),
        };
        s.reset(spec, 0);
        s
    }

    pub(crate) fn reset(&mut self, spec: &ProceduralEnvSpec, seed: u64) {
        self.rng = SmRng::new(seed);
        self.step_count = 0;
        self.score = 0.0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;
        let pr = spec.player.radius;
        self.player_x = spec.player.start_pos[0].clamp(pr, 1.0 - pr);
        self.player_y = spec.player.start_pos[1].clamp(pr, 1.0 - pr);
        self.player_vx = 0.0;
        self.player_vy = 0.0;
        self.player_facing = [0.0, -1.0];
        self.player_hp = spec.player.hp;
        self.fire_cooldown = 0;
        self.next_id = 1;
        self.entities.clear();
        self.projectiles.clear();

        for w in &spec.walls {
            if w.solid {
                let (mut vx, mut vy) = (0.0, 0.0);
                resolve_circle_wall(&mut self.player_x, &mut self.player_y, &mut vx, &mut vy, pr, w);
            }
        }

        for (spec_idx, ent_spec) in spec.entities.iter().enumerate() {
            for _ in 0..ent_spec.count {
                let id = self.alloc_id();
                let ent = self.spawn_entity(id, spec_idx, ent_spec, spec);
                self.entities.push(ent);
            }
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn spawn_entity(
        &mut self,
        id: u32,
        spec_idx: usize,
        ent_spec: &ProceduralEntitySpec,
        spec: &ProceduralEnvSpec,
    ) -> SimEntity {
        let (x, y) = self.sample_spawn_pos(ent_spec.radius, ent_spec.spawn_region, spec);
        let (vx, vy, facing) = self.initial_velocity(ent_spec);
        let orbit_radius = (0.08 + self.rng.f32() * 0.08).min(0.45 - ent_spec.radius).max(0.03);
        let orbit_angle = self.rng.uniform(0.0, TAU);
        let phase = self.rng.uniform(0.0, TAU);
        SimEntity {
            id,
            spec_idx,
            x,
            y,
            vx,
            vy,
            facing,
            home_x: x,
            home_y: y,
            orbit_radius,
            orbit_angle,
            phase,
            active: true,
        }
    }

    pub(crate) fn respawn_entity(&mut self, idx: usize, spec: &ProceduralEnvSpec) {
        let ent_spec = &spec.entities[self.entities[idx].spec_idx];
        let (x, y) = self.sample_spawn_pos(ent_spec.radius, ent_spec.spawn_region, spec);
        let (vx, vy, facing) = self.initial_velocity(ent_spec);
        let orbit_angle = self.rng.uniform(0.0, TAU);
        let phase = self.rng.uniform(0.0, TAU);
        let e = &mut self.entities[idx];
        e.x = x;
        e.y = y;
        e.vx = vx;
        e.vy = vy;
        e.facing = facing;
        e.home_x = x;
        e.home_y = y;
        e.orbit_angle = orbit_angle;
        e.phase = phase;
        e.active = true;
    }

    fn initial_velocity(&mut self, ent_spec: &ProceduralEntitySpec) -> (f32, f32, [f32; 2]) {
        let spd = ent_spec.speed;
        match ent_spec.motion {
            ProceduralMotion::Static => (0.0, 0.0, [0.0, -1.0]),
            ProceduralMotion::ScrollDown => (0.0, spd, [0.0, 1.0]),
            ProceduralMotion::ScrollLeft => (-spd, 0.0, [-1.0, 0.0]),
            ProceduralMotion::SineWave => {
                let dir = if self.rng.below(2) == 0 { 1.0 } else { -1.0 };
                (dir * spd, 0.0, [dir, 0.0])
            }
            ProceduralMotion::Patrol => {
                let dirs = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
                let d = dirs[self.rng.below(4)];
                (d[0] * spd, d[1] * spd, d)
            }
            ProceduralMotion::Bounce | ProceduralMotion::Wander => {
                let (s, c) = math::sin_cos(self.rng.uniform(0.0, TAU));
                (c * spd, s * spd, [c, s])
            }
            ProceduralMotion::ChasePlayer | ProceduralMotion::FleePlayer | ProceduralMotion::Orbit => {
                (0.0, 0.0, [1.0, 0.0])
            }
        }
    }

    fn sample_spawn_pos(
        &mut self,
        r: f32,
        region: ProceduralSpawnRegion,
        spec: &ProceduralEnvSpec,
    ) -> (f32, f32) {
        let pad = (r + 0.02).min(0.45);
        let lo = pad;
        let hi = (1.0 - pad).max(lo + 0.01);
        let mut fallback = (0.5, 0.5);
        for _ in 0..24 {
            let (x, y) = match region {
                ProceduralSpawnRegion::Anywhere => (self.rng.uniform(lo, hi), self.rng.uniform(lo, hi)),
                ProceduralSpawnRegion::Edges => match self.rng.below(4) {
                    0 => (self.rng.uniform(lo, hi), self.rng.uniform(lo, (lo + 0.14).min(hi))),
                    1 => (self.rng.uniform(lo, hi), self.rng.uniform((hi - 0.14).max(lo), hi)),
                    2 => (self.rng.uniform(lo, (lo + 0.14).min(hi)), self.rng.uniform(lo, hi)),
                    _ => (self.rng.uniform((hi - 0.14).max(lo), hi), self.rng.uniform(lo, hi)),
                },
                ProceduralSpawnRegion::Top => {
                    (self.rng.uniform(lo, hi), self.rng.uniform(lo, 0.25f32.clamp(lo + 0.01, hi)))
                }
                ProceduralSpawnRegion::Bottom => {
                    (self.rng.uniform(lo, hi), self.rng.uniform(0.75f32.clamp(lo, hi - 0.01), hi))
                }
                ProceduralSpawnRegion::Left => {
                    (self.rng.uniform(lo, 0.25f32.clamp(lo + 0.01, hi)), self.rng.uniform(lo, hi))
                }
                ProceduralSpawnRegion::Right => {
                    (self.rng.uniform(0.75f32.clamp(lo, hi - 0.01), hi), self.rng.uniform(lo, hi))
                }
                ProceduralSpawnRegion::Center => {
                    let c_lo = 0.30f32.clamp(lo, hi - 0.02);
                    let c_hi = 0.70f32.clamp(c_lo + 0.01, hi);
                    (self.rng.uniform(c_lo, c_hi), self.rng.uniform(c_lo, c_hi))
                }
                ProceduralSpawnRegion::Ring => {
                    let (s, c) = math::sin_cos(self.rng.uniform(0.0, TAU));
                    let rad = self.rng.uniform(0.24, 0.42).min(0.5 - pad).max(0.05);
                    ((0.5 + rad * c).clamp(lo, hi), (0.5 + rad * s).clamp(lo, hi))
                }
            };
            fallback = (x, y);
            let clear_r = r + spec.player.radius + 0.08;
            let clear_player = dist2(x, y, self.player_x, self.player_y) > clear_r * clear_r;
            let clear_walls = spec.walls.iter().all(|w| !w.solid || !circle_hits_wall(x, y, r + 0.01, w));
            if clear_player && clear_walls {
                return (x, y);
            }
        }
        fallback
    }

    pub(crate) fn step(
        &mut self,
        spec: &ProceduralEnvSpec,
        bindings: &[ProceduralActionBinding],
        action: &Action,
    ) -> f32 {
        if self.done.is_done() {
            return 0.0;
        }
        self.step_count += 1;
        self.fire_cooldown = self.fire_cooldown.saturating_sub(1);

        let mut events = event::NONE;
        let mut reward = spec.rules.step_reward;
        let prev_approach_dist =
            spec.rules.approach_class.as_deref().and_then(|cls| self.nearest_class_dist(spec, cls));

        // 1. Apply action and advance player with continuous swept collision detection against walls.
        self.apply_action(spec, bindings, action);
        let (wall_r, wall_e) = self.advance_player_with_walls(spec);
        reward += wall_r;
        events |= wall_e;

        // 4. Advance entities, evaluate shaping, step projectiles, resolve contacts.
        if !self.done.is_done() {
            step_entities(self, spec);
            reward += self.shaping_reward(spec, prev_approach_dist);
            let (pr_r, pr_e) = step_projectiles(self, spec);
            reward += pr_r;
            events |= pr_e;
        }
        if !self.done.is_done() {
            let (c_r, c_e) = resolve_contacts(self, spec);
            reward += c_r;
            events |= c_e;
        }

        // 5. Goal score and truncation checks.
        if !self.done.is_done() {
            if let Some(goal) = spec.rules.goal_score
                && self.score >= goal
            {
                self.done = DoneFlag::Terminated;
                events |= event::GOAL;
            } else if self.step_count >= spec.max_steps {
                self.done = DoneFlag::Truncated;
            }
        }

        self.last_events = events;
        if reward.is_finite() { reward } else { 0.0 }
    }

    /// Advances the player along `(player_vx, player_vy)` using exact continuous swept
    /// circle-vs-AABB collision detection against playfield boundaries and static walls,
    /// preventing tunneling or missed grazing contacts on arbitrarily thin solid or deadly walls.
    fn advance_player_with_walls(&mut self, spec: &ProceduralEnvSpec) -> (f32, u32) {
        const MAX_ITERS: usize = 32;
        const WALL_SKIN: f32 = 2e-5;

        #[derive(Clone, Copy)]
        enum SolidHit {
            Wall { idx: usize, hit: SweptWallHit },
            BoundLeft,
            BoundRight,
            BoundTop,
            BoundBottom,
        }

        let pr = spec.player.radius;
        let pr_64 = pr as f64;
        let max_pos_64 = (1.0f32 - pr) as f64;
        let mut rem = 1.0f64;
        let mut reward = 0.0f32;
        let mut events = event::NONE;
        // Track walls that already dealt deadly damage this step to prevent duplicate hits.
        let mut deadly_hit_mask = 0u64;

        for iter in 0..MAX_ITERS {
            let (x0_64, y0_64) = (self.player_x as f64, self.player_y as f64);
            let (dx_64, dy_64) = (self.player_vx as f64 * rem, self.player_vy as f64 * rem);

            if iter > 0 && (rem <= 1e-7 || (dx_64 == 0.0 && dy_64 == 0.0)) {
                break;
            }

            // 1. Find earliest solid obstacle along the current segment (playfield bounds + solid walls).
            let mut best_solid: Option<(f64, SolidHit)> = None;
            let mut consider_solid = |t: f64, hit: SolidHit| {
                if best_solid.is_none_or(|(bt, _)| t < bt) {
                    best_solid = Some((t, hit));
                }
            };

            if x0_64 < pr_64 {
                consider_solid(0.0, SolidHit::BoundLeft);
            } else if dx_64 < 0.0 && x0_64 + dx_64 < pr_64 {
                consider_solid(((pr_64 - x0_64) / dx_64).clamp(0.0, 1.0), SolidHit::BoundLeft);
            }
            if x0_64 > max_pos_64 {
                consider_solid(0.0, SolidHit::BoundRight);
            } else if dx_64 > 0.0 && x0_64 + dx_64 > max_pos_64 {
                consider_solid(((max_pos_64 - x0_64) / dx_64).clamp(0.0, 1.0), SolidHit::BoundRight);
            }
            if y0_64 < pr_64 {
                consider_solid(0.0, SolidHit::BoundTop);
            } else if dy_64 < 0.0 && y0_64 + dy_64 < pr_64 {
                consider_solid(((pr_64 - y0_64) / dy_64).clamp(0.0, 1.0), SolidHit::BoundTop);
            }
            if y0_64 > max_pos_64 {
                consider_solid(0.0, SolidHit::BoundBottom);
            } else if dy_64 > 0.0 && y0_64 + dy_64 > max_pos_64 {
                consider_solid(((max_pos_64 - y0_64) / dy_64).clamp(0.0, 1.0), SolidHit::BoundBottom);
            }

            for (wi, w) in spec.walls.iter().enumerate() {
                if w.solid
                    && let Some(hit) = swept_circle_wall(x0_64, y0_64, dx_64, dy_64, pr_64, w)
                {
                    consider_solid(hit.t, SolidHit::Wall { idx: wi, hit });
                }
            }

            let t_limit = best_solid.map_or(1.0, |(t, _)| t);

            // 2. Process all deadly wall contacts at or before `t_limit` in chronological order.
            for _ in 0..spec.walls.len() {
                let mut best_deadly: Option<(f64, usize)> = None;
                for (wi, w) in spec.walls.iter().enumerate() {
                    if !w.deadly {
                        continue;
                    }
                    let bit = if wi < 64 { 1u64 << wi } else { 0 };
                    if bit != 0 && (deadly_hit_mask & bit) != 0 {
                        continue;
                    }
                    if let Some(hit) = swept_circle_wall(x0_64, y0_64, dx_64, dy_64, pr_64, w)
                        && hit.t <= t_limit
                        && best_deadly.is_none_or(|(bt, _)| hit.t < bt)
                    {
                        best_deadly = Some((hit.t, wi));
                    }
                }
                let Some((t_d, wi)) = best_deadly else {
                    break;
                };
                if wi < 64 {
                    deadly_hit_mask |= 1u64 << wi;
                }
                self.player_hp = self.player_hp.saturating_sub(1);
                reward -= 1.0;
                self.score -= 1.0;
                events |= event::COLLISION | event::MISS;
                if self.player_hp == 0 {
                    self.player_x = ((x0_64 + dx_64 * t_d) as f32).clamp(pr, 1.0 - pr);
                    self.player_y = ((y0_64 + dy_64 * t_d) as f32).clamp(pr, 1.0 - pr);
                    self.done = DoneFlag::Terminated;
                    return (reward, events);
                }
            }

            // 3. Advance to the earliest solid contact (or finish the remaining segment).
            let Some((t_hit, solid_hit)) = best_solid else {
                self.player_x = ((x0_64 + dx_64) as f32).clamp(pr, 1.0 - pr);
                self.player_y = ((y0_64 + dy_64) as f32).clamp(pr, 1.0 - pr);
                break;
            };

            match solid_hit {
                SolidHit::BoundLeft => {
                    self.player_x = pr;
                    self.player_y = ((y0_64 + dy_64 * t_hit) as f32).clamp(pr, 1.0 - pr);
                    self.player_vx = self.player_vx.max(0.0);
                    events |= event::WALL_BOUNCE;
                }
                SolidHit::BoundRight => {
                    self.player_x = 1.0 - pr;
                    self.player_y = ((y0_64 + dy_64 * t_hit) as f32).clamp(pr, 1.0 - pr);
                    self.player_vx = self.player_vx.min(0.0);
                    events |= event::WALL_BOUNCE;
                }
                SolidHit::BoundTop => {
                    self.player_x = ((x0_64 + dx_64 * t_hit) as f32).clamp(pr, 1.0 - pr);
                    self.player_y = pr;
                    self.player_vy = self.player_vy.max(0.0);
                    events |= event::WALL_BOUNCE;
                }
                SolidHit::BoundBottom => {
                    self.player_x = ((x0_64 + dx_64 * t_hit) as f32).clamp(pr, 1.0 - pr);
                    self.player_y = 1.0 - pr;
                    self.player_vy = self.player_vy.min(0.0);
                    events |= event::WALL_BOUNCE;
                }
                SolidHit::Wall { idx, hit } => {
                    let w = &spec.walls[idx];
                    let mut cx = (x0_64 + dx_64 * hit.t) as f32;
                    let mut cy = (y0_64 + dy_64 * hit.t) as f32;
                    let (nx, ny) =
                        push_circle_outside_wall(&mut cx, &mut cy, pr, w, WALL_SKIN, (hit.nx, hit.ny));
                    self.player_x = cx;
                    self.player_y = cy;
                    let vn = self.player_vx * nx + self.player_vy * ny;
                    if vn < 0.0 {
                        self.player_vx -= vn * nx;
                        self.player_vy -= vn * ny;
                    }
                    if self.player_x < pr {
                        self.player_x = pr;
                        self.player_vx = self.player_vx.max(0.0);
                    } else if self.player_x > 1.0 - pr {
                        self.player_x = 1.0 - pr;
                        self.player_vx = self.player_vx.min(0.0);
                    }
                    if self.player_y < pr {
                        self.player_y = pr;
                        self.player_vy = self.player_vy.max(0.0);
                    } else if self.player_y > 1.0 - pr {
                        self.player_y = 1.0 - pr;
                        self.player_vy = self.player_vy.min(0.0);
                    }
                    events |= event::WALL_BOUNCE;
                }
            }

            rem *= (1.0 - t_hit).max(0.0);
            if self.player_vx == 0.0 && self.player_vy == 0.0 {
                break;
            }
        }

        // Safety clamp in case a degenerate multi-wall wedge exhausted MAX_ITERS.
        self.player_x = self.player_x.clamp(pr, 1.0 - pr);
        self.player_y = self.player_y.clamp(pr, 1.0 - pr);

        (reward, events)
    }

    fn shaping_reward(&self, spec: &ProceduralEnvSpec, prev_approach_dist: Option<f32>) -> f32 {
        let mut reward = 0.0;
        if let (Some(cls), Some(prev_d)) = (spec.rules.approach_class.as_deref(), prev_approach_dist)
            && spec.rules.approach_weight != 0.0
            && let Some(new_d) = self.nearest_class_dist(spec, cls)
        {
            reward += (prev_d - new_d) * spec.rules.approach_weight;
        }
        if let Some(cls) = spec.rules.avoid_class.as_deref()
            && spec.rules.avoid_min_dist > 0.0
            && spec.rules.avoid_penalty != 0.0
            && let Some(d) = self.nearest_class_dist(spec, cls)
            && d < spec.rules.avoid_min_dist
        {
            let closeness = (spec.rules.avoid_min_dist - d) / spec.rules.avoid_min_dist;
            reward -= spec.rules.avoid_penalty.abs() * closeness;
        }
        if let Some(cls) = spec.rules.align_class.as_deref()
            && spec.rules.align_weight != 0.0
            && let Some((ex, ey)) = self.nearest_class_pos(spec, cls)
        {
            let err = match spec.rules.align_axis.as_deref() {
                Some("x") => (self.player_x - ex).abs(),
                Some("y") => (self.player_y - ey).abs(),
                _ => (self.player_x - ex).abs().min((self.player_y - ey).abs()),
            };
            reward += (1.0 - err.clamp(0.0, 1.0)) * spec.rules.align_weight;
        }
        reward
    }

    fn apply_action(
        &mut self,
        spec: &ProceduralEnvSpec,
        bindings: &[ProceduralActionBinding],
        action: &Action,
    ) {
        let spd = spec.player.speed;
        match (&spec.action_space, action) {
            (ActionSpace::Discrete { .. }, Action::Discrete(idx)) => {
                let binding = bindings.get(*idx as usize).unwrap_or(&ProceduralActionBinding::Noop);
                self.apply_binding(spec, binding);
            }
            (ActionSpace::Continuous { dim, low, high, .. }, Action::Continuous(vals)) => {
                let read_axis = |i: usize| -> f32 {
                    if i >= *dim {
                        return 0.0;
                    }
                    vals.get(i)
                        .copied()
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.0)
                        .clamp(low[i], high[i])
                        .clamp(-1.0, 1.0)
                };
                match spec.continuous_mode {
                    ContinuousControlMode::VelocityXy => {
                        let mut ax = read_axis(0);
                        let mut ay = if *dim >= 2 { read_axis(1) } else { 0.0 };
                        let mag = (ax * ax + ay * ay).sqrt();
                        if mag > 1.0 {
                            ax /= mag;
                            ay /= mag;
                        }
                        self.player_vx = ax * spd;
                        self.player_vy = ay * spd;
                        if mag > 1e-4 {
                            let inv = 1.0 / (ax * ax + ay * ay).sqrt().max(1e-5);
                            self.player_facing = [ax * inv, ay * inv];
                        }
                    }
                    ContinuousControlMode::SteerThrottle => {
                        let steer = read_axis(0);
                        let throttle = if *dim >= 2 { read_axis(1) } else { 0.5 };
                        rotate_unit(&mut self.player_facing, steer * 0.35);
                        self.player_vx =
                            (self.player_vx + self.player_facing[0] * throttle * spd * 0.5) * 0.85;
                        self.player_vy =
                            (self.player_vy + self.player_facing[1] * throttle * spd * 0.5) * 0.85;
                        clamp_speed(&mut self.player_vx, &mut self.player_vy, spd * 1.5);
                    }
                }
                if *dim >= 3 && spec.has_fire_action() && read_axis(2) > 0.5 {
                    self.spawn_projectile(spec, 0.085);
                }
            }
            _ => {
                self.player_vx *= 0.5;
                self.player_vy *= 0.5;
            }
        }
    }

    fn apply_binding(&mut self, spec: &ProceduralEnvSpec, binding: &ProceduralActionBinding) {
        let spd = spec.player.speed;
        match *binding {
            ProceduralActionBinding::Noop => {
                self.player_vx *= 0.5;
                self.player_vy *= 0.5;
            }
            ProceduralActionBinding::Move { dx, dy } => {
                self.player_vx = dx * spd;
                self.player_vy = dy * spd;
                let mag = (dx * dx + dy * dy).sqrt();
                if mag > 1e-5 {
                    self.player_facing = [dx / mag, dy / mag];
                }
            }
            ProceduralActionBinding::Thrust { accel } => {
                self.player_vx = (self.player_vx + self.player_facing[0] * accel * spd * 0.5) * 0.86;
                self.player_vy = (self.player_vy + self.player_facing[1] * accel * spd * 0.5) * 0.86;
                clamp_speed(&mut self.player_vx, &mut self.player_vy, spd * 1.5);
            }
            ProceduralActionBinding::Turn { radians } => {
                rotate_unit(&mut self.player_facing, radians);
                self.player_vx *= 0.85;
                self.player_vy *= 0.85;
            }
            ProceduralActionBinding::Dash { speed_mult } => {
                self.player_vx = self.player_facing[0] * spd * speed_mult;
                self.player_vy = self.player_facing[1] * spd * speed_mult;
            }
            ProceduralActionBinding::Fire { speed } => {
                self.player_vx *= 0.75;
                self.player_vy *= 0.75;
                self.spawn_projectile(spec, speed);
            }
        }
    }

    fn spawn_projectile(&mut self, spec: &ProceduralEnvSpec, speed: f32) {
        if self.fire_cooldown > 0 || self.projectiles.len() >= MAX_PROJECTILES {
            return;
        }
        let r = (spec.player.radius * 0.35).clamp(0.012, 0.03);
        let offset = spec.player.radius + r + 0.005;
        let id = self.alloc_id();
        self.projectiles.push(Projectile {
            id,
            x: (self.player_x + self.player_facing[0] * offset).clamp(0.0, 1.0),
            y: (self.player_y + self.player_facing[1] * offset).clamp(0.0, 1.0),
            vx: self.player_facing[0] * speed,
            vy: self.player_facing[1] * speed,
            r,
            ttl: PROJECTILE_TTL,
        });
        self.fire_cooldown = FIRE_COOLDOWN_STEPS;
    }

    fn nearest_class_dist(&self, spec: &ProceduralEnvSpec, cls: &str) -> Option<f32> {
        let mut best_d2 = f32::INFINITY;
        for e in &self.entities {
            if !e.active || spec.entities[e.spec_idx].class_name != cls {
                continue;
            }
            best_d2 = best_d2.min(dist2(self.player_x, self.player_y, e.x, e.y));
        }
        best_d2.is_finite().then(|| best_d2.sqrt())
    }

    fn nearest_class_pos(&self, spec: &ProceduralEnvSpec, cls: &str) -> Option<(f32, f32)> {
        let mut best_d2 = f32::INFINITY;
        let mut best = None;
        for e in &self.entities {
            if !e.active || spec.entities[e.spec_idx].class_name != cls {
                continue;
            }
            let d2 = dist2(self.player_x, self.player_y, e.x, e.y);
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some((e.x, e.y));
            }
        }
        best
    }
}

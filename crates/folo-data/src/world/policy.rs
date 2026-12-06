//! Deterministic scripted policies (`Random`, `Expert`, `Mixed`) for synthetic world environments.
//!
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`) and [`Rng`].

use crate::rng::Rng;
use crate::world::env::pacman::{MAZE_COLS as PAC_COLS, MAZE_ROWS as PAC_ROWS, is_maze_open};
use crate::world::types::{Action, ActionSpace, StepInfo};
use serde::{Deserialize, Serialize};

/// Behaviour profile for [`ScriptedPolicy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PolicyKind {
    /// Sticky random exploration: repeats the previous action with probability `sticky_prob`.
    Random {
        /// Probability in `[0, 1]` of repeating the previous action.
        sticky_prob: f32,
    },
    /// Deterministic closed-loop expert tailored to each built-in environment (`arena`, `breakout`, `drive`,
    /// `pong`, `snake`, `shooter`, `pacman`).
    Expert,
    /// Blend of expert control, sticky random exploration, and adversarial boundary/extreme-action probes.
    Mixed {
        /// Probability of choosing the expert action on non-sticky, non-probe steps.
        expert_prob: f32,
        /// Probability of sticking with the previous action.
        sticky_prob: f32,
        /// Probability of launching a short extreme-action edge-probe burst.
        edge_probe_prob: f32,
    },
}

impl Default for PolicyKind {
    fn default() -> Self {
        PolicyKind::Mixed { expert_prob: 0.55, sticky_prob: 0.65, edge_probe_prob: 0.12 }
    }
}

/// Trait implemented by policies that pick an [`Action`] given the current [`StepInfo`] and [`Rng`].
pub trait Policy: Send {
    /// Resets any internal sticky/burst state at the start of an episode.
    fn reset(&mut self) {}

    /// Picks the next action for `env_name` within `space`.
    fn act(&mut self, env_name: &str, space: &ActionSpace, info: &StepInfo, rng: &mut Rng) -> Action;
}

/// Stateful deterministic scripted policy driven by [`PolicyKind`].
#[derive(Clone, Debug)]
pub struct ScriptedPolicy {
    kind: PolicyKind,
    last_action: Option<Action>,
    probe_remaining: u8,
    probe_action: Option<Action>,
    snake_step_hint: [Option<f32>; 2],
}

impl ScriptedPolicy {
    /// Creates a new scripted policy of `kind`.
    pub fn new(kind: PolicyKind) -> Self {
        ScriptedPolicy {
            kind,
            last_action: None,
            probe_remaining: 0,
            probe_action: None,
            snake_step_hint: [None, None],
        }
    }

    /// The policy's configuration.
    pub fn kind(&self) -> &PolicyKind {
        &self.kind
    }

    fn update_snake_step_hint(&mut self, info: &StepInfo) {
        if let Some(head) = info.entities.iter().find(|e| e.kind == "head" && e.active) {
            if head.vx.abs() > 0.25 {
                self.snake_step_hint[0] = Some(head.vx.abs());
            }
            if head.vy.abs() > 0.25 {
                self.snake_step_hint[1] = Some(head.vy.abs());
            }
            let mut prev = (head.x, head.y);
            for b in info.entities.iter().filter(|e| e.kind == "body" && e.active) {
                let dx = (b.x - prev.0).abs();
                let dy = (b.y - prev.1).abs();
                if dx > 0.5 && dy < 0.25 {
                    self.snake_step_hint[0] = Some(dx);
                }
                if dy > 0.5 && dx < 0.25 {
                    self.snake_step_hint[1] = Some(dy);
                }
                prev = (b.x, b.y);
            }
        }
    }
}

impl Policy for ScriptedPolicy {
    fn reset(&mut self) {
        self.last_action = None;
        self.probe_remaining = 0;
        self.probe_action = None;
        self.snake_step_hint = [None, None];
    }

    fn act(&mut self, env_name: &str, space: &ActionSpace, info: &StepInfo, rng: &mut Rng) -> Action {
        if env_name == "snake" {
            if info.step == 0 {
                self.snake_step_hint = [None, None];
            }
            self.update_snake_step_hint(info);
        }
        let pick_expert = |hint: [Option<f32>; 2]| {
            if env_name == "snake" {
                snake_expert_with_hint(space, info, hint)
            } else {
                expert_action(env_name, space, info)
            }
        };
        let action = match &self.kind {
            PolicyKind::Random { sticky_prob } => {
                if let Some(prev) = &self.last_action
                    && rng.chance(*sticky_prob)
                {
                    prev.clone()
                } else {
                    sample_random_action(space, rng)
                }
            }
            PolicyKind::Expert => pick_expert(self.snake_step_hint),
            PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
                if self.probe_remaining > 0 {
                    self.probe_remaining -= 1;
                    self.probe_action.clone().unwrap_or_else(|| sample_edge_action(space, rng))
                } else if rng.chance(*edge_probe_prob) {
                    let act = sample_edge_action(space, rng);
                    self.probe_remaining = (2 + rng.below(4)) as u8;
                    self.probe_action = Some(act.clone());
                    act
                } else if let Some(prev) = &self.last_action
                    && rng.chance(*sticky_prob)
                {
                    prev.clone()
                } else if rng.chance(*expert_prob) {
                    pick_expert(self.snake_step_hint)
                } else {
                    sample_random_action(space, rng)
                }
            }
        };
        self.last_action = Some(action.clone());
        action
    }
}

fn sample_random_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => Action::Discrete(rng.below(names.len()) as u32),
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| rng.uniform(low[i], high[i])).collect())
        }
    }
}

fn sample_edge_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => {
            // Bias toward non-noop directional actions when available.
            if names.len() > 1 {
                Action::Discrete((1 + rng.below(names.len() - 1)) as u32)
            } else {
                Action::Discrete(0)
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| if rng.chance(0.5) { high[i] } else { low[i] }).collect())
        }
    }
}

/// Stateless closed-loop expert policy for built-in environments.
pub fn expert_action(env_name: &str, space: &ActionSpace, info: &StepInfo) -> Action {
    match env_name {
        "arena" => arena_expert(space, info),
        "breakout" => breakout_expert(space, info),
        "drive" => drive_expert(space, info),
        "pong" => pong_expert(space, info),
        "snake" => snake_expert(space, info),
        "shooter" => shooter_expert(space, info),
        "pacman" => pacman_expert(space, info),
        _ => space.default_action(),
    }
}

fn arena_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    // Seek nearest active star.
    let target = info.entities.iter().filter(|e| e.kind == "star" && e.active).min_by(|a, b| {
        let (adx, ady) = (a.x - player.x, a.y - player.y);
        let (bdx, bdy) = (b.x - player.x, b.y - player.y);
        let da = adx * adx + ady * ady;
        let db = bdx * bdx + bdy * bdy;
        da.total_cmp(&db)
    });
    let (mut dx, mut dy) = match target {
        Some(t) => (t.x - player.x, t.y - player.y),
        None => (0.0, 0.0),
    };
    let len = (dx * dx + dy * dy).sqrt();
    if len > 1e-4 {
        dx /= len;
        dy /= len;
    }
    // Repel gently from close obstacles and bouncers.
    for e in info.entities.iter().filter(|e| (e.kind == "bouncer" || e.kind == "obstacle") && e.active) {
        let rx = player.x - e.x;
        let ry = player.y - e.y;
        let d2 = rx * rx + ry * ry;
        let avoid = (player.radius + e.radius) * 2.2;
        if d2 > 1e-4 && d2 < avoid * avoid {
            let d = d2.sqrt();
            let w = (avoid - d) / avoid;
            dx += (rx / d) * w * 0.9;
            dy += (ry / d) * w * 0.9;
        }
    }
    let norm = (dx * dx + dy * dy).sqrt();
    if norm > 1e-4 {
        dx /= norm;
        dy /= norm;
    }

    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![dx.clamp(-1.0, 1.0), dy.clamp(-1.0, 1.0)]),
        ActionSpace::Discrete { .. } => {
            let thresh = 0.35;
            let ix = if dx < -thresh {
                -1
            } else if dx > thresh {
                1
            } else {
                0
            };
            let iy = if dy < -thresh {
                -1
            } else if dy > thresh {
                1
            } else {
                0
            };
            let code = match (ix, iy) {
                (0, -1) => 1,  // up
                (0, 1) => 2,   // down
                (-1, 0) => 3,  // left
                (1, 0) => 4,   // right
                (-1, -1) => 5, // up_left
                (1, -1) => 6,  // up_right
                (-1, 1) => 7,  // down_left
                (1, 1) => 8,   // down_right
                _ => 0,
            };
            Action::Discrete(code)
        }
    }
}

fn breakout_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(paddle) = info.entities.iter().find(|e| e.kind == "paddle" && e.active) else {
        return space.default_action();
    };
    let Some(ball) = info.entities.iter().find(|e| e.kind == "ball" && e.active) else {
        return space.default_action();
    };
    let lead_x = ball.x + ball.vx * 1.5;
    let diff = lead_x - paddle.x;
    match space {
        ActionSpace::Continuous { .. } => {
            let cmd = (diff / paddle.radius.max(4.0)).clamp(-1.0, 1.0);
            Action::Continuous(vec![cmd])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.25;
            if diff < -deadband {
                Action::Discrete(1) // left
            } else if diff > deadband {
                Action::Discrete(2) // right
            } else {
                Action::Discrete(0) // stay
            }
        }
    }
}

fn drive_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(car) = info.entities.iter().find(|e| e.kind == "car" && e.active) else {
        return space.default_action();
    };
    let Some(gate) = info.entities.iter().find(|e| e.kind == "checkpoint" && e.active) else {
        return space.default_action();
    };
    let spd = (car.vx * car.vx + car.vy * car.vy).sqrt();
    if spd < 1e-3 {
        return match space {
            ActionSpace::Continuous { .. } => Action::Continuous(vec![0.0, 0.8]),
            ActionSpace::Discrete { .. } => Action::Discrete(1),
        };
    }
    let (hx, hy) = (car.vx / spd, car.vy / spd);
    let mut tx = gate.x - car.x;
    let mut ty = gate.y - car.y;
    let tlen = (tx * tx + ty * ty).sqrt().max(1e-4);
    tx /= tlen;
    ty /= tlen;

    // Gently evade patrolling hazard if close ahead.
    if let Some(haz) = info.entities.iter().find(|e| e.kind == "hazard" && e.active) {
        let rx = car.x - haz.x;
        let ry = car.y - haz.y;
        let d2 = rx * rx + ry * ry;
        let avoid = (car.radius + haz.radius) * 3.0;
        if d2 > 1e-4 && d2 < avoid * avoid {
            let d = d2.sqrt();
            let w = (avoid - d) / avoid;
            tx += (rx / d) * w * 1.1;
            ty += (ry / d) * w * 1.1;
            let n = (tx * tx + ty * ty).sqrt().max(1e-4);
            tx /= n;
            ty /= n;
        }
    }

    let cross = hx * ty - hy * tx;
    let dot = hx * tx + hy * ty;
    let steer = (cross * 2.2).clamp(-1.0, 1.0);
    let throttle = if dot < 0.0 { 0.25 } else { (0.45 + 0.55 * dot).clamp(0.2, 1.0) };

    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![steer, throttle]),
        ActionSpace::Discrete { .. } => {
            if steer < -0.25 {
                Action::Discrete(3) // left
            } else if steer > 0.25 {
                Action::Discrete(4) // right
            } else if throttle > 0.1 {
                Action::Discrete(1) // accel
            } else {
                Action::Discrete(0) // coast
            }
        }
    }
}

fn pong_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(paddle) = info.entities.iter().find(|e| e.kind == "paddle" && e.active) else {
        return space.default_action();
    };
    let Some(ball) = info.entities.iter().find(|e| e.kind == "ball" && e.active) else {
        return space.default_action();
    };
    let target_y = if ball.vx < 0.0 {
        let steps = ((ball.x - paddle.x).max(0.0) / (-ball.vx).max(0.5)).clamp(0.0, 5.0);
        ball.y + ball.vy * (steps * 0.55)
    } else {
        ball.y
    };
    let diff = target_y - paddle.y;
    match space {
        ActionSpace::Continuous { .. } => {
            let cmd = (diff / paddle.radius.max(3.0)).clamp(-1.0, 1.0);
            Action::Continuous(vec![cmd])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.22;
            if diff < -deadband {
                Action::Discrete(1) // up
            } else if diff > deadband {
                Action::Discrete(2) // down
            } else {
                Action::Discrete(0) // noop
            }
        }
    }
}

fn snake_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    snake_expert_with_hint(space, info, [None, None])
}

fn snake_expert_with_hint(space: &ActionSpace, info: &StepInfo, hint: [Option<f32>; 2]) -> Action {
    let Some(head) = info.entities.iter().find(|e| e.kind == "head" && e.active) else {
        return space.default_action();
    };
    let Some(apple) = info.entities.iter().find(|e| e.kind == "apple" && e.active) else {
        return space.default_action();
    };
    let bodies: Vec<_> = info.entities.iter().filter(|e| e.kind == "body" && e.active).collect();

    // Infer exact grid cell steps in pixels from heading velocity, adjacent body segments, or episode hint.
    let mut step_x = head.vx.abs();
    let mut step_y = head.vy.abs();
    if step_x < 1e-3 || step_y < 1e-3 {
        let mut prev_x = head.x;
        let mut prev_y = head.y;
        for b in &bodies {
            let dx = (b.x - prev_x).abs();
            let dy = (b.y - prev_y).abs();
            if step_x < 1e-3 && dx > 0.5 && dy < 0.25 {
                step_x = dx;
            }
            if step_y < 1e-3 && dy > 0.5 && dx < 0.25 {
                step_y = dy;
            }
            prev_x = b.x;
            prev_y = b.y;
        }
    }
    if step_x < 1e-3
        && let Some(hx) = hint[0]
    {
        step_x = hx;
    }
    if step_y < 1e-3
        && let Some(hy) = hint[1]
    {
        step_y = hy;
    }
    let step_x_known = step_x >= 1e-3;
    let step_y_known = step_y >= 1e-3;
    let fallback = (head.radius / 0.44).max(2.0);
    if !step_x_known {
        step_x = fallback;
    }
    if !step_y_known {
        step_y = fallback;
    }

    let cur_dx = if head.vx > 0.25 {
        1
    } else if head.vx < -0.25 {
        -1
    } else {
        0
    };
    let cur_dy = if head.vy > 0.25 {
        1
    } else if head.vy < -0.25 {
        -1
    } else {
        0
    };

    // Board top offset matches SnakeEnv::board_rect across all resolutions >= 32x32.
    let by0_est = 6.0f32.max(1.52 * step_y);
    let d_now = (head.x - apple.x).abs() / step_x + (head.y - apple.y).abs() / step_y;
    const CANDS: [(u32, i32, i32); 4] = [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)];

    let mut best_code = 0u32;
    let mut best_score = f32::NEG_INFINITY;
    for (code, dx, dy) in CANDS {
        // Ignore 180-degree reversal.
        if (cur_dx != 0 || cur_dy != 0) && dx == -cur_dx && dy == -cur_dy {
            continue;
        }
        let nx = head.x + dx as f32 * step_x;
        let ny = head.y + dy as f32 * step_y;

        let will_eat = (nx - apple.x).abs() < step_x * 0.55 && (ny - apple.y).abs() < step_y * 0.55;
        let check_len = if will_eat { bodies.len() } else { bodies.len().saturating_sub(1) };
        let hits_body = bodies
            .iter()
            .take(check_len)
            .any(|b| (nx - b.x).abs() < step_x * 0.55 && (ny - b.y).abs() < step_y * 0.55);

        let hits_wall = nx < step_x * 0.45
            || (step_x_known && nx > 12.45 * step_x)
            || ny < by0_est
            || (step_y_known && ny > by0_est + 12.0 * step_y);

        let d_next = (nx - apple.x).abs() / step_x + (ny - apple.y).abs() / step_y;
        let delta = d_now - d_next;
        let mut sc = delta;
        if delta > 0.1 {
            // Only prefer continuing straight when strictly approaching the apple.
            if dx == cur_dx && dy == cur_dy {
                sc += 0.05;
            }
        } else if dx * cur_dx + dy * cur_dy == 0 {
            // When the apple is behind us, turn perpendicular immediately to U-turn safely.
            sc += 0.35;
            // Bias turn away from nearer board edge.
            if dx != 0 && step_x_known {
                let cx = 6.5 * step_x;
                sc += if (nx - cx).abs() < (head.x - cx).abs() { 0.10 } else { -0.05 };
            }
            if dy != 0 && step_y_known {
                let cy = by0_est + 6.0 * step_y;
                sc += if (ny - cy).abs() < (head.y - cy).abs() { 0.10 } else { -0.05 };
            }
        }
        if hits_body {
            sc -= 1000.0;
        }
        if hits_wall {
            sc -= 800.0;
        }
        if sc > best_score {
            best_score = sc;
            best_code = code;
        }
    }

    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(best_code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}

fn shooter_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };

    // Dodge incoming enemy projectiles directly above the ship.
    let threat = info
        .entities
        .iter()
        .filter(|e| {
            e.kind == "enemy_bullet"
                && e.active
                && e.y < player.y + player.radius
                && (player.y - e.y) < player.radius * 9.5
                && (e.x - player.x).abs() < player.radius * 2.5
        })
        .max_by(|a, b| a.y.total_cmp(&b.y));

    if let Some(eb) = threat {
        let code = if eb.x >= player.x { if player.x < player.radius * 3.0 { 5 } else { 4 } } else { 5 };
        return match space {
            ActionSpace::Discrete { .. } => Action::Discrete(code),
            ActionSpace::Continuous { .. } => space.default_action(),
        };
    }

    // Target the lowest (most urgent) active alien, breaking ties by horizontal proximity.
    let target = info.entities.iter().filter(|e| e.kind == "enemy" && e.active).max_by(|a, b| {
        let sa = a.y * 1.4 - (a.x - player.x).abs() * 0.4;
        let sb = b.y * 1.4 - (b.x - player.x).abs() * 0.4;
        sa.total_cmp(&sb)
    });

    let code = match target {
        Some(enemy) => {
            let lead_x = enemy.x + enemy.vx * 2.2;
            let diff = lead_x - player.x;
            let deadband = player.radius * 0.45;
            if diff < -deadband {
                4 // left_fire
            } else if diff > deadband {
                5 // right_fire
            } else {
                3 // fire
            }
        }
        None => 0,
    };

    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}

fn pacman_infer_grid(info: &StepInfo, player_r: f32) -> (f32, f32, f32, f32) {
    // Pellets and power pellets carry exact grid coordinates via `id = 20 + gy * MAZE_COLS + gx`.
    let mut tagged: Vec<(i32, i32, f32, f32)> = Vec::new();
    let mut xs: Vec<f32> = Vec::with_capacity(info.entities.len());
    let mut ys: Vec<f32> = Vec::with_capacity(info.entities.len());
    let mut vel_dx = f32::INFINITY;
    let mut vel_dy = f32::INFINITY;
    for e in info.entities.iter().filter(|e| e.active) {
        xs.push(e.x);
        ys.push(e.y);
        if e.vx.abs() > 0.5 {
            vel_dx = vel_dx.min(e.vx.abs());
        }
        if e.vy.abs() > 0.5 {
            vel_dy = vel_dy.min(e.vy.abs());
        }
        if (e.kind == "pellet" || e.kind == "power_pellet") && e.id >= 20 {
            let idx = (e.id - 20) as usize;
            if idx < PAC_COLS * PAC_ROWS {
                tagged.push(((idx % PAC_COLS) as i32, (idx / PAC_COLS) as i32, e.x, e.y));
            }
        }
    }

    // Recover exact (cw, mx0) and (ch, my0) from the widest-separated tagged pellet pairs.
    let mut exact_x: Option<(f32, f32)> = None;
    let mut exact_y: Option<(f32, f32)> = None;
    if let (Some(lo_x), Some(hi_x)) = (tagged.iter().min_by_key(|t| t.0), tagged.iter().max_by_key(|t| t.0))
        && hi_x.0 > lo_x.0
    {
        let cw = (hi_x.2 - lo_x.2) / (hi_x.0 - lo_x.0) as f32;
        if cw > 0.5 {
            exact_x = Some((lo_x.2 - (lo_x.0 as f32 + 0.5) * cw, cw));
        }
    }
    if let (Some(lo_y), Some(hi_y)) = (tagged.iter().min_by_key(|t| t.1), tagged.iter().max_by_key(|t| t.1))
        && hi_y.1 > lo_y.1
    {
        let ch = (hi_y.3 - lo_y.3) / (hi_y.1 - lo_y.1) as f32;
        if ch > 0.5 {
            exact_y = Some((lo_y.3 - (lo_y.1 as f32 + 0.5) * ch, ch));
        }
    }

    let fallback = (player_r / 0.43).max(2.0);
    let mut min_dx = vel_dx;
    let mut min_dy = vel_dy;
    xs.sort_by(f32::total_cmp);
    ys.sort_by(f32::total_cmp);
    for w in xs.windows(2) {
        let d = w[1] - w[0];
        if d > 0.5 {
            min_dx = min_dx.min(d);
        }
    }
    for w in ys.windows(2) {
        let d = w[1] - w[0];
        if d > 0.5 {
            min_dy = min_dy.min(d);
        }
    }

    let cw_est =
        exact_x.map(|(_, c)| c).unwrap_or_else(|| if min_dx.is_finite() { min_dx } else { fallback });
    let ch_est =
        exact_y.map(|(_, c)| c).unwrap_or_else(|| if min_dy.is_finite() { min_dy } else { fallback });
    let pad_est = ((PAC_COLS as f32 * cw_est / 0.96).min(PAC_ROWS as f32 * ch_est / 0.88) * 0.02).max(1.0);

    let (mx0, cw) = match exact_x {
        Some(pair) => pair,
        None => {
            if let Some(&(gx, _, x, _)) = tagged.first() {
                let cw =
                    if vel_dx.is_finite() { vel_dx } else { ((x - pad_est) / (gx as f32 + 0.5)).max(1.0) };
                (x - (gx as f32 + 0.5) * cw, cw)
            } else {
                (pad_est, cw_est)
            }
        }
    };
    let (my0, ch) = match exact_y {
        Some(pair) => pair,
        None => {
            if let Some(&(_, gy, _, y)) = tagged.first() {
                let ch = if vel_dy.is_finite() {
                    vel_dy
                } else {
                    let ch_prop = (y - pad_est / 9.0) / (PAC_ROWS as f32 / 9.0 + gy as f32 + 0.5);
                    if (PAC_ROWS as f32 * ch_prop + pad_est) / 9.0 >= pad_est + 4.0 {
                        ch_prop.max(1.0)
                    } else {
                        ((y - (pad_est + 4.0)) / (gy as f32 + 0.5)).max(1.0)
                    }
                };
                (y - (gy as f32 + 0.5) * ch, ch)
            } else {
                let top = ((PAC_ROWS as f32 * ch_est + mx0) / 9.0).max(mx0 + 4.0);
                (top, ch_est)
            }
        }
    };
    (mx0, my0, cw, ch)
}

fn pacman_bfs_from(
    starts: &[(i32, i32)],
    blocked: Option<&[bool; PAC_COLS * PAC_ROWS]>,
) -> [u8; PAC_COLS * PAC_ROWS] {
    const N: usize = PAC_COLS * PAC_ROWS;
    let mut dist = [u8::MAX; N];
    let mut queue = [(0i32, 0i32); N];
    let (mut head, mut tail) = (0usize, 0usize);
    for &(sx, sy) in starts {
        if !is_maze_open(sx, sy) {
            continue;
        }
        let idx = sy as usize * PAC_COLS + sx as usize;
        if dist[idx] == u8::MAX {
            dist[idx] = 0;
            queue[tail] = (sx, sy);
            tail += 1;
        }
    }
    const DIRS: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    while head < tail {
        let (x, y) = queue[head];
        head += 1;
        let nd = dist[y as usize * PAC_COLS + x as usize].saturating_add(1);
        for (dx, dy) in DIRS {
            let (nx, ny) = (x + dx, y + dy);
            if !is_maze_open(nx, ny) {
                continue;
            }
            let nidx = ny as usize * PAC_COLS + nx as usize;
            if blocked.is_some_and(|b| b[nidx]) || dist[nidx] != u8::MAX {
                continue;
            }
            dist[nidx] = nd;
            queue[tail] = (nx, ny);
            tail += 1;
        }
    }
    dist
}

fn pacman_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    let (mx0, my0, cw, ch) = pacman_infer_grid(info, player.radius);
    let to_cell = |x: f32, y: f32| -> (i32, i32) {
        let gx = ((x - mx0) / cw - 0.5).round().clamp(0.0, (PAC_COLS - 1) as f32) as i32;
        let gy = ((y - my0) / ch - 0.5).round().clamp(0.0, (PAC_ROWS - 1) as f32) as i32;
        (gx, gy)
    };
    let (px, py) = to_cell(player.x, player.y);

    let mut ghost_cells = Vec::new();
    let mut fright_cells = Vec::new();
    let mut power_cells = Vec::new();
    let mut pellet_cells = Vec::new();
    for e in info.entities.iter().filter(|e| e.active) {
        match e.kind.as_str() {
            "ghost" => ghost_cells.push(to_cell(e.x, e.y)),
            "frightened_ghost" => fright_cells.push(to_cell(e.x, e.y)),
            "power_pellet" => power_cells.push(to_cell(e.x, e.y)),
            "pellet" => pellet_cells.push(to_cell(e.x, e.y)),
            _ => {}
        }
    }

    let cur_dx = if player.vx > 0.25 {
        1
    } else if player.vx < -0.25 {
        -1
    } else {
        0
    };
    let cur_dy = if player.vy > 0.25 {
        1
    } else if player.vy < -0.25 {
        -1
    } else {
        0
    };

    const CANDS: [(u32, i32, i32); 4] = [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)];
    let ghost_dist = pacman_bfs_from(&ghost_cells, None);
    let mut danger = [false; PAC_COLS * PAC_ROWS];
    for (slot, &d) in danger.iter_mut().zip(ghost_dist.iter()) {
        *slot = d <= 1;
    }

    let pac_idx = py as usize * PAC_COLS + px as usize;
    let ghost_near = ghost_dist[pac_idx] <= 5;

    let min_dist_to = |dist: &[u8; PAC_COLS * PAC_ROWS], cells: &[(i32, i32)]| -> Option<u8> {
        cells
            .iter()
            .map(|&(cx, cy)| dist[cy as usize * PAC_COLS + cx as usize])
            .filter(|&d| d != u8::MAX)
            .min()
    };

    let mut best_code = 0u32;
    let mut best_score = f32::NEG_INFINITY;

    for (code, dx, dy) in CANDS {
        let (nx, ny) = (px + dx, py + dy);
        if !is_maze_open(nx, ny) {
            continue;
        }
        let nidx = ny as usize * PAC_COLS + nx as usize;
        let gd = ghost_dist[nidx];
        let mut sc = match gd {
            0 => -1000.0,
            1 => -220.0,
            2 => -14.0,
            d => {
                if ghost_near {
                    (d.min(6) as f32) * 0.7
                } else {
                    0.0
                }
            }
        };

        // Exact shortest-path maze BFS from candidate neighbor (preferring ghost-safe routes).
        let safe_d = pacman_bfs_from(&[(nx, ny)], Some(&danger));
        let raw_d = pacman_bfs_from(&[(nx, ny)], None);
        let best_of =
            |cells: &[(i32, i32)]| min_dist_to(&safe_d, cells).or_else(|| min_dist_to(&raw_d, cells));

        if let Some(df) = best_of(&fright_cells)
            && df <= 7
        {
            sc += 36.0 - df as f32 * 3.5;
        } else if ghost_near
            && let Some(dp) = best_of(&power_cells)
            && dp <= 5
        {
            sc += 24.0 - dp as f32 * 2.8;
        }

        let any_pellet = min_dist_to(&safe_d, &pellet_cells)
            .into_iter()
            .chain(min_dist_to(&safe_d, &power_cells))
            .min()
            .or_else(|| {
                min_dist_to(&raw_d, &pellet_cells).into_iter().chain(min_dist_to(&raw_d, &power_cells)).min()
            });
        if let Some(dp) = any_pellet {
            sc += 18.0 - dp as f32 * 1.25;
        }

        if dx == cur_dx && dy == cur_dy {
            sc += 0.05;
        }
        if sc > best_score {
            best_score = sc;
            best_code = code;
        }
    }

    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(best_code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}

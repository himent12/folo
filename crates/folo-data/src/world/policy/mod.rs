//! Deterministic scripted policies (`Random`, `Expert`, `Mixed`, `Paired`) for synthetic world environments.
//!
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`) and [`Rng`].

mod arcade;
mod core;
mod game3d;

use crate::rng::Rng;
use crate::world::types::{Action, ActionSpace, EntityState, StepInfo};
use serde::{Deserialize, Serialize};

pub(super) fn find_active<'a>(info: &'a StepInfo, kind: &str) -> Option<&'a EntityState> {
    info.entities.iter().find(|e| e.kind == kind && e.active)
}

pub(super) fn paddle_1d_action(space: &ActionSpace, diff: f32, scale: f32, deadband: f32) -> Action {
    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![(diff / scale).clamp(-1.0, 1.0)]),
        ActionSpace::Discrete { .. } => Action::Discrete(if diff < -deadband {
            1
        } else if diff > deadband {
            2
        } else {
            0
        }),
    }
}

pub(super) fn radial_avoid(
    agent: &EntityState,
    obs: &EntityState,
    mult: f32,
    weight: f32,
    dir: &mut (f32, f32),
) -> bool {
    let (rx, ry) = (agent.x - obs.x, agent.y - obs.y);
    let d2 = rx * rx + ry * ry;
    let avoid = (agent.radius + obs.radius) * mult;
    if d2 > 1e-4 && d2 < avoid * avoid {
        let d = d2.sqrt();
        let w = (avoid - d) / avoid;
        dir.0 += (rx / d) * w * weight;
        dir.1 += (ry / d) * w * weight;
        true
    } else {
        false
    }
}

#[inline]
pub(super) fn sign_dir(v: f32, thresh: f32) -> i32 {
    if v > thresh {
        1
    } else if v < -thresh {
        -1
    } else {
        0
    }
}

#[inline]
pub(super) fn dist2(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (dx, dy) = (ax - bx, ay - by);
    dx * dx + dy * dy
}

pub(super) fn grid_bfs<const N: usize>(
    cols: usize,
    starts: &[(i32, i32)],
    dirs: [(i32, i32); 4],
    is_open: impl Fn(i32, i32) -> bool,
    blocked: Option<&[bool; N]>,
) -> [u8; N] {
    let mut dist = [u8::MAX; N];
    let mut queue = [(0i32, 0i32); N];
    let (mut head, mut tail) = (0usize, 0usize);
    for &(sx, sy) in starts {
        if is_open(sx, sy) {
            let idx = sy as usize * cols + sx as usize;
            if dist[idx] == u8::MAX {
                dist[idx] = 0;
                queue[tail] = (sx, sy);
                tail += 1;
            }
        }
    }
    while head < tail {
        let (x, y) = queue[head];
        head += 1;
        let nd = dist[y as usize * cols + x as usize].saturating_add(1);
        for (dx, dy) in dirs {
            let (nx, ny) = (x + dx, y + dy);
            if !is_open(nx, ny) {
                continue;
            }
            let nidx = ny as usize * cols + nx as usize;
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

/// Behaviour profile for [`ScriptedPolicy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PolicyKind {
    /// Sticky random exploration: repeats the previous action with probability `sticky_prob`.
    Random {
        /// Probability in `[0, 1]` of repeating the previous action.
        sticky_prob: f32,
    },
    /// Continuous controls explore around one random command per episode. Opposite
    /// perturbations cancel in each two-step pair. Discrete actions repeat twice.
    Paired,
    /// Deterministic closed-loop expert tailored to each built-in environment (`arena`, `breakout`, `drive`,
    /// `pong`, `snake`, `shooter`, `pacman`, `fps3d`, `flight3d`, `racer3d`).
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

#[derive(Clone, Debug, Default)]
struct PolicyState {
    last_action: Option<Action>,
    paired_center: Vec<f32>,
    probe_remaining: u8,
    probe_action: Option<Action>,
    snake_step_hint: [Option<f32>; 2],
}

/// Stateful deterministic scripted policy driven by [`PolicyKind`].
#[derive(Clone, Debug)]
pub struct ScriptedPolicy {
    kind: PolicyKind,
    s: PolicyState,
}

impl ScriptedPolicy {
    /// Creates a new scripted policy of `kind`.
    pub fn new(kind: PolicyKind) -> Self {
        ScriptedPolicy { kind, s: PolicyState::default() }
    }

    // Return one action now and keep its partner until the next step. Each
    // complete pair has the same mean for the episode, even near a bound.
    fn paired_action(&mut self, space: &ActionSpace, rng: &mut Rng) -> Action {
        if let Some(partner) = self.s.last_action.take() {
            return partner;
        }
        let ActionSpace::Continuous { dim, low, high, .. } = space else {
            let action = sample_random_action(space, rng);
            self.s.last_action = Some(action.clone());
            return action;
        };
        if self.s.paired_center.is_empty() {
            self.s.paired_center.extend((0..*dim).map(|_| {
                let u = rng.uniform(-1., 1.);
                u.signum() * (0.25 + 0.75 * u.abs())
            }));
        }
        let (mut first, mut second) = (Vec::with_capacity(*dim), Vec::with_capacity(*dim));
        for ((&b, &lo), &hi) in self.s.paired_center.iter().zip(low).zip(high) {
            let delta = rng.uniform(-0.5, 0.5) * (1. - b.abs());
            let scale = |u: f32| {
                // The difference between two finite f32 bounds can overflow in f32.
                let t = 0.5 + 0.5 * f64::from(u);
                (f64::from(lo) * (1. - t) + f64::from(hi) * t) as f32
            };
            first.push(scale(b + delta));
            second.push(scale(b - delta));
        }
        self.s.last_action = Some(Action::Continuous(second));
        Action::Continuous(first)
    }

    /// The policy's configuration.
    pub fn kind(&self) -> &PolicyKind {
        &self.kind
    }

    fn update_snake_step_hint(&mut self, info: &StepInfo) {
        if let Some(head) = find_active(info, "head") {
            if head.vx.abs() > 0.25 {
                self.s.snake_step_hint[0] = Some(head.vx.abs());
            }
            if head.vy.abs() > 0.25 {
                self.s.snake_step_hint[1] = Some(head.vy.abs());
            }
            let mut prev = (head.x, head.y);
            for b in info.entities.iter().filter(|e| e.kind == "body" && e.active) {
                let (dx, dy) = ((b.x - prev.0).abs(), (b.y - prev.1).abs());
                if dx > 0.5 && dy < 0.25 {
                    self.s.snake_step_hint[0] = Some(dx);
                }
                if dy > 0.5 && dx < 0.25 {
                    self.s.snake_step_hint[1] = Some(dy);
                }
                prev = (b.x, b.y);
            }
        }
    }
}

impl Policy for ScriptedPolicy {
    fn reset(&mut self) {
        self.s = PolicyState::default();
    }

    fn act(&mut self, env_name: &str, space: &ActionSpace, info: &StepInfo, rng: &mut Rng) -> Action {
        if env_name == "snake" {
            if info.step == 0 {
                self.s.snake_step_hint = [None, None];
            }
            self.update_snake_step_hint(info);
        }
        let pick_expert = |hint: [Option<f32>; 2]| {
            if env_name == "snake" {
                arcade::snake_expert_with_hint(space, info, hint)
            } else {
                expert_action(env_name, space, info)
            }
        };
        let action = match &self.kind {
            PolicyKind::Random { sticky_prob } => {
                if let Some(prev) = &self.s.last_action
                    && rng.chance(*sticky_prob)
                {
                    prev.clone()
                } else {
                    sample_random_action(space, rng)
                }
            }
            PolicyKind::Paired => return self.paired_action(space, rng),
            PolicyKind::Expert => pick_expert(self.s.snake_step_hint),
            PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
                if self.s.probe_remaining > 0 {
                    self.s.probe_remaining -= 1;
                    self.s.probe_action.clone().unwrap_or_else(|| sample_edge_action(space, rng))
                } else if rng.chance(*edge_probe_prob) {
                    let act = sample_edge_action(space, rng);
                    self.s.probe_remaining = (2 + rng.below(4)) as u8;
                    self.s.probe_action = Some(act.clone());
                    act
                } else if let Some(prev) = &self.s.last_action
                    && rng.chance(*sticky_prob)
                {
                    prev.clone()
                } else if rng.chance(*expert_prob) {
                    pick_expert(self.s.snake_step_hint)
                } else {
                    sample_random_action(space, rng)
                }
            }
        };
        self.s.last_action = Some(action.clone());
        action
    }
}

fn sample_random_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => Action::Discrete(rng.below(names.len()) as u32),
        ActionSpace::Continuous { dim, low, high, .. } => {
            let sample = |i: usize| {
                let (lo, hi) = (low[i], high[i]);
                // Preserve the seeded f32 sequence for ordinary bounds. Even
                // finite endpoints can have a span that overflows in f32.
                let t = rng.f32();
                let x = lo + (hi - lo) * t;
                if (lo..=hi).contains(&x) {
                    x
                } else {
                    let t = f64::from(t);
                    (f64::from(lo) * (1. - t) + f64::from(hi) * t) as f32
                }
            };
            Action::Continuous((0..*dim).map(sample).collect())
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
        "arena" => core::arena_expert(space, info),
        "breakout" => core::breakout_expert(space, info),
        "drive" => core::drive_expert(space, info),
        "pong" => arcade::pong_expert(space, info),
        "snake" => arcade::snake_expert(space, info),
        "shooter" => arcade::shooter_expert(space, info),
        "pacman" => arcade::pacman_expert(space, info),
        "fps3d" => game3d::fps3d_expert(space, info),
        "flight3d" => game3d::flight3d_expert(space, info),
        "racer3d" => game3d::racer3d_expert(space, info),
        _ => space.default_action(),
    }
}

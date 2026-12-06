//! Unified game registry mapping all 9 built-in 2D & 3D FOLO world environments to their
//! defaults (resolution, action space, mixed exploration+oracle data policy, and MPC planner).

use std::sync::Arc;

use folo_data::{
    Rng, Split, mix_seed,
    world::{
        Action, ActionSpace, EnvConfig, Environment, EpisodeTransitions, InMemoryEpisode,
        InMemoryWorldDataset, Policy, PolicyKind, ScriptedPolicy, create_env,
    },
};
use folo_world::{PlannerConfig, PlannerKind, Result, WorldError};
use serde::{Deserialize, Serialize};

use crate::args::PlannerChoice;

/// All 9 supported games across 2D core, 2D arcade, and 3D game suites.
pub const GAME_NAMES: [&str; 9] =
    ["arena", "breakout", "pong", "snake", "shooter", "pacman", "fps3d", "flight3d", "racer3d"];

/// High-level genre bucket used for reporting and viewer styling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameCategory {
    Core2d,
    Arcade2d,
    Game3d,
}

impl GameCategory {
    /// Human-readable label shown in CLI logs and HTML viewers.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Core2d => "2D Core",
            Self::Arcade2d => "2D Arcade",
            Self::Game3d => "3D Game",
        }
    }
}

/// Static descriptor for one built-in FOLO game environment.
#[derive(Debug, Clone, Copy)]
pub struct GameSpec {
    /// Canonical `folo_data::world::create_env` environment name.
    pub name: &'static str,
    /// Display title for reports and HTML viewers.
    pub title: &'static str,
    /// Genre bucket (`2D Core`, `2D Arcade`, or `3D Game`).
    pub category: GameCategory,
    /// Default `[width, height]` frame resolution.
    pub default_resolution: [u32; 2],
    /// Nominal framerate in FPS.
    pub default_fps: f32,
    /// Default maximum steps per episode.
    pub default_episode_len: usize,
    /// Whether the game defaults to continuous actions when `--continuous` is `auto`.
    pub default_continuous: bool,
    /// Whether the game supports toggling continuous actions via `EnvConfig::continuous`.
    pub supports_continuous: bool,
    /// Default MPC planning strategy when `--planner auto` is selected.
    pub default_planner: PlannerKind,
    /// Default MPC lookahead horizon (macro-actions).
    pub default_horizon: usize,
    /// Default penalty subtracted when the world model predicts termination.
    pub default_terminal_penalty: f32,
    /// Scripted expert probability in the mixed data-collection policy.
    pub data_expert_prob: f32,
    /// Action stickiness probability in the mixed data-collection policy.
    pub data_sticky_prob: f32,
    /// Adversarial edge-probe burst probability in the mixed data-collection policy.
    pub data_edge_probe_prob: f32,
    /// Short human-readable summary of game mechanics.
    pub summary: &'static str,
}

/// Complete registry of all 9 built-in 2D and 3D games.
pub const GAME_SPECS: [GameSpec; 9] = [
    GameSpec {
        name: "arena",
        title: "2D Arena",
        category: GameCategory::Core2d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 64,
        default_continuous: false,
        supports_continuous: true,
        default_planner: PlannerKind::BeamSearch,
        default_horizon: 4,
        default_terminal_penalty: 1.0,
        data_expert_prob: 0.55,
        data_sticky_prob: 0.45,
        data_edge_probe_prob: 0.15,
        summary: "Collect targets while dodging hazards in a bounded 2D arena",
    },
    GameSpec {
        name: "breakout",
        title: "Breakout",
        category: GameCategory::Core2d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: true,
        default_planner: PlannerKind::Exhaustive,
        default_horizon: 4,
        default_terminal_penalty: 2.0,
        data_expert_prob: 0.60,
        data_sticky_prob: 0.35,
        data_edge_probe_prob: 0.12,
        summary: "Deflect the ball with the paddle to shatter bricks without missing",
    },
    GameSpec {
        name: "pong",
        title: "Pong",
        category: GameCategory::Arcade2d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: true,
        default_planner: PlannerKind::Exhaustive,
        default_horizon: 4,
        default_terminal_penalty: 2.0,
        data_expert_prob: 0.60,
        data_sticky_prob: 0.35,
        data_edge_probe_prob: 0.12,
        summary: "Classic 2D paddle rally against an AI opponent",
    },
    GameSpec {
        name: "snake",
        title: "Snake",
        category: GameCategory::Arcade2d,
        default_resolution: [64, 64],
        default_fps: 12.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: false,
        default_planner: PlannerKind::BeamSearch,
        default_horizon: 5,
        default_terminal_penalty: 3.0,
        data_expert_prob: 0.60,
        data_sticky_prob: 0.30,
        data_edge_probe_prob: 0.12,
        summary: "Steer the growing snake to eat apples while avoiding walls and self-collision",
    },
    GameSpec {
        name: "shooter",
        title: "Space Shooter",
        category: GameCategory::Arcade2d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: false,
        default_planner: PlannerKind::BeamSearch,
        default_horizon: 4,
        default_terminal_penalty: 2.5,
        data_expert_prob: 0.58,
        data_sticky_prob: 0.35,
        data_edge_probe_prob: 0.14,
        summary: "Strafe and fire to clear descending enemy waves while dodging incoming fire",
    },
    GameSpec {
        name: "pacman",
        title: "Pac-Maze",
        category: GameCategory::Arcade2d,
        default_resolution: [64, 64],
        default_fps: 12.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: false,
        default_planner: PlannerKind::BeamSearch,
        default_horizon: 5,
        default_terminal_penalty: 3.0,
        data_expert_prob: 0.60,
        data_sticky_prob: 0.35,
        data_edge_probe_prob: 0.12,
        summary: "Navigate the maze collecting pellets and power-ups while evading ghosts",
    },
    GameSpec {
        name: "fps3d",
        title: "3D Corridor FPS",
        category: GameCategory::Game3d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: true,
        default_planner: PlannerKind::BeamSearch,
        default_horizon: 4,
        default_terminal_penalty: 2.5,
        data_expert_prob: 0.58,
        data_sticky_prob: 0.40,
        data_edge_probe_prob: 0.14,
        summary: "First-person 3D raycast shooter navigating corridors and engaging targets",
    },
    GameSpec {
        name: "flight3d",
        title: "3D Starfighter Flight",
        category: GameCategory::Game3d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 96,
        default_continuous: false,
        supports_continuous: true,
        default_planner: PlannerKind::BeamSearch,
        default_horizon: 4,
        default_terminal_penalty: 2.5,
        data_expert_prob: 0.58,
        data_sticky_prob: 0.40,
        data_edge_probe_prob: 0.14,
        summary: "3D perspective starfighter weaving through gates and shooting drones",
    },
    GameSpec {
        name: "racer3d",
        title: "3D Circuit Racer",
        category: GameCategory::Game3d,
        default_resolution: [64, 64],
        default_fps: 15.0,
        default_episode_len: 96,
        default_continuous: true,
        supports_continuous: true,
        default_planner: PlannerKind::Cem,
        default_horizon: 5,
        default_terminal_penalty: 2.0,
        data_expert_prob: 0.60,
        data_sticky_prob: 0.45,
        data_edge_probe_prob: 0.14,
        summary: "3D pseudo-perspective high-speed circuit racing with steering and throttle",
    },
];

/// Look up a [`GameSpec`] by name (case-insensitive).
pub fn find_game(name: &str) -> Result<&'static GameSpec> {
    let key = name.trim().to_ascii_lowercase();
    GAME_SPECS.iter().find(|g| g.name == key).ok_or_else(|| {
        WorldError::Invalid(format!("unknown game `{name}` (supported: {})", GAME_NAMES.join(", ")))
    })
}

impl GameSpec {
    /// Build a validated [`EnvConfig`] for this game with optional resolution/step/action overrides.
    pub fn env_config(
        &self,
        resolution: Option<[u32; 2]>,
        max_steps: usize,
        continuous: Option<bool>,
    ) -> EnvConfig {
        let eff_continuous = match continuous {
            Some(c) if self.supports_continuous => Some(c),
            Some(true) => Some(false),
            Some(false) => Some(false),
            None => Some(self.default_continuous),
        };
        EnvConfig {
            resolution: resolution.unwrap_or(self.default_resolution),
            fps: self.default_fps,
            max_steps: max_steps.max(1) as u32,
            continuous: eff_continuous,
        }
    }

    /// Construct a fresh [`Environment`] instance for this game.
    pub fn make_env(
        &self,
        resolution: Option<[u32; 2]>,
        max_steps: usize,
        continuous: Option<bool>,
    ) -> Result<Box<dyn Environment>> {
        let cfg = self.env_config(resolution, max_steps, continuous);
        create_env(self.name, cfg).map_err(|e| WorldError::Invalid(e.to_string()))
    }

    /// Mixed data-collection policy blending scripted oracle maneuvers with sticky random
    /// exploration and adversarial edge-probe bursts so the world model observes both winning
    /// trajectories and terminal failure modes.
    pub fn data_policy(&self) -> PolicyKind {
        PolicyKind::Mixed {
            expert_prob: self.data_expert_prob,
            sticky_prob: self.data_sticky_prob,
            edge_probe_prob: self.data_edge_probe_prob,
        }
    }

    /// Resolve a [`PlannerConfig`] tailored to this game, its active [`ActionSpace`], and CLI
    /// overrides.
    #[allow(clippy::too_many_arguments)]
    pub fn planner_config(
        &self,
        action_space: &ActionSpace,
        choice: PlannerChoice,
        horizon_opt: Option<usize>,
        branches_opt: Option<usize>,
        beam_width_opt: Option<usize>,
        iterations_opt: Option<usize>,
        discount: f32,
        terminal_penalty_opt: Option<f32>,
        seed: u64,
    ) -> Result<PlannerConfig> {
        let kind = match choice {
            PlannerChoice::Auto => {
                if action_space.is_continuous() {
                    PlannerKind::Cem
                } else {
                    self.default_planner
                }
            }
            PlannerChoice::Exhaustive => PlannerKind::Exhaustive,
            PlannerChoice::BeamSearch => PlannerKind::BeamSearch,
            PlannerChoice::Cem => PlannerKind::Cem,
            PlannerChoice::Mppi => PlannerKind::Mppi,
        };
        let horizon = horizon_opt.unwrap_or(self.default_horizon);
        let terminal_penalty = terminal_penalty_opt.unwrap_or(self.default_terminal_penalty);

        let mut cfg = match kind {
            PlannerKind::Exhaustive => {
                let mut c = PlannerConfig::exhaustive(horizon);
                if let Some(max_b) = branches_opt {
                    c = c.with_max_branches(max_b);
                }
                c
            }
            PlannerKind::BeamSearch => {
                let beam_w = beam_width_opt.unwrap_or(8);
                let mut c = PlannerConfig::beam_search(horizon, beam_w);
                if let Some(b) = branches_opt {
                    c = c.with_continuous_branch_factor(b);
                }
                c
            }
            PlannerKind::Cem => {
                let samples = branches_opt.unwrap_or(32);
                let elites = if samples == 0 { 1 } else { (samples / 4).max(1).min(samples) };
                let iters = iterations_opt.unwrap_or(3);
                PlannerConfig::cem(horizon, samples, elites, iters)
            }
            PlannerKind::Mppi => {
                let samples = branches_opt.unwrap_or(32);
                let mut c = PlannerConfig::mppi(horizon, samples, 1.0);
                if let Some(iters) = iterations_opt {
                    c = c.with_iterations(iters);
                }
                c
            }
        };
        cfg = cfg.with_discount(discount).with_terminal_penalty(terminal_penalty).with_seed(seed);
        cfg.validate(action_space)?;
        Ok(cfg)
    }
}

/// Format an [`Action`] into a concise human-readable label using its [`ActionSpace`].
pub fn format_action(action: &Action, space: &ActionSpace) -> String {
    match (action, space) {
        (Action::Discrete(idx), ActionSpace::Discrete { names }) => {
            names.get(*idx as usize).cloned().unwrap_or_else(|| format!("act#{idx}"))
        }
        (Action::Continuous(vals), ActionSpace::Continuous { names, .. }) => {
            let parts: Vec<String> = vals
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let key = names.get(i).map(String::as_str).unwrap_or("a");
                    format!("{key}={v:+.2}")
                })
                .collect();
            parts.join(" ")
        }
        (Action::Discrete(idx), _) => format!("act#{idx}"),
        (Action::Continuous(vals), _) => {
            let parts: Vec<String> = vals.iter().map(|v| format!("{v:+.2}")).collect();
            format!("[{}]", parts.join(", "))
        }
    }
}

/// Collect a deterministic in-memory dataset of mixed oracle + exploration episodes for `spec`.
///
/// Episode mix ensures the world model observes both high-return expert play and recovery/failure
/// transitions: ~70% use the game's mixed expert+sticky+edge-probe policy, ~15% use pure expert
/// demonstrations, and ~15% use sticky random exploration.
#[allow(clippy::too_many_arguments)]
pub fn collect_dataset(
    spec: &GameSpec,
    split: Split,
    resolution: [u32; 2],
    continuous: Option<bool>,
    episodes: usize,
    episode_len: usize,
    seed: u64,
) -> Result<Arc<InMemoryWorldDataset>> {
    if episodes == 0 {
        return Err(WorldError::Invalid("collect_dataset requires episodes >= 1".into()));
    }
    if episode_len == 0 {
        return Err(WorldError::Invalid("collect_dataset requires episode_len >= 1".into()));
    }
    let env_cfg = spec.env_config(Some(resolution), episode_len, continuous);
    let mut eps = Vec::with_capacity(episodes);
    let mut action_space = None;
    let mixed_kind = spec.data_policy();

    for ep in 0..episodes {
        let mut env = create_env(spec.name, env_cfg.clone())
            .map_err(|e| WorldError::Invalid(format!("create_env({}): {e}", spec.name)))?;
        let space = env.action_space();
        action_space = Some(space.clone());

        let policy_kind = if episodes >= 6 && ep % 7 == 0 {
            PolicyKind::Expert
        } else if episodes >= 6 && ep % 7 == 1 {
            PolicyKind::Random { sticky_prob: 0.25 }
        } else {
            mixed_kind.clone()
        };
        let mut policy = ScriptedPolicy::new(policy_kind);
        policy.reset();

        let ep_seed = mix_seed(&[seed, ep as u64, 0x6A3E_DA7A]);
        let mut act_rng = Rng::derive(&[ep_seed, 0xA1C7_1045]);
        let init = env.reset(ep_seed);

        let mut frames = Vec::with_capacity(episode_len + 1);
        let mut actions_discrete = Vec::new();
        let mut actions_continuous = Vec::new();
        let mut rewards = Vec::with_capacity(episode_len);
        let mut dones = Vec::with_capacity(episode_len);

        frames.push(init.frame);
        let mut info = init.info;

        for _ in 0..episode_len {
            let act = policy.act(spec.name, &space, &info, &mut act_rng);
            match &act {
                Action::Discrete(a) => actions_discrete.push(*a),
                Action::Continuous(v) => actions_continuous.extend_from_slice(v),
            }
            let step = env.step(&act);
            frames.push(step.frame);
            rewards.push(step.reward);
            dones.push(step.done);
            info = step.info;
            if step.done.is_done() {
                break;
            }
        }

        eps.push(InMemoryEpisode {
            id: format!("{}_{ep:04}", spec.name),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous,
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }

    Ok(Arc::new(InMemoryWorldDataset {
        split,
        action_space: action_space.expect("episodes >= 1"),
        fps: spec.default_fps,
        resolution,
        has_rewards: true,
        has_dones: true,
        episodes: eps,
    }))
}

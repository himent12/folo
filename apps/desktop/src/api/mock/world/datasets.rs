//! Mock world environment catalog and synthetic episode datasets (`arena`, `breakout`, `drive`).

use folo_data::world::{ActionSpace, ENV_NAMES, EnvConfig, Policy, PolicyKind, ScriptedPolicy, create_env};

use crate::api::*;
use crate::synth::hash;

use super::{EpisodeRollout, action_space_to_api, action_to_api, err};

const DEFAULT_ENV_RES: u32 = 64;
const DEFAULT_ENV_STEPS: u32 = 64;

pub(super) fn canonical_env(id: &str) -> ApiResult<&'static str> {
    let lower = id.trim().to_ascii_lowercase();
    ENV_NAMES
        .iter()
        .copied()
        .find(|&n| n == lower)
        .ok_or_else(|| err("world_env_not_found", format!("Unknown world environment '{id}'")))
}

pub(super) fn env_catalog() -> Vec<WorldEnvInfo> {
    let entries: &[(&str, &str, &str)] = &[
        (
            "arena",
            "Arena",
            "2D physics arena with a controllable player disc, elastic bouncing shapes, static obstacles, and collectible stars.",
        ),
        (
            "breakout",
            "Breakout",
            "Arcade brick-breaker with a controllable paddle, swept ball-brick collisions, and a persistent 4x6 brick grid.",
        ),
        (
            "drive",
            "Drive",
            "Top-down driving on a winding closed track with continuous steering and throttle, checkpoint gates, and a patrolling hazard.",
        ),
    ];
    entries
        .iter()
        .map(|&(id, name, description)| {
            let env = create_env(
                id,
                EnvConfig {
                    resolution: [DEFAULT_ENV_RES, DEFAULT_ENV_RES],
                    max_steps: DEFAULT_ENV_STEPS,
                    ..EnvConfig::default()
                },
            )
            .expect("built-in world env");
            WorldEnvInfo {
                id: id.into(),
                name: name.into(),
                description: description.into(),
                default_resolution: DEFAULT_ENV_RES,
                fps: env.fps(),
                action_space: action_space_to_api(&env.action_space()),
                default_steps: DEFAULT_ENV_STEPS,
            }
        })
        .collect()
}

pub(super) fn make_eval_report(
    psnr_1: f32,
    ssim_1: f32,
    delta_psnr: f32,
    acs_acc: f32,
    acs_div: f32,
    horizon: u32,
    step_ms: f64,
) -> WorldEvalReport {
    let rollout = [1u32, 2, 4, 8]
        .into_iter()
        .filter(|&h| h <= horizon.max(1))
        .map(|h| {
            let decay = (h - 1) as f32;
            let psnr = (psnr_1 - decay * 1.15).max(16.0);
            let ssim = (ssim_1 - decay * 0.028).clamp(0.45, 0.99);
            let mse = 10.0f32.powf(-psnr / 10.0);
            let delta_l1 = (0.018 + decay * 0.008).min(0.25);
            WorldHorizonMetric { horizon: h, psnr: Some(psnr), ssim, mse, delta_l1 }
        })
        .collect();
    WorldEvalReport {
        psnr_1step: Some(psnr_1),
        ssim_1step: ssim_1,
        copy_last_delta_psnr: Some(delta_psnr),
        acs_acc,
        acs_div,
        rollout,
        step_ms,
        fps: 1000.0 / step_ms.max(0.1),
        reward_mae: Some(0.042),
        done_f1: Some(0.96),
    }
}

#[derive(Clone)]
pub(super) struct MockWorldDataset {
    pub(super) meta: WorldDataset,
    pub(super) stats: WorldDatasetStats,
    pub(super) env_name: String,
    pub(super) steps_per_ep: u32,
    pub(super) seed: u64,
}

impl MockWorldDataset {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        id: String,
        name: String,
        env_name: &str,
        episodes: u32,
        steps: u32,
        resolution: u32,
        val_fraction: f32,
        seed: u64,
        created: String,
    ) -> Self {
        let env = create_env(
            env_name,
            EnvConfig { resolution: [resolution, resolution], max_steps: steps, ..EnvConfig::default() },
        )
        .expect("built-in world env");
        let space = env.action_space();
        let val = (((episodes as f64) * (val_fraction as f64)).round() as u32).min(episodes);
        let train = episodes - val;
        let frames_per_ep = steps as u64 + 1;
        let total_frames = episodes as u64 * frames_per_ep;
        let bytes = total_frames * resolution as u64 * resolution as u64 * 3;
        let action_counts = match &space {
            ActionSpace::Discrete { names } => {
                let per = (episodes as u64 * steps as u64) / names.len().max(1) as u64;
                vec![per; names.len()]
            }
            ActionSpace::Continuous { .. } => Vec::new(),
        };
        let stats = WorldDatasetStats {
            episodes: episodes as u64,
            frames: total_frames,
            min_episode_len: frames_per_ep,
            max_episode_len: frames_per_ep,
            mean_episode_len: frames_per_ep as f64,
            action_counts,
            bytes,
        };
        let meta = WorldDataset {
            id,
            name: name.clone(),
            path: format!("mock://{name}"),
            format: WorldDatasetFormat::Packed,
            env: Some(env_name.into()),
            resolution,
            fps: env.fps(),
            action_space: action_space_to_api(&space),
            episodes: episodes as u64,
            frames: total_frames,
            splits: WorldSplits { train: train as u64, val: val as u64, test: 0 },
            has_rewards: true,
            has_dones: true,
            created,
            stats: None,
        };
        Self { meta, stats, env_name: env_name.into(), steps_per_ep: steps, seed }
    }

    pub(super) fn episode_id(&self, idx: u64) -> String {
        format!("{}-ep{idx:04}", self.env_name)
    }

    pub(super) fn split_of(&self, idx: u64) -> Split {
        if idx < self.meta.splits.train { Split::Train } else { Split::Val }
    }

    pub(super) fn parse_episode_idx(&self, episode_id: &str) -> Option<u64> {
        let prefix = format!("{}-ep", self.env_name);
        let idx: u64 = episode_id.strip_prefix(&prefix)?.parse().ok()?;
        (idx < self.meta.episodes).then_some(idx)
    }

    pub(super) fn rollout_episode(&self, ep_idx: u64) -> ApiResult<EpisodeRollout> {
        let ep_seed = folo_data::mix_seed(&[self.seed, ep_idx, 0xE915_0DE5]);
        let mut env = create_env(
            &self.env_name,
            EnvConfig {
                resolution: [self.meta.resolution, self.meta.resolution],
                max_steps: self.steps_per_ep,
                ..EnvConfig::default()
            },
        )
        .map_err(|e| err("internal", e.to_string()))?;
        let space = env.action_space();
        let mut policy = ScriptedPolicy::new(PolicyKind::default());
        policy.reset();
        let mut rng = folo_data::Rng::derive(&[ep_seed, 0xA1C7_1045]);

        let first = env.reset(ep_seed);
        let mut frames = Vec::with_capacity(self.steps_per_ep as usize + 1);
        let mut actions = Vec::with_capacity(self.steps_per_ep as usize);
        let mut rewards = Vec::with_capacity(self.steps_per_ep as usize);
        let mut dones = Vec::with_capacity(self.steps_per_ep as usize);
        frames.push(first.frame);
        let mut info = first.info;
        for _ in 0..self.steps_per_ep {
            let act = policy.act(env.name(), &space, &info, &mut rng);
            let out = env.step(&act);
            actions.push(action_to_api(&act));
            rewards.push(out.reward);
            dones.push(out.done.is_done());
            frames.push(out.frame);
            info = out.info;
            if out.done.is_done() {
                break;
            }
        }
        Ok((frames, actions, rewards, dones))
    }
}

pub(super) fn make_synth_id(name: &str, seq: u64) -> String {
    format!("wds_{:04x}", (hash(name) ^ seq) & 0xFFFF)
}

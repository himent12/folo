//! Synthetic image and `InMemoryWorldDataset` builders shared across `folo-world` tests.
#![allow(dead_code)]

use std::sync::Arc;

use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy,
    PolicyKind, ScriptedPolicy, create_env,
};
use folo_data::{Image, Split};

use super::builders::{continuous_space, discrete_space};

/// Builds a synthetic RGB gradient pattern image of dimensions `(w, h)` salted by `salt`.
pub fn synth_image(w: u32, h: u32, salt: u8) -> Image {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * (w as usize) + x) * 3;
            data[idx] = ((x * 7 + y * 3 + salt as usize * 19) & 0xFF) as u8;
            data[idx + 1] = ((x * 5 + y * 11 + salt as usize * 31) & 0xFF) as u8;
            data[idx + 2] = ((x * 13 + y * 2 + salt as usize * 47) & 0xFF) as u8;
        }
    }
    Image { width: w, height: h, data }
}

/// Builds a vector of square `size x size` synthetic images from `salts`.
pub fn synth_images(size: u32, salts: &[u8]) -> Vec<Image> {
    salts.iter().map(|&s| synth_image(size, size, s)).collect()
}

/// Builds an `InMemoryEpisode` with discrete actions and optional rewards/dones.
pub fn build_episode(
    id: impl Into<String>,
    frames: Vec<Image>,
    actions_discrete: Vec<u32>,
    rewards: Option<Vec<f32>>,
    dones: Option<Vec<DoneFlag>>,
) -> InMemoryEpisode {
    InMemoryEpisode {
        id: id.into(),
        frames,
        transitions: EpisodeTransitions {
            actions_discrete,
            actions_continuous: Vec::new(),
            rewards,
            dones,
        },
        meta_json: None,
    }
}

/// Wraps `episodes` into an `InMemoryWorldDataset`, inferring `has_rewards` / `has_dones` from the first episode.
pub fn build_dataset(
    split: Split,
    action_space: ActionSpace,
    size: u32,
    episodes: Vec<InMemoryEpisode>,
) -> InMemoryWorldDataset {
    let has_rewards = episodes.first().is_some_and(|e| e.transitions.rewards.is_some());
    let has_dones = episodes.first().is_some_and(|e| e.transitions.dones.is_some());
    InMemoryWorldDataset { split, action_space, fps: 15.0, resolution: [size, size], has_rewards, has_dones, episodes }
}

#[allow(clippy::too_many_arguments)]
fn build_synth_dataset(
    size: u32,
    split: Split,
    fps: f32,
    action_space: ActionSpace,
    ep_lens: &[usize],
    prefix: &str,
    rgb_fn: impl Fn(usize, usize) -> [u8; 3],
    trans_fn: impl Fn(usize, usize) -> EpisodeTransitions,
) -> Arc<InMemoryWorldDataset> {
    let episodes = ep_lens
        .iter()
        .enumerate()
        .map(|(ep, &len)| InMemoryEpisode {
            id: format!("{prefix}_{ep}"),
            frames: (0..len).map(|f| Image::new(size, size, rgb_fn(ep, f))).collect(),
            transitions: trans_fn(ep, len - 1),
            meta_json: None,
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split,
        action_space,
        fps,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

/// Builds a synthetic 3-action discrete training dataset with optional interior terminal flags.
pub fn synth_disc_dataset(size: u32, ep_lens: &[usize], interior_dones: bool) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
        Split::Train,
        10.0,
        ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] },
        ep_lens,
        "disc_ep",
        |ep, f| {
            [
                ((ep * 70 + f * 29 + 15) % 255) as u8,
                ((ep * 45 + f * 31 + 40) % 255) as u8,
                (230usize.saturating_sub(f * 23 + ep * 17) % 255) as u8,
            ]
        },
        |ep, steps| {
            let mut dones = vec![DoneFlag::Running; steps];
            if interior_dones && steps >= 5 {
                dones[3] = if ep % 2 == 0 { DoneFlag::Terminated } else { DoneFlag::Truncated };
            }
            dones[steps - 1] = DoneFlag::Terminated;
            EpisodeTransitions {
                actions_discrete: (0..steps).map(|s| ((ep + s) % 3) as u32).collect(),
                actions_continuous: Vec::new(),
                rewards: Some((0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.1 }).collect()),
                dones: Some(dones),
            }
        },
    )
}

/// Builds a synthetic continuous-action training dataset of dimension `dim`.
pub fn synth_cont_dataset(size: u32, dim: usize) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
        Split::Train,
        10.0,
        continuous_space(dim),
        &[3, 7],
        "cont_ep",
        |ep, f| {
            [
                ((ep * 80 + f * 33 + 25) % 255) as u8,
                ((ep * 35 + f * 27 + 60) % 255) as u8,
                (210usize.saturating_sub(f * 19) % 255) as u8,
            ]
        },
        |ep, steps| {
            let mut dones = vec![DoneFlag::Running; steps];
            dones[steps - 1] = DoneFlag::Terminated;
            EpisodeTransitions {
                actions_discrete: Vec::new(),
                actions_continuous: (0..steps)
                    .flat_map(|s| {
                        (0..dim).map(move |d| (((ep + s + d) as f32 * 0.25) - 0.5).clamp(-1.0, 1.0))
                    })
                    .collect(),
                rewards: Some(vec![0.0; steps]),
                dones: Some(dones),
            }
        },
    )
}

/// Records `num_episodes` episodes from built-in environment `env_name` using `ScriptedPolicy::default()`.
pub fn record_env_dataset(
    env_name: &str,
    size: u32,
    num_episodes: usize,
    steps_per_ep: usize,
    seed: u64,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [size, size], max_steps: steps_per_ep as u32, ..EnvConfig::default() };
    let mut episodes = Vec::with_capacity(num_episodes);
    let mut space = ActionSpace::Discrete { names: vec!["a0".into()] };
    for ep in 0..num_episodes {
        let mut env = create_env(env_name, env_cfg.clone()).unwrap();
        space = env.action_space();
        let mut pol = ScriptedPolicy::new(PolicyKind::default());
        pol.reset();
        let mut rng = folo_data::Rng::new(seed + ep as u64);
        let init = env.reset(seed * 31 + ep as u64);
        let mut frames = vec![init.frame];
        let mut info = init.info;
        let (mut actions_discrete, mut actions_continuous) = (Vec::new(), Vec::new());
        let (mut rewards, mut dones) = (Vec::with_capacity(steps_per_ep), Vec::with_capacity(steps_per_ep));
        for _ in 0..steps_per_ep {
            let a = pol.act(env_name, &space, &info, &mut rng);
            match &a {
                folo_data::world::Action::Discrete(i) => actions_discrete.push(*i),
                folo_data::world::Action::Continuous(v) => actions_continuous.extend_from_slice(v),
            }
            let out = env.step(&a);
            frames.push(out.frame);
            rewards.push(out.reward);
            dones.push(out.done);
            info = out.info;
            if !matches!(out.done, DoneFlag::Running) {
                break;
            }
        }
        episodes.push(InMemoryEpisode {
            id: format!("ep_{ep}"),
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
    Arc::new(InMemoryWorldDataset {
        split,
        action_space: space,
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

/// Shorthand for recording `arena` training episodes at `size x size`.
pub fn arena_ds(episodes: usize, steps: usize, size: u32, seed: u64) -> Arc<InMemoryWorldDataset> {
    record_env_dataset("arena", size, episodes, steps, seed, Split::Train)
}

/// Builds a synthetic solid-color dataset with `num_episodes` episodes of `steps` transitions.
pub fn make_solid_dataset(
    size: u32,
    num_episodes: usize,
    steps: usize,
    num_actions: usize,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
        split,
        15.0,
        discrete_space(num_actions),
        &vec![steps + 1; num_episodes],
        "ep",
        |ep, s| {
            let v = ((ep * 37 + s * 29) % 256) as u8;
            [v, v.wrapping_add(50), v.wrapping_add(100)]
        },
        |ep, steps| EpisodeTransitions {
            actions_discrete: (0..steps).map(|s| ((ep + s) % num_actions) as u32).collect(),
            actions_continuous: Vec::new(),
            rewards: Some((0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.0 }).collect()),
            dones: Some(
                (0..steps)
                    .map(|s| if s + 1 == steps { DoneFlag::Terminated } else { DoneFlag::Running })
                    .collect(),
            ),
        },
    )
}

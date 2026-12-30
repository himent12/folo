//! Synthetic image and `InMemoryWorldDataset` builders shared across `folo-world` tests.
#![allow(dead_code)]

use std::sync::Arc;

use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, FrameNormalize, InMemoryEpisode,
    InMemoryWorldDataset, Policy, PolicyKind, ScriptedPolicy, SequenceLoader, SequenceLoaderConfig,
    create_env,
};
use folo_data::{Image, Split};

use super::builders::continuous_space;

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

pub fn synth_images(size: u32, salts: &[u8]) -> Vec<Image> {
    salts.iter().map(|&s| synth_image(size, size, s)).collect()
}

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
        transitions: EpisodeTransitions { actions_discrete, actions_continuous: Vec::new(), rewards, dones },
        meta_json: None,
    }
}

pub fn build_dataset(
    split: Split,
    action_space: ActionSpace,
    size: u32,
    episodes: Vec<InMemoryEpisode>,
) -> InMemoryWorldDataset {
    let has_rewards = episodes.first().is_some_and(|e| e.transitions.rewards.is_some());
    let has_dones = episodes.first().is_some_and(|e| e.transitions.dones.is_some());
    InMemoryWorldDataset {
        split,
        action_space,
        fps: 15.0,
        resolution: [size, size],
        has_rewards,
        has_dones,
        episodes,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_synth_dataset(
    size: u32,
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
        split: Split::Train,
        action_space,
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

pub fn synth_disc_dataset(size: u32, ep_lens: &[usize], interior_dones: bool) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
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

pub fn synth_cont_dataset(size: u32, dim: usize) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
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

#[allow(clippy::too_many_arguments)]
pub fn record_env_dataset_with(
    env_name: &str,
    env_cfg: EnvConfig,
    num_episodes: usize,
    steps_per_ep: usize,
    policy_kind: PolicyKind,
    ep_seed_fn: impl Fn(usize) -> u64,
    pol_rng_fn: impl Fn(usize) -> folo_data::Rng,
    stop_on_done: bool,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    let mut episodes = Vec::with_capacity(num_episodes);
    let mut space = ActionSpace::Discrete { names: vec!["a0".into()] };
    for ep in 0..num_episodes {
        let mut env = create_env(env_name, env_cfg.clone()).unwrap();
        space = env.action_space();
        let mut pol = ScriptedPolicy::new(policy_kind.clone());
        pol.reset();
        let mut rng = pol_rng_fn(ep);
        let init = env.reset(ep_seed_fn(ep));
        let (mut frames, mut info) = (vec![init.frame], init.info);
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
            if stop_on_done && !matches!(out.done, DoneFlag::Running) {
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
        fps: env_cfg.fps,
        resolution: env_cfg.resolution,
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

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
    record_env_dataset_with(
        env_name,
        env_cfg,
        num_episodes,
        steps_per_ep,
        PolicyKind::default(),
        |ep| seed * 31 + ep as u64,
        |ep| folo_data::Rng::new(seed + ep as u64),
        true,
        split,
    )
}

pub fn arena_ds(episodes: usize, steps: usize, size: u32, seed: u64) -> Arc<InMemoryWorldDataset> {
    record_env_dataset("arena", size, episodes, steps, seed, Split::Train)
}

pub fn seq_loader(
    ds: Arc<InMemoryWorldDataset>,
    batch_size: usize,
    ctx: usize,
    size: [u32; 2],
) -> SequenceLoader {
    SequenceLoader::new(
        ds,
        SequenceLoaderConfig {
            batch_size,
            context_len: ctx,
            rollout_len: 1,
            size,
            u8_frames: false,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap()
}

//! Parallel synthetic world episode dataset generator (`write_world_synth`).

use crate::error::{DataError, Result};
use crate::rng::{Rng, mix_seed};
use crate::world::bail_cfg;
use crate::world::boxes::{FrameBox, WorldBoxSidecar, env_entity_classes, save_world_boxes};
use crate::world::env::{EnvConfig, create_env};
use crate::world::manifest::{FrameCodec, WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage};
use crate::world::policy::{Policy, PolicyKind, ScriptedPolicy};
use crate::world::shard::{EpisodeWrite, FepHeader, ShardRoller, encode_owned_frame, prepare_shards_dir};
use crate::world::types::{Action, DoneFlag};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

crate::data_structs! {
    /// Configuration for [`write_world_synth`].
    #[serde(default)]
    @default WorldSynthConfig {
        pub environment: String = "arena".into() => "Built-in environment name (any entry in [`crate::world::ALL_ENV_NAMES`]).",
        pub episodes: usize = 20 => "Total episodes to generate across `train` and `val`.",
        pub val_fraction: f32 = 0.2 => "Fraction of episodes placed in the `val` split (`[0, 1]`).",
        pub resolution: [u32; 2] = [128, 128] => "Frame `[width, height]` in pixels.",
        pub fps: f32 = 15.0 => "Nominal frames per second.",
        pub max_steps: u32 = 64 => "Maximum steps per episode.",
        pub continuous: Option<bool> => "Override continuous vs discrete action space (`None` uses the environment's default).",
        pub policy: PolicyKind => "Policy driving episode rollouts.",
        pub codec: FrameCodec = FrameCodec::RawRgb24 => "Frame encoding inside `.fep` shards.",
        pub jpeg_quality: u8 = 90 => "JPEG quality when `codec == FrameCodec::Jpeg`.",
        pub max_shard_bytes: u64 = 256 * 1024 * 1024 => "Target maximum shard size in bytes before rolling over to the next shard.",
        pub seed: u64 => "Master deterministic seed.",
        @def pub include_boxes: bool => "Collect per-frame entity bounding boxes and write additive `<split>_boxes.json` sidecars.",
    }
    /// Summary returned by [`write_world_synth`].
    WrittenWorldDataset {
        pub root: PathBuf => "Root dataset directory.",
        pub manifest_path: PathBuf => "Path to `world.yaml`.",
        pub manifest: WorldManifest => "Written manifest.",
        pub episodes: [usize; 2] => "Episodes written `[train, val]`.",
        pub frames: [usize; 2] => "Total frames written `[train, val]`.",
        pub shards: [usize; 2] => "Shards written `[train, val]`.",
    }
}

impl WorldSynthConfig {
    /// Validates generator configuration.
    pub fn validate(&self) -> Result<()> {
        if self.episodes == 0 {
            bail_cfg!("world synth needs at least 1 episode");
        }
        if !self.val_fraction.is_finite() || !(0.0..=1.0).contains(&self.val_fraction) {
            bail_cfg!("val_fraction must be in [0, 1], got {}", self.val_fraction);
        }
        self.env_config().validate()?;
        if self.max_shard_bytes == 0 {
            bail_cfg!("max_shard_bytes must be > 0");
        }
        Ok(())
    }

    fn env_config(&self) -> EnvConfig {
        EnvConfig {
            resolution: self.resolution,
            fps: self.fps,
            max_steps: self.max_steps,
            continuous: self.continuous,
        }
    }

    /// Number of training episodes (remaining episodes go to `val`).
    pub fn train_count(&self) -> usize {
        let val = (self.episodes as f64 * self.val_fraction as f64).round() as usize;
        self.episodes - val.min(self.episodes)
    }
}

struct GeneratedEpisode {
    id: String,
    width: u32,
    height: u32,
    frames: Vec<Vec<u8>>,
    actions_discrete: Vec<u32>,
    actions_continuous: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<DoneFlag>,
    meta_json: String,
    frame_boxes: Vec<Vec<FrameBox>>,
}

fn rollout_episode(cfg: &WorldSynthConfig, ep_idx: usize) -> Result<GeneratedEpisode> {
    let ep_seed = mix_seed(&[cfg.seed, ep_idx as u64, 0xE915_0DE5]);
    let mut env = create_env(&cfg.environment, cfg.env_config())?;
    if cfg.include_boxes && env_entity_classes(&cfg.environment).is_none() {
        bail_cfg!("no entity class list registered for environment {:?}", cfg.environment);
    }
    let space = env.action_space();
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();
    let mut rng = Rng::derive(&[ep_seed, 0xA1C7_1045]);

    let first = env.reset(ep_seed);
    let [w, h] = env.resolution();
    let mut frames = Vec::with_capacity(cfg.max_steps as usize + 1);
    frames.push(encode_owned_frame(first.frame, cfg.codec, cfg.jpeg_quality)?);
    let mut frame_boxes =
        if cfg.include_boxes { Vec::with_capacity(cfg.max_steps as usize + 1) } else { Vec::new() };
    if cfg.include_boxes {
        frame_boxes.push(env.render_boxes());
    }

    let mut actions_discrete = Vec::new();
    let mut actions_continuous = Vec::new();
    let mut rewards = Vec::with_capacity(cfg.max_steps as usize);
    let mut dones = Vec::with_capacity(cfg.max_steps as usize);

    let mut info = first.info;
    for _ in 0..cfg.max_steps {
        let act = policy.act(env.name(), &space, &info, &mut rng);
        match &act {
            Action::Discrete(a) => actions_discrete.push(*a),
            Action::Continuous(v) => actions_continuous.extend_from_slice(v),
        }
        let step = env.step(&act);
        frames.push(encode_owned_frame(step.frame, cfg.codec, cfg.jpeg_quality)?);
        if cfg.include_boxes {
            frame_boxes.push(env.render_boxes());
        }
        rewards.push(step.reward);
        dones.push(step.done);
        info = step.info;
        if step.done.is_done() {
            break;
        }
    }
    let meta_json = serde_json::json!({
        "environment": cfg.environment,
        "seed": ep_seed,
        "final_score": info.score,
        "steps": rewards.len(),
    })
    .to_string();

    Ok(GeneratedEpisode {
        id: format!("{}-ep{ep_idx:06}", cfg.environment),
        width: w,
        height: h,
        frames,
        actions_discrete,
        actions_continuous,
        rewards,
        dones,
        meta_json,
        frame_boxes,
    })
}

/// Generates a deterministic synthetic world dataset in parallel using `rayon`, writes `.fep` train/val shards
/// and `world.yaml` into `dir`, and protects the output folder with [`crate::unfinished::claim`].
pub fn write_world_synth(cfg: &WorldSynthConfig, dir: &Path) -> Result<WrittenWorldDataset> {
    cfg.validate()?;
    let claim = crate::unfinished::claim(dir)?;
    write_world_synth_claimed(cfg, claim)
}

/// Same as [`write_world_synth`], writing into a folder already owned via [`crate::unfinished::claim`].
pub fn write_world_synth_claimed(
    cfg: &WorldSynthConfig,
    claim: crate::unfinished::Claim,
) -> Result<WrittenWorldDataset> {
    cfg.validate()?;
    let proto = create_env(&cfg.environment, cfg.env_config())?;
    let action_space = proto.action_space();
    let resolution = proto.resolution();
    let fps = proto.fps();

    prepare_shards_dir(claim.dir())?;

    // Generate all episodes deterministically in parallel, preserving index order.
    let mut episodes: Vec<GeneratedEpisode> =
        (0..cfg.episodes).into_par_iter().map(|i| rollout_episode(cfg, i)).collect::<Result<_>>()?;

    let (n_train, mut splits) = (cfg.train_count(), WorldSplits::default());
    let (mut ep_counts, mut frame_counts, mut shard_counts) = ([0usize; 2], [0usize; 2], [0usize; 2]);
    let hdr = FepHeader::for_dataset(&action_space, cfg.codec, resolution, fps, true, true);
    let box_classes: Option<Vec<String>> = cfg
        .include_boxes
        .then(|| {
            env_entity_classes(&cfg.environment)
                .map(|c| c.iter().map(|&s| s.to_string()).collect())
                .ok_or_else(|| {
                    DataError::Config(format!(
                        "no entity class list registered for environment {:?}",
                        cfg.environment
                    ))
                })
        })
        .transpose()?;
    let (train, val) = episodes.split_at_mut(n_train);
    for (si, (split_name, slice, dst)) in
        [("train", train, &mut splits.train), ("val", val, &mut splits.val)].into_iter().enumerate()
    {
        if slice.is_empty() {
            continue;
        }
        ep_counts[si] = slice.len();
        let mut roller = ShardRoller::new(claim.dir(), split_name, hdr, cfg.max_shard_bytes);
        for ep in &*slice {
            frame_counts[si] += ep.frames.len();
            roller.write_episode(&EpisodeWrite {
                id: &ep.id,
                width: ep.width,
                height: ep.height,
                frames: &ep.frames,
                actions_discrete: &ep.actions_discrete,
                actions_continuous: &ep.actions_continuous,
                rewards: Some(&ep.rewards),
                dones: Some(&ep.dones),
                meta_json: Some(&ep.meta_json),
            })?;
        }
        let paths = roller.finish()?;
        shard_counts[si] = paths.len();
        dst.extend(paths);
        if let Some(classes) = &box_classes {
            let ep_map = slice
                .iter_mut()
                .map(|ep| (ep.id.clone(), std::mem::take(&mut ep.frame_boxes)))
                .collect::<BTreeMap<_, _>>();
            save_world_boxes(
                claim.dir(),
                split_name,
                &WorldBoxSidecar { classes: classes.clone(), episodes: ep_map },
            )?;
        }
    }

    let manifest = WorldManifest {
        format_version: crate::world::manifest::WORLD_FORMAT_VERSION,
        storage: WorldStorage::Packed,
        codec: cfg.codec,
        fps,
        resolution,
        environment: Some(cfg.environment.clone()),
        seed: Some(cfg.seed),
        action_space,
        has_rewards: true,
        has_dones: true,
        splits,
    };
    let manifest_path = claim.dir().join(WORLD_MANIFEST_FILE);
    manifest.write_to(&manifest_path)?;
    let root = claim.dir().to_path_buf();
    claim.finish()?;

    Ok(WrittenWorldDataset {
        root,
        manifest_path,
        manifest,
        episodes: ep_counts,
        frames: frame_counts,
        shards: shard_counts,
    })
}

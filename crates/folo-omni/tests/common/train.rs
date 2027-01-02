//! Shared dataset, trainer-config, loader-batch, and wrapper fixtures for `folo-omni` training tests.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Environment, EpisodeTransitions, FrameBox, FrameNormalize,
    LoadedWorldDataset, SequenceBatch, SequenceLoader, SequenceLoaderConfig, StartPadding, StepInfo, StepOut,
    WindowSampling, WorldBoxSidecar, WorldDataset, WorldSynthConfig, create_env, open_world,
    write_world_synth,
};
use folo_data::{BBox, Batch, DataLoader, Dataset, Image, ImageFormat, LoaderConfig, Sample, Split, open};
use folo_nn::{Module, TensorKind};
use folo_omni::{
    FoloOmniModel, OmniEpochReport, OmniLoss, OmniModelConfig, OmniObjective, OmniRlTrainConfig,
    OmniTrainConfig, OmniTrainSummary, OmniTrainer,
};
use folo_test_support::TestDir;
use folo_world::{LatentEpisodeCache, WorldVae};

use super::{new_model, sample_euler, tiny_disc_cfg};

/// Write a seeded arena split at the requested resolution and reopen it for training.
pub fn write_arena(
    dir: &TestDir,
    episodes: usize,
    val_fraction: f32,
    resolution: [u32; 2],
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> LoadedWorldDataset {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction,
        resolution,
        max_steps,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir.path()).expect("write synthetic arena dataset");
    open_world(dir.path()).expect("open synthetic arena dataset")
}

/// Build an in-memory 32x32 synthetic arena world training dataset.
pub fn make_arena_world_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    Arc::new(write_arena(dir, episodes, 0.0, [32, 32], max_steps, include_boxes, seed).train)
}

/// Build a 50/50 32x32 synthetic arena train/val dataset pair.
pub fn make_arena_train_val_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    seed: u64,
) -> (Arc<dyn WorldDataset>, Arc<dyn WorldDataset>) {
    let loaded = write_arena(dir, episodes, 0.5, [32, 32], max_steps, true, seed);
    assert!(!loaded.train.is_empty() && !loaded.val.is_empty());
    (Arc::new(loaded.train), Arc::new(loaded.val))
}

/// Build an in-memory 128x128 synthetic arena world training dataset.
pub fn make_arena_128_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    Arc::new(write_arena(dir, episodes, 0.0, [128, 128], max_steps, include_boxes, seed).train)
}

/// Write a tiny synthetic YOLO vision dataset and return `(train, val, model_cfg)`.
pub fn make_tiny_vision_ds(
    dir: &TestDir,
    images: usize,
    imgsz: u32,
    seed: u64,
) -> (Arc<dyn Dataset>, Arc<dyn Dataset>, OmniModelConfig) {
    write_yolo(&SyntheticConfig { images, imgsz, seed, ..Default::default() }, dir.path(), ImageFormat::Png)
        .unwrap();
    let loaded = open(dir.path()).unwrap();
    let mcfg = tiny_disc_cfg([imgsz as usize; 2], loaded.classes.len(), 2, 4)
        .with_class_names(loaded.classes.clone());
    (Arc::new(loaded.split(Split::Train).clone()), Arc::new(loaded.split(Split::Val).clone()), mcfg)
}

fn base_train_cfg(epochs: u32, batch_size: usize, seed: u64) -> OmniTrainConfig {
    OmniTrainConfig {
        epochs,
        batch_size,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        seed,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    }
}

pub fn joint_cfg(epochs: u32, batch_size: usize, seed: u64) -> OmniTrainConfig {
    OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        ..base_train_cfg(epochs, batch_size, seed)
    }
}

pub fn vision_cfg(epochs: u32, batch_size: usize, seed: u64) -> OmniTrainConfig {
    OmniTrainConfig { mode: OmniTrainMode::VisionOnly, ..base_train_cfg(epochs, batch_size, seed) }
}

fn dir_opt(dir: Option<&TestDir>) -> Option<std::path::PathBuf> {
    dir.map(|d| d.path().to_path_buf())
}

type WorldDs = Arc<dyn WorldDataset>;
type VisDs = Arc<dyn Dataset>;

pub fn new_world_tr(
    mcfg: OmniModelConfig,
    seed: u64,
    tr: WorldDs,
    va: Option<WorldDs>,
    cfg: OmniTrainConfig,
    dir: Option<&TestDir>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_world(new_model(mcfg, seed), tr, va, cfg, dir_opt(dir))
}

pub fn new_vision_tr(
    mcfg: OmniModelConfig,
    seed: u64,
    tr: VisDs,
    va: Option<VisDs>,
    cfg: OmniTrainConfig,
    dir: Option<&TestDir>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_vision(new_model(mcfg, seed), tr, va, cfg, dir_opt(dir))
}

pub fn new_latent_tr(
    mcfg: OmniModelConfig,
    seed: u64,
    vae: WorldVae,
    tr: WorldDs,
    va: Option<WorldDs>,
    cfg: OmniTrainConfig,
    dir: Option<&TestDir>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_latent(new_model(mcfg, seed), vae, tr, va, cfg, dir_opt(dir))
}

#[allow(clippy::too_many_arguments)]
pub fn new_latent_cached_tr(
    model: FoloOmniModel,
    vae: WorldVae,
    cache: Arc<LatentEpisodeCache>,
    sc: Option<WorldBoxSidecar>,
    va: Option<WorldDs>,
    cfg: OmniTrainConfig,
    dir: Option<&TestDir>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_latent_from_cache(model, vae, cache, sc, va, cfg, dir_opt(dir))
}

pub fn resume_vis(
    ckpt: impl AsRef<Path>,
    tr: VisDs,
    va: Option<VisDs>,
    dir: Option<&TestDir>,
) -> OmniTrainer {
    OmniTrainer::resume_vision(ckpt, tr, va, dir_opt(dir)).unwrap()
}

pub fn resume_vis_cfg(
    ckpt: impl AsRef<Path>,
    cfg: OmniTrainConfig,
    tr: VisDs,
    va: Option<VisDs>,
    dir: Option<&TestDir>,
) -> OmniTrainer {
    OmniTrainer::resume_vision_with_config(ckpt, cfg, tr, va, dir_opt(dir)).unwrap()
}

/// Resume a world-mode `OmniTrainer` from `ckpt` using its saved config.
pub fn resume_world(
    ckpt: impl AsRef<Path>,
    tr: WorldDs,
    va: Option<WorldDs>,
    dir: Option<&TestDir>,
) -> OmniTrainer {
    OmniTrainer::resume(ckpt, tr, va, dir_opt(dir)).unwrap()
}

pub fn resume_world_cfg(
    ckpt: impl AsRef<Path>,
    cfg: OmniTrainConfig,
    tr: WorldDs,
    va: Option<WorldDs>,
    dir: Option<&TestDir>,
) -> OmniTrainer {
    OmniTrainer::resume_with_config(ckpt, cfg, tr, va, dir_opt(dir)).unwrap()
}

pub fn eval_snapshot(tr: &OmniTrainer) -> FoloOmniModel {
    tr.ema_model().unwrap_or(tr.model()).clone_weights().unwrap()
}

pub fn run_epoch(tr: &mut OmniTrainer, ep: u32) -> OmniEpochReport {
    tr.train_epoch(ep, None).unwrap().unwrap()
}

pub fn run_until_epoch(tr: &mut OmniTrainer, stop_epoch: u32) -> OmniTrainSummary {
    let stop = Arc::new(AtomicBool::new(false));
    let sc = stop.clone();
    let mut cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == stop_epoch {
            sc.store(true, Ordering::Release);
        }
    };
    tr.run(Some(stop), Some(&mut cb)).unwrap()
}

#[allow(clippy::too_many_arguments)]
pub fn joint_step_opt(
    obj: &OmniObjective,
    m: &FoloOmniModel,
    teacher: Option<&FoloOmniModel>,
    x1: &Tensor,
    ctx: &Tensor,
    act: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    mem: Option<&Tensor>,
    seed: u64,
) -> folo_omni::Result<OmniLoss> {
    obj.compute_joint_step(m, teacher, x1, ctx, act, None, None, boxes, boxes, mem, &mut Rng::seed(seed))
        .map(|(l, _)| l)
}

pub fn seq_loader_cfg(batch_size: usize, load_boxes: bool, seed: u64) -> SequenceLoaderConfig {
    SequenceLoaderConfig {
        batch_size,
        context_len: 2,
        rollout_len: 1,
        frame_stride: 1,
        size: [32, 32],
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::AllWindows,
        normalize: FrameNormalize::NegOneToOne,
        workers: 0,
        shuffle: true,
        drop_last: false,
        seed,
        load_boxes,
        ..SequenceLoaderConfig::default()
    }
}

pub fn first_world_batch(
    ds: Arc<dyn WorldDataset>,
    batch_size: usize,
    load_boxes: bool,
    shuffle: bool,
    u8_frames: bool,
    seed: u64,
) -> SequenceBatch {
    let mut cfg = seq_loader_cfg(batch_size, load_boxes, seed);
    cfg.shuffle = shuffle;
    cfg.u8_frames = u8_frames;
    SequenceLoader::new(ds, cfg).unwrap().epoch(0).next().unwrap().unwrap()
}

fn rl_cfg_from(
    base: OmniRlTrainConfig,
    iters: usize,
    batch: usize,
    horizon: usize,
    seed: u64,
) -> OmniRlTrainConfig {
    base.with_iterations(iters)
        .with_batch_size(batch)
        .with_imagination_horizon(horizon)
        .with_sample(sample_euler(1, true))
        .with_seed(seed)
}

pub fn rl_cfg(iters: usize, batch: usize, horizon: usize, seed: u64) -> OmniRlTrainConfig {
    rl_cfg_from(OmniRlTrainConfig::default(), iters, batch, horizon, seed)
}

pub fn rl_sota_cfg(iters: usize, batch: usize, horizon: usize, seed: u64) -> OmniRlTrainConfig {
    rl_cfg_from(OmniRlTrainConfig::sota(), iters, batch, horizon, seed)
}

pub fn first_vision_batch(
    ds: Arc<dyn Dataset>,
    batch_size: usize,
    imgsz: u32,
    shuffle: bool,
    u8_images: bool,
    seed: u64,
) -> Batch {
    DataLoader::new(
        ds,
        LoaderConfig {
            batch_size,
            imgsz,
            workers: 0,
            shuffle,
            seed,
            augment: None,
            u8_images,
            ..LoaderConfig::default()
        },
    )
    .unwrap()
    .epoch(0)
    .next()
    .unwrap()
    .unwrap()
}

pub fn wrap_world(
    inner: Arc<dyn WorldDataset>,
    sidecar: Option<WorldBoxSidecar>,
    episode_ids: Option<Vec<String>>,
    action_space_override: Option<ActionSpace>,
) -> Arc<dyn WorldDataset> {
    Arc::new(WrapWorldDs { inner, episode_ids, sidecar, action_space_override })
}

/// Configurable wrapper over any `WorldDataset` for overriding episode IDs, box sidecar, or action space.
pub struct WrapWorldDs {
    pub inner: Arc<dyn WorldDataset>,
    pub episode_ids: Option<Vec<String>>,
    pub sidecar: Option<WorldBoxSidecar>,
    pub action_space_override: Option<ActionSpace>,
}

macro_rules! fwd_inner {
    ($(fn $m:ident(&self $(, $a:ident: $at:ty)*) -> $r:ty;)*) => {
        $(fn $m(&self $(, $a: $at)*) -> $r { self.inner.$m($($a),*) })*
    };
}

impl WorldDataset for WrapWorldDs {
    fwd_inner! {
        fn len(&self) -> usize;
        fn split(&self) -> Split;
        fn fps(&self) -> f32;
        fn resolution(&self) -> [u32; 2];
        fn has_rewards(&self) -> bool;
        fn has_dones(&self) -> bool;
        fn episode_len(&self, ep: usize) -> usize;
        fn episode_resolution(&self, ep: usize) -> [u32; 2];
        fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image>;
        fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]>;
        fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions>;
        fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>>;
    }
    fn action_space(&self) -> &ActionSpace {
        self.action_space_override.as_ref().unwrap_or_else(|| self.inner.action_space())
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.episode_ids.as_ref().map_or_else(|| self.inner.episode_id(ep), |ids| ids[ep].as_str())
    }
    fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
        if let Some(ref sc) = self.sidecar { Ok(Some(sc.clone())) } else { self.inner.load_boxes() }
    }
}

/// Wrapper over any `Dataset` overriding `class_names()`.
pub struct RenamedVisionDs {
    pub inner: Arc<dyn Dataset>,
    pub classes: Vec<String>,
}

pub fn make_env(name: &str, side: u32, max_steps: u32, continuous: bool) -> Box<dyn Environment> {
    create_env(
        name,
        EnvConfig { resolution: [side, side], fps: 15.0, max_steps, continuous: Some(continuous) },
    )
    .unwrap()
}

/// Wrapper over any [`Environment`] recording reset seeds and taken actions, with optional overrides.
pub struct RecordingEnv {
    pub inner: Box<dyn Environment>,
    pub seeds: Vec<u64>,
    pub actions: Vec<Action>,
    pub force_done_step: Option<usize>,
    pub force_nan_reward: bool,
    step_count: usize,
}

impl RecordingEnv {
    pub fn new(inner: Box<dyn Environment>) -> Self {
        Self {
            inner,
            seeds: Vec::new(),
            actions: Vec::new(),
            force_done_step: None,
            force_nan_reward: false,
            step_count: 0,
        }
    }
}

impl Environment for RecordingEnv {
    fwd_inner! {
        fn name(&self) -> &'static str;
        fn action_space(&self) -> ActionSpace;
        fn resolution(&self) -> [u32; 2];
        fn fps(&self) -> f32;
        fn render(&self) -> Image;
        fn state_info(&self) -> StepInfo;
    }
    fn reset(&mut self, seed: u64) -> StepOut {
        self.seeds.push(seed);
        self.step_count = 0;
        self.inner.reset(seed)
    }
    fn step(&mut self, action: &Action) -> StepOut {
        self.actions.push(action.clone());
        let mut out = self.inner.step(action);
        if self.force_done_step == Some(self.step_count) {
            out.done = DoneFlag::Terminated;
        }
        if self.force_nan_reward {
            out.reward = f32::NAN;
        }
        self.step_count += 1;
        out
    }
    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(Self {
            inner: self.inner.clone_box(),
            seeds: self.seeds.clone(),
            actions: self.actions.clone(),
            force_done_step: self.force_done_step,
            force_nan_reward: self.force_nan_reward,
            step_count: self.step_count,
        })
    }
}

impl Dataset for RenamedVisionDs {
    fwd_inner! {
        fn len(&self) -> usize;
        fn get(&self, index: usize) -> folo_data::Result<Sample>;
        fn boxes(&self, index: usize) -> &[BBox];
        fn split(&self) -> Split;
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
}

/// Build a synthetic in-memory `WorldDataset` wrapped with controllable per-(episode, frame) boxes.
pub fn imbalanced_world_ds(
    split: Split,
    num_episodes: usize,
    ep_len: usize,
    classes: Vec<String>,
    terminate_ep0: bool,
    boxes_fn: impl Fn(usize, usize) -> Vec<FrameBox>,
) -> WrapWorldDs {
    let mut episodes = Vec::with_capacity(num_episodes);
    let mut ep_map = BTreeMap::new();
    let steps = ep_len.saturating_sub(1);
    for ep in 0..num_episodes {
        let id = format!("ep_{ep:03}");
        ep_map.insert(id.clone(), (0..ep_len).map(|fi| boxes_fn(ep, fi)).collect());
        let mut dones = vec![DoneFlag::Running; steps];
        if terminate_ep0
            && ep == 0
            && let Some(last) = dones.last_mut()
        {
            *last = DoneFlag::Terminated;
        }
        episodes.push(folo_data::world::InMemoryEpisode {
            id,
            frames: (0..ep_len)
                .map(|fi| {
                    Image::from_raw(32, 32, vec![((ep * 17 + fi * 31) % 251) as u8; 32 * 32 * 3]).unwrap()
                })
                .collect(),
            transitions: EpisodeTransitions {
                actions_discrete: vec![0u32; steps],
                actions_continuous: Vec::new(),
                rewards: None,
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    WrapWorldDs {
        inner: Arc::new(folo_data::world::InMemoryWorldDataset {
            split,
            action_space: ActionSpace::Discrete { names: (0..4).map(|i| format!("act_{i}")).collect() },
            fps: 4.0,
            resolution: [32, 32],
            has_rewards: false,
            has_dones: terminate_ep0,
            episodes,
        }),
        episode_ids: None,
        sidecar: Some(WorldBoxSidecar { classes, episodes: ep_map }),
        action_space_override: None,
    }
}

pub struct FilteredTensors(pub Vec<(String, Tensor, TensorKind)>);
impl FilteredTensors {
    pub fn from_module(m: &dyn Module, keep: impl Fn(&str) -> bool) -> Self {
        Self(
            m.named_tensors()
                .into_iter()
                .filter(|nt| keep(&nt.name))
                .map(|nt| (nt.name, nt.tensor, nt.kind))
                .collect(),
        )
    }
}
impl Module for FilteredTensors {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (n, t, k) in &self.0 {
            f(n, t, *k);
        }
    }
}

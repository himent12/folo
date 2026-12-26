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
    ActionSpace, DoneFlag, EpisodeTransitions, FrameBox, FrameNormalize, LoadedWorldDataset, SequenceBatch,
    SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling, WorldBoxSidecar, WorldDataset,
    WorldSynthConfig, open_world, write_world_synth,
};
use folo_data::{BBox, Batch, DataLoader, Dataset, Image, ImageFormat, LoaderConfig, Sample, Split, open};
use folo_nn::{Module, TensorKind};
use folo_omni::{
    FoloOmniModel, OmniLoss, OmniModelConfig, OmniObjective, OmniRlTrainConfig, OmniTrainConfig,
    OmniTrainSummary, OmniTrainer,
};
use folo_test_support::TestDir;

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
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction,
        resolution,
        max_steps,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).expect("write synthetic arena dataset");
    open_world(dir.path()).expect("open synthetic arena dataset")
}

pub fn make_arena_world_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    Arc::new(write_arena(dir, episodes, 0.0, [32, 32], max_steps, include_boxes, seed).train)
}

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

pub fn make_arena_128_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    Arc::new(write_arena(dir, episodes, 0.0, [128, 128], max_steps, include_boxes, seed).train)
}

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

pub fn new_world_tr(
    mcfg: OmniModelConfig,
    seed: u64,
    train_ds: Arc<dyn WorldDataset>,
    val_ds: Option<Arc<dyn WorldDataset>>,
    tcfg: OmniTrainConfig,
    run_dir: Option<&TestDir>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_world(
        new_model(mcfg, seed),
        train_ds,
        val_ds,
        tcfg,
        run_dir.map(|d| d.path().to_path_buf()),
    )
}

pub fn new_vision_tr(
    mcfg: OmniModelConfig,
    seed: u64,
    train_ds: Arc<dyn Dataset>,
    val_ds: Option<Arc<dyn Dataset>>,
    tcfg: OmniTrainConfig,
    run_dir: Option<&TestDir>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_vision(
        new_model(mcfg, seed),
        train_ds,
        val_ds,
        tcfg,
        run_dir.map(|d| d.path().to_path_buf()),
    )
}

pub fn resume_vis_cfg(
    ckpt: impl AsRef<Path>,
    cfg: OmniTrainConfig,
    tr: Arc<dyn Dataset>,
    va: Option<Arc<dyn Dataset>>,
    dir: Option<&TestDir>,
) -> OmniTrainer {
    OmniTrainer::resume_vision_with_config(ckpt, cfg, tr, va, dir.map(|d| d.path().to_path_buf())).unwrap()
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

pub fn rl_cfg(iters: usize, batch: usize, horizon: usize, seed: u64) -> OmniRlTrainConfig {
    OmniRlTrainConfig::default()
        .with_iterations(iters)
        .with_batch_size(batch)
        .with_imagination_horizon(horizon)
        .with_sample(sample_euler(1, true))
        .with_seed(seed)
}

pub fn rl_sota_cfg(iters: usize, batch: usize, horizon: usize, seed: u64) -> OmniRlTrainConfig {
    OmniRlTrainConfig::sota()
        .with_iterations(iters)
        .with_batch_size(batch)
        .with_imagination_horizon(horizon)
        .with_sample(sample_euler(1, true))
        .with_seed(seed)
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

impl WorldDataset for WrapWorldDs {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn action_space(&self) -> &ActionSpace {
        self.action_space_override.as_ref().unwrap_or_else(|| self.inner.action_space())
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.episode_ids.as_ref().map_or_else(|| self.inner.episode_id(ep), |ids| ids[ep].as_str())
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
        self.inner.get_frame(ep, frame)
    }
    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        self.inner.get_raw_rgb24(ep, frame)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
        self.inner.get_transitions(ep)
    }
    fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
        self.inner.get_meta_json(ep)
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

impl Dataset for RenamedVisionDs {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<Sample> {
        self.inner.get(index)
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.inner.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
}

/// Synthetic in-memory `WorldDataset` with controllable per-(episode, frame) boxes and optional terminal flag.
pub struct ImbalancedWorldDs {
    pub split: Split,
    pub episodes: Vec<(String, usize)>,
    pub sidecar: WorldBoxSidecar,
    pub action_space: ActionSpace,
    pub terminate_ep0: bool,
}

impl ImbalancedWorldDs {
    pub fn new(
        split: Split,
        num_episodes: usize,
        ep_len: usize,
        classes: Vec<String>,
        terminate_ep0: bool,
        boxes_fn: impl Fn(usize, usize) -> Vec<FrameBox>,
    ) -> Self {
        let mut episodes = Vec::with_capacity(num_episodes);
        let mut ep_map = BTreeMap::new();
        for ep in 0..num_episodes {
            let id = format!("ep_{ep:03}");
            let frames: Vec<Vec<FrameBox>> = (0..ep_len).map(|fi| boxes_fn(ep, fi)).collect();
            episodes.push((id.clone(), ep_len));
            ep_map.insert(id, frames);
        }
        Self {
            split,
            episodes,
            sidecar: WorldBoxSidecar { classes, episodes: ep_map },
            action_space: ActionSpace::Discrete { names: (0..4).map(|i| format!("act_{i}")).collect() },
            terminate_ep0,
        }
    }
}

impl WorldDataset for ImbalancedWorldDs {
    fn split(&self) -> Split {
        self.split
    }
    fn len(&self) -> usize {
        self.episodes.len()
    }
    fn episode_id(&self, ep: usize) -> &str {
        &self.episodes[ep].0
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.episodes[ep].1
    }
    fn resolution(&self) -> [u32; 2] {
        [32, 32]
    }
    fn fps(&self) -> f32 {
        4.0
    }
    fn episode_resolution(&self, _ep: usize) -> [u32; 2] {
        [32, 32]
    }
    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }
    fn has_rewards(&self) -> bool {
        false
    }
    fn has_dones(&self) -> bool {
        self.terminate_ep0
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
        let v = ((ep * 17 + frame * 31) % 251) as u8;
        Image::from_raw(32, 32, vec![v; 32 * 32 * 3])
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
        let steps = self.episodes[ep].1.saturating_sub(1);
        let mut dones = vec![DoneFlag::Running; steps];
        if self.terminate_ep0
            && ep == 0
            && let Some(last) = dones.last_mut()
        {
            *last = DoneFlag::Terminated;
        }
        Ok(EpisodeTransitions {
            actions_discrete: vec![0u32; steps],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: Some(dones),
        })
    }
    fn get_meta_json(&self, _ep: usize) -> folo_data::Result<Option<String>> {
        Ok(None)
    }
    fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
        Ok(Some(self.sidecar.clone()))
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

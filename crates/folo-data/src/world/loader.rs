//! Deterministic multi-threaded sequence loader ([`SequenceLoader`]) for world-model training and evaluation.
//!
//! Guarantees:
//! - Never crosses episode boundaries.
//! - Output is **bit-identical across all worker counts** (`workers = 0, 1, 2, 4, 8, ...`) using `(seed, epoch, pos)`
//!   RNG derivation and an O(1) power-of-two ring-buffer collator.
//! - Zero-copy fast path when uncompressed `RawRgb24` frames match `cfg.size`, converting directly to planar via
//!   `crate::simd::planar` and `crate::simd::hsv`.
//! - Dropping [`SequenceEpochIter`] cleanly stops and joins all worker and collator threads.

use crate::buffers;
use crate::error::{DataError, Result};
use crate::par;
use crate::ram_cache::CacheMode;
use crate::rng::Rng;
use crate::simd::PlanarRow;
use crate::simd::hsv::{HsvTables, hsv_row_inplace_scalar, rgb_row_to_planar_fused};
use crate::simd::planar::{rgb_to_planar_f32_div255, rgb_to_planar_u8};
use crate::world::augment::{ResizeMode, SequenceAugmentConfig, WindowAugmentPlan, resize_frame};
use crate::world::dataset::{EpisodeTransitions, WorldDataset};
use crate::world::ram_cache::WorldRamCache;
use crate::world::types::WindowMeta;
use crossbeam_channel::{Receiver, bounded, unbounded};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// How context frames before frame `0` of an episode are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StartPadding {
    /// Repeat frame `0` for padded prefix slots (mask `0`, pixels from frame `0`).
    #[default]
    RepeatFirst,
    /// Zero-fill padded prefix slots (`0u8` or `0.0f32`, mask `0`).
    Zero,
    /// Emit only unpadded windows where every context and rollout frame exists in the episode.
    None,
}

/// How windows are sampled from episodes each epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSampling {
    /// Enumerate every valid window across all episodes.
    #[default]
    AllWindows,
    /// Sample one uniformly chosen valid window per valid episode each epoch (equal weight per episode).
    UniformEpisodes,
}

/// Float normalisation applied when `u8_frames` is `false`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameNormalize {
    /// Scale `u8` pixels to `[0.0, 1.0]` (`v as f32 / 255.0`).
    #[default]
    ZeroToOne,
    /// Scale `u8` pixels to `[-1.0, 1.0]` (`v as f32 * (2.0 / 255.0) - 1.0`).
    NegOneToOne,
}

/// Exact LUT for `v as f32 * (2.0 / 255.0) - 1.0` so `NegOneToOne` is bit-exact across platforms.
const NEG_ONE_TO_ONE_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

/// Configuration for [`SequenceLoader`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SequenceLoaderConfig {
    /// Sequences per batch (`B >= 1`).
    pub batch_size: usize,
    /// Number of context frames (`C >= 1`).
    pub context_len: usize,
    /// Number of future rollout frames (`K >= 1`; total frames `T = C + K`).
    pub rollout_len: usize,
    /// Temporal stride between consecutive frames in a window (`>= 1`).
    pub frame_stride: usize,
    /// Output `[width, height]` in pixels.
    pub size: [u32; 2],
    /// How source frames are fitted to `size`.
    pub resize_mode: ResizeMode,
    /// Start-of-episode context padding policy.
    pub start_padding: StartPadding,
    /// Window sampling policy across episodes.
    pub sampling: WindowSampling,
    /// Optional temporally consistent per-window augmentation.
    pub augment: Option<SequenceAugmentConfig>,
    /// Deliver pixels as `u8` ([`SequenceBatch::frames_u8`]) instead of `f32` ([`SequenceBatch::frames`]).
    pub u8_frames: bool,
    /// Float normalisation when `u8_frames` is `false`.
    pub normalize: FrameNormalize,
    /// Worker threads (`0` runs inline on the consumer thread; output is identical for all worker counts).
    pub workers: usize,
    /// Shuffle window order each epoch.
    pub shuffle: bool,
    /// Drop the final incomplete batch if fewer than `batch_size` windows remain.
    pub drop_last: bool,
    /// Master deterministic seed.
    pub seed: u64,
    /// Maximum finished batches buffered ahead of the consumer.
    pub prefetch_batches: usize,
    /// Repeat factor (`>= 1`, default `1`) applied to windows whose target step terminates
    /// (`DoneFlag::Terminated`, `done == 1`) under [`WindowSampling::AllWindows`].
    pub terminal_oversample: usize,
    /// RAM caching mode ([`CacheMode::Ram`] caches resized episodes under the shared 80% budget).
    #[serde(skip)]
    pub cache: CacheMode,
}

impl Default for SequenceLoaderConfig {
    fn default() -> Self {
        SequenceLoaderConfig {
            batch_size: 8,
            context_len: 4,
            rollout_len: 4,
            frame_stride: 1,
            size: [128, 128],
            resize_mode: ResizeMode::Stretch,
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            augment: None,
            u8_frames: false,
            normalize: FrameNormalize::ZeroToOne,
            workers: if cfg!(target_arch = "wasm32") {
                0
            } else {
                std::thread::available_parallelism().map_or(4, |n| n.get().min(8))
            },
            shuffle: true,
            drop_last: false,
            seed: 0,
            prefetch_batches: 2,
            terminal_oversample: 1,
            cache: CacheMode::None,
        }
    }
}

/// One collated batch of temporal sequence windows.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceBatch {
    /// Contiguous `[B, T, 3, H, W]` float frames (empty when `u8_frames` is `true`).
    pub frames: Vec<f32>,
    /// Contiguous `[B, T, 3, H, W]` byte frames (empty when `u8_frames` is `false`).
    pub frames_u8: Vec<u8>,
    /// `[B, T, 3, H, W]`.
    pub shape: [usize; 5],
    /// Contiguous `[B, T - 1]` discrete actions (empty for continuous action spaces).
    pub actions_discrete: Vec<u32>,
    /// Contiguous `[B, T - 1, A]` continuous actions (empty for discrete action spaces).
    pub actions_continuous: Vec<f32>,
    /// Continuous action dimension `A` (`0` for discrete action spaces).
    pub action_dim: usize,
    /// Contiguous `[B, T - 1]` scalar rewards (`0.0` when absent or padded).
    pub rewards: Vec<f32>,
    /// Contiguous `[B, T - 1]` done flags (`0=running, 1=terminated, 2=truncated`; `0` when absent or padded).
    pub dones: Vec<u8>,
    /// Contiguous `[B, T]` mask (`1` = real frame, `0` = start-padded).
    pub frame_mask: Vec<u8>,
    /// Contiguous `[B, T - 1]` mask (`1` = valid transition, `0` = padded transition).
    pub step_mask: Vec<u8>,
    /// Per-window metadata (`len == B`).
    pub meta: Vec<WindowMeta>,
}

impl SequenceBatch {
    /// Number of sequences `B` in this batch.
    pub fn len(&self) -> usize {
        self.shape[0]
    }

    /// True if this batch has zero sequences.
    pub fn is_empty(&self) -> bool {
        self.shape[0] == 0
    }
}

/// Describes one valid window position `(ep, c_last)` within an episode.
#[derive(Clone, Copy, Debug)]
struct WindowSpec {
    ep: usize,
    c_last: usize,
}

/// Valid `c_last` range for one episode under a given loader config.
#[derive(Clone, Copy, Debug)]
struct EpisodeWindowRange {
    ep: usize,
    c_min: usize,
    c_max: usize, // inclusive
}

struct BuiltWindow {
    frames_f32: Vec<f32>,
    frames_u8: Vec<u8>,
    actions_discrete: Vec<u32>,
    actions_continuous: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<u8>,
    frame_mask: Vec<u8>,
    step_mask: Vec<u8>,
    meta: WindowMeta,
}

struct Shared {
    ds: Arc<dyn WorldDataset>,
    cfg: SequenceLoaderConfig,
    ram: Option<WorldRamCache>,
    all_windows: Vec<WindowSpec>,
    ep_ranges: Vec<EpisodeWindowRange>,
    continuous: bool,
    action_dim: usize,
}

impl Shared {
    fn total_t(&self) -> usize {
        self.cfg.context_len + self.cfg.rollout_len
    }

    fn build_window(&self, spec: WindowSpec, epoch: u32, pos: usize) -> Result<BuiltWindow> {
        let mut rng = Rng::derive(&[self.cfg.seed, epoch as u64, pos as u64]);
        let plan = WindowAugmentPlan::sample(self.cfg.augment.as_ref(), &mut rng);
        let flip_map = self.cfg.augment.as_ref().and_then(|a| a.flip_action_map.as_ref());

        let t_len = self.total_t();
        let steps = t_len - 1;
        let stride = self.cfg.frame_stride;
        let [w, h] = self.cfg.size;
        let (wu, hu) = (w as usize, h as usize);
        let plane = wu * hu;
        let frame_elems = 3 * plane;

        let cached = match &self.ram {
            Some(c) => Some(c.get_episode(spec.ep)?),
            None => None,
        };
        let owned_transitions;
        let (orig_size, transitions): ([u32; 2], &EpisodeTransitions) = match &cached {
            Some(c) => (c.orig_size, c.transitions.as_ref().expect("SequenceLoader caches transitions")),
            None => {
                owned_transitions = self.ds.get_transitions(spec.ep)?;
                (self.ds.episode_resolution(spec.ep), &owned_transitions)
            }
        };

        let mut frames_f32 = if self.cfg.u8_frames { Vec::new() } else { vec![0.0f32; t_len * frame_elems] };
        let mut frames_u8 = if self.cfg.u8_frames { vec![0u8; t_len * frame_elems] } else { Vec::new() };
        let mut frame_mask = vec![0u8; t_len];
        let mut step_mask = vec![0u8; steps];
        let mut padded_prefix = 0usize;
        let mut first_real_frame: Option<usize> = None;

        // Resolve frame indices for all T slots using overflow-free unsigned arithmetic.
        let mut slot_indices = Vec::with_capacity(t_len);
        let ctx_off = self.cfg.context_len - 1;
        for (k, mask) in frame_mask.iter_mut().enumerate() {
            let maybe_idx = if k < ctx_off {
                let back = (ctx_off - k) * stride;
                spec.c_last.checked_sub(back)
            } else {
                Some(spec.c_last + (k - ctx_off) * stride)
            };
            match maybe_idx {
                None => {
                    padded_prefix += 1;
                    slot_indices.push(None);
                }
                Some(idx) => {
                    if first_real_frame.is_none() {
                        first_real_frame = Some(idx);
                    }
                    *mask = 1;
                    slot_indices.push(Some(idx));
                }
            }
        }

        // Write pixels for each slot (reusing frame 0 buffer for RepeatFirst).
        let mut repeat_zero_u8: Option<Vec<u8>> = None;
        let mut repeat_zero_f32: Option<Vec<f32>> = None;
        for (k, &maybe_idx) in slot_indices.iter().enumerate() {
            let dst_off = k * frame_elems;
            match maybe_idx {
                None => match self.cfg.start_padding {
                    StartPadding::Zero => {
                        // Already zero-filled!
                    }
                    StartPadding::RepeatFirst => {
                        if self.cfg.u8_frames {
                            if repeat_zero_u8.is_none() {
                                let mut b = vec![0u8; frame_elems];
                                self.write_frame_u8(spec.ep, 0, cached.as_deref(), &plan, &mut b)?;
                                repeat_zero_u8 = Some(b);
                            }
                            let buf = repeat_zero_u8.as_ref().expect("populated");
                            frames_u8[dst_off..dst_off + frame_elems].copy_from_slice(buf);
                        } else {
                            if repeat_zero_f32.is_none() {
                                let mut b = vec![0.0f32; frame_elems];
                                self.write_frame_f32(spec.ep, 0, cached.as_deref(), &plan, &mut b)?;
                                repeat_zero_f32 = Some(b);
                            }
                            let buf = repeat_zero_f32.as_ref().expect("populated");
                            frames_f32[dst_off..dst_off + frame_elems].copy_from_slice(buf);
                        }
                    }
                    StartPadding::None => unreachable!("unpadded window has negative frame index"),
                },
                Some(idx) => {
                    if self.cfg.u8_frames {
                        self.write_frame_u8(
                            spec.ep,
                            idx,
                            cached.as_deref(),
                            &plan,
                            &mut frames_u8[dst_off..dst_off + frame_elems],
                        )?;
                    } else {
                        self.write_frame_f32(
                            spec.ep,
                            idx,
                            cached.as_deref(),
                            &plan,
                            &mut frames_f32[dst_off..dst_off + frame_elems],
                        )?;
                    }
                }
            }
        }

        // Populate actions, rewards, dones, and step_mask for T - 1 transitions.
        let mut actions_discrete = if self.continuous { Vec::new() } else { vec![0u32; steps] };
        let mut actions_continuous =
            if self.continuous { vec![0.0f32; steps * self.action_dim] } else { Vec::new() };
        let mut rewards = vec![0.0f32; steps];
        let mut dones = vec![0u8; steps];

        for k in 0..steps {
            if let (Some(f_src), Some(_f_dst)) = (slot_indices[k], slot_indices[k + 1]) {
                step_mask[k] = 1;
                if self.continuous {
                    let a_off = f_src * self.action_dim;
                    let dst = &mut actions_continuous[k * self.action_dim..(k + 1) * self.action_dim];
                    dst.copy_from_slice(&transitions.actions_continuous[a_off..a_off + self.action_dim]);
                    plan.map_continuous_inplace(dst, flip_map);
                } else {
                    actions_discrete[k] = plan.map_discrete(transitions.actions_discrete[f_src], flip_map);
                }
                if let Some(ref r) = transitions.rewards {
                    // Sum rewards over strided substeps `[f_src .. f_src + stride)` (exact single step when stride == 1).
                    let end = (f_src + stride).min(r.len());
                    rewards[k] = r[f_src..end].iter().copied().sum();
                }
                if let Some(ref d) = transitions.dones {
                    let end = (f_src + stride).min(d.len());
                    // Propagate the strongest termination flag in the strided interval.
                    let mut flag = 0u8;
                    for &df in &d[f_src..end] {
                        let v = df.as_u8();
                        if v != 0 {
                            flag = v;
                            break;
                        }
                    }
                    dones[k] = flag;
                }
            }
        }

        let meta = WindowMeta {
            episode_index: spec.ep,
            episode_id: self.ds.episode_id(spec.ep).to_string(),
            start_frame: first_real_frame.unwrap_or(0),
            frame_stride: stride,
            padded_prefix,
            valid_frames: t_len - padded_prefix,
            orig_size,
        };
        Ok(BuiltWindow {
            frames_f32,
            frames_u8,
            actions_discrete,
            actions_continuous,
            rewards,
            dones,
            frame_mask,
            step_mask,
            meta,
        })
    }

    fn write_frame_u8(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&crate::world::ram_cache::CachedEpisode>,
        plan: &WindowAugmentPlan,
        dst: &mut [u8],
    ) -> Result<()> {
        let [w, h] = self.cfg.size;
        let (wu, hu) = (w as usize, h as usize);
        let plane = wu * hu;
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        let rgb_slice_owned;
        let rgb: &[u8] = if let Some(c) = cached {
            c.frame_slice(frame_idx)
        } else if self.ds.episode_resolution(ep) == self.cfg.size
            && let Some(raw) = self.ds.get_raw_rgb24(ep, frame_idx)
            && raw.len() == plane * 3
        {
            raw
        } else {
            let img = self.ds.get_frame(ep, frame_idx)?;
            rgb_slice_owned = resize_frame(&img, self.cfg.size, self.cfg.resize_mode);
            &rgb_slice_owned.data
        };
        let stride = wu * 3;
        for y in 0..hu {
            let src_row = &rgb[y * stride..(y + 1) * stride];
            let rng = y * wu..(y + 1) * wu;
            if let Some(ref hsv) = plan.hsv {
                let mut pr = PlanarRow::U8 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] };
                rgb_row_to_planar_fused(src_row, Some(hsv), plan.flip_lr, &mut pr);
            } else {
                rgb_to_planar_u8(
                    src_row,
                    &mut r[rng.clone()],
                    &mut g[rng.clone()],
                    &mut b[rng],
                    plan.flip_lr,
                );
            }
        }
        Ok(())
    }

    fn write_frame_f32(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&crate::world::ram_cache::CachedEpisode>,
        plan: &WindowAugmentPlan,
        dst: &mut [f32],
    ) -> Result<()> {
        let [w, h] = self.cfg.size;
        let (wu, hu) = (w as usize, h as usize);
        let plane = wu * hu;
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        let rgb_slice_owned;
        let rgb: &[u8] = if let Some(c) = cached {
            c.frame_slice(frame_idx)
        } else if self.ds.episode_resolution(ep) == self.cfg.size
            && let Some(raw) = self.ds.get_raw_rgb24(ep, frame_idx)
            && raw.len() == plane * 3
        {
            raw
        } else {
            let img = self.ds.get_frame(ep, frame_idx)?;
            rgb_slice_owned = resize_frame(&img, self.cfg.size, self.cfg.resize_mode);
            &rgb_slice_owned.data
        };
        let stride = wu * 3;
        let mut tmp_row = if self.cfg.normalize == FrameNormalize::NegOneToOne && plan.hsv.is_some() {
            vec![0u8; stride]
        } else {
            Vec::new()
        };
        for y in 0..hu {
            let src_row = &rgb[y * stride..(y + 1) * stride];
            let rng = y * wu..(y + 1) * wu;
            match self.cfg.normalize {
                FrameNormalize::ZeroToOne => {
                    if let Some(ref hsv) = plan.hsv {
                        let mut pr = PlanarRow::F32Div255 {
                            r: &mut r[rng.clone()],
                            g: &mut g[rng.clone()],
                            b: &mut b[rng],
                        };
                        rgb_row_to_planar_fused(src_row, Some(hsv), plan.flip_lr, &mut pr);
                    } else {
                        rgb_to_planar_f32_div255(
                            src_row,
                            &mut r[rng.clone()],
                            &mut g[rng.clone()],
                            &mut b[rng],
                            plan.flip_lr,
                        );
                    }
                }
                FrameNormalize::NegOneToOne => {
                    let row = if let Some(ref hsv) = plan.hsv {
                        tmp_row.copy_from_slice(src_row);
                        apply_hsv_row(&mut tmp_row, hsv);
                        &tmp_row[..]
                    } else {
                        src_row
                    };
                    let (rr, gg, bb) = (&mut r[rng.clone()], &mut g[rng.clone()], &mut b[rng]);
                    for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
                        let d = if plan.flip_lr { wu - 1 - x } else { x };
                        rr[d] = NEG_ONE_TO_ONE_LUT[px[0] as usize];
                        gg[d] = NEG_ONE_TO_ONE_LUT[px[1] as usize];
                        bb[d] = NEG_ONE_TO_ONE_LUT[px[2] as usize];
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn apply_hsv_row(row: &mut [u8], t: &HsvTables) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2() {
        crate::simd::hsv::hsv_row_inplace(row, t);
        return;
    }
    hsv_row_inplace_scalar(row, t);
}

/// Deterministic multi-threaded temporal sequence loader.
pub struct SequenceLoader {
    shared: Arc<Shared>,
}

impl SequenceLoader {
    /// Creates a new [`SequenceLoader`], validating settings, pre-indexing valid windows, and reserving RAM cache
    /// when `cfg.cache == CacheMode::Ram`.
    pub fn new(ds: Arc<dyn WorldDataset>, cfg: SequenceLoaderConfig) -> Result<Self> {
        if cfg.batch_size == 0 {
            return Err(DataError::Config("batch_size must be at least 1".into()));
        }
        if cfg.context_len == 0 || cfg.rollout_len == 0 {
            return Err(DataError::Config("context_len and rollout_len must each be at least 1".into()));
        }
        if cfg.frame_stride == 0 {
            return Err(DataError::Config("frame_stride must be at least 1".into()));
        }
        const MAX_TERMINAL_OVERSAMPLE: usize = 64;
        const MAX_ALL_WINDOWS: usize = 16_000_000;
        if cfg.terminal_oversample == 0 || cfg.terminal_oversample > MAX_TERMINAL_OVERSAMPLE {
            return Err(DataError::Config(format!(
                "terminal_oversample must be in 1..={MAX_TERMINAL_OVERSAMPLE}, got {}",
                cfg.terminal_oversample
            )));
        }
        if cfg.size[0] == 0 || cfg.size[1] == 0 {
            return Err(DataError::Config(format!("invalid target size {:?}", cfg.size)));
        }
        if let Some(ref aug) = cfg.augment {
            aug.validate(ds.action_space())?;
        }
        if ds.is_empty() {
            return Err(DataError::Config("world dataset split has zero episodes".into()));
        }
        let mut all_windows = Vec::new();
        let mut ep_ranges = Vec::new();
        let stride = cfg.frame_stride;
        let t_len = cfg
            .context_len
            .checked_add(cfg.rollout_len)
            .ok_or_else(|| DataError::Config("context_len + rollout_len overflow".into()))?;
        let min_c_unpadded = (cfg.context_len - 1)
            .checked_mul(stride)
            .ok_or_else(|| DataError::Config("(context_len - 1) * frame_stride overflow".into()))?;
        let rollout_span = cfg
            .rollout_len
            .checked_mul(stride)
            .ok_or_else(|| DataError::Config("rollout_len * frame_stride overflow".into()))?;
        let frame_elems = (cfg.size[0] as usize)
            .checked_mul(cfg.size[1] as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| DataError::Config(format!("target size {:?} overflows frame buffer", cfg.size)))?;
        let elem_bytes = if cfg.u8_frames { 1usize } else { size_of::<f32>() };
        let batch_bytes = cfg
            .batch_size
            .checked_mul(t_len)
            .and_then(|n| n.checked_mul(frame_elems))
            .and_then(|n| n.checked_mul(elem_bytes))
            .ok_or_else(|| {
                DataError::Config("sequence batch frame allocation size overflows usize".into())
            })?;
        if batch_bytes > isize::MAX as usize {
            return Err(DataError::Config("sequence batch frame allocation exceeds isize::MAX".into()));
        }
        let continuous = ds.action_space().is_continuous();
        let action_dim = if continuous { ds.action_space().size() } else { 0 };
        if continuous {
            let act_bytes = cfg
                .batch_size
                .checked_mul(t_len - 1)
                .and_then(|n| n.checked_mul(action_dim))
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(|| {
                    DataError::Config("sequence batch action allocation size overflows usize".into())
                })?;
            if act_bytes > isize::MAX as usize {
                return Err(DataError::Config("sequence batch action allocation exceeds isize::MAX".into()));
            }
        }
        for ep in 0..ds.len() {
            let n = ds.episode_len(ep);
            if n <= rollout_span {
                continue;
            }
            let c_max = n - 1 - rollout_span;
            let c_min = match cfg.start_padding {
                StartPadding::None => min_c_unpadded,
                StartPadding::RepeatFirst | StartPadding::Zero => 0,
            };
            if c_min > c_max {
                continue;
            }
            ep_ranges.push(EpisodeWindowRange { ep, c_min, c_max });
            if cfg.sampling == WindowSampling::AllWindows {
                let dones = if cfg.terminal_oversample > 1 && ds.has_dones() {
                    ds.get_transitions(ep)?.dones
                } else {
                    None
                };
                for c_last in c_min..=c_max {
                    let is_term = dones.as_ref().is_some_and(|d| {
                        (0..cfg.rollout_len).any(|s| {
                            let f_src = c_last + s * stride;
                            f_src < d.len()
                                && d[f_src..(f_src + stride).min(d.len())]
                                    .iter()
                                    .find_map(|f| (f.as_u8() != 0).then_some(f.as_u8()))
                                    == Some(1)
                        })
                    });
                    let repeat = if is_term { cfg.terminal_oversample } else { 1 };
                    if all_windows.len().checked_add(repeat).is_none_or(|n| n > MAX_ALL_WINDOWS) {
                        return Err(DataError::Config(format!(
                            "expanded sequence window count exceeds maximum {MAX_ALL_WINDOWS}"
                        )));
                    }
                    for _ in 0..repeat {
                        all_windows.push(WindowSpec { ep, c_last });
                    }
                }
            }
        }
        let total_windows = match cfg.sampling {
            WindowSampling::AllWindows => all_windows.len(),
            WindowSampling::UniformEpisodes => ep_ranges.len(),
        };
        if total_windows == 0 {
            return Err(DataError::Config(
                "no episodes are long enough to produce any sequence window with the requested context/rollout/stride"
                    .into(),
            ));
        }
        let ram = match cfg.cache {
            CacheMode::Ram => Some(WorldRamCache::new(ds.clone(), cfg.size, cfg.resize_mode)?),
            CacheMode::None => None,
        };
        Ok(SequenceLoader {
            shared: Arc::new(Shared { ds, cfg, ram, all_windows, ep_ranges, continuous, action_dim }),
        })
    }

    /// Loader configuration.
    pub fn config(&self) -> &SequenceLoaderConfig {
        &self.shared.cfg
    }

    /// Underlying dataset.
    pub fn dataset(&self) -> &Arc<dyn WorldDataset> {
        &self.shared.ds
    }

    /// Total windows sampled in one epoch (before `drop_last`).
    pub fn windows_per_epoch(&self) -> usize {
        match self.shared.cfg.sampling {
            WindowSampling::AllWindows => self.shared.all_windows.len(),
            WindowSampling::UniformEpisodes => self.shared.ep_ranges.len(),
        }
    }

    /// Number of batches yielded per epoch.
    pub fn batches_per_epoch(&self) -> usize {
        let (n, b) = (self.windows_per_epoch(), self.shared.cfg.batch_size);
        if self.shared.cfg.drop_last { n / b } else { n.div_ceil(b) }
    }

    /// Deterministic sequence of window specs for `epoch`.
    fn epoch_specs(&self, epoch: u32) -> Vec<WindowSpec> {
        let mut specs: Vec<WindowSpec> = match self.shared.cfg.sampling {
            WindowSampling::AllWindows => self.shared.all_windows.clone(),
            WindowSampling::UniformEpisodes => {
                let mut rng = Rng::derive(&[self.shared.cfg.seed, epoch as u64, 0xE915_0001]);
                self.shared
                    .ep_ranges
                    .iter()
                    .map(|r| {
                        let span = r.c_max - r.c_min + 1;
                        let c_last = r.c_min + rng.below(span);
                        WindowSpec { ep: r.ep, c_last }
                    })
                    .collect()
            }
        };
        if self.shared.cfg.shuffle {
            Rng::derive(&[self.shared.cfg.seed, epoch as u64, u64::MAX]).shuffle(&mut specs);
        }
        let keep = self.batches_per_epoch() * self.shared.cfg.batch_size;
        specs.truncate(keep.min(specs.len()));
        specs
    }

    /// Starts `epoch` (0-based) and returns a deterministic iterator over [`SequenceBatch`]es.
    ///
    /// On `wasm32-unknown-unknown`, where threads are unavailable, this always executes inline
    /// regardless of `cfg.workers` (browser callers should supply datasets through the in-memory APIs).
    pub fn epoch(&self, epoch: u32) -> SequenceEpochIter {
        let specs = Arc::new(self.epoch_specs(epoch));
        let num_batches = specs.len().div_ceil(self.shared.cfg.batch_size);
        if cfg!(target_arch = "wasm32") || self.shared.cfg.workers == 0 || num_batches == 0 {
            SequenceEpochIter {
                inner: SeqInner::Sync {
                    shared: self.shared.clone(),
                    specs,
                    epoch,
                    next_batch: 0,
                    num_batches,
                },
            }
        } else {
            SequenceEpochIter { inner: spawn_seq(self.shared.clone(), specs, epoch, num_batches) }
        }
    }
}

struct Gate {
    state: Mutex<(usize, usize)>, // (next, done)
    cv: Condvar,
    stop: AtomicBool,
}

impl Gate {
    fn claim(&self, total: usize, window: usize) -> Option<usize> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if self.stop.load(Ordering::Acquire) || st.0 >= total {
                return None;
            }
            if st.0 < st.1.saturating_add(window) {
                let pos = st.0;
                st.0 += 1;
                return Some(pos);
            }
            st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn advance(&self, done: usize) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).1 = done;
        self.cv.notify_all();
    }

    fn shutdown(&self) {
        let _st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.stop.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

enum SeqInner {
    Sync {
        shared: Arc<Shared>,
        specs: Arc<Vec<WindowSpec>>,
        epoch: u32,
        next_batch: usize,
        num_batches: usize,
    },
    Threads {
        rx: Option<Receiver<Result<SequenceBatch>>>,
        gate: Arc<Gate>,
        threads: Vec<JoinHandle<()>>,
    },
}

fn spawn_seq(shared: Arc<Shared>, specs: Arc<Vec<WindowSpec>>, epoch: u32, num_batches: usize) -> SeqInner {
    let cfg = &shared.cfg;
    let total = specs.len();
    let workers = cfg.workers.min(total.max(1)).min(1024);
    let prefetch = cfg.prefetch_batches.clamp(1, num_batches.max(1));
    let window = cfg
        .batch_size
        .saturating_mul(prefetch.saturating_add(1))
        .saturating_add(workers)
        .min(total.max(1))
        .max(1);
    let ring_cap = window.next_power_of_two();
    let ring_mask = ring_cap - 1;
    let gate = Arc::new(Gate { state: Mutex::new((0, 0)), cv: Condvar::new(), stop: AtomicBool::new(false) });
    let (sample_tx, sample_rx) = unbounded::<(usize, Result<BuiltWindow>)>();
    let (batch_tx, batch_rx) = bounded::<Result<SequenceBatch>>(prefetch);
    let mut threads = Vec::with_capacity(workers + 1);

    for w in 0..workers {
        let (shared_w, specs_w, gate_w, tx) =
            (shared.clone(), specs.clone(), gate.clone(), sample_tx.clone());
        match std::thread::Builder::new().name(format!("folo-world-{w}")).spawn(move || {
            buffers::pooled(|| {
                par::serial(|| {
                    while let Some(pos) = gate_w.claim(total, window) {
                        let res = shared_w.build_window(specs_w[pos], epoch, pos);
                        if tx.send((pos, res)).is_err() {
                            break;
                        }
                    }
                })
            })
        }) {
            Ok(handle) => threads.push(handle),
            Err(_) => {
                gate.shutdown();
                drop(sample_tx);
                drop(sample_rx);
                drop(batch_tx);
                drop(batch_rx);
                for h in threads {
                    let _ = h.join();
                }
                return SeqInner::Sync { shared, specs, epoch, next_batch: 0, num_batches };
            }
        }
    }
    drop(sample_tx);

    let collator_res = {
        let (shared_c, gate_c) = (shared.clone(), gate.clone());
        std::thread::Builder::new().name("folo-world-collate".into()).spawn(move || {
            let bs = shared_c.cfg.batch_size;
            let mut pending: Vec<Option<Result<BuiltWindow>>> = (0..ring_cap).map(|_| None).collect();
            let mut batch_items: Vec<BuiltWindow> = Vec::with_capacity(bs.min(total));
            for b in 0..num_batches {
                let (lo, hi) = (b * bs, ((b + 1) * bs).min(total));
                let need = hi - lo;
                let mut ready = (lo..hi).filter(|&p| pending[p & ring_mask].is_some()).count();
                while ready < need {
                    let Ok((p, item)) = sample_rx.recv() else { return };
                    let slot = &mut pending[p & ring_mask];
                    debug_assert!(slot.is_none(), "duplicate window position {p}");
                    *slot = Some(item);
                    if p >= lo && p < hi {
                        ready += 1;
                    }
                }
                batch_items.clear();
                let mut first_err = None;
                for p in lo..hi {
                    match pending[p & ring_mask].take().expect("ready slot") {
                        Ok(w) => batch_items.push(w),
                        Err(e) => {
                            first_err.get_or_insert(e);
                        }
                    }
                }
                let batch = match first_err {
                    Some(e) => Err(e),
                    None => Ok(collate_batch(&shared_c, &mut batch_items)),
                };
                gate_c.advance(hi);
                if batch_tx.send(batch).is_err() {
                    return;
                }
            }
        })
    };
    match collator_res {
        Ok(collator) => {
            threads.push(collator);
            SeqInner::Threads { rx: Some(batch_rx), gate, threads }
        }
        Err(_) => {
            gate.shutdown();
            drop(batch_rx);
            for h in threads {
                let _ = h.join();
            }
            SeqInner::Sync { shared, specs, epoch, next_batch: 0, num_batches }
        }
    }
}

fn collate_batch(shared: &Shared, items: &mut Vec<BuiltWindow>) -> SequenceBatch {
    let b = items.len();
    let t = shared.total_t();
    let steps = t - 1;
    let [w, h] = shared.cfg.size;
    let (wu, hu) = (w as usize, h as usize);
    let per_win_elems = t * 3 * wu * hu;

    let mut frames = if shared.cfg.u8_frames { Vec::new() } else { Vec::with_capacity(b * per_win_elems) };
    let mut frames_u8 = if shared.cfg.u8_frames { Vec::with_capacity(b * per_win_elems) } else { Vec::new() };
    let mut actions_discrete = if shared.continuous { Vec::new() } else { Vec::with_capacity(b * steps) };
    let mut actions_continuous =
        if shared.continuous { Vec::with_capacity(b * steps * shared.action_dim) } else { Vec::new() };
    let mut rewards = Vec::with_capacity(b * steps);
    let mut dones = Vec::with_capacity(b * steps);
    let mut frame_mask = Vec::with_capacity(b * t);
    let mut step_mask = Vec::with_capacity(b * steps);
    let mut meta = Vec::with_capacity(b);

    for item in items.drain(..) {
        frames.extend_from_slice(&item.frames_f32);
        frames_u8.extend_from_slice(&item.frames_u8);
        actions_discrete.extend_from_slice(&item.actions_discrete);
        actions_continuous.extend_from_slice(&item.actions_continuous);
        rewards.extend_from_slice(&item.rewards);
        dones.extend_from_slice(&item.dones);
        frame_mask.extend_from_slice(&item.frame_mask);
        step_mask.extend_from_slice(&item.step_mask);
        meta.push(item.meta);
    }

    SequenceBatch {
        frames,
        frames_u8,
        shape: [b, t, 3, hu, wu],
        actions_discrete,
        actions_continuous,
        action_dim: shared.action_dim,
        rewards,
        dones,
        frame_mask,
        step_mask,
        meta,
    }
}

/// Iterator over one epoch of [`SequenceBatch`]es. Dropping it cleanly stops and joins all worker threads.
pub struct SequenceEpochIter {
    inner: SeqInner,
}

impl Iterator for SequenceEpochIter {
    type Item = Result<SequenceBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            SeqInner::Sync { shared, specs, epoch, next_batch, num_batches } => {
                if *next_batch >= *num_batches {
                    return None;
                }
                let bs = shared.cfg.batch_size;
                let lo = *next_batch * bs;
                let hi = (lo + bs).min(specs.len());
                *next_batch += 1;
                let mut items = Vec::with_capacity(hi - lo);
                for pos in lo..hi {
                    match shared.build_window(specs[pos], *epoch, pos) {
                        Ok(w) => items.push(w),
                        Err(e) => return Some(Err(e)),
                    }
                }
                Some(Ok(collate_batch(shared, &mut items)))
            }
            SeqInner::Threads { rx, .. } => rx.as_ref()?.recv().ok(),
        }
    }
}

impl Drop for SequenceEpochIter {
    fn drop(&mut self) {
        if let SeqInner::Threads { rx, gate, threads } = &mut self.inner {
            gate.shutdown();
            drop(rx.take());
            for h in threads.drain(..) {
                let _ = h.join();
            }
        }
    }
}

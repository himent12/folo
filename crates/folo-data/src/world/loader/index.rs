//! Window indexing, config validation, terminal/rare-class oversampling, and deterministic epoch shuffling.

use super::{SequenceLoaderConfig, StartPadding, WindowSampling};
use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::rng::Rng;
use crate::world::boxes::FrameBox;
use crate::world::dataset::WorldDataset;

/// Maximum supported rare-class window repeat factor (`1..=16`).
const MAX_RARE_CLASS_OVERSAMPLE: usize = 16;

/// Describes one valid window position `(ep, c_last)` within an episode.
#[derive(Clone, Copy, Debug)]
pub(super) struct WindowSpec {
    pub(super) ep: usize,
    pub(super) c_last: usize,
}

/// Valid `c_last` range for one episode under a given loader config.
#[derive(Clone, Copy, Debug)]
pub(super) struct EpisodeWindowRange {
    pub(super) ep: usize,
    pub(super) c_min: usize,
    pub(super) c_max: usize, // inclusive
}

/// Validated loader geometry and action-space metadata checked before reading sidecars or indexing.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValidatedLayout {
    stride: usize,
    min_c_unpadded: usize,
    rollout_span: usize,
    continuous: bool,
    action_dim: usize,
}

/// Validated window index and action-space metadata built once in [`super::SequenceLoader::new`].
pub(super) struct WindowIndex {
    pub(super) all_windows: Vec<WindowSpec>,
    pub(super) ep_ranges: Vec<EpisodeWindowRange>,
    pub(super) continuous: bool,
    pub(super) action_dim: usize,
}

/// Validates `cfg` against `ds` before loading sidecars or allocating buffers.
pub(super) fn validate_config(ds: &dyn WorldDataset, cfg: &SequenceLoaderConfig) -> Result<ValidatedLayout> {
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
    if cfg.terminal_oversample == 0 || cfg.terminal_oversample > MAX_TERMINAL_OVERSAMPLE {
        return Err(DataError::Config(format!(
            "terminal_oversample must be in 1..={MAX_TERMINAL_OVERSAMPLE}, got {}",
            cfg.terminal_oversample
        )));
    }
    if cfg.rare_class_oversample == 0 || cfg.rare_class_oversample > MAX_RARE_CLASS_OVERSAMPLE {
        return Err(DataError::Config(format!(
            "rare_class_oversample must be in 1..={MAX_RARE_CLASS_OVERSAMPLE}, got {}",
            cfg.rare_class_oversample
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
        .ok_or_else(|| DataError::Config("sequence batch frame allocation size overflows usize".into()))?;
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
    Ok(ValidatedLayout { stride, min_c_unpadded, rollout_span, continuous, action_dim })
}

fn count_frame_boxes(frames: &[Vec<FrameBox>], counts: &mut [u64]) {
    for frame in frames {
        for b in frame {
            if let Some(slot) = counts.get_mut(b.class_id as usize) {
                *slot = slot.saturating_add(1);
            }
        }
    }
}

/// Compute per-class deterministic repeat factors in `1..=max_oversample` from per-class box counts
/// across the union of actually supervised frames (`c_last + s * stride` for `c_last in c_min..=c_max`,
/// `s in 0..=rollout_len`) in valid episodes (`ep_ranges`) of the training split.
///
/// Each supervised frame is counted exactly once (unreachable strided gap frames are never counted).
/// Only minority classes with `0 < count <= max_count / 2` receive an integer repeat factor
/// `(max_count / count).min(max_oversample)`; balanced classes (`count > max_count / 2`) and
/// absent classes (`count == 0`) remain at `1`.
fn compute_rare_class_repeats(
    episode_boxes: &[Vec<Vec<FrameBox>>],
    num_classes: usize,
    ep_ranges: &[EpisodeWindowRange],
    rollout_len: usize,
    stride: usize,
    max_oversample: usize,
) -> Option<Vec<usize>> {
    if max_oversample <= 1 || num_classes <= 1 || ep_ranges.is_empty() {
        return None;
    }
    let mut counts = vec![0u64; num_classes];
    for r in ep_ranges {
        let ep_frames = &episode_boxes[r.ep];
        if ep_frames.is_empty() || r.c_min >= ep_frames.len() {
            continue;
        }
        let span = r.c_max - r.c_min + 1;
        if stride == 1 || span >= stride {
            let last = (r.c_max + rollout_len * stride).min(ep_frames.len() - 1);
            count_frame_boxes(&ep_frames[r.c_min..=last], &mut counts);
        } else {
            for s in 0..=rollout_len {
                let lo = r.c_min + s * stride;
                if lo >= ep_frames.len() {
                    break;
                }
                let hi = (r.c_max + s * stride).min(ep_frames.len() - 1);
                count_frame_boxes(&ep_frames[lo..=hi], &mut counts);
            }
        }
    }
    let max_count = counts.iter().copied().max().unwrap_or(0);
    if max_count == 0 {
        return None;
    }
    let cap = max_oversample as u64;
    let repeats: Vec<usize> = counts
        .into_iter()
        .map(|c| max_count.checked_div(c).map_or(1, |q| q.clamp(1, cap) as usize))
        .collect();
    repeats.iter().any(|&r| r > 1).then_some(repeats)
}

/// Pre-indexes valid windows and per-episode ranges, applying deterministic terminal and
/// rare-class entity window oversampling under [`WindowSampling::AllWindows`].
pub(super) fn build_window_index(
    ds: &dyn WorldDataset,
    cfg: &SequenceLoaderConfig,
    layout: ValidatedLayout,
    episode_boxes: Option<&[Vec<Vec<FrameBox>>]>,
    num_box_classes: usize,
) -> Result<WindowIndex> {
    const MAX_ALL_WINDOWS: usize = 16_000_000;
    let stride = layout.stride;
    let mut ep_ranges = Vec::new();
    for ep in 0..ds.len() {
        let n = ds.episode_len(ep);
        if n <= layout.rollout_span {
            continue;
        }
        let c_max = n - 1 - layout.rollout_span;
        let c_min = match cfg.start_padding {
            StartPadding::None => layout.min_c_unpadded,
            StartPadding::RepeatFirst | StartPadding::Zero => 0,
        };
        if c_min > c_max {
            continue;
        }
        ep_ranges.push(EpisodeWindowRange { ep, c_min, c_max });
    }

    let mut all_windows = Vec::new();
    if cfg.sampling == WindowSampling::AllWindows {
        let class_repeats = if cfg.rare_class_oversample > 1 && ds.split() == Split::Train {
            episode_boxes.and_then(|by_ep| {
                compute_rare_class_repeats(
                    by_ep,
                    num_box_classes,
                    &ep_ranges,
                    cfg.rollout_len,
                    stride,
                    cfg.rare_class_oversample,
                )
            })
        } else {
            None
        };

        for r in &ep_ranges {
            let dones = if cfg.terminal_oversample > 1 && ds.has_dones() {
                ds.get_transitions(r.ep)?.dones
            } else {
                None
            };
            let ep_boxes = episode_boxes.map(|by_ep| &by_ep[r.ep]);
            for c_last in r.c_min..=r.c_max {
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
                let term_repeat = if is_term { cfg.terminal_oversample } else { 1 };
                let rare_repeat = if let (Some(frames), Some(repeats)) = (ep_boxes, class_repeats.as_deref())
                {
                    let mut boost = 1usize;
                    for s in 0..=cfg.rollout_len {
                        let fi = c_last + s * stride;
                        if let Some(boxes) = frames.get(fi) {
                            for b in boxes {
                                if let Some(&cr) = repeats.get(b.class_id as usize) {
                                    boost = boost.max(cr);
                                }
                            }
                        }
                    }
                    boost
                } else {
                    1
                };
                let repeat = term_repeat.max(rare_repeat);
                if all_windows.len().checked_add(repeat).is_none_or(|n| n > MAX_ALL_WINDOWS) {
                    return Err(DataError::Config(format!(
                        "expanded sequence window count exceeds maximum {MAX_ALL_WINDOWS}"
                    )));
                }
                for _ in 0..repeat {
                    all_windows.push(WindowSpec { ep: r.ep, c_last });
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
    Ok(WindowIndex { all_windows, ep_ranges, continuous: layout.continuous, action_dim: layout.action_dim })
}

/// Deterministic sequence of window specs for `epoch`, truncated to `keep` windows.
pub(super) fn epoch_specs(
    cfg: &SequenceLoaderConfig,
    all_windows: &[WindowSpec],
    ep_ranges: &[EpisodeWindowRange],
    epoch: u32,
    keep: usize,
) -> Vec<WindowSpec> {
    let mut specs: Vec<WindowSpec> = match cfg.sampling {
        WindowSampling::AllWindows => all_windows.to_vec(),
        WindowSampling::UniformEpisodes => {
            let mut rng = Rng::derive(&[cfg.seed, epoch as u64, 0xE915_0001]);
            ep_ranges
                .iter()
                .map(|r| {
                    let span = r.c_max - r.c_min + 1;
                    let c_last = r.c_min + rng.below(span);
                    WindowSpec { ep: r.ep, c_last }
                })
                .collect()
        }
    };
    if cfg.shuffle {
        Rng::derive(&[cfg.seed, epoch as u64, u64::MAX]).shuffle(&mut specs);
    }
    specs.truncate(keep.min(specs.len()));
    specs
}

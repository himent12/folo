//! Window indexing, config validation, terminal oversampling, and deterministic epoch shuffling.

use super::{SequenceLoaderConfig, StartPadding, WindowSampling};
use crate::error::{DataError, Result};
use crate::rng::Rng;
use crate::world::dataset::WorldDataset;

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

/// Validated window index and action-space metadata built once in [`super::SequenceLoader::new`].
pub(super) struct WindowIndex {
    pub(super) all_windows: Vec<WindowSpec>,
    pub(super) ep_ranges: Vec<EpisodeWindowRange>,
    pub(super) continuous: bool,
    pub(super) action_dim: usize,
}

/// Validates `cfg` against `ds` and pre-indexes valid windows and per-episode ranges.
pub(super) fn validate_and_index(ds: &dyn WorldDataset, cfg: &SequenceLoaderConfig) -> Result<WindowIndex> {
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
    Ok(WindowIndex { all_windows, ep_ranges, continuous, action_dim })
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

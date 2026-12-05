//! Per-episode RAM cache for [`crate::world::loader::SequenceLoader`], sharing the process-wide 80% RAM budget
//! with [`crate::ram_cache`].

use crate::error::{DataError, Result};
use crate::ram_cache::{RAM_CACHE_SHARE, RESERVED, Reservation, available_memory, gib};
use crate::world::augment::{ResizeMode, resize_frame};
use crate::world::dataset::{EpisodeTransitions, WorldDataset};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

/// One episode cached as a single contiguous resized RGB24 buffer (`N * target_w * target_h * 3` bytes).
pub(crate) struct CachedEpisode {
    /// Contiguous `[N, target_h, target_w, 3]` RGB24 pixels.
    pub(crate) rgb24: Vec<u8>,
    /// Bytes per frame (`target_w * target_h * 3`).
    pub(crate) frame_bytes: usize,
    /// Original episode `[width, height]` before resizing.
    pub(crate) orig_size: [u32; 2],
    /// Episode transitions (`N - 1` steps).
    pub(crate) transitions: EpisodeTransitions,
}

impl CachedEpisode {
    /// Contiguous RGB24 slice for frame `frame_idx`.
    #[inline]
    pub(crate) fn frame_slice(&self, frame_idx: usize) -> &[u8] {
        let off = frame_idx * self.frame_bytes;
        &self.rgb24[off..off + self.frame_bytes]
    }
}

/// Overhead per cached episode slot (slot + `Arc` control block + struct).
const EPISODE_OVERHEAD: u64 = (size_of::<Mutex<Option<Arc<CachedEpisode>>>>()
    + size_of::<CachedEpisode>()
    + 2 * size_of::<std::sync::atomic::AtomicUsize>()) as u64;

/// Computes the exact RAM reservation needed to cache every episode of `ds` resized to `size`.
pub fn world_ram_cache_bytes(ds: &dyn WorldDataset, size: [u32; 2]) -> u64 {
    let frame_bytes = (size[0] as u64).saturating_mul(size[1] as u64).saturating_mul(3);
    let action_bytes_per_step = if ds.action_space().is_continuous() {
        (ds.action_space().size() as u64).saturating_mul(4)
    } else {
        4
    };
    let reward_bytes = if ds.has_rewards() { 4 } else { 0 };
    let done_bytes = if ds.has_dones() { 1 } else { 0 };
    let step_bytes = action_bytes_per_step.saturating_add(reward_bytes).saturating_add(done_bytes);
    (0..ds.len())
        .map(|ep| {
            let n = ds.episode_len(ep) as u64;
            n.saturating_mul(frame_bytes)
                .saturating_add(n.saturating_sub(1).saturating_mul(step_bytes))
                .saturating_add(EPISODE_OVERHEAD)
        })
        .fold(0u64, u64::saturating_add)
}

/// Resized per-episode contiguous RGB24 cache sharing the crate's global 80% memory reservation.
pub struct WorldRamCache {
    size: [u32; 2],
    resize_mode: ResizeMode,
    slots: Vec<Mutex<Option<Arc<CachedEpisode>>>>,
    _reserved: Reservation,
}

impl WorldRamCache {
    /// Creates a cache for `ds` at `size`, reserving its bytes against the shared process-wide RAM budget.
    pub fn new(ds: &dyn WorldDataset, size: [u32; 2], resize_mode: ResizeMode) -> Result<Self> {
        let need = world_ram_cache_bytes(ds, size);
        let free = available_memory();
        let reserved = Reservation::take(&RESERVED, need, free).map_err(|others| {
            let held = if others > 0 {
                format!(" (other RAM caches of this process hold {})", gib(others))
            } else {
                String::new()
            };
            DataError::Config(format!(
                "world RAM cache needs {} for {} episodes at {}x{}, more than {:.0}% of the {} available to \
                 this process{held}; run without CacheMode::Ram or at a smaller size",
                gib(need),
                ds.len(),
                size[0],
                size[1],
                RAM_CACHE_SHARE * 100.0,
                gib(free)
            ))
        })?;
        Ok(WorldRamCache {
            size,
            resize_mode,
            slots: (0..ds.len()).map(|_| Mutex::new(None)).collect(),
            _reserved: reserved,
        })
    }

    /// Target `[width, height]` of cached frames.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Runs `f` on the cached, resized RGB24 bytes (`width * height * 3`) of `(ep, frame_idx)`,
    /// decoding and resizing episode `ep` once on first access.
    pub fn with_frame_rgb24<R>(
        &self,
        ep: usize,
        frame_idx: usize,
        ds: &dyn WorldDataset,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        let episode = self.get_episode(ep, ds)?;
        let n = episode.rgb24.len().checked_div(episode.frame_bytes).unwrap_or(0);
        if frame_idx >= n {
            return Err(DataError::OutOfRange { index: frame_idx, len: n });
        }
        Ok(f(episode.frame_slice(frame_idx)))
    }

    /// Decodes (once per episode, cached in RAM) and unpacks `coords` (`(episode_idx, frame_idx)`)
    /// into a contiguous NCHW `f32` buffer normalized to `[0, 1]` of length `coords.len() * 3 * w * h`.
    ///
    /// Uses `rayon` across batch elements when `coords.len() > 1` so uncached episodes decode in
    /// parallel while per-episode single-flight locks avoid duplicate decoding.
    pub fn fill_chw_01_batch(
        &self,
        ds: &dyn WorldDataset,
        coords: &[(usize, usize)],
        out: &mut [f32],
    ) -> Result<()> {
        let hw = (self.size[0] as usize)
            .checked_mul(self.size[1] as usize)
            .ok_or_else(|| DataError::Config("world RAM cache batch pixel count overflow".into()))?;
        let frame_floats = hw
            .checked_mul(3)
            .ok_or_else(|| DataError::Config("world RAM cache batch float count overflow".into()))?;
        let expected = coords
            .len()
            .checked_mul(frame_floats)
            .ok_or_else(|| DataError::Config("world RAM cache batch buffer size overflow".into()))?;
        if out.len() != expected {
            return Err(DataError::Config(format!(
                "WorldRamCache::fill_chw_01_batch output buffer length {} != expected {expected}",
                out.len()
            )));
        }
        if coords.is_empty() || frame_floats == 0 {
            return Ok(());
        }

        let fill_one = |(ep, fi): (usize, usize), dst: &mut [f32]| -> Result<()> {
            self.with_frame_rgb24(ep, fi, ds, |rgb| {
                let (r, gb) = dst.split_at_mut(hw);
                let (g, b) = gb.split_at_mut(hw);
                for p in 0..hw {
                    r[p] = (rgb[p * 3] as f32) * (1.0 / 255.0);
                    g[p] = (rgb[p * 3 + 1] as f32) * (1.0 / 255.0);
                    b[p] = (rgb[p * 3 + 2] as f32) * (1.0 / 255.0);
                }
            })
        };

        if coords.len() > 1 && !crate::par::is_serial() {
            out.par_chunks_mut(frame_floats)
                .zip(coords.par_iter())
                .try_for_each(|(dst, &coord)| crate::par::serial(|| fill_one(coord, dst)))
        } else {
            for (dst, &coord) in out.chunks_mut(frame_floats).zip(coords.iter()) {
                fill_one(coord, dst)?;
            }
            Ok(())
        }
    }

    /// Returns episode `ep` from the cache, decoding and resizing all frames once on first access.
    ///
    /// Uses per-episode single-flight locking so concurrent workers requesting the same uncached
    /// episode never duplicate full-episode allocations, while allowing a failed build to be retried.
    pub(crate) fn get_episode(&self, ep: usize, ds: &dyn WorldDataset) -> Result<Arc<CachedEpisode>> {
        let slot = self.slots.get(ep).ok_or(DataError::OutOfRange { index: ep, len: self.slots.len() })?;
        let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = guard.as_ref() {
            return Ok(entry.clone());
        }
        let built = Arc::new(build_cached_episode(ep, ds, self.size, self.resize_mode)?);
        *guard = Some(built.clone());
        Ok(built)
    }
}

fn build_cached_episode(
    ep: usize,
    ds: &dyn WorldDataset,
    size: [u32; 2],
    mode: ResizeMode,
) -> Result<CachedEpisode> {
    let n = ds.episode_len(ep);
    let orig_size = ds.episode_resolution(ep);
    let frame_bytes = (size[0] as usize)
        .checked_mul(size[1] as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| DataError::Config("cached episode frame size overflow".into()))?;
    let total = n
        .checked_mul(frame_bytes)
        .ok_or_else(|| DataError::Config("cached episode pixel buffer overflow".into()))?;
    let mut rgb24 = Vec::with_capacity(total);
    for f in 0..n {
        if orig_size == size
            && let Some(raw) = ds.get_raw_rgb24(ep, f)
            && raw.len() == frame_bytes
        {
            rgb24.extend_from_slice(raw);
            continue;
        }
        let img = ds.get_frame(ep, f)?;
        let resized = resize_frame(&img, size, mode);
        if resized.data.len() != frame_bytes {
            return Err(DataError::Format(format!(
                "world RAM cache frame ({ep}, {f}) RGB buffer length {} != expected {frame_bytes}",
                resized.data.len()
            )));
        }
        rgb24.extend_from_slice(&resized.data);
    }
    rgb24.shrink_to_fit();
    let transitions = ds.get_transitions(ep)?;
    Ok(CachedEpisode { rgb24, frame_bytes, orig_size, transitions })
}

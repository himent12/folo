//! Per-episode RAM cache for [`crate::world::loader::SequenceLoader`] and frame-only VAE trainers,
//! sharing the process-wide 80% RAM budget with [`crate::ram_cache`].

use crate::error::{DataError, Result};
use crate::ram_cache::{RAM_CACHE_SHARE, RESERVED, Reservation, available_memory, gib};
use crate::simd::planar::rgb_to_planar_f32_scale;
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
    /// Exact original `[width, height]` of each frame before resizing (for loose episodes with varying sizes).
    pub(crate) frame_orig_sizes: Vec<[u32; 2]>,
    /// Episode transitions (`N - 1` steps), populated when transition caching is enabled.
    pub(crate) transitions: Option<EpisodeTransitions>,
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

/// Computes the exact RAM reservation needed to cache every episode (frames + transitions) of `ds`
/// resized to `size`.
pub fn world_ram_cache_bytes(ds: &dyn WorldDataset, size: [u32; 2]) -> u64 {
    let frame_bytes = (size[0] as u64).saturating_mul(size[1] as u64).saturating_mul(3);
    let dim_bytes = size_of::<[u32; 2]>() as u64;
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
            n.saturating_mul(frame_bytes.saturating_add(dim_bytes))
                .saturating_add(n.saturating_sub(1).saturating_mul(step_bytes))
                .saturating_add(EPISODE_OVERHEAD)
        })
        .fold(0u64, u64::saturating_add)
}

/// Computes the exact RAM reservation needed to cache only the resized RGB24 frames of `ds` at `size`
/// (without transition metadata).
pub fn world_ram_cache_frame_bytes(ds: &dyn WorldDataset, size: [u32; 2]) -> u64 {
    let frame_bytes = (size[0] as u64).saturating_mul(size[1] as u64).saturating_mul(3);
    let dim_bytes = size_of::<[u32; 2]>() as u64;
    (0..ds.len())
        .map(|ep| {
            (ds.episode_len(ep) as u64)
                .saturating_mul(frame_bytes.saturating_add(dim_bytes))
                .saturating_add(EPISODE_OVERHEAD)
        })
        .fold(0u64, u64::saturating_add)
}

/// Resized per-episode contiguous RGB24 cache bound to one [`WorldDataset`] and sharing the crate's
/// global 80% memory reservation.
pub struct WorldRamCache {
    ds: Arc<dyn WorldDataset>,
    size: [u32; 2],
    resize_mode: ResizeMode,
    cache_transitions: bool,
    slots: Vec<Mutex<Option<Arc<CachedEpisode>>>>,
    _reserved: Reservation,
}

impl WorldRamCache {
    /// Creates a cache for `ds` at `size` (frames + transitions), reserving its bytes against the
    /// shared process-wide RAM budget.
    pub fn new(ds: Arc<dyn WorldDataset>, size: [u32; 2], resize_mode: ResizeMode) -> Result<Self> {
        Self::build(ds, size, resize_mode, true)
    }

    /// Creates a frame-only cache for `ds` at `size` that never reads episode transitions, reserving
    /// its bytes against the shared process-wide RAM budget.
    pub fn new_frames(ds: Arc<dyn WorldDataset>, size: [u32; 2], resize_mode: ResizeMode) -> Result<Self> {
        Self::build(ds, size, resize_mode, false)
    }

    fn build(
        ds: Arc<dyn WorldDataset>,
        size: [u32; 2],
        resize_mode: ResizeMode,
        cache_transitions: bool,
    ) -> Result<Self> {
        if size[0] == 0 || size[1] == 0 {
            return Err(DataError::Config(format!(
                "world RAM cache size must be non-zero, got {}x{}",
                size[0], size[1]
            )));
        }
        let need = if cache_transitions {
            world_ram_cache_bytes(ds.as_ref(), size)
        } else {
            world_ram_cache_frame_bytes(ds.as_ref(), size)
        };
        let free = available_memory();
        let reserved = Reservation::take(&RESERVED, need, free).map_err(|others| {
            let held = if others > 0 {
                format!(" (other RAM caches of this process hold {})", gib(others))
            } else {
                String::new()
            };
            let hint = if cache_transitions {
                "run without CacheMode::Ram or at a smaller size"
            } else {
                "disable RAM caching (`--cache none`) or train at a smaller size"
            };
            DataError::Config(format!(
                "world RAM cache needs {} for {} episodes at {}x{}, more than {:.0}% of the {} available to \
                 this process{held}; {hint}",
                gib(need),
                ds.len(),
                size[0],
                size[1],
                RAM_CACHE_SHARE * 100.0,
                gib(free)
            ))
        })?;
        let n_eps = ds.len();
        Ok(WorldRamCache {
            ds,
            size,
            resize_mode,
            cache_transitions,
            slots: (0..n_eps).map(|_| Mutex::new(None)).collect(),
            _reserved: reserved,
        })
    }

    /// Target `[width, height]` of cached frames.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Runs `f` on the cached, resized RGB24 bytes (`width * height * 3`) of `(ep, frame_idx)` from
    /// the bound dataset, decoding and resizing episode `ep` once on first access.
    pub fn with_frame_rgb24<R>(&self, ep: usize, frame_idx: usize, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let episode = self.get_episode(ep)?;
        let n = episode.rgb24.len().checked_div(episode.frame_bytes).unwrap_or(0);
        if frame_idx >= n {
            return Err(DataError::OutOfRange { index: frame_idx, len: n });
        }
        Ok(f(episode.frame_slice(frame_idx)))
    }

    /// Decodes (once per episode, cached in RAM) and unpacks `coords` (`(episode_idx, frame_idx)`)
    /// from the bound dataset into a contiguous NCHW `f32` buffer normalized to `[0, 1]` of length
    /// `coords.len() * 3 * w * h`.
    ///
    /// Uses `rayon` across batch elements when `coords.len() > 1` so uncached episodes decode in
    /// parallel while per-episode single-flight locks avoid duplicate decoding, and uses AVX2
    /// planar deinterleaving on `x86_64` (bit-exact IEEE-754 `v as f32 * (1.0 / 255.0)`).
    pub fn fill_chw_01_batch(&self, coords: &[(usize, usize)], out: &mut [f32]) -> Result<()> {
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
        if coords.is_empty() {
            return Ok(());
        }

        let fill_one = |(ep, fi): (usize, usize), dst: &mut [f32]| -> Result<()> {
            self.with_frame_rgb24(ep, fi, |rgb| {
                let (r, gb) = dst.split_at_mut(hw);
                let (g, b) = gb.split_at_mut(hw);
                rgb_to_planar_f32_scale(rgb, r, g, b, 1.0 / 255.0);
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
    pub(crate) fn get_episode(&self, ep: usize) -> Result<Arc<CachedEpisode>> {
        let slot = self.slots.get(ep).ok_or(DataError::OutOfRange { index: ep, len: self.slots.len() })?;
        let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = guard.as_ref() {
            return Ok(entry.clone());
        }
        let built = Arc::new(build_cached_episode(
            ep,
            self.ds.as_ref(),
            self.size,
            self.resize_mode,
            self.cache_transitions,
        )?);
        *guard = Some(built.clone());
        Ok(built)
    }
}

fn build_cached_episode(
    ep: usize,
    ds: &dyn WorldDataset,
    size: [u32; 2],
    mode: ResizeMode,
    cache_transitions: bool,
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
    let mut frame_orig_sizes = Vec::with_capacity(n);
    for f in 0..n {
        if orig_size == size
            && let Some(raw) = ds.get_raw_rgb24(ep, f)
            && raw.len() == frame_bytes
        {
            rgb24.extend_from_slice(raw);
            frame_orig_sizes.push(orig_size);
            continue;
        }
        let img = ds.get_frame(ep, f)?;
        frame_orig_sizes.push([img.width, img.height]);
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
    let transitions = if cache_transitions { Some(ds.get_transitions(ep)?) } else { None };
    Ok(CachedEpisode { rgb24, frame_bytes, orig_size, frame_orig_sizes, transitions })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::Split;
    use crate::image::Image;
    use crate::world::types::ActionSpace;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockWorldDataset {
        episodes: Vec<Vec<Image>>,
        action_space: ActionSpace,
        fail_transitions: bool,
        reads: AtomicUsize,
    }

    impl WorldDataset for MockWorldDataset {
        fn len(&self) -> usize {
            self.episodes.len()
        }
        fn split(&self) -> Split {
            Split::Train
        }
        fn action_space(&self) -> &ActionSpace {
            &self.action_space
        }
        fn fps(&self) -> f32 {
            15.0
        }
        fn resolution(&self) -> [u32; 2] {
            [4, 4]
        }
        fn has_rewards(&self) -> bool {
            false
        }
        fn has_dones(&self) -> bool {
            false
        }
        fn episode_len(&self, ep: usize) -> usize {
            self.episodes[ep].len()
        }
        fn episode_id(&self, _ep: usize) -> &str {
            "ep"
        }
        fn episode_resolution(&self, ep: usize) -> [u32; 2] {
            let f = &self.episodes[ep][0];
            [f.width, f.height]
        }
        fn get_frame(&self, ep: usize, frame: usize) -> Result<Image> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            Ok(self.episodes[ep][frame].clone())
        }
        fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
            if self.fail_transitions {
                return Err(DataError::Format("transitions unreadable".into()));
            }
            let steps = self.episodes[ep].len().saturating_sub(1);
            Ok(EpisodeTransitions {
                actions_discrete: vec![0; steps],
                actions_continuous: Vec::new(),
                rewards: None,
                dones: None,
            })
        }
        fn get_meta_json(&self, _ep: usize) -> Result<Option<String>> {
            Ok(None)
        }
    }

    fn solid_img(w: u32, h: u32, rgb: [u8; 3]) -> Image {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            data.extend_from_slice(&rgb);
        }
        Image { width: w, height: h, data }
    }

    #[test]
    fn frame_only_cache_boundaries_errors_and_parallel_single_flight() {
        let ds = Arc::new(MockWorldDataset {
            episodes: vec![
                vec![
                    solid_img(4, 4, [10, 20, 30]),
                    solid_img(4, 4, [40, 50, 60]),
                    solid_img(4, 4, [70, 80, 90]),
                ],
                vec![solid_img(4, 4, [100, 150, 200]), solid_img(4, 4, [255, 0, 128])],
            ],
            action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into()] },
            fail_transitions: true,
            reads: AtomicUsize::new(0),
        });

        // Zero dimensions rejected.
        assert!(WorldRamCache::new_frames(ds.clone(), [0, 4], ResizeMode::Stretch).is_err());
        assert!(WorldRamCache::new_frames(ds.clone(), [4, 0], ResizeMode::Stretch).is_err());

        // Full cache fails when transitions fail; frame-only cache succeeds without reading transitions.
        let full = WorldRamCache::new(ds.clone(), [4, 4], ResizeMode::Stretch).unwrap();
        assert!(full.with_frame_rgb24(0, 0, |_| ()).is_err());

        ds.reads.store(0, Ordering::Relaxed);
        let cache = WorldRamCache::new_frames(ds.clone(), [4, 4], ResizeMode::Stretch).unwrap();
        assert_eq!(cache.size(), [4, 4]);

        // Empty coords succeeds with empty buffer; mismatched buffer length fails.
        cache.fill_chw_01_batch(&[], &mut []).unwrap();
        assert!(cache.fill_chw_01_batch(&[(0, 0)], &mut [0.0; 10]).is_err());

        // Out-of-range episode and frame indices fail cleanly.
        assert!(matches!(cache.with_frame_rgb24(2, 0, |_| ()), Err(DataError::OutOfRange { .. })));
        assert!(matches!(cache.with_frame_rgb24(0, 3, |_| ()), Err(DataError::OutOfRange { .. })));

        // Parallel batch requesting multiple frames of the same uncached episode decodes it once.
        let ds_par = Arc::new(MockWorldDataset {
            episodes: vec![
                vec![
                    solid_img(4, 4, [10, 20, 30]),
                    solid_img(4, 4, [40, 50, 60]),
                    solid_img(4, 4, [70, 80, 90]),
                ],
                vec![solid_img(4, 4, [100, 150, 200]), solid_img(4, 4, [255, 0, 128])],
            ],
            action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into()] },
            fail_transitions: true,
            reads: AtomicUsize::new(0),
        });
        let cache_par = WorldRamCache::new_frames(ds_par.clone(), [4, 4], ResizeMode::Stretch).unwrap();
        let coords = [(0, 0), (0, 1), (0, 2), (0, 1), (1, 1)];
        let mut out = vec![0.0f32; coords.len() * 3 * 16];
        cache_par.fill_chw_01_batch(&coords, &mut out).unwrap();
        // Episode 0 has 3 frames + Episode 1 has 2 frames = 5 frame reads total despite 5 batch items (4 from ep 0).
        assert_eq!(ds_par.reads.load(Ordering::Relaxed), 5);
        // Bit-exact check on frame (1, 1) -> RGB [255, 0, 128].
        let base = 4 * 3 * 16;
        assert_eq!(out[base].to_bits(), (255.0f32 * (1.0 / 255.0)).to_bits());
        assert_eq!(out[base + 16].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[base + 32].to_bits(), (128.0f32 * (1.0 / 255.0)).to_bits());

        // Malformed frame buffer length rejected with DataError::Format.
        let bad_ds = Arc::new(MockWorldDataset {
            episodes: vec![vec![Image { width: 4, height: 4, data: vec![0u8; 5] }]],
            action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into()] },
            fail_transitions: true,
            reads: AtomicUsize::new(0),
        });
        let bad_cache = WorldRamCache::new_frames(bad_ds, [4, 4], ResizeMode::Stretch).unwrap();
        assert!(matches!(bad_cache.with_frame_rgb24(0, 0, |_| ()), Err(DataError::Format(_))));

        // Mixed-aspect InMemoryWorldDataset frame (same byte count as episode_resolution) must resize,
        // never silently reshape via get_raw_rgb24.
        let mut wide_data = vec![0u8; 8 * 2 * 3];
        for y in 0..2 {
            for x in 0..8 {
                let off = (y * 8 + x) * 3;
                // Left half red, right half blue.
                if x < 4 {
                    wide_data[off] = 255;
                } else {
                    wide_data[off + 2] = 255;
                }
            }
        }
        let mixed_ds = Arc::new(crate::world::dataset::InMemoryWorldDataset {
            split: Split::Train,
            action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into()] },
            fps: 15.0,
            resolution: [4, 4],
            has_rewards: false,
            has_dones: false,
            episodes: vec![crate::world::dataset::InMemoryEpisode {
                id: "ep0".into(),
                frames: vec![solid_img(4, 4, [10, 20, 30]), Image { width: 8, height: 2, data: wide_data }],
                transitions: EpisodeTransitions {
                    actions_discrete: vec![0],
                    actions_continuous: Vec::new(),
                    rewards: None,
                    dones: None,
                },
                meta_json: None,
            }],
        });
        assert!(mixed_ds.get_raw_rgb24(0, 0).is_some());
        assert!(mixed_ds.get_raw_rgb24(0, 1).is_none(), "mismatched aspect frame must not use raw fast path");
        let mixed_cache = WorldRamCache::new_frames(mixed_ds, [4, 4], ResizeMode::Stretch).unwrap();
        mixed_cache
            .with_frame_rgb24(0, 1, |rgb| {
                // Resized 8x2 -> 4x4 keeps red on left (x=0) and blue on right (x=3) across every row.
                for y in 0..4 {
                    let left = (y * 4) * 3;
                    let right = (y * 4 + 3) * 3;
                    assert!(rgb[left] > 200 && rgb[left + 2] < 50, "row {y} left pixel must be red");
                    assert!(rgb[right + 2] > 200 && rgb[right] < 50, "row {y} right pixel must be blue");
                }
            })
            .unwrap();
    }
}

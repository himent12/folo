//! Byte-bounded caches that evict idle and LRU entries: `ByteCache` (renderer masks/tables) and
//! `MaskCache` (window glyph and SVG icon masks).

use super::items::FastBuild;
use crate::{AlphaMask, Bounds, ColorMask, DevicePixels};
use anyhow::Result;
use std::{
    borrow::Borrow,
    collections::{HashMap, hash_map::Entry as MapEntry},
    hash::Hash,
    sync::Arc,
};

const IDLE_SWEEP_INTERVAL: u64 = 64;

struct Entry<V> {
    value: V,
    bytes: usize,
    used: u64,
}

pub(crate) struct ByteCache<K, V> {
    map: HashMap<K, Entry<V>, FastBuild>,
    bytes: usize,
    budget: usize,
    max_idle: u64,
    frame: u64,
}

impl<K: Hash + Eq + Clone, V: Clone> ByteCache<K, V> {
    pub fn new(budget: usize, max_idle: u64) -> Self {
        Self { map: HashMap::default(), bytes: 0, budget, max_idle, frame: 0 }
    }

    pub fn get(&mut self, key: &K) -> Option<V> {
        self.get_by(key)
    }

    pub fn get_by<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let frame = self.frame;
        self.map.get_mut(key).map(|e| {
            e.used = frame;
            e.value.clone()
        })
    }

    pub fn insert(&mut self, key: K, value: V, bytes: usize) {
        if let Some(old) = self.map.insert(key, Entry { value, bytes, used: self.frame }) {
            self.bytes -= old.bytes;
        }
        self.bytes += bytes;
    }

    pub fn get_or_insert_with(&mut self, key: &K, make: impl FnOnce() -> (V, usize)) -> V {
        if let Some(v) = self.get(key) {
            return v;
        }
        let (v, bytes) = make();
        self.insert(key.clone(), v.clone(), bytes);
        v
    }

    pub fn get_or_try_insert_ref<E>(
        &mut self,
        key: K,
        make: impl FnOnce(&K) -> std::result::Result<Option<(V, usize)>, E>,
    ) -> std::result::Result<Option<&V>, E> {
        let frame = self.frame;
        match self.map.entry(key) {
            MapEntry::Occupied(entry) => {
                let e = entry.into_mut();
                e.used = frame;
                Ok(Some(&e.value))
            }
            MapEntry::Vacant(entry) => {
                let Some((value, bytes)) = make(entry.key())? else { return Ok(None) };
                self.bytes += bytes;
                Ok(Some(&entry.insert(Entry { value, bytes, used: frame }).value))
            }
        }
    }

    pub fn end_frame(&mut self) {
        let frame = self.frame;
        let over_budget = self.bytes > self.budget;
        let sweep_idle = self.max_idle != u64::MAX
            && !self.map.is_empty()
            && frame > self.max_idle
            && (over_budget
                || self.max_idle < IDLE_SWEEP_INTERVAL
                || (frame & (IDLE_SWEEP_INTERVAL - 1)) == 0);
        if sweep_idle {
            let max_idle = self.max_idle;
            let mut freed = 0;
            self.map.retain(|_, e| {
                let keep = frame - e.used <= max_idle;
                if !keep {
                    freed += e.bytes;
                }
                keep
            });
            self.bytes -= freed;
        }
        if self.bytes > self.budget {
            let mut old: Vec<(u64, K)> =
                self.map.iter().filter(|(_, e)| e.used < frame).map(|(k, e)| (e.used, k.clone())).collect();
            old.sort_unstable_by_key(|(used, _)| *used);
            for (_, k) in old {
                if self.bytes <= self.budget {
                    break;
                }
                if let Some(e) = self.map.remove(&k) {
                    self.bytes -= e.bytes;
                }
            }
        }
        self.frame += 1;
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn set_budget(&mut self, budget: usize) {
        self.budget = budget;
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.bytes = 0;
    }
}

/// A cached glyph or icon mask.
#[derive(Clone, Debug)]
pub enum Mask {
    /// A monochrome mask (glyphs, SVG icons).
    Alpha(Arc<AlphaMask>),
    /// A colour mask (emoji).
    Color(Arc<ColorMask>),
}

impl Mask {
    /// The bytes the mask holds.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Alpha(m) => m.data.len(),
            Self::Color(m) => m.data.len(),
        }
    }

    /// The alpha mask, if this is one.
    pub fn alpha(&self) -> Option<&Arc<AlphaMask>> {
        match self {
            Self::Alpha(m) => Some(m),
            Self::Color(_) => None,
        }
    }

    /// The colour mask, if this is one.
    pub fn color(&self) -> Option<&Arc<ColorMask>> {
        match self {
            Self::Color(m) => Some(m),
            Self::Alpha(_) => None,
        }
    }

    /// Consumes this mask and returns the alpha mask, if it is one.
    pub fn into_alpha(self) -> Option<Arc<AlphaMask>> {
        match self {
            Self::Alpha(m) => Some(m),
            Self::Color(_) => None,
        }
    }

    /// Consumes this mask and returns the colour mask, if it is one.
    pub fn into_color(self) -> Option<Arc<ColorMask>> {
        match self {
            Self::Color(m) => Some(m),
            Self::Alpha(_) => None,
        }
    }
}

/// A value stored in a [`MaskCache`] whose pixel memory can be accounted against the byte budget.
pub trait CachedMask: Clone {
    /// Bytes held by this value's pixel data (excluding map entry bookkeeping).
    fn byte_size(&self) -> usize;
}

impl CachedMask for Mask {
    fn byte_size(&self) -> usize {
        Mask::byte_size(self)
    }
}

/// A cached glyph entry in `Window::glyph_masks` (raster bounds paired with its mask, or `Empty`).
#[derive(Clone, Debug)]
pub enum GlyphMask {
    /// A glyph whose raster bounds are empty (nothing to draw).
    Empty,
    /// A rasterized glyph with its raster bounds relative to the floored baseline origin.
    Present {
        /// Device-pixel raster bounds relative to the glyph's floored baseline origin.
        raster_bounds: Bounds<DevicePixels>,
        /// The rasterized alpha or colour mask.
        mask: Mask,
    },
}

impl CachedMask for GlyphMask {
    fn byte_size(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Present { mask, .. } => mask.byte_size(),
        }
    }
}

impl From<Arc<AlphaMask>> for Mask {
    fn from(m: Arc<AlphaMask>) -> Self {
        Self::Alpha(m)
    }
}

impl From<Arc<ColorMask>> for Mask {
    fn from(m: Arc<ColorMask>) -> Self {
        Self::Color(m)
    }
}

/// The window's byte-bounded cache of glyph and SVG icon masks.
pub struct MaskCache<K, V = Mask> {
    inner: ByteCache<K, V>,
}

impl<K: Hash + Eq + Clone, V: CachedMask> MaskCache<K, V> {
    /// The default budget: 32 MB of masks.
    pub const DEFAULT_BUDGET: usize = 32 << 20;
    /// The default idle limit: about a minute at 60 Hz.
    pub const DEFAULT_MAX_IDLE_FRAMES: u64 = 3600;

    /// A cache with the default budget and idle limit.
    pub fn new() -> Self {
        Self::with_budget(Self::DEFAULT_BUDGET, Self::DEFAULT_MAX_IDLE_FRAMES)
    }

    /// A cache holding about `budget_bytes` of masks, dropping masks idle for `max_idle_frames`.
    pub fn with_budget(budget_bytes: usize, max_idle_frames: u64) -> Self {
        Self { inner: ByteCache::new(budget_bytes, max_idle_frames) }
    }

    /// The mask for `key`; on a miss `make` renders it (`Ok(None)` is not cached).
    pub fn get_or_insert_with(
        &mut self,
        key: &K,
        make: impl FnOnce() -> Result<Option<V>>,
    ) -> Result<Option<V>> {
        self.get_or_insert_with_by(key, || key.clone(), make)
    }

    /// Like [`Self::get_or_insert_with`], looking up by a borrowed key `Q`.
    pub fn get_or_insert_with_by<Q: Hash + Eq + ?Sized>(
        &mut self,
        key: &Q,
        make_key: impl FnOnce() -> K,
        make: impl FnOnce() -> Result<Option<V>>,
    ) -> Result<Option<V>>
    where
        K: Borrow<Q>,
    {
        if let Some(m) = self.inner.get_by(key) {
            return Ok(Some(m));
        }
        let Some(mask) = make()? else { return Ok(None) };
        let bytes = mask.byte_size() + std::mem::size_of::<K>() + 64;
        self.inner.insert(make_key(), mask.clone(), bytes);
        Ok(Some(mask))
    }

    pub(crate) fn get_or_insert_with_ref(
        &mut self,
        key: K,
        make: impl FnOnce(&K) -> Result<Option<V>>,
    ) -> Result<Option<&V>> {
        self.inner.get_or_try_insert_ref(key, |key| {
            let Some(mask) = make(key)? else { return Ok(None) };
            let bytes = mask.byte_size() + std::mem::size_of::<K>() + 64;
            Ok(Some((mask, bytes)))
        })
    }

    /// Starts a frame (no-op kept for symmetry with `end_frame`).
    pub fn begin_frame(&mut self) {}

    /// Ends a frame and evicts.
    pub fn end_frame(&mut self) {
        self.inner.end_frame();
    }

    /// Bytes held (masks plus bookkeeping).
    pub fn bytes(&self) -> usize {
        self.inner.bytes()
    }

    /// How many masks are cached.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }

    /// Drops every mask.
    pub fn clear(&mut self) {
        self.inner.clear();
    }
}

impl<K: Hash + Eq + Clone, V: CachedMask> Default for MaskCache<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

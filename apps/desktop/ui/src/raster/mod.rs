//! The CPU tile renderer (`ui/DESIGN.md`, Renderer contract): turns a `Scene` into pixels in a
//! `Framebuffer`, touching only the 64x64 tiles whose content changed. Includes `FrameMut`/`Target`
//! tile slices and `debug` PNG helpers.

mod blend;
mod cache;
mod gradient;
mod image;
mod items;
pub(crate) mod path;
mod prep;
mod quad;
pub(crate) mod sprite;
mod tiles;

pub use cache::{CachedMask, GlyphMask, Mask, MaskCache};
pub use tiles::TILE as TILE_SIZE;

use crate::{Bounds, DevicePixels, Framebuffer, GlyphBlend, Primitive, Scene};
use items::{IRect, Item, finish, mix, mix_f4};
use prep::{Caches, GlyphTables, Prep, Prepared, Use};
use quad::QuadPrep;
use std::{
    marker::PhantomData,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tiles::{Pool, Tiles, for_each};

/// PNG files of framebuffers, for tests and tools.
pub mod debug {
    use crate::Framebuffer;
    use anyhow::{Context, Result};
    use std::path::Path;

    /// Writes `frame` as an RGB PNG.
    pub fn write_png(frame: &Framebuffer, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut bytes = Vec::with_capacity(frame.pixels.len() * 3);
        for &p in &frame.pixels {
            bytes.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
        }
        let img =
            ::image::RgbImage::from_raw(frame.width, frame.height, bytes).context("framebuffer size")?;
        img.save_with_format(path, ::image::ImageFormat::Png)
            .with_context(|| format!("write {}", path.display()))
    }

    /// Reads a PNG (any colour type) into a framebuffer; alpha is dropped.
    pub fn read_png(path: impl AsRef<Path>) -> Result<Framebuffer> {
        let path = path.as_ref();
        let img = ::image::open(path).with_context(|| format!("read {}", path.display()))?.to_rgb8();
        let (width, height) = img.dimensions();
        let pixels = img.pixels().map(|p| (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32).collect();
        Ok(Framebuffer { width, height, pixels })
    }
}

/// The framebuffer's pixels as a raw base pointer, shared by threads drawing disjoint tiles.
#[derive(Clone, Copy)]
pub(crate) struct FrameMut {
    base: *mut u32,
    stride: usize,
    len: usize,
}

// SAFETY: `FrameMut` is only turned into `Target`s for disjoint tile rectangles (`Renderer::render`
// hands each dirty tile to exactly one thread), so no two threads touch the same pixel.
unsafe impl Send for FrameMut {}
// SAFETY: as above; every write goes to a tile owned by one thread alone.
unsafe impl Sync for FrameMut {}

impl FrameMut {
    pub fn new(pixels: &mut [u32], width: u32) -> Self {
        Self { base: pixels.as_mut_ptr(), stride: width as usize, len: pixels.len() }
    }

    /// Creates a `Target` for `rect`.
    ///
    /// # Safety
    /// No other live `Target` overlaps `rect`.
    pub unsafe fn target(&self, rect: IRect) -> Target<'_> {
        assert!(
            rect.x0 >= 0
                && rect.y0 >= 0
                && rect.x1 as usize <= self.stride
                && (rect.y1.max(0) as usize).saturating_mul(self.stride) <= self.len,
            "tile {rect:?} outside the frame"
        );
        Target { frame: *self, rect, _owner: PhantomData }
    }
}

/// One tile's pixels.
pub(crate) struct Target<'a> {
    frame: FrameMut,
    pub rect: IRect,
    _owner: PhantomData<&'a mut [u32]>,
}

impl Target<'_> {
    /// Pixels `x0..x1` of row `y`, which must lie inside `rect`.
    #[inline(always)]
    pub fn row(&mut self, y: i32, x0: i32, x1: i32) -> &mut [u32] {
        assert!(
            y >= self.rect.y0 && y < self.rect.y1 && x0 >= self.rect.x0 && x1 <= self.rect.x1 && x0 <= x1,
            "row {y} [{x0}, {x1}) outside tile {:?}",
            self.rect
        );
        let start = y as usize * self.frame.stride + x0 as usize;
        // SAFETY: the span lies inside `rect` (checked above), inside the frame, and owned by `self`.
        unsafe { std::slice::from_raw_parts_mut(self.frame.base.add(start), (x1 - x0) as usize) }
    }

    /// Fills the whole tile with `pixel`.
    pub fn fill(&mut self, pixel: u32) {
        let r = self.rect;
        for y in r.y0..r.y1 {
            self.row(y, r.x0, r.x1).fill(pixel);
        }
    }
}

const INLINE_TILES: usize = 8;
const PARALLEL_FRONT: usize = 6000;
const LAZY: u32 = u32::MAX;
const GLYPH: u32 = 1 << 31;
const QUAD: u32 = 1 << 30;

/// What the last `render` did, for benches and diagnostics.
#[derive(Clone, Debug, Default)]
pub struct RenderStats {
    /// Primitives in the scene.
    pub items: usize,
    /// Tiles in the frame.
    pub tiles: usize,
    /// Tiles redrawn.
    pub dirty_tiles: usize,
    /// Resolving, binning and hashing.
    pub bin_hash: Duration,
    /// Of `bin_hash`: resolving the primitives.
    pub resolve: Duration,
    /// Of `bin_hash`: binning them into tiles.
    pub bin: Duration,
    /// Preparing the items the dirty tiles draw (cached masks and tables).
    pub prepare: Duration,
    /// Drawing the dirty tiles.
    pub raster: Duration,
    /// Threads that drew (1: the calling thread alone).
    pub threads_used: usize,
}

/// The tile renderer. One per window: keeps last frame's tile hashes, caches, and thread pool.
pub struct Renderer {
    tiles: Tiles,
    items: Vec<Item>,
    last_salt: Option<u64>,
    slot: Vec<u32>,
    mark: Vec<u32>,
    stamp: u32,
    preps: Vec<Prep>,
    quads: Vec<OnceLock<QuadPrep>>,
    glyphs: GlyphTables,
    dirty: Vec<u32>,
    caches: Caches,
    pool: Option<Pool>,
    threads: usize,
    stats: RenderStats,
}

impl Default for Renderer {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderer {
    /// A renderer drawing with up to `min(8, available_parallelism)` threads.
    pub fn new() -> Self {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self::with_threads(n.min(8))
    }

    /// A renderer drawing with up to `threads` threads (1: always on the calling thread).
    pub fn with_threads(threads: usize) -> Self {
        Self {
            tiles: Tiles::default(),
            items: Vec::new(),
            last_salt: None,
            slot: Vec::new(),
            mark: Vec::new(),
            stamp: 0,
            preps: Vec::new(),
            quads: Vec::new(),
            glyphs: GlyphTables::default(),
            dirty: Vec::new(),
            caches: Caches::new(),
            pool: None,
            threads: threads.max(1),
            stats: RenderStats::default(),
        }
    }

    /// The most threads a frame uses.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// What the last frame did.
    pub fn stats(&self) -> &RenderStats {
        &self.stats
    }

    /// Bytes held by the renderer's caches.
    pub fn cache_bytes(&self) -> usize {
        self.caches.bytes()
    }

    /// Bounds the renderer's caches to about `bytes` in all.
    pub fn set_cache_budget(&mut self, bytes: usize) {
        self.caches.set_budget(bytes);
    }

    /// The next frame repaints everything (after a resize, or when `frame` is a new buffer).
    pub fn invalidate(&mut self) {
        self.tiles.invalidate();
        self.last_salt = None;
    }

    fn ensure_pool(&mut self) {
        if self.threads > 1 && self.pool.is_none() {
            self.pool = Some(Pool::new(self.threads - 1));
        }
    }

    /// Makes `frame` show `scene`. Returns the rectangles that changed (device px, tile-aligned, merged).
    pub fn render(
        &mut self,
        scene: &Scene,
        glyph: GlyphBlend,
        frame: &mut Framebuffer,
    ) -> Vec<Bounds<DevicePixels>> {
        self.render_frame(scene, glyph, frame, false)
    }

    /// Only the window can guarantee that the last presented scene changed solely by re-fading
    /// its opacity groups. Arbitrary scenes passed to `render` always take the full path.
    pub(crate) fn render_frame(
        &mut self,
        scene: &Scene,
        glyph: GlyphBlend,
        frame: &mut Framebuffer,
        opacity_only: bool,
    ) -> Vec<Bounds<DevicePixels>> {
        let t0 = Instant::now();
        assert_eq!(frame.pixels.len(), frame.width as usize * frame.height as usize, "framebuffer size");
        let oversize = frame.width > tiles::MAX_SIDE || frame.height > tiles::MAX_SIDE;
        let resized = oversize || self.tiles.resize(frame.width, frame.height);
        let previous = self.last_salt.take();
        if oversize || self.tiles.len() == 0 {
            self.tiles.invalidate();
            self.dirty.clear();
            self.stats = RenderStats::default();
            return Vec::new();
        }
        let frame_rect = IRect::new(0, 0, frame.width as i32, frame.height as i32);
        let prims = &scene.primitives;
        let n = prims.len();

        let salt = blend_salt(&glyph);
        let (ta, tb);
        if opacity_only
            && !resized
            && previous == Some(salt)
            && self.items.len() == n
            && let Some(region) = self.update_opacity(scene, frame_rect)
        {
            ta = Instant::now();
            tb = ta;
            self.tiles.diff_region(&self.items, salt, &mut self.dirty, region);
        } else {
            let parts = if n >= PARALLEL_FRONT { self.threads } else { 1 };
            let mut items = std::mem::take(&mut self.items);
            items.resize(n, Item::default());
            if parts > 1 {
                self.ensure_pool();
            }
            let pool = if parts > 1 { self.pool.as_ref() } else { None };
            if let Some(pool) = pool {
                let chunk = n.div_ceil(parts).max(1);
                let tasks: Vec<_> = prims.chunks(chunk).zip(items.chunks_mut(chunk)).collect();
                for_each(Some(pool), tasks, &|(p, it): (&[Primitive], &mut [Item])| {
                    items::resolve(p, frame_rect, it)
                });
            } else {
                items::resolve(prims, frame_rect, &mut items);
            }
            ta = Instant::now();
            self.tiles.bin(&items, parts, pool);
            tb = Instant::now();
            self.tiles.diff(&items, salt, &mut self.dirty, parts, pool);
            self.items = items;
        }
        let t1 = Instant::now();

        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        if self.mark.len() < n {
            self.mark.resize(n, 0);
            self.slot.resize(n, 0);
        }
        self.preps.clear();
        self.quads.clear();
        self.glyphs.clear();
        let mut jobs: Vec<(usize, prep::Job)> = Vec::new();
        let mut prepare_item = |i: usize| {
            if self.mark[i] == self.stamp {
                return;
            }
            self.mark[i] = self.stamp;
            self.slot[i] =
                match prep::prepare(&prims[i], &mut self.caches, &mut self.glyphs, &glyph, frame_rect) {
                    Prepared::Lazy => LAZY,
                    Prepared::Glyph(g) => GLYPH | g,
                    Prepared::Quad => {
                        self.quads.push(OnceLock::new());
                        QUAD | (self.quads.len() as u32 - 1)
                    }
                    Prepared::Item(p) => {
                        self.preps.push(p);
                        self.preps.len() as u32 - 1
                    }
                    Prepared::Pending(job) => {
                        jobs.push((i, job));
                        LAZY
                    }
                };
        };
        if self.dirty.len() == self.tiles.len() {
            for (i, item) in self.items.iter().enumerate() {
                if !item.rect.is_empty() {
                    prepare_item(i);
                }
            }
        } else {
            for &t in &self.dirty {
                for &i in self.tiles.entries(t as usize).0 {
                    prepare_item(i as usize);
                }
            }
        }
        if !jobs.is_empty() {
            let mut made: Vec<Option<prep::Made>> = (0..jobs.len()).map(|_| None).collect();
            let large_threshold = if jobs.len() == 1 { 65_536 } else { 262_144 };
            let has_large = jobs.iter().any(|(_, j)| j.parallel_image_pixels() >= large_threshold);
            let need_pool = self.threads > 1 && (has_large || jobs.len() > 1);
            if need_pool {
                self.ensure_pool();
            }
            let pool = if need_pool { self.pool.as_ref() } else { None };
            let mut small = Vec::new();
            for (out, (_, job)) in made.iter_mut().zip(&jobs) {
                if job.parallel_image_pixels() >= large_threshold {
                    *out = Some(job.run_with_pool(pool));
                } else {
                    small.push((out, job));
                }
            }
            if !small.is_empty() {
                for_each(if small.len() > 1 { pool } else { None }, small, &|(out, job)| {
                    *out = Some(job.run());
                });
            }
            for ((i, job), m) in jobs.drain(..).zip(made) {
                let p = job.finish(m.expect("every job ran"), &prims[i], &mut self.caches);
                self.preps.push(p);
                self.slot[i] = self.preps.len() as u32 - 1;
            }
        }
        let t2 = Instant::now();

        let fm = FrameMut::new(&mut frame.pixels, frame.width);
        let inline = self.dirty.len() <= INLINE_TILES || self.threads == 1;
        if !inline {
            self.ensure_pool();
        }
        let pool = if inline { None } else { self.pool.as_ref() };
        let threads_used = pool.map_or(1, Pool::threads);
        let ctx = TileCtx {
            tiles: &self.tiles,
            items: &self.items,
            slot: &self.slot,
            preps: &self.preps,
            quads: &self.quads,
            glyphs: &self.glyphs.tables,
            prims,
        };
        match pool {
            None => {
                for &t in &self.dirty {
                    ctx.draw_tile(t as usize, &fm);
                }
            }
            Some(pool) => {
                let next = AtomicUsize::new(0);
                let dirty = &self.dirty;
                pool.run(&|| {
                    while let Some(&t) = dirty.get(next.fetch_add(1, Ordering::Relaxed)) {
                        ctx.draw_tile(t as usize, &fm);
                    }
                });
            }
        }
        let t3 = Instant::now();

        self.caches.end_frame();
        self.stats = RenderStats {
            items: n,
            tiles: self.tiles.len(),
            dirty_tiles: self.dirty.len(),
            bin_hash: t1 - t0,
            resolve: ta - t0,
            bin: tb - ta,
            prepare: t2 - t1,
            raster: t3 - t2,
            threads_used,
        };
        self.last_salt = Some(salt);
        self.tiles.damage(&self.dirty)
    }

    /// Re-resolve only the faded spans and bound the tiles to check. Binning depends solely on
    /// the tile ranges in painter order. Crossing zero alpha can remove or restore an item, in
    /// which case the caller resolves and bins the entire scene again.
    fn update_opacity(&mut self, scene: &Scene, frame: IRect) -> Option<IRect> {
        let mut region = IRect::new(i32::MAX, i32::MAX, 0, 0);
        for span in &scene.group_spans {
            for i in span.start as usize..span.end as usize {
                let item = &mut self.items[i];
                let old = item.tiles;
                items::resolve(std::slice::from_ref(&scene.primitives[i]), frame, std::slice::from_mut(item));
                if old != item.tiles {
                    return None;
                }
                if !item.rect.is_empty() {
                    let [x0, y0, x1, y1] = item.tiles.map(i32::from);
                    region.x0 = region.x0.min(x0);
                    region.y0 = region.y0.min(y0);
                    region.x1 = region.x1.max(x1);
                    region.y1 = region.y1.max(y1);
                }
            }
        }
        Some(region)
    }
}

struct TileCtx<'a> {
    tiles: &'a Tiles,
    items: &'a [Item],
    slot: &'a [u32],
    preps: &'a [Prep],
    quads: &'a [OnceLock<QuadPrep>],
    glyphs: &'a [(std::sync::Arc<sprite::AlphaLut>, blend::Tint)],
    prims: &'a [Primitive],
}

impl TileCtx<'_> {
    fn draw_tile(&self, t: usize, fm: &FrameMut) {
        let rect = self.tiles.rect(t);
        // SAFETY: `rect` is inside the frame and handed to one thread only.
        let mut target = unsafe { fm.target(rect) };
        let (entries, occluded) = self.tiles.entries(t);
        if !occluded {
            target.fill(0);
        }
        let mut covers: [(usize, IRect); 8] = [(0, IRect::EMPTY); 8];
        let mut nc = 0;
        for (k, &i) in entries.iter().enumerate().skip(1) {
            let c = self.items[i as usize].opaque.intersect(&rect);
            if !c.is_empty() && nc < covers.len() {
                covers[nc] = (k, c);
                nc += 1;
            }
        }
        for (k, &i) in entries.iter().enumerate() {
            let i = i as usize;
            let mut r = self.items[i].rect.intersect(&rect);
            for (ck, c) in &covers[..nc] {
                if *ck > k {
                    r = cut(r, c);
                }
            }
            if r.is_empty() {
                continue;
            }
            let used = match self.slot[i] {
                LAZY => Use::Lazy,
                s if s & GLYPH != 0 => Use::Glyph(&self.glyphs[(s & !GLYPH) as usize]),
                s if s & QUAD != 0 => Use::Quad(&self.quads[(s & !QUAD) as usize]),
                s => Use::Prep(&self.preps[s as usize]),
            };
            prep::draw(&mut target, &self.prims[i], used, r);
        }
    }
}

fn cut(mut r: IRect, c: &IRect) -> IRect {
    let trim = |lo: &mut i32, hi: &mut i32, clo: i32, chi: i32| {
        if clo <= *lo {
            *lo = (*lo).max(chi);
        }
        if chi >= *hi {
            *hi = (*hi).min(clo);
        }
    };
    if c.x0 <= r.x0 && c.x1 >= r.x1 {
        trim(&mut r.y0, &mut r.y1, c.y0, c.y1);
    }
    if c.y0 <= r.y0 && c.y1 >= r.y1 {
        trim(&mut r.x0, &mut r.x1, c.x0, c.x1);
    }
    r
}

fn blend_salt(b: &GlyphBlend) -> u64 {
    let g = b.gamma_ratios;
    let h = mix_f4(mix(0x7a11, b.apply as u64), g[0], g[1], g[2], g[3]);
    finish(mix(h, b.grayscale_enhanced_contrast.to_bits() as u64))
}

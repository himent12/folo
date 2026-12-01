// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system.rs
//! `TextSystem`: the app-wide text front (font ids with GPUI's fallback stack, cached metrics and raster
//! bounds, the line wrapper pool) over a `PlatformTextSystem`.
//!
//! Adding fonts clears cached font resolutions and increments `font_generation` so caches and pooled
//! wrappers never reuse stale resolutions/fallbacks while keeping existing `FontId`s valid.

use super::fx_hash::FxHashMap;
use super::types::{AsFontKeyRef, FontKeyRef};
use crate::{
    Bounds, DevicePixels, Font, FontId, FontMetrics, GlyphBlend, GlyphId, LineWrapper, Pixels,
    PlatformTextSystem, RenderGlyphParams, Size, font, px,
};
use anyhow::{Context as _, Result, anyhow};
use parking_lot::{Mutex, RwLock};
use smallvec::{SmallVec, smallvec};
use std::borrow::Cow;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

macro_rules! metric_forwarders {
    ($(#[doc = $doc:literal] $name:ident),* $(,)?) => {
        $(
            #[doc = $doc]
            pub fn $name(&self, font_id: FontId, font_size: Pixels) -> Pixels {
                self.read_metrics(font_id, |m| m.$name(font_size))
            }
        )*
    };
}

macro_rules! char_metric_forwarders {
    ($(#[doc = $doc:literal] $name:ident => $method:ident($ch:literal).$($field:ident).+),* $(,)?) => {
        $(
            #[doc = $doc]
            pub fn $name(&self, font_id: FontId, font_size: Pixels) -> Result<Pixels> {
                Ok(self.$method(font_id, font_size, $ch)?.$($field).+)
            }
        )*
    };
}

/// The app-wide text system: resolves fonts, caches metrics and glyph raster bounds, and pools line
/// wrappers. Each window adds a line layout cache on top (`WindowTextSystem`).
pub struct TextSystem {
    pub(crate) platform_text_system: Arc<dyn PlatformTextSystem>,
    font_ids_by_font: RwLock<FxHashMap<Font, Result<FontId>>>,
    font_metrics: RwLock<FxHashMap<FontId, FontMetrics>>,
    raster_bounds: RwLock<FxHashMap<RenderGlyphParams, Bounds<DevicePixels>>>,
    wrapper_pool: Mutex<FxHashMap<(FontId, Pixels), Vec<LineWrapper>>>,
    fallback_font_stack: SmallVec<[Font; 2]>,
    glyph_blend: OnceLock<GlyphBlend>,
    font_generation: AtomicU64,
}

impl TextSystem {
    /// A text system over `platform_text_system`, with GPUI's fallback font stack.
    pub fn new(platform_text_system: Arc<dyn PlatformTextSystem>) -> Self {
        TextSystem {
            platform_text_system,
            font_metrics: RwLock::default(),
            raster_bounds: RwLock::default(),
            font_ids_by_font: RwLock::default(),
            wrapper_pool: Mutex::default(),
            // GPUI's stack, in GPUI's order.
            fallback_font_stack: smallvec![
                font(".ZedMono"),
                font(".ZedSans"),
                font("Helvetica"),
                font("Segoe UI"),
                font("Ubuntu"),
                font("Adwaita Sans"),
                font("Cantarell"),
                font("Noto Sans"),
                font("DejaVu Sans"),
                font("Arial"),
            ],
            glyph_blend: OnceLock::new(),
            font_generation: AtomicU64::new(0),
        }
    }

    /// All font family names: the backend's, the fallback stack's and ".SystemUIFont", sorted.
    pub fn all_font_names(&self) -> Vec<String> {
        let mut names = self.platform_text_system.all_font_names();
        names.extend(self.fallback_font_stack.iter().map(|f| f.family.to_string()));
        names.push(".SystemUIFont".to_string());
        names.sort();
        names.dedup();
        names
    }

    /// Adds font files (the app's bundled fonts). Families are resolved again from now on, and the font
    /// generation moves on; font ids already handed out stay valid.
    pub fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.platform_text_system.add_fonts(fonts)?;
        // Take wrapper_pool before font_ids (matching `line_wrapper_for_key`) so stale results cannot publish.
        let mut wrapper_pool = self.wrapper_pool.lock();
        let mut font_ids = self.font_ids_by_font.write();
        font_ids.clear();
        wrapper_pool.clear();
        self.font_generation.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Moves on each time fonts are added: what was shaped or measured under another generation may
    /// resolve or fall back differently now.
    pub fn font_generation(&self) -> u64 {
        self.font_generation.load(Ordering::Acquire)
    }

    /// The id of `font`, cached (also when the backend fails, as GPUI).
    pub fn font_id(&self, font: &Font) -> Result<FontId> {
        self.font_id_by_key(font.as_key_ref(), || font.clone())
    }

    fn font_id_by_key(&self, key: FontKeyRef<'_>, to_owned: impl FnOnce() -> Font) -> Result<FontId> {
        let clone_res = |r: &Result<FontId>| match r {
            Ok(id) => Ok(*id),
            Err(err) => Err(anyhow!("{err}")),
        };
        if let Some(font_id) = self.font_ids_by_font.read().get(&key as &dyn AsFontKeyRef).map(clone_res) {
            return font_id;
        }
        let generation = self.font_generation();
        let owned = to_owned();
        let font_id = self.platform_text_system.font_id(&owned);
        let mut font_ids = self.font_ids_by_font.write();
        if self.font_generation() == generation {
            font_ids.insert(owned, clone_res(&font_id));
        }
        font_id
    }

    /// The font a font id was resolved from, if any.
    pub fn get_font_for_id(&self, id: FontId) -> Option<Font> {
        self.font_ids_by_font
            .read()
            .iter()
            .find_map(|(font, result)| matches!(result, Ok(font_id) if *font_id == id).then(|| font.clone()))
    }

    /// Resolves `font`, falling back to the default font stack if it fails to load.
    ///
    /// # Panics
    ///
    /// Panics if the font and none of the fallbacks can be resolved (as GPUI).
    pub fn resolve_font(&self, font: &Font) -> FontId {
        self.resolve_font_by_key(font.as_key_ref(), || font.clone())
    }

    pub(crate) fn resolve_font_key(&self, key: FontKeyRef<'_>) -> FontId {
        self.resolve_font_by_key(key, || key.to_owned_font())
    }

    fn resolve_font_by_key(&self, key: FontKeyRef<'_>, to_owned: impl FnOnce() -> Font) -> FontId {
        if let Ok(id) = self.font_id_by_key(key, to_owned) {
            return id;
        }
        for fallback in &self.fallback_font_stack {
            if let Ok(id) = self.font_id(fallback) {
                return id;
            }
        }
        let stack: Vec<&str> = self.fallback_font_stack.iter().map(|f| f.family.as_ref()).collect();
        panic!("failed to resolve font '{}' or any of the fallbacks: {}", key.family, stack.join(", "));
    }

    fn require_glyph(&self, font_id: FontId, ch: char) -> Result<GlyphId> {
        self.platform_text_system
            .glyph_for_char(font_id, ch)
            .with_context(|| format!("glyph not found for character '{ch}'"))
    }

    fn read_metrics<T>(&self, font_id: FontId, read: impl FnOnce(&FontMetrics) -> T) -> T {
        if let Some(metrics) = self.font_metrics.read().get(&font_id) {
            return read(metrics);
        }
        let mut lock = self.font_metrics.write();
        let metrics = lock.entry(font_id).or_insert_with(|| self.platform_text_system.font_metrics(font_id));
        read(metrics)
    }

    /// The font's bounding box (every glyph superimposed) at `font_size`.
    pub fn bounding_box(&self, font_id: FontId, font_size: Pixels) -> Bounds<Pixels> {
        self.read_metrics(font_id, |m| m.bounding_box(font_size))
    }
    /// Font units per em.
    pub fn units_per_em(&self, font_id: FontId) -> u32 {
        self.read_metrics(font_id, |m| m.units_per_em)
    }
    /// The typographic bounds of `character` in the font at `font_size`.
    pub fn typographic_bounds(&self, font_id: FontId, font_size: Pixels, ch: char) -> Result<Bounds<Pixels>> {
        let bounds =
            self.platform_text_system.typographic_bounds(font_id, self.require_glyph(font_id, ch)?)?;
        Ok(self.read_metrics(font_id, |m| (bounds / m.units_per_em as f32 * font_size.0).map(px)))
    }
    /// The advance of `ch` in the font at `font_size`.
    pub fn advance(&self, font_id: FontId, font_size: Pixels, ch: char) -> Result<Size<Pixels>> {
        let adv = self.platform_text_system.advance(font_id, self.require_glyph(font_id, ch)?)?;
        Ok((adv / self.units_per_em(font_id) as f32) * font_size)
    }
    /// The baseline's distance from the top of a line of `line_height` (GPUI's formula, with its signed descent).
    pub fn baseline_offset(&self, font_id: FontId, font_size: Pixels, line_height: Pixels) -> Pixels {
        self.read_metrics(font_id, |m| {
            let ascent = m.ascent(font_size);
            (line_height - ascent - m.descent(font_size)) / 2. + ascent
        })
    }

    metric_forwarders! {
        /// The height of a capital letter at `font_size`.
        cap_height,
        /// The height of a lowercase x at `font_size`.
        x_height,
        /// The distance from the baseline to the top of the glyphs at `font_size`.
        ascent,
        /// The font's descent at `font_size` (negative: below the baseline, as GPUI).
        descent,
    }

    char_metric_forwarders! {
        /// The width of an em (the typographic width of `m`).
        em_width => typographic_bounds('m').size.width,
        /// The advance of an em (the advance of `m`).
        em_advance => advance('m').width,
        /// The width of a ch (the typographic width of `0`).
        ch_width => typographic_bounds('0').size.width,
        /// The advance of a ch (the advance of `0`).
        ch_advance => advance('0').width,
    }

    /// A line wrapper for `font` at `font_size`, from the pool (it returns to the pool when dropped).
    pub fn line_wrapper(self: &Arc<Self>, font: Font, font_size: Pixels) -> LineWrapperHandle {
        self.line_wrapper_for_key(font.as_key_ref(), font_size)
    }

    pub(crate) fn line_wrapper_for_key(
        self: &Arc<Self>,
        font: FontKeyRef<'_>,
        font_size: Pixels,
    ) -> LineWrapperHandle {
        let mut pool = self.wrapper_pool.lock();
        let font_generation = self.font_generation();
        let font_id = self.resolve_font_key(font);
        let wrapper = pool
            .entry((font_id, font_size))
            .or_default()
            .pop()
            .unwrap_or_else(|| LineWrapper::new(font_id, font_size, self.platform_text_system.clone()));
        LineWrapperHandle { wrapper: Some(wrapper), text_system: self.clone(), font_generation }
    }

    /// The device-pixel bounds of a glyph's raster, relative to its (floored) origin; cached.
    pub fn raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        if let Some(&bounds) = self.raster_bounds.read().get(params) {
            return Ok(bounds);
        }
        let bounds = self.platform_text_system.glyph_raster_bounds(params)?;
        self.raster_bounds.write().insert(params.clone(), bounds);
        Ok(bounds)
    }

    /// Rasterizes a glyph into its raster bounds: an alpha mask, or BGRA premultiplied for an emoji.
    pub fn rasterize_glyph(&self, params: &RenderGlyphParams) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        let bounds = self.raster_bounds(params)?;
        self.platform_text_system.rasterize_glyph(params, bounds)
    }

    /// The contrast / gamma correction the renderer applies to glyph masks (asked once).
    pub fn glyph_blend(&self) -> GlyphBlend {
        *self.glyph_blend.get_or_init(|| self.platform_text_system.glyph_blend())
    }
}

/// A line wrapper borrowed from the text system's pool; it goes back when dropped.
pub struct LineWrapperHandle {
    wrapper: Option<LineWrapper>,
    text_system: Arc<TextSystem>,
    font_generation: u64,
}

impl Drop for LineWrapperHandle {
    fn drop(&mut self) {
        let mut pool = self.text_system.wrapper_pool.lock();
        let wrapper = self.wrapper.take().expect("a handle holds its wrapper until dropped");
        if self.font_generation == self.text_system.font_generation() {
            pool.entry((wrapper.font_id, wrapper.font_size)).or_default().push(wrapper);
        }
    }
}

impl Deref for LineWrapperHandle {
    type Target = LineWrapper;
    fn deref(&self) -> &Self::Target {
        self.wrapper.as_ref().expect("a handle holds its wrapper until dropped")
    }
}

impl DerefMut for LineWrapperHandle {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.wrapper.as_mut().expect("a handle holds its wrapper until dropped")
    }
}

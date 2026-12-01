// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/linux/text_system.rs
//! The cosmic-text `PlatformTextSystem` (Linux, macOS, and Windows tests with feature `portable-text`):
//! bundled fonts first (system fonts loaded lazily on first miss), fixed locale `"en-US"`, CSS Fonts
//! level 3 face matching, shaping, and swash glyph rasterization.

use crate::text::{font_name_with_fallbacks, gamma_ratios};
use crate::{
    Bounds, DevicePixels, Font, FontFeatures, FontId, FontMetrics, FontRun, FontStyle, FontWeight,
    GlyphBlend, GlyphId, LineLayout, Pixels, PlatformTextSystem, RenderGlyphParams, SUBPIXEL_VARIANTS_X,
    ShapedGlyph, ShapedRun, SharedString, Size, point, size,
};
use anyhow::{Context as _, Result, bail};
use cosmic_text::{
    Attrs, AttrsList, CacheKey, CacheKeyFlags, Family, FontFeatures as CosmicFontFeatures, FontSystem,
    LayoutLine, ShapeBuffer, ShapeLine, Shaping, SwashCache, SwashContent, SwashImage, Wrap, fontdb,
};
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const LOCALE: &str = "en-US";
const IMAGE_CACHE_ENTRIES: usize = 256;

/// The correction GPUI's blade renderer (Linux) applies to glyph masks: gamma 1.8 and grayscale
/// enhanced contrast 1.0, fixed across machines.
pub fn portable_glyph_blend() -> GlyphBlend {
    GlyphBlend::new(gamma_ratios(1.8), 1.0)
}

/// The cosmic-text text backend (see the module docs).
pub struct CosmicTextSystem {
    state: Mutex<State>,
    system_font_loads: AtomicUsize,
}

impl CosmicTextSystem {
    /// A text system that knows no fonts yet (add them with `add_fonts`); it does not scan the system.
    pub fn new() -> Self {
        Self { state: Mutex::new(State::new()), system_font_loads: AtomicUsize::new(0) }
    }

    /// How many times system fonts were loaded (0 or 1): 0 until a glyph or family the added fonts lack is needed.
    pub fn system_font_loads(&self) -> usize {
        self.system_font_loads.load(Ordering::Relaxed)
    }

    fn with_state<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        let mut state = self.state.lock();
        let loaded_before = state.system_fonts_loaded;
        let result = f(&mut state);
        if !loaded_before && state.system_fonts_loaded {
            self.system_font_loads.fetch_add(1, Ordering::Relaxed);
        }
        result
    }
}

impl Default for CosmicTextSystem {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! forward_state {
    ($(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty => $target:ident;)*) => {
        $( fn $name(&self $(, $arg: $ty)*) -> $ret { self.with_state(|s| s.$target($($arg),*)) } )*
    };
}

impl PlatformTextSystem for CosmicTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.with_state(|s| s.add_fonts(fonts));
        Ok(())
    }
    fn glyph_blend(&self) -> GlyphBlend {
        portable_glyph_blend()
    }
    forward_state! {
        fn all_font_names(&self) -> Vec<String> => all_font_names;
        fn font_id(&self, descriptor: &Font) -> Result<FontId> => font_id;
        fn font_metrics(&self, font_id: FontId) -> FontMetrics => font_metrics;
        fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> => typographic_bounds;
        fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> => advance;
        fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> => glyph_for_char;
        fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> => raster_bounds;
        fn rasterize_glyph(&self, params: &RenderGlyphParams, raster_bounds: Bounds<DevicePixels>) -> Result<(Size<DevicePixels>, Vec<u8>)> => rasterize_glyph;
        fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout => layout_line;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FontKey {
    family: SharedString,
    features: FontFeatures,
}

struct LoadedFont {
    font: Arc<cosmic_text::Font>,
    features: CosmicFontFeatures,
    is_known_emoji_font: bool,
}

struct State {
    font_system: FontSystem,
    system_fonts_loaded: bool,
    swash: SwashCache,
    scratch: ShapeBuffer,
    loaded_fonts: Vec<LoadedFont>,
    font_ids_by_family: HashMap<FontKey, SmallVec<[FontId; 4]>>,
    images: HashMap<CacheKey, Option<SwashImage>>,
    subpixel_variants_y: u8,
}

impl State {
    fn new() -> Self {
        Self {
            font_system: FontSystem::new_with_locale_and_db(LOCALE.into(), fontdb::Database::new()),
            system_fonts_loaded: false,
            swash: SwashCache::new(),
            scratch: ShapeBuffer::default(),
            loaded_fonts: Vec::new(),
            font_ids_by_family: HashMap::new(),
            images: HashMap::new(),
            subpixel_variants_y: crate::SUBPIXEL_VARIANTS_Y,
        }
    }

    fn load_system_fonts(&mut self) {
        if !std::mem::replace(&mut self.system_fonts_loaded, true) {
            self.font_system.db_mut().load_system_fonts();
        }
    }

    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) {
        let db = self.font_system.db_mut();
        for bytes in fonts {
            let source = match bytes {
                Cow::Borrowed(data) => fontdb::Source::Binary(Arc::new(data)),
                Cow::Owned(data) => fontdb::Source::Binary(Arc::new(data)),
            };
            db.load_font_source(source);
        }
        self.font_ids_by_family.clear();
    }

    fn all_font_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .font_system
            .db()
            .faces()
            .filter_map(|face| face.families.first().map(|f| f.0.clone()))
            .collect();
        names.sort();
        names.dedup();
        names
    }

    fn font_id(&mut self, font: &Font) -> Result<FontId> {
        let key = FontKey { family: font.family.clone(), features: font.features.clone() };
        let candidates = match self.font_ids_by_family.get(&key) {
            Some(ids) => ids.clone(),
            None => {
                let mut ids = self.load_family(&font.family, &font.features)?;
                if ids.is_empty() && !self.system_fonts_loaded {
                    self.load_system_fonts();
                    ids = self.load_family(&font.family, &font.features)?;
                }
                self.font_ids_by_family.insert(key, ids.clone());
                ids
            }
        };
        let properties: SmallVec<[FaceProperties; 4]> = candidates
            .iter()
            .map(|&id| {
                self.font_system.db().face(self.loaded_fonts[id.0].font.id()).map(face_properties).unwrap_or(
                    FaceProperties { weight: FontWeight::NORMAL, style: FontStyle::Normal, stretch: 100. },
                )
            })
            .collect();
        let query = FaceProperties { weight: font.weight, style: font.style, stretch: 100. };
        let index = find_best_match(&properties, &query)
            .context("requested font family contains no font matching the other parameters")?;
        Ok(candidates[index])
    }

    fn load_family(&mut self, name: &str, features: &FontFeatures) -> Result<SmallVec<[FontId; 4]>> {
        let name = font_name_with_fallbacks(name, "IBM Plex Sans");
        let faces: SmallVec<[(fontdb::ID, String, bool); 4]> = self
            .font_system
            .db()
            .faces()
            .filter(|face| face.families.iter().any(|f| f.0 == name))
            .map(|f| (f.id, f.post_script_name.clone(), matches!(f.source, fontdb::Source::Binary(_))))
            .collect();
        let any_bundled = faces.iter().any(|(_, _, bundled)| *bundled);

        let mut ids = SmallVec::new();
        for (face_id, postscript_name, bundled) in faces {
            if any_bundled && !bundled {
                continue;
            }
            let font = self.font_system.get_font(face_id).context("Could not load font")?;
            if font.as_swash().charmap().map('m') == 0
                && !matches!(postscript_name.as_str(), "SegoeFluentIcons" | "Segoe Fluent Icons")
            {
                self.font_system.db_mut().remove_face(font.id());
                continue;
            }
            let id = FontId(self.loaded_fonts.len());
            ids.push(id);
            self.loaded_fonts.push(LoadedFont {
                font,
                features: cosmic_features(features)?,
                is_known_emoji_font: is_known_emoji_font(&postscript_name),
            });
        }
        Ok(ids)
    }

    fn font_id_for_cosmic_id(&mut self, id: fontdb::ID) -> FontId {
        if let Some(index) = self.loaded_fonts.iter().position(|loaded| loaded.font.id() == id) {
            return FontId(index);
        }
        let font = self.font_system.get_font(id).expect("cosmic-text shaped with a face it cannot load");
        let ps = self.font_system.db().face(id).map(|f| f.post_script_name.clone()).unwrap_or_default();
        let font_id = FontId(self.loaded_fonts.len());
        self.loaded_fonts.push(LoadedFont {
            font,
            features: CosmicFontFeatures::new(),
            is_known_emoji_font: is_known_emoji_font(&ps),
        });
        font_id
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let m = self.loaded_fonts[font_id.0].font.as_swash().metrics(&[]);
        FontMetrics {
            units_per_em: m.units_per_em as u32,
            ascent: m.ascent,
            descent: -m.descent,
            line_gap: m.leading,
            underline_position: m.underline_offset,
            underline_thickness: m.stroke_size,
            cap_height: m.cap_height,
            x_height: m.x_height,
            bounding_box: Bounds { origin: point(0., 0.), size: size(m.max_width, m.ascent + m.descent) },
        }
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        Ok(Bounds { origin: point(0., 0.), size: self.advance(font_id, glyph_id)? })
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        let m = self.loaded_fonts[font_id.0].font.as_swash().glyph_metrics(&[]);
        let g = glyph_id.0 as u16;
        Ok(size(m.advance_width(g), m.advance_height(g)))
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        let g = self.loaded_fonts[font_id.0].font.as_swash().charmap().map(ch);
        (g != 0).then_some(GlyphId(g.into()))
    }

    fn layout_line(&mut self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        let mut line = self.shape(text, font_size, font_runs);
        if !self.system_fonts_loaded && has_missing_glyphs(text, line.as_ref()) {
            self.load_system_fonts();
            line = self.shape(text, font_size, font_runs);
        }
        let Some(line) = line else {
            return LineLayout { font_size, len: text.len(), ..Default::default() };
        };

        let mut runs: Vec<ShapedRun> = Vec::new();
        for glyph in &line.glyphs {
            let mut font_id = FontId(glyph.metadata);
            if self.loaded_fonts[font_id.0].font.id() != glyph.font_id {
                font_id = self.font_id_for_cosmic_id(glyph.font_id);
            }
            let is_emoji = self.loaded_fonts[font_id.0].is_known_emoji_font;
            if glyph.glyph_id == 3 && is_emoji {
                continue;
            }
            let shaped = ShapedGlyph {
                id: GlyphId(glyph.glyph_id as u32),
                position: point(glyph.x.into(), glyph.y.into()),
                index: glyph.start,
                is_emoji,
            };
            match runs.last_mut().filter(|r| r.font_id == font_id) {
                Some(run) => run.glyphs.push(shaped),
                None => runs.push(ShapedRun { font_id, glyphs: vec![shaped] }),
            }
        }
        LineLayout {
            font_size,
            width: line.w.into(),
            ascent: line.max_ascent.into(),
            descent: line.max_descent.into(),
            runs,
            len: text.len(),
        }
    }

    fn shape(&mut self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> Option<LayoutLine> {
        let attrs = self.attrs_list(font_runs, 0);
        let shaped = ShapeLine::new(&mut self.font_system, text, &attrs, Shaping::Advanced, 4);
        let has_para_sep =
            text.chars().any(|c| matches!(c, '\r' | '\u{001C}'..='\u{001E}' | '\u{0085}' | '\u{2029}'));
        if !shaped.rtl || has_para_sep {
            return self.layout_one(&shaped, font_size);
        }
        let lrm_len = '\u{200E}'.len_utf8();
        let mut prefixed = String::with_capacity(lrm_len + text.len());
        prefixed.push('\u{200E}');
        prefixed.push_str(text);
        let ltr_attrs = self.attrs_list(font_runs, lrm_len);
        let shaped = ShapeLine::new(&mut self.font_system, &prefixed, &ltr_attrs, Shaping::Advanced, 4);
        let mut line = self.layout_one(&shaped, font_size)?;
        let mut dropped_w = 0.0f32;
        line.glyphs.retain_mut(|g| {
            if g.end <= lrm_len {
                dropped_w += g.w;
                false
            } else {
                g.start = g.start.saturating_sub(lrm_len);
                g.end -= lrm_len;
                g.x = (g.x - dropped_w).max(0.0);
                true
            }
        });
        line.w = (line.w - dropped_w).max(0.0);
        Some(line)
    }

    fn layout_one(&mut self, shaped: &ShapeLine, font_size: Pixels) -> Option<LayoutLine> {
        let mut lines = Vec::with_capacity(1);
        shaped.layout_to_buffer(&mut self.scratch, font_size.0, None, Wrap::None, None, &mut lines, None);
        lines.into_iter().next()
    }

    fn attrs_list(&self, font_runs: &[FontRun], leading_prefix_len: usize) -> AttrsList {
        let mut attrs_list = AttrsList::new(&Attrs::new());
        let mut offset = 0;
        for (i, run) in font_runs.iter().enumerate() {
            let loaded = &self.loaded_fonts[run.font_id.0];
            let face =
                self.font_system.db().face(loaded.font.id()).expect("a loaded face is in the database");
            let len = if i == 0 { run.len + leading_prefix_len } else { run.len };
            attrs_list.add_span(
                offset..(offset + len),
                &Attrs::new()
                    .metadata(run.font_id.0)
                    .family(Family::Name(&face.families.first().expect("a face has a family").0))
                    .stretch(face.stretch)
                    .style(face.style)
                    .weight(face.weight)
                    .font_features(loaded.features.clone()),
            );
            offset += len;
        }
        attrs_list
    }

    fn cache_key(&self, params: &RenderGlyphParams) -> (CacheKey, i32) {
        let font = &self.loaded_fonts[params.font_id.0].font;
        let shift_x = params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32 / params.scale_factor;
        let shift_y = params.subpixel_variant.y as f32 / self.subpixel_variants_y.max(1) as f32;
        let (key, _, y) = CacheKey::new(
            font.id(),
            params.glyph_id.0 as u16,
            (params.font_size * params.scale_factor).into(),
            (shift_x, -shift_y),
            CacheKeyFlags::empty(),
        );
        (key, -y)
    }

    fn image(&mut self, params: &RenderGlyphParams) -> Result<&SwashImage> {
        let key = self.cache_key(params).0;
        if self.images.len() >= IMAGE_CACHE_ENTRIES && !self.images.contains_key(&key) {
            self.images.clear();
        }
        let img = self
            .images
            .entry(key)
            .or_insert_with(|| self.swash.get_image_uncached(&mut self.font_system, key));
        img.as_ref().with_context(|| format!("no image for {params:?}"))
    }

    fn raster_bounds(&mut self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let dy = self.cache_key(params).1;
        let p = self.image(params)?.placement;
        Ok(Bounds {
            origin: point(DevicePixels(p.left), DevicePixels(dy - p.top)),
            size: size(DevicePixels(p.width as i32), DevicePixels(p.height as i32)),
        })
    }

    fn rasterize_glyph(
        &mut self,
        params: &RenderGlyphParams,
        bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
            bail!("glyph bounds are empty");
        }
        let img = self.image(params)?;
        let pixels = img.placement.width as usize * img.placement.height as usize;
        let data = match (img.content, params.is_emoji) {
            (SwashContent::Color, true) => rgba_to_bgra_premultiplied(&img.data),
            (SwashContent::Color, false) => img.data.as_chunks::<4>().0.iter().map(|p| p[3]).collect(),
            (_, true) => img.data.iter().take(pixels).flat_map(|&a| [a, a, a, a]).collect(),
            (_, false) => img.data.clone(),
        };
        Ok((bounds.size, data))
    }
}

fn is_known_emoji_font(ps: &str) -> bool {
    matches!(ps, "NotoColorEmoji" | "AppleColorEmoji" | "SegoeUIEmoji")
}

fn cosmic_features(features: &FontFeatures) -> Result<CosmicFontFeatures> {
    let mut result = CosmicFontFeatures::new();
    for (name, value) in features.tag_value_list() {
        let tag: [u8; 4] = name.as_bytes().try_into().context("Incorrect feature flag format")?;
        result.set(cosmic_text::FeatureTag::new(&tag), *value);
    }
    Ok(result)
}

fn has_missing_glyphs(text: &str, line: Option<&LayoutLine>) -> bool {
    line.is_some_and(|line| {
        line.glyphs.iter().any(|g| {
            g.glyph_id == 0
                && text
                    .get(g.start..g.end)
                    .is_some_and(|s| s.chars().any(|c| !c.is_whitespace() && !c.is_control()))
        })
    })
}

fn rgba_to_bgra_premultiplied(rgba: &[u8]) -> Vec<u8> {
    let pixels = rgba.as_chunks::<4>().0;
    let straight = pixels.iter().any(|p| p[0] > p[3] || p[1] > p[3] || p[2] > p[3]);
    let mut out = Vec::with_capacity(rgba.len());
    for &[r, g, b, a] in pixels {
        let mul = |c: u8| if straight { ((c as u32 * a as u32 + 127) / 255) as u8 } else { c };
        out.extend_from_slice(&[mul(b), mul(g), mul(r), a]);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FaceProperties {
    weight: FontWeight,
    style: FontStyle,
    stretch: f32,
}

fn face_properties(face: &fontdb::FaceInfo) -> FaceProperties {
    let style = match face.style {
        fontdb::Style::Normal => FontStyle::Normal,
        fontdb::Style::Italic => FontStyle::Italic,
        fontdb::Style::Oblique => FontStyle::Oblique,
    };
    let stretch = match face.stretch {
        fontdb::Stretch::UltraCondensed => 50.,
        fontdb::Stretch::ExtraCondensed => 62.5,
        fontdb::Stretch::Condensed => 75.,
        fontdb::Stretch::SemiCondensed => 87.5,
        fontdb::Stretch::Normal => 100.,
        fontdb::Stretch::SemiExpanded => 112.5,
        fontdb::Stretch::Expanded => 125.,
        fontdb::Stretch::ExtraExpanded => 150.,
        fontdb::Stretch::UltraExpanded => 200.,
    };
    FaceProperties { weight: FontWeight(face.weight.0.into()), style, stretch }
}

/// CSS Fonts level 3 §5.2 face matching (stretch -> style -> weight).
fn find_best_match(candidates: &[FaceProperties], query: &FaceProperties) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    let mut matching: Vec<usize> = (0..candidates.len()).collect();

    let stretches = matching.iter().map(|&i| candidates[i].stretch);
    let stretch = if stretches.clone().any(|v| v == query.stretch) {
        query.stretch
    } else {
        let below = stretches.clone().filter(|&v| v < query.stretch).max_by(f32::total_cmp);
        let above = stretches.filter(|&v| v > query.stretch).min_by(f32::total_cmp);
        (if query.stretch <= 100. { below.or(above) } else { above.or(below) }).unwrap_or(query.stretch)
    };
    matching.retain(|&i| candidates[i].stretch == stretch);

    let order = match query.style {
        FontStyle::Italic => [FontStyle::Italic, FontStyle::Oblique, FontStyle::Normal],
        FontStyle::Oblique => [FontStyle::Oblique, FontStyle::Italic, FontStyle::Normal],
        FontStyle::Normal => [FontStyle::Normal, FontStyle::Oblique, FontStyle::Italic],
    };
    let style = order.into_iter().find(|s| matching.iter().any(|&i| candidates[i].style == *s))?;
    matching.retain(|&i| candidates[i].style == style);

    let want = query.weight.0;
    let w = |i: usize| candidates[i].weight.0;
    if let Some(&exact) = matching.iter().find(|&&i| w(i) == want) {
        return Some(exact);
    }
    let min_by = |p: &dyn Fn(f32) -> bool| {
        matching.iter().copied().filter(|&i| p(w(i))).min_by(|&a, &b| w(a).total_cmp(&w(b)))
    };
    let max_by = |p: &dyn Fn(f32) -> bool| {
        matching.iter().copied().filter(|&i| p(w(i))).max_by(|&a, &b| w(a).total_cmp(&w(b)))
    };
    if (400. ..=500.).contains(&want) {
        min_by(&|x| x > want && x <= 500.).or_else(|| max_by(&|x| x < want)).or_else(|| min_by(&|x| x > 500.))
    } else if want < 400. {
        max_by(&|x| x < want).or_else(|| min_by(&|x| x > want))
    } else {
        min_by(&|x| x > want).or_else(|| max_by(&|x| x < want))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(weight: f32, style: FontStyle, stretch: f32) -> FaceProperties {
        FaceProperties { weight: FontWeight(weight), style, stretch }
    }

    #[test]
    fn css_matching_gamma_and_bgra_conversion() {
        let geist = [
            face(400., FontStyle::Normal, 100.),
            face(500., FontStyle::Normal, 100.),
            face(600., FontStyle::Normal, 100.),
        ];
        let pick = |list: &[FaceProperties], w| {
            find_best_match(list, &face(w, FontStyle::Normal, 100.)).map(|i| list[i].weight.0)
        };
        for (w, want) in
            [(400., 400.), (500., 500.), (600., 600.), (450., 500.), (700., 600.), (300., 400.), (550., 600.)]
        {
            assert_eq!(pick(&geist, w), Some(want));
        }
        let sparse = [face(300., FontStyle::Normal, 100.), face(700., FontStyle::Normal, 100.)];
        assert_eq!((pick(&sparse, 400.), pick(&sparse, 500.)), (Some(300.), Some(300.)));

        let styles = [face(400., FontStyle::Normal, 100.), face(400., FontStyle::Oblique, 100.)];
        assert_eq!(find_best_match(&styles, &face(400., FontStyle::Italic, 100.)), Some(1));
        assert_eq!(find_best_match(&styles, &face(400., FontStyle::Normal, 100.)), Some(0));
        assert_eq!(find_best_match(&styles[..1], &face(700., FontStyle::Italic, 100.)), Some(0));
        assert_eq!(find_best_match(&[], &face(400., FontStyle::Normal, 100.)), None);

        let (cond, exp) = (face(400., FontStyle::Normal, 75.), face(400., FontStyle::Normal, 125.));
        assert_eq!(find_best_match(&[exp, cond], &face(400., FontStyle::Normal, 100.)), Some(1));
        assert_eq!(find_best_match(&[cond, exp], &face(400., FontStyle::Normal, 150.)), Some(1));

        let blend = portable_glyph_blend();
        let norm13 = (0x10000 as f64 / (255.0 * 255.0) * 4.0) as f32;
        assert!(
            blend.apply
                && blend.grayscale_enhanced_contrast == 1.0
                && (blend.gamma_ratios[0] - 0.1469 / 4.0 * norm13).abs() < 1e-6
        );
        assert_eq!((gamma_ratios(1.0), gamma_ratios(5.0)), ([0.0; 4], gamma_ratios(2.2)));
        assert_eq!(rgba_to_bgra_premultiplied(&[10, 20, 30, 40]), vec![30, 20, 10, 40]);
        assert_eq!(
            rgba_to_bgra_premultiplied(&[255, 0, 128, 128, 0, 0, 0, 0]),
            vec![64, 0, 128, 128, 0, 0, 0, 0]
        );
    }

    #[test]
    fn vertical_variants_move_the_glyph_down_by_their_share_of_a_pixel() {
        let geist: &'static [u8] = include_bytes!("../../../../../../design/fonts/Geist-Regular.ttf");
        let mut state = State::new();
        state.add_fonts(vec![geist.into()]);
        let font_id = state.font_id(&crate::font("Geist")).unwrap();
        let glyph_id = state.glyph_for_char(font_id, 'E').unwrap();
        let params = |y: u8, scale: f32| RenderGlyphParams {
            font_id,
            glyph_id,
            font_size: crate::px(13.),
            subpixel_variant: crate::Point { x: 0, y },
            scale_factor: scale,
            is_emoji: false,
        };
        let centroid_y = |s: &mut State, p: &RenderGlyphParams| {
            let b = s.raster_bounds(p).unwrap();
            let (_, mask) = s.rasterize_glyph(p, b).unwrap();
            let w = b.size.width.0 as usize;
            let (mut sum, mut wt) = (0., 0.);
            for (i, &a) in mask.iter().enumerate() {
                sum += (b.origin.y.0 as f32 + (i / w) as f32 + 0.5) * a as f32;
                wt += a as f32;
            }
            sum / wt
        };
        state.subpixel_variants_y = 4;
        for scale in [1., 2.] {
            let base = centroid_y(&mut state, &params(0, scale));
            for y in 1..4u8 {
                assert!((centroid_y(&mut state, &params(y, scale)) - base - y as f32 / 4.).abs() < 0.03);
            }
        }
        let four = state.raster_bounds(&params(0, 1.5)).unwrap();
        state.subpixel_variants_y = 1;
        assert_eq!(state.raster_bounds(&params(0, 1.5)).unwrap(), four);
    }
}

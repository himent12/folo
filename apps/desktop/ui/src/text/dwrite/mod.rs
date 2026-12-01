// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/direct_write.rs,
// crates/gpui/src/platform/windows/directx_renderer.rs (get_font_info),
// crates/gpui/src/platform/windows/alpha_correction.hlsl
//! The DirectWrite `PlatformTextSystem` (Windows): font selection (bundled -> system -> system UI),
//! OpenType features, custom fallback chains, metrics, glyph queries, shaping, and CPU COLR rasterization.

mod layout;

pub use layout::unpremultiply_like_gpui;

use crate::text::font_name_with_fallbacks;
use crate::{
    Bounds, DevicePixels, Font, FontFallbacks, FontFeatures, FontId, FontMetrics, FontRun, FontStyle,
    FontWeight, GlyphBlend, GlyphId, LineLayout, Pixels, PlatformTextSystem, Point, RenderGlyphParams,
    SharedString, Size,
};
use anyhow::{Context as _, Result, anyhow};
use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;
use windows::Win32::Globalization::GetUserDefaultLocaleName;
use windows::Win32::Graphics::DirectWrite::*;
use windows::Win32::Graphics::Gdi::LOGFONTW;
use windows::Win32::System::SystemServices::LOCALE_NAME_MAX_LENGTH;
use windows::Win32::UI::WindowsAndMessaging::{
    SPI_GETICONTITLELOGFONT, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SystemParametersInfoW,
};
use windows::core::{BOOL, HSTRING, Interface, PCWSTR, w};

const DEFAULT_LOCALE_NAME: PCWSTR = w!("en-US");

/// Gamma ratios for brightening / darkening edges (GPUI's `get_gamma_ratios`, rounded to a tenth in 1.0..=2.2).
pub fn gamma_ratios(gamma: f32) -> [f32; 4] {
    crate::text::gamma_ratios(gamma)
}

/// The shaders' `apply_contrast_and_gamma_correction`: a coverage `sample` (0..=1) of text in `color`
/// (straight RGB) made darker or lighter by the enhanced contrast and gamma ratios.
pub fn apply_contrast_and_gamma_correction(
    sample: f32,
    color: [f32; 3],
    enhanced_contrast_factor: f32,
    g: [f32; 4],
) -> f32 {
    let b = color[0] * 0.30 + color[1] * 0.59 + color[2] * 0.11;
    let k = enhanced_contrast_factor * (4.0 * (0.75 - b)).clamp(0.0, 1.0);
    let a = sample * (k + 1.0) / (sample * k + 1.0);
    a + a * (1.0 - a) * ((g[0] * b + g[1]) * a + (g[2] * b + g[3]))
}

/// The DirectWrite text backend.
pub struct DirectWriteTextSystem {
    state: RwLock<DirectWriteState>,
    blend: OnceLock<GlyphBlend>,
}

// SAFETY: `DWRITE_FACTORY_TYPE_SHARED` objects are free-threaded; every mutation goes through `RwLock`
// and layout takes the write lock.
unsafe impl Send for DirectWriteTextSystem {}
// SAFETY: as above.
unsafe impl Sync for DirectWriteTextSystem {}

struct FontInfo {
    font_family: String,
    font_face: IDWriteFontFace3,
    features: IDWriteTypography,
    fallbacks: Option<IDWriteFontFallback>,
    is_system_font: bool,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct FontIdentifier {
    postscript_name: String,
    weight: i32,
    style: i32,
}

struct DirectWriteState {
    locale: String,
    factory: IDWriteFactory5,
    in_memory_loader: IDWriteInMemoryFontFileLoader,
    builder: IDWriteFontSetBuilder1,
    text_renderer: IDWriteTextRenderer,
    system_ui_font_name: Option<SharedString>,
    system_font_collection: Option<IDWriteFontCollection1>,
    custom_font_collection: Option<IDWriteFontCollection1>,
    fonts: Vec<FontInfo>,
    font_selections: HashMap<Font, FontId>,
    font_id_by_identifier: HashMap<FontIdentifier, FontId>,
    system_collection_loads: usize,
}

impl DirectWriteTextSystem {
    /// Creates the factory, the in-memory font loader and the text renderer; nothing system-wide.
    pub fn new() -> Result<Self> {
        // SAFETY: plain DirectWrite factory calls; the loader is registered once and unregistered on drop.
        let state = unsafe {
            let factory: IDWriteFactory5 = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let in_memory_loader = factory.CreateInMemoryFontFileLoader()?;
            factory.RegisterFontFileLoader(&in_memory_loader)?;
            let builder = factory.CreateFontSetBuilder()?;
            let mut locale_vec = vec![0u16; LOCALE_NAME_MAX_LENGTH as usize];
            GetUserDefaultLocaleName(&mut locale_vec);
            let end = locale_vec.iter().position(|&c| c == 0).unwrap_or(locale_vec.len());
            let locale = String::from_utf16_lossy(&locale_vec[..end]);
            let text_renderer = layout::text_renderer(&locale);
            DirectWriteState {
                locale,
                factory,
                in_memory_loader,
                builder,
                text_renderer,
                system_ui_font_name: None,
                system_font_collection: None,
                custom_font_collection: None,
                fonts: Vec::new(),
                font_selections: HashMap::default(),
                font_id_by_identifier: HashMap::default(),
                system_collection_loads: 0,
            }
        };
        Ok(Self { state: RwLock::new(state), blend: OnceLock::new() })
    }

    /// How many times the system font collection has been loaded.
    pub fn system_collection_loads(&self) -> usize {
        self.state.read().system_collection_loads
    }
}

macro_rules! forward_read {
    ($(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty => $target:ident;)*) => {
        $( fn $name(&self $(, $arg: $ty)*) -> $ret { self.state.read().$target($($arg),*) } )*
    };
}

impl PlatformTextSystem for DirectWriteTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.state.write().add_fonts(fonts)
    }
    fn all_font_names(&self) -> Vec<String> {
        self.state.write().all_font_names()
    }
    fn font_id(&self, font: &Font) -> Result<FontId> {
        let lock = self.state.upgradable_read();
        if let Some(&font_id) = lock.font_selections.get(font) {
            return Ok(font_id);
        }
        let mut lock = RwLockUpgradableReadGuard::upgrade(lock);
        let font_id = lock.select_font(font)?;
        lock.font_selections.insert(font.clone(), font_id);
        Ok(font_id)
    }
    forward_read! {
        fn font_metrics(&self, font_id: FontId) -> FontMetrics => font_metrics;
        fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> => typographic_bounds;
        fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> => advance;
        fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> => glyph_for_char;
        fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> => raster_bounds;
    }
    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        let blend = self.glyph_blend();
        self.state.read().rasterize_glyph(params, raster_bounds, &blend)
    }
    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        self.state
            .write()
            .layout_line(text, font_size, runs)
            .unwrap_or(LineLayout { font_size, ..Default::default() })
    }
    fn glyph_blend(&self) -> GlyphBlend {
        *self.blend.get_or_init(|| {
            let factory = self.state.read().factory.clone();
            // SAFETY: plain DirectWrite calls on a live factory.
            unsafe {
                factory
                    .CreateRenderingParams()
                    .and_then(|p| p.cast::<IDWriteRenderingParams1>())
                    .map(|rp| GlyphBlend::new(gamma_ratios(rp.GetGamma()), rp.GetGrayscaleEnhancedContrast()))
            }
            .unwrap_or(GlyphBlend::IDENTITY)
        })
    }
}

impl DirectWriteState {
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        for font_data in fonts {
            // SAFETY: with no owner object the loader copies the data, so `font_data` may be dropped.
            unsafe {
                let file = self.in_memory_loader.CreateInMemoryFontFileReference(
                    &self.factory,
                    font_data.as_ptr() as _,
                    font_data.len() as _,
                    None,
                )?;
                self.builder.AddFontFile(&file)?;
            }
        }
        // SAFETY: plain DirectWrite calls on live objects.
        let collection = unsafe {
            let set = self.builder.CreateFontSet()?;
            self.factory.CreateFontCollectionFromFontSet(&set)?
        };
        self.custom_font_collection = Some(collection);
        self.font_selections.clear();
        Ok(())
    }

    fn system_font_collection(&mut self) -> Result<IDWriteFontCollection1> {
        if let Some(c) = &self.system_font_collection {
            return Ok(c.clone());
        }
        self.load_system_font_collection()
    }

    fn load_system_font_collection(&mut self) -> Result<IDWriteFontCollection1> {
        let mut collection = None;
        // SAFETY: `collection` receives an owned interface pointer.
        unsafe { self.factory.GetSystemFontCollection(false, &mut collection, true)? };
        let collection = collection.context("no system font collection")?;
        self.system_collection_loads += 1;
        self.system_font_collection = Some(collection.clone());
        Ok(collection)
    }

    fn collection_of(&self, font_info: &FontInfo) -> Option<&IDWriteFontCollection1> {
        if font_info.is_system_font {
            self.system_font_collection.as_ref()
        } else {
            self.custom_font_collection.as_ref()
        }
    }

    fn system_ui_font_name(&mut self) -> SharedString {
        self.system_ui_font_name.get_or_insert_with(get_system_ui_font_name).clone()
    }

    fn select_font(&mut self, target: &Font) -> Result<FontId> {
        let system_ui = self.system_ui_font_name();
        let family = font_name_with_fallbacks(&target.family, &system_ui).to_owned();
        self.get_font_id_from_collection(&family, target, false)
            .or_else(|| self.get_font_id_from_collection(&family, target, true))
            .or_else(|| {
                self.load_system_font_collection().ok()?;
                self.get_font_id_from_collection(&family, target, true)
            })
            .or_else(|| self.get_font_id_from_collection(&system_ui, target, true))
            .ok_or_else(|| anyhow!("{} not found, nor the system UI font {system_ui}", target.family))
    }

    fn get_font_id_from_collection(
        &mut self,
        family_name: &str,
        target: &Font,
        is_system_font: bool,
    ) -> Option<FontId> {
        let collection = if is_system_font {
            self.system_font_collection().ok()?
        } else {
            self.custom_font_collection.clone()?
        };
        // SAFETY: plain DirectWrite queries on live objects.
        let fonts = unsafe {
            collection
                .GetFontSet()
                .ok()?
                .GetMatchingFonts(
                    &HSTRING::from(family_name),
                    DWRITE_FONT_WEIGHT(target.weight.0 as i32),
                    DWRITE_FONT_STRETCH_NORMAL,
                    dwrite_style(target.style),
                )
                .ok()?
        };
        // SAFETY: `index` stays below `GetFontCount()`.
        let total = unsafe { fonts.GetFontCount() };
        for index in 0..total {
            // SAFETY: `index < total` and `CreateFontFace` is called on a live face reference.
            let Ok(font_face) =
                (unsafe { fonts.GetFontFaceReference(index).and_then(|r| r.CreateFontFace()) })
            else {
                continue;
            };
            let Some(identifier) = get_font_identifier(&font_face, &self.locale) else { continue };
            let Ok(features) = self.generate_font_features(&target.features) else { continue };
            let fallbacks =
                target.fallbacks.as_ref().and_then(|fb| self.generate_font_fallbacks(fb).ok().flatten());
            let font_id = FontId(self.fonts.len());
            self.fonts.push(FontInfo {
                font_family: family_name.to_owned(),
                font_face,
                features,
                fallbacks,
                is_system_font,
            });
            self.font_id_by_identifier.insert(identifier, font_id);
            return Some(font_id);
        }
        None
    }

    fn generate_font_fallbacks(&mut self, fallbacks: &FontFallbacks) -> Result<Option<IDWriteFontFallback>> {
        if fallbacks.fallback_list().is_empty() {
            return Ok(None);
        }
        let system = self.system_font_collection()?;
        // SAFETY: plain DirectWrite calls; the ranges buffer is sized from the first query.
        unsafe {
            let builder = self.factory.CreateFontFallbackBuilder()?;
            let font_set = system.GetFontSet()?;
            for family_name in fallbacks.fallback_list() {
                let Ok(fonts) = font_set.GetMatchingFonts(
                    &HSTRING::from(family_name),
                    DWRITE_FONT_WEIGHT_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    DWRITE_FONT_STYLE_NORMAL,
                ) else {
                    continue;
                };
                if fonts.GetFontCount() == 0 {
                    continue;
                }
                let font = fonts.GetFontFaceReference(0)?.CreateFontFace()?;
                let mut count = 0;
                font.GetUnicodeRanges(None, &mut count).ok();
                if count == 0 {
                    continue;
                }
                let mut ranges = vec![DWRITE_UNICODE_RANGE::default(); count as usize];
                if font.GetUnicodeRanges(Some(&mut ranges), &mut count).is_err() {
                    continue;
                }
                let target_family = HSTRING::from(family_name);
                builder.AddMapping(
                    &ranges,
                    &[target_family.as_ptr()],
                    None::<&IDWriteFontCollection>,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    1.0,
                )?;
            }
            builder.AddMappings(&self.factory.GetSystemFontFallback()?)?;
            Ok(Some(builder.CreateFontFallback()?))
        }
    }

    fn generate_font_features(&self, font_features: &FontFeatures) -> Result<IDWriteTypography> {
        // SAFETY: a new typography object, filled below.
        let typography = unsafe { self.factory.CreateTypography()? };
        apply_font_features(&typography, font_features)?;
        Ok(typography)
    }

    fn all_font_names(&mut self) -> Vec<String> {
        let mut result = self
            .system_font_collection()
            .map(|c| get_font_names_from_collection(&c, &self.locale))
            .unwrap_or_default();
        if let Some(custom) = &self.custom_font_collection {
            result.extend(get_font_names_from_collection(custom, &self.locale));
        }
        result
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let mut m = DWRITE_FONT_METRICS1::default();
        // SAFETY: `m` is a valid out pointer.
        unsafe { self.fonts[font_id.0].font_face.GetMetrics(&mut m) };
        FontMetrics {
            units_per_em: m.Base.designUnitsPerEm as _,
            ascent: m.Base.ascent as _,
            descent: -(m.Base.descent as f32),
            line_gap: m.Base.lineGap as _,
            underline_position: m.Base.underlinePosition as _,
            underline_thickness: m.Base.underlineThickness as _,
            cap_height: m.Base.capHeight as _,
            x_height: m.Base.xHeight as _,
            bounding_box: Bounds {
                origin: Point { x: m.glyphBoxLeft as _, y: m.glyphBoxBottom as _ },
                size: Size {
                    width: (m.glyphBoxRight - m.glyphBoxLeft) as _,
                    height: (m.glyphBoxTop - m.glyphBoxBottom) as _,
                },
            },
        }
    }

    fn design_glyph_metrics(&self, font_id: FontId, glyph_id: GlyphId) -> Result<DWRITE_GLYPH_METRICS> {
        let glyph_indices = [glyph_id.0 as u16];
        let mut metrics = [DWRITE_GLYPH_METRICS::default()];
        // SAFETY: one index in, one metrics struct out.
        unsafe {
            self.fonts[font_id.0].font_face.GetDesignGlyphMetrics(
                glyph_indices.as_ptr(),
                1,
                metrics.as_mut_ptr(),
                false,
            )?
        };
        Ok(metrics[0])
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        let m = self.design_glyph_metrics(font_id, glyph_id)?;
        Ok(Bounds {
            origin: Point {
                x: m.leftSideBearing as f32,
                y: (m.verticalOriginY + m.bottomSideBearing - m.advanceHeight as i32) as f32,
            },
            size: Size {
                width: (m.advanceWidth as i32 - (m.leftSideBearing + m.rightSideBearing)) as f32,
                height: (m.advanceHeight as i32 - (m.topSideBearing + m.bottomSideBearing)) as f32,
            },
        })
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        Ok(Size { width: self.design_glyph_metrics(font_id, glyph_id)?.advanceWidth as f32, height: 0.0 })
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        let codepoints = [ch as u32];
        let mut glyph_indices = [0u16; 1];
        // SAFETY: one code point in, one index out.
        unsafe {
            self.fonts[font_id.0].font_face.GetGlyphIndices(
                codepoints.as_ptr(),
                1,
                glyph_indices.as_mut_ptr(),
            )
        }
        .ok()
        .map(|_| GlyphId(glyph_indices[0] as u32))
    }
}

impl Drop for DirectWriteState {
    fn drop(&mut self) {
        // SAFETY: the loader was registered with this factory in `new`.
        unsafe {
            let _ = self.factory.UnregisterFontFileLoader(&self.in_memory_loader);
        }
    }
}

fn dwrite_style(style: FontStyle) -> DWRITE_FONT_STYLE {
    match style {
        FontStyle::Normal => DWRITE_FONT_STYLE_NORMAL,
        FontStyle::Italic => DWRITE_FONT_STYLE_ITALIC,
        FontStyle::Oblique => DWRITE_FONT_STYLE_OBLIQUE,
    }
}

fn font_style(style: DWRITE_FONT_STYLE) -> FontStyle {
    match style {
        DWRITE_FONT_STYLE_ITALIC => FontStyle::Italic,
        DWRITE_FONT_STYLE_OBLIQUE => FontStyle::Oblique,
        _ => FontStyle::Normal,
    }
}

fn get_font_names_from_collection(collection: &IDWriteFontCollection1, locale: &str) -> Vec<String> {
    let mut result = Vec::new();
    // SAFETY: indices stay below the family count.
    unsafe {
        for index in 0..collection.GetFontFamilyCount() {
            if let Ok(names) = collection.GetFontFamily(index).and_then(|f| f.GetFamilyNames())
                && let Ok(name) = get_name(names, locale)
            {
                result.push(name);
            }
        }
    }
    result
}

fn get_font_identifier_and_font_struct(
    font_face: &IDWriteFontFace3,
    locale: &str,
) -> Option<(FontIdentifier, Font, bool)> {
    let identifier = get_font_identifier(font_face, locale)?;
    // SAFETY: plain queries on a live face.
    let (localized_family, style, is_color) =
        unsafe { (font_face.GetFamilyNames().ok()?, font_face.GetStyle(), font_face.IsColorFont()) };
    let family_name = get_name(localized_family, locale).ok()?;
    let font_struct = Font {
        family: family_name.into(),
        features: FontFeatures::default(),
        weight: FontWeight(identifier.weight as f32),
        style: font_style(style),
        fallbacks: None,
    };
    Some((identifier, font_struct, is_color.as_bool()))
}

fn get_font_identifier(font_face: &IDWriteFontFace3, locale: &str) -> Option<FontIdentifier> {
    // SAFETY: plain queries on a live face.
    let (weight, style) = unsafe { (font_face.GetWeight().0, font_face.GetStyle().0) };
    let (mut info, mut exists) = (None, BOOL(0));
    // SAFETY: both out pointers are valid.
    unsafe {
        font_face
            .GetInformationalStrings(DWRITE_INFORMATIONAL_STRING_POSTSCRIPT_NAME, &mut info, &mut exists)
            .ok()?;
    }
    let postscript_name = info.filter(|_| exists.as_bool()).and_then(|s| get_name(s, locale).ok())?;
    Some(FontIdentifier { postscript_name, weight, style })
}

fn get_name(string: IDWriteLocalizedStrings, locale: &str) -> Result<String> {
    let (mut index, mut exists) = (0u32, BOOL(0));
    // SAFETY: out pointers are valid; the buffer is sized from `GetStringLength`.
    unsafe {
        string.FindLocaleName(&HSTRING::from(locale), &mut index, &mut exists)?;
        if !exists.as_bool() {
            string.FindLocaleName(DEFAULT_LOCALE_NAME, &mut index, &mut exists)?;
            anyhow::ensure!(exists.as_bool(), "No localised string for {locale}");
        }
        let len = string.GetStringLength(index)? as usize;
        let mut buf = vec![0u16; len + 1];
        string.GetString(index, &mut buf)?;
        Ok(String::from_utf16_lossy(&buf[..len]))
    }
}

fn get_system_ui_font_name() -> SharedString {
    let mut info = LOGFONTW::default();
    // SAFETY: `info` is a LOGFONTW of the size passed.
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETICONTITLELOGFONT,
            std::mem::size_of::<LOGFONTW>() as u32,
            Some(&mut info as *mut _ as _),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    };
    if ok.is_err() {
        "Segoe UI".into()
    } else {
        String::from_utf16_lossy(&info.lfFaceName).trim_matches(char::from(0)).to_owned().into()
    }
}

fn apply_font_features(typography: &IDWriteTypography, features: &FontFeatures) -> Result<()> {
    let tag_values = features.tag_value_list();
    if tag_values.is_empty() {
        return Ok(());
    }
    let mut defaults = [
        make_direct_write_feature("liga", 1),
        make_direct_write_feature("clig", 1),
        make_direct_write_feature("calt", 1),
    ];
    for (tag, value) in tag_values {
        match (tag.as_str(), *value) {
            ("liga", 0) => defaults[0].parameter = 0,
            ("clig", 0) => defaults[1].parameter = 0,
            ("calt", 0) => defaults[2].parameter = 0,
            // SAFETY: a plain feature added to a live typography object.
            _ => unsafe { typography.AddFontFeature(make_direct_write_feature(tag, *value))? },
        }
    }
    for feat in defaults {
        // SAFETY: as above.
        unsafe { typography.AddFontFeature(feat)? };
    }
    Ok(())
}

fn make_direct_write_feature(feature_name: &str, parameter: u32) -> DWRITE_FONT_FEATURE {
    let mut tag = [b' '; 4];
    for (slot, &byte) in tag.iter_mut().zip(feature_name.as_bytes()) {
        *slot = byte;
    }
    DWRITE_FONT_FEATURE { nameTag: DWRITE_FONT_FEATURE_TAG(u32::from_le_bytes(tag)), parameter }
}

#[cfg(test)]
mod tests {
    use super::{apply_contrast_and_gamma_correction, gamma_ratios};

    #[test]
    fn gamma_ratios_and_contrast_correction_match_shader() {
        assert_eq!(
            (gamma_ratios(1.0), gamma_ratios(0.5), gamma_ratios(3.0)),
            ([0.; 4], gamma_ratios(1.0), gamma_ratios(2.2))
        );
        let ratios = gamma_ratios(1.8);
        let norm13 = (65536.0 / (255.0 * 255.0) * 4.0) as f32;
        assert!((ratios[0] - 0.1469 / 4.0 * norm13).abs() < 1e-6);
        for color in [[0., 0., 0.], [1., 1., 1.]] {
            assert_eq!(apply_contrast_and_gamma_correction(0.0, color, 1.0, ratios), 0.0);
            assert!((apply_contrast_and_gamma_correction(1.0, color, 1.0, ratios) - 1.0).abs() < 1e-6);
        }
        let (g1, g3) = (-0.8911 / 4.0 * 1024.0 / 255.0, -0.3234 / 4.0 * 1024.0 / 255.0);
        let a: f64 = 2.0 / 3.0;
        let want = a + a * (1.0 - a) * (g1 * a + g3);
        assert!(
            (apply_contrast_and_gamma_correction(0.5, [0., 0., 0.], 1.0, ratios) as f64 - want).abs() < 1e-5
        );
    }
}

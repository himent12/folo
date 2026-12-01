//! Shared font fixtures and text-layout assertions for the text integration test binaries.
#![allow(dead_code)]

use folo_ui::{
    Bounds, DevicePixels, Font, FontFeatures, FontId, FontRun, FontWeight, GlyphId, LineLayout,
    PlatformTextSystem, Point, RenderGlyphParams, SUBPIXEL_VARIANTS_X, font, px,
};
use std::borrow::Cow;
use std::sync::Arc;

pub const GEIST_REGULAR: &[u8] = include_bytes!("../../../../../design/fonts/Geist-Regular.ttf");

pub const FONTS: [&[u8]; 6] = [
    GEIST_REGULAR,
    include_bytes!("../../../../../design/fonts/Geist-Medium.ttf"),
    include_bytes!("../../../../../design/fonts/Geist-SemiBold.ttf"),
    include_bytes!("../../../../../design/fonts/GeistMono-Regular.ttf"),
    include_bytes!("../../../../../design/fonts/GeistMono-Medium.ttf"),
    include_bytes!("../../../../../design/fonts/GeistMono-SemiBold.ttf"),
];

pub fn add_bundled_fonts(ts: &dyn PlatformTextSystem) {
    ts.add_fonts(FONTS.iter().map(|f| Cow::Borrowed(*f)).collect()).expect("bundled fonts");
}

pub fn geist(weight: f32) -> Font {
    Font { weight: FontWeight(weight), ..font("Geist") }
}

pub fn tnum(mut f: Font) -> Font {
    f.features = FontFeatures(Arc::new(vec![("tnum".into(), 1)]));
    f
}

pub fn layout_id(ts: &dyn PlatformTextSystem, font_id: FontId, text: &str, size: f32) -> LineLayout {
    ts.layout_line(text, px(size), &[FontRun { len: text.len(), font_id }])
}

pub fn glyph_params(
    font_id: FontId,
    glyph_id: GlyphId,
    size: f32,
    scale: f32,
    variant_x: u8,
) -> RenderGlyphParams {
    RenderGlyphParams {
        font_id,
        glyph_id,
        font_size: px(size),
        subpixel_variant: Point { x: variant_x, y: 0 },
        scale_factor: scale,
        is_emoji: false,
    }
}

/// Asserts glyph indices start at 0, are ascending char boundaries covering `text`, with positive width.
pub fn assert_covers(text: &str, line: &LineLayout) {
    let indices: Vec<usize> = line.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.index)).collect();
    assert!(!indices.is_empty(), "{text:?}: no glyphs");
    assert_eq!(indices[0], 0, "{text:?}: first glyph not at 0");
    assert!(indices.windows(2).all(|w| w[0] <= w[1]), "{text:?}: indices out of order {indices:?}");
    for &i in &indices {
        assert!(i < text.len() && text.is_char_boundary(i), "{text:?}: index {i} is not a char boundary");
    }
    assert_eq!(line.len, text.len());
    assert!(line.width > px(0.));
    assert!(*indices.last().unwrap() <= text.char_indices().last().unwrap().0);
    let distinct: std::collections::BTreeSet<usize> = indices.iter().copied().collect();
    let chars = text.chars().count();
    assert!(distinct.len() * 2 >= chars, "{text:?}: {} clusters for {chars} chars", distinct.len());
}

/// Asserts all `SUBPIXEL_VARIANTS_X` subpixel rasterizations of `'l'` are pairwise distinct.
pub fn assert_subpixel_variants_differ(ts: &dyn PlatformTextSystem, font_id: FontId) {
    let glyph = ts.glyph_for_char(font_id, 'l').unwrap();
    let masks: Vec<(Bounds<DevicePixels>, Vec<u8>)> = (0..SUBPIXEL_VARIANTS_X)
        .map(|v| {
            let p = glyph_params(font_id, glyph, 13., 1.0, v);
            let b = ts.glyph_raster_bounds(&p).unwrap();
            (b, ts.rasterize_glyph(&p, b).unwrap().1)
        })
        .collect();
    for i in 0..masks.len() {
        for j in i + 1..masks.len() {
            assert_ne!(masks[i], masks[j], "variants {i} and {j} rasterize the same");
        }
    }
}

/// Asserts `"ok 😀"` shapes the emoji as a premultiplied colour BGRA mask and returns its pixels.
pub fn assert_emoji_color_mask(
    ts: &dyn PlatformTextSystem,
    base_font: FontId,
    size: f32,
    scale: f32,
) -> (FontId, Vec<[u8; 4]>) {
    let line = layout_id(ts, base_font, "ok 😀", size);
    let (font_id, glyph) = line
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter().map(move |g| (r.font_id, g)))
        .find(|(_, g)| g.index == 3)
        .expect("a glyph for the emoji");
    assert!(glyph.is_emoji, "emoji must be marked is_emoji");
    let p = RenderGlyphParams { is_emoji: true, ..glyph_params(font_id, glyph.id, size, scale, 0) };
    let bounds = ts.glyph_raster_bounds(&p).unwrap();
    let (sz, bgra) = ts.rasterize_glyph(&p, bounds).unwrap();
    assert_eq!(bgra.len(), (sz.width.0 * sz.height.0 * 4) as usize);
    let pixels = bgra.as_chunks::<4>().0.to_vec();
    assert!(pixels.iter().all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]), "not premultiplied");
    assert!(pixels.iter().any(|p| p[3] > 200 && (p[0] != p[1] || p[1] != p[2])), "not colourful");
    (font_id, pixels)
}

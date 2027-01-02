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

pub fn glyph_params(font_id: FontId, glyph_id: GlyphId, size: f32, scale: f32, x: u8) -> RenderGlyphParams {
    RenderGlyphParams {
        font_id,
        glyph_id,
        font_size: px(size),
        subpixel_variant: Point { x, y: 0 },
        scale_factor: scale,
        is_emoji: false,
    }
}

/// Returns every shaped glyph across all runs of `line` in run order.
pub fn all_glyphs(line: &LineLayout) -> Vec<&folo_ui::ShapedGlyph> {
    line.runs.iter().flat_map(|r| r.glyphs.iter()).collect()
}

pub fn assert_covers(text: &str, line: &LineLayout) {
    let indices: Vec<usize> = all_glyphs(line).into_iter().map(|g| g.index).collect();
    assert!(
        !indices.is_empty() && indices[0] == 0 && indices.windows(2).all(|w| w[0] <= w[1]),
        "{text:?}: {indices:?}"
    );
    assert!(indices.iter().all(|&i| i < text.len() && text.is_char_boundary(i)), "{text:?}: bad boundary");
    assert!(
        line.len == text.len()
            && line.width > px(0.)
            && *indices.last().unwrap() <= text.char_indices().last().unwrap().0
    );
    let distinct: std::collections::BTreeSet<usize> = indices.into_iter().collect();
    assert!(distinct.len() * 2 >= text.chars().count(), "{text:?}: too few clusters");
}

pub fn assert_tnum_equal_advances(ts: &dyn PlatformTextSystem, weight: f32) {
    let tnum_id = ts.font_id(&tnum(geist(weight))).unwrap();
    let plain_id = ts.font_id(&geist(weight)).unwrap();
    assert_ne!(plain_id, tnum_id);
    let line = layout_id(ts, tnum_id, "0123456789", 13.);
    let xs: Vec<f32> =
        line.runs[0].glyphs.iter().map(|g| f32::from(g.position.x)).chain([f32::from(line.width)]).collect();
    let adv: Vec<f32> = xs.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(adv.len() == 10 && adv.iter().all(|a| (a - adv[0]).abs() < 1e-3), "{adv:?}");
    assert_ne!(layout_id(ts, plain_id, "1", 13.).width, layout_id(ts, plain_id, "0", 13.).width);
}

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
            assert_ne!(masks[i], masks[j], "variants {i} and {j} match");
        }
    }
}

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
        .expect("emoji glyph");
    assert!(glyph.is_emoji);
    let p = RenderGlyphParams { is_emoji: true, ..glyph_params(font_id, glyph.id, size, scale, 0) };
    let bounds = ts.glyph_raster_bounds(&p).unwrap();
    let (sz, bgra) = ts.rasterize_glyph(&p, bounds).unwrap();
    assert_eq!(bgra.len(), (sz.width.0 * sz.height.0 * 4) as usize);
    let pixels = bgra.as_chunks::<4>().0.to_vec();
    assert!(pixels.iter().all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]));
    assert!(pixels.iter().any(|p| p[3] > 200 && (p[0] != p[1] || p[1] != p[2])));
    (font_id, pixels)
}

//! Tests of the text front against `FixedTextSystem` (every glyph 0.6 em: 9.6 px at 16 px).

mod layout;
mod paint;
mod wrapper;

use crate::{
    FixedTextSystem, Font, FontId, GlyphId, Hsla, LineLayout, PlatformTextSystem, ShapedGlyph, ShapedRun,
    SharedString, TextRun, TextSystem, WindowTextSystem, font, point, px,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub(super) fn text_system() -> Arc<TextSystem> {
    Arc::new(TextSystem::new(Arc::new(FixedTextSystem::new())))
}
pub(super) fn window_text_system() -> WindowTextSystem {
    WindowTextSystem::new(text_system())
}
pub(super) fn dummy_font() -> Font {
    font("Dummy")
}
pub(super) fn run(len: usize, color: Hsla) -> TextRun {
    TextRun { len, font: dummy_font(), color, background_color: None, underline: None, strikethrough: None }
}
pub(super) fn runs(lens: &[usize]) -> Vec<TextRun> {
    lens.iter().map(|&len| run(len, Hsla::default())).collect()
}
pub(super) fn mono() -> Font {
    font(".ZedMono")
}

pub(super) type MockGlyph = (u32, f32, usize, bool);

pub(super) fn mock_layout(
    width: f32,
    ascent: f32,
    descent: f32,
    len: usize,
    spec: &[(usize, &[MockGlyph])],
) -> LineLayout {
    LineLayout {
        font_size: px(16.),
        width: px(width),
        ascent: px(ascent),
        descent: px(descent),
        len,
        runs: spec
            .iter()
            .map(|&(fid, gs)| ShapedRun {
                font_id: FontId(fid),
                glyphs: gs
                    .iter()
                    .map(|&(id, x, index, is_emoji)| ShapedGlyph {
                        id: GlyphId(id),
                        position: point(px(x), px(0.)),
                        index,
                        is_emoji,
                    })
                    .collect(),
            })
            .collect(),
    }
}

#[derive(Default)]
pub(super) struct MockPlatform {
    inner: FixedTextSystem,
    layout_calls: AtomicUsize,
    metrics_calls: AtomicUsize,
    widen_on_add: bool,
    widened: AtomicBool,
}

impl MockPlatform {
    pub(super) fn widening() -> Self {
        Self { widen_on_add: true, ..Self::default() }
    }
    pub(super) fn layout_calls(&self) -> usize {
        self.layout_calls.load(Ordering::Relaxed)
    }
    pub(super) fn metrics_calls(&self) -> usize {
        self.metrics_calls.load(Ordering::Relaxed)
    }
}

macro_rules! forward_inner {
    ($(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $( fn $name(&self $(, $arg: $ty)*) -> $ret { self.inner.$name($($arg),*) } )*
    };
}

impl PlatformTextSystem for MockPlatform {
    fn add_fonts(&self, fonts: Vec<std::borrow::Cow<'static, [u8]>>) -> anyhow::Result<()> {
        if self.widen_on_add {
            self.widened.store(true, Ordering::Relaxed);
        }
        self.inner.add_fonts(fonts)
    }
    fn font_metrics(&self, id: FontId) -> crate::FontMetrics {
        self.metrics_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.font_metrics(id)
    }
    fn layout_line(&self, text: &str, font_size: crate::Pixels, runs: &[crate::FontRun]) -> LineLayout {
        self.layout_calls.fetch_add(1, Ordering::Relaxed);
        let scale = if self.widened.load(Ordering::Relaxed) { 2. } else { 1. };
        let mut layout = self.inner.layout_line(text, font_size * scale, runs);
        layout.font_size = font_size;
        layout
    }
    forward_inner! {
        fn all_font_names(&self) -> Vec<String>;
        fn font_id(&self, d: &Font) -> anyhow::Result<FontId>;
        fn typographic_bounds(&self, id: FontId, g: GlyphId) -> anyhow::Result<crate::Bounds<f32>>;
        fn advance(&self, id: FontId, g: GlyphId) -> anyhow::Result<crate::Size<f32>>;
        fn glyph_for_char(&self, id: FontId, ch: char) -> Option<GlyphId>;
        fn glyph_raster_bounds(&self, p: &crate::RenderGlyphParams) -> anyhow::Result<crate::Bounds<crate::DevicePixels>>;
        fn rasterize_glyph(&self, p: &crate::RenderGlyphParams, b: crate::Bounds<crate::DevicePixels>) -> anyhow::Result<(crate::Size<crate::DevicePixels>, Vec<u8>)>;
        fn glyph_blend(&self) -> crate::GlyphBlend;
    }
}

fn counting() -> (Arc<MockPlatform>, WindowTextSystem) {
    let p = Arc::new(MockPlatform::default());
    (p.clone(), WindowTextSystem::new(Arc::new(TextSystem::new(p))))
}

fn shape(window: &WindowTextSystem, text: &'static str, size: f32) -> crate::ShapedLine {
    window.shape_line(SharedString::from(text), px(size), &runs(&[text.len()]), None)
}

#[test]
fn cache_reuse_keys_ranges_truncation_and_font_invalidation() {
    // Reuse across frames + unused eviction.
    let (p, w) = counting();
    shape(&w, "best F1 · conf 0.41", 13.);
    shape(&w, "epoch 12", 13.);
    shape(&w, "best F1 · conf 0.41", 13.);
    assert_eq!(p.layout_calls(), 2);
    for _ in 0..3 {
        w.finish_frame();
        shape(&w, "best F1 · conf 0.41", 13.);
        shape(&w, "epoch 12", 13.);
    }
    assert_eq!((p.layout_calls(), w.shaped_line_count()), (2, 2));
    w.finish_frame();
    shape(&w, "other", 13.);
    w.finish_frame();
    shape(&w, "epoch 12", 13.);
    assert_eq!(p.layout_calls(), 4);

    // Key includes size, force_width, font runs (not bg alone), wrap sharing, line clamp.
    let (p, w) = counting();
    let (text, one) = (SharedString::from("abc def"), runs(&[7]));
    w.layout_line(&text, px(13.), &one, None);
    w.layout_line(&text, px(14.), &one, None);
    w.layout_line(&text, px(13.), &one, Some(px(8.)));
    w.layout_line(&text, px(13.), &[run(3, Hsla::default()), run(4, crate::red())], None);
    let mut bg = runs(&[3, 4]);
    bg[1].background_color = Some(crate::red());
    w.layout_line(&text, px(13.), &bg, None);
    for width in [30., 40., 40.] {
        w.shape_text(text.clone(), px(13.), &one, Some(px(width)), None).unwrap();
    }
    assert_eq!(p.layout_calls(), 4);

    let (p, w) = counting();
    let long = SharedString::from("alpha beta gamma delta epsilon zeta eta theta");
    let one = runs(&[long.len()]);
    let lines = |clamp| {
        w.shape_text(long.clone(), px(10.), &one, Some(px(65.)), clamp)
            .unwrap()
            .iter()
            .map(|l| l.wrap_boundaries().len() + 1)
            .sum::<usize>()
    };
    assert_eq!((lines(Some(2)), lines(Some(4)), lines(None)), (2, 4, 7));
    w.finish_frame();
    assert_eq!((lines(Some(4)), lines(Some(2)), p.layout_calls()), (4, 2, 1));
    w.finish_frame();
    assert_eq!(lines(Some(4)), 4);
    w.finish_frame();
    assert_eq!(lines(Some(2)), 2);

    // Reuse ranges + truncation + borrowed/owned Arc sharing.
    let (p, w) = counting();
    let start = w.layout_index();
    let line = shape(&w, "cached element", 13.);
    let wrapped = w.shape_text("wrapped\ntext".into(), px(13.), &runs(&[12]), Some(px(50.)), None).unwrap();
    let (end, shaped) = (w.layout_index(), p.layout_calls());
    assert_ne!(start, end);
    w.finish_frame();
    let r1_start = w.layout_index();
    w.reuse_layouts(start.clone()..end.clone());
    let r1_end = w.layout_index();
    w.reuse_layouts(start..end);
    shape(&w, "cached element", 13.);
    w.finish_frame();
    w.reuse_layouts(r1_start..r1_end);
    w.finish_frame();
    let line2 = shape(&w, "cached element", 13.);
    let wrapped2 = w.shape_text("wrapped\ntext".into(), px(13.), &runs(&[12]), Some(px(50.)), None).unwrap();
    assert!(Arc::ptr_eq(&line.layout, &line2.layout) && Arc::ptr_eq(&wrapped[0].layout, &wrapped2[0].layout));
    assert!(Arc::ptr_eq(&wrapped[1].layout, &wrapped2[1].layout) && p.layout_calls() == shaped);

    let (p, w) = counting();
    let start = w.layout_index();
    shape(&w, "kept", 13.);
    let mid = w.layout_index();
    shape(&w, "discarded", 13.);
    w.truncate_layouts(mid.clone());
    assert_eq!(w.layout_index(), mid);
    w.finish_frame();
    w.reuse_layouts(start..mid);
    w.finish_frame();
    shape(&w, "kept", 13.);
    assert_eq!(p.layout_calls(), 2);
    shape(&w, "discarded", 13.);
    assert_eq!(p.layout_calls(), 3);

    let (p, w) = counting();
    let (owned, one) = (String::from("square 0.94"), runs(&[11]));
    let first = w.layout_line(&owned, px(13.), &one, None);
    let idx = w.layout_index();
    assert!(Arc::ptr_eq(&first, &w.layout_line(&owned, px(13.), &one, None)));
    assert_eq!((w.layout_index(), p.layout_calls()), (idx, 1));
    w.finish_frame();
    assert!(Arc::ptr_eq(
        &first,
        &w.shape_line(SharedString::from(owned.clone()), px(13.), &one, None).layout
    ));
    w.finish_frame();
    w.finish_frame();
    assert!(!Arc::ptr_eq(&first, &w.layout_line(&owned, px(13.), &one, None)) && p.layout_calls() == 2);

    // Font generation invalidation.
    let ts = Arc::new(TextSystem::new(Arc::new(MockPlatform::widening())));
    let w = WindowTextSystem::new(ts.clone());
    let check = || {
        (
            shape(&w, "abc def", 10.).width,
            w.shape_text("abc def".into(), px(10.), &runs(&[7]), Some(px(50.)), None).unwrap()[0]
                .wrap_boundaries()
                .len(),
        )
    };
    assert_eq!(check(), (px(42.), 0));
    w.finish_frame();
    assert_eq!(check(), (px(42.), 0));
    ts.add_fonts(Vec::new()).unwrap();
    assert_eq!(check(), (px(84.), 1));
    w.finish_frame();
    assert_eq!(check(), (px(84.), 1));
}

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

/// Builds a manual `LineLayout` from `(font_id, &[(glyph_id, x, byte_index, is_emoji)])` runs.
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

/// Configurable `FixedTextSystem` wrapper that counts `layout_line` and `font_metrics` calls, and
/// optionally doubles glyph widths after `add_fonts`.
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
    let platform = Arc::new(MockPlatform::default());
    let window = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
    (platform, window)
}

fn shape(window: &WindowTextSystem, text: &'static str, size: f32) -> crate::ShapedLine {
    window.shape_line(SharedString::from(text), px(size), &runs(&[text.len()]), None)
}

#[test]
fn cache_reuses_across_frames_and_evicts_unused() {
    let (platform, window) = counting();
    shape(&window, "best F1 · conf 0.41", 13.);
    shape(&window, "epoch 12", 13.);
    shape(&window, "best F1 · conf 0.41", 13.);
    assert_eq!(platform.layout_calls(), 2, "repeat within frame is a hit");
    window.finish_frame();

    for _ in 0..3 {
        shape(&window, "best F1 · conf 0.41", 13.);
        shape(&window, "epoch 12", 13.);
        window.finish_frame();
    }
    assert_eq!((platform.layout_calls(), window.shaped_line_count()), (2, 2));

    let (platform, window) = counting();
    shape(&window, "a", 13.);
    window.finish_frame();
    shape(&window, "b", 13.);
    window.finish_frame();
    shape(&window, "a", 13.);
    assert_eq!(platform.layout_calls(), 3);
}

#[test]
fn cache_key_includes_size_runs_wrap_clamp_and_force_width() {
    let (platform, window) = counting();
    let text = SharedString::from("abc def");
    let one = runs(&[7]);
    window.layout_line(&text, px(13.), &one, None);
    window.layout_line(&text, px(14.), &one, None);
    window.layout_line(&text, px(13.), &one, Some(px(8.)));
    let two = vec![run(3, Hsla::default()), run(4, crate::red())];
    window.layout_line(&text, px(13.), &two, None);
    assert_eq!(platform.layout_calls(), 4);
    let mut bg = runs(&[3, 4]);
    bg[1].background_color = Some(crate::red());
    window.layout_line(&text, px(13.), &bg, None);
    assert_eq!(platform.layout_calls(), 4, "background alone does not split font runs");

    for w in [30., 40., 40.] {
        window.shape_text(text.clone(), px(13.), &one, Some(px(w)), None).unwrap();
    }
    assert_eq!(platform.layout_calls(), 4, "wrapped widths share one unwrapped layout");

    let (platform, window) = counting();
    let text = SharedString::from("alpha beta gamma delta epsilon zeta eta theta");
    let one = runs(&[text.len()]);
    let lines = |clamp| {
        window
            .shape_text(text.clone(), px(10.), &one, Some(px(65.)), clamp)
            .unwrap()
            .iter()
            .map(|l| l.wrap_boundaries().len() + 1)
            .sum::<usize>()
    };
    assert_eq!((lines(Some(2)), lines(Some(4)), lines(None)), (2, 4, 7));
    window.finish_frame();
    assert_eq!((lines(Some(4)), lines(Some(2))), (4, 2));
    assert_eq!(platform.layout_calls(), 1);
    window.finish_frame();
    assert_eq!(lines(Some(4)), 4);
    window.finish_frame();
    assert_eq!(lines(Some(2)), 2);
}

#[test]
fn cache_reuse_ranges_truncation_and_borrowed_sharing() {
    let (platform, window) = counting();
    let start = window.layout_index();
    let line = shape(&window, "cached element", 13.);
    let wrapped =
        window.shape_text("wrapped\ntext".into(), px(13.), &runs(&[12]), Some(px(50.)), None).unwrap();
    let end = window.layout_index();
    assert_ne!(start, end);
    let shaped = platform.layout_calls();
    window.finish_frame();

    // Duplicate reuse + direct hit in frame 2, then reuse across frame 3.
    let r1_start = window.layout_index();
    window.reuse_layouts(start.clone()..end.clone());
    let r1_end = window.layout_index();
    window.reuse_layouts(start..end);
    shape(&window, "cached element", 13.);
    window.finish_frame();

    window.reuse_layouts(r1_start..r1_end);
    window.finish_frame();

    let line2 = shape(&window, "cached element", 13.);
    let wrapped2 =
        window.shape_text("wrapped\ntext".into(), px(13.), &runs(&[12]), Some(px(50.)), None).unwrap();
    assert!(Arc::ptr_eq(&line.layout, &line2.layout));
    assert!(Arc::ptr_eq(&wrapped[0].layout, &wrapped2[0].layout));
    assert!(Arc::ptr_eq(&wrapped[1].layout, &wrapped2[1].layout));
    assert_eq!(platform.layout_calls(), shaped);

    // Truncated layouts are not carried over by reuse.
    let (platform, window) = counting();
    let start = window.layout_index();
    shape(&window, "kept", 13.);
    let mid = window.layout_index();
    shape(&window, "discarded", 13.);
    window.truncate_layouts(mid.clone());
    assert_eq!(window.layout_index(), mid);
    window.finish_frame();
    window.reuse_layouts(start..mid);
    window.finish_frame();
    shape(&window, "kept", 13.);
    assert_eq!(platform.layout_calls(), 2);
    shape(&window, "discarded", 13.);
    assert_eq!(platform.layout_calls(), 3);

    // Borrowed layout_line and shape_line share the exact Arc across frames, then evict on skipped frame.
    let (platform, window) = counting();
    let owned = String::from("square 0.94");
    let one = runs(&[owned.len()]);
    let first = window.layout_line(&owned, px(13.), &one, None);
    let idx = window.layout_index();
    assert!(Arc::ptr_eq(&first, &window.layout_line(&owned, px(13.), &one, None)));
    assert_eq!((window.layout_index(), platform.layout_calls()), (idx, 1));
    window.finish_frame();
    let shaped = window.shape_line(SharedString::from(owned.clone()), px(13.), &one, None);
    assert!(Arc::ptr_eq(&first, &shaped.layout) && platform.layout_calls() == 1);
    window.finish_frame();
    window.finish_frame();
    assert!(!Arc::ptr_eq(&first, &window.layout_line(&owned, px(13.), &one, None)));
    assert_eq!(platform.layout_calls(), 2);
}

#[test]
fn layouts_from_before_fonts_were_added_are_not_reused() {
    let text_system = Arc::new(TextSystem::new(Arc::new(MockPlatform::widening())));
    let window = WindowTextSystem::new(text_system.clone());
    let text = SharedString::from("abc def");
    let check = || {
        let w = shape(&window, "abc def", 10.).width;
        let wraps = window.shape_text(text.clone(), px(10.), &runs(&[7]), Some(px(50.)), None).unwrap()[0]
            .wrap_boundaries()
            .len();
        (w, wraps)
    };
    assert_eq!(check(), (px(42.), 0));
    window.finish_frame();
    assert_eq!(check(), (px(42.), 0));
    text_system.add_fonts(Vec::new()).unwrap();
    assert_eq!(check(), (px(84.), 1));
    window.finish_frame();
    assert_eq!(check(), (px(84.), 1));
}

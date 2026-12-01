//! Canvas text painting, width measurement, and ellipsis fitting.

use std::sync::Arc;

use folo_ui::{
    App, Font, FontFeatures, Hsla, Pixels, Point, ShapedLine, SharedString, TextRun, Window, point, px,
};

use crate::theme::{MONO, SANS};

fn tnum_sans() -> Font {
    Font { features: FontFeatures(Arc::new(vec![("tnum".into(), 1)])), ..folo_ui::font(SANS) }
}

fn shape(window: &mut Window, text: &str, size_px: f32, font: Font, color: Hsla) -> ShapedLine {
    let run = TextRun {
        len: text.len(),
        font,
        color,
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    window.text_system().shape_line(SharedString::from(text.to_string()), px(size_px), &[run], None)
}

pub fn paint_text(
    window: &mut Window,
    cx: &mut App,
    text: &str,
    origin: Point<Pixels>,
    color: Hsla,
    size_px: f32,
    align_right: bool,
) -> Pixels {
    let line = shape(window, text, size_px, tnum_sans(), color);
    let w = line.width;
    let o = if align_right { point(origin.x - w, origin.y) } else { origin };
    let _ = line.paint(o, px(size_px + 4.), window, cx);
    w
}

/// Width of `text` in Geist Mono at `size_px` (with fallbacks).
pub fn mono_width(window: &mut Window, text: &str, size_px: f32) -> Pixels {
    shape(window, text, size_px, folo_ui::font(MONO), folo_ui::black()).width
}

pub fn text_width(window: &mut Window, text: &str, size_px: f32) -> Pixels {
    shape(window, text, size_px, tnum_sans(), folo_ui::black()).width
}

/// Fit `text` inside `max_w` (trimming with `"…"` if needed), or `None` if nothing fits.
pub fn elide_text(window: &mut Window, text: &str, size_px: f32, max_w: Pixels) -> Option<String> {
    if max_w <= px(0.) || text.is_empty() {
        return None;
    }
    if text_width(window, text, size_px) <= max_w {
        return Some(text.to_string());
    }
    if text_width(window, "…", size_px) > max_w {
        return None;
    }
    let boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let (mut lo, mut hi) = (0usize, boundaries.len());
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let end = boundaries.get(mid).copied().unwrap_or(text.len());
        if text_width(window, &format!("{}…", text[..end].trim_end()), size_px) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let prefix = (lo > 0).then(|| text[..boundaries.get(lo).copied().unwrap_or(text.len())].trim_end())?;
    (!prefix.is_empty()).then(|| format!("{prefix}…"))
}

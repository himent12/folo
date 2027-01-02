//! Style integration tests (one binary): `Styled`/refinement/taffy, painting/media/easing, and paths.

use folo_ui::{
    Bounds, ContentMask, Pixels, Point, Refineable, ScaledPixels, Style, StylePaint, StyleRefinement, point,
    px, size,
};

mod paint;
mod path;
mod styled;

pub fn sp(v: f32) -> ScaledPixels {
    v.into()
}

pub fn p(x: f32, y: f32) -> Point<Pixels> {
    point(px(x), px(y))
}

pub fn lbounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
    Bounds::new(p(x, y), size(px(w), px(h)))
}

pub fn sbounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(sp(x), sp(y)), size(sp(w), sp(h)))
}

pub fn paint_cx(scale_factor: f32, opacity: f32) -> StylePaint {
    StylePaint {
        rem_size: px(16.),
        scale_factor,
        opacity,
        content_mask: ContentMask { bounds: lbounds(0., 0., 1000., 1000.) },
    }
}

/// Builds a `Style` refined from `StyleRefinement::default()` by `f`.
pub fn refined(f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Style {
    Style::default().refined(f(StyleRefinement::default()))
}

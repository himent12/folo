//! Scroll chrome: overlay thumb geometry/painting and top/bottom edge fades.

use std::time::{Duration, Instant};

use folo_ui::{Bounds, Hsla, Pixels, ScrollHandle, fill, point, px, size};

use super::ui_ext::LayoutExt;
use crate::theme::Theme;

/// Geometry of a scroll container's thumb (`None` when nothing overflows).
#[derive(Clone, Copy)]
pub struct ThumbGeo {
    pub top: Pixels,
    pub right: Pixels,
    pub h: Pixels,
    pub thumb: Pixels,
    pub y: Pixels,
    pub max: Pixels,
}

impl ThumbGeo {
    pub fn of(handle: &ScrollHandle) -> Option<Self> {
        let (b, max) = (handle.bounds(), handle.max_offset().height);
        let h = b.size.height;
        if max <= px(0.5) || h <= px(8.) {
            return None;
        }
        let thumb = (h * (h / (h + max))).max(px(28.)).min(h);
        let off = (-handle.offset().y).clamp(px(0.), max);
        Some(Self { top: b.top(), right: b.right(), h, thumb, y: b.top() + (h - thumb) * (off / max), max })
    }
}

/// Paint the overlay scroll thumb while dragged, hovered, or recently scrolled.
pub fn paint_thumb(
    t: &Theme,
    handle: &ScrollHandle,
    hot: bool,
    window: &mut folo_ui::Window,
    cx: &folo_ui::App,
) {
    let Some(g) = ThumbGeo::of(handle) else { return };
    let scrolled = recently_scrolled(handle, cx.background_executor().now());
    let over = handle.bounds().contains(&window.mouse_position());
    if !(hot || over || scrolled) {
        return;
    }
    let bounds = Bounds::new(point(g.right - px(6.), g.y + px(2.)), size(px(4.), g.thumb - px(4.)));
    if !bounds.intersects(&window.content_mask().bounds) {
        return;
    }
    if scrolled && !hot && !over {
        window.request_animation_frame();
    }
    let color = crate::theme::alpha(t.text_tertiary, if hot { 1.0 } else { 0.8 });
    window.paint_quad(fill(bounds, color).corner_radii(px(2.)));
}

type ScrollSeen = ((f32, f32), f32, Instant);

thread_local! {
    static SCROLLED: std::cell::RefCell<Vec<ScrollSeen>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Paint-time top/bottom edge fades over scrollable content past the viewport edge.
pub fn scroll_edges(
    handle: &ScrollHandle,
    bg: Hsla,
    inset: f32,
    radius: f32,
) -> impl Iterator<Item = folo_ui::Canvas<()>> {
    let h = handle.clone();
    let painter = folo_ui::canvas(
        |_, _, _| (),
        move |b, _, window, _| {
            let y = h.offset().y;
            let (inset, r) = (px(inset), px(radius));
            let w = b.size.width - inset * 2.;
            let mut paint_fade = |top: bool| {
                let at = if top { b.top() + inset } else { b.bottom() - inset - px(24.) };
                let corners = if top {
                    folo_ui::Corners { top_left: r, top_right: r, ..Default::default() }
                } else {
                    folo_ui::Corners { bottom_left: r, bottom_right: r, ..Default::default() }
                };
                window.paint_quad(folo_ui::quad(
                    Bounds::new(point(b.left() + inset, at), size(w, px(24.))),
                    corners,
                    folo_ui::linear_gradient(
                        if top { 180. } else { 0. },
                        folo_ui::linear_color_stop(bg, 0.25),
                        folo_ui::linear_color_stop(crate::theme::alpha(bg, 0.), 1.),
                    ),
                    px(0.),
                    folo_ui::transparent_black(),
                    folo_ui::BorderStyle::default(),
                ));
            };
            if y < px(-1.) {
                paint_fade(true);
            }
            if h.max_offset().height + y > px(1.) {
                paint_fade(false);
            }
        },
    );
    std::iter::once(painter.inset_fill())
}

fn recently_scrolled(handle: &ScrollHandle, now: Instant) -> bool {
    let b = handle.bounds();
    let key = (f32::from(b.origin.x), f32::from(b.origin.y));
    let y = f32::from(handle.offset().y);
    SCROLLED.with(|s| {
        let mut s = s.borrow_mut();
        match s.iter_mut().find(|(k, _, _)| *k == key) {
            Some(e) if (e.1 - y).abs() > 0.5 && y.abs() < 0.5 => {
                *e = (key, y, now - Duration::from_secs(1));
                false
            }
            Some(e) if (e.1 - y).abs() > 0.5 => {
                *e = (key, y, now);
                true
            }
            Some(e) => now.duration_since(e.2) < Duration::from_millis(800),
            None => {
                s.push((key, y, now - Duration::from_secs(1)));
                if s.len() > 64 {
                    s.remove(0);
                }
                false
            }
        }
    })
}

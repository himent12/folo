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

/// Paint the overlay scroll thumb. Overflowing dialogs keep a quieter thumb at rest.
pub fn paint_thumb(
    t: &Theme,
    handle: &ScrollHandle,
    hot: bool,
    persistent: bool,
    window: &mut folo_ui::Window,
    cx: &folo_ui::App,
) {
    let Some(g) = ThumbGeo::of(handle) else { return };
    let scrolled = recently_scrolled(handle, cx.background_executor().now());
    let over = handle.bounds().contains(&window.mouse_position());
    if !(persistent || hot || over || scrolled) {
        return;
    }
    let bounds = Bounds::new(point(g.right - px(6.), g.y + px(2.)), size(px(4.), g.thumb - px(4.)));
    if !bounds.intersects(&window.content_mask().bounds) {
        return;
    }
    if scrolled && !hot && !over {
        window.request_animation_frame();
    }
    let opacity = if hot {
        1.0
    } else if over || scrolled {
        0.8
    } else {
        0.55
    };
    let color = crate::theme::alpha(t.text_tertiary, opacity);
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
            let depth = px(14.);
            let mut paint_fade = |top: bool| {
                let at = if top { b.top() + inset } else { b.bottom() - inset - depth };
                let corners = if top {
                    folo_ui::Corners { top_left: r, top_right: r, ..Default::default() }
                } else {
                    folo_ui::Corners { bottom_left: r, bottom_right: r, ..Default::default() }
                };
                window.paint_quad(folo_ui::quad(
                    Bounds::new(point(b.left() + inset, at), size(w, depth)),
                    corners,
                    folo_ui::linear_gradient(
                        if top { 180. } else { 0. },
                        folo_ui::linear_color_stop(bg, 0.),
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

#[cfg(test)]
mod tests {
    use super::*;
    use folo_ui::{
        AnyWindowHandle, AppContext, Context, Framebuffer, HeadlessApp, InteractiveElement, IntoElement,
        ParentElement, Render, StatefulInteractiveElement, Styled, Window, div,
    };

    struct View {
        scroll: ScrollHandle,
        clip: f32,
        persistent: bool,
    }

    impl Render for View {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let (t, paint, persistent) = (crate::theme::theme(cx), self.scroll.clone(), self.persistent);
            div().size_full().bg(t.bg_app).child(
                div().w_full().h(px(self.clip)).overflow_hidden().child(
                    div()
                        .absolute()
                        .left(px(40.))
                        .top(px(40.))
                        .w(px(100.))
                        .h(px(60.))
                        .child(
                            div()
                                .id("list")
                                .size_full()
                                .overflow_y_scroll()
                                .track_scroll(&self.scroll)
                                .children((0..10).map(|_| div().h(px(30.)).flex_none())),
                        )
                        .child(
                            folo_ui::canvas(
                                |_, _, _| (),
                                move |_, _, w, cx| paint_thumb(&t, &paint, false, persistent, w, cx),
                            )
                            .absolute()
                            .size_full(),
                        ),
                ),
            )
        }
    }

    fn thumb_shown(frame: &Framebuffer) -> bool {
        let at = |x: u32, y: u32| frame.pixels[(y * frame.width + x) as usize];
        let bg = at(136, 20);
        (40..100).any(|y| at(136, y) != bg)
    }

    fn step_frames(app: &mut HeadlessApp, window: AnyWindowHandle, count: usize) {
        for _ in 0..count {
            app.advance_clock(Duration::from_millis(50));
            app.frame(window);
        }
    }

    #[test]
    fn overflowing_dialog_keeps_a_thumb_without_an_animation_loop() {
        let (mut app, window, _) = super::super::open_headless(1.0, false, |_| View {
            scroll: ScrollHandle::new(),
            clip: 120.,
            persistent: true,
        });
        step_frames(&mut app, window, 20);
        assert!(thumb_shown(app.frame(window)));
        assert!(!app.wants_frame(window));
    }

    #[test]
    fn thumb_hides_on_clock_and_idles_when_clipped() {
        let scroll = ScrollHandle::new();
        let h = scroll.clone();
        let (mut app, window, _) =
            super::super::open_headless(1.0, false, |_| View { scroll: h, clip: 120., persistent: false });
        assert!(!thumb_shown(app.frame(window)));
        scroll.set_offset(point(px(0.), px(-120.)));
        app.update(|cx| cx.update_window(window, |_, w, _| w.refresh())).unwrap();
        assert!(thumb_shown(app.frame(window)));
        step_frames(&mut app, window, 14);
        assert!(thumb_shown(app.frame(window)));
        step_frames(&mut app, window, 4);
        assert!(!thumb_shown(app.frame(window)) && !app.wants_frame(window));

        let scroll2 = ScrollHandle::new();
        let h2 = scroll2.clone();
        let (mut app2, w2, view) =
            super::super::open_headless(1.0, false, |_| View { scroll: h2, clip: 20., persistent: false });
        app2.frame(w2);
        scroll2.set_offset(point(px(0.), px(-120.)));
        app2.update(|cx| cx.update_window(w2, |_, w, _| w.refresh())).unwrap();
        app2.frame(w2);
        assert!(!app2.wants_frame(w2));
        app2.advance_clock(Duration::from_millis(300));
        app2.update(|cx| view.update(cx, |v, cx| (v.clip = 120., cx.notify())));
        assert!(thumb_shown(app2.frame(w2)) && app2.wants_frame(w2));
        step_frames(&mut app2, w2, 12);
        assert!(!thumb_shown(app2.frame(w2)) && !app2.wants_frame(w2));
    }
}

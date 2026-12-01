//! Verifies overlay scroll thumb timing on the executor clock and clipped-thumb frame idling.

use std::time::Duration;

use folo_ui::{
    AnyWindowHandle, AppContext, Context, Framebuffer, HeadlessApp, InteractiveElement, IntoElement,
    ParentElement, Render, ScrollHandle, StatefulInteractiveElement, Styled, Window, div, point, px,
};

struct View {
    scroll: ScrollHandle,
    clip: f32,
}

impl Render for View {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = crate::theme::theme(cx);
        let paint = self.scroll.clone();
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
                            move |_, _, w, cx| super::paint_thumb(&t, &paint, false, w, cx),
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
fn the_thumb_hides_on_the_executor_s_clock() {
    let scroll = ScrollHandle::new();
    let h = scroll.clone();
    let (mut app, window, _) = super::open_headless(1.0, false, |_| View { scroll: h, clip: 120. });
    assert!(!thumb_shown(app.frame(window)));
    scroll.set_offset(point(px(0.), px(-120.)));
    app.update(|cx| cx.update_window(window, |_, w, _| w.refresh())).unwrap();
    assert!(thumb_shown(app.frame(window)));
    step_frames(&mut app, window, 14);
    assert!(thumb_shown(app.frame(window)));
    step_frames(&mut app, window, 4);
    assert!(!thumb_shown(app.frame(window)) && !app.wants_frame(window));
}

#[test]
fn a_thumb_out_of_view_asks_for_no_frames() {
    let scroll = ScrollHandle::new();
    let h = scroll.clone();
    let (mut app, window, view) = super::open_headless(1.0, false, |_| View { scroll: h, clip: 20. });
    app.frame(window);
    scroll.set_offset(point(px(0.), px(-120.)));
    app.update(|cx| cx.update_window(window, |_, w, _| w.refresh())).unwrap();
    app.frame(window);
    assert!(!app.wants_frame(window));
    app.advance_clock(Duration::from_millis(300));
    app.update(|cx| view.update(cx, |v, cx| (v.clip = 120., cx.notify())));
    assert!(thumb_shown(app.frame(window)) && app.wants_frame(window));
    step_frames(&mut app, window, 12);
    assert!(!thumb_shown(app.frame(window)) && !app.wants_frame(window));
}

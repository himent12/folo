//! Verifies opacity-only animations match legacy `with_animation` frames byte for byte.

use std::time::Duration;

use folo_ui::{
    Animation, AnimationExt, AnyElement, AppContext, Context, HeadlessApp, IntoElement, ParentElement,
    Render, SharedString, Styled, Window, div, px,
};

use super::ui_ext::LayoutExt;
use crate::theme::radius;

struct View {
    old: bool,
}

impl Render for View {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = crate::theme::theme(cx);
        let panel =
            div().p(px(12.)).bg(t.bg_raised).border_1().border_color(t.line_subtle).child("Appearing");
        let (dot, panel, skeleton): (AnyElement, AnyElement, AnyElement) = if self.old {
            (
                div()
                    .size(px(9.))
                    .flex_none()
                    .rounded_full()
                    .bg(t.accent_solid)
                    .with_animation(
                        folo_ui::ElementId::Name("breathe-run".into()),
                        Animation::new(Duration::from_millis(2400)).repeat(),
                        |d, p| d.opacity(0.7 + 0.3 * (p * std::f32::consts::TAU).cos()),
                    )
                    .into_any_element(),
                panel
                    .with_animation(
                        SharedString::from("in"),
                        Animation::new(Duration::from_millis(160)).with_easing(folo_ui::ease_out_quint()),
                        |d, p| d.opacity(p),
                    )
                    .into_any_element(),
                div()
                    .size_full()
                    .rounded(px(radius::SM))
                    .bg(t.bg_active)
                    .with_animation(
                        folo_ui::ElementId::Name("skel-s".into()),
                        Animation::new(Duration::from_millis(1400)).repeat(),
                        |d, p| d.opacity(0.55 + 0.45 * ((p * std::f32::consts::TAU).sin() * 0.5 + 0.5)),
                    )
                    .into_any_element(),
            )
        } else {
            (
                super::dot(t.accent_solid, 9., true, "run"),
                super::appear(panel, "in"),
                super::skeleton(&t, "s"),
            )
        };
        div()
            .size_full()
            .p(px(10.))
            .col()
            .gap(px(8.))
            .bg(t.bg_app)
            .text_color(t.text_primary)
            .child(dot)
            .child(panel)
            .child(div().w(px(80.)).h(px(20.)).child(skeleton))
    }
}

#[test]
fn the_app_s_opacity_animations_look_as_they_did() {
    let _reduce_motion = super::motion::override_reduce_motion_for_test(false);
    let (mut old, old_window, _) = super::open_headless(1.5, true, |_| View { old: true });
    let (mut new, new_window, _) = super::open_headless(1.5, true, |_| View { old: false });
    let mut shown = old.frame(old_window).clone();
    assert!(new.frame(new_window) == &shown);
    let frame_num = |app: &mut HeadlessApp| {
        app.update(|cx| cx.update_window(new_window, |_, w, _| w.last_frame_times().frame)).unwrap()
    };
    let mut redraws = 0;
    for step in 1..=120 {
        old.advance_clock(Duration::from_millis(23));
        new.advance_clock(Duration::from_millis(23));
        let expected = old.frame(old_window).clone();
        assert!(!new.is_dirty(new_window));
        let before = frame_num(&mut new);
        let frame = new.frame(new_window).clone();
        if frame_num(&mut new) != before {
            shown = expected;
            redraws += 1;
        }
        assert!(frame == shown, "frame at {} ms", step * 23);
    }
    assert!(redraws > 60, "{redraws} redraws");
}

//! Inline search field with leading search icon, focus ring, and clear button when non-empty.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Entity, Focusable, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    ParentElement, SharedString, Styled, Window, div, px,
};

use crate::app::{FoloApp, act, focus_ring};
use crate::input::TextInput;
use crate::theme::{radius, size as tsize, theme, ty};
use crate::ui::icon;
use crate::ui::ui_ext::LayoutExt;

impl FoloApp {
    pub fn search_field(
        &self,
        key: &str,
        input: Entity<TextInput>,
        width: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let fh = input.read(cx).focus_handle(cx);
        let ring = self.ring(&fh, window);
        let clear = (!input.read(cx).text().is_empty()).then(|| {
            let (to_clear, clear_key) = (input.clone(), format!("{key}-clear"));
            let el = div()
                .id(SharedString::from(clear_key.clone()))
                .size(px(20.))
                .center()
                .flex_none()
                .rounded(px(radius::SM))
                .cursor_pointer()
                .hover(|s| s.bg(t.bg_hover))
                .child(icon("icons/x.svg", 12., t.text_tertiary));
            self.bind_with_tip(
                el,
                &clear_key,
                radius::SM,
                "Clear search",
                20.,
                window,
                cx,
                act(move |_, w, cx| {
                    to_clear.update(cx, |i, cx| i.set_text("", cx));
                    w.focus(&to_clear.read(cx).focus_handle(cx));
                    cx.notify();
                }),
            )
            .into_any_element()
        });
        let focus_fh = fh.clone();
        div()
            .relative()
            .w(px(width))
            .h(px(tsize::CONTROL_MD))
            .px(px(10.))
            .row()
            .flex_none()
            .gap(px(6.))
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(if fh.is_focused(window) { t.accent_line } else { t.line_control })
            .cursor_text()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |_, _: &MouseDownEvent, w, cx| (w.focus(&focus_fh), cx.notify()).0),
            )
            .when(ring, |d| d.child(focus_ring(&t, radius::MD)))
            .child(icon("icons/search.svg", 14., t.text_tertiary))
            .child(div().flex_1().min_w_0().text_size(px(ty::SM.size)).child(input))
            .when_some(clear, |d, c| d.child(c))
            .into_any_element()
    }
}

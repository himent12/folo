//! Scroll chrome: draggable overlay thumb and top/bottom edge fades.

use folo_ui::{
    AnyElement, Context, Hsla, InteractiveElement, IntoElement, MouseButton, ParentElement, Styled, div, px,
};

use crate::app::FoloApp;
use crate::theme::theme;

impl FoloApp {
    /// Draggable overlay scroll thumb (click on track jumps to pointer).
    pub fn scrollbar(&self, handle: folo_ui::ScrollHandle, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let paint = handle.clone();
        let hot = self.scroll_drag.as_ref().is_some_and(|(h, _, _)| h.ptr_eq(&handle));
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .right_0()
            .w(px(12.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &folo_ui::MouseDownEvent, _, cx| {
                    let Some(g) = crate::ui::ThumbGeo::of(&handle) else { return };
                    if ev.position.y < g.y || ev.position.y > g.y + g.thumb {
                        let travel = (g.h - g.thumb).max(px(1.));
                        let at = ((ev.position.y - g.top - g.thumb / 2.) / travel).clamp(0., 1.);
                        handle.set_offset(folo_ui::point(handle.offset().x, -(g.max * at)));
                    }
                    if !handle.ptr_eq(&this.menu_scroll) {
                        this.close_menus();
                    }
                    if handle.ptr_eq(&this.grid_scroll.0.borrow().base_handle) {
                        this.ds_scroll_anchor = None;
                    }
                    this.scroll_drag = Some((handle.clone(), ev.position.y, -handle.offset().y));
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .child(
                folo_ui::canvas(
                    |_, _, _| (),
                    move |_, _, w, cx| crate::ui::paint_thumb(&t, &paint, hot, w, cx),
                )
                .size_full(),
            )
            .into_any_element()
    }

    /// Edge fades plus overlay scroll thumb for a `relative` scroll container wrapper.
    pub fn scroll_chrome(
        &self,
        handle: folo_ui::ScrollHandle,
        bg: Hsla,
        inset: f32,
        radius: f32,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let mut v: Vec<AnyElement> =
            crate::ui::scroll_edges(&handle, bg, inset, radius).map(IntoElement::into_any_element).collect();
        v.push(self.scrollbar(handle, cx));
        v
    }
}

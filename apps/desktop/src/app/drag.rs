//! Window-wide pointer drags continuing outside their originating element: sliders, scroll thumbs,
//! image pans, and label-editor box drawing/transforms.

use folo_ui::{
    AnyElement, Context, DispatchPhase, IntoElement, MouseButton, MouseMoveEvent, MouseUpEvent, Styled,
    Window, canvas, point, px,
};

use super::FoloApp;

impl FoloApp {
    /// Captures move and left-button-up events across the window (even above `.occlude()` overlays).
    pub(crate) fn drag_tracker(cx: &mut Context<Self>) -> AnyElement {
        let view = cx.entity().downgrade();
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let move_view = view.clone();
                window.on_mouse_event(move |ev: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture {
                        let _ = move_view.update(cx, |this: &mut Self, cx| this.on_drag_move(ev, window, cx));
                    }
                });
                let up_view = view.clone();
                window.on_mouse_event(move |ev: &MouseUpEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture && ev.button == MouseButton::Left {
                        let _ = up_view.update(cx, |this: &mut Self, cx| this.on_drag_end(ev, window, cx));
                    }
                });
            },
        )
        .absolute()
        .into_any_element()
    }

    fn finish_slider_drag(&mut self, cx: &mut Context<Self>) {
        if let Some(d) = self.drag.take() {
            if d.id == "play-iou" {
                self.on_play_iou_changed(cx);
            }
            cx.notify();
        }
    }

    pub fn on_drag_move(&mut self, ev: &MouseMoveEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if !self.pointer_moved {
            self.pointer_moved = true;
            cx.notify();
        }
        let left_down = ev.pressed_button == Some(MouseButton::Left);
        if self.scroll_drag.is_some() {
            if !left_down {
                self.scroll_drag = None;
                return cx.notify();
            }
            if let Some((handle, y0, off0)) = self.scroll_drag.as_ref()
                && let Some(g) = crate::ui::ThumbGeo::of(handle)
            {
                let travel = (g.h - g.thumb).max(px(1.));
                let to = (*off0 + (ev.position.y - *y0) * (g.max / travel)).clamp(px(0.), g.max);
                handle.set_offset(point(handle.offset().x, -to));
                cx.notify();
            }
            return;
        }
        if self.label.editor.transforming.is_some() {
            if left_down {
                self.update_label_box_transform(ev.position, cx);
            } else {
                self.finish_label_box_transform(cx);
            }
            return;
        }
        if self.label.editor.drawing.is_some() {
            if left_down {
                self.update_label_box_draw(ev.position, cx);
            } else {
                self.finish_label_box_draw(cx);
            }
            return;
        }
        let Some(id) = self.drag.as_ref().map(|d| d.id) else { return };
        if !left_down {
            return self.finish_slider_drag(cx);
        }
        let Some(b) = self.slider_bounds.borrow().get(id).copied().filter(|b| b.size.width > px(0.)) else {
            return;
        };
        let frac = ((ev.position.x - b.left()) / b.size.width).clamp(0.0, 1.0);
        self.set_slider(id, frac, cx);
    }

    pub(super) fn on_drag_end(&mut self, ev: &MouseUpEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if self.scroll_drag.take().is_some()
            | self.play_drag.take().is_some()
            | self.inspector.as_mut().is_some_and(|i| i.drag_from.take().is_some())
        {
            cx.notify();
        }
        if self.label.editor.transforming.is_some() {
            self.update_label_box_transform(ev.position, cx);
            self.finish_label_box_transform(cx);
        }
        if self.label.editor.drawing.is_some() {
            self.update_label_box_draw(ev.position, cx);
            self.finish_label_box_draw(cx);
        }
        self.finish_slider_drag(cx);
    }
}

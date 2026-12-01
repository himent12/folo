//! Focus and activation: making an element a Tab stop activatable by click, Enter and Space.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    ClickEvent, Context, Div, InteractiveElement, KeyDownEvent, ParentElement, Stateful,
    StatefulInteractiveElement, Styled, Window,
};

use super::tooltip::{focus_tip, tip};
use crate::app::{Action, FoloApp, focus_ring};
use crate::theme::theme;

/// True when Ctrl, Alt, or Platform modifier is held on `ev`.
pub(super) fn has_cmd_mods(ev: &KeyDownEvent) -> bool {
    let m = &ev.keystroke.modifiers;
    m.control || m.alt || m.platform
}

impl FoloApp {
    /// Make `el` focusable and activatable by click, Enter and Space.
    pub fn bind(
        &self,
        el: Stateful<Div>,
        key: &str,
        radius_px: f32,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let t = theme(cx);
        self.bind_ring(el, key, radius_px, t.focus, window, cx, action)
    }

    /// [`Self::bind`] plus a hover tooltip and matching keyboard focus tip.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_with_tip(
        &self,
        el: Stateful<Div>,
        key: &str,
        radius_px: f32,
        tip_text: &'static str,
        below: f32,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let ring = self.ring(&self.fh(key.to_string(), cx), window);
        let el = el.tooltip(tip(tip_text, None)).when(ring, |d| d.child(focus_tip(&t, tip_text, below)));
        self.bind(el, key, radius_px, window, cx, action)
    }

    /// [`Self::bind`] with a custom focus ring colour.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_ring(
        &self,
        el: Stateful<Div>,
        key: &str,
        radius_px: f32,
        ring_color: folo_ui::Hsla,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let fh = self.fh(key.to_string(), cx);
        let ring = self.ring(&fh, window);
        let t = theme(cx);
        let on_click = action.clone();
        let click_fh = fh.clone();
        el.track_focus(&fh)
            .relative()
            .on_click(cx.listener(move |this, ev: &ClickEvent, window, cx| {
                if ev.is_keyboard() {
                    return;
                }
                window.focus(&click_fh);
                on_click(this, window, cx);
                cx.stop_propagation();
                cx.notify();
            }))
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, window, cx| {
                if matches!(ev.keystroke.key.as_str(), "enter" | "space") && !has_cmd_mods(ev) {
                    action(this, window, cx);
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .when(ring, |d| d.child(focus_ring(&t, radius_px).border_color(ring_color)))
    }
}

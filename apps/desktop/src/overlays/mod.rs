//! Overlays drawn above the page: command palette, dialogs, the image inspector and toasts.

mod cloud_dialogs;
mod confirm;
mod inspector;
mod new_run;
mod new_run_compute;
mod new_run_footer;
mod palette;
mod synth;
mod toasts;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, App, Context, DispatchPhase, Div, Entity, Focusable, FontWeight, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseUpEvent, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, canvas, div, px,
};

use crate::app::{Action, FoloApp};
use crate::controls::Btn;
use crate::input::TextInput;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

pub use confirm::closing_stops;
pub use new_run_footer::estimate_arch;

/// Guards overlays and the page underneath against taking the remaining presses of the click
/// (double-/triple-click) that opened or closed an overlay, tracked via `MouseDownEvent::click_count`.
#[derive(Default)]
pub struct OverlayPresses {
    top: Option<&'static str>,
    pointer: Option<usize>,
    opened_by: Option<usize>,
    closed_by: Option<usize>,
}

impl OverlayPresses {
    /// A press (`down`) or release is being handled, before any element sees it (`press_tracker`).
    pub fn pointer(&mut self, click_count: usize, down: bool) {
        if down {
            self.opened_by.take_if(|n| click_count <= *n);
            self.closed_by.take_if(|n| click_count <= *n);
        }
        self.pointer = Some(click_count);
    }

    /// The overlay on top this frame: one that came up since the last frame is guarded only when a
    /// press or release was handled meanwhile.
    pub fn shown(&mut self, top: Option<&'static str>) {
        if self.top != top {
            if top.is_some() {
                self.closed_by = None;
            }
            self.top = top;
            self.opened_by = top.and(self.pointer);
        }
        self.pointer = None;
    }

    /// A press or release of `click_count` finished dispatching with `was_open` -> `open`.
    pub fn dispatched(&mut self, click_count: usize, was_open: bool, open: bool) {
        if was_open && !open {
            self.closed_by = Some(click_count);
        }
    }

    /// Whether the overlay on top takes a press with this click count.
    pub fn admits(&self, click_count: usize) -> bool {
        self.opened_by.is_none_or(|n| click_count <= n)
    }

    /// Whether the page takes a press with this click count.
    pub fn page_admits(&self, click_count: usize) -> bool {
        self.closed_by.is_none_or(|n| click_count <= n)
    }
}

/// Flex column with vertical `gap` (zero extra wrapper `Div`).
pub(super) fn vstack(gap: f32) -> Div {
    div().flex().flex_col().gap(px(gap))
}

/// Vertically centered flex row with horizontal `gap` (zero extra wrapper `Div`).
pub(super) fn hstack(gap: f32) -> Div {
    div().flex().items_center().gap(px(gap))
}

/// Full-window absolute overlay layer.
pub(super) fn fill_layer() -> Div {
    div().absolute().top_0().left_0().size_full()
}

/// Two equal-width columns (`flex`, `gap 16`).
pub(super) fn two_col(a: impl IntoElement, b: impl IntoElement) -> Div {
    div()
        .flex()
        .gap(px(16.))
        .child(div().flex_1().min_w_0().child(a))
        .child(div().flex_1().min_w_0().child(b))
}

/// Read-only bordered info box (matching control height & radius).
pub(super) fn muted_box(t: &Theme, h: f32, pad_x: f32, child: impl IntoElement) -> Div {
    div()
        .h(px(h))
        .px(px(pad_x))
        .flex()
        .items_center()
        .rounded(px(radius::MD))
        .border_1()
        .border_color(t.line_subtle)
        .child(child)
}

/// Standard modal/floating panel shell (rounded XL, overlay bg, default border, lg shadow, occluded).
pub(super) fn overlay_panel(t: &Theme, id: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .occlude()
        .flex()
        .flex_col()
        .rounded(px(radius::XL))
        .bg(t.bg_overlay)
        .border_1()
        .border_color(t.line_default)
        .shadow(t.shadow_lg())
}

/// Shared secondary medium field label (`ty::SM`), taking `impl Into<SharedString>`.
pub(super) fn field_label(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_secondary).font_weight(FontWeight::MEDIUM).child(s.into())
}

/// Standard padded dialog body (`px 20`, `pb 20`), optionally a flex column with `gap`.
pub(super) fn dialog_body(gap: Option<f32>) -> Div {
    div().px(px(20.)).pb(px(20.)).when_some(gap, |d, g| d.flex().flex_col().gap(px(g)))
}

/// Standard wrapping body paragraph inside confirmation dialogs.
pub(super) fn dialog_para(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::BASE, t.text_secondary).w_full().min_w_0().whitespace_normal().child(s.into())
}

/// A dialog's footer: its actions on the raised band under a hairline.
pub(super) fn dialog_footer(t: &Theme) -> Div {
    hstack(8.)
        .px(px(20.))
        .py(px(14.))
        .border_t_1()
        .border_color(t.line_subtle)
        .bg(t.bg_raised)
        .rounded_b(px(radius::XL - 1.))
}

/// A refusal inside a dialog: the server's message, and its hint (what to change) under it.
pub(super) fn error_note(t: &Theme, message: impl Into<SharedString>, hint: Option<String>) -> Div {
    div()
        .flex()
        .items_start()
        .gap(px(8.))
        .p(px(10.))
        .rounded(px(radius::MD))
        .bg(t.danger_muted)
        .child(icon("icons/circle-alert.svg", 14., t.danger_solid))
        .child(
            vstack(2.)
                .min_w_0()
                .child(text(ty::SM, t.danger_text).whitespace_normal().child(message.into()))
                .when_some(hint, |d, h| d.child(text(ty::SM, t.text_secondary).whitespace_normal().child(h))),
        )
}

impl FoloApp {
    /// Whether an overlay that takes presses is up (toasts aside).
    pub(crate) fn any_overlay(&self) -> bool {
        self.inspector.is_some()
            || self.new_run.is_some()
            || self.synth.is_some()
            || self.confirm_stop.is_some()
            || self.confirm_delete.is_some()
            || self.confirm_close.is_some()
            || self.cloud.connect.is_some()
            || self.cloud.disconnect.is_some()
            || self.cloud.terminate.is_some()
            || self.palette.is_some()
    }

    pub fn overlays(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let mut out = Vec::new();
        if !self.toasts.is_empty() {
            out.push(self.toasts_view(window, cx));
        }
        let mut top = None;
        let mut push = |name: &'static str, el: AnyElement| {
            out.push(el);
            top = Some(name);
        };
        if self.inspector.is_some()
            && let Some(el) = self.inspector_view(window, cx)
        {
            push("inspector", el);
        }
        if self.new_run.is_some() {
            push("new-run", self.new_run_dialog(window, cx));
        }
        if self.synth.is_some() {
            push("synth", self.synth_dialog(window, cx));
        }
        if let Some(id) = self.confirm_stop.clone() {
            push("confirm-stop", self.stop_dialog(&id, window, cx));
        }
        if let Some(target) = self.confirm_delete.clone() {
            push("confirm-delete", self.delete_dialog(&target, window, cx));
        }
        if self.cloud.connect.is_some() {
            push("cloud-connect", self.connect_dialog(window, cx));
        }
        if self.cloud.disconnect.is_some() {
            push("cloud-disconnect", self.disconnect_dialog(window, cx));
        }
        if self.cloud.terminate.is_some() {
            push("cloud-terminate", self.terminate_dialog(window, cx));
        }
        if self.palette.is_some() {
            push("palette", self.palette_view(window, cx));
        }
        if let Some(names) = self.confirm_close.clone() {
            push("confirm-close", self.close_dialog(&names, window, cx));
        }
        debug_assert_eq!(self.any_overlay(), top.is_some(), "any_overlay names every overlay drawn here");
        self.overlay_presses.shown(top);
        out
    }

    /// Capture-phase tracker feeding `overlay_presses` for every mouse press/release in the window.
    pub(crate) fn press_tracker(cx: &mut Context<Self>) -> AnyElement {
        let view = cx.entity().downgrade();
        let track = move |click_count, down, cx: &mut App| {
            let after = view.clone();
            view.update(cx, |this: &mut Self, cx| {
                this.overlay_presses.pointer(click_count, down);
                let was_open = this.any_overlay();
                cx.defer(move |cx| {
                    let _ = after.update(cx, |this: &mut Self, _| {
                        let open = this.any_overlay();
                        this.overlay_presses.dispatched(click_count, was_open, open);
                    });
                });
                cx.notify();
                this.overlay_presses.page_admits(click_count)
            })
            .unwrap_or(true)
        };
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let up = track.clone();
                window.on_mouse_event(move |ev: &MouseDownEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture
                        && !track(ev.click_count, true, cx)
                        && window.hit_test_window_control().is_none()
                    {
                        cx.stop_propagation();
                    }
                });
                window.on_mouse_event(move |ev: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture {
                        up(ev.click_count, false, cx);
                    }
                });
            },
        )
        .absolute()
        .into_any_element()
    }

    /// Drops presses continuing the click that opened the overlay (`OverlayPresses`).
    fn guard_presses(cx: &mut Context<Self>) -> impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static {
        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
            if !this.overlay_presses.admits(ev.click_count) {
                cx.stop_propagation();
            }
        })
    }

    /// Styled text-input wrapper shared across dialogs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dialog_input_box(
        &self,
        t: &Theme,
        input: Entity<TextInput>,
        h: f32,
        pad_x: f32,
        text_sz: f32,
        bad: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> Div {
        let fh = input.read(cx).focus_handle(cx);
        let (ring, focused) = (self.ring(&fh, window), fh.is_focused(window));
        div()
            .relative()
            .h(px(h))
            .px(px(pad_x))
            .flex()
            .items_center()
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(if bad {
                t.danger_solid
            } else if focused {
                t.accent_line
            } else {
                t.line_control
            })
            .text_size(px(text_sz))
            .when(ring, |d| d.child(crate::app::focus_ring(t, radius::MD)))
            .child(input)
    }

    /// Button that renders disabled with `reason` when `disabled` is `Some`, else active.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn action_button(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        kind: Btn,
        icon_path: Option<&'static str>,
        disabled: Option<&'static str>,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        match disabled {
            Some(why) => self.button_disabled(key, label, kind, icon_path, why, window, cx),
            None => self.button(key, label, kind, icon_path, window, cx, action),
        }
    }

    /// Standard 440 px danger confirmation dialog with Cancel + DangerCommit buttons and shared close action.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn danger_confirm(
        &self,
        t: &Theme,
        id: &'static str,
        title: impl Into<SharedString>,
        body: impl IntoElement,
        (cancel_key, cancel_label): (&str, &'static str),
        (confirm_key, confirm_label, confirm_icon, confirm_disabled): (
            &str,
            &'static str,
            Option<&'static str>,
            Option<&'static str>,
        ),
        on_confirm: Action,
        on_close: Action,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let cancel =
            self.button(cancel_key, cancel_label, Btn::Secondary, None, window, cx, on_close.clone());
        let confirm = self.action_button(
            confirm_key,
            confirm_label,
            Btn::DangerCommit,
            confirm_icon,
            confirm_disabled,
            window,
            cx,
            on_confirm,
        );
        let footer = dialog_footer(t).justify_end().child(cancel).child(confirm);
        self.dialog_frame(t, id, 440., title, None, body, footer, window, cx, on_close)
    }

    /// Dimmed backdrop under an overlay's panel; a click dismisses (or closes an open menu first).
    fn scrim(
        &self,
        t: &Theme,
        id: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
        on_click: Action,
    ) -> Stateful<Div> {
        fill_layer()
            .id(id)
            .child(
                div()
                    .id("fill")
                    .size_full()
                    .bg(t.bg_scrim)
                    .occlude()
                    .capture_any_mouse_down(cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                        if !this.overlay_presses.admits(ev.click_count) {
                            cx.stop_propagation();
                            return;
                        }
                        if this.menu_open.is_some() || this.export_open {
                            this.menu_open = None;
                            this.menu_trigger.set(None);
                            this.menu_typeahead.clear();
                            this.export_open = false;
                            cx.stop_propagation();
                            cx.notify();
                        }
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, w, cx| {
                            on_click(this, w, cx);
                            cx.notify();
                        }),
                    ),
            )
            .child(self.caption_controls(window, cx))
    }

    #[allow(clippy::too_many_arguments)]
    fn dialog_frame(
        &self,
        t: &Theme,
        id: &'static str,
        width: f32,
        title: impl Into<SharedString>,
        subtitle: Option<SharedString>,
        body: impl IntoElement,
        footer: impl IntoElement,
        window: &Window,
        cx: &mut Context<Self>,
        on_close: Action,
    ) -> AnyElement {
        let close_btn =
            self.icon_button("dialog-close", "icons/x.svg", "Close (Esc)", window, cx, on_close.clone());
        let scrolled = self.dialog_scroll.offset().y < px(-1.);
        crate::ui::appear(
            fill_layer().child(self.scrim(t, "dialog-scrim", window, cx, on_close)).child(
                fill_layer().flex().items_center().justify_center().child(
                    overlay_panel(t, id)
                        .w(px(width))
                        .max_w(folo_ui::relative(0.94))
                        .max_h(folo_ui::relative(0.92))
                        .capture_any_mouse_down(Self::guard_presses(cx))
                        .overflow_hidden()
                        .child(
                            div()
                                .flex()
                                .items_start()
                                .justify_between()
                                .px(px(20.))
                                .pt(px(18.))
                                .pb(px(14.))
                                .child(
                                    vstack(4.)
                                        .flex_1()
                                        .min_w_0()
                                        .child(
                                            text(ty::XL, t.text_primary)
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .ellipsis()
                                                .child(title.into()),
                                        )
                                        .when_some(subtitle, |d, s| {
                                            d.child(text(ty::SM, t.text_secondary).child(s))
                                        }),
                                )
                                .child(close_btn),
                        )
                        .child(
                            div()
                                .relative()
                                .flex_1()
                                .min_h_0()
                                .flex()
                                .flex_col()
                                .border_t_1()
                                .border_color(if scrolled {
                                    t.line_subtle
                                } else {
                                    folo_ui::transparent_black()
                                })
                                .child(
                                    div()
                                        .id("dialog-body")
                                        .flex_1()
                                        .min_h_0()
                                        .overflow_y_scroll()
                                        .track_scroll(&self.dialog_scroll)
                                        .on_scroll_wheel(cx.listener(|this, _, window, cx| {
                                            if window.default_prevented() && this.close_menus() {
                                                cx.notify();
                                            }
                                        }))
                                        .child(body),
                                )
                                .children(self.scroll_chrome(
                                    self.dialog_scroll.clone(),
                                    t.bg_overlay,
                                    0.,
                                    0.,
                                    cx,
                                )),
                        )
                        .child(footer),
                ),
            ),
            &format!("{id}-in"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::OverlayPresses;

    fn press(p: &mut OverlayPresses, click_count: usize) -> bool {
        p.pointer(click_count, true);
        p.admits(click_count)
    }

    fn click(p: &mut OverlayPresses, click_count: usize) -> bool {
        let admitted = press(p, click_count);
        p.pointer(click_count, false);
        admitted
    }

    #[test]
    fn an_overlay_takes_no_more_presses_of_the_click_that_opened_it() {
        let mut p = OverlayPresses::default();
        click(&mut p, 1);
        p.shown(Some("synth"));
        assert!(!press(&mut p, 2), "the double-click that opened it");
        assert!(!press(&mut p, 3), "and a triple click");
        assert!(press(&mut p, 1) && press(&mut p, 2), "a double-click of its own");
        click(&mut p, 1);
        p.shown(Some("confirm-delete"));
        assert!(!press(&mut p, 2));
        click(&mut p, 1);
        p.shown(Some("synth"));
        assert!(!press(&mut p, 2));
        click(&mut p, 1);
        p.shown(None);
        click(&mut p, 1);
        p.shown(Some("synth"));
        assert!(!press(&mut p, 2) && press(&mut p, 1));
    }

    #[test]
    fn the_page_takes_no_more_presses_of_the_click_that_closed_the_last_overlay() {
        let mut p = OverlayPresses::default();
        p.shown(Some("confirm-delete"));
        p.pointer(1, true);
        p.dispatched(1, true, true);
        p.pointer(1, false);
        p.dispatched(1, true, false);
        p.shown(None);
        p.pointer(2, true);
        assert!(!p.page_admits(2) && !p.page_admits(3), "the rest of that click");
        assert!(press(&mut p, 1) && p.page_admits(1), "a click of its own");
        assert!(p.page_admits(2), "and its own double-click");
        p.shown(Some("synth"));
        p.pointer(1, true);
        p.dispatched(1, true, false);
        p.pointer(1, false);
        p.dispatched(1, false, false);
        p.pointer(2, true);
        assert!(!p.page_admits(2), "the second press before a frame");
        p.shown(None);
        assert!(!p.page_admits(2));
        p.pointer(1, true);
        p.shown(Some("synth"));
        p.shown(Some("confirm-close"));
        click(&mut p, 1);
        p.shown(Some("synth"));
        assert!(!press(&mut p, 2) && p.page_admits(2));
        p.shown(Some("confirm-close"));
        p.shown(None);
        assert!(p.page_admits(2));
        p.shown(Some("confirm-close"));
        p.pointer(1, true);
        p.dispatched(1, true, true);
        p.pointer(1, false);
        p.dispatched(1, false, false);
        p.shown(None);
        assert!(p.page_admits(2));
    }

    #[test]
    fn an_overlay_that_no_press_opened_takes_every_press() {
        let mut p = OverlayPresses::default();
        click(&mut p, 1);
        p.shown(None);
        p.shown(Some("palette"));
        assert!(press(&mut p, 2), "the next press of that click dismisses it");
        p.shown(None);
        click(&mut p, 1);
        p.shown(Some("synth"));
        p.shown(Some("confirm-close"));
        assert!(press(&mut p, 2));
    }
}

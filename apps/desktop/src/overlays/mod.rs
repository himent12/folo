//! Overlays drawn above the page: command palette, dialogs, the image inspector and toasts.

mod dialogs;
mod inspector;
mod inspector_ui;
mod new_run;
mod new_run_footer;
mod palette;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, App, Context, DispatchPhase, Div, Entity, Focusable, FontWeight, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseUpEvent, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, canvas, div, px,
};

use crate::app::{Action, FoloApp, act};
use crate::controls::Btn;
use crate::input::TextInput;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

pub use dialogs::closing_stops;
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

pub(super) fn vstack(gap: f32) -> Div {
    div().flex().flex_col().gap(px(gap))
}

pub(super) fn hstack(gap: f32) -> Div {
    div().flex().items_center().gap(px(gap))
}

pub(super) fn fill_layer() -> Div {
    div().absolute().top_0().left_0().size_full()
}

pub(super) fn two_col(a: impl IntoElement, b: impl IntoElement) -> Div {
    div()
        .flex()
        .gap(px(16.))
        .child(div().flex_1().min_w_0().child(a))
        .child(div().flex_1().min_w_0().child(b))
}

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

pub(super) fn field_label(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_secondary).font_weight(FontWeight::MEDIUM).child(s.into())
}

pub(super) fn help_wrap(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_tertiary).whitespace_normal().child(s.into())
}

pub(super) fn danger_wrap(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::SM, t.danger_text).whitespace_normal().child(s.into())
}

pub(super) fn dialog_body(gap: Option<f32>) -> Div {
    div().px(px(20.)).pb(px(20.)).when_some(gap, |d, g| d.flex().flex_col().gap(px(g)))
}

pub(super) fn dialog_para(t: &Theme, s: impl Into<SharedString>) -> Div {
    text(ty::BASE, t.text_secondary).w_full().min_w_0().whitespace_normal().child(s.into())
}

pub(super) fn dialog_footer(t: &Theme) -> Div {
    hstack(8.)
        .px(px(20.))
        .py(px(14.))
        .border_t_1()
        .border_color(t.line_default)
        .bg(t.bg_raised)
        .rounded_b(px(radius::XL - 1.))
}

pub(super) fn dialog_ok_footer(t: &Theme, cancel: impl IntoElement, ok: impl IntoElement) -> Div {
    dialog_footer(t).justify_end().child(cancel).child(ok)
}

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
                .child(danger_wrap(t, message))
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

    /// Renders all active overlays (toasts, inspector, dialogs, command palette) in stacking order.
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

    fn guard_presses(cx: &mut Context<Self>) -> impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static {
        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
            if !this.overlay_presses.admits(ev.click_count) {
                cx.stop_propagation();
            }
        })
    }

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
        if window.accessibility_requested() {
            input.read(cx).label_for_render(self.dialog_field(&input));
        }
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
        self.dialog_frame(
            t,
            id,
            440.,
            title,
            None,
            body,
            dialog_ok_footer(t, cancel, confirm),
            window,
            cx,
            on_close,
        )
    }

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
                            return cx.stop_propagation();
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
        let pad_y = if window.viewport_size().height < px(720.) { 10. } else { 16. };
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
                                .bg(t.bg_raised)
                                .rounded_t(px(radius::XL - 1.))
                                .py(px(pad_y))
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
                                            d.child(text(ty::BASE, t.text_secondary).child(s))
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
                                .border_color(if scrolled { t.line_strong } else { t.line_default })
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
                                        .child(div().pt(px(pad_y)).child(body)),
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

    fn toasts_view(&mut self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let toasts: Vec<_> = self
            .toasts
            .iter()
            .map(|x| (x.id, x.tone, x.title.clone(), x.body.clone(), x.action.clone()))
            .collect();
        self.toast_focus = toasts.iter().map(|x| x.0).find(|id| {
            [format!("toast-x-{id}"), format!("toast-act-{id}")]
                .iter()
                .any(|k| self.focus.borrow().get(k.as_str()).is_some_and(|f| f.is_focused(window)))
        });
        self.toast_stack_focus = ["toast-expand", "toast-dismiss-all"]
            .iter()
            .any(|k| self.focus.borrow().get(*k).is_some_and(|f| f.is_focused(window)));
        let (older, expanded) = (toasts.len().saturating_sub(1), self.toasts_expanded);
        let toasts: Vec<_> = toasts.into_iter().skip(if expanded { 0 } else { older }).collect();
        let text_btn =
            |this: &Self, key: &'static str, label: SharedString, cx: &mut Context<Self>, a: Action| {
                let el = hstack(0.)
                    .id(key)
                    .px(px(6.))
                    .h(px(22.))
                    .rounded(px(radius::SM))
                    .cursor_pointer()
                    .hover(|s| s.bg(t.bg_hover))
                    .active(|s| s.bg(t.bg_active))
                    .child(text(ty::SM, t.text_secondary).child(label));
                this.bind(el, key, radius::SM, window, cx, a).into_any_element()
            };
        let mut stack_ctrls = (older > 0).then(|| {
            let show_label: SharedString = if expanded {
                "Show latest only".into()
            } else if older == 1 {
                "Show 1 earlier".into()
            } else {
                format!("Show {older} earlier").into()
            };
            (
                text_btn(
                    self,
                    "toast-expand",
                    show_label,
                    cx,
                    act(|this, _, cx| {
                        this.toasts_expanded = !this.toasts_expanded;
                        cx.notify();
                    }),
                ),
                text_btn(
                    self,
                    "toast-dismiss-all",
                    "Dismiss all".into(),
                    cx,
                    act(|this, _, cx| {
                        this.toasts.clear();
                        this.toasts_expanded = false;
                        cx.notify();
                    }),
                ),
            )
        });
        let peeks = (older > 0 && !expanded).then(|| {
            let edge = |inset: f32, a: f32| {
                div()
                    .occlude()
                    .mx(px(inset))
                    .h(px(6.))
                    .rounded_t(px(radius::LG))
                    .bg(if a < 1. {
                        crate::theme::over(t.bg_raised, crate::theme::fade(t.bg_app, 1. - a))
                    } else {
                        t.bg_raised
                    })
                    .border_1()
                    .border_b_0()
                    .border_color(t.line_default)
            };
            div().flex().flex_col().when(older > 1, |d| d.child(edge(16., 0.6))).child(edge(8., 1.))
        });
        let newest = toasts.len().saturating_sub(1);
        vstack(if peeks.is_some() { 0. } else { 8. })
            .absolute()
            .bottom(px(24.))
            .right(px(24.))
            .w(px(360.))
            .children(peeks)
            .children(toasts.into_iter().enumerate().map(|(i, (id, tone, title, body, action))| {
                let ctrls = (i == newest).then(|| stack_ctrls.take()).flatten();
                let action_btn = action.map(|(label, a)| {
                    self.button(
                        &format!("toast-act-{id}"),
                        label,
                        Btn::Secondary,
                        None,
                        window,
                        cx,
                        act(move |this, w, cx| {
                            a(this, w, cx);
                            this.dismiss_toast(id, cx);
                        }),
                    )
                });
                let (_, _, dotc) = tone.colors(&t);
                let icon_path = match tone {
                    Tone::Success => "icons/circle-check.svg",
                    Tone::Danger => "icons/circle-x.svg",
                    Tone::Warning => "icons/triangle-alert.svg",
                    Tone::Accent => "icons/activity.svg",
                    _ => "icons/info.svg",
                };
                crate::ui::appear(
                    div()
                        .id(("toast", id as usize))
                        .occlude()
                        .on_hover(cx.listener(move |this, h: &bool, _, _| {
                            if *h {
                                this.toast_hover = Some(id);
                            } else if this.toast_hover == Some(id) {
                                this.toast_hover = None;
                            }
                        }))
                        .flex()
                        .flex_col()
                        .p(px(12.))
                        .rounded(px(radius::LG))
                        .bg(t.bg_overlay)
                        .border_1()
                        .border_color(t.line_strong)
                        .shadow(t.shadow_lg())
                        .child(
                            div()
                                .flex()
                                .items_start()
                                .gap(px(10.))
                                .child(div().pt(px(2.)).child(icon(
                                    icon_path,
                                    16.,
                                    if tone == Tone::Neutral { t.text_secondary } else { dotc },
                                )))
                                .child(
                                    vstack(2.)
                                        .flex_1()
                                        .min_w_0()
                                        .child(
                                            text(ty::BASE, t.text_primary)
                                                .font_weight(FontWeight::MEDIUM)
                                                .child(title),
                                        )
                                        .when_some(body, |d, b| {
                                            d.child(text(ty::SM, t.text_secondary).child(b))
                                        }),
                                )
                                .child(
                                    self.icon_button(
                                        &format!("toast-x-{id}"),
                                        "icons/x.svg",
                                        "Dismiss",
                                        window,
                                        cx,
                                        act(move |this, _, cx| this.dismiss_toast(id, cx)),
                                    )
                                    .size(px(24.)),
                                ),
                        )
                        .when(action_btn.is_some() || ctrls.is_some(), |d| {
                            d.child(
                                hstack(8.)
                                    .pt(px(8.))
                                    .pl(px(26.))
                                    .justify_between()
                                    .child(div().flex().children(action_btn))
                                    .children(
                                        ctrls.map(|(show, dismiss)| hstack(4.).child(show).child(dismiss)),
                                    ),
                            )
                        }),
                    &format!("toast-in-{id}"),
                )
            }))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::OverlayPresses;

    fn press(p: &mut OverlayPresses, n: usize) -> bool {
        p.pointer(n, true);
        p.admits(n)
    }

    fn click(p: &mut OverlayPresses, n: usize) -> bool {
        let ok = press(p, n);
        p.pointer(n, false);
        ok
    }

    #[test]
    fn overlay_press_guard_tracks_open_close_and_keyboard_opens() {
        let mut p = OverlayPresses::default();
        click(&mut p, 1);
        p.shown(Some("synth"));
        assert!(!press(&mut p, 2) && !press(&mut p, 3) && press(&mut p, 1) && press(&mut p, 2));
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

        let mut p = OverlayPresses::default();
        p.shown(Some("confirm-delete"));
        p.pointer(1, true);
        p.dispatched(1, true, true);
        p.pointer(1, false);
        p.dispatched(1, true, false);
        p.shown(None);
        p.pointer(2, true);
        assert!(
            !p.page_admits(2)
                && !p.page_admits(3)
                && press(&mut p, 1)
                && p.page_admits(1)
                && p.page_admits(2)
        );
        p.shown(Some("synth"));
        p.pointer(1, true);
        p.dispatched(1, true, false);
        p.pointer(1, false);
        p.dispatched(1, false, false);
        p.pointer(2, true);
        assert!(!p.page_admits(2));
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

        let mut p = OverlayPresses::default();
        click(&mut p, 1);
        p.shown(None);
        p.shown(Some("palette"));
        assert!(press(&mut p, 2));
        p.shown(None);
        click(&mut p, 1);
        p.shown(Some("synth"));
        p.shown(Some("confirm-close"));
        assert!(press(&mut p, 2));
    }
}

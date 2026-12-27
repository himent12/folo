//! Interactive controls: focus activation, tooltips, buttons, chips, switches, inputs, and selects.

mod accessibility;
mod inputs;
#[cfg(test)]
mod key_tests;
mod select;

use crate::screens::kit::prelude::*;
use std::time::Duration;

use folo_ui::{AccessibleRole, AnimationExt, AnyView, AppContext, ClickEvent, KeyDownEvent, Render};

use crate::app::{Action, focus_ring};
use crate::theme::{Theme, radius, size as tsize, theme, ty};

pub use inputs::{Cursor, Tab};
pub use select::{OnSelect, SelectTypeahead};

/// True when Ctrl, Alt, or Platform modifier is held on `ev`.
pub(super) fn has_cmd_mods(ev: &KeyDownEvent) -> bool {
    let m = &ev.keystroke.modifiers;
    m.control || m.alt || m.platform
}

pub struct Tip(pub SharedString, pub Option<SharedString>);

impl Render for Tip {
    fn render(&mut self, _: &mut Window, cx: &mut folo_ui::Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        div().pad(4.).child(
            div()
                .row()
                .gap(px(8.))
                .pad_xy(8., 5.)
                .overlay_box(&t, radius::MD)
                .shadow(t.shadow_md())
                .child(text(ty::SM, t.text_primary).max_w(px(280.)).child(self.0.clone()))
                .child_some(self.1.clone(), |k| text(ty::SM, t.text_tertiary).child(k)),
        )
    }
}

pub fn tip(
    text: impl Into<SharedString>,
    keys: Option<&'static str>,
) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
    let text: SharedString = text.into();
    move |_, cx| cx.new(|_| Tip(text.clone(), keys.map(Into::into))).into()
}

fn overlay_popover(priority: usize, body: Div) -> impl IntoElement {
    folo_ui::deferred(folo_ui::anchored().snap_to_window_with_margin(px(8.)).child(body))
        .with_priority(priority)
}

pub fn focus_tip(t: &Theme, text_: impl Into<SharedString>, below: f32) -> Div {
    div().absolute().top(px(below + 6.)).left_0().w(px(320.)).child(overlay_popover(
        3,
        div()
            .pad_xy(8., 4.)
            .overlay_box(t, radius::SM)
            .shadow(t.shadow_lg())
            .max_w(px(320.))
            .child(text(ty::SM, t.text_secondary).wrap().child(text_.into())),
    ))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Btn {
    Primary,
    Secondary,
    Danger,
    DangerCommit,
}

fn button_shell(
    id: impl Into<SharedString>,
    label: SharedString,
    icon_path: Option<&'static str>,
    bg: Hsla,
    fg: Hsla,
    border: Option<Hsla>,
) -> S {
    div()
        .id(id.into())
        .when_some(label.as_static(), |d, name| d.accessible(name, AccessibleRole::Button))
        .h(px(tsize::CONTROL_MD))
        .px(px(if icon_path.is_some() { 10. } else { 12. }))
        .center()
        .flex_none()
        .gap(px(6.))
        .rad(radius::MD)
        .bg(bg)
        .when_some(border, |d, b| d.border_col(b))
        .child_some(icon_path, |p| icon(p, 14., fg))
        .child(text(ty::BASE, fg).med().nw().child(label))
}

fn btn_colors(t: &Theme, kind: Btn) -> (Hsla, Hsla, Option<Hsla>, Hsla, Hsla) {
    match kind {
        Btn::Primary => (
            t.accent_solid,
            t.accent_on,
            Some(if t.is_dark() { folo_ui::transparent_black() } else { t.line_default }),
            t.accent_solid_hover,
            crate::theme::over(t.accent_solid, folo_ui::hsla(0., 0., 0., 0.14)),
        ),
        Btn::Secondary => (
            t.bg_raised,
            t.text_primary,
            Some(t.line_control),
            crate::theme::over(t.bg_raised, t.bg_hover),
            crate::theme::over(t.bg_raised, t.bg_active),
        ),
        Btn::Danger => (
            t.danger_muted,
            t.danger_text,
            None,
            crate::theme::alpha(t.danger_solid, 0.2),
            crate::theme::alpha(t.danger_solid, 0.28),
        ),
        Btn::DangerCommit => (
            t.danger_muted,
            t.danger_text,
            Some(t.danger_solid),
            crate::theme::alpha(t.danger_solid, 0.2),
            crate::theme::alpha(t.danger_solid, 0.28),
        ),
    }
}

fn switch_box(id: String) -> S {
    div().id(id).w(px(36.)).h(px(28.)).center().flex_none()
}

fn switch_track() -> Div {
    div().relative().w(px(30.)).h(px(18.)).flex_none().rounded_full()
}

// Switches draw their labels outside the control. Only publish known public labels.
fn switch_name(key: &str) -> Option<&'static str> {
    Some(match key {
        "set-spawn" => "Start a local server automatically",
        "set-motion" => "Reduce motion",
        "ds-boxes" => "Boxes",
        "play-full" => "Full image pass",
        "play-flip" => "Horizontal flip",
        "gs-example-boxes" => "Show boxes",
        "label-fast" => "Fast mode",
        "del-files" => "Also delete the images",
        "nr-e2e" => "End-to-end (no NMS)",
        "nr-amp" | "world-run-amp" => "Mixed precision",
        "world-run-cache-ram" => "RAM Cache",
        "world-run-flip-augment" => "Flip Augment",
        _ => return None,
    })
}

impl FoloApp {
    /// Make `el` focusable and activatable by click, Enter and Space.
    pub fn bind(
        &self,
        el: Stateful<Div>,
        key: &str,
        radius_px: f32,
        w: &Window,
        cx: &mut Cx<'_>,
        action: Action,
    ) -> S {
        let t = theme(cx);
        self.bind_ring(el, key, radius_px, t.focus, w, cx, action)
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
        w: &Window,
        cx: &mut Cx<'_>,
        action: Action,
    ) -> S {
        let t = theme(cx);
        let ring = self.ring(&self.fh(key.to_string(), cx), w);
        let el = el
            .accessible(tip_text, AccessibleRole::Button)
            .tooltip(tip(tip_text, None))
            .child_if(ring, || focus_tip(&t, tip_text, below));
        self.bind(el, key, radius_px, w, cx, action)
    }

    /// [`Self::bind`] with a custom focus ring colour.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_ring(
        &self,
        el: Stateful<Div>,
        key: &str,
        radius_px: f32,
        ring_color: Hsla,
        w: &Window,
        cx: &mut Cx<'_>,
        action: Action,
    ) -> S {
        let fh = self.fh(key.to_string(), cx);
        let ring = self.ring(&fh, w);
        let t = theme(cx);
        let (on_click, click_fh) = (action.clone(), fh.clone());
        el.track_focus(&fh)
            .when(key == "nr-adv", |d| d.accessible("Advanced options", AccessibleRole::Button))
            .relative()
            .on_click(cx.listener(move |this, ev: &ClickEvent, w, cx| {
                if ev.is_keyboard() {
                    return;
                }
                w.focus(&click_fh);
                on_click(this, w, cx);
                cx.stop_propagation();
                cx.notify();
            }))
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, w, cx| {
                if matches!(ev.keystroke.key.as_str(), "enter" | "space") && !has_cmd_mods(ev) {
                    action(this, w, cx);
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .child_if(ring, || focus_ring(&t, radius_px).border_color(ring_color))
    }

    pub fn help_icon(&self, key: &str, help: &'static str, w: &Window, cx: &mut Cx<'_>) -> El {
        let t = theme(cx);
        let shown = self.ring(&self.fh(key.to_string(), cx), w);
        let el = div()
            .id(key.to_string())
            .relative()
            .size(px(28.))
            .m(px(-4.))
            .center()
            .flex_none()
            .rad(radius::SM)
            .cursor_default()
            .hover(|s| s.bg(t.bg_hover))
            .tooltip(tip(help, None))
            .child(icon("icons/info.svg", 12., t.text_tertiary))
            .child_if(shown, || {
                div().absolute().top(px(28.)).left(px(-4.)).child(overlay_popover(
                    1,
                    div()
                        .w(px(260.))
                        .pad(8.)
                        .overlay_box(&t, radius::MD)
                        .shadow(t.shadow_md())
                        .child(text(ty::SM, t.text_primary).child(help)),
                ))
            });
        self.bind(el, key, radius::SM, w, cx, std::rc::Rc::new(|_, _, _| {})).any()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn disclose(
        &self,
        el: Stateful<Div>,
        key: &str,
        full: impl Into<SharedString>,
        long: bool,
        below: f32,
        tab_stop: bool,
        w: &Window,
        cx: &mut Cx<'_>,
    ) -> S {
        if !long {
            return el;
        }
        let (t, full, fh) = (theme(cx), full.into(), self.fh(key.to_string(), cx));
        let ring = self.ring(&fh, w);
        el.relative()
            .tooltip(tip(full.clone(), None))
            .when(tab_stop, |d| d.track_focus(&fh))
            .child_if(ring && tab_stop, || focus_ring(&t, radius::SM))
            .child_if(ring, || focus_tip(&t, full, below))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn button(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        kind: Btn,
        icon_path: Option<&'static str>,
        w: &Window,
        cx: &mut Cx<'_>,
        action: Action,
    ) -> S {
        let t = theme(cx);
        let (bg, fg, border, hover, pressed) = btn_colors(&t, kind);
        let el = button_shell(key.to_string(), label.into(), icon_path, bg, fg, border)
            .cursor_pointer()
            .hover(move |s| s.bg(hover))
            .active(move |s| s.bg(pressed));
        self.bind_ring(
            el,
            key,
            radius::MD,
            if kind == Btn::Primary { t.text_primary } else { t.focus },
            w,
            cx,
            action,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn button_disabled(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        _kind: Btn,
        icon_path: Option<&'static str>,
        reason: &'static str,
        w: &Window,
        cx: &mut Cx<'_>,
    ) -> S {
        let t = theme(cx);
        let id = format!("{key}-disabled");
        let fh = self.fh(id.clone(), cx);
        let ring = self.ring(&fh, w);
        button_shell(id, label.into(), icon_path, t.bg_inset, t.text_disabled, Some(t.line_default))
            .cursor_not_allowed()
            .tooltip(tip(reason, None))
            .relative()
            .track_focus(&fh)
            .when(ring, |d| d.pair(focus_ring(&t, radius::MD), focus_tip(&t, reason, tsize::CONTROL_MD)))
    }

    pub fn icon_button(
        &self,
        key: &str,
        icon_path: &'static str,
        tooltip: &'static str,
        w: &Window,
        cx: &mut Cx<'_>,
        action: Action,
    ) -> S {
        let t = theme(cx);
        let el = div()
            .id(key.to_string())
            .size(px(tsize::CONTROL_MD))
            .center()
            .flex_none()
            .rad(radius::MD)
            .cursor_pointer()
            .hover(move |s| s.bg(t.bg_hover))
            .active(move |s| s.bg(t.bg_active))
            .child(icon(icon_path, 16., t.text_secondary));
        self.bind_with_tip(el, key, radius::MD, tooltip, tsize::CONTROL_MD, w, cx, action)
    }

    pub fn zoom_readout(&self, key: &str, zoom: f32, w: &Window, cx: &mut Cx<'_>, action: Action) -> S {
        let t = theme(cx);
        let base = div().id(key.to_string()).h(px(tsize::CONTROL_MD)).w(px(48.)).center().flex_none();
        if zoom <= 1.0 {
            return base.child(text(ty::SM, t.text_tertiary).child("Fit"));
        }
        let el = base
            .rad(radius::MD)
            .cursor_pointer()
            .hover(move |s| s.bg(t.bg_hover))
            .active(move |s| s.bg(t.bg_active))
            .child(text(ty::SM, t.text_secondary).tnum().child(format!("{zoom:.1}×")));
        self.bind_with_tip(el, key, radius::MD, "Fit to the view (0)", tsize::CONTROL_MD, w, cx, action)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn chip(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        on: bool,
        swatch_class: Option<u32>,
        count: Option<u64>,
        w: &Window,
        cx: &mut Cx<'_>,
        action: Action,
    ) -> S {
        let t = theme(cx);
        let el = div()
            .id(key.to_string())
            .h(px(tsize::CONTROL_SM))
            .px(px(8.))
            .row()
            .flex_none()
            .gap(px(6.))
            .rad(radius::SM)
            .border_1()
            .cursor_pointer()
            .when(on, |d| {
                let (hot, down) = (
                    crate::theme::over(t.bg_selected, t.bg_hover),
                    crate::theme::over(t.bg_selected, t.bg_active),
                );
                d.bg(t.bg_selected)
                    .border_color(t.accent_line)
                    .hover(move |s| s.bg(hot))
                    .active(move |s| s.bg(down))
            })
            .when(!on, |d| {
                d.border_color(t.line_control)
                    .hover(|s| s.bg(t.bg_hover).border_color(t.text_tertiary))
                    .active(|s| s.bg(t.bg_active))
            })
            .when_some(swatch_class, |d, c| {
                let mark = if on {
                    icon("icons/check.svg", 12., t.class_on(c, crate::theme::Surface::Panel)).any()
                } else {
                    class_swatch(&t, c, 8.).any()
                };
                d.child(div().size(px(12.)).center().child(mark))
            })
            .child(
                text(ty::SM, if on { t.accent_text } else { t.text_secondary })
                    .when(on, |d| d.med())
                    .nw()
                    .child(label.into()),
            )
            .child_some(count, |c| {
                text(ty::SM, if on { t.text_secondary } else { t.text_tertiary }).tnum().child(int(c))
            });
        self.bind(el, key, radius::SM, w, cx, action)
    }

    pub fn switch(&self, key: &str, on: bool, w: &Window, cx: &mut Cx<'_>, action: Action) -> S {
        let t = theme(cx);
        let group = SharedString::from(format!("{key}-sw"));
        let knob_color = if on && t.is_dark() {
            t.accent_on
        } else if t.is_dark() {
            t.text_primary
        } else {
            folo_ui::white()
        };
        let knob =
            div().absolute().top(px(2.)).size(px(14.)).rounded_full().bg(knob_color).shadow(t.shadow_sm());
        let (from, to) = if on { (2., 14.) } else { (14., 2.) };
        let now = cx.background_executor().now();
        let changed = {
            let mut seen = self.switch_seen.borrow_mut();
            let e = seen.entry(key.to_string()).or_insert((on, None));
            if e.0 != on {
                *e = (on, Some(now));
            }
            e.1.is_some_and(|at| now.saturating_duration_since(at) < Duration::from_millis(150))
        };
        let knob = if reduce_motion() || !changed {
            knob.left(px(to)).any()
        } else {
            knob.with_animation(
                SharedString::from(format!("{key}-knob-{on}")),
                folo_ui::Animation::new(Duration::from_millis(120)).with_easing(folo_ui::ease_out_quint()),
                move |d, p| d.left(px(from + (to - from) * p)),
            )
            .any()
        };
        let track = switch_track()
            .id(format!("{key}-track"))
            .bg(if on { t.accent_fill() } else { t.line_control })
            .when(!on, |d| {
                d.group_hover(group.clone(), |s| s.bg(t.text_tertiary))
                    .group_active(group.clone(), |s| s.bg(t.text_secondary))
            })
            .when(on, |d| {
                let (hot, down) = (
                    crate::theme::over(t.accent_fill(), t.bg_hover),
                    crate::theme::over(t.accent_fill(), t.bg_active),
                );
                d.group_hover(group.clone(), move |s| s.bg(hot))
                    .group_active(group.clone(), move |s| s.bg(down))
            })
            .child(knob);
        self.bind(
            switch_box(key.to_string())
                .when_some(switch_name(key), |d, name| d.accessible(name, AccessibleRole::Toggle { on }))
                .group(group)
                .rad(radius::SM)
                .cursor_pointer()
                .child(track),
            key,
            radius::SM,
            w,
            cx,
            action,
        )
    }

    pub fn switch_disabled(&self, key: &str, cx: &mut Cx<'_>) -> S {
        let t = theme(cx);
        switch_box(format!("{key}-disabled")).child(
            switch_track().bg(t.bg_inset).border_col(t.line_default).child(
                div().absolute().top(px(1.)).left(px(1.)).size(px(14.)).rounded_full().bg(t.text_tertiary),
            ),
        )
    }
}

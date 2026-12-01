//! Buttons: kinds, colours, disabled state, icon buttons, and zoom readout.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Context, Div, FontWeight, Hsla, InteractiveElement, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::tooltip::{focus_tip, tip};
use crate::app::{Action, FoloApp, focus_ring};
use crate::theme::{Theme, radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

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
) -> Stateful<Div> {
    div()
        .id(id.into())
        .h(px(tsize::CONTROL_MD))
        .px(px(if icon_path.is_some() { 10. } else { 12. }))
        .center()
        .flex_none()
        .gap(px(6.))
        .rounded(px(radius::MD))
        .bg(bg)
        .when_some(border, |d, b| d.border_1().border_color(b))
        .when_some(icon_path, |d, p| d.child(icon(p, 14., fg)))
        .child(text(ty::BASE, fg).font_weight(FontWeight::MEDIUM).whitespace_nowrap().child(label))
}

impl FoloApp {
    pub fn button(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        kind: Btn,
        icon_path: Option<&'static str>,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let (bg, fg, border, hover) = btn_colors(&t, kind);
        let pressed = match kind {
            Btn::Primary => crate::theme::over(t.accent_solid, folo_ui::hsla(0., 0., 0., 0.14)),
            Btn::Secondary => crate::theme::over(t.bg_raised, t.bg_active),
            Btn::Danger | Btn::DangerCommit => crate::theme::alpha(t.danger_solid, 0.28),
        };
        let el = button_shell(key.to_string(), label.into(), icon_path, bg, fg, border)
            .cursor_pointer()
            .hover(move |s| s.bg(hover))
            .active(move |s| s.bg(pressed));
        self.bind_ring(
            el,
            key,
            radius::MD,
            if kind == Btn::Primary { t.text_primary } else { t.focus },
            window,
            cx,
            action,
        )
    }

    pub fn button_disabled(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        _kind: Btn,
        icon_path: Option<&'static str>,
        reason: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let id = format!("{key}-disabled");
        let fh = self.fh(id.clone(), cx);
        let ring = self.ring(&fh, window);
        button_shell(id, label.into(), icon_path, t.bg_inset, t.text_disabled, Some(t.line_default))
            .cursor_not_allowed()
            .tooltip(tip(reason, None))
            .relative()
            .track_focus(&fh)
            .when(ring, |d| {
                d.child(focus_ring(&t, radius::MD)).child(focus_tip(&t, reason, tsize::CONTROL_MD))
            })
    }

    pub fn icon_button(
        &self,
        key: &str,
        icon_path: &'static str,
        tooltip: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let el = div()
            .id(SharedString::from(key.to_string()))
            .size(px(tsize::CONTROL_MD))
            .center()
            .flex_none()
            .rounded(px(radius::MD))
            .cursor_pointer()
            .hover(move |s| s.bg(t.bg_hover))
            .active(move |s| s.bg(t.bg_active))
            .child(icon(icon_path, 16., t.text_secondary));
        self.bind_with_tip(el, key, radius::MD, tooltip, tsize::CONTROL_MD, window, cx, action)
    }

    pub fn zoom_readout(
        &self,
        key: &str,
        zoom: f32,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let base = div()
            .id(SharedString::from(key.to_string()))
            .h(px(tsize::CONTROL_MD))
            .w(px(48.))
            .center()
            .flex_none();
        if zoom <= 1.0 {
            return base.child(text(ty::SM, t.text_tertiary).child("Fit"));
        }
        let el = base
            .rounded(px(radius::MD))
            .cursor_pointer()
            .hover(move |s| s.bg(t.bg_hover))
            .active(move |s| s.bg(t.bg_active))
            .child(text(ty::SM, t.text_secondary).tnum().child(format!("{zoom:.1}×")));
        self.bind_with_tip(el, key, radius::MD, "Fit to the view (0)", tsize::CONTROL_MD, window, cx, action)
    }
}

pub fn btn_colors(t: &Theme, kind: Btn) -> (Hsla, Hsla, Option<Hsla>, Hsla) {
    match kind {
        Btn::Primary => (
            t.accent_solid,
            t.accent_on,
            Some(if t.is_dark() { folo_ui::transparent_black() } else { t.line_default }),
            t.accent_solid_hover,
        ),
        Btn::Secondary => {
            (t.bg_raised, t.text_primary, Some(t.line_default), crate::theme::over(t.bg_raised, t.bg_hover))
        }
        Btn::Danger => (t.danger_muted, t.danger_text, None, crate::theme::alpha(t.danger_solid, 0.2)),
        Btn::DangerCommit => {
            (t.danger_muted, t.danger_text, Some(t.danger_solid), crate::theme::alpha(t.danger_solid, 0.2))
        }
    }
}

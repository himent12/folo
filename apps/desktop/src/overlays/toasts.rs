//! The toast stack in the window's corner.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{Action, FoloApp, act};
use crate::controls::Btn;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

use super::{hstack, vstack};

impl FoloApp {
    pub(super) fn toasts_view(&mut self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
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
        let older = toasts.len().saturating_sub(1);
        let expanded = self.toasts_expanded;
        let toasts: Vec<_> = toasts.into_iter().skip(if expanded { 0 } else { older }).collect();
        let text_btn = |this: &Self,
                        key: &'static str,
                        label: SharedString,
                        window: &Window,
                        cx: &mut Context<Self>,
                        a: Action| {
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
                    window,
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
                    window,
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

//! Toggles: filter chips and switches.

use std::time::Duration;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnimationExt, Context, Div, InteractiveElement, IntoElement, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{Action, FoloApp};
use crate::theme::{radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

fn switch_box(id: String) -> Stateful<Div> {
    div().id(SharedString::from(id)).w(px(36.)).h(px(28.)).center().flex_none()
}

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub fn chip(
        &self,
        key: &str,
        label: impl Into<SharedString>,
        on: bool,
        swatch_class: Option<u32>,
        count: Option<u64>,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let el = div()
            .id(SharedString::from(key.to_string()))
            .h(px(tsize::CONTROL_SM))
            .px(px(8.))
            .row()
            .flex_none()
            .gap(px(6.))
            .rounded(px(radius::SM))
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
                    icon("icons/check.svg", 12., t.class_on(c, crate::theme::Surface::Panel))
                        .into_any_element()
                } else {
                    class_swatch(&t, c, 8.).into_any_element()
                };
                d.child(div().size(px(12.)).center().child(mark))
            })
            .child(
                text(ty::SM, if on { t.text_primary } else { t.text_secondary })
                    .whitespace_nowrap()
                    .child(label.into()),
            )
            .when_some(count, |d, c| {
                d.child(
                    text(ty::SM, if on { t.text_secondary } else { t.text_tertiary }).tnum().child(int(c)),
                )
            });
        self.bind(el, key, radius::SM, window, cx, action)
    }

    pub fn switch(
        &self,
        key: &str,
        on: bool,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> Stateful<Div> {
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
            knob.left(px(to)).into_any_element()
        } else {
            knob.with_animation(
                SharedString::from(format!("{key}-knob-{on}")),
                folo_ui::Animation::new(Duration::from_millis(120)).with_easing(folo_ui::ease_out_quint()),
                move |d, p| d.left(px(from + (to - from) * p)),
            )
            .into_any_element()
        };
        let track = div()
            .id(SharedString::from(format!("{key}-track")))
            .relative()
            .w(px(30.))
            .h(px(18.))
            .flex_none()
            .rounded_full()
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
            switch_box(key.to_string()).group(group).rounded(px(radius::SM)).cursor_pointer().child(track),
            key,
            radius::SM,
            window,
            cx,
            action,
        )
    }

    pub fn switch_disabled(&self, key: &str, cx: &mut Context<Self>) -> Stateful<Div> {
        let t = theme(cx);
        switch_box(format!("{key}-disabled")).child(
            div()
                .relative()
                .w(px(30.))
                .h(px(18.))
                .rounded_full()
                .bg(t.bg_inset)
                .border_1()
                .border_color(t.line_default)
                .child(
                    div()
                        .absolute()
                        .top(px(1.))
                        .left(px(1.))
                        .size(px(14.))
                        .rounded_full()
                        .bg(t.text_tertiary),
                ),
        )
    }
}

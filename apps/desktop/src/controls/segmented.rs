//! Segmented controls.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Context, Div, FontWeight, InteractiveElement, KeyDownEvent, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::focus::has_cmd_mods;
use super::select::{OnSelect, resolve_disabled};
use super::tooltip::{focus_tip, tip};
use crate::app::{FoloApp, focus_ring};
use crate::theme::{radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

impl FoloApp {
    pub fn segmented(
        &self,
        key: &str,
        options: &[&str],
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Stateful<Div> {
        self.segmented_ext(key, options, selected, false, &[], window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn segmented_with(
        &self,
        key: &str,
        options: &[&str],
        selected: usize,
        disabled: &[Option<SharedString>],
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Stateful<Div> {
        self.segmented_ext(key, options, selected, false, disabled, window, cx, on_select)
    }

    pub fn segmented_fill(
        &self,
        key: &str,
        options: &[&str],
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Stateful<Div> {
        self.segmented_ext(key, options, selected, true, &[], window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn segmented_fill_with(
        &self,
        key: &str,
        options: &[&str],
        selected: usize,
        disabled: &[Option<SharedString>],
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Stateful<Div> {
        self.segmented_ext(key, options, selected, true, disabled, window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    fn segmented_ext(
        &self,
        key: &str,
        options: &[&str],
        selected: usize,
        fill: bool,
        disabled: &[Option<SharedString>],
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let fh = self.fh(key.to_string(), cx);
        let ring = self.ring(&fh, window);
        let n = options.len();
        let keys = on_select.clone();
        let (off, usable) = resolve_disabled(n, disabled);
        div()
            .id(SharedString::from(key.to_string()))
            .track_focus(&fh)
            .relative()
            .h(px(tsize::CONTROL_MD))
            .p(px(2.))
            .row()
            .map(|d| if fill { d.w_full() } else { d.flex_none() })
            .gap(px(2.))
            .rounded(px(radius::MD))
            .bg(t.bg_inset)
            .border_1()
            .border_color(t.line_control)
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, window, cx| {
                if n == 0 || has_cmd_mods(ev) {
                    return;
                }
                let ok = |i: &usize| usable.contains(i);
                let next = match ev.keystroke.key.as_str() {
                    "left" | "up" => (1..=n).map(|k| (selected + n - k) % n).find(ok),
                    "right" | "down" => (1..=n).map(|k| (selected + k) % n).find(ok),
                    "home" => usable.first().copied(),
                    "end" => usable.last().copied(),
                    _ => return,
                };
                cx.stop_propagation();
                if let Some(i) = next.filter(|&i| i != selected) {
                    keys(this, i, window, cx);
                    cx.notify();
                }
            }))
            .when(ring, |d| d.child(focus_ring(&t, radius::MD)))
            .when(ring && off.iter().any(Option::is_some), |d| {
                let mut why: Vec<(Vec<&str>, &str)> = Vec::new();
                for (label, w) in options.iter().zip(&off) {
                    let Some(w) = w.as_ref().map(|w| -> &str { w.as_ref() }) else { continue };
                    match why.iter_mut().find(|(_, r)| *r == w) {
                        Some((labels, _)) => labels.push(label),
                        None => why.push((vec![label], w)),
                    }
                }
                let msg = why
                    .into_iter()
                    .map(|(l, w)| format!("{}: {w}", l.join(", ")))
                    .collect::<Vec<_>>()
                    .join("\n");
                d.child(focus_tip(&t, msg, tsize::CONTROL_MD))
            })
            .children(options.iter().enumerate().map(|(i, label)| {
                let (on, why, f, group) = (i == selected, off[i].clone(), on_select.clone(), key.to_string());
                let dead = why.is_some();
                let (name, count) = label.split_once('\u{a0}').map_or((*label, None), |(n, c)| (n, Some(c)));
                let ink = if on {
                    t.text_primary
                } else if dead {
                    t.text_disabled
                } else {
                    t.text_secondary
                };
                div()
                    .id(SharedString::from(format!("{key}-{i}")))
                    .when_some(why, |d, w| d.tooltip(tip(w, None)))
                    .h_full()
                    .px(px(10.))
                    .when(fill, |d| d.flex_1())
                    .center()
                    .rounded(px(radius::SM))
                    .border_1()
                    .border_color(folo_ui::transparent_black())
                    .when(on, |d| {
                        let hot = crate::theme::over(t.bg_raised, t.bg_hover);
                        d.bg(t.bg_raised).border_color(t.line_control).hover(move |s| s.bg(hot))
                    })
                    .when(!dead, |d| {
                        d.cursor_pointer()
                            .when(!on, |d| d.hover(|s| s.bg(t.bg_hover)))
                            .active(|s| s.bg(t.bg_active))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.fh(group.clone(), cx));
                                f(this, i, window, cx);
                                cx.notify();
                            }))
                    })
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .gap(px(6.))
                            .child(
                                text(ty::SM, ink)
                                    .font_weight(FontWeight::NORMAL)
                                    .whitespace_nowrap()
                                    .tnum()
                                    .child(name.to_string()),
                            )
                            .children(count.map(|c| {
                                text(ty::SM, t.text_tertiary).tnum().whitespace_nowrap().child(c.to_string())
                            })),
                    )
            }))
    }
}

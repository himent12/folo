//! Interactive inputs and navigation controls: search, scrollbars, chart groups, sliders, tabs, and segmented pickers.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AccessibleRole, AccessibleValue, AnyElement, Context, Div, Entity, Focusable, FontWeight, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, ParentElement, SharedString,
    Stateful, StatefulInteractiveElement, Styled, Window, canvas, div, px, relative,
};

use super::select::{OnSelect, resolve_disabled};
use super::{focus_tip, has_cmd_mods, tip};
use crate::app::{Drag, FoloApp, act, focus_ring};
use crate::input::TextInput;
use crate::theme::{radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

/// Which shared chart cursor a chart group drives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cursor {
    Run,
    Pr,
}

pub struct Tab {
    pub label: SharedString,
    pub meta: Option<SharedString>,
}

impl Tab {
    pub fn new(label: impl Into<SharedString>, meta: Option<String>) -> Self {
        Tab { label: label.into(), meta: meta.map(Into::into) }
    }
}

impl FoloApp {
    pub fn search_field(
        &self,
        key: &str,
        input: Entity<TextInput>,
        width: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let fh = input.read(cx).focus_handle(cx);
        let ring = self.ring(&fh, window);
        let clear = (!input.read(cx).text().is_empty()).then(|| {
            let (to_clear, clear_key) = (input.clone(), format!("{key}-clear"));
            let el = div()
                .id(SharedString::from(clear_key.clone()))
                .size(px(20.))
                .center()
                .flex_none()
                .rounded(px(radius::SM))
                .cursor_pointer()
                .hover(|s| s.bg(t.bg_hover))
                .child(icon("icons/x.svg", 12., t.text_tertiary));
            self.bind_with_tip(
                el,
                &clear_key,
                radius::SM,
                "Clear search",
                20.,
                window,
                cx,
                act(move |_, w, cx| {
                    to_clear.update(cx, |i, cx| i.set_text("", cx));
                    w.focus(&to_clear.read(cx).focus_handle(cx));
                    cx.notify();
                }),
            )
            .into_any_element()
        });
        let focus_fh = fh.clone();
        div()
            .relative()
            .w(px(width))
            .h(px(tsize::CONTROL_MD))
            .px(px(10.))
            .row()
            .flex_none()
            .gap(px(6.))
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(if fh.is_focused(window) { t.accent_line } else { t.line_control })
            .cursor_text()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |_, _: &MouseDownEvent, w, cx| (w.focus(&focus_fh), cx.notify()).0),
            )
            .when(ring, |d| d.child(focus_ring(&t, radius::MD)))
            .child(icon("icons/search.svg", 14., t.text_tertiary))
            .child(div().flex_1().min_w_0().text_size(px(ty::SM.size)).child(input))
            .when_some(clear, |d, c| d.child(c))
            .into_any_element()
    }

    /// Draggable overlay scroll thumb (click on track jumps to pointer).
    pub fn scrollbar(&self, handle: folo_ui::ScrollHandle, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let paint = handle.clone();
        let persistent = handle.ptr_eq(&self.dialog_scroll);
        let hot = self.scroll_drag.as_ref().is_some_and(|(h, _, _)| h.ptr_eq(&handle));
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .right_0()
            .w(px(12.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    let Some(g) = ThumbGeo::of(&handle) else { return };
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
                canvas(|_, _, _| (), move |_, _, w, cx| paint_thumb(&t, &paint, hot, persistent, w, cx))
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
            scroll_edges(&handle, bg, inset, radius).map(IntoElement::into_any_element).collect();
        v.push(self.scrollbar(handle, cx));
        v
    }

    fn cursor_mut(&mut self, c: Cursor) -> &mut Option<f32> {
        match c {
            Cursor::Run => &mut self.chart_hover,
            Cursor::Pr => &mut self.pr_hover,
        }
    }

    /// Wrap a group of charts in one Tab stop: ←/→ step by `step` (Shift ×10), Home/End jump, Esc clears.
    #[allow(clippy::too_many_arguments)]
    pub fn chart_group(
        &self,
        key: &str,
        step: f32,
        end: f32,
        cursor: Cursor,
        content: Div,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let fh = self.fh(key.to_string(), cx);
        let ring = self.ring(&fh, window);
        content
            .id(SharedString::from(key.to_string()))
            .track_focus(&fh)
            .when(key == "run-charts" && window.accessibility_requested(), |d| {
                let value = if fh.is_focused(window) {
                    self.run_chart_readout(step)
                } else {
                    "Focus to inspect metrics".into()
                };
                d.accessible(
                    "Training charts",
                    AccessibleRole::Chart {
                        value,
                        help: "Left and Right inspect epochs, Up and Down change charts, Escape clears",
                    },
                )
            })
            .relative()
            .on_action(cx.listener(move |this, _: &crate::app::Dismiss, _, cx| {
                let cur = this.cursor_mut(cursor);
                if cur.is_some() {
                    *cur = None;
                    cx.notify();
                } else {
                    cx.propagate();
                }
            }))
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, _, cx| {
                if has_cmd_mods(ev) {
                    return;
                }
                let big = if ev.keystroke.modifiers.shift { 10. } else { 1. };
                let cur = this.cursor_mut(cursor);
                let end = end.clamp(0.0, 1.0);
                let at = cur.map_or(end, |c| c.min(end));
                let next = match ev.keystroke.key.as_str() {
                    "left" if cur.is_none() => Some(end),
                    "left" => Some((at - step * big).max(0.0)),
                    "right" => Some((at + step * big).min(end)),
                    "home" => Some(0.0),
                    "end" => Some(end),
                    "escape" if cur.is_some() => None,
                    _ => return,
                };
                *cur = next;
                cx.stop_propagation();
                cx.notify();
            }))
            .when(ring, |d| {
                self.hint_keys(
                    "← → inspect · Shift ×10 · Home / End · PgUp / PgDn scroll the page · Esc clears",
                );
                d.child(focus_ring(&t, radius::LG))
            })
            .into_any_element()
    }

    /// Horizontal slider over `[min, max]` supporting click, drag, arrows (Shift ×10), Home, and End.
    #[allow(clippy::too_many_arguments)]
    pub fn slider(
        &self,
        key: &'static str,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let dragging = self.drag.as_ref().is_some_and(|d| d.id == key);
        let (min, max) = match self.slider_ranges.borrow().get(key) {
            Some(&r) if dragging => r,
            _ => (min, max),
        };
        self.slider_ranges.borrow_mut().insert(key, (min, max));
        let fh = self.fh(key, cx);
        let ring = self.ring(&fh, window);
        let span = max - min;
        let valid = span.is_finite() && span > 0.0 && value.is_finite();
        let f = if valid { ((value - min) / span).clamp(0.0, 1.0) } else { 0.0 };
        let (store, fill_color) = (self.slider_bounds.clone(), t.accent_fill());
        div()
            .id(key)
            .track_focus(&fh)
            .when(window.accessibility_requested() && valid, |d| {
                d.when_some(super::accessibility::slider_name(key), |d, name| {
                    d.accessible(
                        name,
                        AccessibleRole::Slider { value: value.clamp(min, max), min, max, step },
                    )
                    .on_accessible_value(cx.listener(move |this, v, _, cx| {
                        this.set_accessible_slider(key, v, cx);
                    }))
                })
            })
            .relative()
            .w_full()
            .h(px(28.))
            .my(px(-4.))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    window.focus(&this.fh(key, cx));
                    this.drag = Some(Drag { id: key });
                    let b = this.slider_bounds.borrow().get(key).copied();
                    if let Some(b) = b
                        && b.size.width > px(0.)
                    {
                        this.set_slider(key, ((ev.position.x - b.left()) / b.size.width).clamp(0.0, 1.0), cx);
                    }
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, _, cx| {
                if has_cmd_mods(ev) || !span.is_finite() || span <= 0.0 {
                    return;
                }
                let s = step / span * if ev.keystroke.modifiers.shift { 10.0 } else { 1.0 };
                let next = match ev.keystroke.key.as_str() {
                    "left" | "down" => f - s,
                    "right" | "up" => f + s,
                    "home" => 0.0,
                    "end" => 1.0,
                    _ => return,
                };
                if key != "play-iou" || next.clamp(0., 1.) != f {
                    this.adjust_slider(key, next, cx);
                }
                cx.stop_propagation();
            }))
            .child(
                canvas(
                    move |b, _, _| {
                        store.borrow_mut().insert(key, b);
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .left(px(7.))
                .right(px(7.))
                .top_0()
                .bottom_0(),
            )
            .child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .top(px(12.5))
                    .h(px(3.))
                    .rounded_full()
                    .bg(t.line_control)
                    .child(
                        div().absolute().left_0().top_0().h_full().w(px(8.)).rounded_l_full().bg(fill_color),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(px(7.))
                            .right(px(7.))
                            .top_0()
                            .h_full()
                            .child(div().h_full().w(relative(f)).bg(fill_color)),
                    ),
            )
            .child(
                div().absolute().left(px(7.)).right(px(7.)).top_0().bottom_0().child(
                    div()
                        .absolute()
                        .left(relative(f))
                        .ml(px(-7.))
                        .top(px(7.))
                        .size(px(14.))
                        .rounded_full()
                        .bg(if dragging { fill_color } else { folo_ui::white() })
                        .border_2()
                        .border_color(fill_color)
                        .shadow(t.shadow_sm())
                        .hover(|s| {
                            s.shadow(t.shadow_md()).bg(crate::theme::over(folo_ui::white(), t.accent_muted))
                        })
                        .when(ring, |d| d.child(focus_ring(&t, 7.))),
                ),
            )
    }

    /// Accessibility sets an absolute value, even when the thumb already shows that value.
    pub(crate) fn set_accessible_slider(
        &mut self,
        key: &str,
        value: &AccessibleValue,
        cx: &mut Context<Self>,
    ) {
        let range = self.slider_ranges.borrow().get(key).copied();
        if let (AccessibleValue::Range(x), Some((min, max))) = (value, range) {
            self.adjust_slider(key, (*x - min) / (max - min), cx);
        }
    }

    fn adjust_slider(&mut self, key: &str, fraction: f32, cx: &mut Context<Self>) {
        self.set_slider(key, fraction.clamp(0., 1.), cx);
        if key == "play-iou" {
            self.on_play_iou_changed(cx);
        }
    }

    /// Map a slider fraction in `0..=1` to its quantized state value.
    pub fn set_slider(&mut self, key: &str, frac: f32, cx: &mut Context<Self>) {
        let q = |v: f32, step: f32| (v / step).round() * step;
        let range = self.slider_ranges.borrow().get(key).copied();
        let at = |lo: f32, hi: f32| {
            let (lo, hi) = range.unwrap_or((lo, hi));
            lo + frac * (hi - lo)
        };
        let snap = |v: f32, step: f32| if frac <= 0. || frac >= 1. { v } else { q(v, step) };
        let clamp_q = |(lo, hi, step): (f32, f32, f32)| q(at(lo, hi), step).clamp(lo, hi);
        match key {
            "play-conf" => self.set_play_conf(q(at(0.05, 0.95), 0.01).max(range.map_or(0.05, |r| r.0)), cx),
            "play-iou" => {
                let v = q(at(0.3, 0.95), 0.01);
                if (v - self.play_iou).abs() > 1e-4 {
                    self.play_iou = v;
                    self.cancel_play_batch();
                }
            }
            "world-ep-frame" => {
                self.world_seek_frame(at(0., self.world.inspector.last() as f32).round() as u32, cx)
            }
            "sample-conf" => self.sample_conf = clamp_q(crate::screens::runs::SAMPLE_CONF),
            "rl-step" => {
                let last = self.world.rl.frames.len();
                self.world.rl.seek((at(1., last as f32).round() as usize).saturating_sub(1));
            }
            "model-cli-conf" => self.model_cli.predict_conf = clamp_q(crate::screens::models::MODEL_CLI_CONF),
            "model-cli-iou" => self.model_cli.predict_iou = clamp_q(crate::screens::models::MODEL_CLI_IOU),
            _ => {
                let set_txt = |input: &Entity<TextInput>, v: String, cx: &mut Context<Self>| {
                    input.clone().update(cx, |i, cx| i.set_text(v, cx));
                };
                if let Some(f) = self.new_run.as_mut() {
                    match key {
                        "nr-epochs" => {
                            f.epochs = snap(at(10., 300.), 5.).round().clamp(1., 10_000.);
                            f.epochs_invalid = false;
                            set_txt(&f.epochs_input, format!("{:.0}", f.epochs), cx);
                            if let Some(v) = f.follow_epochs() {
                                set_txt(&f.close_input, v, cx);
                            } else if !f.close_auto {
                                let close = f.close_input.read(cx).text();
                                f.check_close(&close);
                            }
                        }
                        "nr-lr0" => {
                            f.lr0 = snap(at(0.001, 0.05), 0.001).clamp(1e-6, 9.9999);
                            set_txt(&f.lr_input, crate::app::format_lr(f.lr0), cx);
                        }
                        "nr-mosaic" => f.mosaic = q(at(0., 1.), 0.05),
                        "nr-mixup" => f.mixup = q(at(0., 0.5), 0.05),
                        "nr-fliplr" => f.fliplr = q(at(0., 1.), 0.05),
                        "nr-close" => {
                            f.close_auto = false;
                            f.close_mosaic = snap(at(0., 30.), 1.).round().max(0.);
                            let v = format!("{:.0}", f.close_mosaic);
                            set_txt(&f.close_input, v.clone(), cx);
                            f.check_close(&v);
                        }
                        "nr-scale" => f.scale = q(at(0., 0.9), 0.05),
                        _ => {}
                    }
                }
            }
        }
        cx.notify();
    }

    pub fn tabs(
        &self,
        key: &str,
        tabs: Vec<Tab>,
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Div {
        let (t, n) = (theme(cx), tabs.len().max(1));
        let items: Vec<_> = tabs
            .into_iter()
            .enumerate()
            .map(|(i, tab)| {
                let (on, id) = (i == selected, format!("{key}-{i}"));
                let (keys, f, tab_key) = (on_select.clone(), on_select.clone(), key.to_string());
                let el = div()
                    .id(SharedString::from(id.clone()))
                    .h(px(tsize::CONTROL_LG))
                    .row()
                    .border_b_2()
                    .border_color(if on { t.accent_line } else { folo_ui::transparent_black() })
                    .cursor_pointer()
                    .child(
                        div()
                            .id(SharedString::from(format!("{id}-in")))
                            .h(px(26.))
                            .px(px(6.))
                            .row()
                            .gap(px(6.))
                            .rounded(px(radius::SM))
                            .hover(|s| s.bg(t.bg_hover))
                            .active(|s| s.bg(t.bg_active))
                            .child(
                                text(ty::BASE, if on { t.text_primary } else { t.text_secondary })
                                    .font_weight(FontWeight::MEDIUM)
                                    .whitespace_nowrap()
                                    .child(tab.label),
                            )
                            .children(tab.meta.map(|m| {
                                text(ty::BASE, t.text_tertiary).tnum().whitespace_nowrap().child(m)
                            })),
                    )
                    .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, window, cx| {
                        if has_cmd_mods(ev) {
                            return;
                        }
                        let next = match ev.keystroke.key.as_str() {
                            "left" => (i + n - 1) % n,
                            "right" => (i + 1) % n,
                            "home" => 0,
                            "end" => n - 1,
                            _ => return,
                        };
                        cx.stop_propagation();
                        if next != i {
                            keys(this, next, window, cx);
                            window.focus(&this.fh(format!("{tab_key}-{next}"), cx));
                            cx.notify();
                        }
                    }));
                self.bind(
                    el,
                    &id,
                    radius::SM,
                    window,
                    cx,
                    act(move |this, w, cx| (f(this, i, w, cx), cx.notify()).0),
                )
                .into_any_element()
            })
            .collect();
        div().flex().gap(px(12.)).children(items)
    }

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
        let (ring, n, keys) = (self.ring(&fh, window), options.len(), on_select.clone());
        let (off, usable) = resolve_disabled(n, disabled);
        div()
            .id(SharedString::from(key.to_string()))
            .track_focus(&fh)
            .when(window.accessibility_requested(), |d| {
                d.when_some(
                    super::accessibility::choice(key, options.get(selected).copied(), !usable.is_empty()),
                    |d, (name, role)| d.accessible(name, role),
                )
            })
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
                        let fill = crate::theme::over(t.bg_raised, t.bg_selected);
                        let hot = crate::theme::over(fill, t.bg_hover);
                        d.bg(fill).border_color(t.line_control).hover(move |s| s.bg(hot))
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
                                    .when(on, |d| d.font_weight(FontWeight::MEDIUM))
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

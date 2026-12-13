//! Selects: dropdown trigger, listbox popup, and incremental keyboard typeahead.

use std::time::{Duration, Instant};

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, ClickEvent, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseMoveEvent,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div, px, relative,
};

use super::{has_cmd_mods, tip};
use crate::app::{FoloApp, focus_ring};
use crate::theme::{radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

pub(super) fn resolve_disabled(
    n: usize,
    disabled: &[Option<SharedString>],
) -> (Vec<Option<SharedString>>, Vec<usize>) {
    let off: Vec<Option<SharedString>> = (0..n).map(|i| disabled.get(i).cloned().flatten()).collect();
    let usable: Vec<usize> = (0..n).filter(|&i| off[i].is_none()).collect();
    (off, usable)
}

#[derive(Default)]
pub struct SelectTypeahead {
    query: String,
    last: Option<Instant>,
    menu: Option<&'static str>,
    scroll_anchor: Option<Option<folo_ui::Pixels>>,
}

const TYPEAHEAD_WINDOW: Duration = Duration::from_millis(800);
const MENU_MIN_W: f32 = 300.;

impl SelectTypeahead {
    pub fn clear(&mut self) {
        self.query.clear();
        self.last = None;
        self.menu = None;
    }

    pub(crate) fn reset_scroll_anchor(&mut self) {
        self.scroll_anchor = None;
    }

    pub(crate) fn scroll_moved(&mut self, current: Option<folo_ui::Pixels>) -> bool {
        match self.scroll_anchor {
            None => {
                self.scroll_anchor = Some(current);
                false
            }
            Some(initial) => initial != current,
        }
    }

    pub fn match_option(
        &mut self,
        menu: &'static str,
        ch: char,
        now: Instant,
        labels: &[SharedString],
        disabled: &[bool],
        current: usize,
    ) -> Option<usize> {
        let n = labels.len();
        if n == 0 {
            self.clear();
            return None;
        }
        if self.menu != Some(menu)
            || self.last.is_none_or(|t| now.saturating_duration_since(t) > TYPEAHEAD_WINDOW)
        {
            self.query.clear();
            self.menu = Some(menu);
        }
        self.last = Some(now);
        let ch_lower: String = ch.to_lowercase().collect();
        let cur = current % n;
        let is_off = |i: usize| disabled.get(i).copied().unwrap_or(false);
        let find = |prefix: &str, start: usize| {
            (0..n)
                .map(|off| (start + off) % n)
                .find(|&i| !is_off(i) && labels[i].to_lowercase().starts_with(prefix))
        };
        if self.query.is_empty() {
            self.query = ch_lower;
            let start = if !is_off(cur) && labels[cur].to_lowercase().starts_with(&self.query) {
                (cur + 1) % n
            } else {
                0
            };
            return find(&self.query, start);
        }
        if self.query == ch_lower {
            return find(&ch_lower, (cur + 1) % n);
        }
        let extended = format!("{}{ch_lower}", self.query);
        if let Some(hit) = find(&extended, cur) {
            self.query = extended;
            return Some(hit);
        }
        self.query = ch_lower;
        find(&self.query, (cur + 1) % n)
    }
}

fn menu_box(trigger: (f32, f32), viewport_w: f32) -> (f32, f32) {
    let trig_w = (trigger.1 - trigger.0).max(0.);
    let w = if viewport_w > 16. { trig_w.max(MENU_MIN_W).min(viewport_w - 16.) } else { trig_w };
    let max_left = (viewport_w - 8. - w).max(8.);
    let raw_left = if trigger.0 + w <= viewport_w - 8. {
        trigger.0
    } else if trigger.1 - w >= 8. {
        trigger.1 - w
    } else {
        max_left
    };
    (w, raw_left.clamp(8., max_left) - trigger.0)
}

pub type OnSelect = std::rc::Rc<dyn Fn(&mut FoloApp, usize, &mut Window, &mut Context<FoloApp>)>;

impl FoloApp {
    pub(crate) fn close_menus(&mut self) -> bool {
        let was_open = self.menu_open.is_some() || self.export_open;
        if was_open {
            self.menu_open = None;
            self.menu_trigger.set(None);
            self.menu_typeahead.clear();
            self.menu_typeahead.reset_scroll_anchor();
            self.export_open = false;
        }
        was_open
    }

    fn set_select_menu(&mut self, open: Option<&'static str>, initial_hl: usize) {
        self.menu_open = open;
        self.menu_trigger.set(None);
        self.menu_typeahead.reset_scroll_anchor();
        if open.is_some() {
            self.export_open = false;
        }
        self.menu_hl = initial_hl;
        self.menu_typeahead.clear();
        self.menu_scroll.scroll_to_item(initial_hl);
    }

    pub(crate) fn menu_scroll_handle(&self) -> Option<folo_ui::ScrollHandle> {
        if self.new_run.is_some()
            || self.register.is_some()
            || self.synth.is_some()
            || self.cloud.connect.is_some()
        {
            Some(self.dialog_scroll.clone())
        } else if self.modal_open()
            || (matches!(self.route, crate::app::Route::Dataset(_))
                && self.ds_tab == crate::app::DsTab::Images)
        {
            None
        } else if self.route == crate::app::Route::Playground {
            Some(self.play_side_scroll.clone())
        } else {
            Some(self.page_scroll.clone())
        }
    }

    pub(crate) fn menu_clip_bounds(&self) -> Option<folo_ui::Bounds<folo_ui::Pixels>> {
        let b = self.menu_scroll_handle()?.bounds();
        (b.size.height > px(0.)).then_some(b)
    }

    pub(crate) fn menu_scroll_offset(&self) -> Option<folo_ui::Pixels> {
        self.menu_scroll_handle().map(|h| h.offset().y)
    }

    pub(crate) fn menu_trigger_clipped_out(&self) -> bool {
        let (Some(b), Some(clip)) = (self.menu_trigger.get(), self.menu_clip_bounds()) else { return false };
        b.bottom() <= clip.top() || b.top() >= clip.bottom()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        key: &'static str,
        current: SharedString,
        options: Vec<(SharedString, Option<SharedString>)>,
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> AnyElement {
        self.select_full(key, current, options, selected, &[], &[], false, window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_with(
        &self,
        key: &'static str,
        current: SharedString,
        options: Vec<(SharedString, Option<SharedString>)>,
        selected: usize,
        disabled: &[Option<SharedString>],
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> AnyElement {
        self.select_full(key, current, options, selected, disabled, &[], false, window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_select(
        &self,
        key: &'static str,
        current: SharedString,
        options: Vec<(SharedString, Option<SharedString>)>,
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> AnyElement {
        self.select_full(key, current, options, selected, &[], &[], true, window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn class_select(
        &self,
        key: &'static str,
        current: SharedString,
        options: Vec<(SharedString, Option<SharedString>)>,
        classes: &[Option<u32>],
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> AnyElement {
        self.select_full(key, current, options, selected, &[], classes, true, window, cx, on_select)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_full(
        &self,
        key: &'static str,
        current: SharedString,
        options: Vec<(SharedString, Option<SharedString>)>,
        selected: usize,
        disabled: &[Option<SharedString>],
        classes: &[Option<u32>],
        compact: bool,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> AnyElement {
        let t = theme(cx);
        let trigger_h = if compact { tsize::CONTROL_MD } else { tsize::CONTROL_LG };
        let class_of = |i: usize| classes.get(i).copied().flatten();
        let (open, fh, n) = (self.menu_open == Some(key), self.fh(key, cx), options.len());
        let (ring, empty, keys) = (self.ring(&fh, window), n == 0, on_select.clone());
        let (off, usable) = resolve_disabled(n, disabled);
        let (first, last) = (usable.first().copied().unwrap_or(0), usable.last().copied().unwrap_or(0));
        let initial_hl = if selected < n && off[selected].is_none() { selected } else { first };
        let nav_usable = move |i: usize, delta: isize| {
            if delta == 1 {
                usable.iter().find(|&&u| u > i).copied().unwrap_or(i)
            } else if delta == -1 {
                usable.iter().rev().find(|&&u| u < i).copied().unwrap_or(i)
            } else if usable.is_empty() {
                i
            } else {
                let pos = usable.binary_search(&i).unwrap_or_else(|p| p.min(usable.len() - 1));
                let target = if delta > 0 {
                    (pos + delta as usize).min(usable.len() - 1)
                } else {
                    pos.saturating_sub((-delta) as usize)
                };
                usable[target]
            }
        };
        let hl = if open { self.menu_hl.min(n.saturating_sub(1)) } else { selected };
        let menu_scroll = self.menu_scroll.clone();
        let dead: Vec<bool> = off.iter().map(Option::is_some).collect();
        let labels: Vec<SharedString> = options.iter().map(|(l, _)| l.clone()).collect();
        let trigger = div()
            .id(key)
            .track_focus(&fh)
            .when(window.accessibility_requested(), |d| {
                let detail = options.get(hl).and_then(|_| self.public_option(key, hl));
                d.when_some(
                    super::accessibility::dropdown(key, selected, hl, open, &dead, detail),
                    |d, (name, role)| d.accessible(name, role),
                )
            })
            .relative()
            .h(px(trigger_h))
            .w_full()
            .px(px(10.))
            .row()
            .gap(px(8.))
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(if open { t.accent_line } else { t.line_control })
            .cursor_pointer()
            .hover(|s| s.border_color(t.text_tertiary))
            .active(|s| s.bg(t.bg_active))
            .when(open, |d| {
                let (cell, scroll_handle) = (self.menu_trigger.clone(), self.menu_scroll_handle());
                d.child(
                    folo_ui::canvas(
                        move |b, window, _| {
                            if cell.get().is_none()
                                && let Some(h) = &scroll_handle
                            {
                                let vp = h.bounds();
                                if vp.size.height > px(0.)
                                    && (b.top() < vp.top() || b.bottom() > vp.bottom())
                                    && crate::app::reveal_bounds_in_scroll(b, h, window)
                                {
                                    return;
                                }
                            }
                            if cell.get() != Some(b) {
                                cell.set(Some(b));
                                window.request_animation_frame();
                            }
                        },
                        |_, _, _, _| {},
                    )
                    .inset_fill(),
                )
            })
            .on_click(cx.listener(move |this, ev: &ClickEvent, window, cx| {
                if ev.is_keyboard() || empty {
                    return;
                }
                window.focus(&this.fh(key, cx));
                let next = (this.menu_open != Some(key)).then_some(key);
                this.set_select_menu(next, initial_hl);
                cx.notify();
            }))
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, window, cx| {
                let is_open = this.menu_open == Some(key);
                if n == 0 || has_cmd_mods(ev) {
                    return;
                }
                let cur = this.menu_hl.min(n - 1);
                let nav = match ev.keystroke.key.as_str() {
                    "enter" | "space" if is_open => {
                        let visible = this.menu_trigger.get().is_some() && !this.menu_trigger_clipped_out();
                        this.close_menus();
                        if visible && cur != selected && !dead[cur] {
                            keys(this, cur, window, cx);
                        }
                        None
                    }
                    "enter" | "space" | "down" | "up" if !is_open => {
                        this.set_select_menu(Some(key), initial_hl);
                        None
                    }
                    "down" => Some(nav_usable(cur, 1)),
                    "up" => Some(nav_usable(cur, -1)),
                    "pagedown" if is_open => Some(nav_usable(cur, 8)),
                    "pageup" if is_open => Some(nav_usable(cur, -8)),
                    "home" if is_open => Some(first),
                    "end" if is_open => Some(last),
                    "escape" if is_open => (this.close_menus(), None).1,
                    "tab" if is_open => {
                        this.close_menus();
                        return;
                    }
                    _ if is_open => {
                        let typed = ev.keystroke.key_char.as_deref().unwrap_or(ev.keystroke.key.as_str());
                        let mut chars = typed.chars();
                        let Some(ch) = chars
                            .next()
                            .filter(|c| chars.next().is_none() && !c.is_control() && !c.is_whitespace())
                        else {
                            return;
                        };
                        if let Some(next) = this.menu_typeahead.match_option(
                            key,
                            ch,
                            cx.background_executor().now(),
                            &labels,
                            &dead,
                            cur,
                        ) {
                            this.menu_hl = next;
                            this.menu_scroll.scroll_to_item(next);
                        }
                        None
                    }
                    _ => return,
                };
                if let Some(next) = nav {
                    this.menu_typeahead.clear();
                    this.menu_hl = next;
                    this.menu_scroll.scroll_to_item(next);
                }
                cx.stop_propagation();
                cx.notify();
            }))
            .when(ring, |d| d.child(focus_ring(&t, radius::MD)))
            .children(class_of(selected).map(|c| class_swatch(&t, c, 8.)))
            .child(
                text(if compact { ty::SM } else { ty::BASE }, t.text_primary)
                    .flex_1()
                    .ellipsis()
                    .child(current),
            )
            .child(icon(
                if open { "icons/chevron-up.svg" } else { "icons/chevron-down.svg" },
                14.,
                t.text_tertiary,
            ));

        let want = (n as f32 * 33. + 8.).min(288.);
        let top_edge =
            self.menu_clip_bounds().map_or(tsize::TOPBAR, |c| f32::from(c.top()).max(tsize::TOPBAR)) + 12.;
        let (up, max_h) = match self.menu_trigger.get() {
            Some(b) if open => {
                let below = (f32::from(window.viewport_size().height) - f32::from(b.bottom()) - 12.).max(0.);
                let above = (f32::from(b.top()) - top_edge).max(0.);
                if below >= want || below >= above {
                    (false, below.min(288.))
                } else {
                    (true, above.min(288.))
                }
            }
            _ => (false, 288.),
        };
        let show_menu =
            open && !empty && self.menu_trigger.get().is_some() && !self.menu_trigger_clipped_out();
        let wide = self.menu_trigger.get().filter(|_| show_menu).map(|b| {
            menu_box((f32::from(b.left()), f32::from(b.right())), f32::from(window.viewport_size().width))
        });
        let menu_chrome = if show_menu {
            self.scroll_chrome(menu_scroll.clone(), t.bg_overlay, 0., radius::LG - 1., cx)
        } else {
            Vec::new()
        };
        let menu = show_menu.then(|| {
            folo_ui::deferred(
                div()
                    .absolute()
                    .map(|d| if up { d.bottom(px(trigger_h + 4.)) } else { d.top(px(trigger_h + 4.)) })
                    .map(|d| match wide {
                        Some((w, left)) => d.left(px(left)).w(px(w)),
                        None => d.left_0().right_0(),
                    })
                    .occlude()
                    .on_mouse_down_out(cx.listener(move |this, ev: &folo_ui::MouseDownEvent, _, cx| {
                        let on_trigger = this.menu_trigger.get().is_some_and(|b| b.contains(&ev.position));
                        if this.menu_open == Some(key) && !on_trigger {
                            this.close_menus();
                            cx.notify();
                        }
                    }))
                    .overlay_box(&t, radius::LG)
                    .shadow(t.shadow_lg())
                    .child(
                        div()
                            .id(SharedString::from(format!("{key}-menu")))
                            .max_h(px(max_h.max(64.)))
                            .overflow_y_scroll()
                            .track_scroll(&menu_scroll)
                            .p(px(4.))
                            .col()
                            .gap(px(1.))
                            .children(options.into_iter().enumerate().map(|(i, (label, detail))| {
                                let (f, on, lit, why) =
                                    (on_select.clone(), i == selected, i == hl, off[i].clone());
                                let (dead, has_detail) = (why.is_some(), detail.is_some());
                                div()
                                    .id(SharedString::from(format!("{key}-opt-{i}")))
                                    .flex_none()
                                    .h(px(32.))
                                    .px(px(8.))
                                    .row()
                                    .gap(px(8.))
                                    .rounded(px(radius::SM))
                                    .when_some(why, |d, w| d.tooltip(tip(w, None)))
                                    .when(on && !lit, |d| d.bg(t.bg_selected))
                                    .when(lit && !on, |d| d.bg(t.bg_hover))
                                    .when(lit && on, |d| d.bg(crate::theme::over(t.bg_selected, t.bg_hover)))
                                    .when(!dead, |d| {
                                        d.cursor_pointer()
                                            .hover(|s| s.bg(t.bg_hover))
                                            .active(|s| s.bg(t.bg_active))
                                            .on_mouse_move(cx.listener(
                                                move |this, _: &MouseMoveEvent, _, cx| {
                                                    if this.menu_hl != i {
                                                        this.menu_hl = i;
                                                        cx.notify();
                                                    }
                                                },
                                            ))
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                f(this, i, window, cx);
                                                this.close_menus();
                                                cx.notify();
                                            }))
                                    })
                                    .children(class_of(i).map(|c| class_swatch(&t, c, 8.)))
                                    .child(
                                        text(ty::BASE, if dead { t.text_tertiary } else { t.text_primary })
                                            .map(|d| {
                                                if has_detail {
                                                    d.flex_none().max_w(relative(0.7))
                                                } else {
                                                    d.flex_1()
                                                }
                                            })
                                            .ellipsis()
                                            .child(label),
                                    )
                                    .when_some(detail, |d, s| {
                                        d.child(
                                            text(ty::SM, t.text_tertiary)
                                                .tnum()
                                                .flex_1()
                                                .min_w(px(0.))
                                                .text_right()
                                                .ellipsis()
                                                .child(s),
                                        )
                                    })
                                    .child(
                                        div().w(px(14.)).flex_none().when(on, |d| {
                                            d.child(icon("icons/check.svg", 14., t.accent_text))
                                        }),
                                    )
                            })),
                    )
                    .children(menu_chrome),
            )
            .with_priority(2)
        });
        div().relative().w_full().child(trigger).children(menu).into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_narrow_select_opens_a_wider_menu_toward_the_room() {
        assert_eq!(
            (menu_box((1000., 1220.), 1280.), menu_box((600., 820.), 1280.), menu_box((900., 1240.), 1280.)),
            ((300., -80.), (300., 0.), (340., 0.))
        );
        let (w, off) = menu_box((80., 220.), 360.);
        assert!(w == 300. && 80. + off >= 8. && 80. + off + w <= 352.);
        for (l, r) in [(20., 200.), (200., 300.)] {
            let (w, off) = menu_box((l, r), 260.);
            assert_eq!((w, l + off, l + off + w), (244., 8., 252.));
        }
    }

    #[test]
    fn typeahead_matches_prefix_cycles_repeats_skips_disabled_and_expires() {
        let labels: Vec<SharedString> =
            ["Alpha", "Beta", "Bison", "Bravo", "Gamma"].into_iter().map(Into::into).collect();
        let disabled = [false, false, true, false, false];
        let (mut ta, t0) = (SelectTypeahead::default(), Instant::now());
        for (ch, ms, cur, want, reset) in [
            ('b', 0, 0, Some(1), false),
            ('b', 120, 1, Some(3), false),
            ('b', 240, 3, Some(1), false),
            ('b', 0, 0, Some(1), true),
            ('r', 150, 1, Some(3), false),
            ('g', 250, 3, Some(4), false),
            ('a', 1200, 4, Some(0), false),
        ] {
            if reset {
                ta.clear();
            }
            assert_eq!(
                ta.match_option("m", ch, t0 + Duration::from_millis(ms), &labels, &disabled, cur),
                want
            );
        }
        let a_labels: Vec<SharedString> = ["Aardvark", "Alpaca", "Ant"].into_iter().map(Into::into).collect();
        ta.clear();
        for (ms, cur, want) in [(0, 0, Some(1)), (100, 1, Some(2)), (200, 2, Some(0))] {
            assert_eq!(
                ta.match_option("a", 'a', t0 + Duration::from_millis(ms), &a_labels, &[false; 3], cur),
                want
            );
        }
    }
}

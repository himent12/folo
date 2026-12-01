//! Keyboard focus: stable handles per control, focus rings, scroll-into-view reveals,
//! Tab/F6 cycling trapped in the topmost overlay, and leaving keyboard mode on pointer press.

use std::cell::RefCell;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    App, Context, Entity, FocusHandle, Focusable, InteractiveElement, ParentElement, Pixels, ScrollHandle,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::input::TextInput;
use crate::theme::{Theme, size as tsize};

use super::{Action, FoloApp, Route};

fn input_focused(input: &Entity<TextInput>, window: &Window, cx: &App) -> bool {
    input.read(cx).focus_handle(cx).is_focused(window)
}

impl FoloApp {
    /// Returns a stable focus handle for `key`; tab order follows paint order.
    pub fn fh(&self, key: impl Into<SharedString>, cx: &mut Context<Self>) -> FocusHandle {
        self.focus.borrow_mut().entry(key.into()).or_insert_with(|| cx.focus_handle().tab_stop(true)).clone()
    }

    /// Focus handle for an ephemeral control: Tab stop while `shown`, preserved non-stop when hidden.
    pub fn passing_stop(&self, key: &str, shown: bool, cx: &mut Context<Self>) -> Option<FocusHandle> {
        if !shown && !self.focus.borrow().contains_key(key) {
            return None;
        }
        Some(self.fh(key.to_string(), cx).tab_stop(shown))
    }

    /// Records the focused control's key hint for the bottom key-hint strip.
    pub fn hint_keys(&self, keys: impl Into<SharedString>) {
        *self.key_hint.borrow_mut() = Some(keys.into());
    }

    /// True when keyboard mode is active and `fh` has focus.
    pub fn ring(&self, fh: &FocusHandle, window: &Window) -> bool {
        self.kb && fh.is_focused(window)
    }

    pub fn focus_key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.fh(key.to_string(), cx));
    }

    /// Focuses `key` in keyboard mode and schedules a scroll reveal on the active container.
    pub fn focus_key_and_reveal(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.kb = true;
        self.focus_key(key, window, cx);
        REVEAL
            .with(|r| *r.borrow_mut() = Some(vec![self.play_side_scroll.clone(), self.page_scroll.clone()]));
        cx.notify();
    }

    /// Wires focus tracking, ring, click, and Enter/Space activation directly onto `el` without
    /// focusing on mouse click or adding a wrapper `Div`.
    pub(super) fn bind_activate(
        &self,
        el: folo_ui::Stateful<folo_ui::Div>,
        key: impl Into<SharedString>,
        radius: f32,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> folo_ui::Stateful<folo_ui::Div> {
        let t = crate::theme::theme(cx);
        let fh = self.fh(key, cx);
        let ring = self.ring(&fh, window);
        let a2 = action.clone();
        el.track_focus(&fh)
            .on_click(cx.listener(move |this, ev: &folo_ui::ClickEvent, w, cx| {
                if !ev.is_keyboard() {
                    action(this, w, cx);
                }
            }))
            .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
                if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                    a2(this, w, cx);
                    cx.stop_propagation();
                }
            }))
            .when(ring, |d| d.child(focus_ring(&t, radius)))
    }

    /// Capture-phase mouse listener that clears keyboard mode (`kb = false`).
    pub(super) fn leave_kb(&self, cx: &mut Context<Self>) -> PressListener {
        Box::new(cx.listener(|this, _: &folo_ui::MouseDownEvent, _, cx| {
            if this.kb {
                this.kb = false;
                cx.notify();
            }
        }))
    }

    /// True when any `TextInput` holds focus, suppressing single-key page shortcuts.
    pub(crate) fn any_text_input_focused(&self, window: &Window, cx: &App) -> bool {
        let check = |i: &Entity<TextInput>| input_focused(i, window, cx);
        [
            &self.server_url,
            &self.ds_search,
            &self.ds_img_search,
            &self.run_search,
            &self.model_search,
            &self.bench_search,
            &self.label_search,
            &self.log_search,
        ]
        .into_iter()
        .any(check)
            || self.palette.as_ref().is_some_and(|p| check(&p.input))
            || self.new_run.as_ref().is_some_and(|f| {
                [&f.name, &f.epochs_input, &f.lr_input, &f.close_input, &f.hours_input].into_iter().any(check)
            })
            || self.synth.as_ref().is_some_and(|f| [&f.name, &f.images].into_iter().any(check))
            || self.cloud.connect.as_ref().is_some_and(|f| f.fields.iter().chain([&f.name]).any(check))
            || self
                .label
                .new_job
                .as_ref()
                .is_some_and(|f| [&f.name, &f.classes, &f.path, &f.instructions].into_iter().any(check))
            || self.label.add_folder.as_ref().is_some_and(|f| check(&f.path))
            || self.label.export_ds.as_ref().is_some_and(|f| check(&f.name))
            || self
                .bench
                .new_bench
                .as_ref()
                .is_some_and(|f| [&f.name, &f.gen_images, &f.gen_classes, &f.gen_seed].into_iter().any(check))
            || self.bench.design.as_ref().is_some_and(|f| check(&f.note))
            || self.bench.external.as_ref().is_some_and(|f| check(&f.name) || check(&f.file_path))
    }

    fn focus_in_scope(&self, window: &Window, cx: &App) -> bool {
        let has_prefix = |prefixes: &[&str]| {
            self.focus
                .borrow()
                .iter()
                .any(|(k, fh)| prefixes.iter().any(|p| k.starts_with(p)) && fh.is_focused(window))
        };
        let any_input = |inputs: &[&Entity<TextInput>]| inputs.iter().any(|i| input_focused(i, window, cx));
        if self.confirm_close.is_some() {
            has_prefix(&["close-", "dialog-close"])
        } else if let Some(p) = &self.palette {
            input_focused(&p.input, window, cx)
        } else if self.confirm_delete.is_some() {
            has_prefix(&["del-", "dialog-close"])
        } else if self.confirm_stop.is_some() {
            has_prefix(&["stop-", "dialog-close"])
        } else if self.cloud.disconnect.is_some() {
            has_prefix(&["cd-", "dialog-close"])
        } else if self.cloud.terminate.is_some() {
            has_prefix(&["ct-", "dialog-close"])
        } else if let Some(f) = &self.cloud.connect {
            has_prefix(&["cc-", "dialog-close"])
                || f.fields.iter().chain([&f.name]).any(|i| input_focused(i, window, cx))
        } else if let Some(f) = &self.new_run {
            has_prefix(&["nr-", "dialog-close"])
                || any_input(&[&f.name, &f.epochs_input, &f.lr_input, &f.close_input, &f.hours_input])
        } else if let Some(f) = &self.synth {
            has_prefix(&["syn-", "dialog-close"]) || any_input(&[&f.name, &f.images])
        } else if self.inspector.is_some() {
            has_prefix(&["insp-"]) || self.inspector_focus.is_focused(window)
        } else {
            true
        }
    }

    /// F6 / Shift+F6: cycles between sidebar, titlebar search, and page content.
    pub(super) fn cycle_region(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.modal_open() || self.palette.is_some() {
            return;
        }
        self.close_menus();
        let nav = self.route.section().nav_id();
        let in_nav = self
            .focus
            .borrow()
            .iter()
            .any(|(k, f)| (k.starts_with("nav-") || k.as_ref() == "connection") && f.is_focused(window));
        let at = if in_nav {
            0
        } else if self.fh("titlebar-search", cx).is_focused(window) {
            1
        } else {
            2
        };
        self.kb = true;
        match (at + if forward { 1 } else { 2 }) % 3 {
            0 => window.focus(&self.fh(nav, cx)),
            1 => window.focus(&self.fh("titlebar-search", cx)),
            _ => {
                window.focus(&self.fh("page-region", cx));
                self.cycle_focus(true, window, cx);
            }
        }
        cx.notify();
    }

    /// Tab / Shift+Tab focus traversal trapped within the topmost overlay.
    pub(super) fn cycle_focus(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        let containers = if self.inspector.is_some() {
            vec![self.insp_list_scroll.clone()]
        } else if self.new_run.is_some() || self.synth.is_some() || self.cloud.connect.is_some() {
            vec![self.dialog_scroll.clone()]
        } else if matches!(self.route, Route::Playground) {
            vec![self.play_side_scroll.clone(), self.page_scroll.clone()]
        } else if matches!(self.route, Route::Model(_)) {
            vec![self.pc_scroll.clone(), self.page_scroll.clone()]
        } else {
            vec![self.page_scroll.clone()]
        };
        REVEAL.with(|r| *r.borrow_mut() = Some(containers));
        cx.notify();
        for _ in 0..512 {
            if forward {
                window.focus_next();
            } else {
                window.focus_prev();
            }
            if self.focus_in_scope(window, cx) {
                return;
            }
        }
        if let Some(p) = &self.palette
            && self.confirm_close.is_none()
        {
            window.focus(&p.input.read(cx).focus_handle(cx));
        } else if self.dialog_open() {
            window.focus(&self.root_focus);
        } else if self.inspector.is_some() {
            window.focus(&self.inspector_focus);
        }
    }
}

thread_local! {
    /// Scroll containers to reveal the next painted focus ring in, innermost first.
    pub(super) static REVEAL: RefCell<Option<Vec<ScrollHandle>>> = const { RefCell::new(None) };
}

/// Scrolls `h` so `b` fits clear of `(top_m, bottom_m)`, returning the applied vertical delta if moved.
fn scroll_bounds_into_view(
    b: folo_ui::Bounds<Pixels>,
    h: &ScrollHandle,
    top_m: Pixels,
    bottom_m: Pixels,
    tall_top_uses_margin: bool,
    window: &mut Window,
) -> Option<Pixels> {
    let vp = h.bounds();
    let margin = px(8.);
    let tall = b.size.height + top_m + bottom_m > vp.size.height;
    let dy = if b.top() - top_m < vp.top() && !tall {
        b.top() - top_m - vp.top()
    } else if tall {
        let top_above = if tall_top_uses_margin { b.top() - top_m < vp.top() } else { b.top() < vp.top() };
        if top_above || b.top() + margin > vp.bottom() - margin * 4. {
            b.top() - top_m - vp.top()
        } else {
            px(0.)
        }
    } else if b.bottom() + bottom_m > vp.bottom() {
        b.bottom() + bottom_m - vp.bottom()
    } else {
        px(0.)
    };
    if dy != px(0.) {
        let off = h.offset();
        let y = (off.y - dy).clamp(-h.max_offset().height, px(0.));
        if (f32::from(y) - f32::from(off.y)).abs() > 0.5 {
            h.set_offset(folo_ui::point(off.x, y));
            window.request_animation_frame();
            return Some(off.y - y);
        }
    }
    None
}

fn reveal(mut b: folo_ui::Bounds<Pixels>, window: &mut Window) {
    let Some(handles) = REVEAL.with(|r| r.borrow_mut().take()) else { return };
    let mask = window.content_mask().bounds;
    let tol = px(1.);
    for h in handles {
        let vp = h.bounds();
        let inside = mask.left() >= vp.left() - tol
            && mask.right() <= vp.right() + tol
            && mask.top() >= vp.top() - tol
            && mask.bottom() <= vp.bottom() + tol;
        if vp.size.width <= px(0.) || !inside {
            continue;
        }
        if let Some(delta) = scroll_bounds_into_view(b, &h, px(32.), px(40.), false, window) {
            b.origin.y -= delta;
        }
    }
}

/// Whether a keyboard focus-move reveal is queued for the next prepaint.
pub(crate) fn reveal_pending() -> bool {
    REVEAL.with(|r| r.borrow().is_some())
}

/// Scrolls `h` during prepaint so `b` is visible within its viewport, returning `true` if moved.
pub(crate) fn reveal_bounds_in_scroll(
    b: folo_ui::Bounds<Pixels>,
    h: &ScrollHandle,
    window: &mut Window,
) -> bool {
    let vp = h.bounds();
    vp.size.width > px(0.)
        && vp.size.height > px(0.)
        && scroll_bounds_into_view(b, h, px(16.), px(40.), true, window).is_some()
}

/// Keyboard focus ring: 2 px in the focus colour, 2 px outside the control.
pub fn focus_ring(t: &Theme, radius: f32) -> folo_ui::Div {
    let off = tsize::FOCUS_OFFSET + tsize::FOCUS_RING;
    div()
        .absolute()
        .top(px(-off))
        .left(px(-off))
        .right(px(-off))
        .bottom(px(-off))
        .rounded(px(radius + off))
        .border_2()
        .border_color(t.focus)
        .child(folo_ui::canvas(|b, window, _| reveal(b, window), |_, _, _, _| {}).size_full())
}

type PressListener = Box<dyn Fn(&folo_ui::MouseDownEvent, &mut Window, &mut App)>;

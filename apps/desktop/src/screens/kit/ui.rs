//! `ScreenUi` interactive control builders and shared `FoloApp` screen/page helpers.

use std::fmt::Display;
use std::rc::Rc;

use crate::api::{ApiError, CloudAvailability, CloudConnection, CloudConnectionStatus, CloudOffer};
use crate::ui::{fmt_price, offer_line, offer_summary, short_gpu};

use super::prelude::*;
use super::{AppFn, IdxFn, Opt, tip, tip0};

fn on_index(f: impl IdxFn) -> crate::controls::OnSelect {
    Rc::new(move |app, i, _, cx| f(app, i, cx))
}

/// Bind a screen's controls to the same app, window and rendering context.
pub struct ScreenUi<'a, 'w, 'c, 'b> {
    pub app: &'a FoloApp,
    pub w: &'w Window,
    pub cx: &'c mut Cx<'b>,
}

impl ScreenUi<'_, '_, '_, '_> {
    crate::impl_fns! {
        /// Styled button with an app-bound click handler.
        pub fn btn(&mut self, k: &str, l: impl Str, kind: Btn, ic: impl Into<Opt>, f: impl AppFn) -> S => self.app.button(k, l, kind, ic.into(), self.w, self.cx, act(f));
        /// Secondary button with an app-bound click handler.
        pub fn sec(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, f: impl AppFn) -> S => self.btn(k, l, Btn::Secondary, ic, f);
        /// Secondary button with a plain tooltip.
        pub fn sec_tip(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, msg: impl Str, f: impl AppFn) -> S => self.sec(k, l, ic, f).tooltip(tip0(msg));
        /// Primary button with an app-bound click handler.
        pub fn pri(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, f: impl AppFn) -> S => self.btn(k, l, Btn::Primary, ic, f);
        /// Secondary button disabled with a tooltip when `off` is `Some`.
        pub fn opt_sec(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, off: Opt, f: impl AppFn) -> S => self.opt(k, l, Btn::Secondary, ic, off, f);
        /// Primary button disabled with a tooltip when `off` is `Some`.
        pub fn opt_pri(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, off: Opt, f: impl AppFn) -> S => self.opt(k, l, Btn::Primary, ic, off, f);
        /// Secondary button that navigates to `route`.
        pub fn nav_sec(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, route: Route) -> S => self.sec(k, l, ic, move |this, w, cx| this.navigate(route.clone(), w, cx));
        /// Icon-only button that navigates to `route`.
        pub fn nav_ico(&mut self, k: &str, ic: &'static str, hint: &'static str, route: Route) -> S => self.ico(k, ic, hint, move |this, w, cx| this.navigate(route.clone(), w, cx));
        /// Iconless secondary button.
        pub fn plain(&mut self, k: &str, l: impl Str, f: impl AppFn) -> S => self.sec(k, l, None, f);
        /// Secondary "Retry" button with a refresh icon.
        pub fn retry(&mut self, k: &str, f: impl AppFn) -> S => self.sec(k, "Retry", "icons/refresh-cw.svg", f);
        /// Disabled button explaining why it is unavailable.
        pub fn dis(&mut self, k: &str, l: impl Str, kind: Btn, ic: impl Into<Opt>, why: &'static str) -> S => self.app.button_disabled(k, l, kind, ic.into(), why, self.w, self.cx);
        /// Button that renders disabled when `off` is `Some(reason)`.
        pub fn opt(&mut self, k: &str, l: impl Str, kind: Btn, ic: impl Into<Opt>, off: Opt, f: impl AppFn) -> S => match off { Some(why) => self.dis(k, l, kind, ic, why), None => self.btn(k, l, kind, ic, f) };
        /// Button with an optional disabled reason, or a tooltip `(label, shortcut)` when enabled.
        pub fn opt_tip(&mut self, k: &str, l: impl Str, kind: Btn, ic: impl Into<Opt>, off: Opt, h: (impl Str, Opt), f: impl AppFn) -> S => match off { Some(why) => self.dis(k, l, kind, ic, why), None => self.btn(k, l, kind, ic, f).tooltip(tip(h.0, h.1)) };
        /// Icon-only button with a tooltip/accessible hint.
        pub fn ico(&mut self, k: &str, ic: &'static str, hint: &'static str, f: impl AppFn) -> S => self.app.icon_button(k, ic, hint, self.w, self.cx, act(f));
        /// Segmented control with all options enabled.
        pub fn seg(&mut self, k: &str, items: &[&str], sel: usize, f: impl IdxFn) -> S => self.seg_with(k, items, sel, &[], f);
        /// The disabled reasons follow the same order as the segment labels.
        pub fn seg_with(&mut self, k: &str, items: &[&str], sel: usize, off: &[Option<SharedString>], f: impl IdxFn) -> S => self.app.segmented(k, items, sel, false, off, self.w, self.cx, on_index(f));
        /// Stretch segments across the field.
        pub fn seg_fill(&mut self, k: &str, items: &[&str], sel: usize, off: &[Option<SharedString>], f: impl IdxFn) -> S => self.app.segmented(k, items, sel, true, off, self.w, self.cx, on_index(f));
        /// Tabs with a page-local index handler.
        pub fn tabs(&mut self, key: &str, tabs: Vec<crate::controls::Tab>, selected: usize, f: impl IdxFn) -> Div => self.app.tabs(key, tabs, selected, self.w, self.cx, on_index(f));
        /// Two-option boolean segmented control where index 0 means `true`.
        pub fn seg_bool(&mut self, k: &str, opts: [&str; 2], first: bool, f: impl Fn(&mut FoloApp, bool) + 'static) -> S => self.seg(k, &opts, usize::from(!first), move |this, i, _| f(this, i == 0));
    }
    /// Segmented control formatted from numeric values plus a shared suffix.
    pub fn seg_nums(&mut self, k: &str, v: &[u32], suf: &str, i: usize, f: impl IdxFn) -> S {
        let labels: Vec<String> = v.iter().map(|n| format!("{n}{suf}")).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        self.seg(k, &refs, i, f)
    }
    /// Segmented control backed by a fixed slice of enum variants.
    pub fn enum_seg<T: Copy + PartialEq + 'static>(
        &mut self,
        k: &str,
        all: &'static [T],
        labels: &[&str],
        cur: T,
        f: impl Fn(&mut FoloApp, T) + 'static,
    ) -> S {
        let sel = all.iter().position(|v| *v == cur).unwrap_or(0);
        self.seg(k, labels, sel, move |this, i, _| f(this, all[i.min(all.len() - 1)]))
    }
    /// Keep the labels and corresponding values in the same order without temporary vectors.
    pub fn count_seg<T: Copy + PartialEq + 'static, N: Display, const LEN: usize>(
        &mut self,
        key: &str,
        items: [(T, &str, N); LEN],
        current: T,
        set: impl Fn(&mut FoloApp, T, &mut Context<FoloApp>) + 'static,
    ) -> S {
        let labels = items.each_ref().map(|(_, name, count)| nbsp_count(name, count));
        let values = items.map(|(value, _, _)| value);
        let selected = values.iter().position(|&v| v == current).unwrap_or(0);
        self.seg(key, &labels.each_ref().map(String::as_str), selected, move |app, i, cx| {
            set(app, values[i], cx)
        })
    }
    crate::impl_fns! {
        /// Select dropdown invoking `f` with the picked option index.
        pub fn select(&mut self, k: &'static str, cur: SharedString, o: SelOpts, sel: usize, f: impl IdxFn) -> El => self.app.select(k, cur, o, sel, self.w, self.cx, on_index(f));
        /// Select dropdown supporting per-option disabled reasons.
        pub fn sel_with(&mut self, k: &'static str, l: SharedString, opts: SelOpts, cur: usize, off: &[Option<SharedString>], f: impl IdxFn) -> El => self.app.select_full(k, l, opts, cur, off, &[], false, self.w, self.cx, on_index(f));
        /// Compact menu with optional class colors beside its rows.
        pub fn compact_select(&mut self, key: &'static str, label: SharedString, options: SelOpts, selected: usize, classes: &[Option<u32>], f: impl IdxFn) -> El => self.app.select_full(key, label, options, selected, &[], classes, true, self.w, self.cx, on_index(f));
        /// Toggle switch with an app-bound click handler.
        pub fn switch(&mut self, k: &'static str, on: bool, f: impl AppFn) -> S => self.app.switch(k, on, self.w, self.cx, act(f));
    }
    /// Select dropdown keyed by string IDs, delivering the chosen ID to `on_pick`.
    pub fn select_id(
        &mut self,
        k: &'static str,
        cur: SharedString,
        ids: Vec<String>,
        opts: SelOpts,
        sel: usize,
        on_pick: impl Fn(&mut FoloApp, String, &mut Cx<'_>) + 'static,
    ) -> El {
        self.select(k, cur, opts, sel, move |this, i, cx| {
            if let Some(id) = ids.get(i).cloned() {
                on_pick(this, id, cx);
            }
        })
    }
    /// Toggle switch that flips a boolean field on `FoloApp`.
    pub fn toggle_switch(&mut self, k: &'static str, on: bool, field: fn(&mut FoloApp) -> &mut bool) -> S {
        self.switch(k, on, move |this, _, _| {
            let v = field(this);
            *v = !*v;
        })
    }
    /// Item-scoped action button that switches label and disables while `busy`.
    pub fn item_action_btn(
        &mut self,
        prefix: &str,
        id: &str,
        labels: (&'static str, &'static str),
        kind: Btn,
        ic: &'static str,
        busy: bool,
        reason: &'static str,
        action: fn(&mut FoloApp, String, &mut Context<FoloApp>),
    ) -> S {
        let id = id.to_owned();
        self.opt(
            &format!("{prefix}-{id}"),
            if busy { labels.0 } else { labels.1 },
            kind,
            ic,
            busy.then_some(reason),
            move |app, _, cx| action(app, id.clone(), cx),
        )
    }
    crate::impl_fns! {
        /// Filter/toggle chip with optional class color dot and count badge.
        pub fn chip(&mut self, k: &str, l: impl Str, on: bool, dot: Option<u32>, n: Option<u64>, f: impl AppFn) -> S => self.app.chip(k, l, on, dot, n, self.w, self.cx, act(f));
        /// Text-only chip with its selected state supplied by the screen.
        pub fn toggle_chip(&mut self, k: &str, l: impl Str, on: bool, f: impl AppFn) -> S => self.chip(k, l, on, None, None, f);
        /// Text-only toggle chip with a plain tooltip.
        pub fn chip_tip(&mut self, k: &str, l: impl Str, on: bool, msg: impl Str, f: impl AppFn) -> S => self.toggle_chip(k, l, on, f).tip(msg);
        /// Make a stateful element focusable and activatable with a focus ring radius `rad`.
        pub fn bind(&mut self, el: S, k: &str, rad: f32, f: impl AppFn) -> S => self.app.bind(el, k, rad, self.w, self.cx, act(f));
        /// Focus-bind a stateful element using `radius::SM`.
        pub fn bind_sm(&mut self, el: S, k: &str, f: impl AppFn) -> S => self.bind(el, k, radius::SM, f);
        /// Focus-bind a stateful element and erase it to `AnyElement`.
        pub fn bind_any(&mut self, el: S, k: &str, rad: f32, f: impl AppFn) -> El => self.bind(el, k, rad, f).any();
        /// Secondary copy button that writes `txt` to the clipboard and shows `toast`.
        pub fn copy_btn(&mut self, k: &str, l: &'static str, txt: String, toast: &'static str) -> S => self.sec(k, l, "icons/copy.svg", move |this, _, cx| this.copy_toast(txt.clone(), Tone::Neutral, toast, None, cx));
        /// Inline danger-tinted error row paired with a Retry button.
        pub fn failed_row(&mut self, t: &Theme, msg: impl Str, k: &str, f: impl AppFn) -> El => { let retry = self.retry(k, f); hstack(16.).pad(16.).justify_between().pair(sm_wrap(t.danger_text, msg).grow(), retry).any() };
        /// Alert-icon danger row paired with a Retry button, for multi-item error banners.
        pub fn danger_retry_row(&mut self, t: &Theme, key: &str, msg: impl Str, f: impl AppFn) -> Div => { let retry = self.retry(key, f); hstack(12.).justify_between().pair(hstack(8.).min_w_0().pair(icon("icons/circle-alert.svg", 14., t.danger_text), sm_wrap(t.danger_text, msg)), retry) };
        /// Column role header for comparison tables: "Baseline" for slot 0, else a "Make baseline" button.
        pub fn baseline_role<F: AppFn>(&mut self, t: &Theme, is_base: bool, make: impl FnOnce() -> (String, F)) -> El => if is_base { div().h(px(crate::theme::size::CONTROL_MD)).row().child(sm(t.accent_text, "Baseline")).any() } else { let (key, f) = make(); self.plain(&key, "Make baseline", f).any() };
    }
    /// Sortable column header: click or Enter/Space sorts descending first, then flips.
    #[allow(clippy::too_many_arguments)]
    pub fn sort_th(
        &mut self,
        current: Option<(&'static str, bool)>,
        field: fn(&mut FoloApp) -> &mut Option<(&'static str, bool)>,
        prefix: &str,
        key: &'static str,
        label: &'static str,
        w: f32,
        right: bool,
    ) -> El {
        let t = theme(self.cx);
        let on = current.filter(|s| s.0 == key);
        let mark = || match on {
            Some((_, desc)) => icon(
                if desc { "icons/chevron-down.svg" } else { "icons/chevron-up.svg" },
                12.,
                t.text_primary,
            ),
            None => icon("icons/chevrons-up-down.svg", 12., t.text_disabled),
        };
        let id = format!("{prefix}-{key}");
        let el = super::hover_bg(&t, row(2.).id(id.clone()))
            .w_fix(w)
            .h(px(24.))
            .when(right, |d| d.justify_end())
            .tip(format!("Sort by {label}"))
            .child_if(right, mark)
            .child(sm(if on.is_some() { t.text_primary } else { t.text_secondary }, label).med().nw())
            .child_if(!right, mark);
        self.bind_sm(el, &id, move |this, _, _| {
            let sort = field(this);
            *sort = match *sort {
                Some((k, desc)) if k == key => Some((key, !desc)),
                _ => Some((key, true)),
            };
        })
        .any()
    }

    /// Cloud "Run on" selector shared by the New Run dialog and World New Run form.
    pub fn cloud_run_on_select(
        &mut self,
        key: &'static str,
        connections: &[CloudConnection],
        cloud: Option<&CloudConnection>,
        on_pick: impl Fn(&mut FoloApp, Option<String>, &mut Cx<'_>) + 'static,
    ) -> AnyElement {
        let here = self
            .app
            .store
            .system
            .ready()
            .and_then(|s| s.gpus.first())
            .map_or_else(|| "this PC".to_string(), |g| short_gpu(&g.name));
        let (mut options, mut disabled) =
            (vec![(SharedString::from("This machine"), Some(SharedString::from(here)))], vec![None]);
        for c in connections {
            let failed = c.status == CloudConnectionStatus::Error;
            options.push((
                c.name.clone().into(),
                Some(if failed {
                    "check failed".into()
                } else {
                    c.account.clone().unwrap_or_default().into()
                }),
            ));
            disabled.push(
                failed.then(|| c.error.clone().unwrap_or_else(|| "Its last check failed".into()).into()),
            );
        }
        let selected = cloud.and_then(|c| connections.iter().position(|x| x.id == c.id)).map_or(0, |i| i + 1);
        let ids: Vec<String> = connections.iter().map(|c| c.id.clone()).collect();
        self.sel_with(
            key,
            cloud.map_or("This machine".into(), |c| c.name.clone().into()),
            options,
            selected,
            &disabled,
            move |this, i, cx| on_pick(this, i.checked_sub(1).and_then(|idx| ids.get(idx).cloned()), cx),
        )
    }
    /// Cloud GPU offer selector shared by the New Run dialog and World New Run form.
    pub fn cloud_gpu_offer_select(
        &mut self,
        key: &'static str,
        provider: &str,
        offers: &[CloudOffer],
        selected: Option<&CloudOffer>,
        on_pick: impl Fn(&mut FoloApp, Option<String>, &mut Cx<'_>) + 'static,
    ) -> AnyElement {
        let shown = crate::cloud::menu_order(offers);
        let opts = shown
            .iter()
            .map(|o| {
                let price = if provider == "colab" {
                    "Colab compute units".into()
                } else {
                    fmt_price(o.price_per_hour)
                };
                let detail = match o.availability {
                    CloudAvailability::None => format!("none available now · {price}"),
                    CloudAvailability::Low => format!("low stock · {price}"),
                    _ => price,
                };
                (SharedString::from(offer_line(o)), Some(SharedString::from(detail)))
            })
            .collect();
        let off: Vec<Option<SharedString>> = shown
            .iter()
            .map(|o| {
                (o.availability == CloudAvailability::None)
                    .then(|| "None available now: launching would be refused".into())
            })
            .collect();
        let picked = selected.and_then(|o| shown.iter().position(|x| x.id == o.id)).unwrap_or(shown.len());
        let oids: Vec<String> = shown.iter().map(|o| o.id.clone()).collect();
        self.sel_with(
            key,
            selected.map_or("Choose a GPU".into(), |o| offer_summary(o).into()),
            opts,
            picked,
            &off,
            move |this, i, cx| on_pick(this, oids.get(i).cloned(), cx),
        )
    }
}

impl FoloApp {
    pub(crate) fn kit<'a, 'w, 'c, 'b>(
        &'a self,
        w: &'w Window,
        cx: &'c mut Cx<'b>,
    ) -> ScreenUi<'a, 'w, 'c, 'b> {
        ScreenUi { app: self, w, cx }
    }

    pub(crate) fn copy_toast(
        &mut self,
        text: impl Into<String>,
        tone: Tone,
        title: impl Into<SharedString>,
        body: Option<SharedString>,
        cx: &mut Cx<'_>,
    ) {
        cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(text.into()));
        self.toast(tone, title, body, cx);
    }

    pub(crate) fn on_scroll_close_menus(
        cx: &Cx<'_>,
    ) -> impl Fn(&folo_ui::ScrollWheelEvent, &mut Window, &mut folo_ui::App) + 'static {
        cx.listener(|this, _, window, cx| {
            if window.default_prevented() && this.close_menus() {
                cx.notify();
            }
        })
    }

    /// `TextInput` container that triggers `on_enter` on plain `Enter` (ignoring `Ctrl+Enter`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enter_input_box(
        &self,
        t: &Theme,
        input: folo_ui::Entity<crate::input::TextInput>,
        h: f32,
        text_sz: f32,
        bad: bool,
        window: &Window,
        cx: &Cx<'_>,
        on_enter: impl AppFn,
    ) -> Div {
        super::input_box(t, self, input, h, 10., text_sz, false, bad, window, cx).on_key_down(cx.listener(
            move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
                if ev.keystroke.key == "enter" && !ev.keystroke.modifiers.control {
                    on_enter(this, w, cx);
                    cx.stop_propagation();
                }
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn detail_missing_page(
        &self,
        t: &Theme,
        title: &'static str,
        err: Option<&ApiError>,
        loading: bool,
        retry_key: &str,
        skel: (&str, usize),
        not_found: &str,
        w: &Window,
        cx: &mut Cx<'_>,
    ) -> AnyElement {
        let header = super::super::page_header(t, title, "", vec![]);
        let body = if let Some(e) = err {
            self.error_panel(e, retry_key, w, cx)
        } else if loading {
            loading_panel(t, skel.0, skel.1)
        } else {
            empty_panel(t, "icons/circle-alert.svg", not_found, "It may have been deleted.", None)
        };
        self.page_frame(t, header, body, cx)
    }

    pub(crate) fn unsupported_frame(
        &self,
        t: &Theme,
        title: &'static str,
        key: &'static str,
        heading: &'static str,
        body_text: &'static str,
        w: &Window,
        cx: &mut Cx<'_>,
    ) -> AnyElement {
        let header = super::super::page_header(t, title, "Not available on this server", vec![]);
        let settings =
            self.kit(w, cx).nav_sec(key, "Connection settings", "icons/settings.svg", Route::Settings).any();
        let body = empty_panel(t, "icons/lock.svg", heading, body_text, Some(settings));
        self.page_frame(t, header, body, cx)
    }
}

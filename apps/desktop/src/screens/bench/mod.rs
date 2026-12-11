//! Benchmarks (servers with `vision_bench`, docs/BENCH.md): the benchmark list with a New benchmark
//! form, a benchmark's leaderboard, plan and loops, and an entry's result on the five axes.

mod cells;
mod compare;
mod design;
mod entry;
mod entry_image_detail;
mod entry_images;
mod error_analysis;
mod external;
mod format;
mod leaderboard;
mod list;
mod loops;
mod new_bench;
mod new_loop;
mod page;
mod plan;

use std::cmp::Ordering;
use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, AnyView, Context, Div, Entity, Focusable, Hsla, InteractiveElement, IntoElement,
    ParentElement, ScrollHandle, SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::{ApiError, Bench, BenchAxis, BenchEntry, BenchEntryImage, BenchReadiness};
use crate::app::{FoloApp, Route, act};
use crate::controls::Btn;
use crate::input::TextInput;
use crate::screens::{loading_rows, page_header};
use crate::theme::{Theme, radius, ty};
use crate::ui::*;
use crate::viz::DrawBox;
use error_analysis::ImageErrorStats;

pub use error_analysis::{EntryImageFilter, EntryImageOrder, entry_image_matches_filter};
pub(crate) use error_analysis::{MATCH_IOU_THRESHOLD, box_iou};

// ---------- shared zero-wrapper layout & data helpers ----------

pub(super) trait Str: Into<SharedString> {}
impl<T: Into<SharedString>> Str for T {}
pub(super) trait BenchFn: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static {}
impl<F: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static> BenchFn for F {}
pub(super) trait IdxFn: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static {}
impl<F: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static> IdxFn for F {}

type S = Stateful<Div>;
type BenchAct = fn(&mut crate::bench::BenchState) -> &mut bool;
type SelOpts = Vec<(SharedString, Option<SharedString>)>;

pub(super) fn col() -> Div {
    div().flex().flex_col()
}
pub(super) fn grow() -> Div {
    div().flex_1().min_w_0()
}
pub(super) fn w_fix(w: f32) -> Div {
    div().w(px(w)).flex_none()
}
pub(super) fn pad(x: f32, y: f32) -> Div {
    div().px(px(x)).py(px(y))
}
pub(super) fn id_div(k: impl Str) -> S {
    div().id(k.into())
}
pub(super) fn vstack(g: f32) -> Div {
    col().gap(px(g))
}
pub(super) fn hstack(g: f32) -> Div {
    div().flex().items_center().gap(px(g))
}
pub(super) fn hwrap(g: f32) -> Div {
    div().flex().flex_wrap().items_center().gap(px(g))
}
pub(super) fn wrap_gap(g: f32) -> Div {
    div().flex().flex_wrap().gap(px(g))
}
pub(super) fn vpad(g: f32, x: f32, y: f32) -> Div {
    vstack(g).px(px(x)).py(px(y))
}
pub(super) fn form_body() -> Div {
    vstack(14.).p(px(16.))
}
pub(super) fn form_row() -> Div {
    wrap_gap(16.).items_start()
}
pub(super) fn sm(c: Hsla, s: impl Str) -> Div {
    text(ty::SM, c).child(s.into())
}
pub(super) fn sm_tnum(c: Hsla, s: impl Str) -> Div {
    text(ty::SM, c).tnum().child(s.into())
}
pub(super) fn tip0(s: impl Str) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
    crate::controls::tip(s, None)
}
pub(super) fn field(t: &Theme, l: &str, ctl: impl IntoElement) -> Div {
    vstack(6.).child(caption(t, l)).child(ctl)
}
pub(super) fn hrow(t: &Theme, g: f32, px_: f32) -> Div {
    hstack(g).px(px(px_)).border_b_1().border_color(t.line_subtle)
}
pub(super) fn table_head(t: &Theme, g: f32, px_: f32) -> Div {
    hrow(t, g, px_).h(px(36.)).bg(t.bg_hover)
}
pub(super) fn panel_sub(t: &Theme, title: &str, sub: impl Str) -> Div {
    panel(t).child(panel_header(t, title).child(sm(t.text_tertiary, sub)))
}
pub(super) fn panel_card_sub(t: &Theme, min_w: f32, title: &str, sub: impl Str) -> Div {
    panel_sub(t, title, sub).flex_1().min_w(px(min_w))
}
pub(super) fn with_form_error(d: Div, t: &Theme, err: Option<ApiError>, wrap: bool) -> Div {
    d.when_some(err, |d, e| {
        d.child(
            hstack(6.)
                .child(icon("icons/circle-alert.svg", 14., t.danger_text))
                .child(sm(t.danger_text, e.message).when(wrap, |x| x.whitespace_normal())),
        )
        .when_some(e.hint, |d, h| d.child(sm(t.text_tertiary, h).when(wrap, |x| x.whitespace_normal())))
    })
}
pub(super) fn when_reveal(d: Div, should: bool, scroll: ScrollHandle) -> Div {
    d.when(should, |d| {
        d.child(
            folo_ui::canvas(
                move |b, w, _| crate::app::reveal_bounds_in_scroll(b, &scroll, w),
                |_, _, _, _| {},
            )
            .absolute()
            .top_0()
            .left_0()
            .size_full(),
        )
    })
}

/// Compares optional values so `None` always sorts last in both ascending and descending order.
pub(super) fn cmp_opt<T>(
    a: Option<T>,
    b: Option<T>,
    desc: bool,
    cmp: impl FnOnce(&T, &T) -> Ordering,
) -> Ordering {
    match (a, b) {
        (Some(av), Some(bv)) if desc => cmp(&bv, &av),
        (Some(av), Some(bv)) => cmp(&av, &bv),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}
/// Compares optional finite `f32` values so missing/non-finite entries always sort last.
pub(super) fn cmp_opt_f32(a: Option<f32>, b: Option<f32>, desc: bool) -> Ordering {
    cmp_opt(a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite()), desc, f32::total_cmp)
}
pub(super) fn axis_val(e: &BenchEntry, a: BenchAxis) -> Option<f32> {
    e.score.as_ref().and_then(|s| s.axes.iter().find(|x| x.axis == a)).and_then(|x| x.value)
}
pub(super) fn axis_pct(e: &BenchEntry, a: BenchAxis) -> Option<f32> {
    axis_val(e, a).filter(|v| v.is_finite()).map(|v| (v * 100.).clamp(0., 100.))
}
pub(super) fn readiness_tone(r: BenchReadiness) -> Tone {
    match r {
        BenchReadiness::Ready => Tone::Success,
        BenchReadiness::Partial => Tone::Warning,
        BenchReadiness::NotReady => Tone::Neutral,
    }
}
pub(super) fn entry_draw_boxes(
    b: &Bench,
    e: &BenchEntry,
    im: &BenchEntryImage,
    stats: Option<&ImageErrorStats>,
    show_truth: bool,
    show_preds: bool,
    errors_only: bool,
) -> Vec<DrawBox> {
    let mut boxes = Vec::new();
    if show_truth {
        for (gi, x) in im.image.boxes.iter().enumerate() {
            if !errors_only || !stats.is_some_and(|s| s.gt_matched.get(gi).copied().unwrap_or(false)) {
                boxes.push(DrawBox { truth: true, ..DrawBox::new(x.class, x.x1, x.y1, x.x2, x.y2) });
            }
        }
    }
    if show_preds {
        for (di, d) in im.detections.iter().enumerate() {
            if !errors_only || !stats.is_some_and(|s| s.det_matches.get(di).is_some_and(|m| m.is_tp())) {
                boxes.push(DrawBox {
                    label: b.classes.get(d.class as usize).cloned().map(Into::into),
                    score: e.scored.then_some(d.score),
                    ..DrawBox::new(d.class, d.x1, d.y1, d.x2, d.y2)
                });
            }
        }
    }
    boxes
}

/// Zero-cost borrowed builder context binding `(app, theme, window, cx)` for bench screens.
pub(super) struct BenchUi<'a, 'w, 'c, 'b> {
    pub app: &'a FoloApp,
    pub t: Theme,
    pub w: &'w Window,
    pub cx: &'c mut Context<'b, FoloApp>,
}

impl BenchUi<'_, '_, '_, '_> {
    pub(super) fn opt(
        &mut self,
        k: &str,
        l: impl Str,
        kind: Btn,
        ic: Option<&'static str>,
        off: Option<&'static str>,
        f: impl BenchFn,
    ) -> S {
        match off {
            Some(why) => self.app.button_disabled(k, l, kind, ic, why, self.w, self.cx),
            None => self.app.button(k, l, kind, ic, self.w, self.cx, act(f)),
        }
    }
    pub(super) fn btn(&mut self, k: &str, l: impl Str, ic: Option<&'static str>, f: impl BenchFn) -> S {
        self.app.button(k, l, Btn::Secondary, ic, self.w, self.cx, act(f))
    }
    pub(super) fn plain(&mut self, k: &str, l: impl Str, f: impl BenchFn) -> S {
        self.btn(k, l, None, f)
    }
    pub(super) fn ico(&mut self, k: &str, ic: &'static str, tip: &'static str, f: impl BenchFn) -> S {
        self.app.icon_button(k, ic, tip, self.w, self.cx, act(f))
    }
    pub(super) fn chip(&mut self, k: &str, l: impl Str, on: bool, tip: &'static str, f: impl BenchFn) -> S {
        self.app.chip(k, l, on, None, None, self.w, self.cx, act(f)).tooltip(tip0(tip))
    }
    pub(super) fn flag_chip(&mut self, k: &str, l: impl Str, on: bool, tip: &'static str, f: BenchAct) -> S {
        self.chip(k, l, on, tip, move |this, _, cx| {
            let v = f(&mut this.bench);
            *v = !*v;
            cx.notify();
        })
    }
    pub(super) fn seg(&mut self, k: &'static str, items: &[&str], sel: usize, f: impl IdxFn) -> S {
        self.app.segmented(k, items, sel, self.w, self.cx, Rc::new(move |this, i, _, cx| f(this, i, cx)))
    }
    pub(super) fn seg_nums(&mut self, k: &'static str, v: &[u32], suf: &str, i: usize, f: impl IdxFn) -> S {
        let labels: Vec<String> = v.iter().map(|n| format!("{n}{suf}")).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        self.seg(k, &refs, i, f)
    }
    pub(super) fn sel_with(
        &mut self,
        k: &'static str,
        l: SharedString,
        opts: SelOpts,
        cur: usize,
        off: &[Option<SharedString>],
        f: impl IdxFn,
    ) -> AnyElement {
        self.app.select_with(
            k,
            l,
            opts,
            cur,
            off,
            self.w,
            self.cx,
            Rc::new(move |this, i, _, cx| f(this, i, cx)),
        )
    }
    pub(super) fn bind(&mut self, el: S, k: &str, rad: f32, f: impl BenchFn) -> S {
        self.app.bind(el, k, rad, self.w, self.cx, act(f))
    }
    pub(super) fn copy_btn(&mut self, k: &str, l: &'static str, txt: String, toast: &'static str) -> S {
        self.btn(k, l, Some("icons/copy.svg"), move |this, _, cx| {
            cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(txt.clone()));
            this.toast(Tone::Neutral, toast, None, cx);
        })
    }
    pub(super) fn retry_empty(&mut self, k: &str, title: &str, msg: &str, f: impl BenchFn) -> Div {
        let retry = self.btn(k, "Retry", Some("icons/refresh-cw.svg"), f);
        empty_state(&self.t, "icons/circle-alert.svg", title, msg, Tone::Danger).child(retry)
    }
    pub(super) fn del_confirm(&mut self, k: &str) -> AnyElement {
        let del_key = format!("{k}-del");
        let keep = self.plain(&format!("{k}-keep"), "Keep", move |this, w, cx| {
            this.bench.confirm_delete = None;
            this.focus_key(&del_key, w, cx);
            cx.notify();
        });
        let del = self.opt(&format!("{k}-del-ok"), "Delete", Btn::DangerCommit, None, None, |this, _, cx| {
            this.confirm_bench_delete(cx)
        });
        div().flex().gap(px(4.)).child(keep).child(del).into_any_element()
    }
    pub(super) fn del_icon(&mut self, k: &str, tip: &'static str, bid: String, item: String) -> S {
        let keep_key = format!("{k}-keep");
        self.ico(&format!("{k}-del"), "icons/trash-2.svg", tip, move |this, w, cx| {
            this.bench.confirm_delete = Some((bid.clone(), Some(item.clone())));
            this.focus_key(&keep_key, w, cx);
            cx.notify();
        })
    }
    pub(super) fn board_btn(&mut self, k: &str, l: &'static str, bid: String) -> S {
        self.btn(k, l, Some("icons/arrow-left.svg"), move |this, w, cx| {
            this.navigate(Route::Bench(bid.clone()), w, cx)
        })
    }
    pub(super) fn text_field(&mut self, input: Entity<TextInput>, w_px: f32, bad: bool, submit: bool) -> Div {
        let fh = input.read(self.cx).focus_handle(self.cx);
        let border = if bad {
            self.t.danger_solid
        } else if fh.is_focused(self.w) {
            self.t.accent_line
        } else {
            self.t.line_control
        };
        div()
            .relative()
            .w(px(w_px))
            .h(px(32.))
            .px(px(10.))
            .flex()
            .items_center()
            .rounded(px(radius::MD))
            .bg(self.t.bg_raised)
            .border_1()
            .border_color(border)
            .text_size(px(ty::SM.size))
            .when(submit, |d| {
                d.on_key_down(self.cx.listener(|this, ev: &folo_ui::KeyDownEvent, _, cx| {
                    if ev.keystroke.key == "enter" && !ev.keystroke.modifiers.control {
                        this.submit_new_bench(cx);
                        cx.stop_propagation();
                    }
                }))
            })
            .when(self.app.ring(&fh, self.w), |d| d.child(crate::app::focus_ring(&self.t, radius::MD)))
            .child(input)
    }
}

impl FoloApp {
    pub(super) fn bui<'a, 'w, 'c, 'b>(
        &'a self,
        t: Theme,
        w: &'w Window,
        cx: &'c mut Context<'b, Self>,
    ) -> BenchUi<'a, 'w, 'c, 'b> {
        BenchUi { app: self, t, w, cx }
    }
    pub(super) fn bench_ready(&self, id: &str) -> Option<&Bench> {
        self.bench.list.ready().and_then(|l| l.iter().find(|b| b.id == id))
    }
    pub(super) fn is_confirming(&self, bid: &str, item: Option<&str>) -> bool {
        self.bench.confirm_delete.as_ref().is_some_and(|(x, i)| x == bid && i.as_deref() == item)
    }
    pub(super) fn retry_anchor(&self, k: &str, err_shown: bool, cx: &mut Context<Self>) -> Option<Div> {
        self.passing_stop(k, err_shown, cx).filter(|_| !err_shown).map(|fh| div().track_focus(&fh))
    }
    pub(super) fn bench_unsupported_page(
        &self,
        t: &Theme,
        title: &'static str,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.page_frame(
            t,
            page_header(t, title, "Not available on this server", vec![]),
            self.bench_unsupported_panel(t, w, cx),
            cx,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bench_missing_page(
        &self,
        t: &Theme,
        title: &'static str,
        retry_key: &str,
        skel: (&str, usize),
        not_found: &str,
        entries_for: Option<&str>,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let header = page_header(t, title, "", vec![]);
        let err = entries_for
            .and_then(|id| self.bench.entries.get(id).and_then(|l| l.error()))
            .or_else(|| self.bench.list.error())
            .or_else(|| self.bench_blocked_error())
            .cloned();
        let loading = self.bench.list.is_loading()
            || self.bench_discovering()
            || entries_for.is_some_and(|id| self.bench.entries.get(id).is_none_or(|l| l.is_loading()));
        let body = if let Some(e) = err {
            self.error_panel(&e, retry_key, w, cx)
        } else if loading {
            panel(t).child(loading_rows(t, skel.0, skel.1)).into_any_element()
        } else {
            panel(t)
                .child(empty_state(
                    t,
                    "icons/circle-alert.svg",
                    not_found,
                    "It may have been deleted.",
                    Tone::Neutral,
                ))
                .into_any_element()
        };
        self.page_frame(t, header, body, cx)
    }
}

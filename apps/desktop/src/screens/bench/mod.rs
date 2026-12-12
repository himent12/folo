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

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, Entity, Focusable, InteractiveElement, IntoElement, ParentElement,
    ScrollHandle, Styled, Window, div, px,
};

use crate::api::{ApiError, Bench, BenchAxis, BenchEntry, BenchEntryImage, BenchReadiness};
use crate::app::{FoloApp, Route};
use crate::controls::Btn;
use crate::input::TextInput;
use crate::screens::kit::{self, AppFn, S, ScreenUi as BenchUi, Str};
use crate::screens::{loading_rows, page_header};
use crate::theme::{Theme, radius, ty};
use crate::ui::*;
use crate::viz::DrawBox;
use error_analysis::ImageErrorStats;

pub use error_analysis::{EntryImageFilter, EntryImageOrder, entry_image_matches_filter};
pub(crate) use error_analysis::{MATCH_IOU_THRESHOLD, box_iou};
pub(super) use kit::{cmp_opt, cmp_opt_f32, col, hstack, hwrap, sm, sm_tnum, tip0, vstack, w_fix};

type BenchAct = fn(&mut crate::bench::BenchState) -> &mut bool;

pub(super) fn grow() -> Div {
    div().flex_1().min_w_0()
}
pub(super) fn pad(x: f32, y: f32) -> Div {
    div().px(px(x)).py(px(y))
}
pub(super) fn id_div(k: impl Str) -> S {
    div().id(k.into())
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

pub(super) fn axis_val(e: &BenchEntry, a: BenchAxis) -> Option<f32> {
    e.score
        .as_ref()
        .and_then(|s| s.axes.iter().find(|x| x.axis == a))
        .and_then(|x| x.value)
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0., 1.))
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

impl BenchUi<'_, '_, '_, '_> {
    pub(super) fn flag_chip(&mut self, k: &str, l: impl Str, on: bool, tip: &'static str, f: BenchAct) -> S {
        self.chip_tip(k, l, on, tip, move |this, _, cx| {
            let v = f(&mut this.bench);
            *v = !*v;
            cx.notify();
        })
    }
    pub(super) fn retry_empty(&mut self, t: &Theme, k: &str, title: &str, msg: &str, f: impl AppFn) -> Div {
        let retry = self.retry(k, f);
        empty_state(t, "icons/circle-alert.svg", title, msg, Tone::Danger).child(retry)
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
        self.sec(k, l, Some("icons/arrow-left.svg"), move |this, w, cx| {
            this.navigate(Route::Bench(bid.clone()), w, cx)
        })
    }
    pub(super) fn text_field(
        &mut self,
        t: &Theme,
        input: Entity<TextInput>,
        w_px: f32,
        bad: bool,
        submit: bool,
    ) -> Div {
        let fh = input.read(self.cx).focus_handle(self.cx);
        let border = if bad {
            t.danger_solid
        } else if fh.is_focused(self.w) {
            t.accent_line
        } else {
            t.line_control
        };
        div()
            .relative()
            .w(px(w_px))
            .h(px(32.))
            .px(px(10.))
            .flex()
            .items_center()
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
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
            .when(self.app.ring(&fh, self.w), |d| d.child(crate::app::focus_ring(t, radius::MD)))
            .child(input)
    }
}

impl FoloApp {
    pub(super) fn bui<'a, 'w, 'c, 'b>(
        &'a self,
        _t: Theme,
        w: &'w Window,
        cx: &'c mut Context<'b, Self>,
    ) -> BenchUi<'a, 'w, 'c, 'b> {
        self.kit(w, cx)
    }
    pub(super) fn bench_ready(&self, id: &str) -> Option<&Bench> {
        self.bench.list.ready().and_then(|l| l.iter().find(|b| b.id == id))
    }
    pub(super) fn is_confirming(&self, bid: &str, item: Option<&str>) -> bool {
        self.bench.confirm_delete.as_ref().is_some_and(|(x, i)| x == bid && i.as_deref() == item)
    }
    pub(super) fn retry_anchor(&self, k: &str, err_shown: bool, cx: &mut Context<Self>) -> Option<Div> {
        kit::passing_anchor(self, k, err_shown, cx)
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

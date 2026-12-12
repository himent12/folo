//! A model's Details panel: the facts about it in three columns (Studio's `DetailsList.tsx`): what it
//! is, how it was trained and stored, where it came from, what it was evaluated on, its id, and its
//! architecture's measured and reference latency.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{
    ModelCtx, ModelDivExt, col, eval_dataset_split, hover_bg, muted, panel_col, row, run_dataset_split, sm,
    sm_tnum, sm_wrap,
};
use crate::api::{
    InferPrecision, InferThroughput, Model, ModelEval, ModelSource, Run, RunStatus, ThroughputSource, time,
};
use crate::app::{FoloApp, Route};
use crate::arch::ModelArch;
use crate::controls::tip;
use crate::store::Load;
use crate::theme::{Theme, radius, theme};
use crate::ui::*;

/// Maximum classes previewed inline before collapsing behind a "Show all" toggle.
pub(super) const CLASS_PREVIEW_CAP: usize = 10;

/// Formats the model's classes for the compact Details row (first [`CLASS_PREVIEW_CAP`] plus
/// `+{more} more` when collapsed; count alone when expanded into the full-width band below).
pub(super) fn classes_summary(classes: &[String], expanded: bool) -> String {
    if classes.is_empty() {
        return "0".into();
    }
    let more = classes.len().saturating_sub(CLASS_PREVIEW_CAP);
    if expanded && more > 0 {
        return format!("{} classes", int(classes.len() as u64));
    }
    let shown: Vec<&str> = classes.iter().take(CLASS_PREVIEW_CAP).map(String::as_str).collect();
    format!(
        "{} · {}{}",
        int(classes.len() as u64),
        shown.join(", "),
        if more > 0 { format!(" +{} more", int(more as u64)) } else { String::new() }
    )
}

/// The epochs a run finished, None when not known (Studio's `finishedEpochs`).
pub(super) fn finished_epochs(status: RunStatus, epoch: u32, history_top: Option<u32>) -> Option<u32> {
    if matches!(status, RunStatus::Completed | RunStatus::Stopped) {
        return (epoch > 0).then_some(epoch);
    }
    history_top.filter(|&n| n > 0 && epoch <= n)
}

/// The Details' "Trained for": the epochs the model's run finished, of the planned ones when it
/// ended early (`trained_with.epochs` is the planned count).
pub(super) fn trained_for(m: &Model, run: Option<&Run>, done: Option<u32>) -> Option<String> {
    let t = m.trained_with?;
    let planned = t.epochs;
    let unit = if planned == 1 { "epoch" } else { "epochs" };
    let ran = done.filter(|_| run.is_some_and(|r| m.run_id.as_deref() == Some(r.id.as_str())));
    Some(match ran {
        None => format!("{} {unit} planned at {} px", int(planned as u64), t.imgsz),
        Some(n) if n < planned => {
            format!("{} of {} {unit} at {} px", int(n as u64), int(planned as u64), t.imgsz)
        }
        Some(_) => format!("{} {unit} at {} px", int(planned as u64), t.imgsz),
    })
}

/// Which epoch a run model's weights are from (`<run>-best` vs `<run>-last`).
pub(super) fn weights_epoch(m: &Model, run: Option<&Run>, done: Option<u32>) -> Option<String> {
    let run = run.filter(|r| m.run_id.as_deref() == Some(r.id.as_str()))?;
    let best = run.best.as_ref().map(|b| b.epoch);
    if m.id.ends_with("-last") {
        let Some(done) = done else { return Some("last finished epoch".into()) };
        let same = if best == Some(done) { ", same weights as best" } else { "" };
        let which = if done >= run.epochs { "last epoch" } else { "last finished epoch" };
        return Some(format!("{which}, {done} of {}{same}", run.epochs));
    }
    let best = best?;
    let same = if done == Some(best) { ", same weights as last" } else { "" };
    Some(format!("best epoch {best} of {}{same}", run.epochs))
}

fn measured_latency<'a>(
    t: &'a crate::api::ThroughputTable,
    m: &Model,
    ma: ModelArch,
) -> Option<&'a InferThroughput> {
    (!ma.is_v2()).then(|| {
        t.inference
            .iter()
            .filter(|r| {
                r.source == ThroughputSource::Measured
                    && r.arch == m.arch
                    && r.imgsz == m.imgsz
                    && r.device == t.device
                    && r.measured_on == t.device_name
            })
            .max_by_key(|r| r.samples)
    })?
}

fn reference_latency<'a>(
    t: &'a crate::api::ThroughputTable,
    m: &Model,
    ma: ModelArch,
) -> Option<&'a InferThroughput> {
    (!ma.is_v2()).then(|| {
        t.inference
            .iter()
            .filter(|r| r.source == ThroughputSource::Reference && r.arch == m.arch && r.imgsz == 640)
            .min_by_key(|r| r.precision != InferPrecision::F16)
    })?
}

fn ms(x: f64) -> String {
    if x < 10. { format!("{x:.2} ms") } else { format!("{x:.1} ms") }
}

fn value(t: &Theme, s: impl Into<SharedString>) -> Div {
    sm_tnum(t.text_primary, s).w_full().text_right().whitespace_normal()
}

fn value_with(t: &Theme, s: impl Into<SharedString>, faint: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .flex()
        .flex_wrap()
        .justify_end()
        .gap_x(px(4.))
        .child(sm_tnum(t.text_primary, s))
        .child(sm_tnum(t.text_tertiary, faint).whitespace_normal())
}

fn right_box(child: impl IntoElement) -> Div {
    div().w_full().flex().justify_end().child(child)
}

struct Facts<'a>(&'a Theme, Vec<(&'static str, AnyElement)>);
impl<'a> Facts<'a> {
    fn push(&mut self, k: &'static str, v: impl IntoElement) {
        self.1.push((k, v.into_any_element()));
    }
    fn val(&mut self, k: &'static str, s: impl Into<SharedString>) {
        self.push(k, value(self.0, s));
    }
    fn opt(&mut self, k: &'static str, s: Option<impl Into<SharedString>>) {
        if let Some(s) = s {
            self.val(k, s);
        }
    }
    fn with(&mut self, k: &'static str, s: impl Into<SharedString>, faint: impl Into<SharedString>) {
        self.push(k, value_with(self.0, s, faint));
    }
    fn right_link(
        &mut self,
        u: &mut ModelCtx<'_, '_, '_, '_>,
        k: &'static str,
        id: &'static str,
        lbl: impl Into<SharedString>,
        route: Route,
    ) {
        self.push(k, right_box(nav_link(u, self.0, id, lbl, route)));
    }
}

fn nav_link(
    u: &mut ModelCtx<'_, '_, '_, '_>,
    t: &Theme,
    key: &'static str,
    label: impl Into<SharedString>,
    route: Route,
) -> AnyElement {
    let el = hover_bg(t, row(3.).id(key).max_w_full().min_w_0().px(px(4.)).mx(px(-4.)))
        .child(sm(t.text_primary, label).min_w_0().ellipsis())
        .child(icon("icons/arrow-up-right.svg", 11., t.text_tertiary));
    u.bind_sm(el, key, move |this, w, cx| this.navigate(route.clone(), w, cx)).into_any_element()
}

impl FoloApp {
    pub(super) fn details_panel(
        &mut self,
        m: &Model,
        ev: Option<&ModelEval>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        if matches!(self.throughput, Load::Idle) {
            self.load_throughput(cx);
        }
        let run = m.run_id.as_ref().and_then(|r| self.store.run(r)).cloned();
        let done = run.as_ref().and_then(|r| {
            if !matches!(r.status, RunStatus::Completed | RunStatus::Stopped) {
                self.ensure_run_data(&r.id, cx);
            }
            let top = self
                .store
                .run_data
                .get(&r.id)
                .and_then(|l| l.ready())
                .map(|d| d.metrics.epochs.iter().map(|e| e.epoch).max().unwrap_or(0));
            finished_epochs(r.status, r.epoch, top)
        });
        let mut f = Facts(&t, Vec::new());
        let ma = self.store.model_arch(m);
        f.push(
            "Architecture",
            row(6.)
                .justify_end()
                .child(value(&t, ma.as_str()))
                .when(ma.is_v2(), |d| d.child(badge(&t, "v2", Tone::Accent))),
        );
        f.val("Input size", format!("{} × {} px", m.imgsz, m.imgsz));
        let (p, pu) = count_si(m.params);
        f.with("Parameters", format!("{p} {pu}"), format!("({})", int(m.params)));
        f.val("Compute", format!("{:.1} GFLOPs", m.flops_g));
        let e2e = self.model_e2e(m);
        f.push(
            "Head",
            row(4.)
                .w_full()
                .justify_end()
                .child(
                    sm_wrap(t.text_primary, if e2e { "end-to-end (no NMS)" } else { "one-to-many + NMS" })
                        .grow_min0()
                        .text_right(),
                )
                .when(e2e, |d| d.child(self.help_icon("model-head-help", FoloApp::E2E_HELP, window, cx))),
        );
        if let Some(w) = m.trained_with {
            f.val("Trained in", if w.amp { "mixed precision (f16)" } else { "f32" });
            f.opt("Trained for", trained_for(m, run.as_ref(), done));
        }
        f.opt("Weights from", weights_epoch(m, run.as_ref(), done));
        f.opt("Stored as", model_storage(m));
        let (b, bu) = bytes(m.bytes);
        if m.trained_with.is_some() && m.fused != Some(true) {
            f.with("File size", format!("{b} {bu}"), "training checkpoint");
        } else {
            f.val("File size", format!("{b} {bu} · .folo"));
        }
        let more = m.classes.len().saturating_sub(CLASS_PREVIEW_CAP);
        let classes_expanded = more > 0 && self.model_classes_expanded.contains(&m.id);
        let mut class_actions: Vec<AnyElement> = Vec::new();
        {
            let mut u = self.mctx(window, cx);
            if more > 0 {
                let mid = m.id.clone();
                let lbl: SharedString = if classes_expanded {
                    "Show fewer".into()
                } else {
                    format!("Show all {}", int(m.classes.len() as u64)).into()
                };
                let el =
                    hover_bg(&t, div().id("model-classes-toggle").px(px(4.))).child(inline_link(&t, lbl));
                class_actions.push(
                    u.bind_sm(el, "model-classes-toggle", move |this, _, cx| {
                        if !this.model_classes_expanded.remove(&mid) {
                            this.model_classes_expanded.insert(mid.clone());
                        }
                        cx.notify();
                    })
                    .into_any_element(),
                );
            }
            if !m.classes.is_empty() {
                let (classes_text, class_count) = (m.classes.join(", "), m.classes.len());
                let el = hover_bg(&t, row(4.).id("model-classes-copy").px(px(4.)))
                    .tooltip(tip("Copy all class names", None))
                    .child(icon("icons/copy.svg", 12., t.text_secondary))
                    .child(sm(t.text_secondary, "Copy"));
                class_actions.push(
                    u.bind_sm(el, "model-classes-copy", move |this, _, cx| {
                        cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(classes_text.clone()));
                        this.toast(
                            Tone::Neutral,
                            format!("Copied {}", counted(class_count as u64, "class", "classes")),
                            None,
                            cx,
                        );
                    })
                    .into_any_element(),
                );
            }
        }
        f.push(
            "Classes",
            col(4.)
                .w_full()
                .items_end()
                .child(value(&t, classes_summary(&m.classes, classes_expanded)))
                .when(!class_actions.is_empty(), |d| d.child(row(6.).justify_end().children(class_actions))),
        );
        let ds = run.as_ref().map(|r| self.store.run_dataset_name(r)).filter(|d| !d.is_empty());
        let evaluated = ev
            .and_then(|e| {
                eval_dataset_split(e).map(|(d, s)| {
                    let id = e
                        .dataset_id
                        .as_deref()
                        .filter(|id| self.store.dataset_summary(id).is_some())
                        .map(str::to_string);
                    (id, d, s, Some(e.images as u64))
                })
            })
            .or_else(|| {
                run_dataset_split(&self.store, m)
                    .map(|(id, name, split)| (Some(id), name, split, ev.map(|e| e.images as u64)))
            });
        {
            let mut u = self.mctx(window, cx);
            match (&run, m.source) {
                (Some(r), _) => {
                    let run_link = nav_link(
                        &mut u,
                        &t,
                        "model-details-run-link",
                        r.name.clone(),
                        Route::Run(r.id.clone()),
                    );
                    match ds {
                        Some(d) => {
                            let ds_el = if self.store.dataset_summary(&r.config.dataset_id).is_some() {
                                nav_link(
                                    &mut u,
                                    &t,
                                    "model-details-train-ds-link",
                                    d,
                                    Route::Dataset(r.config.dataset_id.clone()),
                                )
                            } else {
                                sm_wrap(t.text_tertiary, d).into_any_element()
                            };
                            f.push(
                                "Source",
                                div()
                                    .w_full()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_end()
                                    .gap_x(px(4.))
                                    .child(run_link)
                                    .child(muted(&t, "on"))
                                    .child(ds_el),
                            );
                        }
                        None => f.push("Source", right_box(run_link)),
                    }
                }
                (None, Some(ModelSource::Published)) => match &m.about {
                    Some(a) => f.with("Source", "Published weights", a.clone()),
                    None => f.val("Source", "Published weights"),
                },
                (None, _) if m.run_id.is_some() => f.val("Source", m.run_id.clone().unwrap_or_default()),
                _ => f.val("Source", "Imported .folo file"),
            }
            if let Some((ds_id, d, s, n)) = evaluated {
                let label = split_label(&d, s, n);
                match ds_id {
                    Some(id) => f.right_link(
                        &mut u,
                        "Evaluated on",
                        "model-details-eval-ds-link",
                        label,
                        Route::Dataset(id),
                    ),
                    None => f.val("Evaluated on", label),
                }
            }
            if let Some(r) = &run {
                match r.config.weights.as_deref() {
                    None => f.val("Started from", "from scratch (random weights)"),
                    Some(w) => match self.store.model(w) {
                        Some(p) if p.id != m.id => f.right_link(
                            &mut u,
                            "Started from",
                            "model-details-parent-link",
                            p.name.clone(),
                            Route::Model(p.id.clone()),
                        ),
                        Some(p) => f.val("Started from", p.name.clone()),
                        None => f.val("Started from", w.to_string()),
                    },
                }
            }
        }
        f.push("Model id", sm(t.text_secondary, m.id.clone()).font_family(crate::theme::MONO));
        f.val("Created", time::parse(&m.created).map_or(m.created.clone(), time::local_datetime));
        if let Some(tp) = self.throughput.ready() {
            if let Some(h) = measured_latency(tp, m, ma) {
                f.with(
                    "Measured latency",
                    ms(h.latency_ms),
                    format!(
                        "{}–{} · {} predictions · {} · this server",
                        ms(h.latency_ms_low).trim_end_matches(" ms"),
                        ms(h.latency_ms_high),
                        int(h.samples),
                        if h.precision == InferPrecision::F16 { "f16" } else { "f32" }
                    ),
                );
            }
            match reference_latency(tp, m, ma) {
                Some(r) => f.with(
                    "Reference latency",
                    ms(r.latency_ms),
                    format!("{} · 640 px · {}", ma.as_str(), r.measured_on),
                ),
                None => f.push(
                    "Reference latency",
                    sm_wrap(t.text_tertiary, format!("not measured for {} yet", ma.as_str()))
                        .w_full()
                        .text_right(),
                ),
            }
        }
        let cols = if self.content_width(window) < 1080. { 2 } else { 3 };
        let per = f.1.len().div_ceil(cols);
        let mut columns = Vec::new();
        let mut it = f.1.into_iter().peekable();
        while it.peek().is_some() {
            columns.push(div().grow_min0().flex().flex_col().children(it.by_ref().take(per).map(
                |(k, v)| {
                    div()
                        .flex()
                        .items_start()
                        .gap(px(12.))
                        .py(px(5.))
                        .child(muted(&t, k).flex_none())
                        .child(div().grow_min0().flex().justify_end().child(v))
                },
            )));
        }
        panel_col(&t)
            .child(panel_header(&t, "Details"))
            .child(div().flex().gap(px(32.)).pad_xy(16., 8.).children(columns))
            .when(classes_expanded, |d| {
                d.child(
                    col(8.)
                        .border_t_1()
                        .border_color(t.line_subtle)
                        .pad_xy(16., 12.)
                        .child(muted(&t, format!("All {} classes", int(m.classes.len() as u64))))
                        .child(div().flex().flex_wrap().gap(px(6.)).children(
                            m.classes.iter().enumerate().map(|(i, name)| {
                                row(5.)
                                    .max_w_full()
                                    .min_w_0()
                                    .pad_xy(8., 2.)
                                    .rounded(px(radius::SM))
                                    .bg(t.bg_inset)
                                    .child(class_swatch(&t, i as u32, 6.))
                                    .child(sm_tnum(t.text_tertiary, i.to_string()).flex_none())
                                    .child(sm_wrap(t.text_primary, name.clone()).min_w_0().max_w_full())
                            }),
                        )),
                )
            })
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::{finished_epochs, measured_latency, reference_latency, trained_for, weights_epoch};
    use crate::api::{Backend, Model, Run, RunStatus, mock::MockBackend};
    use crate::arch::ModelArch;

    fn fixtures(best: Option<u32>, epochs: u32) -> (Run, Model, Model) {
        let api = MockBackend::new(4200, true);
        let mut run = api.runs().unwrap().into_iter().find(|r| r.id == "run_52e8").unwrap();
        let mut m =
            api.models().unwrap().into_iter().find(|m| m.run_id.as_deref() == Some("run_52e8")).unwrap();
        (run.id, run.epochs) = ("run_a".into(), epochs);
        match best {
            Some(b) => run.best.as_mut().unwrap().epoch = b,
            None => run.best = None,
        }
        (m.run_id, m.id) = (Some("run_a".into()), "m_a".into());
        m.trained_with = Some(folo_api::TrainedWith { amp: false, imgsz: 320, epochs });
        let last = Model { id: "m_a-last".into(), ..m.clone() };
        (run, m, last)
    }

    #[test]
    fn names_the_epoch_the_weights_are_from_and_the_same_weights_when_best_is_last() {
        for (best, is_last, want) in [
            (1, false, "best epoch 1 of 5"),
            (1, true, "last epoch, 5 of 5"),
            (5, false, "best epoch 5 of 5, same weights as last"),
            (5, true, "last epoch, 5 of 5, same weights as best"),
        ] {
            let (r, b, l) = fixtures(Some(best), 5);
            assert_eq!(
                weights_epoch(if is_last { &l } else { &b }, Some(&r), Some(5)).as_deref(),
                Some(want)
            );
        }
    }

    #[test]
    fn numbers_the_last_finished_epoch_of_a_run_that_ended_early() {
        for (epochs, done, is_last, want) in [
            (50, 1, true, "last finished epoch, 1 of 50, same weights as best"),
            (50, 2, true, "last finished epoch, 2 of 50"),
            (50, 2, false, "best epoch 1 of 50"),
            (200, 101, true, "last finished epoch, 101 of 200"),
            (200, 101, false, "best epoch 1 of 200"),
        ] {
            let (r, b, l) = fixtures(Some(1), epochs);
            assert_eq!(
                weights_epoch(if is_last { &l } else { &b }, Some(&r), Some(done)).as_deref(),
                Some(want)
            );
        }
    }

    #[test]
    fn says_nothing_it_does_not_know() {
        let (r, best, _) = fixtures(Some(1), 5);
        assert_eq!(weights_epoch(&best, None, Some(5)), None);
        assert_eq!(weights_epoch(&best, Some(&Run { id: "run_b".into(), ..r }), Some(5)), None);
        let (r, best, last) = fixtures(None, 50);
        assert_eq!(weights_epoch(&best, Some(&r), Some(5)), None);
        assert_eq!(weights_epoch(&last, Some(&r), None).as_deref(), Some("last finished epoch"));
        let (r, best, _) = fixtures(Some(5), 5);
        assert_eq!(weights_epoch(&best, Some(&r), None).as_deref(), Some("best epoch 5 of 5"));
    }

    #[test]
    fn a_completed_or_stopped_runs_epoch_counts_over_a_history_that_lags_it() {
        use RunStatus::*;
        for (st, ep, hist, want) in [
            (Stopped, 3, Some(2), Some(3)),
            (Stopped, 3, None, Some(3)),
            (Completed, 101, Some(101), Some(101)),
            (Stopped, 0, Some(0), None),
        ] {
            assert_eq!(finished_epochs(st, ep, hist), want);
        }
    }

    #[test]
    fn any_other_run_counts_its_history_when_its_epoch_is_not_past_it() {
        use RunStatus::*;
        for (st, ep, hist, want) in [
            (Failed, 2, Some(2), Some(2)),
            (Queued, 3, Some(3), Some(3)),
            (Running, 2, Some(2), Some(2)),
            (Failed, 3, Some(2), None),
            (Queued, 3, Some(2), None),
            (Running, 3, Some(2), None),
            (Failed, 2, None, None),
            (Queued, 0, Some(0), None),
        ] {
            assert_eq!(finished_epochs(st, ep, hist), want);
        }
    }

    #[test]
    fn trained_for_says_how_many_of_the_planned_epochs_ran() {
        let (r, m, _) = fixtures(Some(1), 50);
        for (done, want) in
            [(1, "1 of 50 epochs at 320 px"), (2, "2 of 50 epochs at 320 px"), (50, "50 epochs at 320 px")]
        {
            assert_eq!(trained_for(&m, Some(&r), Some(done)).as_deref(), Some(want));
        }
        let (r, m, _) = fixtures(Some(1), 200);
        assert_eq!(trained_for(&m, Some(&r), Some(101)).as_deref(), Some("101 of 200 epochs at 320 px"));
        let (r, m, _) = fixtures(Some(1), 1);
        assert_eq!(trained_for(&m, Some(&r), Some(1)).as_deref(), Some("1 epoch at 320 px"));
    }

    #[test]
    fn trained_for_labels_the_plan_while_what_ran_is_not_known() {
        let (r, mut m, _) = fixtures(Some(1), 50);
        let plan = Some("50 epochs planned at 320 px");
        assert_eq!(trained_for(&m, Some(&r), None).as_deref(), plan);
        assert_eq!(trained_for(&m, None, None).as_deref(), plan);
        m.run_id = Some("run_b".into());
        assert_eq!(trained_for(&m, Some(&r), Some(1)).as_deref(), plan);
        m.run_id = None;
        assert_eq!(trained_for(&m, None, None).as_deref(), plan);
        m.trained_with = None;
        assert_eq!(trained_for(&m, None, None), None);
    }

    #[test]
    fn folo2_models_do_not_inherit_v1_measured_or_reference_latency() {
        let mock = MockBackend::new(4200, true);
        let tp = mock.throughput().unwrap();
        let m = mock.models().unwrap().into_iter().find(|m| m.id == "m_7c12").unwrap();
        assert!(reference_latency(&tp, &m, ModelArch::v1(m.arch)).is_some());
        assert!(measured_latency(&tp, &m, ModelArch::v2(m.arch)).is_none());
        assert!(reference_latency(&tp, &m, ModelArch::v2(m.arch)).is_none());
    }
}

//! Regression tests for Sprint 8 desktop & `folo-ui` hardening: inspector focus recovery,
//! `submit_new_run` route reset, `forget_run`/`forget_dataset` cleanup, non-finite `imgs_per_s`,
//! dataset empty tile/chip focus, Playground disabled open button, modified arrows, narrow charts,
//! and RTL text input selection.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;

use folo_ui::{
    AppContext, Entity, Focusable, IntoElement, KeyDownEvent, Keystroke, ParentElement, PlatformInput,
    Styled, div, point, px,
};

use super::super::test_helpers::{AppHarness, mk_box, mk_sample, open_view, quads_in, sp, sprites_in};
use super::super::{DeleteTarget, DsTab, LogFilter, Route, SampleView};
use crate::api::{ApiError, ImageInfo, IssueCounts, Loss, RunMetrics, RunSamples, Step, Subscription};
use crate::store::{ImgKind, Load, RunData};
use crate::theme::{Mode, Theme, alpha, theme};

fn ensure_3_boxes(imgs: &mut [ImageInfo]) {
    let b = imgs[0].boxes.first().copied().unwrap_or(mk_box(0, 10., 10., 50., 50.));
    while imgs[0].boxes.len() < 3 {
        imgs[0].boxes.push(b);
    }
}

#[test]
fn inspector_shortcuts_survive_unmounted_box_focus_and_background_page_arrival() {
    let mut h = AppHarness::open();
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));

    let (img0, img1) = h.drive(|t, w, cx| {
        let imgs = t.store.images.get_mut(&ds).and_then(|l| l.ready_mut()).unwrap();
        assert!(imgs.len() >= 2);
        ensure_3_boxes(imgs);
        imgs[1].boxes.clear();
        let ids = (imgs[0].id.clone(), imgs[1].id.clone());
        t.open_inspector(ds.clone(), 0, w, cx);
        ids
    });
    h.settle();

    h.focus_key("insp-box-2");
    h.settle();
    h.press("right");
    h.settle();
    h.drive(|t, w, _| {
        assert_eq!(t.inspector.as_ref().unwrap().index, 1);
        assert!(t.inspector_focus.is_focused(w));
    });
    h.press("b");
    assert!(!h.read(|t| t.inspector.as_ref().unwrap().boxes));

    h.drive(|t, _, cx| t.step_inspector(-1, cx));
    h.settle();
    h.drive(|t, _, cx| {
        assert_eq!(t.inspector.as_ref().unwrap().index, 0);
        t.step_inspector(1, cx);
        let imgs = t.store.images.get_mut(&ds).and_then(|l| l.ready_mut()).unwrap();
        let mut extra = imgs[0].clone();
        (extra.id, extra.file) = ("img_appended_page".into(), "appended.jpg".into());
        imgs.push(extra);
    });
    h.settle();
    let shown = h.read(|t| t.filtered_image(&ds, t.inspector.as_ref().unwrap().index).unwrap().id.clone());
    assert_eq!(shown, img1, "must not snap back to {img0}");
}

#[test]
fn inspector_waiting_state_keeps_focus_and_steps_back_from_unloaded_sample() {
    let mut h = AppHarness::open();
    let (ds, rid) = (h.first_ds(), h.first_run());
    h.nav(Route::Dataset(ds.clone()));

    let img0 = h.drive(|t, w, cx| {
        let imgs = t.store.images.get_mut(&ds).and_then(|l| l.ready_mut()).unwrap();
        ensure_3_boxes(imgs);
        let id0 = imgs[0].id.clone();
        let samples =
            vec![mk_sample(&ds, &id0, vec![], vec![]), mk_sample(&ds, "img_unloaded_page_2", vec![], vec![])];
        t.store.samples.insert(rid.clone(), Load::Ready(RunSamples { epoch: 1, samples }));
        t.images_more.insert(ds.clone(), 999);
        t.open_inspector(ds.clone(), 0, w, cx);
        if let Some(i) = t.inspector.as_mut() {
            i.sample = Some((rid.clone(), SampleView::Both));
        }
        id0
    });
    h.settle();

    h.focus_key("insp-box-2");
    h.settle();
    h.press("right");
    h.settle();
    h.drive(|t, w, _| {
        assert_eq!(t.inspector.as_ref().unwrap().want.as_deref(), Some("img_unloaded_page_2"));
        assert!(t.inspector_focus.is_focused(w));
    });

    h.press("left");
    h.settle();
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(i.want.is_none() && t.filtered_image(&ds, i.index).unwrap().id == img0);
    });
}

#[test]
fn submit_new_run_navigates_cleanly_resetting_route_state_and_focus() {
    let mut h = AppHarness::open();
    h.settle();
    let first = h.drive(|t, w, cx| {
        let id = t.store.runs.ready().unwrap()[0].id.clone();
        t.navigate(Route::Run(id.clone()), w, cx);
        (t.log_filter, t.sample_epoch, t.run_x_fit) = (LogFilter::Error, Some(1), Some(true));
        t.log_search.update(cx, |i, cx| i.set_text("OOM", cx));
        t.page_scroll.set_offset(point(px(0.), px(-200.)));
        id
    });
    h.settle();

    h.drive(|t, w, cx| t.open_new_run(None, w, cx));
    h.settle();
    h.drive(|t, w, cx| t.submit_new_run(w, cx));
    h.settle();

    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none() && matches!(&t.route, Route::Run(id) if id != &first));
        assert_eq!((t.log_filter, t.sample_epoch, t.run_x_fit), (LogFilter::All, None, None));
        assert!(t.log_search.read(cx).text().is_empty() && t.page_scroll.offset().y == px(0.));
        assert!(t.root_focus.is_focused(w));
    });
}

#[test]
fn forget_run_and_forget_dataset_clean_up_streams_issues_and_cached_pixels() {
    let mut h = AppHarness::open();
    h.settle();

    let (rid, cancel, before) = h.drive(|t, _, _| {
        let id = t.store.runs.ready().unwrap()[0].id.clone();
        let (_tx, rx) = channel();
        let (sub, cancel) = Subscription::new(rx);
        t.subscriptions.insert(id.clone(), sub);
        t.stream_lost.insert(id.clone());
        let att = t.sub_attempt.get(&id).copied().unwrap_or(0);
        (id, cancel, att)
    });
    h.drive(|t, _, cx| t.remove_queued(rid.clone(), cx));
    h.settle();
    h.read(|t| {
        assert!(!t.subscriptions.contains_key(&rid) && !t.stream_lost.contains(&rid));
        assert!(t.sub_attempt.get(&rid).copied().unwrap_or(0) > before);
    });
    assert!(cancel.load(Ordering::Relaxed));

    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));
    h.drive(|t, w, cx| {
        t.store.issues.insert(ds.clone(), Load::Ready(IssueCounts::default()));
        t.open_inspector(ds.clone(), 0, w, cx);
        let img = t.filtered_image(&ds, 0).unwrap().id.clone();
        let _ = t.image(&ds, &img, ImgKind::Thumb, cx);
    });
    h.settle();
    h.drive(|t, _, cx| {
        t.confirm_delete = Some(DeleteTarget::Dataset(ds.clone()));
        t.delete_confirmed(cx);
    });
    h.settle();
    h.drive(|t, _, _| {
        assert!(!t.store.issues.contains_key(&ds) && !t.ds_reads.contains_key(&ds));
        assert!(t.inspector.is_none() && t.store.images_px.forget_dataset(&ds).is_empty());
    });
}

#[test]
fn non_finite_throughput_samples_never_poison_recent_ips_or_overview_kpis() {
    let mk = |step, imgs_per_s| Step {
        epoch: 1,
        step,
        lr: 0.01,
        loss: Loss { box_: 1.0, cls: 0.8, dfl: 0.5, total: 2.3 },
        imgs_per_s,
        eta_s: 12.0,
        steps_per_epoch: 10,
        epochs: 5,
    };
    let steps = vec![mk(1, 100.), mk(2, f32::NAN), mk(3, f32::INFINITY), mk(4, 140.)];
    assert_eq!(RunData::new(RunMetrics { steps, epochs: vec![] }, 10).recent_ips(10), vec![100., 140.]);

    let mut h = AppHarness::open();
    h.settle();
    let live = h.drive(|t, _, _| {
        let id = t.store.live_run().unwrap().id.clone();
        if let Some(Load::Ready(d)) = t.store.run_data.get_mut(&id) {
            let next = d.metrics.steps.last().map_or(1, |s| s.step + 1);
            d.push_step(mk(next, f32::NAN));
        }
        id
    });
    h.settle();
    h.nav(Route::Run(live));
}

#[test]
fn dataset_empty_tile_and_chip_preserve_keyboard_focus() {
    let mut h = AppHarness::open();
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));

    h.notify(|t, _| {
        if let Some(imgs) = t.store.images.get_mut(&ds).and_then(|l| l.ready_mut()) {
            imgs[0].boxes.clear();
        }
        *t.ds_filter_cache.borrow_mut() = None;
        (t.ds_tab, t.kb) = (DsTab::Statistics, true);
    });
    h.settle();
    h.focus("ds-empty-tile");
    h.settle();
    h.press("enter");
    h.settle();
    assert!(h.read(|t| t.ds_tab == DsTab::Images && t.empty_only(&ds)) && h.is_focused("ds-empty-chip"));
    h.press("enter");
    h.settle();
    assert!(!h.read(|t| t.empty_only(&ds)) && h.is_focused("ds-class"));
}

#[test]
fn playground_open_button_respects_open_image_blocked_while_loading_or_failed() {
    let mut h = AppHarness::open();
    h.nav(Route::Playground);
    for state in [Load::Loading, Load::Failed(ApiError::new("server_unreachable", "offline"))] {
        h.notify(|t, _| t.store.models = state);
        h.settle();
        assert!(h.read(|t| t.open_image_blocked().is_some()) && !h.is_mounted("play-open"));
    }
}

#[test]
fn modified_arrows_do_not_activate_segmented_tabs_or_charts_and_narrow_charts_render_cleanly() {
    let mut h = AppHarness::open();
    let send = |h: &mut AppHarness, spec: &str| {
        h.key_down(spec);
        h.settle();
    };

    h.nav(Route::Bench("bn_3c90".into()));
    h.focus("bench-tab-0");
    h.settle();
    send(&mut h, "ctrl-right");
    assert_eq!(h.read(|t| t.bench.tab), crate::bench::BenchTab::Leaderboard);

    let rid = h.first_run();
    h.nav(Route::Run(rid));
    h.focus_key("run-loss-smooth");
    h.settle();
    let before = h.read(|t| t.run_chart_opts.loss_smooth);
    send(&mut h, "ctrl-right");
    send(&mut h, "ctrl-end");
    assert_eq!(h.read(|t| t.run_chart_opts.loss_smooth), before);

    h.focus("run-charts");
    h.settle();
    send(&mut h, "ctrl-left");
    send(&mut h, "ctrl-right");
    assert_eq!(h.read(|t| t.chart_hover), None);

    let ds = h.first_ds();
    h.nav(Route::Dataset(ds));
    h.activate("ds-class");
    h.settle();
    let before = h.read(|t| (t.menu_open, t.menu_hl));
    assert_eq!(before.0, Some("ds-class"));
    send(&mut h, "ctrl-down");
    send(&mut h, "ctrl-end");
    assert_eq!(h.read(|t| (t.menu_open, t.menu_hl)), before);

    let (mut narrow, w) = open_view(140., 280., false, |_, _| ChartClampView);
    narrow.frame(w.into());
    let scene = narrow.scene(w.into());
    let mono = sprites_in(scene, |_| true);
    assert!(mono.iter().any(|s| sp(s.bounds.origin.y) < 160.));
    let chips = quads_in(scene, |q| sp(q.bounds.size.height) == 16. && sp(q.bounds.origin.y) < 160.);
    assert_eq!(chips.len(), 1);
    assert!(sp(chips[0].bounds.origin.x) >= -1. && sp(chips[0].bounds.right()) <= 141.);
    assert!(mono.iter().all(|s| sp(s.bounds.origin.x) >= -1. && sp(s.bounds.right()) <= 141.));
}

struct ChartClampView;
impl folo_ui::Render for ChartClampView {
    fn render(&mut self, _: &mut folo_ui::Window, cx: &mut folo_ui::Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let pts = Arc::new(vec![(0., 0.0001), (1., 0.0005), (2., 0.0003)]);
        let mut lc = crate::charts::LineChart::new(
            "narrow-lc",
            vec![crate::charts::Series::new("lr", t.chart_series[0], pts)],
        );
        (lc.x_range, lc.height, lc.readout, lc.x_name, lc.pow_caption) =
            (Some((0., 10.)), 160., false, "epoch", true);
        lc.axis_titles = Some(("Training epoch number", "Rate"));
        lc.future = Some((2.0, "ETA 2h 15m remaining".into()));
        lc.markers = vec![crate::charts::Marker {
            x: 9.5,
            label: "very long close mosaic marker".into(),
            color: t.text_tertiary,
            lane: Some(0),
        }];
        lc.hover = Some(0.15);
        let bins = Arc::new((0..8).map(|i| format!("bin-{i}")).collect());
        let hist = crate::charts::histogram(
            &t,
            "narrow-hist",
            Arc::new(vec![10, 0, 25, 5, 18, 0, 12, 30]),
            bins,
            t.chart_series[1],
            90.,
            Some(0.3),
            None,
        );
        div().size_full().flex().flex_col().child(crate::charts::line_chart(&t, lc)).child(hist)
    }
}

#[test]
fn rtl_text_input_partial_selection_paints_positive_width_highlight() {
    struct RtlInputView(Entity<crate::input::TextInput>);
    impl folo_ui::Render for RtlInputView {
        fn render(&mut self, _: &mut folo_ui::Window, cx: &mut folo_ui::Context<Self>) -> impl IntoElement {
            div().size_full().bg(theme(cx).bg_panel).p(px(8.)).child(self.0.clone())
        }
    }

    let (mut app, window) =
        open_view(240., 60., true, |_, cx| RtlInputView(cx.new(|cx| crate::input::TextInput::new("", cx))));
    let input = app.update(|cx| window.update(cx, |v, _, _| v.0.clone()).unwrap());
    app.update(|cx| {
        input.update(cx, |inp, cx| inp.set_text("שלום", cx));
        cx.update_window(window.into(), |_, w, cx| w.focus(&input.read(cx).focus_handle(cx))).unwrap();
    });
    app.frame(window.into());
    let send = |app: &mut folo_ui::HeadlessApp, spec: &str| {
        let ev = PlatformInput::KeyDown(KeyDownEvent {
            keystroke: Keystroke::parse(spec).unwrap(),
            is_held: false,
        });
        app.simulate_input(window.into(), ev);
        app.frame(window.into());
    };
    for spec in ["home", "shift-right", "shift-right"] {
        send(&mut app, spec);
    }
    let accent_sel = alpha(Theme::new(Mode::Dark).accent_fill(), 0.28);
    let sel = quads_in(app.scene(window.into()), |q| q.background.solid == accent_sel);
    assert!(sel.len() == 1 && sp(sel[0].bounds.size.width) > 0.);

    app.update(|cx| input.update(cx, |inp, cx| inp.set_text("hello שלום", cx)));
    app.frame(window.into());
    send(&mut app, "ctrl-a");
    let scene = app.scene(window.into());
    let right_g = sprites_in(scene, |_| true).iter().map(|s| sp(s.bounds.right())).fold(0.0_f32, f32::max);
    let right_s = quads_in(scene, |q| q.background.solid == accent_sel)
        .iter()
        .map(|q| sp(q.bounds.right()))
        .fold(0.0_f32, f32::max);
    assert!(right_s + 2. >= right_g, "sel={right_s} glyph={right_g}");
}

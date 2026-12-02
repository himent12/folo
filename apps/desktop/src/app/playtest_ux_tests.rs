//! Desktop playtest UX & layout regressions: detail headings, dialog slider/scrollbar drags,
//! palette scroll reset, cloud connect locking, lost banner, F6/PageDown/Tab/Esc/select/export
//! menu scroll dismissal, failed-run mAP card fit, broken-labels tile, Playground toolbar, and Overview footer.

use folo_ui::{Bounds, Focusable, Pixels, SpriteKind, point, px};

use super::test_helpers::{
    AppHarness, assert_sprites_unclipped, mock, quads_in, rect_of, sp, span, sprites_in,
};
use super::{DsTab, FoloApp, Route, ServerMode};
use crate::api::{ApiError, BenchEntryStatus, IssueCounts, RunStatus};
use crate::bench::BenchTab;
use crate::store::{Load, RunData};
use crate::theme::{Mode, theme};

fn title_band_glyphs(h: &mut AppHarness, min_x: f32, max_x: f32) -> (usize, f32, f32) {
    let primary = h.drive(|_, _, cx| theme(cx).text_primary);
    let (mut count, mut lo, mut hi) = (0usize, f32::INFINITY, f32::NEG_INFINITY);
    for g in sprites_in(h.scene(), |g| {
        let (x, y, _, _) = rect_of(g.bounds);
        g.kind == SpriteKind::Glyph
            && g.color == primary
            && (48. ..=105.).contains(&y)
            && (min_x..=max_x).contains(&x)
    }) {
        let (x, _, r, _) = rect_of(g.bounds);
        count += 1;
        (lo, hi) = (lo.min(x), hi.max(r));
    }
    (count, lo, hi)
}
fn open_new_run_on_runs() -> AppHarness {
    let mut h = AppHarness::open();
    h.drive_settle(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        t.open_new_run(None, w, cx);
    });
    h
}
fn assert_pagedown_roundtrip(h: &mut AppHarness, key: &str, scroll: fn(&FoloApp) -> (f32, f32)) {
    h.focus(key);
    assert!(h.read(|t| scroll(t).0) > 40.);
    h.key_down("pagedown");
    assert!(h.read(|t| scroll(t).1) > 40.);
    h.key_down("pageup");
    h.check_eq(|t| scroll(t).1, 0.);
}
fn assert_reopen_reveals(
    h: &mut AppHarness,
    is_open: fn(&FoloApp) -> bool,
    clip_of: fn(&FoloApp) -> Bounds<Pixels>,
) {
    h.press_settle("enter");
    h.read(|t| {
        assert!(is_open(t));
        let (b, clip) = (t.menu_trigger.get().unwrap(), clip_of(t));
        assert!(b.top() >= clip.top() && b.bottom() <= clip.bottom());
    });
}
fn wheel_many(h: &mut AppHarness, x: f32, y: f32, dy: f32, n: usize) {
    for _ in 0..n {
        h.wheel(x, y, dy);
    }
}

#[test]
fn detail_headings_dialog_drags_palette_scroll_cloud_connect_and_lost_banner() {
    // 1. Detail page headings across routes & long model name truncation at 960x620.
    for (w, ht, min_x, max_x) in [(1280., 800., 240., 760.), (960., 620., 64., 540.)] {
        let mut h = AppHarness::open_at(w, ht);
        let (ds, run, model) = (h.first_ds(), h.first_run(), h.first_model());
        for route in [
            Route::Dataset(ds),
            Route::Run(run),
            Route::Model(model),
            Route::Bench("bn_3c90".into()),
            Route::BenchEntry("bn_3c90".into(), "be_3c01".into()),
        ] {
            h.nav(route);
            let (count, lo, hi) = title_band_glyphs(&mut h, min_x, max_x);
            assert!(count >= 4 && hi - lo >= 30., "{w}x{ht}: {count} ({lo:.1}..{hi:.1})");
        }
    }
    let mut h = AppHarness::open_at(960., 620.);
    let mid = h.drive(|t, _, _| {
        let m = &mut t.model_list_mut()[0];
        m.name = "very-long-model-name-that-must-truncate-cleanly-on-a-960px-window-without-clipping-actions"
            .into();
        m.id.clone()
    });
    h.nav(Route::Model(mid));
    let (raised, accent) = h.drive(|_, _, cx| (theme(cx).bg_raised, theme(cx).accent_fill()));
    let actions = quads_in(h.scene(), |q| {
        let (x, y, _, b) = rect_of(q.bounds);
        (q.background.solid == raised || q.background.solid == accent)
            && (48. ..=105.).contains(&y)
            && x >= 400.
            && b - y >= 24.
    });
    let (left, _) = span(actions.iter().map(|q| sp(q.bounds.origin.x)));
    let (_, right) = span(actions.iter().map(|q| sp(q.bounds.right())));
    let (count, lo, hi) = title_band_glyphs(&mut h, 64., left);
    assert!(left.is_finite() && right <= 960. && (8..75).contains(&count) && hi - lo >= 80. && hi < left);

    // 2. New Run dialog slider drags across & outside track, and scrollbar thumb drag.
    let mut h = open_new_run_on_runs();
    h.notify_frame(|t, _| t.dialog_scroll.set_offset(point(px(0.), -t.dialog_scroll.max_offset().height)));
    let (b, before) =
        h.read(|t| (*t.slider_bounds.borrow().get("nr-epochs").unwrap(), t.new_run.as_ref().unwrap().epochs));
    let (cy, x0, x1, far) = (
        f32::from(b.center().y),
        f32::from(b.left() + b.size.width * 0.15),
        f32::from(b.left() + b.size.width * 0.75),
        f32::from(b.right()) + 80.,
    );
    h.mouse_down(x0, cy, 1);
    h.frame();
    let down = h.read(|t| t.new_run.as_ref().unwrap().epochs);
    assert_ne!(down, before);
    h.mouse_move(x1, cy, true);
    h.frame();
    h.check(|t| t.new_run.as_ref().unwrap().epochs > down + 100.);
    h.mouse_move(far, cy + 40., true);
    h.frame();
    h.check_eq(|t| t.new_run.as_ref().unwrap().epochs, 300.);
    h.mouse_up(far, cy + 40., 1);
    h.mouse_move(x0, cy, false);
    h.check_eq(|t| (t.new_run.as_ref().unwrap().epochs, t.drag.is_some()), (300., false));

    let mut h = open_new_run_on_runs();
    let (geo, right) = h.read(|t| {
        (crate::ui::ThumbGeo::of(&t.dialog_scroll).expect("scrolls"), t.dialog_scroll.bounds().right())
    });
    let (tx, sy, ey) = (
        f32::from(right) - 6.,
        f32::from(geo.y) + f32::from(geo.thumb) * 0.5,
        f32::from(geo.top) + f32::from(geo.h) - 10.,
    );
    h.mouse_down(tx, sy, 1);
    h.mouse_move(tx + 30., ey, true);
    h.frame();
    h.check(|t| f32::from(-t.dialog_scroll.offset().y) > 40.);
    h.mouse_up(tx + 30., ey, 1);
    h.check(|t| t.scroll_drag.is_none());

    // 3. Palette query edit resets scroll to top.
    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.open_palette();
    let pal = |t: &FoloApp| {
        let p = t.palette.as_ref().unwrap();
        (p.selected, f32::from(-p.scroll.offset().y), p.query.clone())
    };
    h.key_down("end");
    let (sel, y, _) = h.read(pal);
    assert!(sel > 0 && y > 20.);
    h.key_char("a", Some("a"));
    h.check_eq(pal, (0, 0., "a".into()));
    let target = h.update(|t, _, cx| {
        let p = t.palette.as_mut().unwrap();
        let ix = 25.min(p.scroll.children_count().saturating_sub(1));
        assert!(ix >= 20);
        p.scroll.scroll_to_item(ix);
        let input = p.input.clone();
        t.set_text(&input, "", cx);
        ix
    });
    h.frame();
    h.check_eq(pal, (0, 0., String::new()));
    h.check(|t| {
        let p = t.palette.as_ref().unwrap();
        p.scroll.children_count() > target
            && p.scroll.bounds_for_item(target).is_some_and(|b| b.bottom() > p.scroll.bounds().bottom())
    });

    // 4. Cloud connect locks provider while submitting & scopes callback; lost banner clears Overview New run at 960x620.
    let mut h = AppHarness::open_at(960., 620.);
    h.nav(Route::Settings);
    h.drive_settle(|t, w, cx| t.open_connect(w, cx));
    h.check(|t| t.cloud.providers.ready().map_or(0, Vec::len) >= 2);
    h.drive_frame(|t, w, cx| {
        let f = t.cloud.connect.as_mut().unwrap();
        (f.provider, f.submitting) = (0, true);
        w.focus(&t.fh("cc-provider", cx));
        cx.notify();
    });
    h.key_down("right");
    h.drive(|t, _, cx| {
        assert_eq!(t.cloud.connect.as_ref().unwrap().provider, 0);
        t.set_connect_provider(1, cx);
        assert_eq!(t.cloud.connect.as_ref().unwrap().provider, 0);
        t.cloud.connect.as_mut().unwrap().submitting = false;
    });
    h.update(|t, w, cx| {
        t.set_text(&t.cloud.connect.as_ref().unwrap().fields[0], "rpa_bad_1234", cx);
        t.submit_connect(w, cx);
        assert!(t.cloud.connect.as_ref().unwrap().submitting);
        t.set_connect_provider(1, cx);
        assert_eq!(t.cloud.connect.as_ref().unwrap().provider, 0);
        t.cloud.connect.as_mut().unwrap().provider = 1;
    });
    h.app.run_until_idle();
    h.frame();
    h.check(|t| t.cloud.connect.as_ref().unwrap().error.is_none());

    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.notify_settle(|t, _| {
        t.store.note_reachability(Some(&ApiError::new("server_unreachable", "connection refused")));
        assert!(t.lost_banner_shown());
    });
    let (warn, accent) = h.drive(|_, _, cx| (theme(cx).warning_muted, theme(cx).accent_solid));
    let scene = h.scene();
    let (_, banner_bot) = span(
        quads_in(scene, |q| {
            q.background == warn.into()
                && sp(q.bounds.size.width) > 400.
                && (24. ..=36.).contains(&sp(q.bounds.size.height))
        })
        .iter()
        .map(|q| sp(q.bounds.bottom())),
    );
    let btn = quads_in(scene, |q| {
        let (_, y, _, b) = rect_of(q.bounds);
        q.background == accent.into()
            && sp(q.bounds.size.width) >= 60.
            && (24. ..=36.).contains(&(b - y))
            && y < 140.
    })
    .into_iter()
    .last()
    .expect("New run button")
    .bounds;
    let (bx, by, br, bb) = rect_of(btn);
    assert!(banner_bot.is_finite() && banner_bot <= by + 0.5 && bb - by >= 24.);
    h.tap((bx + br) * 0.5, by + 4.);
    h.check(|t| t.new_run.is_some());
}

#[test]
fn keyboard_f6_pagedown_tab_trap_bench_focus_and_select_export_menu_scroll_dismissal() {
    // 1. F6 closes open dropdown; PageDown/PageUp scroll New Run & Playground side rail.
    let mut h = AppHarness::open_at(1280., 800.);
    h.nav(Route::Playground);
    h.activate_enter("play-model");
    h.check_eq(|t| t.menu_open, Some("play-model"));
    h.drive_frame(|t, w, cx| t.cycle_region(true, w, cx));
    assert!(h.read(|t| t.menu_open.is_none()) && h.is_focused("nav-Playground"));

    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.drive_settle(|t, w, cx| t.open_new_run(None, w, cx));
    assert_pagedown_roundtrip(&mut h, "nr-dataset", |t| {
        (f32::from(t.dialog_scroll.max_offset().height), f32::from(-t.dialog_scroll.offset().y))
    });
    h.drive_settle(|t, w, cx| {
        t.close_new_run(w, cx);
        t.play_model = Some("m_44c0".into());
        t.play_dataset_image("ds_3b91", "img_03417", cx);
        t.navigate(Route::Playground, w, cx);
    });
    assert_pagedown_roundtrip(&mut h, "play-open", |t| {
        (f32::from(t.play_side_scroll.max_offset().height), f32::from(-t.play_side_scroll.offset().y))
    });
    h.activate_enter("play-model");
    h.check_eq(|t| t.menu_open, Some("play-model"));
    h.key_down("pagedown");
    h.check_eq(|t| f32::from(-t.play_side_scroll.offset().y), 0.);
    h.drive_settle(|t, w, cx| {
        t.menu_open = None;
        t.open_new_run(None, w, cx);
    });
    h.activate_enter("nr-dataset");
    h.check_eq(|t| t.menu_open, Some("nr-dataset"));
    h.drive_settle(|t, w, cx| t.submit_new_run(w, cx));
    let max_page = h.read(|t| {
        assert!(matches!(t.route, Route::Run(_)) && t.menu_open.is_none());
        f32::from(t.page_scroll.max_offset().height)
    });
    if max_page > 40. {
        h.key_down("pagedown");
        h.check(|t| f32::from(-t.page_scroll.offset().y) > 40.);
    }

    // 2. Confirm-close stacks above palette & synth trapping Tab; bench inline delete/loop/inspector Esc & focus; select paging & export exclusivity.
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let trap = |h: &mut AppHarness, check: fn(&FoloApp, &folo_ui::Window, &mut folo_ui::Context<FoloApp>)| {
        h.frame();
        for _ in 0..8 {
            h.key_down("tab");
            h.drive(|t, w, cx| check(t, w, cx));
        }
    };
    h.drive(|t, w, cx| {
        t.open_palette(w, cx);
        t.confirm_close = Some(vec!["shapes-live".into()]);
        t.focus_key("close-cancel", w, cx);
        cx.notify();
    });
    trap(&mut h, |t, w, cx| {
        assert!(!t.palette.as_ref().unwrap().input.read(cx).focus_handle(cx).is_focused(w));
        assert!(["close-cancel", "close-confirm", "dialog-close"].iter().any(|k| t.fh(*k, cx).is_focused(w)));
    });
    h.key_down("escape");
    h.check(|t| t.confirm_close.is_none() && t.palette.is_some());
    h.key_down("escape");

    h.drive(|t, w, cx| {
        t.server_mode = ServerMode::Local;
        t.open_synth(w, cx);
        t.confirm_close = Some(vec!["shapes-live".into()]);
        t.focus_key("close-cancel", w, cx);
        cx.notify();
    });
    trap(&mut h, |t, w, cx| {
        let s = t.synth.as_ref().unwrap();
        assert!(
            !s.name.read(cx).focus_handle(cx).is_focused(w)
                && !s.images.read(cx).focus_handle(cx).is_focused(w)
        );
    });
    h.key_down("escape");
    h.key_down("escape");

    let bid = "bn_5e12";
    h.nav(Route::Bench(bid.into()));
    h.notify_frame(|t, _| {
        if let Some(b) = t.bench.list.ready_mut().and_then(|l| l.iter_mut().find(|b| b.id == bid)) {
            b.active = false;
        }
    });
    h.activate_enter("bench-del");
    assert!(
        h.read(|t| t.bench.confirm_delete.clone()) == Some((bid.into(), None))
            && h.is_focused("bench-del-cancel")
    );
    h.key_down("escape");
    assert!(
        h.read(|t| t.bench.confirm_delete.is_none() && t.route == Route::Bench(bid.into()))
            && h.is_focused("bench-del")
    );

    let done_id = h.read(|t| {
        t.bench_entries_of(bid).iter().find(|e| e.status == BenchEntryStatus::Done).unwrap().id.clone()
    });
    let (del_k, keep_k) = (format!("bench-entry-{done_id}-del"), format!("bench-entry-{done_id}-keep"));
    h.activate_enter(&del_k);
    assert!(h.is_focused(&keep_k));
    h.key_down("enter");
    assert!(h.read(|t| t.bench.confirm_delete.is_none()) && h.is_focused(&del_k));

    h.notify_settle(|t, _| {
        t.bench.confirm_delete = Some((bid.into(), Some(done_id.clone())));
        t.bench.tab = BenchTab::Loops;
    });
    h.activate_enter("bench-loop-new");
    assert!(h.read(|t| t.bench.new_loop.is_some()) && h.is_focused("bench-loop-teacher"));
    h.key_down("escape");
    assert!(
        h.read(|t| t.bench.confirm_delete.is_none() && t.bench.new_loop.is_none())
            && h.is_focused("bench-loop-new")
    );

    h.nav(Route::BenchEntry(bid.into(), done_id.clone()));
    let img = h.read(|t| {
        t.bench.entry_images[&(bid.into(), done_id.clone())].page.ready().unwrap().images[0].image.id.clone()
    });
    let tile_k = format!("eimg-open-{img}");
    h.activate_enter(&tile_k);
    h.check(|t| t.bench.selected_entry_image.is_some());
    h.key_down("escape");
    assert!(
        h.read(|t| t.bench.selected_entry_image.is_none()
            && t.route == Route::BenchEntry(bid.into(), done_id.clone()))
            && h.is_focused(&tile_k)
    );
    h.notify(|t, _| {
        t.bench.selected_entry_image = Some((bid.into(), done_id.clone(), "missing-page2-img".into()))
    });
    h.key_down("escape");
    h.check(|t| t.bench.selected_entry_image.is_none() && t.route == Route::Bench(bid.into()));

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.notify(|t, _| {
        t.ds_mut("ds_8f2c").classes = (0..20).map(|i| format!("cls_{i:02}")).collect();
        t.ds_class = Some(("ds_8f2c".into(), 99));
    });
    h.activate_enter("ds-class");
    h.check_eq(|t| (t.menu_open, t.menu_hl), (Some("ds-class"), 0));
    h.key_down("pagedown");
    h.check_eq(|t| t.menu_hl, 8);
    h.key_down("pageup");
    h.check_eq(|t| t.menu_hl, 0);
    h.key_down("escape");

    let mid = h.first_model();
    h.nav(Route::Model(mid.clone()));
    h.notify(|t, _| {
        t.menu_open = Some("stale-select");
        t.exporting.insert((mid.clone(), "folo-f16"));
        t.exporting.insert((mid.clone(), "onnx"));
    });
    h.activate_enter("model-export");
    h.check_eq(|t| (t.export_open, t.menu_open), (true, None));
    h.key_down("enter");
    h.check(|t| !t.export_open);

    // 3. Playtest r7: select & export menu scroll dismissal + keyboard reopen reveal.
    let mut h = AppHarness::open_scaled(mock(), 960., 640., 1.5);
    h.drive_settle(|t, w, cx| {
        if let Load::Ready(list) = &mut t.store.datasets
            && let Some(tpl) = list.first().cloned()
        {
            for i in 0..14 {
                let mut extra = tpl.clone();
                (extra.id, extra.name) = (format!("ds_extra_{i}"), format!("Extra dataset {i:02}"));
                list.push(extra);
            }
        }
        t.open_new_run(None, w, cx);
    });
    let dlg = h.drive_settle(|t, w, cx| {
        assert!(t.dialog_scroll.max_offset().height > px(0.));
        w.focus(&t.fh("nr-dataset", cx));
        t.menu_open = Some("nr-dataset");
        t.menu_trigger.set(None);
        t.menu_typeahead.reset_scroll_anchor();
        cx.notify();
        t.dialog_scroll.bounds()
    });
    let trig = h.read(|t| {
        assert!(t.menu_scroll.max_offset().height > px(0.));
        t.menu_trigger.get().expect("trigger")
    });
    h.wheel(f32::from(trig.left()) + 24., f32::from(trig.bottom()) + 24., -80.);
    h.check(|t| {
        t.menu_open == Some("nr-dataset")
            && t.menu_scroll.offset().y < px(0.)
            && t.dialog_scroll.offset().y == px(0.)
    });
    wheel_many(&mut h, f32::from(dlg.left()) + 40., f32::from(dlg.top()) + 40., -120., 4);
    h.check(|t| {
        t.dialog_scroll.offset().y < px(-100.) && t.menu_open.is_none() && t.menu_trigger.get().is_none()
    });
    assert_reopen_reveals(&mut h, |t| t.menu_open == Some("nr-dataset"), |t| t.dialog_scroll.bounds());
    h.press("down");
    h.notify_settle(|t, _| t.dialog_scroll.set_offset(point(px(0.), -t.dialog_scroll.max_offset().height)));
    h.check_eq(|t| t.menu_open, None);

    let mut h = AppHarness::open_scaled(mock(), 960., 640., 1.5);
    let id = h.first_model();
    h.nav(Route::Model(id));
    let page = h.drive_settle(|t, w, cx| {
        assert!(t.page_scroll.max_offset().height > px(0.));
        w.focus(&t.fh("model-export", cx));
        t.export_open = true;
        t.menu_trigger.set(None);
        t.menu_typeahead.reset_scroll_anchor();
        cx.notify();
        t.page_scroll.bounds()
    });
    h.check(|t| t.export_open && t.menu_trigger.get().is_some());
    wheel_many(&mut h, f32::from(page.left()) + 120., f32::from(page.top()) + 300., -120., 3);
    h.check(|t| t.page_scroll.offset().y < px(-100.) && !t.export_open);
    assert_reopen_reveals(&mut h, |t| t.export_open, |t| t.page_scroll.bounds());
    h.mouse_down(f32::from(page.right()) - 4., f32::from(page.bottom()) - 40., 1);
    h.frame();
    h.app.run_until_idle();
    h.check(|t| !t.export_open);
}

#[test]
fn responsive_layout_failed_run_map_card_broken_labels_playground_toolbar_and_overview_footer() {
    // 1. Playtest r7: Failed-run Validation mAP card switch stays inside card at narrow & HiDPI viewports.
    for (width, height, s) in [(960., 640., 1.5), (1120., 800., 2.0)] {
        let mut h = AppHarness::open_scaled(mock(), width, height, s);
        let run_id = h.drive_settle(|t, w, cx| {
            let id = t
                .run_list()
                .iter()
                .find(|r| r.status == RunStatus::Failed)
                .unwrap_or(&t.run_list()[0])
                .id
                .clone();
            let r = t.run_item_mut(&id);
            (r.status, r.epoch, r.epochs) = (RunStatus::Failed, 4, 100);
            t.navigate(Route::Run(id.clone()), w, cx);
            id
        });
        h.notify_settle(|t, _| {
            if let Some(Load::Ready(rd)) = t.store.run_data.get(&run_id) {
                let (mut m, spe) = (rd.metrics.clone(), rd.spe);
                m.steps.retain(|st| st.epoch <= 4);
                m.epochs.retain(|ep| ep.epoch <= 4);
                m.epochs.iter_mut().for_each(|ep| {
                    (ep.val.map50_95, ep.val.map50) = (ep.val.map50_95.min(0.08), ep.val.map50.min(0.15))
                });
                t.store.run_data.insert(run_id.clone(), Load::Ready(RunData::new(m, spe)));
            }
            t.run_x_fit = Some(true);
        });
        assert!(h.is_mounted("run-x-fit"));
        let (bg_panel, bg_inset, tertiary) =
            h.drive(|_, _, cx| (theme(cx).bg_panel, theme(cx).bg_inset, theme(cx).text_tertiary));
        let scene = h.scene();
        let mut panels: Vec<_> = quads_in(scene, |q| {
            let (x0, y0, x1, y1) = rect_of(q.bounds);
            q.background == bg_panel.into() && (x1 - x0) / s >= 250. && (y1 - y0) / s >= 150.
        })
        .into_iter()
        .map(|q| {
            let (x0, y0, x1, y1) = rect_of(q.bounds);
            (x0 / s, y0 / s, x1 / s, y1 / s)
        })
        .collect();
        panels.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)));
        let (mc, lc) = panels
            .windows(2)
            .find_map(|p| ((p[0].1 - p[1].1).abs() <= 2. && p[0].2 < p[1].0).then_some((p[0], p[1])))
            .expect("side-by-side chart panels");
        let (htop, hbot, ftop) = (mc.1, mc.1 + 44., mc.3 - 28.);
        let segs = quads_in(scene, |q| {
            let (x0, y0, _, y1) = rect_of(q.bounds);
            let (x0, y0, hh) = (x0 / s, y0 / s, (y1 - y0) / s);
            q.background == bg_inset.into()
                && (htop..=hbot).contains(&y0)
                && (20. ..=34.).contains(&hh)
                && x0 >= mc.0
                && x0 < lc.0
        });
        assert!(segs.len() == 1 && sp(segs[0].bounds.right()) / s <= mc.2 - 8.);
        let mut footer_glyphs = 0usize;
        for g in sprites_in(scene, |g| g.kind == SpriteKind::Glyph) {
            let (gx0, gy, gx1, _) = rect_of(g.bounds);
            let (gx0, gy, gx1) = (gx0 / s, gy / s, gx1 / s);
            if (htop..=hbot).contains(&gy) {
                assert!(gx1 <= mc.2 || gx0 >= lc.0);
            }
            if g.color == tertiary && (ftop..=mc.3).contains(&gy) && gx0 >= mc.0 && gx1 <= mc.2 {
                footer_glyphs += 1;
            }
        }
        assert!(footer_glyphs >= 10, "footer_glyphs={footer_glyphs}");
    }

    // 2. Playtest r8: Dataset Statistics Broken labels tile fits at 1119/1120/960/780×620.
    for width in [1119.0_f32, 1120.0, 960.0, 780.0] {
        let mut h = AppHarness::open_at(width, 620.0);
        let ds_id = h.first_ds();
        h.nav(Route::Dataset(ds_id.clone()));
        h.notify_settle(|t, _| {
            if let Some(stats) = t.ds_mut(&ds_id).stats.as_mut() {
                stats.broken_labels = 3;
            }
            t.store.issues.insert(
                ds_id.clone(),
                Load::Ready(IssueCounts { error: 2, warning: 1, ..Default::default() }),
            );
            t.ds_tab = DsTab::Statistics;
        });
        assert!(h.is_mounted("ds-broken-tile"));
        let mut dividers = quads_in(h.scene(), |q| {
            let (x0, y0, x1, y1) = rect_of(q.bounds);
            x1 - x0 == 1. && y1 - y0 >= 60. && (100. ..=350.).contains(&y0)
        });
        dividers.sort_by(|a, b| sp(a.bounds.origin.x).total_cmp(&sp(b.bounds.origin.x)));
        assert_eq!(dividers.len(), 4);
        let (tile_left, strip_top, _, strip_bottom) = rect_of(dividers[3].bounds);
        let tile_sprites = sprites_in(h.scene(), |s| {
            let (x0, y0, _, y1) = rect_of(s.bounds);
            x0 >= tile_left && y0 >= strip_top && y1 <= strip_bottom
        });
        assert!(tile_sprites.iter().filter(|s| sp(s.bounds.origin.y) >= strip_top + 55.).count() >= 15);
        assert_sprites_unclipped(tile_sprites, None, &format!("broken labels tile {width}×620"));
    }

    // 3. Playtest r10: Playground toolbar zoom controls & Overview system footer wrapping.
    let check_bar = |h: &mut AppHarness, width: f32, height: f32, ctx: &str| {
        let b = h.read(|t| t.play_view.get().expect("stage canvas bounds painted"));
        let (left, right) = (f32::from(b.origin.x) - 16., f32::from(b.right()) + 16.);
        let (bar_top, bar_bot) = (f32::from(b.origin.y) - 58., f32::from(b.origin.y) - 16.);
        let sprites = sprites_in(h.scene(), |s| {
            let (x0, y0, _, y1) = rect_of(s.bounds);
            y0 >= bar_top && y1 <= bar_bot + 2. && x0 >= left - 2. && x0 <= right + 2.
        });
        assert!(!sprites.is_empty(), "{ctx} sprites at {width}×{height}");
        assert_sprites_unclipped(sprites, Some(right + 1.5), &format!("{ctx} {width}×{height}"));
        (right, bar_top)
    };
    for (width, height) in [(780.0_f32, 700.0_f32), (1120.0, 760.0), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(width, height);
        h.stage_play("m_44c0", "ds_3b91", "img_03417");
        assert!(
            h.is_mounted("play-zoom-out")
                && h.is_mounted("play-zoom-in")
                && h.read(|t| t.play_pred.ready().is_some())
        );
        let (stage_right, bar_top) = check_bar(&mut h, width, height, "playground toolbar");
        h.tap(stage_right - 26., bar_top + 20.);
        assert!(h.read(|t| t.play_zoom > 1.0) && h.is_mounted("play-fit"));
        h.tap(stage_right - 66., bar_top + 20.);
        h.check(|t| (t.play_zoom - 1.0).abs() < 1e-3);
    }
    let mut h = AppHarness::open_at(630.0, 700.0);
    h.stage_play("m_44c0", "ds_3b91", "img_03417");
    h.notify_frame(|t, _| t.play_pred = Load::Loading);
    check_bar(&mut h, 630., 700., "loading playground toolbar");

    for (width, height) in [(780.0_f32, 700.0_f32), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(width, height);
        h.settle();
        let tracks = quads_in(h.scene(), |q| {
            (sp(q.bounds.size.width) - 48.).abs() <= 1. && (sp(q.bounds.size.height) - 3.).abs() <= 1.
        });
        assert_eq!(tracks.len(), 3);
        let (min_y, max_y) = span(tracks.iter().map(|q| sp(q.bounds.origin.y)));
        assert!(if width <= 800. { max_y - min_y >= 14. } else { max_y - min_y <= 1.5 });
        let footer = sprites_in(h.scene(), |s| (min_y - 14. ..=max_y + 14.).contains(&sp(s.bounds.origin.y)));
        assert!(!footer.is_empty());
        assert_sprites_unclipped(footer, Some(width), &format!("system footer {width}×{height}"));
    }
}

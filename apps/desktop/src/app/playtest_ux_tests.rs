//! Regression tests for Desktop playtest UX fixes: detail headings, dialog slider/scrollbar drags,
//! palette scroll reset, cloud connect locking, lost banner layout, F6/PageDown/Tab/Esc/select flows.

use folo_ui::{Focusable, SpriteKind, point, px};

use super::test_helpers::{AppHarness, quads_in, sp, sprites_in};
use super::{FoloApp, Route, ServerMode};
use crate::api::{ApiError, BenchEntryStatus};
use crate::bench::BenchTab;
use crate::theme::{Mode, theme};

fn title_band_glyphs(h: &mut AppHarness, min_x: f32, max_x: f32) -> (usize, f32, f32) {
    let primary = h.drive(|_, _, cx| theme(cx).text_primary);
    let (mut count, mut lo, mut hi) = (0usize, f32::INFINITY, f32::NEG_INFINITY);
    for g in sprites_in(h.scene(), |g| {
        g.kind == SpriteKind::Glyph
            && g.color == primary
            && (48. ..=105.).contains(&sp(g.bounds.origin.y))
            && (min_x..=max_x).contains(&sp(g.bounds.origin.x))
    }) {
        count += 1;
        lo = lo.min(sp(g.bounds.origin.x));
        hi = hi.max(sp(g.bounds.right()));
    }
    (count, lo, hi)
}

fn open_new_run_on_runs() -> AppHarness {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        t.open_new_run(None, w, cx);
    });
    h.settle();
    h
}

fn enter_key(h: &mut AppHarness, key: &str) {
    h.focus_key(key);
    h.key_down("enter");
}

fn assert_pagedown_roundtrip(h: &mut AppHarness, key: &str, scroll: fn(&FoloApp) -> (f32, f32)) {
    h.focus(key);
    assert!(h.read(|t| scroll(t).0) > 40.);
    h.key_down("pagedown");
    assert!(h.read(|t| scroll(t).1) > 40.);
    h.key_down("pageup");
    assert_eq!(h.read(|t| scroll(t).1), 0.);
}

#[test]
fn detail_page_headings_paint_across_all_detail_routes() {
    for (w, ht, min_x, max_x) in [(1280., 800., 240., 760.), (960., 620., 64., 540.)] {
        let mut h = AppHarness::open_at(w, ht);
        let (ds, run, model) = (h.first_ds(), h.first_run(), h.first_model());
        let routes = [
            Route::Dataset(ds),
            Route::Run(run),
            Route::Model(model),
            Route::Bench("bn_3c90".into()),
            Route::BenchEntry("bn_3c90".into(), "be_3c01".into()),
        ];
        for route in routes {
            h.nav(route);
            let (count, lo, hi) = title_band_glyphs(&mut h, min_x, max_x);
            assert!(count >= 4 && hi - lo >= 30., "{w}x{ht}: {count} ({lo:.1}..{hi:.1})");
        }
    }

    let mut h = AppHarness::open_at(960., 620.);
    let mid = h.drive(|t, _, _| {
        let m = &mut t.store.models.ready_mut().unwrap()[0];
        m.name = "very-long-model-name-that-must-truncate-cleanly-on-a-960px-window-without-clipping-actions"
            .into();
        m.id.clone()
    });
    h.nav(Route::Model(mid));
    let (raised, accent) = h.drive(|_, _, cx| (theme(cx).bg_raised, theme(cx).accent_fill()));
    let actions = quads_in(h.scene(), |q| {
        (q.background.solid == raised || q.background.solid == accent)
            && (48. ..=105.).contains(&sp(q.bounds.origin.y))
            && sp(q.bounds.origin.x) >= 400.
            && sp(q.bounds.size.height) >= 24.
    });
    let left = actions.iter().map(|q| sp(q.bounds.origin.x)).fold(f32::INFINITY, f32::min);
    let right = actions.iter().map(|q| sp(q.bounds.right())).fold(f32::NEG_INFINITY, f32::max);
    assert!(left.is_finite() && right <= 960.);
    let (count, lo, hi) = title_band_glyphs(&mut h, 64., left);
    assert!((8..75).contains(&count) && hi - lo >= 80. && hi < left);
}

#[test]
fn new_run_dialog_slider_drags_across_and_outside_its_track() {
    let mut h = open_new_run_on_runs();
    h.notify(|t, _| {
        let max_y = t.dialog_scroll.max_offset().height;
        t.dialog_scroll.set_offset(point(px(0.), -max_y));
    });
    h.frame();

    let (b, before) =
        h.read(|t| (*t.slider_bounds.borrow().get("nr-epochs").unwrap(), t.new_run.as_ref().unwrap().epochs));
    let cy = f32::from(b.center().y);
    let (x0, x1, far) = (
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
    assert!(h.read(|t| t.new_run.as_ref().unwrap().epochs) > down + 100.);

    h.mouse_move(far, cy + 40., true);
    h.frame();
    assert_eq!(h.read(|t| t.new_run.as_ref().unwrap().epochs), 300.);

    h.mouse_up(far, cy + 40., 1);
    h.mouse_move(x0, cy, false);
    assert_eq!(h.read(|t| (t.new_run.as_ref().unwrap().epochs, t.drag.is_some())), (300., false));
}

#[test]
fn new_run_dialog_scrollbar_thumb_drags_inside_occluding_dialog() {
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
    assert!(h.read(|t| f32::from(-t.dialog_scroll.offset().y)) > 40.);
    h.mouse_up(tx + 30., ey, 1);
    assert!(h.read(|t| t.scroll_drag.is_none()));
}

#[test]
fn palette_query_edit_resets_scroll_to_top() {
    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.drive(|t, w, cx| t.open_palette(w, cx));
    h.settle();

    let pal = |t: &FoloApp| {
        let p = t.palette.as_ref().unwrap();
        (p.selected, f32::from(-p.scroll.offset().y), p.query.clone())
    };
    h.key_down("end");
    let (sel, y, _) = h.read(pal);
    assert!(sel > 0 && y > 20.);

    h.key_char("a", Some("a"));
    assert_eq!(h.read(pal), (0, 0., "a".into()));

    let target = h.update(|t, _, cx| {
        let p = t.palette.as_mut().unwrap();
        let ix = 25.min(p.scroll.children_count().saturating_sub(1));
        assert!(ix >= 20);
        p.scroll.scroll_to_item(ix);
        let input = p.input.clone();
        input.update(cx, |i, cx| i.set_text("", cx));
        ix
    });
    h.frame();
    assert_eq!(h.read(pal), (0, 0., String::new()));
    assert!(h.read(|t| {
        let p = t.palette.as_ref().unwrap();
        let off = p.scroll.bounds_for_item(target).is_some_and(|b| b.bottom() > p.scroll.bounds().bottom());
        p.scroll.children_count() > target && off
    }));
}

#[test]
fn cloud_connect_locks_provider_while_submitting_and_scopes_callback() {
    let mut h = AppHarness::open_at(960., 620.);
    h.nav(Route::Settings);
    h.drive(|t, w, cx| t.open_connect(w, cx));
    h.settle();
    assert!(h.read(|t| t.cloud.providers.ready().map_or(0, Vec::len)) >= 2);

    h.drive(|t, w, cx| {
        let f = t.cloud.connect.as_mut().unwrap();
        (f.provider, f.submitting) = (0, true);
        w.focus(&t.fh("cc-provider", cx));
        cx.notify();
    });
    h.frame();
    h.key_down("right");
    h.drive(|t, _, cx| {
        assert_eq!(t.cloud.connect.as_ref().unwrap().provider, 0);
        t.set_connect_provider(1, cx);
        assert_eq!(t.cloud.connect.as_ref().unwrap().provider, 0);
        t.cloud.connect.as_mut().unwrap().submitting = false;
    });

    h.update(|t, w, cx| {
        let first = t.cloud.connect.as_ref().unwrap().fields[0].clone();
        first.update(cx, |i, cx| i.set_text("rpa_bad_1234", cx));
        t.submit_connect(w, cx);
        assert!(t.cloud.connect.as_ref().unwrap().submitting);
        t.set_connect_provider(1, cx);
        assert_eq!(t.cloud.connect.as_ref().unwrap().provider, 0);
        t.cloud.connect.as_mut().unwrap().provider = 1;
    });
    h.app.run_until_idle();
    h.frame();
    assert!(h.read(|t| t.cloud.connect.as_ref().unwrap().error.is_none()));
}

#[test]
fn lost_banner_does_not_cover_or_intercept_overview_actions_at_960x620() {
    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.notify(|t, _| {
        t.store.note_reachability(Some(&ApiError::new("server_unreachable", "connection refused")));
        assert!(t.lost_banner_shown());
    });
    h.settle();

    let (warn, accent) = h.drive(|_, _, cx| (theme(cx).warning_muted, theme(cx).accent_solid));
    let scene = h.scene();
    let banner_bot = quads_in(scene, |q| {
        q.background == warn.into()
            && sp(q.bounds.size.width) > 400.
            && (24. ..=36.).contains(&sp(q.bounds.size.height))
    })
    .iter()
    .map(|q| sp(q.bounds.bottom()))
    .fold(f32::NEG_INFINITY, f32::max);
    let btn = quads_in(scene, |q| {
        q.background == accent.into()
            && sp(q.bounds.size.width) >= 60.
            && (24. ..=36.).contains(&sp(q.bounds.size.height))
            && sp(q.bounds.origin.y) < 140.
    })
    .into_iter()
    .last()
    .expect("New run button")
    .bounds;
    let (bx, by, bw, bh) = (sp(btn.origin.x), sp(btn.origin.y), sp(btn.size.width), sp(btn.size.height));
    assert!(banner_bot.is_finite() && banner_bot <= by + 0.5 && bh >= 24.);
    h.tap(bx + bw * 0.5, by + 4.);
    assert!(h.read(|t| t.new_run.is_some()));
}

#[test]
fn f6_closes_open_dropdown_menu_when_moving_focus_away() {
    let mut h = AppHarness::open_at(1280., 800.);
    h.nav(Route::Playground);
    h.focus("play-model");
    h.key_down("enter");
    assert_eq!(h.read(|t| t.menu_open), Some("play-model"));
    h.drive(|t, w, cx| t.cycle_region(true, w, cx));
    h.frame();
    assert!(h.read(|t| t.menu_open.is_none()) && h.is_focused("nav-Playground"));
}

#[test]
fn page_down_and_page_up_scroll_new_run_dialog_and_playground_side_rail() {
    let mut h = AppHarness::open_at(960., 620.);
    h.settle();

    h.drive(|t, w, cx| t.open_new_run(None, w, cx));
    h.settle();
    assert_pagedown_roundtrip(&mut h, "nr-dataset", |t| {
        (f32::from(t.dialog_scroll.max_offset().height), f32::from(-t.dialog_scroll.offset().y))
    });

    h.drive(|t, w, cx| {
        t.close_new_run(w, cx);
        t.play_model = Some("m_44c0".into());
        t.play_dataset_image("ds_3b91", "img_03417", cx);
        t.navigate(Route::Playground, w, cx);
    });
    h.settle();
    assert_pagedown_roundtrip(&mut h, "play-open", |t| {
        (f32::from(t.play_side_scroll.max_offset().height), f32::from(-t.play_side_scroll.offset().y))
    });

    h.focus("play-model");
    h.key_down("enter");
    assert_eq!(h.read(|t| t.menu_open), Some("play-model"));
    h.key_down("pagedown");
    assert_eq!(h.read(|t| f32::from(-t.play_side_scroll.offset().y)), 0.);

    h.drive(|t, w, cx| {
        t.menu_open = None;
        t.open_new_run(None, w, cx);
    });
    h.settle();
    h.focus("nr-dataset");
    h.key_down("enter");
    assert_eq!(h.read(|t| t.menu_open), Some("nr-dataset"));
    h.drive(|t, w, cx| t.submit_new_run(w, cx));
    h.settle();
    let max_page = h.read(|t| {
        assert!(matches!(t.route, Route::Run(_)) && t.menu_open.is_none());
        f32::from(t.page_scroll.max_offset().height)
    });
    if max_page > 40. {
        h.key_down("pagedown");
        assert!(h.read(|t| f32::from(-t.page_scroll.offset().y)) > 40.);
    }
}

#[test]
fn confirm_close_stacks_above_palette_and_traps_tab_across_stacked_overlays() {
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
    assert!(h.read(|t| t.confirm_close.is_none() && t.palette.is_some()));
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
        assert!(!s.name.read(cx).focus_handle(cx).is_focused(w));
        assert!(!s.images.read(cx).focus_handle(cx).is_focused(w));
    });
}

#[test]
fn bench_inline_delete_new_loop_and_entry_inspector_keyboard_focus_and_esc() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let bid = "bn_5e12";
    h.nav(Route::Bench(bid.into()));
    h.notify(|t, _| {
        if let Some(b) = t.bench.list.ready_mut().and_then(|l| l.iter_mut().find(|b| b.id == bid)) {
            b.active = false;
        }
    });
    h.frame();

    enter_key(&mut h, "bench-del");
    assert_eq!(h.read(|t| t.bench.confirm_delete.clone()), Some((bid.into(), None)));
    assert!(h.is_focused("bench-del-cancel"));
    h.key_down("escape");
    assert!(h.read(|t| t.bench.confirm_delete.is_none() && t.route == Route::Bench(bid.into())));
    assert!(h.is_focused("bench-del"));

    let done_id = h.read(|t| {
        let list = t.bench.entries.get(bid).and_then(|l| l.ready()).unwrap();
        list.iter().find(|e| e.status == BenchEntryStatus::Done).unwrap().id.clone()
    });
    let (del_k, keep_k) = (format!("bench-entry-{done_id}-del"), format!("bench-entry-{done_id}-keep"));
    enter_key(&mut h, &del_k);
    assert!(h.is_focused(&keep_k));
    h.key_down("enter");
    assert!(h.read(|t| t.bench.confirm_delete.is_none()) && h.is_focused(&del_k));

    h.notify(|t, _| {
        t.bench.confirm_delete = Some((bid.into(), Some(done_id.clone())));
        t.bench.tab = BenchTab::Loops;
    });
    h.settle();
    enter_key(&mut h, "bench-loop-new");
    assert!(h.read(|t| t.bench.new_loop.is_some()) && h.is_focused("bench-loop-teacher"));
    h.key_down("escape");
    assert!(h.read(|t| t.bench.confirm_delete.is_none() && t.bench.new_loop.is_none()));
    assert!(h.is_focused("bench-loop-new"));

    h.nav(Route::BenchEntry(bid.into(), done_id.clone()));
    let img = h.read(|t| {
        let p = t.bench.entry_images.get(&(bid.into(), done_id.clone())).and_then(|x| x.page.ready());
        p.unwrap().images[0].image.id.clone()
    });
    let tile_k = format!("eimg-open-{img}");
    enter_key(&mut h, &tile_k);
    assert!(h.read(|t| t.bench.selected_entry_image.is_some()));
    h.key_down("escape");
    assert!(h.read(|t| t.bench.selected_entry_image.is_none()
        && t.route == Route::BenchEntry(bid.into(), done_id.clone())));
    assert!(h.is_focused(&tile_k));
    h.notify(|t, _| {
        t.bench.selected_entry_image = Some((bid.into(), done_id.clone(), "missing-page2-img".into()));
    });
    h.key_down("escape");
    assert!(h.read(|t| t.bench.selected_entry_image.is_none() && t.route == Route::Bench(bid.into())));
}

#[test]
fn select_paging_clamped_highlight_and_export_menu_exclusivity() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.notify(|t, _| {
        let ds = t.store.dataset.get_mut("ds_8f2c").and_then(|l| l.ready_mut()).unwrap();
        ds.classes = (0..20).map(|i| format!("cls_{i:02}")).collect();
        t.ds_class = Some(("ds_8f2c".into(), 99));
    });
    enter_key(&mut h, "ds-class");
    assert_eq!(h.read(|t| (t.menu_open, t.menu_hl)), (Some("ds-class"), 0));
    h.key_down("pagedown");
    assert_eq!(h.read(|t| t.menu_hl), 8);
    h.key_down("pageup");
    assert_eq!(h.read(|t| t.menu_hl), 0);
    h.key_down("escape");

    let mid = h.first_model();
    h.nav(Route::Model(mid.clone()));
    h.notify(|t, _| {
        t.menu_open = Some("stale-select");
        t.exporting.insert((mid.clone(), "folo-f16"));
        t.exporting.insert((mid.clone(), "onnx"));
    });
    enter_key(&mut h, "model-export");
    assert_eq!(h.read(|t| (t.export_open, t.menu_open)), (true, None));
    h.key_down("enter");
    assert!(!h.read(|t| t.export_open));
}

#[path = "playtest_r7_tests.rs"]
mod playtest_r7_tests;

#[path = "sprint8_tests.rs"]
mod sprint8_tests;

#[path = "playtest_r8_tests.rs"]
mod playtest_r8_tests;

#[path = "playtest_r10_tests.rs"]
mod playtest_r10_tests;

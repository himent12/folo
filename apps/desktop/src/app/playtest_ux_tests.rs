//! Desktop playtest UX & layout regressions: detail headings, dialog slider/scrollbar drags,
//! palette scroll reset, cloud connect locking, lost banner, F6/PageDown/Tab/Esc/select/export
//! menu scroll dismissal, failed-run mAP card fit, broken-labels tile, Playground toolbar, and Overview footer.

use folo_ui::{Bounds, Focusable, Pixels, point, px};

use super::test_helpers::{
    AppHarness, api_err, assert_sprites_unclipped, glyphs_in, mock, px_rect, quad_rects, rect_of, sp, span,
    sprite_in_rect, sprites_in,
};
use super::{DsTab, FoloApp, Route, ServerMode};
use crate::api::{IssueCounts, RunStatus};
use crate::bench::BenchTab;
use crate::store::{Load, RunData};
use crate::theme::Mode;

fn title_band_glyphs(h: &mut AppHarness, min_x: f32, max_x: f32) -> (usize, f32, f32) {
    let primary = h.theme(|t| t.text_primary);
    let gs = glyphs_in(h.scene(), |g| {
        let (x, y, _, _) = rect_of(g.bounds);
        g.color == primary && (48. ..=105.).contains(&y) && (min_x..=max_x).contains(&x)
    });
    let (lo, _) = span(gs.iter().map(|g| sp(g.bounds.origin.x)));
    let (_, hi) = span(gs.iter().map(|g| sp(g.bounds.right())));
    (gs.len(), lo, hi)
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
        let (b, clip) = (t.menu_trigger.get().unwrap(), clip_of(t));
        assert!(is_open(t) && b.top() >= clip.top() && b.bottom() <= clip.bottom());
    });
}
fn open_anchored_menu(
    h: &mut AppHarness,
    key: &'static str,
    export: bool,
    clip_of: fn(&FoloApp) -> (Pixels, Bounds<Pixels>),
) -> Bounds<Pixels> {
    h.drive_settle(move |t, w, cx| {
        let (max_h, b) = clip_of(t);
        assert!(max_h > px(0.));
        w.focus(&t.fh(key, cx));
        if export {
            t.export_open = true;
        } else {
            t.menu_open = Some(key);
        }
        t.menu_trigger.set(None);
        t.menu_typeahead.reset_scroll_anchor();
        cx.notify();
        b
    })
}

#[test]
fn detail_headings_dialog_drags_palette_scroll_cloud_connect_and_lost_banner() {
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
            let (n, lo, hi) = title_band_glyphs(&mut h, min_x, max_x);
            assert!(n >= 4 && hi - lo >= 30., "{w}x{ht}: {n} ({lo:.1}..{hi:.1})");
        }
    }
    let mut h = AppHarness::open_at(960., 620.);
    let mid = h.act(|t, _| {
        let m = &mut t.model_list_mut()[0];
        m.name = "very-long-model-name-that-must-truncate-cleanly-on-a-960px-window-without-clipping-actions"
            .into();
        m.id.clone()
    });
    h.nav(Route::Model(mid));
    let (raised, accent) = h.theme(|t| (t.bg_raised, t.accent_fill()));
    let acts = quad_rects(h.scene(), |q, (x, y, _, b)| {
        (q.background.solid == raised || q.background.solid == accent)
            && (48. ..=105.).contains(&y)
            && x >= 400.
            && b - y >= 24.
    });
    let ((left, _), (_, right)) = (span(acts.iter().map(|r| r.0)), span(acts.iter().map(|r| r.2)));
    let (n, lo, hi) = title_band_glyphs(&mut h, 64., left);
    assert!(left.is_finite() && right <= 960. && (8..75).contains(&n) && hi - lo >= 80. && hi < left);

    let mut h = AppHarness::on(Route::Runs);
    h.open_new_run(None);
    h.mutate_frame(|t| t.dialog_scroll.set_offset(point(px(0.), -t.dialog_scroll.max_offset().height)));
    let (b, before) = h.read(|t| (*t.slider_bounds.borrow().get("nr-epochs").unwrap(), t.nr().epochs));
    let (l, _, r, _) = px_rect(b);
    let (cy, x0, x1, far) = (f32::from(b.center().y), l + (r - l) * 0.15, l + (r - l) * 0.75, r + 80.);
    h.mouse_down(x0, cy, 1);
    h.frame();
    let down = h.read(|t| t.nr().epochs);
    assert_ne!(down, before);
    h.mouse_move(x1, cy, true);
    h.frame();
    h.check(|t| t.nr().epochs > down + 100.);
    h.mouse_move(far, cy + 40., true);
    h.frame();
    h.check_eq(|t| t.nr().epochs, 300.);
    h.mouse_up(far, cy + 40., 1);
    h.mouse_move(x0, cy, false);
    h.check_eq(|t| (t.nr().epochs, t.drag.is_some()), (300., false));

    h.mutate_frame(|t| t.dialog_scroll.set_offset(point(px(0.), px(0.))));
    let (geo, right) = h.read(|t| {
        (crate::ui::ThumbGeo::of(&t.dialog_scroll).unwrap(), f32::from(t.dialog_scroll.bounds().right()))
    });
    let (tx, sy, ey) = (right - 6., f32::from(geo.y + geo.thumb * 0.5), f32::from(geo.top + geo.h) - 10.);
    h.drag((tx, sy), (tx + 30., ey));
    h.check(|t| t.dialog_scroll_y() > 40.);
    h.mouse_up(tx + 30., ey, 1);
    h.check(|t| t.scroll_drag.is_none());

    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.open_palette();
    let pal = |t: &FoloApp| (t.pal().selected, f32::from(-t.pal().scroll.offset().y), t.pal().query.clone());
    h.key_down("end");
    let (sel, y, _) = h.read(pal);
    assert!(sel > 0 && y > 20.);
    h.key_char("a", Some("a"));
    h.check_eq(pal, (0, 0., "a".into()));
    let target = h.upd_cx(|t, cx| {
        let ix = 25.min(t.pal().scroll.children_count().saturating_sub(1));
        assert!(ix >= 20);
        t.pal_mut().scroll.scroll_to_item(ix);
        let inp = t.pal().input.clone();
        t.set_text(&inp, "", cx);
        ix
    });
    h.frame();
    h.check_eq(pal, (0, 0., String::new()));
    h.check(|t| {
        let p = t.pal();
        p.scroll.children_count() > target
            && p.scroll.bounds_for_item(target).is_some_and(|b| b.bottom() > p.scroll.bounds().bottom())
    });

    let mut h = AppHarness::at_on(960., 620., Route::Settings);
    h.drive_settle(|t, w, cx| t.open_connect(w, cx));
    h.check(|t| t.cloud.providers.ready().map_or(0, Vec::len) >= 2);
    h.drive_frame(|t, w, cx| {
        let f = t.cloud.connect.as_mut().unwrap();
        (f.provider, f.submitting) = (0, true);
        w.focus(&t.fh("cc-provider", cx));
        cx.notify();
    });
    h.key_down("right");
    h.act(|t, cx| {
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
    h.mutate_settle(|t| {
        t.store.note_reachability(Some(&api_err("server_unreachable", "connection refused")));
        assert!(t.lost_banner_shown());
    });
    let (warn, accent) = h.theme(|t| (t.warning_muted, t.accent_solid));
    let sc = h.scene();
    let (_, banner_bot) = span(
        quad_rects(sc, |q, (x, y, r, b)| {
            q.background == warn.into() && r - x > 400. && (24. ..=36.).contains(&(b - y))
        })
        .into_iter()
        .map(|r| r.3),
    );
    let (bx, by, br, bb) = *quad_rects(sc, |q, (x, y, r, b)| {
        q.background == accent.into() && r - x >= 60. && (24. ..=36.).contains(&(b - y)) && y < 140.
    })
    .last()
    .expect("New run button");
    assert!(banner_bot.is_finite() && banner_bot <= by + 0.5 && bb - by >= 24.);
    h.tap((bx + br) * 0.5, by + 4.);
    h.check(|t| t.new_run.is_some());
}

#[test]
fn keyboard_f6_pagedown_tab_trap_bench_focus_and_select_export_menu_scroll_dismissal() {
    let mut h = AppHarness::at_on(1280., 800., Route::Playground);
    h.activate_enter("play-model");
    h.assert_menu(Some("play-model"));
    h.drive_frame(|t, w, cx| t.cycle_region(true, w, cx));
    h.assert_menu(None);
    h.assert_focused("nav-Playground");

    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    h.open_new_run(None);
    assert_pagedown_roundtrip(&mut h, "nr-dataset", |t| {
        (f32::from(t.dialog_scroll.max_offset().height), t.dialog_scroll_y())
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
    h.assert_menu(Some("play-model"));
    h.key_down("pagedown");
    h.check_eq(|t| f32::from(-t.play_side_scroll.offset().y), 0.);
    h.drive_settle(|t, w, cx| {
        t.menu_open = None;
        t.open_new_run(None, w, cx);
    });
    h.activate_enter("nr-dataset");
    h.assert_menu(Some("nr-dataset"));
    h.submit_new_run();
    if h.read(|t| {
        assert!(matches!(t.route, Route::Run(_)) && t.menu_open.is_none());
        t.page_max_y()
    }) > 40.
    {
        h.key_down("pagedown");
        h.check(|t| t.page_scroll_y() > 40.);
    }

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let check_trap = |h: &mut AppHarness, open_under: bool| {
        h.drive_frame(move |t, w, cx| {
            if open_under {
                t.open_palette(w, cx);
            } else {
                t.server_mode = ServerMode::Local;
                t.open_synth(w, cx);
            }
            t.confirm_close = Some(vec!["shapes-live".into()]);
            t.focus_key("close-cancel", w, cx);
            cx.notify();
        });
        for _ in 0..8 {
            h.key_down("tab");
            h.drive(move |t, w, cx| {
                if open_under {
                    assert!(!t.pal().input.read(cx).focus_handle(cx).is_focused(w));
                    assert!(
                        ["close-cancel", "close-confirm", "dialog-close"]
                            .iter()
                            .any(|k| t.fh(*k, cx).is_focused(w))
                    );
                } else {
                    let s = t.synth.as_ref().unwrap();
                    assert!(
                        !s.name.read(cx).focus_handle(cx).is_focused(w)
                            && !s.images.read(cx).focus_handle(cx).is_focused(w)
                    );
                }
            });
        }
        h.key_down("escape");
        h.check(|t| {
            t.confirm_close.is_none() && if open_under { t.palette.is_some() } else { t.synth.is_some() }
        });
        h.key_down("escape");
    };
    check_trap(&mut h, true);
    check_trap(&mut h, false);

    let bid = "bn_5e12";
    h.nav(Route::Bench(bid.into()));
    h.mutate_frame(|t| {
        if let Some(b) = t.bench.list.ready_mut().and_then(|l| l.iter_mut().find(|b| b.id == bid)) {
            b.active = false;
        }
    });
    h.activate_enter("bench-del");
    h.check_eq(|t| t.bench.confirm_delete.clone(), Some((bid.into(), None)));
    h.assert_focused("bench-del-cancel");
    h.key_down("escape");
    h.check(|t| t.bench.confirm_delete.is_none() && t.route == Route::Bench(bid.into()));
    h.assert_focused("bench-del");

    let done_id = h.read(|t| t.bench_done_entry(bid));
    let (del_k, keep_k) = (format!("bench-entry-{done_id}-del"), format!("bench-entry-{done_id}-keep"));
    h.activate_enter(&del_k);
    h.assert_focused(&keep_k);
    h.key_down("enter");
    h.check(|t| t.bench.confirm_delete.is_none());
    h.assert_focused(&del_k);

    h.mutate_settle(|t| {
        (t.bench.confirm_delete, t.bench.tab) = (Some((bid.into(), Some(done_id.clone()))), BenchTab::Loops)
    });
    h.activate_enter("bench-loop-new");
    h.check(|t| t.bench.new_loop.is_some());
    h.assert_focused("bench-loop-teacher");
    h.key_down("escape");
    h.check(|t| t.bench.confirm_delete.is_none() && t.bench.new_loop.is_none());
    h.assert_focused("bench-loop-new");

    h.nav(Route::BenchEntry(bid.into(), done_id.clone()));
    let img = h.read(|t| {
        t.bench.entry_images[&(bid.into(), done_id.clone())].page.ready().unwrap().images[0].image.id.clone()
    });
    let tile_k = format!("eimg-open-{img}");
    h.activate_enter(&tile_k);
    h.check(|t| t.bench.selected_entry_image.is_some());
    h.key_down("escape");
    h.check(|t| {
        t.bench.selected_entry_image.is_none() && t.route == Route::BenchEntry(bid.into(), done_id.clone())
    });
    h.assert_focused(&tile_k);
    h.mutate(|t| {
        t.bench.selected_entry_image = Some((bid.into(), done_id.clone(), "missing-page2-img".into()))
    });
    h.key_down("escape");
    h.check(|t| t.bench.selected_entry_image.is_none() && t.route == Route::Bench(bid.into()));

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.mutate(|t| {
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
    h.mutate(|t| {
        t.menu_open = Some("stale-select");
        t.exporting.extend([(mid.clone(), "folo-f16"), (mid.clone(), "onnx")]);
    });
    h.activate_enter("model-export");
    h.check_eq(|t| (t.export_open, t.menu_open), (true, None));
    h.key_down("enter");
    h.check(|t| !t.export_open);

    let mut h = AppHarness::open_scaled(mock(), 960., 640., 1.5);
    h.drive_settle(|t, w, cx| {
        if let Load::Ready(list) = &mut t.store.datasets
            && let Some(tpl) = list.first().cloned()
        {
            list.extend((0..14).map(|i| {
                let mut e = tpl.clone();
                (e.id, e.name) = (format!("ds_extra_{i}"), format!("Extra dataset {i:02}"));
                e
            }));
        }
        t.open_new_run(None, w, cx);
    });
    let dlg = open_anchored_menu(&mut h, "nr-dataset", false, |t| {
        (t.dialog_scroll.max_offset().height, t.dialog_scroll.bounds())
    });
    let trig = h.read(|t| {
        assert!(t.menu_scroll.max_offset().height > px(0.));
        t.menu_trigger.get().unwrap()
    });
    h.wheel(f32::from(trig.left()) + 24., f32::from(trig.bottom()) + 24., -80.);
    h.check(|t| {
        t.menu_open == Some("nr-dataset") && t.menu_scroll.offset().y < px(0.) && t.dialog_scroll_y() == 0.
    });
    h.wheel_n(f32::from(dlg.left()) + 40., f32::from(dlg.top()) + 40., -120., 4);
    h.check(|t| t.dialog_scroll_y() > 100. && t.menu_open.is_none() && t.menu_trigger.get().is_none());
    assert_reopen_reveals(&mut h, |t| t.menu_open == Some("nr-dataset"), |t| t.dialog_scroll.bounds());
    h.press("down");
    h.mutate_settle(|t| t.dialog_scroll.set_offset(point(px(0.), -t.dialog_scroll.max_offset().height)));
    h.assert_menu(None);

    let mut h = AppHarness::open_scaled(mock(), 960., 640., 1.5);
    let id = h.first_model();
    h.nav(Route::Model(id));
    let page = open_anchored_menu(&mut h, "model-export", true, |t| {
        (t.page_scroll.max_offset().height, t.page_scroll.bounds())
    });
    h.check(|t| t.export_open && t.menu_trigger.get().is_some());
    h.wheel_n(f32::from(page.left()) + 120., f32::from(page.top()) + 300., -120., 3);
    h.check(|t| t.page_scroll_y() > 100. && !t.export_open);
    assert_reopen_reveals(&mut h, |t| t.export_open, |t| t.page_scroll.bounds());
    h.mouse_down(f32::from(page.right()) - 4., f32::from(page.bottom()) - 40., 1);
    h.frame();
    h.app.run_until_idle();
    h.check(|t| !t.export_open);
}

#[test]
fn responsive_layout_failed_run_map_card_broken_labels_playground_toolbar_and_overview_footer() {
    for (w, ht, s) in [(960., 640., 1.5), (1120., 800., 2.0)] {
        let mut h = AppHarness::open_scaled(mock(), w, ht, s);
        let rid = h.drive_settle(|t, win, cx| {
            let id = t
                .run_list()
                .iter()
                .find(|r| r.status == RunStatus::Failed)
                .unwrap_or(&t.run_list()[0])
                .id
                .clone();
            let r = t.run_item_mut(&id);
            (r.status, r.epoch, r.epochs) = (RunStatus::Failed, 4, 100);
            t.navigate(Route::Run(id.clone()), win, cx);
            id
        });
        h.mutate_settle(|t| {
            if let Some(Load::Ready(rd)) = t.store.run_data.get(&rid) {
                let (mut m, spe) = (rd.metrics.clone(), rd.spe);
                m.steps.retain(|st| st.epoch <= 4);
                m.epochs.retain(|ep| ep.epoch <= 4);
                m.epochs.iter_mut().for_each(|ep| {
                    (ep.val.map50_95, ep.val.map50) = (ep.val.map50_95.min(0.08), ep.val.map50.min(0.15))
                });
                t.store.run_data.insert(rid.clone(), Load::Ready(RunData::new(m, spe)));
            }
            t.run_x_fit = Some(true);
        });
        h.assert_mounted(&["run-x-fit"]);
        let (bg_panel, bg_inset, tertiary) = h.theme(|t| (t.bg_panel, t.bg_inset, t.text_tertiary));
        let sc = h.scene();
        let mut panels: Vec<_> = quad_rects(sc, |q, (x0, y0, x1, y1)| {
            q.background == bg_panel.into() && (x1 - x0) / s >= 250. && (y1 - y0) / s >= 150.
        })
        .into_iter()
        .map(|(x0, y0, x1, y1)| (x0 / s, y0 / s, x1 / s, y1 / s))
        .collect();
        panels.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)));
        let (mc, lc) = panels
            .windows(2)
            .find_map(|p| ((p[0].1 - p[1].1).abs() <= 2. && p[0].2 < p[1].0).then_some((p[0], p[1])))
            .unwrap();
        let (htop, hbot, ftop) = (mc.1, mc.1 + 44., mc.3 - 28.);
        let segs = quad_rects(sc, |q, (x0, y0, _, y1)| {
            q.background == bg_inset.into()
                && (htop..=hbot).contains(&(y0 / s))
                && (20. ..=34.).contains(&((y1 - y0) / s))
                && x0 / s >= mc.0
                && x0 / s < lc.0
        });
        assert!(segs.len() == 1 && segs[0].2 / s <= mc.2 - 8.);
        let mut footer_glyphs = 0usize;
        for g in glyphs_in(sc, |_| true) {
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

    for w in [1119.0_f32, 1120.0, 960.0, 780.0] {
        let mut h = AppHarness::open_at(w, 620.0);
        let ds_id = h.first_ds();
        h.nav(Route::Dataset(ds_id.clone()));
        h.mutate_settle(|t| {
            if let Some(st) = t.ds_mut(&ds_id).stats.as_mut() {
                st.broken_labels = 3;
            }
            t.store.issues.insert(
                ds_id.clone(),
                Load::Ready(IssueCounts { error: 2, warning: 1, ..Default::default() }),
            );
            t.ds_tab = DsTab::Statistics;
        });
        h.assert_mounted(&["ds-broken-tile"]);
        let mut divs = quad_rects(h.scene(), |_, (x0, y0, x1, y1)| {
            x1 - x0 == 1. && y1 - y0 >= 60. && (100. ..=350.).contains(&y0)
        });
        divs.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(divs.len(), 4);
        let (tl, st, _, sb) = divs[3];
        let tile = sprite_in_rect(h.scene(), |_, (x0, y0, _, y1)| x0 >= tl && y0 >= st && y1 <= sb);
        assert!(tile.iter().filter(|s| sp(s.bounds.origin.y) >= st + 55.).count() >= 15);
        assert_sprites_unclipped(tile, None, &format!("broken labels tile {w}×620"));
    }

    let check_bar = |h: &mut AppHarness, w: f32, ht: f32, ctx: &str| {
        let (l, t, r, _) = px_rect(h.read(|t| t.play_view.get().expect("stage canvas bounds")));
        let (left, right, top, bot) = (l - 16., r + 16., t - 58., t - 16.);
        let sp_ = sprite_in_rect(h.scene(), |_, (x0, y0, _, y1)| {
            y0 >= top && y1 <= bot + 2. && (left - 2. ..=right + 2.).contains(&x0)
        });
        assert!(!sp_.is_empty(), "{ctx} sprites at {w}×{ht}");
        assert_sprites_unclipped(sp_, Some(right + 1.5), &format!("{ctx} {w}×{ht}"));
        (right, top)
    };
    for (w, ht) in [(780.0_f32, 700.0_f32), (1120.0, 760.0), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(w, ht);
        h.stage_play("m_44c0", "ds_3b91", "img_03417");
        h.assert_mounted(&["play-zoom-out", "play-zoom-in"]);
        h.check(|t| t.play_ready());
        let (right, top) = check_bar(&mut h, w, ht, "playground toolbar");
        h.tap(right - 26., top + 20.);
        h.check(|t| t.play_zoom > 1.0);
        h.assert_mounted(&["play-fit"]);
        h.tap(right - 66., top + 20.);
        h.check(|t| (t.play_zoom - 1.0).abs() < 1e-3);
    }
    let mut h = AppHarness::open_at(630.0, 700.0);
    h.stage_play("m_44c0", "ds_3b91", "img_03417");
    h.mutate_frame(|t| t.play_pred = Load::Loading);
    check_bar(&mut h, 630., 700., "loading playground toolbar");

    for (w, ht) in [(780.0_f32, 700.0_f32), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(w, ht);
        h.settle();
        let tracks = quad_rects(h.scene(), |_, (x0, y0, x1, y1)| {
            (x1 - x0 - 48.).abs() <= 1. && (y1 - y0 - 3.).abs() <= 1.
        });
        assert_eq!(tracks.len(), 3);
        let (min_y, max_y) = span(tracks.iter().map(|r| r.1));
        assert!(if w <= 800. { max_y - min_y >= 14. } else { max_y - min_y <= 1.5 });
        let footer = sprites_in(h.scene(), |s| (min_y - 14. ..=max_y + 14.).contains(&sp(s.bounds.origin.y)));
        assert!(!footer.is_empty());
        assert_sprites_unclipped(footer, Some(w), &format!("system footer {w}×{ht}"));
    }
}

#[test]
fn overview_live_range_resets_the_cursor_and_leaves_run_charts_independent() {
    let mut h = AppHarness::open_keys(1120., 800., Mode::Dark);
    h.settle();
    h.assert_keys(&["ov-x-fit", "ov-chart"]);
    assert!(h.read(|t| t.run_x_fit.is_none()));
    h.focus("ov-x-fit");
    h.mutate_settle(|t| t.chart_hover = Some(0.75));
    h.press("end");
    assert_eq!(h.read(|t| (t.run_x_fit, t.chart_hover)), (Some(false), None));
    h.press("home");
    assert_eq!(h.read(|t| t.run_x_fit), Some(true));
    h.activate_settle("ov-dash");
    assert!(h.read(|t| matches!(t.route, Route::Run(_)) && t.run_x_fit.is_none()));
}

#[test]
fn overview_links_to_active_jobs_and_stops_refreshing_when_the_screen_changes() {
    use crate::api::LabelJobStatus;
    use crate::bench::BenchTab;

    let mut h = AppHarness::open_keys(1440., 940., Mode::Dark);
    h.settle();
    h.mutate_settle(|t| t.label_job_mut("lb_4f10").status = LabelJobStatus::Running);
    h.assert_keys(&["ov-work-Labeling-lb_4f10", "ov-work-Benchmark-bn_3c90", "ov-work-Loop-bl_3c10"]);
    h.mutate_settle(|t| {
        t.store.datasets = Load::Ready(Vec::new());
        t.store.runs = Load::Ready(Vec::new());
        t.store.models = Load::Ready(Vec::new());
    });
    h.assert_keys(&["ov-work-Labeling-lb_4f10", "ov-work-Loop-bl_3c10"]);
    h.activate_settle("ov-work-Loop-bl_3c10");
    h.check(|t| t.route == Route::Bench("bn_3c90".into()) && t.bench.tab == BenchTab::Loops);
    let seq = h.read(|t| t.label.jobs_seq);
    h.act_settle(|t, cx| t.ensure_overview_work(true, cx));
    assert_eq!(h.read(|t| t.label.jobs_seq), seq);
    h.nav(Route::Overview);
    h.activate_settle("ov-work-Labeling-lb_4f10");
    h.check(|t| t.route == Route::LabelJob("lb_4f10".into()));
}

#[test]
fn an_intervening_job_edit_does_not_permanently_pause_overview_refreshes() {
    let mut h = AppHarness::open();
    h.settle();
    h.act_settle(|t, cx| {
        t.refresh_label_jobs(cx);
        assert_eq!(t.label.jobs_refreshing, Some(t.label.jobs_seq));
        t.label.jobs_seq += 1;
    });
    let seq = h.read(|t| t.label.jobs_seq);
    h.check(|t| t.label.jobs_refreshing.is_none());
    h.act_settle(|t, cx| t.ensure_overview_work(true, cx));
    h.check(|t| t.label.jobs_seq == seq + 1 && t.label.jobs_refreshing.is_none());
}

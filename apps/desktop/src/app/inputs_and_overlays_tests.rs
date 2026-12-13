//! Overlay press/double-click/scrim guards, inspector hover & stuck-drag release, select repick
//! & scroll, text input selection/IME/RTL, modified arrow guards, and narrow chart clamping.

use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use folo_ui::{
    AppContext, Bounds, Entity, EntityInputHandler, Focusable, IntoElement, KeyDownEvent, Keystroke,
    MouseButton, MouseExitEvent, ParentElement, PlatformInput, Styled, WindowControlArea, div, point, px,
    size,
};

use super::test_helpers::{AppHarness, open_view, px_rect, quad_rects, quads_in, rect_of, sp, sprites_in};
use super::{Drag, FoloApp, Route, ServerMode};
use crate::bench::BenchTab;
use crate::theme::{Mode, Theme, alpha, theme};

const BACKDROP: (f32, f32) = (1200., 700.);
const SYNTH_BTN: (f32, f32) = (1050., 84.);
const TB: f32 = super::titlebar::TITLEBAR;

#[test]
fn overlay_press_double_click_confirmation_breadcrumb_and_scrim_guards() {
    let datasets = || {
        let mut h = AppHarness::open();
        h.drive_frame(|t, w, cx| {
            t.server_mode = ServerMode::Local;
            t.navigate(Route::Datasets, w, cx);
        });
        h
    };
    let synth_open = |h: &mut AppHarness| h.read(|t| t.synth.is_some());
    let caption = |h: &mut AppHarness, x: f32| {
        h.mouse_move(x, TB / 2., false);
        h.drive(|_, w, _| w.hit_test_window_control())
    };

    let mut h = datasets();
    for (pt, n, open) in [
        (SYNTH_BTN, 1, true),
        (SYNTH_BTN, 2, true),
        (SYNTH_BTN, 3, true),
        (BACKDROP, 1, false),
        (SYNTH_BTN, 1, true),
        (SYNTH_BTN, 2, true),
    ] {
        h.click_n(pt.0, pt.1, n);
        assert_eq!(synth_open(&mut h), open);
    }

    let mut h = datasets();
    h.open_synth();
    for (n, open) in [(1, false), (2, false), (1, true)] {
        h.click_n(SYNTH_BTN.0, SYNTH_BTN.1, n);
        assert_eq!(synth_open(&mut h), open);
    }

    for key in ["enter", "space"] {
        let mut h = datasets();
        h.click_n(BACKDROP.0, BACKDROP.1, 1);
        h.focus("ds-synth");
        h.press(key);
        assert!(synth_open(&mut h));
        h.click_n(BACKDROP.0, BACKDROP.1, 2);
        assert!(!synth_open(&mut h));
    }

    let mut h = datasets();
    h.open_synth();
    h.mouse_down(640., 400., 1);
    h.frame();
    assert!(synth_open(&mut h));
    h.dismiss();
    assert!(!synth_open(&mut h));
    h.mouse_up(640., 400., 1);
    h.frame();
    h.click_n(SYNTH_BTN.0, SYNTH_BTN.1, 2);
    assert!(synth_open(&mut h));

    let mut h = datasets();
    h.focus("ds-synth");
    h.open_synth();
    for n in [1, 2] {
        h.mouse_down(BACKDROP.0, BACKDROP.1, n);
        h.mouse_up(BACKDROP.0, BACKDROP.1, n);
        assert!(!synth_open(&mut h));
        h.assert_focused("ds-synth");
    }

    let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Runs);
    h.click_n(BACKDROP.0, BACKDROP.1, 1);
    h.press("ctrl-k");
    h.check(|t| t.palette.is_some());
    h.click_n(BACKDROP.0, BACKDROP.1, 2);
    h.check(|t| t.palette.is_none());

    let mut h = AppHarness::open();
    h.drive_frame(|t, w, cx| t.navigate(Route::Run("run_52e8".into()), w, cx));
    let raised = h.theme(|t| t.bg_raised);
    let del = quad_rects(h.scene(), |q, (x, y, _, b)| {
        q.background.solid == raised
            && (40. ..=140.).contains(&y)
            && x >= 240.
            && (24. ..=36.).contains(&(b - y))
    })
    .into_iter()
    .min_by(|a, b| (a.1.round() as i32).cmp(&(b.1.round() as i32)).then_with(|| a.0.total_cmp(&b.0)))
    .map(|(x, y, r, b)| ((x + r) * 0.5, (y + b) * 0.5))
    .expect("Delete button painted");
    h.click_n(del.0, del.1, 1);
    h.check(|t| t.confirm_delete.is_some());
    let (_, _, br, bb) = px_rect(h.read(|t| t.dialog_scroll.bounds()));
    let confirm = (br - 28., bb + 22.);
    h.click_n(confirm.0, confirm.1, 2);
    h.check(|t| t.confirm_delete.is_some() && t.has_run("run_52e8"));
    h.click_n(confirm.0, confirm.1, 1);
    h.check(|t| t.confirm_delete.is_none() && !t.has_run("run_52e8"));

    let mut h = AppHarness::open();
    let page = Route::Dataset("ds_3b91".into());
    let to_page = |h: &mut AppHarness| {
        let p = page.clone();
        h.drive_settle(move |t, w, cx| {
            t.server_mode = ServerMode::Local;
            t.navigate(p, w, cx);
        });
    };
    to_page(&mut h);
    let from = crate::theme::size::SIDEBAR as i32 + 2;
    let band = (from..1280)
        .step_by(2)
        .find(|&x| caption(&mut h, x as f32) == Some(WindowControlArea::Drag))
        .unwrap();
    let crumb = ((band..1280).step_by(2).find(|&x| caption(&mut h, x as f32).is_none()).unwrap() + 4) as f32;
    h.act(|t, _| t.kb = true);
    h.click_n(crumb, TB / 2., 1);
    h.check_eq(|t| (t.route.clone(), t.kb), (Route::Datasets, false));
    to_page(&mut h);
    h.open_synth();
    h.click_n(crumb, TB + 12., 1);
    assert!(!synth_open(&mut h));
    h.click_n(crumb, TB / 2., 2);
    h.assert_route(page);

    let mut h = AppHarness::open_at(960., 620.);
    h.settle();
    let before = h.drive_frame(|t, w, cx| {
        let body = Some("Live metrics stream into the dashboard.".into());
        t.toast(crate::ui::Tone::Accent, "Started shapes-s-1", body, cx);
        t.open_new_run(None, w, cx);
        t.run_list().len()
    });
    h.check(|t| t.new_run.is_some() && !t.toasts.is_empty());
    h.click_n(680., 564., 1);
    h.app.run_until_idle();
    h.frame();
    h.check(|t| t.new_run.is_none() && t.run_list().len() == before + 1);

    let mut h = AppHarness::open();
    h.open_new_run(None);
    h.mutate_frame(|t| t.menu_open = Some("nr-dataset"));
    h.click_n(BACKDROP.0, BACKDROP.1, 1);
    h.frame();
    h.check(|t| t.menu_open.is_none() && t.new_run.is_some());
    h.click_n(BACKDROP.0, BACKDROP.1, 1);
    h.frame();
    h.check(|t| t.new_run.is_none());

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.drive_settle(|t, w, cx| {
        (t.menu_open, t.export_open) = (Some("play-model"), true);
        t.open_inspector("ds_8f2c".into(), 0, w, cx);
    });
    let (mx, my) = h.act_frame(|t, cx| {
        assert!(t.menu_open.is_none() && !t.export_open);
        let i = t.insp_mut();
        (i.zoom, i.pan, i.focused_box) = (4.0, (0., 0.), None);
        cx.notify();
        let inner = t.insp_view.get().unwrap();
        (f32::from(inner.left()) - 10., f32::from(inner.center().y))
    });
    h.click_n(mx, my, 1);
    h.frame();
    h.check(|t| t.insp().focused_box.is_none() && t.insp().zoom == 4.0 && t.insp().pan == (0., 0.));
}

#[test]
fn inspector_hover_stuck_drag_release_select_menus_and_modified_arrows() {
    let mut h = AppHarness::on(Route::Dataset("ds_8f2c".into()));
    h.open_inspector("ds_8f2c", 0);
    let (stage, cx_, cy_) = h.read(|t| {
        let b = t.insp_view.get().expect("inspector stage painted");
        let m = t.filtered_image("ds_8f2c", 0).unwrap();
        let bx = &m.boxes[0];
        let r = crate::viz::image_rect(
            b,
            m.width as f32,
            m.height as f32,
            crate::viz::Fit::Contain,
            1.,
            (0., 0.),
        );
        let cx = f32::from(r.left() + r.size.width * ((bx.x1 + bx.x2) * 0.5 / m.width as f32));
        let cy = f32::from(r.top() + r.size.height * ((bx.y1 + bx.y2) * 0.5 / m.height as f32));
        (b, cx, cy)
    });
    h.hover(cx_, cy_);
    h.check(|t| t.insp().hover_box.is_some() && t.insp().hover_from_stage);
    h.hover(f32::from(stage.left()) + 10., 32.);
    h.check(|t| t.insp().hover_box.is_none() && !t.insp().hover_from_stage);

    h.key_down("=");
    let insp_state = |t: &FoloApp| (t.insp().zoom, t.insp().pan, t.insp().index);
    assert!(h.read(insp_state).0 > 1.0);
    h.check_keys_noop(&["ctrl-0", "alt-left", "ctrl--"], insp_state);

    let (mx, my) = (f32::from(stage.center().x), f32::from(stage.center().y));
    h.drag((mx, my), (mx + 20., my + 10.));
    let panned = h.read(|t| {
        assert!(t.insp().drag_from.is_some());
        t.insp().pan
    });
    h.hover(mx + 80., my + 40.);
    h.check(|t| t.insp().drag_from.is_none() && t.insp().pan == panned);

    h.act(|t, _| {
        t.drag = Some(Drag { id: "play-conf" });
        t.slider_bounds
            .borrow_mut()
            .insert("play-conf", Bounds::new(point(px(10.), px(10.)), size(px(0.), px(16.))));
    });
    h.mouse_move(50., 18., true);
    h.frame();
    h.check(|t| t.play_conf.is_finite());
    h.hover(60., 18.);
    h.check(|t| t.drag.is_none());

    h.close_inspector();
    h.nav(Route::Playground);
    let b = h.read(|t| *t.slider_bounds.borrow().get("play-iou").unwrap());
    let (l, _, r, _) = px_rect(b);
    let (x0, x1, y) = (l + (r - l) * 0.3, l + (r - l) * 0.8, f32::from(b.center().y));
    h.mouse_down(x0, y, 1);
    h.frame();
    let seq = h.read(|t| {
        assert_eq!(t.drag.as_ref().map(|d| d.id), Some("play-iou"));
        t.play_pred_seq
    });
    let exit = MouseExitEvent {
        position: point(px(x0), px(y)),
        pressed_button: Some(MouseButton::Left),
        ..Default::default()
    };
    h.app.simulate_input(h.window.into(), PlatformInput::MouseExited(exit));
    h.app.set_window_hovered(h.window.into(), false);
    h.frame();
    h.check_eq(|t| (t.drag.as_ref().map(|d| d.id), t.play_pred_seq), (Some("play-iou"), seq));
    h.app.set_window_hovered(h.window.into(), true);
    let before = h.read(|t| t.play_iou);
    h.mouse_move(x1, y, true);
    h.frame();
    h.check(|t| t.play_iou > before && t.drag.as_ref().map(|d| d.id) == Some("play-iou"));

    let mut h = AppHarness::open();
    h.open_new_run(Some("ds_8f2c"));
    let at = h.act_frame(|t, _| {
        t.ds_item_mut("ds_8f2c").splits.train = 0;
        assert!(t.dataset_blocked().is_some());
        t.ds_list().iter().position(|d| d.id == "ds_8f2c").unwrap()
    });
    h.click_option("nr-dataset", at);
    h.check(|t| t.nr().dataset == "ds_8f2c" && t.dataset_blocked().is_none());

    let mut h = AppHarness::open();
    h.drive_frame(|t, w, cx| {
        t.navigate(Route::Bench("bn_5e12".into()), w, cx);
        t.ensure_bench("bn_5e12", cx);
        t.ensure_agents(cx);
    });
    let first = h.act_frame(|t, cx| {
        t.bench.tab = BenchTab::Loops;
        t.open_new_loop(cx);
        let b = t.bench.list.ready().unwrap().iter().find(|b| b.id == "bn_5e12").unwrap().clone();
        t.bench_teachers(&b)[0].id.clone()
    });
    for via_keys in [false, true] {
        h.mutate_frame(|t| t.bench.new_loop.as_mut().unwrap().teacher = None);
        if via_keys {
            h.focus("bench-loop-teacher");
            h.press_all(&["enter", "home", "enter"]);
        } else {
            h.click_option("bench-loop-teacher", 0);
        }
        h.check_eq(|t| t.bench.new_loop.as_ref().unwrap().teacher.clone(), Some(first.clone()));
    }

    let mut h = AppHarness::open();
    let (hard, shapes) = (Route::Dataset("ds_3b91".into()), Route::Dataset("ds_8f2c".into()));
    let filter = |h: &mut AppHarness| {
        h.read(|t| match &t.route {
            Route::Dataset(open) => t.ds_class.as_ref().filter(|(of, _)| of == open).map(|(_, c)| *c),
            _ => None,
        })
    };
    h.nav(hard);
    h.click_option("ds-class", 5);
    assert_eq!(filter(&mut h), Some(4));
    h.nav(shapes.clone());
    assert_eq!(filter(&mut h), None);
    h.check(|t| {
        !t.imgs("ds_8f2c").is_empty() && t.filtered_indices("ds_8f2c").len() == t.imgs("ds_8f2c").len()
    });
    h.click_option("ds-class", 2);
    assert_eq!(filter(&mut h), Some(1));
    h.nav(Route::Datasets);
    h.nav(shapes);
    assert_eq!(filter(&mut h), Some(1));
    for via_keys in [false, true] {
        h.mutate_frame(|t| t.ds_class = Some(("ds_8f2c".into(), 4)));
        if via_keys {
            h.focus("ds-class");
            h.press_all(&["enter", "home", "enter"]);
        } else {
            h.click_option("ds-class", 0);
        }
        assert_eq!(filter(&mut h), None);
    }

    h.drive_frame(|t, w, cx| {
        t.ds_mut("ds_8f2c").classes = (0..25).map(|i| format!("cls_{i:02}")).collect();
        t.ds_class = Some(("ds_8f2c".into(), 20));
        w.focus(&t.fh("ds-class", cx));
        cx.notify();
    });
    h.press("enter");
    h.check(|t| {
        t.menu_open == Some("ds-class") && t.menu_hl == 21 && f32::from(t.menu_scroll.offset().y) < 0.
    });

    let mut h = AppHarness::on(Route::Bench("bn_3c90".into()));
    h.focus("bench-tab-0");
    h.settle();
    h.check_keys_noop(&["ctrl-right"], |t| t.bench.tab);
    h.check(|t| t.bench.tab == BenchTab::Leaderboard);

    let rid = h.first_run();
    h.nav(Route::Run(rid));
    h.focus("run-loss-smooth");
    h.settle();
    h.check_keys_noop(&["ctrl-right", "ctrl-end"], |t| t.run_chart_opts.loss_smooth);
    h.focus("run-charts");
    h.settle();
    h.check_keys_noop(&["ctrl-left", "ctrl-right"], |t| t.chart_hover);
    h.check(|t| t.chart_hover.is_none());

    let ds = h.first_ds();
    h.nav(Route::Dataset(ds));
    h.activate_settle("ds-class");
    h.assert_menu(Some("ds-class"));
    h.check_keys_noop(&["ctrl-down", "ctrl-end"], |t| (t.menu_open, t.menu_hl));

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
    let (mut narrow, w) = open_view(140., 280., false, false, |_, _| ChartClampView);
    narrow.frame(w.into());
    let sc = narrow.scene(w.into());
    let mono = sprites_in(sc, |_| true);
    let chips = quad_rects(sc, |_, (_, y, _, b)| b - y == 16. && y < 160.);
    assert!(mono.iter().any(|s| sp(s.bounds.origin.y) < 160.) && chips.len() == 1);
    assert!(chips[0].0 >= -1. && chips[0].2 <= 141.);
    assert!(mono.iter().all(|s| {
        let (x0, _, x1, _) = rect_of(s.bounds);
        x0 >= -1. && x1 <= 141.
    }));
}

#[test]
#[allow(clippy::reversed_empty_ranges)]
fn text_input_selection_pointer_ime_sanitization_double_click_and_rtl_highlight() {
    let pal = |text: &str| {
        let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
        let text = text.to_string();
        h.drive_frame(move |t, w, cx| {
            t.open_palette(w, cx);
            t.set_text(&t.pal().input, text, cx);
        });
        h.press("end");
        h
    };
    let field = |h: &mut AppHarness| -> (String, Range<usize>) {
        h.act(|t, cx| {
            let i = t.pal().input.read(cx);
            (i.text().to_string(), i.selection())
        })
    };

    for (init, steps) in [
        (
            "shapes hard",
            &[
                (&["shift-home"][..], "shapes hard", 0..11),
                (&["home", "shift-end"], "shapes hard", 0..11),
                (&["backspace"], "", 0..0),
            ][..],
        ),
        (
            "shapes hard run",
            &[
                (&["ctrl-shift-left"], "shapes hard run", 12..15),
                (&["ctrl-shift-left"], "shapes hard run", 7..15),
                (&["home", "ctrl-shift-right"], "shapes hard run", 0..6),
            ],
        ),
        (
            "shapes hard",
            &[(&["home", "ctrl-delete"], " hard", 0..0), (&["end", "ctrl-delete"], " hard", 5..5)],
        ),
    ] {
        let mut h = pal(init);
        for (keys, want_t, want_s) in steps {
            h.press_all(keys);
            assert_eq!(field(&mut h), ((*want_t).into(), want_s.clone()));
        }
    }

    let mut h = pal("");
    h.drive(|t, w, cx| {
        let inp = t.pal().input.clone();
        let b = inp.read(cx).last_bounds().unwrap();
        let mid = point(b.left() + px(24.), b.top() + b.size.height * 0.5);
        assert_eq!(inp.update(cx, |i, cx| i.character_index_for_point(mid, w, cx)), Some(0));
    });

    let mut h = pal("abcdefghijklmnopqrstuvwxyz_0123456789_abcdefghijklmnopqrstuvwxyz_0123456789_end");
    let (left, y) = h.drive(|t, w, cx| {
        let inp = t.pal().input.clone();
        let b = inp.read(cx).last_bounds().unwrap();
        let y = b.top() + b.size.height * 0.5;
        let i0 = inp.update(cx, |i, cx| i.character_index_for_point(point(b.left() + px(4.), y), w, cx));
        let i1 = inp.update(cx, |i, cx| i.character_index_for_point(point(b.left() + px(80.), y), w, cx));
        assert!(i1.unwrap() > i0.unwrap());
        (f32::from(b.left()), f32::from(y))
    });
    h.drag((left + 80., y), (left + 20., y));
    let dragged = field(&mut h).1;
    assert!(!dragged.is_empty());
    h.hover(left + 140., y);
    assert_eq!(field(&mut h).1, dragged);

    let mut h = pal("hello world");
    h.press_all(&["shift-left", "shift-left"]);
    assert_eq!(field(&mut h).1, 9..11);
    h.drive_frame(|t, w, cx| {
        t.pal()
            .input
            .clone()
            .update(cx, |i, cx| i.replace_and_mark_text_in_range(None, "XY", Some(0..1), w, cx));
    });
    assert_eq!(field(&mut h), ("hello worXY".into(), 9..10));
    h.press("shift-right");
    assert_eq!(field(&mut h).1, 9..11);

    let mut h = pal("abcdef");
    h.drive(|t, w, cx| {
        let inp = t.pal().input.clone();
        let mut actual = None;
        let got = inp.update(cx, |i, cx| i.text_for_range(4..1, &mut actual, w, cx));
        assert_eq!((got.as_deref(), actual), (Some("bcd"), Some(1..4)));
        inp.update(cx, |i, cx| i.replace_text_in_range(Some(4..1), "X\r\nY\u{0}", w, cx));
        assert_eq!(inp.read(cx).text().as_ref(), "aX Yef");
        inp.update(cx, |i, cx| i.replace_and_mark_text_in_range(Some(4..2), "PQ\n", Some(3..1), w, cx));
        assert_eq!((inp.read(cx).text().as_ref(), inp.read(cx).selection()), ("aXPQ ef", 3..5));
        inp.update(cx, |i, cx| {
            i.set_text("", cx);
            i.replace_and_mark_text_in_range(None, "A\r\nBC", Some(3..3), w, cx);
        });
        assert_eq!((inp.read(cx).text().as_ref(), inp.read(cx).selection()), ("A BC", 2..2));
    });

    let mut h = pal("abc");
    let changes = Rc::new(Cell::new(0usize));
    let sub_c = changes.clone();
    h.act(move |t, cx| {
        let i = t.pal().input.clone();
        t._subs.push(cx.subscribe(&i, move |_, _, _, _| sub_c.set(sub_c.get() + 1)));
    });
    for (mv, del) in [("home", "backspace"), ("end", "delete")] {
        h.press_all(&[mv, del]);
        assert_eq!(changes.get(), 0);
    }
    let (left, y) = h.act(|t, cx| {
        let b = t.pal().input.read(cx).last_bounds().unwrap();
        (f32::from(b.left()), f32::from(b.top() + b.size.height * 0.5))
    });
    h.mouse_down(left + 16., y, 2);
    h.frame();
    assert_eq!(field(&mut h).1, 0..3);
    h.mouse_move(left + 22., y, true);
    h.frame();
    assert_eq!(field(&mut h).1, 0..3);

    struct RtlInputView(Entity<crate::input::TextInput>);
    impl folo_ui::Render for RtlInputView {
        fn render(&mut self, _: &mut folo_ui::Window, cx: &mut folo_ui::Context<Self>) -> impl IntoElement {
            div().size_full().bg(theme(cx).bg_panel).p(px(8.)).child(self.0.clone())
        }
    }
    let (mut app, win) = open_view(240., 60., true, false, |_, cx| {
        RtlInputView(cx.new(|cx| crate::input::TextInput::new("", cx)))
    });
    let inp = app.update(|cx| win.update(cx, |v, _, _| v.0.clone()).unwrap());
    app.update(|cx| {
        inp.update(cx, |i, cx| i.set_text("שלום", cx));
        cx.update_window(win.into(), |_, w, cx| w.focus(&inp.read(cx).focus_handle(cx))).unwrap();
    });
    app.frame(win.into());
    let send = |app: &mut folo_ui::HeadlessApp, spec: &str| {
        app.simulate_input(
            win.into(),
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: Keystroke::parse(spec).unwrap(),
                is_held: false,
            }),
        );
        app.frame(win.into());
    };
    ["home", "shift-right", "shift-right"].iter().for_each(|s| send(&mut app, s));
    let accent_sel = alpha(Theme::new(Mode::Dark).accent_fill(), 0.28);
    let sel = quads_in(app.scene(win.into()), |q| q.background.solid == accent_sel);
    assert!(sel.len() == 1 && sp(sel[0].bounds.size.width) > 0.);

    app.update(|cx| inp.update(cx, |i, cx| i.set_text("hello שלום", cx)));
    app.frame(win.into());
    send(&mut app, "ctrl-a");
    let sc = app.scene(win.into());
    let right_g = sprites_in(sc, |_| true).iter().map(|s| sp(s.bounds.right())).fold(0.0_f32, f32::max);
    let right_s = quads_in(sc, |q| q.background.solid == accent_sel)
        .iter()
        .map(|q| sp(q.bounds.right()))
        .fold(0.0_f32, f32::max);
    assert!(right_s + 2. >= right_g, "sel={right_s} glyph={right_g}");
}

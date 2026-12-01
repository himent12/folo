//! Presses on an overlay that a click opened (#350), double-click suppression across backdrop /
//! confirmation / breadcrumb, inspector hover & drag cleanup, toast z-order, and scrim clicks.

use folo_ui::{Bounds, MouseButton, MouseExitEvent, PlatformInput, WindowControlArea, point, px, size};

use super::test_helpers::{AppHarness, quads_in, sp};
use super::{Drag, Route, ServerMode};
use crate::theme::{Mode, theme};

const BACKDROP: (f32, f32) = (1200., 700.);
const SYNTH_BUTTON: (f32, f32) = (1050., 73.);

fn datasets() -> AppHarness {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.server_mode = ServerMode::Local;
        t.navigate(Route::Datasets, w, cx);
    });
    h.frame();
    h
}

fn synth_open(h: &mut AppHarness) -> bool {
    h.read(|t| t.synth.is_some())
}

fn caption_at(h: &mut AppHarness, x: f32) -> Option<WindowControlArea> {
    h.mouse_move(x, super::titlebar::TITLEBAR / 2., false);
    h.drive(|_, w, _| w.hit_test_window_control())
}

#[test]
fn synth_dialog_click_and_key_press_guards() {
    // 1. Double/triple click opening a dialog leaves it open; fresh backdrop click dismisses; reopen guards too.
    let mut h = datasets();
    for (pt, count, open) in [
        (SYNTH_BUTTON, 1, true),
        (SYNTH_BUTTON, 2, true),
        (SYNTH_BUTTON, 3, true),
        (BACKDROP, 1, false),
        (SYNTH_BUTTON, 1, true),
        (SYNTH_BUTTON, 2, true),
    ] {
        h.click_n(pt.0, pt.1, count);
        assert_eq!(synth_open(&mut h), open);
    }

    // 2. Second press of double-click closing a dialog does not reach Generate synthetic underneath.
    let mut h = datasets();
    h.drive(|t, w, cx| t.open_synth(w, cx));
    h.frame();
    for (count, open) in [(1, false), (2, false), (1, true)] {
        h.click_n(SYNTH_BUTTON.0, SYNTH_BUTTON.1, count);
        assert_eq!(synth_open(&mut h), open);
    }

    // 3. Dialog opened by Enter or Space accepts the 2nd press of an earlier click on backdrop.
    for key in ["enter", "space"] {
        let mut h = datasets();
        h.click_n(BACKDROP.0, BACKDROP.1, 1);
        h.focus("ds-synth");
        h.press(key);
        assert!(synth_open(&mut h));
        h.click_n(BACKDROP.0, BACKDROP.1, 2);
        assert!(!synth_open(&mut h));
    }

    // 4. Dialog closed by key while mouse held leaves next press to page.
    let mut h = datasets();
    h.drive(|t, w, cx| t.open_synth(w, cx));
    h.frame();
    h.mouse_down(640., 400., 1);
    h.frame();
    assert!(synth_open(&mut h));
    h.drive(|t, w, cx| t.dismiss(w, cx));
    assert!(!synth_open(&mut h));
    h.mouse_up(640., 400., 1);
    h.frame();
    h.click_n(SYNTH_BUTTON.0, SYNTH_BUTTON.1, 2);
    assert!(synth_open(&mut h));

    // 5. Two presses before a frame do not close dialog twice or steal restored focus.
    let mut h = datasets();
    h.focus("ds-synth");
    h.drive(|t, w, cx| t.open_synth(w, cx));
    h.frame();
    for count in [1, 2] {
        h.mouse_down(BACKDROP.0, BACKDROP.1, count);
        h.mouse_up(BACKDROP.0, BACKDROP.1, count);
        assert!(!synth_open(&mut h) && h.is_focused("ds-synth"));
    }
}

#[test]
fn palette_confirmation_and_breadcrumb_press_guards() {
    // 1. Palette opened by Ctrl+K accepts next press of earlier click.
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::Runs);
    h.click_n(BACKDROP.0, BACKDROP.1, 1);
    h.press("ctrl-k");
    assert!(h.read(|t| t.palette.is_some()));
    h.click_n(BACKDROP.0, BACKDROP.1, 2);
    assert!(h.read(|t| t.palette.is_none()));

    // 2. Double-click opening Delete confirmation cannot confirm it; fresh click confirms.
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.navigate(Route::Run("run_52e8".into()), w, cx));
    h.frame();
    let raised = h.drive(|_, _, cx| theme(cx).bg_raised);
    let del = quads_in(h.scene(), |q| {
        q.background.solid == raised
            && (40. ..=140.).contains(&sp(q.bounds.origin.y))
            && sp(q.bounds.origin.x) >= 240.
            && (24. ..=36.).contains(&sp(q.bounds.size.height))
    })
    .into_iter()
    .min_by(|a, b| {
        (sp(a.bounds.origin.y).round() as i32)
            .cmp(&(sp(b.bounds.origin.y).round() as i32))
            .then_with(|| sp(a.bounds.origin.x).total_cmp(&sp(b.bounds.origin.x)))
    })
    .map(|q| (sp(q.bounds.center().x), sp(q.bounds.center().y)))
    .expect("Delete button painted");
    h.click_n(del.0, del.1, 1);
    assert!(h.read(|t| t.confirm_delete.is_some()));
    let body = h.read(|t| t.dialog_scroll.bounds());
    let confirm = (f32::from(body.right()) - 28., f32::from(body.bottom()) + 22.);
    h.click_n(confirm.0, confirm.1, 2);
    assert!(h.read(|t| t.confirm_delete.is_some() && t.store.run("run_52e8").is_some()));
    h.click_n(confirm.0, confirm.1, 1);
    assert!(h.read(|t| t.confirm_delete.is_none() && t.store.run("run_52e8").is_none()));

    // 3. Breadcrumb press leaves kb mode; double-click closing dialog does not reach breadcrumb.
    let mut h = AppHarness::open();
    let page = Route::Dataset("ds_3b91".into());
    let to_page = |h: &mut AppHarness| {
        let p = page.clone();
        h.drive(move |t, w, cx| {
            t.server_mode = ServerMode::Local;
            t.navigate(p, w, cx);
        });
        h.settle();
    };
    to_page(&mut h);
    let from = crate::theme::size::SIDEBAR as i32 + 2;
    let band = (from..1280)
        .step_by(2)
        .find(|&x| caption_at(&mut h, x as f32) == Some(WindowControlArea::Drag))
        .unwrap();
    let crumb =
        ((band..1280).step_by(2).find(|&x| caption_at(&mut h, x as f32).is_none()).unwrap() + 4) as f32;
    h.drive(|t, _, _| t.kb = true);
    h.click_n(crumb, super::titlebar::TITLEBAR / 2., 1);
    assert_eq!(h.read(|t| (t.route.clone(), t.kb)), (Route::Datasets, false));
    to_page(&mut h);
    h.drive(|t, w, cx| t.open_synth(w, cx));
    h.frame();
    h.click_n(crumb, super::titlebar::TITLEBAR + 12., 1);
    assert!(!synth_open(&mut h));
    h.click_n(crumb, super::titlebar::TITLEBAR / 2., 2);
    assert_eq!(h.read(|t| t.route.clone()), page);
}

#[test]
fn inspector_hover_cleanup_modified_shortcuts_and_stuck_drag_release() {
    let mut h = AppHarness::open();
    h.nav(Route::Dataset("ds_8f2c".into()));
    h.drive(|t, w, cx| t.open_inspector("ds_8f2c".into(), 0, w, cx));
    h.settle();

    let (stage, cx_, cy_) = h.read(|t| {
        let b = t.insp_view.get().expect("inspector stage painted");
        let meta = t.filtered_image("ds_8f2c", 0).unwrap();
        let bx = &meta.boxes[0];
        let rect = crate::viz::image_rect(
            b,
            meta.width as f32,
            meta.height as f32,
            crate::viz::Fit::Contain,
            1.,
            (0., 0.),
        );
        (
            b,
            f32::from(rect.left() + rect.size.width * ((bx.x1 + bx.x2) * 0.5 / meta.width as f32)),
            f32::from(rect.top() + rect.size.height * ((bx.y1 + bx.y2) * 0.5 / meta.height as f32)),
        )
    });

    h.mouse_move(cx_, cy_, false);
    h.frame();
    assert!(h.read(|t| t.inspector.as_ref().is_some_and(|i| i.hover_box.is_some() && i.hover_from_stage)));
    h.mouse_move(f32::from(stage.left()) + 10., 32., false);
    h.frame();
    assert!(h.read(|t| t.inspector.as_ref().is_some_and(|i| i.hover_box.is_none() && !i.hover_from_stage)));

    h.key_down("=");
    let zoomed = h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(i.zoom > 1.0);
        (i.zoom, i.pan, i.index)
    });
    for key in ["ctrl-0", "alt-left", "ctrl--"] {
        h.key_down(key);
    }
    assert_eq!(
        h.read(|t| {
            let i = t.inspector.as_ref().unwrap();
            (i.zoom, i.pan, i.index)
        }),
        zoomed
    );

    let (mx, my) = (f32::from(stage.center().x), f32::from(stage.center().y));
    h.mouse_down(mx, my, 1);
    h.frame();
    h.mouse_move(mx + 20., my + 10., true);
    h.frame();
    let panned = h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(i.drag_from.is_some());
        i.pan
    });
    h.mouse_move(mx + 80., my + 40., false);
    h.frame();
    assert!(h.read(|t| t.inspector.as_ref().is_some_and(|i| i.drag_from.is_none() && i.pan == panned)));

    h.drive(|t, _, _| {
        t.drag = Some(Drag { id: "play-conf" });
        t.slider_bounds
            .borrow_mut()
            .insert("play-conf", Bounds::new(point(px(10.), px(10.)), size(px(0.), px(16.))));
    });
    h.mouse_move(50., 18., true);
    h.frame();
    assert!(h.read(|t| t.play_conf.is_finite()));
    h.mouse_move(60., 18., false);
    h.frame();
    assert!(h.read(|t| t.drag.is_none()));

    h.drive(|t, w, cx| {
        t.close_inspector(w, cx);
        t.navigate(Route::Playground, w, cx);
    });
    h.settle();
    let b = h.read(|t| *t.slider_bounds.borrow().get("play-iou").unwrap());
    let (x0, x1, y) = (
        f32::from(b.left() + b.size.width * 0.3),
        f32::from(b.left() + b.size.width * 0.8),
        f32::from(b.center().y),
    );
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
    assert_eq!(h.read(|t| (t.drag.as_ref().map(|d| d.id), t.play_pred_seq)), (Some("play-iou"), seq));

    h.app.set_window_hovered(h.window.into(), true);
    let before = h.read(|t| t.play_iou);
    h.mouse_move(x1, y, true);
    h.frame();
    assert!(h.read(|t| t.play_iou > before && t.drag.as_ref().map(|d| d.id) == Some("play-iou")));
}

#[test]
fn toast_z_order_scrim_dropdown_dismiss_and_zoomed_inspector_margin() {
    let mut h = AppHarness::open();
    h.app.resize_window(h.window.into(), size(px(960.), px(620.)));
    h.settle();
    let before = h.drive(|t, w, cx| {
        t.toast(
            crate::ui::Tone::Accent,
            "Started shapes-s-1",
            Some("Live metrics stream into the dashboard.".into()),
            cx,
        );
        t.open_new_run(None, w, cx);
        t.store.runs.ready().unwrap().len()
    });
    h.frame();
    assert!(h.read(|t| t.new_run.is_some() && !t.toasts.is_empty()));
    h.click_n(680., 564., 1);
    h.app.run_until_idle();
    h.frame();
    assert!(h.read(|t| t.new_run.is_none() && t.store.runs.ready().unwrap().len() == before + 1));

    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.menu_open = Some("nr-dataset");
        cx.notify();
    });
    h.frame();
    h.click_n(BACKDROP.0, BACKDROP.1, 1);
    h.frame();
    assert!(h.read(|t| t.menu_open.is_none() && t.new_run.is_some()));
    h.click_n(BACKDROP.0, BACKDROP.1, 1);
    h.frame();
    assert!(h.read(|t| t.new_run.is_none()));

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.drive(|t, w, cx| {
        (t.menu_open, t.export_open) = (Some("play-model"), true);
        t.open_inspector("ds_8f2c".into(), 0, w, cx);
    });
    h.settle();
    let (mx, my) = h.drive(|t, _, cx| {
        assert!(t.menu_open.is_none() && !t.export_open);
        let i = t.inspector.as_mut().unwrap();
        (i.zoom, i.pan, i.focused_box) = (4.0, (0., 0.), None);
        cx.notify();
        let inner = t.insp_view.get().unwrap();
        (f32::from(inner.left()) - 10., f32::from(inner.center().y))
    });
    h.frame();
    h.click_n(mx, my, 1);
    h.frame();
    assert!(h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        i.focused_box.is_none() && i.zoom == 4.0 && i.pan == (0., 0.)
    }));
}

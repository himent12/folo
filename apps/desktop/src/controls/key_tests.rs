//! Keyboard activation, modal focus trap, tabs, select dismiss, and tiny-chart hover tests.

use folo_ui::{HeadlessApp, KeyDownEvent, KeyUpEvent, Keystroke, PlatformInput, WindowHandle};

use crate::app::tests::{drive, open};
use crate::app::{FoloApp, Route};

fn press(app: &mut HeadlessApp, window: WindowHandle<FoloApp>, key: &str) {
    let keystroke = Keystroke::parse(key).unwrap();
    for ev in [
        PlatformInput::KeyDown(KeyDownEvent { keystroke: keystroke.clone(), is_held: false }),
        PlatformInput::KeyUp(KeyUpEvent { keystroke }),
    ] {
        app.simulate_input(window.into(), ev);
        app.run_until_idle();
        app.frame(window.into());
    }
}

fn open_keyed() -> (HeadlessApp, WindowHandle<FoloApp>) {
    let (mut app, window) = open();
    app.update(|cx| (crate::app::bind_keys(cx), crate::input::bind_keys(cx)));
    (app, window)
}

fn nav(app: &mut HeadlessApp, window: WindowHandle<FoloApp>, route: Route) {
    drive(app, window, |this, w, cx| this.navigate(route, w, cx));
    app.frame(window.into());
}

fn focus_and_frame(app: &mut HeadlessApp, window: WindowHandle<FoloApp>, key: &'static str) {
    drive(app, window, |this, w, cx| w.focus(&this.fh(key, cx)));
    app.frame(window.into());
}

fn new_bench_open() -> (HeadlessApp, WindowHandle<FoloApp>) {
    let (mut app, window) = open_keyed();
    nav(&mut app, window, Route::Benches);
    drive(&mut app, window, |this, w, cx| this.open_new_bench(w, cx));
    app.frame(window.into());
    (app, window)
}

#[test]
fn benchmark_dialogs_respect_escape_enter_and_palette_isolation() {
    let (mut app, window) = new_bench_open();
    press(&mut app, window, "escape");
    drive(&mut app, window, |this, w, cx| {
        assert!(
            this.bench.new_bench.is_none()
                && this.route == Route::Benches
                && this.fh("bench-new", cx).is_focused(w)
        );
    });

    let (mut app, window) = new_bench_open();
    let blocked = "typed under the palette";
    drive(&mut app, window, |this, w, cx| {
        this.bench.new_bench.as_ref().unwrap().name.update(cx, |i, cx| i.set_text(blocked.to_string(), cx));
        this.open_palette(w, cx);
    });
    app.frame(window.into());
    assert!(drive(&mut app, window, |this, _, _| this.palette.is_some()));
    press(&mut app, window, "ctrl-enter");
    let api = drive(&mut app, window, |this, _, _| this.store.api.clone());
    assert_eq!(api.benches().unwrap().into_iter().filter(|b| b.name == blocked).count(), 0);

    for key in ["enter", "ctrl-enter"] {
        let (mut app, window) = new_bench_open();
        let name = format!("made with {key}");
        drive(&mut app, window, |this, _, cx| {
            this.bench.new_bench.as_ref().unwrap().name.update(cx, |i, cx| i.set_text(name.clone(), cx));
        });
        app.frame(window.into());
        press(&mut app, window, key);
        let api = drive(&mut app, window, |this, _, _| {
            assert!(this.bench.new_bench.is_none(), "{key}");
            this.store.api.clone()
        });
        assert_eq!(api.benches().unwrap().into_iter().filter(|b| b.name == name).count(), 1, "{key}");
    }

    let (mut app, window) = open_keyed();
    nav(&mut app, window, Route::Bench("bn_7a04".into()));
    let plan = |api: &std::sync::Arc<dyn crate::api::Backend>| {
        format!("{:?}", api.benches().unwrap().into_iter().find(|b| b.id == "bn_7a04").unwrap().plan)
    };
    let (api0, shown) = drive(&mut app, window, |this, w, cx| {
        this.bench.tab = crate::bench::BenchTab::Plan;
        this.open_design("bn_7a04", w, cx);
        let req = crate::api::DesignBench {
            agent: crate::api::LabelAgentId::Claude,
            model: None,
            effort: None,
            note: String::new(),
        };
        let mut proposal = this.store.api.design_bench("bn_7a04", &req).unwrap();
        proposal.plan.rationale = Some("the proposal on screen".into());
        this.bench.design.as_mut().unwrap().proposal = Some(proposal.clone());
        (this.store.api.clone(), proposal)
    });
    let before = plan(&api0);
    app.frame(window.into());
    assert!(drive(&mut app, window, |this, _, _| !this.bench_agents().is_empty()));
    press(&mut app, window, "ctrl-enter");
    let api = drive(&mut app, window, |this, _, _| {
        let f = this.bench.design.as_ref().expect("the proposal stays on screen");
        assert!(!f.asking && !f.applying && f.error.is_none() && f.proposal.as_ref() == Some(&shown));
        this.store.api.clone()
    });
    assert_eq!(plan(&api), before);

    let bench = Route::Bench("bn_5e12".into());
    nav(&mut app, window, bench.clone());
    drive(&mut app, window, |this, _, cx| {
        this.bench.tab = crate::bench::BenchTab::Loops;
        this.open_new_loop(cx);
        this.bench.confirm_delete = Some(("bn_5e12".into(), None));
    });
    app.frame(window.into());
    press(&mut app, window, "escape");
    drive(&mut app, window, |this, _, _| {
        assert!(this.bench.confirm_delete.is_none() && this.bench.new_loop.is_some() && this.route == bench)
    });
    press(&mut app, window, "escape");
    drive(&mut app, window, |this, _, _| assert!(this.bench.new_loop.is_none() && this.route == bench));
    press(&mut app, window, "escape");
    assert_eq!(drive(&mut app, window, |this, _, _| this.route.clone()), Route::Benches);
}

#[test]
fn buttons_selects_tabs_sliders_and_modal_focus_trap() {
    let (mut app, window) = open_keyed();
    drive(&mut app, window, |this, w, cx| {
        (this.navigate(Route::Playground, w, cx), this.pick_play_model("m_44c0".into(), cx))
    });
    app.frame(window.into());

    focus_and_frame(&mut app, window, "play-model");
    press(&mut app, window, "enter");
    assert_eq!(drive(&mut app, window, |this, _, _| this.menu_open), Some("play-model"));
    let before = drive(&mut app, window, |this, _, _| this.play_model.clone());
    press(&mut app, window, "down");
    press(&mut app, window, "enter");
    drive(&mut app, window, |this, _, _| assert!(this.menu_open.is_none() && this.play_model != before));
    press(&mut app, window, "space");
    assert_eq!(drive(&mut app, window, |this, _, _| this.menu_open), Some("play-model"));
    press(&mut app, window, "escape");
    assert!(drive(&mut app, window, |this, _, _| this.menu_open.is_none()));

    focus_and_frame(&mut app, window, "play-picker-toggle");
    let picker_before = drive(&mut app, window, |this, _, _| this.play_picker_open);
    press(&mut app, window, "enter");
    assert_eq!(drive(&mut app, window, |this, _, _| this.play_picker_open), !picker_before);

    let (mut app, window) = open_keyed();
    nav(&mut app, window, Route::Playground);
    focus_and_frame(&mut app, window, "play-picker-toggle");
    let picker_before = drive(&mut app, window, |this, _, _| this.play_picker_open);
    press(&mut app, window, "alt-enter");
    assert_eq!(drive(&mut app, window, |this, _, _| this.play_picker_open), picker_before);

    focus_and_frame(&mut app, window, "play-conf");
    let conf_before = drive(&mut app, window, |this, _, _| this.play_conf);
    press(&mut app, window, "ctrl-right");
    press(&mut app, window, "alt-up");
    assert_eq!(drive(&mut app, window, |this, _, _| this.play_conf), conf_before);
    press(&mut app, window, "alt-left");
    drive(&mut app, window, |this, _, _| {
        assert_eq!((this.play_conf, this.route.clone()), (conf_before, Route::Overview))
    });

    let (mut app, window) = open_keyed();
    nav(&mut app, window, Route::Playground);
    focus_and_frame(&mut app, window, "play-model");
    for dismiss_key in ["escape", "tab"] {
        press(&mut app, window, "enter");
        assert!(drive(&mut app, window, |this, _, _| this.menu_trigger.get().is_some()));
        press(&mut app, window, dismiss_key);
        drive(&mut app, window, |this, _, _| {
            assert!(this.menu_open.is_none() && this.menu_trigger.get().is_none(), "{dismiss_key}")
        });
    }

    nav(&mut app, window, Route::Model("does-not-exist".into()));
    drive(&mut app, window, |this, w, cx| this.focus_key("model-all", w, cx));
    app.frame(window.into());
    press(&mut app, window, "enter");
    assert_eq!(drive(&mut app, window, |this, _, _| this.route.clone()), Route::Models);

    nav(&mut app, window, Route::Bench("bn_3c90".into()));
    app.run_until_idle();
    app.frame(window.into());
    focus_and_frame(&mut app, window, "bench-tab-0");
    press(&mut app, window, "right");
    drive(&mut app, window, |this, w, cx| {
        assert_eq!(this.bench.tab, crate::bench::BenchTab::Plan);
        assert!(this.fh("bench-tab-1", cx).is_focused(w));
    });
    for (key, want) in [
        ("end", crate::bench::BenchTab::Loops),
        ("right", crate::bench::BenchTab::Leaderboard),
        ("left", crate::bench::BenchTab::Loops),
        ("home", crate::bench::BenchTab::Leaderboard),
    ] {
        press(&mut app, window, key);
        assert_eq!(drive(&mut app, window, |this, _, _| this.bench.tab), want);
    }

    drive(&mut app, window, |this, w, cx| {
        this.store.images.insert("loading-ds".into(), crate::store::Load::Loading);
        this.inspector = Some(crate::app::Inspector {
            dataset: "loading-ds".into(),
            index: 0,
            sample: None,
            sample_snapshot: None,
            shortcuts_open: false,
            zoom: 1.0,
            pan: (0., 0.),
            boxes: true,
            labels: true,
            hover_box: None,
            hover_from_stage: false,
            focused_box: None,
            drag_from: None,
            want: None,
            shown: None,
        });
        w.focus(&this.inspector_focus);
        cx.notify();
    });
    app.frame(window.into());
    press(&mut app, window, "tab");
    drive(&mut app, window, |this, w, _| assert!(this.inspector_focus.is_focused(w)));
}

#[test]
fn tiny_charts_do_not_panic_or_emit_nan_hover() {
    use folo_ui::{
        AppContext, Bounds, HeadlessOptions, IntoElement, Modifiers, MouseMoveEvent, ParentElement, Styled,
        WindowBounds, WindowOptions, div, point, px, size,
    };
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::Arc;
    struct TinyCharts(Rc<Cell<bool>>);
    impl folo_ui::Render for TinyCharts {
        fn render(&mut self, _: &mut folo_ui::Window, cx: &mut folo_ui::Context<Self>) -> impl IntoElement {
            let t = crate::theme::theme(cx);
            let on_nan = |flag: Rc<Cell<bool>>| {
                Some(Rc::new(move |f: Option<f32>, _: &mut folo_ui::Window, _: &mut folo_ui::App| {
                    if f.is_some_and(f32::is_nan) {
                        flag.set(true);
                    }
                }) as crate::charts::HoverFn)
            };
            let mut spec = crate::charts::LineChart::new(
                "tiny-line",
                vec![crate::charts::Series::new("loss", t.accent_solid, Arc::new(vec![(0., 1.), (1., 0.5)]))],
            );
            spec.height = 10.;
            spec.hover = Some(0.5);
            spec.on_hover = on_nan(self.0.clone());
            div().size_full().child(crate::charts::line_chart(&t, spec)).child(crate::charts::histogram(
                &t,
                "tiny-hist",
                Arc::new(vec![1, 5, 2]),
                Arc::new(vec!["a".into(), "b".into(), "c".into()]),
                t.accent_solid,
                10.,
                Some(0.5),
                on_nan(self.0.clone()),
            ))
        }
    }
    let saw_nan = Rc::new(Cell::new(false));
    let mut app = HeadlessApp::new(HeadlessOptions { size: size(px(12.), px(12.)), ..Default::default() });
    let win = app.update(|cx| {
        cx.set_global(crate::theme::Theme::new(crate::theme::Mode::Dark));
        let bounds = Bounds::new(point(px(0.), px(0.)), size(px(12.), px(12.)));
        cx.open_window(
            WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() },
            |_, cx| cx.new(|_| TinyCharts(saw_nan.clone())),
        )
        .expect("open tiny chart window")
    });
    app.frame(win.into());
    app.simulate_input(
        win.into(),
        PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(5.), px(5.)),
            pressed_button: None,
            modifiers: Modifiers::none(),
        }),
    );
    app.frame(win.into());
    assert!(!saw_nan.get());
}

#[test]
fn accessible_chart_readout_tracks_the_focused_series_and_epoch() {
    let (mut app, window) = open_keyed();
    nav(&mut app, window, Route::Run("run_52e8".into()));
    app.run_until_idle();
    focus_and_frame(&mut app, window, "run-charts");
    let read = |app: &mut HeadlessApp| {
        drive(app, window, |this, _, _| {
            let total = this.store.run("run_52e8").unwrap().epochs;
            this.run_chart_readout(1. / total as f32)
        })
    };
    press(&mut app, window, "home");
    let first = read(&mut app);
    assert!(first.starts_with("Validation, epoch 1, mAP50-95"), "{first}");
    press(&mut app, window, "end");
    assert_ne!(first, read(&mut app));
    for title in ["Raw training loss", "Precision and recall", "Learning rate", "Throughput"] {
        press(&mut app, window, "down");
        let value = read(&mut app);
        assert!(value.starts_with(title) && value.contains(", epoch "), "{value}");
    }
}

#[test]
fn accessible_descriptions_only_name_public_controls() {
    use super::accessibility::{choice, dropdown, slider_name};
    use folo_ui::AccessibleRole;
    assert!(choice("private", Some("content"), true).is_none());
    assert!(slider_name("private").is_none());
    assert!(dropdown("private", 0, 0, false, &[false], None).is_none());
    assert_eq!(
        choice("nr-device", Some("private device name"), true),
        Some(("Device", AccessibleRole::Choice { value: "Custom device".into(), enabled: true }))
    );
    assert_eq!(
        dropdown("nr-dataset", 0, 1, true, &[false, false], Some("45 images".into())),
        Some((
            "Training dataset",
            AccessibleRole::ComboBox {
                value: "2 of 2, highlighted, 45 images".into(),
                expanded: true,
                enabled: true
            }
        ))
    );
    assert_eq!(
        dropdown("play-model", 0, 0, false, &[], None),
        Some((
            "Model",
            AccessibleRole::ComboBox { value: "No options".into(), expanded: false, enabled: false }
        ))
    );
}

//! Keyboard activation, modal focus trap, tabs, select dismiss, and tiny-chart hover tests.

use folo_ui::HeadlessApp;

use crate::api::Model;
use crate::app::Route;
use crate::app::test_helpers::AppHarness;
use crate::theme::Mode;

fn open_keyed() -> AppHarness {
    AppHarness::open_keys(1280., 800., Mode::Dark)
}

fn new_bench_open() -> AppHarness {
    let mut h = open_keyed();
    h.nav(Route::Benches);
    h.drive_frame(|this, w, cx| this.open_new_bench(w, cx));
    h
}

#[test]
fn benchmark_dialogs_respect_escape_enter_and_palette_isolation() {
    let mut h = new_bench_open();
    h.press("escape");
    h.drive(|this, w, cx| {
        assert!(
            this.bench.new_bench.is_none()
                && this.route == Route::Benches
                && this.fh("bench-new", cx).is_focused(w)
        );
    });

    let mut h = new_bench_open();
    let blocked = "typed under the palette";
    h.drive_frame(|this, w, cx| {
        this.bench.new_bench.as_ref().unwrap().name.update(cx, |i, cx| i.set_text(blocked.to_string(), cx));
        this.open_palette(w, cx);
    });
    assert!(h.read(|t| t.palette.is_some()));
    h.press("ctrl-enter");
    assert_eq!(
        h.read(|t| t.store.api.benches().unwrap().into_iter().filter(|b| b.name == blocked).count()),
        0
    );

    for key in ["enter", "ctrl-enter"] {
        let mut h = new_bench_open();
        let name = format!("made with {key}");
        h.act_frame(|this, cx| {
            this.bench.new_bench.as_ref().unwrap().name.update(cx, |i, cx| i.set_text(name.clone(), cx));
        });
        h.press(key);
        let api = h.read(|t| {
            assert!(t.bench.new_bench.is_none(), "{key}");
            t.store.api.clone()
        });
        assert_eq!(api.benches().unwrap().into_iter().filter(|b| b.name == name).count(), 1, "{key}");
    }

    let mut h = open_keyed();
    h.nav(Route::Bench("bn_7a04".into()));
    let plan = |api: &std::sync::Arc<dyn crate::api::Backend>| {
        format!("{:?}", api.benches().unwrap().into_iter().find(|b| b.id == "bn_7a04").unwrap().plan)
    };
    let (api0, shown) = h.drive_frame(|this, w, cx| {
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
    assert!(h.read(|t| !t.bench_agents().is_empty()));
    h.press("ctrl-enter");
    let api = h.read(|t| {
        let f = t.bench.design.as_ref().expect("proposal stays on screen");
        assert!(!f.asking && !f.applying && f.error.is_none() && f.proposal.as_ref() == Some(&shown));
        t.store.api.clone()
    });
    assert_eq!(plan(&api), before);

    let bench = Route::Bench("bn_5e12".into());
    h.nav(bench.clone());
    h.act_frame(|this, cx| {
        this.bench.tab = crate::bench::BenchTab::Loops;
        this.open_new_loop(cx);
        this.bench.confirm_delete = Some(("bn_5e12".into(), None));
    });
    h.press("escape");
    h.read(|t| assert!(t.bench.confirm_delete.is_none() && t.bench.new_loop.is_some() && t.route == bench));
    h.press("escape");
    h.read(|t| assert!(t.bench.new_loop.is_none() && t.route == bench));
    h.press("escape");
    assert_eq!(h.read(|t| t.route.clone()), Route::Benches);
}

#[test]
fn buttons_selects_tabs_sliders_and_modal_focus_trap() {
    let mut h = open_keyed();
    h.drive_frame(|this, w, cx| {
        this.navigate(Route::Playground, w, cx);
        this.pick_play_model("m_44c0".into(), cx);
    });
    h.activate("play-model");
    assert_eq!(h.read(|t| t.menu_open), Some("play-model"));
    let before = h.read(|t| t.play_model.clone());
    h.press("down");
    h.press("enter");
    h.read(|t| assert!(t.menu_open.is_none() && t.play_model != before));
    h.press("space");
    assert_eq!(h.read(|t| t.menu_open), Some("play-model"));
    h.press("escape");
    assert!(h.read(|t| t.menu_open.is_none()));
    for dismiss_key in ["escape", "tab"] {
        h.press("enter");
        assert!(h.read(|t| t.menu_trigger.get().is_some()));
        h.press(dismiss_key);
        h.read(|t| assert!(t.menu_open.is_none() && t.menu_trigger.get().is_none(), "{dismiss_key}"));
    }

    h.focus("play-picker-toggle");
    let picker = h.read(|t| t.play_picker_open);
    h.press("alt-enter");
    assert_eq!(h.read(|t| t.play_picker_open), picker);
    h.press("enter");
    assert_eq!(h.read(|t| t.play_picker_open), !picker);

    h.focus("play-conf");
    let conf = h.read(|t| t.play_conf);
    h.press("ctrl-right");
    h.press("alt-up");
    assert_eq!(h.read(|t| t.play_conf), conf);
    h.press("alt-left");
    assert_eq!(h.read(|t| (t.play_conf, t.route.clone())), (conf, Route::Overview));

    h.nav(Route::Model("does-not-exist".into()));
    h.drive_frame(|this, w, cx| this.focus_key("model-all", w, cx));
    h.press("enter");
    assert_eq!(h.read(|t| t.route.clone()), Route::Models);

    h.nav(Route::Bench("bn_3c90".into()));
    h.focus("bench-tab-0");
    h.press("right");
    h.drive(|this, w, cx| {
        assert_eq!(this.bench.tab, crate::bench::BenchTab::Plan);
        assert!(this.fh("bench-tab-1", cx).is_focused(w));
    });
    for (key, want) in [
        ("end", crate::bench::BenchTab::Loops),
        ("right", crate::bench::BenchTab::Leaderboard),
        ("left", crate::bench::BenchTab::Loops),
        ("home", crate::bench::BenchTab::Leaderboard),
    ] {
        h.press(key);
        assert_eq!(h.read(|t| t.bench.tab), want);
    }

    h.drive_frame(|this, w, cx| {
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
    h.press("tab");
    h.drive(|this, w, _| assert!(this.inspector_focus.is_focused(w)));
}

#[test]
fn tiny_charts_do_not_panic_or_emit_nan_hover() {
    use folo_ui::{
        AppContext, Bounds, HeadlessOptions, IntoElement, Modifiers, MouseMoveEvent, ParentElement,
        PlatformInput, Styled, WindowBounds, WindowOptions, div, point, px, size,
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
            (spec.height, spec.hover, spec.on_hover) = (10., Some(0.5), on_nan(self.0.clone()));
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
        cx.set_global(crate::theme::Theme::new(Mode::Dark));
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
fn accessible_chart_readout_and_public_descriptions() {
    use super::accessibility::{choice, dropdown, slider_name};
    use folo_ui::AccessibleRole;

    let mut h = open_keyed();
    h.nav(Route::Run("run_52e8".into()));
    h.focus("run-charts");
    let read = |h: &mut AppHarness| {
        h.read(|t| t.run_chart_readout(1. / t.store.run("run_52e8").unwrap().epochs as f32))
    };
    h.press("home");
    let first = read(&mut h);
    assert!(first.starts_with("Validation, epoch 1, mAP50-95"), "{first}");
    h.press("end");
    assert_ne!(first, read(&mut h));
    for title in ["Raw training loss", "Precision and recall", "Learning rate", "Throughput"] {
        h.press("down");
        let v = read(&mut h);
        assert!(v.starts_with(title) && v.contains(", epoch "), "{v}");
    }

    assert!(
        choice("private", Some("content"), true).is_none()
            && slider_name("private").is_none()
            && dropdown("private", 0, 0, false, &[false], None).is_none()
    );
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

    // The model menus leave out models of other tasks, and the descriptions follow the menus.
    h.mutate_settle(|t| {
        let seg = Model { imgsz: 96, task: Some("segment".into()), ..t.model_list()[0].clone() };
        t.model_list_mut().insert(0, seg);
    });
    let first = h.read(|t| t.public_option("play-model", 0)).unwrap();
    assert!(first.contains(" pixels") && !first.contains(" 96 pixels"), "{first}");
}

//! Themes in the running app (design/THEMES.md): Settings › Appearance rows, mode/slot rules,
//! OS System following, custom themes & Reload, and failed-file wrapping/RTL glyph rendering.

use std::path::Path;
use std::sync::Arc;

use folo_test_support::TestDir;
use folo_ui::{
    AnyWindowHandle, AppContext, Bounds, HeadlessApp, HeadlessOptions, IntoElement, ParentElement, Primitive,
    Render, SpriteKind, Styled, WindowAppearance, WindowBounds, WindowOptions, div, point, px, size,
};

use super::test_helpers::{AppHarness, sp};
use super::{FoloApp, Route, follow_system_appearance};
use crate::api::mock::MockBackend;
use crate::theme::{Catalog, Mode, ModePref, Theme, rgba32, theme, ty};
use crate::ui::text;

fn night(id: &str, name: &str) -> String {
    format!(
        r##"{{"folo_theme":1,"id":"{id}","name":"{name}","mode":"dark","base":"midnight","color":{{"bg":{{"app":"#0B0D12"}}}}}}"##
    )
}
fn on_settings(folder: &Path) -> AppHarness {
    let mut h = AppHarness::open();
    let folder = folder.to_path_buf();
    h.drive(move |t, w, cx| {
        t.themes = Catalog::load(&folder);
        t.apply_theme(cx);
        t.navigate(Route::Settings, w, cx);
    });
    h
}
fn shown(h: &mut AppHarness) -> (String, Mode, ModePref) {
    h.drive(|t, _, cx| {
        let th = theme(cx);
        assert_eq!(th.mode, t.mode);
        (th.id.as_str().to_string(), th.mode, t.theme_prefs.mode)
    })
}
fn state(h: &mut AppHarness) -> (String, ModePref, String, String) {
    let (id, _, mode) = shown(h);
    let (dark, light) = h.read(|t| (t.theme_prefs.dark.clone(), t.theme_prefs.light.clone()));
    (id, mode, dark, light)
}
fn headless(width: f32) -> (HeadlessApp, Bounds<folo_ui::Pixels>) {
    let sz = size(px(width), px(3200.));
    let mut app = HeadlessApp::new(HeadlessOptions { size: sz, ..Default::default() });
    app.update(|cx| {
        cx.text_system()
            .add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
            .unwrap();
        cx.set_global(Theme::new(Mode::Dark));
    });
    (app, Bounds::new(point(px(0.), px(0.)), sz))
}
fn settings_at(width: f32, folder: &Path) -> AppHarness {
    let (mut app, bounds) = headless(width);
    let window = app.update(|cx| {
        let opts =
            WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        let api = Arc::new(MockBackend::new(4200, true));
        cx.open_window(opts, |w, cx| cx.new(|cx| FoloApp::new(api, true, w, cx))).expect("open window")
    });
    let mut h = AppHarness { app, window };
    let folder = folder.to_path_buf();
    h.drive(move |t, w, cx| {
        t.ensure_core(cx);
        t.themes = Catalog::load(&folder);
        t.navigate(Route::Settings, w, cx);
    });
    h
}
fn glyphs(app: &mut HeadlessApp, window: AnyWindowHandle) -> [(usize, usize); 2] {
    app.frame(window);
    app.run_until_idle();
    app.frame(window);
    let th = app.update(|cx| theme(cx));
    let mut n = [(0, 0); 2];
    for p in &app.scene(window).primitives {
        if let Primitive::MonoSprite(s) = p
            && s.kind == SpriteKind::Glyph
        {
            let ink = if s.color == th.danger_text {
                0
            } else if s.color == th.text_secondary {
                1
            } else {
                continue;
            };
            n[ink].0 += usize::from(s.bounds.is_contained_within(&s.clip));
            n[ink].1 += 1;
        }
    }
    n
}

struct Reference(Vec<(String, String)>);
impl Render for Reference {
    fn render(&mut self, _: &mut folo_ui::Window, cx: &mut folo_ui::Context<Self>) -> impl IntoElement {
        let th = theme(cx);
        div().flex().flex_col().items_start().children(self.0.iter().flat_map(|(file, error)| {
            [
                text(ty::SM, th.text_secondary)
                    .flex_none()
                    .whitespace_nowrap()
                    .font_family(crate::theme::MONO)
                    .child(file.clone()),
                text(ty::SM, th.danger_text).flex_none().whitespace_nowrap().child(error.clone()),
            ]
        }))
    }
}

fn ref_glyphs(folder: &Path, expect_failed: usize) -> [(usize, usize); 2] {
    let failed = Catalog::load(folder).failed;
    assert_eq!(failed.len(), expect_failed);
    let rows = failed
        .iter()
        .map(|f| (f.file.clone(), f.error.strip_prefix("(file): ").unwrap_or(&f.error).to_string()))
        .collect();
    let (mut app, bounds) = headless(8000.);
    let win = app.update(|cx| {
        let opts =
            WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        cx.open_window(opts, |_, cx| cx.new(|_| Reference(rows))).expect("open window")
    });
    let res = glyphs(&mut app, win.into());
    assert!(res[0].1 > 0 && res[1].1 > 0 && res[0].0 == res[0].1 && res[1].0 == res[1].1);
    res
}

#[test]
fn settings_appearance_mode_slot_rules_reload_os_system_and_repick() {
    let dir = TestDir::new("desktop-theme-settings");
    let folder = dir.path().join("themes");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("night.json"), night("night-shift", "Night shift")).unwrap();
    std::fs::write(folder.join("typo.json"), r#"{"folo_theme": 1, "id": "t", "name": "T", "mode": "dim"}"#)
        .unwrap();
    let mut h = on_settings(&folder);
    h.settle();
    h.assert_keys(&["set-theme", "set-dark-theme", "set-light-theme", "set-themes-reload", "set-motion"]);
    h.read(|t| {
        assert_eq!(
            (
                t.themes.custom_count(),
                t.themes.failed.len(),
                t.themes.failed[0].file.as_str(),
                t.themes.failed[0].error.as_str()
            ),
            (1, 1, "typo.json", "mode: must be \"dark\" or \"light\"")
        );
        assert_eq!(
            t.themes.of_mode(Mode::Dark).map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["Dark", "Midnight", "Dim", "High contrast dark", "Night shift"]
        );
    });

    let mut h = on_settings(&dir.path().join("empty"));
    assert_eq!(shown(&mut h), ("dark".into(), Mode::Dark, ModePref::Dark));
    for (op, want) in [
        (0u8, ("paper", Mode::Light, ModePref::Light)),
        (1, ("midnight", Mode::Dark, ModePref::Dark)),
        (2, ("midnight", Mode::Dark, ModePref::System)),
        (3, ("midnight", Mode::Dark, ModePref::System)),
        (4, ("contrast-light", Mode::Light, ModePref::System)),
        (5, ("midnight", Mode::Dark, ModePref::System)),
        (6, ("contrast-light", Mode::Light, ModePref::Light)),
        (7, ("midnight", Mode::Dark, ModePref::Dark)),
        (8, ("midnight", Mode::Dark, ModePref::Dark)),
        (9, ("midnight", Mode::Dark, ModePref::Dark)),
    ] {
        h.drive(|t, _, cx| match op {
            0 => t.pick_theme("paper", cx),
            1 => t.pick_theme("midnight", cx),
            2 => t.set_mode(ModePref::System, cx),
            3 => t.pick_theme("contrast-light", cx),
            4 | 8 => t.system_appearance_changed(false, cx),
            5 => t.system_appearance_changed(true, cx),
            6 | 7 => t.toggle_theme(cx),
            _ => t.pick_theme("nope", cx),
        });
        assert_eq!(shown(&mut h), (want.0.into(), want.1, want.2), "step {op}");
    }
    h.settle();
    h.assert_keys(&["set-dark-theme"]);

    let reload_dir = dir.path().join("reload");
    std::fs::create_dir_all(&reload_dir).unwrap();
    let mut h = on_settings(&reload_dir);
    assert_eq!(h.read(|t| t.themes.custom_count()), 0);
    std::fs::write(reload_dir.join("night.json"), night("night-shift", "Night shift")).unwrap();
    h.drive(|t, _, cx| t.reload_themes(cx));
    assert_eq!(h.read(|t| (t.themes.custom_count(), t.themes_loading)), (1, false));
    h.drive(|t, _, cx| t.pick_theme("night-shift", cx));
    assert!(h.drive(|_, _, cx| theme(cx).bg_app) == rgba32(0x0B0D12FF) && shown(&mut h).0 == "night-shift");
    std::fs::remove_file(reload_dir.join("night.json")).unwrap();
    h.drive(|t, _, cx| t.reload_themes(cx));
    assert!(shown(&mut h).0 == "dark" && h.read(|t| t.theme_prefs.dark == "night-shift"));

    let mut h = on_settings(&dir.path().join("empty"));
    h.drive(|t, w, cx| {
        follow_system_appearance(w, cx.weak_entity(), cx);
        t.theme_prefs.light = "paper".into();
        t.set_mode(ModePref::System, cx);
    });
    assert_eq!(shown(&mut h), ("dark".into(), Mode::Dark, ModePref::System));
    for (app_mode, want) in
        [(WindowAppearance::Light, ("paper", Mode::Light)), (WindowAppearance::Dark, ("dark", Mode::Dark))]
    {
        h.app.set_system_appearance(app_mode);
        assert_eq!(shown(&mut h), (want.0.into(), want.1, ModePref::System));
        h.frame();
        assert_eq!(h.app.platform().frame_appearances(), [Some(app_mode)]);
    }
    h.drive(|t, _, cx| t.set_mode(ModePref::Dark, cx));
    h.app.set_system_appearance(WindowAppearance::Light);
    assert_eq!(shown(&mut h).1, Mode::Dark);

    let mut h = on_settings(&dir.path().join("empty"));
    let start = ("dark".into(), ModePref::Dark, "dark".into(), "light".into());
    assert_eq!(state(&mut h), start);
    h.click_option("set-light-theme", 0);
    assert_eq!(state(&mut h), start);
    h.drive(|t, w, cx| w.focus(&t.fh("set-light-theme", cx)));
    for k in ["enter", "space"] {
        h.press(k);
        h.press(k);
        assert!(h.read(|t| t.menu_open.is_none()) && state(&mut h) == start);
    }
    h.click_option("set-light-theme", 1);
    assert_eq!(state(&mut h), ("paper".into(), ModePref::Light, "dark".into(), "paper".into()));
    h.drive(|t, w, cx| w.focus(&t.fh("set-dark-theme", cx)));
    for k in ["enter", "down", "enter"] {
        h.press(k);
    }
    let midnight = ("midnight".into(), ModePref::Dark, "midnight".into(), "paper".into());
    assert_eq!(state(&mut h), midnight);
    h.click_option("set-light-theme", 1);
    assert_eq!(state(&mut h), midnight);
}

#[test]
fn failed_theme_files_long_short_and_rtl_names_render_unclipped_and_aligned() {
    let dir = TestDir::new("desktop-theme-failed-glyphs");
    let empty = dir.path().join("z");
    let long_key = format!("invalid option {}", "with detailed reason text ".repeat(6));
    let check_delta = |folder: &Path, w: f32, expect: [(usize, usize); 2]| {
        let mut h = settings_at(w, folder);
        let [wr, wn] = glyphs(&mut h.app, h.window.into());
        h.notify(|t, _| t.themes = Catalog::load(&empty));
        let [or, on] = glyphs(&mut h.app, h.window.into());
        assert_eq!((wr.0 - or.0, wn.0 - on.0), (expect[0].1, expect[1].1));
    };

    let f_long = dir.path().join("a");
    std::fs::create_dir_all(&f_long).unwrap();
    std::fs::write(
        f_long.join(format!("broken-theme-{}case.json", "filename-".repeat(17))),
        r#"{"folo_theme":1,"id":"long","name":"B","mode":"chartreuse"}"#,
    )
    .unwrap();
    std::fs::write(
        f_long.join(format!("broken theme {}case.json", "file name ".repeat(12))),
        r#"{"folo_theme":2,"id":"spaced","name":"S","mode":"dark"}"#,
    )
    .unwrap();
    let expected = ref_glyphs(&f_long, 2);
    for w in [960., 1280.] {
        check_delta(&f_long, w, expected);
    }

    let f_short = dir.path().join("b");
    std::fs::create_dir_all(&f_short).unwrap();
    std::fs::write(
        f_short.join("bad.json"),
        format!(r#"{{"{long_key}":true,"folo_theme":1,"id":"s","name":"S","mode":"dark"}}"#),
    )
    .unwrap();
    let [ref_r, ref_n] = ref_glyphs(&f_short, 1);
    for w in [960., 1280.] {
        let mut h = settings_at(w, &f_short);
        let [wr, wn] = glyphs(&mut h.app, h.window.into());
        let th = h.app.update(|cx| theme(cx));
        let pts = |h: &mut AppHarness| {
            let (mut d, mut s) = (Vec::new(), Vec::new());
            for p in &h.scene().primitives {
                if let Primitive::MonoSprite(g) = p
                    && g.kind == SpriteKind::Glyph
                {
                    let pt = (sp(g.bounds.origin.x), sp(g.bounds.origin.y));
                    if g.color == th.danger_text {
                        d.push(pt);
                    } else if g.color == th.text_secondary {
                        s.push(pt);
                    }
                }
            }
            (d, s)
        };
        let (danger, with_sec) = pts(&mut h);
        h.notify(|t, _| t.themes = Catalog::load(&empty));
        let [or, on] = glyphs(&mut h.app, h.window.into());
        let (_, without_sec) = pts(&mut h);
        assert_eq!((wr.0 - or.0, wn.0 - on.0, or.1), (ref_r.1, ref_n.1, 0));

        let lh = ty::SM.line;
        let col_left = danger.iter().map(|&(x, _)| x).fold(f32::INFINITY, f32::min);
        let top = danger.iter().map(|&(_, y)| y).fold(f32::INFINITY, f32::min);
        let bottom = danger.iter().map(|&(_, y)| y).fold(f32::NEG_INFINITY, f32::max);
        let on_first = |y: f32| y >= top - 4. && y < top + lh * 0.85;
        let first_x =
            danger.iter().filter(|&&(_, y)| on_first(y)).map(|&(x, _)| x).fold(f32::INFINITY, f32::min);
        let in_slot = |&(x, y): &(f32, f32)| x >= col_left - 2. && x < first_x && on_first(y);
        assert!(
            bottom - top >= lh * 0.75
                && first_x > col_left + 20.
                && (
                    without_sec.iter().filter(|pt| in_slot(pt)).count(),
                    with_sec.iter().filter(|pt| in_slot(pt)).count()
                ) == (0, ref_n.1)
        );
    }

    let f_rtl = dir.path().join("c");
    std::fs::create_dir_all(&f_rtl).unwrap();
    std::fs::write(
        f_rtl.join("אx.json"),
        format!(r#"{{"{long_key}":true,"folo_theme":1,"id":"r","name":"R","mode":"dark"}}"#),
    )
    .unwrap();
    check_delta(&f_rtl, 960., ref_glyphs(&f_rtl, 1));
}

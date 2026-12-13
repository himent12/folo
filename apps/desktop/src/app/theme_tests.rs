//! Themes in the running app (design/THEMES.md): Settings › Appearance rows, mode/slot rules,
//! OS System following, custom themes & Reload, and failed-file wrapping/RTL glyph rendering.

use std::path::Path;

use folo_test_support::TestDir;
use folo_ui::{
    AnyWindowHandle, HeadlessApp, IntoElement, ParentElement, Render, Styled, WindowAppearance, div,
};

use super::test_helpers::{AppHarness, glyphs_in, open_view, sp, span};
use super::{Route, follow_system_appearance};
use crate::theme::{Catalog, Mode, ModePref, rgba32, theme, ty};
use crate::ui::text;

fn night(id: &str, name: &str) -> String {
    format!(
        r##"{{"folo_theme":1,"id":"{id}","name":"{name}","mode":"dark","base":"midnight","color":{{"bg":{{"app":"#0B0D12"}}}}}}"##
    )
}
fn on_settings(folder: &Path, width: Option<f32>) -> AppHarness {
    let mut h = width.map_or_else(AppHarness::open, |w| AppHarness::open_fonts(w, 3200.));
    let folder = folder.to_path_buf();
    h.drive(move |t, w, cx| {
        t.themes = Catalog::load(&folder);
        if width.is_none() {
            t.apply_theme(cx);
        }
        t.navigate(Route::Settings, w, cx);
    });
    h
}
fn shown(h: &mut AppHarness) -> (String, Mode, ModePref) {
    h.act(|t, cx| {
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
fn write_files(dir: &Path, sub: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
    let f = dir.join(sub);
    std::fs::create_dir_all(&f).unwrap();
    for (name, body) in files {
        std::fs::write(f.join(name), body).unwrap();
    }
    f
}

struct GlyphStats {
    counts: [(usize, usize); 2],
    danger: Vec<(f32, f32)>,
    sec: Vec<(f32, f32)>,
}
fn glyph_stats(app: &mut HeadlessApp, window: AnyWindowHandle) -> GlyphStats {
    app.frame(window);
    app.run_until_idle();
    app.frame(window);
    let th = app.update(|cx| theme(cx));
    let (mut counts, mut danger, mut sec) = ([(0, 0); 2], Vec::new(), Vec::new());
    for g in glyphs_in(app.scene(window), |_| true) {
        let pt = (sp(g.bounds.origin.x), sp(g.bounds.origin.y));
        let ink = if g.color == th.danger_text {
            danger.push(pt);
            0
        } else if g.color == th.text_secondary {
            sec.push(pt);
            1
        } else {
            continue;
        };
        counts[ink].0 += usize::from(g.bounds.is_contained_within(&g.clip));
        counts[ink].1 += 1;
    }
    GlyphStats { counts, danger, sec }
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
    let (mut app, win) = open_view(8000., 3200., false, true, |_, _| Reference(rows));
    let res = glyph_stats(&mut app, win.into()).counts;
    assert!(res[0].1 > 0 && res[1].1 > 0 && res[0].0 == res[0].1 && res[1].0 == res[1].1);
    res
}

#[test]
fn settings_appearance_mode_slot_rules_reload_os_system_and_repick() {
    let dir = TestDir::new("desktop-theme-settings");
    let empty = dir.path().join("empty");
    let folder = write_files(
        dir.path(),
        "themes",
        &[
            ("night.json", &night("night-shift", "Night shift")),
            ("typo.json", r#"{"folo_theme": 1, "id": "t", "name": "T", "mode": "dim"}"#),
        ],
    );
    let mut h = on_settings(&folder, None);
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

    let mut h = on_settings(&empty, None);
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
        h.act(|t, cx| match op {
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

    let reload_dir = write_files(dir.path(), "reload", &[]);
    let mut h = on_settings(&reload_dir, None);
    h.check_eq(|t| t.themes.custom_count(), 0);
    std::fs::write(reload_dir.join("night.json"), night("night-shift", "Night shift")).unwrap();
    h.act(|t, cx| t.reload_themes(cx));
    h.check_eq(|t| (t.themes.custom_count(), t.themes_loading), (1, false));
    h.act(|t, cx| t.pick_theme("night-shift", cx));
    assert!(h.theme(|t| t.bg_app) == rgba32(0x0B0D12FF) && shown(&mut h).0 == "night-shift");
    std::fs::remove_file(reload_dir.join("night.json")).unwrap();
    h.act(|t, cx| t.reload_themes(cx));
    assert!(shown(&mut h).0 == "dark" && h.read(|t| t.theme_prefs.dark == "night-shift"));

    let mut h = on_settings(&empty, None);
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
    h.act(|t, cx| t.set_mode(ModePref::Dark, cx));
    h.app.set_system_appearance(WindowAppearance::Light);
    assert_eq!(shown(&mut h).1, Mode::Dark);

    let mut h = on_settings(&empty, None);
    let start = ("dark".into(), ModePref::Dark, "dark".into(), "light".into());
    assert_eq!(state(&mut h), start);
    h.click_option("set-light-theme", 0);
    assert_eq!(state(&mut h), start);
    h.focus("set-light-theme");
    for k in ["enter", "space"] {
        h.press_all(&[k, k]);
        assert!(h.read(|t| t.menu_open.is_none()) && state(&mut h) == start);
    }
    h.click_option("set-light-theme", 1);
    assert_eq!(state(&mut h), ("paper".into(), ModePref::Light, "dark".into(), "paper".into()));
    h.focus("set-dark-theme");
    h.press_all(&["enter", "down", "enter"]);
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
    let measure = |folder: &Path, w: f32, expect: [(usize, usize); 2]| {
        let mut h = on_settings(folder, Some(w));
        let with = glyph_stats(&mut h.app, h.window.into());
        h.mutate(|t| t.themes = Catalog::load(&empty));
        let without = glyph_stats(&mut h.app, h.window.into());
        assert_eq!(
            (with.counts[0].0 - without.counts[0].0, with.counts[1].0 - without.counts[1].0),
            (expect[0].1, expect[1].1)
        );
        (with, without)
    };

    let n1 = format!("broken-theme-{}case.json", "filename-".repeat(17));
    let n2 = format!("broken theme {}case.json", "file name ".repeat(12));
    let f_long = write_files(
        dir.path(),
        "a",
        &[
            (&n1, r#"{"folo_theme":1,"id":"long","name":"B","mode":"chartreuse"}"#),
            (&n2, r#"{"folo_theme":2,"id":"spaced","name":"S","mode":"dark"}"#),
        ],
    );
    let expected = ref_glyphs(&f_long, 2);
    for w in [960., 1280.] {
        measure(&f_long, w, expected);
    }

    let body = |id, name| {
        format!(r#"{{"{long_key}":true,"folo_theme":1,"id":"{id}","name":"{name}","mode":"dark"}}"#)
    };
    let f_short = write_files(dir.path(), "b", &[("bad.json", &body("s", "S"))]);
    let ref_short = ref_glyphs(&f_short, 1);
    for w in [960., 1280.] {
        let (with, without) = measure(&f_short, w, ref_short);
        assert_eq!(without.counts[0].1, 0);
        let lh = ty::SM.line;
        let ((col_left, _), (top, bottom)) =
            (span(with.danger.iter().map(|&(x, _)| x)), span(with.danger.iter().map(|&(_, y)| y)));
        let on_first = |y: f32| y >= top - 4. && y < top + lh * 0.85;
        let (first_x, _) = span(with.danger.iter().filter(|&&(_, y)| on_first(y)).map(|&(x, _)| x));
        let in_slot = |&(x, y): &(f32, f32)| x >= col_left - 2. && x < first_x && on_first(y);
        assert!(bottom - top >= lh * 0.75 && first_x > col_left + 20.);
        assert_eq!(
            (
                without.sec.iter().filter(|pt| in_slot(pt)).count(),
                with.sec.iter().filter(|pt| in_slot(pt)).count()
            ),
            (0, ref_short[1].1)
        );
    }

    let f_rtl = write_files(dir.path(), "c", &[("אx.json", &body("r", "R"))]);
    measure(&f_rtl, 960., ref_glyphs(&f_rtl, 1));
}

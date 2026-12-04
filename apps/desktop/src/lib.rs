//! FOLO Desktop: the native front end for FOLO, built on `folo-ui` (`ui/`).
//!
//! Run `folo-desktop --help` for options (`USAGE`). See `apps/desktop/README.md` for architecture.

mod api;
mod app;
mod bench;
mod charts;
mod cloud;
mod controls;
mod input;
mod label;
mod local;
mod overlays;
mod scenario;
mod screens;
mod store;
mod theme;
mod ui;
mod viz;
mod window_state;
mod world;

pub(crate) use local::arch;
pub(crate) use scenario::synth;

use std::borrow::Cow;
use std::sync::Arc;

use folo_ui::{
    App, AppContext, Application, AssetSource, Bounds, SharedString, TitlebarOptions, WindowBounds,
    WindowOptions, point, px, size,
};

use crate::api::mock::MockBackend;
use crate::theme::{Catalog, ThemePrefs};

mod icons {
    include!(concat!(env!("OUT_DIR"), "/icons.rs"));
}

struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> anyhow::Result<Option<Cow<'static, [u8]>>> {
        Ok(icons::ICONS.iter().find(|(name, _)| *name == path).map(|(_, bytes)| Cow::Borrowed(*bytes)))
    }

    fn list(&self, _path: &str) -> anyhow::Result<Vec<SharedString>> {
        Ok(icons::ICONS.iter().map(|(name, _)| (*name).into()).collect())
    }
}

const FONTS: &[&[u8]] = &[
    include_bytes!("../../../design/fonts/Geist-Regular.ttf"),
    include_bytes!("../../../design/fonts/Geist-Medium.ttf"),
    include_bytes!("../../../design/fonts/Geist-SemiBold.ttf"),
    include_bytes!("../../../design/fonts/GeistMono-Regular.ttf"),
    include_bytes!("../../../design/fonts/GeistMono-Medium.ttf"),
    include_bytes!("../../../design/fonts/GeistMono-SemiBold.ttf"),
];

const USAGE: &str = "FOLO Desktop: datasets, training runs and live inference for FOLO, natively.

Usage: folo-desktop [OPTIONS]

By default it connects to a running `folo serve` ($FOLO_SERVER, else http://127.0.0.1:7878),
or starts a local `folo serve` when none answers. Pass --mock for the built-in demo data.
The window and theme open as they were last closed ($FOLO_HOME or ~/.folo, desktop.json), except
with --scenario, --width or --height.

Options:
  --server URL          Connect to the folo serve at URL
  --mock                Use the built-in demo data
  --open SCREEN         Start on a screen: overview, datasets, dataset:ID, runs, run:ID,
                        runs-compare, models, model:ID, models-compare, benchmarks, bench:ID,
                        bench-entry:ID/ENTRY, bench-compare:ID, playground, labeling, label:ID,
                        world, settings, or new-run (the dialog)
  --theme MODE|THEME    The mode (dark, light or system), or a theme: dark, midnight, dim,
                        contrast-dark, light, paper, contrast-light, or a custom theme's id
                        (midnight: mode dark with Midnight) [default: the last one, else dark]
  --width W             Window width in px [default: the last size, else 1280]
  --height H            Window height in px [default: the last size, else 800]
  --scenario NAME       A fixed, deterministic state for screenshots (implies demo data)
  --list-scenarios      Print the scenario names and exit
  --shot PNG            Render headless (no window), settle, write the frame to PNG and exit
  --scale F             With --shot: device pixels per logical pixel [default: 1]
  --shot-time MS        With --shot: how long animations may run first [default: 2200]
  --text native|portable  With --shot: the text backend [default: native]
  --bench-frames N      Time N full redraws per frame phase, headless (tools/bench-frames.sh)
  -h, --help            Print this help and exit
  -V, --version         Print the version and exit
";

const VALUE_FLAGS: &[&str] = &[
    "--server",
    "--open",
    "--theme",
    "--width",
    "--height",
    "--scenario",
    "--shot",
    "--scale",
    "--shot-time",
    "--text",
    "--bench-frames",
];
const BARE_FLAGS: &[&str] = &["--mock", "--list-scenarios", "-h", "--help", "-V", "--version"];

fn info_text<S: AsRef<str>>(args: &[S]) -> Option<String> {
    let has = |flags: &[&str]| args.iter().any(|a| flags.contains(&a.as_ref()));
    if has(&["-h", "--help"]) {
        Some(USAGE.to_string())
    } else if has(&["-V", "--version"]) {
        Some(format!("folo-desktop {}\n", env!("CARGO_PKG_VERSION")))
    } else {
        None
    }
}

fn parse_window_dim(flag: &str, raw: &str, enforce_max: bool) -> Result<f32, String> {
    const MAX_DIM: f32 = 16384.0;
    raw.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 1.0 && (!enforce_max || *v <= MAX_DIM))
        .ok_or_else(|| {
            if enforce_max {
                format!("{flag} {raw}: expected a finite number from 1 to {MAX_DIM} (see --help)")
            } else {
                format!("{flag} {raw}: expected a finite number of at least 1 (see --help)")
            }
        })
}

/// Validate CLI arguments once, returning `(warnings, headless_errors)`.
fn check_args<S: AsRef<str>>(args: &[S], themes: Option<&Catalog>) -> (Vec<String>, Vec<String>) {
    let (has_shot, has_bench) =
        (args.iter().any(|a| a.as_ref() == "--shot"), args.iter().any(|a| a.as_ref() == "--bench-frames"));
    let is_headless = has_shot || has_bench;
    let (mut warnings, mut headless) = (Vec::new(), Vec::new());
    if has_shot && has_bench {
        headless.push("--shot and --bench-frames cannot be used together".to_string());
    }
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_ref();
        if VALUE_FLAGS.contains(&a) {
            match args.get(i + 1).map(AsRef::as_ref) {
                Some(v) if !v.starts_with("--") => {
                    if a == "--theme" && themes.is_some_and(|t| !ThemePrefs::default().apply_arg(v, t)) {
                        warnings.push(format!(
                            "--theme {v}: not dark, light, system or a theme's id; using the last theme, else dark"
                        ));
                    }
                    let err = match a {
                        "--scenario" => scenario::validate(v).err(),
                        "--open" if v != "new-run" && app::Route::parse(v).is_none() => {
                            Some(format!("--open {v}: not a screen (see --help)"))
                        }
                        "--width" | "--height" => parse_window_dim(a, v, !is_headless).err(),
                        _ => None,
                    };
                    if let Some(err) = err {
                        warnings.push(err.clone());
                        if is_headless {
                            headless.push(err);
                        }
                    }
                    i += 2;
                    continue;
                }
                _ => {
                    let msg = format!("{a}: missing its value (see --help)");
                    warnings.push(msg.clone());
                    if is_headless {
                        headless.push(msg);
                    }
                }
            }
        } else if a.starts_with('-') && !BARE_FLAGS.contains(&a) {
            warnings.push(format!("{a}: unknown option, ignored (see --help)"));
        }
        i += 1;
    }
    (warnings, headless)
}

fn launch_prefs(cli: Option<&str>, saved: &window_state::State, themes: &Catalog) -> ThemePrefs {
    let mut prefs = saved.theme_prefs();
    if let Some(arg) = cli {
        prefs.apply_arg(arg, themes);
    }
    prefs
}

fn arg_value<'a, S: AsRef<str>>(args: &'a [S], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a.as_ref() == name)
        .and_then(|i| args.get(i + 1).map(AsRef::as_ref))
        .filter(|v| !v.starts_with("--"))
}

/// Run FOLO Desktop with process arguments.
pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(text) = info_text(&args) {
        return print!("{text}");
    }
    if args.iter().any(|a| a == "--list-scenarios") {
        for s in scenario::ALL {
            println!("{s}");
        }
        return;
    }
    let themes = Catalog::load(&theme::catalog::custom_folder());
    let (warnings, headless_errors) = check_args(&args, Some(&themes));
    for warning in &warnings {
        eprintln!("folo-desktop: {warning}");
    }
    if !headless_errors.is_empty() {
        for err in headless_errors.iter().filter(|e| !warnings.contains(e)) {
            eprintln!("folo-desktop: {err}");
        }
        std::process::exit(2);
    }
    let scenario = arg_value(&args, "--scenario").map(str::to_string);
    let is_headless = args.iter().any(|a| matches!(a.as_str(), "--shot" | "--bench-frames"));
    let width_arg =
        arg_value(&args, "--width").and_then(|w| parse_window_dim("--width", w, !is_headless).ok());
    let height_arg =
        arg_value(&args, "--height").and_then(|h| parse_window_dim("--height", h, !is_headless).ok());
    let (width, height) = (width_arg.unwrap_or(1280.0), height_arg.unwrap_or(800.0));
    let state_path = window_state::remembers(scenario.is_some(), width_arg.is_some() || height_arg.is_some())
        .then(window_state::path);
    let saved = state_path.as_deref().map(window_state::load).unwrap_or_default();
    let mut prefs = launch_prefs(arg_value(&args, "--theme"), &saved, &themes);
    let spec = scenario.as_deref().map(scenario::Spec::parse);
    let (server, open, use_mock) = (
        arg_value(&args, "--server").map(str::to_string),
        arg_value(&args, "--open").map(str::to_string),
        args.iter().any(|a| a == "--mock"),
    );
    let default_url =
        launch_server_url(std::env::var("FOLO_SERVER").ok().as_deref(), saved.server_url.as_deref());

    Application::new().with_assets(Assets).run(move |cx: &mut App| {
        cx.text_system()
            .add_fonts(FONTS.iter().map(|f| Cow::Borrowed(*f)).collect())
            .expect("bundled fonts load");
        if let Some(mode) = spec.as_ref().and_then(|s| s.mode) {
            prefs.mode = mode.into();
        }
        cx.set_global(themes.resolve(&prefs, app::is_dark(cx.window_appearance())));
        app::bind_keys(cx);
        input::bind_keys(cx);

        let (frozen, use_demo) = (spec.is_some(), spec.is_some() || use_mock);
        let auto = !use_demo && server.is_none();
        let connect_url = server.clone().unwrap_or(default_url.clone());
        let api: Arc<dyn api::Backend> = if use_demo {
            let live_step = spec.as_ref().map_or(4180, |s| s.live_step);
            let mut mock = if spec.as_ref().is_some_and(|s| s.cloud_runs) {
                MockBackend::with_cloud_runs(live_step, frozen)
            } else {
                MockBackend::new(live_step, frozen)
            };
            if let Some(s) = &spec {
                if s.fail {
                    mock = mock.failing();
                }
                if s.empty {
                    mock = mock.empty().without_cloud();
                }
                if s.has("trouble") {
                    mock = mock.cloud_trouble();
                }
                if s.has("silent") {
                    mock = mock.cloud_silent();
                }
                if s.has("preempted") {
                    mock = mock.cloud_preempted();
                }
            }
            Arc::new(mock)
        } else {
            Arc::new(api::http::HttpBackend::new(&connect_url))
        };
        let server_mode = if use_demo { app::ServerMode::Mock } else { app::ServerMode::Local };
        let spawn_server = saved.spawn_server.unwrap_or(true);
        let (window_bounds, display_id) = match saved.window {
            Some(p) => restored_bounds(p, cx),
            None => (WindowBounds::Windowed(Bounds::centered(None, size(px(width), px(height)), cx)), None),
        };
        let _window = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(window_bounds),
                    display_id,
                    titlebar: Some(TitlebarOptions {
                        title: Some("FOLO Desktop".into()),
                        appears_transparent: true,
                        traffic_light_position: Some(point(px(12.), px(12.))),
                    }),
                    window_min_size: Some(size(px(960.), px(620.))),
                    app_id: Some("folo-desktop".into()),
                    ..Default::default()
                },
                |window, cx| {
                    cx.new(|cx| {
                        let mut app = app::FoloApp::new(api, frozen, window, cx);
                        (app.state_path, app.server_mode, app.themes, app.theme_prefs) =
                            (state_path.clone(), server_mode, themes.clone(), prefs.clone());
                        app.apply_theme(cx);
                        (app.spawn_server, app.saved_server_url, app.sidebar_collapsed) = (
                            spawn_server,
                            saved.server_url.clone(),
                            saved.sidebar_collapsed.unwrap_or(false),
                        );
                        if let Some(calm) = saved.reduce_motion {
                            app.reduce_motion = calm;
                            crate::ui::set_reduce_motion(calm);
                        }
                        app.server_url.update(cx, |i, cx| i.set_text(connect_url.clone(), cx));
                        if let Some(s) = &spec {
                            scenario::apply(&mut app, s, window, cx);
                        }
                        if auto {
                            app.autoconnect(
                                connect_url.clone(),
                                should_auto_spawn(spawn_server, &connect_url),
                                app::Reason::Launch,
                                cx,
                            );
                        } else if server_mode == app::ServerMode::Local {
                            app.connected_url = Some(connect_url.clone());
                        }
                        if open.as_deref() == Some("new-run") {
                            app.open_new_run_pending = true;
                        } else if let Some(route) = open.as_deref().and_then(app::Route::parse) {
                            app.route = route;
                        }
                        let this = cx.weak_entity();
                        app::follow_system_appearance(window, this.clone(), cx);
                        window.on_window_should_close(cx, move |window, cx| {
                            this.update(cx, |app, cx| app.should_close(window, cx)).unwrap_or(true)
                        });
                        app
                    })
                },
            )
            .expect("open window");
        cx.on_window_closed(|cx| cx.quit()).detach();
        cx.activate(true);
    });
}

fn restored_bounds(p: window_state::Placement, cx: &App) -> (WindowBounds, Option<folo_ui::DisplayId>) {
    use window_state::{Rect, WindowMode};
    let to_rect = |b: Bounds<folo_ui::Pixels>| Rect {
        x: b.origin.x.into(),
        y: b.origin.y.into(),
        width: b.size.width.into(),
        height: b.size.height.into(),
    };
    let displays = cx.displays();
    let primary_id = cx.primary_display().map(|p| p.id());
    let primary = displays.iter().position(|d| Some(d.id()) == primary_id).unwrap_or(0);
    let rects: Vec<Rect> = displays.iter().map(|d| to_rect(d.bounds())).collect();
    let remembered = p
        .display
        .as_deref()
        .and_then(|uuid| displays.iter().position(|d| d.uuid().is_ok_and(|u| u.to_string() == uuid)));
    let (i, r) = window_state::place(
        Rect { x: p.x, y: p.y, width: p.width, height: p.height },
        &rects,
        primary,
        remembered,
        theme::size::TOPBAR,
    );
    let bounds = Bounds::new(point(px(r.x), px(r.y)), size(px(r.width), px(r.height)));
    let wb = match p.mode {
        WindowMode::Windowed => WindowBounds::Windowed(bounds),
        WindowMode::Maximized => WindowBounds::Maximized(bounds),
        WindowMode::Fullscreen => WindowBounds::Fullscreen(bounds),
    };
    (wb, displays.get(i).map(|d| d.id()))
}

fn launch_server_url(env_server: Option<&str>, saved: Option<&str>) -> String {
    env_server
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| saved.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or("http://127.0.0.1:7878")
        .to_string()
}

fn should_auto_spawn(spawn_server: bool, url: &str) -> bool {
    spawn_server && api::http::address_ok(url) && api::http::is_loopback(url)
}

#[cfg(test)]
mod source_tests {
    #[test]
    fn sources_are_clean_utf8() {
        fn walk(dir: &std::path::Path, bad: &mut Vec<String>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, bad);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let s = std::fs::read_to_string(&p).unwrap();
                    if s.contains(['\u{00C3}', '\u{00C2}', '\u{00E2}', '\u{FEFF}']) {
                        bad.push(p.display().to_string());
                    }
                }
            }
        }
        let mut bad = Vec::new();
        walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut bad);
        assert!(bad.is_empty(), "mojibake or BOM in {bad:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg_warnings<S: AsRef<str>>(args: &[S], themes: &Catalog) -> Vec<String> {
        check_args(args, Some(themes)).0
    }

    fn headless_arg_errors<S: AsRef<str>>(args: &[S]) -> Vec<String> {
        check_args(args, None).1
    }

    #[test]
    fn launch_server_url_prefers_env_then_saved_then_default() {
        assert_eq!(
            launch_server_url(Some(" http://env:7878 "), Some("http://saved:7878")),
            "http://env:7878"
        );
        assert_eq!(launch_server_url(Some("   "), Some("http://saved:7878")), "http://saved:7878");
        assert!(
            should_auto_spawn(true, "http://127.0.0.1:7878")
                && should_auto_spawn(true, "http://localhost:7878")
        );
        assert!(
            !should_auto_spawn(false, "http://127.0.0.1:7878")
                && !should_auto_spawn(true, "http://10.0.0.5:7878")
                && !should_auto_spawn(true, "http://127.0.0.1:99999")
        );
        assert_eq!(launch_server_url(None, Some(" http://saved:7878 ")), "http://saved:7878");
        assert_eq!(launch_server_url(None, Some("")), "http://127.0.0.1:7878");
        assert_eq!(launch_server_url(None, None), "http://127.0.0.1:7878");
    }

    #[test]
    fn help_and_version_print_instead_of_opening() {
        for flag in ["--help", "-h"] {
            let text = info_text(&["--mock", flag]).unwrap();
            assert!(text.starts_with("FOLO Desktop") && text.contains("--server URL"), "{text}");
        }
        for flag in ["--version", "-V"] {
            assert_eq!(info_text(&[flag]).unwrap(), format!("folo-desktop {}\n", env!("CARGO_PKG_VERSION")));
        }
        assert!(info_text(&["--help", "--version"]).unwrap().contains("Usage:"), "help wins");
        let help = info_text(&["--help"]).unwrap();
        for flag in
            ["--scenario", "--shot", "--scale", "--width", "--height", "--shot-time", "--bench-frames"]
        {
            assert!(help.contains(flag), "{flag} missing from --help");
        }
        assert_eq!(info_text(&["--mock", "--open", "runs"]), None);
        for target in [
            "overview",
            "datasets",
            "dataset:ID",
            "runs",
            "run:ID",
            "runs-compare",
            "models",
            "model:ID",
            "models-compare",
            "benchmarks",
            "bench:ID",
            "bench-entry:ID/ENTRY",
            "bench-compare:ID",
            "playground",
            "labeling",
            "label:ID",
            "world",
            "settings",
        ] {
            assert!(app::Route::parse(target).is_some(), "{target}");
            assert!(help.contains(target), "--help leaves out {target}");
        }
        assert_eq!(info_text::<&str>(&[]), None);
    }

    #[test]
    fn bad_arguments_are_named_not_ignored() {
        let themes = Catalog::builtin();
        let warns = |args: &[&str]| arg_warnings(args, &themes);
        assert!(warns(&["--mock", "--open", "runs", "--theme", "light", "--width", "900"]).is_empty());
        for theme in ["system", "midnight", "contrast-light"] {
            assert!(warns(&["--theme", theme]).is_empty(), "{theme}");
        }
        assert!(warns(&["--scenario", "overview+light", "--shot", "a.png", "--scale", "2"]).is_empty());
        assert!(warns(&["--scenario", "run-cloud+trouble", "--text", "portable"]).is_empty());
        let one = |args: &[&str]| {
            let w = warns(args);
            assert_eq!(w.len(), 1, "{args:?}: {w:?}");
            w[0].clone()
        };
        assert!(one(&["--theme", "x"]).contains("not dark, light, system or a theme's id"));
        use crate::theme::ModePref;
        let saved = |mode: Option<&str>| window_state::State {
            theme: mode.map(Into::into),
            light_theme: Some("paper".into()),
            ..Default::default()
        };
        let launch = |cli: Option<&str>, mode: Option<&str>| launch_prefs(cli, &saved(mode), &themes);
        assert_eq!(launch(Some("x"), Some("light")).mode, ModePref::Light);
        assert_eq!(launch(Some("x"), None).mode, ModePref::Dark);
        assert_eq!(launch(Some("dark"), Some("light")).mode, ModePref::Dark);
        assert_eq!(launch(None, Some("light")).mode, ModePref::Light);
        assert_eq!(launch(Some("light"), Some("bogus")).mode, ModePref::Light);
        assert_eq!(launch(None, Some("system")).mode, ModePref::System);
        let p = launch(Some("midnight"), Some("light"));
        assert_eq!((p.mode, p.dark.as_str(), p.light.as_str()), (ModePref::Dark, "midnight", "paper"));
        let p = launch(Some("contrast-light"), Some("system"));
        assert_eq!((p.mode, p.light.as_str()), (ModePref::Light, "contrast-light"));
        assert!(one(&["--scenario", "nope-not-real", "--shot", "a.png"]).contains("no such scenario"));
        assert!(one(&["--scenario", "overview+ligth", "--shot", "a.png"]).contains("unknown modifier"));
        assert!(one(&["--scenario", "overview+hover", "--shot", "a.png"]).contains("does not apply"));
        for bad_open in ["run:", "dataset:", "bench-entry:abc/"] {
            assert!(one(&["--open", bad_open]).contains("not a screen"));
        }
        assert!(one(&["--sever", "http://127.0.0.1:1"]).contains("unknown option"));
        assert!(one(&["--mock", "--server"]).contains("missing its value"));
        for bad in ["banana", "NaN", "inf", "-100", "0", "99999"] {
            assert!(one(&["--mock", "--width", bad]).contains("--width"), "{bad}");
            assert!(one(&["--mock", "--height", bad]).contains("--height"), "{bad}");
            assert!(parse_window_dim("--width", bad, true).is_err(), "{bad}");
        }
        assert_eq!(
            (parse_window_dim("--width", "1280", true), parse_window_dim("--height", "620", true)),
            (Ok(1280.0), Ok(620.0))
        );
        assert!(
            warns(&["--scenario", "overview", "--shot", "a.png", "--width", "20000", "--scale", "0.5"])
                .is_empty()
        );
        assert!(window_state::remembers(false, parse_window_dim("--width", "banana", true).is_ok()));
        assert!(one(&["--scenario", "--shot", "a.png"]).starts_with("--scenario: missing"));
        for flag in VALUE_FLAGS.iter().chain(BARE_FLAGS) {
            assert!(USAGE.contains(flag), "{flag}");
        }
    }

    #[test]
    fn route_parse_rejects_empty_and_malformed_ids() {
        for bad in [
            "",
            "dataset:",
            "dataset:   ",
            "run:",
            "model:",
            "bench:",
            "bench-compare:",
            "bench-compare:   ",
            "label:",
            "label:   ",
            "bench-entry:",
            "bench-entry:abc",
            "bench-entry:abc/",
            "bench-entry:/def",
            "bench-entry:/",
            "bench-entry:abc/def/ghi",
            "bench-entry:   /def",
            "bench-entry:abc/   ",
            "overview:extra",
            "runs:123",
        ] {
            assert!(app::Route::parse(bad).is_none(), "expected None for `{bad}`");
        }
        assert_eq!(app::Route::parse("run:run_1"), Some(app::Route::Run("run_1".into())));
        assert_eq!(app::Route::parse("dataset:ds_1"), Some(app::Route::Dataset("ds_1".into())));
        assert_eq!(
            app::Route::parse("bench-entry:bn_1/be_1"),
            Some(app::Route::BenchEntry("bn_1".into(), "be_1".into()))
        );
    }

    #[test]
    fn headless_requests_fail_closed_on_invalid_scenario_or_open() {
        for ok in [
            &["--scenario", "overview+ligth"][..],
            &["--open", "run:"],
            &["--scenario", "overview+light", "--shot", "a.png"],
            &["--open", "run:run_1", "--shot", "a.png"],
            &["--open", "new-run", "--shot", "a.png"],
            &[
                "--scenario",
                "overview",
                "--shot",
                "a.png",
                "--width",
                "20000",
                "--height",
                "800",
                "--scale",
                "0.5",
            ],
        ] {
            assert!(headless_arg_errors(ok).is_empty(), "{ok:?}");
        }
        for bad in [
            &["--scenario", "overview+ligth", "--shot", "a.png"][..],
            &["--scenario", "nope", "--shot", "a.png"],
            &["--scenario", "--shot", "a.png"],
            &["--scenario", "overview+ligth", "--bench-frames", "2"],
            &["--open", "run:", "--shot", "a.png"],
            &["--open", "--shot", "a.png"],
            &["--server", "--shot", "a.png"],
            &["--theme", "--shot", "a.png"],
            &["--bench-frames", "2", "--shot-time"],
            &["--bench-frames", "2", "--server"],
            &["--width", "banana", "--shot", "a.png"],
            &["--width", "NaN", "--shot", "a.png"],
            &["--height", "-5", "--bench-frames", "2"],
        ] {
            assert!(!headless_arg_errors(bad).is_empty(), "{bad:?}");
        }
        let combined =
            headless_arg_errors(&["--scenario", "overview+ligth", "--shot", "a.png", "--bench-frames", "1"]);
        assert!(
            combined.iter().any(|e| e.contains("--shot") && e.contains("--bench-frames")),
            "{combined:?}"
        );
        assert!(combined.iter().any(|e| e.contains("unknown modifier")), "{combined:?}");
    }
}

//! Persistent window bounds and user preferences stored in `desktop.json` (`$FOLO_DESKTOP_STATE`).

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::theme::{ModePref, ThemePrefs};

/// Persisted app state; all fields are optional for forward/backward compatibility.
#[derive(Serialize, Deserialize, Default, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct State {
    pub window: Option<Placement>,
    pub theme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dark_theme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub light_theme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spawn_server: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reduce_motion: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sidebar_collapsed: Option<bool>,
}

/// Restored logical window bounds, presentation mode, and display UUID.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Placement {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    #[serde(default)]
    pub mode: WindowMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum WindowMode {
    #[default]
    Windowed,
    Maximized,
    Fullscreen,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    fn intersection(&self, o: &Rect) -> Option<Rect> {
        let (x0, y0) = (self.x.max(o.x), self.y.max(o.y));
        let (x1, y1) = ((self.x + self.width).min(o.x + o.width), (self.y + self.height).min(o.y + o.height));
        (x1 > x0 && y1 > y0).then_some(Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 })
    }
}

const GRAB_WIDTH: f32 = 96.;

/// Whether this launch reads and writes `desktop.json` (disabled for screenshots/fixed sizes).
pub fn remembers(scenario: bool, size_given: bool) -> bool {
    !scenario && !size_given
}

/// Preserve the last drawn mode when closed while minimized (minimized windows report `Windowed`).
pub fn closing_mode(reported: WindowMode, shown: WindowMode) -> WindowMode {
    match reported {
        WindowMode::Windowed => shown,
        other => other,
    }
}

/// `$FOLO_DESKTOP_STATE`, else `desktop.json` in FOLO's home folder.
pub fn path() -> PathBuf {
    match std::env::var_os("FOLO_DESKTOP_STATE") {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => folo_api::weights::home_dir().join("desktop.json"),
    }
}

pub fn load(path: &Path) -> State {
    std::fs::read(path).ok().map(|b| parse(&b)).unwrap_or_default()
}

/// Parse field-by-field so one unreadable or future field is dropped without losing the rest.
fn parse(bytes: &[u8]) -> State {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes) else { return State::default() };
    fn field<T: serde::de::DeserializeOwned>(v: &serde_json::Value, key: &str) -> Option<T> {
        v.get(key).cloned().and_then(|x| serde_json::from_value(x).ok())
    }
    let window = v.get("window").and_then(|w| {
        Some(Placement {
            x: field(w, "x")?,
            y: field(w, "y")?,
            width: field(w, "width")?,
            height: field(w, "height")?,
            mode: field(w, "mode").unwrap_or_default(),
            display: field(w, "display"),
        })
    });
    State {
        window,
        theme: field(&v, "theme"),
        dark_theme: field(&v, "dark_theme"),
        light_theme: field(&v, "light_theme"),
        spawn_server: field(&v, "spawn_server"),
        server_url: field(&v, "server_url"),
        reduce_motion: field(&v, "reduce_motion"),
        sidebar_collapsed: field(&v, "sidebar_collapsed"),
    }
}

impl State {
    pub fn theme_prefs(&self) -> ThemePrefs {
        let d = ThemePrefs::default();
        ThemePrefs {
            mode: self.theme.as_deref().and_then(ModePref::parse).unwrap_or(d.mode),
            dark: self.dark_theme.clone().unwrap_or(d.dark),
            light: self.light_theme.clone().unwrap_or(d.light),
        }
    }

    pub fn set_theme_prefs(&mut self, prefs: &ThemePrefs) {
        (self.theme, self.dark_theme, self.light_theme) =
            (Some(prefs.mode.as_str().into()), Some(prefs.dark.clone()), Some(prefs.light.clone()));
    }
}

/// Write `state` atomically via a sibling temp file renamed over `path`.
pub fn save(path: &Path, state: &State) -> io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp);
    let json = serde_json::to_vec_pretty(state).map_err(io::Error::other)?;
    let written = std::fs::write(&tmp, json).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Pick the display index and clamped bounds for a saved window (`displays[primary]` is primary).
pub fn place(
    saved: Rect,
    displays: &[Rect],
    primary: usize,
    remembered: Option<usize>,
    bar: f32,
) -> (usize, Rect) {
    let title = Rect { height: bar.min(saved.height), ..saved };
    let grab = |d: &Rect| {
        let part = title.intersection(d)?;
        (part.width >= GRAB_WIDTH.min(saved.width) && part.height >= title.height / 2.).then_some(part.width)
    };
    let on = remembered.filter(|&i| displays.get(i).and_then(grab).is_some()).or_else(|| {
        displays
            .iter()
            .enumerate()
            .filter_map(|(i, d)| Some((i, grab(d)?)))
            .max_by(|a, b| {
                a.1.total_cmp(&b.1).then((a.0 == primary).cmp(&(b.0 == primary))).then(b.0.cmp(&a.0))
            })
            .map(|(i, _)| i)
    });
    let index = on.unwrap_or(primary.min(displays.len().saturating_sub(1)));
    let Some(d) = displays.get(index) else { return (0, saved) };
    let (width, height) = (saved.width.min(d.width), saved.height.min(d.height));
    let rect = match on {
        Some(_) => Rect {
            x: saved.x.max(d.x - width / 2. + 1.).min(d.x + d.width - width / 2. - 1.),
            y: saved.y.max(d.y - bar / 2.).min(d.y + d.height - height / 2. - 1.),
            width,
            height,
        },
        None => Rect { x: d.x + (d.width - width) / 2., y: d.y + (d.height - height) / 2., width, height },
    };
    (index, rect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    const BAR: f32 = 40.;
    const MIXED: [Rect; 2] = [
        Rect { x: 0., y: 0., width: 2560., height: 1440. },
        Rect { x: 1280., y: 0., width: 1920., height: 1080. },
    ];
    fn r(x: f32, y: f32, width: f32, height: f32) -> Rect {
        Rect { x, y, width, height }
    }

    #[test]
    fn persistence_round_trips_tolerates_bad_fields_and_preserves_display() {
        assert!(remembers(false, false) && !remembers(true, false) && !remembers(false, true));
        assert_eq!(closing_mode(WindowMode::Windowed, WindowMode::Maximized), WindowMode::Maximized);
        assert_eq!(closing_mode(WindowMode::Fullscreen, WindowMode::Maximized), WindowMode::Fullscreen);

        // Partial bad fields only drop themselves.
        let s =
            parse(br#"{"window":{"x":5,"y":6,"width":1300,"height":810,"mode":"sideways"},"theme":"light"}"#);
        let w = s.window.unwrap();
        assert_eq!((s.theme.as_deref(), w.x, w.y, w.mode), (Some("light"), 5., 6., WindowMode::Windowed));
        let s =
            parse(br#"{"window":{"x":"a","y":2,"width":3,"height":4},"theme":"light","spawn_server":"yes"}"#);
        assert_eq!((s.window, s.theme.as_deref(), s.spawn_server), (None, Some("light"), None));
        assert_eq!(
            parse(br#"{"theme":42,"reduce_motion":true}"#),
            State { reduce_motion: Some(true), ..State::default() }
        );
        assert_eq!((parse(b"{not json"), parse(b"[1,2]")), (State::default(), State::default()));

        let dir = TestDir::new("desktop-state");
        let path = dir.path().join("nested").join("desktop.json");
        assert_eq!(load(&path), State::default());
        let state = State {
            window: Some(Placement {
                x: 10.,
                y: -20.5,
                width: 1400.,
                height: 900.,
                mode: WindowMode::Maximized,
                display: Some("display-uuid".into()),
            }),
            theme: Some("system".into()),
            dark_theme: Some("midnight".into()),
            light_theme: Some("gone-custom".into()),
            spawn_server: Some(false),
            server_url: Some("http://10.0.0.5:7878".into()),
            reduce_motion: Some(true),
            sidebar_collapsed: Some(true),
        };
        save(&path, &state).unwrap();
        assert_eq!(load(&path), state);
        let prefs = load(&path).theme_prefs();
        assert_eq!(
            (prefs.mode, prefs.dark.as_str(), prefs.light.as_str()),
            (ModePref::System, "midnight", "gone-custom")
        );
        let mut again = State::default();
        again.set_theme_prefs(&prefs);
        assert_eq!(again.theme_prefs(), prefs);
        for junk in ["", "{", "[1,2]", "null", "{\"window\": {\"x\": \"left\"}}"] {
            std::fs::write(&path, junk).unwrap();
            assert_eq!(load(&path), State::default(), "{junk:?}");
        }
        std::fs::write(&path, r#"{"window":{"x":1,"y":2,"width":3,"height":4},"later":true}"#).unwrap();
        assert_eq!(
            load(&path).window,
            Some(Placement {
                x: 1.,
                y: 2.,
                width: 3.,
                height: 4.,
                mode: WindowMode::Windowed,
                display: None
            })
        );
    }

    #[test]
    fn window_placement_handles_multi_display_offscreen_oversized_and_ties() {
        let displays = [r(0., 0., 2560., 1400.), r(2560., 0., 1920., 1080.)];
        let (w, up, w2) =
            (r(300., 200., 1280., 800.), r(100., -10., 1280., 800.), r(3500., 100., 1280., 800.));
        assert_eq!(
            (
                place(w, &displays, 0, None, BAR),
                place(up, &displays, 0, None, BAR),
                place(w2, &displays, 0, None, BAR)
            ),
            ((0, w), (0, up), (1, w2))
        );
        assert_eq!(
            place(r(3900., 100., 1280., 800.), &displays, 0, None, BAR),
            (1, r(3839., 100., 1280., 800.))
        );
        assert_eq!(
            (
                place(r(2000., 100., 1280., 800.), &displays, 0, None, BAR).0,
                place(r(1800., 100., 1280., 800.), &displays, 0, None, BAR).0
            ),
            (1, 0)
        );

        // Off-screen centers on primary; oversized shrinks to fit; empty displays keeps bounds.
        let neg = [r(-1920., 0., 1920., 1080.), r(0., 0., 2560., 1440.)];
        let centred = r(640., 320., 1280., 800.);
        assert_eq!(place(r(5000., 300., 1280., 800.), &neg, 1, None, BAR), (1, centred));
        assert_eq!(place(r(100., -500., 1280., 800.), &neg, 1, None, BAR).1, centred);
        assert_eq!(
            place(r(-3000., 0., 2000., 1200.), &[r(0., 0., 1366., 768.)], 0, None, BAR),
            (0, r(0., 0., 1366., 768.))
        );
        assert_eq!(place(r(1., 2., 3., 4.), &[], 0, None, BAR), (0, r(1., 2., 3., 4.)));

        // Mixed scales & remembered display fallback & tie breaking.
        let (m1, m2) = (r(1400., 100., 1000., 1200.), r(1400., 100., 800., 500.));
        assert_eq!(
            (place(m1, &MIXED, 0, Some(0), BAR), place(m2, &MIXED, 0, Some(1), BAR)),
            ((0, m1), (1, m2))
        );
        let d2 = [r(0., 0., 2560., 1440.), r(2560., 0., 1280., 720.)];
        assert_eq!((place(w, &d2, 0, Some(1), BAR), place(w, &d2, 0, Some(5), BAR)), ((0, w), (0, w)));
        assert_eq!(place(r(9000., 0., 1280., 800.), &d2, 0, Some(1), BAR), (0, centred));
        let three = [MIXED[0], MIXED[1], r(-1920., 0., 1920., 1080.)];
        assert_eq!(
            (
                place(m2, &MIXED, 0, None, BAR).0,
                place(m2, &MIXED, 1, None, BAR).0,
                place(m2, &three, 2, None, BAR).0
            ),
            (0, 1, 0)
        );
    }
}

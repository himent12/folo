//! The active theme and catalog, built from `design/tokens.json` (shared with FOLO Studio; design/THEMES.md).

use std::io::Read;
use std::path::{Path, PathBuf};

use folo_ui::{App, BoxShadow, Global, Hsla, Rgba, point, px};

pub mod custom;
mod name_chars;

#[allow(dead_code, clippy::all)]
pub mod tokens {
    use super::{Mode, rgba32};
    use folo_ui::Hsla;
    include!(concat!(env!("OUT_DIR"), "/tokens.rs"));
}

pub use tokens::{Colors, TypeStep, layout, radius, size, space, ty};

/// Compatibility re-exports for `crate::theme::catalog::*`.
pub mod catalog {
    pub use super::{custom_folder, display_path};
}

pub const SANS: &str = "Geist";
pub const MONO: &str = "Geist Mono";
const MAX_FILE: u64 = 1 << 20;

/// `0xRRGGBBAA` to a colour.
pub fn rgba32(v: u32) -> Hsla {
    folo_ui::rgba(v).into()
}

/// Replace `c`'s alpha with `a`.
pub fn alpha(c: Hsla, a: f32) -> Hsla {
    Hsla { a, ..c }
}

/// Scale `c`'s own opacity by `f` (for translucent tokens such as `line.*`).
pub fn fade(c: Hsla, f: f32) -> Hsla {
    Hsla { a: c.a * f, ..c }
}

/// Composite `top` over `base` (both may be translucent).
pub fn over(base: Hsla, top: Hsla) -> Hsla {
    let (b, t): (Rgba, Rgba) = (base.into(), top.into());
    let a = t.a + b.a * (1.0 - t.a);
    if a <= 0.0 {
        return base;
    }
    let ch = |tc: f32, bc: f32| (tc * t.a + bc * b.a * (1.0 - t.a)) / a;
    Rgba { r: ch(t.r, b.r), g: ch(t.g, b.g), b: ch(t.b, b.b), a }.into()
}

/// A resolved mode: what the app shows now (`ModePref` holds the user's choice, including System).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Dark,
    Light,
}

impl Mode {
    /// The mode's default theme id (`"dark"` or `"light"`).
    pub fn default_theme(self) -> &'static str {
        match self {
            Mode::Dark => "dark",
            Mode::Light => "light",
        }
    }

    /// `"dark"` or `"light"`.
    pub fn as_str(self) -> &'static str {
        self.default_theme()
    }
}

/// Inline ASCII theme id (1–40 chars of `a-z`, `0-9`, `-`), keeping [`Theme`] `Copy`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ThemeId {
    len: u8,
    bytes: [u8; ThemeId::MAX],
}

impl ThemeId {
    pub const MAX: usize = 40;

    /// Returns `None` unless `id` is 1–40 of `a-z`, `0-9`, `-`, starting with a letter or digit.
    pub fn new(id: &str) -> Option<Self> {
        let ok = !id.is_empty()
            && id.len() <= Self::MAX
            && !id.starts_with('-')
            && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        ok.then(|| {
            let mut bytes = [0; Self::MAX];
            bytes[..id.len()].copy_from_slice(id.as_bytes());
            Self { len: id.len() as u8, bytes }
        })
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or_default()
    }
}

impl std::fmt::Debug for ThemeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

/// The active theme: resolved mode, theme id, and colour palette.
#[derive(Clone, Copy, Debug)]
pub struct Theme {
    pub mode: Mode,
    pub id: ThemeId,
    pub c: Colors,
}

impl std::ops::Deref for Theme {
    type Target = Colors;
    fn deref(&self) -> &Colors {
        &self.c
    }
}

/// Where a class colour sits: on a photo, or on a panel of the app's own chrome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Photo,
    Panel,
}

impl Theme {
    /// The mode's default built-in theme (Dark or Light).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(mode: Mode) -> Self {
        Self::builtin(mode.default_theme()).expect("tokens.json has the default themes (build.rs checks)")
    }

    /// Look up a built-in theme by `id`.
    pub fn builtin(id: &str) -> Option<Self> {
        let b = tokens::THEMES.iter().find(|b| b.id == id)?;
        Some(Self { mode: b.mode, id: ThemeId::new(b.id)?, c: (b.colors)() })
    }

    pub fn is_dark(&self) -> bool {
        self.mode == Mode::Dark
    }

    /// Subtle shading past the latest sample. Preserve the theme's translucent hover tint.
    pub fn chart_future(&self) -> Hsla {
        fade(self.bg_hover, 0.42)
    }

    /// Class `i`'s colour for `surface`: raw palette on photos, darkened stroke on light panels.
    pub fn class_on(&self, i: u32, surface: Surface) -> Hsla {
        match surface {
            Surface::Photo => self.class(i),
            Surface::Panel => self.class_stroke(i),
        }
    }

    /// Class colour for thin strokes on a panel (darkened in light mode for ≥ 3:1 contrast).
    pub fn class_stroke(&self, i: u32) -> Hsla {
        let c = self.class(i);
        if self.is_dark() { c } else { over(c, alpha(rgba32(0x000000FF), 0.38)) }
    }

    /// Near-black or white text, whichever has higher WCAG contrast on `bg`.
    pub fn readable_on(&self, bg: Hsla) -> Hsla {
        let (dark, light) = (rgba32(0x0A0B0DFF), rgba32(0xFFFFFFFF));
        if contrast(bg, dark) >= contrast(bg, light) { dark } else { light }
    }

    /// Accent colour for non-text fills (olive `accent.line` in light mode for ≥ 3:1 contrast).
    pub fn accent_fill(&self) -> Hsla {
        if self.is_dark() { self.accent_solid } else { self.accent_line }
    }

    /// Text on [`Self::accent_fill`]: `accent.on`, or `text.inverse` in light mode when more readable.
    pub fn on_accent_fill(&self) -> Hsla {
        let fill = self.accent_fill();
        if !self.is_dark() && contrast(self.text_inverse, fill) > contrast(self.accent_on, fill) {
            self.text_inverse
        } else {
            self.accent_on
        }
    }

    /// Detection class `i` (theme independent: boxes sit on photos).
    pub fn class(&self, i: u32) -> Hsla {
        rgba32(tokens::CLASS_PALETTE[i as usize % tokens::CLASS_PALETTE.len()])
    }

    fn shadow(
        &self,
        dark: &[(f32, f32, f32, f32, u32)],
        light: &[(f32, f32, f32, f32, u32)],
    ) -> Vec<BoxShadow> {
        (if self.is_dark() { dark } else { light })
            .iter()
            .map(|&(x, y, blur, spread, c)| BoxShadow {
                color: rgba32(c),
                offset: point(px(x), px(y)),
                blur_radius: px(blur),
                spread_radius: px(spread),
            })
            .collect()
    }

    /// Elevation for menus, popovers, the palette and dialogs.
    pub fn shadow_lg(&self) -> Vec<BoxShadow> {
        self.shadow(tokens::shadow::DARK_LG, tokens::shadow::LIGHT_LG)
    }

    pub fn shadow_md(&self) -> Vec<BoxShadow> {
        self.shadow(tokens::shadow::DARK_MD, tokens::shadow::LIGHT_MD)
    }

    pub fn shadow_sm(&self) -> Vec<BoxShadow> {
        self.shadow(tokens::shadow::DARK_SM, tokens::shadow::LIGHT_SM)
    }

    /// Loss component colours `(box, cls, dfl, total)`.
    pub fn loss_colors(&self) -> [Hsla; 4] {
        let s = self.chart_series;
        [s[1], s[4], s[3], self.text_primary]
    }
}

/// WCAG relative luminance of `c` (alpha ignored).
pub fn luminance(c: Hsla) -> f32 {
    let c: Rgba = c.into();
    let f = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b)
}

/// WCAG contrast ratio of two opaque colours.
pub fn contrast(a: Hsla, b: Hsla) -> f32 {
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

impl Global for Theme {}

/// The active theme (copied out so callers don't hold a borrow of the app).
pub fn theme(cx: &App) -> Theme {
    *cx.global::<Theme>()
}

/// User mode preference: Dark, Light, or System (follows OS appearance live).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModePref {
    Dark,
    Light,
    System,
}

impl ModePref {
    /// Parse `"dark"`, `"light"`, or `"system"`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            "system" => Some(Self::System),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
            Self::System => "system",
        }
    }
}

impl From<Mode> for ModePref {
    fn from(m: Mode) -> Self {
        match m {
            Mode::Dark => Self::Dark,
            Mode::Light => Self::Light,
        }
    }
}

/// Stored user theme preference: mode and per-mode theme ids (unknown ids stay stored).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThemePrefs {
    pub mode: ModePref,
    pub dark: String,
    pub light: String,
}

impl Default for ThemePrefs {
    fn default() -> Self {
        Self {
            mode: ModePref::Dark,
            dark: Mode::Dark.default_theme().into(),
            light: Mode::Light.default_theme().into(),
        }
    }
}

impl ThemePrefs {
    /// Effective mode given current OS appearance (`system_dark`).
    pub fn mode_now(&self, system_dark: bool) -> Mode {
        match self.mode {
            ModePref::Dark => Mode::Dark,
            ModePref::Light => Mode::Light,
            ModePref::System if system_dark => Mode::Dark,
            ModePref::System => Mode::Light,
        }
    }

    /// Stored theme id for `mode`.
    pub fn slot(&self, mode: Mode) -> &str {
        match mode {
            Mode::Dark => &self.dark,
            Mode::Light => &self.light,
        }
    }

    /// Pick theme `id` for `mode`, switching active mode unless `System`.
    pub fn pick(&mut self, mode: Mode, id: &str) {
        *match mode {
            Mode::Dark => &mut self.dark,
            Mode::Light => &mut self.light,
        } = id.to_string();
        if self.mode != ModePref::System {
            self.mode = mode.into();
        }
    }

    /// Toggle to the opposite explicit mode (Dark/Light).
    pub fn toggle(&mut self, system_dark: bool) {
        self.mode = match self.mode_now(system_dark) {
            Mode::Dark => ModePref::Light,
            Mode::Light => ModePref::Dark,
        };
    }

    /// Apply `--theme`: a mode name or a theme id in `catalog`. Returns `false` if unrecognized.
    pub fn apply_arg(&mut self, arg: &str, catalog: &Catalog) -> bool {
        if let Some(m) = ModePref::parse(arg) {
            self.mode = m;
        } else if let Some(e) = catalog.get(arg) {
            let mode = e.mode;
            self.pick(mode, arg);
            self.mode = mode.into();
        } else {
            return false;
        }
        true
    }
}

/// One selectable theme entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ThemeEntry {
    pub id: String,
    pub name: String,
    pub mode: Mode,
    pub description: String,
    pub colors: Colors,
    pub custom: bool,
    /// Built-in base id for custom themes; empty for built-ins.
    pub base: String,
    /// Source filename for custom themes; empty for built-ins.
    pub file: String,
}

impl ThemeEntry {
    pub fn theme(&self) -> Theme {
        Theme { mode: self.mode, id: ThemeId::new(&self.id).expect("theme ids are valid"), c: self.colors }
    }
}

/// A custom theme file that failed to load or validate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failed {
    pub file: String,
    pub error: String,
}

/// Built-in themes in tokens.json order followed by custom themes sorted by name.
#[derive(Clone, Debug)]
pub struct Catalog {
    entries: Vec<ThemeEntry>,
    pub folder: Option<PathBuf>,
    pub failed: Vec<Failed>,
}

impl Default for Catalog {
    fn default() -> Self {
        Self::builtin()
    }
}

/// Format `path` with platform separators.
pub fn display_path(path: &Path) -> String {
    path.components().collect::<PathBuf>().display().to_string()
}

/// `<FOLO_HOME or ~/.folo>/themes`.
pub fn custom_folder() -> PathBuf {
    folo_api::weights::home_dir().join("themes")
}

impl Catalog {
    /// Built-in themes only.
    pub fn builtin() -> Self {
        let entries = tokens::THEMES
            .iter()
            .map(|b| ThemeEntry {
                id: b.id.into(),
                name: b.name.into(),
                mode: b.mode,
                description: b.description.into(),
                colors: (b.colors)(),
                custom: false,
                base: String::new(),
                file: String::new(),
            })
            .collect();
        Self { entries, folder: None, failed: Vec::new() }
    }

    #[cfg(test)]
    pub fn with_custom(custom: Vec<custom::CustomTheme>) -> Self {
        Self::with_files(custom.into_iter().map(|t| (String::new(), t)).collect())
    }

    fn with_files(custom: Vec<(String, custom::CustomTheme)>) -> Self {
        let mut c = Self::builtin();
        let mut extra: Vec<ThemeEntry> = Vec::new();
        for (file, t) in custom {
            extra.retain(|e| e.id != t.id);
            extra.push(ThemeEntry {
                id: t.id,
                name: t.name,
                mode: t.mode,
                description: t.description,
                colors: t.colors,
                custom: true,
                base: t.base,
                file,
            });
        }
        // Code-point order of lower-cased name, then id (matches Studio's themeCatalog).
        extra.sort_by_cached_key(|e| (e.name.to_lowercase(), e.id.clone()));
        c.entries.extend(extra);
        c
    }

    /// Load built-ins plus every valid `*.json` in `folder` (in filename order).
    pub fn load(folder: &Path) -> Self {
        let (mut themes, mut failed) = (Vec::new(), Vec::new());
        match std::fs::read_dir(folder) {
            Ok(dir) => {
                let mut files: Vec<PathBuf> = dir
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
                    .collect();
                files.sort();
                for p in files {
                    let file = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    match read_theme(&p) {
                        Ok(t) => themes.push((file, t)),
                        Err(error) => failed.push(Failed { file, error }),
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                failed.push(Failed { file: String::new(), error: format!("couldn't read the folder: {e}") })
            }
        }
        let mut c = Self::with_files(themes);
        c.folder = Some(folder.to_path_buf());
        c.failed = failed;
        c
    }

    pub fn entries(&self) -> &[ThemeEntry] {
        &self.entries
    }

    pub fn of_mode(&self, mode: Mode) -> impl Iterator<Item = &ThemeEntry> {
        self.entries.iter().filter(move |e| e.mode == mode)
    }

    pub fn get(&self, id: &str) -> Option<&ThemeEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    #[cfg(test)]
    pub fn custom_count(&self) -> usize {
        self.custom().count()
    }

    pub fn custom(&self) -> impl Iterator<Item = &ThemeEntry> {
        self.entries.iter().filter(|e| e.custom)
    }

    /// Summary tags for a custom theme (`["Dark", "based on Midnight"]`, omitting default bases).
    pub fn facts(&self, e: &ThemeEntry) -> Vec<String> {
        let mut facts = vec![if e.mode == Mode::Dark { "Dark" } else { "Light" }.to_string()];
        if let Some(base) = self.get(&e.base).filter(|b| !b.custom && b.id != e.mode.default_theme()) {
            facts.push(format!("based on {}", base.name));
        }
        facts
    }

    /// Entry shown for `mode`: the stored id if present in `mode`, else the mode's default.
    pub fn entry_for(&self, prefs: &ThemePrefs, mode: Mode) -> &ThemeEntry {
        let id = prefs.slot(mode);
        self.of_mode(mode)
            .find(|e| e.id == id)
            .or_else(|| self.get(mode.default_theme()))
            .expect("the default themes are built in")
    }

    /// Resolve `prefs` into the active [`Theme`] given OS appearance `system_dark`.
    pub fn resolve(&self, prefs: &ThemePrefs, system_dark: bool) -> Theme {
        self.entry_for(prefs, prefs.mode_now(system_dark)).theme()
    }
}

/// Read and parse one theme file, stopping one byte past [`MAX_FILE`].
pub(super) fn read_theme(path: &Path) -> Result<custom::CustomTheme, String> {
    let io_err = |e| format!("(file): couldn't read ({e})");
    let mut bytes = Vec::new();
    std::fs::File::open(path).map_err(io_err)?.take(MAX_FILE + 1).read_to_end(&mut bytes).map_err(io_err)?;
    if bytes.len() as u64 > MAX_FILE {
        return Err("(file): larger than 1 MB; not a theme".into());
    }
    custom::parse_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    fn all_builtin() -> Vec<Theme> {
        tokens::THEMES.iter().map(|b| Theme::builtin(b.id).unwrap()).collect()
    }

    fn custom_json(id: &str, name: &str, mode: &str) -> String {
        format!(
            r##"{{"folo_theme": 1, "id": "{id}", "name": "{name}", "mode": "{mode}", "color": {{"bg": {{"app": "#010203"}}}}}}"##
        )
    }

    fn write_file(folder: &Path, name: &str, body: impl AsRef<[u8]>) {
        std::fs::write(folder.join(name), body).unwrap();
    }

    #[test]
    fn planned_epochs_keep_series_labels_legible() {
        for t in all_builtin() {
            let background = over(t.bg_inset, t.chart_future());
            for ink in [t.chart_text[1], t.chart_text[4], t.chart_text[3], t.text_primary] {
                let ratio = contrast(ink, background);
                assert!(ratio >= 4.5, "{:?} loss labels on planned epochs: {ratio}", t.id);
            }
        }
    }

    #[test]
    fn text_and_control_lines_meet_contrast_on_every_surface() {
        for t in all_builtin() {
            for surface in [t.bg_app, t.bg_panel, t.bg_raised, t.bg_overlay] {
                assert!(contrast(t.text_primary, surface) >= 7.0, "{:?} primary", t.id);
                assert!(contrast(t.text_secondary, surface) >= 4.5, "{:?} secondary", t.id);
                assert!(contrast(t.text_tertiary, surface) >= 3.0, "{:?} tertiary", t.id);
                assert!(contrast(t.accent_text, surface) >= 4.5, "{:?} accent text", t.id);
            }
            assert!(contrast(t.accent_on, t.accent_solid) >= 7.0, "{:?} on-accent", t.id);
            for (name, bg) in [
                ("app", t.bg_app),
                ("panel", t.bg_panel),
                ("raised", t.bg_raised),
                ("overlay", t.bg_overlay),
                ("inset", t.bg_inset),
            ] {
                let c = contrast(over(bg, t.line_control), bg);
                assert!(c >= 3.0, "{:?} line.control on {name}: {c:.2}:1", t.id);
            }
            assert!(contrast(t.on_accent_fill(), t.accent_fill()) >= 4.5, "{:?} on_accent_fill", t.id);
        }
        let light = Theme::new(Mode::Light);
        assert_eq!(light.on_accent_fill(), light.accent_on);
        let hc = Theme::builtin("contrast-light").unwrap();
        assert_eq!(hc.on_accent_fill(), hc.text_inverse);
        let r: Rgba = over(rgba32(0x000000FF), rgba32(0xFFFFFF80)).into();
        assert!((r.r - 0.502).abs() < 0.01 && (r.a - 1.0).abs() < 1e-4);
    }

    #[test]
    fn status_text_meets_aa_on_every_surface_and_tint() {
        let mut failures = Vec::new();
        for t in all_builtin() {
            let surfaces = [
                ("app", t.bg_app),
                ("panel", t.bg_panel),
                ("raised", t.bg_raised),
                ("overlay", t.bg_overlay),
                ("inset", t.bg_inset),
                ("panel+hover", over(t.bg_panel, t.bg_hover)),
                ("panel+selected", over(t.bg_panel, t.bg_selected)),
            ];
            for (name, text, tint) in [
                ("success", t.success_text, t.success_muted),
                ("warning", t.warning_text, t.warning_muted),
                ("danger", t.danger_text, t.danger_muted),
                ("info", t.info_text, t.info_muted),
                ("accent", t.accent_text, t.accent_muted),
            ] {
                for (where_, bg) in surfaces {
                    let mut check = |on: &str, fill: Hsla| {
                        let c = contrast(text, fill);
                        if c < 4.5 {
                            failures.push(format!("{:?} {name} text on {on}: {c:.2}:1", t.id));
                        }
                    };
                    check(where_, bg);
                    if where_ != "inset" || name == "danger" {
                        check(&format!("{where_}+{name} tint"), over(bg, tint));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "status text below 4.5:1:\n{}", failures.join("\n"));
    }

    #[test]
    fn builtins_mode_slot_and_arg_rules() {
        let c = Catalog::builtin();
        let ids: Vec<&str> = c.entries().iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["dark", "midnight", "dim", "contrast-dark", "light", "paper", "contrast-light"]);
        assert_eq!(
            (
                c.of_mode(Mode::Dark).next().unwrap().id.as_str(),
                c.of_mode(Mode::Light).next().unwrap().id.as_str()
            ),
            ("dark", "light")
        );
        assert_eq!(c.get("dark").unwrap().colors, tokens::theme_dark());
        assert_eq!(Theme::new(Mode::Light).id.as_str(), "light");

        let mut p = ThemePrefs::default();
        assert_eq!((p.mode, p.dark.as_str(), p.light.as_str()), (ModePref::Dark, "dark", "light"));
        p.pick(Mode::Light, "paper");
        assert_eq!((p.mode, p.light.as_str()), (ModePref::Light, "paper"));
        p.pick(Mode::Dark, "midnight");
        assert_eq!((p.mode, p.dark.as_str(), p.light.as_str()), (ModePref::Dark, "midnight", "paper"));
        p.mode = ModePref::System;
        p.pick(Mode::Light, "contrast-light");
        assert_eq!(p.mode, ModePref::System);
        assert_eq!(
            (c.resolve(&p, true).id.as_str(), c.resolve(&p, false).id.as_str(), c.resolve(&p, false).mode),
            ("midnight", "contrast-light", Mode::Light)
        );
        p.toggle(true);
        assert_eq!(p.mode, ModePref::Light);
        p.toggle(true);
        assert_eq!((p.mode, p.mode_now(false)), (ModePref::Dark, Mode::Dark));

        let unknown = ThemePrefs { mode: ModePref::Dark, dark: "gone".into(), light: "midnight".into() };
        assert_eq!(
            (
                c.resolve(&unknown, false).id.as_str(),
                c.entry_for(&unknown, Mode::Light).id.as_str(),
                unknown.dark.as_str()
            ),
            ("dark", "light", "gone")
        );
        let back = Catalog::with_custom(vec![custom::parse(&custom_json("gone", "Gone", "dark")).unwrap()]);
        assert_eq!(
            (back.resolve(&unknown, false).id.as_str(), back.resolve(&unknown, false).c.bg_app),
            ("gone", rgba32(0x010203FF))
        );

        let with_night =
            Catalog::with_custom(vec![custom::parse(&custom_json("night", "Night", "dark")).unwrap()]);
        let mut a = ThemePrefs { mode: ModePref::System, ..Default::default() };
        assert!(a.apply_arg("midnight", &with_night) && a.mode == ModePref::Dark && a.dark == "midnight");
        assert!(
            a.apply_arg("paper", &with_night)
                && (a.mode, a.light.as_str(), a.dark.as_str()) == (ModePref::Light, "paper", "midnight")
        );
        assert!(a.apply_arg("system", &with_night) && a.mode == ModePref::System);
        assert!(a.apply_arg("night", &with_night) && (a.mode, a.dark.as_str()) == (ModePref::Dark, "night"));
        let before = a.clone();
        assert!(!a.apply_arg("bogus", &with_night) && a == before);
    }

    #[test]
    fn folder_loading_sorting_bom_limits_and_paths() {
        let dir = TestDir::new("desktop-themes");
        let folder = dir.path().join("themes");
        assert_eq!(Catalog::load(&folder).custom_count(), 0);
        std::fs::create_dir_all(&folder).unwrap();
        write_file(&folder, "b.json", custom_json("zeta", "Zeta", "light"));
        write_file(&folder, "a.JSON", custom_json("alpha", "alpha", "dark"));
        write_file(&folder, "c.json", custom_json("alpha", "Alpha two", "dark"));
        write_file(
            &folder,
            "d.json",
            r##"{"folo_theme": 1, "id": "x", "name": "X", "mode": "dark", "color": {"bg": {"ap": "#000000"}}}"##,
        );
        write_file(&folder, "e.json", "{ nope");
        write_file(&folder, "notes.txt", "not a theme");
        let c = Catalog::load(&folder);
        let ids: Vec<&str> = c.entries().iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids[7..], ["alpha", "zeta"]);
        assert_eq!(
            (
                c.get("alpha").unwrap().name.as_str(),
                c.custom_count(),
                c.of_mode(Mode::Dark).last().unwrap().id.as_str()
            ),
            ("Alpha two", 2, "alpha")
        );
        assert_eq!(
            c.failed,
            [
                Failed { file: "d.json".into(), error: "color.bg.ap: not a colour token".into() },
                Failed { file: "e.json".into(), error: "(file): not valid JSON (line 1, column 3)".into() },
            ]
        );
        assert_eq!(
            (
                c.folder.as_deref(),
                c.get("alpha").unwrap().file.as_str(),
                c.get("zeta").unwrap().file.as_str()
            ),
            (Some(folder.as_path()), "c.json", "b.json")
        );
        assert_eq!(c.facts(c.get("zeta").unwrap()), ["Light"]);
        write_file(
            &folder,
            "f.json",
            r##"{"folo_theme": 1, "id": "n", "name": "N", "mode": "dark", "base": "midnight"}"##,
        );
        let c = Catalog::load(&folder);
        assert_eq!(c.facts(c.get("n").unwrap()), ["Dark", "based on Midnight"]);
        assert_eq!(c.custom().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["alpha", "n", "zeta"]);

        let names = ["😀 Smile", "\u{FF21}pple", "éclair", "Ember", "apple", "Same", "same"];
        let themes = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                custom::parse(&custom_json(&format!("t{}", names.len() - i), name, "dark")).unwrap()
            })
            .collect();
        assert_eq!(
            Catalog::with_custom(themes).custom().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["apple", "Ember", "same", "Same", "éclair", "\u{FF21}pple", "😀 Smile"]
        );

        let edge_dir = TestDir::new("desktop-themes-edge");
        let ef = edge_dir.path().join("themes");
        std::fs::create_dir_all(&ef).unwrap();
        write_file(&ef, "bom.json", format!("\u{feff}{}", custom_json("bom", "Bom", "dark")));
        write_file(
            &ef,
            "big.json",
            format!("{}{}", custom_json("big", "Big", "dark"), " ".repeat(MAX_FILE as usize)),
        );
        let mut edge = custom_json("edge", "Edge", "dark");
        edge.push_str(&" ".repeat(MAX_FILE as usize - edge.len()));
        assert_eq!(edge.len() as u64, MAX_FILE);
        write_file(&ef, "edge.json", edge);
        write_file(&ef, "system.json", custom_json("system", "System", "dark"));
        let ec = Catalog::load(&ef);
        assert_eq!(ec.custom().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["bom", "edge"]);
        assert_eq!(
            ec.failed,
            [
                Failed { file: "big.json".into(), error: "(file): larger than 1 MB; not a theme".into() },
                Failed { file: "system.json".into(), error: "id: \"system\" is reserved".into() },
            ]
        );
        let mut p = ThemePrefs::default();
        assert!(p.apply_arg("system", &ec) && p.mode == ModePref::System);

        let e = read_theme(edge_dir.path()).unwrap_err();
        assert!(e.starts_with("(file): couldn't read (") && e.ends_with(')'), "{e}");
        let shown = display_path(&Path::new("D:/folo-build/x").join("themes"));
        assert_eq!(shown, if cfg!(windows) { r"D:\folo-build\x\themes" } else { "D:/folo-build/x/themes" });
    }
}

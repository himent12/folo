//! Theme catalog and user selection rules (built-ins in tokens.json order, then custom themes).

use std::path::{Path, PathBuf};

use super::custom::{self, CustomTheme};
use super::tokens::THEMES;
use super::{Colors, Mode, Theme, ThemeId};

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

/// Maximum custom theme file size (1 MiB).
const MAX_FILE: u64 = 1 << 20;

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
        let entries = THEMES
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
    pub fn with_custom(custom: Vec<CustomTheme>) -> Self {
        Self::with_files(custom.into_iter().map(|t| (String::new(), t)).collect())
    }

    fn with_files(custom: Vec<(String, CustomTheme)>) -> Self {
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
        let mut facts = vec![match e.mode {
            Mode::Dark => "Dark".to_string(),
            Mode::Light => "Light".to_string(),
        }];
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
pub(super) fn read_theme(path: &Path) -> Result<CustomTheme, String> {
    use std::io::Read;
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

    fn custom(id: &str, name: &str, mode: &str) -> String {
        format!(
            r##"{{"folo_theme": 1, "id": "{id}", "name": "{name}", "mode": "{mode}", "color": {{"bg": {{"app": "#010203"}}}}}}"##
        )
    }

    fn write_file(folder: &Path, name: &str, body: impl AsRef<[u8]>) {
        std::fs::write(folder.join(name), body).unwrap();
    }

    #[test]
    fn builtins_keep_the_token_order_and_defaults_come_first() {
        let c = Catalog::builtin();
        let ids: Vec<&str> = c.entries().iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["dark", "midnight", "dim", "contrast-dark", "light", "paper", "contrast-light"]);
        assert_eq!(c.of_mode(Mode::Dark).next().unwrap().id, "dark");
        assert_eq!(c.of_mode(Mode::Light).next().unwrap().id, "light");
        assert_eq!(c.get("dark").unwrap().colors, super::super::tokens::theme_dark());
        assert_eq!(Theme::new(Mode::Light).id.as_str(), "light");
    }

    #[test]
    fn mode_and_slot_rules() {
        let mut p = ThemePrefs::default();
        assert_eq!((p.mode, p.dark.as_str(), p.light.as_str()), (ModePref::Dark, "dark", "light"));
        p.pick(Mode::Light, "paper");
        assert_eq!((p.mode, p.light.as_str()), (ModePref::Light, "paper"));
        p.pick(Mode::Dark, "midnight");
        assert_eq!((p.mode, p.dark.as_str(), p.light.as_str()), (ModePref::Dark, "midnight", "paper"));
        p.mode = ModePref::System;
        p.pick(Mode::Light, "contrast-light");
        assert_eq!(p.mode, ModePref::System);
        let c = Catalog::builtin();
        assert_eq!(c.resolve(&p, true).id.as_str(), "midnight");
        assert_eq!(c.resolve(&p, false).id.as_str(), "contrast-light");
        assert_eq!(c.resolve(&p, false).mode, Mode::Light);
        p.toggle(true);
        assert_eq!(p.mode, ModePref::Light);
        p.toggle(true);
        assert_eq!(p.mode, ModePref::Dark);
        assert_eq!(p.mode_now(false), Mode::Dark);
    }

    #[test]
    fn an_unknown_stored_id_shows_the_default_and_stays() {
        let p = ThemePrefs { mode: ModePref::Dark, dark: "gone".into(), light: "midnight".into() };
        let c = Catalog::builtin();
        assert_eq!(c.resolve(&p, false).id.as_str(), "dark");
        assert_eq!(c.entry_for(&p, Mode::Light).id, "light");
        assert_eq!(p.dark, "gone", "kept, so installing it again brings it back");
        let back = Catalog::with_custom(vec![custom::parse(&custom("gone", "Gone", "dark")).unwrap()]);
        assert_eq!(back.resolve(&p, false).id.as_str(), "gone");
        assert_eq!(back.resolve(&p, false).c.bg_app, super::super::rgba32(0x010203FF));
    }

    #[test]
    fn theme_argument_takes_a_mode_or_an_id() {
        let c = Catalog::with_custom(vec![custom::parse(&custom("night", "Night", "dark")).unwrap()]);
        let mut p = ThemePrefs { mode: ModePref::System, ..Default::default() };
        assert!(p.apply_arg("midnight", &c));
        assert_eq!((p.mode, p.dark.as_str()), (ModePref::Dark, "midnight"));
        assert!(p.apply_arg("paper", &c));
        assert_eq!((p.mode, p.light.as_str(), p.dark.as_str()), (ModePref::Light, "paper", "midnight"));
        assert!(p.apply_arg("system", &c));
        assert_eq!(p.mode, ModePref::System);
        assert!(p.apply_arg("night", &c));
        assert_eq!((p.mode, p.dark.as_str()), (ModePref::Dark, "night"));
        let before = p.clone();
        assert!(!p.apply_arg("bogus", &c));
        assert_eq!(p, before);
    }

    #[test]
    fn the_folder_loads_valid_files_and_names_the_failed_ones() {
        let dir = TestDir::new("desktop-themes");
        let folder = dir.path().join("themes");
        assert_eq!(Catalog::load(&folder).custom_count(), 0);
        std::fs::create_dir_all(&folder).unwrap();
        write_file(&folder, "b.json", custom("zeta", "Zeta", "light"));
        write_file(&folder, "a.JSON", custom("alpha", "alpha", "dark"));
        write_file(&folder, "c.json", custom("alpha", "Alpha two", "dark"));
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
        assert_eq!(c.get("alpha").unwrap().name, "Alpha two");
        assert_eq!(c.custom_count(), 2);
        assert_eq!(c.of_mode(Mode::Dark).last().unwrap().id, "alpha");
        assert_eq!(
            c.failed,
            [
                Failed { file: "d.json".into(), error: "color.bg.ap: not a colour token".into() },
                Failed { file: "e.json".into(), error: "(file): not valid JSON (line 1, column 3)".into() },
            ]
        );
        assert_eq!(c.folder.as_deref(), Some(folder.as_path()));
        assert_eq!(
            (c.get("alpha").unwrap().file.as_str(), c.get("zeta").unwrap().file.as_str()),
            ("c.json", "b.json")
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
    }

    #[test]
    fn custom_themes_sort_by_code_point_as_in_studio() {
        let names = ["😀 Smile", "\u{FF21}pple", "éclair", "Ember", "apple", "Same", "same"];
        let themes = names
            .iter()
            .enumerate()
            .map(|(i, name)| custom::parse(&custom(&format!("t{}", names.len() - i), name, "dark")).unwrap())
            .collect();
        let c = Catalog::with_custom(themes);
        let listed: Vec<&str> = c.custom().map(|e| e.name.as_str()).collect();
        assert_eq!(listed, ["apple", "Ember", "same", "Same", "éclair", "\u{FF21}pple", "😀 Smile"]);
    }

    #[test]
    fn a_byte_order_mark_is_skipped_and_large_or_reserved_files_are_refused() {
        let dir = TestDir::new("desktop-themes-edge");
        let folder = dir.path().join("themes");
        std::fs::create_dir_all(&folder).unwrap();
        write_file(&folder, "bom.json", format!("\u{feff}{}", custom("bom", "Bom", "dark")));
        write_file(
            &folder,
            "big.json",
            format!("{}{}", custom("big", "Big", "dark"), " ".repeat(MAX_FILE as usize)),
        );
        let mut edge = custom("edge", "Edge", "dark");
        edge.push_str(&" ".repeat(MAX_FILE as usize - edge.len()));
        assert_eq!(edge.len() as u64, MAX_FILE);
        write_file(&folder, "edge.json", edge);
        write_file(&folder, "system.json", custom("system", "System", "dark"));
        let c = Catalog::load(&folder);
        assert_eq!(c.custom().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["bom", "edge"]);
        assert_eq!(
            c.failed,
            [
                Failed { file: "big.json".into(), error: "(file): larger than 1 MB; not a theme".into() },
                Failed { file: "system.json".into(), error: "id: \"system\" is reserved".into() },
            ]
        );
        let mut p = ThemePrefs::default();
        assert!(p.apply_arg("system", &c));
        assert_eq!(p.mode, ModePref::System);
    }

    #[test]
    fn an_unreadable_file_says_so_as_the_js_readers_do() {
        let dir = TestDir::new("desktop-theme-unreadable");
        let e = read_theme(dir.path()).unwrap_err();
        assert!(e.starts_with("(file): couldn't read (") && e.ends_with(')'), "{e}");
    }

    #[test]
    fn folders_show_in_the_platform_form() {
        let shown = display_path(&Path::new("D:/folo-build/x").join("themes"));
        assert_eq!(shown, if cfg!(windows) { r"D:\folo-build\x\themes" } else { "D:/folo-build/x/themes" });
    }
}

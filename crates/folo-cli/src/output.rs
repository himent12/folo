//! Output conventions shared by every command (`docs/CLI.md`): `--json` puts one JSON object per line on stdout
//! and human text on stderr; errors are `{ "error": { code, message, hint } }`; exit codes are stable.

use std::io::Write;

use serde::Serialize;
use serde_json::{Value, json};

const LONG_PATH: usize = 248;

/// Formats a path for JSON records (`/` separators), preserving a `\\?\` prefix where stripping it would alter
/// Windows path resolution or exceed `MAX_PATH` (248 UTF-16 units), and preserving `\\?\` verbatim off Windows.
pub fn record_path(p: impl AsRef<std::path::Path>) -> String {
    let p = p.as_ref();
    let raw = p.to_string_lossy();
    if !raw.starts_with(r"\\?\") {
        return folo_api::json::path(p);
    }
    if !cfg!(windows) {
        return raw.into_owned();
    }
    let shown = folo_api::json::path(p);
    let native = shown.replace('/', r"\");
    let ok = native.encode_utf16().count() < LONG_PATH
        && std::path::absolute(&native).is_ok_and(|a| a.as_os_str() == native.as_str());
    if ok { shown } else { raw.into_owned() }
}

pub(crate) fn fmt_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

pub(crate) fn truncate_chars(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max - 1).collect();
    match chars.next() {
        None => s.to_string(),
        Some(c) if chars.next().is_none() => format!("{head}{c}"),
        Some(_) => format!("{head}…"),
    }
}

/// Stable process exit codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExitCode {
    /// Success.
    Ok = 0,
    /// The command ran and failed (IO, bind, bad data, ...).
    Runtime = 1,
    /// Invalid arguments or flags.
    Usage = 2,
    /// A named file, dataset, model or run does not exist.
    NotFound = 3,
    /// The command exists but is not implemented yet.
    NotImplemented = 4,
}

impl ExitCode {
    /// All codes in order.
    pub const ALL: [ExitCode; 5] =
        [ExitCode::Ok, ExitCode::Runtime, ExitCode::Usage, ExitCode::NotFound, ExitCode::NotImplemented];

    /// Maps an error code (`folo_api::codes`) to its CLI exit code.
    pub fn of(code: &str) -> ExitCode {
        match folo_api::codes::exit_code(code) {
            2 => ExitCode::Usage,
            3 => ExitCode::NotFound,
            4 => ExitCode::NotImplemented,
            _ => ExitCode::Runtime,
        }
    }

    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            ExitCode::Ok => "ok",
            ExitCode::Runtime => "runtime_error",
            ExitCode::Usage => "usage_error",
            ExitCode::NotFound => "not_found",
            ExitCode::NotImplemented => "not_implemented",
        }
    }

    /// What it means.
    pub fn meaning(self) -> &'static str {
        match self {
            ExitCode::Ok => "success",
            ExitCode::Runtime => "the command ran and failed",
            ExitCode::Usage => "invalid arguments or flags",
            ExitCode::NotFound => "a named file, dataset, model or run does not exist",
            ExitCode::NotImplemented => "the command exists but is not implemented yet",
        }
    }
}

/// A command failure.
#[derive(Clone, Debug, PartialEq)]
pub struct CliError {
    /// Exit code.
    pub exit: ExitCode,
    /// Stable snake_case code, e.g. `not_implemented`.
    pub code: String,
    /// Human message.
    pub message: String,
    /// How to fix it.
    pub hint: Option<String>,
}

impl CliError {
    /// A new error.
    pub fn new(exit: ExitCode, code: &str, message: impl Into<String>) -> CliError {
        CliError { exit, code: code.into(), message: message.into(), hint: None }
    }

    /// Adds a hint.
    pub fn hint(mut self, hint: impl Into<String>) -> CliError {
        self.hint = Some(hint.into());
        self
    }

    pub(crate) fn opt_hint(mut self, hint: Option<impl Into<String>>) -> CliError {
        if let Some(h) = hint {
            self.hint = Some(h.into());
        }
        self
    }

    /// The JSON envelope.
    pub fn to_json(&self) -> Value {
        json!({ "error": { "code": self.code, "message": self.message, "hint": self.hint } })
    }
}

pub(crate) fn invalid_config(msg: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", msg)
}

pub(crate) fn usage_err(msg: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "usage", msg)
}

/// Description of the error envelope for `folo describe`.
pub fn error_shape() -> Value {
    json!({ "error": { "code": "string (stable, snake_case)", "message": "string", "hint": "string | null" } })
}

/// Where a command writes.
#[derive(Clone, Copy, Debug)]
pub struct Out {
    /// `--json` mode.
    pub json: bool,
}

impl Out {
    /// Human text: stdout normally, stderr in `--json` mode.
    pub fn human(&self, text: impl AsRef<str>) {
        if self.json { eprintln!("{}", text.as_ref()) } else { println!("{}", text.as_ref()) }
    }

    /// Emits several human text lines in order.
    pub(crate) fn human_lines(&self, lines: impl IntoIterator<Item = impl AsRef<str>>) {
        for line in lines {
            self.human(line);
        }
    }

    /// Emits one compact JSON line on stdout in `--json` mode (with clean floats).
    pub fn record<T: Serialize>(&self, value: &T) {
        let _ = self.try_record(value);
    }

    /// [`Out::record`] for a value that is already JSON: nothing is copied.
    pub(crate) fn record_value(&self, value: Value) {
        let _ = self.try_record_value(value);
    }

    /// Write and flush a record, allowing streaming producers to notice a closed reader.
    pub(crate) fn try_record<T: Serialize>(&self, value: &T) -> std::io::Result<()> {
        if !self.json {
            return Ok(());
        }
        self.try_record_value(serde_json::to_value(value)?)
    }

    /// Clean and emit an owned JSON record in place, including large arrays of predictions.
    pub(crate) fn try_record_value(&self, mut value: Value) -> std::io::Result<()> {
        if self.json {
            folo_api::json::clean_floats(&mut value);
            // Stdout buffers only 1 KiB, so serializing into it would split a long record into many writes.
            let mut line = serde_json::to_vec(&value)?;
            line.push(b'\n');
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(&line)?;
            stdout.flush()?;
        }
        Ok(())
    }

    /// Reports an error: JSON envelope on stdout in `--json` mode, human text on stderr always.
    pub fn error(&self, e: &CliError) {
        self.record(&e.to_json());
        eprintln!("error: {}", e.message);
        if let Some(h) = &e.hint {
            eprintln!("  hint: {h}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }

    #[test]
    fn a_verbatim_path_keeps_its_prefix_where_it_matters() {
        assert_eq!(super::record_path("runs/a"), "runs/a");
        if cfg!(windows) {
            for (input, want) in [
                (r"C:\data\x", "C:/data/x"),
                (r"\\?\C:\data\x", "C:/data/x"),
                (r"\\?\UNC\server\share\x", "//server/share/x"),
                (
                    r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\out",
                    r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\out",
                ),
                (r"\\?\C:\studio\dist.", r"\\?\C:\studio\dist."),
                (r"\\?\C:\data\b ", r"\\?\C:\data\b "),
            ] {
                assert_eq!(super::record_path(input), want);
            }
            let long = |n: usize| format!(r"\\?\C:\{}", "a".repeat(n - 3));
            assert_eq!(super::record_path(long(248)), long(248));
            assert_eq!(super::record_path(long(247)), format!("C:/{}", "a".repeat(244)));
            let wide = |n: usize, tail: &str| format!(r"\\?\C:\{}{tail}", "\u{1F600}".repeat(n));
            assert_eq!(super::record_path(wide(122, "a")), wide(122, "a"), "3 + 244 + 1 = 248 units");
            assert_eq!(
                super::record_path(wide(122, "")),
                format!("C:/{}", "\u{1F600}".repeat(122)),
                "247 units"
            );
        } else {
            for kept in [r"\\?\/studio", r"\\?\UNC\server\share\x", r"\\?\C:\data\x"] {
                assert_eq!(super::record_path(kept), kept);
            }
        }
    }

    fn names_a_path(key: &str) -> bool {
        matches!(
            key,
            "path"
                | "root"
                | "file"
                | "yaml"
                | "input"
                | "output"
                | "model"
                | "data"
                | "annotations"
                | "saved"
        ) || ["_dir", "_path", "_file", "_to"].iter().any(|s| key.ends_with(s))
    }

    #[test]
    fn json_records_spell_paths_with_forward_slashes() {
        const FINE: [(&str, &str); 3] =
            [("describe.rs", "path"), ("stop.rs", "run_dir"), ("export.rs", "annotations")];
        let mut files = Vec::new();
        sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
        let mut raw = Vec::new();
        for file in &files {
            let name = file.file_name().unwrap().to_string_lossy().into_owned();
            if name == "tests.rs" {
                continue;
            }
            let text = std::fs::read_to_string(file).unwrap();
            let code = text.split("#[cfg(test)]").next().unwrap();
            for line in code.lines().filter(|l| !l.trim_start().starts_with("//")) {
                for sep in ["\": ", "\"] = "] {
                    for (before, after) in line.split(sep).zip(line.split(sep).skip(1)) {
                        let key = before.rsplit('"').next().unwrap();
                        let value = after.split(", \"").next().unwrap();
                        if names_a_path(key)
                            && !value.contains("json::path")
                            && !value.contains("record_path")
                            && !value.starts_with("rel(")
                            && !FINE.contains(&(name.as_str(), key))
                        {
                            raw.push(format!("{name}: \"{key}\": {value}"));
                        }
                    }
                }
            }
        }
        assert!(raw.is_empty(), "use folo_api::json::path for: {raw:#?}");
    }
}

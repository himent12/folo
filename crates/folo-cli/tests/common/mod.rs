//! Shared helpers for `folo-cli` integration tests: binary spawning, JSON-line parsing,
//! bounded subprocess execution, `folo serve` / MCP probes, directory links, and synthetic fixtures.

#![allow(dead_code)]

mod fixtures;
pub use fixtures::*;

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use folo_test_support::{ChildGuard, TestDir};
use serde_json::Value;

/// Default timeout for bounded subprocess probes and JSON-line pipes.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
/// Common flags for one tiny joint CPU training step with EMA disabled.
pub const TINY_JOINT_STEP: &str =
    "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema";

pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}
pub fn vs(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}
pub fn vstr(v: &Value) -> String {
    vs(v).to_string()
}
pub fn vu(v: &Value) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("not u64: {v}"))
}
pub fn vf(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not f64: {v}"))
}
pub fn varr(v: &Value) -> &[Value] {
    v.as_array().unwrap_or_else(|| panic!("not an array: {v}"))
}
pub fn vstrs(v: &Value) -> Vec<&str> {
    varr(v).iter().map(vs).collect()
}
pub fn vmap_str<'a>(v: &'a Value, key: &str) -> Vec<&'a str> {
    varr(v).iter().map(|e| vs(&e[key])).collect()
}

/// Collect all records for the named event in emission order.
pub fn events_of<'a>(lines: &'a [Value], event: &str) -> Vec<&'a Value> {
    lines.iter().filter(|v| v["event"] == event).collect()
}

/// Return the first named event or fail with the complete output for diagnosis.
pub fn first_event<'a>(lines: &'a [Value], event: &str) -> &'a Value {
    lines.iter().find(|v| v["event"] == event).unwrap_or_else(|| panic!("missing `{event}` in {lines:?}"))
}

/// Collect the message text of every `"log"` record in emission order.
pub fn log_messages(lines: &[Value]) -> Vec<String> {
    events_of(lines, "log").into_iter().filter_map(|v| v["message"].as_str().map(str::to_owned)).collect()
}

/// Collect the message text of every `"warn"`-level `"log"` record in emission order.
pub fn warn_messages(lines: &[Value]) -> Vec<String> {
    events_of(lines, "log")
        .into_iter()
        .filter(|v| v["level"] == "warn")
        .filter_map(|v| v["message"].as_str().map(str::to_owned))
        .collect()
}

/// Read a JSON fixture or command output as the expected type.
pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

pub fn write_files(root: &Path, files: &[(&str, &[u8])]) {
    for &(rel, bytes) in files {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, bytes).unwrap();
    }
}

pub fn write_rgb(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    image::RgbImage::from_pixel(w, h, image::Rgb(rgb)).save(path).unwrap();
}

pub fn write_frames(
    dir: &Path,
    count: usize,
    w: u32,
    h: u32,
    fmt: impl Fn(usize) -> String,
    rgb: impl Fn(usize) -> [u8; 3],
) {
    for i in 0..count {
        write_rgb(&dir.join(fmt(i)), w, h, rgb(i));
    }
}

/// Check that no temporary weight files remain in the output directory.
#[track_caller]
pub fn assert_no_temp_files(dir: &Path) {
    let left: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(folo_nn::io::TEMP_PREFIX))
        .collect();
    assert!(left.is_empty(), "leftover temp files in {}: {left:?}", dir.display());
}
/// Assert that none of the given keys are present in `v`.
#[track_caller]
pub fn assert_omits(v: &Value, keys: &[&str]) {
    for &k in keys {
        assert!(v.get(k).is_none(), "unexpected key `{k}` in {v}");
    }
}
/// Assert that `text` contains every substring in `needles`.
#[track_caller]
pub fn assert_contains_all(text: &str, needles: &[&str]) {
    for &n in needles {
        assert!(text.contains(n), "missing {n:?} in {text}");
    }
}
/// Assert that every relative path in `rels` exists as a regular file under `dir`.
#[track_caller]
pub fn assert_files(dir: &Path, rels: &[&str]) {
    for &f in rels {
        assert!(dir.join(f).is_file(), "missing {f} in {}", dir.display());
    }
}
/// Assert that detections have finite numeric scores sorted in non-increasing order.
#[track_caller]
pub fn assert_scores_desc(dets: &[Value]) {
    assert!(dets.windows(2).all(|w| vf(&w[0]["score"]) >= vf(&w[1]["score"])));
}
/// Assert that the saved annotated image has the same dimensions as the source and modified pixels.
#[track_caller]
pub fn assert_annotated(image: &Value) {
    let [source, copy] = ["file", "saved"].map(|k| folo_data::read_image(Path::new(vs(&image[k]))).unwrap());
    assert_eq!((source.width, source.height), (copy.width, copy.height));
    assert_ne!(source.data, copy.data, "the copy is annotated");
}

#[cfg(unix)]
pub fn make_exec(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Write an executable script file, creating parent directories and setting `0o755` on Unix.
pub fn write_script(path: &Path, body: &str) -> PathBuf {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    std::fs::write(path, body).unwrap();
    #[cfg(unix)]
    make_exec(path);
    path.to_path_buf()
}

enum CliRoot {
    Owned(TestDir),
    Borrowed(PathBuf),
}

impl CliRoot {
    fn as_path(&self) -> &Path {
        match self {
            Self::Owned(d) => d.path(),
            Self::Borrowed(p) => p.as_path(),
        }
    }
}

/// Test directory + concise `folo ... --json` runner: `@rel` resolves under `dir`, `{i}` under `paths`.
#[derive(Default)]
pub struct Cli {
    dir: Option<CliRoot>,
    paths: Vec<PathBuf>,
    envs: Vec<(String, Option<String>)>,
    cwd: Option<PathBuf>,
    prefix: Option<String>,
    suffix: Option<String>,
    timeout: Option<Duration>,
    auto_cpu: bool,
    clean_env: bool,
    _guard: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl std::ops::Deref for Cli {
    type Target = Path;
    fn deref(&self) -> &Path {
        self.dir.as_ref().expect("Cli::bare has no root dir").as_path()
    }
}

impl Cli {
    /// Creates a runner backed by a fresh [`TestDir`] named `tag`.
    pub fn new(tag: &str) -> Self {
        Self { dir: Some(CliRoot::Owned(TestDir::new(tag))), ..Self::default() }
    }
    /// Creates a runner rooted at an existing directory (not deleted on drop).
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self { dir: Some(CliRoot::Borrowed(dir.into())), ..Self::default() }
    }
    /// Creates a runner with no root directory (only `{i}` placeholders or literal args).
    pub fn bare() -> Self {
        Self::default()
    }
    /// Creates a runner with a tiny seeded `FoloOmniModel` saved at `@<file>` for `env`.
    pub fn omni(tag: &str, file: &str, env: &str) -> Self {
        let t = Self::new(tag);
        tiny_omni(&t.join(file), env, 7);
        t
    }
    /// Registers positional `{0}`, `{1}`, ... path placeholders for command specs.
    pub fn with(mut self, paths: &[&Path]) -> Self {
        self.paths = paths.iter().map(|p| p.to_path_buf()).collect();
        self
    }
    /// Retain a shared fixture guard (e.g. `Arc<TinyRun>`) for the lifetime of this runner.
    pub fn keep<T: Send + Sync + 'static>(mut self, guard: std::sync::Arc<T>) -> Self {
        self._guard = Some(guard);
        self
    }
    /// Automatically appends `--device cpu` to engine subcommands when `--device` is omitted.
    pub fn cpu(mut self) -> Self {
        self.auto_cpu = true;
        self
    }
    /// Clears ambient `FOLO_*` server/TLS/device environment variables before spawning.
    pub fn clean(mut self) -> Self {
        self.clean_env = true;
        self
    }
    /// Sets the working directory for spawned commands.
    pub fn cwd(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cwd = Some(dir.into());
        self
    }
    /// Prepends `s` before every command spec passed to this runner.
    pub fn prefix(mut self, s: impl Into<String>) -> Self {
        self.prefix = Some(s.into());
        self
    }
    /// Appends `s` after every command spec passed to this runner.
    pub fn suffix(mut self, s: impl Into<String>) -> Self {
        self.suffix = Some(s.into());
        self
    }
    /// Enforces a wall-clock timeout on commands executed by this runner.
    pub fn timeout(mut self, d: Duration) -> Self {
        self.timeout = Some(d);
        self
    }
    /// Borrowed child runner sharing root, paths, env, cwd, timeout, and flags with `prefix` appended.
    pub fn sub(&self, prefix: &str) -> Self {
        let dir = self.dir.as_ref().map(|r| CliRoot::Borrowed(r.as_path().to_path_buf()));
        let prefix = Some(match &self.prefix {
            Some(p) => format!("{p} {prefix}"),
            None => prefix.into(),
        });
        Self {
            dir,
            paths: self.paths.clone(),
            envs: self.envs.clone(),
            cwd: self.cwd.clone(),
            prefix,
            suffix: self.suffix.clone(),
            timeout: self.timeout,
            auto_cpu: self.auto_cpu,
            clean_env: self.clean_env,
            _guard: self._guard.clone(),
        }
    }
    /// Sets environment variable `k` to `v` for spawned commands.
    pub fn env(mut self, k: &str, v: impl Into<String>) -> Self {
        self.envs.push((k.into(), Some(v.into())));
        self
    }
    /// Removes environment variable `k` for spawned commands.
    pub fn env_remove(mut self, k: &str) -> Self {
        self.envs.push((k.into(), None));
        self
    }
    /// Expands `@rel` and `{i}` tokens in `spec` into argv elements.
    pub fn args(&self, spec: &str) -> Vec<String> {
        let base = |rel: &str| {
            s(&self.dir.as_ref().expect("@path requires Cli::new/at").as_path().join(rel)).to_owned()
        };
        self.prefix
            .as_deref()
            .into_iter()
            .chain([spec])
            .chain(self.suffix.as_deref())
            .flat_map(str::split_whitespace)
            .map(|tok| {
                if let Some(rel) = tok.strip_prefix('@') {
                    return base(rel);
                }
                if let Some((k, rel)) = tok.split_once("=@") {
                    return format!("{k}={}", base(rel));
                }
                let mut out = tok.to_owned();
                for (i, p) in self.paths.iter().enumerate() {
                    let ph = format!("{{{i}}}");
                    if out.contains(&ph) {
                        out = out.replace(&ph, s(p));
                    }
                }
                out
            })
            .collect()
    }
    /// Builds a configured `folo` [`Command`] for `spec`, appending `--json` when `json` is true.
    pub fn cmd(&self, spec: &str, json: bool) -> Command {
        self.build_cmd(folo_cmd(), spec, json)
    }
    /// Runs `spec` with `--json` and returns `(exit_code, parsed_json_lines, stderr)`.
    pub fn run(&self, spec: &str) -> (i32, Vec<Value>, String) {
        self.run_as(folo_cmd(), spec)
    }
    /// Runs `spec` without adding `--json` and returns `(exit_code, stdout, stderr)`.
    pub fn run_raw(&self, spec: &str) -> (i32, String, String) {
        let mut cmd = self.cmd(spec, false);
        match self.timeout {
            Some(d) => run_cmd_timeout(cmd, d),
            None => run_cmd(&mut cmd),
        }
    }
    /// [`Cli::run`] with a limit on the size of a file, which stands in for a full disk: a write fails after `bytes`.
    #[cfg(target_os = "linux")]
    pub fn run_with_file_limit(&self, bytes: u64, spec: &str) -> (i32, Vec<Value>, String) {
        let folo = folo_cmd();
        let mut sh = Command::new("sh");
        // The shell counts in blocks of 512 bytes. Without the trap the limit would end the program.
        sh.arg("-c").arg(format!(r#"trap "" XFSZ; ulimit -f {}; exec "$0" "$@""#, bytes / 512));
        sh.arg(folo.get_program());
        for (k, v) in folo.get_envs() {
            match v {
                Some(v) => sh.env(k, v),
                None => sh.env_remove(k),
            };
        }
        self.run_as(sh, spec)
    }
    fn build_cmd(&self, mut cmd: Command, spec: &str, json: bool) -> Command {
        let mut args = self.args(spec);
        if self.auto_cpu
            && matches!(args.first().map(String::as_str), Some("train" | "val" | "predict" | "profile"))
            && !args.iter().any(|a| a == "--device" || a.starts_with("--device="))
        {
            args.extend(["--device".into(), "cpu".into()]);
        }
        if json {
            args.push("--json".into());
        }
        cmd.args(args);
        if let Some(d) = &self.cwd {
            cmd.current_dir(d);
        }
        if self.clean_env {
            for k in
                ["FOLO_DATA_DIR", "FOLO_DEVICE", "FOLO_TOKEN", "FOLO_TLS_CERT", "FOLO_TLS_KEY", "FOLO_TLS_CA"]
            {
                cmd.env_remove(k);
            }
        }
        for (k, v) in &self.envs {
            match v {
                Some(v) => cmd.env(k, v),
                None => cmd.env_remove(k),
            };
        }
        cmd
    }
    fn run_cmd_out(&self, mut cmd: Command) -> (i32, Vec<Value>, String) {
        match self.timeout {
            Some(d) => {
                let (c, o, e) = run_cmd_timeout(cmd, d);
                (c, json_lines(&o), e)
            }
            None => run_cmd_json(&mut cmd),
        }
    }
    fn run_as(&self, cmd: Command, spec: &str) -> (i32, Vec<Value>, String) {
        self.run_cmd_out(self.build_cmd(cmd, spec, true))
    }
    /// Runs `spec` plus verbatim `extra` argv tokens (such as empty strings or values with spaces) with `--json`.
    pub fn run_extra(&self, spec: &str, extra: &[&str]) -> (i32, Vec<Value>, String) {
        let mut cmd = self.cmd(spec, true);
        cmd.args(extra);
        self.run_cmd_out(cmd)
    }
    /// Runs `spec` plus verbatim `extra` argv tokens with `--json`, asserts exit code `0`, and returns all stdout JSON lines.
    #[track_caller]
    pub fn lines_extra(&self, spec: &str, extra: &[&str]) -> Vec<Value> {
        let (code, lines, stderr) = self.run_extra(spec, extra);
        assert_eq!(code, 0, "{spec} {extra:?}: {stderr}");
        lines
    }
    /// Runs `spec` with `--json`, asserts exit code `0`, and returns `(json_lines, stderr)`.
    #[track_caller]
    pub fn both(&self, spec: &str) -> (Vec<Value>, String) {
        let (code, lines, stderr) = self.run(spec);
        assert_eq!(code, 0, "{spec}: {stderr}");
        (lines, stderr)
    }
    /// Runs `spec` with `--json`, asserts exit code `0`, and returns all parsed stdout JSON lines.
    #[track_caller]
    pub fn lines(&self, spec: &str) -> Vec<Value> {
        self.both(spec).0
    }
    /// Runs `spec` with `--json`, asserts exit code `0` and exactly one stdout JSON record.
    #[track_caller]
    pub fn one(&self, spec: &str) -> Value {
        let lines = self.lines(spec);
        assert_eq!(lines.len(), 1, "{spec}: expected 1 line, got {lines:?}");
        lines.into_iter().next().unwrap()
    }
    /// Runs `spec` without `--json`, asserts exit code `0`, and returns stdout text.
    #[track_caller]
    pub fn text(&self, spec: &str) -> String {
        let (code, out, err) = self.run_raw(spec);
        assert_eq!(code, 0, "{spec}: {err}");
        out
    }
    /// Runs `spec` with `--json`, asserts exit code `0`, and returns the final stdout JSON record.
    #[track_caller]
    pub fn ok(&self, spec: &str) -> Value {
        let (code, lines, stderr) = self.run(spec);
        let last = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {spec}\n{stderr}"));
        assert_eq!(code, 0, "{spec}: {stderr}: {last}");
        last
    }
    /// Runs `spec` with `--json`, asserts `(exit, error.code)`, and returns the `error` object.
    #[track_caller]
    pub fn err(&self, exit: i32, want: &str, spec: &str) -> Value {
        self.err_extra(exit, want, spec, &[])
    }
    /// Runs `spec` plus verbatim `extra` argv tokens (such as empty strings or values with spaces) with `--json`,
    /// asserts `(exit, error.code)`, and returns the `error` object.
    #[track_caller]
    pub fn err_extra(&self, exit: i32, want: &str, spec: &str, extra: &[&str]) -> Value {
        let (code, lines, stderr) = self.run_extra(spec, extra);
        let v =
            lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {spec} {extra:?}\n{stderr}"));
        assert_eq!(
            (code, v["error"]["code"].as_str()),
            (exit, Some(want)),
            "{spec} {extra:?}: {stderr}: {v}"
        );
        v["error"].clone()
    }
    /// Like [`Cli::err`], also asserting that `error.message` contains `needle`.
    #[track_caller]
    pub fn err_msg(&self, exit: i32, want: &str, needle: &str, spec: &str) -> Value {
        let e = self.err(exit, want, spec);
        assert!(vs(&e["message"]).contains(needle), "{spec}: want `{needle}` in {e}");
        e
    }
    /// Runs `spec` and asserts exit code `2` with error code `"invalid_config"`.
    #[track_caller]
    pub fn bad(&self, spec: &str) -> Value {
        self.err(2, "invalid_config", spec)
    }
    /// Runs `spec` and asserts exit code `2` with error code `"usage"`.
    #[track_caller]
    pub fn usage(&self, spec: &str) -> Value {
        self.err(2, "usage", spec)
    }
    /// Runs `spec` and asserts exit code `1` with error code `"output_exists"`.
    #[track_caller]
    pub fn exists(&self, spec: &str) -> Value {
        self.err(1, "output_exists", spec)
    }
    /// Runs each `(exit, code, spec)` case through [`Cli::err`].
    #[track_caller]
    pub fn errs(&self, cases: &[(i32, &str, &str)]) {
        for &(exit, code, spec) in cases {
            self.err(exit, code, spec);
        }
    }
    /// Runs each `spec` through [`Cli::bad`].
    #[track_caller]
    pub fn bads(&self, cases: &[&str]) {
        for &spec in cases {
            self.bad(spec);
        }
    }
    /// Runs each `spec` through [`Cli::usage`].
    #[track_caller]
    pub fn usages(&self, cases: &[&str]) {
        for &spec in cases {
            self.usage(spec);
        }
    }
    /// Runs each `(needle, spec)` case asserting exit `2`, `"invalid_config"`, and `needle` in message.
    #[track_caller]
    pub fn bad_msgs(&self, cases: &[(&str, &str)]) {
        for &(needle, spec) in cases {
            self.err_msg(2, "invalid_config", needle, spec);
        }
    }
    /// Runs each `(needle, spec)` case asserting exit `2`, `"usage"`, and `needle` in message.
    #[track_caller]
    pub fn usage_msgs(&self, cases: &[(&str, &str)]) {
        for &(needle, spec) in cases {
            self.err_msg(2, "usage", needle, spec);
        }
    }
}

/// Recursively asserts that every key/value in `expected` matches `actual`.
#[track_caller]
pub fn assert_match(actual: &Value, expected: Value) {
    match (actual, &expected) {
        (Value::Object(a), Value::Object(e)) => {
            for (k, ev) in e {
                assert_match(a.get(k).unwrap_or_else(|| panic!("missing `{k}` in {actual}")), ev.clone());
            }
        }
        _ => assert_eq!(actual, &expected, "mismatch in {actual}"),
    }
}

/// A `folo` command with on-disk caches off (`FOLO_NO_CACHE=1`) and `FOLO_SERVER` removed.
pub fn folo_cmd() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_folo"));
    c.env("FOLO_NO_CACHE", "1").env_remove("FOLO_SERVER");
    c
}

pub fn run_cmd(cmd: &mut Command) -> (i32, String, String) {
    let out = cmd.output().expect("spawn folo");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

pub fn json_lines(stdout: &str) -> Vec<Value> {
    stdout.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON: {l}: {e}"))).collect()
}

pub fn run_cmd_json(cmd: &mut Command) -> (i32, Vec<Value>, String) {
    let (code, stdout, stderr) = run_cmd(cmd);
    (code, json_lines(&stdout), stderr)
}

fn kill_tree(child: &mut ChildGuard) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill").args(["/T", "/F", "/PID", &pid]).stdout(Stdio::null()).status();
    }
    let _ = child.kill();
}

pub fn run_cmd_timeout(mut cmd: Command, deadline: Duration) -> (i32, String, String) {
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = ChildGuard::new(cmd.spawn().unwrap());
    let pipe = |mut r: Box<dyn Read + Send>| {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = r.read_to_string(&mut buf);
            let _ = tx.send(buf);
        });
        rx
    };
    let (out, err) =
        (pipe(Box::new(child.stdout.take().unwrap())), pipe(Box::new(child.stderr.take().unwrap())));
    let start = Instant::now();
    let fail = |c: &mut ChildGuard, what: &str| -> ! {
        kill_tree(c);
        panic!("{cmd:?} {what} after {deadline:?}");
    };
    let status = wait_exit_within(&mut child, deadline).unwrap_or_else(|| fail(&mut child, "still runs"));
    let mut read = |rx: mpsc::Receiver<String>| {
        rx.recv_timeout(deadline.saturating_sub(start.elapsed()))
            .unwrap_or_else(|_| fail(&mut child, "exited, but a descendant still holds its output"))
    };
    (status.code().unwrap_or(-1), read(out), read(err))
}

/// Interactive JSON-lines child with bounded reads, background stderr draining, and shutdown.
pub struct JsonPipe {
    child: ChildGuard,
    lines: mpsc::Receiver<String>,
    stderr: std::thread::JoinHandle<std::io::Result<String>>,
}

impl JsonPipe {
    /// Spawns `cmd` with piped stdin, stdout, and background-drained stderr.
    pub fn start(cmd: &mut Command) -> Self {
        Self::with_stdin(cmd, Stdio::piped())
    }
    /// Spawns `cmd` with the given `stdin`, piped JSON stdout, and background-drained stderr.
    pub fn with_stdin(cmd: &mut Command, stdin: Stdio) -> Self {
        let mut child =
            ChildGuard::new(cmd.stdin(stdin).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap());
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        let mut stderr_r = child.stderr.take().unwrap();
        let stderr = std::thread::spawn(move || {
            let mut buf = String::new();
            stderr_r.read_to_string(&mut buf).map(|_| buf)
        });
        Self { child, lines, stderr }
    }
    /// Writes `bytes` to the child's stdin and flushes immediately.
    pub fn send(&mut self, bytes: &[u8]) {
        let stdin = self.child.stdin.as_mut().unwrap();
        stdin.write_all(bytes).unwrap();
        stdin.flush().unwrap();
    }
    /// Reads and parses the next flushed stdout JSON record within [`DEFAULT_TIMEOUT`].
    pub fn next(&self) -> Value {
        self.try_next_within(DEFAULT_TIMEOUT).expect("expected flushed JSON line")
    }
    /// Reads and parses the next stdout JSON record within `timeout`, returning `None` at EOF.
    pub fn try_next_within(&self, timeout: Duration) -> Option<Value> {
        match self.lines.recv_timeout(timeout) {
            Ok(line) => {
                Some(serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON `{line}`: {e}")))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => None,
            Err(mpsc::RecvTimeoutError::Timeout) => panic!("expected flushed JSON line within {timeout:?}"),
        }
    }
    /// Closes the child's stdin pipe.
    pub fn eof(&mut self) {
        drop(self.child.stdin.take());
    }
    /// Sends `SIGINT` after the first prediction record and asserts a clean interrupted `done` event.
    #[cfg(unix)]
    pub fn interrupt_prediction(&self) -> Value {
        assert_match(&self.next(), serde_json::json!({"event":"prediction","frame":0}));
        let pid = self.child.id().to_string();
        assert!(Command::new("kill").args(["-INT", &pid]).status().unwrap().success());
        let done = self.next();
        let w =
            serde_json::json!({"event":"done","frames":1,"stopped_early":true,"stop_reason":"interrupted"});
        assert_match(&done, w);
        done
    }
    /// Waits for exit with `expected_code`, verifies stdout EOF, and returns collected stderr.
    pub fn finish(mut self, expected_code: i32) -> String {
        let status = wait_exit_within(&mut self.child, DEFAULT_TIMEOUT).expect("process exit");
        assert_eq!(status.code(), Some(expected_code));
        assert_eq!(self.lines.recv_timeout(DEFAULT_TIMEOUT), Err(mpsc::RecvTimeoutError::Disconnected));
        self.stderr.join().expect("stderr drainer thread").expect("read child stderr")
    }
}

/// With the reader gone the producer must exit even if its input is still open.
#[track_caller]
pub fn assert_closed_reader(cmd: &mut Command) {
    cmd.args(["--stdin-rgb24", "2x1"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = ChildGuard::new(cmd.spawn().unwrap());
    drop(child.stdout.take());
    child.stdin.as_mut().unwrap().write_all(&[0; 6]).unwrap();
    let st =
        wait_exit_within(&mut child, DEFAULT_TIMEOUT).expect("exit on closed stdout while stdin is open");
    assert_eq!(st.code(), Some(1));
}

pub fn find_line_within(r: impl Read + Send + 'static, timeout: Duration, pred: fn(&str) -> bool) -> String {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut sent = false;
        for line in BufReader::new(r).lines().map_while(Result::ok) {
            if !sent && pred(&line) {
                let _ = tx.send(line);
                sent = true;
            }
        }
    });
    rx.recv_timeout(timeout).expect("child answered before the deadline")
}

pub fn wait_exit_within(child: &mut ChildGuard, timeout: Duration) -> Option<ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait().unwrap() {
            Some(s) => return Some(s),
            None if Instant::now() > deadline => return None,
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// Background stderr drainer for [`Served`], started before waiting on stdout so verbose logs cannot fill the pipe.
pub struct StderrLog {
    rx: mpsc::Receiver<String>,
    handle: std::thread::JoinHandle<String>,
}

impl StderrLog {
    pub fn find_line_within(&self, timeout: Duration, pred: impl Fn(&str) -> bool) -> String {
        let deadline = Instant::now() + timeout;
        loop {
            let line = self
                .rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("child answered before the deadline");
            if pred(&line) {
                return line;
            }
        }
    }

    pub fn join(self) -> String {
        drop(self.rx);
        self.handle.join().unwrap()
    }
}

/// Running `folo serve` child + parsed `listening` JSON record. Bind AFTER `TestDir`.
pub struct Served {
    pub child: ChildGuard,
    pub listening: Value,
    pub url: String,
    pub first_line: String,
    pub stderr: Option<StderrLog>,
}

pub fn spawn_serve(mut cmd: Command, timeout: Duration, capture_stderr: bool) -> Served {
    let err_io = if capture_stderr { Stdio::piped() } else { Stdio::null() };
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(err_io);
    let mut child: ChildGuard = cmd.spawn().unwrap().into();
    let stderr = capture_stderr.then(|| {
        let err = child.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let (mut reader, mut all, mut line) = (BufReader::new(err), String::new(), String::new());
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                all.push_str(&line);
                let _ = tx.send(std::mem::take(&mut line));
            }
            all
        });
        StderrLog { rx, handle }
    });
    let first_line = find_line_within(child.stdout.take().unwrap(), timeout, |_| true);
    let listening: Value =
        serde_json::from_str(&first_line).unwrap_or_else(|e| panic!("{e}: {first_line:?}"));
    assert_eq!(listening["event"], "listening", "{listening}");
    let url = vstr(&listening["url"]);
    Served { child, listening, url, first_line, stderr }
}

/// Spawn `folo serve` and verify it answers `/api/system` before returning the server and client.
pub fn serve_and_warm(cmd: Command, timeout: Duration) -> (Served, folo_client::Client) {
    let served = spawn_serve(cmd, timeout, false);
    let client = folo_client::Client::with_timeouts(&served.url, Duration::from_secs(5), timeout);
    client.get::<Value>("/system").expect("folo serve answers /api/system");
    (served, client)
}

pub fn serve_cmd(
    args: &[&str],
    envs: &[(&str, &str)],
    cwd: Option<&Path>,
    clear_token: bool,
    capture_stderr: bool,
) -> Served {
    let mut cmd = folo_cmd();
    cmd.arg("serve").args(args).env("RUST_LOG", "warn");
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    if clear_token {
        cmd.env_remove("FOLO_TOKEN");
    }
    spawn_serve(cmd, DEFAULT_TIMEOUT, capture_stderr)
}

pub fn mcp_folo_info(mut cmd: Command, timeout: Duration) -> String {
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut mcp: ChildGuard = cmd.spawn().unwrap().into();
    let mut stdin = mcp.stdin.take().unwrap();
    for msg in [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"folo_info","arguments":{}}}"#,
    ] {
        writeln!(stdin, "{msg}").unwrap();
    }
    let info = find_line_within(mcp.stdout.take().unwrap(), timeout, |l| l.contains(r#""id":2"#));
    drop(stdin);
    info
}

#[track_caller]
pub fn assert_mcp_mode(info: &str, mode: &str) {
    let (esc, raw) = (format!(r#"\"mode\":\"{mode}\""#), format!(r#""mode":"{mode}""#));
    assert!(info.contains(&esc) || info.contains(&raw), "{info}");
}

/// Directory link (junction on Windows, symlink elsewhere), removed on drop.
pub struct DirLink(pub PathBuf);

impl DirLink {
    pub fn new(target: &Path, link: PathBuf) -> Self {
        #[cfg(windows)]
        let ok = {
            let n = |p: &Path| p.to_string_lossy().replace('/', "\\");
            let mut c = Command::new("cmd");
            c.args(["/C", "mklink", "/J"]).arg(n(&link)).arg(n(target));
            c.stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
        };
        #[cfg(unix)]
        let ok = std::os::unix::fs::symlink(target, &link).is_ok();
        assert!(ok, "dir link {} -> {}", link.display(), target.display());
        DirLink(link)
    }
}

impl Drop for DirLink {
    fn drop(&mut self) {
        if std::fs::remove_dir(&self.0).is_err() {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

pub fn try_file_symlink(target: &Path, link: &Path) -> bool {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).unwrap();
        true
    }
    #[cfg(windows)]
    match std::os::windows::fs::symlink_file(target, link) {
        Ok(()) => true,
        Err(e) if e.raw_os_error() == Some(1314) => false,
        Err(e) => panic!("symlink_file {} -> {}: {e}", link.display(), target.display()),
    }
}

/// Build a simple `HTTP/1.1` response with `Content-Length` and `Connection: close`.
pub fn http_response(status: &str, content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut r = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    r.extend_from_slice(body);
    r
}
/// Serve one response on loopback and return the request URL and worker handle.
pub fn spawn_http_once(path: &str, response: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.read(&mut [0u8; 2048]);
            let _ = stream.write_all(&response);
            let _ = stream.flush();
        }
    });
    (format!("http://{addr}{path}"), handle)
}
/// Look up a named argument in a command description.
pub fn described_arg<'a>(doc: &'a Value, name: &str) -> &'a Value {
    varr(&doc["args"])
        .iter()
        .find(|a| vs(&a["name"]) == name)
        .unwrap_or_else(|| panic!("missing {name} in {doc}"))
}
/// Match the named arguments in a command description against their expected fields.
#[track_caller]
pub fn assert_described_args(doc: &Value, checks: &[(&str, Value)]) {
    for (name, expected) in checks {
        assert_match(described_arg(doc, name), expected.clone());
    }
}
/// Check each name in a description field and return the document for further assertions.
#[track_caller]
pub fn assert_describe_has(path: &[&str], field: &str, wants: &[&str]) -> Value {
    let desc = Cli::bare().ok(&format!("describe {}", path.join(" ")));
    let got = vmap_str(&desc[field], "name");
    for want in wants {
        assert!(
            got.contains(want),
            "missing `{want}` in `folo describe {}` {field}: {got:?}",
            path.join(" ")
        );
    }
    desc
}
/// Check each word in a description field and return the document for further assertions.
#[track_caller]
pub fn assert_describe_words(path: &[&str], field: &str, words: &str) -> Value {
    assert_describe_has(path, field, &words.split_whitespace().collect::<Vec<_>>())
}
/// The preset with the smallest measured median latency.
pub fn fastest_preset(report: &Value) -> Option<&str> {
    varr(&report["presets"])
        .iter()
        .min_by(|a, b| vf(&a["median_ms"]).total_cmp(&vf(&b["median_ms"])))
        .unwrap()["preset"]
        .as_str()
}
/// Assert that a numeric JSON value is finite and within `tol` of `want`.
#[track_caller]
pub fn assert_near(v: &Value, want: f64, tol: f64) {
    let got = vf(v);
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() < tol,
        "want {want} +/- {tol}, got {got}"
    );
}

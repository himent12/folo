//! Shared helpers for `folo-cli` integration tests: binary spawning, JSON-line parsing,
//! bounded subprocess execution, `folo serve` / MCP probes, directory links, and synthetic fixtures.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{ActionSpace, EnvConfig, create_env, env_entity_classes};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_test_support::{ChildGuard, TestDir};
use folo_world::{OdeSolver, WorldActionConfig};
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

#[cfg(unix)]
pub fn make_exec(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Test directory + concise `folo ... --json` runner: `@rel` resolves under `dir`, `{i}` under `paths`.
pub struct Cli {
    dir: Option<TestDir>,
    paths: Vec<PathBuf>,
    envs: Vec<(String, String)>,
    auto_cpu: bool,
    _guard: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl std::ops::Deref for Cli {
    type Target = Path;
    fn deref(&self) -> &Path {
        self.dir.as_ref().expect("Cli::bare has no TestDir")
    }
}

impl Cli {
    pub fn new(tag: &str) -> Self {
        Self { dir: Some(TestDir::new(tag)), paths: vec![], envs: vec![], auto_cpu: false, _guard: None }
    }
    pub fn bare() -> Self {
        Self { dir: None, paths: vec![], envs: vec![], auto_cpu: false, _guard: None }
    }
    pub fn omni(tag: &str, file: &str, env: &str) -> Self {
        let t = Self::new(tag);
        tiny_omni(&t.join(file), env, 7);
        t
    }
    pub fn with(mut self, paths: &[&Path]) -> Self {
        self.paths = paths.iter().map(|p| p.to_path_buf()).collect();
        self
    }
    /// Retain a shared fixture guard (e.g. `Arc<TinyRun>`) for the lifetime of this runner.
    pub fn keep<T: Send + Sync + 'static>(mut self, guard: std::sync::Arc<T>) -> Self {
        self._guard = Some(guard);
        self
    }
    pub fn cpu(mut self) -> Self {
        self.auto_cpu = true;
        self
    }
    pub fn env(mut self, k: &str, v: impl Into<String>) -> Self {
        self.envs.push((k.into(), v.into()));
        self
    }
    pub fn args(&self, spec: &str) -> Vec<String> {
        let base = |rel: &str| s(&self.dir.as_deref().expect("@path requires Cli::new").join(rel)).to_owned();
        spec.split_whitespace()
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
    pub fn run(&self, spec: &str) -> (i32, Vec<Value>, String) {
        self.run_as(folo_cmd(), spec)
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
    fn run_as(&self, mut cmd: Command, spec: &str) -> (i32, Vec<Value>, String) {
        let mut args = self.args(spec);
        if self.auto_cpu
            && matches!(args.first().map(String::as_str), Some("train" | "val" | "predict" | "profile"))
            && !args.iter().any(|a| a == "--device" || a.starts_with("--device="))
        {
            args.extend(["--device".into(), "cpu".into()]);
        }
        args.push("--json".into());
        cmd.args(args);
        for (k, v) in &self.envs {
            cmd.env(k, v);
        }
        run_cmd_json(&mut cmd)
    }
    #[track_caller]
    pub fn lines(&self, spec: &str) -> Vec<Value> {
        let (code, lines, stderr) = self.run(spec);
        assert_eq!(code, 0, "{spec}: {stderr}");
        lines
    }
    #[track_caller]
    pub fn ok(&self, spec: &str) -> Value {
        let (code, lines, stderr) = self.run(spec);
        let last = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {spec}\n{stderr}"));
        assert_eq!(code, 0, "{spec}: {stderr}: {last}");
        last
    }
    #[track_caller]
    pub fn err(&self, exit: i32, want: &str, spec: &str) -> Value {
        let (code, lines, stderr) = self.run(spec);
        let v = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {spec}\n{stderr}"));
        assert_eq!((code, v["error"]["code"].as_str()), (exit, Some(want)), "{spec}: {stderr}: {v}");
        v["error"].clone()
    }
    #[track_caller]
    pub fn err_msg(&self, exit: i32, want: &str, needle: &str, spec: &str) -> Value {
        let e = self.err(exit, want, spec);
        assert!(vs(&e["message"]).contains(needle), "{spec}: want `{needle}` in {e}");
        e
    }
    #[track_caller]
    pub fn bad(&self, spec: &str) -> Value {
        self.err(2, "invalid_config", spec)
    }
    #[track_caller]
    pub fn usage(&self, spec: &str) -> Value {
        self.err(2, "usage", spec)
    }
    #[track_caller]
    pub fn exists(&self, spec: &str) -> Value {
        self.err(1, "output_exists", spec)
    }
    #[track_caller]
    pub fn errs(&self, cases: &[(i32, &str, &str)]) {
        for &(exit, code, spec) in cases {
            self.err(exit, code, spec);
        }
    }
    #[track_caller]
    pub fn bads(&self, cases: &[&str]) {
        for &spec in cases {
            self.bad(spec);
        }
    }
    #[track_caller]
    pub fn usages(&self, cases: &[&str]) {
        for &spec in cases {
            self.usage(spec);
        }
    }
    #[track_caller]
    pub fn bad_msgs(&self, cases: &[(&str, &str)]) {
        for &(needle, spec) in cases {
            self.err_msg(2, "invalid_config", needle, spec);
        }
    }
}

/// Concatenates `prefix` (which may contain paths with spaces) with whitespace-separated `flags`.
pub fn argv<'a>(prefix: &[&'a str], flags: &'a str) -> Vec<&'a str> {
    prefix.iter().copied().chain(flags.split_whitespace()).collect()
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

/// [`folo_cmd`] with data-dir, device, token, and TLS env vars cleared.
pub fn folo_cmd_clean() -> Command {
    let mut c = folo_cmd();
    for k in ["FOLO_DATA_DIR", "FOLO_DEVICE", "FOLO_TOKEN", "FOLO_TLS_CERT", "FOLO_TLS_KEY", "FOLO_TLS_CA"] {
        c.env_remove(k);
    }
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

pub fn folo(args: &[&str]) -> (i32, String, String) {
    run_cmd(folo_cmd().args(args))
}

pub fn json_lines(stdout: &str) -> Vec<Value> {
    stdout.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON: {l}: {e}"))).collect()
}

#[track_caller]
pub fn folo_err(args: &[&str], exit: i32, want: &str) -> Value {
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(args));
    let v = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {args:?}\n{stderr}"));
    assert_eq!((code, v["error"]["code"].as_str()), (exit, Some(want)), "{args:?}: {stderr}: {v}");
    v["error"].clone()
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

/// Interactive JSON-lines child with bounded reads and shutdown.
pub struct JsonPipe {
    child: ChildGuard,
    lines: mpsc::Receiver<String>,
}

impl JsonPipe {
    pub fn start(cmd: &mut Command) -> Self {
        Self::with_stdin(cmd, Stdio::piped())
    }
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
        Self { child, lines }
    }
    pub fn send(&mut self, bytes: &[u8]) {
        let stdin = self.child.stdin.as_mut().unwrap();
        stdin.write_all(bytes).unwrap();
        stdin.flush().unwrap();
    }
    pub fn next(&self) -> Value {
        let line = self.lines.recv_timeout(DEFAULT_TIMEOUT).expect("expected flushed JSON line");
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON `{line}`: {e}"))
    }
    pub fn eof(&mut self) {
        drop(self.child.stdin.take());
    }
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
    pub fn finish(mut self, expected_code: i32) -> String {
        let status = wait_exit_within(&mut self.child, DEFAULT_TIMEOUT).expect("process exit");
        assert_eq!(status.code(), Some(expected_code));
        let mut stderr = String::new();
        self.child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        assert_eq!(self.lines.recv_timeout(DEFAULT_TIMEOUT), Err(mpsc::RecvTimeoutError::Disconnected));
        stderr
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

pub fn read_line_within(r: impl Read + Send + 'static, timeout: Duration) -> String {
    find_line_within(r, timeout, |_| true)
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
    let first_line = read_line_within(child.stdout.take().unwrap(), timeout);
    let listening: Value =
        serde_json::from_str(&first_line).unwrap_or_else(|e| panic!("{e}: {first_line:?}"));
    assert_eq!(listening["event"], "listening", "{listening}");
    let url = vstr(&listening["url"]);
    Served { child, listening, url, first_line, stderr }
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

pub fn save_tiny_model(path: &Path, classes: &[&str], imgsz: Option<u32>, seed: u64) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    tiny_model(classes, imgsz, seed).save(path).unwrap();
}

/// A deterministic model for tests that need to edit weights before saving.
pub fn tiny_model(classes: &[&str], imgsz: Option<u32>, seed: u64) -> folo_vision::FoloModel {
    let cfg = folo_nn::io::ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    if let Some(sz) = imgsz {
        m.set_imgsz(sz);
    }
    m
}

/// Save a seeded 80-class COCO-named nano detector (optionally `coco_fit`, `o2o`, or fused).
pub fn save_coco_model(
    path: &Path,
    head: folo_vision::model::HeadMode,
    imgsz: u32,
    seed: u64,
    coco_fit: bool,
    fuse: bool,
) {
    use folo_nn::Module;
    let mut cfg = folo_nn::io::ModelConfig::new("n", 80).unwrap();
    cfg.head = head.as_str().into();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(folo_vision::preset::COCO_CLASSES.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.set_coco_fit(coco_fit);
    if fuse {
        m.eval();
        m.fuse().unwrap();
    }
    m.save(path).unwrap();
}

pub fn write_synth_yolo(dir: &Path, images: usize, imgsz: u32, classes: &[&str], seed: u64, val_frac: f32) {
    let classes = classes.iter().map(|c| (*c).into()).collect();
    let cfg = SyntheticConfig {
        images,
        classes,
        imgsz,
        seed,
        vary_aspect: false,
        val_fraction: val_frac,
        ..SyntheticConfig::default()
    };
    write_yolo(&cfg, dir, ImageFormat::Png).unwrap();
}

fn parse_folo_header(bytes: &[u8]) -> (usize, Value) {
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    (8 + n, serde_json::from_slice(&bytes[8..8 + n]).unwrap())
}
pub fn edit_folo_meta(path: &Path, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    let bytes = std::fs::read(path).unwrap();
    let (end, mut header) = parse_folo_header(&bytes);
    f(header["__metadata__"].as_object_mut().unwrap());
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&bytes[end..]);
    std::fs::write(path, out).unwrap();
}
/// Flips one bit in the first tensor whose name starts with `tensor`, as a broken copy would.
pub fn damage(path: &Path, tensor: &str) {
    let at = {
        let file = folo_nn::io::FoloFile::open(path).unwrap();
        file.tensor_infos().iter().find(|t| t.name.starts_with(tensor)).unwrap().offsets.0
    };
    let mut bytes = std::fs::read(path).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes[data + at] ^= 1;
    std::fs::write(path, bytes).unwrap();
}
/// Insert or replace string metadata entries in a test checkpoint.
pub fn insert_meta_keys(path: &Path, pairs: &[(&str, &str)]) {
    edit_folo_meta(path, |m| {
        for &(k, v) in pairs {
            m.insert(k.into(), Value::String(v.into()));
        }
    });
}
/// Read all string entries from a `.folo` file's `__metadata__` header.
pub fn read_folo_meta(path: &Path) -> BTreeMap<String, String> {
    let (_, header) = parse_folo_header(&std::fs::read(path).unwrap());
    header["__metadata__"]
        .as_object()
        .unwrap()
        .iter()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect()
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

/// Save a two-frame, discrete-action Omni checkpoint with the environment's class names.
pub fn tiny_omni(path: &Path, env: &str, seed: u64) -> (OmniModelConfig, ActionSpace) {
    save_tiny_omni(path, env, seed, OmniOptions::default())
}

fn write_omni(path: &Path, cfg: OmniModelConfig, space: Option<ActionSpace>, seed: u64) -> OmniModelConfig {
    let model =
        FoloOmniModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).expect("construct tiny omni");
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, space).expect("omni meta");
    save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
    meta.model
}

fn environment(
    name: &str,
    size: usize,
    continuous: Option<bool>,
    class_names: Option<Vec<String>>,
) -> (ActionSpace, WorldActionConfig, Vec<String>) {
    let config = EnvConfig { resolution: [size as u32; 2], max_steps: 16, continuous, ..Default::default() };
    let space = create_env(name, config).expect("built-in env").action_space();
    let action = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes = class_names.unwrap_or_else(|| {
        env_entity_classes(name).expect("env classes").iter().map(|c| (*c).to_string()).collect()
    });
    (space, action, classes)
}

/// Save a seeded Omni fixture with a custom class count and optional names.
pub fn save_custom_tiny_omni(path: &Path, class_names: &[&str], num_classes: usize, seed: u64) {
    let action = WorldActionConfig::Discrete { num_actions: 4 };
    let mut cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], num_classes, 2, action);
    if !class_names.is_empty() {
        cfg = cfg.with_class_names(class_names.iter().map(|s| (*s).to_string()).collect());
    }
    write_omni(path, cfg, None, seed);
}

/// Save a seeded V2 nano detector with the supplied classes and canvas size.
pub fn save_tiny_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

/// Save matching 128px latent Omni and four-channel VAE checkpoints.
pub fn save_tiny_latent_omni_and_vae(
    omni_path: &Path,
    vae_path: &Path,
    env_name: Option<&str>,
    class_names: Option<Vec<String>>,
    seed: u64,
) {
    let vae = save_tiny_vae(vae_path, seed + 100, 0.5);
    let vc = vae.config();
    let size = 32 * vc.downsample;
    let (space, action, classes) = match env_name {
        Some(name) => {
            let (sp, act, cls) = environment(name, size, None, class_names);
            (Some(sp), act, cls)
        }
        None => (None, WorldActionConfig::Discrete { num_actions: 4 }, class_names.unwrap_or_default()),
    };
    let mut cfg = OmniModelConfig::new(OmniScale::TinyTest, [size; 2], classes.len().max(1), 2, action)
        .with_latent(vc.latent_channels, vc.downsample)
        .with_class_names(classes);
    if space.is_some() {
        cfg = cfg.with_reward_done(true);
    }
    write_omni(omni_path, cfg, space, seed);
    let fp = folo_omni::vae_fingerprint(&vae).unwrap().to_string();
    insert_meta_keys(omni_path, &[("folo.omni.vae_latent_scale", "0.5"), ("folo.omni.vae_fingerprint", &fp)]);
}

/// Differences from the default seeded Omni checkpoint.
#[derive(Default)]
pub struct OmniOptions {
    pub continuous: bool,
    pub omit_action_space: bool,
    pub object_prior: bool,
    pub classes: Option<Vec<String>>,
}

/// Save a two-frame Omni checkpoint, returning the actual action space even for legacy metadata.
pub fn save_tiny_omni(
    path: &Path,
    env: &str,
    seed: u64,
    opts: OmniOptions,
) -> (OmniModelConfig, ActionSpace) {
    let (space, action, classes) = environment(env, 32, Some(opts.continuous), opts.classes);
    let mut cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), 2, action)
        .with_class_names(classes)
        .with_reward_done(true);
    if opts.object_prior {
        cfg = cfg.with_object_prior(true);
    }
    let cfg = write_omni(path, cfg, (!opts.omit_action_space).then(|| space.clone()), seed);
    (cfg, space)
}

/// Save a seeded tiny Omni actor-critic policy matching `mcfg` and `space`.
pub fn save_tiny_policy(path: &Path, mcfg: &OmniModelConfig, space: &ActionSpace, seed: u64) {
    let ac_cfg = folo_omni::OmniActorCriticConfig::for_model(mcfg).with_hidden_dim(16).with_num_critics(1);
    let ac =
        folo_omni::OmniActorCritic::new(ac_cfg, &mut folo_core::rng::Rng::seed(seed)).expect("tiny policy");
    folo_omni::save_omni_actor_critic(path, &ac, space, None).expect("save tiny policy");
}

/// Save the standard four-channel VAE for latent tests.
pub fn save_tiny_vae(path: &Path, seed: u64, latent_scale: f32) -> folo_world::WorldVae {
    save_vae(path, seed, latent_scale, 4, 4)
}

/// Save a deterministic VAE, retaining the model for fingerprint checks.
pub fn save_vae(
    path: &Path,
    seed: u64,
    latent_scale: f32,
    channels: usize,
    downsample: usize,
) -> folo_world::WorldVae {
    let cfg = folo_world::WorldVaeConfig::new(channels, downsample)
        .with_base_channels(8)
        .with_groups(4)
        .with_latent_scale(latent_scale);
    let vae =
        folo_world::WorldVae::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).expect("tiny WorldVae");
    folo_world::save_world_vae(path, &vae, &folo_world::WorldVaeMeta::new(cfg).unwrap(), None)
        .expect("save WorldVae");
    vae
}

pub fn save_tiny_world(
    path: &Path,
    env_name: &str,
    continuous: bool,
    latent_channels: Option<usize>,
    reward_done: bool,
    seed: u64,
) {
    use folo_nn::Module;
    let (space, act, _) = environment(env_name, 32, Some(continuous), Some(vec![]));
    let mut cfg = folo_world::WorldModelConfig::new(folo_world::WorldScale::TinyTest, [32, 32], 2, act)
        .with_reward_done(reward_done);
    if let Some(ch) = latent_channels {
        cfg = cfg.with_latent_channels(ch);
    }
    let model = folo_world::FlowWorldModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).unwrap();
    let mut rng = folo_core::rng::Rng::seed(seed.wrapping_add(73));
    {
        let _g = folo_core::no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("reward_done_head.") {
                p.copy_from(&folo_core::Tensor::randn(p.dims(), 0.0, 0.12, &mut rng)).unwrap();
            }
        }
    }
    let meta = folo_world::WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    folo_world::save_world_weights(path, &model, &meta, None).unwrap();
}

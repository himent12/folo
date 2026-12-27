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
use folo_test_support::ChildGuard;
use serde_json::Value;

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}
pub fn vs(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}
pub fn vstr(v: &Value) -> String {
    vs(v).to_string()
}
pub fn varr(v: &Value) -> &[Value] {
    v.as_array().unwrap_or_else(|| panic!("not an array: {v}"))
}
/// Collect all records for the named event in emission order.
pub fn events_of<'a>(lines: &'a [Value], event: &str) -> Vec<&'a Value> {
    lines.iter().filter(|v| v["event"] == event).collect()
}
/// Return the first named event or fail with the complete output for diagnosis.
pub fn first_event<'a>(lines: &'a [Value], event: &str) -> &'a Value {
    lines
        .iter()
        .find(|v| v["event"] == event)
        .unwrap_or_else(|| panic!("missing event `{event}` in {lines:?}"))
}
/// Read a JSON fixture or command output as the expected type.
pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}
/// Check that no temporary weight files remain in the output directory.
#[track_caller]
pub fn assert_no_temp_files(dir: &Path) {
    let entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(folo_nn::io::TEMP_PREFIX))
        .collect();
    assert!(entries.is_empty(), "leftover temp files in {}: {entries:?}", dir.display());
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
    let (stdout, stderr) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
    (out.status.code().unwrap_or(-1), stdout, stderr)
}

pub fn folo(args: &[&str]) -> (i32, String, String) {
    run_cmd(folo_cmd().args(args))
}

pub fn json_lines(stdout: &str) -> Vec<Value> {
    stdout.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON: {l}: {e}"))).collect()
}

pub fn run_cmd_json(cmd: &mut Command) -> (i32, Vec<Value>, String) {
    let (code, stdout, stderr) = run_cmd(cmd);
    (code, json_lines(&stdout), stderr)
}

#[track_caller]
pub fn folo_ok(args: &[&str]) -> Value {
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(args));
    let last = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {args:?}\n{stderr}"));
    assert_eq!(code, 0, "{args:?}: {stderr}: {last}");
    last
}

#[track_caller]
pub fn folo_err(args: &[&str], exit: i32, want: &str) -> Value {
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(args));
    let v = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {args:?}\n{stderr}"));
    let err = v["error"].clone();
    assert_eq!((code, err["code"].as_str()), (exit, Some(want)), "{args:?}: {stderr}: {v}");
    err
}

fn with_json<'a>(prefix: &[&'a str], flags: &'a str) -> Vec<&'a str> {
    let mut a = argv(prefix, flags);
    a.push("--json");
    a
}

pub fn cmd_json(prefix: &[&str], flags: &str) -> (i32, Vec<Value>, String) {
    run_cmd_json(folo_cmd().args(with_json(prefix, flags)))
}

/// All JSON records from a successful command, including progress events.
#[track_caller]
pub fn cmd_lines(prefix: &[&str], flags: &str) -> Vec<Value> {
    let (code, lines, stderr) = cmd_json(prefix, flags);
    assert_eq!(code, 0, "{prefix:?} {flags}: {stderr}");
    lines
}

/// Require the invalid_config error record and exit status 2.
#[track_caller]
pub fn invalid_config(prefix: &[&str], flags: &str) -> Value {
    cmd_err(prefix, flags, 2, "invalid_config")
}

/// Verify that every flag combination is rejected as an invalid configuration.
#[track_caller]
pub fn assert_invalid_configs(prefix: &[&str], cases: &[&str]) {
    for flags in cases {
        invalid_config(prefix, flags);
    }
}

/// Check each command's exit status and structured error code.
#[track_caller]
pub fn assert_cmd_errs(cases: &[(&[&str], &str, i32, &str)]) {
    for &(prefix, flags, exit, code) in cases {
        cmd_err(prefix, flags, exit, code);
    }
}

#[track_caller]
pub fn cmd_ok(prefix: &[&str], flags: &str) -> Value {
    folo_ok(&with_json(prefix, flags))
}

#[track_caller]
pub fn cmd_err(prefix: &[&str], flags: &str, exit: i32, want: &str) -> Value {
    folo_err(&with_json(prefix, flags), exit, want)
}

/// Run the arena fixture with the requested episode, split and seed options.
pub fn synth_arena(family: &str, dir: &Path, flags: &str) -> Value {
    cmd_ok(&[family, "synth", "--env", "arena", "--out", s(dir)], flags)
}

/// Arguments through the output directory, before any resume or transfer flags.
pub fn omni_train<'a>(dataset: &'a Path, output: &'a Path) -> [&'a str; 6] {
    ["omni", "train", "--dataset", s(dataset), "--output", s(output)]
}

/// Arguments for resuming an omni training run.
pub fn omni_resume<'a>(dataset: &'a Path, output: &'a Path, resume: &'a Path) -> [&'a str; 8] {
    ["omni", "train", "--dataset", s(dataset), "--output", s(output), "--resume", s(resume)]
}

/// Arguments for a world training run.
pub fn world_train<'a>(data: &'a Path, output: &'a Path) -> [&'a str; 6] {
    ["world", "train", "--data", s(data), "--out", s(output)]
}

/// Arguments for resuming a world training run.
pub fn world_resume<'a>(data: &'a Path, resume: &'a Path, out: &'a Path) -> [&'a str; 8] {
    ["world", "train", "--data", s(data), "--resume", s(resume), "--out", s(out)]
}

/// Arguments for policy training from weights or a checkpoint.
pub fn rl_train<'a>(weights: &'a Path, dataset: &'a Path, output: &'a Path) -> [&'a str; 8] {
    ["omni", "rl-train", "--weights", s(weights), "--dataset", s(dataset), "--output", s(output)]
}

/// Arguments for resuming a policy into a new output.
pub fn rl_resume<'a>(
    weights: &'a Path,
    dataset: &'a Path,
    resume: &'a Path,
    output: &'a Path,
) -> Vec<&'a str> {
    let mut args = vec!["omni", "rl-train", "--weights", s(weights), "--dataset", s(dataset)];
    args.extend(["--resume", s(resume), "--output", s(output)]);
    args
}

/// Model and input for single-image or temporal detection.
pub fn omni_detect<'a>(model: &'a Path, input: &'a str, path: &'a Path) -> [&'a str; 6] {
    ["omni", "detect", "--model", s(model), input, s(path)]
}

#[track_caller]
pub fn synth_cli(dir: &Path, images: usize, imgsz: usize, flags: &str) -> Vec<Value> {
    let (n, sz) = (images.to_string(), imgsz.to_string());
    let (code, lines, stderr) =
        cmd_json(&["dataset", "synth", s(dir), "--images", &n, "--imgsz", &sz], flags);
    assert_eq!(code, 0, "synth {dir:?}: {stderr}");
    lines
}

pub fn kill_tree(child: &mut ChildGuard) {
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
    let out = pipe(Box::new(child.stdout.take().unwrap()));
    let err = pipe(Box::new(child.stderr.take().unwrap()));
    let start = Instant::now();
    let fail = |c: &mut ChildGuard, what: &str| -> ! {
        kill_tree(c);
        panic!("{cmd:?} {what} after {deadline:?}");
    };
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        if start.elapsed() >= deadline {
            fail(&mut child, "still runs");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut read = |rx: mpsc::Receiver<String>| {
        rx.recv_timeout(deadline.saturating_sub(start.elapsed()))
            .unwrap_or_else(|_| fail(&mut child, "exited, but a descendant still holds its output"))
    };
    let (o, e) = (read(out), read(err));
    (status.code().unwrap_or(-1), o, e)
}

/// Interactive JSON-lines child with bounded reads and shutdown.
pub struct JsonPipe {
    child: ChildGuard,
    lines: mpsc::Receiver<String>,
}

impl JsonPipe {
    /// Spawn a guarded child and collect flushed records without waiting for EOF.
    pub fn start(cmd: &mut Command) -> Self {
        Self::with_stdin(cmd, Stdio::piped())
    }

    /// Read progress from a command with a caller-selected input stream.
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

    /// Write a frame or a fragment of one.
    pub fn send(&mut self, bytes: &[u8]) {
        self.child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
        self.child.stdin.as_mut().unwrap().flush().unwrap();
    }

    /// Require the next record within the deadline.
    pub fn next(&self) -> Value {
        let line = self.lines.recv_timeout(DEFAULT_TIMEOUT).expect("expected flushed JSON line");
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON `{line}`: {e}"))
    }

    /// Close the writer to signal EOF.
    pub fn eof(&mut self) {
        drop(self.child.stdin.take());
    }

    /// Interrupt a live prediction after the first frame and check its final record.
    #[cfg(unix)]
    pub fn interrupt_prediction(&self) -> Value {
        assert_match(&self.next(), serde_json::json!({"event":"prediction","frame":0}));
        let pid = self.child.id().to_string();
        assert!(Command::new("kill").args(["-INT", &pid]).status().unwrap().success());
        let done = self.next();
        assert_match(
            &done,
            serde_json::json!({
                "event":"done","frames":1,"stopped_early":true,"stop_reason":"interrupted"
            }),
        );
        done
    }

    /// Check exit status and that there are no unconsumed records.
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
    let mut child = ChildGuard::new(
        cmd.args(["--stdin-rgb24", "2x1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    drop(child.stdout.take());
    child.stdin.as_mut().unwrap().write_all(&[0; 6]).unwrap();
    let status =
        wait_exit_within(&mut child, DEFAULT_TIMEOUT).expect("exit on closed stdout while stdin is open");
    assert_eq!(status.code(), Some(1));
}

pub fn read_line_within(r: impl Read + Send + 'static, timeout: Duration) -> String {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut reader, mut line, mut sink) = (BufReader::new(r), String::new(), String::new());
        let _ = reader.read_line(&mut line);
        let _ = tx.send(line);
        while reader.read_line(&mut sink).unwrap_or(0) > 0 {
            sink.clear();
        }
    });
    rx.recv_timeout(timeout).expect("child wrote a line before the deadline")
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

/// Background stderr drainer for [`Served`], started before waiting on stdout so verbose logs cannot
/// fill the OS pipe buffer during startup.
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
            let native = |p: &Path| p.to_string_lossy().replace('/', "\\");
            let mut c = Command::new("cmd");
            c.args(["/C", "mklink", "/J"]).arg(native(&link)).arg(native(target));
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

pub fn edit_folo_meta(path: &Path, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    let bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    f(header["__metadata__"].as_object_mut().unwrap());
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&bytes[8 + n..]);
    std::fs::write(path, out).unwrap();
}

/// Insert or replace string metadata entries in a test checkpoint.
pub fn insert_meta_keys(path: &Path, pairs: &[(&str, &str)]) {
    edit_folo_meta(path, |meta| {
        for &(k, v) in pairs {
            meta.insert(k.into(), Value::String(v.into()));
        }
    });
}

/// Serve one response on loopback and return the request URL and worker handle.
pub fn spawn_http_once(path: &str, response: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req = [0u8; 2048];
            let _ = stream.read(&mut req);
            let _ = stream.write_all(&response);
            let _ = stream.flush();
        }
    });
    (format!("http://{addr}{path}"), handle)
}

pub fn read_folo_meta(path: &Path) -> BTreeMap<String, String> {
    let bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    header["__metadata__"]
        .as_object()
        .unwrap()
        .iter()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect()
}

/// Look up a named argument in a command description.
pub fn described_arg<'a>(doc: &'a Value, name: &str) -> &'a Value {
    varr(&doc["args"])
        .iter()
        .find(|a| vs(&a["name"]) == name)
        .unwrap_or_else(|| panic!("missing argument {name} in {doc}"))
}

/// Match the named arguments in a command description against their expected fields.
#[track_caller]
pub fn assert_described_args(doc: &Value, checks: &[(&str, Value)]) {
    for (name, expected) in checks {
        assert_match(described_arg(doc, name), expected.clone());
    }
}

#[track_caller]
pub fn assert_describe_has(path: &[&str], field: &str, wants: &[&str]) -> Value {
    let mut args = vec!["describe"];
    args.extend_from_slice(path);
    let desc = cmd_ok(&args, "");
    let got: Vec<&str> = varr(&desc[field]).iter().map(|c| vs(&c["name"])).collect();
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
    let wants: Vec<&str> = words.split_whitespace().collect();
    assert_describe_has(path, field, &wants)
}

/// The preset with the smallest measured median latency.
pub fn fastest_preset(report: &Value) -> Option<&str> {
    varr(&report["presets"])
        .iter()
        .min_by(|a, b| a["median_ms"].as_f64().unwrap().total_cmp(&b["median_ms"].as_f64().unwrap()))
        .unwrap()["preset"]
        .as_str()
}

#[track_caller]
pub fn assert_near(v: &Value, want: f64, tol: f64) {
    let got = v.as_f64().unwrap_or_else(|| panic!("expected number, got {v}"));
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() < tol,
        "expected {want} +/- {tol}, got {got}"
    );
}

/// Save a deterministic small Omni checkpoint for the given environment and context length.
pub fn tiny_omni(path: &Path, env: &str, ctx: usize) {
    let _ = save_tiny_omni(path, env, ctx, false, true, false, None, 7);
}

/// Save a seeded Omni fixture with a custom class count and optional names.
pub fn save_custom_tiny_omni(path: &Path, class_names: &[&str], num_classes: usize, seed: u64) {
    let mut cfg = folo_omni::OmniModelConfig::new(
        folo_omni::OmniScale::TinyTest,
        [32, 32],
        num_classes,
        2,
        folo_world::WorldActionConfig::Discrete { num_actions: 4 },
    );
    if !class_names.is_empty() {
        cfg = cfg.with_class_names(class_names.iter().map(|s| (*s).to_string()).collect());
    }
    let model = folo_omni::FoloOmniModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).unwrap();
    let meta = folo_omni::OmniWeightsMeta::new(cfg, folo_world::OdeSolver::Euler, 1, None).unwrap();
    folo_omni::save_omni_weights(path, &model, &meta, None).unwrap();
}

/// Save a seeded V2 nano detector with the supplied classes and canvas size.
pub fn save_tiny_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

/// Save matching latent Omni and VAE checkpoints with the requested spatial scale.
pub fn save_tiny_latent_omni_and_vae(
    omni_path: &Path,
    vae_path: &Path,
    env_name: Option<&str>,
    class_names: Option<Vec<String>>,
    downsample: usize,
    latent_channels: usize,
    seed: u64,
) {
    let size = 32 * downsample;
    let vae = save_vae(vae_path, seed + 100, 0.5, latent_channels, downsample);
    let (space, act_cfg, classes) = if let Some(env_name) = env_name {
        let env = folo_data::world::create_env(
            env_name,
            folo_data::world::EnvConfig {
                resolution: [size as u32, size as u32],
                max_steps: 16,
                ..Default::default()
            },
        )
        .expect("create env");
        let space = env.action_space();
        let act_cfg = folo_world::WorldActionConfig::from_action_space(&space).expect("action config");
        let classes = class_names.unwrap_or_else(|| {
            folo_data::world::env_entity_classes(env_name)
                .expect("classes")
                .iter()
                .map(|c| (*c).to_string())
                .collect()
        });
        (Some(space), act_cfg, classes)
    } else {
        (None, folo_world::WorldActionConfig::Discrete { num_actions: 4 }, class_names.unwrap_or_default())
    };
    let mut cfg = folo_omni::OmniModelConfig::new(
        folo_omni::OmniScale::TinyTest,
        [size, size],
        classes.len().max(1),
        2,
        act_cfg,
    )
    .with_latent(latent_channels, downsample)
    .with_class_names(classes);
    if space.is_some() {
        cfg = cfg.with_reward_done(true);
    }
    let model = folo_omni::FoloOmniModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).unwrap();
    let meta = folo_omni::OmniWeightsMeta::new(cfg, folo_world::OdeSolver::Euler, 1, space).unwrap();
    folo_omni::save_omni_weights(omni_path, &model, &meta, None).unwrap();
    let fp = folo_omni::vae_fingerprint(&vae).unwrap();
    insert_meta_keys(
        omni_path,
        &[("folo.omni.vae_latent_scale", "0.5"), ("folo.omni.vae_fingerprint", &fp.to_string())],
    );
}

#[allow(clippy::too_many_arguments)]
pub fn save_tiny_omni(
    path: &Path,
    env_name: &str,
    context_len: usize,
    continuous: bool,
    save_action_space: bool,
    object_prior: bool,
    class_override: Option<Vec<String>>,
    seed: u64,
) -> (folo_omni::OmniModelConfig, folo_data::world::ActionSpace) {
    let env = folo_data::world::create_env(
        env_name,
        folo_data::world::EnvConfig {
            resolution: [32, 32],
            max_steps: 16,
            continuous: Some(continuous),
            ..Default::default()
        },
    )
    .expect("built-in env");
    let space = env.action_space();
    let act_cfg = folo_world::WorldActionConfig::from_action_space(&space).expect("action config");
    let classes: Vec<String> = class_override.unwrap_or_else(|| {
        folo_data::world::env_entity_classes(env_name)
            .expect("env classes")
            .iter()
            .map(|c| (*c).to_string())
            .collect()
    });
    let mut cfg = folo_omni::OmniModelConfig::new(
        folo_omni::OmniScale::TinyTest,
        [32, 32],
        classes.len(),
        context_len,
        act_cfg,
    )
    .with_class_names(classes)
    .with_reward_done(true);
    if object_prior {
        cfg = cfg.with_object_prior(true);
    }
    let model = folo_omni::FoloOmniModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed))
        .expect("construct tiny omni");
    let meta = folo_omni::OmniWeightsMeta::new(
        cfg.clone(),
        folo_world::OdeSolver::Euler,
        1,
        save_action_space.then(|| space.clone()),
    )
    .expect("omni meta");
    folo_omni::save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
    (cfg, space)
}

pub fn save_tiny_policy(
    path: &Path,
    mcfg: &folo_omni::OmniModelConfig,
    space: &folo_data::world::ActionSpace,
    seed: u64,
) {
    let ac_cfg = folo_omni::OmniActorCriticConfig::for_model(mcfg).with_hidden_dim(16).with_num_critics(1);
    let ac = folo_omni::OmniActorCritic::new(ac_cfg, &mut folo_core::rng::Rng::seed(seed))
        .expect("construct tiny policy");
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
        .expect("save tiny WorldVae");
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
    let space = folo_data::world::create_env(
        env_name,
        folo_data::world::EnvConfig {
            resolution: [32, 32],
            continuous: Some(continuous),
            ..Default::default()
        },
    )
    .unwrap()
    .action_space();
    let act = if continuous {
        folo_world::WorldActionConfig::Continuous { dim: space.size() }
    } else {
        folo_world::WorldActionConfig::Discrete { num_actions: space.size() }
    };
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
    let meta = folo_world::WorldWeightsMeta::new(cfg, folo_world::OdeSolver::Euler, 1, Some(space)).unwrap();
    folo_world::save_world_weights(path, &model, &meta, None).unwrap();
}

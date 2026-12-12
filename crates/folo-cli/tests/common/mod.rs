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

pub fn folo_ok(args: &[&str]) -> Value {
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(args));
    let last = lines.into_iter().last().unwrap_or_else(|| panic!("empty stdout for {args:?}\n{stderr}"));
    assert_eq!(code, 0, "{args:?}: {stderr}: {last}");
    last
}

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
pub fn cmd_ok(prefix: &[&str], flags: &str) -> Value {
    folo_ok(&with_json(prefix, flags))
}
pub fn cmd_err(prefix: &[&str], flags: &str, exit: i32, want: &str) -> Value {
    folo_err(&with_json(prefix, flags), exit, want)
}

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
    let cfg = folo_nn::io::ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    if let Some(sz) = imgsz {
        m.set_imgsz(sz);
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

pub fn assert_near(v: &Value, want: f64, tol: f64) {
    let got = v.as_f64().unwrap_or_else(|| panic!("expected number, got {v}"));
    assert!((got - want).abs() < tol, "expected {want} +/- {tol}, got {got}");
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

pub fn save_tiny_vae(path: &Path, seed: u64, latent_scale: f32) -> folo_world::WorldVaeConfig {
    let cfg = folo_world::WorldVaeConfig::new(4, 4)
        .with_base_channels(8)
        .with_groups(4)
        .with_latent_scale(latent_scale);
    let vae =
        folo_world::WorldVae::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).expect("tiny WorldVae");
    folo_world::save_world_vae(path, &vae, &folo_world::WorldVaeMeta::new(cfg.clone()).unwrap(), None)
        .expect("save tiny WorldVae");
    cfg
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

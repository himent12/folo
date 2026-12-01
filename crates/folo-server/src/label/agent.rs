//! The [`Agent`] trait (one labeling call to a coding-agent CLI) and what its implementations share: finding the
//! CLI on this machine and running it as a child process with a deadline and a cancel switch.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use folo_api::{LabelAgent, LabelAgentId, LabelEffort, LabelModel, LabelUsage};

pub use super::ask::{BatchError, Event, MAX_CALLS, ask, failure_hint};
pub use super::faults::{BUSY, fault_hint, is_limit, is_transient, limit_hint, reset_time, retry_after};
use super::tree::Tree;

/// How long one agent call may take.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(300);
/// How long a CLI may take to answer a question about itself (`--version`, its model list).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const PROBE_TTL: Duration = Duration::from_secs(60);
pub(super) const POLL: Duration = Duration::from_millis(40);
const PIPE_GRACE: Duration = Duration::from_secs(2);
const KILL_DRAIN: Duration = Duration::from_millis(250);
const MAX_STDOUT_BYTES: usize = 16 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 1024 * 1024;

/// One call: a prompt and the images it is about.
pub struct AgentRequest<'a> {
    /// The standing instructions ([`super::prompt::SYSTEM`]).
    pub system: &'a str,
    /// The request ([`super::prompt::user_prompt`]).
    pub prompt: &'a str,
    /// The images, JPEG-encoded, in the order the prompt numbers them.
    pub images: &'a [Vec<u8>],
    /// The JSON Schema of the reply ([`super::prompt::reply_schema`]), for agents that enforce one.
    pub schema: &'a serde_json::Value,
    /// The model to ask for (`None`: the CLI's default).
    pub model: Option<&'a str>,
    /// Reasoning effort.
    pub effort: LabelEffort,
    /// Ask for the provider's faster service tier ([`LabelAgent::fast`]); agents without one ignore it.
    pub fast: bool,
    /// An existing folder of this call's own, for files the CLI needs on disk; the caller removes it.
    pub scratch: &'a Path,
    /// Set to end the call early ([`AgentError::Cancelled`]).
    pub cancel: &'a AtomicBool,
}

/// What a call returned.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentReply {
    /// The model's final message.
    pub text: String,
    /// What the call used (`calls` is 1).
    pub usage: LabelUsage,
}

/// Why a call returned nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentError {
    /// The CLI could not be started, or said something FOLO does not understand.
    Unavailable(String),
    /// The CLI ran and reported an error (not signed in, an unknown model, a limit, a passing fault).
    Failed(Failure),
    /// No answer within [`CALL_TIMEOUT`]; the process was killed.
    Timeout(LabelUsage),
    /// The cancel switch was set; the process was killed.
    Cancelled(LabelUsage),
}

impl AgentError {
    /// [`AgentError::Failed`] with `message` alone.
    pub fn failed(message: impl Into<String>) -> AgentError {
        AgentError::Failed(Failure::new(message))
    }

    /// Attaches `used` when this error is a timeout or a cancel.
    pub fn with_used(self, used: LabelUsage) -> AgentError {
        match self {
            AgentError::Timeout(_) => AgentError::Timeout(used),
            AgentError::Cancelled(_) => AgentError::Cancelled(used),
            other => other,
        }
    }
}

/// An error a CLI reported.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Failure {
    /// Its full message (classification reads all of it; [`Failure::shown`] caps it).
    pub message: String,
    /// The HTTP status reported in a dedicated field (e.g. Claude Code's `api_error_status`).
    pub status: Option<u16>,
    /// What the call used before it failed.
    pub used: LabelUsage,
}

impl Failure {
    /// A failure with `message` alone.
    pub fn new(message: impl Into<String>) -> Failure {
        Failure { message: message.into(), ..Failure::default() }
    }
    /// Whether the same call can get past it a little later ([`is_transient`]).
    pub fn is_transient(&self) -> bool {
        is_transient(&self.message, self.status)
    }
    /// The message capped to [`folo_api::codes::MAX_MESSAGE_CHARS`].
    pub fn shown(&self) -> String {
        folo_api::codes::cap(&self.message, folo_api::codes::MAX_MESSAGE_CHARS)
    }
}

/// A coding agent that can label images.
pub trait Agent: Send + Sync + 'static {
    /// Which agent this is.
    fn id(&self) -> LabelAgentId;
    /// Availability, version and models on this machine.
    fn info(&self) -> LabelAgent;
    /// Default images per call.
    fn default_batch(&self) -> usize;
    /// Longest side in pixels of an image sent to this agent.
    fn image_side(&self) -> u32 {
        super::run::AGENT_IMAGE_SIDE
    }
    /// Whether the faster service tier is available for `model`.
    fn check_fast(&self, _model: Option<&str>) -> Result<(), String> {
        Err(format!("{} has no faster service tier", self.id().display_name()))
    }
    /// Resolves `(model, effort)` before a run or benchmark records them.
    fn resolve_request(
        &self,
        model: Option<String>,
        effort: Option<LabelEffort>,
    ) -> Result<(Option<String>, LabelEffort), String> {
        let info = self.info();
        Ok((model.or(info.default_model), effort.unwrap_or(info.default_effort)))
    }
    /// One-time run notice, if any.
    fn notice(&self) -> Option<String> {
        None
    }
    /// Labels one batch: one model request, no tools.
    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError>;
    /// Actionable hint for a failure message.
    fn hint(&self, _message: &str) -> Option<String> {
        None
    }
}

/// A probed value cached for [`PROBE_TTL`].
pub struct Memo<T>(Mutex<Option<(Instant, T)>>);

impl<T: Clone> Memo<T> {
    /// An empty memo.
    pub const fn new() -> Memo<T> {
        Memo(Mutex::new(None))
    }
    /// The remembered value, or `find()`'s when absent or expired.
    pub fn get(&self, find: impl FnOnce() -> T) -> T {
        self.get_where(|_| true, find)
    }
    /// Forgets the remembered value when `stale` holds.
    pub fn forget_if(&self, stale: impl FnOnce(&T) -> bool) {
        let mut slot = self.0.lock().unwrap();
        if slot.as_ref().is_some_and(|(_, v)| stale(v)) {
            *slot = None;
        }
    }
    /// Like [`Memo::get`], recomputing when `current` is false.
    pub fn get_where(&self, current: impl FnOnce(&T) -> bool, find: impl FnOnce() -> T) -> T {
        let mut slot = self.0.lock().unwrap();
        if let Some((at, v)) = &*slot
            && at.elapsed() < PROBE_TTL
            && current(v)
        {
            return v.clone();
        }
        let v = find();
        *slot = Some((Instant::now(), v.clone()));
        v
    }
}

impl<T: Clone> Default for Memo<T> {
    fn default() -> Self {
        Memo::new()
    }
}

/// Where an agent's CLI is and what version it reports, probed on demand.
pub struct Cli {
    name: &'static str,
    env: &'static str,
    probed: Memo<Option<(PathBuf, String)>>,
}

impl Cli {
    /// The CLI called `name` on `PATH`, unless `env` names another executable.
    pub const fn new(name: &'static str, env: &'static str) -> Cli {
        Cli { name, env, probed: Memo::new() }
    }

    /// The executable and its version, from one probe (`None`: not installed).
    pub fn found_pair(&self) -> Option<(PathBuf, String)> {
        self.probed.get(|| {
            let path = std::env::var_os(self.env)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .or_else(|| which(self.name))?;
            let mut cmd = Command::new(&path);
            cmd.arg("--version");
            let out = run(cmd, None, PROBE_TIMEOUT, &AtomicBool::new(false)).ok()?;
            Some((path, out.success.then(|| version_of(&out.stdout)).flatten()?))
        })
    }

    /// The executable to start, or why there is none.
    pub fn path(&self) -> Result<PathBuf, AgentError> {
        self.found_pair()
            .map(|(p, _)| p)
            .ok_or_else(|| AgentError::Unavailable(format!("`{}` was not found on this machine", self.name)))
    }

    /// The version `--version` printed (`None`: not installed).
    pub fn version(&self) -> Option<String> {
        self.found_pair().map(|(_, v)| v)
    }

    #[cfg(test)]
    pub(crate) fn remember(&self, path: &str, version: &str) {
        self.probed.get_where(|_| false, || Some((PathBuf::from(path), version.into())));
    }

    /// Forgets the probe when it found `version`.
    pub fn forget_version(&self, version: &str) {
        self.probed.forget_if(|f| f.as_ref().is_some_and(|(_, v)| v == version));
    }

    /// How to make the CLI available.
    pub fn hint(&self, install: &str) -> String {
        format!("{install}, or point {} at its executable; then reload", self.env)
    }

    pub(super) fn agent_info(
        &self,
        id: LabelAgentId,
        install: &str,
        version: Option<String>,
        models: Vec<LabelModel>,
        default_model: Option<String>,
        fast: bool,
    ) -> LabelAgent {
        let available = version.is_some();
        LabelAgent {
            id,
            name: id.display_name().into(),
            available,
            hint: (!available).then(|| self.hint(install)),
            version,
            models,
            default_model,
            default_effort: LabelEffort::Low,
            fast,
        }
    }
}

fn version_of(stdout: &str) -> Option<String> {
    stdout.split_whitespace().find(|w| w.starts_with(|c: char| c.is_ascii_digit())).map(str::to_string)
}

fn which(name: &str) -> Option<PathBuf> {
    let exts: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat"] } else { &[""] };
    std::env::split_paths(&std::env::var_os("PATH")?)
        .flat_map(|dir| exts.iter().map(move |ext| dir.join(format!("{name}{ext}"))))
        .find(|p| p.is_file())
}

pub(super) fn user_home() -> Option<PathBuf> {
    let (a, b) = if cfg!(windows) { ("USERPROFILE", "HOME") } else { ("HOME", "USERPROFILE") };
    std::env::var_os(a).or_else(|| std::env::var_os(b)).filter(|v| !v.is_empty()).map(PathBuf::from)
}

pub(super) fn cli_hint(
    msg: &str,
    signed_out: &[&str],
    login: &str,
    extra: Option<(&str, &str)>,
    limits: &[&str],
    no_reply: &[&str],
    probe: &str,
) -> Option<String> {
    let m = msg.to_lowercase();
    if signed_out.iter().any(|w| m.contains(w)) {
        Some(login.into())
    } else if let Some((needle, hint)) = extra
        && m.contains(needle)
    {
        Some(hint.into())
    } else if let Some(hint) = fault_hint(msg, None) {
        Some(hint)
    } else if limits.iter().any(|w| m.contains(w)) {
        Some(limit_hint(msg, None))
    } else if m.contains("model") {
        Some("pick another model: this account may not have access to that one".into())
    } else if no_reply.iter().any(|w| m.contains(w)) {
        Some(probe.into())
    } else {
        None
    }
}

/// Condvar-backed one-shot completion signal.
pub(super) struct DoneSignal {
    done: Mutex<bool>,
    cv: Condvar,
}

impl DoneSignal {
    pub(super) fn new() -> DoneSignal {
        DoneSignal { done: Mutex::new(false), cv: Condvar::new() }
    }
    fn lock(&self) -> MutexGuard<'_, bool> {
        self.done.lock().unwrap_or_else(|p| p.into_inner())
    }
    pub(super) fn mark(&self) {
        *self.lock() = true;
        self.cv.notify_all();
    }
    pub(super) fn is_done(&self) -> bool {
        *self.lock()
    }
    pub(super) fn wait_timeout(&self, wait: Duration) -> bool {
        let mut done = self.lock();
        if *done || wait.is_zero() {
            return *done;
        }
        let deadline = Instant::now().checked_add(wait);
        while !*done {
            done = match deadline {
                None => self.cv.wait(done).unwrap_or_else(|p| p.into_inner()),
                Some(end) => {
                    let rem = end.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    self.cv.wait_timeout(done, rem).unwrap_or_else(|p| p.into_inner()).0
                }
            };
        }
        *done
    }
}

pub(super) fn join_bounded(handle: JoinHandle<()>, done: &DoneSignal, wait: Duration) -> bool {
    done.wait_timeout(wait) && {
        let _ = handle.join();
        true
    }
}

pub(super) fn spawn_tree(cmd: &mut Command, strict: bool) -> Result<(Child, Tree, String), AgentError> {
    Tree::prepare(cmd);
    let program = cmd.get_program().to_string_lossy().into_owned();
    let unavail = |e: std::io::Error| AgentError::Unavailable(format!("starting `{program}`: {e}"));
    let mut child = cmd.spawn().map_err(unavail)?;
    let tree = (if strict { Tree::start_strict(&child) } else { Tree::start(&child) }).map_err(|e| {
        let _ = child.kill();
        let _ = child.wait();
        unavail(e)
    })?;
    Ok((child, tree, program))
}

/// Why [`run_kept`]'s child was killed, and what it had printed by then.
pub type Killed = Box<(AgentError, Output)>;

/// What a finished child printed.
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// Whether it exited with status 0.
    pub success: bool,
    /// Its standard output.
    pub stdout: String,
    /// Its standard error.
    pub stderr: String,
}

pub(super) struct Piped {
    bytes: Mutex<VecDeque<u8>>,
    max_bytes: usize,
    pub(super) done: DoneSignal,
}

impl Piped {
    pub(super) fn new(max_bytes: usize) -> Arc<Piped> {
        Arc::new(Piped { bytes: Mutex::new(VecDeque::new()), max_bytes, done: DoneSignal::new() })
    }

    pub(super) fn read_joined(
        mut pipe: impl Read + Send + 'static,
        max_bytes: usize,
    ) -> (Arc<Piped>, JoinHandle<()>) {
        let piped = Self::new(max_bytes);
        let out = piped.clone();
        let handle = std::thread::spawn(move || {
            let mut chunk = [0u8; 16 * 1024];
            while let Ok(n @ 1..) = pipe.read(&mut chunk) {
                out.push(&chunk[..n]);
            }
            drop(pipe);
            out.done.mark();
        });
        (piped, handle)
    }

    pub(super) fn push(&self, chunk: &[u8]) {
        let mut buf = self.bytes.lock().unwrap_or_else(|p| p.into_inner());
        if chunk.len() >= self.max_bytes {
            buf.clear();
            buf.extend(&chunk[chunk.len() - self.max_bytes..]);
        } else {
            let excess = buf.len().saturating_add(chunk.len()).saturating_sub(self.max_bytes);
            buf.drain(..excess);
            buf.extend(chunk);
        }
    }

    pub(super) fn drain_text(&self, wait: Duration) -> String {
        let _ = self.done.wait_timeout(wait);
        let all: Vec<u8> = self.bytes.lock().unwrap_or_else(|p| p.into_inner()).iter().copied().collect();
        String::from_utf8_lossy(&all).into_owned()
    }

    pub(super) fn text(&self) -> String {
        self.drain_text(Duration::ZERO)
    }
}

/// Runs `cmd` to its end, feeding it `stdin` (then closing it), and returns what it printed.
pub fn run(
    cmd: Command,
    stdin: Option<Vec<u8>>,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<Output, AgentError> {
    run_kept(cmd, stdin, timeout, cancel).map_err(|killed| killed.0)
}

/// [`run`], keeping what the child printed when it was killed (a timeout, a cancel).
pub fn run_kept(
    cmd: Command,
    stdin: Option<Vec<u8>>,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<Output, Killed> {
    let (outcome, stdout, stderr) =
        run_to_end(cmd, stdin, timeout, cancel, PIPE_GRACE).map_err(|e| Box::new((e, Output::default())))?;
    let out = Output { success: false, stdout: stdout.text(), stderr: stderr.text() };
    match outcome {
        Ok(success) => Ok(Output { success, ..out }),
        Err(e) => Err(Box::new((e, out))),
    }
}

type Ended = (Result<bool, AgentError>, Arc<Piped>, Arc<Piped>);

fn run_to_end(
    mut cmd: Command,
    stdin: Option<Vec<u8>>,
    timeout: Duration,
    cancel: &AtomicBool,
    grace: Duration,
) -> Result<Ended, AgentError> {
    cmd.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if cancel.load(Ordering::Relaxed) {
        return Err(AgentError::Cancelled(LabelUsage::default()));
    }
    let (mut child, tree, program) = spawn_tree(&mut cmd, false)?;
    if let Some(bytes) = stdin {
        let mut pipe = child.stdin.take().expect("stdin is piped");
        std::thread::spawn(move || drop(pipe.write_all(&bytes)));
    }
    let stdout = Piped::read_joined(child.stdout.take().expect("stdout is piped"), MAX_STDOUT_BYTES).0;
    let stderr = Piped::read_joined(child.stderr.take().expect("stderr is piped"), MAX_STDERR_BYTES).0;
    let (deadline, mut exited) = (Instant::now() + timeout, None::<(bool, Instant)>);
    let outcome = loop {
        if exited.is_none() {
            match child.try_wait() {
                Ok(Some(s)) => exited = Some((s.success(), Instant::now())),
                Ok(None) => {}
                Err(e) => break Err(AgentError::Unavailable(format!("waiting for `{program}`: {e}"))),
            }
        }
        match exited {
            Some((ok, at)) if (stdout.done.is_done() && stderr.done.is_done()) || at.elapsed() >= grace => {
                break Ok(ok);
            }
            _ if cancel.load(Ordering::Relaxed) => break Err(AgentError::Cancelled(LabelUsage::default())),
            _ if Instant::now() >= deadline => break Err(AgentError::Timeout(LabelUsage::default())),
            _ => std::thread::sleep(POLL),
        }
    };
    if outcome.is_err() || !(stdout.done.is_done() && stderr.done.is_done()) {
        tree.kill(&mut child);
        let drained = Instant::now() + KILL_DRAIN;
        let _ = stdout.done.wait_timeout(drained.saturating_duration_since(Instant::now()));
        let _ = stderr.done.wait_timeout(drained.saturating_duration_since(Instant::now()));
    }
    Ok((outcome, stdout, stderr))
}

/// The last non-empty line of `text`, shortened.
pub fn last_line(text: &str) -> Option<String> {
    let line = text.lines().rev().map(str::trim).find(|l| !l.is_empty())?;
    Some(folo_api::codes::cap(line, folo_api::codes::MAX_MESSAGE_CHARS))
}

#[cfg(test)]
pub(super) fn output(stdout: &str, stderr: &str, success: bool) -> Output {
    Output { success, stdout: stdout.into(), stderr: stderr.into() }
}

#[cfg(test)]
pub(super) fn test_req<'a>(
    scratch: &'a Path,
    images: &'a [Vec<u8>],
    model: Option<&'a str>,
    effort: LabelEffort,
    schema: &'a serde_json::Value,
    cancel: &'a AtomicBool,
) -> AgentRequest<'a> {
    AgentRequest {
        system: "label things",
        prompt: "Classes: car",
        images,
        schema,
        model,
        effort,
        fast: false,
        scratch,
        cancel,
    }
}

#[cfg(test)]
pub(super) fn shell(script: &str) -> Command {
    let mut cmd = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
    cmd.arg(if cfg!(windows) { "/C" } else { "-c" }).arg(script);
    cmd
}

#[cfg(test)]
pub(super) const PRINT_AND_HANG: &str = if cfg!(windows) {
    "type out.txt & type nul > printed & ping -n 60 127.0.0.1 > NUL"
} else {
    "cat out.txt; touch printed; sleep 60"
};

#[cfg(test)]
pub(super) fn cancel_when(marker: PathBuf) -> Arc<AtomicBool> {
    let cancel = Arc::new(AtomicBool::new(false));
    let set = cancel.clone();
    std::thread::spawn(move || {
        let t0 = Instant::now();
        while !marker.exists() && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(10));
        }
        set.store(true, Ordering::Relaxed);
    });
    cancel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_runner_and_piped_windows() {
        let (no, s, ms) = (AtomicBool::new(false), Duration::from_secs, Duration::from_millis);
        for (raw, want) in [
            ("2.1.302 (Claude Code)\n", Some("2.1.302")),
            ("codex-cli 0.167.0\n", Some("0.167.0")),
            ("1.5.13\n", Some("1.5.13")),
            ("command not found", None),
        ] {
            assert_eq!(version_of(raw).as_deref(), want);
        }
        let missing = || Command::new("folo-no-such-agent-cli");
        let r = run(missing(), None, PROBE_TIMEOUT, &no);
        assert!(matches!(r.err(), Some(AgentError::Unavailable(m)) if m.contains("folo-no-such-agent-cli")));
        let cli = Cli::new("folo-no-such-agent-cli", "FOLO_TEST_NO_SUCH_AGENT_BIN");
        assert!(cli.version().is_none() && cli.path().is_err());

        let out = run(shell("echo hello"), None, CALL_TIMEOUT, &no).unwrap();
        assert!(out.success && out.stdout.trim() == "hello");
        let out = run(shell("echo oops 1>&2 && exit 3"), None, CALL_TIMEOUT, &no).unwrap();
        assert!(!out.success && last_line(&out.stderr).as_deref() == Some("oops"));

        let input = "x\n".repeat(1 << 19).into_bytes();
        let echo = if cfg!(windows) { shell("findstr x") } else { Command::new("cat") };
        let out = run(echo, Some(input.clone()), CALL_TIMEOUT, &no).unwrap();
        assert!(out.success && out.stdout.replace('\r', "").len() == input.len());

        let sleep = if cfg!(windows) { "ping -n 30 127.0.0.1 > NUL" } else { "sleep 30" };
        let t0 = Instant::now();
        assert_eq!(
            run(shell(sleep), None, ms(200), &no).err(),
            Some(AgentError::Timeout(Default::default()))
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(ms(200));
            c.store(true, Ordering::Relaxed);
        });
        let canc = Some(AgentError::Cancelled(Default::default()));
        assert_eq!(run(shell(sleep), None, PROBE_TIMEOUT, &cancel).err(), canc);
        assert_eq!(run(missing(), None, PROBE_TIMEOUT, &cancel).err(), canc);
        assert!(t0.elapsed() < s(10));

        let dir = folo_test_support::TestDir::new("label-run-kept");
        std::fs::write(dir.path().join("out.txt"), "printed\n").unwrap();
        let mut cmd = shell(PRINT_AND_HANG);
        cmd.current_dir(dir.path());
        let (e, out) = *run_kept(cmd, None, s(90), &cancel_when(dir.path().join("printed"))).unwrap_err();
        assert_eq!((e, out.stdout.trim()), (AgentError::Cancelled(Default::default()), "printed"));

        let bg = if cfg!(windows) {
            "start /B ping -n 120 127.0.0.1 > NUL & echo done"
        } else {
            "sleep 120 & echo done"
        };
        let t1 = Instant::now();
        let (oc, so, se) = run_to_end(shell(bg), None, s(60), &no, ms(500)).unwrap();
        assert_eq!((oc, so.text().trim()), (Ok(true), "done"));
        assert!(t1.elapsed() < s(30) && so.done.wait_timeout(s(60)) && se.done.wait_timeout(s(60)));

        let noisy = format!(
            "{}\n{}\n{}\n",
            "{\"type\":\"log\",\"msg\":\"noise\"}\n".repeat(40),
            r#"{"type":"item.completed","item":{"type":"agent_message","text":"{\"boxes\":[]}"}}"#,
            r#"{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":0,"output_tokens":5}}"#,
        );
        let so = Piped::read_joined(std::io::Cursor::new(noisy.into_bytes()), 256).0;
        let se = Piped::read_joined(std::io::Cursor::new(b"noise\nmore noise\nfinal error\n".to_vec()), 12).0;
        let out = output(&so.drain_text(s(5)), &se.drain_text(s(5)), true);
        let p = super::super::codex::parse::parse(&out).unwrap();
        assert!(
            so.bytes.lock().unwrap().len() <= 256 && last_line(&out.stderr).as_deref() == Some("final error")
        );
        assert_eq!(
            (p.text.as_str(), p.usage.input_tokens, p.usage.output_tokens),
            (r#"{"boxes":[]}"#, 12, 5)
        );
    }
}

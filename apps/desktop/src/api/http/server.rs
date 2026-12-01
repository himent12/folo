//! Local `folo serve` discovery, probing, startup, and shutdown.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use ureq::unversioned::resolver::DefaultResolver;
use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, RustlsConnector, ShutdownHandle,
    TcpConnector, Transport,
};

use crate::api::*;

use super::refused::{ConnectedStream, Found};
use super::transport::{BODY_LIMIT, agent, json};

/// A local `folo serve` started by the app; stopped when dropped.
pub struct ServerProcess {
    child: Child,
    pub url: String,
}

impl ServerProcess {
    pub fn running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Runs on the server at `url` right now (1 s budget for window close); `None` on failure.
pub fn runs_now(url: &str) -> Option<Vec<Run>> {
    let runs = super::HttpBackend::new(url).url("/runs");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_millis(500)))
        .timeout_global(Some(Duration::from_secs(1)))
        .build()
        .into();
    let mut r = agent.get(&runs).call().ok().filter(|r| r.status().is_success())?;
    json::<folo_api::RunList>(r.body_mut(), 64 << 20).ok().map(|l| l.runs)
}

/// Arguments for starting a local `folo serve` (real store, free port, JSON Lines startup).
pub const SERVE_ARGS: &[&str] = &["--json", "serve", "--port", "0"];

/// Locate the `folo` binary via `$FOLO_BIN`, next to this executable, or on `PATH`.
pub fn find_folo() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FOLO_BIN").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let exe = if cfg!(windows) { "folo.exe" } else { "folo" };
    if let Some(p) =
        std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(exe))).filter(|p| p.is_file())
    {
        return Some(p);
    }
    std::env::var_os("PATH")
        .and_then(|paths| std::env::split_paths(&paths).map(|d| d.join(exe)).find(|p| p.is_file()))
}

fn not_found(fobin: Option<&std::ffi::OsStr>) -> String {
    match fobin.filter(|p| !p.is_empty()) {
        Some(p) => format!(
            "FOLO_BIN names {}, which isn't a file, and there's no folo next to FOLO Desktop or on PATH",
            Path::new(p).display()
        ),
        None => "folo was not found next to FOLO Desktop or on PATH (set FOLO_BIN to it)".into(),
    }
}

/// Whether `url` targets loopback (`localhost`, `127.x.y.z`, `[::1]`).
pub fn is_loopback(url: &str) -> bool {
    let url = url.trim();
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    let host = match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => authority.split(':').next().unwrap_or(""),
    };
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback())
}

/// Result of probing an address ([`probe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    Folo,
    Answered,
    Nothing,
}

/// Probe `GET /api/health` at `url` using the environment proxy settings.
pub fn probe(url: &str) -> Probe {
    probe_through(url, ureq::Proxy::try_from_env())
}

pub(super) fn probe_through(url: &str, proxy: Option<ureq::Proxy>) -> Probe {
    let health = super::HttpBackend::new(url).url("/health");
    let direct = proxy.as_ref().is_none_or(|p| health.parse().is_ok_and(|uri| p.is_no_proxy(&uri)));
    let found = if direct { super::refused::check(&health) } else { Found::Unsure };
    probe_with_found(url, &health, proxy, found)
}

fn probe_with_found(url: &str, health: &str, proxy: Option<ureq::Proxy>, found: Found) -> Probe {
    if found.is_nothing() {
        return Probe::Nothing;
    }
    let connect = if is_loopback(url) { Duration::from_millis(500) } else { Duration::from_secs(2) };
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .timeout_connect(Some(connect))
        .timeout_global(Some(Duration::from_secs(10)))
        .proxy(proxy)
        .build();
    let (agent, retry_connect) = match found {
        Found::Listener(Some(conn)) => {
            let connector =
                ().chain(PreconnectedConnector(Mutex::new(Some(conn))))
                    .chain(TcpConnector::default())
                    .chain(RustlsConnector::default());
            (ureq::Agent::with_parts(config, connector, DefaultResolver::default()), false)
        }
        Found::Listener(None) => (config.into(), true),
        Found::Unsure | Found::Nothing => (config.into(), false),
    };
    let (Ok(mut r), _) = ask_health(retry_connect, || agent.get(health).call()) else {
        return Probe::Nothing;
    };
    if r.status().is_success() && json::<Health>(r.body_mut(), BODY_LIMIT).is_ok_and(|h| h.status == "ok") {
        Probe::Folo
    } else {
        Probe::Answered
    }
}

pub(super) fn ask_health<T>(
    retry_connect: bool,
    mut call: impl FnMut() -> Result<T, ureq::Error>,
) -> (Result<T, ureq::Error>, u32) {
    let answer = call();
    if retry_connect
        && answer.as_ref().is_err_and(|e| {
            matches!(e, ureq::Error::Timeout(ureq::Timeout::Connect) | ureq::Error::ConnectionFailed)
        })
    {
        return (call(), 2);
    }
    (answer, 1)
}

#[derive(Debug)]
struct PreconnectedConnector(Mutex<Option<ConnectedStream>>);

impl Connector<()> for PreconnectedConnector {
    type Out = PreconnectedTransport;

    fn connect(&self, details: &ConnectionDetails, _: Option<()>) -> Result<Option<Self::Out>, ureq::Error> {
        let Some(conn) = self.0.lock().unwrap().take() else { return Ok(None) };
        if details.config.no_delay() {
            let _ = conn.stream().set_nodelay(true);
        }
        let buffers =
            LazyBuffers::new(details.config.input_buffer_size(), details.config.output_buffer_size());
        let transport = PreconnectedTransport {
            stream: Arc::new(conn),
            buffers,
            timeout_read: None,
            timeout_write: None,
        };
        (details.register_shutdown)(Arc::downgrade(&transport.stream) as Weak<dyn ShutdownHandle>)?;
        Ok(Some(transport))
    }
}

#[derive(Debug)]
struct PreconnectedTransport {
    stream: Arc<ConnectedStream>,
    buffers: LazyBuffers,
    timeout_read: Option<Duration>,
    timeout_write: Option<Duration>,
}

impl PreconnectedTransport {
    fn prepare_timeout(
        stream: &TcpStream,
        cached: &mut Option<Duration>,
        timeout: NextTimeout,
        setter: fn(&TcpStream, Option<Duration>) -> std::io::Result<()>,
    ) -> Result<Option<Duration>, ureq::Error> {
        if timeout.after.is_zero() {
            return Err(ureq::Error::Timeout(timeout.reason));
        }
        let limit = timeout.not_zero().map(|d| *d);
        if limit != *cached {
            setter(stream, limit)?;
            *cached = limit;
        }
        Ok(limit)
    }
}

impl Transport for PreconnectedTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        let timeout = timeout.for_write();
        Self::prepare_timeout(
            self.stream.stream(),
            &mut self.timeout_write,
            timeout,
            TcpStream::set_write_timeout,
        )?;
        match self.stream.stream().write_all(&self.buffers.output()[..amount]) {
            Ok(()) => Ok(()),
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                Err(ureq::Error::Timeout(timeout.reason))
            }
            Err(e) => Err(e.into()),
        }
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        let timeout = timeout.for_read();
        let limit = Self::prepare_timeout(
            self.stream.stream(),
            &mut self.timeout_read,
            timeout,
            TcpStream::set_read_timeout,
        )?;
        let started = Instant::now();
        let buf = self.buffers.input_append_buf();
        let amount = loop {
            match self.stream.stream().read(buf) {
                Ok(n) => break n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {
                    if let Some(total) = limit {
                        let left = total.saturating_sub(started.elapsed());
                        if left.is_zero() {
                            return Err(ureq::Error::Timeout(timeout.reason));
                        }
                        self.stream.stream().set_read_timeout(Some(left))?;
                        self.timeout_read = Some(left);
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                    return Err(ureq::Error::Timeout(timeout.reason));
                }
                Err(e) => return Err(e.into()),
            }
        };
        self.buffers.input_appended(amount);
        Ok(amount > 0)
    }

    fn is_open(&mut self) -> bool {
        false
    }
}

#[cfg(windows)]
fn bind_to_app(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    // SAFETY: plain Win32 calls on handles we own; job handle stays open until exit so child dies with us.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const core::ffi::c_void,
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) != 0
        {
            AssignProcessToJobObject(job, child.as_raw_handle() as _);
        }
    }
}

#[cfg(not(windows))]
fn bind_to_app(_child: &Child) {}

/// Outcome of starting or finding a local `folo serve`.
pub enum Spawned {
    Started(ServerProcess),
    Running(String),
}

enum Startup {
    Listening(String),
    InUse(Option<String>, Option<String>),
    Failed(String),
}

fn startup_record(line: &str) -> Option<Startup> {
    let v = serde_json::from_str::<serde_json::Value>(line).ok()?;
    let url = v["url"].as_str().map(str::to_string);
    match v["event"].as_str() {
        Some("listening") => url.map(Startup::Listening),
        Some("data_dir_in_use") => Some(Startup::InUse(url, v["data_dir"].as_str().map(str::to_string))),
        _ => v["error"]["message"].as_str().map(|m| Startup::Failed(m.to_string())),
    }
}

/// Start `folo serve` on a free port or connect to the existing owner of the data dir.
pub fn spawn_server(timeout: Duration) -> Result<Spawned, String> {
    let bin = find_folo().ok_or_else(|| not_found(std::env::var_os("FOLO_BIN").as_deref()))?;
    let deadline = Instant::now() + timeout;
    loop {
        match spawn_server_bin(&bin, deadline.saturating_duration_since(Instant::now()))? {
            Attempt::Started(proc_) => return Ok(Spawned::Started(proc_)),
            Attempt::InUse(Some(url), Some(dir))
                if serves(&url, &dir, deadline.saturating_duration_since(Instant::now())) =>
            {
                return Ok(Spawned::Running(url));
            }
            Attempt::InUse(..) => {}
        }
        if Instant::now() + Duration::from_millis(500) >= deadline {
            return Err("another FOLO process (folo serve or folo mcp) is using the data dir".into());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn serves(url: &str, dir: &str, budget: Duration) -> bool {
    if budget.is_zero() {
        return false;
    }
    let same = |a: &str, b: &str| match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    };
    agent(Some(budget.min(Duration::from_secs(5))))
        .get(&format!("{}/api/system", url.trim_end_matches('/')))
        .call()
        .ok()
        .filter(|r| r.status().is_success())
        .and_then(|mut r| json::<SystemResponse>(r.body_mut(), BODY_LIMIT).ok())
        .and_then(|s| s.data_dir)
        .is_some_and(|d| same(&d, dir))
}

enum Attempt {
    Started(ServerProcess),
    InUse(Option<String>, Option<String>),
}

/// Build the `folo serve` command, stripping `FOLO_TOKEN` so the app can always talk to its own server.
fn serve_command(bin: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.args(SERVE_ARGS)
        .env_remove("FOLO_TOKEN")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn start_failed(bin: &Path, e: &std::io::Error) -> String {
    let not_a_program = if cfg!(windows) { [193, 216].as_slice() } else { [8].as_slice() };
    if e.raw_os_error().is_some_and(|c| not_a_program.contains(&c)) {
        return format!(
            "{} isn't a program this PC can run: FOLO_BIN should name FOLO's folo{}",
            bin.display(),
            if cfg!(windows) { ".exe" } else { "" }
        );
    }
    format!("could not start {}: {e}", bin.display())
}

fn spawn_server_bin(bin: &Path, timeout: Duration) -> Result<Attempt, String> {
    let mut child = serve_command(bin).spawn().map_err(|e| start_failed(bin, &e))?;
    let stdout = child.stdout.take().ok_or("no stdout")?;
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(rec) = startup_record(&line)
                && tx.send(rec).is_err()
            {
                break;
            }
        }
    });
    bind_to_app(&child);
    let outcome = rx.recv_timeout(timeout);
    if !matches!(outcome, Ok(Startup::Listening(_))) {
        let _ = child.kill();
        let _ = child.wait();
    }
    match outcome {
        Ok(Startup::Listening(url)) => Ok(Attempt::Started(ServerProcess { child, url })),
        Ok(Startup::InUse(url, dir)) => Ok(Attempt::InUse(url, dir)),
        Ok(Startup::Failed(message)) => Err(message),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err("folo serve did not start in time".into()),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            Err(format!("{} stopped before it was listening (is it FOLO's folo?)", bin.display()))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    fn health_ok_response() -> String {
        let body = r#"{ "status": "ok", "version": "0.1.0", "mock": false }"#;
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn serve(listener: &TcpListener, answer: &str, stop: &AtomicBool) -> usize {
        listener.set_nonblocking(true).unwrap();
        let mut asked = 0;
        while !stop.load(Ordering::SeqCst) {
            let Ok((mut sock, _)) = listener.accept() else {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            };
            sock.set_nonblocking(false).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            if sock.read(&mut [0u8; 4096]).unwrap_or(0) > 0 {
                asked += 1;
                let _ = sock.write_all(answer.as_bytes());
            }
        }
        asked
    }

    #[test]
    fn a_redirected_health_is_not_followed() {
        let (redirects, health) =
            (TcpListener::bind("127.0.0.1:0").unwrap(), TcpListener::bind("127.0.0.1:0").unwrap());
        let (from, to) = (redirects.local_addr().unwrap(), health.local_addr().unwrap());
        let moved = format!(
            "HTTP/1.1 302 Found\r\nlocation: http://{to}/api/health\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        );
        let ok = health_ok_response();
        let stop = AtomicBool::new(false);
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let (found, asked) = std::thread::scope(|s| {
            let guard = Stop(&stop);
            let (first, second) =
                (s.spawn(|| serve(&redirects, &moved, &stop)), s.spawn(|| serve(&health, &ok, &stop)));
            let found = probe_through(&format!("http://{from}"), None);
            drop(guard);
            (found, (first.join().unwrap(), second.join().unwrap()))
        });
        assert_eq!((found, asked), (Probe::Answered, (1, 0)));
    }

    #[test]
    fn only_this_machines_addresses_are_loopback() {
        for url in [
            "http://127.0.0.1:7878",
            "127.0.0.1:1",
            " localhost:7878/ ",
            "http://LOCALHOST",
            "https://127.4.5.6:9/api",
            "http://[::1]:7878",
            "http://me@127.0.0.1:7878",
        ] {
            assert!(is_loopback(url), "{url}");
        }
        for url in
            ["http://192.168.9.9:7878", "10.0.0.2", "http://example.com", "abc def", "", "http://[::2]:1"]
        {
            assert!(!is_loopback(url), "{url}");
        }
    }

    #[test]
    fn a_missing_folo_names_what_was_looked_for() {
        let set = not_found(Some(std::ffi::OsStr::new(r"D:\nope\folo.exe")));
        assert!(set.starts_with(r"FOLO_BIN names D:\nope\folo.exe, which isn't a file"), "{set}");
        assert!(not_found(None).contains("set FOLO_BIN"));
        assert_eq!(not_found(Some(std::ffi::OsStr::new(""))), not_found(None));
    }

    #[test]
    fn startup_records_are_read() {
        let fmt = |s: &str| match startup_record(s) {
            Some(Startup::Listening(u)) => format!("listening {u}"),
            Some(Startup::InUse(u, d)) => format!("in use {u:?} {d:?}"),
            Some(Startup::Failed(m)) => format!("failed {m}"),
            None => "none".into(),
        };
        assert_eq!(
            fmt(r#"{"event":"listening","url":"http://127.0.0.1:5000","mock":false}"#),
            "listening http://127.0.0.1:5000"
        );
        assert_eq!(
            fmt(r#"{"event":"data_dir_in_use","data_dir":"C:/x","url":"http://127.0.0.1:7"}"#),
            r#"in use Some("http://127.0.0.1:7") Some("C:/x")"#
        );
        assert_eq!(fmt(r#"{"event":"data_dir_in_use","url":null}"#), "in use None None");
        assert_eq!(
            fmt(r#"{"error":{"code":"bind_failed","message":"could not bind","hint":null}}"#),
            "failed could not bind"
        );
        assert_eq!(fmt("FOLO serving"), "none");
    }

    #[test]
    fn the_started_server_never_inherits_a_token() {
        let cmd = serve_command(Path::new("folo"));
        let token = cmd.get_envs().find(|(k, _)| *k == std::ffi::OsStr::new("FOLO_TOKEN"));
        assert_eq!(token, Some((std::ffi::OsStr::new("FOLO_TOKEN"), None)));
    }

    #[test]
    fn a_file_that_is_no_program_is_named_so() {
        let bin = Path::new(r"D:\tools\folo.exe");
        let code = if cfg!(windows) { 216 } else { 8 };
        let said = start_failed(bin, &std::io::Error::from_raw_os_error(code));
        assert!(
            said.starts_with(r"D:\tools\folo.exe isn't a program this PC can run") && !said.contains("%1")
        );
        if cfg!(windows) {
            assert!(start_failed(bin, &std::io::Error::from_raw_os_error(193)).contains("isn't a program"));
        }
        assert_eq!(
            start_failed(bin, &std::io::Error::other("busy")),
            r"could not start D:\tools\folo.exe: busy"
        );
    }

    #[test]
    fn spawned_server_uses_the_real_store_not_mock() {
        assert_eq!(SERVE_ARGS, ["--json", "serve", "--port", "0"]);
        assert!(!SERVE_ARGS.contains(&"--mock"));
    }

    #[cfg(windows)]
    #[test]
    fn a_server_whose_queue_the_check_filled_is_still_found() {
        let health = health_ok_response().into_bytes();
        let spawn_once = |listener: TcpListener| {
            let (tx, rx) = channel();
            let reply = health.clone();
            std::thread::spawn(move || {
                let Ok((mut sock, _)) = listener.accept() else { return };
                let (mut req, mut buf) = (Vec::new(), [0u8; 1024]);
                while !req.windows(4).any(|w| w == b"\r\n\r\n") && req.len() < 4096 {
                    match sock.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => req.extend_from_slice(&buf[..n]),
                    }
                }
                let _ = tx.send(String::from_utf8_lossy(&req).into_owned());
                let _ = sock.write_all(&reply).and_then(|_| sock.flush());
            });
            rx
        };
        let listener = super::super::refused::ports::listener(1);
        let url = format!("http://{}", listener.local_addr().unwrap());
        let health_url = format!("{url}/api/health");
        let found = super::super::refused::check(&health_url);
        assert!(matches!(found, Found::Listener(Some(_))));
        let rx = spawn_once(listener);
        assert_eq!(probe_with_found(&url, &health_url, None, found), Probe::Folo);
        assert!(rx.recv().unwrap().starts_with("GET /api/health "));

        let listener = super::super::refused::ports::listener(1);
        let url = format!("http://{}", listener.local_addr().unwrap());
        let rx = spawn_once(listener);
        assert_eq!(probe_through(&url, None), Probe::Folo);
        assert!(rx.recv().unwrap().starts_with("GET /api/health "));
    }

    #[test]
    fn only_a_connection_never_made_is_asked_again() {
        use std::io::Error as IoError;
        type Answer = Result<&'static str, ureq::Error>;
        let scripted = |first: fn() -> Answer| {
            let mut calls = 0;
            move || {
                calls += 1;
                if calls == 1 { first() } else { Ok("health") }
            }
        };
        for first in [(|| Err(ureq::Error::Timeout(ureq::Timeout::Connect))) as fn() -> Answer, || {
            Err(ureq::Error::ConnectionFailed)
        }] {
            let (ans, calls) = ask_health(true, scripted(first));
            assert_eq!((ans.ok(), calls), (Some("health"), 2));
            let (ans, calls) = ask_health(false, scripted(first));
            assert!(ans.is_err() && calls == 1);
        }
        for first in [
            (|| Err(ureq::Error::Io(IoError::from(ErrorKind::ConnectionReset)))) as fn() -> Answer,
            || Err(ureq::Error::Io(IoError::from(ErrorKind::ConnectionAborted))),
            || Err(ureq::Error::Io(IoError::from(ErrorKind::ConnectionRefused))),
            || Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse)),
        ] {
            let (ans, calls) = ask_health(true, scripted(first));
            assert!(ans.is_err() && calls == 1);
        }
        assert_eq!(ask_health(true, scripted(|| Ok("health"))).0.ok(), Some("health"));
        assert_eq!(ask_health(true, scripted(|| Ok("health"))).1, 1);
    }
}

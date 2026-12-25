//! Process-group isolation, cancellation, bounded pipe draining, and RAII cleanup for `ffmpeg`/`ffprobe`.

use std::io::{ErrorKind, Read};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const MAX_STDERR_BYTES: usize = 64 * 1024;
const MAX_PROBE_STDOUT_BYTES: usize = 1024 * 1024;
const POST_EXIT_STDERR_GRACE: Duration = Duration::from_millis(500);
const POST_KILL_STDERR_GRACE: Duration = Duration::from_millis(150);
const CANCEL_POLL_STEP: Duration = Duration::from_millis(25);

/// Isolates a child subprocess in its own process group (Unix) or console group with no window (Windows).
///
/// This serves two invariants:
/// 1. Interactive terminal Ctrl+C (`SIGINT` / `CTRL_C_EVENT`) is delivered only to `folo`, allowing
///    `VideoWriter::finish()` to close stdin cleanly and flush an atomic `.mp4` (`+faststart`) instead of
///    having the OS abort the encoder prematurely.
/// 2. Forceful cancellation kills the entire process group / tree (including wrapper script grandchildren)
///    so no orphan subprocesses survive or keep stdout/stderr pipes open.
pub(in super::super) fn isolate_subprocess(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = cmd;
}

/// Forcefully terminates an isolated subprocess and its entire descendant tree.
pub(super) fn terminate_pid_tree(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        // Kill the child's isolated process group first so wrapper-script grandchildren cannot survive,
        // then fall back to killing the PID directly in case it left the group.
        let pgid = format!("-{pid}");
        let _ = Command::new("kill")
            .args(["-KILL", "--", &pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Shared cancellation slot synchronizing subprocess spawning, active-PID tracking, cancellation, and reaping.
///
/// Holding the internal mutex across `cmd.spawn()` + registration eliminates the spawn-to-register TOCTOU
/// orphan race on Ctrl+C, and holding it across `try_wait()` + clearing `active_pid` ensures `cancel()` can
/// never signal a PID after it has been reaped and potentially recycled by the OS.
#[derive(Clone, Default)]
pub(in super::super) struct CancelSlot {
    inner: Arc<(Mutex<CancelState>, Condvar)>,
}

#[derive(Default)]
struct CancelState {
    cancelled: bool,
    had_child: bool,
    active_pid: Option<u32>,
}

impl CancelSlot {
    /// Atomically checks cancellation, spawns `cmd`, and records `had_child` + `active_pid`.
    pub(super) fn spawn(&self, cmd: &mut Command) -> std::io::Result<Child> {
        let mut g = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        if g.cancelled {
            return Err(std::io::Error::new(ErrorKind::Interrupted, "video process cancelled"));
        }
        let child = cmd.spawn()?;
        g.had_child = true;
        g.active_pid = Some(child.id());
        self.inner.1.notify_all();
        Ok(child)
    }

    pub(in super::super) fn is_cancelled(&self) -> bool {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner()).cancelled
    }

    pub(in super::super) fn had_child(&self) -> bool {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner()).had_child
    }

    #[cfg(test)]
    pub(in super::super) fn mark_child_for_test(&self) {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner()).had_child = true;
    }

    #[cfg(test)]
    pub(in super::super) fn wait_cancelled(&self, timeout: Duration) -> bool {
        let g = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        let (g, _) =
            self.inner.1.wait_timeout_while(g, timeout, |s| !s.cancelled).unwrap_or_else(|e| e.into_inner());
        g.cancelled
    }

    /// Marks the slot cancelled and forcefully terminates any active subprocess tree while still unreaped.
    pub(in super::super) fn cancel(&self) {
        let mut g = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        g.cancelled = true;
        self.inner.1.notify_all();
        if let Some(pid) = g.active_pid.take() {
            terminate_pid_tree(pid);
        }
    }

    /// Reaps `child` while holding the slot lock across `try_wait` + `active_pid` removal, optionally
    /// enforcing a wall-clock `deadline`.
    fn wait_child_until(
        &self,
        child: &mut Child,
        pid: u32,
        deadline: Option<Instant>,
    ) -> std::io::Result<ExitStatus> {
        let mut delay_ms = 2u64;
        loop {
            enum Action {
                Done(ExitStatus),
                CancelledReaped,
                CancelledUnreaped,
                TimedOut,
                Continue,
            }
            let action = {
                let mut g = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(status) = child.try_wait()? {
                    if g.active_pid == Some(pid) {
                        g.active_pid = None;
                    }
                    if g.cancelled { Action::CancelledReaped } else { Action::Done(status) }
                } else if g.cancelled {
                    if g.active_pid == Some(pid) {
                        g.active_pid = None;
                    }
                    Action::CancelledUnreaped
                } else if deadline.is_some_and(|d| Instant::now() >= d) {
                    if g.active_pid == Some(pid) {
                        g.active_pid = None;
                    }
                    Action::TimedOut
                } else {
                    Action::Continue
                }
            };
            match action {
                Action::Done(status) => return Ok(status),
                Action::CancelledReaped => {
                    // `cancel()` already ran `terminate_pid_tree(pid)` under the mutex before `try_wait()`
                    // reaped `child`; never signal `pid` again after reaping.
                    return Err(std::io::Error::new(ErrorKind::Interrupted, "video process cancelled"));
                }
                Action::CancelledUnreaped => {
                    terminate_pid_tree(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(std::io::Error::new(ErrorKind::Interrupted, "video process cancelled"));
                }
                Action::TimedOut => {
                    terminate_pid_tree(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(std::io::Error::new(ErrorKind::TimedOut, "video probe timed out"));
                }
                Action::Continue => {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms * 2).min(25);
                }
            }
        }
    }

    /// Terminates the still-unreaped process group/tree (even if a direct wrapper child already exited to
    /// zombie while a background helper survives), clears `active_pid` atomically, and reaps `child`.
    fn kill_and_reap_child(&self, child: &mut Child, pid: u32) {
        let need_kill = {
            let mut g = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            if g.active_pid == Some(pid) {
                g.active_pid = None;
                true
            } else {
                false
            }
        };
        if need_kill {
            terminate_pid_tree(pid);
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn wait_plain_until(child: &mut Child, pid: u32, deadline: Instant) -> std::io::Result<ExitStatus> {
    let mut delay_ms = 2u64;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        if Instant::now() >= deadline {
            terminate_pid_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(ErrorKind::TimedOut, "video probe timed out"));
        }
        std::thread::sleep(Duration::from_millis(delay_ms));
        delay_ms = (delay_ms * 2).min(25);
    }
}

/// Spawns a bounded background stderr drainer returning a channel receiver so callers can always collect
/// with a deadline instead of blocking forever if a detached grandchild inherits the pipe.
pub(super) fn spawn_stderr_drain(mut stderr: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() + n <= MAX_STDERR_BYTES {
                        out.extend_from_slice(&chunk[..n]);
                    } else if n >= MAX_STDERR_BYTES {
                        out.clear();
                        out.extend_from_slice(&chunk[n - MAX_STDERR_BYTES..n]);
                    } else {
                        let drop_n = out.len() + n - MAX_STDERR_BYTES;
                        out.drain(..drop_n);
                        out.extend_from_slice(&chunk[..n]);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = tx.send(out);
    });
    rx
}

fn spawn_capped_stdout_drain(mut stdout: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let room = MAX_PROBE_STDOUT_BYTES.saturating_sub(buf.len());
                    if room > 0 {
                        buf.extend_from_slice(&chunk[..n.min(room)]);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = tx.send(buf);
    });
    rx
}

fn recv_pipe_until(
    rx: &mpsc::Receiver<Vec<u8>>,
    deadline: Instant,
    cancel_slot: Option<&CancelSlot>,
) -> std::io::Result<Vec<u8>> {
    loop {
        if cancel_slot.is_some_and(CancelSlot::is_cancelled) {
            return Err(std::io::Error::new(ErrorKind::Interrupted, "video process cancelled"));
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(std::io::Error::new(ErrorKind::TimedOut, "video probe timed out"));
        }
        let step = (deadline - now).min(CANCEL_POLL_STEP);
        match rx.recv_timeout(step) {
            Ok(bytes) => return Ok(bytes),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(Vec::new()),
        }
    }
}

/// RAII process guard that drains stderr with bounded waits and always kills/reaps its child tree on Drop.
pub(in super::super) struct ChildProcessGuard {
    child: Option<Child>,
    pid: u32,
    stderr_rx: Option<mpsc::Receiver<Vec<u8>>>,
    cancel_slot: Option<CancelSlot>,
}

impl ChildProcessGuard {
    /// Wraps a child already atomically spawned and registered in `cancel_slot`.
    pub(super) fn from_registered(mut child: Child, cancel_slot: CancelSlot) -> Self {
        let pid = child.id();
        let stderr_rx = child.stderr.take().map(spawn_stderr_drain);
        Self { child: Some(child), pid, stderr_rx, cancel_slot: Some(cancel_slot) }
    }

    /// Wraps a child not attached to a `CancelSlot` (e.g., `VideoWriter`'s isolated encoder).
    pub(in super::super) fn from_untracked(mut child: Child) -> Self {
        let pid = child.id();
        let stderr_rx = child.stderr.take().map(spawn_stderr_drain);
        Self { child: Some(child), pid, stderr_rx, cancel_slot: None }
    }

    /// Reaps the child safely (while stderr drains asynchronously), then collects buffered stderr with a
    /// bounded grace wait so an exited wrapper whose detached helper holds stderr open cannot hang forever.
    pub(in super::super) fn wait_and_collect(&mut self) -> std::io::Result<(ExitStatus, String)> {
        let mut child =
            self.child.take().ok_or_else(|| std::io::Error::other("child process already waited"))?;
        let status_res = match &self.cancel_slot {
            Some(slot) => slot.wait_child_until(&mut child, self.pid, None),
            None => child.wait(),
        };
        let stderr_bytes = self
            .stderr_rx
            .take()
            .and_then(|rx| {
                recv_pipe_until(&rx, Instant::now() + POST_EXIT_STDERR_GRACE, self.cancel_slot.as_ref()).ok()
            })
            .unwrap_or_default();
        let status = status_res?;
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        Ok((status, stderr))
    }

    /// Waits for `stdout` and `stderr` pipes to close *before* reaping `child` (keeping an exited wrapper
    /// unreaped as a zombie in `CancelSlot` so Ctrl+C or `deadline` kills any lingering background helpers
    /// in the same process group without PID-reuse hazards), then reaps `child` within the same `deadline`.
    fn wait_pipes_and_reap(
        &mut self,
        stdout_rx: Option<mpsc::Receiver<Vec<u8>>>,
        deadline: Instant,
    ) -> std::io::Result<(ExitStatus, Vec<u8>, String)> {
        let cancel_ref = self.cancel_slot.as_ref();
        let stdout_res = match stdout_rx {
            Some(ref rx) => recv_pipe_until(rx, deadline, cancel_ref),
            None => Ok(Vec::new()),
        };
        let stderr_res = match (&stdout_res, &self.stderr_rx) {
            (Ok(_), Some(rx)) => recv_pipe_until(rx, deadline, cancel_ref),
            (Ok(_), None) => Ok(Vec::new()),
            (Err(e), _) => Err(std::io::Error::new(e.kind(), e.to_string())),
        };
        if let Err(err) = stdout_res.as_ref().and(stderr_res.as_ref()) {
            // Child is STILL unreaped (even if a wrapper already exited to zombie), so `kill_and_reap`
            // safely kills its isolated process group / tree (including lingering pipe-holding helpers)
            // before reaping!
            let kind = err.kind();
            let msg = err.to_string();
            self.kill_and_reap();
            return Err(std::io::Error::new(kind, msg));
        }

        let stdout_bytes = stdout_res.unwrap();
        let stderr_bytes = stderr_res.unwrap();
        self.stderr_rx = None;
        let mut child =
            self.child.take().ok_or_else(|| std::io::Error::other("child process already waited"))?;
        let status = match &self.cancel_slot {
            Some(slot) => slot.wait_child_until(&mut child, self.pid, Some(deadline))?,
            None => wait_plain_until(&mut child, self.pid, deadline)?,
        };
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        Ok((status, stdout_bytes, stderr))
    }

    pub(in super::super) fn kill_and_reap(&mut self) {
        if let Some(mut child) = self.child.take() {
            if let Some(slot) = &self.cancel_slot {
                slot.kill_and_reap_child(&mut child, self.pid);
            } else {
                terminate_pid_tree(self.pid);
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        if let Some(rx) = self.stderr_rx.take() {
            let _ = rx.recv_timeout(POST_KILL_STDERR_GRACE);
        }
    }
}

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

/// Runs a short probe command (`ffprobe` or `ffmpeg -i`) with process-group isolation, bounded stdout/stderr
/// draining, cancellation via `cancel_slot`, and a hard Rust-side wall-clock `timeout`.
pub(super) fn run_command_with_cancel(
    mut cmd: Command,
    cancel_slot: Option<CancelSlot>,
    timeout: Duration,
) -> std::io::Result<(ExitStatus, Vec<u8>, String)> {
    isolate_subprocess(&mut cmd);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match &cancel_slot {
        Some(slot) => slot.spawn(&mut cmd)?,
        None => cmd.spawn()?,
    };
    let stdout_rx = child.stdout.take().map(spawn_capped_stdout_drain);
    let mut guard = match cancel_slot {
        Some(slot) => ChildProcessGuard::from_registered(child, slot),
        None => ChildProcessGuard::from_untracked(child),
    };
    guard.wait_pipes_and_reap(stdout_rx, Instant::now() + timeout)
}

#[cfg(all(test, unix))]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    fn pid_is_running(pid: u32) -> bool {
        // On Linux containers without a zombie-reaping PID 1, `kill -0` succeeds on a zombie reparented
        // after its wrapper exited; treat `/proc/<pid>/stat` state `'Z'` (or `'X'`) as terminated.
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some(after_comm) = stat.rsplit_once(')').map(|(_, r)| r)
            && matches!(after_comm.split_whitespace().next(), Some("Z" | "X"))
        {
            return false;
        }
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    fn assert_pid_terminated(pid: u32, label: &str) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_is_running(pid) {
            assert!(Instant::now() < deadline, "background helper {pid} survived {label}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn exited_wrapper_with_lingering_pipe_helper_respects_timeout_and_cancel() {
        let dir = TestDir::new("predict-proc-wrapper-helper");
        let pid1_file = dir.join("helper1.pid");
        let script = r#"sleep 30 & p=$!; printf '%s\n' "$p" > "$1.tmp" && mv "$1.tmp" "$1"; exit 0"#;
        // Wrapper spawns a 30s background helper inheriting stdout/stderr and exits immediately.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script, "sh"]).arg(&pid1_file);
        let t0 = Instant::now();
        let err = run_command_with_cancel(cmd, Some(CancelSlot::default()), Duration::from_millis(1200))
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::TimedOut);
        assert!(t0.elapsed() < Duration::from_secs(10), "hung waiting on wrapper helper: {:?}", t0.elapsed());
        let helper1_pid: u32 = std::fs::read_to_string(&pid1_file).unwrap().trim().parse().unwrap();
        assert_pid_terminated(helper1_pid, "timeout");

        // Same exited wrapper cancelled via `CancelSlot::cancel()` after the helper PID file is published
        // unblocks immediately and kills the lingering helper's process group.
        let pid2_file = dir.join("helper2.pid");
        let slot = CancelSlot::default();
        let killer = slot.clone();
        let wait_path = pid2_file.clone();
        let cancel_thread = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !wait_path.is_file() {
                assert!(Instant::now() < deadline, "wrapper never published helper2.pid");
                std::thread::sleep(Duration::from_millis(5));
            }
            killer.cancel();
        });
        let mut cmd2 = Command::new("sh");
        cmd2.args(["-c", script, "sh"]).arg(&pid2_file);
        let t1 = Instant::now();
        let err2 = run_command_with_cancel(cmd2, Some(slot), Duration::from_secs(10)).unwrap_err();
        cancel_thread.join().unwrap();
        assert_eq!(err2.kind(), ErrorKind::Interrupted);
        assert!(t1.elapsed() < Duration::from_secs(5), "cancel hung on wrapper helper: {:?}", t1.elapsed());
        let helper2_pid: u32 = std::fs::read_to_string(&pid2_file).unwrap().trim().parse().unwrap();
        assert_pid_terminated(helper2_pid, "cancel");
    }
}

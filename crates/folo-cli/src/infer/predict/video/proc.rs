//! Process-group isolation, cancellation, bounded stderr draining, and RAII cleanup for `ffmpeg`/`ffprobe`.

use std::io::{ErrorKind, Read};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_STDERR_BYTES: usize = 64 * 1024;
const MAX_PROBE_STDOUT_BYTES: usize = 1024 * 1024;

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
        Ok(child)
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

    /// Clears `active_pid` atomically before killing and reaping `child`, guaranteeing `cancel()` can never
    /// race with reaping or signal a recycled PID.
    fn kill_and_reap_child(&self, child: &mut Child, pid: u32) {
        {
            let mut g = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            if g.active_pid == Some(pid) {
                g.active_pid = None;
            }
        }
        if !matches!(child.try_wait(), Ok(Some(_))) {
            terminate_pid_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
        }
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

/// Spawns a bounded background stderr drainer so child processes never deadlock on full OS stderr pipes.
pub(super) fn spawn_stderr_drain(mut stderr: impl Read + Send + 'static) -> JoinHandle<Vec<u8>> {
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
        out
    })
}

/// RAII process guard that drains stderr and always kills/reaps its child tree on Drop if not already awaited.
pub(in super::super) struct ChildProcessGuard {
    child: Option<Child>,
    pid: u32,
    stderr_join: Option<JoinHandle<Vec<u8>>>,
    cancel_slot: Option<CancelSlot>,
}

impl ChildProcessGuard {
    /// Wraps a child already atomically spawned and registered in `cancel_slot`.
    pub(super) fn from_registered(mut child: Child, cancel_slot: CancelSlot) -> Self {
        let pid = child.id();
        let stderr_join = child.stderr.take().map(spawn_stderr_drain);
        Self { child: Some(child), pid, stderr_join, cancel_slot: Some(cancel_slot) }
    }

    /// Wraps a child not attached to a `CancelSlot` (e.g., `VideoWriter`'s isolated encoder).
    pub(in super::super) fn from_untracked(mut child: Child) -> Self {
        let pid = child.id();
        let stderr_join = child.stderr.take().map(spawn_stderr_drain);
        Self { child: Some(child), pid, stderr_join, cancel_slot: None }
    }

    /// Reaps the child safely (while stderr drains asynchronously), then collects buffered stderr.
    pub(in super::super) fn wait_and_collect(&mut self) -> std::io::Result<(ExitStatus, String)> {
        let mut child =
            self.child.take().ok_or_else(|| std::io::Error::other("child process already waited"))?;
        let status_res = match &self.cancel_slot {
            Some(slot) => slot.wait_child_until(&mut child, self.pid, None),
            None => child.wait(),
        };
        let stderr_bytes = self.stderr_join.take().and_then(|h| h.join().ok()).unwrap_or_default();
        let status = status_res?;
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        Ok((status, stderr))
    }

    /// Waits for the child to exit up to `deadline` (while stderr drains asynchronously), killing and reaping
    /// the tree immediately on timeout or cancellation.
    pub(super) fn wait_and_collect_with_deadline(
        &mut self,
        deadline: Instant,
    ) -> std::io::Result<(ExitStatus, String)> {
        let mut child =
            self.child.take().ok_or_else(|| std::io::Error::other("child process already waited"))?;
        let status_res = match &self.cancel_slot {
            Some(slot) => slot.wait_child_until(&mut child, self.pid, Some(deadline)),
            None => wait_plain_until(&mut child, self.pid, deadline),
        };
        let stderr_bytes = self.stderr_join.take().and_then(|h| h.join().ok()).unwrap_or_default();
        let status = status_res?;
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        Ok((status, stderr))
    }

    pub(in super::super) fn kill_and_reap(&mut self) {
        if let Some(mut child) = self.child.take() {
            if let Some(slot) = &self.cancel_slot {
                slot.kill_and_reap_child(&mut child, self.pid);
            } else if !matches!(child.try_wait(), Ok(Some(_))) {
                terminate_pid_tree(self.pid);
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        if let Some(h) = self.stderr_join.take() {
            let _ = h.join();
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
    let mut stdout = child.stdout.take();
    let stdout_join = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout {
            let mut chunk = [0u8; 4096];
            loop {
                match r.read(&mut chunk) {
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
        }
        buf
    });
    let mut guard = match cancel_slot {
        Some(slot) => ChildProcessGuard::from_registered(child, slot),
        None => ChildProcessGuard::from_untracked(child),
    };
    let res = guard.wait_and_collect_with_deadline(Instant::now() + timeout);
    let stdout_bytes = stdout_join.join().unwrap_or_default();
    let (status, stderr) = res?;
    Ok((status, stdout_bytes, stderr))
}

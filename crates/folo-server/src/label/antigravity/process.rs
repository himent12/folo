//! OS subprocess lifecycle, stdio pipe reader/writer threads, and strict process-tree cleanup for `agy acp`.

use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use folo_api::LabelUsage;
use serde_json::Value;

use super::acp::{CANCEL_GRACE, EXIT_DRAIN, StdoutLine, drive_acp_inner};
use super::protocol::{
    Isolation, LABEL_AGENT_NAME, LABEL_CLI_DIR, UsageTracker, prepare_isolation, resolve_executable,
};
use crate::label::agent::{
    AgentError, AgentReply, AgentRequest, DoneSignal, Failure, Piped, join_bounded, last_line, spawn_tree,
};
use crate::label::tree::Tree;

const CLOSE_GRACE: Duration = Duration::from_millis(250);
pub(super) const MAX_STDERR_BYTES: usize = 64 * 1024;
pub(super) const MAX_STDOUT_LINE_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    let too_long =
        || std::io::Error::new(ErrorKind::InvalidData, format!("stdout line exceeded {max_bytes} bytes"));
    let (mut buf, mut saw_any) = (Vec::new(), false);
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if avail.is_empty() {
            if !saw_any {
                return Ok(None);
            }
            return if buf.len() > max_bytes {
                Err(too_long())
            } else {
                String::from_utf8(buf).map(Some).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))
            };
        }
        saw_any = true;
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = nl.unwrap_or(avail.len());
        let next = buf.len().saturating_add(take);
        let allow_cr = next == max_bytes.saturating_add(1) && (nl.is_some() || avail.last() == Some(&b'\r'));
        if next > max_bytes && !allow_cr {
            reader.consume(nl.map_or(take, |p| p + 1));
            return Err(too_long());
        }
        buf.extend_from_slice(&avail[..take]);
        reader.consume(nl.map_or(take, |p| p + 1));
        if nl.is_some() {
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.len() > max_bytes {
                return Err(too_long());
            }
            return String::from_utf8(buf)
                .map(Some)
                .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e));
        }
    }
}

pub(super) fn read_stdout_loop<R: BufRead>(
    mut reader: R,
    max_bytes: usize,
    marker: Option<&str>,
    saw_marker: &AtomicBool,
    out_tx: &mpsc::Sender<StdoutLine>,
) {
    loop {
        match read_bounded_line(&mut reader, max_bytes) {
            Ok(Some(line)) => {
                if marker.is_some_and(|m| line.contains(m)) {
                    saw_marker.store(true, Ordering::Release);
                }
                if out_tx.send(StdoutLine::Line(line)).is_err() {
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => {
                let prefix = if e.kind() == ErrorKind::InvalidData {
                    "`agy acp` stdout framing error"
                } else {
                    "reading `agy acp` stdout failed"
                };
                let _ = out_tx.send(StdoutLine::Error(format!("{prefix}: {e}")));
                break;
            }
        }
    }
}

struct AcpProcess {
    child: Child,
    tree: Tree,
    exited: bool,
    killed: bool,
}

impl AcpProcess {
    fn spawn(path: &Path, iso: &Isolation) -> Result<AcpProcess, AgentError> {
        let mut cmd = acp_command(path, iso);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let (child, tree, _) = spawn_tree(&mut cmd, true)?;
        Ok(AcpProcess { child, tree, exited: false, killed: false })
    }

    fn poll_exited(&mut self) -> bool {
        self.exited |= matches!(self.child.try_wait(), Ok(Some(_)));
        self.exited
    }

    fn finish_gracefully(&mut self, stdout_done: &DoneSignal, stderr_done: &DoneSignal) {
        let deadline = Instant::now() + CLOSE_GRACE;
        while Instant::now() < deadline
            && !(self.poll_exited() && stdout_done.is_done() && stderr_done.is_done())
        {
            let step = deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(10));
            if !stdout_done.is_done() {
                let _ = stdout_done.wait_timeout(step);
            } else if !stderr_done.is_done() {
                let _ = stderr_done.wait_timeout(step);
            } else {
                std::thread::sleep(step);
            }
        }
        self.kill();
    }

    fn kill(&mut self) {
        if !self.killed {
            self.tree.kill(&mut self.child);
            (self.killed, self.exited) = (true, true);
        }
    }
}

impl Drop for AcpProcess {
    fn drop(&mut self) {
        self.kill();
    }
}

pub(super) fn acp_command(path: &Path, iso: &Isolation) -> Command {
    let mut cmd = Command::new(resolve_executable(path));
    cmd.args(["acp", "--agent", LABEL_AGENT_NAME, "--cli_dir_name", LABEL_CLI_DIR, "--log-file"])
        .arg(&iso.log_file)
        .args(["--sandbox", "--include-default-customizations=false", "--disable-telemetry"])
        .current_dir(&iso.work);
    cmd
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct AcpRunCheck {
    pub result: Result<AgentReply, AgentError>,
    pub pipes_closed: bool,
    pub saw_stdout_marker: bool,
    pub stderr: String,
}

pub(super) fn run_acp(
    path: &Path,
    req: &AgentRequest<'_>,
    timeout: Duration,
) -> Result<AgentReply, AgentError> {
    run_acp_checked(path, req, timeout, None, None).result
}

pub(super) fn run_acp_checked(
    path: &Path,
    req: &AgentRequest<'_>,
    timeout: Duration,
    home: Option<&Path>,
    stdout_marker: Option<&str>,
) -> AcpRunCheck {
    let early = |e| AcpRunCheck {
        result: Err(e),
        pipes_closed: true,
        saw_stdout_marker: false,
        stderr: String::new(),
    };
    if req.cancel.load(Ordering::Relaxed) {
        return early(AgentError::Cancelled(LabelUsage::default()));
    }
    let iso = match prepare_isolation(req.scratch, home) {
        Ok(i) => i,
        Err(e) => return early(e),
    };
    let mut proc = match AcpProcess::spawn(path, &iso) {
        Ok(p) => p,
        Err(e) => return early(e),
    };
    let (mut stdin, stdout, stderr) = (
        proc.child.stdin.take().unwrap(),
        proc.child.stdout.take().unwrap(),
        proc.child.stderr.take().unwrap(),
    );
    let ((in_tx, in_rx), in_done) = (mpsc::channel::<Vec<u8>>(), Arc::new(DoneSignal::new()));
    let d = in_done.clone();
    let in_t = std::thread::spawn(move || {
        while let Ok(b) = in_rx.recv() {
            if stdin.write_all(&b).is_err() || stdin.flush().is_err() {
                break;
            }
        }
        drop(stdin);
        d.mark();
    });
    let ((out_tx, out_rx), out_done, saw) =
        (mpsc::channel::<StdoutLine>(), Arc::new(DoneSignal::new()), Arc::new(AtomicBool::new(false)));
    let (d, s, m) = (out_done.clone(), saw.clone(), stdout_marker.map(str::to_string));
    let out_t = std::thread::spawn(move || {
        read_stdout_loop(BufReader::new(stdout), MAX_STDOUT_LINE_BYTES, m.as_deref(), &s, &out_tx);
        drop(out_tx);
        d.mark();
    });
    let (stderr_tail, err_t) = Piped::read_joined(stderr, MAX_STDERR_BYTES);
    let mut send = |msg: &Value| {
        let mut b = serde_json::to_vec(msg).expect("JSON values serialize");
        b.push(b'\n');
        in_tx.send(b).is_ok()
    };
    let out = drive_acp_inner(
        req,
        &iso.work,
        timeout,
        CANCEL_GRACE,
        &mut send,
        &out_rx,
        &|| stderr_tail.drain_text(EXIT_DRAIN),
        &mut || proc.poll_exited(),
    );
    drop(in_tx);
    if out.kill_immediately {
        proc.kill();
    } else {
        proc.finish_gracefully(&out_done, &stderr_tail.done);
    }
    let in_closed = join_bounded(in_t, &in_done, EXIT_DRAIN);
    let out_closed = join_bounded(out_t, &out_done, EXIT_DRAIN);
    let err_closed = join_bounded(err_t, &stderr_tail.done, EXIT_DRAIN);
    let pipes_closed = in_closed && out_closed && err_closed;
    AcpRunCheck {
        result: out.result,
        pipes_closed,
        saw_stdout_marker: saw.load(Ordering::Acquire),
        stderr: stderr_tail.text(),
    }
}

pub(super) fn unexpected_exit(usage: &UsageTracker, stderr_text: &dyn Fn() -> String) -> AgentError {
    if let Some(why) = last_line(&stderr_text()) {
        return AgentError::Failed(Failure { used: usage.to_usage(0), ..Failure::new(why) });
    }
    if usage.seen() {
        AgentError::Failed(Failure {
            used: usage.to_usage(0),
            ..Failure::new("`agy` exited before replying")
        })
    } else {
        AgentError::Unavailable("`agy` exited before replying".into())
    }
}

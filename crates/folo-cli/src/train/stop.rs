//! Stopping a run: `folo stop` and its stop file, the run folder's claim it relies on, and Ctrl+C.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::json;
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err};
use crate::output::{CliError, Out};

use super::STOP_FILE;

/// Written by `folo train` when reserving or resuming a run folder.
pub const RUN_MARKER: &str = "folo-train.json";
/// Locked by the `folo train` process that owns the run folder.
pub const RUN_LOCK: &str = "train.lock";
const MARKER_BODY: &str = "{\"owner\":\"folo train\"}\n";

// A concurrent process launch can briefly inherit a duplicate descriptor on Unix.
// Explicitly release the lock when the owner or stop probe finishes.
struct RunLock(File);

impl RunLock {
    fn try_take(file: File) -> std::io::Result<Option<Self>> {
        match file.try_lock() {
            Ok(()) => Ok(Some(Self(file))),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }
}

impl Drop for RunLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// A `folo train` process's hold on its run folder; dropping removes any pending stop request, then unlocks.
pub(crate) struct RunClaim {
    stop: PathBuf,
    _lock: RunLock,
}

impl RunClaim {
    /// Claims `run_dir`'s lock and writes [`RUN_MARKER`] if absent. Returns `None` if already locked,
    /// or `AlreadyExists` if an existing [`RUN_MARKER`] was not written by `folo train`.
    pub(crate) fn take(run_dir: &Path) -> std::io::Result<Option<RunClaim>> {
        let marker = run_dir.join(RUN_MARKER);
        let marked = match std::fs::read(&marker) {
            Ok(b) if is_marker(&b) => true,
            Ok(_) => return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "not FOLO's")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(e),
        };
        let lock =
            OpenOptions::new().create(true).truncate(false).write(true).open(run_dir.join(RUN_LOCK))?;
        let Some(lock) = RunLock::try_take(lock)? else { return Ok(None) };
        let stop = run_dir.join(STOP_FILE);
        remove_if_exists(&stop)?;
        if !marked {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&marker)?
                .write_all(MARKER_BODY.as_bytes())?;
        }
        Ok(Some(RunClaim { stop, _lock: lock }))
    }
}

fn is_marker(bytes: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(bytes).is_ok_and(|v| v["owner"] == "folo train")
}

fn remove_if_exists(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

impl Drop for RunClaim {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.stop);
    }
}

/// Polls `<run_dir>/stop` every 200 ms and raises `stop` when it appears.
pub(crate) fn watch_stop_file(run_dir: &Path, stop: Arc<AtomicBool>) {
    let file = run_dir.join(STOP_FILE);
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            if file.exists() {
                eprintln!("stop requested ({}); stopping after the current batch…", json::path(&file));
                stop.store(true, Ordering::Relaxed);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    });
}

/// `folo stop <run_dir>`: asks the `folo train` owning `run_dir` to stop after its current batch.
pub fn request_stop(run_dir: &Path, out: Out) -> Result<(), CliError> {
    let shown = json::path(run_dir);
    if !run_dir.is_dir() {
        return Err(not_found_err("path_not_found", format!("{shown} does not exist"))
            .hint("pass the run_dir that `folo train` printed, e.g. runs/shapes-n"));
    }
    let marked = std::fs::read(run_dir.join(RUN_MARKER)).is_ok_and(|b| is_marker(&b));
    let look = if marked { Some(take_lock(run_dir)?) } else { None };
    if let Some(Lock::Held) = look {
        write_request(run_dir)?;
        return confirm_request(run_dir, out);
    }
    if let Some(id) = server_run_id(run_dir) {
        return Err(rt_err(
            "run_owned_by_server",
            format!("{shown} is the folder of the FOLO server run `{id}`, which `folo stop` cannot stop"),
        )
        .hint(format!("stop it in Studio, or with POST /api/runs/{id}/stop on that server")));
    }
    if !marked {
        return Err(not_found_err(
            "run_not_found",
            format!("{shown} is not a `folo train` run folder (it has no {RUN_MARKER})"),
        )
        .hint(
            "pass the run_dir that `folo train` printed, e.g. runs/shapes-n; a run of an older FOLO gets its \
             folo-train.json when it is resumed with this one (folo train --resume <run_dir>/weights/last.folo), \
             and a finished one needs no stop",
        ));
    }
    remove_request(run_dir)?;
    drop(look);
    Err(not_active(run_dir))
}

enum Lock {
    Held,
    Taken(Option<RunLock>),
}

fn take_lock(run_dir: &Path) -> Result<Lock, CliError> {
    let lock = run_dir.join(RUN_LOCK);
    let f = match File::open(&lock) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Lock::Taken(None)),
        Err(e) => return Err(io_error(&lock, e)),
    };
    Ok(match RunLock::try_take(f).map_err(|e| io_error(&lock, e))? {
        Some(guard) => Lock::Taken(Some(guard)),
        None => Lock::Held,
    })
}

/// Writes the stop request, leaving an existing file untouched.
pub(super) fn write_request(run_dir: &Path) -> Result<(), CliError> {
    let file = run_dir.join(STOP_FILE);
    match OpenOptions::new().write(true).create_new(true).open(&file) {
        Ok(mut f) => f.write_all(b"stop\n"),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && file.is_file() => Ok(()),
        Err(e) => Err(e),
    }
    .map_err(|e| io_error(&file, e))
}

/// Re-checks the lock after [`write_request`]: if the trainer exited in between, removes the stale file.
pub(super) fn confirm_request(run_dir: &Path, out: Out) -> Result<(), CliError> {
    if let Lock::Taken(held) = take_lock(run_dir)? {
        remove_request(run_dir)?;
        drop(held);
        return Err(not_active(run_dir));
    }
    let (shown, file) = (json::path(run_dir), run_dir.join(STOP_FILE));
    out.record(&json!({ "event": "stop_requested", "run_dir": shown, "stop_file": json::path(&file) }));
    out.human(format!(
        "Asked the run in {shown} to stop after its current batch; its `folo train` ends with status `stopped` \
         (`completed` when the request comes after its last batch)."
    ));
    Ok(())
}

fn remove_request(run_dir: &Path) -> Result<(), CliError> {
    let file = run_dir.join(STOP_FILE);
    remove_if_exists(&file).map_err(|e| io_error(&file, e))
}

fn not_active(run_dir: &Path) -> CliError {
    rt_err(
        "run_not_active",
        format!("no `folo train` is running the run in {}; there is nothing to stop", json::path(run_dir)),
    )
}

fn io_error(p: &Path, e: std::io::Error) -> CliError {
    io_err(format!("cannot use {}: {e}", json::path(p)))
}

fn server_run_id(run_dir: &Path) -> Option<String> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(run_dir.join("run.json")).ok()?).ok()?;
    v["run"]["id"].as_str().map(str::to_string)
}

/// First Ctrl+C (or Ctrl+Break on Windows) sets `stop` and prints `message`; second exits (130).
pub(crate) fn watch_interrupt(stop: Arc<AtomicBool>, message: &'static str) {
    let (ready, registered) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else { return };
        rt.block_on(async {
            #[cfg(windows)]
            let (Ok(mut int), Ok(mut brk)) =
                (tokio::signal::windows::ctrl_c(), tokio::signal::windows::ctrl_break())
            else {
                return;
            };
            #[cfg(not(windows))]
            let Ok(mut int) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
            else {
                return;
            };
            let _ = ready.send(());
            for first in [true, false] {
                #[cfg(windows)]
                let got = tokio::select! { r = int.recv() => r.is_some(), r = brk.recv() => r.is_some() };
                #[cfg(not(windows))]
                let got = int.recv().await.is_some();
                if !got {
                    return;
                }
                if !first {
                    std::process::exit(130);
                }
                eprintln!("\n{message}");
                stop.store(true, Ordering::Relaxed);
            }
        });
    });
    let _ = registered.recv_timeout(std::time::Duration::from_secs(1));
}

#[cfg(all(test, unix))]
#[test]
fn a_duplicate_descriptor_does_not_keep_a_finished_run_active() {
    let dir = folo_test_support::TestDir::new("stop-inherited");
    let claim = RunClaim::take(&dir).unwrap().unwrap();
    let _inherited = claim._lock.0.try_clone().unwrap();
    drop(claim);
    let error = request_stop(&dir, Out { json: false }).unwrap_err();
    assert_eq!(error.code, "run_not_active");
    assert!(!dir.join(STOP_FILE).exists());
}

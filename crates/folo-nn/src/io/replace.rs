//! Atomic file replacement via rename ([`rename_over`]), with bounded retry while held open on Windows.

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

/// Backoff schedule for [`rename_over_with`]: `first`, doubled per attempt up to `cap`, until `budget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenameRetry {
    /// Wait after the first failed attempt.
    pub first: Duration,
    /// Longest single wait.
    pub cap: Duration,
    /// Total time budget before failing.
    pub budget: Duration,
}

impl RenameRetry {
    /// 10 ms, doubling up to 1 s, 10 s total (checkpoints and weight files).
    pub const DEFAULT: Self = Self {
        first: Duration::from_millis(10),
        cap: Duration::from_secs(1),
        budget: Duration::from_secs(10),
    };

    /// 10 ms, doubling up to 50 ms, 250 ms total (small state files written under a lock).
    pub const BRIEF: Self = Self {
        first: Duration::from_millis(10),
        cap: Duration::from_millis(50),
        budget: Duration::from_millis(250),
    };
}

/// Rename `tmp` over `path` using [`RenameRetry::DEFAULT`]. Caller removes `tmp` on error.
pub fn rename_over(tmp: &Path, path: &Path) -> io::Result<()> {
    rename_over_with(tmp, path, RenameRetry::DEFAULT).map(drop)
}

const MIN_WAIT: Duration = Duration::from_millis(1);

/// Rename `tmp` over `path`, retrying on Windows held-file errors up to `retry.budget`.
pub fn rename_over_with(tmp: &Path, path: &Path, retry: RenameRetry) -> io::Result<Duration> {
    rename_over_observed(tmp, path, retry, &mut || {})
}

/// [`rename_over_with`], invoking `retrying` after each retryable failure before sleeping.
pub fn rename_over_observed(
    tmp: &Path,
    path: &Path,
    retry: RenameRetry,
    retrying: &mut dyn FnMut(),
) -> io::Result<Duration> {
    let (start, cap) = (Instant::now(), retry.cap.max(MIN_WAIT));
    let (mut wait, mut waited) = (retry.first.clamp(MIN_WAIT, cap), Duration::ZERO);
    loop {
        let err = match std::fs::rename(tmp, path) {
            Ok(()) => return Ok(waited),
            Err(e) if held_open(&e, path) => e,
            Err(e) => return Err(e),
        };
        let spent = start.elapsed();
        if spent >= retry.budget {
            return Err(io::Error::new(
                err.kind(),
                format!(
                    "cannot replace {}: another program may hold it open, or its permissions may not allow \
                     replacing it (retried for {:.1} s; close any program that has the file open, or check the \
                     permissions of the file and its folder): {err}",
                    path.display(),
                    spent.as_secs_f64()
                ),
            ));
        }
        retrying();
        let nap = wait.min(retry.budget - spent);
        std::thread::sleep(nap);
        waited += nap;
        wait = wait.saturating_mul(2).min(cap);
    }
}

#[cfg(windows)]
fn held_open(e: &io::Error, path: &Path) -> bool {
    match e.raw_os_error() {
        Some(32 | 33) => true,
        Some(5) => std::fs::metadata(path).is_ok_and(|m| m.is_file() && !m.permissions().readonly()),
        _ => false,
    }
}

#[cfg(not(windows))]
fn held_open(_: &io::Error, _: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    #[cfg(windows)]
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use folo_test_support::TestDir;

    use super::RenameRetry;
    use crate::io::dir_names;
    use crate::io::safetensors::{write, write_file, write_file_with};

    const SHORT: RenameRetry = RenameRetry {
        first: Duration::from_millis(10),
        cap: Duration::from_millis(50),
        budget: Duration::from_millis(300),
    };

    fn meta(v: &str) -> BTreeMap<String, String> {
        BTreeMap::from([("v".into(), v.into())])
    }

    fn bytes(v: &str) -> Vec<u8> {
        let mut out = Vec::new();
        write(&mut out, Some(&meta(v)), &[]).unwrap();
        out
    }

    #[cfg(windows)]
    fn pair(tag: &str) -> (TestDir, PathBuf, PathBuf) {
        let dir = TestDir::new(tag);
        let (path, tmp) = (dir.join("last.folo"), dir.join(".last.folo.tmp"));
        std::fs::write(&path, b"old").unwrap();
        std::fs::write(&tmp, b"new").unwrap();
        (dir, path, tmp)
    }

    #[cfg(windows)]
    fn hold(path: &Path) -> std::fs::File {
        use std::os::windows::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().read(true).share_mode(1 | 2).open(path).unwrap()
    }

    #[test]
    fn a_plain_write_replaces_the_file() {
        let dir = TestDir::new("nn-replace-plain");
        let path = dir.join("last.folo");
        write_file(&path, Some(&meta("old")), &[]).unwrap();
        write_file(&path, Some(&meta("new")), &[]).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes("new"));
        assert_eq!(dir_names(&dir), ["last.folo"]);
    }

    #[test]
    fn an_error_that_is_not_a_held_file_fails_at_once() {
        let dir = TestDir::new("nn-replace-dir");
        let (path, tmp) = (dir.join("last.folo"), dir.join(".last.folo.tmp"));
        std::fs::create_dir(&path).unwrap();
        std::fs::write(&tmp, b"new").unwrap();
        let slow = RenameRetry { budget: Duration::from_secs(5), ..SHORT };
        let mut retries = 0;
        assert!(super::rename_over_observed(&tmp, &path, slow, &mut || retries += 1).is_err());
        assert_eq!(retries, 0);
        std::fs::remove_file(&tmp).unwrap();
        assert!(write_file_with(&path, Some(&meta("new")), &[], slow).is_err());
        assert_eq!(dir_names(&dir), ["last.folo"]);
    }

    #[cfg(windows)]
    #[test]
    fn a_rename_waits_for_a_reader_that_lets_go() {
        let (dir, path, tmp) = pair("nn-replace-reader");
        let (mut held, mut retries) = (Some(hold(&path)), 0);
        let patient = RenameRetry { budget: Duration::from_secs(60), ..SHORT };
        super::rename_over_observed(&tmp, &path, patient, &mut || {
            retries += 1;
            held = None;
        })
        .unwrap();
        assert!(retries >= 1 && held.is_none());
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(dir_names(&dir), ["last.folo"]);
    }

    #[cfg(windows)]
    #[test]
    fn a_reader_that_holds_on_past_the_budget_fails_the_write() {
        let dir = TestDir::new("nn-replace-lock");
        let path = dir.join("last.folo");
        write_file(&path, Some(&meta("old")), &[]).unwrap();
        let held = hold(&path);
        let (t, (done, result), p) = (std::time::Instant::now(), std::sync::mpsc::channel(), path.clone());
        std::thread::spawn(move || {
            let _ = done.send(write_file_with(&p, Some(&meta("new")), &[], SHORT).map_err(|e| e.to_string()));
        });
        let err = result.recv_timeout(Duration::from_secs(300)).expect("retry gave up").unwrap_err();
        assert!(t.elapsed() >= SHORT.budget);
        assert!(err.contains("another program may hold it open") && err.contains("last.folo"), "{err}");
        assert!(
            err.contains("its permissions may not allow replacing it")
                && !err.contains("not a permissions problem"),
            "{err}"
        );
        drop(held);
        assert_eq!(std::fs::read(&path).unwrap(), bytes("old"));
        assert_eq!(dir_names(&dir), ["last.folo"]);
    }

    #[cfg(windows)]
    #[test]
    fn held_open_retries_writable_access_denied_but_not_readonly_or_dir() {
        let dir = TestDir::new("nn-replace-held-open");
        let file = dir.join("last.folo");
        std::fs::write(&file, b"old").unwrap();
        let e5 = std::io::Error::from_raw_os_error(5);
        assert!(super::held_open(&e5, &file));
        let orig = std::fs::metadata(&file).unwrap().permissions();
        let mut ro = orig.clone();
        ro.set_readonly(true);
        std::fs::set_permissions(&file, ro).unwrap();
        let retried_ro = super::held_open(&e5, &file);
        std::fs::set_permissions(&file, orig).unwrap();
        assert!(!retried_ro);
        let sub = dir.join("sub");
        std::fs::create_dir(&sub).unwrap();
        assert!(!super::held_open(&e5, &sub));
    }

    #[cfg(windows)]
    struct Deny(Vec<PathBuf>);

    #[cfg(windows)]
    impl Deny {
        fn icacls(p: &Path, args: &[&str]) -> bool {
            match std::process::Command::new("icacls").arg(p).args(args).output() {
                Ok(o) if o.status.success() => true,
                Ok(o) => {
                    eprintln!("icacls {args:?} on {}: {}", p.display(), String::from_utf8_lossy(&o.stdout));
                    false
                }
                Err(e) => {
                    eprintln!("icacls {args:?} on {}: {e}", p.display());
                    false
                }
            }
        }

        fn new(rules: &[(&Path, &str)]) -> Option<Self> {
            let mut deny = Self(Vec::new());
            for (p, rights) in rules {
                if !Self::icacls(p, &["/deny", &format!("*S-1-1-0:{rights}")]) {
                    return None;
                }
                deny.0.push(p.to_path_buf());
            }
            Some(deny)
        }

        fn enforces_rename_denial() -> bool {
            let (probe, dst, src) = pair("nn-replace-acl-probe");
            let Some(guard) = Self::new(&[(probe.path(), "(DC)"), (&dst, "(DE)")]) else { return false };
            let denied = std::fs::rename(&src, &dst).is_err();
            drop(guard);
            denied
        }
    }

    #[cfg(windows)]
    impl Drop for Deny {
        fn drop(&mut self) {
            for p in &self.0 {
                Self::icacls(p, &["/remove:d", "*S-1-1-0"]);
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_target_whose_permissions_deny_replacing_it_says_permissions_may_be_why() {
        if !Deny::enforces_rename_denial() {
            return;
        }
        let dir = TestDir::new("nn-replace-acl");
        let path = dir.join("last.folo");
        write_file(&path, Some(&meta("old")), &[]).unwrap();
        let Some(deny) = Deny::new(&[(dir.path(), "(DC)"), (&path, "(DE)")]) else { return };
        let err = write_file_with(&path, Some(&meta("new")), &[], SHORT).unwrap_err().to_string();
        drop(deny);
        assert!(
            err.contains("its permissions may not allow replacing it")
                && !err.contains("not a permissions problem"),
            "{err}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes("old"));
        assert_eq!(dir_names(&dir), ["last.folo"]);
    }

    #[cfg(windows)]
    #[test]
    fn retry_settings_out_of_range_neither_spin_nor_panic() {
        let (_dir, path, tmp) = pair("nn-replace-range");
        let held = hold(&path);
        let zero =
            RenameRetry { first: Duration::ZERO, cap: Duration::ZERO, budget: Duration::from_millis(50) };
        let mut attempts = 0;
        assert!(super::rename_over_observed(&tmp, &path, zero, &mut || attempts += 1).is_err());
        assert!(attempts <= 60, "{attempts} attempts in 50 ms");
        let huge =
            RenameRetry { first: Duration::MAX, cap: Duration::MAX, budget: Duration::from_millis(30) };
        assert!(super::rename_over_with(&tmp, &path, huge).is_err());
        drop(held);
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
    }
}

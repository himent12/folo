//! `folo dataset synth`: synthetic shapes dataset generation with atomic sibling-staging for new output folders
//! and clean-on-failure rollback for pre-existing empty folders.

use std::io::{IsTerminal, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use folo_api::json;
use folo_data::synthetic::{SyntheticConfig, WrittenDataset, shapes_for, write_yolo_with_progress};
use folo_data::{DataError, ImageFormat};
use serde_json::json;

use crate::bench::usage_err;
use crate::cli::{SynthArgs, SynthImageFormat};
use crate::output::{CliError, Out};

use super::{data_error, ensure_empty_output, output_data_error, output_exists, splits_json};

struct Progress {
    out: Out,
    total: usize,
    tty: bool,
    state: Mutex<(Option<Instant>, Option<usize>)>,
}

impl Progress {
    fn update(&self, done: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (last_at, last_done) = &mut *state;
        if last_done.is_some_and(|prev| done <= prev) {
            return;
        }
        let now = Instant::now();
        let due = last_at.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(200));
        if !(due || done == self.total) {
            return;
        }
        *last_at = Some(now);
        *last_done = Some(done);
        self.out.record(&json!({ "event": "progress", "done": done, "total": self.total }));
        if !self.out.json && self.tty {
            let pct = 100.0 * done as f64 / self.total.max(1) as f64;
            let mut e = std::io::stderr().lock();
            let _ = write!(e, "\rgenerating {done}/{} images ({pct:.0}%)", self.total);
            if done == self.total {
                let _ = write!(e, "\r{:60}\r", "");
            }
            let _ = e.flush();
        }
    }
}

/// Stages a new dataset in a sibling `.folo-synth-<pid>-<n>.tmp` dir and atomically renames it into place.
struct SynthStage {
    target: PathBuf,
    stage: PathBuf,
    created_parents: Vec<PathBuf>,
    published: bool,
}

impl SynthStage {
    fn new(
        raw_target: &Path,
        prefix: &str,
        map_err: &dyn Fn(DataError, &Path) -> CliError,
    ) -> Result<Self, CliError> {
        let parent = raw_target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let name =
            raw_target.file_name().ok_or_else(|| usage_err("output directory path must name a folder"))?;
        let target = if raw_target.parent().is_some_and(|p| !p.as_os_str().is_empty()) {
            parent.join(name)
        } else {
            PathBuf::from(name)
        };
        let created_parents = create_parents_tracked(parent, &target, map_err)?;
        let target_name = name.to_string_lossy().to_lowercase();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stage = loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let candidate_name = format!("{prefix}-{}-{n}.tmp", std::process::id());
            if candidate_name.to_lowercase() == target_name {
                continue;
            }
            let candidate = parent.join(&candidate_name);
            match std::fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    remove_empty_parents(&created_parents);
                    return Err(map_err(DataError::Io { path: target.clone(), source: e }, &target));
                }
            }
        };
        Ok(SynthStage { target, stage, created_parents, published: false })
    }

    fn publish(mut self, map_err: &dyn Fn(DataError, &Path) -> CliError) -> Result<PathBuf, CliError> {
        let exists_err =
            || output_exists(&self.target, self.target.join(folo_data::unfinished::MARKER).exists());
        if std::fs::symlink_metadata(&self.target).is_ok() {
            return Err(exists_err());
        }
        let mut tries = 0;
        let res = loop {
            match rename_dir_noreplace(&self.stage, &self.target) {
                Ok(()) => break Ok(()),
                Err(e)
                    if tries < 10
                        && std::fs::symlink_metadata(&self.target).is_err()
                        && (e.kind() == std::io::ErrorKind::PermissionDenied
                            || (cfg!(windows) && e.raw_os_error() == Some(32))) =>
                {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => break Err(e),
            }
        };
        match res {
            Ok(()) => {
                self.published = true;
                Ok(self.target.clone())
            }
            Err(e)
                if std::fs::symlink_metadata(&self.target).is_ok()
                    || matches!(
                        e.kind(),
                        std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
                    ) =>
            {
                Err(exists_err())
            }
            Err(e) => Err(map_err(DataError::Io { path: self.target.clone(), source: e }, &self.target)),
        }
    }
}

impl Drop for SynthStage {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_dir_all(&self.stage);
            remove_empty_parents(&self.created_parents);
        }
    }
}

#[cfg(not(windows))]
fn rename_fallback(from: &Path, to: &Path) -> std::io::Result<()> {
    if std::fs::symlink_metadata(to).is_ok() {
        return Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists));
    }
    std::fs::rename(from, to)
}

/// Renames directory `from` to `to` without replacing an existing `to` (even an empty directory).
pub(crate) fn rename_dir_noreplace(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        folo_nn::io::publish_new(from, to)
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use std::ffi::{CString, c_char, c_int, c_uint};
        use std::os::unix::ffi::OsStrExt;
        let to_c = |p: &Path| CString::new(p.as_os_str().as_bytes()).map_err(std::io::Error::from);
        let (old, new) = (to_c(from)?, to_c(to)?);
        #[cfg(target_os = "linux")]
        let rc = {
            unsafe extern "C" {
                fn renameat2(
                    od: c_int,
                    op: *const c_char,
                    nd: c_int,
                    np: *const c_char,
                    flags: c_uint,
                ) -> c_int;
            }
            // SAFETY: NUL-terminated C strings alive across the call; return value checked.
            unsafe { renameat2(-100, old.as_ptr(), -100, new.as_ptr(), 1) }
        };
        #[cfg(target_os = "macos")]
        let rc = {
            unsafe extern "C" {
                fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
            }
            // SAFETY: NUL-terminated C strings alive across the call; return value checked.
            unsafe { renamex_np(old.as_ptr(), new.as_ptr(), 0x0000_0004) }
        };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if matches!(err.kind(), std::io::ErrorKind::Unsupported | std::io::ErrorKind::InvalidInput) {
            return rename_fallback(from, to);
        }
        Err(err)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        rename_fallback(from, to)
    }
}

/// Cleans up partial output in a pre-existing empty dir on failure (construct ONLY after `claim` succeeds).
struct CleanEmptyDirGuard<'a> {
    dir: PathBuf,
    subdirs: &'a [&'a str],
    files: &'a [&'a str],
    finished: bool,
}

impl Drop for CleanEmptyDirGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            for sub in self.subdirs {
                let _ = std::fs::remove_dir_all(self.dir.join(sub));
            }
            for file in self.files {
                let _ = std::fs::remove_file(self.dir.join(file));
            }
            let _ = std::fs::remove_file(self.dir.join(folo_data::unfinished::MARKER));
        }
    }
}

fn create_parents_tracked(
    parent: &Path,
    target: &Path,
    map_err: &dyn Fn(DataError, &Path) -> CliError,
) -> Result<Vec<PathBuf>, CliError> {
    if parent.is_dir() {
        return Ok(Vec::new());
    }
    let (mut missing, mut cur) = (Vec::new(), parent);
    while !cur.as_os_str().is_empty() && !cur.exists() {
        missing.push(cur.to_path_buf());
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    let mut created = Vec::new();
    for dir in missing.into_iter().rev() {
        match std::fs::create_dir(&dir) {
            Ok(()) => created.push(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {}
            Err(e) => {
                remove_empty_parents(&created);
                return Err(map_err(DataError::Io { path: target.to_path_buf(), source: e }, target));
            }
        }
    }
    Ok(created)
}

fn remove_empty_parents(created: &[PathBuf]) {
    for dir in created.iter().rev() {
        let _ = std::fs::remove_dir(dir);
    }
}

fn remap_stage_error(e: DataError, stage: &Path, out_dir: &Path) -> DataError {
    match e {
        DataError::Io { path, source } => {
            let mapped = match path.strip_prefix(stage) {
                Ok(rel) if rel.as_os_str().is_empty() => out_dir.to_path_buf(),
                Ok(rel) => out_dir.join(rel),
                Err(_) => path,
            };
            DataError::Io { path: mapped, source }
        }
        other => other,
    }
}

/// Runs `writer` inside an atomically staged sibling directory (or directly in a pre-existing empty
/// directory with rollback on error), returning `(result, Some(published_root))` when staged.
pub(crate) fn run_staged_dir<T>(
    out_dir: &Path,
    stage_prefix: &str,
    cleanup_subdirs: &[&str],
    cleanup_files: &[&str],
    map_err: fn(DataError, &Path) -> CliError,
    writer: impl FnOnce(folo_data::unfinished::Claim) -> Result<T, DataError>,
) -> Result<(T, Option<PathBuf>), CliError> {
    let can_stage = !out_dir.is_dir()
        && out_dir.file_name().is_some()
        && !matches!(
            out_dir.components().next_back(),
            Some(Component::CurDir | Component::ParentDir | Component::RootDir)
        );
    if can_stage {
        let stage = SynthStage::new(out_dir, stage_prefix, &map_err)?;
        let stage_path = stage.stage.clone();
        let on_err = |e| map_err(remap_stage_error(e, &stage_path, out_dir), out_dir);
        let claim = folo_data::unfinished::claim(&stage_path).map_err(on_err)?;
        let written = writer(claim).map_err(on_err)?;
        let final_root = stage.publish(&map_err)?;
        Ok((written, Some(final_root)))
    } else {
        let claim = folo_data::unfinished::claim(out_dir).map_err(|e| map_err(e, out_dir))?;
        let mut guard = CleanEmptyDirGuard {
            dir: out_dir.to_path_buf(),
            subdirs: cleanup_subdirs,
            files: cleanup_files,
            finished: false,
        };
        let written = writer(claim).map_err(|e| map_err(e, out_dir))?;
        guard.finished = true;
        Ok((written, None))
    }
}

fn run_synth_into(
    out_dir: &Path,
    writer: impl FnOnce(folo_data::unfinished::Claim) -> Result<WrittenDataset, DataError>,
) -> Result<WrittenDataset, CliError> {
    let (mut written, staged) = run_staged_dir(
        out_dir,
        ".folo-synth",
        &["images", "labels"],
        &["data.yaml"],
        output_data_error,
        writer,
    )?;
    if let Some(final_root) = staged {
        written.yaml = final_root.join("data.yaml");
        written.root = final_root;
    }
    Ok(written)
}

pub(super) fn synth(args: SynthArgs, out: Out) -> Result<(), CliError> {
    if args.out_dir.as_os_str().is_empty() {
        return Err(usage_err("output directory path must not be empty")
            .hint("pass a target folder path, e.g. `folo dataset synth ./shapes`"));
    }
    if !crate::cli::bounds::SYNTH_IMAGES.contains_u64(args.images) {
        return Err(usage_err("--images must be in 1..=1000000"));
    }
    if !crate::cli::bounds::SYNTH_IMGSZ.contains_u64(u64::from(args.imgsz)) {
        return Err(usage_err("--imgsz must be in 32..=8192"));
    }
    let names: Vec<String> = args.classes.iter().map(|c| c.trim().to_string()).collect();
    let classes = shapes_for(&names).map_err(|e| data_error(e, &args.out_dir))?;
    let cfg = SyntheticConfig {
        images: args.images as usize,
        classes: classes.clone(),
        names: names.clone(),
        imgsz: args.imgsz,
        seed: args.seed,
        val_fraction: args.val_frac,
        vary_aspect: args.vary_aspect,
        ..Default::default()
    };
    cfg.check().map_err(|e| data_error(e, &args.out_dir))?;
    ensure_empty_output(&args.out_dir)?;
    let format = match args.image_format {
        SynthImageFormat::Jpeg => ImageFormat::Jpeg(90),
        SynthImageFormat::Png => ImageFormat::Png,
    };
    let t0 = Instant::now();
    let progress = Progress {
        out,
        total: cfg.images,
        tty: std::io::stderr().is_terminal(),
        state: Mutex::new((None, None)),
    };
    let written = run_synth_into(&args.out_dir, |claim| {
        write_yolo_with_progress(&cfg, claim, format, |d| progress.update(d))
    })?;
    let secs = t0.elapsed().as_secs_f64();
    let [train, val] = written.splits;
    out.record(&json!({
        "event": "done",
        "path": json::path(&written.root),
        "yaml": json::path(&written.yaml),
        "images": cfg.images,
        "splits": splits_json([train, val, 0]),
        "boxes": written.boxes,
        "classes": names,
        "shapes": classes,
        "imgsz": cfg.imgsz,
        "seed": cfg.seed,
        "seconds": secs,
    }));
    out.human(format!(
        "wrote {} images ({train} train / {val} val, {} boxes) to {} in {secs:.1}s",
        cfg.images,
        written.boxes,
        json::path(&written.root)
    ));
    let mapping: Vec<String> = names
        .iter()
        .zip(&classes)
        .map(|(n, s)| if n.eq_ignore_ascii_case(s) { n.clone() } else { format!("{n} ({s})") })
        .collect();
    out.human(format!("  classes  {}", mapping.join(", ")));
    out.human(format!("  yaml     {}", json::path(&written.yaml)));
    out.human(json::cli_command("next: folo dataset stats {dataset}", &[("dataset", &args.out_dir)]));
    Ok(())
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    fn dir_entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn sim_fail(claim: folo_data::unfinished::Claim, extra: bool) -> Result<WrittenDataset, DataError> {
        std::fs::create_dir_all(claim.dir().join("images/train")).unwrap();
        std::fs::write(claim.dir().join("images/train/000000.png"), b"half").unwrap();
        if extra {
            std::fs::create_dir_all(claim.dir().join("labels/train")).unwrap();
            std::fs::write(claim.dir().join("data.yaml"), "partial").unwrap();
        }
        Err(DataError::Io {
            path: claim.dir().to_path_buf(),
            source: std::io::Error::other("simulated disk full"),
        })
    }

    #[test]
    fn failed_synth_into_new_dir_leaves_no_partial_output_or_staging_dir() {
        let root = TestDir::new("cli-synth-rollback-new");
        let target = root.join("nested/child/shapes");
        let err = run_synth_into(&target, |c| sim_fail(c, false)).unwrap_err();
        assert_eq!(err.code, "io_error");
        assert!(!err.message.contains(".folo-synth-"), "staging path leaked: {}", err.message);
        assert!(!target.exists() && !root.join("nested").exists() && dir_entries(root.path()).is_empty());
    }

    #[test]
    fn failed_synth_into_existing_empty_dir_restores_empty_dir() {
        let root = TestDir::new("cli-synth-rollback-empty");
        let target = root.join("existing_empty");
        std::fs::create_dir(&target).unwrap();
        let err = run_synth_into(&target, |c| sim_fail(c, true)).unwrap_err();
        assert_eq!(err.code, "io_error");
        assert!(target.is_dir() && dir_entries(&target).is_empty());
    }

    #[test]
    fn failed_claim_on_claimed_dir_never_deletes_winners_dataset() {
        let root = TestDir::new("cli-synth-claim-race");
        let target = root.join("shared");
        std::fs::create_dir(&target).unwrap();
        let _winner_claim = folo_data::unfinished::claim(&target).unwrap();
        std::fs::create_dir_all(target.join("images/train")).unwrap();
        std::fs::write(target.join("images/train/000000.png"), b"winner").unwrap();
        std::fs::write(target.join("data.yaml"), "winner: true\n").unwrap();

        let err = run_synth_into(&target, |_| unreachable!("loser must fail at claim")).unwrap_err();
        assert_eq!(err.code, "output_exists");
        assert!(target.join(folo_data::unfinished::MARKER).is_file());
        assert_eq!(std::fs::read(target.join("images/train/000000.png")).unwrap(), b"winner");
        assert_eq!(std::fs::read_to_string(target.join("data.yaml")).unwrap(), "winner: true\n");
    }

    #[test]
    fn concurrent_target_creation_refuses_publish_and_cleans_stage() {
        let root = TestDir::new("cli-synth-race");
        let target = root.join("raced");
        let stage = SynthStage::new(&target, ".folo-synth", &output_data_error).unwrap();
        std::fs::write(stage.stage.join("data.yaml"), "ok").unwrap();
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("keep.txt"), b"mine").unwrap();
        assert_eq!(stage.publish(&output_data_error).unwrap_err().code, "output_exists");
        assert_eq!(std::fs::read(target.join("keep.txt")).unwrap(), b"mine");
        assert_eq!(dir_entries(root.path()), ["raced"]);

        let empty_target = root.join("raced_empty");
        let stage2 = SynthStage::new(&empty_target, ".folo-synth", &output_data_error).unwrap();
        std::fs::write(stage2.stage.join("data.yaml"), "ok").unwrap();
        std::fs::create_dir(&empty_target).unwrap();
        let rename_err = rename_dir_noreplace(&stage2.stage, &empty_target).unwrap_err();
        assert!(matches!(
            rename_err.kind(),
            std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
        ));
        assert!(dir_entries(&empty_target).is_empty());
        drop(stage2);
        assert_eq!(dir_entries(root.path()), ["raced", "raced_empty"]);
    }
}

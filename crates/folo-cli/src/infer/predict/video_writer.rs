//! Atomic annotated video writer (`--save-video`) streaming RGB24 frames into an `ffmpeg` subprocess.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use folo_api::json;
use folo_data::Image;

use crate::bench::{io_err, rt_err, usage_err};
use crate::output::CliError;

use super::super::ensure_parent;
use super::mjpeg::redact_url;
use super::video::{ChildProcessGuard, ffmpeg_not_found_err, isolate_subprocess, resolve_existing_path};

/// Supported output container extensions for `--save-video`.
pub(super) const SAVE_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mkv", "webm"];

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Validates `--save-video PATH` upfront (before loading the model): non-empty, not a directory, supported
/// extension (`.mp4`/`.mkv`/`.webm`), valid parent, and no collision with inputs/model/thresholds/save dir.
pub(super) fn check_save_video_path(
    save_video: Option<&Path>,
    model: &Path,
    thresholds: Option<&Path>,
    rank_table: Option<&Path>,
    edge_table: Option<&Path>,
    save_dir: Option<&Path>,
    sources: &[PathBuf],
) -> Result<(), CliError> {
    const HINT: &str = "pass an output `.mp4`, `.mkv`, or `.webm` file path to `--save-video`";
    let Some(dst) = save_video else { return Ok(()) };
    if dst.as_os_str().is_empty() || dst.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(usage_err("--save-video path must not be empty").hint(HINT));
    }
    if let Some(s) = dst.to_str()
        && s.contains("://")
    {
        return Err(usage_err(format!(
            "--save-video {} must be a local file path, not a URL",
            redact_url(s)
        ))
        .hint(HINT));
    }
    if std::fs::metadata(dst).is_ok_and(|m| m.is_dir()) {
        return Err(usage_err(format!("--save-video {} is a folder, not a file", json::path(dst))).hint(HINT));
    }
    let ext = dst.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if !ext.as_deref().is_some_and(|e| SAVE_VIDEO_EXTENSIONS.contains(&e)) {
        return Err(usage_err(format!("--save-video {} must end in .mp4, .mkv, or .webm", json::path(dst)))
            .hint(HINT));
    }
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty())
        && std::fs::metadata(parent).is_ok_and(|m| !m.is_dir())
    {
        return Err(usage_err(format!("--save-video parent {} is a file, not a folder", json::path(parent)))
            .hint(HINT));
    }
    let dst_norm = crate::dataset::canonical_target(dst);
    let check_not_same = |other: &Path, label: &str| -> Result<(), CliError> {
        let Some(ref dn) = dst_norm else { return Ok(()) };
        if let Some(on) = crate::dataset::canonical_target(other)
            && dn == &on
        {
            return Err(usage_err(format!(
                "--save-video {} collides with {label} {}",
                json::path(dst),
                json::path(other)
            ))
            .hint("choose a distinct output video file path"));
        }
        Ok(())
    };
    check_not_same(model, "--model")?;
    for (path, flag) in [
        (thresholds, "--thresholds"),
        (rank_table, "--rank-table"),
        (edge_table, "--edge-table"),
        (save_dir, "--save"),
    ] {
        if let Some(path) = path {
            check_not_same(path, flag)?;
        }
    }
    for src in sources {
        if src.to_str().is_some_and(|s| s.contains("://")) {
            continue;
        }
        check_not_same(src, "input source")?;
    }
    Ok(())
}

/// Atomically creates a private (`0o700` on Unix) sibling temporary directory inside `dst`'s resolved parent
/// folder and returns `(tmp_dir, tmp_file)`.
///
/// Creating the staging directory with `mkdir` (never following existing symlinks) and writing inside it with
/// `ffmpeg -n` prevents symlink-swap overwrite attacks in shared directories while staying on the same
/// filesystem for atomic `rename_over` publication.
fn create_temp_video_slot(dst: &Path) -> std::io::Result<(PathBuf, PathBuf)> {
    let ext = dst.extension().and_then(|e| e.to_str()).unwrap_or("mp4").to_ascii_lowercase();
    let raw_parent = dst.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let parent = resolve_existing_path(raw_parent);
    let dst_name_lower = dst.file_name().map(|n| n.to_string_lossy().to_lowercase());
    let pid = std::process::id();
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nonce = RandomState::new().build_hasher().finish();
        let dir_name = format!("{}{pid}-vid-{seq}-{nonce:016x}", folo_nn::io::TEMP_PREFIX);
        if dst_name_lower.as_deref() == Some(dir_name.to_lowercase().as_str()) {
            continue;
        }
        let tmp_dir = parent.join(&dir_name);
        match builder.create(&tmp_dir) {
            Ok(()) => {
                let tmp_path = tmp_dir.join(format!("out.{ext}"));
                return Ok((tmp_dir, tmp_path));
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(ErrorKind::AlreadyExists, "could not allocate private temporary video directory"))
}

fn remove_temp_slot_best_effort(tmp_dir: &Path, tmp_path: &Path) {
    for attempt in 0..5 {
        let _ = std::fs::remove_file(tmp_path);
        match std::fs::remove_dir_all(tmp_dir) {
            Ok(()) => return,
            Err(e) if e.kind() == ErrorKind::NotFound => return,
            Err(e) if cfg!(windows) && attempt < 4 && matches!(e.raw_os_error(), Some(5 | 32 | 145)) => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(_) => return,
        }
    }
}

fn format_fps(fps: f64) -> String {
    if fps >= 0.001 { format!("{fps:.6}") } else { format!("{fps:.9}") }
}

struct ActiveEncoder {
    width: u32,
    height: u32,
    tmp_dir: PathBuf,
    tmp_path: PathBuf,
    stdin: Option<ChildStdin>,
    guard: ChildProcessGuard,
}

/// Lazily spawned, atomic `ffmpeg` RGB24-to-video encoder for `folo predict --save-video`.
///
/// Writes into an exclusively created (`0o700` on Unix) sibling temporary directory with `ffmpeg -n` and
/// atomically renames the output over the destination only after `ffmpeg` exits cleanly with status 0. On any
/// error, panic, or drop before [`Self::finish`], the child process is forcefully terminated and reaped and
/// the temporary directory is removed.
pub(super) struct VideoWriter {
    dst: PathBuf,
    ffmpeg_bin: PathBuf,
    fps: f64,
    active: Option<ActiveEncoder>,
    published: bool,
}

impl VideoWriter {
    pub(super) fn from_args(args: &crate::cli::PredictArgs) -> Option<Self> {
        let dst = args.save_video.as_ref()?;
        let bin = super::video::resolve_ffmpeg_bin(args.ffmpeg.as_deref());
        Some(Self::new(dst.clone(), bin, 30.0 / args.vid_stride.max(1) as f64))
    }

    pub(super) fn new(dst: PathBuf, ffmpeg_bin: PathBuf, fps: f64) -> Self {
        let fps = if fps.is_finite() && fps > 0.0 { fps } else { 30.0 };
        Self { dst, ffmpeg_bin, fps, active: None, published: false }
    }

    /// Sets the target output frame rate before encoding starts, or rejects mismatched rates across multiple
    /// input sources once the encoder is already running.
    pub(super) fn set_fps(&mut self, fps: f64) -> Result<(), CliError> {
        if !fps.is_finite() || fps <= 0.0 {
            return Ok(());
        }
        if self.active.is_none() {
            self.fps = fps;
            return Ok(());
        }
        let tol = 5e-4 * self.fps;
        if (fps - self.fps).abs() > tol {
            return Err(rt_err(
                "stream_error",
                format!(
                    "--save-video {} received a source at {:.3} fps after starting at {:.3} fps (output video frame rate must stay uniform)",
                    json::path(&self.dst),
                    fps,
                    self.fps
                ),
            )
            .hint("export sources with different frame rates in separate `folo predict` runs"));
        }
        Ok(())
    }

    fn start(&mut self, width: u32, height: u32) -> Result<(), CliError> {
        ensure_parent(&self.dst)
            .map_err(|e| io_err(format!("cannot create parent folder for {}: {e}", json::path(&self.dst))))?;
        let (tmp_dir, tmp_path) = create_temp_video_slot(&self.dst).map_err(|e| {
            io_err(format!("cannot stage temporary video for {}: {e}", json::path(&self.dst)))
        })?;
        let ext = self.dst.extension().and_then(|e| e.to_str()).unwrap_or("mp4").to_ascii_lowercase();

        let mut cmd = Command::new(&self.ffmpeg_bin);
        isolate_subprocess(&mut cmd);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &format_fps(self.fps),
            "-i",
            "pipe:0",
            "-an",
        ]);
        // `yuv420p` requires even width and height; pad by at most 1 pixel only when odd.
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            cmd.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]);
        }
        match ext.as_str() {
            "webm" => cmd.args(["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p"]),
            "mkv" => cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
            _ => cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
        };
        cmd.arg(&tmp_path).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                remove_temp_slot_best_effort(&tmp_dir, &tmp_path);
                return Err(if e.kind() == ErrorKind::NotFound {
                    ffmpeg_not_found_err(&self.ffmpeg_bin)
                } else {
                    rt_err(
                        "stream_error",
                        format!("could not start ffmpeg encoder `{}`: {e}", json::path(&self.ffmpeg_bin)),
                    )
                });
            }
        };
        let stdin = child.stdin.take();
        let guard = ChildProcessGuard::new(child, None);
        self.active = Some(ActiveEncoder { width, height, tmp_dir, tmp_path, stdin, guard });
        Ok(())
    }

    pub(super) fn write_frame(&mut self, img: &Image) -> Result<(), CliError> {
        if self.active.is_none() {
            self.start(img.width, img.height)?;
        }
        let enc = self.active.as_mut().expect("encoder started");
        if img.width != enc.width || img.height != enc.height {
            return Err(rt_err(
                "stream_error",
                format!(
                    "--save-video {} received a {}x{} frame after starting at {}x{} (output video dimensions must stay uniform)",
                    json::path(&self.dst),
                    img.width,
                    img.height,
                    enc.width,
                    enc.height
                ),
            ));
        }
        let write_res = enc.stdin.as_mut().expect("encoder stdin open").write_all(&img.data);
        if let Err(e) = write_res {
            // Close stdin and wait for ffmpeg so we surface its actual stderr cause alongside the write error.
            let mut enc = self.active.take().unwrap();
            drop(enc.stdin.take());
            let stderr_note = match enc.guard.wait_and_collect() {
                Ok((_, s)) if !s.is_empty() => format!(": {s}"),
                _ => String::new(),
            };
            remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            return Err(rt_err(
                "stream_error",
                format!("writing frame to --save-video {} failed ({e}){stderr_note}", json::path(&self.dst)),
            ));
        }
        Ok(())
    }

    /// Finalizes the video stream, waits for `ffmpeg` to exit 0, and atomically renames the output into place.
    /// Returns `Ok(None)` when zero frames were written (leaving no empty file behind).
    pub(super) fn finish(mut self) -> Result<Option<PathBuf>, CliError> {
        let Some(mut enc) = self.active.take() else {
            self.published = true;
            return Ok(None);
        };
        drop(enc.stdin.take());
        let (status, stderr) = enc.guard.wait_and_collect().map_err(|e| {
            remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            rt_err("stream_error", format!("waiting for --save-video ffmpeg encoder: {e}"))
        })?;
        if !status.success() {
            remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            let suffix = if stderr.is_empty() { String::new() } else { format!(": {stderr}") };
            return Err(rt_err(
                "stream_error",
                format!(
                    "ffmpeg encoder exited with {status} while writing --save-video {}{suffix}",
                    json::path(&self.dst)
                ),
            ));
        }
        let meta = std::fs::metadata(&enc.tmp_path).map_err(|e| {
            remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            io_err(format!("ffmpeg did not produce output for {}: {e}", json::path(&self.dst)))
        })?;
        if meta.len() == 0 {
            remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            return Err(rt_err(
                "stream_error",
                format!("ffmpeg produced an empty video file for {}", json::path(&self.dst)),
            ));
        }
        folo_nn::io::rename_over(&enc.tmp_path, &self.dst).map_err(|e| {
            remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            io_err(format!("cannot publish --save-video {}: {e}", json::path(&self.dst)))
        })?;
        remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
        self.published = true;
        Ok(Some(self.dst.clone()))
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        if let Some(mut enc) = self.active.take() {
            drop(enc.stdin.take());
            enc.guard.kill_and_reap();
            if !self.published {
                remove_temp_slot_best_effort(&enc.tmp_dir, &enc.tmp_path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use crate::output::ExitCode;

    use super::*;

    #[test]
    fn check_save_video_path_validates_extension_directory_and_collisions() {
        let dir = TestDir::new("predict-save-video-check");
        let model = dir.join("m.folo");
        let input = dir.join("in.mp4");
        std::fs::write(&model, b"").unwrap();
        std::fs::write(&input, b"").unwrap();

        assert!(
            check_save_video_path(None, &model, None, None, None, None, std::slice::from_ref(&input)).is_ok()
        );
        for ext in ["out.mp4", "out.MKV", "out.webm"] {
            assert!(
                check_save_video_path(
                    Some(&dir.join(ext)),
                    &model,
                    None,
                    None,
                    None,
                    None,
                    std::slice::from_ref(&input)
                )
                .is_ok(),
                "{ext}"
            );
        }

        for bad in [
            PathBuf::from(""),
            PathBuf::from("   "),
            PathBuf::from("http://attacker.example/out.mp4"),
            PathBuf::from("rtsp://admin:secretpw@cam/out.mp4"),
            dir.path().to_path_buf(),
            dir.join("out.avi"),
            dir.join("out.png"),
            dir.join("no_ext"),
            input.clone(),
        ] {
            let err = check_save_video_path(
                Some(&bad),
                &model,
                None,
                None,
                None,
                None,
                std::slice::from_ref(&input),
            )
            .unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"), "{bad:?}");
            assert!(!err.message.contains("secretpw"), "secret leaked in usage error: {}", err.message);
        }

        // Staging slot is created exclusively inside a sibling private temp dir with an absolute path.
        let nested = dir.join("-out/vis.mp4");
        ensure_parent(&nested).unwrap();
        let (tmp_dir, tmp_file) = create_temp_video_slot(&nested).unwrap();
        assert!(tmp_dir.is_dir() && tmp_file.is_absolute(), "{tmp_dir:?} / {tmp_file:?}");
        assert!(!tmp_file.to_string_lossy().starts_with('-'), "{tmp_file:?}");
        remove_temp_slot_best_effort(&tmp_dir, &tmp_file);
        assert!(!tmp_dir.exists());

        // Frame rates outside 0.1..=240 are preserved without clamping.
        let mut slow = VideoWriter::new(dir.join("slow.mp4"), PathBuf::from("ffmpeg"), 30.0 / 600.0);
        assert!((slow.fps - 0.05).abs() < 1e-9);
        assert_eq!(format_fps(slow.fps), "0.050000");
        slow.set_fps(480.0).unwrap();
        assert!((slow.fps - 480.0).abs() < 1e-9);
    }
}

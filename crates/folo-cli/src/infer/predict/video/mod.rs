//! Video file (`.mp4`/`.mkv`/`.mov`/`.webm`/`.avi`/`.m4v`) and `rtsp(s)://` / HTTP video decoding via `ffmpeg`.

mod proc;

use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use folo_api::json;
use folo_data::Image;

use crate::bench::{not_found_err, rt_err};
use crate::output::{CliError, record_path};

use super::mjpeg::{extract_url_secrets, redact_url, redact_urls_in_text};
use super::stream::{FrameSource, RawFrame, RawFrameData};

use proc::run_command_with_cancel;
pub(super) use proc::{CancelSlot, ChildProcessGuard, isolate_subprocess};

/// Supported video container file extensions for direct `folo predict` inputs.
pub(super) const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "webm", "avi", "m4v"];
const DEFAULT_FPS: f64 = 30.0;
const PROBE_TIMEOUT_ENV: &str = "FOLO_STREAM_TIMEOUT_MS";
const DEFAULT_PROBE_TIMEOUT_MS: u64 = 15_000;
const MAX_VIDEO_FRAME_BYTES_ENV: &str = "FOLO_VIDEO_MAX_FRAME_BYTES";
/// Default decoded RGB24 frame-size cap (64 MiB — fits 4K/5K/6K frames while rejecting pathological probes).
const DEFAULT_MAX_VIDEO_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Returns true when `path` has a recognized video container extension (case-insensitive).
pub(super) fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| VIDEO_EXTENSIONS.iter().any(|&v| ext.eq_ignore_ascii_case(v)))
}

/// Returns true when `scheme` is `rtsp` or `rtsps` (case-insensitive).
pub(super) fn is_rtsp_scheme(scheme: &str) -> bool {
    scheme.eq_ignore_ascii_case("rtsp") || scheme.eq_ignore_ascii_case("rtsps")
}

/// Returns the configured `ffmpeg` binary path (`--ffmpeg` / `FOLO_FFMPEG`), defaulting to `"ffmpeg"` on `PATH`.
pub(super) fn resolve_ffmpeg_bin(explicit: Option<&Path>) -> PathBuf {
    explicit.map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("ffmpeg"))
}

/// Derives candidate `ffprobe` paths next to an explicit `ffmpeg` path (or `"ffprobe"` on `PATH`).
pub(super) fn resolve_ffprobe_candidates(ffmpeg_bin: &Path) -> Vec<PathBuf> {
    let Some(parent) = ffmpeg_bin.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return vec![PathBuf::from("ffprobe")];
    };
    let mut out = Vec::new();
    if let Some(name) = ffmpeg_bin.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_ascii_lowercase();
        if let Some(idx) = lower.rfind("ffmpeg") {
            let replaced = format!("{}ffprobe{}", &name[..idx], &name[idx + "ffmpeg".len()..]);
            out.push(parent.join(replaced));
        }
    }
    if let Some(ext) = ffmpeg_bin.extension().and_then(|e| e.to_str()) {
        let candidate = parent.join(format!("ffprobe.{ext}"));
        if !out.contains(&candidate) {
            out.push(candidate);
        }
    }
    for fallback in
        if cfg!(windows) { &["ffprobe.exe", "ffprobe.cmd", "ffprobe"][..] } else { &["ffprobe"][..] }
    {
        let p = parent.join(fallback);
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Actionable `ffmpeg_not_found` (exit 3) error when `ffmpeg` is missing.
pub(super) fn ffmpeg_not_found_err(ffmpeg_bin: &Path) -> CliError {
    not_found_err(
        "ffmpeg_not_found",
        format!("ffmpeg binary `{}` was not found", json::path(ffmpeg_bin)),
    )
    .hint(
        "install ffmpeg (https://ffmpeg.org) and ensure it is on PATH, or pass `--ffmpeg <PATH>` / set `FOLO_FFMPEG`",
    )
}

/// On Windows, spawning a missing `.cmd`/`.bat` launches `cmd.exe` (exit 1) instead of `ErrorKind::NotFound`.
/// Scoping the pre-check to batch extensions preserves valid extensionless Windows paths like `C:\bin\ffmpeg`.
fn is_missing_windows_batch(path: &Path) -> bool {
    cfg!(windows)
        && path.parent().is_some_and(|p| !p.as_os_str().is_empty())
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"))
        && !path.is_file()
}

/// Checks that `ffmpeg` exists and is runnable before starting video decode or `--save-video` encoding.
pub(super) fn probe_ffmpeg(ffmpeg_bin: &Path) -> Result<(), CliError> {
    if is_missing_windows_batch(ffmpeg_bin) {
        return Err(ffmpeg_not_found_err(ffmpeg_bin));
    }
    let mut cmd = Command::new(ffmpeg_bin);
    isolate_subprocess(&mut cmd);
    let out = cmd
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-version"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                ffmpeg_not_found_err(ffmpeg_bin)
            } else {
                rt_err("stream_error", format!("could not run ffmpeg `{}`: {e}", json::path(ffmpeg_bin)))
            }
        })?;
    if !out.status.success() {
        let detail = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let suffix = if detail.is_empty() { String::new() } else { format!(": {detail}") };
        return Err(rt_err(
            "stream_error",
            format!(
                "ffmpeg `{}` failed `-version` check with {}{suffix}",
                json::path(ffmpeg_bin),
                out.status
            ),
        )
        .hint("verify that `--ffmpeg` / `FOLO_FFMPEG` points to a working ffmpeg executable"));
    }
    Ok(())
}

/// Video stream geometry and frame rate probed from `ffprobe` or `ffmpeg -i` (in display/auto-rotated orientation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct VideoProbe {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) fps: f64,
}

fn parse_fps_str(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num: f64 = num_s.trim().parse().ok()?;
        let den: f64 = den_s.trim().parse().ok()?;
        if num > 0.0 && den > 0.0 {
            let fps = num / den;
            if fps.is_finite() && (0.05..=1000.0).contains(&fps) {
                return Some(fps);
            }
        }
        return None;
    }
    let fps: f64 = trimmed.parse().ok()?;
    (fps.is_finite() && (0.05..=1000.0).contains(&fps)).then_some(fps)
}

/// Returns true when a `displaymatrix` / `rotate` tag angle is a ±90° or ±270° quarter turn that FFmpeg's
/// default `-autorotate` transposes to `(height, width)`.
fn is_quarter_turn(deg: f64) -> bool {
    if !deg.is_finite() {
        return false;
    }
    let norm = deg.abs() % 360.0;
    (norm - 90.0).abs() < 1.0 || (norm - 270.0).abs() < 1.0
}

fn parse_rotation_value(v: &serde_json::Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|n| n as f64))
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

fn stream_is_rotated_quarter_turn(st: &serde_json::Value) -> bool {
    if let Some(side_data) = st.get("side_data_list").and_then(|v| v.as_array()) {
        for item in side_data {
            if let Some(deg) = item.get("rotation").and_then(parse_rotation_value) {
                return is_quarter_turn(deg);
            }
        }
    }
    if let Some(deg) = st.get("tags").and_then(|t| t.get("rotate")).and_then(parse_rotation_value) {
        return is_quarter_turn(deg);
    }
    false
}

/// Parses `ffprobe -of json -show_entries stream=width,height,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation`.
pub(super) fn parse_ffprobe_json(raw: &str) -> Option<VideoProbe> {
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    let streams = val.get("streams")?.as_array()?;
    for st in streams {
        let w = st.get("width").and_then(|v| v.as_u64()).and_then(|v| u32::try_from(v).ok());
        let h = st.get("height").and_then(|v| v.as_u64()).and_then(|v| u32::try_from(v).ok());
        let (Some(mut width), Some(mut height)) = (w, h) else { continue };
        if width == 0 || height == 0 {
            continue;
        }
        if stream_is_rotated_quarter_turn(st) {
            std::mem::swap(&mut width, &mut height);
        }
        let fps = st
            .get("avg_frame_rate")
            .and_then(|v| v.as_str())
            .and_then(parse_fps_str)
            .or_else(|| st.get("r_frame_rate").and_then(|v| v.as_str()).and_then(parse_fps_str))
            .unwrap_or(DEFAULT_FPS);
        return Some(VideoProbe { width, height, fps });
    }
    None
}

fn parse_stderr_stream_line(line: &str) -> Option<(u32, u32, f64)> {
    let after = line.split_once("Video:").map_or(line, |(_, r)| r);
    let mut dims = None;
    let mut fps = None;
    for token in after.split(',') {
        let t = token.trim();
        if dims.is_none() {
            let first = t.split_whitespace().next().unwrap_or("");
            if let Some((ws, hs)) = first.split_once('x')
                && let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>())
                && w > 0
                && h > 0
            {
                dims = Some((w, h));
            }
        }
        if fps.is_none() {
            let mut parts = t.split_whitespace();
            if let (Some(num), Some(unit)) = (parts.next(), parts.next())
                && (unit == "fps" || unit == "tbr")
            {
                fps = parse_fps_str(num);
            }
        }
    }
    dims.map(|(w, h)| (w, h, fps.unwrap_or(DEFAULT_FPS)))
}

fn parse_stderr_rotation_line(line: &str) -> Option<f64> {
    let trimmed = line.trim();
    if let Some(idx) = trimmed.find("rotation of ") {
        let rest = &trimmed[idx + "rotation of ".len()..];
        let num = rest.split_whitespace().next()?;
        return num.parse::<f64>().ok();
    }
    if let Some((k, v)) = trimmed.split_once(':')
        && k.trim().eq_ignore_ascii_case("rotate")
    {
        return v.trim().parse::<f64>().ok();
    }
    None
}

/// Fallback parser extracting `(width, height, fps)` (accounting for display rotation and skipping attached-pic
/// thumbnails) from `ffmpeg -i <input>` stderr output.
pub(super) fn parse_ffmpeg_stderr_probe(stderr: &str) -> Option<VideoProbe> {
    let lines: Vec<&str> = stderr.lines().collect();
    let mut fallback: Option<VideoProbe> = None;
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if trimmed.starts_with("Stream #") && trimmed.contains("Video:") {
            let is_attached = trimmed.to_ascii_lowercase().contains("(attached pic)");
            if let Some((mut width, mut height, fps)) = parse_stderr_stream_line(trimmed) {
                let mut rotated = false;
                let mut j = i + 1;
                while j < lines.len() {
                    let next = lines[j].trim_start();
                    if next.starts_with("Stream #")
                        || next.starts_with("Output #")
                        || next.starts_with("Input #")
                    {
                        break;
                    }
                    if let Some(deg) = parse_stderr_rotation_line(next) {
                        rotated = is_quarter_turn(deg);
                    }
                    j += 1;
                }
                if rotated {
                    std::mem::swap(&mut width, &mut height);
                }
                let probe = VideoProbe { width, height, fps };
                if !is_attached {
                    return Some(probe);
                }
                if fallback.is_none() {
                    fallback = Some(probe);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    fallback
}

/// Redacts raw URLs, embedded credentials, multi-line redirect URLs, and standalone echoed secret fragments
/// from `ffmpeg`/`ffprobe` stderr before returning them to JSON or human output.
pub(super) fn sanitize_ffmpeg_stderr(stderr: &str, raw_input: Option<&str>, safe_label: &str) -> String {
    let mut cleaned = match raw_input {
        Some(raw) if !raw.is_empty() => stderr.replace(raw, safe_label),
        _ => stderr.to_string(),
    };
    cleaned = redact_urls_in_text(&cleaned);
    if let Some(raw) = raw_input {
        for secret in extract_url_secrets(raw) {
            if secret.len() >= 3 {
                cleaned = cleaned.replace(&secret, "***");
            }
        }
    }
    cleaned
}

fn probe_timeout() -> Duration {
    let ms = std::env::var(PROBE_TIMEOUT_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PROBE_TIMEOUT_MS);
    Duration::from_millis(ms)
}

fn max_video_frame_bytes() -> usize {
    std::env::var(MAX_VIDEO_FRAME_BYTES_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MAX_VIDEO_FRAME_BYTES)
}

/// Resolves an existing file or folder through the filesystem (`canonicalize`, stripping Windows `\\?\`
/// verbatim prefixes so `ffmpeg` accepts the path cleanly) so symlink + `..` components resolve identically
/// to the OS instead of lexically opening a different file.
pub(super) fn resolve_existing_path(path: &Path) -> PathBuf {
    let Ok(canon) = std::fs::canonicalize(path) else {
        return folo_data::paths::normalize(path);
    };
    #[cfg(windows)]
    {
        if let Some(s) = canon.to_str() {
            if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
                return PathBuf::from(format!(r"\\{unc}"));
            }
            if let Some(rest) = s.strip_prefix(r"\\?\")
                && rest.as_bytes().get(1) == Some(&b':')
            {
                return PathBuf::from(rest);
            }
        }
    }
    canon
}

fn probe_video(
    ffmpeg_bin: &Path,
    input_arg: &std::ffi::OsStr,
    raw_url: Option<&str>,
    safe_label: &str,
    is_rtsp: bool,
    is_local_file: bool,
    cancel_slot: Option<CancelSlot>,
) -> Result<VideoProbe, CliError> {
    let timeout = probe_timeout();
    let rw_us = timeout.as_micros().min(i64::MAX as u128).to_string();
    let mut last_err = String::new();
    let mut ran_ffprobe = false;

    for ffprobe in resolve_ffprobe_candidates(ffmpeg_bin) {
        // On Windows, spawning a nonexistent `.cmd`/`.bat` runs `cmd.exe` (exit 1) instead of `NotFound`;
        // skip sibling candidates that do not exist on disk before spawning.
        if ffprobe.parent().is_some_and(|p| !p.as_os_str().is_empty()) && !ffprobe.is_file() {
            continue;
        }
        let mut cmd = Command::new(&ffprobe);
        cmd.args(["-v", "error", "-select_streams", "V:0"]);
        if is_local_file {
            cmd.args(["-protocol_whitelist", "file"]);
        } else if is_rtsp {
            cmd.args(["-rtsp_transport", "tcp"]);
        } else {
            cmd.args(["-rw_timeout", &rw_us]);
        }
        cmd.args([
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
            "-i",
        ])
        .arg(input_arg);
        match run_command_with_cancel(cmd, cancel_slot.clone(), timeout) {
            Ok((status, stdout, stderr)) => {
                ran_ffprobe = true;
                if status.success()
                    && let Ok(text) = std::str::from_utf8(&stdout)
                    && let Some(probe) = parse_ffprobe_json(text)
                {
                    return Ok(probe);
                }
                if !stderr.is_empty() {
                    last_err = sanitize_ffmpeg_stderr(&stderr, raw_url, safe_label);
                }
                // If `ffprobe` genuinely ran and reported a stream error, avoid doubling latency on remote URLs.
                if !status.success() && !last_err.is_empty() {
                    return Err(rt_err(
                        "stream_error",
                        format!("could not probe video {safe_label}: {last_err}"),
                    )
                    .hint("verify that the file or URL contains a valid video stream readable by ffmpeg"));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) if e.kind() == ErrorKind::Interrupted => {
                return Err(rt_err("interrupted", "video probe interrupted"));
            }
            Err(e) if e.kind() == ErrorKind::TimedOut => {
                return Err(rt_err(
                    "stream_error",
                    format!("video probe timed out for {safe_label} after {} ms", timeout.as_millis()),
                )
                .hint("check network reachability or increase `FOLO_STREAM_TIMEOUT_MS`"));
            }
            Err(e) => {
                last_err = e.to_string();
            }
        }
    }

    if ran_ffprobe && !last_err.is_empty() {
        return Err(rt_err("stream_error", format!("could not probe video {safe_label}: {last_err}"))
            .hint("verify that the file or URL contains a valid video stream readable by ffmpeg"));
    }

    // Fallback: inspect `ffmpeg -i <input>` stderr when `ffprobe` is not installed alongside `ffmpeg`.
    if is_missing_windows_batch(ffmpeg_bin) {
        return Err(ffmpeg_not_found_err(ffmpeg_bin));
    }
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-hide_banner", "-nostdin"]);
    if is_local_file {
        cmd.args(["-protocol_whitelist", "file"]);
    } else if is_rtsp {
        cmd.args(["-rtsp_transport", "tcp"]);
    } else {
        cmd.args(["-rw_timeout", &rw_us]);
    }
    cmd.arg("-i").arg(input_arg);
    match run_command_with_cancel(cmd, cancel_slot, timeout) {
        Ok((_, _, stderr)) => {
            if let Some(probe) = parse_ffmpeg_stderr_probe(&stderr) {
                return Ok(probe);
            }
            let detail = sanitize_ffmpeg_stderr(&stderr, raw_url, safe_label);
            let msg = if !detail.is_empty() {
                detail
            } else if !last_err.is_empty() {
                last_err
            } else {
                "no readable video stream found".into()
            };
            Err(rt_err("stream_error", format!("could not probe video {safe_label}: {msg}"))
                .hint("verify that the file or URL contains a valid video stream readable by ffmpeg"))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Err(ffmpeg_not_found_err(ffmpeg_bin)),
        Err(e) if e.kind() == ErrorKind::Interrupted => Err(rt_err("interrupted", "video probe interrupted")),
        Err(e) if e.kind() == ErrorKind::TimedOut => Err(rt_err(
            "stream_error",
            format!("video probe timed out for {safe_label} after {} ms", timeout.as_millis()),
        )
        .hint("check network reachability or increase `FOLO_STREAM_TIMEOUT_MS`")),
        Err(e) => Err(rt_err(
            "stream_error",
            format!("could not probe video {safe_label} with `{}`: {e}", json::path(ffmpeg_bin)),
        )),
    }
}

/// Streaming video decoder backed by an `ffmpeg` subprocess piping tightly packed RGB24 frames on stdout.
pub(super) struct FfmpegVideoSource {
    safe_label: String,
    raw_url: Option<String>,
    width: u32,
    height: u32,
    fps: f64,
    is_live: bool,
    frame_bytes: usize,
    scratch: Vec<u8>,
    stdout: Option<ChildStdout>,
    guard: ChildProcessGuard,
    source_frame: usize,
    started: Instant,
    finished: bool,
}

impl FfmpegVideoSource {
    pub(super) fn open_file(
        path: &Path,
        ffmpeg_bin: &Path,
        cancel_slot: Option<CancelSlot>,
    ) -> Result<Self, CliError> {
        if !path.exists() {
            return Err(not_found_err(
                "path_not_found",
                format!("video file not found: {}", json::path(path)),
            ));
        }
        if path.is_dir() {
            return Err(rt_err(
                "stream_error",
                format!("{} is a directory, not a video file", json::path(path)),
            ));
        }
        let resolved = resolve_existing_path(path);
        let safe_label = record_path(path);
        Self::open_inner(resolved.as_os_str(), None, safe_label, ffmpeg_bin, false, false, true, cancel_slot)
    }

    pub(super) fn open_url(
        url: &str,
        ffmpeg_bin: &Path,
        is_rtsp: bool,
        cancel_slot: Option<CancelSlot>,
    ) -> Result<Self, CliError> {
        let safe_label = redact_url(url);
        Self::open_inner(
            std::ffi::OsStr::new(url),
            Some(url.to_string()),
            safe_label,
            ffmpeg_bin,
            is_rtsp,
            true,
            false,
            cancel_slot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_inner(
        input_arg: &std::ffi::OsStr,
        raw_url: Option<String>,
        safe_label: String,
        ffmpeg_bin: &Path,
        is_rtsp: bool,
        is_live: bool,
        is_local_file: bool,
        cancel_slot: Option<CancelSlot>,
    ) -> Result<Self, CliError> {
        let probe = probe_video(
            ffmpeg_bin,
            input_arg,
            raw_url.as_deref(),
            &safe_label,
            is_rtsp,
            is_local_file,
            cancel_slot.clone(),
        )?;
        let max_bytes = max_video_frame_bytes();
        let frame_bytes = (probe.width as usize)
            .checked_mul(probe.height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                rt_err(
                    "payload_too_large",
                    format!(
                        "video {safe_label} dimensions {}x{} overflow RGB24 frame size limit ({max_bytes} bytes)",
                        probe.width, probe.height
                    ),
                )
            })?;
        if frame_bytes > max_bytes {
            return Err(rt_err(
                "payload_too_large",
                format!(
                    "video {safe_label} frame ({}x{}, {frame_bytes} bytes) exceeds the {max_bytes} byte limit",
                    probe.width, probe.height
                ),
            )
            .hint("set `FOLO_VIDEO_MAX_FRAME_BYTES` to raise the decoded RGB24 frame size limit"));
        }

        if is_missing_windows_batch(ffmpeg_bin) {
            return Err(ffmpeg_not_found_err(ffmpeg_bin));
        }
        let mut cmd = Command::new(ffmpeg_bin);
        isolate_subprocess(&mut cmd);
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if is_local_file {
            cmd.args(["-protocol_whitelist", "file"]);
        } else if is_rtsp {
            cmd.args(["-rtsp_transport", "tcp"]);
        } else {
            let rw_us = probe_timeout().as_micros().min(i64::MAX as u128).to_string();
            cmd.args(["-rw_timeout", &rw_us]);
        }
        cmd.arg("-i")
            .arg(input_arg)
            .args(["-map", "0:V:0", "-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let spawn_res = match &cancel_slot {
            Some(slot) => slot.spawn(&mut cmd),
            None => cmd.spawn(),
        };
        let mut child = spawn_res.map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                ffmpeg_not_found_err(ffmpeg_bin)
            } else if e.kind() == ErrorKind::Interrupted {
                rt_err("interrupted", "video process cancelled")
            } else {
                rt_err(
                    "stream_error",
                    format!("could not start ffmpeg `{}` for {safe_label}: {e}", json::path(ffmpeg_bin)),
                )
            }
        })?;
        let stdout = child.stdout.take();
        let guard = match cancel_slot {
            Some(slot) => ChildProcessGuard::from_registered(child, slot),
            None => ChildProcessGuard::from_untracked(child),
        };

        Ok(Self {
            safe_label,
            raw_url,
            width: probe.width,
            height: probe.height,
            fps: probe.fps,
            is_live,
            frame_bytes,
            scratch: Vec::new(),
            stdout,
            guard,
            source_frame: 0,
            started: Instant::now(),
            finished: false,
        })
    }

    fn finish_eof(&mut self) -> Result<Option<RawFrame>, CliError> {
        self.finished = true;
        drop(self.stdout.take());
        let (status, stderr) = self.guard.wait_and_collect().map_err(|e| {
            if e.kind() == ErrorKind::Interrupted {
                rt_err("interrupted", "video process cancelled")
            } else {
                rt_err("stream_error", format!("waiting for ffmpeg on {}: {e}", self.safe_label))
            }
        })?;
        if status.success() {
            return Ok(None);
        }
        let detail = sanitize_ffmpeg_stderr(&stderr, self.raw_url.as_deref(), &self.safe_label);
        let suffix = if detail.is_empty() { String::new() } else { format!(": {detail}") };
        Err(rt_err(
            "stream_error",
            format!("ffmpeg exited with {status} while decoding {}{suffix}", self.safe_label),
        ))
    }
}

impl FrameSource for FfmpegVideoSource {
    fn source_fps(&self) -> Option<f64> {
        Some(self.fps)
    }

    fn next_frame(&mut self, skip: bool) -> Result<Option<RawFrame>, CliError> {
        if self.finished {
            return Ok(None);
        }
        let Some(ref mut stdout) = self.stdout else {
            return Ok(None);
        };
        let mut buf = if skip {
            if self.scratch.len() != self.frame_bytes {
                self.scratch.resize(self.frame_bytes, 0);
            }
            std::mem::take(&mut self.scratch)
        } else {
            vec![0u8; self.frame_bytes]
        };

        let mut read_total = 0usize;
        while read_total < self.frame_bytes {
            match stdout.read(&mut buf[read_total..]) {
                Ok(0) => break,
                Ok(n) => read_total += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.finished = true;
                    drop(self.stdout.take());
                    self.guard.kill_and_reap();
                    return Err(rt_err(
                        "stream_error",
                        format!("reading video frame {} from {}: {e}", self.source_frame, self.safe_label),
                    ));
                }
            }
        }
        if read_total == 0 {
            if skip {
                self.scratch = buf;
            }
            return self.finish_eof();
        }
        if read_total < self.frame_bytes {
            self.finished = true;
            drop(self.stdout.take());
            let stderr_note = match self.guard.wait_and_collect() {
                Ok((_, stderr)) if !stderr.is_empty() => {
                    format!(
                        ": {}",
                        sanitize_ffmpeg_stderr(&stderr, self.raw_url.as_deref(), &self.safe_label)
                    )
                }
                _ => String::new(),
            };
            return Err(rt_err(
                "stream_error",
                format!(
                    "truncated video frame {} from {}: got {read_total} of {} bytes before EOF{stderr_note}",
                    self.source_frame, self.safe_label, self.frame_bytes
                ),
            ));
        }

        let idx = self.source_frame;
        self.source_frame += 1;
        let timestamp_ms = if self.is_live {
            self.started.elapsed().as_secs_f64() * 1e3
        } else {
            (idx as f64 / self.fps) * 1e3
        };
        let data = if skip {
            self.scratch = buf;
            RawFrameData::Skipped
        } else {
            RawFrameData::Image(Image { width: self.width, height: self.height, data: buf })
        };
        Ok(Some(RawFrame {
            data,
            source_frame: idx,
            timestamp_ms,
            source: self.safe_label.clone(),
            reset: false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_extensions_and_rtsp_schemes_are_detected_case_insensitively() {
        for p in ["clip.mp4", "a/b/CLIP.MKV", "cam.Mov", "demo.webm", "old.AVI", "phone.m4v"] {
            assert!(is_video_path(Path::new(p)), "{p}");
        }
        for p in ["img.jpg", "img.png", "no_ext", "notes.txt", "data.mp4.bak"] {
            assert!(!is_video_path(Path::new(p)), "{p}");
        }
        assert!(is_rtsp_scheme("rtsp") && is_rtsp_scheme("RTSPS") && !is_rtsp_scheme("http"));
    }

    #[test]
    fn ffprobe_json_and_ffmpeg_stderr_parsers_handle_fps_rotation_and_cover_art() {
        let json = r#"{"streams":[{"width":1920,"height":1080,"avg_frame_rate":"30000/1001","r_frame_rate":"30/1"}]}"#;
        let p = parse_ffprobe_json(json).unwrap();
        assert_eq!((p.width, p.height), (1920, 1080));
        assert!((p.fps - 29.97002997).abs() < 1e-4, "{}", p.fps);

        // Portrait smartphone video with displaymatrix -90 rotation swaps coded dimensions to display orientation.
        let rot_side = r#"{"streams":[{"width":1920,"height":1080,"avg_frame_rate":"0/0","r_frame_rate":"25/1","side_data_list":[{"rotation":-90}]}]}"#;
        assert_eq!(parse_ffprobe_json(rot_side), Some(VideoProbe { width: 1080, height: 1920, fps: 25.0 }));

        let rot_tag =
            r#"{"streams":[{"width":1280,"height":720,"avg_frame_rate":"30/1","tags":{"rotate":"270"}}]}"#;
        assert_eq!(parse_ffprobe_json(rot_tag), Some(VideoProbe { width: 720, height: 1280, fps: 30.0 }));

        // 180-degree rotation keeps coded dimensions unchanged.
        let rot_180 = r#"{"streams":[{"width":1280,"height":720,"avg_frame_rate":"30/1","side_data_list":[{"rotation":180}]}]}"#;
        assert_eq!(parse_ffprobe_json(rot_180), Some(VideoProbe { width: 1280, height: 720, fps: 30.0 }));

        // `ffmpeg -i` fallback ignores metadata lines & attached-pic cover art and applies displaymatrix rotation.
        let stderr = "\
Input #0, mov,mp4, from 'phone.mov':
  Metadata:
    title           : Home Video: 4x3 tape
  Stream #0:0[0x1]: Video: mjpeg, yuvj444p, 300x300 [SAR 1:1 DAR 1:1], 90k tbr (attached pic)
  Stream #0:1[0x2]: Video: h264 (High), yuv420p(tv), 1920x1080 [SAR 1:1 DAR 16:9], 29.97 fps (default), 29.97 tbr
    Side data:
      displaymatrix: rotation of -90.00 degrees
";
        let p3 = parse_ffmpeg_stderr_probe(stderr).unwrap();
        assert_eq!((p3.width, p3.height), (1080, 1920));
        assert!((p3.fps - 29.97).abs() < 1e-4);
    }

    #[test]
    fn resolve_ffprobe_candidates_derives_sibling_scripts_and_binaries() {
        let cands = resolve_ffprobe_candidates(Path::new("/opt/bin/fake_ffmpeg.sh"));
        assert!(cands.iter().any(|p| p == Path::new("/opt/bin/fake_ffprobe.sh")));
        assert!(cands.iter().any(|p| p == Path::new("/opt/bin/ffprobe.sh")));
        let bare = resolve_ffprobe_candidates(Path::new("ffmpeg"));
        assert_eq!(bare, vec![PathBuf::from("ffprobe")]);
    }

    #[test]
    fn sanitize_ffmpeg_stderr_redacts_full_multiline_and_standalone_secrets() {
        let raw = "rtsp://admin:topsecret@10.0.0.5:554/stream?token=tok123";
        let safe = redact_url(raw);
        let msg = format!(
            "Server returned 401 for {raw}\nhttps://u2:otherpw@cdn.example/seg.ts?api_key=k999: Connection refused\nauthentication failed: password=topsecret token=tok123\ndetail topsecret"
        );
        let cleaned = sanitize_ffmpeg_stderr(&msg, Some(raw), &safe);
        for secret in ["topsecret", "tok123", "otherpw", "k999"] {
            assert!(!cleaned.contains(secret), "leaked `{secret}` in: {cleaned}");
        }
        assert!(cleaned.contains("rtsp://***@10.0.0.5:554/stream?token=***"), "{cleaned}");
        assert!(cleaned.contains("https://***@cdn.example/seg.ts?api_key=***"), "{cleaned}");
    }

    #[cfg(unix)]
    #[test]
    fn resolve_existing_path_follows_symlinks_before_parent_traversal() {
        let dir = folo_test_support::TestDir::new("predict-video-symlink-parent");
        let media = dir.join("media");
        let session = media.join("session");
        std::fs::create_dir_all(&session).unwrap();
        let real_clip = media.join("clip.mp4");
        let decoy_clip = dir.join("clip.mp4");
        std::fs::write(&real_clip, b"real").unwrap();
        std::fs::write(&decoy_clip, b"decoy").unwrap();
        let link = dir.join("link");
        std::os::unix::fs::symlink(&session, &link).unwrap();
        // `link/../clip.mp4` resolves through `link -> media/session` to `media/clip.mp4`, not `dir/clip.mp4`.
        let resolved = resolve_existing_path(&link.join("../clip.mp4"));
        assert_eq!(resolved, std::fs::canonicalize(&real_clip).unwrap());
    }
}

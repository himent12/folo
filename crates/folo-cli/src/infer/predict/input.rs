//! What each `folo predict` source is: an image or folder, a glob pattern, an image URL, a video file, a webcam
//! number, or a stream URL.

use std::path::{Path, PathBuf};

use folo_api::json;

use super::mjpeg::{self, HttpConnect, MjpegSource};
use super::stream::{StreamOpenFn, StreamOpener};
use super::video::{self, FfmpegVideoSource};
use crate::bench::{io_err, not_found_err, usage_err};
use crate::cli::PredictArgs;
use crate::output::{CliError, record_path};

/// Larger numbers are taken as the name of a missing file or folder, such as a date.
const MAX_WEBCAM: u32 = 255;

pub(super) enum StreamTarget {
    Http(String),
    Rtsp(String),
    VideoFile(PathBuf),
    Webcam(u32),
}

pub(super) enum PredictInput {
    Images,
    StdinRgb24 { width: u32, height: u32, reset_tags: bool },
    Streams(Vec<StreamTarget>),
}

impl StreamTarget {
    pub(super) fn raw_url(&self) -> Option<&str> {
        match self {
            Self::VideoFile(_) | Self::Webcam(_) => None,
            Self::Http(u) | Self::Rtsp(u) => Some(u.as_str()),
        }
    }

    /// Frames arrive in real time, so their timestamps come from the clock.
    pub(super) fn is_live(&self) -> bool {
        !matches!(self, Self::VideoFile(_))
    }

    /// An `http(s)://` stream can turn out to be MJPEG, which needs no `ffmpeg`.
    pub(super) fn always_needs_ffmpeg(&self) -> bool {
        !matches!(self, Self::Http(_))
    }

    pub(super) fn check_path(&self) -> Result<(), CliError> {
        if let Self::VideoFile(path) = self
            && !path.exists()
        {
            return Err(not_found_err(
                "path_not_found",
                format!("video file not found: {}", json::path(path)),
            ));
        }
        Ok(())
    }

    pub(super) fn label(&self) -> String {
        match self {
            Self::VideoFile(path) => record_path(path),
            Self::Http(url) | Self::Rtsp(url) => mjpeg::redact_url(url),
            Self::Webcam(index) => format!("webcam:{index}"),
        }
    }

    pub(super) fn opener(self, ffmpeg: &Path) -> StreamOpener {
        let label = self.label();
        let bin = ffmpeg.to_owned();
        let open: StreamOpenFn = Box::new(move |cancel| {
            if let Self::Http(url) = &self
                && let HttpConnect::Mjpeg(source) = MjpegSource::connect_http(url)?
            {
                return Ok(source);
            }
            Ok(Box::new(FfmpegVideoSource::open(self, &bin, cancel)?))
        });
        (label, open)
    }
}

fn url_scheme(s: &str) -> Option<&str> {
    let idx = s.find("://")?;
    let scheme = &s[..idx];
    if !scheme.is_empty()
        && scheme.as_bytes()[0].is_ascii_alphabetic()
        && scheme.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        Some(scheme)
    } else {
        None
    }
}

fn is_http(scheme: &str) -> bool {
    scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
}

/// The URL behind a source such as `https://host/photo.jpg`, which is downloaded like a file. Other HTTP sources
/// are streams.
pub(super) fn image_url(source: &Path) -> Option<&str> {
    let url = source.to_str()?;
    (url_scheme(url).is_some_and(is_http) && mjpeg::url_image_name(url).is_some()).then_some(url)
}

/// How records and messages name an input image, without the secrets a URL can hold.
pub(super) fn image_record_path(source: &Path) -> String {
    image_url(source).map_or_else(|| record_path(source), mjpeg::redact_image_url)
}

fn webcam_index(source: &str) -> Option<u32> {
    let digits = !source.is_empty() && source.bytes().all(|b| b.is_ascii_digit());
    source.parse().ok().filter(|&n| digits && n <= MAX_WEBCAM && !Path::new(source).exists())
}

/// Replaces each glob pattern by the images and videos it matches, in name order. A source that exists under its
/// literal name is no pattern, so `shot[1].png` still works.
pub(super) fn expand_globs(sources: Vec<PathBuf>) -> Result<Vec<PathBuf>, CliError> {
    let mut out = Vec::with_capacity(sources.len());
    for source in sources {
        match source.to_str() {
            Some(pattern)
                if pattern.contains(['*', '?', '[']) && url_scheme(pattern).is_none() && !source.exists() =>
            {
                out.extend(glob_files(pattern)?);
            }
            _ => out.push(source),
        }
    }
    Ok(out)
}

fn glob_files(pattern: &str) -> Result<Vec<PathBuf>, CliError> {
    let options = glob::MatchOptions {
        case_sensitive: !cfg!(windows),
        // As in a shell, `*` stays inside one folder and `**` crosses them.
        require_literal_separator: true,
        require_literal_leading_dot: true,
    };
    let shown = json::path(Path::new(pattern));
    let paths = glob::glob_with(pattern, options)
        .map_err(|e| usage_err(format!("`{shown}` is not a valid glob pattern: {}", e.msg)))?;
    let (mut files, mut other) = (Vec::new(), 0usize);
    for path in paths {
        let path =
            path.map_err(|e| io_err(format!("cannot read {}: {}", json::path(e.path()), e.error())))?;
        if (folo_data::is_image_path(&path) || video::is_video_path(&path)) && path.is_file() {
            files.push(path);
        } else {
            other += 1;
        }
    }
    if files.is_empty() {
        let message = if other == 0 {
            format!("nothing matches the pattern `{shown}`")
        } else {
            format!("the pattern `{shown}` matches no image or video file, only {other} other path(s)")
        };
        return Err(not_found_err("path_not_found", message)
            .hint("check the folder and the extension; `**` also searches subfolders"));
    }
    files.sort_unstable();
    files.dedup();
    Ok(files)
}

pub(super) fn classify_input(args: &PredictArgs) -> Result<PredictInput, CliError> {
    if let Some([width, height]) = args.stdin_rgb24 {
        return Ok(PredictInput::StdinRgb24 { width, height, reset_tags: args.reset_tags });
    }
    let mut streams = Vec::new();
    for raw in &args.sources {
        usage_if!(
            raw.as_os_str().is_empty() || raw.to_str().is_some_and(|s| s.trim().is_empty()),
            "prediction source must not be empty"
        );
        if image_url(raw).is_some() {
            continue;
        }
        if let Some(text) = raw.to_str()
            && let Some(scheme) = url_scheme(text)
        {
            if is_http(scheme) {
                streams.push(StreamTarget::Http(text.to_string()));
            } else if video::is_rtsp_scheme(scheme) {
                streams.push(StreamTarget::Rtsp(text.to_string()));
            } else {
                return Err(usage_err(format!("unsupported URL scheme `{scheme}://` in source"))
                    .hint("pass image paths/folders, glob patterns, video files, a webcam number, `http(s)://` or `rtsp(s)://` URLs, or `--stdin-rgb24 WxH`"));
            }
        } else if let Some(index) = raw.to_str().and_then(webcam_index) {
            streams.push(StreamTarget::Webcam(index));
        } else if !raw.is_dir() && video::is_video_path(raw) {
            streams.push(StreamTarget::VideoFile(raw.clone()));
        }
    }
    if !streams.is_empty() && streams.len() != args.sources.len() {
        return Err(usage_err(
            "cannot mix images and folders with video files, webcams or stream URLs in one `folo predict` command",
        )
        .hint("run image paths and video/live stream sources in separate `folo predict` calls"));
    }
    if !streams.is_empty() { Ok(PredictInput::Streams(streams)) } else { Ok(PredictInput::Images) }
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;
    use crate::output::ExitCode;

    #[test]
    fn url_scheme_distinguishes_urls_from_windows_paths() {
        for (raw, want) in [
            ("http://127.0.0.1:8080/mjpeg", Some("http")),
            ("HTTPS://example.com/cam", Some("HTTPS")),
            ("rtsp://cam/stream", Some("rtsp")),
            (r"C:\images\a.jpg", None),
            ("/tmp/a.jpg", None),
            ("relative/a.jpg", None),
        ] {
            assert_eq!(url_scheme(raw), want, "{raw}");
        }
    }

    #[test]
    fn image_urls_are_told_from_streams_by_their_file_name() {
        for url in ["http://h/a.jpg", "HTTPS://h/x/B.PNG?width=9&t=.mp4", "http://u:p@h:8/a%20b.webp#top"] {
            assert_eq!(image_url(Path::new(url)), Some(url));
        }
        for other in [
            "http://h/live.mjpeg",
            "http://h/.jpg",
            "http://h/a.jpg%2F",
            "http://h/cam?file=a.jpg",
            "http://h.jpg",
            "rtsp://h/a.jpg",
            "a.jpg",
        ] {
            assert_eq!(image_url(Path::new(other)), None, "{other}");
        }
        assert_eq!(
            image_record_path(Path::new("https://me:pw@h/a.jpg?token=t&w=1")),
            "https://***@h/a.jpg?token=***&w=***"
        );
    }

    #[test]
    fn only_a_small_number_that_names_no_path_is_a_webcam() {
        for (source, want) in [("0", Some(0)), ("12", Some(12)), ("255", Some(255))] {
            assert_eq!(webcam_index(source), want, "{source}");
        }
        for other in ["", "256", "20240131", "-1", "+1", "1.0", "0x1", "cam0"] {
            assert_eq!(webcam_index(other), None, "{other}");
        }
        let dir = TestDir::new("predict-webcam-name");
        let named = dir.join("0");
        std::fs::create_dir(&named).unwrap();
        assert_eq!(webcam_index(named.to_str().unwrap()), None);
    }

    #[test]
    fn globs_expand_to_sorted_media_files_and_literal_names_win() {
        let dir = TestDir::new("predict-glob");
        std::fs::create_dir_all(dir.join("sub/deep.jpg")).unwrap();
        for name in ["b.jpg", "a10.jpg", "a2.jpg", "notes.txt", "clip.mp4", "[x].png", "sub/c.jpg"] {
            std::fs::write(dir.join(name), []).unwrap();
        }
        let expand = |patterns: &[&str]| {
            let found = expand_globs(patterns.iter().map(|p| dir.join(p)).collect())?;
            Ok::<_, CliError>(
                found
                    .iter()
                    .map(|p| p.strip_prefix(dir.path()).unwrap().to_string_lossy().replace('\\', "/"))
                    .collect::<Vec<_>>(),
            )
        };
        for (patterns, want) in [
            (&["*.jpg"][..], &["a10.jpg", "a2.jpg", "b.jpg"][..]),
            (&["a?.jpg", "[bc]*"], &["a2.jpg", "b.jpg", "clip.mp4"]),
            // Folders and other files are skipped, and `**` includes the folder itself.
            (&["**/*.jpg"], &["a10.jpg", "a2.jpg", "b.jpg", "sub/c.jpg"]),
            (&["*"], &["[x].png", "a10.jpg", "a2.jpg", "b.jpg", "clip.mp4"]),
            // These are not expanded: existing names, missing plain names and URLs.
            (&["[x].png", "gone.jpg"], &["[x].png", "gone.jpg"]),
        ] {
            assert_eq!(expand(patterns).unwrap(), want, "{patterns:?}");
        }
        let url = PathBuf::from("http://h/a.jpg?x=[1]*");
        assert_eq!(expand_globs(vec![url.clone()]).unwrap(), [url]);

        for (pattern, exit, code, needle) in [
            ("*.gone", ExitCode::NotFound, "path_not_found", "nothing matches"),
            ("*.txt", ExitCode::NotFound, "path_not_found", "only 1 other path"),
            ("a***.jpg", ExitCode::Usage, "usage", "not a valid glob pattern"),
        ] {
            let e = expand(&[pattern]).unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (exit, code), "{pattern}");
            assert!(e.message.contains(needle) && e.message.contains(pattern), "{}", e.message);
        }
    }
}

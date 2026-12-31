//! `ffmpeg` capture arguments for a webcam number: `dshow` on Windows, `avfoundation` on macOS, `v4l2` elsewhere.

use std::path::Path;
use std::process::Command;

use super::proc::{CancelSlot, run_command_with_cancel};
use super::{map_ffmpeg_spawn_err, non_empty_suffix};
use crate::bench::{not_found_err, rt_err};
use crate::output::CliError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Capture {
    DirectShow,
    AvFoundation,
    Video4Linux,
}

const CAPTURE: Capture = if cfg!(windows) {
    Capture::DirectShow
} else if cfg!(target_os = "macos") {
    Capture::AvFoundation
} else {
    Capture::Video4Linux
};

impl Capture {
    /// Flags before `-i`, for the probe and the decoder.
    const fn flags(self) -> &'static [&'static str] {
        match self {
            Self::DirectShow => &["-f", "dshow"],
            // Its default of 29.97 fps is refused by most cameras.
            Self::AvFoundation => &["-f", "avfoundation", "-framerate", "30"],
            Self::Video4Linux => &["-f", "v4l2"],
        }
    }

    /// The `-i` value. `list` is only called for DirectShow, which opens cameras by name.
    fn input(self, index: u32, list: impl FnOnce() -> Result<String, CliError>) -> Result<String, CliError> {
        match self {
            Self::DirectShow => {
                let cameras = parse_directshow_cameras(&list()?);
                let found = cameras.get(index as usize).map(|_| directshow_input(&cameras, index as usize));
                found.ok_or_else(|| {
                    let names: Vec<_> =
                        cameras.iter().enumerate().map(|(i, c)| format!("{i} {}", c.name)).collect();
                    let known = if names.is_empty() {
                        "ffmpeg lists no camera".to_string()
                    } else {
                        format!("ffmpeg lists: {}", names.join(", "))
                    };
                    not_found_err("path_not_found", format!("there is no webcam {index} ({known})"))
                        .hint("connect the camera, or pass another number")
                })
            }
            // `none` keeps the microphone closed.
            Self::AvFoundation => Ok(format!("{index}:none")),
            Self::Video4Linux => Ok(format!("/dev/video{index}")),
        }
    }
}

pub(super) fn flags() -> &'static [&'static str] {
    CAPTURE.flags()
}

pub(super) fn input(
    index: u32,
    ffmpeg_bin: &Path,
    cancel: &CancelSlot,
    timeout: std::time::Duration,
) -> Result<String, CliError> {
    CAPTURE.input(index, || {
        let mut cmd = Command::new(ffmpeg_bin);
        cmd.args(["-hide_banner", "-nostdin", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]);
        // Listing always ends with an error, because `dummy` is no camera.
        match run_command_with_cancel(cmd, cancel.clone(), timeout) {
            Ok((_, _, stderr)) if stderr.contains("Unknown input format") => {
                let detail = non_empty_suffix(&stderr);
                Err(rt_err("stream_error", format!("this ffmpeg cannot read webcams{detail}"))
                    .hint("install an ffmpeg build with DirectShow (`dshow`) input"))
            }
            Ok((_, _, stderr)) => Ok(stderr),
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
                Err(rt_err("stream_error", "ffmpeg did not list the webcams in time")
                    .hint("increase `FOLO_STREAM_TIMEOUT_MS`"))
            }
            Err(e) => Err(map_ffmpeg_spawn_err(e, ffmpeg_bin, "could not list the webcams with ffmpeg")),
        }
    })
}

#[derive(Debug, PartialEq, Eq)]
struct Camera {
    name: String,
    /// Unique and free of `:`, unlike the name, but long.
    alternative: Option<String>,
}

/// Reads both listings: one line per device with `(video)` or `(audio)` since ffmpeg 5, two titled sections before.
fn parse_directshow_cameras(listing: &str) -> Vec<Camera> {
    let mut cameras: Vec<Camera> = Vec::new();
    let (mut audio_section, mut last_is_camera) = (false, false);
    for line in listing.lines() {
        // `[dshow @ 000001c5] "Name" (video)`
        let text = line.split_once("] ").map_or(line, |(_, text)| text).trim();
        if text.starts_with("DirectShow ") {
            audio_section = text.contains("audio devices") && !text.contains("video devices");
        } else if let Some(alternative) = text.strip_prefix("Alternative name ") {
            if last_is_camera && let Some(camera) = cameras.last_mut() {
                camera.alternative = Some(alternative.trim_matches('"').to_string());
            }
        } else if let Some((name, kind)) = text.strip_prefix('"').and_then(|t| t.rsplit_once('"')) {
            // Virtual cameras can be listed as `(none)`.
            last_is_camera = match kind.trim() {
                "" => !audio_section,
                kind => kind.contains("video") || kind == "(none)",
            };
            if last_is_camera {
                cameras.push(Camera { name: name.to_string(), alternative: None });
            }
        }
    }
    cameras
}

fn directshow_input(cameras: &[Camera], index: usize) -> String {
    let camera = &cameras[index];
    // Two cameras can share a name, and `:` separates the video device from an audio device.
    let ambiguous =
        camera.name.contains(':') || cameras.iter().filter(|other| other.name == camera.name).count() > 1;
    let name = camera.alternative.as_ref().filter(|_| ambiguous).unwrap_or(&camera.name);
    format!("video={name}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ExitCode;

    const NEW: &str = r#"[dshow @ 000001f0] "Front: HD" (video)
[dshow @ 000001f0]   Alternative name "@device_pnp_front"
[dshow @ 000001f0] "USB Camera" (video)
[dshow @ 000001f0]   Alternative name "@device_pnp_usb1"
[dshow @ 000001f0] "USB Camera" (video, audio)
[dshow @ 000001f0]   Alternative name "@device_pnp_usb2"
[dshow @ 000001f0] "Studio Virtual Camera" (none)
[dshow @ 000001f0]   Alternative name "@device_sw_virtual"
[dshow @ 000001f0] "Microphone" (audio)
[dshow @ 000001f0]   Alternative name "@device_cm_mic"
[in#0 @ 000001f0] Error opening input: Immediate exit requested"#;

    const OLD: &str = r#"[dshow @ 0055] DirectShow video devices (some may be both video and audio devices)
[dshow @ 0055]  "Laptop Camera"
[dshow @ 0055]     Alternative name "@device_pnp_laptop"
[dshow @ 0055] DirectShow audio devices
[dshow @ 0055]  "Microphone"
[dshow @ 0055]     Alternative name "@device_cm_mic"
dummy: Immediate exit requested"#;

    #[test]
    fn directshow_numbers_follow_the_listed_cameras() {
        let input = |listing: &str, index| Capture::DirectShow.input(index, || Ok(listing.to_string()));
        for (index, want) in [
            // A colon and a repeated name need the alternative name.
            (0, "video=@device_pnp_front"),
            (1, "video=@device_pnp_usb1"),
            (2, "video=@device_pnp_usb2"),
            (3, "video=Studio Virtual Camera"),
        ] {
            assert_eq!(input(NEW, index).unwrap(), want);
        }
        assert_eq!(input(OLD, 0).unwrap(), "video=Laptop Camera");
        for (listing, index, needle) in
            [(NEW, 4, "3 Studio Virtual Camera"), (OLD, 1, "0 Laptop Camera"), ("", 0, "lists no camera")]
        {
            let e = input(listing, index).unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::NotFound, "path_not_found"));
            assert!(e.message.contains(needle) && !e.message.contains("Microphone"), "{}", e.message);
        }
        let failed = Capture::DirectShow.input(0, || Err(rt_err("stream_error", "no list")));
        assert_eq!(failed.unwrap_err().message, "no list");
    }

    #[test]
    fn other_systems_open_a_camera_by_number_without_listing() {
        let list = || -> Result<String, CliError> { panic!("only DirectShow lists cameras") };
        assert_eq!(Capture::Video4Linux.input(2, list).unwrap(), "/dev/video2");
        assert_eq!(Capture::AvFoundation.input(1, list).unwrap(), "1:none");
        assert_eq!(Capture::Video4Linux.flags(), ["-f", "v4l2"]);
        assert_eq!(Capture::AvFoundation.flags(), ["-f", "avfoundation", "-framerate", "30"]);
        assert_eq!(Capture::DirectShow.flags(), ["-f", "dshow"]);
    }
}

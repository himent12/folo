//! Scripted fake `ffmpeg` / `ffprobe` integration tests for `folo predict` direct video file decoding,
//! `rtsp://` and HTTP video streams, `--ffmpeg` / `FOLO_FFMPEG`, `ffmpeg_not_found`, `--save-video` atomic
//! export, error cleanup, and zero orphaned subprocesses on `--max-frames` / Ctrl+C.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use folo_data::read_image;
use folo_test_support::{ChildGuard, TestDir};
use serde_json::{Value, json};

use super::common::{
    Cli, assert_contains_all, assert_files, assert_match, assert_near, assert_no_temp_files, events_of,
    http_response, run_cmd_json, s, spawn_http_once, varr, vs, vu,
};
use super::{TRACK_FLAGS, predict_cmd, tiny_run};

const PROBE_30: &str =
    r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1","r_frame_rate":"30/1"}]}"#;

#[track_caller]
fn assert_pid_dead(pid_file: &Path) {
    let pid: u32 = std::fs::read_to_string(pid_file).unwrap().trim().parse().unwrap();
    assert!(!is_pid_alive(pid), "fake ffmpeg reader pid {pid} was left orphaned");
}

pub(super) struct FakeFfmpeg {
    ffmpeg: PathBuf,
    ffmpeg_no_probe: PathBuf,
}

impl FakeFfmpeg {
    pub(super) fn predict(&self, model: &Path, sources: &[&str]) -> Command {
        let mut cmd = predict_cmd(model);
        cmd.args(sources).arg("--ffmpeg").arg(&self.ffmpeg);
        cmd
    }

    pub(super) fn video(&self, model: &Path, sources: &[&str], frames: &Path) -> Command {
        let mut cmd = self.predict(model, sources);
        cmd.env("FAKE_FFPROBE_JSON", PROBE_30).env("FAKE_FFMPEG_FRAMES", frames);
        cmd
    }

    fn cli(&self, root: &TestDir, model: &Path) -> Cli {
        Cli::at(&**root)
            .cpu()
            .with(&[model, &self.ffmpeg, &self.ffmpeg_no_probe])
            .prefix("predict --model {0}")
    }

    fn cli_video(&self, root: &TestDir, model: &Path, frames: &Path) -> Cli {
        self.cli(root, model)
            .sub("--ffmpeg {1}")
            .env("FAKE_FFPROBE_JSON", PROBE_30)
            .env("FAKE_FFMPEG_FRAMES", s(frames))
    }

    pub(super) fn create(root: &TestDir) -> Self {
        let (with_probe, without_probe) = (root.join("bin"), root.join("bin-only-ffmpeg"));
        std::fs::create_dir_all(&with_probe).unwrap();
        std::fs::create_dir_all(&without_probe).unwrap();
        let ffmpeg = write_fake_ffmpeg(&with_probe);
        write_fake_ffprobe(&with_probe);
        Self { ffmpeg, ffmpeg_no_probe: write_fake_ffmpeg(&without_probe) }
    }
}

#[cfg(windows)]
fn write_fake_ffprobe(dir: &Path) {
    let script = "@echo off\r\nif not \"%FAKE_FFPROBE_FAIL%\"==\"\" (>&2 echo %FAKE_FFPROBE_FAIL% & exit /b 1)\r\nif not \"%FAKE_FFPROBE_JSON_2%\"==\"\" (echo %* | findstr /I \"clip2.mp4\" >nul && (echo %FAKE_FFPROBE_JSON_2% & exit /b 0))\r\necho %FAKE_FFPROBE_JSON%\r\nexit /b 0\r\n";
    std::fs::write(dir.join("fake_ffprobe.cmd"), script).unwrap();
}

#[cfg(windows)]
fn write_fake_ffmpeg(dir: &Path) -> PathBuf {
    let ps1 = dir.join("fake_ffmpeg.ps1");
    std::fs::write(&ps1, r#"if ($env:FAKE_FFMPEG_LOG) { [System.IO.File]::AppendAllText($env:FAKE_FFMPEG_LOG, ($args -join ' ') + "`n") }
if ($args -contains '-version') { Write-Output 'ffmpeg version fake-6.0'; exit 0 }
$mode = if ($env:FAKE_FFMPEG_RATE_MODE) { $env:FAKE_FFMPEG_RATE_MODE } else { '-fps_mode' }
if ($env:FAKE_FFMPEG_RATE -and ($args -contains 'framecrc') -and ($args -contains $mode)) {
  Write-Output ('#tb 0: ' + $env:FAKE_FFMPEG_RATE); exit 0
}
if ($args -contains 'pipe:1') {
  if ($env:FAKE_FFMPEG_PID) { [System.IO.File]::WriteAllText($env:FAKE_FFMPEG_PID, "$PID") }
  if ($env:FAKE_FFMPEG_FRAMES -and (Test-Path $env:FAKE_FFMPEG_FRAMES)) {
    $in = [System.IO.File]::OpenRead($env:FAKE_FFMPEG_FRAMES); $out = [System.Console]::OpenStandardOutput()
    try { $in.CopyTo($out); $out.Flush() } catch {} finally { $in.Dispose() }
  }
  if ($env:FAKE_FFMPEG_HANG_AFTER -eq '1') { Start-Sleep -Seconds 30 }
  if ($env:FAKE_FFMPEG_DECODE_ERR) { [Console]::Error.WriteLine($env:FAKE_FFMPEG_DECODE_ERR) }
  exit $(if ($env:FAKE_FFMPEG_DECODE_EXIT) { [int]$env:FAKE_FFMPEG_DECODE_EXIT } else { 0 })
}
if ($args -contains 'pipe:0') {
  $outPath = $args[$args.Length - 1]; $in = [System.Console]::OpenStandardInput(); $buf = New-Object byte[] 16384; $ms = New-Object System.IO.MemoryStream
  while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) { $ms.Write($buf, 0, $n) }
  $bytes = $ms.ToArray()
  if ($env:FAKE_FFMPEG_CAPTURE) { [System.IO.File]::WriteAllBytes($env:FAKE_FFMPEG_CAPTURE, $bytes) }
  if ($env:FAKE_FFMPEG_ENCODE_EXIT) {
    [Console]::Error.WriteLine('fake encoder failed')
    if ($outPath) { [System.IO.File]::WriteAllBytes($outPath, [byte[]](1,2,3)) }
    exit ([int]$env:FAKE_FFMPEG_ENCODE_EXIT)
  }
  $hdr = [System.Text.Encoding]::ASCII.GetBytes("FAKEVID:" + $bytes.Length + ":"); $k = [Math]::Min($bytes.Length, 64)
  $fin = New-Object byte[] ($hdr.Length + $k); [Array]::Copy($hdr, 0, $fin, 0, $hdr.Length); [Array]::Copy($bytes, 0, $fin, $hdr.Length, $k)
  [System.IO.File]::WriteAllBytes($outPath, $fin); exit 0
}
[Console]::Error.WriteLine($(if ($env:FAKE_FFMPEG_PROBE_STDERR) { $env:FAKE_FFMPEG_PROBE_STDERR } else { 'Stream #0:0: Video: h264, yuv420p, 64x64, 25 fps, 25 tbr' })); exit 1
"#).unwrap();
    let cmd = dir.join("fake_ffmpeg.cmd");
    std::fs::write(&cmd, format!("@echo off\r\nfor %%A in (%*) do (if \"%%~A\"==\"-version\" (echo ffmpeg version fake-6.0 & exit /b 0))\r\npowershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\" %*\r\nexit /b %ERRORLEVEL%\r\n", ps1.display())).unwrap();
    cmd
}

#[cfg(unix)]
fn write_fake_ffprobe(dir: &Path) {
    let probe = dir.join("fake_ffprobe.sh");
    let script = "#!/bin/sh\n[ -n \"$FAKE_FFPROBE_FAIL\" ] && { printf '%s\\n' \"$FAKE_FFPROBE_FAIL\" >&2; exit 1; }\nif [ -n \"$FAKE_FFPROBE_JSON_2\" ]; then case \"$*\" in *clip2.mp4*) printf '%s\\n' \"$FAKE_FFPROBE_JSON_2\"; exit 0 ;; esac; fi\nprintf '%s\\n' \"$FAKE_FFPROBE_JSON\"\n";
    std::fs::write(&probe, script).unwrap();
    super::common::make_exec(&probe);
}

#[cfg(unix)]
fn write_fake_ffmpeg(dir: &Path) -> PathBuf {
    let bin = dir.join("fake_ffmpeg.sh");
    let script = r#"#!/bin/sh
[ -n "$FAKE_FFMPEG_LOG" ] && printf '%s\n' "$*" >> "$FAKE_FFMPEG_LOG"
v=0; po=0; pi=0; last=""
for a in "$@"; do case "$a" in -version) v=1;; pipe:1) po=1;; pipe:0) pi=1;; esac; last="$a"; done
[ "$v" = 1 ] && { echo "ffmpeg version fake-6.0"; exit 0; }
case "$*" in *" ${FAKE_FFMPEG_RATE_MODE:--fps_mode} cfr "*framecrc*)
  [ "$FAKE_FFMPEG_RATE" = never ] && exec sleep 60
  [ -n "$FAKE_FFMPEG_RATE" ] && { printf '#tb 0: %s\n' "$FAKE_FFMPEG_RATE"; exit 0; } ;;
esac
if [ "$po" = 1 ]; then
  [ -n "$FAKE_FFMPEG_PID" ] && printf '%s' "$$" > "$FAKE_FFMPEG_PID"
  [ -n "$FAKE_FFMPEG_FRAMES" ] && [ -f "$FAKE_FFMPEG_FRAMES" ] && { cat "$FAKE_FFMPEG_FRAMES" || true; }
  [ "$FAKE_FFMPEG_HANG_AFTER" = 1 ] && exec sleep 30
  [ -n "$FAKE_FFMPEG_DECODE_ERR" ] && printf '%s\n' "$FAKE_FFMPEG_DECODE_ERR" >&2
  exit "${FAKE_FFMPEG_DECODE_EXIT:-0}"
fi
if [ "$pi" = 1 ]; then
  cap="${FAKE_FFMPEG_CAPTURE:-$(dirname "$0")/enc-$$.cap}"; cat > "$cap"
  if [ -n "$FAKE_FFMPEG_ENCODE_EXIT" ]; then
    echo "fake encoder failed" >&2; printf 'bad' > "$last"
    [ -z "$FAKE_FFMPEG_CAPTURE" ] && rm -f "$cap"; exit "$FAKE_FFMPEG_ENCODE_EXIT"
  fi
  printf 'FAKEVID:%s:' "$(wc -c < "$cap" | tr -d ' ')" > "$last"; head -c 64 "$cap" >> "$last"
  [ -z "$FAKE_FFMPEG_CAPTURE" ] && rm -f "$cap"; exit 0
fi
printf '%s\n' "${FAKE_FFMPEG_PROBE_STDERR:-Stream #0:0: Video: h264, yuv420p, 64x64, 25 fps, 25 tbr}" >&2
exit 1
"#;
    std::fs::write(&bin, script).unwrap();
    super::common::make_exec(&bin);
    bin
}

fn is_pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(windows)]
    {
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .stdin(Stdio::null())
            .output()
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(&pid.to_string()))
    }
}

#[test]
fn predict_video_file_rtsp_http_video_and_save_video_export() {
    let tiny = tiny_run();
    let (best, (val_files, img0, img1)) = (&tiny.best, tiny.validation_pair());
    let root = TestDir::new("cli-predict-video");
    let fake = FakeFfmpeg::create(&root);
    let (clip, frames_bin, out_dir) =
        (root.join("sample.mp4"), root.join("frames.rgb24"), root.join("out-mp4"));
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(&clip, b"fake mp4 container").unwrap();
    std::fs::write(&frames_bin, [&img0.data[..], &img1.data[..], &img0.data[..], &img1.data[..]].concat())
        .unwrap();

    // 1. Direct `.mp4` input with `--vid-stride 2`, `--max-frames 2`, `--track`, `--save`, and `--save-video out.mp4`.
    let base = fake.cli(&root, best);
    let ff = fake.cli_video(&root, best, &frames_bin);
    let (out_video, saved_pngs, capture, log) = (
        out_dir.join("annotated.mp4"),
        out_dir.join("frames"),
        root.join("captured_mp4.rgb24"),
        root.join("mp4.log"),
    );
    let lines = ff
        .sub("")
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"25/1"}]}"#)
        .env("FAKE_FFMPEG_CAPTURE", s(&capture))
        .env("FAKE_FFMPEG_LOG", s(&log))
        .lines(&format!(
            "@sample.mp4 --vid-stride 2 --max-frames 2 --conf 0.001 {} --save @out-mp4/frames --save-video @out-mp4/annotated.mp4",
            TRACK_FLAGS.join(" ")
        ));
    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 2);
    assert_match(preds[0], json!({"frame": 0, "source_frame": 0}));
    assert_match(preds[1], json!({"frame": 1, "source_frame": 2}));
    assert_near(&preds[0]["timestamp_ms"], 0.0, 1e-3);
    assert_near(&preds[1]["timestamp_ms"], 80.0, 1e-3);
    assert!(!vs(&preds[0]["source"]).contains('\\'));
    let id0 = vu(&varr(&preds[0]["boxes"])[0]["track_id"]);
    assert!(
        varr(&preds[1]["boxes"]).iter().any(|b| b["track_id"].as_u64() == Some(id0) && vu(&b["hits"]) >= 2)
    );
    assert_files(&saved_pngs, &["frame_000000.png", "frame_000001.png"]);
    assert!(out_video.is_file());
    assert_no_temp_files(&out_dir);

    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({"event": "done", "stream": true, "frames": 2, "vid_stride": 2, "max_frames": 2, "tracked": true, "stop_reason": "max_frames"}),
    );
    assert!(vs(&done["saved_video"]).ends_with("/annotated.mp4") && !vs(&done["saved_video"]).contains('\\'));
    let (cap_bytes, frame_sz) = (std::fs::read(&capture).unwrap(), 64 * 64 * 3);
    assert!(cap_bytes.len() == frame_sz * 2 && cap_bytes[..frame_sz] != img0.data[..]);
    assert_contains_all(
        &std::fs::read_to_string(&log).unwrap(),
        &["-protocol_whitelist file", "-movflags +faststart", "-r 12.500000"],
    );

    // 2. `rtsp://` with embedded credentials & query token + `FOLO_FFMPEG` env var + `--save-video out.mkv`.
    let (mkv_out, rtsp_log) = (out_dir.join("rtsp.mkv"), root.join("rtsp.log"));
    let rtsp_url = "rtsp://admin:supersecret@127.0.0.1:8554/live?fps=25&token=tok999";
    let (lines_r, stderr_r) = base
        .sub("")
        .env("FOLO_FFMPEG", s(&fake.ffmpeg))
        .env("FAKE_FFPROBE_JSON", PROBE_30)
        .env("FAKE_FFMPEG_FRAMES", s(&frames_bin))
        .env("FAKE_FFMPEG_LOG", s(&rtsp_log))
        .both(&format!("{rtsp_url} --save-video @out-mp4/rtsp.mkv --batch 2"));
    assert!(mkv_out.is_file());
    assert_no_temp_files(&out_dir);
    // The saved video gets every frame, so nothing is dropped from this live stream.
    assert!(stderr_r.contains("--save-video writes every frame of a live stream"), "{stderr_r}");
    assert!(lines_r.last().unwrap().get("dropped").is_none());
    for txt in lines_r.iter().map(Value::to_string).chain([stderr_r]) {
        assert!(!txt.contains("supersecret") && !txt.contains("tok999"), "secret leaked: {txt}");
    }
    assert_match(
        lines_r.last().unwrap(),
        json!({"source": "rtsp://***@127.0.0.1:8554/live?fps=25&token=***", "frames": 4, "batch": 2}),
    );
    let rtsp_args = std::fs::read_to_string(&rtsp_log).unwrap();
    assert!(rtsp_args.contains("-rtsp_transport tcp") && !rtsp_args.contains("-rw_timeout"), "{rtsp_args}");

    // 3. HTTP `video/mp4` URL routes from HTTP probe to `ffmpeg` (with `-rw_timeout`).
    let http_log = root.join("http.log");
    let (http_url, srv) = spawn_http_once("/clip.mp4", http_response("200 OK", "video/mp4", b"mp4!"));
    let h_done = ff.sub("").env("FAKE_FFMPEG_LOG", s(&http_log)).ok(&http_url);
    srv.join().unwrap();
    assert!(h_done["frames"] == 4 && std::fs::read_to_string(&http_log).unwrap().contains("-rw_timeout"));

    // 4. Fallback `ffmpeg -i` probing when sibling `ffprobe` is absent + static images `--save-video out.webm`.
    let fb_done = base
        .sub("--ffmpeg {2}")
        .env("FAKE_FFMPEG_FRAMES", s(&frames_bin))
        .env("FAKE_FFMPEG_PROBE_STDERR", "Stream #0:0: Video: h264, yuv420p, 64x64, 24 fps")
        .ok("@sample.mp4 --max-frames 1");
    assert_eq!(fb_done["frames"], 1);

    let (webm_out, webm_log) = (out_dir.join("static.webm"), root.join("webm.log"));
    let w_done = Cli::at(&*root)
        .cpu()
        .with(&[best, &fake.ffmpeg, &val_files[0], &val_files[1]])
        .env("FAKE_FFMPEG_LOG", s(&webm_log))
        .ok("predict --model {0} --ffmpeg {1} {2} {3} --save-video @out-mp4/static.webm");
    assert!(webm_out.is_file() && vs(&w_done["saved_video"]).ends_with("/static.webm"));
    assert!(std::fs::read_to_string(&webm_log).unwrap().contains("libvpx-vp9"));
    assert_no_temp_files(&out_dir);

    // 5. `--stdin-rgb24` with odd dimensions (`63x63`) + `--save-video` injects even-dimension `yuv420p` padding.
    let (odd_out, odd_log) = (out_dir.join("odd.mp4"), root.join("odd.log"));
    let mut odd_child = ChildGuard::new(
        fake.predict(best, &["--stdin-rgb24", "63x63"])
            .args(["--save-video", s(&odd_out)])
            .env("FAKE_FFMPEG_LOG", &odd_log)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    odd_child.stdin.take().unwrap().write_all(&vec![128u8; 63 * 63 * 3]).unwrap();
    let mut odd_err = String::new();
    let _ = odd_child.stderr.take().unwrap().read_to_string(&mut odd_err);
    assert!(odd_child.wait().unwrap().success(), "{odd_err}");
    assert!(
        odd_out.is_file()
            && std::fs::read_to_string(&odd_log).unwrap().contains("-vf pad=ceil(iw/2)*2:ceil(ih/2)*2")
    );
    assert_no_temp_files(&out_dir);
}

#[test]
fn video_files_take_their_times_from_the_rate_that_ffmpeg_writes() {
    let tiny = tiny_run();
    let (best, (_, img0, img1)) = (&tiny.best, tiny.validation_pair());
    let root = TestDir::new("cli-predict-video-rate");
    let fake = FakeFfmpeg::create(&root);
    let (clip, frames) = (root.join("clip.mp4"), root.join("frames.rgb24"));
    std::fs::write(&clip, b"fake").unwrap();
    std::fs::write(&frames, [&img0.data[..], &img1.data[..]].concat()).unwrap();
    let rtsp = "rtsp://127.0.0.1:8554/live";
    // Source, average and highest rate in the file, time base and option ffmpeg answers with, whether it is asked,
    // and the rate of the saved video. Windows runs only the first case, because its stand-in starts PowerShell for
    // every call.
    for (i, (source, average, highest, answer, mode, asked, rate)) in [
        ("@clip.mp4", "18/1", "60/1", "1/60", "-fps_mode", true, 60.0),
        ("@clip.mp4", "18/1", "60/1", "1001/30000", "-vsync", true, 30000.0 / 1001.0),
        ("@clip.mp4", "25/1", "90000/1", "1/25", "-fps_mode", true, 25.0),
        ("@clip.mp4", "20/1", "60/1", "", "-fps_mode", true, 20.0),
        ("@clip.mp4", "20/1", "60/1", "never", "-fps_mode", true, 20.0),
        ("@clip.mp4", "30/1", "30/1", "1/60", "-fps_mode", false, 30.0),
        (rtsp, "18/1", "60/1", "1/60", "-fps_mode", false, 18.0),
    ]
    .into_iter()
    .take(if cfg!(windows) { 1 } else { usize::MAX })
    .enumerate()
    {
        let (log, started) = (root.join(format!("{i}.log")), Instant::now());
        let probe = json!({"streams": [{
            "width": 64, "height": 64, "avg_frame_rate": average, "r_frame_rate": highest,
        }]});
        let mut c = fake
            .cli(&root, best)
            .sub("--ffmpeg {1}")
            .env("FAKE_FFPROBE_JSON", probe.to_string())
            .env("FAKE_FFMPEG_FRAMES", s(&frames))
            .env("FAKE_FFMPEG_RATE", answer)
            .env("FAKE_FFMPEG_RATE_MODE", mode)
            .env("FAKE_FFMPEG_LOG", s(&log));
        if answer == "never" {
            c = c.env("FOLO_STREAM_TIMEOUT_MS", "500");
        }
        let lines = c.lines(&format!("{source} --save-video @{i}.mp4"));
        assert!(started.elapsed() < Duration::from_secs(20), "case {i} waited for ffmpeg");
        let log = std::fs::read_to_string(&log).unwrap();
        let question = log.lines().find(|line| line.contains("framecrc"));
        assert_eq!(question.is_some(), asked, "case {i}: {log}");
        assert!(question.is_none_or(|line| line.contains("-protocol_whitelist file")), "case {i}: {log}");
        assert!(log.contains(&format!("-r {rate:.6} -i pipe:0")), "case {i}: {log}");
        // The decoding command stays the same, so the frames do too.
        let decode = log.lines().find(|line| line.ends_with("pipe:1")).unwrap();
        assert!(!decode.contains("-r ") && !decode.contains(mode), "case {i}: {decode}");
        if source != rtsp {
            assert_near(&events_of(&lines, "prediction")[1]["timestamp_ms"], 1000.0 / rate, 1e-2);
        }
    }
}

#[test]
fn predict_video_errors_cleanup_and_zero_orphan_processes() {
    let tiny = tiny_run();
    let (best, img0) = (&tiny.best, read_image(&super::first_file(&tiny.images)).unwrap());
    let root = TestDir::new("cli-predict-video-errors");
    let fake = FakeFfmpeg::create(&root);
    let (clip, dir_arg) = (root.join("clip.mp4"), root.join("as-dir"));
    std::fs::write(&clip, b"fake").unwrap();
    std::fs::create_dir_all(&dir_arg).unwrap();

    // 1. Upfront argument validation before opening model.
    let c = Cli::at(&*root).cpu().with(&[best, &fake.ffmpeg]);
    let missing = c.sub("predict --model missing.folo");
    missing.usages(&[
        "--save-video out.avi a.jpg",
        "--save-video out.png a.jpg",
        "--save-video http://attacker.example/out.mp4 a.jpg",
        "a.jpg clip.mp4",
        "clip.mp4 --save-video clip.mp4",
        "@clip.mp4 --save-video @as-dir",
    ]);
    let (code, lines, _) = run_cmd_json(missing.cmd("", true).args(["--ffmpeg", "", "a.jpg"]));
    assert_eq!((code, lines.last().and_then(|v| v["error"]["code"].as_str())), (2, Some("usage")));

    // 2. Missing video file / missing ffmpeg / oversized dimensions.
    let v = c.sub("predict --model {0}");
    v.err(3, "path_not_found", "@does-not-exist.mp4 --ffmpeg {1}");
    let e_ff = v.err(3, "ffmpeg_not_found", "@clip.mp4 --ffmpeg @no-such-ffmpeg");
    assert_contains_all(vs(&e_ff["hint"]), &["--ffmpeg", "FOLO_FFMPEG"]);

    let ff = v.sub("--ffmpeg {1}");
    ff.sub("")
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":16384,"height":16384,"avg_frame_rate":"30/1"}]}"#)
        .err(1, "payload_too_large", "@clip.mp4");

    // Mixed source frame rates (30 + 60 fps) with `--save-video` fail explicitly; low effective fps preserved with `-n`.
    let (clip2, one_frame, mix_vid) =
        (root.join("clip2.mp4"), root.join("one.rgb24"), root.join("mixed-fps.mp4"));
    std::fs::write(&clip2, b"fake2").unwrap();
    std::fs::write(&one_frame, &img0.data).unwrap();
    let v1 = ff.sub("").env("FAKE_FFPROBE_JSON", PROBE_30).env("FAKE_FFMPEG_FRAMES", s(&one_frame));
    v1.sub("")
        .env("FAKE_FFPROBE_JSON_2", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"60/1"}]}"#)
        .err(1, "stream_error", "@clip.mp4 @clip2.mp4 --save-video @mixed-fps.mp4");
    assert!(!mix_vid.exists());
    assert_no_temp_files(root.path());

    let (slow_vid, slow_log) = (root.join("slow.mp4"), root.join("slow.log"));
    v1.sub("").env("FAKE_FFMPEG_LOG", s(&slow_log)).ok("@clip.mp4 --vid-stride 600 --save-video @slow.mp4");
    assert!(slow_vid.is_file());
    assert_contains_all(&std::fs::read_to_string(&slow_log).unwrap(), &["-r 0.050000", " -n "]);
    assert_no_temp_files(root.path());

    // 3. Mid-stream disconnect (truncated frame before EOF) fails with `stream_error` and leaves no partial video.
    let (trunc_frames, bad_vid) = (root.join("trunc.rgb24"), root.join("never-created.mp4"));
    std::fs::write(&trunc_frames, [&img0.data[..], &[1, 2, 3, 4, 5]].concat()).unwrap();
    let tr_err = ff
        .sub("")
        .env("FAKE_FFPROBE_JSON", PROBE_30)
        .env("FAKE_FFMPEG_FRAMES", s(&trunc_frames))
        .err(1, "stream_error", "@clip.mp4 --save-video @never-created.mp4");
    assert_contains_all(vs(&tr_err["message"]), &["clip.mp4", "got 5 of 12288 bytes"]);
    assert!(!bad_vid.exists());
    assert_no_temp_files(root.path());

    // 4. Non-zero decode exit redacts credentials; non-zero encode exit leaves no output/temp files.
    let secret_rtsp = "rtsp://cam:secretpw@127.0.0.1:554/stream?token=tok777";
    let (code, lines, stderr_bd) = v1
        .sub("")
        .env("FAKE_FFMPEG_DECODE_EXIT", "1")
        .env(
            "FAKE_FFMPEG_DECODE_ERR",
            format!(
                "connection reset on {secret_rtsp}\nauthentication failed: password=secretpw token=tok777"
            ),
        )
        .run(secret_rtsp);
    let bd_err = lines.last().cloned().unwrap_or_default();
    assert_eq!((code, bd_err["error"]["code"].as_str()), (1, Some("stream_error")), "{stderr_bd}");
    let all_err = format!("{bd_err}{stderr_bd}");
    assert!(!all_err.contains("secretpw") && !all_err.contains("tok777"), "leaked secret: {all_err}");

    let failed_enc = root.join("failed-enc.mp4");
    v1.sub("").env("FAKE_FFMPEG_ENCODE_EXIT", "1").err(
        1,
        "stream_error",
        "@clip.mp4 --save-video @failed-enc.mp4",
    );
    assert!(!failed_enc.exists());
    assert_no_temp_files(root.path());

    // 5. Long-running `ffmpeg` reader + `--max-frames 1` + `--save-video` finishes promptly and kills/reaps reader.
    let (pid_file, partial_out, t0) = (root.join("reader.pid"), root.join("partial-max.mp4"), Instant::now());
    let done_m = v1
        .sub("")
        .env("FAKE_FFMPEG_HANG_AFTER", "1")
        .env("FAKE_FFMPEG_PID", s(&pid_file))
        .ok("@clip.mp4 --max-frames 1 --save-video @partial-max.mp4");
    assert!(t0.elapsed() < Duration::from_secs(15) && partial_out.is_file());
    assert_match(&done_m, json!({"event": "done", "frames": 1, "stop_reason": "max_frames"}));
    assert_pid_dead(&pid_file);
    assert_no_temp_files(root.path());

    // 6. Saving frame 1 fails while the reader already waits for frame 2: the error shows and the reader is gone.
    let (fail_pid, two_frames, blocked) =
        (root.join("fail-reader.pid"), root.join("two.rgb24"), root.join("blocked"));
    std::fs::write(&two_frames, [&img0.data[..], &img0.data[..]].concat()).unwrap();
    std::fs::create_dir_all(blocked.join("frame_000001.png/in-the-way")).unwrap();
    let t0 = Instant::now();
    let (code, lines_f, stderr_f) = v1
        .sub("")
        .env("FAKE_FFMPEG_FRAMES", s(&two_frames))
        .env("FAKE_FFMPEG_HANG_AFTER", "1")
        .env("FAKE_FFMPEG_PID", s(&fail_pid))
        .run("@clip.mp4 --save @blocked");
    assert!(code != 0 && lines_f.last().unwrap()["error"].is_object(), "{lines_f:?}: {stderr_f}");
    assert!(events_of(&lines_f, "prediction").len() == 1 && t0.elapsed() < Duration::from_secs(15));
    assert_pid_dead(&fail_pid);

    // 7. Unix SIGINT graceful stop: finalizes `--save-video` atomically and kills/reaps `ffmpeg` reader.
    #[cfg(unix)]
    {
        let (sig_pid_file, sig_out) = (root.join("sig-reader.pid"), root.join("interrupted.mp4"));
        let pipe = super::common::JsonPipe::with_stdin(
            fake.video(best, &[s(&clip)], &one_frame)
                .args(["--save-video", s(&sig_out)])
                .env("FAKE_FFMPEG_HANG_AFTER", "1")
                .env("FAKE_FFMPEG_PID", &sig_pid_file),
            Stdio::null(),
        );
        assert!(vs(&pipe.interrupt_prediction()["saved_video"]).ends_with("/interrupted.mp4"));
        pipe.finish(0);
        assert!(sig_out.is_file());
        assert_pid_dead(&sig_pid_file);
        assert_no_temp_files(root.path());
    }
}

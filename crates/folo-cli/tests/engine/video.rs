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
    assert_match, assert_no_temp_files, events_of, run_cmd_json, s, spawn_http_once, varr, vs,
};
use super::{TRACK_FLAGS, predict_cmd, run_err, tiny_run};

#[track_caller]
fn vid_ok(cmd: &mut Command) -> (Vec<Value>, String) {
    let (code, lines, stderr) = run_cmd_json(cmd);
    assert_eq!(code, 0, "{cmd:?}: {stderr}");
    (lines, stderr)
}

#[track_caller]
fn vid_err(cmd: &mut Command, exit: i32, want: &str) -> (Value, String) {
    let (code, lines, stderr) = run_cmd_json(cmd);
    let last = lines.last().cloned().unwrap_or_default();
    assert_eq!((code, last["error"]["code"].as_str()), (exit, Some(want)), "{cmd:?}: {stderr}");
    (last, stderr)
}

#[track_caller]
fn assert_pid_dead(pid_file: &Path) {
    let pid: u32 = std::fs::read_to_string(pid_file).unwrap().trim().parse().unwrap();
    assert!(!is_pid_alive(pid), "fake ffmpeg reader pid {pid} was left orphaned");
}

struct FakeFfmpeg {
    ffmpeg: PathBuf,
    ffmpeg_no_probe: PathBuf,
}

impl FakeFfmpeg {
    fn predict(&self, model: &Path, sources: &[&str]) -> Command {
        let mut cmd = predict_cmd(model);
        cmd.args(sources).arg("--ffmpeg").arg(&self.ffmpeg);
        cmd
    }

    fn video(&self, model: &Path, sources: &[&str], frames: &Path) -> Command {
        let mut cmd = self.predict(model, sources);
        cmd.env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
            .env("FAKE_FFMPEG_FRAMES", frames);
        cmd
    }

    fn create(root: &TestDir) -> Self {
        let with_probe = root.join("bin");
        let without_probe = root.join("bin-only-ffmpeg");
        std::fs::create_dir_all(&with_probe).unwrap();
        std::fs::create_dir_all(&without_probe).unwrap();
        let ffmpeg = write_fake_ffmpeg(&with_probe);
        write_fake_ffprobe(&with_probe);
        let ffmpeg_no_probe = write_fake_ffmpeg(&without_probe);
        Self { ffmpeg, ffmpeg_no_probe }
    }
}

#[cfg(windows)]
fn write_fake_ffprobe(dir: &Path) {
    let probe = dir.join("fake_ffprobe.cmd");
    let script = "@echo off\r\nif not \"%FAKE_FFPROBE_FAIL%\"==\"\" (\r\n  >&2 echo %FAKE_FFPROBE_FAIL%\r\n  exit /b 1\r\n)\r\nif not \"%FAKE_FFPROBE_JSON_2%\"==\"\" (\r\n  echo %* | findstr /I \"clip2.mp4\" >nul\r\n  if not errorlevel 1 (\r\n    echo %FAKE_FFPROBE_JSON_2%\r\n    exit /b 0\r\n  )\r\n)\r\necho %FAKE_FFPROBE_JSON%\r\nexit /b 0\r\n";
    std::fs::write(probe, script).unwrap();
}

#[cfg(windows)]
fn write_fake_ffmpeg(dir: &Path) -> PathBuf {
    let ps1 = dir.join("fake_ffmpeg.ps1");
    let ps_body = r#"
$argsLine = ($args -join ' ')
if ($env:FAKE_FFMPEG_LOG) {
    [System.IO.File]::AppendAllText($env:FAKE_FFMPEG_LOG, $argsLine + "`n")
}
if ($args -contains '-version') {
    Write-Output 'ffmpeg version fake-6.0'
    exit 0
}
if ($args -contains 'pipe:1') {
    if ($env:FAKE_FFMPEG_PID) {
        [System.IO.File]::WriteAllText($env:FAKE_FFMPEG_PID, "$PID")
    }
    if ($env:FAKE_FFMPEG_FRAMES -and (Test-Path $env:FAKE_FFMPEG_FRAMES)) {
        $inStream = [System.IO.File]::OpenRead($env:FAKE_FFMPEG_FRAMES)
        $outStream = [System.Console]::OpenStandardOutput()
        try {
            $inStream.CopyTo($outStream)
            $outStream.Flush()
        } catch {
        } finally {
            $inStream.Dispose()
        }
    }
    if ($env:FAKE_FFMPEG_HANG_AFTER -eq '1') {
        Start-Sleep -Seconds 30
    }
    if ($env:FAKE_FFMPEG_DECODE_ERR) {
        [Console]::Error.WriteLine($env:FAKE_FFMPEG_DECODE_ERR)
    }
    if ($env:FAKE_FFMPEG_DECODE_EXIT) {
        exit ([int]$env:FAKE_FFMPEG_DECODE_EXIT)
    }
    exit 0
}
if ($args -contains 'pipe:0') {
    $outPath = $args[$args.Length - 1]
    $inStream = [System.Console]::OpenStandardInput()
    $buf = New-Object byte[] 16384
    $ms = New-Object System.IO.MemoryStream
    while (($n = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {
        $ms.Write($buf, 0, $n)
    }
    $bytes = $ms.ToArray()
    if ($env:FAKE_FFMPEG_CAPTURE) {
        [System.IO.File]::WriteAllBytes($env:FAKE_FFMPEG_CAPTURE, $bytes)
    }
    if ($env:FAKE_FFMPEG_ENCODE_EXIT) {
        [Console]::Error.WriteLine('fake encoder failed')
        if ($outPath) {
            [System.IO.File]::WriteAllBytes($outPath, [byte[]](1,2,3))
        }
        exit ([int]$env:FAKE_FFMPEG_ENCODE_EXIT)
    }
    $header = [System.Text.Encoding]::ASCII.GetBytes("FAKEVID:" + $bytes.Length + ":")
    $final = New-Object byte[] ($header.Length + [Math]::Min($bytes.Length, 64))
    [Array]::Copy($header, 0, $final, 0, $header.Length)
    [Array]::Copy($bytes, 0, $final, $header.Length, [Math]::Min($bytes.Length, 64))
    [System.IO.File]::WriteAllBytes($outPath, $final)
    exit 0
}
# Probe fallback (`ffmpeg -i <input>`)
if ($env:FAKE_FFMPEG_PROBE_STDERR) {
    [Console]::Error.WriteLine($env:FAKE_FFMPEG_PROBE_STDERR)
} else {
    [Console]::Error.WriteLine('Stream #0:0: Video: h264, yuv420p, 64x64, 25 fps, 25 tbr')
}
exit 1
"#;
    std::fs::write(&ps1, ps_body).unwrap();
    let cmd = dir.join("fake_ffmpeg.cmd");
    let cmd_body = format!(
        "@echo off\r\nfor %%A in (%*) do (\r\n  if \"%%~A\"==\"-version\" (\r\n    echo ffmpeg version fake-6.0\r\n    exit /b 0\r\n  )\r\n)\r\npowershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\" %*\r\nexit /b %ERRORLEVEL%\r\n",
        ps1.display()
    );
    std::fs::write(&cmd, cmd_body).unwrap();
    cmd
}

#[cfg(unix)]
fn make_exec(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let mut perm = std::fs::metadata(path).unwrap().permissions();
    perm.set_mode(0o755);
    std::fs::set_permissions(path, perm).unwrap();
}

#[cfg(unix)]
fn write_fake_ffprobe(dir: &Path) {
    let probe = dir.join("fake_ffprobe.sh");
    let script = "#!/bin/sh\nif [ -n \"$FAKE_FFPROBE_FAIL\" ]; then\n  printf '%s\\n' \"$FAKE_FFPROBE_FAIL\" >&2\n  exit 1\nfi\nif [ -n \"$FAKE_FFPROBE_JSON_2\" ]; then\n  case \"$*\" in\n    *clip2.mp4*) printf '%s\\n' \"$FAKE_FFPROBE_JSON_2\"; exit 0 ;;\n  esac\nfi\nprintf '%s\\n' \"$FAKE_FFPROBE_JSON\"\nexit 0\n";
    std::fs::write(&probe, script).unwrap();
    make_exec(&probe);
}

#[cfg(unix)]
fn write_fake_ffmpeg(dir: &Path) -> PathBuf {
    let bin = dir.join("fake_ffmpeg.sh");
    let script = r#"#!/bin/sh
if [ -n "$FAKE_FFMPEG_LOG" ]; then
  printf '%s\n' "$*" >> "$FAKE_FFMPEG_LOG"
fi
has_version=0
has_pipe_out=0
has_pipe_in=0
last=""
for arg in "$@"; do
  case "$arg" in
    -version) has_version=1 ;;
    pipe:1) has_pipe_out=1 ;;
    pipe:0) has_pipe_in=1 ;;
  esac
  last="$arg"
done
if [ "$has_version" = "1" ]; then
  echo "ffmpeg version fake-6.0"
  exit 0
fi
if [ "$has_pipe_out" = "1" ]; then
  if [ -n "$FAKE_FFMPEG_PID" ]; then
    printf '%s' "$$" > "$FAKE_FFMPEG_PID"
  fi
  if [ -n "$FAKE_FFMPEG_FRAMES" ] && [ -f "$FAKE_FFMPEG_FRAMES" ]; then
    cat "$FAKE_FFMPEG_FRAMES" || true
  fi
  if [ "$FAKE_FFMPEG_HANG_AFTER" = "1" ]; then
    exec sleep 30
  fi
  if [ -n "$FAKE_FFMPEG_DECODE_ERR" ]; then
    printf '%s\n' "$FAKE_FFMPEG_DECODE_ERR" >&2
  fi
  exit "${FAKE_FFMPEG_DECODE_EXIT:-0}"
fi
if [ "$has_pipe_in" = "1" ]; then
  tmpcap="${FAKE_FFMPEG_CAPTURE:-$(dirname "$0")/enc-$$.cap}"
  cat > "$tmpcap"
  if [ -n "$FAKE_FFMPEG_ENCODE_EXIT" ]; then
    echo "fake encoder failed" >&2
    printf 'bad' > "$last"
    if [ -z "$FAKE_FFMPEG_CAPTURE" ]; then
      rm -f "$tmpcap"
    fi
    exit "$FAKE_FFMPEG_ENCODE_EXIT"
  fi
  sz=$(wc -c < "$tmpcap" | tr -d ' ')
  printf 'FAKEVID:%s:' "$sz" > "$last"
  head -c 64 "$tmpcap" >> "$last"
  if [ -z "$FAKE_FFMPEG_CAPTURE" ]; then
    rm -f "$tmpcap"
  fi
  exit 0
fi
if [ -n "$FAKE_FFMPEG_PROBE_STDERR" ]; then
  printf '%s\n' "$FAKE_FFMPEG_PROBE_STDERR" >&2
else
  echo "Stream #0:0: Video: h264, yuv420p, 64x64, 25 fps, 25 tbr" >&2
fi
exit 1
"#;
    std::fs::write(&bin, script).unwrap();
    make_exec(&bin);
    bin
}

fn is_pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(windows)]
    {
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .stdin(Stdio::null())
            .output();
        match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout).contains(&pid.to_string()),
            Err(_) => false,
        }
    }
}

#[test]
fn predict_video_file_rtsp_http_video_and_save_video_export() {
    let tiny = tiny_run();
    let best = &tiny.best;
    let (val_files, img0, img1) = tiny.validation_pair();

    let root = TestDir::new("cli-predict-video");
    let fake = FakeFfmpeg::create(&root);
    let clip = root.join("sample.mp4");
    std::fs::write(&clip, b"fake mp4 container").unwrap();
    let frames_bin = root.join("frames.rgb24");
    let mut raw_frames = Vec::new();
    for img in [&img0, &img1, &img0, &img1] {
        raw_frames.extend_from_slice(&img.data);
    }
    std::fs::write(&frames_bin, &raw_frames).unwrap();

    // 1. Direct `.mp4` input with `--vid-stride 2`, `--max-frames 2`, `--track`, `--save`, and `--save-video out.mp4`.
    let out_dir = root.join("out-mp4");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out_video = out_dir.join("annotated.mp4");
    let saved_pngs = out_dir.join("frames");
    let capture = root.join("captured_mp4.rgb24");
    let log = root.join("mp4.log");

    let mut cmd = fake.predict(best, &[s(&clip)]);
    cmd.args(["--vid-stride", "2", "--max-frames", "2", "--conf", "0.001"])
        .args(TRACK_FLAGS)
        .args(["--save", s(&saved_pngs), "--save-video", s(&out_video)])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"25/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &frames_bin)
        .env("FAKE_FFMPEG_CAPTURE", &capture)
        .env("FAKE_FFMPEG_LOG", &log);

    let (lines, _) = vid_ok(&mut cmd);
    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 2);
    assert_match(preds[0], json!({"frame": 0, "source_frame": 0}));
    assert_match(preds[1], json!({"frame": 1, "source_frame": 2}));
    // Deterministic media timestamps at 25 fps: frame 0 = 0.0 ms, frame 2 = 80.0 ms.
    assert!((preds[0]["timestamp_ms"].as_f64().unwrap() - 0.0).abs() < 1e-3);
    assert!((preds[1]["timestamp_ms"].as_f64().unwrap() - 80.0).abs() < 1e-3);
    assert!(!vs(&preds[0]["source"]).contains('\\'));
    let id0 = varr(&preds[0]["boxes"])[0]["track_id"].as_u64().unwrap();
    assert!(
        varr(&preds[1]["boxes"])
            .iter()
            .any(|b| b["track_id"].as_u64() == Some(id0) && b["hits"].as_u64().unwrap() >= 2),
        "track {id0} should persist across video frames: {}",
        preds[1]
    );
    assert!(
        saved_pngs.join("frame_000000.png").is_file()
            && saved_pngs.join("frame_000001.png").is_file()
            && out_video.is_file()
    );
    assert_no_temp_files(&out_dir);

    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "stream": true, "frames": 2, "vid_stride": 2, "max_frames": 2, "tracked": true, "stop_reason": "max_frames" }),
    );
    let saved_vid_json = vs(&done["saved_video"]);
    assert!(saved_vid_json.ends_with("/annotated.mp4") && !saved_vid_json.contains('\\'));

    // Verify exact RGB24 byte count written to encoder (`2 * 64 * 64 * 3`) and that boxes were drawn.
    let cap_bytes = std::fs::read(&capture).unwrap();
    let frame_sz = 64 * 64 * 3;
    assert_eq!(cap_bytes.len(), frame_sz * 2);
    assert_ne!(&cap_bytes[..frame_sz], &img0.data[..]);

    let args_log = std::fs::read_to_string(&log).unwrap();
    for needle in ["-protocol_whitelist file", "-movflags +faststart", "-r 12.500000"] {
        assert!(args_log.contains(needle), "missing {needle:?} in {args_log}");
    }

    // 2. `rtsp://` with embedded credentials & query token + `FOLO_FFMPEG` env var + `--save-video out.mkv`.
    let (mkv_out, rtsp_log) = (out_dir.join("rtsp.mkv"), root.join("rtsp.log"));
    let rtsp_url = "rtsp://admin:supersecret@127.0.0.1:8554/live?fps=25&token=tok999";
    let (lines_r, stderr_r) = vid_ok(
        predict_cmd(best)
            .args([rtsp_url, "--save-video", s(&mkv_out)])
            .env("FOLO_FFMPEG", &fake.ffmpeg)
            .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
            .env("FAKE_FFMPEG_FRAMES", &frames_bin)
            .env("FAKE_FFMPEG_LOG", &rtsp_log),
    );
    assert!(mkv_out.is_file());
    assert_no_temp_files(&out_dir);
    for txt in lines_r.iter().map(Value::to_string).chain([stderr_r]) {
        assert!(!txt.contains("supersecret") && !txt.contains("tok999"), "secret leaked: {txt}");
    }
    assert_match(
        lines_r.last().unwrap(),
        json!({"source": "rtsp://***@127.0.0.1:8554/live?fps=25&token=***", "frames": 4}),
    );
    let rtsp_args = std::fs::read_to_string(&rtsp_log).unwrap();
    assert!(rtsp_args.contains("-rtsp_transport tcp") && !rtsp_args.contains("-rw_timeout"), "{rtsp_args}");

    // 3. HTTP `video/mp4` URL routes seamlessly from HTTP probe to `ffmpeg` (with `-rw_timeout`).
    let http_log = root.join("http.log");
    let (http_url, srv) = spawn_http_once(
        "/clip.mp4",
        b"HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: 4\r\nConnection: close\r\n\r\nmp4!"
            .to_vec(),
    );
    let (lines_h, _) = vid_ok(fake.video(best, &[&http_url], &frames_bin).env("FAKE_FFMPEG_LOG", &http_log));
    srv.join().unwrap();
    assert_eq!(lines_h.last().unwrap()["frames"], json!(4));
    assert!(std::fs::read_to_string(&http_log).unwrap().contains("-rw_timeout"));

    // 4. Fallback `ffmpeg -i` probing when sibling `ffprobe` is absent + static images `--save-video out.webm`.
    let (lines_fb, _) = vid_ok(
        predict_cmd(best)
            .args([s(&clip), "--ffmpeg", s(&fake.ffmpeg_no_probe), "--max-frames", "1"])
            .env("FAKE_FFMPEG_FRAMES", &frames_bin)
            .env("FAKE_FFMPEG_PROBE_STDERR", "Stream #0:0: Video: h264, yuv420p, 64x64, 24 fps"),
    );
    assert_eq!(lines_fb.last().unwrap()["frames"], json!(1));

    let (webm_out, webm_log) = (out_dir.join("static.webm"), root.join("webm.log"));
    let (lines_w, _) = vid_ok(
        fake.predict(best, &[s(&val_files[0]), s(&val_files[1])])
            .args(["--save-video", s(&webm_out)])
            .env("FAKE_FFMPEG_LOG", &webm_log),
    );
    assert!(webm_out.is_file() && vs(&lines_w.last().unwrap()["saved_video"]).ends_with("/static.webm"));
    assert!(std::fs::read_to_string(&webm_log).unwrap().contains("libvpx-vp9"));
    assert_no_temp_files(&out_dir);

    // 5. `--stdin-rgb24` with odd dimensions (`63x63`) + `--save-video` injects even-dimension `yuv420p` padding.
    let odd_out = out_dir.join("odd.mp4");
    let odd_log = root.join("odd.log");
    let odd_frame = vec![128u8; 63 * 63 * 3];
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
    odd_child.stdin.take().unwrap().write_all(&odd_frame).unwrap();
    let mut odd_err = String::new();
    let _ = odd_child.stderr.take().unwrap().read_to_string(&mut odd_err);
    let status = odd_child.wait().unwrap();
    assert!(status.success(), "odd-dimension --stdin-rgb24 --save-video failed ({status}): {odd_err}");
    assert!(odd_out.is_file());
    let odd_args = std::fs::read_to_string(&odd_log).unwrap();
    assert!(odd_args.contains("-vf pad=ceil(iw/2)*2:ceil(ih/2)*2"), "{odd_args}");
    assert_no_temp_files(&out_dir);
}

#[test]
fn predict_video_errors_cleanup_and_zero_orphan_processes() {
    let tiny = tiny_run();
    let best = &tiny.best;
    let img0 = read_image(&super::first_file(&tiny.images)).unwrap();
    let root = TestDir::new("cli-predict-video-errors");
    let fake = FakeFfmpeg::create(&root);
    let clip = root.join("clip.mp4");
    std::fs::write(&clip, b"fake").unwrap();

    // 1. Upfront argument validation before opening model.
    for flags in [
        "--save-video out.avi a.jpg",
        "--save-video out.png a.jpg",
        "--save-video http://attacker.example/out.mp4 a.jpg",
        "a.jpg clip.mp4",
        "clip.mp4 --save-video clip.mp4",
    ] {
        run_err(&["predict", "--model", "missing.folo"], flags, 2, "usage");
    }
    run_err(&["predict", "--model", "missing.folo", "--ffmpeg", "", "a.jpg"], "", 2, "usage");
    let dir_arg = root.join("as-dir");
    std::fs::create_dir_all(&dir_arg).unwrap();
    run_err(&["predict", "--model", "missing.folo", s(&clip), "--save-video", s(&dir_arg)], "", 2, "usage");

    // 2. Missing video file -> `path_not_found` (exit 3); missing ffmpeg -> `ffmpeg_not_found` (exit 3) with hint.
    let missing_vid = root.join("does-not-exist.mp4");
    run_err(
        &["predict", "--model", s(best), s(&missing_vid), "--ffmpeg", s(&fake.ffmpeg)],
        "",
        3,
        "path_not_found",
    );
    let missing_ff = root.join("no-such-ffmpeg-binary");
    let e_ff = run_err(
        &["predict", "--model", s(best), s(&clip), "--ffmpeg", s(&missing_ff)],
        "",
        3,
        "ffmpeg_not_found",
    );
    assert!(vs(&e_ff["hint"]).contains("--ffmpeg") && vs(&e_ff["hint"]).contains("FOLO_FFMPEG"), "{e_ff}");

    // Oversized probed dimensions (e.g. 16384x16384 = 768 MiB RGB24) fail with `payload_too_large` before alloc.
    vid_err(
        fake.predict(best, &[s(&clip)]).env(
            "FAKE_FFPROBE_JSON",
            r#"{"streams":[{"width":16384,"height":16384,"avg_frame_rate":"30/1"}]}"#,
        ),
        1,
        "payload_too_large",
    );

    // Mixed source frame rates (30 fps + 60 fps) with `--save-video` fail explicitly instead of silently playing
    // later clips at the wrong speed, and leave no partial video or private staging directory behind.
    let (clip2, one_frame, mix_vid) =
        (root.join("clip2.mp4"), root.join("one.rgb24"), root.join("mixed-fps.mp4"));
    std::fs::write(&clip2, b"fake2").unwrap();
    std::fs::write(&one_frame, &img0.data).unwrap();
    vid_err(
        fake.predict(best, &[s(&clip), s(&clip2)])
            .args(["--save-video", s(&mix_vid)])
            .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
            .env("FAKE_FFPROBE_JSON_2", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"60/1"}]}"#)
            .env("FAKE_FFMPEG_FRAMES", &one_frame),
        1,
        "stream_error",
    );
    assert!(!mix_vid.exists());
    assert_no_temp_files(root.path());

    // Low effective frame rates (30 fps / stride 600 = 0.05 fps) are preserved without clamping, and `-n` is used.
    let (slow_vid, slow_log) = (root.join("slow.mp4"), root.join("slow.log"));
    vid_ok(
        fake.video(best, &[s(&clip)], &one_frame)
            .args(["--vid-stride", "600", "--save-video", s(&slow_vid)])
            .env("FAKE_FFMPEG_LOG", &slow_log),
    );
    let slow_args = std::fs::read_to_string(&slow_log).unwrap();
    assert!(
        slow_vid.is_file() && slow_args.contains("-r 0.050000") && slow_args.contains(" -n "),
        "{slow_args}"
    );
    assert_no_temp_files(root.path());

    // 3. Mid-stream disconnect (truncated frame before EOF) fails with `stream_error` and leaves no partial video.
    let (trunc_frames, bad_vid) = (root.join("trunc.rgb24"), root.join("never-created.mp4"));
    let mut trunc_bytes = img0.data.clone();
    trunc_bytes.extend_from_slice(&[1, 2, 3, 4, 5]);
    std::fs::write(&trunc_frames, &trunc_bytes).unwrap();
    let (tr_err, _) = vid_err(
        fake.video(best, &[s(&clip)], &trunc_frames).args(["--save-video", s(&bad_vid)]),
        1,
        "stream_error",
    );
    let tr_msg = vs(&tr_err["error"]["message"]);
    assert!(tr_msg.contains("clip.mp4") && tr_msg.contains("got 5 of 12288 bytes"), "{tr_msg}");
    assert!(!bad_vid.exists());
    assert_no_temp_files(root.path());

    // 4. Non-zero decode exit redacts credentials from stderr; non-zero encode exit leaves no output/temp files.
    let secret_rtsp = "rtsp://cam:secretpw@127.0.0.1:554/stream?token=tok777";
    let (bd_err, stderr_bd) = vid_err(
        fake.video(best, &[secret_rtsp], &one_frame).env("FAKE_FFMPEG_DECODE_EXIT", "1").env(
            "FAKE_FFMPEG_DECODE_ERR",
            format!(
                "connection reset on {secret_rtsp}\nauthentication failed: password=secretpw token=tok777"
            ),
        ),
        1,
        "stream_error",
    );
    let all_err = format!("{bd_err}{stderr_bd}");
    assert!(!all_err.contains("secretpw") && !all_err.contains("tok777"), "leaked secret: {all_err}");

    let failed_enc = root.join("failed-enc.mp4");
    vid_err(
        fake.video(best, &[s(&clip)], &one_frame)
            .args(["--save-video", s(&failed_enc)])
            .env("FAKE_FFMPEG_ENCODE_EXIT", "1"),
        1,
        "stream_error",
    );
    assert!(!failed_enc.exists());
    assert_no_temp_files(root.path());

    // 5. Long-running `ffmpeg` reader + `--max-frames 1` + `--save-video` finishes promptly and kills/reaps reader.
    let (pid_file, partial_out) = (root.join("reader.pid"), root.join("partial-max.mp4"));
    let t0 = Instant::now();
    let (lines_m, _) = vid_ok(
        fake.video(best, &[s(&clip)], &one_frame)
            .args(["--max-frames", "1", "--save-video", s(&partial_out)])
            .env("FAKE_FFMPEG_HANG_AFTER", "1")
            .env("FAKE_FFMPEG_PID", &pid_file),
    );
    assert!(t0.elapsed() < Duration::from_secs(15) && partial_out.is_file());
    assert_match(lines_m.last().unwrap(), json!({"event": "done", "frames": 1, "stop_reason": "max_frames"}));
    assert_pid_dead(&pid_file);
    assert_no_temp_files(root.path());

    // 6. Unix SIGINT graceful stop: finalizes `--save-video` atomically and kills/reaps `ffmpeg` reader.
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
        let done = pipe.interrupt_prediction();
        assert!(vs(&done["saved_video"]).ends_with("/interrupted.mp4"));
        pipe.finish(0);
        assert!(sig_out.is_file());
        assert_pid_dead(&sig_pid_file);
        assert_no_temp_files(root.path());
    }
}

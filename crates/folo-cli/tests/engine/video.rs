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
    http_response, s, spawn_http_once, varr, vs, vu, write_script,
};
use super::{TRACK_FLAGS, tiny_run};

const PROBE_30: &str =
    r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1","r_frame_rate":"30/1"}]}"#;

#[track_caller]
fn assert_pid_dead(pid_file: &Path) {
    let pid: u32 = std::fs::read_to_string(pid_file).unwrap().trim().parse().unwrap();
    assert!(!is_pid_alive(pid), "fake ffmpeg reader pid {pid} was left orphaned");
}

/// Scripted fake `ffmpeg` + `ffprobe` binaries for video/webcam CLI tests.
pub(super) struct FakeFfmpeg {
    ffmpeg: PathBuf,
    ffmpeg_no_probe: PathBuf,
}

impl FakeFfmpeg {
    fn cli(&self, root: &TestDir, model: &Path) -> Cli {
        Cli::at(&**root)
            .cpu()
            .with(&[model, &self.ffmpeg, &self.ffmpeg_no_probe])
            .prefix("predict --model {0}")
    }

    /// Returns a `folo predict` runner wired to the scripted fake `ffmpeg` and `ffprobe` fixtures.
    pub(super) fn cli_video(&self, root: &TestDir, model: &Path, frames: &Path) -> Cli {
        self.cli(root, model)
            .sub("--ffmpeg {1}")
            .env("FAKE_FFPROBE_JSON", PROBE_30)
            .env("FAKE_FFMPEG_FRAMES", s(frames))
    }

    /// Creates scripted `ffmpeg` (with and without sibling `ffprobe`) under `root`.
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
    write_script(&dir.join("fake_ffprobe.cmd"), script);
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
    let script = "#!/bin/sh\n[ -n \"$FAKE_FFPROBE_FAIL\" ] && { printf '%s\\n' \"$FAKE_FFPROBE_FAIL\" >&2; exit 1; }\nif [ -n \"$FAKE_FFPROBE_JSON_2\" ]; then case \"$*\" in *clip2.mp4*) printf '%s\\n' \"$FAKE_FFPROBE_JSON_2\"; exit 0 ;; esac; fi\nprintf '%s\\n' \"$FAKE_FFPROBE_JSON\"\n";
    write_script(&dir.join("fake_ffprobe.sh"), script);
}

#[cfg(unix)]
fn write_fake_ffmpeg(dir: &Path) -> PathBuf {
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
    write_script(&dir.join("fake_ffmpeg.sh"), script)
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
fn predict_video_file_rtsp_http_video_rate_and_save_video_export() {
    let tiny = tiny_run();
    let (best, (val_files, img0, img1)) = (&tiny.best, tiny.validation_pair());
    let root = TestDir::new("cli-predict-video");
    let fake = FakeFfmpeg::create(&root);
    let (clip, frames_bin, out_dir) =
        (root.join("sample.mp4"), root.join("frames.rgb24"), root.join("out-mp4"));
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(&clip, b"fake mp4").unwrap();
    std::fs::write(&frames_bin, [&img0.data[..], &img1.data[..], &img0.data[..], &img1.data[..]].concat())
        .unwrap();

    // 1. Direct `.mp4` with stride, max-frames, tracking, --save, --save-video.
    let base = fake.cli(&root, best);
    let ff = fake.cli_video(&root, best, &frames_bin);
    let (capture, log) = (root.join("captured_mp4.rgb24"), root.join("mp4.log"));
    let lines = ff.sub("")
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"25/1"}]}"#)
        .env("FAKE_FFMPEG_CAPTURE", s(&capture))
        .env("FAKE_FFMPEG_LOG", s(&log))
        .lines(&format!("@sample.mp4 --vid-stride 2 --max-frames 2 --conf 0.001 {} --save @out-mp4/frames --save-video @out-mp4/annotated.mp4", TRACK_FLAGS.join(" ")));
    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 2);
    assert_match(preds[0], json!({"frame": 0, "source_frame": 0}));
    assert_match(preds[1], json!({"frame": 1, "source_frame": 2}));
    assert_near(&preds[1]["timestamp_ms"], 80.0, 1e-3);
    let id0 = vu(&varr(&preds[0]["boxes"])[0]["track_id"]);
    assert!(
        varr(&preds[1]["boxes"]).iter().any(|b| b["track_id"].as_u64() == Some(id0) && vu(&b["hits"]) >= 2)
    );
    assert_files(&out_dir.join("frames"), &["frame_000000.png", "frame_000001.png"]);
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "stream": true, "frames": 2, "tracked": true, "stop_reason": "max_frames"}),
    );
    assert!(
        out_dir.join("annotated.mp4").is_file() && std::fs::read(&capture).unwrap().len() == 64 * 64 * 3 * 2
    );
    assert_contains_all(
        &std::fs::read_to_string(&log).unwrap(),
        &["-protocol_whitelist file", "-movflags +faststart", "-r 12.500000"],
    );
    assert_no_temp_files(&out_dir);

    // 2. `rtsp://` secret redaction + FOLO_FFMPEG + HTTP video/mp4 + ffprobe fallback + webm + odd stdin padding.
    let rtsp_log = root.join("rtsp.log");
    let (lines_r, stderr_r) = base.sub("").env("FOLO_FFMPEG", s(&fake.ffmpeg)).env("FAKE_FFPROBE_JSON", PROBE_30)
        .env("FAKE_FFMPEG_FRAMES", s(&frames_bin)).env("FAKE_FFMPEG_LOG", s(&rtsp_log))
        .both("rtsp://admin:supersecret@127.0.0.1:8554/live?fps=25&token=tok999 --save-video @out-mp4/rtsp.mkv --batch 2");
    assert!(out_dir.join("rtsp.mkv").is_file() && stderr_r.contains("--save-video writes every frame"));
    for txt in lines_r.iter().map(Value::to_string).chain([stderr_r]) {
        assert!(!txt.contains("supersecret") && !txt.contains("tok999"));
    }
    assert!(std::fs::read_to_string(&rtsp_log).unwrap().contains("-rtsp_transport tcp"));

    let http_log = root.join("http.log");
    let (http_url, srv) = spawn_http_once("/clip.mp4", http_response("200 OK", "video/mp4", b"mp4!"));
    let h_done = ff.sub("").env("FAKE_FFMPEG_LOG", s(&http_log)).ok(&http_url);
    srv.join().unwrap();
    assert!(h_done["frames"] == 4 && std::fs::read_to_string(&http_log).unwrap().contains("-rw_timeout"));

    assert_eq!(
        base.sub("--ffmpeg {2}")
            .env("FAKE_FFMPEG_FRAMES", s(&frames_bin))
            .env("FAKE_FFMPEG_PROBE_STDERR", "Stream #0:0: Video: h264, yuv420p, 64x64, 24 fps")
            .ok("@sample.mp4 --max-frames 1")["frames"],
        1
    );
    let webm_log = root.join("webm.log");
    Cli::at(&*root)
        .cpu()
        .with(&[best, &fake.ffmpeg, &val_files[0], &val_files[1]])
        .env("FAKE_FFMPEG_LOG", s(&webm_log))
        .ok("predict --model {0} --ffmpeg {1} {2} {3} --save-video @out-mp4/static.webm");
    assert!(
        out_dir.join("static.webm").is_file()
            && std::fs::read_to_string(&webm_log).unwrap().contains("libvpx-vp9")
    );

    let odd_log = root.join("odd.log");
    let mut odd_child = ChildGuard::new(
        base.sub("--ffmpeg {1}")
            .env("FAKE_FFMPEG_LOG", s(&odd_log))
            .cmd("--stdin-rgb24 63x63 --save-video @out-mp4/odd.mp4", true)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    odd_child.stdin.take().unwrap().write_all(&vec![128u8; 63 * 63 * 3]).unwrap();
    let mut odd_err = String::new();
    let _ = odd_child.stderr.take().unwrap().read_to_string(&mut odd_err);
    assert!(
        odd_child.wait().unwrap().success()
            && std::fs::read_to_string(&odd_log).unwrap().contains("-vf pad=ceil(iw/2)*2:ceil(ih/2)*2"),
        "{odd_err}"
    );

    // 3. Video VFR/CFR rate probing via framecrc (single case on Windows for speed).
    let two_frames = root.join("two.rgb24");
    std::fs::write(&two_frames, [&img0.data[..], &img1.data[..]].concat()).unwrap();
    for (i, (avg, high, ans, asked, rate)) in
        [("18/1", "60/1", "1/60", true, 60.0), ("30/1", "30/1", "1/60", false, 30.0)]
            .into_iter()
            .take(if cfg!(windows) { 1 } else { 2 })
            .enumerate()
    {
        let rlog = root.join(format!("rate-{i}.log"));
        let probe =
            json!({"streams": [{"width": 64, "height": 64, "avg_frame_rate": avg, "r_frame_rate": high}]});
        let ls = base
            .sub("--ffmpeg {1}")
            .env("FAKE_FFPROBE_JSON", probe.to_string())
            .env("FAKE_FFMPEG_FRAMES", s(&two_frames))
            .env("FAKE_FFMPEG_RATE", ans)
            .env("FAKE_FFMPEG_LOG", s(&rlog))
            .lines(&format!("@sample.mp4 --save-video @rate-{i}.mp4"));
        let log_txt = std::fs::read_to_string(&rlog).unwrap();
        assert_eq!(log_txt.contains("framecrc"), asked, "case {i}");
        assert!(log_txt.contains(&format!("-r {rate:.6} -i pipe:0")), "case {i}: {log_txt}");
        assert_near(&events_of(&ls, "prediction")[1]["timestamp_ms"], 1000.0 / rate, 1e-2);
    }
}

#[test]
fn predict_video_errors_cleanup_and_zero_orphan_processes() {
    let tiny = tiny_run();
    let (best, img0) = (&tiny.best, read_image(&super::first_file(&tiny.images)).unwrap());
    let root = TestDir::new("cli-predict-video-errors");
    let fake = FakeFfmpeg::create(&root);
    let clip = root.join("clip.mp4");
    std::fs::write(&clip, b"fake").unwrap();

    let c = Cli::at(&*root).cpu().with(&[best, &fake.ffmpeg]);
    let missing = c.sub("predict --model missing.folo");
    missing.usages(&["--save-video out.avi a.jpg", "clip.mp4 --save-video clip.mp4"]);
    missing.err_extra(2, "usage", "", &["--ffmpeg", "", "a.jpg"]);

    let v = c.sub("predict --model {0}");
    v.err(3, "path_not_found", "@does-not-exist.mp4 --ffmpeg {1}");
    assert_contains_all(
        vs(&v.err(3, "ffmpeg_not_found", "@clip.mp4 --ffmpeg @no-such-ffmpeg")["hint"]),
        &["--ffmpeg", "FOLO_FFMPEG"],
    );

    let ff = v.sub("--ffmpeg {1}");
    ff.sub("")
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":16384,"height":16384,"avg_frame_rate":"30/1"}]}"#)
        .err(1, "payload_too_large", "@clip.mp4");

    // Mixed fps fails cleanly; low effective fps uses -n; truncated frame & decode/encode errors clean up & redact secrets.
    let (clip2, one_frame) = (root.join("clip2.mp4"), root.join("one.rgb24"));
    std::fs::write(&clip2, b"fake2").unwrap();
    std::fs::write(&one_frame, &img0.data).unwrap();
    let v1 = ff.sub("").env("FAKE_FFPROBE_JSON", PROBE_30).env("FAKE_FFMPEG_FRAMES", s(&one_frame));
    v1.sub("")
        .env("FAKE_FFPROBE_JSON_2", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"60/1"}]}"#)
        .err(1, "stream_error", "@clip.mp4 @clip2.mp4 --save-video @mixed-fps.mp4");
    assert!(!root.join("mixed-fps.mp4").exists());

    let slow_log = root.join("slow.log");
    v1.sub("").env("FAKE_FFMPEG_LOG", s(&slow_log)).ok("@clip.mp4 --vid-stride 600 --save-video @slow.mp4");
    assert_contains_all(&std::fs::read_to_string(&slow_log).unwrap(), &["-r 0.050000", " -n "]);

    let trunc = root.join("trunc.rgb24");
    std::fs::write(&trunc, [&img0.data[..], &[1, 2, 3, 4, 5]].concat()).unwrap();
    assert_contains_all(
        vs(&ff.sub("").env("FAKE_FFPROBE_JSON", PROBE_30).env("FAKE_FFMPEG_FRAMES", s(&trunc)).err(
            1,
            "stream_error",
            "@clip.mp4 --save-video @never.mp4",
        )["message"]),
        &["clip.mp4", "got 5 of 12288 bytes"],
    );
    assert!(!root.join("never.mp4").exists());

    let secret_rtsp = "rtsp://cam:secretpw@127.0.0.1:554/stream?token=tok777";
    let (code, lines, stderr_bd) = v1
        .sub("")
        .env("FAKE_FFMPEG_DECODE_EXIT", "1")
        .env("FAKE_FFMPEG_DECODE_ERR", format!("err {secret_rtsp} password=secretpw token=tok777"))
        .run(secret_rtsp);
    let all_err = format!("{}{stderr_bd}", lines.last().cloned().unwrap_or_default());
    assert!(code == 1 && !all_err.contains("secretpw") && !all_err.contains("tok777"));

    v1.sub("").env("FAKE_FFMPEG_ENCODE_EXIT", "1").err(
        1,
        "stream_error",
        "@clip.mp4 --save-video @failed-enc.mp4",
    );
    assert!(!root.join("failed-enc.mp4").exists());
    assert_no_temp_files(root.path());

    // Hanging ffmpeg reader reaped on --max-frames, save error, and Unix SIGINT.
    let (pid_file, t0) = (root.join("reader.pid"), Instant::now());
    let done_m = v1
        .sub("")
        .env("FAKE_FFMPEG_HANG_AFTER", "1")
        .env("FAKE_FFMPEG_PID", s(&pid_file))
        .ok("@clip.mp4 --max-frames 1 --save-video @partial-max.mp4");
    assert!(
        t0.elapsed() < Duration::from_secs(15)
            && root.join("partial-max.mp4").is_file()
            && done_m["stop_reason"] == "max_frames"
    );
    assert_pid_dead(&pid_file);

    #[cfg(unix)]
    {
        let sig_pid = root.join("sig-reader.pid");
        let pipe = super::common::JsonPipe::with_stdin(
            &mut v1
                .sub("")
                .env("FAKE_FFMPEG_HANG_AFTER", "1")
                .env("FAKE_FFMPEG_PID", s(&sig_pid))
                .cmd("@clip.mp4 --save-video @interrupted.mp4", true),
            Stdio::null(),
        );
        assert!(vs(&pipe.interrupt_prediction()["saved_video"]).ends_with("/interrupted.mp4"));
        pipe.finish(0);
        assert!(root.join("interrupted.mp4").is_file());
        assert_pid_dead(&sig_pid);
    }
    assert_no_temp_files(root.path());
}

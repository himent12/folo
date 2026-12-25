//! Scripted fake `ffmpeg` / `ffprobe` integration tests for `folo predict` direct video file decoding,
//! `rtsp://` and HTTP video streams, `--ffmpeg` / `FOLO_FFMPEG`, `ffmpeg_not_found`, `--save-video` atomic
//! export, error cleanup, and zero orphaned subprocesses on `--max-frames` / Ctrl+C.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use folo_data::read_image;
use folo_test_support::{ChildGuard, TestDir};
use serde_json::json;

use super::common::{assert_match, folo_cmd, run_cmd_json, s, varr, vs};
use super::{run_err, tiny_run};

struct FakeFfmpeg {
    ffmpeg: PathBuf,
    ffmpeg_no_probe: PathBuf,
}

impl FakeFfmpeg {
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

fn assert_no_temp_files(dir: &Path) {
    let entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(folo_nn::io::TEMP_PREFIX))
        .collect();
    assert!(entries.is_empty(), "leftover temp files in {}: {entries:?}", dir.display());
}

#[test]
fn predict_video_file_rtsp_http_video_and_save_video_export() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let val_dir = tiny.data.join("images/val");
    let mut val_files: Vec<_> =
        std::fs::read_dir(&val_dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_file()).collect();
    val_files.sort();
    let img0 = read_image(&val_files[0]).unwrap();
    let img1 = read_image(&val_files[1]).unwrap();
    assert_eq!((img0.width, img0.height), (64, 64));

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

    let mut cmd = folo_cmd();
    cmd.args([
        "predict",
        "--json",
        "--model",
        s(&best),
        "--device",
        "cpu",
        s(&clip),
        "--ffmpeg",
        s(&fake.ffmpeg),
        "--vid-stride",
        "2",
        "--max-frames",
        "2",
        "--conf",
        "0.001",
        "--track",
        "--track-high-thresh",
        "0.001",
        "--track-low-thresh",
        "0.0005",
        "--track-new-thresh",
        "0.001",
        "--track-min-hits",
        "1",
        "--save",
        s(&saved_pngs),
        "--save-video",
        s(&out_video),
    ])
    .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"25/1"}]}"#)
    .env("FAKE_FFMPEG_FRAMES", &frames_bin)
    .env("FAKE_FFMPEG_CAPTURE", &capture)
    .env("FAKE_FFMPEG_LOG", &log);

    let (code, lines, stderr) = run_cmd_json(&mut cmd);
    assert_eq!(code, 0, "{stderr}");
    let preds: Vec<_> = lines.iter().filter(|l| l["event"] == "prediction").collect();
    assert_eq!(preds.len(), 2);
    assert_eq!((&preds[0]["frame"], &preds[0]["source_frame"]), (&json!(0), &json!(0)));
    assert_eq!((&preds[1]["frame"], &preds[1]["source_frame"]), (&json!(1), &json!(2)));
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
    assert!(saved_pngs.join("frame_000000.png").is_file() && saved_pngs.join("frame_000001.png").is_file());
    assert!(out_video.is_file());
    assert_no_temp_files(&out_dir);

    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({
            "event": "done",
            "stream": true,
            "frames": 2,
            "vid_stride": 2,
            "max_frames": 2,
            "tracked": true,
            "stop_reason": "max_frames",
        }),
    );
    let saved_vid_json = vs(&done["saved_video"]);
    assert!(saved_vid_json.ends_with("/annotated.mp4") && !saved_vid_json.contains('\\'));

    // Verify exact RGB24 byte count written to encoder (`2 * 64 * 64 * 3`) and that boxes were drawn.
    let cap_bytes = std::fs::read(&capture).unwrap();
    let frame_sz = 64 * 64 * 3;
    assert_eq!(cap_bytes.len(), frame_sz * 2);
    assert_ne!(&cap_bytes[..frame_sz], &img0.data[..], "annotated video frame must contain drawn boxes");

    let args_log = std::fs::read_to_string(&log).unwrap();
    assert!(args_log.contains("-protocol_whitelist file"), "{args_log}");
    assert!(args_log.contains("-movflags +faststart"), "{args_log}");
    assert!(args_log.contains("-r 12.500000"), "{args_log}");

    // 2. `rtsp://` with embedded credentials & query token + `FOLO_FFMPEG` env var + `--save-video out.mkv`.
    let mkv_out = out_dir.join("rtsp.mkv");
    let rtsp_log = root.join("rtsp.log");
    let rtsp_url = "rtsp://admin:supersecret@127.0.0.1:8554/live?fps=25&token=tok999";
    let mut cmd_rtsp = folo_cmd();
    cmd_rtsp
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            rtsp_url,
            "--save-video",
            s(&mkv_out),
        ])
        .env("FOLO_FFMPEG", &fake.ffmpeg)
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &frames_bin)
        .env("FAKE_FFMPEG_LOG", &rtsp_log);
    let (code_r, lines_r, stderr_r) = run_cmd_json(&mut cmd_rtsp);
    assert_eq!(code_r, 0, "{stderr_r}");
    assert!(mkv_out.is_file());
    assert_no_temp_files(&out_dir);
    for l in &lines_r {
        let txt = l.to_string();
        assert!(!txt.contains("supersecret") && !txt.contains("tok999"), "secret leaked: {txt}");
    }
    assert!(!stderr_r.contains("supersecret") && !stderr_r.contains("tok999"), "{stderr_r}");
    let r_done = lines_r.last().unwrap();
    assert_eq!(vs(&r_done["source"]), "rtsp://***@127.0.0.1:8554/live?fps=25&token=***");
    assert_eq!(r_done["frames"], json!(4));
    let rtsp_args = std::fs::read_to_string(&rtsp_log).unwrap();
    assert!(rtsp_args.contains("-rtsp_transport tcp"), "{rtsp_args}");
    assert!(!rtsp_args.contains("-rw_timeout"), "RTSP demuxer rejects -rw_timeout: {rtsp_args}");

    // 3. HTTP `video/mp4` URL routes seamlessly from HTTP probe to `ffmpeg` (with `-rw_timeout`).
    let http_log = root.join("http.log");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let http_url = format!("http://{}/clip.mp4", listener.local_addr().unwrap());
    let srv = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: 4\r\nConnection: close\r\n\r\nmp4!",
            );
            let _ = stream.flush();
        }
    });
    let mut cmd_http = folo_cmd();
    cmd_http
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            &http_url,
            "--ffmpeg",
            s(&fake.ffmpeg),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &frames_bin)
        .env("FAKE_FFMPEG_LOG", &http_log);
    let (code_h, lines_h, stderr_h) = run_cmd_json(&mut cmd_http);
    srv.join().unwrap();
    assert_eq!(code_h, 0, "{stderr_h}");
    assert_eq!(lines_h.last().unwrap()["frames"], json!(4));
    let http_args = std::fs::read_to_string(&http_log).unwrap();
    assert!(http_args.contains("-rw_timeout"), "{http_args}");

    // 4. Fallback `ffmpeg -i` probing when sibling `ffprobe` is absent + static images `--save-video out.webm`.
    let mut cmd_fb = folo_cmd();
    cmd_fb
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            "--ffmpeg",
            s(&fake.ffmpeg_no_probe),
            "--max-frames",
            "1",
        ])
        .env("FAKE_FFMPEG_FRAMES", &frames_bin)
        .env("FAKE_FFMPEG_PROBE_STDERR", "Stream #0:0: Video: h264, yuv420p, 64x64, 24 fps");
    let (code_fb, lines_fb, stderr_fb) = run_cmd_json(&mut cmd_fb);
    assert_eq!(code_fb, 0, "{stderr_fb}");
    assert_eq!(lines_fb.last().unwrap()["frames"], json!(1));

    let webm_out = out_dir.join("static.webm");
    let webm_log = root.join("webm.log");
    let mut cmd_webm = folo_cmd();
    cmd_webm
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&val_files[0]),
            s(&val_files[1]),
            "--ffmpeg",
            s(&fake.ffmpeg),
            "--save-video",
            s(&webm_out),
        ])
        .env("FAKE_FFMPEG_LOG", &webm_log);
    let (code_w, lines_w, stderr_w) = run_cmd_json(&mut cmd_webm);
    assert_eq!(code_w, 0, "{stderr_w}");
    assert!(webm_out.is_file() && vs(&lines_w.last().unwrap()["saved_video"]).ends_with("/static.webm"));
    assert!(std::fs::read_to_string(&webm_log).unwrap().contains("libvpx-vp9"));
    assert_no_temp_files(&out_dir);

    // 5. `--stdin-rgb24` with odd dimensions (`63x63`) + `--save-video` injects even-dimension `yuv420p` padding.
    let odd_out = out_dir.join("odd.mp4");
    let odd_log = root.join("odd.log");
    let odd_frame = vec![128u8; 63 * 63 * 3];
    let mut odd_child = ChildGuard::new(
        folo_cmd()
            .args([
                "predict",
                "--json",
                "--model",
                s(&best),
                "--device",
                "cpu",
                "--stdin-rgb24",
                "63x63",
                "--ffmpeg",
                s(&fake.ffmpeg),
                "--save-video",
                s(&odd_out),
            ])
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
    let best = tiny.run.join("weights/best.folo");
    let img0 = read_image(&super::first_file(&tiny.data.join("images/val"))).unwrap();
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
        &["predict", "--model", s(&best), s(&missing_vid), "--ffmpeg", s(&fake.ffmpeg)],
        "",
        3,
        "path_not_found",
    );
    let missing_ff = root.join("no-such-ffmpeg-binary");
    let e_ff = run_err(
        &["predict", "--model", s(&best), s(&clip), "--ffmpeg", s(&missing_ff)],
        "",
        3,
        "ffmpeg_not_found",
    );
    assert!(vs(&e_ff["hint"]).contains("--ffmpeg") && vs(&e_ff["hint"]).contains("FOLO_FFMPEG"), "{e_ff}");

    // Oversized probed dimensions (e.g. 16384x16384 = 768 MiB RGB24) fail with `payload_too_large` before alloc.
    let mut cmd_huge = folo_cmd();
    cmd_huge
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            "--ffmpeg",
            s(&fake.ffmpeg),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":16384,"height":16384,"avg_frame_rate":"30/1"}]}"#);
    let (code_huge, lines_huge, _) = run_cmd_json(&mut cmd_huge);
    assert_eq!(
        (code_huge, lines_huge.last().unwrap()["error"]["code"].as_str()),
        (1, Some("payload_too_large"))
    );

    // Mixed source frame rates (30 fps + 60 fps) with `--save-video` fail explicitly instead of silently playing
    // later clips at the wrong speed, and leave no partial video or private staging directory behind.
    let clip2 = root.join("clip2.mp4");
    std::fs::write(&clip2, b"fake2").unwrap();
    let one_frame_mix = root.join("one-mix.rgb24");
    std::fs::write(&one_frame_mix, &img0.data).unwrap();
    let mix_vid = root.join("mixed-fps.mp4");
    let mut cmd_mix = folo_cmd();
    cmd_mix
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            s(&clip2),
            "--ffmpeg",
            s(&fake.ffmpeg),
            "--save-video",
            s(&mix_vid),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFPROBE_JSON_2", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"60/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &one_frame_mix);
    let (code_mix, lines_mix, _) = run_cmd_json(&mut cmd_mix);
    assert_eq!((code_mix, lines_mix.last().unwrap()["error"]["code"].as_str()), (1, Some("stream_error")));
    assert!(!mix_vid.exists(), "mixed-fps run must not publish partial video");
    assert_no_temp_files(root.path());

    // Low effective frame rates (30 fps / stride 600 = 0.05 fps) are preserved without clamping, and `-n` is used.
    let slow_vid = root.join("slow.mp4");
    let slow_log = root.join("slow.log");
    let mut cmd_slow = folo_cmd();
    cmd_slow
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            "--ffmpeg",
            s(&fake.ffmpeg),
            "--vid-stride",
            "600",
            "--save-video",
            s(&slow_vid),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &one_frame_mix)
        .env("FAKE_FFMPEG_LOG", &slow_log);
    let (code_s, _, stderr_s) = run_cmd_json(&mut cmd_slow);
    assert_eq!(code_s, 0, "{stderr_s}");
    assert!(slow_vid.is_file());
    let slow_args = std::fs::read_to_string(&slow_log).unwrap();
    assert!(slow_args.contains("-r 0.050000"), "expected unclamped 0.05 fps: {slow_args}");
    assert!(slow_args.contains(" -n "), "expected -n (never overwrite) on private temp slot: {slow_args}");
    assert_no_temp_files(root.path());

    // 3. Mid-stream disconnect (truncated frame before EOF) fails with `stream_error` and leaves no partial video.
    let trunc_frames = root.join("trunc.rgb24");
    let mut trunc_bytes = img0.data.clone();
    trunc_bytes.extend_from_slice(&[1, 2, 3, 4, 5]);
    std::fs::write(&trunc_frames, &trunc_bytes).unwrap();
    let bad_vid = root.join("never-created.mp4");
    let mut cmd_tr = folo_cmd();
    cmd_tr
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            "--ffmpeg",
            s(&fake.ffmpeg),
            "--save-video",
            s(&bad_vid),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &trunc_frames);
    let (code_tr, lines_tr, _) = run_cmd_json(&mut cmd_tr);
    let tr_err = lines_tr.last().unwrap();
    assert_eq!((code_tr, tr_err["error"]["code"].as_str()), (1, Some("stream_error")));
    let tr_msg = vs(&tr_err["error"]["message"]);
    assert!(
        tr_msg.contains("clip.mp4") && tr_msg.contains("got 5 of 12288 bytes"),
        "expected correctly ordered truncated-frame diagnostic, got: {tr_msg}"
    );
    assert!(!bad_vid.exists(), "partial video must not be published after mid-stream disconnect");
    assert_no_temp_files(root.path());

    // 4. Non-zero decode exit redacts credentials from stderr; non-zero encode exit leaves no output/temp files.
    let one_frame = root.join("one.rgb24");
    std::fs::write(&one_frame, &img0.data).unwrap();
    let secret_rtsp = "rtsp://cam:secretpw@127.0.0.1:554/stream?token=tok777";
    let mut cmd_bad_dec = folo_cmd();
    cmd_bad_dec
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            secret_rtsp,
            "--ffmpeg",
            s(&fake.ffmpeg),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &one_frame)
        .env("FAKE_FFMPEG_DECODE_EXIT", "1")
        .env(
            "FAKE_FFMPEG_DECODE_ERR",
            format!(
                "connection reset on {secret_rtsp}\nauthentication failed: password=secretpw token=tok777"
            ),
        );
    let (code_bd, lines_bd, stderr_bd) = run_cmd_json(&mut cmd_bad_dec);
    assert_eq!((code_bd, lines_bd.last().unwrap()["error"]["code"].as_str()), (1, Some("stream_error")));
    let all_err = format!("{}{stderr_bd}", lines_bd.last().unwrap());
    assert!(!all_err.contains("secretpw") && !all_err.contains("tok777"), "leaked secret: {all_err}");

    let failed_enc = root.join("failed-enc.mp4");
    let mut cmd_bad_enc = folo_cmd();
    cmd_bad_enc
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            "--ffmpeg",
            s(&fake.ffmpeg),
            "--save-video",
            s(&failed_enc),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &one_frame)
        .env("FAKE_FFMPEG_ENCODE_EXIT", "1");
    let (code_be, lines_be, _) = run_cmd_json(&mut cmd_bad_enc);
    assert_eq!((code_be, lines_be.last().unwrap()["error"]["code"].as_str()), (1, Some("stream_error")));
    assert!(!failed_enc.exists());
    assert_no_temp_files(root.path());

    // 5. Long-running `ffmpeg` reader + `--max-frames 1` + `--save-video` finishes promptly and kills/reaps reader.
    let pid_file = root.join("reader.pid");
    let partial_out = root.join("partial-max.mp4");
    let mut cmd_max = folo_cmd();
    cmd_max
        .args([
            "predict",
            "--json",
            "--model",
            s(&best),
            "--device",
            "cpu",
            s(&clip),
            "--ffmpeg",
            s(&fake.ffmpeg),
            "--max-frames",
            "1",
            "--save-video",
            s(&partial_out),
        ])
        .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
        .env("FAKE_FFMPEG_FRAMES", &one_frame)
        .env("FAKE_FFMPEG_HANG_AFTER", "1")
        .env("FAKE_FFMPEG_PID", &pid_file);
    let t0 = Instant::now();
    let (code_m, lines_m, stderr_m) = run_cmd_json(&mut cmd_max);
    assert_eq!(code_m, 0, "{stderr_m}");
    assert!(t0.elapsed() < Duration::from_secs(15), "took too long: {:?}", t0.elapsed());
    assert!(partial_out.is_file());
    assert_match(lines_m.last().unwrap(), json!({"event": "done", "frames": 1, "stop_reason": "max_frames"}));
    let reader_pid: u32 = std::fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
    assert!(!is_pid_alive(reader_pid), "fake ffmpeg reader pid {reader_pid} was left orphaned");
    assert_no_temp_files(root.path());

    // 6. Unix SIGINT graceful stop: finalizes `--save-video` atomically and kills/reaps `ffmpeg` reader.
    #[cfg(unix)]
    {
        use super::common::{DEFAULT_TIMEOUT, wait_exit_within};
        use serde_json::Value;
        use std::io::{BufRead, BufReader};
        use std::sync::mpsc;

        let sig_pid_file = root.join("sig-reader.pid");
        let sig_out = root.join("interrupted.mp4");
        let mut child = ChildGuard::new(
            folo_cmd()
                .args([
                    "predict",
                    "--json",
                    "--model",
                    s(&best),
                    "--device",
                    "cpu",
                    s(&clip),
                    "--ffmpeg",
                    s(&fake.ffmpeg),
                    "--save-video",
                    s(&sig_out),
                ])
                .env("FAKE_FFPROBE_JSON", r#"{"streams":[{"width":64,"height":64,"avg_frame_rate":"30/1"}]}"#)
                .env("FAKE_FFMPEG_FRAMES", &one_frame)
                .env("FAKE_FFMPEG_HANG_AFTER", "1")
                .env("FAKE_FFMPEG_PID", &sig_pid_file)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        let first: Value = serde_json::from_str(&rx.recv_timeout(DEFAULT_TIMEOUT).unwrap()).unwrap();
        assert_match(&first, json!({"event": "prediction", "frame": 0}));
        let cli_pid = child.id().to_string();
        assert!(std::process::Command::new("kill").args(["-INT", &cli_pid]).status().unwrap().success());
        let done: Value = serde_json::from_str(&rx.recv_timeout(DEFAULT_TIMEOUT).unwrap()).unwrap();
        assert_match(
            &done,
            json!({"event": "done", "frames": 1, "stopped_early": true, "stop_reason": "interrupted"}),
        );
        assert!(vs(&done["saved_video"]).ends_with("/interrupted.mp4"));
        let status = wait_exit_within(&mut child, DEFAULT_TIMEOUT).unwrap();
        assert_eq!(status.code(), Some(0));
        assert!(sig_out.is_file());
        let reader_pid: u32 = std::fs::read_to_string(&sig_pid_file).unwrap().trim().parse().unwrap();
        assert!(!is_pid_alive(reader_pid), "fake ffmpeg reader pid {reader_pid} survived SIGINT");
        assert_no_temp_files(root.path());
    }
}

//! End-to-end deterministic CPU tests for `folo predict` streaming inputs:
//! `--stdin-rgb24`, `--reset-tags`, pure-Rust HTTP MJPEG loopback streams,
//! `--vid-stride`, `--max-frames`, `--track`, `--thresholds`, `--save`, and error codes.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use folo_data::{ImageFormat, encode, read_image};
use folo_test_support::TestDir;
use serde_json::json;

use super::common::{JsonPipe, assert_closed_reader, assert_match, run_cmd_json, s, varr, vs};
use super::{TRACK_FLAGS, first_file, predict_cmd, run_err, run_last, run_ok, tiny_run};

fn stream(model: &Path, flags: &[&str]) -> JsonPipe {
    JsonPipe::start(predict_cmd(model).args(flags))
}

fn tracking_stream(model: &Path, options: &[&str], limits: &[&str]) -> JsonPipe {
    JsonPipe::start(
        predict_cmd(model)
            .args(["--conf", "0.001", "--stdin-rgb24", "64x64", "--reset-tags"])
            .args(options)
            .args(TRACK_FLAGS)
            .args(limits),
    )
}

fn spawn_http_once(response: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req = [0u8; 2048];
            let _ = stream.read(&mut req);
            let _ = stream.write_all(&response);
            let _ = stream.flush();
        }
    });
    (format!("http://{addr}/stream.mjpeg"), handle)
}

#[test]
fn predict_stdin_rgb24_streams_incrementally_resets_tracks_and_applies_stride() {
    let tiny = tiny_run();
    let best = &tiny.best;
    let (val_files, img0, img1) = tiny.validation_pair();

    // 1. Lockstep streaming: each JSON record flushes before next frame or EOF, and boxes match file predict.
    let root = TestDir::new("cli-predict-stdin-rgb24");
    let saved = root.join("saved");
    let mut pipe = stream(best, &["--conf", "0.001", "--stdin-rgb24", "64x64", "--save", s(&saved)]);
    let mut streamed_boxes = Vec::new();
    for (idx, img) in [&img0, &img1].into_iter().enumerate() {
        let (a, b) = img.data.split_at(19);
        pipe.send(a);
        pipe.send(b);
        // Must receive flushed prediction before sending next frame or closing stdin.
        let rec = pipe.next();
        assert_match(
            &rec,
            json!({
                "event": "prediction",
                "frame": idx,
                "source_frame": idx,
                "source": "stdin",
                "width": 64,
                "height": 64,
                "image": { "width": 64, "height": 64 },
            }),
        );
        assert!(rec["timestamp_ms"].as_f64().unwrap() >= 0.0);
        assert!(rec["timing"]["total_ms"].as_f64().unwrap() > 0.0);
        let saved_file = vs(&rec["saved"]);
        assert!(saved_file.ends_with(&format!("/frame_{idx:06}.png")) && Path::new(saved_file).is_file());
        assert!(!varr(&rec["boxes"]).is_empty());
        streamed_boxes.push(rec["boxes"].clone());
    }
    pipe.eof();
    let done = pipe.next();
    assert_match(
        &done,
        json!({
            "event": "done",
            "stream": true,
            "source": "stdin",
            "frames": 2,
            "source_frames": 2,
            "failed": 0,
            "tracks": 0,
            "stopped_early": false,
            "stop_reason": "eof",
            "vid_stride": 1,
        }),
    );
    assert!(done["fps"].as_f64().unwrap() > 0.0 && done["effective"].is_object());
    assert!(!vs(&done["saved_to"]).contains('\\'));
    let stderr = pipe.finish(0);
    assert!(
        !stderr.contains("stdin#"),
        "per-frame human lines must stay off stderr in --json mode: {stderr}"
    );

    let file_lines =
        run_ok(&["predict", "--model", s(best), s(&val_files[0]), s(&val_files[1])], "--conf 0.001");
    assert_eq!(streamed_boxes[0], file_lines[0]["boxes"]);
    assert_eq!(streamed_boxes[1], file_lines[1]["boxes"]);

    // 2. `--reset-tags` + `--track` + `--max-frames` resets ByteTrack between clips and finishes with stdin open.
    let mut pipe = tracking_stream(best, &[], &["--max-frames", "4"]);
    let mut recs = Vec::new();
    for tag in [0u8, 0, 1, 0] {
        pipe.send(&[tag]);
        pipe.send(&img0.data);
        recs.push(pipe.next());
    }
    // Stdin stays open; `--max-frames 4` emits `done` immediately.
    let done = pipe.next();
    assert_match(
        &done,
        json!({
            "event": "done",
            "frames": 4,
            "source_frames": 4,
            "tracked": true,
            "stopped_early": false,
            "stop_reason": "max_frames",
            "max_frames": 4,
        }),
    );
    assert_eq!(recs[0]["clip_index"], json!(0));
    assert_eq!(recs[1]["clip_index"], json!(0));
    assert_eq!(recs[2]["clip_index"], json!(1));
    assert_eq!(recs[3]["clip_index"], json!(1));
    let id0 = varr(&recs[0]["boxes"])[0]["track_id"].as_u64().unwrap();
    assert!(
        varr(&recs[1]["boxes"])
            .iter()
            .any(|b| b["track_id"].as_u64() == Some(id0) && b["hits"].as_u64().unwrap() >= 2),
        "clip 0 frame 1 should persist track {id0}: {}",
        recs[1]
    );
    // Clip 1 reset must restart hits at 1 and track IDs at 1.
    assert!(
        varr(&recs[2]["boxes"]).iter().all(|b| b["hits"].as_u64() == Some(1)),
        "clip 1 frame 0 must reset tracker hits: {}",
        recs[2]
    );
    let clip0_tracks = varr(&recs[0]["boxes"]).len() as u64;
    assert!(
        done["tracks"].as_u64().unwrap() >= clip0_tracks * 2,
        "unique track count should span both clips: {done}"
    );
    pipe.finish(0);

    // 3. `--vid-stride 2` with `--reset-tags` latches a reset arriving on a skipped frame.
    let mut pipe = tracking_stream(best, &["--vid-stride", "2"], &[]);
    for tag in [0u8, 0, 0, 1, 0] {
        pipe.send(&[tag]);
        pipe.send(&img0.data);
    }
    pipe.eof();
    let f0 = pipe.next();
    let f1 = pipe.next();
    let f2 = pipe.next();
    let done = pipe.next();
    assert_eq!(
        (&f0["source_frame"], &f1["source_frame"], &f2["source_frame"]),
        (&json!(0), &json!(2), &json!(4))
    );
    assert_eq!((&f0["clip_index"], &f1["clip_index"], &f2["clip_index"]), (&json!(0), &json!(0), &json!(1)));
    assert!(
        varr(&f2["boxes"]).iter().all(|b| b["hits"].as_u64() == Some(1)),
        "reset on skipped frame 3: {f2}"
    );
    assert_match(&done, json!({"event": "done", "frames": 3, "source_frames": 5, "vid_stride": 2}));
    pipe.finish(0);

    // 4. `--batch 2` flushes across clip resets without mixing clips and flushes pending frame before a fatal truncation.
    let mut pipe = tracking_stream(best, &["--batch", "2"], &[]);
    for tag in [0u8, 1, 0] {
        pipe.send(&[tag]);
        pipe.send(&img0.data);
    }
    pipe.eof();
    let b0 = pipe.next();
    let b1 = pipe.next();
    let b2 = pipe.next();
    let bdone = pipe.next();
    assert_eq!((&b0["clip_index"], &b1["clip_index"], &b2["clip_index"]), (&json!(0), &json!(1), &json!(1)));
    assert!(varr(&b1["boxes"]).iter().all(|b| b["hits"].as_u64() == Some(1)), "batch clip reset: {b1}");
    assert_match(&bdone, json!({"event": "done", "frames": 3, "batch": 2}));
    pipe.finish(0);

    // 5. Empty stdin finishes cleanly with 0 frames.
    let mut empty = stream(best, &["--stdin-rgb24", "32x32"]);
    empty.eof();
    assert_match(
        &empty.next(),
        json!({"event": "done", "frames": 0, "source_frames": 0, "stopped_early": false, "stop_reason": "eof"}),
    );
    empty.finish(0);
}

#[test]
fn predict_stream_errors_closed_reader_and_describe() {
    let tiny = tiny_run();
    let best = &tiny.best;

    // 1. Truncated untagged RGB24 frame fails after emitting the complete preceding frame.
    let mut pipe = stream(best, &["--stdin-rgb24", "2x1"]);
    pipe.send(&[7u8; 11]);
    pipe.eof();
    assert_match(&pipe.next(), json!({"event": "prediction", "frame": 0, "source_frame": 0}));
    let err = pipe.next();
    assert_eq!(err["error"]["code"], "image_decode_failed");
    let msg = vs(&err["error"]["message"]);
    assert!(msg.contains("frame 1") && msg.contains("5 of 6"), "{msg}");
    pipe.finish(1);

    // 2. Invalid reset tag and lone tag byte fail with image_decode_failed.
    for payload in [&[1u8][..], &[2, 0, 0, 0, 0, 0, 0]] {
        let mut pipe = stream(best, &["--stdin-rgb24", "2x1", "--reset-tags"]);
        pipe.send(payload);
        pipe.eof();
        assert_eq!(pipe.next()["error"]["code"], "image_decode_failed");
        pipe.finish(1);
    }

    // 3. Closed stdout reader terminates live producer instead of hanging on open stdin.
    assert_closed_reader(&mut predict_cmd(best));

    // 4. Upfront argument validation before opening the model.
    for flags in [
        "",
        "--stdin-rgb24 32",
        "--stdin-rgb24 0x32",
        "--stdin-rgb24 32x8193",
        "--stdin-rgb24 32x32 a.jpg",
        "--reset-tags a.jpg",
        "a.jpg http://127.0.0.1:9/live.mjpeg",
        "ftp://127.0.0.1/live.mjpeg",
    ] {
        run_err(&["predict", "--model", "missing.folo"], flags, 2, "usage");
    }
    for (flags, needle) in
        [("--vid-stride 0 a.jpg", "--vid-stride"), ("--max-frames 0 a.jpg", "--max-frames")]
    {
        let e = run_err(&["predict", "--model", "missing.folo"], flags, 2, "invalid_config");
        assert!(vs(&e["message"]).contains(needle), "{e}");
    }

    // 5. `folo describe predict` exposes streaming bounds, requires, and input group.
    let desc = run_last(&["describe", "predict"], "");
    let args = varr(&desc["args"]);
    let arg = |name: &str| args.iter().find(|a| a["name"] == name).unwrap();
    assert_eq!(arg("vid_stride")["bounds"], json!({ "minimum": 1 }));
    assert_eq!(arg("max_frames")["bounds"], json!({ "minimum": 1 }));
    assert_eq!(arg("reset_tags")["requires"], json!(["--stdin-rgb24"]));
    assert!(
        varr(&desc["groups"])
            .iter()
            .any(|g| g["name"] == "input" && g["required"] == true && g["exclusive"] == true),
        "{}",
        desc["groups"]
    );
}

#[test]
fn predict_http_mjpeg_loopback_stream_stride_track_thresholds_and_errors() {
    let tiny = tiny_run();
    let best = &tiny.best;
    let img = read_image(&first_file(&tiny.images)).unwrap();
    let jpg = encode(&img, ImageFormat::Jpeg(90)).unwrap();

    let root = TestDir::new("cli-predict-mjpeg");
    let cal_path = root.join("thresholds.json");
    run_last(
        &["val", "--model", s(best), "--data", s(&tiny.data), "--save-thresholds", s(&cal_path)],
        "--workers 1 --imgsz 64 --preset balanced",
    );

    // 1. Loopback MJPEG with Content-Length, credentials in URL (redacted), --vid-stride, --max-frames, --track, --thresholds, --save.
    let mut body = Vec::new();
    for _ in 0..5 {
        body.extend_from_slice(
            format!("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", jpg.len())
                .as_bytes(),
        );
        body.extend_from_slice(&jpg);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--frame--\r\n");
    let mut resp = b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nConnection: close\r\n\r\n".to_vec();
    resp.extend_from_slice(&body);
    let (raw_url, srv) = spawn_http_once(resp);
    let authed_url = format!(
        "{}?fps=30&pwd=topsecret&token=tok_abc",
        raw_url.replacen("http://", "http://cam:topsecret@", 1)
    );
    let expected_redacted =
        format!("{}?fps=30&pwd=***&token=***", raw_url.replacen("http://", "http://***@", 1));

    let saved = root.join("mjpeg-saved");
    let lines = run_ok(
        &["predict", "--model", s(best), &authed_url, "--thresholds", s(&cal_path), "--save", s(&saved)],
        "--vid-stride 2 --max-frames 2 --track --track-high-thresh 0.001 --track-low-thresh 0.0005 --track-new-thresh 0.001 --track-min-hits 1",
    );
    srv.join().unwrap();

    let preds: Vec<_> = lines.iter().filter(|l| l["event"] == "prediction").collect();
    assert_eq!(preds.len(), 2);
    assert_eq!((&preds[0]["frame"], &preds[0]["source_frame"]), (&json!(0), &json!(0)));
    assert_eq!((&preds[1]["frame"], &preds[1]["source_frame"]), (&json!(1), &json!(2)));
    for (i, p) in preds.iter().enumerate() {
        assert_eq!(vs(&p["source"]), expected_redacted);
        assert!(!p.to_string().contains("topsecret"), "credentials leaked in {p}");
        assert_eq!((&p["width"], &p["height"]), (&json!(64), &json!(64)));
        assert!(
            Path::new(vs(&p["saved"])).is_file() && vs(&p["saved"]).ends_with(&format!("/frame_{i:06}.png"))
        );
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({
            "event": "done",
            "stream": true,
            "source": expected_redacted,
            "frames": 2,
            "vid_stride": 2,
            "max_frames": 2,
            "tracked": true,
            "stopped_early": false,
            "stop_reason": "max_frames",
        }),
    );
    assert!(
        done["thresholds"].is_object()
            && !done.to_string().contains("topsecret")
            && !done.to_string().contains("tok_abc")
    );

    // 1b. Single-image HTTP `image/jpeg` endpoint works end-to-end and malformed redirect Location redacts secrets.
    let mut single_resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        jpg.len()
    )
    .into_bytes();
    single_resp.extend_from_slice(&jpg);
    let (single_url, srv_single) = spawn_http_once(single_resp);
    let single_lines = run_ok(&["predict", "--model", s(best), &single_url], "--conf 0.01");
    srv_single.join().unwrap();
    assert_eq!(single_lines.iter().filter(|l| l["event"] == "prediction").count(), 1);
    assert_match(single_lines.last().unwrap(), json!({"event": "done", "frames": 1, "stop_reason": "eof"}));

    let (redir_url, srv_redir) = spawn_http_once(
        b"HTTP/1.1 302 Found\r\nLocation: http://admin:redirsecret@bad host/live.mjpeg\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec(),
    );
    let redir_err = run_err(&["predict", "--model", s(best), &redir_url], "", 1, "stream_error");
    srv_redir.join().unwrap();
    assert!(!redir_err.to_string().contains("redirsecret"), "redirect credentials leaked: {redir_err}");

    // 1c. Wrong multipart boundary in a non-empty response fails with `stream_error` instead of exiting 0.
    let mut wrong_resp =
        b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nConnection: close\r\n\r\n"
            .to_vec();
    wrong_resp.extend_from_slice(b"--other\r\nContent-Type: image/jpeg\r\n\r\n");
    wrong_resp.extend_from_slice(&jpg);
    wrong_resp.extend_from_slice(b"\r\n--other--\r\n");
    let (wrong_url, srv_wrong) = spawn_http_once(wrong_resp);
    run_err(&["predict", "--model", s(best), &wrong_url], "", 1, "stream_error");
    srv_wrong.join().unwrap();

    // 2. Boundary-delimited MJPEG (no Content-Length, `boundary=--cam`) with a corrupt middle frame skipped gracefully.
    let mut body2 = Vec::new();
    for payload in [&jpg[..], b"not-a-valid-jpeg", &jpg[..]] {
        body2.extend_from_slice(b"--cam\r\nContent-Type: image/jpeg\r\n\r\n");
        body2.extend_from_slice(payload);
        body2.extend_from_slice(b"\r\n");
    }
    body2.extend_from_slice(b"--cam--\r\n");
    let mut resp2 = b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=--cam\r\nConnection: close\r\n\r\n".to_vec();
    resp2.extend_from_slice(&body2);
    let (url2, srv2) = spawn_http_once(resp2);
    let lines2 = run_ok(&["predict", "--model", s(best), &url2], "--conf 0.01 --batch 2");
    srv2.join().unwrap();
    assert_eq!(lines2.iter().filter(|l| l["event"] == "prediction").count(), 2);
    // With `--batch 2`, frame 0's prediction must flush BEFORE frame 1's decode error.
    assert_eq!(lines2[0]["event"], "prediction");
    assert_eq!(lines2[0]["source_frame"], json!(0));
    assert_eq!(lines2[1]["event"], "error");
    assert_eq!(lines2[1]["error"]["code"], "image_decode_failed");
    assert_eq!(lines2[1]["source_frame"], json!(1));
    assert_eq!(lines2[2]["event"], "prediction");
    assert_eq!(lines2[2]["source_frame"], json!(2));
    assert_match(
        lines2.last().unwrap(),
        json!({"event": "done", "frames": 2, "source_frames": 3, "failed": 1}),
    );

    // 3. Oversized frame hits `payload_too_large` (exit 1).
    let mut resp3 = b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nConnection: close\r\n\r\n".to_vec();
    resp3.extend_from_slice(&body);
    let (url3, srv3) = spawn_http_once(resp3);
    let mut cmd3 = predict_cmd(best);
    cmd3.arg(&url3).env("FOLO_MJPEG_MAX_FRAME_BYTES", "64");
    let (code3, lines3, stderr3) = run_cmd_json(&mut cmd3);
    srv3.join().unwrap();
    assert_eq!(
        (code3, lines3.last().unwrap()["error"]["code"].as_str()),
        (1, Some("payload_too_large")),
        "{stderr3}"
    );

    // 4. Non-MJPEG Content-Type, HTTP 500, and read timeout all report `stream_error` (exit 1).
    let (url_html, srv_html) = spawn_http_once(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n<html>hi</html>".to_vec(),
    );
    run_err(&["predict", "--model", s(best), &url_html], "", 1, "stream_error");
    srv_html.join().unwrap();

    let (url_500, srv_500) = spawn_http_once(
        b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
    );
    run_err(&["predict", "--model", s(best), &url_500], "", 1, "stream_error");
    srv_500.join().unwrap();

    // Stalled server: sends headers + 1 byte, then holds socket open until client times out.
    let stall_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stall_url = format!("http://{}/stall.mjpeg", stall_listener.local_addr().unwrap());
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let stall_srv = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = stall_listener.accept() {
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n--frame\r\nContent-Length: 500\r\n\r\n",
            );
            let _ = stream.flush();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        }
    });
    let mut cmd_to = predict_cmd(best);
    cmd_to.arg(&stall_url).env("FOLO_STREAM_TIMEOUT_MS", "250");
    let (code_to, lines_to, stderr_to) = run_cmd_json(&mut cmd_to);
    let _ = done_tx.send(());
    stall_srv.join().unwrap();
    assert_eq!(
        (code_to, lines_to.last().unwrap()["error"]["code"].as_str()),
        (1, Some("stream_error")),
        "{stderr_to}"
    );

    // 5. Real SIGINT graceful stop on Unix emits valid `done` with `stopped_early: true`.
    #[cfg(unix)]
    {
        let slow_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let slow_url = format!("http://{}/slow.mjpeg", slow_listener.local_addr().unwrap());
        let jpg_clone = jpg.clone();
        let (stop_srv_tx, stop_srv_rx) = mpsc::channel::<()>();
        let slow_srv = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = slow_listener.accept() {
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n",
                );
                let hdr = format!(
                    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                    jpg_clone.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&jpg_clone);
                let _ = stream.write_all(b"\r\n");
                let _ = stream.flush();
                let _ = stop_srv_rx.recv_timeout(Duration::from_secs(10));
            }
        });
        let pipe = stream(best, &[&slow_url, "--conf", "0.01"]);
        pipe.interrupt_prediction();
        let _ = stop_srv_tx.send(());
        pipe.finish(0);
        slow_srv.join().unwrap();
    }
}

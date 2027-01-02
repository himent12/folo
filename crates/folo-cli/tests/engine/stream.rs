//! End-to-end deterministic CPU tests for `folo predict` streaming inputs:
//! `--stdin-rgb24`, `--reset-tags`, pure-Rust HTTP MJPEG loopback streams,
//! `--vid-stride`, `--max-frames`, `--every-frame`, `--track`, `--thresholds`, `--save`, and error codes.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use folo_data::{ImageFormat, encode, read_image};
use folo_test_support::TestDir;
use serde_json::json;

use super::common::{
    Cli, JsonPipe, assert_closed_reader, assert_match, events_of, http_response, s, spawn_http_once, varr,
    vf, vs, vu,
};
use super::{TRACK_FLAGS, first_file, predict_cmd, tiny_run};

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

fn mjpeg_once(response: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
    spawn_http_once("/stream.mjpeg", response)
}

fn mjpeg_resp(header_boundary: &str, part_boundary: &str, parts: &[&[u8]], with_len: bool) -> Vec<u8> {
    let mut resp = format!("HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary={header_boundary}\r\nConnection: close\r\n\r\n").into_bytes();
    for p in parts {
        resp.extend_from_slice(format!("--{part_boundary}\r\nContent-Type: image/jpeg\r\n").as_bytes());
        if with_len {
            resp.extend_from_slice(format!("Content-Length: {}\r\n", p.len()).as_bytes());
        }
        resp.extend_from_slice(b"\r\n");
        resp.extend_from_slice(p);
        resp.extend_from_slice(b"\r\n");
    }
    resp.extend_from_slice(format!("--{part_boundary}--\r\n").as_bytes());
    resp
}

fn send_tagged(pipe: &mut JsonPipe, tags: &[u8], data: &[u8]) {
    for &tag in tags {
        pipe.send(&[tag]);
        pipe.send(data);
    }
}

fn spawn_hold_server(
    path: &str,
    initial: Vec<u8>,
    rest: Vec<u8>,
    hold_secs: u64,
) -> (String, mpsc::Sender<()>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}{path}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.read(&mut [0u8; 1024]);
            let _ = stream.write_all(&initial);
            let _ = stream.flush();
            let _ = rx.recv_timeout(Duration::from_secs(hold_secs));
            let _ = stream.write_all(&rest);
        }
    });
    (url, tx, h)
}

#[test]
fn predict_stdin_rgb24_streams_incrementally_resets_tracks_and_errors() {
    let tiny = tiny_run();
    let (best, (val_files, img0, img1)) = (&tiny.best, tiny.validation_pair());

    // 1. Lockstep streaming matches file predict & saves annotated frames.
    let root = TestDir::new("cli-predict-stdin-rgb24");
    let mut pipe =
        stream(best, &["--conf", "0.001", "--stdin-rgb24", "64x64", "--save", s(&root.join("saved"))]);
    let mut streamed_boxes = Vec::new();
    for (idx, img) in [&img0, &img1].into_iter().enumerate() {
        let (a, b) = img.data.split_at(19);
        pipe.send(a);
        pipe.send(b);
        let rec = pipe.next();
        assert_match(
            &rec,
            json!({"event": "prediction", "frame": idx, "source_frame": idx, "source": "stdin", "width": 64, "height": 64}),
        );
        assert!(vf(&rec["timing"]["total_ms"]) > 0.0 && Path::new(vs(&rec["saved"])).is_file());
        streamed_boxes.push(rec["boxes"].clone());
    }
    pipe.eof();
    assert_match(
        &pipe.next(),
        json!({"event": "done", "stream": true, "source": "stdin", "frames": 2, "stop_reason": "eof"}),
    );
    assert!(!pipe.finish(0).contains("stdin#"));
    let file_lines = Cli::bare()
        .cpu()
        .with(&[best, &val_files[0], &val_files[1]])
        .lines("predict --model {0} {1} {2} --conf 0.001");
    assert_eq!((&streamed_boxes[0], &streamed_boxes[1]), (&file_lines[0]["boxes"], &file_lines[1]["boxes"]));

    // 2. `--reset-tags` + `--track` + `--max-frames` resets ByteTrack between clips.
    let mut pipe = tracking_stream(best, &[], &["--max-frames", "4"]);
    let recs: Vec<_> = [0u8, 0, 1, 0]
        .into_iter()
        .map(|tag| {
            pipe.send(&[tag]);
            pipe.send(&img0.data);
            pipe.next()
        })
        .collect();
    assert_match(
        &pipe.next(),
        json!({"event": "done", "frames": 4, "tracked": true, "stop_reason": "max_frames"}),
    );
    assert_eq!(
        recs.iter().map(|r| r["clip_index"].as_u64()).collect::<Vec<_>>(),
        [Some(0), Some(0), Some(1), Some(1)]
    );
    let id0 = vu(&varr(&recs[0]["boxes"])[0]["track_id"]);
    assert!(
        varr(&recs[1]["boxes"]).iter().any(|b| b["track_id"].as_u64() == Some(id0) && vu(&b["hits"]) >= 2)
            && varr(&recs[2]["boxes"]).iter().all(|b| b["hits"] == 1)
    );
    pipe.finish(0);

    // 3. `--vid-stride 2` latches reset on skipped frame; `--batch 2` flushes across clip reset; empty stdin finishes cleanly.
    let mut pipe = tracking_stream(best, &["--vid-stride", "2"], &[]);
    send_tagged(&mut pipe, &[0, 0, 0, 1, 0], &img0.data);
    pipe.eof();
    let (f0, f1, f2, done) = (pipe.next(), pipe.next(), pipe.next(), pipe.next());
    assert_eq!(
        (&f0["source_frame"], &f1["source_frame"], &f2["source_frame"], &f2["clip_index"]),
        (&json!(0), &json!(2), &json!(4), &json!(1))
    );
    assert_match(&done, json!({"event": "done", "frames": 3, "source_frames": 5, "vid_stride": 2}));
    pipe.finish(0);

    let mut pipe = tracking_stream(best, &["--batch", "2"], &[]);
    send_tagged(&mut pipe, &[0, 1, 0], &img0.data);
    pipe.eof();
    let (b0, b1, b2, bdone) = (pipe.next(), pipe.next(), pipe.next(), pipe.next());
    assert_eq!((&b0["clip_index"], &b1["clip_index"], &b2["clip_index"]), (&json!(0), &json!(1), &json!(1)));
    assert_match(&bdone, json!({"event": "done", "frames": 3, "batch": 2}));
    pipe.finish(0);

    let mut empty = stream(best, &["--stdin-rgb24", "32x32"]);
    empty.eof();
    assert_match(&empty.next(), json!({"event": "done", "frames": 0, "stop_reason": "eof"}));
    empty.finish(0);

    // 4. Truncated RGB24, invalid reset tags, closed stdout reader, upfront CLI validation, and `describe predict`.
    let mut pipe = stream(best, &["--stdin-rgb24", "2x1"]);
    pipe.send(&[7u8; 11]);
    pipe.eof();
    assert_match(&pipe.next(), json!({"event": "prediction", "frame": 0}));
    let err = pipe.next();
    assert!(err["error"]["code"] == "image_decode_failed" && vs(&err["error"]["message"]).contains("5 of 6"));
    pipe.finish(1);

    for payload in [&[1u8][..], &[2, 0, 0, 0, 0, 0, 0]] {
        let mut pipe = stream(best, &["--stdin-rgb24", "2x1", "--reset-tags"]);
        pipe.send(payload);
        pipe.eof();
        assert_eq!(pipe.next()["error"]["code"], "image_decode_failed");
        pipe.finish(1);
    }
    assert_closed_reader(&mut predict_cmd(best));

    let p = Cli::bare().cpu().sub("predict --model missing.folo");
    p.usages(&["--stdin-rgb24 32", "--reset-tags a.jpg", "ftp://127.0.0.1/live.mjpeg"]);
    p.bad_msgs(&[("--vid-stride", "--vid-stride 0 a.jpg")]);
}

#[test]
fn predict_http_mjpeg_loopback_stream_stride_track_thresholds_and_errors() {
    let tiny = tiny_run();
    let best = &tiny.best;
    let jpg = encode(&read_image(&first_file(&tiny.images)).unwrap(), ImageFormat::Jpeg(90)).unwrap();
    let t = tiny.cli("cli-predict-mjpeg");
    t.ok("val --model {0} --data {1} --save-thresholds @thresholds.json --workers 1 --imgsz 64 --preset balanced");

    // 1. Loopback MJPEG with secret redaction, stride, max-frames, track, thresholds, save.
    let resp = mjpeg_resp("frame", "frame", &[&jpg, &jpg, &jpg, &jpg, &jpg], true);
    let (raw_url, srv) = mjpeg_once(resp.clone());
    let authed_url = format!(
        "{}?fps=30&pwd=topsecret&token=tok_abc",
        raw_url.replacen("http://", "http://cam:topsecret@", 1)
    );
    let expected_redacted =
        format!("{}?fps=30&pwd=***&token=***", raw_url.replacen("http://", "http://***@", 1));
    let lines = t.lines(&format!("predict --model {{0}} {authed_url} --thresholds @thresholds.json --save @mjpeg-saved --every-frame --vid-stride 2 --max-frames 2 {}", TRACK_FLAGS.join(" ")));
    srv.join().unwrap();

    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 2);
    for (i, (p, sf)) in preds.iter().zip([0, 2]).enumerate() {
        assert_match(p, json!({"frame": i, "source_frame": sf, "source": expected_redacted}));
        assert!(!p.to_string().contains("topsecret") && Path::new(vs(&p["saved"])).is_file());
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({"event": "done", "stream": true, "source": expected_redacted, "frames": 2, "tracked": true, "stop_reason": "max_frames"}),
    );
    assert!(done["thresholds"].is_object() && !done.to_string().contains("tok_abc"));

    // Single-image JPEG, redacted bad redirect, wrong boundary, and corrupt middle frame skipping.
    let (s_url, s_srv) = mjpeg_once(http_response("200 OK", "image/jpeg", &jpg));
    assert_eq!(t.lines(&format!("predict --model {{0}} {s_url} --conf 0.01")).last().unwrap()["frames"], 1);
    s_srv.join().unwrap();

    let (r_url, r_srv) = mjpeg_once(b"HTTP/1.1 302 Found\r\nLocation: http://admin:redirsecret@bad host/live.mjpeg\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec());
    assert!(
        !t.err(1, "stream_error", &format!("predict --model {{0}} {r_url}"))
            .to_string()
            .contains("redirsecret")
    );
    r_srv.join().unwrap();

    let (w_url, w_srv) = mjpeg_once(mjpeg_resp("frame", "other", &[&jpg], false));
    t.err(1, "stream_error", &format!("predict --model {{0}} {w_url}"));
    w_srv.join().unwrap();

    let (u2, srv2) = mjpeg_once(mjpeg_resp("--cam", "cam", &[&jpg, b"not-a-valid-jpeg", &jpg], false));
    let l2 = t.lines(&format!("predict --model {{0}} {u2} --conf 0.01 --batch 2 --every-frame"));
    srv2.join().unwrap();
    assert_match(
        &l2[1],
        json!({"event": "error", "source_frame": 1, "error": {"code": "image_decode_failed"}}),
    );
    assert_match(l2.last().unwrap(), json!({"event": "done", "frames": 2, "source_frames": 3, "failed": 1}));

    // 2. Without --every-frame, live stream drops stale frames while aging tracks by the frame gap.
    let parts = vec![&jpg[..]; 301];
    let mut first = mjpeg_resp("frame", "frame", &parts, true);
    let rest =
        first.split_off(mjpeg_resp("frame", "frame", &parts[..101], true).len() - "--frame--\r\n".len());
    let (burst_url, send_rest, srv_burst) = spawn_hold_server("/burst.mjpeg", first, rest, 60);
    let pipe = stream(
        best,
        &[&[&burst_url[..], "--conf", "0.001", "--batch", "4", "--vid-stride", "2"], &TRACK_FLAGS[..]]
            .concat(),
    );
    let mut blines = vec![pipe.next()];
    send_rest.send(()).unwrap();
    while blines.last().unwrap()["event"] != "done" {
        blines.push(pipe.next());
    }
    let stderr = pipe.finish(0);
    srv_burst.join().unwrap();
    let bpreds = events_of(&blines, "prediction");
    let used: Vec<u64> = bpreds.iter().map(|p| vu(&p["source_frame"])).collect();
    assert!(used.is_sorted_by(|a, b| a < b) && used.last() == Some(&300) && used.len() < 151);
    let bdone = blines.last().unwrap();
    assert!(bdone.get("batch").is_none() && vu(&bdone["dropped"]) == 151 - used.len() as u64);
    let ages = |p: &serde_json::Value| -> BTreeMap<u64, u64> {
        varr(&p["boxes"]).iter().map(|b| (vu(&b["track_id"]), vu(&b["age"]))).collect()
    };
    let mut compared = 0;
    for (pair, frames) in bpreds.windows(2).zip(used.windows(2)) {
        let (before, after) = (ages(pair[0]), ages(pair[1]));
        for (id, age) in before.iter().filter(|(id, _)| after.contains_key(id)) {
            assert_eq!(after[id] - age, frames[1] - frames[0]);
            compared += 1;
        }
    }
    assert!(
        compared > 0
            && stderr.contains("--every-frame uses all of them")
            && stderr.contains("--batch has no effect on it")
    );

    // 3. Oversized frame, HTTP 500, read timeout, and Unix SIGINT.
    let (u3, srv3) = mjpeg_once(resp);
    t.sub("predict --model {0}").env("FOLO_MJPEG_MAX_FRAME_BYTES", "64").err(1, "payload_too_large", &u3);
    srv3.join().unwrap();
    let (u5, s5) = mjpeg_once(http_response("500 Internal Server Error", "text/plain", b""));
    t.err(1, "stream_error", &format!("predict --model {{0}} {u5}"));
    s5.join().unwrap();
    let (stall_url, done_tx, stall_srv) = spawn_hold_server("/stall.mjpeg", b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n--frame\r\nContent-Length: 500\r\n\r\n".to_vec(), Vec::new(), 5);
    t.sub("predict --model {0}").env("FOLO_STREAM_TIMEOUT_MS", "250").err(1, "stream_error", &stall_url);
    let _ = done_tx.send(());
    stall_srv.join().unwrap();

    #[cfg(unix)]
    {
        let mut initial = format!("HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", jpg.len()).into_bytes();
        initial.extend_from_slice(&jpg);
        initial.extend_from_slice(b"\r\n");
        let (slow_url, stop_tx, slow_srv) = spawn_hold_server("/slow.mjpeg", initial, Vec::new(), 10);
        let pipe = stream(best, &[&slow_url, "--conf", "0.01"]);
        pipe.interrupt_prediction();
        let _ = stop_tx.send(());
        pipe.finish(0);
        slow_srv.join().unwrap();
    }
}

//! Incremental RGB24 detection on real OS pipes.

use std::path::Path;

use serde_json::json;

use crate::common::{
    Cli, JsonPipe, assert_closed_reader, assert_contains_all, assert_match, folo_cmd, s, varr, vs,
};

fn detect(model: &Path) -> std::process::Command {
    let mut cmd = folo_cmd();
    cmd.args(["omni", "detect", "--json", "--model", s(model), "--device", "cpu"]);
    cmd
}

fn stream(model: &Path, flags: &str) -> JsonPipe {
    JsonPipe::start(detect(model).args(["--conf", "0.001"]).args(flags.split_whitespace()))
}

fn finish(pipe: JsonPipe) {
    let logs = pipe.finish(0);
    assert!(!logs.contains("  anticipate +") && !logs.contains("  frame "), "{logs}");
}

#[test]
fn each_frame_arrives_before_eof_and_matches_directory_detection() {
    let t = Cli::omni("cli-omni-stream", "tiny.folo", "arena");
    let frames = t.join("frames");
    std::fs::create_dir(&frames).unwrap();
    let mut pipe = stream(&t.join("tiny.folo"), "--stdin-rgb24 37x23 --anticipate 1");
    let mut received = Vec::new();
    for idx in 0..2 {
        let image =
            image::RgbImage::from_fn(37, 23, |x, y| image::Rgb([(x * 7) as u8, (y * 11) as u8, 255 * idx]));
        image.save(frames.join(format!("{idx}.png"))).unwrap();
        let (a, b) = image.as_raw().split_at(17);
        pipe.send(a);
        pipe.send(b);
        let mut frame = pipe.next();
        assert_match(
            &frame,
            json!({"event":"frame", "frame_index":idx, "image":[37,23], "used_prior":idx == 1}),
        );
        assert!(!varr(&frame["detections"]).is_empty());
        frame.as_object_mut().unwrap().remove("step_ms");
        received.push(frame);
    }
    pipe.eof();
    let (forecast, done) = (pipe.next(), pipe.next());
    assert_match(&done, json!({"event":"done","source":"stdin","mode":"temporal","frames":2}));
    assert_eq!(done["anticipate_horizon"], 1);
    finish(pipe);

    let mut files =
        t.lines("omni detect --model @tiny.folo --frames @frames --device cpu --conf 0.001 --anticipate 1");
    for f in &mut files[..2] {
        f.as_object_mut().unwrap().remove("step_ms");
    }
    assert_eq!((received.as_slice(), &forecast), (&files[..2], &files[2]));
    assert_eq!(
        (&done["total_detections"], &done["detections"]),
        (&files[3]["total_detections"], &files[3]["detections"])
    );
}

#[test]
fn tagged_reset_starts_a_fresh_clip_and_limit_finishes_with_stdin_open() {
    let t = Cli::omni("cli-omni-reset", "tiny.folo", "arena");
    let mut pipe = stream(&t.join("tiny.folo"), "--stdin-rgb24 32x32 --reset-tags --max-frames 4 --seed 23");
    let mut frames = Vec::new();
    for (idx, tag) in [0, 0, 1, 0].into_iter().enumerate() {
        pipe.send(&[tag]);
        pipe.send(&[if idx % 2 == 0 { 120 } else { 240 }; 32 * 32 * 3]);
        let mut frame = pipe.next();
        assert_match(&frame, json!({"event":"frame","frame_index":idx,"used_prior":idx % 2 == 1}));
        frame.as_object_mut().unwrap().remove("frame_index");
        frame.as_object_mut().unwrap().remove("step_ms");
        frames.push(frame);
    }
    assert_eq!(frames[..2], frames[2..]);
    assert_match(&pipe.next(), json!({"event":"done","frames":4}));
    finish(pipe);
}

#[test]
fn partial_frames_and_invalid_tags_fail_without_done() {
    let t = Cli::omni("cli-omni-truncated", "tiny.folo", "arena");
    let model = t.join("tiny.folo");
    let mut pipe = stream(&model, "--stdin-rgb24 2x1");
    pipe.send(&[1; 11]);
    pipe.eof();
    assert_match(&pipe.next(), json!({"event":"frame","frame_index":0}));
    let error = pipe.next();
    assert_eq!(error["error"]["code"], "image_decode_failed");
    assert_contains_all(vs(&error["error"]["message"]), &["frame 1", "5 of 6"]);
    pipe.finish(1);

    for record in [&[1][..], &[2, 0, 0, 0, 0, 0, 0]] {
        let mut pipe = stream(&model, "--stdin-rgb24 2x1 --reset-tags");
        pipe.send(record);
        pipe.eof();
        assert_eq!(pipe.next()["error"]["code"], "image_decode_failed");
        pipe.finish(1);
    }
}

#[test]
fn empty_stdin_finishes_without_a_forecast() {
    let t = Cli::omni("cli-omni-empty", "tiny.folo", "arena");
    let v = t.ok("omni detect --model @tiny.folo --device cpu --stdin-rgb24 32x32 --anticipate 1");
    assert_match(&v, json!({"event":"done","frames":0,"anticipate_horizon":0,"anticipated":[]}));
}

#[test]
fn invalid_stream_options_fail_before_opening_the_model() {
    Cli::bare().usages(&[
        "omni detect --model missing.folo --stdin-rgb24 32",
        "omni detect --model missing.folo --stdin-rgb24 0x32",
        "omni detect --model missing.folo --stdin-rgb24 32x8193",
        "omni detect --model missing.folo --stdin-rgb24 4294967295x4294967295",
        "omni detect --model missing.folo --stdin-rgb24 32x32 --image a.png",
        "omni detect --model missing.folo --stdin-rgb24 32x32 --split train",
        "omni detect --model missing.folo --frames dir --reset-tags",
    ]);
}

#[test]
fn closed_reader_stops_live_detection_before_eof() {
    let t = Cli::omni("cli-omni-closed-reader", "tiny.folo", "arena");
    assert_closed_reader(&mut detect(&t.join("tiny.folo")));
}

//! Incremental RGB24 detection on real OS pipes.

use serde_json::json;

use crate::common::{Cli, JsonPipe, assert_closed_reader, assert_contains_all, assert_match, varr, vs};

fn stream(t: &Cli, flags: &str) -> JsonPipe {
    JsonPipe::start(&mut t.cmd(&format!("--conf 0.001 {flags}"), true))
}

fn finish(pipe: JsonPipe) {
    let logs = pipe.finish(0);
    assert!(!logs.contains("  anticipate +") && !logs.contains("  frame "), "{logs}");
}

#[test]
fn omni_stream_frames_reset_empty_and_errors() {
    let t = Cli::omni("cli-omni-stream", "tiny.folo", "arena")
        .prefix("omni detect --model @tiny.folo --device cpu");

    // 1. Streaming frames match directory detection and arrive before EOF.
    let frames = t.join("frames");
    std::fs::create_dir(&frames).unwrap();
    let mut pipe = stream(&t, "--stdin-rgb24 37x23 --anticipate 1");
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
            json!({"event":"frame","frame_index":idx,"image":[37,23],"used_prior":idx == 1}),
        );
        assert!(!varr(&frame["detections"]).is_empty());
        frame.as_object_mut().unwrap().remove("step_ms");
        received.push(frame);
    }
    pipe.eof();
    let (forecast, done) = (pipe.next(), pipe.next());
    assert_match(
        &done,
        json!({"event":"done","source":"stdin","mode":"temporal","frames":2,"anticipate_horizon":1}),
    );
    finish(pipe);
    let mut files = t.lines("--frames @frames --conf 0.001 --anticipate 1");
    for f in &mut files[..2] {
        f.as_object_mut().unwrap().remove("step_ms");
    }
    assert_eq!((received.as_slice(), &forecast), (&files[..2], &files[2]));
    assert_eq!(
        (&done["total_detections"], &done["detections"]),
        (&files[3]["total_detections"], &files[3]["detections"])
    );

    // 2. `--reset-tags` starts a fresh clip and `--max-frames` finishes with stdin still open.
    let mut pipe = stream(&t, "--stdin-rgb24 32x32 --reset-tags --max-frames 4 --seed 23");
    let mut f_list = Vec::new();
    for (idx, tag) in [0, 0, 1, 0].into_iter().enumerate() {
        pipe.send(&[tag]);
        pipe.send(&[if idx % 2 == 0 { 120 } else { 240 }; 32 * 32 * 3]);
        let mut frame = pipe.next();
        assert_match(&frame, json!({"event":"frame","frame_index":idx,"used_prior":idx % 2 == 1}));
        frame.as_object_mut().unwrap().remove("frame_index");
        frame.as_object_mut().unwrap().remove("step_ms");
        f_list.push(frame);
    }
    assert_eq!(f_list[..2], f_list[2..]);
    assert_match(&pipe.next(), json!({"event":"done","frames":4}));
    finish(pipe);

    // 3. Empty stdin, partial frame, invalid reset tag, and CLI usage errors.
    assert_match(
        &t.ok("--stdin-rgb24 32x32 --anticipate 1"),
        json!({"event":"done","frames":0,"anticipate_horizon":0,"anticipated":[]}),
    );

    let mut pipe = stream(&t, "--stdin-rgb24 2x1");
    pipe.send(&[1; 11]);
    pipe.eof();
    assert_match(&pipe.next(), json!({"event":"frame","frame_index":0}));
    let err = pipe.next();
    assert!(err["error"]["code"] == "image_decode_failed");
    assert_contains_all(vs(&err["error"]["message"]), &["frame 1", "5 of 6"]);
    pipe.finish(1);

    let mut p = stream(&t, "--stdin-rgb24 2x1 --reset-tags");
    p.send(&[2, 0, 0, 0, 0, 0, 0]);
    p.eof();
    assert_eq!(p.next()["error"]["code"], "image_decode_failed");
    p.finish(1);
    Cli::bare().prefix("omni detect --model missing.folo").usages(&[
        "--stdin-rgb24 32",
        "--stdin-rgb24 32x32 --image a.png",
        "--frames dir --reset-tags",
    ]);

    // 4. Closed stdout reader stops live detection before EOF.
    assert_closed_reader(&mut t.cmd("", true));
}

//! Everyday options of `folo predict`: class filters, class-agnostic NMS, label and crop files, globs, webcams
//! and image URLs.

use std::io::{Read, Write};
use std::path::Path;

use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{
    Cli, DirLink, assert_match, assert_no_temp_files, assert_omits, events_of, http_response, s,
    spawn_http_once, tiny_model, varr, vf, vs, vu,
};
use super::video::FakeFfmpeg;
use super::{TRACK_FLAGS, tiny_run};

const CLASSES: [&str; 3] = ["person", "traffic light", "a/b"];

fn fixture(tag: &str) -> Cli {
    let t = Cli::new(tag).cpu();
    let model = tiny_model(&CLASSES, Some(64), 3);
    let mut one_stride = [-20.0f32; 64];
    (0..4).for_each(|side| one_stride[side * 16 + 1] = 20.0);
    let guard = folo_core::no_grad();
    for level in &model.head.levels {
        level
            .box_branch
            .out
            .bias
            .as_ref()
            .unwrap()
            .copy_from(&folo_core::Tensor::from_vec(one_stride.to_vec(), [64]).unwrap())
            .unwrap();
    }
    drop(guard);
    model.save(t.join("model.folo")).unwrap();
    std::fs::create_dir_all(t.join("in/sub")).unwrap();
    let pixel = |x: u32, y: u32| image::Rgb([(x * 4) as u8, (y * 4) as u8, ((x * 7) ^ (y * 5)) as u8]);
    for name in ["in/a.png", "in/sub/b.png"] {
        image::RgbImage::from_fn(64, 64, pixel).save(t.join(name)).unwrap();
    }
    t
}

fn class_ids(record: &Value) -> Vec<u64> {
    varr(&record["boxes"]).iter().map(|b| vu(&b["class"])).collect()
}

fn has_rivals(record: &Value) -> bool {
    let boxes = varr(&record["boxes"]);
    let overlap = |a: &Value, b: &Value| {
        let [a, b] = [a, b].map(|v| ["x1", "y1", "x2", "y2"].map(|k| vf(&v[k])));
        let side = |lo: usize, hi: usize| (a[hi].min(b[hi]) - a[lo].max(b[lo])).max(0.);
        let area = |r: [f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
        let both = side(0, 2) * side(1, 3);
        both / (area(a) + area(b) - both)
    };
    boxes
        .iter()
        .enumerate()
        .any(|(i, a)| boxes[i + 1..].iter().any(|b| a["class"] != b["class"] && overlap(a, b) > 0.701))
}

#[test]
fn classes_filter_and_agnostic_nms_across_modes() {
    let t = fixture("cli-predict-classes");
    let p = t.sub("predict --model @model.folo --conf 0 --multi-label");
    let all = p.lines("@in");
    assert!((0..3).all(|id| class_ids(&all[0]).contains(&id)));
    assert_omits(all.last().unwrap(), &["classes", "agnostic_nms", "labels_saved_to", "crops_saved_to"]);

    let track = format!("@in {}", TRACK_FLAGS.join(" "));
    let filtered = p.sub("--classes 2,PERSON --classes 0");
    for rest in ["@in/a.png", "@in --batch 2", "@in --tta", "@in --tile 48", &track] {
        let lines = filtered.lines(rest);
        assert!(events_of(&lines, "prediction").iter().all(|r| {
            let ids = class_ids(r);
            !ids.is_empty() && ids.iter().all(|id| *id != 1)
        }));
        assert_eq!(lines.last().unwrap()["classes"], json!([0, 2]));
    }

    let lines = p.lines("@in/a.png --classes 2 --save @out --save-txt --save-crop");
    let labels = std::fs::read_to_string(t.join("out/labels/a.txt")).unwrap();
    assert!(
        labels.lines().all(|l| l.starts_with("2 "))
            && std::fs::read_dir(t.join("out/crops/a_b")).unwrap().count() == varr(&lines[0]["boxes"]).len()
    );
    for (bad, needle) in
        [("dog", "`dog` is not a class"), ("0,3", "`3` is not a class"), ("0,,1", "empty entry")]
    {
        let e = p.err_msg(2, "usage", needle, &format!("@in --classes {bad}"));
        assert!(bad == "0,,1" || vs(&e["hint"]).contains("1 traffic light"));
    }

    // Class-agnostic NMS across single, tta-hflip, tta, tile, and val.
    for rest in ["", "--tta-hflip", "--tile 48 --tile-merge iou"] {
        let (kept, sup) =
            (p.lines(&format!("@in/a.png {rest}")), p.lines(&format!("@in/a.png {rest} --agnostic-nms")));
        assert!(
            has_rivals(&kept[0])
                && !varr(&sup[0]["boxes"]).is_empty()
                && !has_rivals(&sup[0])
                && sup[1]["agnostic_nms"] == true
        );
    }
    let tiny = tiny_run().cli("cli-val-agnostic");
    tiny.ok("dataset convert {1} @coco --to coco");
    let v = tiny.sub("val --model {0} --data @coco --workers 1 --coco --conf 0");
    let (plain, agnostic) = (v.ok(""), v.ok("--agnostic-nms"));
    assert!(
        vu(&agnostic["coco"]["detections"]) > 0
            && vu(&agnostic["coco"]["detections"]) < vu(&plain["coco"]["detections"])
    );
}

#[test]
fn labels_crops_and_sidecar_overwrite_protection() {
    let t = fixture("cli-predict-sidecars");
    std::fs::write(t.join("in/bad.jpg"), b"not an image").unwrap();
    let source = folo_data::read_image(&t.join("in/a.png")).unwrap();
    let cmd = "predict --model @model.folo @in --conf 0 --max-det 5 --save-txt --save-crop";

    for (out, rest) in [("one", "--save-conf"), ("batched", "--batch 3")] {
        let lines = t.lines(&format!("{cmd} --save @{out} {rest}"));
        let done = lines.last().unwrap();
        assert!(vs(&done["labels_saved_to"]).ends_with(&format!("{out}/labels")) && done["failed"] == 1);
        for (record, stem) in events_of(&lines, "prediction").iter().zip(["a", "sub/b"]) {
            let boxes = varr(&record["boxes"]);
            let text = std::fs::read_to_string(vs(&record["labels"])).unwrap();
            assert_eq!(text.lines().count(), boxes.len());
            for (line, found) in text.lines().zip(boxes) {
                let n: Vec<f64> = line.split(' ').map(|v| v.parse().unwrap()).collect();
                assert_eq!((n.len(), n[0]), (if rest == "--save-conf" { 6 } else { 5 }, vf(&found["class"])));
            }
            for (i, (crop, found)) in varr(&record["crops"]).iter().zip(boxes).enumerate() {
                let folder = ["person", "traffic light", "a_b"][vu(&found["class"]) as usize];
                assert!(vs(crop).ends_with(&format!("{out}/crops/{folder}/{stem}_{i}.png")));
                let saved = folo_data::read_image(Path::new(vs(crop))).unwrap();
                assert_eq!(
                    saved.pixel(0, 0),
                    source.pixel(vf(&found["x1"]).floor() as u32, vf(&found["y1"]).floor() as u32)
                );
            }
        }
        assert!(!t.join(out).join("labels/bad.txt").exists());
        assert_no_temp_files(&t.join(out).join("labels"));
    }

    // Blocked crop path preserves existing label; empty boxes still write empty label file.
    std::fs::write(t.join("one/labels/a.txt"), b"old").unwrap();
    let blocked = vs(&t.lines(&format!("{cmd} --save @other"))[0]["crops"][1]).replace("/other/", "/one/");
    std::fs::remove_file(&blocked).unwrap();
    std::fs::create_dir(&blocked).unwrap();
    t.err_msg(1, "io_error", "a folder has this name", &format!("{cmd} --save @one"));
    assert_eq!(std::fs::read(t.join("one/labels/a.txt")).unwrap(), b"old");

    let p = t.sub("predict --model @model.folo");
    let lines = p.lines("@in/a.png --conf 1 --save @none --save-txt --save-crop");
    assert!(
        std::fs::read(t.join("none/labels/a.txt")).unwrap().is_empty()
            && lines[0]["crops"] == json!([])
            && !t.join("none/crops").exists()
    );
    p.sub("@in").usages(&["--save-txt", "--save-crop", "--save-conf --save @x"]);

    // Sidecars/annotated images never overwrite input depth maps or labels.
    for d in ["set/images", "set/depths", "set/labels", "out_lnk"] {
        std::fs::create_dir_all(t.join(d)).unwrap();
    }
    std::fs::copy(t.join("in/a.png"), t.join("set/images/x.png")).unwrap();
    image::GrayImage::from_pixel(64, 64, image::Luma([1])).save(t.join("set/depths/x.png")).unwrap();
    std::fs::write(t.join("set/labels/x.txt"), b"0 0.5 0.5 1 1\n").unwrap();

    let _lnk = DirLink::new(&t.join("set/depths"), t.join("to-depths"));
    t.err_msg(
        2,
        "usage",
        "would overwrite the depth map of",
        "predict --model @model.folo @set/images --save @to-depths",
    );
    let _lbl_lnk = DirLink::new(&t.join("set/labels"), t.join("out_lnk/labels"));
    t.err_msg(
        2,
        "usage",
        "would overwrite the label file of",
        "predict --model @model.folo @set/images/x.png --conf 0 --max-det 1 --save @out_lnk --save-txt",
    );
    assert_eq!(std::fs::read(t.join("set/labels/x.txt")).unwrap(), b"0 0.5 0.5 1 1\n");
}

#[test]
fn globs_empty_folders_and_webcam_via_ffmpeg() {
    let t = fixture("cli-predict-glob");
    let p = t.sub("predict --model @model.folo");
    for name in ["in/c10.png", "in/c2.png"] {
        std::fs::copy(t.join("in/a.png"), t.join(name)).unwrap();
    }
    std::fs::write(t.join("in/notes.txt"), b"no image").unwrap();
    let names = |spec: &str| {
        events_of(&p.lines(spec), "prediction")
            .into_iter()
            .map(|r| vs(&r["file"]).split_once("/in/").unwrap().1.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(names("@in/*.png"), ["a.png", "c10.png", "c2.png"]);
    assert_eq!(names("@in/**/*.png --max-frames 9"), ["a.png", "c10.png", "c2.png", "sub/b.png"]);
    p.err_msg(3, "path_not_found", "nothing matches the pattern", "@in/*.jpg");
    p.err_msg(3, "path_not_found", "no image or video file", "@in/*.txt");
    p.usage("@in/*.png --save @in");

    std::fs::create_dir(t.join("none")).unwrap();
    assert!(
        vs(&p.err_msg(3, "path_not_found", "no images found in ", "@none")["message"]).ends_with("/none")
    );
    std::fs::write(t.join("data.yaml"), "train: in\nval: gone\nnames: [a]\n").unwrap();
    assert!(
        vs(&t.err_msg(
            1,
            "invalid_dataset",
            "has no val images",
            "val --model @model.folo --data @data.yaml"
        )["message"])
        .ends_with("val path \"gone\" does not exist")
    );

    // Webcam index via fake ffmpeg.
    let tiny = tiny_run();
    let (_, img0, img1) = tiny.validation_pair();
    let root = TestDir::new("cli-predict-webcam");
    let fake = FakeFfmpeg::create(&root);
    let (frames, log) = (root.join("frames.rgb24"), root.join("webcam.log"));
    std::fs::write(&frames, [&img0.data[..], &img1.data[..], &img0.data[..]].concat()).unwrap();
    let listing =
        "[dshow @ 01] \"First\" (video)\n[dshow @ 01] \"Desk Camera\" (video)\n[dshow @ 01] \"Mic\" (audio)";
    let cam = fake.cli_video(&root, &tiny.best, &frames).env("FAKE_FFMPEG_PROBE_STDERR", listing);
    let lines = cam.sub("").env("FAKE_FFMPEG_LOG", s(&log)).lines(
        "1 --every-frame --max-frames 2 --conf 0.001 --classes square --save @out --save-txt --save-crop",
    );
    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 2);
    assert_match(
        lines.last().unwrap(),
        json!({"source": "webcam:1", "frames": 2, "stop_reason": "max_frames", "classes": [1]}),
    );
    let want = if cfg!(windows) {
        "-f dshow -i video=Desk Camera"
    } else if cfg!(target_os = "macos") {
        "-f avfoundation -framerate 30 -i 1:none"
    } else {
        "-f v4l2 -i /dev/video1"
    };
    let decode =
        std::fs::read_to_string(&log).unwrap().lines().find(|l| l.contains("pipe:1")).unwrap().to_owned();
    assert!(decode.contains(want) && !decode.contains("-protocol_whitelist"));
    if cfg!(windows) {
        cam.err_msg(3, "path_not_found", "0 First, 1 Desk Camera", "2");
    }
    tiny.bare().usage("predict --model {0} 0 {2}");
}

#[test]
fn cut_off_jpegs_and_image_urls() {
    let t = fixture("cli-predict-urls");
    let p = t.sub("predict --model @model.folo --conf 0 --max-det 3");
    let image = folo_data::read_image(&t.join("in/a.png")).unwrap();
    let jpeg = folo_data::encode(&image, folo_data::ImageFormat::Jpeg(95)).unwrap();
    let half = &jpeg[..jpeg.len() / 2];
    std::fs::create_dir_all(t.join("cut")).unwrap();
    for (name, bytes) in [
        ("a_whole.jpg", jpeg.as_slice()),
        ("b_no_end.jpg", &jpeg[..jpeg.len() - 2]),
        ("c_half.jpg", half),
        ("d_broken.jpg", b"not an image"),
    ] {
        std::fs::write(t.join("cut").join(name), bytes).unwrap();
    }
    let (lines, human) = p.both("@cut --batch 2");
    let records = events_of(&lines, "prediction");
    assert_eq!(records.iter().map(|r| r.get("truncated").is_some()).collect::<Vec<_>>(), [false, true, true]);
    assert_match(lines.last().unwrap(), json!({"images": 3, "failed": 1, "truncated": 2}));
    assert!(human.contains("c_half.jpg ends too early") && human.contains(", 1 unreadable, 2 cut off; mean"));

    // Truncated JPEG over HTTP + secret redaction + path sanitization + budget-ms probe + error cases.
    let (t_url, t_srv) = spawn_http_once("/cam.jpg?token=tok9", http_response("200 OK", "image/jpeg", half));
    let (t_lines, t_human) = p.both(&t_url);
    t_srv.join().unwrap();
    assert!(t_lines[0]["truncated"] == true && t_human.contains("/cam.jpg?token=*** ends too early"));

    let png = std::fs::read(t.join("in/a.png")).unwrap();
    let local = p.lines("@in/a.png");
    let (url, server) =
        spawn_http_once("/x/%2e%2e%2Fcam.png?token=tok9", http_response("200 OK", "image/png", &png));
    let (lines, human) = p.both(&format!("{url} @in/a.png --save @out --save-txt --save-crop"));
    server.join().unwrap();
    assert!(
        !human.contains("tok9")
            && lines[0]["boxes"] == local[0]["boxes"]
            && t.join("out/.._cam.png").is_file()
            && !t.join("cam.png").exists()
    );

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let s_url = format!("http://{}/s.png?X-Amz-Signature=sig7#frag6", listener.local_addr().unwrap());
    let resp = http_response("200 OK", "image/png", &png);
    let srv = std::thread::spawn(move || {
        for _ in 0..2 {
            let mut st = listener.accept().unwrap().0;
            let _ = st.read(&mut [0; 2048]);
            st.write_all(&resp).unwrap();
        }
    });
    let (lines, human) = p.both(&format!("{s_url} --budget-ms 100000"));
    srv.join().unwrap();
    assert!(
        lines[0]["profile"]["probe_source"] == "image" && !human.contains("sig7") && !human.contains("frag6")
    );

    let small = t.sub("predict --model @model.folo").env("FOLO_MJPEG_MAX_FRAME_BYTES", "200");
    for (response, code, needle) in [
        (http_response("404 Not Found", "image/png", b""), "stream_error", "HTTP 404"),
        (http_response("200 OK", "image/png", &[0; 300]), "payload_too_large", "200 byte limit"),
    ] {
        let (u, s) = spawn_http_once("/a.png?key=s3cret", response);
        let e = small.err_msg(1, code, needle, &u);
        s.join().unwrap();
        assert!(!e.to_string().contains("s3cret"));
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    t.sub("predict --model @model.folo").env("FOLO_STREAM_TIMEOUT_MS", "300").err(
        1,
        "stream_error",
        &format!("http://{}/a.png", listener.local_addr().unwrap()),
    );
}

//! Everyday options of `folo predict`: class filters, class-agnostic NMS, label and crop files, globs, webcams
//! and image URLs.

use std::io::{Read, Write};
use std::path::Path;

use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{
    Cli, DirLink, assert_described_args, assert_match, assert_no_temp_files, assert_omits, events_of,
    folo_cmd, run_cmd_json, s, spawn_http_once, tiny_model, varr, vf, vs, vu,
};
use super::infer::save_fixture;
use super::video::FakeFfmpeg;
use super::{TRACK_FLAGS, tiny_run};

const CLASSES: [&str; 3] = ["person", "traffic light", "a/b"];

/// A three-class model with small boxes and two 64x64 images. With `--multi-label --conf 0`, every anchor has the
/// same box for each class.
fn fixture(tag: &str) -> Cli {
    let t = Cli::new(tag).cpu();
    let model = tiny_model(&CLASSES, Some(64), 3);
    // Every box reaches one stride to each side, so boxes of different anchors stay below the NMS threshold.
    let mut one_stride = [-20.0f32; 64];
    (0..4).for_each(|side| one_stride[side * 16 + 1] = 20.0);
    let guard = folo_core::no_grad();
    for level in &model.head.levels {
        let bias = level.box_branch.out.bias.as_ref().unwrap();
        bias.copy_from(&folo_core::Tensor::from_vec(one_stride.to_vec(), [64]).unwrap()).unwrap();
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

fn overlap(a: &Value, b: &Value) -> f64 {
    let [a, b] = [a, b].map(|v| ["x1", "y1", "x2", "y2"].map(|k| vf(&v[k])));
    let side = |lo: usize, hi: usize| (a[hi].min(b[hi]) - a[lo].max(b[lo])).max(0.);
    let area = |r: [f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let both = side(0, 2) * side(1, 3);
    both / (area(a) + area(b) - both)
}

/// Whether boxes of different classes overlap by more than the default NMS threshold.
fn has_rivals(record: &Value) -> bool {
    let boxes = varr(&record["boxes"]);
    boxes
        .iter()
        .enumerate()
        .any(|(i, a)| boxes[i + 1..].iter().any(|b| a["class"] != b["class"] && overlap(a, b) > 0.701))
}

#[test]
fn classes_filter_every_output_and_report_unknown_names() {
    let t = fixture("cli-predict-classes");
    let command = "predict --model @model.folo --conf 0 --multi-label";
    let all = t.lines(&format!("{command} @in"));
    assert!((0..3).all(|id| class_ids(&all[0]).contains(&id)), "{}", all[0]);
    assert_omits(all.last().unwrap(), &["classes", "agnostic_nms", "labels_saved_to", "crops_saved_to"]);
    assert_omits(&all[0], &["labels", "crops"]);

    // One image, batches, views, tiles and tracking use the same filter.
    let track = format!("@in {}", TRACK_FLAGS.join(" "));
    for rest in ["@in/a.png", "@in --batch 2", "@in --tta", "@in --tile 48", "@in --tta-hflip", &track] {
        let lines = t.lines(&format!("{command} --classes 2,PERSON --classes 0 {rest}"));
        for record in events_of(&lines, "prediction") {
            let ids = class_ids(record);
            assert!(!ids.is_empty() && ids.iter().all(|id| *id != 1), "{rest}: {ids:?}");
        }
        assert_eq!(lines.last().unwrap()["classes"], json!([0, 2]), "{rest}");
    }

    let lines = t.lines(&format!("{command} @in/a.png --classes 2 --save @out --save-txt --save-crop"));
    let labels = std::fs::read_to_string(t.join("out/labels/a.txt")).unwrap();
    assert!(labels.lines().count() > 0 && labels.lines().all(|line| line.starts_with("2 ")), "{labels}");
    // The class `a/b` stays one folder.
    let folders: Vec<_> =
        std::fs::read_dir(t.join("out/crops")).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(folders, ["a_b"]);
    let files = std::fs::read_dir(t.join("out/crops/a_b")).unwrap().count();
    assert_eq!((labels.lines().count(), files), (varr(&lines[0]["boxes"]).len(), files));

    for (bad, needle) in
        [("dog", "`dog` is not a class"), ("0,3", "`3` is not a class"), ("0,,1", "empty entry")]
    {
        let e = t.err_msg(2, "usage", needle, &format!("{command} @in --classes {bad}"));
        assert!(bad == "0,,1" || vs(&e["hint"]).contains("1 traffic light"), "{e}");
    }
}

#[test]
fn agnostic_nms_suppresses_boxes_across_classes() {
    let t = fixture("cli-predict-agnostic");
    for rest in ["", "--tta-hflip", "--tta", "--tile 48 --tile-merge iou"] {
        let command = format!("predict --model @model.folo @in/a.png --conf 0 --multi-label {rest}");
        let (kept, suppressed) = (t.lines(&command), t.lines(&format!("{command} --agnostic-nms")));
        assert!(has_rivals(&kept[0]), "{rest}");
        assert!(!varr(&suppressed[0]["boxes"]).is_empty() && !has_rivals(&suppressed[0]), "{rest}");
        assert_eq!(suppressed[1]["agnostic_nms"], true);
        assert_omits(&kept[1], &["agnostic_nms"]);
    }

    let tiny = tiny_run().cli("cli-val-agnostic");
    tiny.ok("dataset convert {1} @coco --to coco");
    let val = "val --model {0} --data @coco --workers 1 --coco --conf 0";
    let (plain, agnostic) = (tiny.ok(val), tiny.ok(&format!("{val} --agnostic-nms")));
    assert_omits(&plain, &["agnostic_nms"]);
    assert_match(&agnostic, json!({"agnostic_nms": true, "images": 4}));
    let [fewer, all] = [&agnostic, &plain].map(|r| vu(&r["coco"]["detections"]));
    assert!(0 < fewer && fewer < all, "{fewer} of {all}");
}

#[test]
fn labels_and_crops_match_the_records_of_an_image_folder() {
    let t = fixture("cli-predict-sidecars");
    std::fs::write(t.join("in/bad.jpg"), b"not an image").unwrap();
    let source = folo_data::read_image(&t.join("in/a.png")).unwrap();
    let command = "predict --model @model.folo @in --conf 0 --max-det 5 --save-txt --save-crop";
    for (out, rest) in [("one", "--save-conf"), ("batched", "--batch 3"), ("again", "--batch 3")] {
        // The third run finds its folders in place.
        let out = if out == "again" { "batched" } else { out };
        let lines = t.lines(&format!("{command} --save @{out} {rest}"));
        let done = lines.last().unwrap();
        assert!(vs(&done["labels_saved_to"]).ends_with(&format!("{out}/labels")), "{done}");
        assert!(vs(&done["crops_saved_to"]).ends_with(&format!("{out}/crops")), "{done}");
        let predictions = events_of(&lines, "prediction");
        assert_eq!((predictions.len(), &done["failed"]), (2, &json!(1)));
        for (record, stem) in predictions.iter().zip(["a", "sub/b"]) {
            let boxes = varr(&record["boxes"]);
            assert!(vs(&record["labels"]).ends_with(&format!("{out}/labels/{stem}.txt")), "{record}");
            let text = std::fs::read_to_string(vs(&record["labels"])).unwrap();
            assert_eq!(text.lines().count(), boxes.len());
            for (line, found) in text.lines().zip(boxes) {
                let n: Vec<f64> = line.split(' ').map(|v| v.parse().unwrap()).collect();
                assert_eq!(n.len(), if rest == "--save-conf" { 6 } else { 5 }, "{line}");
                assert_eq!(n[0], vf(&found["class"]));
                let corners = [n[1] - n[3] / 2., n[2] - n[4] / 2., n[1] + n[3] / 2., n[2] + n[4] / 2.];
                for (got, key) in corners.iter().zip(["x1", "y1", "x2", "y2"]) {
                    assert!((got * 64. - vf(&found[key])).abs() < 0.01, "{line} against {found}");
                }
                if let Some(conf) = n.get(5) {
                    assert!((conf - vf(&found["score"])).abs() < 1e-3, "{line} against {found}");
                }
            }
            for (i, (crop, found)) in varr(&record["crops"]).iter().zip(boxes).enumerate() {
                let folder = ["person", "traffic light", "a_b"][vu(&found["class"]) as usize];
                assert!(vs(crop).ends_with(&format!("{out}/crops/{folder}/{stem}_{i}.png")), "{crop}");
                let saved = folo_data::read_image(Path::new(vs(crop))).unwrap();
                let (x, y) = (vf(&found["x1"]).floor() as u32, vf(&found["y1"]).floor() as u32);
                // The annotated copy has a frame here. The crop shows the input.
                assert_eq!(saved.pixel(0, 0), source.pixel(x, y), "{crop}");
            }
        }
        assert!(!t.join(out).join("labels/bad.txt").exists());
        for folder in ["labels", "labels/sub", "crops/person", "crops/a_b/sub"] {
            let folder = t.join(out).join(folder);
            if folder.is_dir() {
                assert_no_temp_files(&folder);
            }
        }
    }

    // A folder in the way of a crop stops the command before it replaces the label.
    std::fs::write(t.join("one/labels/a.txt"), b"old").unwrap();
    let blocked = t.lines(&format!("{command} --save @other"))[0]["crops"][1].clone();
    let blocked = vs(&blocked).replace("/other/", "/one/");
    std::fs::remove_file(&blocked).unwrap();
    std::fs::create_dir(&blocked).unwrap();
    t.err_msg(1, "io_error", "a folder has this name", &format!("{command} --save @one"));
    assert_eq!(std::fs::read(t.join("one/labels/a.txt")).unwrap(), b"old");
    assert_no_temp_files(&t.join("one/labels"));

    // An image without boxes still gets a label file, so it counts as labeled.
    let lines = t.lines("predict --model @model.folo @in/a.png --conf 1 --save @none --save-txt --save-crop");
    assert_eq!(std::fs::read(t.join("none/labels/a.txt")).unwrap(), b"");
    assert!(lines[0]["crops"] == json!([]) && !t.join("none/crops").exists());
    for bad in ["--save-txt", "--save-crop", "--save-conf --save @x"] {
        t.usage(&format!("predict --model @model.folo @in {bad}"));
    }
    let doc = Cli::bare().ok("describe predict");
    assert_described_args(
        &doc,
        &[
            ("save_txt", json!({"requires": ["--save"]})),
            ("save_crop", json!({"requires": ["--save"]})),
            ("save_conf", json!({"requires": ["--save-txt"]})),
        ],
    );
}

#[test]
fn pictures_never_replace_the_depth_map_or_the_mask_of_an_input() {
    let t = save_fixture("cli-predict-save-masks-protected");
    std::fs::create_dir_all(t.join("set/images")).unwrap();
    std::fs::copy(t.join("in/a/same.png"), t.join("set/images/x.png")).unwrap();
    for (folder, file) in [("depths", "depth map"), ("masks", "mask")] {
        let kept = t.join("set").join(folder).join("x.png");
        std::fs::create_dir(kept.parent().unwrap()).unwrap();
        image::GrayImage::from_pixel(32, 32, image::Luma([1])).save(&kept).unwrap();
        let before = std::fs::read(&kept).unwrap();
        let text = format!("would overwrite the {file} of");
        let _link = DirLink::new(kept.parent().unwrap(), t.join(format!("to-{folder}")));
        for save in [format!("@set/{folder}"), format!("@to-{folder}")] {
            t.err_msg(2, "usage", &text, &format!("predict --model @model.folo @set/images --save {save}"));
            assert_eq!(std::fs::read(&kept).unwrap(), before, "{save}");
        }
        let mut cmd = folo_cmd();
        cmd.current_dir(t.join("set/images")).args(["predict", "--json", "--device", "cpu", "x.png"]);
        cmd.args(["--model", s(&t.join("model.folo")), "--save", &format!("../{folder}")]);
        let (code, lines, human) = run_cmd_json(&mut cmd);
        assert!(code == 2 && vs(&lines[0]["error"]["message"]).contains(&text), "{human}");
        assert_eq!(std::fs::read(&kept).unwrap(), before);
    }
}

#[test]
fn crops_never_replace_the_mask_of_another_input() {
    let t = fixture("cli-predict-crop-masks");
    let mask = t.join("set/masks/crops/person/a_0.png");
    for folder in ["set/images/crops/person", "set/masks/crops/person"] {
        std::fs::create_dir_all(t.join(folder)).unwrap();
    }
    for image in ["set/images/a.png", "set/images/crops/person/a_0.png"] {
        std::fs::copy(t.join("in/a.png"), t.join(image)).unwrap();
    }
    image::GrayImage::from_pixel(64, 64, image::Luma([1])).save(&mask).unwrap();
    let before = std::fs::read(&mask).unwrap();
    let command = "predict --model @model.folo @set/images/a.png @set/images/crops/person/a_0.png --conf 0 \
                   --multi-label --classes person --save-crop";
    t.ok(&format!("{command} --save @out"));
    assert!(t.join("out/crops/person/a_0.png").is_file());
    // The mask of an image that is skipped counts too, and so does one that no path finds before `missing` is created.
    for save in ["@set/masks", "@set/masks --max-frames 1", "@set/masks/missing/.. --max-frames 1"] {
        t.err_msg(1, "io_error", "depth maps or masks", &format!("{command} --save {save}"));
        assert_eq!(std::fs::read(&mask).unwrap(), before, "{save}");
    }
}

#[test]
fn labels_never_replace_the_labels_of_the_inputs() {
    let t = save_fixture("cli-predict-save-txt-protected");
    std::fs::create_dir_all(t.join("set/images")).unwrap();
    std::fs::create_dir_all(t.join("set/labels")).unwrap();
    std::fs::copy(t.join("in/a/same.png"), t.join("set/images/x.png")).unwrap();
    std::fs::write(t.join("set/labels/x.txt"), b"0 0.5 0.5 1 1\n").unwrap();
    let command = "predict --model @model.folo @set/images/x.png --conf 0 --max-det 1 --save";
    // The dataset folder holds the input itself. A link leads to its labels alone.
    t.usage(&format!("{command} @set --save-txt"));
    let _link = DirLink::new(&t.join("set/labels"), t.join("out/labels"));
    t.err_msg(2, "usage", "would overwrite the label file of", &format!("{command} @out --save-txt"));
    assert_eq!(std::fs::read(t.join("set/labels/x.txt")).unwrap(), b"0 0.5 0.5 1 1\n");
    // However the image is named: from inside its folder, and in another letter case where the disk ignores it.
    let from = |folder: &str, source: &str| {
        let mut cmd = folo_cmd();
        cmd.current_dir(t.join(folder)).args(["predict", "--json", "--device", "cpu", "--conf", "0", source]);
        cmd.args(["--model", s(&t.join("model.folo")), "--save", s(&t.join("out")), "--save-txt"]);
        let (code, lines, human) = run_cmd_json(&mut cmd);
        assert_eq!((code, vs(&lines[0]["error"]["code"])), (2, "usage"), "{folder} {source}: {human}");
        assert_eq!(std::fs::read(t.join("set/labels/x.txt")).unwrap(), b"0 0.5 0.5 1 1\n");
    };
    from("set/images", "x.png");
    from("set/images", ".");
    from("set", "images/x.png");
    if t.join("set/IMAGES").exists() {
        from("set", "IMAGES/x.png");
    }
    // The annotated copy alone is no danger to them.
    t.ok(&format!("{command} @out"));
}

#[test]
fn globs_expand_in_name_order_and_must_match() {
    let t = fixture("cli-predict-glob");
    for name in ["in/c10.png", "in/c2.png"] {
        std::fs::copy(t.join("in/a.png"), t.join(name)).unwrap();
    }
    std::fs::write(t.join("in/notes.txt"), b"no image").unwrap();
    let names = |spec: &str| {
        let lines = t.lines(&format!("predict --model @model.folo {spec}"));
        let files = events_of(&lines, "prediction").into_iter();
        files.map(|p| vs(&p["file"]).split_once("/in/").unwrap().1.to_string()).collect::<Vec<_>>()
    };
    assert_eq!(names("@in/*.png"), ["a.png", "c10.png", "c2.png"]);
    assert_eq!(names("@in/c?.png @in/a.png"), ["c2.png", "a.png"]);
    assert_eq!(names("@in/**/*.png --max-frames 9"), ["a.png", "c10.png", "c2.png", "sub/b.png"]);
    let missing = "predict --model @model.folo @in/*.jpg";
    let e = t.err_msg(3, "path_not_found", "nothing matches the pattern", missing);
    assert!(vs(&e["message"]).contains("in/*.jpg"), "{e}");
    t.err_msg(3, "path_not_found", "no image or video file", "predict --model @model.folo @in/*.txt");
    // Matching files are inputs, so `--save` must not go into their folder.
    t.usage("predict --model @model.folo @in/*.png --save @in");
}

#[test]
fn a_folder_without_images_is_named() {
    let t = fixture("cli-predict-no-images");
    std::fs::create_dir(t.join("none")).unwrap();
    let e = t.err_msg(3, "path_not_found", "no images found in ", "predict --model @model.folo @none");
    assert!(vs(&e["message"]).ends_with("/none"), "{e}");
    for (splits, end) in [
        ("val: gone", "/data.yaml has no val images: val path \"gone\" does not exist"),
        // The missing folder of another split is not the reason.
        ("val: none\ntest: gone", "/data.yaml has no val images"),
    ] {
        std::fs::write(t.join("data.yaml"), format!("train: in\n{splits}\nnames: [a]\n")).unwrap();
        let val = "val --model @model.folo --data @data.yaml";
        let e = t.err_msg(1, "invalid_dataset", "has no val images", val);
        assert!(vs(&e["message"]).ends_with(end), "{e}");
    }
}

#[test]
fn a_number_opens_the_webcam_through_ffmpeg() {
    let tiny = tiny_run();
    let (_, img0, img1) = tiny.validation_pair();
    let root = TestDir::new("cli-predict-webcam");
    let fake = FakeFfmpeg::create(&root);
    let (frames, log, out) = (root.join("frames.rgb24"), root.join("webcam.log"), root.join("out"));
    std::fs::write(&frames, [&img0.data[..], &img1.data[..], &img0.data[..]].concat()).unwrap();
    let listing =
        "[dshow @ 01] \"First\" (video)\n[dshow @ 01] \"Desk Camera\" (video)\n[dshow @ 01] \"Mic\" (audio)";
    let (code, lines, stderr) = run_cmd_json(
        fake.video(&tiny.best, &["1"], &frames)
            .args(["--every-frame", "--max-frames", "2", "--conf", "0.001", "--classes", "square"])
            .args(["--save", s(&out), "--save-txt", "--save-crop"])
            .env("FAKE_FFMPEG_PROBE_STDERR", listing)
            .env("FAKE_FFMPEG_LOG", &log),
    );
    assert_eq!(code, 0, "{stderr}");
    let predictions = events_of(&lines, "prediction");
    assert_eq!(predictions.len(), 2);
    for (i, record) in predictions.iter().enumerate() {
        assert_match(record, json!({"source": "webcam:1", "frame": i}));
        assert!(class_ids(record).iter().all(|id| *id == 1), "{record}");
        assert!(vs(&record["labels"]).ends_with(&format!("out/labels/frame_{i:06}.txt")), "{record}");
        let text = std::fs::read_to_string(vs(&record["labels"])).unwrap();
        assert_eq!(text.lines().count(), varr(&record["boxes"]).len());
        for crop in varr(&record["crops"]) {
            assert!(
                vs(crop).contains(&format!("out/crops/square/frame_{i:06}_"))
                    && Path::new(vs(crop)).is_file()
            );
        }
    }
    let done = json!({"source": "webcam:1", "frames": 2, "stop_reason": "max_frames", "classes": [1]});
    assert_match(lines.last().unwrap(), done);
    let calls = std::fs::read_to_string(&log).unwrap();
    let want = if cfg!(windows) {
        "-f dshow -i video=Desk Camera"
    } else if cfg!(target_os = "macos") {
        "-f avfoundation -framerate 30 -i 1:none"
    } else {
        "-f v4l2 -i /dev/video1"
    };
    let decode = calls.lines().find(|line| line.contains("pipe:1")).unwrap();
    assert!(decode.contains(want) && !decode.contains("-protocol_whitelist"), "{calls}");

    if cfg!(windows) {
        let (code, lines, _) =
            run_cmd_json(fake.video(&tiny.best, &["2"], &frames).env("FAKE_FFMPEG_PROBE_STDERR", listing));
        let e = &lines.last().unwrap()["error"];
        assert_eq!((code, vs(&e["code"])), (3, "path_not_found"), "{e}");
        assert!(vs(&e["message"]).contains("0 First, 1 Desk Camera"), "{e}");
    }
    tiny.bare().usage("predict --model {0} 0 {2}");
}

#[test]
fn cut_off_jpegs_are_predicted_with_a_warning() {
    let t = fixture("cli-predict-cut-off");
    let command = "predict --model @model.folo --conf 0 --max-det 3";
    let image = folo_data::read_image(&t.join("in/a.png")).unwrap();
    let jpeg = folo_data::encode(&image, folo_data::ImageFormat::Jpeg(95)).unwrap();
    let half = &jpeg[..jpeg.len() / 2];
    std::fs::create_dir_all(t.join("cut")).unwrap();
    for (name, bytes) in [
        ("a_whole.jpg", jpeg.as_slice()),
        ("b_trailer.jpg", &[&jpeg, b"trailer".as_slice()].concat()),
        ("c_no_end_marker.jpg", &jpeg[..jpeg.len() - 2]),
        ("d_half.jpg", half),
        ("e_broken.jpg", b"not an image"),
    ] {
        std::fs::write(t.join("cut").join(name), bytes).unwrap();
    }
    // The pixels that the decoder makes of the half file.
    let pixels = folo_data::read_image(&t.join("cut/d_half.jpg")).unwrap();
    folo_data::write_image(&pixels, &t.join("cut/f_pixels.png"), folo_data::ImageFormat::Png).unwrap();

    let (code, lines, human) = t.run(&format!("{command} @cut --batch 2"));
    assert_eq!(code, 0, "{human}");
    let records = events_of(&lines, "prediction");
    let marked: Vec<_> = records.iter().map(|r| r.get("truncated")).collect();
    let yes = json!(true);
    assert_eq!(marked, [None, None, Some(&yes), Some(&yes), None], "{records:?}");
    assert_eq!(records[3]["boxes"], records[4]["boxes"]);
    assert_match(lines.last().unwrap(), json!({"images": 5, "failed": 1, "truncated": 2}));
    assert_eq!(human.matches("ends too early").count(), 2, "{human}");
    assert!(human.contains("d_half.jpg ends too early") && human.contains(", 1 unreadable, 2 cut off; mean"));

    let (_, lines, human) = t.run(&format!("{command} @in"));
    assert!(
        lines.iter().all(|line| line.get("truncated").is_none()) && !human.contains("cut off"),
        "{human}"
    );

    let (url, server) = spawn_http_once("/cam.jpg?token=tok9", http_response("200 OK", "image/jpeg", half));
    let (code, lines, human) = t.run(&format!("{command} {url}"));
    server.join().unwrap();
    assert_eq!(
        (code, &lines[0]["truncated"], &lines[0]["boxes"]),
        (0, &yes, &records[3]["boxes"]),
        "{human}"
    );
    assert!(human.contains("/cam.jpg?token=*** ends too early"), "{human}");
}

fn http_response(status: &str, content_type: &str, body: &[u8]) -> Vec<u8> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    [head.as_bytes(), body].concat()
}

#[test]
fn image_urls_are_downloaded_like_files() {
    let t = fixture("cli-predict-url");
    let png = std::fs::read(t.join("in/a.png")).unwrap();
    let command = "predict --model @model.folo --conf 0 --max-det 3";
    let local = t.lines(&format!("{command} @in/a.png"));

    // A URL and a file in one run. The token never appears, and the name in the URL cannot leave the folder.
    let (url, server) =
        spawn_http_once("/x/%2e%2e%2Fcam.png?token=tok9", http_response("200 OK", "image/png", &png));
    let (code, lines, human) =
        t.run(&format!("{command} {url} @in/a.png --save @out --save-txt --save-crop"));
    server.join().unwrap();
    assert_eq!(code, 0, "{human}");
    assert!(vs(&lines[0]["file"]).ends_with("/x/%2e%2e%2Fcam.png?token=***"), "{}", lines[0]);
    assert!(!human.contains("tok9") && !lines.iter().any(|l| l.to_string().contains("tok9")), "{human}");
    assert_eq!((&lines[0]["boxes"], &lines[1]["boxes"]), (&local[0]["boxes"], &local[0]["boxes"]));
    assert!(vs(&lines[0]["saved"]).ends_with("out/.._cam.png"), "{}", lines[0]);
    assert!(t.join("out/.._cam.png").is_file() && t.join("out/labels/.._cam.txt").is_file());
    assert!(!t.join("cam.png").exists());

    // Signed links and fragments stay out of every output too, and `--budget-ms` measures with the image itself.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/s.png?X-Amz-Signature=sig7&w=8#frag6", listener.local_addr().unwrap());
    let response = http_response("200 OK", "image/png", &png);
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let mut stream = listener.accept().unwrap().0;
            let _ = stream.read(&mut [0; 2048]);
            stream.write_all(&response).unwrap();
        }
    });
    let (code, lines, human) = t.run(&format!("{command} {url} --budget-ms 100000"));
    assert_eq!(code, 0, "{human}");
    server.join().unwrap();
    assert_eq!(lines[0]["profile"]["probe_source"], "image", "{}", lines[0]);
    assert!(vs(&lines[1]["file"]).ends_with("/s.png?X-Amz-Signature=***&w=***"), "{}", lines[1]);
    assert!(["sig7", "frag6"].iter().all(|secret| !human.contains(secret)), "{human}");

    // A failed download does not stop the other images.
    let (url, server) = spawn_http_once("/gone.jpg", http_response("404 Not Found", "text/plain", b"no"));
    let (code, lines, _) = t.run(&format!("{command} {url} @in/a.png"));
    server.join().unwrap();
    assert_eq!((code, vs(&lines[0]["error"]["code"])), (0, "stream_error"));
    assert_match(lines.last().unwrap(), json!({"images": 1, "failed": 1}));

    for (response, code, needle) in [
        (http_response("404 Not Found", "image/png", b""), "stream_error", "HTTP 404"),
        (http_response("200 OK", "text/html", b"<html>"), "stream_error", "`text/html`"),
        (http_response("200 OK", "image/png", b""), "stream_error", "no data"),
        (http_response("200 OK", "image/png", b"broken"), "image_decode_failed", ""),
        (http_response("200 OK", "image/png", &[0; 300]), "payload_too_large", "200 byte limit"),
        (
            [&b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"[..], &[0; 300]].concat(),
            "payload_too_large",
            "200 byte limit",
        ),
    ] {
        let (url, server) = spawn_http_once("/a.png?key=s3cret", response);
        let small = Cli::bare().cpu().env("FOLO_MJPEG_MAX_FRAME_BYTES", "200").with(&[&t.join("model.folo")]);
        let e = small.err_msg(1, code, needle, &format!("predict --model {{0}} {url}"));
        server.join().unwrap();
        assert!(!e.to_string().contains("s3cret"), "{e}");
    }
    // A server that accepts and then stays silent is given up on.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let silent = format!("http://{}/a.png", listener.local_addr().unwrap());
    let slow = Cli::bare().cpu().env("FOLO_STREAM_TIMEOUT_MS", "300").with(&[&t.join("model.folo")]);
    slow.err(1, "stream_error", &format!("predict --model {{0}} {silent}"));
}

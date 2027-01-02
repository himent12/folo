//! `folo dataset synth | stats | check | convert` end to end, on small synthetic datasets in temp folders.

mod common;
#[path = "dataset/curate.rs"]
mod dataset_curate;
#[path = "dataset/split_voc.rs"]
mod dataset_split_voc;

use std::path::PathBuf;

use common::{
    Cli, DirLink, assert_contains_all, assert_match, s, try_file_symlink, varr, vs, vu, write_files,
};
use serde_json::json;

fn synth(t: &Cli, name: &str, flags: &str) -> PathBuf {
    let lines = t.lines(&format!("dataset synth @{name} --images 40 --imgsz 96 --seed 4 {flags}"));
    assert_match(lines.last().unwrap(), json!({"event": "done", "images": 40}));
    assert_match(&lines[lines.len() - 2], json!({"event": "progress", "done": 40, "total": 40}));
    t.join(name)
}

#[test]
fn synth_stats_check_severity_unfinished_and_errors() {
    let t = Cli::new("cli-synth-check");
    let dir = synth(&t, "shapes", "--classes circle,box,star --val-frac 0.25 --image-format png");
    assert!(dir.join("images/train/000000.png").is_file());

    let v = t.ok("dataset stats @shapes");
    assert_match(
        &v,
        json!({"format": "yolo", "classes": ["circle", "box", "star"], "splits": {"train": 30, "val": 10, "test": 0}}),
    );
    let st = &v["stats"];
    assert_eq!(varr(&st["class_counts"]).iter().map(vu).sum::<u64>(), vu(&st["boxes"]));
    assert_eq!(varr(&st["box_size_hist"]["edges"]).len(), 8);
    assert_contains_all(
        &t.text("dataset stats @shapes"),
        &["box size", "boxes per image", "█", " 0  circle", " 2  star"],
    );
    assert_match(
        &t.one("dataset check @shapes"),
        json!({"clean": true, "images": 40, "counts": {"error": 0}}),
    );
    t.exists("dataset synth @shapes --images 2");

    // Current-dir synth & unfinished marker recovery.
    let here = t.join("here");
    std::fs::create_dir(&here).unwrap();
    Cli::at(&here).cwd(&here).ok("dataset synth . --images 4 --imgsz 32");
    assert!(here.join("data.yaml").is_file() && !here.join(folo_data::unfinished::MARKER).exists());

    let unf = t.join("UNF");
    write_files(&unf, &[(folo_data::unfinished::MARKER, b""), ("images/train/000000.jpg", b"half")]);
    for cmd in ["dataset stats @UNF", "dataset check @UNF"] {
        assert!(vs(&t.err(1, "dataset_unfinished", cmd)["hint"]).contains("delete the folder"));
    }
    t.exists("dataset synth @UNF --images 4 --imgsz 32");
    std::fs::remove_dir_all(&unf).unwrap();
    t.ok("dataset synth @UNF --images 4 --imgsz 32");
    assert!(!unf.join(folo_data::unfinished::MARKER).exists());

    // `dataset check` issues, `--fix-dry-run`, `--min-severity`, and stable error codes.
    let broken = synth(&t, "broken", "");
    std::fs::write(broken.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.1 0.1\n0 0.5\n")
        .unwrap();
    std::fs::write(broken.join("images/train/000002.jpg"), b"not a jpeg at all").unwrap();
    std::fs::copy(broken.join("images/train/000003.jpg"), broken.join("images/train/000003b.jpg")).unwrap();
    let jpg = std::fs::read(broken.join("images/train/000004.jpg")).unwrap();
    std::fs::write(broken.join("images/train/000004.jpg"), &jpg[..jpg.len() * 2 / 3]).unwrap();
    std::fs::write(broken.join("labels/train/000005.txt"), "").unwrap();

    let (code, lines, _) = t.run("dataset check @broken --fix-dry-run");
    assert!(code == 1 && lines[1]["error"]["code"] == "dataset_issues");
    let (r, issues) = (&lines[0], varr(&lines[0]["issues"]));
    let find = |k: &str| issues.iter().find(|i| i["kind"] == k).unwrap();
    assert_match(
        find("class_overflow"),
        json!({"file": "labels/train/000001.txt", "line": 2, "severity": "error"}),
    );
    assert!(vs(&find("class_overflow")["fix"]).contains("line 2") && find("broken_label")["line"] == 3);
    assert!(
        issues
            .iter()
            .any(|i| i["file"] == "images/train/000004.jpg" && vs(&i["message"]).contains("truncated JPEG"))
    );
    assert_match(find("duplicate_image"), json!({"file": "images/train/000003b.jpg", "line": null}));
    for i in issues {
        let _: folo_server::api::DatasetIssue = serde_json::from_value(i.clone()).unwrap();
    }

    let counts = &r["counts"];
    let (errs, warns, infos) = (vu(&counts["error"]), vu(&counts["warning"]), vu(&counts["info"]));
    assert!(errs >= 1 && warns >= 1 && infos >= 1);
    let (_, fl, _) = t.run("dataset check @broken --min-severity error");
    assert_eq!(
        (varr(&fl[0]["issues"]).len() as u64, fl[0]["min_severity"].as_str(), fl[0]["filtered_out"].as_u64()),
        (errs, Some("error"), Some(warns + infos))
    );
    let (code, out, _) = t.run_raw("dataset check @broken --min-severity error");
    assert!(
        code == 1
            && out.contains("error    class_overflow")
            && !out.contains("warning  duplicate_image")
            && out.contains("hidden by --min-severity error")
    );

    std::fs::create_dir_all(t.join("empty")).unwrap();
    t.errs(&[(3, "path_not_found", "dataset stats @nope"), (1, "unknown_format", "dataset stats @empty")]);
    t.usages(&["dataset synth @o --classes a,a", "dataset synth @o --images 0"]);
    assert!(!t.join("o").exists() && t.run_raw("dataset convert @empty @o").0 == 2);
}

#[test]
fn check_paths_dangling_symlinks_and_coco_dimensions() {
    let t = Cli::new("cli-check-paths");
    t.ok("dataset synth @ds --images 4 --imgsz 64 --image-format png");
    let ds = t.join("ds");

    // 1. Orphan label from relative root + absolute list.
    std::fs::create_dir(ds.join("set")).unwrap();
    for sub in ["images", "labels"] {
        std::fs::rename(ds.join(sub), ds.join("set").join(sub)).unwrap();
    }
    let list: String = std::fs::read_dir(ds.join("set/images/train"))
        .unwrap()
        .map(|e| format!("{}\n", e.unwrap().path().display()))
        .collect();
    let yaml = std::fs::read_to_string(ds.join("data.yaml"))
        .unwrap()
        .replace("train: images/train", "train: train.txt")
        .replace("val: images/", "val: set/images/");
    write_files(
        &ds,
        &[
            ("train.txt", list.as_bytes()),
            ("data.yaml", yaml.as_bytes()),
            ("set/labels/train/gone.txt", b"0 0.5 0.5 0.2 0.2\n"),
        ],
    );
    let (_, lines, _) = Cli::at(&*t).cwd(&*t).run("dataset check ds");
    assert!(
        varr(&lines[0]["issues"])
            .iter()
            .any(|i| i["kind"] == "missing_image" && vs(&i["file"]).ends_with("gone.txt"))
    );

    // 2. Beside-image labels work from any cwd; bare yaml/coco paths report `.` root.
    let src_img = std::fs::read_dir(ds.join("set/images/train")).unwrap().next().unwrap().unwrap().path();
    let birds = t.join("images/birds");
    std::fs::create_dir_all(birds.join("train")).unwrap();
    std::fs::copy(&src_img, birds.join("train/a.png")).unwrap();
    let ttxt = format!("{}\n", s(&birds.join("train/a.png")));
    write_files(
        &birds,
        &[
            ("train/a.txt", b"0 0.5 0.5 0.2 0.2\n"),
            ("train.txt", ttxt.as_bytes()),
            ("data.yaml", b"train: train.txt\nnames: [bird]\n"),
        ],
    );
    assert_eq!(
        (
            t.ok("dataset stats @images/birds")["stats"]["boxes"].as_u64(),
            Cli::at(&birds).cwd(&birds).one("dataset stats data.yaml")["root"].as_str()
        ),
        (Some(1), Some("."))
    );

    // 3. Dangling dir/file symlinks + COCO box/dimension reconciliation.
    t.ok("dataset synth @sym --images 4 --imgsz 64 --image-format png");
    let sym = t.join("sym");
    let doomed = t.join("doomed_dir");
    std::fs::create_dir(&doomed).unwrap();
    let _dangling_sub = DirLink::new(&doomed, sym.join("images/train/broken_sub"));
    let _dangling_root = DirLink::new(&doomed, t.join("broken_ds_link"));
    std::fs::remove_dir(&doomed).unwrap();
    t.err_msg(3, "path_not_found", "dangling symlink", "dataset check @broken_ds_link");
    let (_, slines, _) = t.run("dataset check @sym --fix-dry-run");
    assert!(varr(&slines[0]["issues"]).iter().any(|i| i["file"] == "images/train/broken_sub" && vs(&i["message"]).contains("dangling symlink")));
    if try_file_symlink(&t.join("no_such_img.jpg"), &sym.join("images/train/ghost.jpg")) {
        let (_, gl, _) = t.run("dataset check @sym");
        assert!(
            varr(&gl[0]["issues"])
                .iter()
                .any(|i| i["file"] == "images/train/ghost.jpg" && i["kind"] == "missing_image")
        );
    }

    let coco = t.join("coco_dims");
    std::fs::create_dir_all(coco.join("images/train")).unwrap();
    for f in ["small_decl.png", "large_decl.png"] {
        std::fs::copy(&src_img, coco.join("images/train").join(f)).unwrap();
    }
    let doc = json!({
        "images": [{"id": 1, "file_name": "small_decl.png", "width": 32, "height": 32}, {"id": 2, "file_name": "large_decl.png", "width": 128, "height": 128}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [40, 40, 10, 10], "iscrowd": 0}, {"id": 2, "image_id": 2, "category_id": 1, "bbox": [80, 80, 10, 10], "iscrowd": 0}],
        "categories": [{"id": 1, "name": "circle"}]
    });
    write_files(&coco, &[("annotations/instances_train.json", doc.to_string().as_bytes())]);
    for flags in ["", "--headers-only"] {
        let (code, cl, _) = t.run(&format!("dataset check @coco_dims {flags}"));
        let issues = varr(&cl[0]["issues"]);
        assert!(
            code == 1
                && issues
                    .iter()
                    .any(|i| i["file"] == "images/train/large_decl.png" && i["kind"] == "zero_size_box")
        );
    }
    assert_match(&t.ok("dataset stats @coco_dims")["stats"], json!({"boxes": 1, "empty_images": 1}));
}

#[test]
fn convert_round_trip_overlap_guards_and_corrupt_coco() {
    let t = Cli::new("cli-convert-all");
    let yolo = synth(&t, "yolo", "--classes ring,hexagon --image-format png");

    // 1. YOLO -> COCO -> YOLO round trip.
    assert_match(&t.ok("dataset convert @yolo @coco --to coco"), json!({"from": "yolo", "to": "coco"}));
    let (a, b) = (t.ok("dataset stats @yolo"), t.ok("dataset stats @coco"));
    assert_eq!(
        (&a["classes"], &a["splits"], &a["stats"]["class_counts"]),
        (&b["classes"], &b["splits"], &b["stats"]["class_counts"])
    );
    t.text("dataset convert @coco @back --to yolo");
    assert_eq!(t.ok("dataset stats @back")["stats"]["class_counts"], a["stats"]["class_counts"]);
    t.exists("dataset convert @yolo @back --to coco");

    // 2. Output-inside-input overlap guards (direct, nested, symlink, config yaml).
    let conv = t.sub("dataset convert @yolo").suffix("--to coco");
    for target in ["@yolo", "@yolo/images/out"] {
        assert!(vs(&conv.usage(target)["hint"]).contains("outside"), "{target}");
    }
    let _link = DirLink::new(&yolo.join("images"), t.join("alias"));
    conv.usage("@alias/out");
    write_files(
        &t.join("config"),
        &[("data.yaml", b"path: ../yolo\ntrain: images/train\nval: images/val\nnames: [ring, hexagon]\n")],
    );
    t.usage("dataset convert @config @yolo/from_config_out --to coco");

    // 3. Broken COCO annotations count `skipped_images`; corrupt COCO splits refuse conversion.
    let cdir = t.join("c_skip");
    std::fs::create_dir_all(cdir.join("images/train")).unwrap();
    for (dst, src) in [("a.png", "000000.png"), ("b.png", "000001.png")] {
        std::fs::copy(yolo.join("images/train").join(src), cdir.join("images/train").join(dst)).unwrap();
    }
    let doc = json!({
        "images": [{"id": 1, "file_name": "a.png", "width": 96, "height": 96}, {"id": 2, "file_name": "b.png", "width": 96, "height": 96}, {"file_name": "missing_id.png", "width": 96, "height": 96}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0}, {"id": 2, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0}, {"id": 3, "image_id": 2, "category_id": 1, "bbox": [10, 10, -5, 20], "iscrowd": 0}],
        "categories": [{"id": 1, "name": "circle"}, {"name": "missing_id"}]
    });
    write_files(&cdir, &[("annotations/instances_train.json", doc.to_string().as_bytes())]);
    assert_match(
        &t.ok("dataset convert @c_skip @out_skip --to yolo"),
        json!({"splits": {"train": 1}, "skipped_images": 2}),
    );

    let val_ann = t.join("coco/annotations/instances_val.json");
    let orig_val = std::fs::read(&val_ann).unwrap();
    std::fs::write(&val_ann, "{\"images\":[").unwrap();
    assert!(vs(&t.err_msg(1, "invalid_dataset", "invalid JSON", "dataset convert @coco @bad1 --to yolo")["message"]).contains("instances_val.json") && !t.join("bad1").exists());
    std::fs::write(&val_ann, "{}").unwrap();
    t.err_msg(1, "invalid_dataset", "no `images` array", "dataset convert @coco @bad2 --to yolo");
    std::fs::write(&val_ann, &orig_val).unwrap();
    std::fs::write(
        t.join("coco/coco_predictions.json"),
        r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.9}]"#,
    )
    .unwrap();
    assert_eq!(t.ok("dataset convert @coco @out_preds --to yolo")["splits"], a["splits"]);

    #[cfg(windows)]
    if let Some(drive) = ('D'..='Z').rev().find(|d| !std::path::Path::new(&format!("{d}:\\")).exists()) {
        let bad_out = format!("{drive}:/folo-no-such-drive/out");
        let e = t.err(3, "path_not_found", &format!("dataset convert @yolo {bad_out} --to coco"));
        assert!(vs(&e["hint"]).contains("output"));
    }
}

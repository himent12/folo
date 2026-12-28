//! `folo dataset synth | stats | check | convert` end to end, on small synthetic datasets in temp folders.

mod common;
#[path = "dataset/curate.rs"]
mod dataset_curate;
#[path = "dataset/split_voc.rs"]
mod dataset_split_voc;

use std::path::{Path, PathBuf};

use common::{
    Cli, DirLink, assert_contains_all, assert_match, folo, folo_cmd, run_cmd_json, s, try_file_symlink, varr,
    vs, vu, write_files,
};
use serde_json::{Value, json};

fn synth(t: &Cli, name: &str, flags: &str) -> PathBuf {
    let lines = t.lines(&format!("dataset synth @{name} --images 40 --imgsz 96 --seed 4 {flags}"));
    assert_match(lines.last().unwrap(), json!({"event": "done", "images": 40}));
    assert_match(&lines[lines.len() - 2], json!({"event": "progress", "done": 40, "total": 40}));
    t.join(name)
}

fn ds_in(dir: &Path, args: &[&str]) -> (i32, Vec<Value>, String) {
    run_cmd_json(folo_cmd().args(args).current_dir(dir))
}

#[test]
fn synth_then_stats_and_a_clean_check() {
    let t = Cli::new("cli-synth");
    let dir = synth(&t, "shapes", "--classes circle,box,star --val-frac 0.25 --image-format png");
    assert!(dir.join("images/train/000000.png").is_file());

    let v = t.ok("dataset stats @shapes");
    let exp = json!({"format": "yolo", "classes": ["circle", "box", "star"], "splits": {"train": 30, "val": 10, "test": 0}});
    assert_match(&v, exp);
    let st = &v["stats"];
    for k in
        ["boxes", "empty_images", "broken_labels", "class_counts", "box_size_hist", "boxes_per_image_hist"]
    {
        assert!(st.get(k).is_some(), "stats.{k}");
    }
    assert_eq!(varr(&st["class_counts"]).iter().map(vu).sum::<u64>(), vu(&st["boxes"]));
    assert_eq!(varr(&st["box_size_hist"]["edges"]).len(), 8);

    let (code, stdout, _) = folo(&["dataset", "stats", s(&dir)]);
    assert_eq!(code, 0);
    assert_contains_all(
        &stdout,
        &["box size", "boxes per image", "█", "id  class", " 0  circle", " 1  box", " 2  star"],
    );

    let lines = t.lines("dataset check @shapes");
    assert_eq!(lines.len(), 1);
    assert_match(&lines[0], json!({"clean": true, "images": 40, "counts": {"error": 0}}));
    t.exists("dataset synth @shapes --images 2");
}

#[test]
fn stats_disambiguates_long_truncated_class_names_in_human_output() {
    let t = Cli::new("cli-stats-long-names");
    let (a, b) = ("industrial_safety_helmet_yellow", "industrial_safety_helmet_white");
    let dir = synth(&t, "long_names", &format!("--classes {a},{b}"));
    assert_eq!(t.ok("dataset stats @long_names")["classes"], json!([a, b]));
    let (code, out, err) = folo(&["dataset", "stats", s(&dir)]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains(" 0  industrial_safety_helme…") && out.contains(" 1  industrial_safety_helme…"));
    assert!(!out.contains(a) && !out.contains(b));
}

#[test]
fn synth_after_a_stopped_one() {
    let t = Cli::new("cli-synth-again");
    let dir = t.join("NEW");
    std::fs::create_dir_all(dir.join("labels/train")).unwrap();
    write_files(&dir, &[(folo_data::unfinished::MARKER, b""), ("images/train/000000.jpg", b"half")]);
    let chk = |e: Value| assert!(vs(&e["hint"]).contains("delete the folder and run the command"), "{e}");

    for cmd in ["stats", "check"] {
        chk(t.err(1, "dataset_unfinished", &format!("dataset {cmd} @NEW")));
    }
    chk(t.exists("dataset synth @NEW --images 8 --imgsz 32"));
    assert!(
        dir.join("images/train/000000.jpg").is_file() && dir.join(folo_data::unfinished::MARKER).is_file()
    );

    std::fs::remove_dir_all(&dir).unwrap();
    t.ok("dataset synth @NEW --images 8 --imgsz 32");
    assert!(!dir.join(folo_data::unfinished::MARKER).exists());
    assert_eq!(t.ok("dataset stats @NEW")["splits"], json!({"train": 6, "val": 2, "test": 0}));

    write_files(
        &t.join("partial"),
        &[(folo_data::unfinished::MARKER, b""), ("images/train/000000.png", b"half")],
    );
    t.errs(&[
        (1, "dataset_unfinished", "dataset stats @partial"),
        (1, "dataset_unfinished", "dataset check @partial"),
    ]);
}

#[test]
fn synth_into_the_current_folder_and_a_long_name() {
    let t = Cli::new("cli-synth-here");
    let here = t.join("here");
    std::fs::create_dir(&here).unwrap();
    let (code, _, err) = ds_in(&here, &["dataset", "synth", ".", "--images", "4", "--imgsz", "32", "--json"]);
    assert!(code == 0 && here.join("data.yaml").is_file(), "{err}");
    assert!(!here.join(folo_data::unfinished::MARKER).exists());
    let long = "n".repeat(250);
    t.ok(&format!("dataset synth @{long} --images 4 --imgsz 32"));
    assert!(t.join(&long).join("data.yaml").is_file());
}

#[test]
fn check_reports_each_issue_and_exits_1() {
    let t = Cli::new("cli-check");
    let dir = synth(&t, "broken", "");
    std::fs::write(dir.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.1 0.1\n0 0.5\n")
        .unwrap();
    std::fs::write(dir.join("images/train/000002.jpg"), b"not a jpeg at all").unwrap();
    std::fs::copy(dir.join("images/train/000003.jpg"), dir.join("images/train/000003b.jpg")).unwrap();
    let jpg = std::fs::read(dir.join("images/train/000004.jpg")).unwrap();
    std::fs::write(dir.join("images/train/000004.jpg"), &jpg[..jpg.len() * 2 / 3]).unwrap();

    let (code, lines, err) = t.run("dataset check @broken --fix-dry-run");
    assert!(code == 1 && lines.len() == 2 && lines[1]["error"]["code"] == "dataset_issues", "{err}");
    let (r, issues) = (&lines[0], varr(&lines[0]["issues"]));
    assert_eq!(r["clean"], false);
    let find = |k: &str| issues.iter().find(|i| i["kind"] == k).unwrap_or_else(|| panic!("no {k}"));

    let ov = find("class_overflow");
    assert_match(ov, json!({"file": "labels/train/000001.txt", "line": 2, "severity": "error"}));
    assert!(vs(&ov["fix"]).contains("line 2") && find("broken_label")["line"] == 3);

    let corrupt = |f: &str| {
        vs(&issues.iter().find(|i| i["kind"] == "corrupt_image" && i["file"] == f).unwrap()["message"])
    };
    let undec = corrupt("images/train/000002.jpg");
    assert!(undec.starts_with("cannot decode: ") && !undec.contains(" at :") && undec == undec.trim_end());
    assert!(corrupt("images/train/000004.jpg").contains("truncated JPEG"));

    let dup = json!({"file": "images/train/000003b.jpg", "message": "same bytes as images/train/000003.jpg", "line": null});
    assert_match(find("duplicate_image"), dup);
    for i in issues {
        let _: folo_server::api::DatasetIssue = serde_json::from_value(i.clone()).unwrap();
        assert!(i["kind"].is_string() && i["file"].is_string() && i["message"].is_string());
    }
    assert!(r["counts"]["by_kind"]["class_overflow"] == 1 && !vs(&r["root"]).contains('\\'));

    let (code, lines, _) = t.run("dataset check @broken");
    assert!(code == 1 && varr(&lines[0]["issues"]).iter().all(|i| i.get("fix").is_none()));
    let (code, out, stderr) = folo(&["dataset", "check", s(&dir), "--fix-dry-run"]);
    assert!(code == 1 && out.contains("labels/train/000001.txt:2") && out.contains("would delete line 2"));
    assert!(stderr.contains("error(s)"));
}

#[test]
fn check_min_severity_filters_human_and_json_with_per_severity_counts() {
    let t = Cli::new("cli-check-min-severity");
    let dir = synth(&t, "mixed", "");
    std::fs::write(dir.join("labels/train/000000.txt"), "9 0.5 0.5 0.2 0.2\n").unwrap();
    std::fs::copy(dir.join("images/train/000001.jpg"), dir.join("images/train/000001_dup.jpg")).unwrap();
    std::fs::write(dir.join("labels/train/000002.txt"), "").unwrap();

    let (code, lines, _) = t.run("dataset check @mixed");
    assert_eq!(code, 1);
    let counts = lines[0]["counts"].clone();
    let (errs, warns, infos, total) =
        (vu(&counts["error"]), vu(&counts["warning"]), vu(&counts["info"]), vu(&counts["total"]));
    assert!(errs >= 1 && warns >= 1 && infos >= 1 && total == errs + warns + infos, "{counts}");

    for (flags, sev, filt, len, bad) in [
        ("", "info", 0, total, None),
        ("--min-severity warn", "warning", infos, errs + warns, Some("info")),
        ("--min-severity error", "error", warns + infos, errs, Some("warning")),
    ] {
        let (code, lines, _) = t.run(&format!("dataset check @mixed {flags}"));
        let (r, listed) = (&lines[0], varr(&lines[0]["issues"]));
        assert!(code == 1 && listed.len() as u64 == len && r["counts"] == counts);
        assert!(r["min_severity"] == sev && r["filtered_out"] == filt);
        if let Some(b) = bad {
            assert!(
                listed.iter().all(|i| i["severity"] != b && (sev != "error" || i["severity"] == "error"))
            );
        }
    }

    let summary = format!("{errs} error(s), {warns} warning(s), {infos} info(s):");
    let hidden = format!("({warns} warning(s) hidden by --min-severity error)");
    for (extra, has_w, has_i, needle) in [
        (&[][..], true, false, Some("--min-severity info")),
        (&["--min-severity", "error"], false, false, Some(hidden.as_str())),
        (&["--min-severity", "info"], true, true, None),
        (&["--min-severity", "warn"], true, false, None),
    ] {
        let (code, out, _) = folo(&[&["dataset", "check", s(&dir)][..], extra].concat());
        assert!(code == 1 && out.contains("error    class_overflow") && out.contains(&summary));
        assert_eq!(
            (out.contains("warning  duplicate_image"), out.contains("info     empty_image")),
            (has_w, has_i)
        );
        assert!(needle.is_none_or(|n| out.contains(n)), "{extra:?}: {out}");
    }
}

#[test]
fn convert_round_trips_through_coco() {
    let t = Cli::new("cli-convert");
    synth(&t, "yolo", "--classes ring,hexagon");
    assert_match(&t.ok("dataset convert @yolo @coco --to coco"), json!({"from": "yolo", "to": "coco"}));
    assert!(t.join("coco/annotations/instances_train.json").is_file());

    let (a, b) = (t.ok("dataset stats @yolo"), t.ok("dataset stats @coco"));
    assert_match(&b, json!({"format": "coco", "classes": a["classes"], "splits": a["splits"]}));
    assert_eq!(a["stats"]["class_counts"], b["stats"]["class_counts"]);
    assert_eq!(a["stats"]["boxes_per_image_hist"], b["stats"]["boxes_per_image_hist"]);

    assert_eq!(folo(&["dataset", "convert", s(&t.join("coco")), s(&t.join("back")), "--to", "yolo"]).0, 0);
    assert_eq!(t.ok("dataset stats @back")["stats"]["class_counts"], a["stats"]["class_counts"]);
    t.exists("dataset convert @yolo @back --to coco");
}

#[test]
fn dataset_errors_use_stable_codes() {
    let t = Cli::new("cli-errors");
    std::fs::create_dir_all(t.join("empty")).unwrap();
    t.errs(&[
        (3, "path_not_found", "dataset stats @nope"),
        (3, "path_not_found", "dataset check @nope"),
        (1, "unknown_format", "dataset stats @empty"),
    ]);
    t.usages(&[
        "dataset synth @o --classes a,b,c,d,e,f,g,h,i",
        "dataset synth @o --classes a,a",
        "dataset synth @o --images 0",
    ]);
    assert!(
        !t.join("o").exists() && folo(&["dataset", "convert", s(&t.join("empty")), s(&t.join("o"))]).0 == 2
    );
}

#[test]
fn check_finds_an_orphan_label_from_a_relative_root_and_absolute_list() {
    let t = Cli::new("cli-check-relative");
    t.ok("dataset synth @ds --images 4 --imgsz 64");
    let dir = t.join("ds");
    std::fs::create_dir(dir.join("set")).unwrap();
    for sub in ["images", "labels"] {
        std::fs::rename(dir.join(sub), dir.join("set").join(sub)).unwrap();
    }
    let list: String = std::fs::read_dir(dir.join("set/images/train"))
        .unwrap()
        .map(|e| format!("{}\n", e.unwrap().path().display()))
        .collect();
    let yaml = std::fs::read_to_string(dir.join("data.yaml"))
        .unwrap()
        .replace("train: images/train", "train: train.txt")
        .replace("val: images/", "val: set/images/");
    let files = [
        ("train.txt", list.as_bytes()),
        ("data.yaml", yaml.as_bytes()),
        ("set/labels/train/gone.txt", b"0 0.5 0.5 0.2 0.2\n"),
    ];
    write_files(&dir, &files);

    let (_, lines, _) = ds_in(&t, &["dataset", "check", "ds", "--json"]);
    let orphans: Vec<_> = varr(&lines[0]["issues"]).iter().filter(|i| i["kind"] == "missing_image").collect();
    assert!(orphans.len() == 1 && vs(&orphans[0]["file"]).ends_with("gone.txt"), "{orphans:?}");
}

#[test]
fn labels_beside_listed_images_read_the_same_from_any_working_folder() {
    let t = Cli::new("cli-labels-beside");
    let src = synth(&t, "src", "--val-frac 0.25 --image-format png");
    let dir = t.join("images/birds");
    std::fs::create_dir_all(dir.join("train")).unwrap();
    let image = dir.join("train/a.png");
    std::fs::copy(src.join("images/train/000000.png"), &image).unwrap();
    let train_txt = format!("{}\n", s(&image));
    let files = [
        ("train/a.txt", b"0 0.5 0.5 0.2 0.2\n".as_slice()),
        ("train.txt", train_txt.as_bytes()),
        ("data.yaml", b"train: train.txt\nnames: [bird]\n"),
    ];
    write_files(&dir, &files);

    assert_eq!(t.ok("dataset stats @images/birds")["stats"]["boxes"], 1);
    let (code, lines, err) = ds_in(&dir, &["dataset", "stats", "data.yaml", "--json"]);
    assert!(code == 0 && lines[0]["stats"]["boxes"] == 1, "{err}");
}

#[test]
fn bare_yaml_and_coco_paths_report_dot_root_and_relative_issue_files() {
    let t = Cli::new("cli-bare-root");
    let (yolo, coco) = (t.join("yolo"), t.join("coco"));
    t.ok("dataset synth @yolo --images 4 --imgsz 64");
    std::fs::write(yolo.join("labels/train/000000.txt"), "99 0.5 0.5 0.2 0.2\n").unwrap();
    t.ok("dataset convert @yolo @coco --to coco");
    let val_img = std::fs::read_dir(coco.join("images/val")).unwrap().next().unwrap().unwrap().path();
    std::fs::write(&val_img, b"not an image").unwrap();
    let exp_val = format!("images/val/{}", val_img.file_name().unwrap().to_str().unwrap());
    std::fs::copy(coco.join("annotations/instances_val.json"), coco.join("instances_val.json")).unwrap();

    for (dir, target) in [(&yolo, "data.yaml"), (&coco, "annotations/instances_val.json")] {
        let (code, lines, _) = ds_in(dir, &["dataset", "stats", target, "--json"]);
        assert!(code == 0 && lines[0]["root"] == ".");
    }
    for (dir, target, kind, want) in [
        (&yolo, "data.yaml", "class_overflow", "labels/train/000000.txt"),
        (&coco, "annotations/instances_val.json", "corrupt_image", exp_val.as_str()),
        (&coco, "instances_val.json", "corrupt_image", exp_val.as_str()),
    ] {
        let (code, lines, _) = ds_in(dir, &["dataset", "check", target, "--json"]);
        assert!(code == 1 && lines[0]["root"] == ".");
        assert_eq!(varr(&lines[0]["issues"]).iter().find(|i| i["kind"] == kind).unwrap()["file"], want);
    }
}

#[test]
fn convert_does_not_count_non_image_coco_broken_labels_as_skipped_images() {
    let t = Cli::new("cli-convert-skipped");
    let src = synth(&t, "src", "--val-frac 0.25 --image-format png");
    let (img_a, img_b) = (src.join("images/train/000000.png"), src.join("images/train/000001.png"));
    let ann1 = json!({"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0});
    let ann_no = json!({"id": 2, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0});
    let cats = json!([{"id": 1, "name": "circle"}, {"name": "missing_id"}]);
    let d1 = json!({"images": [{"id": 1, "file_name": "a.png", "width": 96, "height": 96}], "annotations": [&ann1, &ann_no], "categories": &cats});
    let d2 = json!({"images": [{"id": 1, "file_name": "a.png", "width": 96, "height": 96}, {"id": 2, "file_name": "b.png", "width": 96, "height": 96}, {"file_name": "missing_id.png", "width": 96, "height": 96}], "annotations": [&ann1, &ann_no, {"id": 3, "image_id": 2, "category_id": 1, "bbox": [10, 10, -5, 20], "iscrowd": 0}], "categories": &cats});

    for (idx, (name, imgs, doc, want)) in [
        ("coco_non_image_broken", vec![("a.png", &img_a)], d1, 0),
        ("coco_with_skipped_images", vec![("a.png", &img_a), ("b.png", &img_b)], d2, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let coco = t.join(name);
        std::fs::create_dir_all(coco.join("images/train")).unwrap();
        for (dst, p) in imgs {
            std::fs::copy(p, coco.join("images/train").join(dst)).unwrap();
        }
        write_files(&coco, &[("annotations/instances_train.json", doc.to_string().as_bytes())]);
        let v = t.ok(&format!("dataset convert @{name} @out{idx} --to yolo"));
        assert_match(&v, json!({"splits": {"train": 1, "val": 0, "test": 0}, "skipped_images": want}));
    }
}

#[test]
fn convert_refuses_output_inside_input_dataset_or_image_folder() {
    let t = Cli::new("cli-convert-inside");
    t.ok("dataset synth @ds --images 4 --imgsz 32");
    let ds = t.join("ds");

    let mut targets = vec![
        "@ds",
        "@.",
        "@ds/images",
        "@ds/images/out",
        "@ds/images/train/out",
        "@ds/nested_out",
        "@scratch/../ds/images/out",
    ];
    if cfg!(windows) {
        targets.push("@DS/IMAGES/out");
    }
    for target in targets {
        let e = t.usage(&format!("dataset convert @ds {target} --to coco"));
        assert!(vs(&e["hint"]).contains("outside"), "{e}");
    }
    assert!(!ds.join("images/out").exists() && !ds.join("nested_out").exists());

    let _link = DirLink::new(&ds.join("images"), t.join("alias"));
    t.usage("dataset convert @ds @alias/out --to coco");
    assert!(!ds.join("images/out").exists());
    #[cfg(unix)]
    {
        t.usage("dataset convert @ds @alias/../out --to coco");
        assert!(!ds.join("out").exists());
    }

    let y = b"path: ../ds\ntrain: images/train\nval: images/val\nnames: [circle, square, triangle]\n";
    write_files(&t.join("config"), &[("data.yaml", y)]);
    t.usages(&[
        "dataset convert @config @config/out --to coco",
        "dataset convert @config @ds/from_config_out --to coco",
    ]);
    assert!(!t.join("config/out").exists() && !ds.join("from_config_out").exists());

    let empty_inside = ds.join("images/empty_out");
    std::fs::create_dir_all(&empty_inside).unwrap();
    t.usage("dataset convert @ds @ds/images/empty_out --to yolo");
    assert!(std::fs::read_dir(&empty_inside).unwrap().next().is_none());

    let (code, lines, _) =
        ds_in(&ds, &["dataset", "convert", "data.yaml", "images/out", "--to", "coco", "--json"]);
    assert!(
        code == 2 && lines.last().unwrap()["error"]["code"] == "usage" && !ds.join("images/out").exists()
    );
}

#[cfg(windows)]
#[test]
fn synth_and_convert_to_missing_drive_give_output_path_hint() {
    let Some(drive) = ('D'..='Z').rev().find(|d| !Path::new(&format!("{d}:\\")).exists()) else { return };
    let bad_out = format!("{drive}:/folo-no-such-drive/out");
    let chk = |e: Value| {
        let h = e["hint"].as_str().unwrap_or("");
        assert!(h.contains("output") && !h.contains("data.yaml"), "{e}");
    };
    let t = Cli::new("cli-convert-bad-drive");
    chk(t.err(3, "path_not_found", &format!("dataset synth {bad_out} --images 2 --imgsz 32")));
    t.ok("dataset synth @ds --images 4 --imgsz 32");
    chk(t.err(3, "path_not_found", &format!("dataset convert @ds {bad_out} --to coco")));
}

#[test]
fn check_flags_dangling_symlinks_portably() {
    let t = Cli::new("cli-check-dangling");
    t.ok("dataset synth @ds --images 4 --imgsz 64");
    let ds = t.join("ds");

    let doomed = t.join("doomed_dir");
    std::fs::create_dir(&doomed).unwrap();
    let _dangling_sub = DirLink::new(&doomed, ds.join("images/train/broken_sub"));
    let _dangling_root = DirLink::new(&doomed, t.join("broken_ds_link"));
    std::fs::remove_dir(&doomed).unwrap();

    t.err_msg(3, "path_not_found", "dangling symlink", "dataset check @broken_ds_link");

    let (code, lines, _) = t.run("dataset check @ds --fix-dry-run");
    let sub = varr(&lines[0]["issues"]).iter().find(|i| i["file"] == "images/train/broken_sub").unwrap();
    assert!(
        code == 1 && vs(&sub["message"]).contains("dangling symlink") && vs(&sub["fix"]).contains("symlink")
    );

    if try_file_symlink(&t.join("no_such_image.jpg"), &ds.join("images/train/ghost.jpg")) {
        let lbl = ds.join("labels/train/000000.txt");
        std::fs::remove_file(&lbl).unwrap();
        assert!(try_file_symlink(&t.join("no_such_label.txt"), &lbl));
        assert!(try_file_symlink(
            &t.join("no_such_orphan.txt"),
            &ds.join("labels/train/dangling_orphan.txt")
        ));

        let (code, lines, _) = t.run("dataset check @ds --fix-dry-run");
        let issues = varr(&lines[0]["issues"]);
        assert_eq!(code, 1);
        for (file, kind) in [
            ("images/train/ghost.jpg", "missing_image"),
            ("labels/train/000000.txt", "broken_label"),
            ("labels/train/dangling_orphan.txt", "broken_label"),
        ] {
            let m: Vec<_> = issues.iter().filter(|i| i["file"] == file).collect();
            assert!(m.len() == 1 && m[0]["kind"] == kind && m[0]["severity"] == "error");
            assert!(vs(&m[0]["message"]).contains("dangling symlink"));
        }
        assert!(!issues.iter().any(|i| i["kind"] == "empty_image" && i["file"] == "images/train/000000.jpg"));
    }

    let (code, lines, _) = ds_in(&ds, &["dataset", "synth", "", "--images", "2", "--imgsz", "32", "--json"]);
    assert!(code == 2 && lines.last().unwrap()["error"]["code"] == "usage");
    assert!(ds.join("data.yaml").is_file() && ds.join("images/train").is_dir());
}

#[test]
fn check_coco_reconciles_boxes_against_real_image_dimensions() {
    let t = Cli::new("cli-check-coco-dims");
    t.ok("dataset synth @src --images 4 --imgsz 64 --image-format png");
    let (real_png, coco) = (t.join("src/images/train/000000.png"), t.join("coco"));
    std::fs::create_dir_all(coco.join("images/train")).unwrap();
    for f in ["small_decl.png", "large_decl.png"] {
        std::fs::copy(&real_png, coco.join("images/train").join(f)).unwrap();
    }
    let doc = json!({
        "images": [{"id": 1, "file_name": "small_decl.png", "width": 32, "height": 32}, {"id": 2, "file_name": "large_decl.png", "width": 128, "height": 128}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [40, 40, 10, 10], "iscrowd": 0}, {"id": 2, "image_id": 2, "category_id": 1, "bbox": [80, 80, 10, 10], "iscrowd": 0}],
        "categories": [{"id": 1, "name": "circle"}]
    });
    write_files(&coco, &[("annotations/instances_train.json", doc.to_string().as_bytes())]);

    for flags in ["", "--headers-only"] {
        let (code, lines, _) = t.run(&format!("dataset check @coco {flags}"));
        assert_eq!(code, 1, "{flags}");
        let issues = varr(&lines[0]["issues"]);
        let kinds =
            |f: &str| issues.iter().filter(|i| i["file"] == f).map(|i| vs(&i["kind"])).collect::<Vec<_>>();
        assert_eq!(kinds("images/train/small_decl.png"), vec!["other"]);
        let large = kinds("images/train/large_decl.png");
        assert!(
            large.contains(&"other") && large.contains(&"zero_size_box") && large.contains(&"empty_image")
        );
    }
    assert_match(&t.ok("dataset stats @coco")["stats"], json!({"boxes": 1, "empty_images": 1}));
}

#[test]
fn convert_refuses_corrupt_coco_split_annotation_file() {
    let t = Cli::new("cli-convert-corrupt-coco");
    t.ok("dataset synth @synthetic --images 8 --imgsz 64 --val-frac 0.5 --seed 13");
    assert_eq!(
        folo(&["dataset", "convert", s(&t.join("synthetic")), s(&t.join("coco")), "--to", "coco"]).0,
        0
    );
    let val_ann = t.join("coco/annotations/instances_val.json");
    let orig_val = std::fs::read(&val_ann).unwrap();

    let assert_refused = |out: &str, file: &str, needle: &str| {
        let e = t.err_msg(1, "invalid_dataset", needle, &format!("dataset convert @coco @{out} --to yolo"));
        assert!(vs(&e["message"]).contains(file) && !t.join(out).exists(), "{e}");
    };
    std::fs::write(&val_ann, "{\"images\":[").unwrap();
    assert_refused("out_bad_json", "annotations/instances_val.json", "invalid JSON");
    std::fs::write(&val_ann, "{}").unwrap();
    assert_refused("out_no_images", "annotations/instances_val.json", "no `images` array");

    std::fs::write(&val_ann, &orig_val).unwrap();
    let preds = r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.9}]"#;
    std::fs::write(t.join("coco/coco_predictions.json"), preds).unwrap();
    let r = t.ok("dataset convert @coco @out_with_preds --to yolo");
    assert_eq!(r["splits"], json!({"train": 4, "val": 4, "test": 0}));

    std::fs::remove_file(&val_ann).unwrap();
    if try_file_symlink(&t.join("missing_val.json"), &val_ann) {
        assert_refused("out_dangling_file", "annotations/instances_val.json", "dangling symlink");
    } else {
        std::fs::write(&val_ann, &orig_val).unwrap();
        let doomed = t.join("doomed_split");
        std::fs::create_dir(&doomed).unwrap();
        let _link = DirLink::new(&doomed, t.join("coco/test"));
        std::fs::remove_dir(&doomed).unwrap();
        assert_refused("out_dangling_dir", "test", "dangling symlink");
    }
}

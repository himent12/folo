//! `folo dataset synth | stats | check | convert` end to end, on small synthetic datasets in temp folders.

mod common;

use std::path::{Path, PathBuf};

use common::{
    DirLink, assert_match, cmd_err, cmd_json, cmd_ok, folo, folo_cmd, run_cmd_json, s, synth_cli,
    try_file_symlink, varr, vs, write_files,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

fn synth(t: &TestDir, name: &str, flags: &str) -> PathBuf {
    let dir = t.join(name);
    let lines = synth_cli(&dir, 40, 96, &format!("--seed 4 {flags}"));
    assert_match(lines.last().unwrap(), json!({"event": "done", "images": 40}));
    assert_match(&lines[lines.len() - 2], json!({"event": "progress", "done": 40, "total": 40}));
    dir
}

fn ds_ok(sub: &str, p: &Path, flags: &str) -> Value {
    cmd_ok(&["dataset", sub, s(p)], flags)
}
fn ds_err(sub: &str, p: &Path, f: &str, exit: i32, code: &str) -> Value {
    cmd_err(&["dataset", sub, s(p)], f, exit, code)
}
fn ds_json(sub: &str, p: &Path, flags: &str) -> (i32, Vec<Value>, String) {
    cmd_json(&["dataset", sub, s(p)], flags)
}

#[test]
fn synth_then_stats_and_a_clean_check() {
    let t = TestDir::new("cli-synth");
    let dir = synth(&t, "shapes", "--classes circle,box,star --val-frac 0.25 --image-format png");
    assert!(dir.join("images/train/000000.png").is_file());

    let v = ds_ok("stats", &dir, "");
    let exp = json!({"format": "yolo", "classes": ["circle", "box", "star"], "splits": {"train": 30, "val": 10, "test": 0}});
    assert_match(&v, exp);
    let st = &v["stats"];
    for k in
        ["boxes", "empty_images", "broken_labels", "class_counts", "box_size_hist", "boxes_per_image_hist"]
    {
        assert!(st.get(k).is_some(), "stats.{k}");
    }
    let counts: u64 = varr(&st["class_counts"]).iter().map(|c| c.as_u64().unwrap()).sum();
    assert_eq!(counts, st["boxes"].as_u64().unwrap());
    assert_eq!(varr(&st["box_size_hist"]["edges"]).len(), 8);

    let (code, stdout, _) = folo(&["dataset", "stats", s(&dir)]);
    assert_eq!(code, 0);
    for needle in ["box size", "boxes per image", "█", "id  class", " 0  circle", " 1  box", " 2  star"] {
        assert!(stdout.contains(needle), "missing {needle:?} in {stdout}");
    }

    let (code, lines, stderr) = ds_json("check", &dir, "");
    assert_eq!((code, lines.len()), (0, 1), "{stderr}");
    assert_match(&lines[0], json!({"clean": true, "images": 40, "counts": {"error": 0}}));
    ds_err("synth", &dir, "--images 2", 1, "output_exists");
}

#[test]
fn stats_disambiguates_long_truncated_class_names_in_human_output() {
    let t = TestDir::new("cli-stats-long-names");
    let (a, b) = ("industrial_safety_helmet_yellow", "industrial_safety_helmet_white");
    let dir = synth(&t, "long_names", &format!("--classes {a},{b}"));
    assert_eq!(ds_ok("stats", &dir, "")["classes"], json!([a, b]));
    let (code, out, err) = folo(&["dataset", "stats", s(&dir)]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains(" 0  industrial_safety_helme…") && out.contains(" 1  industrial_safety_helme…"));
    assert!(!out.contains(a) && !out.contains(b));
}

#[test]
fn synth_after_a_stopped_one() {
    let t = TestDir::new("cli-synth-again");
    let dir = t.join("NEW");
    std::fs::create_dir_all(dir.join("labels/train")).unwrap();
    write_files(&dir, &[(folo_data::unfinished::MARKER, b""), ("images/train/000000.jpg", b"half")]);
    let chk = |e: Value| assert!(vs(&e["hint"]).contains("delete the folder and run the command"), "{e}");

    for cmd in ["stats", "check"] {
        chk(ds_err(cmd, &dir, "", 1, "dataset_unfinished"));
    }
    chk(ds_err("synth", &dir, "--images 8 --imgsz 32", 1, "output_exists"));
    assert!(
        dir.join("images/train/000000.jpg").is_file() && dir.join(folo_data::unfinished::MARKER).is_file()
    );

    std::fs::remove_dir_all(&dir).unwrap();
    ds_ok("synth", &dir, "--images 8 --imgsz 32");
    assert!(!dir.join(folo_data::unfinished::MARKER).exists());
    assert_eq!(ds_ok("stats", &dir, "")["splits"], json!({"train": 6, "val": 2, "test": 0}));
}

#[test]
fn synth_into_the_current_folder_and_a_long_name() {
    let t = TestDir::new("cli-synth-here");
    let here = t.join("here");
    std::fs::create_dir(&here).unwrap();
    let mut c = folo_cmd();
    c.args(["dataset", "synth", ".", "--images", "4", "--imgsz", "32", "--json"]).current_dir(&here);
    let (code, _, err) = run_cmd_json(&mut c);
    assert!(code == 0 && here.join("data.yaml").is_file(), "{err}");
    assert!(!here.join(folo_data::unfinished::MARKER).exists());
    let long = t.join("n".repeat(250));
    synth_cli(&long, 4, 32, "");
    assert!(long.join("data.yaml").is_file());
}

#[test]
fn check_reports_each_issue_and_exits_1() {
    let t = TestDir::new("cli-check");
    let dir = synth(&t, "broken", "");
    std::fs::write(dir.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.1 0.1\n0 0.5\n")
        .unwrap();
    std::fs::write(dir.join("images/train/000002.jpg"), b"not a jpeg at all").unwrap();
    std::fs::copy(dir.join("images/train/000003.jpg"), dir.join("images/train/000003b.jpg")).unwrap();
    let jpg = std::fs::read(dir.join("images/train/000004.jpg")).unwrap();
    std::fs::write(dir.join("images/train/000004.jpg"), &jpg[..jpg.len() * 2 / 3]).unwrap();

    let (code, lines, err) = ds_json("check", &dir, "--fix-dry-run");
    assert_eq!(
        (code, lines.len(), lines[1]["error"]["code"].as_str()),
        (1, 2, Some("dataset_issues")),
        "{err}"
    );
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

    let (code, lines, _) = ds_json("check", &dir, "--min-severity error");
    let (only, listed) = (&lines[0], varr(&lines[0]["issues"]));
    assert!(code == 1 && !listed.is_empty() && listed.iter().all(|i| i["severity"] == "error"));
    assert_eq!((&only["counts"], &only["min_severity"]), (&r["counts"], &json!("error")));
    assert_eq!(
        only["filtered_out"].as_u64().unwrap() + listed.len() as u64,
        only["counts"]["total"].as_u64().unwrap()
    );

    let (code, lines, _) = ds_json("check", &dir, "");
    assert!(code == 1 && varr(&lines[0]["issues"]).iter().all(|i| i.get("fix").is_none()));
    let (code, out, stderr) = folo(&["dataset", "check", s(&dir), "--fix-dry-run"]);
    assert!(code == 1 && out.contains("labels/train/000001.txt:2") && out.contains("would delete line 2"));
    assert!(stderr.contains("error(s)"));
}

#[test]
fn check_min_severity_filters_human_and_json_with_per_severity_counts() {
    let t = TestDir::new("cli-check-min-severity");
    let dir = synth(&t, "mixed", "");
    std::fs::write(dir.join("labels/train/000000.txt"), "9 0.5 0.5 0.2 0.2\n").unwrap();
    std::fs::copy(dir.join("images/train/000001.jpg"), dir.join("images/train/000001_dup.jpg")).unwrap();
    std::fs::write(dir.join("labels/train/000002.txt"), "").unwrap();

    let (code, lines, _) = ds_json("check", &dir, "");
    assert_eq!(code, 1);
    let counts = lines[0]["counts"].clone();
    let u = |k: &str| counts[k].as_u64().unwrap();
    let (errs, warns, infos, total) = (u("error"), u("warning"), u("info"), u("total"));
    assert!(errs >= 1 && warns >= 1 && infos >= 1 && total == errs + warns + infos, "{counts}");

    for (flags, sev, filt, len, bad) in [
        ("", "info", 0, total, None),
        ("--min-severity warn", "warning", infos, errs + warns, Some("info")),
        ("--min-severity error", "error", warns + infos, errs, Some("warning")),
    ] {
        let (code, lines, _) = ds_json("check", &dir, flags);
        let (r, listed) = (&lines[0], varr(&lines[0]["issues"]));
        assert_eq!((code, listed.len() as u64), (1, len));
        assert_eq!(
            (&r["counts"], &r["min_severity"], &r["filtered_out"]),
            (&counts, &json!(sev), &json!(filt))
        );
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
        assert_eq!(out.contains("warning  duplicate_image"), has_w);
        assert_eq!(out.contains("info     empty_image"), has_i);
        assert!(needle.is_none_or(|n| out.contains(n)), "{extra:?}: {out}");
    }
}

#[test]
fn convert_round_trips_through_coco() {
    let t = TestDir::new("cli-convert");
    let (dir, coco, back) = (synth(&t, "yolo", "--classes ring,hexagon"), t.join("coco"), t.join("back"));
    let conv = cmd_ok(&["dataset", "convert", s(&dir), s(&coco)], "--to coco");
    assert_match(&conv, json!({"from": "yolo", "to": "coco"}));
    assert!(coco.join("annotations/instances_train.json").is_file());

    let (a, b) = (ds_ok("stats", &dir, ""), ds_ok("stats", &coco, ""));
    assert_match(&b, json!({"format": "coco", "classes": a["classes"], "splits": a["splits"]}));
    assert_eq!(a["stats"]["class_counts"], b["stats"]["class_counts"]);
    assert_eq!(a["stats"]["boxes_per_image_hist"], b["stats"]["boxes_per_image_hist"]);

    assert_eq!(folo(&["dataset", "convert", s(&coco), s(&back), "--to", "yolo"]).0, 0);
    assert_eq!(ds_ok("stats", &back, "")["stats"]["class_counts"], a["stats"]["class_counts"]);
    cmd_err(&["dataset", "convert", s(&dir), s(&back)], "--to coco", 1, "output_exists");
}

#[test]
fn dataset_errors_use_stable_codes() {
    let t = TestDir::new("cli-errors");
    let (missing, empty, out) = (t.join("nope"), t.join("empty"), t.join("o"));
    for cmd in ["stats", "check"] {
        ds_err(cmd, &missing, "", 3, "path_not_found");
    }
    std::fs::create_dir_all(&empty).unwrap();
    ds_err("stats", &empty, "", 1, "unknown_format");
    for bad in ["--classes a,b,c,d,e,f,g,h,i", "--classes a,a", "--images 0"] {
        ds_err("synth", &out, bad, 2, "usage");
    }
    assert!(!out.exists() && folo(&["dataset", "convert", s(&empty), s(&out)]).0 == 2);
}

#[test]
fn check_finds_an_orphan_label_from_a_relative_root_and_absolute_list() {
    let t = TestDir::new("cli-check-relative");
    let dir = t.join("ds");
    synth_cli(&dir, 4, 64, "");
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
    write_files(
        &dir,
        &[
            ("train.txt", list.as_bytes()),
            ("data.yaml", yaml.as_bytes()),
            ("set/labels/train/gone.txt", b"0 0.5 0.5 0.2 0.2\n"),
        ],
    );

    let (_, lines, _) =
        run_cmd_json(folo_cmd().args(["dataset", "check", "ds", "--json"]).current_dir(t.path()));
    let orphans: Vec<_> = varr(&lines[0]["issues"]).iter().filter(|i| i["kind"] == "missing_image").collect();
    assert!(orphans.len() == 1 && vs(&orphans[0]["file"]).ends_with("gone.txt"), "{orphans:?}");
}

#[test]
fn labels_beside_listed_images_read_the_same_from_any_working_folder() {
    let t = TestDir::new("cli-labels-beside");
    let src = synth(&t, "src", "--val-frac 0.25 --image-format png");
    let dir = t.join("images/birds");
    std::fs::create_dir_all(dir.join("train")).unwrap();
    let image = dir.join("train/a.png");
    std::fs::copy(src.join("images/train/000000.png"), &image).unwrap();
    let train_txt = format!("{}\n", s(&image));
    write_files(
        &dir,
        &[
            ("train/a.txt", b"0 0.5 0.5 0.2 0.2\n"),
            ("train.txt", train_txt.as_bytes()),
            ("data.yaml", b"train: train.txt\nnames: [bird]\n"),
        ],
    );

    assert_eq!(ds_ok("stats", &dir, "")["stats"]["boxes"], 1);
    let mut c = folo_cmd();
    c.args(["dataset", "stats", "data.yaml", "--json"]).current_dir(&dir);
    let (code, lines, err) = run_cmd_json(&mut c);
    assert_eq!((code, &lines[0]["stats"]["boxes"]), (0, &json!(1)), "{err}");
}

#[test]
fn bare_yaml_and_coco_paths_report_dot_root_and_relative_issue_files() {
    let t = TestDir::new("cli-bare-root");
    let (yolo, coco) = (t.join("yolo"), t.join("coco"));
    synth_cli(&yolo, 4, 64, "");
    std::fs::write(yolo.join("labels/train/000000.txt"), "99 0.5 0.5 0.2 0.2\n").unwrap();
    cmd_ok(&["dataset", "convert", s(&yolo), s(&coco)], "--to coco");
    let val_img = std::fs::read_dir(coco.join("images/val")).unwrap().next().unwrap().unwrap().path();
    std::fs::write(&val_img, b"not an image").unwrap();
    let exp_val = format!("images/val/{}", val_img.file_name().unwrap().to_str().unwrap());
    std::fs::copy(coco.join("annotations/instances_val.json"), coco.join("instances_val.json")).unwrap();

    let run = |d: &Path, a: &[&str]| run_cmd_json(folo_cmd().args(a).current_dir(d));
    for (dir, target) in [(&yolo, "data.yaml"), (&coco, "annotations/instances_val.json")] {
        let (code, lines, _) = run(dir, &["dataset", "stats", target, "--json"]);
        assert_eq!((code, &lines[0]["root"]), (0, &json!(".")));
    }
    for (dir, target, kind, want) in [
        (&yolo, "data.yaml", "class_overflow", "labels/train/000000.txt"),
        (&coco, "annotations/instances_val.json", "corrupt_image", exp_val.as_str()),
        (&coco, "instances_val.json", "corrupt_image", exp_val.as_str()),
    ] {
        let (code, lines, _) = run(dir, &["dataset", "check", target, "--json"]);
        assert_eq!((code, &lines[0]["root"]), (1, &json!(".")));
        assert_eq!(varr(&lines[0]["issues"]).iter().find(|i| i["kind"] == kind).unwrap()["file"], want);
    }
}

#[test]
fn interrupted_convert_folder_reports_dataset_unfinished() {
    let t = TestDir::new("cli-unfinished-convert");
    let dir = t.join("partial");
    write_files(&dir, &[(folo_data::unfinished::MARKER, b""), ("images/train/000000.png", b"half")]);
    for cmd in ["stats", "check"] {
        ds_err(cmd, &dir, "", 1, "dataset_unfinished");
    }
}

#[test]
fn convert_does_not_count_non_image_coco_broken_labels_as_skipped_images() {
    let t = TestDir::new("cli-convert-skipped");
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
        let v = cmd_ok(&["dataset", "convert", s(&coco), s(&t.join(format!("out{idx}")))], "--to yolo");
        assert_match(&v, json!({"splits": {"train": 1, "val": 0, "test": 0}, "skipped_images": want}));
    }
}

#[test]
fn convert_refuses_output_inside_input_dataset_or_image_folder() {
    let t = TestDir::new("cli-convert-inside");
    let ds = t.join("ds");
    synth_cli(&ds, 4, 32, "");

    let mut targets = vec![
        ds.clone(),
        t.path().to_path_buf(),
        ds.join("images"),
        ds.join("images/out"),
        ds.join("images/train/out"),
        ds.join("nested_out"),
        t.join("scratch/../ds/images/out"),
    ];
    if cfg!(windows) {
        targets.push(t.join("DS/IMAGES/out"));
    }
    for target in targets {
        let e = cmd_err(&["dataset", "convert", s(&ds), s(&target)], "--to coco", 2, "usage");
        assert!(vs(&e["hint"]).contains("outside"), "{e}");
    }
    assert!(!ds.join("images/out").exists() && !ds.join("nested_out").exists());

    let alias = t.join("alias");
    let _link = DirLink::new(&ds.join("images"), alias.clone());
    cmd_err(&["dataset", "convert", s(&ds), s(&alias.join("out"))], "--to coco", 2, "usage");
    assert!(!ds.join("images/out").exists());
    #[cfg(unix)]
    {
        cmd_err(&["dataset", "convert", s(&ds), s(&alias.join("../out"))], "--to coco", 2, "usage");
        assert!(!ds.join("out").exists());
    }

    let config = t.join("config");
    let y = b"path: ../ds\ntrain: images/train\nval: images/val\nnames: [circle, square, triangle]\n";
    write_files(&config, &[("data.yaml", y)]);
    for out_path in [config.join("out"), ds.join("from_config_out")] {
        cmd_err(&["dataset", "convert", s(&config), s(&out_path)], "--to coco", 2, "usage");
        assert!(!out_path.exists());
    }

    let empty_inside = ds.join("images/empty_out");
    std::fs::create_dir_all(&empty_inside).unwrap();
    cmd_err(&["dataset", "convert", s(&ds), s(&empty_inside)], "--to yolo", 2, "usage");
    assert!(std::fs::read_dir(&empty_inside).unwrap().next().is_none());

    let mut c = folo_cmd();
    c.args(["dataset", "convert", "data.yaml", "images/out", "--to", "coco", "--json"]).current_dir(&ds);
    let (code, lines, _) = run_cmd_json(&mut c);
    assert_eq!((code, lines.last().unwrap()["error"]["code"].as_str()), (2, Some("usage")));
    assert!(!ds.join("images/out").exists());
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
    chk(cmd_err(&["dataset", "synth", &bad_out], "--images 2 --imgsz 32", 3, "path_not_found"));

    let t = TestDir::new("cli-convert-bad-drive");
    let ds = t.join("ds");
    synth_cli(&ds, 4, 32, "");
    chk(cmd_err(&["dataset", "convert", s(&ds), &bad_out], "--to coco", 3, "path_not_found"));
}

#[test]
fn check_flags_dangling_symlinks_portably() {
    let t = TestDir::new("cli-check-dangling");
    let ds = t.join("ds");
    synth_cli(&ds, 4, 64, "");

    let doomed = t.join("doomed_dir");
    std::fs::create_dir(&doomed).unwrap();
    let _dangling_sub = DirLink::new(&doomed, ds.join("images/train/broken_sub"));
    let _dangling_root = DirLink::new(&doomed, t.join("broken_ds_link"));
    std::fs::remove_dir(&doomed).unwrap();

    let e = ds_err("check", &t.join("broken_ds_link"), "", 3, "path_not_found");
    assert!(vs(&e["message"]).contains("dangling symlink"));

    let (code, lines, _) = ds_json("check", &ds, "--fix-dry-run");
    let sub = varr(&lines[0]["issues"]).iter().find(|i| i["file"] == "images/train/broken_sub").unwrap();
    assert!(code == 1 && vs(&sub["message"]).contains("dangling symlink"));
    assert!(vs(&sub["fix"]).contains("symlink"));

    if try_file_symlink(&t.join("no_such_image.jpg"), &ds.join("images/train/ghost.jpg")) {
        let lbl = ds.join("labels/train/000000.txt");
        std::fs::remove_file(&lbl).unwrap();
        assert!(try_file_symlink(&t.join("no_such_label.txt"), &lbl));
        assert!(try_file_symlink(
            &t.join("no_such_orphan.txt"),
            &ds.join("labels/train/dangling_orphan.txt")
        ));

        let (code, lines, _) = ds_json("check", &ds, "--fix-dry-run");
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

    let mut c = folo_cmd();
    c.args(["dataset", "synth", "", "--images", "2", "--imgsz", "32", "--json"]).current_dir(&ds);
    let (code, lines, _) = run_cmd_json(&mut c);
    assert_eq!((code, lines.last().unwrap()["error"]["code"].as_str()), (2, Some("usage")));
    assert!(ds.join("data.yaml").is_file() && ds.join("images/train").is_dir());
}

#[test]
fn check_coco_reconciles_boxes_against_real_image_dimensions() {
    let t = TestDir::new("cli-check-coco-dims");
    let (src, coco) = (t.join("src"), t.join("coco"));
    synth_cli(&src, 4, 64, "--image-format png");
    let real_png = src.join("images/train/000000.png");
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
        let (code, lines, _) = ds_json("check", &coco, flags);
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
    assert_match(&ds_ok("stats", &coco, "")["stats"], json!({"boxes": 1, "empty_images": 1}));
}

#[test]
fn convert_refuses_corrupt_coco_split_annotation_file() {
    let t = TestDir::new("cli-convert-corrupt-coco");
    let (src, coco) = (t.join("synthetic"), t.join("coco"));
    synth_cli(&src, 8, 64, "--val-frac 0.5 --seed 13");
    assert_eq!(folo(&["dataset", "convert", s(&src), s(&coco), "--to", "coco"]).0, 0);
    let val_ann = coco.join("annotations/instances_val.json");
    let orig_val = std::fs::read(&val_ann).unwrap();

    let assert_refused = |out: &Path, file: &str, needle: &str| {
        let e = cmd_err(&["dataset", "convert", s(&coco), s(out)], "--to yolo", 1, "invalid_dataset");
        assert!(
            vs(&e["message"]).contains(file) && vs(&e["message"]).contains(needle) && !out.exists(),
            "{e}"
        );
    };
    std::fs::write(&val_ann, "{\"images\":[").unwrap();
    assert_refused(&t.join("out_bad_json"), "annotations/instances_val.json", "invalid JSON");
    std::fs::write(&val_ann, "{}").unwrap();
    assert_refused(&t.join("out_no_images"), "annotations/instances_val.json", "no `images` array");

    std::fs::write(&val_ann, &orig_val).unwrap();
    let preds = r#"[{"image_id":1,"category_id":1,"bbox":[0,0,10,10],"score":0.9}]"#;
    std::fs::write(coco.join("coco_predictions.json"), preds).unwrap();
    let r = cmd_ok(&["dataset", "convert", s(&coco), s(&t.join("out_with_preds"))], "--to yolo");
    assert_eq!(r["splits"], json!({"train": 4, "val": 4, "test": 0}));

    std::fs::remove_file(&val_ann).unwrap();
    if try_file_symlink(&t.join("missing_val.json"), &val_ann) {
        assert_refused(&t.join("out_dangling_file"), "annotations/instances_val.json", "dangling symlink");
    } else {
        std::fs::write(&val_ann, &orig_val).unwrap();
        let doomed = t.join("doomed_split");
        std::fs::create_dir(&doomed).unwrap();
        let _link = DirLink::new(&doomed, coco.join("test"));
        std::fs::remove_dir(&doomed).unwrap();
        assert_refused(&t.join("out_dangling_dir"), "test", "dangling symlink");
    }
}

//! Integration tests for `folo dataset split`, Pascal VOC support across dataset commands,
//! and duplicate / train-val split-leakage reporting in `folo dataset check`.

use crate::common::{Cli, assert_match, try_file_symlink, varr, vu};
use serde_json::json;

#[test]
fn dataset_split_voc_round_trip_and_errors() {
    let t = Cli::new("cli-dataset-split-voc");
    t.ok("dataset synth @src --images 20 --imgsz 64 --classes circle,square --seed 1");

    // 1. Deterministic stratified split + COCO/VOC targets + zero-train split.
    let a = t.ok("dataset split @src --out @split_a --val 0.2 --test 0.2 --seed 42");
    let b = t.ok("dataset split @src --out @split_b --val 0.2 --test 0.2 --seed 42");
    assert_match(&a, json!({"from": "yolo", "to": "yolo", "splits": {"train": 12, "val": 4, "test": 4}}));
    assert_eq!((&a["splits"], &a["boxes"]), (&b["splits"], &b["boxes"]));
    assert_match(&t.ok("dataset check @split_a"), json!({"clean": true, "counts": {"split_leakage": 0}}));
    assert_match(
        &t.ok("dataset split @src --out @split_coco --val 0.25 --to coco --seed 9"),
        json!({"to": "coco", "splits": {"train": 15, "val": 5, "test": 0}}),
    );
    assert_eq!(
        t.ok("dataset split @src --out @val_test --val 0.7 --test 0.3 --to coco --seed 1")["splits"],
        json!({"train": 0, "val": 14, "test": 6})
    );

    // 2. VOC convert, stats, check, split, back to YOLO, and unreadable split file errors.
    let conv = t.ok("dataset convert @src @voc --to voc");
    assert_match(&conv, json!({"from": "yolo", "to": "voc"}));
    assert_eq!(vu(&conv["splits"]["train"]) + vu(&conv["splits"]["val"]), 20);
    assert_match(&t.ok("dataset stats @voc"), json!({"format": "voc"}));
    assert_match(&t.ok("dataset check @voc"), json!({"format": "voc", "clean": true}));
    assert_match(
        &t.ok("dataset split @voc --out @voc_split --val 0.25 --seed 5"),
        json!({"from": "voc", "to": "voc", "splits": {"train": 15, "val": 5}}),
    );
    assert_match(
        &t.ok("dataset convert @voc @back_yolo --from voc --to yolo"),
        json!({"from": "voc", "to": "yolo"}),
    );

    let val_txt = t.join("voc/ImageSets/Main/val.txt");
    std::fs::write(&val_txt, [0xff, 0xfe, 0xfd]).unwrap();
    t.err(1, "invalid_dataset", "dataset convert @voc @voc_bad_utf8 --to yolo");
    t.err(1, "invalid_dataset", "dataset split @voc --out @voc_bad_split --val 0.2");
    assert!(!t.join("voc_bad_utf8").exists() && !t.join("voc_bad_split").exists());
    std::fs::remove_file(&val_txt).unwrap();
    if try_file_symlink(&t.join("missing_val.txt"), &val_txt) {
        t.err(1, "invalid_dataset", "dataset convert @voc @voc_bad_link --to yolo");
    }

    // 3. Split validation errors.
    std::fs::create_dir_all(t.join("busy")).unwrap();
    std::fs::write(t.join("busy/keep.txt"), b"x").unwrap();
    t.errs(&[
        (2, "invalid_config", "dataset split nonexistent --out @o1 --val 1.5"),
        (2, "invalid_config", "dataset split nonexistent --out @o2 --val 0.6 --test 0.5"),
        (2, "invalid_config", "dataset split nonexistent --out @o3 --val=-0.1"),
        (2, "usage", "dataset split @src --out @src/nested --val 0.25"),
        (1, "output_exists", "dataset split @src --out @busy --val 0.25"),
    ]);
}

#[test]
fn dataset_check_surfaces_duplicate_and_train_val_split_leakage() {
    let t = Cli::new("cli-dataset-leakage");
    t.ok("dataset synth @leaked --images 10 --imgsz 64 --seed 2");
    let ds = t.join("leaked");
    let train_img = std::fs::read_dir(ds.join("images/train")).unwrap().next().unwrap().unwrap().path();
    let (stem, ext) =
        (train_img.file_stem().unwrap().to_str().unwrap(), train_img.extension().unwrap().to_str().unwrap());
    std::fs::copy(&train_img, ds.join(format!("images/val/leaked_copy.{ext}"))).unwrap();
    let train_lbl = ds.join(format!("labels/train/{stem}.txt"));
    if train_lbl.is_file() {
        std::fs::copy(&train_lbl, ds.join("labels/val/leaked_copy.txt")).unwrap();
    }

    let (code, lines, _) = t.run("dataset check @leaked");
    assert_eq!((code, lines.last().unwrap()["error"]["code"].as_str()), (1, Some("dataset_issues")));
    assert!(lines[0]["clean"] == false && vu(&lines[0]["counts"]["split_leakage"]) >= 1);
    assert!(varr(&lines[0]["issues"]).iter().any(|i| i["kind"] == "duplicate_image"
        && i["message"].as_str().is_some_and(|m| m.starts_with("split leakage ("))));
    let (code, out, _) = t.run_raw("dataset check @leaked");
    assert!(code == 1 && out.contains("cross-split duplicate leakage"));
}

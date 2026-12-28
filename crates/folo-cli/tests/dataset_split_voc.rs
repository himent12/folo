//! Integration tests for `folo dataset split`, Pascal VOC support across dataset commands,
//! and duplicate / train-val split-leakage reporting in `folo dataset check`.

mod common;

use common::{Cli, assert_match, folo, s, try_file_symlink, varr, vu};
use serde_json::json;

#[test]
fn dataset_split_is_deterministic_stratified_and_supports_format_conversion() {
    let t = Cli::new("cli-dataset-split");
    t.ok("dataset synth @src_yolo --images 20 --imgsz 64 --classes circle,square --seed 1");

    let a = t.ok("dataset split @src_yolo --out @split_a --val 0.2 --test 0.2 --seed 42");
    assert_match(&a, json!({"from": "yolo", "to": "yolo", "seed": 42, "skipped_images": 0}));
    assert_eq!(a["splits"], json!({"train": 12, "val": 4, "test": 4}));
    let b = t.ok("dataset split @src_yolo --out @split_b --val 0.2 --test 0.2 --seed 42");
    assert_match(&b, json!({"splits": a["splits"], "boxes": a["boxes"]}));
    assert_match(&t.ok("dataset check @split_a"), json!({"clean": true, "counts": {"split_leakage": 0}}));

    for (fmt, name) in [("coco", "split_coco"), ("voc", "split_voc")] {
        let r = t.ok(&format!("dataset split @src_yolo --out @{name} --val 0.25 --to {fmt} --seed 9"));
        assert_match(&r, json!({"to": fmt, "splits": {"train": 15, "val": 5, "test": 0}}));
        if fmt == "voc" {
            assert!(t.join(name).join("Annotations").is_dir() && t.join(name).join("JPEGImages").is_dir());
        }
    }
}

#[test]
fn dataset_voc_convert_stats_check_and_split_round_trip() {
    let t = Cli::new("cli-dataset-voc");
    t.ok("dataset synth @yolo --images 12 --imgsz 64 --classes circle,square --seed 3");

    let conv = t.ok("dataset convert @yolo @voc --to voc");
    assert_match(&conv, json!({"from": "yolo", "to": "voc"}));
    assert_eq!(vu(&conv["splits"]["train"]) + vu(&conv["splits"]["val"]), 12);

    let st = t.ok("dataset stats @voc");
    assert_eq!(st["format"], "voc");
    assert_match(&t.ok("dataset stats @voc --format voc"), json!({"format": "voc", "splits": st["splits"]}));
    assert_match(&t.ok("dataset check @voc"), json!({"format": "voc", "clean": true}));

    let sp = t.ok("dataset split @voc --out @voc_split --val 0.25 --seed 5");
    assert_match(&sp, json!({"from": "voc", "to": "voc", "splits": {"train": 9, "val": 3}}));
    assert_match(
        &t.ok("dataset convert @voc @back_yolo --from voc --to yolo"),
        json!({"from": "voc", "to": "yolo"}),
    );
}

#[test]
fn dataset_check_surfaces_duplicate_and_train_val_split_leakage() {
    let t = Cli::new("cli-dataset-leakage");
    t.ok("dataset synth @leaked --images 10 --imgsz 64 --seed 2");
    let ds = t.join("leaked");

    let train_img = std::fs::read_dir(ds.join("images/train")).unwrap().next().unwrap().unwrap().path();
    let stem = train_img.file_stem().unwrap().to_str().unwrap();
    let ext = train_img.extension().unwrap().to_str().unwrap();
    let train_lbl = ds.join(format!("labels/train/{stem}.txt"));
    std::fs::copy(&train_img, ds.join(format!("images/val/leaked_copy.{ext}"))).unwrap();
    if train_lbl.is_file() {
        std::fs::copy(&train_lbl, ds.join("labels/val/leaked_copy.txt")).unwrap();
    }

    let (code, lines, err) = t.run("dataset check @leaked");
    assert_eq!((code, lines.last().unwrap()["error"]["code"].as_str()), (1, Some("dataset_issues")), "{err}");
    let chk = &lines[0];
    assert!(chk["clean"] == false && chk["counts"]["split_leakage"].as_u64().unwrap_or(0) >= 1);
    assert!(chk["counts"]["by_kind"]["duplicate_image"].as_u64().unwrap_or(0) >= 1);
    assert!(varr(&chk["issues"]).iter().any(|i| i["kind"] == "duplicate_image"
        && i["message"].as_str().is_some_and(|m| m.starts_with("split leakage ("))));

    let (code, out, _) = folo(&["dataset", "check", s(&ds)]);
    assert!(
        code == 1 && out.contains("cross-split duplicate leakage") && out.contains("remove duplicate copies")
    );
}

#[test]
fn dataset_split_val_plus_test_one_has_zero_train_and_voc_unreadable_split_fails() {
    let t = Cli::new("cli-dataset-split-edge");
    t.ok("dataset synth @src --images 10 --imgsz 64 --seed 1");

    let vt = t.ok("dataset split @src --out @val_test_only --val 0.7 --test 0.3 --to coco --seed 1");
    assert_eq!(vt["splits"], json!({"train": 0, "val": 7, "test": 3}));

    t.ok("dataset convert @src @voc --to voc");
    let val_txt = t.join("voc/ImageSets/Main/val.txt");
    let assert_voc_fails = |tag: &str| {
        t.err(1, "invalid_dataset", &format!("dataset convert @voc @voc_conv_{tag} --to yolo"));
        t.err(1, "invalid_dataset", &format!("dataset split @voc --out @voc_split_{tag} --val 0.2"));
        assert!(!t.join(format!("voc_conv_{tag}")).exists() && !t.join(format!("voc_split_{tag}")).exists());
    };
    std::fs::write(&val_txt, [0xff, 0xfe, 0xfd]).unwrap();
    assert_voc_fails("utf8");
    std::fs::remove_file(&val_txt).unwrap();
    if try_file_symlink(&t.join("missing_val.txt"), &val_txt) {
        assert_voc_fails("link");
    }
}

#[test]
fn dataset_split_validates_ratios_and_output_folder() {
    let t = Cli::new("cli-dataset-split-errors");
    t.ok("dataset synth @src --images 8 --imgsz 64 --seed 1");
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

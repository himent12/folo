//! Integration tests for `folo dataset split`, Pascal VOC support across dataset commands,
//! and duplicate / train-val split-leakage reporting in `folo dataset check`.

mod common;

use common::{assert_match, cmd_err, cmd_json, cmd_ok, folo, s, synth_cli, try_file_symlink, varr};
use folo_test_support::TestDir;
use serde_json::json;

#[test]
fn dataset_split_is_deterministic_stratified_and_supports_format_conversion() {
    let dir = TestDir::new("cli-dataset-split");
    let (src, out_a) = (dir.join("src_yolo"), dir.join("split_a"));
    synth_cli(&src, 20, 64, "--classes circle,square --seed 1");

    let a = cmd_ok(&["dataset", "split", s(&src), "--out", s(&out_a)], "--val 0.2 --test 0.2 --seed 42");
    let exp = json!({"from": "yolo", "to": "yolo", "seed": 42, "skipped_images": 0, "splits": {"train": 12, "val": 4, "test": 4}});
    assert_match(&a, exp);
    let out_b = dir.join("split_b");
    let b = cmd_ok(&["dataset", "split", s(&src), "--out", s(&out_b)], "--val 0.2 --test 0.2 --seed 42");
    assert_match(&b, json!({"splits": a["splits"], "boxes": a["boxes"]}));
    let chk = cmd_ok(&["dataset", "check", s(&out_a)], "");
    assert_match(&chk, json!({"clean": true, "counts": {"split_leakage": 0}}));

    for (fmt, name) in [("coco", "split_coco"), ("voc", "split_voc")] {
        let out = dir.join(name);
        let r = cmd_ok(
            &["dataset", "split", s(&src), "--out", s(&out)],
            &format!("--val 0.25 --to {fmt} --seed 9"),
        );
        assert_match(&r, json!({"to": fmt, "splits": {"train": 15, "val": 5, "test": 0}}));
        if fmt == "voc" {
            assert!(out.join("Annotations").is_dir() && out.join("JPEGImages").is_dir());
        }
    }
}

#[test]
fn dataset_voc_convert_stats_check_and_split_round_trip() {
    let dir = TestDir::new("cli-dataset-voc");
    let (src, voc) = (dir.join("yolo"), dir.join("voc"));
    synth_cli(&src, 12, 64, "--classes circle,square --seed 3");

    let conv = cmd_ok(&["dataset", "convert", s(&src), s(&voc)], "--to voc");
    assert_match(&conv, json!({"from": "yolo", "to": "voc"}));
    assert_eq!(conv["splits"]["train"].as_u64().unwrap() + conv["splits"]["val"].as_u64().unwrap(), 12);

    let st = cmd_ok(&["dataset", "stats", s(&voc)], "");
    assert_match(&st, json!({"format": "voc"}));
    let st2 = cmd_ok(&["dataset", "stats", s(&voc)], "--format voc");
    assert_match(&st2, json!({"format": "voc", "splits": st["splits"]}));
    assert_match(&cmd_ok(&["dataset", "check", s(&voc)], ""), json!({"format": "voc", "clean": true}));

    let sp =
        cmd_ok(&["dataset", "split", s(&voc), "--out", s(&dir.join("voc_split"))], "--val 0.25 --seed 5");
    assert_match(&sp, json!({"from": "voc", "to": "voc", "splits": {"train": 9, "val": 3}}));
    let back = cmd_ok(&["dataset", "convert", s(&voc), s(&dir.join("back_yolo"))], "--from voc --to yolo");
    assert_match(&back, json!({"from": "voc", "to": "yolo"}));
}

#[test]
fn dataset_check_surfaces_duplicate_and_train_val_split_leakage() {
    let dir = TestDir::new("cli-dataset-leakage");
    let ds = dir.join("leaked");
    synth_cli(&ds, 10, 64, "--seed 2");

    let train_img = std::fs::read_dir(ds.join("images/train")).unwrap().next().unwrap().unwrap().path();
    let stem = train_img.file_stem().unwrap().to_str().unwrap();
    let ext = train_img.extension().unwrap().to_str().unwrap();
    let train_lbl = ds.join(format!("labels/train/{stem}.txt"));
    std::fs::copy(&train_img, ds.join(format!("images/val/leaked_copy.{ext}"))).unwrap();
    if train_lbl.is_file() {
        std::fs::copy(&train_lbl, ds.join("labels/val/leaked_copy.txt")).unwrap();
    }

    let (code, lines, err) = cmd_json(&["dataset", "check", s(&ds)], "");
    assert_eq!((code, lines.last().unwrap()["error"]["code"].as_str()), (1, Some("dataset_issues")), "{err}");
    let chk = &lines[0];
    assert!(chk["clean"] == false && chk["counts"]["split_leakage"].as_u64().unwrap_or(0) >= 1);
    assert!(chk["counts"]["by_kind"]["duplicate_image"].as_u64().unwrap_or(0) >= 1);
    assert!(varr(&chk["issues"]).iter().any(|i| {
        i["kind"] == "duplicate_image"
            && i["message"].as_str().is_some_and(|m| m.starts_with("split leakage ("))
    }));

    let (code, out, _) = folo(&["dataset", "check", s(&ds)]);
    assert!(
        code == 1 && out.contains("cross-split duplicate leakage") && out.contains("remove duplicate copies")
    );
}

#[test]
fn dataset_split_val_plus_test_one_has_zero_train_and_voc_unreadable_split_fails() {
    let dir = TestDir::new("cli-dataset-split-edge");
    let (src, voc) = (dir.join("src"), dir.join("voc"));
    synth_cli(&src, 10, 64, "--seed 1");

    let vt_out = dir.join("val_test_only");
    let vt = cmd_ok(
        &["dataset", "split", s(&src), "--out", s(&vt_out)],
        "--val 0.7 --test 0.3 --to coco --seed 1",
    );
    assert_eq!(vt["splits"], json!({"train": 0, "val": 7, "test": 3}));

    cmd_ok(&["dataset", "convert", s(&src), s(&voc)], "--to voc");
    let val_txt = voc.join("ImageSets/Main/val.txt");
    let assert_voc_fails = |tag: &str| {
        let (c_out, s_out) = (dir.join(format!("voc_conv_{tag}")), dir.join(format!("voc_split_{tag}")));
        cmd_err(&["dataset", "convert", s(&voc), s(&c_out)], "--to yolo", 1, "invalid_dataset");
        cmd_err(&["dataset", "split", s(&voc), "--out", s(&s_out)], "--val 0.2", 1, "invalid_dataset");
        assert!(!c_out.exists() && !s_out.exists());
    };
    std::fs::write(&val_txt, [0xff, 0xfe, 0xfd]).unwrap();
    assert_voc_fails("utf8");
    std::fs::remove_file(&val_txt).unwrap();
    if try_file_symlink(&dir.join("missing_val.txt"), &val_txt) {
        assert_voc_fails("link");
    }
}

#[test]
fn dataset_split_validates_ratios_and_output_folder() {
    let dir = TestDir::new("cli-dataset-split-errors");
    let src = dir.join("src");
    synth_cli(&src, 8, 64, "--seed 1");

    for (out, flags) in [("o1", "--val 1.5"), ("o2", "--val 0.6 --test 0.5"), ("o3", "--val=-0.1")] {
        cmd_err(&["dataset", "split", "nonexistent", "--out", s(&dir.join(out))], flags, 2, "invalid_config");
    }
    cmd_err(&["dataset", "split", s(&src), "--out", s(&src.join("nested"))], "--val 0.25", 2, "usage");
    let busy = dir.join("busy");
    std::fs::create_dir_all(&busy).unwrap();
    std::fs::write(busy.join("keep.txt"), b"x").unwrap();
    cmd_err(&["dataset", "split", s(&src), "--out", s(&busy)], "--val 0.25", 1, "output_exists");
}

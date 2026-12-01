//! Integration tests for `folo dataset merge`, `folo dataset filter`, `folo dataset export`,
//! and `folo dataset check --perceptual` (64-bit `dHash` near-duplicate and cross-split leakage detection).

mod common;

use common::{assert_match, cmd_err, cmd_json, cmd_ok, folo, s, synth_cli, varr, vs, write_files};
use folo_test_support::TestDir;
use serde_json::{Value, json};

fn textured_image(seed: u8) -> image::RgbImage {
    image::RgbImage::from_fn(64, 64, |x, y| {
        image::Rgb([
            ((x * 4) as u8).wrapping_add(seed.wrapping_mul(17)),
            ((y * 4) as u8).wrapping_add(((x / 8) as u8).wrapping_mul(29)),
            (((x ^ y) * 3) as u8).wrapping_add(seed.wrapping_mul(43)),
        ])
    })
}

#[test]
fn dataset_merge_unifies_classes_remaps_resolves_collisions_and_splits() {
    let dir = TestDir::new("cli-dataset-merge");
    let (ds_a, ds_b, merged) = (dir.join("ds_a"), dir.join("ds_b"), dir.join("merged"));
    synth_cli(&ds_a, 6, 64, "--classes circle,square --seed 1");
    synth_cli(&ds_b, 6, 64, "--classes Circle,star --seed 2");

    let fl = "--normalize case-and-whitespace --remap star=triangle --splits stratified --val 0.25 --seed 7";
    let rec = cmd_ok(&["dataset", "merge", s(&ds_a), s(&ds_b), "--out", s(&merged)], fl);
    assert_match(&rec, json!({"format": "yolo", "classes": ["circle", "square", "triangle"]}));
    let (tr, va) = (rec["splits"]["train"].as_u64().unwrap(), rec["splits"]["val"].as_u64().unwrap());
    assert!(tr + va == 12 && va >= 2 && rec["renamed_collisions"].as_u64().unwrap() > 0, "{rec}");
    assert_eq!(cmd_ok(&["dataset", "check", s(&merged)], "")["clean"], true);

    let unm = dir.join("merged_unmatched");
    let (code, lines, stderr) = cmd_json(
        &["dataset", "merge", s(&ds_a), s(&ds_b), "--out", s(&unm)],
        "--remap missing=round --drop-class ghost",
    );
    assert!(code == 0 && stderr.contains("unmatched --remap") && stderr.contains("unmatched --drop-class"));
    assert_match(
        lines.last().unwrap(),
        json!({"unmatched_remaps": ["missing"], "unmatched_drops": ["ghost"]}),
    );

    let bad = dir.join("bad_out");
    cmd_err(&["dataset", "merge", s(&ds_a), "--out", s(&bad)], "--val 0.2", 2, "invalid_config");
    let fl = "--normalize case-and-whitespace --remap car=auto --remap Car=truck";
    cmd_err(&["dataset", "merge", "nonexistent_ds", "--out", s(&bad)], fl, 2, "invalid_config");
}

#[test]
fn dataset_filter_filters_classes_splits_and_converts_format() {
    let dir = TestDir::new("cli-dataset-filter");
    let (src, filtered) = (dir.join("src"), dir.join("filtered_coco"));
    synth_cli(&src, 12, 64, "--classes circle,square,triangle --seed 3");

    let fl = "--include-class circle --drop-empty-images --to coco";
    let rec = cmd_ok(&["dataset", "filter", s(&src), "--out", s(&filtered)], fl);
    assert_match(&rec, json!({"from": "yolo", "to": "coco", "classes": ["circle"]}));
    assert!(
        rec["boxes"].as_u64().unwrap() > 0
            && cmd_ok(&["dataset", "check", s(&filtered)], "")["clean"] == true
    );

    let (bo, to, eo) = (dir.join("bad_out"), dir.join("typo_out"), dir.join("empty_out"));
    cmd_err(&["dataset", "filter", s(&src), "--out", s(&bo)], "--min-box-area 1.5", 2, "invalid_config");
    let typo = cmd_ok(&["dataset", "filter", s(&src), "--out", s(&to)], "--exclude-class quda");
    assert_eq!(typo["unmatched_classes"], json!(["quda"]));

    let err = cmd_err(
        &["dataset", "filter", s(&src), "--out", s(&eo)],
        "--min-image-width 65",
        1,
        "invalid_dataset",
    );
    assert!(vs(&err["message"]).contains("matched the filter"));
    assert!(!vs(&err["message"]).contains("no readable images"));
}

#[test]
fn dataset_check_perceptual_detects_recompressed_split_leakage() {
    let dir = TestDir::new("cli-dataset-perceptual");
    let img = textured_image(7);
    let mut jpeg_buf = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_buf, 75).encode_image(&img).unwrap();
    write_files(
        &dir,
        &[
            ("data.yaml", b"names:\n  0: obj\ntrain: images/train\nval: images/val\n"),
            ("images/val/scene_a_recomp.jpg", &jpeg_buf.into_inner()),
            ("labels/train/scene_a.txt", b"0 0.5 0.5 0.3 0.3\n"),
            ("labels/val/scene_a_recomp.txt", b"0 0.5 0.5 0.3 0.3\n"),
            ("labels/train/other.txt", b"0 0.5 0.5 0.3 0.3\n"),
        ],
    );
    std::fs::create_dir_all(dir.join("images/train")).unwrap();
    img.save(dir.join("images/train/scene_a.png")).unwrap();
    textured_image(200).save(dir.join("images/train/other.png")).unwrap();

    let plain = cmd_ok(&["dataset", "check", s(&dir)], "");
    assert_match(&plain, json!({"clean": true, "counts": {"split_leakage": 0}}));
    assert!(plain.get("perceptual").is_none());

    let (code, lines, _) = cmd_json(&["dataset", "check", s(&dir)], "--perceptual --dhash-threshold 6");
    assert_eq!((code, lines[1]["error"]["code"].as_str()), (1, Some("dataset_issues")));
    assert_match(&lines[0], json!({"clean": false, "perceptual": {"threshold": 6}}));
    assert!(lines[0]["counts"]["split_leakage"].as_u64().unwrap() >= 1);
    assert!(lines[0]["perceptual"]["near_duplicate_leakage"].as_u64().unwrap() >= 1);

    let (code, human, _) = folo(&["dataset", "check", s(&dir), "--perceptual", "--dhash-threshold", "6"]);
    assert!(code == 1 && human.contains("perceptually near-duplicate images across splits"));
    assert!(!human.contains("identical image content across splits"));
    cmd_err(&["dataset", "check", s(&dir)], "--perceptual --headers-only", 2, "usage");
}

#[test]
fn dataset_export_coco_modes_splits_and_errors() {
    let dir = TestDir::new("cli-dataset-export-coco");
    let src = dir.join("src");
    synth_cli(&src, 10, 64, "--classes circle,square --seed 13");

    let out_copy = dir.join("coco_copy");
    let a = ["dataset", "export", s(&src), "--out", s(&out_copy), "--description", "sprint 14 export"];
    let rec = cmd_ok(&a, "--format coco --pretty");
    let exp = json!({"from": "yolo", "format": "coco", "images": "copy", "pretty": true, "categories": 2});
    assert_match(&rec, exp);
    assert_eq!(rec["splits"]["train"].as_u64().unwrap() + rec["splits"]["val"].as_u64().unwrap(), 10);
    assert!(rec["boxes"].as_u64().unwrap() > 0 && varr(&rec["exported_splits"]).len() == 2);
    let train_raw = std::fs::read_to_string(out_copy.join("annotations/instances_train.json")).unwrap();
    assert!(train_raw.contains('\n'));
    assert_eq!(serde_json::from_str::<Value>(&train_raw).unwrap()["info"]["description"], "sprint 14 export");
    assert_match(&cmd_ok(&["dataset", "check", s(&out_copy)], ""), json!({"clean": true, "format": "coco"}));

    let out_link = dir.join("coco_link");
    let rec = cmd_ok(
        &["dataset", "export", s(&src), "--out", s(&out_link)],
        "--images link --split val --split test",
    );
    let sp = varr(&rec["exported_splits"]);
    assert!(rec["images"] == "link" && sp.len() == 1 && sp[0]["split"] == "val");
    let (lnk, cpy) = (sp[0]["linked_images"].as_u64().unwrap(), sp[0]["copied_images"].as_u64().unwrap());
    assert_eq!(lnk + cpy, sp[0]["images"].as_u64().unwrap());
    assert!(!out_link.join("annotations/instances_train.json").exists());
    assert!(out_link.join("annotations/instances_val.json").is_file());

    let out_ref = dir.join("coco_ref");
    let rec = cmd_ok(&["dataset", "export", s(&src), "--out", s(&out_ref)], "--images reference");
    assert!(rec["images"] == "reference" && !out_ref.join("images").exists());
    assert!(rec["exported_splits"][0]["referenced_images"].as_u64().unwrap() > 0);

    let out_miss = dir.join("coco_missing_split");
    cmd_err(&["dataset", "export", s(&src), "--out", s(&out_copy)], "", 1, "output_exists");
    cmd_err(&["dataset", "export", s(&src), "--out", s(&src.join("nested"))], "", 2, "usage");
    cmd_err(&["dataset", "export", s(&src), "--out", s(&out_miss)], "--split test", 1, "invalid_dataset");
    assert!(!out_miss.join(".folo-unfinished").exists());

    let stray = src.join("stray_missing").join("..").join("..").join("coco_via_dotdot");
    cmd_ok(&["dataset", "export", s(&src), "--out", s(&stray)], "--images reference");
    assert!(!src.join("stray_missing").exists());
    assert!(dir.join("coco_via_dotdot/annotations/instances_train.json").is_file());
}

//! Integration tests for `folo dataset merge`, `folo dataset filter`, `folo dataset export`,
//! and `folo dataset check --perceptual` (64-bit `dHash` near-duplicate and cross-split leakage detection).

use crate::common::{Cli, assert_match, folo, folo_cmd, run_cmd_json, s, varr, vs, vu, write_files};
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
    let t = Cli::new("cli-dataset-merge");
    t.ok("dataset synth @ds_a --images 6 --imgsz 64 --classes circle,square --seed 1");
    t.ok("dataset synth @ds_b --images 6 --imgsz 64 --classes Circle,star --seed 2");

    let rec = t.ok("dataset merge @ds_a @ds_b --out @merged --normalize case-and-whitespace --remap star=triangle --splits stratified --val 0.25 --seed 7");
    assert_match(&rec, json!({"format": "yolo", "classes": ["circle", "square", "triangle"]}));
    let (tr, va) = (vu(&rec["splits"]["train"]), vu(&rec["splits"]["val"]));
    assert!(tr + va == 12 && va >= 2 && vu(&rec["renamed_collisions"]) > 0, "{rec}");
    assert_eq!(t.ok("dataset check @merged")["clean"], true);

    let (code, lines, stderr) =
        t.run("dataset merge @ds_a @ds_b --out @merged_unmatched --remap missing=round --drop-class ghost");
    assert!(code == 0 && stderr.contains("unmatched --remap") && stderr.contains("unmatched --drop-class"));
    let w = json!({"unmatched_remaps": ["missing"], "unmatched_drops": ["ghost"]});
    assert_match(lines.last().unwrap(), w);

    t.bads(&[
        "dataset merge @ds_a --out @bad_out --val 0.2",
        "dataset merge nonexistent_ds --out @bad_out --normalize case-and-whitespace --remap car=auto --remap Car=truck",
    ]);
}

#[test]
fn dataset_filter_filters_classes_splits_and_converts_format() {
    let t = Cli::new("cli-dataset-filter");
    t.ok("dataset synth @src --images 12 --imgsz 64 --classes circle,square,triangle --seed 3");

    let rec =
        t.ok("dataset filter @src --out @filtered_coco --include-class circle --drop-empty-images --to coco");
    assert_match(&rec, json!({"from": "yolo", "to": "coco", "classes": ["circle"]}));
    assert!(vu(&rec["boxes"]) > 0 && t.ok("dataset check @filtered_coco")["clean"] == true);

    t.bad("dataset filter @src --out @bad_out --min-box-area 1.5");
    assert_eq!(
        t.ok("dataset filter @src --out @typo_out --exclude-class quda")["unmatched_classes"],
        json!(["quda"])
    );

    let err = t.err_msg(
        1,
        "invalid_dataset",
        "matched the filter",
        "dataset filter @src --out @empty_out --min-image-width 65",
    );
    assert!(!vs(&err["message"]).contains("no readable images"));
}

#[test]
fn dataset_check_perceptual_detects_recompressed_split_leakage() {
    let t = Cli::new("cli-dataset-perceptual");
    let img = textured_image(7);
    let mut jpeg_buf = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_buf, 75).encode_image(&img).unwrap();
    let files = [
        ("data.yaml", b"names:\n  0: obj\ntrain: images/train\nval: images/val\n".as_slice()),
        ("images/val/scene_a_recomp.jpg", &jpeg_buf.into_inner()),
        ("labels/train/scene_a.txt", b"0 0.5 0.5 0.3 0.3\n"),
        ("labels/val/scene_a_recomp.txt", b"0 0.5 0.5 0.3 0.3\n"),
        ("labels/train/other.txt", b"0 0.5 0.5 0.3 0.3\n"),
    ];
    write_files(&t, &files);
    std::fs::create_dir_all(t.join("images/train")).unwrap();
    img.save(t.join("images/train/scene_a.png")).unwrap();
    textured_image(200).save(t.join("images/train/other.png")).unwrap();

    let plain = t.ok("dataset check @.");
    assert_match(&plain, json!({"clean": true, "counts": {"split_leakage": 0}}));
    assert!(plain.get("perceptual").is_none());

    let (code, lines, _) = t.run("dataset check @. --perceptual --dhash-threshold 6 --fix-dry-run");
    assert!(code == 1 && lines[1]["error"]["code"] == "dataset_issues");
    assert_match(&lines[0], json!({"clean": false, "perceptual": {"threshold": 6}}));
    assert!(
        vu(&lines[0]["counts"]["split_leakage"]) >= 1
            && vu(&lines[0]["perceptual"]["near_duplicate_leakage"]) >= 1
    );
    // Studio labels the issue by the start of its message. A match can be a different image, so the advice is to look.
    let leak = varr(&lines[0]["issues"])
        .iter()
        .find(|i| vs(&i["message"]).starts_with("perceptual split leakage ("))
        .unwrap();
    assert!(vs(&leak["fix"]).starts_with("compare the two images first"), "{leak}");

    let (code, human, _) = folo(&["dataset", "check", s(&t), "--perceptual", "--dhash-threshold", "6"]);
    assert!(code == 1 && human.contains("perceptually near-duplicate images across splits"));
    assert!(human.contains("look at the near-duplicates, then remove duplicate copies"));
    assert!(!human.contains("identical image content across splits"));
    t.usage("dataset check @. --perceptual --headers-only");
}

#[test]
fn dataset_export_coco_modes_splits_and_errors() {
    let t = Cli::new("cli-dataset-export-coco");
    t.ok("dataset synth @src --images 10 --imgsz 64 --classes circle,square --seed 13");

    let (src, out_copy) = (t.join("src"), t.join("coco_copy"));
    let a = [
        "dataset",
        "export",
        s(&src),
        "--out",
        s(&out_copy),
        "--description",
        "sprint 14 export",
        "--format",
        "coco",
        "--pretty",
        "--json",
    ];
    let (rc, lines, err) = run_cmd_json(folo_cmd().args(a));
    assert_eq!(rc, 0, "{err}");
    let rec = lines.into_iter().last().unwrap();
    let exp = json!({"from": "yolo", "format": "coco", "images": "copy", "pretty": true, "categories": 2});
    assert_match(&rec, exp);
    assert_eq!(vu(&rec["splits"]["train"]) + vu(&rec["splits"]["val"]), 10);
    assert!(vu(&rec["boxes"]) > 0 && varr(&rec["exported_splits"]).len() == 2);
    let train_raw = std::fs::read_to_string(out_copy.join("annotations/instances_train.json")).unwrap();
    assert!(train_raw.contains('\n'));
    assert_eq!(serde_json::from_str::<Value>(&train_raw).unwrap()["info"]["description"], "sprint 14 export");
    assert_match(&t.ok("dataset check @coco_copy"), json!({"clean": true, "format": "coco"}));

    let rec = t.ok("dataset export @src --out @coco_link --images link --split val --split test");
    let sp = varr(&rec["exported_splits"]);
    assert!(rec["images"] == "link" && sp.len() == 1 && sp[0]["split"] == "val");
    assert_eq!(vu(&sp[0]["linked_images"]) + vu(&sp[0]["copied_images"]), vu(&sp[0]["images"]));
    assert!(!t.join("coco_link/annotations/instances_train.json").exists());
    assert!(t.join("coco_link/annotations/instances_val.json").is_file());

    let rec = t.ok("dataset export @src --out @coco_ref --images reference");
    assert!(rec["images"] == "reference" && !t.join("coco_ref/images").exists());
    assert!(vu(&rec["exported_splits"][0]["referenced_images"]) > 0);

    t.exists("dataset export @src --out @coco_copy");
    t.usage("dataset export @src --out @src/nested");
    t.err(1, "invalid_dataset", "dataset export @src --out @coco_missing_split --split test");
    assert!(!t.join("coco_missing_split/.folo-unfinished").exists());

    t.ok("dataset export @src --out @src/stray_missing/../../coco_via_dotdot --images reference");
    assert!(!src.join("stray_missing").exists());
    assert!(t.join("coco_via_dotdot/annotations/instances_train.json").is_file());
}

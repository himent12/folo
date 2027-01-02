//! Integration tests for `folo dataset merge`, `folo dataset filter`, `folo dataset export`,
//! and `folo dataset check --perceptual` (64-bit `dHash` near-duplicate and cross-split leakage detection).

use crate::common::{Cli, assert_match, varr, vs, vu, write_files};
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
fn dataset_merge_filter_and_export_coco() {
    let t = Cli::new("cli-dataset-curate");
    t.ok("dataset synth @ds_a --images 6 --imgsz 64 --classes circle,square --seed 1");
    t.ok("dataset synth @ds_b --images 6 --imgsz 64 --classes Circle,star --seed 2");

    // 1. Merge: normalize, remap, stratified split, collision rename, unmatched warnings, validation.
    let rec = t.ok("dataset merge @ds_a @ds_b --out @merged --normalize case-and-whitespace --remap star=triangle --splits stratified --val 0.25 --seed 7");
    assert_match(&rec, json!({"format": "yolo", "classes": ["circle", "square", "triangle"]}));
    assert!(
        vu(&rec["splits"]["train"]) + vu(&rec["splits"]["val"]) == 12 && vu(&rec["renamed_collisions"]) > 0
    );
    assert_eq!(t.ok("dataset check @merged")["clean"], true);
    let (code, lines, stderr) =
        t.run("dataset merge @ds_a @ds_b --out @merged_warn --remap missing=round --drop-class ghost");
    assert!(code == 0 && stderr.contains("unmatched --remap"));
    assert_match(
        lines.last().unwrap(),
        json!({"unmatched_remaps": ["missing"], "unmatched_drops": ["ghost"]}),
    );
    t.bads(&[
        "dataset merge @ds_a --out @bad --val 0.2",
        "dataset merge nope --out @bad --normalize case-and-whitespace --remap car=auto --remap Car=truck",
    ]);

    // 2. Filter: include-class + coco conversion + unmatched warning + empty result error.
    let f = t.ok(
        "dataset filter @merged --out @filtered_coco --include-class circle --drop-empty-images --to coco",
    );
    assert_match(&f, json!({"from": "yolo", "to": "coco", "classes": ["circle"]}));
    assert!(vu(&f["boxes"]) > 0 && t.ok("dataset check @filtered_coco")["clean"] == true);
    t.bad("dataset filter @merged --out @bad --min-box-area 1.5");
    assert_eq!(
        t.ok("dataset filter @merged --out @typo --exclude-class quda")["unmatched_classes"],
        json!(["quda"])
    );
    t.err_msg(
        1,
        "invalid_dataset",
        "matched the filter",
        "dataset filter @merged --out @empty --min-image-width 65",
    );

    // 3. Export COCO: copy/link/reference modes, pretty/description, split filtering, error guards.
    let exp = t
        .lines_extra(
            "dataset export @ds_a --out @coco_copy --format coco --pretty",
            &["--description", "sprint 14 export"],
        )
        .pop()
        .unwrap();
    assert_match(
        &exp,
        json!({"from": "yolo", "format": "coco", "images": "copy", "pretty": true, "categories": 2}),
    );
    let train_raw = std::fs::read_to_string(t.join("coco_copy/annotations/instances_train.json")).unwrap();
    assert!(
        train_raw.contains('\n')
            && serde_json::from_str::<Value>(&train_raw).unwrap()["info"]["description"]
                == "sprint 14 export"
    );
    assert_eq!(t.ok("dataset check @coco_copy")["clean"], true);

    let link = t.ok("dataset export @ds_a --out @coco_link --images link --split val --split test");
    assert!(
        link["images"] == "link"
            && varr(&link["exported_splits"]).len() == 1
            && !t.join("coco_link/annotations/instances_train.json").exists()
    );
    let ref_e = t.ok("dataset export @ds_a --out @coco_ref --images reference");
    assert!(ref_e["images"] == "reference" && !t.join("coco_ref/images").exists());
    t.exists("dataset export @ds_a --out @coco_copy");
    t.usage("dataset export @ds_a --out @ds_a/nested");
    t.err(1, "invalid_dataset", "dataset export @ds_a --out @coco_missing --split test");
    t.ok("dataset export @ds_a --out @ds_a/stray/../../coco_dotdot --images reference");
    assert!(
        !t.join("ds_a/stray").exists() && t.join("coco_dotdot/annotations/instances_train.json").is_file()
    );
}

#[test]
fn dataset_check_perceptual_detects_recompressed_split_leakage() {
    let t = Cli::new("cli-dataset-perceptual");
    let img = textured_image(7);
    let mut jpeg_buf = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_buf, 75).encode_image(&img).unwrap();
    write_files(
        &t,
        &[
            ("data.yaml", b"names:\n  0: obj\ntrain: images/train\nval: images/val\n"),
            ("images/val/scene_a_recomp.jpg", &jpeg_buf.into_inner()),
            ("labels/train/scene_a.txt", b"0 0.5 0.5 0.3 0.3\n"),
            ("labels/val/scene_a_recomp.txt", b"0 0.5 0.5 0.3 0.3\n"),
            ("labels/train/other.txt", b"0 0.5 0.5 0.3 0.3\n"),
        ],
    );
    std::fs::create_dir_all(t.join("images/train")).unwrap();
    img.save(t.join("images/train/scene_a.png")).unwrap();
    textured_image(200).save(t.join("images/train/other.png")).unwrap();

    assert_match(&t.ok("dataset check @."), json!({"clean": true, "counts": {"split_leakage": 0}}));
    let (code, lines, _) = t.run("dataset check @. --perceptual --dhash-threshold 6 --fix-dry-run");
    assert!(
        code == 1
            && lines[1]["error"]["code"] == "dataset_issues"
            && vu(&lines[0]["perceptual"]["near_duplicate_leakage"]) >= 1
    );
    let leak = varr(&lines[0]["issues"])
        .iter()
        .find(|i| vs(&i["message"]).starts_with("perceptual split leakage ("))
        .unwrap();
    assert!(vs(&leak["fix"]).starts_with("compare the two images first"));
    let (code, human, _) = t.run_raw("dataset check @. --perceptual --dhash-threshold 6");
    assert!(code == 1 && human.contains("perceptually near-duplicate images across splits"));
    t.usage("dataset check @. --perceptual --headers-only");
}

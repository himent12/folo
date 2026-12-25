//! End-to-end tests for per-box pseudo-label soft scores in `folo-data`:
//! COCO `ann["score"]` loading, YOLO `soft_scores.jsonl` sidecar loading + validation,
//! exact lockstep propagation through every augmentation, and deterministic `DataLoader` collation.

mod common;

use std::sync::Arc;

use folo_data::augment::{
    AugmentConfig, BoxFilter, TrainTransform, affine_sample, copy_paste, flip_lr, flip_ud, mixup,
    mosaic_affine, mosaic4, random_affine, random_erasing,
};
use folo_data::convert::{VocExportOptions, convert, export_voc};
use folo_data::curate::{
    CollisionPolicy, DedupOptions, FilterConfig, MergeConfig, RemapConfig, filter_dataset, remap_classes,
    write_deduplicated, write_filtered, write_merged,
};
use folo_data::pack::{pack, packed_len};
use folo_data::warp::Affine;
use folo_data::{
    BBox, CacheMode, DataError, DataLoader, Dataset, Format, Image, ImageFormat, InMemoryDataset,
    LetterboxOptions, LoaderConfig, OpenOptions, Rng, Sample, Split, encode, letterbox_sample, open,
    open_splits,
};
use folo_test_support::TestDir;

fn write_png(path: &std::path::Path, w: u32, h: u32, rgb: [u8; 3]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let img = Image::new(w, h, rgb);
    let bytes = encode(&img, ImageFormat::Png).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn write_txt(path: &std::path::Path, text: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, text).unwrap();
}

fn make_coco_fixture(dir: &std::path::Path, train_json: &str, val_json: Option<&str>) {
    write_png(&dir.join("train2017/a.png"), 64, 48, [40, 80, 120]);
    write_png(&dir.join("train2017/b.png"), 64, 48, [120, 40, 80]);
    write_txt(&dir.join("annotations/instances_train2017.json"), train_json);
    if let Some(vj) = val_json {
        write_png(&dir.join("val2017/v.png"), 64, 48, [60, 120, 60]);
        write_txt(&dir.join("annotations/instances_val2017.json"), vj);
    }
}

#[test]
fn coco_soft_scores_loading_mixed_defaults_zero_size_drop_and_validation() {
    // 1. Mixed real (omitted or 1.0) + pseudo (0 < score < 1) + zero-size box drop in lockstep;
    //    val split has no scores -> stays None (zero overhead).
    let d = TestDir::new("soft-coco-mixed");
    make_coco_fixture(
        d.path(),
        r#"{
          "images": [
            {"id": 1, "file_name": "a.png", "width": 64, "height": 48},
            {"id": 2, "file_name": "b.png", "width": 64, "height": 48}
          ],
          "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [4, 4, 20, 20], "score": 0.35},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [30, 10, 0, 10], "score": 0.99},
            {"id": 3, "image_id": 1, "category_id": 2, "bbox": [30, 10, 16, 16]},
            {"id": 4, "image_id": 2, "category_id": 1, "bbox": [10, 8, 12, 12], "score": 1.0},
            {"id": 5, "image_id": 2, "category_id": 2, "bbox": [28, 14, 14, 14], "score": 0.72}
          ],
          "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
        }"#,
        Some(
            r#"{
          "images": [{"id": 1, "file_name": "v.png", "width": 64, "height": 48}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [8, 8, 16, 16]}],
          "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
        }"#,
        ),
    );
    let ds = open(d.path()).unwrap();
    assert_eq!(ds.train.len(), 2);
    // Image 1: annotation 2 had zero width and was dropped alongside its 0.99 score; annotation 3 defaulted to 1.0.
    assert_eq!(ds.train.boxes(0).len(), 2);
    assert_eq!(ds.train.weights(0), Some([0.35, 1.0].as_slice()));
    assert_eq!(ds.train.get(0).unwrap().weights, Some(vec![0.35, 1.0]));
    // Image 2: explicit 1.0 + 0.72.
    assert_eq!(ds.train.boxes(1).len(), 2);
    assert_eq!(ds.train.weights(1), Some([1.0, 0.72].as_slice()));
    // Val split had no scores anywhere -> None zero-overhead path.
    assert_eq!(ds.val.weights(0), None);
    assert_eq!(ds.val.get(0).unwrap().weights, None);

    // 2. Absent score everywhere -> None zero-overhead path.
    let d_plain = TestDir::new("soft-coco-plain");
    make_coco_fixture(
        d_plain.path(),
        r#"{
          "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [4, 4, 20, 20]}],
          "categories": [{"id": 1, "name": "cat"}]
        }"#,
        None,
    );
    let plain = open(d_plain.path()).unwrap();
    assert_eq!(plain.train.weights(0), None);
    assert_eq!(plain.train.get(0).unwrap().weights, None);

    // 3. Invalid scores rejected with DataError::Format (0.0, negative, > 1.0, overflow 1e400, null, string).
    for (tag, score_json) in [
        ("zero", "0.0"),
        ("neg", "-0.25"),
        ("gt1", "1.001"),
        ("inf_ovf", "1e400"),
        ("null", "null"),
        ("str", "\"0.5\""),
    ] {
        let d_bad = TestDir::new(&format!("soft-coco-bad-{tag}"));
        make_coco_fixture(
            d_bad.path(),
            &format!(
                r#"{{
                  "images": [{{"id": 1, "file_name": "a.png", "width": 64, "height": 48}}],
                  "annotations": [{{"id": 1, "image_id": 1, "category_id": 1, "bbox": [4, 4, 20, 20], "score": {score_json}}}],
                  "categories": [{{"id": 1, "name": "cat"}}]
                }}"#
            ),
            None,
        );
        let err = open(d_bad.path()).unwrap_err();
        assert!(matches!(err, DataError::Format(_)), "{tag}: expected Format error, got {err:?}");
    }

    // 4. `parse_tolerant` fallback: an overflowing parsed field (e.g. `bbox: [1e400, ...]`) must NOT
    //    mask an invalid or out-of-range `score` on the same annotation.
    for (tag, score_json) in
        [("ovf_bad_str", "\"bad\""), ("ovf_gt1", "1.5"), ("ovf_null", "null"), ("ovf_score_ovf", "1e400")]
    {
        let d_ovf = TestDir::new(&format!("soft-coco-ovf-{tag}"));
        make_coco_fixture(
            d_ovf.path(),
            &format!(
                r#"{{
                  "images": [{{"id": 1, "file_name": "a.png", "width": 64, "height": 48}}],
                  "annotations": [
                    {{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1e400, 4, 20, 20], "score": {score_json}}}
                  ],
                  "categories": [{{"id": 1, "name": "cat"}}]
                }}"#
            ),
            None,
        );
        let err = open(d_ovf.path()).unwrap_err();
        assert!(matches!(err, DataError::Format(_)), "{tag}: expected Format error, got {err:?}");
    }

    // 5. Overflowing fallback row with a *valid* score (`bbox: [1e400, ...], score: 0.5`) alongside a clean
    //    unweighted annotation is skipped as a broken row without flipping `has_scores` on the split.
    let d_ovf_ok = TestDir::new("soft-coco-ovf-valid-score");
    make_coco_fixture(
        d_ovf_ok.path(),
        r#"{
          "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
          "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [4, 4, 20, 20]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [1e400, 10, 12, 12], "score": 0.5}
          ],
          "categories": [{"id": 1, "name": "cat"}]
        }"#,
        None,
    );
    let ds_ovf_ok = open(d_ovf_ok.path()).unwrap();
    assert_eq!(ds_ovf_ok.train.len(), 1);
    assert_eq!(ds_ovf_ok.train.boxes(0).len(), 1);
    assert_eq!(ds_ovf_ok.train.weights(0), None);
}

#[test]
fn yolo_soft_scores_sidecar_matching_alignment_and_fail_closed_validation() {
    // 1. Valid sidecar matching relative path, images/-stripped path, basename, dropped duplicate/zero-size lines,
    //    empty background image, and unlisted real/val images -> None.
    let d = TestDir::new("soft-yolo-ok");
    write_txt(&d.join("data.yaml"), "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n");
    write_png(&d.join("images/train/rel.png"), 64, 64, [20, 40, 60]);
    write_txt(&d.join("labels/train/rel.txt"), "0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n");
    write_png(&d.join("images/train/sub/strip.png"), 64, 64, [30, 50, 70]);
    // Line 1 is duplicate of line 0, line 2 is zero-width, line 3 survives -> weights [0.81, 0.33].
    write_txt(
        &d.join("labels/train/sub/strip.txt"),
        "0 0.25 0.25 0.2 0.2\n0 0.25 0.25 0.2 0.2\n1 0.5 0.5 0.0 0.2\n1 0.75 0.75 0.2 0.2\n",
    );
    write_png(&d.join("images/train/base.png"), 64, 64, [40, 60, 80]);
    write_txt(&d.join("labels/train/base.txt"), "0 0.5 0.5 0.3 0.3\n");
    write_png(&d.join("images/train/bg.png"), 64, 64, [50, 70, 90]); // no label file
    write_png(&d.join("images/train/unlisted.png"), 64, 64, [60, 80, 100]);
    write_txt(&d.join("labels/train/unlisted.txt"), "0 0.5 0.5 0.4 0.4\n");
    write_png(&d.join("images/val/v.png"), 64, 64, [70, 90, 110]);
    write_txt(&d.join("labels/val/v.txt"), "1 0.5 0.5 0.2 0.2\n");
    write_txt(
        &d.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/rel.png\",\"is_pseudo\":true,\"scores\":[0.55,0.92]}\n\
         {\"file\":\"train/sub/strip.png\",\"is_pseudo\":true,\"scores\":[0.81,0.11,0.22,0.33]}\n\
         {\"file\":\"base.png\",\"is_pseudo\":false,\"scores\":[1.0]}\n\
         {\"file\":\"bg.png\",\"is_pseudo\":true,\"scores\":[]}\n",
    );

    let ds = open(d.path()).unwrap();
    let find_w = |split: &folo_data::FileDataset, suffix: &str| {
        let idx = split
            .entries()
            .iter()
            .position(|e| e.image.to_string_lossy().replace('\\', "/").ends_with(suffix))
            .unwrap_or_else(|| panic!("missing {suffix}"));
        (split.boxes(idx).len(), split.weights(idx).map(|w| w.to_vec()))
    };
    assert_eq!(find_w(&ds.train, "images/train/rel.png"), (2, Some(vec![0.55, 0.92])));
    assert_eq!(find_w(&ds.train, "images/train/sub/strip.png"), (2, Some(vec![0.81, 0.33])));
    assert_eq!(find_w(&ds.train, "images/train/base.png"), (1, Some(vec![1.0])));
    assert_eq!(find_w(&ds.train, "images/train/bg.png"), (0, None));
    assert_eq!(find_w(&ds.train, "images/train/unlisted.png"), (1, None));
    assert_eq!(find_w(&ds.val, "images/val/v.png"), (1, None));
    assert!(ds.sources.iter().any(|p| p.file_name().and_then(|n| n.to_str()) == Some("soft_scores.jsonl")));

    // 2. Absent soft_scores.jsonl -> zero overhead (all weights None).
    std::fs::remove_file(d.join("soft_scores.jsonl")).unwrap();
    let plain = open(d.path()).unwrap();
    assert!(plain.train.entries().iter().all(|e| e.weights.is_none()));
    assert!(plain.val.entries().iter().all(|e| e.weights.is_none()));

    // 3. Fail-closed validation: length mismatch (too few, too many, non-empty on missing label),
    //    out-of-range score, duplicate key, bad JSON.
    let bad_cases = [
        ("too_few", "{\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n"),
        ("too_many", "{\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[0.5,0.6,0.7]}\n"),
        ("bg_nonempty", "{\"file\":\"bg.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n"),
        ("score_zero", "{\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[0.0,0.5]}\n"),
        ("score_neg", "{\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[-0.1,0.5]}\n"),
        ("score_gt1", "{\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[0.5,1.01]}\n"),
        (
            "dup_key",
            "{\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[0.5,0.6]}\n\
             {\"file\":\"rel.png\",\"is_pseudo\":true,\"scores\":[0.7,0.8]}\n",
        ),
        ("malformed", "{not json}\n"),
    ];
    for (tag, content) in bad_cases {
        write_txt(&d.join("soft_scores.jsonl"), content);
        let err = open(d.path()).unwrap_err();
        assert!(matches!(err, DataError::Format(_)), "{tag}: expected Format error, got {err:?}");
    }
}

#[test]
fn yolo_soft_scores_rejects_ambiguous_basenames_alias_collisions_and_normalizes_dotdot() {
    // 1. Cross-split ambiguous basename: images/train/0001.png & images/val/0001.png.
    let d_cross = TestDir::new("soft-yolo-cross-ambig");
    write_txt(&d_cross.join("data.yaml"), "path: .\ntrain: images/train\nval: images/val\nnames: [cat]\n");
    write_png(&d_cross.join("images/train/0001.png"), 32, 32, [10, 20, 30]);
    write_txt(&d_cross.join("labels/train/0001.txt"), "0 0.5 0.5 0.2 0.2\n");
    write_png(&d_cross.join("images/val/0001.png"), 32, 32, [40, 50, 60]);
    write_txt(&d_cross.join("labels/val/0001.txt"), "0 0.5 0.5 0.3 0.3\n");
    write_txt(
        &d_cross.join("soft_scores.jsonl"),
        "{\"file\":\"0001.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n",
    );

    assert!(matches!(open(d_cross.path()).unwrap_err(), DataError::Format(_)));
    // Must also fail closed when opening ONLY Val or ONLY Train via `open_splits`.
    assert!(matches!(
        open_splits(d_cross.path(), &OpenOptions::default(), &[Split::Val]).unwrap_err(),
        DataError::Format(_)
    ));
    assert!(matches!(
        open_splits(d_cross.path(), &OpenOptions::default(), &[Split::Train]).unwrap_err(),
        DataError::Format(_)
    ));
    // Disambiguated with relative path -> succeeds cleanly (val stays None).
    write_txt(
        &d_cross.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/0001.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n",
    );
    let ds = open(d_cross.path()).unwrap();
    assert_eq!(ds.train.weights(0), Some([0.5].as_slice()));
    assert_eq!(ds.val.weights(0), None);

    // 2. Subdirectory ambiguous basename within a single split: cam1/0001.png & cam2/0001.png.
    let d_sub = TestDir::new("soft-yolo-sub-ambig");
    write_txt(&d_sub.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write_png(&d_sub.join("images/train/cam1/0001.png"), 32, 32, [10, 20, 30]);
    write_txt(&d_sub.join("labels/train/cam1/0001.txt"), "0 0.5 0.5 0.2 0.2\n");
    write_png(&d_sub.join("images/train/cam2/0001.png"), 32, 32, [40, 50, 60]);
    write_txt(&d_sub.join("labels/train/cam2/0001.txt"), "0 0.5 0.5 0.3 0.3\n");
    write_txt(
        &d_sub.join("soft_scores.jsonl"),
        "{\"file\":\"0001.png\",\"is_pseudo\":true,\"scores\":[0.4]}\n",
    );
    assert!(matches!(open(d_sub.path()).unwrap_err(), DataError::Format(_)));
    write_txt(
        &d_sub.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/cam1/0001.png\",\"is_pseudo\":true,\"scores\":[0.4]}\n\
         {\"file\":\"train/cam2/0001.png\",\"is_pseudo\":true,\"scores\":[0.8]}\n",
    );
    let ds_sub = open(d_sub.path()).unwrap();
    assert_eq!(ds_sub.train.len(), 2);
    let w_sub = |suffix: &str| {
        let i = ds_sub
            .train
            .entries()
            .iter()
            .position(|e| e.image.to_string_lossy().replace('\\', "/").ends_with(suffix))
            .unwrap();
        ds_sub.train.weights(i).unwrap().to_vec()
    };
    assert_eq!(w_sub("cam1/0001.png"), vec![0.4]);
    assert_eq!(w_sub("cam2/0001.png"), vec![0.8]);

    // 3. Alias-key collisions matching the same image must fail closed.
    let d_alias = TestDir::new("soft-yolo-alias");
    write_txt(&d_alias.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write_png(&d_alias.join("images/train/a.png"), 32, 32, [15, 25, 35]);
    write_txt(&d_alias.join("labels/train/a.txt"), "0 0.5 0.5 0.2 0.2\n");
    for (tag, sidecar) in [
        (
            "rel_and_stripped",
            "{\"file\":\"images/train/a.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n\
             {\"file\":\"train/a.png\",\"is_pseudo\":true,\"scores\":[0.6]}\n",
        ),
        (
            "rel_and_basename",
            "{\"file\":\"images/train/a.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n\
             {\"file\":\"a.png\",\"is_pseudo\":true,\"scores\":[0.6]}\n",
        ),
        (
            "stripped_and_basename",
            "{\"file\":\"train/a.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n\
             {\"file\":\"a.png\",\"is_pseudo\":true,\"scores\":[0.6]}\n",
        ),
        (
            "dotdot_duplicate",
            "{\"file\":\"images/train/a.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n\
             {\"file\":\"images/train/../train/a.png\",\"is_pseudo\":true,\"scores\":[0.6]}\n",
        ),
    ] {
        write_txt(&d_alias.join("soft_scores.jsonl"), sidecar);
        let err = open(d_alias.path()).unwrap_err();
        assert!(matches!(err, DataError::Format(_)), "{tag}: expected Format error, got {err:?}");
    }

    // 4. Lexical `..` normalization on both scanned split paths and sidecar keys.
    let d_dd = TestDir::new("soft-yolo-dotdot");
    write_txt(&d_dd.join("data.yaml"), "path: .\ntrain: images/train/../train\nnames: [cat]\n");
    write_png(&d_dd.join("images/train/p.png"), 32, 32, [20, 30, 40]);
    write_txt(&d_dd.join("labels/train/p.txt"), "0 0.5 0.5 0.2 0.2\n");
    write_txt(
        &d_dd.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/p.png\",\"is_pseudo\":true,\"scores\":[0.77]}\n",
    );
    assert_eq!(open(d_dd.path()).unwrap().train.weights(0), Some([0.77].as_slice()));
    write_txt(&d_dd.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write_txt(
        &d_dd.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/../train/p.png\",\"is_pseudo\":true,\"scores\":[0.63]}\n",
    );
    assert_eq!(open(d_dd.path()).unwrap().train.weights(0), Some([0.63].as_slice()));

    // 5. Leading whitespace in filenames is significant and must not be trimmed onto another file.
    let d_ws = TestDir::new("soft-yolo-ws");
    write_txt(&d_ws.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write_png(&d_ws.join("images/train/ a.png"), 32, 32, [10, 20, 30]);
    write_txt(&d_ws.join("labels/train/ a.txt"), "0 0.5 0.5 0.2 0.2\n");
    write_png(&d_ws.join("images/train/a.png"), 32, 32, [40, 50, 60]);
    write_txt(&d_ws.join("labels/train/a.txt"), "0 0.5 0.5 0.2 0.2\n");
    write_txt(
        &d_ws.join("soft_scores.jsonl"),
        "{\"file\":\" a.png\",\"is_pseudo\":true,\"scores\":[0.33]}\n\
         {\"file\":\"a.png\",\"is_pseudo\":true,\"scores\":[0.88]}\n",
    );
    let ds_ws = open(d_ws.path()).unwrap();
    let ws_w = |name: &str| {
        let i = ds_ws
            .train
            .entries()
            .iter()
            .position(|e| e.image.file_name().and_then(|n| n.to_str()) == Some(name))
            .unwrap();
        ds_ws.train.weights(i).unwrap().to_vec()
    };
    assert_eq!(ws_w(" a.png"), vec![0.33]);
    assert_eq!(ws_w("a.png"), vec![0.88]);
}

#[test]
fn soft_weights_propagate_in_lockstep_through_all_augmentations_and_loader() {
    // Encode each box's weight uniquely as a function of its class id: class c -> w(c) = 0.2 + 0.17 * c
    // so after ANY clip/drop/shuffle/fuse we can verify every surviving box carries its exact original weight!
    let w_of = |cls: u32| 0.2 + 0.17 * cls as f32;
    let check_lockstep = |s: &Sample, tag: &str| {
        let ws = s.weights.as_ref().unwrap_or_else(|| panic!("{tag}: expected Some(weights)"));
        assert_eq!(ws.len(), s.boxes.len(), "{tag}: weights len != boxes len");
        for (b, &w) in s.boxes.iter().zip(ws) {
            let want = w_of(b.class);
            assert!((w - want).abs() < 1e-6, "{tag}: class {} got weight {w}, want {want}", b.class);
        }
    };

    let mk_weighted = |seed: u64, w: u32, h: u32| {
        let mut s = common::random_rect_sample(seed, w, h, 4);
        // Reassign unique classes 0..n so each box maps 1:1 to a unique weight.
        for (i, b) in s.boxes.iter_mut().enumerate() {
            b.class = (i % 4) as u32;
        }
        s.weights = Some(s.boxes.iter().map(|b| w_of(b.class)).collect());
        s
    };

    let s0 = mk_weighted(11, 96, 80);
    let s1 = mk_weighted(22, 80, 96);
    let s2 = mk_weighted(33, 64, 64);
    let mut s3_unweighted = common::random_rect_sample(44, 64, 64, 3);
    s3_unweighted.weights = None;

    // 1. Letterbox preserves weights (and None stays None).
    let (lb_w, _) = letterbox_sample(&s0, 64, 64, &LetterboxOptions::default());
    check_lockstep(&lb_w, "letterbox");
    let (lb_u, _) = letterbox_sample(&s3_unweighted, 64, 64, &LetterboxOptions::default());
    assert!(lb_u.weights.is_none());

    // 2. Flips preserve weights in lockstep.
    let mut fl = s0.clone();
    flip_lr(&mut fl);
    flip_ud(&mut fl);
    check_lockstep(&fl, "flips");

    // 3. Affine + random_affine drop clipped/tiny boxes in lockstep with weights.
    let mut box_drop_sample = Sample {
        image: Image::new(64, 64, [30, 30, 30]),
        boxes: vec![
            BBox::new(0, 0.05, 0.05, 0.06, 0.06), // pushed off-canvas by translation -> dropped
            BBox::new(1, 0.50, 0.50, 0.40, 0.40), // survives
            BBox::new(2, 0.70, 0.70, 0.30, 0.30), // survives
        ],
        weights: Some(vec![w_of(0), w_of(1), w_of(2)]),
    };
    let filter_strict = BoxFilter { min_px: 4.0, min_area_ratio: 0.3, max_aspect: 100.0 };
    let shifted = affine_sample(&box_drop_sample, &Affine::translate(-20.0, -20.0), 64, 64, &filter_strict);
    assert_eq!(shifted.boxes.len(), 2);
    check_lockstep(&shifted, "affine_drop");

    let aff_cfg =
        AugmentConfig { degrees: 15.0, shear: 4.0, scale: 0.4, translate: 0.2, ..Default::default() };
    for seed in 0..8u64 {
        let out = random_affine(&s0, 64, 64, &aff_cfg, &mut Rng::new(seed));
        check_lockstep(&out, "random_affine");
    }

    // 4. Mosaic4 & mosaic_affine (including mixed weighted + unweighted donor -> unweighted donor gets 1.0).
    let m4 = mosaic4([&s0, &s1, &s2, &s0], 64, &mut Rng::new(5));
    check_lockstep(&m4, "mosaic4");
    let ma = mosaic_affine([&s0, &s1, &s2, &s0], 64, &aff_cfg, &mut Rng::new(5));
    check_lockstep(&ma, "mosaic_affine");
    let m4_mixed = mosaic4([&s0, &s3_unweighted, &s3_unweighted, &s3_unweighted], 64, &mut Rng::new(7));
    assert!(m4_mixed.weights.as_ref().unwrap().len() == m4_mixed.boxes.len());
    assert!(m4_mixed.weights.as_ref().unwrap().contains(&1.0));
    assert!(m4_mixed.weights.as_ref().unwrap().iter().any(|&w| (w - 1.0).abs() > 1e-3));

    // 5. Mixup (both weighted AND mixed weighted + unweighted).
    let mut mx = lb_w.clone();
    mixup(&mut mx, &letterbox_sample(&s1, 64, 64, &LetterboxOptions::default()).0, &mut Rng::new(9));
    check_lockstep(&mx, "mixup_both");
    let mut mx_mixed = lb_u.clone();
    mixup(&mut mx_mixed, &lb_w, &mut Rng::new(9));
    let mx_ws = mx_mixed.weights.as_ref().unwrap();
    assert_eq!(mx_ws.len(), lb_u.boxes.len() + lb_w.boxes.len());
    assert!(mx_ws[..lb_u.boxes.len()].iter().all(|&w| w == 1.0));
    assert_eq!(&mx_ws[lb_u.boxes.len()..], lb_w.weights.as_ref().unwrap().as_slice());

    // 6. Copy-paste (unweighted dst + weighted donor -> dst boxes get 1.0, pasted boxes get donor weights).
    let mut cp_dst = Sample {
        image: Image::new(64, 64, [10, 10, 10]),
        boxes: vec![BBox::new(3, 0.15, 0.15, 0.2, 0.2)],
        weights: None,
    };
    let cp_donor = Sample {
        image: Image::new(64, 64, [200, 100, 50]),
        boxes: vec![
            BBox::new(0, 0.80, 0.80, 0.2, 0.2),
            BBox::new(1, 0.80, 0.20, 0.2, 0.2),
            BBox::new(2, 0.20, 0.80, 0.2, 0.2),
        ],
        weights: Some(vec![w_of(0), w_of(1), w_of(2)]),
    };
    copy_paste(&mut cp_dst, &cp_donor, &BoxFilter::default(), &mut Rng::new(3));
    assert!(cp_dst.boxes.len() > 1);
    let cp_ws = cp_dst.weights.as_ref().unwrap();
    assert_eq!(cp_ws.len(), cp_dst.boxes.len());
    assert_eq!(cp_ws[0], 1.0);
    for (b, &w) in cp_dst.boxes[1..].iter().zip(&cp_ws[1..]) {
        assert!((w - w_of(b.class)).abs() < 1e-6);
    }

    // 7. Random erasing drops occluded boxes in lockstep with their weights.
    let mut dropped_any = false;
    for seed in 0..64u64 {
        box_drop_sample.boxes = vec![
            BBox::new(0, 0.5, 0.5, 0.04, 0.04),
            BBox::new(1, 0.2, 0.2, 0.04, 0.04),
            BBox::new(2, 0.8, 0.8, 0.04, 0.04),
            BBox::new(3, 0.5, 0.5, 0.8, 0.8),
        ];
        box_drop_sample.weights = Some(vec![w_of(0), w_of(1), w_of(2), w_of(3)]);
        let before = box_drop_sample.boxes.len();
        random_erasing(&mut box_drop_sample, &mut Rng::new(seed));
        check_lockstep(&box_drop_sample, "random_erasing");
        if box_drop_sample.boxes.len() < before {
            dropped_any = true;
        }
    }
    assert!(dropped_any, "expected at least one seed to erase a tiny box");

    // 8. Full TrainTransform planar vs apply_rect parity AND DataLoader determinism (workers 0/2/4, CacheMode::Ram)
    //    plus zero-overhead target_weights: None on unweighted dataset.
    let weighted_ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: (0..8).map(|k| mk_weighted(100 + k, 64, 64)).collect(),
        classes: ["c0", "c1", "c2", "c3"].map(String::from).into(),
        split: Split::Train,
    });
    let full_aug = AugmentConfig {
        mosaic: 0.75,
        mixup: 0.5,
        copy_paste: 0.5,
        degrees: 8.0,
        shear: 2.0,
        flipud: 0.5,
        fliplr: 0.5,
        erasing_prob: 0.5,
        ..Default::default()
    };
    let tf = TrainTransform::train(64, full_aug, 0, 10);
    for i in 0..8 {
        let mut r1 = Rng::new(700 + i as u64);
        let tr = tf.apply_dataset(&*weighted_ds, i, &mut r1).unwrap();
        check_lockstep(&tr.sample, "train_transform");
    }

    let base_lcfg = LoaderConfig {
        batch_size: 4,
        imgsz: 64,
        workers: 0,
        seed: 42,
        augment: Some(full_aug),
        epochs: 10,
        ..Default::default()
    };
    let b0: Vec<_> = DataLoader::new(weighted_ds.clone(), base_lcfg.clone())
        .unwrap()
        .epoch(0)
        .map(Result::unwrap)
        .collect();
    for batch in &b0 {
        let ws = batch.target_weights.as_ref().expect("weighted dataset must emit target_weights");
        assert_eq!(ws.len(), batch.targets.len());
        for (row, &w) in batch.targets.iter().zip(ws) {
            assert!((w - w_of(row[1] as u32)).abs() < 1e-6);
        }
    }
    for (workers, cache) in [(2, CacheMode::None), (4, CacheMode::None), (2, CacheMode::Ram)] {
        let l = DataLoader::new(weighted_ds.clone(), LoaderConfig { workers, cache, ..base_lcfg.clone() })
            .unwrap();
        let got: Vec<_> = l.epoch(0).map(Result::unwrap).collect();
        assert_eq!(got, b0, "workers={workers} cache={cache:?}");
    }

    // Unweighted dataset -> target_weights MUST be None (zero-overhead path).
    let plain_ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: (0..8).map(|k| common::random_rect_sample(200 + k, 64, 64, 3)).collect(),
        classes: ["c0", "c1", "c2", "c3"].map(String::from).into(),
        split: Split::Train,
    });
    for batch in DataLoader::new(plain_ds, base_lcfg).unwrap().epoch(0) {
        assert!(batch.unwrap().target_weights.is_none());
    }
}

#[test]
fn soft_scores_preserved_across_curate_convert_pack_and_voc_fails_closed() {
    let find_w = |split: &folo_data::FileDataset, name: &str| {
        let idx = split
            .entries()
            .iter()
            .position(|e| e.image.file_name().and_then(|n| n.to_str()) == Some(name))
            .unwrap_or_else(|| panic!("missing image {name}"));
        (split.boxes(idx).len(), split.weights(idx).map(|w| w.to_vec()))
    };

    // Dataset 0: mixed weighted + unweighted YOLO dataset (with an unweighted val split).
    let d0 = TestDir::new("soft-export-ds0");
    write_txt(&d0.join("data.yaml"), "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n");
    write_png(&d0.join("images/train/img_a.png"), 64, 64, [20, 40, 60]);
    write_txt(&d0.join("labels/train/img_a.txt"), "0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n");
    write_png(&d0.join("images/train/img_real.png"), 64, 64, [80, 40, 20]);
    write_txt(&d0.join("labels/train/img_real.txt"), "0 0.5 0.5 0.25 0.25\n");
    write_png(&d0.join("images/val/v.png"), 64, 64, [40, 90, 40]);
    write_txt(&d0.join("labels/val/v.txt"), "1 0.5 0.5 0.3 0.3\n");
    write_txt(
        &d0.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/img_a.png\",\"is_pseudo\":true,\"scores\":[0.35,0.85]}\n",
    );

    // Dataset 1: colliding filename (`img_a.png`) + non-ASCII stem (`café.png`) exercising OS-alias path.
    let d1 = TestDir::new("soft-export-ds1");
    write_txt(&d1.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat, dog]\n");
    write_png(&d1.join("images/train/img_a.png"), 64, 64, [100, 120, 140]);
    write_txt(&d1.join("labels/train/img_a.txt"), "1 0.4 0.4 0.2 0.2\n");
    write_png(&d1.join("images/train/caf\u{00e9}.png"), 64, 64, [140, 100, 120]);
    write_txt(&d1.join("labels/train/caf\u{00e9}.txt"), "0 0.6 0.6 0.2 0.2\n");
    write_txt(
        &d1.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/img_a.png\",\"is_pseudo\":true,\"scores\":[0.62]}\n\
         {\"file\":\"images/train/caf\u{00e9}.png\",\"is_pseudo\":true,\"scores\":[0.44]}\n",
    );

    let ds0 = open(d0.path()).unwrap();
    let ds1 = open(d1.path()).unwrap();

    // 1. `write_merged`: preserves aligned scores under collision-prefixed and non-ASCII output filenames.
    let out_merge = TestDir::new("soft-export-merged");
    let merge_dir = out_merge.join("out");
    write_merged(
        &[&ds0, &ds1],
        &merge_dir,
        &MergeConfig { collisions: CollisionPolicy::PrefixOnCollision, ..Default::default() },
    )
    .unwrap();
    assert!(merge_dir.join("soft_scores.jsonl").is_file());
    let merged = open(&merge_dir).unwrap();
    assert_eq!(find_w(&merged.train, "ds0_img_a.png"), (2, Some(vec![0.35, 0.85])));
    assert_eq!(find_w(&merged.train, "ds1_img_a.png"), (1, Some(vec![0.62])));
    assert_eq!(find_w(&merged.train, "caf\u{00e9}.png"), (1, Some(vec![0.44])));
    assert_eq!(find_w(&merged.train, "img_real.png"), (1, None));
    assert_eq!(find_w(&merged.val, "v.png"), (1, None));

    // 2. `write_filtered` -> YOLO and COCO preserve surviving box scores in lockstep.
    let filter_cfg = FilterConfig { include_classes: Some(vec!["cat".into()]), ..Default::default() };
    let out_fyolo = TestDir::new("soft-export-filter-yolo");
    write_filtered(&ds0, &out_fyolo.join("out"), Format::Yolo, &filter_cfg).unwrap();
    let fyolo = open(out_fyolo.join("out")).unwrap();
    assert_eq!(find_w(&fyolo.train, "img_a.png"), (1, Some(vec![0.35])));
    assert_eq!(find_w(&fyolo.train, "img_real.png"), (1, None));
    assert_eq!(find_w(&fyolo.val, "v.png"), (0, None));

    let out_fcoco = TestDir::new("soft-export-filter-coco");
    write_filtered(&ds0, &out_fcoco.join("out"), Format::Coco, &filter_cfg).unwrap();
    let fcoco = open(out_fcoco.join("out")).unwrap();
    assert_eq!(find_w(&fcoco.train, "img_a.png"), (1, Some(vec![0.35])));
    // COCO mixed-split defaults omitted real-image score to 1.0; val split stays unweighted None.
    assert_eq!(find_w(&fcoco.train, "img_real.png"), (1, Some(vec![1.0])));
    assert_eq!(find_w(&fcoco.val, "v.png"), (0, None));

    // 3. `write_deduplicated` preserves soft scores on surviving images.
    let d_dup = TestDir::new("soft-export-dedup-in");
    write_txt(&d_dup.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write_png(&d_dup.join("images/train/a_keep.png"), 48, 48, [12, 34, 56]);
    write_txt(&d_dup.join("labels/train/a_keep.txt"), "0 0.5 0.5 0.3 0.3\n");
    std::fs::copy(d_dup.join("images/train/a_keep.png"), d_dup.join("images/train/z_dup.png")).unwrap();
    write_txt(&d_dup.join("labels/train/z_dup.txt"), "0 0.5 0.5 0.3 0.3\n");
    write_txt(
        &d_dup.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/a_keep.png\",\"is_pseudo\":true,\"scores\":[0.73]}\n\
         {\"file\":\"images/train/z_dup.png\",\"is_pseudo\":true,\"scores\":[0.21]}\n",
    );
    let out_dedup = TestDir::new("soft-export-dedup-out");
    write_deduplicated(&open(d_dup.path()).unwrap(), &out_dedup.join("out"), &DedupOptions::default())
        .unwrap();
    let deduped = open(out_dedup.join("out")).unwrap();
    assert_eq!(deduped.train.len(), 1);
    assert_eq!(deduped.train.weights(0), Some([0.73].as_slice()));

    // 4. `convert(Yolo)` (with subdir filename collision) & `convert(Coco)` round-trip scores identically.
    let d_sub = TestDir::new("soft-export-sub");
    write_txt(&d_sub.join("data.yaml"), "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n");
    write_png(&d_sub.join("images/train/cam1/0001.png"), 64, 64, [10, 20, 30]);
    write_txt(&d_sub.join("labels/train/cam1/0001.txt"), "0 0.4 0.4 0.2 0.2\n");
    write_png(&d_sub.join("images/train/cam2/0001.png"), 64, 64, [40, 50, 60]);
    write_txt(&d_sub.join("labels/train/cam2/0001.txt"), "1 0.6 0.6 0.2 0.2\n");
    write_png(&d_sub.join("images/val/v.png"), 64, 64, [70, 80, 90]);
    write_txt(&d_sub.join("labels/val/v.txt"), "0 0.5 0.5 0.2 0.2\n");
    write_txt(
        &d_sub.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/cam1/0001.png\",\"is_pseudo\":true,\"scores\":[0.31]}\n\
         {\"file\":\"images/train/cam2/0001.png\",\"is_pseudo\":true,\"scores\":[0.91]}\n",
    );
    let ds_sub = open(d_sub.path()).unwrap();

    let out_cyolo = TestDir::new("soft-export-conv-yolo");
    convert(&ds_sub, &out_cyolo.join("out"), Format::Yolo).unwrap();
    let cyolo = open(out_cyolo.join("out")).unwrap();
    let mut got_w: Vec<f32> = cyolo.train.entries().iter().map(|e| e.weights.as_ref().unwrap()[0]).collect();
    got_w.sort_by(f32::total_cmp);
    assert_eq!(got_w, vec![0.31, 0.91]);
    assert_eq!(cyolo.val.weights(0), None);

    let out_ccoco = TestDir::new("soft-export-conv-coco");
    convert(&ds_sub, &out_ccoco.join("out"), Format::Coco).unwrap();
    let val_json = std::fs::read_to_string(out_ccoco.join("out/annotations/instances_val.json")).unwrap();
    assert!(!val_json.contains("\"score\""));
    let ccoco = open(out_ccoco.join("out")).unwrap();
    let mut got_cw: Vec<f32> = ccoco.train.entries().iter().map(|e| e.weights.as_ref().unwrap()[0]).collect();
    got_cw.sort_by(f32::total_cmp);
    assert_eq!(got_cw, vec![0.31, 0.91]);
    assert_eq!(ccoco.val.weights(0), None);

    // 5. `convert(Voc)` / `export_voc` fails closed on weighted splits without creating output,
    //    while exporting an unweighted-only split (`Val`) succeeds.
    let out_voc = TestDir::new("soft-export-voc");
    let voc_bad_dir = out_voc.join("rejected");
    let voc_err = convert(&ds0, &voc_bad_dir, Format::Voc).unwrap_err();
    assert!(matches!(voc_err, DataError::Config(_)), "expected Config error, got {voc_err:?}");
    assert!(!voc_bad_dir.exists());
    let voc_val_dir = out_voc.join("val_only");
    export_voc(&ds0, &voc_val_dir, &VocExportOptions { splits: vec![Split::Val], ..Default::default() })
        .unwrap();
    assert!(voc_val_dir.join("Annotations/v.xml").is_file());

    // 6. Unweighted exports emit NO `soft_scores.jsonl` and NO `"score"` field in COCO JSON.
    let d_plain = TestDir::new("soft-export-plain");
    write_txt(&d_plain.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write_png(&d_plain.join("images/train/p.png"), 64, 64, [50, 50, 50]);
    write_txt(&d_plain.join("labels/train/p.txt"), "0 0.5 0.5 0.2 0.2\n");
    let plain = open(d_plain.path()).unwrap();

    let out_pm = TestDir::new("soft-export-plain-merge");
    write_merged(&[&plain], &out_pm.join("out"), &MergeConfig::default()).unwrap();
    assert!(!out_pm.join("out/soft_scores.jsonl").exists());

    let out_py = TestDir::new("soft-export-plain-yolo");
    convert(&plain, &out_py.join("out"), Format::Yolo).unwrap();
    assert!(!out_py.join("out/soft_scores.jsonl").exists());

    let out_pc = TestDir::new("soft-export-plain-coco");
    convert(&plain, &out_pc.join("out"), Format::Coco).unwrap();
    let plain_coco_json =
        std::fs::read_to_string(out_pc.join("out/annotations/instances_train.json")).unwrap();
    assert!(!plain_coco_json.contains("\"score\""));

    // 7. `pack` / `packed_len` round-trip `soft_scores.jsonl` on weighted datasets, omit it on unweighted
    //    ones, and reject malformed entry weights before emitting any tar bytes.
    let mut tar_w = Vec::new();
    let len_w = pack(&ds0, &mut tar_w).unwrap();
    assert_eq!(len_w, packed_len(&ds0).unwrap());
    assert!(tar_w.windows(b"soft_scores.jsonl".len()).any(|w| w == b"soft_scores.jsonl"));
    let unpack_dir = TestDir::new("soft-export-pack-unpack");
    tar::Archive::new(std::io::Cursor::new(&tar_w)).unpack(unpack_dir.path()).unwrap();
    let unpacked = open(unpack_dir.path()).unwrap();
    assert_eq!(unpacked.train.len(), ds0.train.len());
    for i in 0..ds0.train.len() {
        assert_eq!(unpacked.train.weights(i), ds0.train.weights(i));
    }
    assert_eq!(unpacked.val.weights(0), None);

    let mut tar_u = Vec::new();
    let len_u = pack(&plain, &mut tar_u).unwrap();
    assert_eq!(len_u, packed_len(&plain).unwrap());
    assert!(!tar_u.windows(b"soft_scores.jsonl".len()).any(|w| w == b"soft_scores.jsonl"));

    // 8. Filtering/remapping all boxes away normalizes emptied weights to `None` (allowing VOC export),
    //    while malformed entry weights fail closed in `filter_dataset`, `remap_classes`, `export_voc`, and `pack`.
    let emptied = filter_dataset(
        &ds0,
        &FilterConfig { exclude_classes: vec!["cat".into(), "dog".into()], ..Default::default() },
    )
    .unwrap();
    assert!(emptied.train.entries().iter().all(|e| e.boxes.is_empty() && e.weights.is_none()));
    let out_voc_empty = TestDir::new("soft-export-voc-emptied");
    export_voc(&emptied, &out_voc_empty.join("out"), &VocExportOptions::default()).unwrap();

    let mut bad_entries = ds0.train.entries().to_vec();
    bad_entries[0].weights = Some(vec![0.5]); // mismatch: 2 boxes, 1 weight
    let bad_ds = folo_data::LoadedDataset {
        train: folo_data::FileDataset::new(Split::Train, ds0.classes.clone(), bad_entries),
        val: folo_data::FileDataset::new(Split::Val, ds0.classes.clone(), Vec::new()),
        test: folo_data::FileDataset::new(Split::Test, ds0.classes.clone(), Vec::new()),
        ..ds0.clone()
    };
    assert!(matches!(filter_dataset(&bad_ds, &FilterConfig::default()).unwrap_err(), DataError::Config(_)));
    assert!(matches!(remap_classes(&bad_ds, &RemapConfig::default()).unwrap_err(), DataError::Config(_)));
    let out_voc_bad = TestDir::new("soft-export-voc-malformed");
    assert!(matches!(
        export_voc(&bad_ds, &out_voc_bad.join("out"), &VocExportOptions::default()).unwrap_err(),
        DataError::Config(_)
    ));
    let mut tar_bad = Vec::new();
    assert!(matches!(pack(&bad_ds, &mut tar_bad).unwrap_err(), DataError::Config(_)));
    assert!(tar_bad.is_empty(), "pack must validate weights before writing tar bytes");
}

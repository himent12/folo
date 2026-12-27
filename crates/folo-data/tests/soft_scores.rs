//! End-to-end tests for per-box pseudo-label soft scores in `folo-data`:
//! COCO `ann["score"]` loading, YOLO `soft_scores.jsonl` sidecar loading + validation,
//! exact lockstep propagation through every augmentation, and deterministic `DataLoader` collation.

mod common;

use common::loader::{assert_workers_parity, in_mem_ds, load_batches};
use common::{TempDir, find_entry_weights, unpack_tar, write, write_png, write_yolo_ds};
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
    BBox, CacheMode, DataError, Dataset, Format, Image, LetterboxOptions, LoaderConfig, OpenOptions, Rng,
    Sample, Split, letterbox_sample, open, open_splits,
};
use std::path::Path;

fn make_coco_fixture(dir: &Path, train_json: &str, val_json: Option<&str>) {
    write_png(&dir.join("train2017/a.png"), 64, 48, [40, 80, 120]);
    write_png(&dir.join("train2017/b.png"), 64, 48, [120, 40, 80]);
    write(&dir.join("annotations/instances_train2017.json"), train_json);
    if let Some(vj) = val_json {
        write_png(&dir.join("val2017/v.png"), 64, 48, [60, 120, 60]);
        write(&dir.join("annotations/instances_val2017.json"), vj);
    }
}

fn single_coco_ann(bbox_x: &str, score_json: &str) -> String {
    format!(
        r#"{{"images":[{{"id":1,"file_name":"a.png","width":64,"height":48}}],"annotations":[{{"id":1,"image_id":1,"category_id":1,"bbox":[{bbox_x},4,20,20],"score":{score_json}}}],"categories":[{{"id":1,"name":"cat"}}]}}"#
    )
}

fn sidecar_lines(rows: &[(&str, bool, &str)]) -> String {
    rows.iter()
        .map(|(f, p, s)| format!(r#"{{"file":"{f}","is_pseudo":{p},"scores":[{s}]}}"#))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

#[track_caller]
fn assert_format_err<T: std::fmt::Debug>(res: folo_data::Result<T>, ctx: &str) {
    let err = res.unwrap_err();
    assert!(matches!(err, DataError::Format(_)), "{ctx}: expected Format error, got {err:?}");
}

#[test]
fn coco_soft_scores_loading_mixed_defaults_zero_size_drop_and_validation() {
    let d = TempDir::new("soft-coco-mixed");
    make_coco_fixture(
        d.path(),
        r#"{"images":[{"id":1,"file_name":"a.png","width":64,"height":48},{"id":2,"file_name":"b.png","width":64,"height":48}],
          "annotations":[
            {"id":1,"image_id":1,"category_id":1,"bbox":[4,4,20,20],"score":0.35},
            {"id":2,"image_id":1,"category_id":2,"bbox":[30,10,0,10],"score":0.99},
            {"id":3,"image_id":1,"category_id":2,"bbox":[30,10,16,16]},
            {"id":4,"image_id":2,"category_id":1,"bbox":[10,8,12,12],"score":1.0},
            {"id":5,"image_id":2,"category_id":2,"bbox":[28,14,14,14],"score":0.72}
          ],"categories":[{"id":1,"name":"cat"},{"id":2,"name":"dog"}]}"#,
        Some(
            r#"{"images":[{"id":1,"file_name":"v.png","width":64,"height":48}],
          "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[8,8,16,16]}],
          "categories":[{"id":1,"name":"cat"},{"id":2,"name":"dog"}]}"#,
        ),
    );
    let ds = open(d.path()).unwrap();
    assert_eq!((ds.train.len(), ds.train.boxes(0).len(), ds.train.boxes(1).len()), (2, 2, 2));
    assert_eq!(ds.train.weights(0), Some([0.35, 1.0].as_slice()));
    assert_eq!(ds.train.get(0).unwrap().weights, Some(vec![0.35, 1.0]));
    assert_eq!(ds.train.weights(1), Some([1.0, 0.72].as_slice()));
    assert_eq!((ds.val.weights(0), ds.val.get(0).unwrap().weights), (None, None));

    let d_plain = TempDir::new("soft-coco-plain");
    make_coco_fixture(
        d_plain.path(),
        r#"{"images":[{"id":1,"file_name":"a.png","width":64,"height":48}],"annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[4,4,20,20]}],"categories":[{"id":1,"name":"cat"}]}"#,
        None,
    );
    let plain = open(d_plain.path()).unwrap();
    assert_eq!((plain.train.weights(0), plain.train.get(0).unwrap().weights), (None, None));

    for (tag, bbox_x, score_json) in [
        ("zero", "4", "0.0"),
        ("neg", "4", "-0.25"),
        ("gt1", "4", "1.001"),
        ("inf_ovf", "4", "1e400"),
        ("null", "4", "null"),
        ("str", "4", "\"0.5\""),
        ("ovf_bad_str", "1e400", "\"bad\""),
        ("ovf_gt1", "1e400", "1.5"),
        ("ovf_null", "1e400", "null"),
        ("ovf_score_ovf", "1e400", "1e400"),
    ] {
        let d_bad = TempDir::new(&format!("soft-coco-bad-{tag}"));
        make_coco_fixture(d_bad.path(), &single_coco_ann(bbox_x, score_json), None);
        assert_format_err(open(d_bad.path()), tag);
    }

    let d_ovf_ok = TempDir::new("soft-coco-ovf-valid-score");
    make_coco_fixture(
        d_ovf_ok.path(),
        r#"{"images":[{"id":1,"file_name":"a.png","width":64,"height":48}],"annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[4,4,20,20]},{"id":2,"image_id":1,"category_id":1,"bbox":[1e400,10,12,12],"score":0.5}],"categories":[{"id":1,"name":"cat"}]}"#,
        None,
    );
    let ds_ovf_ok = open(d_ovf_ok.path()).unwrap();
    assert_eq!(
        (ds_ovf_ok.train.len(), ds_ovf_ok.train.boxes(0).len(), ds_ovf_ok.train.weights(0)),
        (1, 1, None)
    );
}

#[test]
fn yolo_soft_scores_sidecar_matching_alignment_and_fail_closed_validation() {
    let d = TempDir::new("soft-yolo-ok");
    write_yolo_ds(
        d.path(),
        "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n",
        &[
            ("train", "rel.png", (64, 64), [20, 40, 60], Some("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n")),
            (
                "train",
                "sub/strip.png",
                (64, 64),
                [30, 50, 70],
                Some("0 0.25 0.25 0.2 0.2\n0 0.25 0.25 0.2 0.2\n1 0.5 0.5 0.0 0.2\n1 0.75 0.75 0.2 0.2\n"),
            ),
            ("train", "base.png", (64, 64), [40, 60, 80], Some("0 0.5 0.5 0.3 0.3\n")),
            ("train", "bg.png", (64, 64), [50, 70, 90], None),
            ("train", "unlisted.png", (64, 64), [60, 80, 100], Some("0 0.5 0.5 0.4 0.4\n")),
            ("val", "v.png", (64, 64), [70, 90, 110], Some("1 0.5 0.5 0.2 0.2\n")),
        ],
    );
    write(
        &d.join("soft_scores.jsonl"),
        sidecar_lines(&[
            ("images/train/rel.png", true, "0.55,0.92"),
            ("train/sub/strip.png", true, "0.81,0.11,0.22,0.33"),
            ("base.png", false, "1.0"),
            ("bg.png", true, ""),
        ]),
    );

    let ds = open(d.path()).unwrap();
    for (suffix, want) in [
        ("images/train/rel.png", (2, Some(vec![0.55, 0.92]))),
        ("images/train/sub/strip.png", (2, Some(vec![0.81, 0.33]))),
        ("images/train/base.png", (1, Some(vec![1.0]))),
        ("images/train/bg.png", (0, None)),
        ("images/train/unlisted.png", (1, None)),
    ] {
        assert_eq!(find_entry_weights(&ds.train, suffix), want, "{suffix}");
    }
    assert_eq!(find_entry_weights(&ds.val, "images/val/v.png"), (1, None));
    assert!(ds.sources.iter().any(|p| p.file_name().and_then(|n| n.to_str()) == Some("soft_scores.jsonl")));

    std::fs::remove_file(d.join("soft_scores.jsonl")).unwrap();
    let plain = open(d.path()).unwrap();
    assert!(plain.train.entries().iter().chain(plain.val.entries()).all(|e| e.weights.is_none()));

    for (tag, content) in [
        ("too_few", sidecar_lines(&[("rel.png", true, "0.5")])),
        ("too_many", sidecar_lines(&[("rel.png", true, "0.5,0.6,0.7")])),
        ("bg_nonempty", sidecar_lines(&[("bg.png", true, "0.5")])),
        ("score_zero", sidecar_lines(&[("rel.png", true, "0.0,0.5")])),
        ("score_neg", sidecar_lines(&[("rel.png", true, "-0.1,0.5")])),
        ("score_gt1", sidecar_lines(&[("rel.png", true, "0.5,1.01")])),
        ("dup_key", sidecar_lines(&[("rel.png", true, "0.5,0.6"), ("rel.png", true, "0.7,0.8")])),
        ("malformed", "{not json}\n".into()),
    ] {
        write(&d.join("soft_scores.jsonl"), content);
        assert_format_err(open(d.path()), tag);
    }
}

#[test]
fn yolo_soft_scores_rejects_ambiguous_basenames_alias_collisions_and_normalizes_dotdot() {
    let d_cross = TempDir::new("soft-yolo-cross-ambig");
    write_yolo_ds(
        d_cross.path(),
        "path: .\ntrain: images/train\nval: images/val\nnames: [cat]\n",
        &[
            ("train", "0001.png", (32, 32), [10, 20, 30], Some("0 0.5 0.5 0.2 0.2\n")),
            ("val", "0001.png", (32, 32), [40, 50, 60], Some("0 0.5 0.5 0.3 0.3\n")),
        ],
    );
    write(&d_cross.join("soft_scores.jsonl"), sidecar_lines(&[("0001.png", true, "0.5")]));
    assert_format_err(open(d_cross.path()), "cross ambig");
    for split in [Split::Val, Split::Train] {
        assert_format_err(
            open_splits(d_cross.path(), &OpenOptions::default(), &[split]),
            "open_splits ambig",
        );
    }
    write(&d_cross.join("soft_scores.jsonl"), sidecar_lines(&[("images/train/0001.png", true, "0.5")]));
    let ds = open(d_cross.path()).unwrap();
    assert_eq!((ds.train.weights(0), ds.val.weights(0)), (Some([0.5].as_slice()), None));

    let d_sub = TempDir::new("soft-yolo-sub-ambig");
    write_yolo_ds(
        d_sub.path(),
        "path: .\ntrain: images/train\nnames: [cat]\n",
        &[
            ("train", "cam1/0001.png", (32, 32), [10, 20, 30], Some("0 0.5 0.5 0.2 0.2\n")),
            ("train", "cam2/0001.png", (32, 32), [40, 50, 60], Some("0 0.5 0.5 0.3 0.3\n")),
        ],
    );
    write(&d_sub.join("soft_scores.jsonl"), sidecar_lines(&[("0001.png", true, "0.4")]));
    assert_format_err(open(d_sub.path()), "sub ambig");
    write(
        &d_sub.join("soft_scores.jsonl"),
        sidecar_lines(&[("images/train/cam1/0001.png", true, "0.4"), ("train/cam2/0001.png", true, "0.8")]),
    );
    let ds_sub = open(d_sub.path()).unwrap();
    assert_eq!(ds_sub.train.len(), 2);
    assert_eq!(find_entry_weights(&ds_sub.train, "cam1/0001.png").1, Some(vec![0.4]));
    assert_eq!(find_entry_weights(&ds_sub.train, "cam2/0001.png").1, Some(vec![0.8]));

    let d_alias = TempDir::new("soft-yolo-alias");
    write_yolo_ds(
        d_alias.path(),
        "path: .\ntrain: images/train\nnames: [cat]\n",
        &[("train", "a.png", (32, 32), [15, 25, 35], Some("0 0.5 0.5 0.2 0.2\n"))],
    );
    for (tag, a, b) in [
        ("rel_and_stripped", "images/train/a.png", "train/a.png"),
        ("rel_and_basename", "images/train/a.png", "a.png"),
        ("stripped_and_basename", "train/a.png", "a.png"),
        ("dotdot_duplicate", "images/train/a.png", "images/train/../train/a.png"),
    ] {
        write(&d_alias.join("soft_scores.jsonl"), sidecar_lines(&[(a, true, "0.5"), (b, true, "0.6")]));
        assert_format_err(open(d_alias.path()), tag);
    }

    let d_dd = TempDir::new("soft-yolo-dotdot");
    write_yolo_ds(
        d_dd.path(),
        "path: .\ntrain: images/train/../train\nnames: [cat]\n",
        &[("train", "p.png", (32, 32), [20, 30, 40], Some("0 0.5 0.5 0.2 0.2\n"))],
    );
    write(&d_dd.join("soft_scores.jsonl"), sidecar_lines(&[("images/train/p.png", true, "0.77")]));
    assert_eq!(open(d_dd.path()).unwrap().train.weights(0), Some([0.77].as_slice()));
    write(&d_dd.join("data.yaml"), "path: .\ntrain: images/train\nnames: [cat]\n");
    write(&d_dd.join("soft_scores.jsonl"), sidecar_lines(&[("images/train/../train/p.png", true, "0.63")]));
    assert_eq!(open(d_dd.path()).unwrap().train.weights(0), Some([0.63].as_slice()));

    let d_ws = TempDir::new("soft-yolo-ws");
    write_yolo_ds(
        d_ws.path(),
        "path: .\ntrain: images/train\nnames: [cat]\n",
        &[
            ("train", " a.png", (32, 32), [10, 20, 30], Some("0 0.5 0.5 0.2 0.2\n")),
            ("train", "a.png", (32, 32), [40, 50, 60], Some("0 0.5 0.5 0.2 0.2\n")),
        ],
    );
    write(
        &d_ws.join("soft_scores.jsonl"),
        sidecar_lines(&[(" a.png", true, "0.33"), ("a.png", true, "0.88")]),
    );
    let ds_ws = open(d_ws.path()).unwrap();
    assert_eq!(find_entry_weights(&ds_ws.train, "/ a.png").1, Some(vec![0.33]));
    assert_eq!(find_entry_weights(&ds_ws.train, "/a.png").1, Some(vec![0.88]));
}

#[test]
fn soft_weights_propagate_in_lockstep_through_all_augmentations_and_loader() {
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
        for (i, b) in s.boxes.iter_mut().enumerate() {
            b.class = (i % 4) as u32;
        }
        s.weights = Some(s.boxes.iter().map(|b| w_of(b.class)).collect());
        s
    };

    let (s0, s1, s2) = (mk_weighted(11, 96, 80), mk_weighted(22, 80, 96), mk_weighted(33, 64, 64));
    let mut s3_unweighted = common::random_rect_sample(44, 64, 64, 3);
    s3_unweighted.weights = None;

    let (lb_w, _) = letterbox_sample(&s0, 64, 64, &LetterboxOptions::default());
    check_lockstep(&lb_w, "letterbox");
    let (lb_u, _) = letterbox_sample(&s3_unweighted, 64, 64, &LetterboxOptions::default());
    assert!(lb_u.weights.is_none());

    let mut fl = s0.clone();
    flip_lr(&mut fl);
    flip_ud(&mut fl);
    check_lockstep(&fl, "flips");

    let mut box_drop_sample = Sample {
        image: Image::new(64, 64, [30, 30, 30]),
        boxes: vec![
            BBox::new(0, 0.05, 0.05, 0.06, 0.06),
            BBox::new(1, 0.50, 0.50, 0.40, 0.40),
            BBox::new(2, 0.70, 0.70, 0.30, 0.30),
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
        check_lockstep(&random_affine(&s0, 64, 64, &aff_cfg, &mut Rng::new(seed)), "random_affine");
    }

    check_lockstep(&mosaic4([&s0, &s1, &s2, &s0], 64, &mut Rng::new(5)), "mosaic4");
    check_lockstep(&mosaic_affine([&s0, &s1, &s2, &s0], 64, &aff_cfg, &mut Rng::new(5)), "mosaic_affine");
    let m4_mixed = mosaic4([&s0, &s3_unweighted, &s3_unweighted, &s3_unweighted], 64, &mut Rng::new(7));
    let m4_ws = m4_mixed.weights.as_ref().unwrap();
    assert!(
        m4_ws.len() == m4_mixed.boxes.len()
            && m4_ws.contains(&1.0)
            && m4_ws.iter().any(|&w| (w - 1.0).abs() > 1e-3)
    );

    let mut mx = lb_w.clone();
    mixup(&mut mx, &letterbox_sample(&s1, 64, 64, &LetterboxOptions::default()).0, &mut Rng::new(9));
    check_lockstep(&mx, "mixup_both");
    let mut mx_mixed = lb_u.clone();
    mixup(&mut mx_mixed, &lb_w, &mut Rng::new(9));
    let mx_ws = mx_mixed.weights.as_ref().unwrap();
    assert_eq!(mx_ws.len(), lb_u.boxes.len() + lb_w.boxes.len());
    assert!(mx_ws[..lb_u.boxes.len()].iter().all(|&w| w == 1.0));
    assert_eq!(&mx_ws[lb_u.boxes.len()..], lb_w.weights.as_ref().unwrap().as_slice());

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
    assert_eq!((cp_ws.len(), cp_ws[0]), (cp_dst.boxes.len(), 1.0));
    for (b, &w) in cp_dst.boxes[1..].iter().zip(&cp_ws[1..]) {
        assert!((w - w_of(b.class)).abs() < 1e-6);
    }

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
        dropped_any |= box_drop_sample.boxes.len() < before;
    }
    assert!(dropped_any, "expected at least one seed to erase a tiny box");

    let weighted_ds = in_mem_ds(
        (0..8).map(|k| mk_weighted(100 + k, 64, 64)).collect(),
        &["c0", "c1", "c2", "c3"],
        Split::Train,
    );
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
        check_lockstep(
            &tf.apply_dataset(&*weighted_ds, i, &mut Rng::new(700 + i as u64)).unwrap().sample,
            "train_transform",
        );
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
    let b0 = assert_workers_parity(&weighted_ds, &base_lcfg, &[2, 4], 0);
    for batch in &b0 {
        let ws = batch.target_weights.as_ref().expect("weighted dataset must emit target_weights");
        assert_eq!(ws.len(), batch.targets.len());
        for (row, &w) in batch.targets.iter().zip(ws) {
            assert!((w - w_of(row[1] as u32)).abs() < 1e-6);
        }
    }
    assert_eq!(
        load_batches(
            &weighted_ds,
            LoaderConfig { workers: 2, cache: CacheMode::Ram, ..base_lcfg.clone() },
            0
        ),
        b0
    );

    let plain_ds = in_mem_ds(
        (0..8).map(|k| common::random_rect_sample(200 + k, 64, 64, 3)).collect(),
        &["c0", "c1", "c2", "c3"],
        Split::Train,
    );
    assert!(load_batches(&plain_ds, base_lcfg, 0).iter().all(|b| b.target_weights.is_none()));
}

#[test]
fn soft_scores_preserved_across_curate_convert_pack_and_voc_fails_closed() {
    let t = TempDir::new("soft-export");
    let (d0, d1) = (t.join("ds0"), t.join("ds1"));
    write_yolo_ds(
        &d0,
        "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n",
        &[
            ("train", "img_a.png", (64, 64), [20, 40, 60], Some("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n")),
            ("train", "img_real.png", (64, 64), [80, 40, 20], Some("0 0.5 0.5 0.25 0.25\n")),
            ("val", "v.png", (64, 64), [40, 90, 40], Some("1 0.5 0.5 0.3 0.3\n")),
        ],
    );
    write(&d0.join("soft_scores.jsonl"), sidecar_lines(&[("images/train/img_a.png", true, "0.35,0.85")]));

    write_yolo_ds(
        &d1,
        "path: .\ntrain: images/train\nnames: [cat, dog]\n",
        &[
            ("train", "img_a.png", (64, 64), [100, 120, 140], Some("1 0.4 0.4 0.2 0.2\n")),
            ("train", "caf\u{00e9}.png", (64, 64), [140, 100, 120], Some("0 0.6 0.6 0.2 0.2\n")),
        ],
    );
    write(
        &d1.join("soft_scores.jsonl"),
        sidecar_lines(&[
            ("images/train/img_a.png", true, "0.62"),
            ("images/train/caf\u{00e9}.png", true, "0.44"),
        ]),
    );
    let (ds0, ds1) = (open(&d0).unwrap(), open(&d1).unwrap());

    let merge_dir = t.join("merged");
    write_merged(
        &[&ds0, &ds1],
        &merge_dir,
        &MergeConfig { collisions: CollisionPolicy::PrefixOnCollision, ..Default::default() },
    )
    .unwrap();
    assert!(merge_dir.join("soft_scores.jsonl").is_file());
    let merged = open(&merge_dir).unwrap();
    for (name, want) in [
        ("ds0_img_a.png", (2, Some(vec![0.35, 0.85]))),
        ("ds1_img_a.png", (1, Some(vec![0.62]))),
        ("caf\u{00e9}.png", (1, Some(vec![0.44]))),
        ("img_real.png", (1, None)),
    ] {
        assert_eq!(find_entry_weights(&merged.train, name), want);
    }
    assert_eq!(find_entry_weights(&merged.val, "v.png"), (1, None));

    let filter_cfg = FilterConfig { include_classes: Some(vec!["cat".into()]), ..Default::default() };
    for (sub, fmt, real_w) in [("fyolo", Format::Yolo, None), ("fcoco", Format::Coco, Some(vec![1.0]))] {
        let out = t.join(sub);
        write_filtered(&ds0, &out, fmt, &filter_cfg).unwrap();
        let got = open(&out).unwrap();
        assert_eq!(find_entry_weights(&got.train, "img_a.png"), (1, Some(vec![0.35])));
        assert_eq!(find_entry_weights(&got.train, "img_real.png"), (1, real_w));
        assert_eq!(find_entry_weights(&got.val, "v.png"), (0, None));
    }

    let d_dup = t.join("dedup_in");
    write_yolo_ds(
        &d_dup,
        "path: .\ntrain: images/train\nnames: [cat]\n",
        &[("train", "a_keep.png", (48, 48), [12, 34, 56], Some("0 0.5 0.5 0.3 0.3\n"))],
    );
    std::fs::copy(d_dup.join("images/train/a_keep.png"), d_dup.join("images/train/z_dup.png")).unwrap();
    write(&d_dup.join("labels/train/z_dup.txt"), "0 0.5 0.5 0.3 0.3\n");
    write(
        &d_dup.join("soft_scores.jsonl"),
        sidecar_lines(&[("images/train/a_keep.png", true, "0.73"), ("images/train/z_dup.png", true, "0.21")]),
    );
    let out_dedup = t.join("dedup_out");
    write_deduplicated(&open(&d_dup).unwrap(), &out_dedup, &DedupOptions::default()).unwrap();
    let deduped = open(&out_dedup).unwrap();
    assert_eq!((deduped.train.len(), deduped.train.weights(0)), (1, Some([0.73].as_slice())));

    let d_sub = t.join("sub");
    write_yolo_ds(
        &d_sub,
        "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n",
        &[
            ("train", "cam1/0001.png", (64, 64), [10, 20, 30], Some("0 0.4 0.4 0.2 0.2\n")),
            ("train", "cam2/0001.png", (64, 64), [40, 50, 60], Some("1 0.6 0.6 0.2 0.2\n")),
            ("val", "v.png", (64, 64), [70, 80, 90], Some("0 0.5 0.5 0.2 0.2\n")),
        ],
    );
    write(
        &d_sub.join("soft_scores.jsonl"),
        sidecar_lines(&[
            ("images/train/cam1/0001.png", true, "0.31"),
            ("images/train/cam2/0001.png", true, "0.91"),
        ]),
    );
    let ds_sub = open(&d_sub).unwrap();
    for (sub, fmt) in [("cyolo", Format::Yolo), ("ccoco", Format::Coco)] {
        let out = t.join(sub);
        convert(&ds_sub, &out, fmt).unwrap();
        if fmt == Format::Coco {
            assert!(
                !std::fs::read_to_string(out.join("annotations/instances_val.json"))
                    .unwrap()
                    .contains("\"score\"")
            );
        }
        let got = open(&out).unwrap();
        let mut ws: Vec<f32> = got.train.entries().iter().map(|e| e.weights.as_ref().unwrap()[0]).collect();
        ws.sort_by(f32::total_cmp);
        assert_eq!((ws, got.val.weights(0)), (vec![0.31, 0.91], None));
    }

    let voc_bad_dir = t.join("voc_rejected");
    assert!(
        matches!(convert(&ds0, &voc_bad_dir, Format::Voc).unwrap_err(), DataError::Config(_))
            && !voc_bad_dir.exists()
    );
    let voc_val_dir = t.join("voc_val_only");
    export_voc(&ds0, &voc_val_dir, &VocExportOptions { splits: vec![Split::Val], ..Default::default() })
        .unwrap();
    assert!(voc_val_dir.join("Annotations/v.xml").is_file());

    let d_plain = t.join("plain");
    write_yolo_ds(
        &d_plain,
        "path: .\ntrain: images/train\nnames: [cat]\n",
        &[("train", "p.png", (64, 64), [50, 50, 50], Some("0 0.5 0.5 0.2 0.2\n"))],
    );
    let plain = open(&d_plain).unwrap();
    write_merged(&[&plain], &t.join("pm"), &MergeConfig::default()).unwrap();
    assert!(!t.join("pm/soft_scores.jsonl").exists());
    convert(&plain, &t.join("py"), Format::Yolo).unwrap();
    assert!(!t.join("py/soft_scores.jsonl").exists());
    convert(&plain, &t.join("pc"), Format::Coco).unwrap();
    assert!(
        !std::fs::read_to_string(t.join("pc/annotations/instances_train.json"))
            .unwrap()
            .contains("\"score\"")
    );

    let mut tar_w = Vec::new();
    assert_eq!(pack(&ds0, &mut tar_w).unwrap(), packed_len(&ds0).unwrap());
    assert!(tar_w.windows(b"soft_scores.jsonl".len()).any(|w| w == b"soft_scores.jsonl"));
    let unpack_dir = t.join("unpacked");
    unpack_tar(&tar_w, &unpack_dir);
    let unpacked = open(&unpack_dir).unwrap();
    assert_eq!(unpacked.train.len(), ds0.train.len());
    for i in 0..ds0.train.len() {
        assert_eq!(unpacked.train.weights(i), ds0.train.weights(i));
    }
    assert_eq!(unpacked.val.weights(0), None);

    let mut tar_u = Vec::new();
    assert_eq!(pack(&plain, &mut tar_u).unwrap(), packed_len(&plain).unwrap());
    assert!(!tar_u.windows(b"soft_scores.jsonl".len()).any(|w| w == b"soft_scores.jsonl"));

    let emptied = filter_dataset(
        &ds0,
        &FilterConfig { exclude_classes: vec!["cat".into(), "dog".into()], ..Default::default() },
    )
    .unwrap();
    assert!(emptied.train.entries().iter().all(|e| e.boxes.is_empty() && e.weights.is_none()));
    export_voc(&emptied, &t.join("voc_emptied"), &VocExportOptions::default()).unwrap();

    let mut bad_entries = ds0.train.entries().to_vec();
    bad_entries[0].weights = Some(vec![0.5]);
    let bad_ds = folo_data::LoadedDataset {
        train: folo_data::FileDataset::new(Split::Train, ds0.classes.clone(), bad_entries),
        val: folo_data::FileDataset::new(Split::Val, ds0.classes.clone(), Vec::new()),
        test: folo_data::FileDataset::new(Split::Test, ds0.classes.clone(), Vec::new()),
        ..ds0.clone()
    };
    assert!(matches!(filter_dataset(&bad_ds, &FilterConfig::default()).unwrap_err(), DataError::Config(_)));
    assert!(matches!(remap_classes(&bad_ds, &RemapConfig::default()).unwrap_err(), DataError::Config(_)));
    assert!(matches!(
        export_voc(&bad_ds, &t.join("voc_bad"), &VocExportOptions::default()).unwrap_err(),
        DataError::Config(_)
    ));
    let mut tar_bad = Vec::new();
    assert!(matches!(pack(&bad_ds, &mut tar_bad).unwrap_err(), DataError::Config(_)) && tar_bad.is_empty());
}

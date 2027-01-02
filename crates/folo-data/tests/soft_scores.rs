//! End-to-end tests for per-box pseudo-label soft scores in `folo-data`:
//! COCO `ann["score"]`, YOLO `soft_scores.jsonl`, augmentation lockstep, DataLoader collation, and curation/export/pack.

mod common;

use common::loader::{assert_workers_parity, in_mem_ds, load_batches, loader_cfg, rect_ds};
use common::{
    TempDir, assert_config_err, assert_format_err, find_entry_weights, unpack_tar, write, write_png,
    write_yolo_ds,
};
use folo_data::augment::{AugmentConfig, BoxFilter, TrainTransform, affine_sample, mixup, mosaic4};
use folo_data::convert::{VocExportOptions, convert, export_voc};
use folo_data::curate::{
    CollisionPolicy, DedupOptions, FilterConfig, MergeConfig, RemapConfig, filter_dataset, remap_classes,
    write_deduplicated, write_filtered, write_merged,
};
use folo_data::pack::{pack, packed_len};
use folo_data::warp::Affine;
use folo_data::{
    BBox, CacheMode, Dataset, Format, Image, LetterboxOptions, LoaderConfig, OpenOptions, Rng, Sample, Split,
    letterbox_sample, open, open_splits,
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

fn sidecar_lines(rows: &[(&str, bool, &str)]) -> String {
    rows.iter()
        .map(|(f, p, s)| format!(r#"{{"file":"{f}","is_pseudo":{p},"scores":[{s}]}}"#))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

const YAML_TWO: &str = "path: .\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n";
const BOX0: Option<&str> = Some("0 0.5 0.5 0.2 0.2\n");

fn write_scored_yolo(dir: &Path, yaml: &str, items: &[common::YoloItem<'_>], rows: &[(&str, bool, &str)]) {
    write_yolo_ds(dir, yaml, items);
    write(&dir.join("soft_scores.jsonl"), sidecar_lines(rows));
}

#[test]
fn coco_and_yolo_soft_scores_loading_validation_and_ambiguity() {
    let d = TempDir::new("soft-coco");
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
            r#"{"images":[{"id":1,"file_name":"v.png","width":64,"height":48}],"annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[8,8,16,16]}],"categories":[{"id":1,"name":"cat"},{"id":2,"name":"dog"}]}"#,
        ),
    );
    let ds = open(d.path()).unwrap();
    assert_eq!(
        (ds.train.weights(0), ds.train.weights(1), ds.val.weights(0)),
        (Some([0.35, 1.0].as_slice()), Some([1.0, 0.72].as_slice()), None)
    );

    for (tag, bx, sc) in
        [("zero", "4", "0.0"), ("gt1", "4", "1.001"), ("null", "4", "null"), ("ovf_inf", "1e400", "1e400")]
    {
        let db = TempDir::new(tag);
        make_coco_fixture(
            db.path(),
            &format!(
                r#"{{"images":[{{"id":1,"file_name":"a.png","width":64,"height":48}}],"annotations":[{{"id":1,"image_id":1,"category_id":1,"bbox":[{bx},4,20,20],"score":{sc}}}],"categories":[{{"id":1,"name":"cat"}}]}}"#
            ),
            None,
        );
        assert_format_err(open(db.path()), tag);
    }

    let dy = TempDir::new("soft-yolo");
    write_scored_yolo(
        dy.path(),
        YAML_TWO,
        &[
            ("train", "rel.png", (64, 64), [20, 40, 60], Some("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n")),
            (
                "train",
                "sub/strip.png",
                (64, 64),
                [30, 50, 70],
                Some("0 0.25 0.25 0.2 0.2\n0 0.25 0.25 0.2 0.2\n1 0.5 0.5 0.0 0.2\n1 0.75 0.75 0.2 0.2\n"),
            ),
            ("train", "bg.png", (64, 64), [50, 70, 90], None),
            ("train", "unlisted.png", (64, 64), [60, 80, 100], BOX0),
            ("val", "v.png", (64, 64), [70, 90, 110], Some("1 0.5 0.5 0.2 0.2\n")),
        ],
        &[
            ("images/train/rel.png", true, "0.55,0.92"),
            ("train/sub/strip.png", true, "0.81,0.11,0.22,0.33"),
            ("bg.png", true, ""),
        ],
    );
    let yds = open(dy.path()).unwrap();
    for (suf, want) in [
        ("images/train/rel.png", (2, Some(vec![0.55, 0.92]))),
        ("train/sub/strip.png", (2, Some(vec![0.81, 0.33]))),
        ("bg.png", (0, None)),
        ("unlisted.png", (1, None)),
    ] {
        assert_eq!(find_entry_weights(&yds.train, suf), want, "{suf}");
    }
    for (tag, body) in [
        ("too_few", sidecar_lines(&[("rel.png", true, "0.5")])),
        ("score_zero", sidecar_lines(&[("rel.png", true, "0.0,0.5")])),
        ("dup_key", sidecar_lines(&[("rel.png", true, "0.5,0.6"), ("rel.png", true, "0.7,0.8")])),
        ("malformed", "{bad}\n".into()),
    ] {
        write(&dy.join("soft_scores.jsonl"), body);
        assert_format_err(open(dy.path()), tag);
    }

    let dc = TempDir::new("soft-ambig");
    write_scored_yolo(
        dc.path(),
        YAML_TWO,
        &[("train", "0001.png", (32, 32), [10; 3], BOX0), ("val", "0001.png", (32, 32), [40; 3], BOX0)],
        &[("0001.png", true, "0.5")],
    );
    assert_format_err(open(dc.path()), "cross");
    assert_format_err(open_splits(dc.path(), &OpenOptions::default(), &[Split::Val]), "split");
    write(
        &dc.join("soft_scores.jsonl"),
        sidecar_lines(&[
            ("images/train/0001.png", true, "0.5"),
            ("images/train/../train/0001.png", true, "0.6"),
        ]),
    );
    assert_format_err(open(dc.path()), "alias dotdot");
    write(&dc.join("soft_scores.jsonl"), sidecar_lines(&[("images/train/../train/0001.png", true, "0.63")]));
    assert_eq!(open(dc.path()).unwrap().train.weights(0), Some([0.63].as_slice()));
}

#[test]
fn soft_weights_propagate_in_lockstep_through_all_augmentations_and_loader() {
    let w_of = |cls: u32| 0.2 + 0.17 * cls as f32;
    let check_lockstep = |s: &Sample, tag: &str| {
        let ws = s.weights.as_ref().expect(tag);
        assert!(
            ws.len() == s.boxes.len()
                && s.boxes.iter().zip(ws).all(|(b, &w)| (w - w_of(b.class)).abs() < 1e-6),
            "{tag}"
        );
    };
    let mk_weighted = |seed: u64, w: u32, h: u32| {
        let mut s = common::random_rect_sample(seed, w, h, 4);
        s.boxes.iter_mut().enumerate().for_each(|(i, b)| b.class = (i % 4) as u32);
        s.weights = Some(s.boxes.iter().map(|b| w_of(b.class)).collect());
        s
    };

    let s0 = mk_weighted(11, 96, 80);
    let mut s3_u = common::random_rect_sample(44, 64, 64, 3);
    s3_u.weights = None;

    let ((lb_w, _), (lb_u, _)) = (
        letterbox_sample(&s0, 64, 64, &LetterboxOptions::default()),
        letterbox_sample(&s3_u, 64, 64, &LetterboxOptions::default()),
    );
    check_lockstep(&lb_w, "letterbox");
    assert!(lb_u.weights.is_none());

    let drop_s = Sample {
        image: Image::new(64, 64, [30; 3]),
        boxes: vec![
            BBox::new(0, 0.05, 0.05, 0.06, 0.06),
            BBox::new(1, 0.50, 0.50, 0.40, 0.40),
            BBox::new(2, 0.70, 0.70, 0.30, 0.30),
        ],
        weights: Some(vec![w_of(0), w_of(1), w_of(2)]),
    };
    let shifted = affine_sample(
        &drop_s,
        &Affine::translate(-20.0, -20.0),
        64,
        64,
        &BoxFilter { min_px: 4.0, min_area_ratio: 0.3, max_aspect: 100.0 },
    );
    assert_eq!(shifted.boxes.len(), 2);
    check_lockstep(&shifted, "affine_drop");
    assert!(
        mosaic4([&s0, &s3_u, &s3_u, &s3_u], 64, &mut Rng::new(7)).weights.as_ref().unwrap().contains(&1.0)
    );

    let mut mx = lb_u.clone();
    mixup(&mut mx, &lb_w, &mut Rng::new(9));
    assert_eq!(&mx.weights.as_ref().unwrap()[lb_u.boxes.len()..], lb_w.weights.as_ref().unwrap().as_slice());

    let wds = in_mem_ds(
        (0..8).map(|k| mk_weighted(100 + k, 64, 64)).collect(),
        &["c0", "c1", "c2", "c3"],
        Split::Train,
    );
    let full = AugmentConfig {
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
    let tf = TrainTransform::train(64, full, 0, 10);
    check_lockstep(&tf.apply_dataset(&*wds, 0, &mut Rng::new(700)).unwrap().sample, "tf");
    let lcfg = LoaderConfig { epochs: 10, ..loader_cfg(4, 64, 0, 42, Some(full)) };
    let b0 = assert_workers_parity(&wds, &lcfg, &[2], 0);
    for batch in &b0 {
        let ws = batch.target_weights.as_ref().unwrap();
        assert!(batch.targets.iter().zip(ws).all(|(r, &w)| (w - w_of(r[1] as u32)).abs() < 1e-6));
    }
    assert_eq!(load_batches(&wds, LoaderConfig { workers: 2, cache: CacheMode::Ram, ..lcfg.clone() }, 0), b0);
    assert!(load_batches(&rect_ds(8, 200, 64, 0, 64, 3), lcfg, 0).iter().all(|b| b.target_weights.is_none()));
}

#[test]
fn soft_scores_preserved_across_curate_convert_pack_and_voc_fails_closed() {
    let t = TempDir::new("soft-export");
    let (d0, d1) = (t.join("ds0"), t.join("ds1"));
    write_scored_yolo(
        &d0,
        YAML_TWO,
        &[
            ("train", "img_a.png", (64, 64), [20, 40, 60], Some("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n")),
            ("train", "img_real.png", (64, 64), [80, 40, 20], BOX0),
            ("val", "v.png", (64, 64), [40, 90, 40], Some("1 0.5 0.5 0.3 0.3\n")),
        ],
        &[("images/train/img_a.png", true, "0.35,0.85")],
    );
    write_scored_yolo(
        &d1,
        "path: .\ntrain: images/train\nnames: [cat, dog]\n",
        &[("train", "img_a.png", (64, 64), [100, 120, 140], Some("1 0.4 0.4 0.2 0.2\n"))],
        &[("images/train/img_a.png", true, "0.62")],
    );
    let (ds0, ds1) = (open(&d0).unwrap(), open(&d1).unwrap());

    write_merged(
        &[&ds0, &ds1],
        &t.join("merged"),
        &MergeConfig { collisions: CollisionPolicy::PrefixOnCollision, ..Default::default() },
    )
    .unwrap();
    let merged = open(t.join("merged")).unwrap();
    assert_eq!(
        (
            find_entry_weights(&merged.train, "ds0_img_a.png"),
            find_entry_weights(&merged.train, "ds1_img_a.png"),
            find_entry_weights(&merged.train, "img_real.png")
        ),
        ((2, Some(vec![0.35, 0.85])), (1, Some(vec![0.62])), (1, None))
    );

    let fcfg = FilterConfig { include_classes: Some(vec!["cat".into()]), ..Default::default() };
    for (sub, fmt, rw) in [("fyolo", Format::Yolo, None), ("fcoco", Format::Coco, Some(vec![1.0]))] {
        write_filtered(&ds0, &t.join(sub), fmt, &fcfg).unwrap();
        let got = open(t.join(sub)).unwrap();
        assert_eq!(
            (find_entry_weights(&got.train, "img_a.png"), find_entry_weights(&got.train, "img_real.png")),
            ((1, Some(vec![0.35])), (1, rw))
        );
    }
    write_deduplicated(&ds0, &t.join("dedup_out"), &DedupOptions::default()).unwrap();
    assert_eq!(
        find_entry_weights(&open(t.join("dedup_out")).unwrap().train, "img_a.png").1,
        Some(vec![0.35, 0.85])
    );

    for (sub, fmt) in [("cyolo", Format::Yolo), ("ccoco", Format::Coco)] {
        convert(&ds0, &t.join(sub), fmt).unwrap();
        let got = open(t.join(sub)).unwrap();
        assert_eq!(
            (find_entry_weights(&got.train, "img_a.png").1, got.val.weights(0)),
            (Some(vec![0.35, 0.85]), None)
        );
    }
    assert_config_err(convert(&ds0, &t.join("voc_bad"), Format::Voc), "voc");
    assert!(!t.join("voc_bad").exists());
    export_voc(
        &ds0,
        &t.join("voc_val"),
        &VocExportOptions { splits: vec![Split::Val], ..Default::default() },
    )
    .unwrap();

    let mut tar = Vec::new();
    assert_eq!(pack(&ds0, &mut tar).unwrap(), packed_len(&ds0).unwrap());
    unpack_tar(&tar, &t.join("unpacked"));
    let unp = open(t.join("unpacked")).unwrap();
    assert_eq!((unp.train.weights(0), unp.val.weights(0)), (ds0.train.weights(0), None));

    let mut bad_e = ds0.train.entries().to_vec();
    bad_e[0].weights = Some(vec![0.5]);
    let bad_ds = folo_data::LoadedDataset {
        train: folo_data::FileDataset::new(Split::Train, ds0.classes.clone(), bad_e),
        ..ds0
    };
    assert_config_err(filter_dataset(&bad_ds, &FilterConfig::default()), "filter");
    assert_config_err(remap_classes(&bad_ds, &RemapConfig::default()), "remap");
    assert_config_err(export_voc(&bad_ds, &t.join("vb"), &VocExportOptions::default()), "voc");
    assert_config_err(pack(&bad_ds, &mut Vec::new()), "pack");
}

//! Integration tests for dataset merging, class remapping, subset filtering, and perceptual (`dHash`)
//! near-duplicate / cross-split leakage auditing.

mod common;

use common::{TempDir, assert_ds, save_img, voc_xml, write, write_json, write_png, write_yolo_ds};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    AuditOptions, BBox, ClassNormalize, CollisionPolicy, Dataset, FileDataset, FilterConfig, Format, Image,
    ImageEntry, ImageFormat, LetterboxOptions, MergeConfig, MergeSplitPolicy, OpenOptions, RemapConfig,
    Split, SplitConfig, dhash_file, dhash_image, filter_dataset, hamming_distance, letterbox, merge_datasets,
    merge_paths, open, open_with, remap_classes, write_filtered, write_merged,
};
use serde_json::json;
use std::collections::HashMap;

fn crop_border(img: &Image, mx: u32, my: u32) -> Image {
    let (nw, nh) = (img.width - 2 * mx, img.height - 2 * my);
    let mut out = Image::new(nw, nh, [0; 3]);
    for y in 0..nh {
        for x in 0..nw {
            out.set_pixel(x, y, img.pixel(x + mx, y + my));
        }
    }
    out
}

#[test]
fn merge_yolo_coco_and_voc_with_class_unification_remap_and_collision_resolution() {
    let t = TempDir::new("merge-3way");

    let yolo_dir = t.join("yolo_src");
    write_yolo_ds(
        &yolo_dir,
        "train: images/train\nval: images/val\nnames: [Person, Car, Noise]\n",
        &[
            ("train", "0001.png", (64, 64), [200, 10, 10], Some("0 0.5 0.5 0.4 0.4\n2 0.2 0.2 0.1 0.1\n")),
            ("train", "yolo_only.png", (64, 64), [180, 30, 10], Some("2 0.5 0.5 0.2 0.2\n")),
            ("val", "v1.png", (64, 64), [150, 50, 20], Some("1 0.5 0.5 0.3 0.3\n")),
        ],
    );

    let coco_dir = t.join("coco_src");
    write_png(&coco_dir.join("images/train/0001.png"), 100, 100, [10, 200, 10]);
    write_png(&coco_dir.join("images/val/v2.png"), 100, 100, [20, 180, 30]);
    let cats = json!([{"id": 1, "name": "person"}, {"id": 2, "name": "Truck"}]);
    write_json(
        &coco_dir.join("annotations/instances_train.json"),
        &json!({
            "images": [{"id": 1, "file_name": "0001.png", "width": 100, "height": 100}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 30, 30], "area": 900, "iscrowd": 0}
            ],
            "categories": cats
        }),
    );
    write_json(
        &coco_dir.join("annotations/instances_val.json"),
        &json!({
            "images": [{"id": 2, "file_name": "v2.png", "width": 100, "height": 100}],
            "annotations": [{"id": 3, "image_id": 2, "category_id": 2, "bbox": [20, 20, 40, 40], "area": 1600, "iscrowd": 0}],
            "categories": cats
        }),
    );

    let voc_dir = t.join("voc_src");
    write_png(&voc_dir.join("JPEGImages/0001.png"), 80, 80, [10, 10, 200]);
    write(
        &voc_dir.join("Annotations/0001.xml"),
        voc_xml(
            "0001.png",
            Some((80, 80)),
            &[("  PERSON ", [1.0, 1.0, 40.0, 40.0], false), ("Bicycle", [41.0, 41.0, 80.0, 80.0], false)],
        ),
    );
    write(&voc_dir.join("ImageSets/Main/train.txt"), "0001\n");

    let cfg = MergeConfig {
        normalize: ClassNormalize::CaseAndWhitespace,
        class_map: HashMap::from([("truck".into(), Some("Car".into())), ("noise".into(), None)]),
        drop_unmapped: false,
        drop_empty_images: true,
        splits: MergeSplitPolicy::Preserve,
        collisions: CollisionPolicy::PrefixOnCollision,
        source_prefixes: vec!["yolo".into(), "coco".into(), "voc".into()],
    };

    let out = t.join("merged_yolo");
    let report = merge_paths(&[&yolo_dir, &coco_dir, &voc_dir], &out, &cfg).unwrap();
    assert_eq!(
        (&report.classes, report.splits, report.boxes, report.renamed_collisions),
        (&vec!["Person".into(), "Car".into(), "Bicycle".into()], [3, 2, 0], 7, 3)
    );
    for rel in [
        "images/train/yolo_0001.png",
        "images/train/coco_0001.png",
        "images/train/voc_0001.png",
        "images/val/v1.png",
        "images/val/v2.png",
    ] {
        assert!(out.join(rel).is_file(), "{rel}");
    }
    let reloaded = open(&out).unwrap();
    assert_eq!(
        (reloaded.format, reloaded.split_sizes(), reloaded.stats().boxes),
        (Format::Yolo, [3, 2, 0], 7)
    );
    assert!(reloaded.report.issues.is_empty(), "{:#?}", reloaded.report);
    assert_eq!(
        (reloaded.classes.as_slice(), reloaded.stats().class_counts),
        (&["Person".into(), "Car".into(), "Bicycle".into()][..], vec![3, 3, 1])
    );

    let (d_yolo, d_coco, d_voc) =
        (open(&yolo_dir).unwrap(), open(&coco_dir).unwrap(), open(&voc_dir).unwrap());
    let pooled = merge_datasets(
        &[&d_yolo, &d_coco, &d_voc],
        &MergeConfig { splits: MergeSplitPolicy::PoolToTrain, ..cfg.clone() },
    )
    .unwrap();
    assert_eq!(pooled.split_sizes(), [5, 0, 0]);

    let strat_out = t.join("merged_stratified");
    let strat_rep = write_merged(
        &[&d_yolo, &d_coco, &d_voc],
        &strat_out,
        &MergeConfig {
            splits: MergeSplitPolicy::Stratified(SplitConfig::train_val(0.6, 0.4, 42)),
            collisions: CollisionPolicy::AlwaysPrefix,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!((strat_rep.splits, strat_rep.renamed_collisions), ([3, 2, 0], 5));
    let strat_reloaded = open(&strat_out).unwrap();
    assert_eq!(strat_reloaded.split_sizes(), [3, 2, 0]);
    assert!(strat_reloaded.audit().is_clean());
}

#[test]
fn remap_classes_and_filter_dataset_carve_clean_subsets() {
    let t = TempDir::new("remap-filter");
    let src = t.join("src");
    write_yolo_ds(
        &src,
        "train: images/train\nval: images/val\ntest: images/test\nnames: [person, car, truck, dog]\n",
        &[
            (
                "train",
                "small_img.png",
                (50, 50),
                [10, 20, 30],
                Some("0 0.5 0.5 0.04 0.04\n1 0.5 0.5 0.4 0.4\n3 0.2 0.2 0.2 0.2\n"),
            ),
            (
                "train",
                "large_img.png",
                (200, 100),
                [40, 50, 60],
                Some("0 0.3 0.5 0.2 0.4\n2 0.5 0.5 0.9 0.9\n"),
            ),
            ("train", "dog_only.png", (200, 100), [70, 80, 90], Some("3 0.5 0.5 0.5 0.5\n")),
            ("val", "v.png", (200, 100), [100, 110, 120], Some("1 0.5 0.5 0.2 0.3\n")),
            ("test", "te.png", (200, 100), [130, 140, 150], Some("0 0.5 0.5 0.3 0.3\n")),
        ],
    );

    let ds = open(&src).unwrap();
    assert_eq!(ds.split_sizes(), [3, 1, 1]);

    let remapped = ds
        .remap_classes(&RemapConfig {
            map: HashMap::from([
                ("car".into(), Some("vehicle".into())),
                ("truck".into(), Some("vehicle".into())),
                ("dog".into(), None),
            ]),
            normalize: ClassNormalize::Exact,
            drop_unmapped: false,
            drop_empty_images: true,
        })
        .unwrap();
    assert_ds(&remapped, &["person", "vehicle"], [2, 1, 1]);
    assert_eq!(remapped.train.boxes(1)[1].class, 1);

    let human_only = remap_classes(
        &ds,
        &RemapConfig {
            map: HashMap::from([("PERSON".into(), Some("human".into()))]),
            normalize: ClassNormalize::CaseAndWhitespace,
            drop_unmapped: true,
            drop_empty_images: true,
        },
    )
    .unwrap();
    assert_ds(&human_only, &["human"], [2, 0, 1]);

    let subset_cfg = FilterConfig {
        include_classes: Some(vec!["Person".into(), "VEHICLE".into()]),
        exclude_classes: vec![],
        normalize: ClassNormalize::CaseAndWhitespace,
        compact_classes: true,
        splits: Some(vec![Split::Train, Split::Val]),
        min_box_area: Some(0.01),
        max_box_area: Some(0.50),
        min_box_width_px: Some(25.0),
        min_image_width: Some(100),
        drop_empty_images: true,
        ..Default::default()
    };
    let filtered = filter_dataset(&remapped, &subset_cfg).unwrap();
    assert_ds(&filtered, &["person", "vehicle"], [1, 1, 0]);
    assert_eq!((filtered.train.boxes(0).len(), filtered.train.boxes(0)[0].class), (1, 0));
    assert_eq!((filtered.val.boxes(0).len(), filtered.val.boxes(0)[0].class), (1, 1));

    let unverified = open_with(&src, &OpenOptions { format: Format::Yolo, verify_images: false }).unwrap();
    assert_eq!(unverified.train.entries()[0].size, None);
    let probed = unverified
        .filter(&FilterConfig {
            exclude_classes: vec!["dog".into()],
            min_box_width_px: Some(30.0),
            drop_empty_images: true,
            ..Default::default()
        })
        .unwrap();
    assert_ds(&probed, &["person", "car", "truck"], [1, 1, 1]);
    assert_eq!(probed.train.entries()[0].size, Some((200, 100)));

    let sub_out = t.join("filtered_yolo");
    let conv = write_filtered(&remapped, &sub_out, Format::Yolo, &subset_cfg).unwrap();
    assert_eq!((conv.splits, conv.boxes), ([1, 1, 0], 2));
    assert_ds(&open(&sub_out).unwrap(), &["person", "vehicle"], [1, 1, 0]);
}

#[test]
fn perceptual_dhash_audit_catches_recompressed_resized_and_cropped_split_leakage() {
    let t = TempDir::new("audit-dhash");
    let r = t.path();
    write(&r.join("data.yaml"), "train: images/train\nval: images/val\ntest: images/test\nnames: [obj]\n");

    let synth = SyntheticDataset::new(
        SyntheticConfig { images: 8, imgsz: 160, seed: 2026, ..Default::default() },
        Split::Train,
    )
    .unwrap();
    let [s1, s2, s3, s4] = std::array::from_fn(|i| synth.get(i).unwrap().image);
    let (s1_resized, _) = letterbox(&s1, s1.width / 2, s1.height / 2, &LetterboxOptions::default());
    let s2_cropped = crop_border(&s2, 4, 4);

    for (split, name, img, fmt, lbl) in [
        ("train", "s1.png", &s1, ImageFormat::Png, "0 0.5 0.5 0.3 0.3\n"),
        ("val", "s1_recomp.jpg", &s1, ImageFormat::Jpeg(75), "0 0.5 0.5 0.3 0.3\n"),
        ("test", "s1_small.png", &s1_resized, ImageFormat::Png, "0 0.5 0.5 0.3 0.3\n"),
        ("train", "s2.png", &s2, ImageFormat::Png, "0 0.4 0.4 0.2 0.2\n"),
        ("val", "s2_crop.png", &s2_cropped, ImageFormat::Png, "0 0.4 0.4 0.2 0.2\n"),
        ("train", "s3.png", &s3, ImageFormat::Png, "0 0.6 0.6 0.2 0.2\n"),
        ("val", "s4_unique.png", &s4, ImageFormat::Png, "0 0.5 0.5 0.4 0.4\n"),
    ] {
        save_img(img, &r.join(format!("images/{split}/{name}")), fmt);
        let stem = std::path::Path::new(name).file_stem().unwrap().to_string_lossy();
        write(&r.join(format!("labels/{split}/{stem}.txt")), lbl);
    }
    std::fs::copy(r.join("images/train/s3.png"), r.join("images/train/s3_exact_copy.png")).unwrap();
    write(&r.join("labels/train/s3_exact_copy.txt"), "0 0.6 0.6 0.2 0.2\n");

    let (h1, h1_small, h4) = (dhash_image(&s1), dhash_image(&s1_resized), dhash_image(&s4));
    assert!(hamming_distance(h1, h1_small) <= 6);
    assert_eq!(h1, dhash_file(&r.join("images/train/s1.png")).unwrap());
    assert!(hamming_distance(h1, h4) > 10 && hamming_distance(dhash_image(&s3), h4) > 10);

    let ds = open(r).unwrap();
    let exact_only = ds.audit();
    assert_eq!(exact_only.duplicate_groups.len(), 1);
    assert!(
        exact_only.split_leakage.is_empty()
            && exact_only.near_duplicate_groups.is_empty()
            && exact_only.near_duplicate_leakage.is_empty()
            && !exact_only.has_split_leakage()
    );

    let report = ds.audit_with(&AuditOptions::perceptual(8));
    assert_eq!(
        (
            report.duplicate_groups.len(),
            report.near_duplicate_groups.len(),
            report.near_duplicate_leakage.len()
        ),
        (1, 2, 2)
    );
    assert!(
        report.has_near_duplicates()
            && report.has_near_duplicate_leakage()
            && report.has_split_leakage()
            && report.has_train_val_leakage()
            && !report.is_clean()
    );

    for (needle, splits, count) in [
        ("s1.png", vec![Split::Train, Split::Val, Split::Test], 3),
        ("s2.png", vec![Split::Train, Split::Val], 2),
    ] {
        let g = report
            .near_duplicate_leakage
            .iter()
            .find(|g| g.images.iter().any(|i| i.path.ends_with(needle)))
            .expect(needle);
        assert_eq!((&g.splits, g.images.len()), (&splits, count));
        assert!(g.max_distance <= 8);
    }

    assert!(
        ds.audit_with(&AuditOptions::perceptual(0)).near_duplicate_groups.iter().all(|g| g.max_distance == 0)
    );

    write(&r.join("images/val/s4_unique.png"), "not a valid png");
    let with_corrupt = ds.audit_with(&AuditOptions::perceptual(6));
    assert_eq!(with_corrupt.unreadable.len(), 1);
    assert!(with_corrupt.unreadable[0].path.ends_with("s4_unique.png"));

    let mut legacy = serde_json::to_value(&exact_only).unwrap();
    legacy.as_object_mut().unwrap().remove("near_duplicate_groups");
    legacy.as_object_mut().unwrap().remove("near_duplicate_leakage");
    let rt: folo_data::AuditReport = serde_json::from_value(legacy).unwrap();
    assert!(rt.near_duplicate_groups.is_empty() && rt.near_duplicate_leakage.is_empty());
}

#[test]
fn curation_edge_cases_empty_names_tiny_boxes_probe_and_validation() {
    let t = TempDir::new("curate-edges");

    let empty_cls = t.join("empty_cls");
    write_yolo_ds(
        &empty_cls,
        "train: images/train\nnames: [\"   \", \"car\"]\n",
        &[("train", "a.png", (32, 32), [10, 20, 30], Some("0 0.5 0.5 0.4 0.4\n1 0.5 0.5 0.2 0.2\n"))],
    );
    let ds_empty = open(&empty_cls).unwrap();
    assert!(ds_empty.remap_classes(&RemapConfig::default()).is_err());
    let fixed = ds_empty
        .remap_classes(&RemapConfig {
            map: HashMap::from([("   ".into(), Some("unknown".into()))]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!((fixed.classes, fixed.train.boxes(0).len()), (vec!["unknown".into(), "car".into()], 2));

    let dup_box = t.join("dup_box");
    write_yolo_ds(
        &dup_box,
        "train: images/train\nnames: [car, truck]\n",
        &[("train", "a.png", (32, 32), [10, 20, 30], Some("0 0.5 0.5 0.4 0.4\n1 0.5 0.5 0.4 0.4\n"))],
    );
    let deduped = open(&dup_box)
        .unwrap()
        .remap_classes(&RemapConfig {
            map: HashMap::from([
                ("car".into(), Some("vehicle".into())),
                ("truck".into(), Some("vehicle".into())),
            ]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(deduped.train.boxes(0).len(), 1);

    let tiny = t.join("tiny_box");
    write_yolo_ds(
        &tiny,
        "train: images/train\nnames: [dot]\n",
        &[("train", "d.png", (32, 32), [50, 60, 70], Some("0 0.5 0.5 0.0000004 0.0000004\n"))],
    );
    let ds_tiny = open(&tiny).unwrap();
    assert_eq!(ds_tiny.train.boxes(0).len(), 1);
    let tiny_out = t.join("tiny_out");
    assert_eq!(write_merged(&[&ds_tiny], &tiny_out, &MergeConfig::default()).unwrap().boxes, 1);
    let reopened = open(&tiny_out).unwrap();
    assert!(reopened.train.boxes(0).len() == 1 && reopened.train.boxes(0)[0].w > 0.0);

    for bad_box in [BBox::new(0, f32::NAN, 0.5, 0.2, 0.2), BBox::new(0, 0.75, 0.5, 2.0f32.powi(-24), 0.2)] {
        let mut bad_ds = ds_tiny.clone();
        let mut e = bad_ds.train.entries()[0].clone();
        e.boxes = vec![bad_box];
        bad_ds.train = FileDataset::new(Split::Train, vec!["dot".into()], vec![e]);
        let bad_out = t.join("bad_out");
        assert!(write_merged(&[&bad_ds], &bad_out, &MergeConfig::default()).is_err() && !bad_out.exists());
    }

    let mut neg_entry = ds_tiny.train.entries()[0].clone();
    neg_entry.boxes = vec![BBox::new(0, 0.5, 0.5, -0.5, -0.5), BBox::new(0, 0.5, 0.5, -0.5, 0.5)];
    let missing_excluded = ImageEntry {
        image: t.join("does_not_exist_on_disk.png"),
        label: None,
        size: None,
        boxes: vec![BBox::new(1, 0.5, 0.5, 0.4, 0.4)],
    };
    let mut neg_ds = ds_tiny.clone();
    neg_ds.classes = vec!["dot".into(), "ignored".into()];
    neg_ds.train = FileDataset::new(Split::Train, neg_ds.classes.clone(), vec![neg_entry, missing_excluded]);
    let filtered_neg = neg_ds
        .filter(&FilterConfig {
            include_classes: Some(vec!["dot".into()]),
            max_box_area: Some(0.5),
            min_box_width_px: Some(1.0),
            max_box_width_px: Some(100.0),
            ..Default::default()
        })
        .unwrap();
    assert!(
        filtered_neg.train.len() == 2
            && filtered_neg.train.boxes(0).is_empty()
            && filtered_neg.train.boxes(1).is_empty()
    );

    let stale_coco = t.join("stale_coco");
    write_png(&stale_coco.join("images/train/a.png"), 40, 40, [10, 20, 30]);
    write_json(
        &stale_coco.join("annotations/instances_train.json"),
        &json!({
            "images": [{"id": 1, "file_name": "a.png", "width": 1280, "height": 720}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 200, 200], "area": 40000, "iscrowd": 0}],
            "categories": [{"id": 1, "name": "obj"}]
        }),
    );
    let unverified_coco =
        open_with(&stale_coco, &OpenOptions { format: Format::Coco, verify_images: false }).unwrap();
    let err = unverified_coco
        .filter(&FilterConfig { min_image_width: Some(1000), probe_image_sizes: true, ..Default::default() })
        .unwrap_err()
        .to_string();
    assert!(err.contains("verify_images: true"), "{err}");

    let bad_pfx = MergeConfig { source_prefixes: vec!["---".into()], ..Default::default() };
    assert!(merge_datasets(&[&ds_tiny], &bad_pfx).is_err());
    assert!(merge_paths(&[t.join("nonexistent_dataset")], &t.join("never_created"), &bad_pfx).is_err());

    let non_empty = t.join("non_empty");
    write(&non_empty.join("existing.txt"), "keep");
    assert!(write_merged(&[&ds_tiny], &non_empty, &MergeConfig::default()).is_err());
}

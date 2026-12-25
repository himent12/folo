//! Integration tests for dataset merging, class remapping, subset filtering, perceptual `dHash`
//! near-duplicate / cross-split leakage auditing, and exact/perceptual deduplication.

mod common;

use common::{TempDir, assert_ds, save_img, voc_xml, write, write_json, write_png, write_yolo_ds};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    AuditOptions, AuditReport, BBox, ClassNormalize, CollisionPolicy, CrossSplitPolicy, Dataset,
    DedupKeepPolicy, DedupMatchKind, DedupOptions, FileDataset, FilterConfig, Format, Image, ImageEntry,
    ImageFormat, LetterboxOptions, MergeConfig, MergeSplitPolicy, OpenOptions, RemapConfig, Split,
    SplitConfig, deduplicate_dataset, deduplicate_path, dhash_file, dhash_image, encode, filter_dataset,
    hamming_distance, letterbox, merge_datasets, merge_paths, open, open_with, remap_classes,
    write_deduplicated, write_filtered, write_merged,
};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;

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

fn patterned_image(w: u32, h: u32, variant: u32) -> Image {
    let mut img = Image::new(w, h, [0; 3]);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x * 255 / w.max(1), y * 255 / h.max(1));
            let (r, g, b) = match variant {
                0 => (fx.saturating_sub(if x > w / 2 && y < h / 2 { 110 } else { 0 }), fy, 255 - fx),
                1 => (
                    (255 - fx).saturating_add(if x > w / 3 && x < (2 * w) / 3 { 90 } else { 0 }).min(255),
                    fx,
                    fy,
                ),
                _ => {
                    let hi = if (((x * 4 / w.max(1)) ^ (y * 4 / h.max(1))) & 1) == 1 { 235 } else { 25 };
                    (hi, 255 - hi, (fx + fy) / 2)
                }
            };
            img.set_pixel(x, y, [r as u8, g as u8, b as u8]);
        }
    }
    img
}

fn build_dedup_fixture(root: &Path) {
    let a_hi = encode(&patterned_image(64, 48, 0), ImageFormat::Png).unwrap();
    let a_lo = encode(&patterned_image(32, 24, 0), ImageFormat::Jpeg(82)).unwrap();
    let a_leak = encode(&patterned_image(48, 36, 0), ImageFormat::Jpeg(75)).unwrap();
    let exact = encode(&patterned_image(40, 32, 1), ImageFormat::Png).unwrap();
    let ut = encode(&patterned_image(40, 32, 2), ImageFormat::Png).unwrap();
    let uv = encode(&patterned_image(40, 32, 2).oriented(2), ImageFormat::Png).unwrap();
    write(
        &root.join("data.yaml"),
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: circle\n  1: square\n",
    );
    for (split, name, bytes, lbl) in [
        ("train", "a_hi.png", &a_hi, "0 0.5 0.5 0.2 0.2\n"),
        ("train", "a_lo.jpg", &a_lo, "0 0.2 0.2 0.1 0.1\n0 0.5 0.5 0.2 0.2\n1 0.8 0.8 0.1 0.1\n"),
        ("train", "exact_1.png", &exact, "1 0.5 0.5 0.3 0.3\n"),
        ("train", "unique_t.png", &ut, "0 0.4 0.4 0.2 0.2\n"),
        ("val", "a_leak.jpg", &a_leak, "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"),
        (
            "val",
            "exact_2.png",
            &exact,
            "0 0.2 0.2 0.1 0.1\n0 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.1 0.1\n1 0.8 0.8 0.1 0.1\n",
        ),
        ("val", "unique_v.png", &uv, "1 0.5 0.5 0.2 0.2\n"),
        ("test", "exact_3.png", &exact, "1 0.5 0.5 0.3 0.3\n0 0.2 0.2 0.1 0.1\n"),
    ] {
        write(&root.join(format!("images/{split}/{name}")), bytes);
        let stem = Path::new(name).file_stem().unwrap().to_string_lossy();
        write(&root.join(format!("labels/{split}/{stem}.txt")), lbl);
    }
}

#[test]
fn merge_remap_filter_and_curation_edge_cases() {
    let t = TempDir::new("curate-all");

    // 1. 3-way merge (YOLO + COCO + VOC) with class unification, collision prefixes, PoolToTrain, Stratified.
    let (yolo_d, coco_d, voc_d) = (t.join("yolo"), t.join("coco"), t.join("voc"));
    write_yolo_ds(
        &yolo_d,
        "train: images/train\nval: images/val\nnames: [Person, Car, Noise]\n",
        &[
            ("train", "0001.png", (64, 64), [200, 10, 10], Some("0 0.5 0.5 0.4 0.4\n2 0.2 0.2 0.1 0.1\n")),
            ("train", "yolo_only.png", (64, 64), [180, 30, 10], Some("2 0.5 0.5 0.2 0.2\n")),
            ("val", "v1.png", (64, 64), [150, 50, 20], Some("1 0.5 0.5 0.3 0.3\n")),
        ],
    );
    write_png(&coco_d.join("images/train/0001.png"), 100, 100, [10, 200, 10]);
    write_png(&coco_d.join("images/val/v2.png"), 100, 100, [20, 180, 30]);
    let cats = json!([{"id": 1, "name": "person"}, {"id": 2, "name": "Truck"}]);
    write_json(
        &coco_d.join("annotations/instances_train.json"),
        &json!({
            "images": [{"id": 1, "file_name": "0001.png", "width": 100, "height": 100}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}, {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 30, 30], "area": 900, "iscrowd": 0}],
            "categories": cats
        }),
    );
    write_json(
        &coco_d.join("annotations/instances_val.json"),
        &json!({
            "images": [{"id": 2, "file_name": "v2.png", "width": 100, "height": 100}],
            "annotations": [{"id": 3, "image_id": 2, "category_id": 2, "bbox": [20, 20, 40, 40], "area": 1600, "iscrowd": 0}],
            "categories": cats
        }),
    );
    write_png(&voc_d.join("JPEGImages/0001.png"), 80, 80, [10, 10, 200]);
    write(
        &voc_d.join("Annotations/0001.xml"),
        voc_xml(
            "0001.png",
            Some((80, 80)),
            &[("  PERSON ", [1.0, 1.0, 40.0, 40.0], false), ("Bicycle", [41.0, 41.0, 80.0, 80.0], false)],
        ),
    );
    write(&voc_d.join("ImageSets/Main/train.txt"), "0001\n");

    let cfg = MergeConfig {
        normalize: ClassNormalize::CaseAndWhitespace,
        class_map: HashMap::from([("truck".into(), Some("Car".into())), ("noise".into(), None)]),
        drop_unmapped: false,
        drop_empty_images: true,
        splits: MergeSplitPolicy::Preserve,
        collisions: CollisionPolicy::PrefixOnCollision,
        source_prefixes: vec!["yolo".into(), "coco".into(), "voc".into()],
    };
    let out = t.join("merged");
    let rep = merge_paths(&[&yolo_d, &coco_d, &voc_d], &out, &cfg).unwrap();
    assert_eq!(
        (&rep.classes, rep.splits, rep.boxes, rep.renamed_collisions),
        (&vec!["Person".into(), "Car".into(), "Bicycle".into()], [3, 2, 0], 7, 3)
    );
    for rel in [
        "images/train/yolo_0001.png",
        "images/train/coco_0001.png",
        "images/train/voc_0001.png",
        "images/val/v1.png",
        "images/val/v2.png",
    ] {
        assert!(out.join(rel).is_file());
    }
    let rel_ds = open(&out).unwrap();
    assert!(rel_ds.report.issues.is_empty() && rel_ds.stats().class_counts == vec![3, 3, 1]);
    let (dy, dc, dv) = (open(&yolo_d).unwrap(), open(&coco_d).unwrap(), open(&voc_d).unwrap());
    assert_eq!(
        merge_datasets(
            &[&dy, &dc, &dv],
            &MergeConfig { splits: MergeSplitPolicy::PoolToTrain, ..cfg.clone() }
        )
        .unwrap()
        .split_sizes(),
        [5, 0, 0]
    );
    let strat_out = t.join("merged_strat");
    let sr = write_merged(
        &[&dy, &dc, &dv],
        &strat_out,
        &MergeConfig {
            splits: MergeSplitPolicy::Stratified(SplitConfig::train_val(0.6, 0.4, 42)),
            collisions: CollisionPolicy::AlwaysPrefix,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!((sr.splits, sr.renamed_collisions), ([3, 2, 0], 5));
    assert!(open(&strat_out).unwrap().audit().is_clean());

    // 2. Remap & filter subsets + lazy size probing + write_filtered.
    let fsrc = t.join("fsrc");
    write_yolo_ds(
        &fsrc,
        "train: images/train\nval: images/val\ntest: images/test\nnames: [person, car, truck, dog]\n",
        &[
            (
                "train",
                "small.png",
                (50, 50),
                [10, 20, 30],
                Some("0 0.5 0.5 0.04 0.04\n1 0.5 0.5 0.4 0.4\n3 0.2 0.2 0.2 0.2\n"),
            ),
            ("train", "large.png", (200, 100), [40, 50, 60], Some("0 0.3 0.5 0.2 0.4\n2 0.5 0.5 0.9 0.9\n")),
            ("train", "dog.png", (200, 100), [70, 80, 90], Some("3 0.5 0.5 0.5 0.5\n")),
            ("val", "v.png", (200, 100), [100, 110, 120], Some("1 0.5 0.5 0.2 0.3\n")),
            ("test", "te.png", (200, 100), [130, 140, 150], Some("0 0.5 0.5 0.3 0.3\n")),
        ],
    );
    let ds = open(&fsrc).unwrap();
    let rem = ds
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
    assert_ds(&rem, &["person", "vehicle"], [2, 1, 1]);
    let hum = remap_classes(
        &ds,
        &RemapConfig {
            map: HashMap::from([("PERSON".into(), Some("human".into()))]),
            normalize: ClassNormalize::CaseAndWhitespace,
            drop_unmapped: true,
            drop_empty_images: true,
        },
    )
    .unwrap();
    assert_ds(&hum, &["human"], [2, 0, 1]);
    let sub_cfg = FilterConfig {
        include_classes: Some(vec!["Person".into(), "VEHICLE".into()]),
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
    assert_ds(&filter_dataset(&rem, &sub_cfg).unwrap(), &["person", "vehicle"], [1, 1, 0]);
    let unv = open_with(&fsrc, &OpenOptions { format: Format::Yolo, verify_images: false }).unwrap();
    let pr = unv
        .filter(&FilterConfig {
            exclude_classes: vec!["dog".into()],
            min_box_width_px: Some(30.0),
            drop_empty_images: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!((pr.split_sizes(), pr.train.entries()[0].size), ([1, 1, 1], Some((200, 100))));
    let fout = t.join("fout");
    assert_eq!(write_filtered(&rem, &fout, Format::Yolo, &sub_cfg).unwrap().boxes, 2);
    assert_ds(&open(&fout).unwrap(), &["person", "vehicle"], [1, 1, 0]);

    // 3. Edge cases: blank class names, box dedup on merge, tiny boxes, NaN/neg boxes, stale COCO probe, bad prefixes.
    let ec = t.join("ec");
    write_yolo_ds(
        &ec,
        "train: images/train\nnames: [\"   \", \"car\"]\n",
        &[("train", "a.png", (32, 32), [10; 3], Some("0 0.5 0.5 0.4 0.4\n1 0.5 0.5 0.2 0.2\n"))],
    );
    let dse = open(&ec).unwrap();
    assert!(dse.remap_classes(&RemapConfig::default()).is_err());
    assert_eq!(
        dse.remap_classes(&RemapConfig {
            map: HashMap::from([("   ".into(), Some("unknown".into()))]),
            ..Default::default()
        })
        .unwrap()
        .classes,
        vec!["unknown", "car"]
    );

    let db = t.join("db");
    write_yolo_ds(
        &db,
        "train: images/train\nnames: [car, truck]\n",
        &[("train", "a.png", (32, 32), [10; 3], Some("0 0.5 0.5 0.4 0.4\n1 0.5 0.5 0.4 0.4\n"))],
    );
    assert_eq!(
        open(&db)
            .unwrap()
            .remap_classes(&RemapConfig {
                map: HashMap::from([("car".into(), Some("v".into())), ("truck".into(), Some("v".into()))]),
                ..Default::default()
            })
            .unwrap()
            .train
            .boxes(0)
            .len(),
        1
    );

    let ty = t.join("tiny");
    write_yolo_ds(
        &ty,
        "train: images/train\nnames: [dot]\n",
        &[("train", "d.png", (32, 32), [50; 3], Some("0 0.5 0.5 0.0000004 0.0000004\n"))],
    );
    let dst = open(&ty).unwrap();
    let tiny_o = t.join("tiny_o");
    assert_eq!(write_merged(&[&dst], &tiny_o, &MergeConfig::default()).unwrap().boxes, 1);
    let reopened = open(&tiny_o).unwrap();
    assert_eq!(reopened.train.boxes(0).len(), 1);
    assert!(reopened.train.boxes(0)[0].w > 0.0);
    for bad_box in [BBox::new(0, f32::NAN, 0.5, 0.2, 0.2), BBox::new(0, 0.75, 0.5, 2.0f32.powi(-24), 0.2)] {
        let mut bd = dst.clone();
        let mut e = bd.train.entries()[0].clone();
        e.boxes = vec![bad_box];
        bd.train = FileDataset::new(Split::Train, vec!["dot".into()], vec![e]);
        assert!(
            write_merged(&[&bd], &t.join("bad_o"), &MergeConfig::default()).is_err()
                && !t.join("bad_o").exists()
        );
    }
    let mut ne = dst.train.entries()[0].clone();
    ne.boxes = vec![BBox::new(0, 0.5, 0.5, -0.5, -0.5), BBox::new(0, 0.5, 0.5, -0.5, 0.5)];
    let miss = ImageEntry {
        image: t.join("nope.png"),
        label: None,
        size: None,
        boxes: vec![BBox::new(1, 0.5, 0.5, 0.4, 0.4)],
        weights: None,
    };
    let mut nd = dst.clone();
    nd.classes = vec!["dot".into(), "ignored".into()];
    nd.train = FileDataset::new(Split::Train, nd.classes.clone(), vec![ne, miss]);
    let fn_ds = nd
        .filter(&FilterConfig {
            include_classes: Some(vec!["dot".into()]),
            max_box_area: Some(0.5),
            min_box_width_px: Some(1.0),
            max_box_width_px: Some(100.0),
            ..Default::default()
        })
        .unwrap();
    assert!(fn_ds.train.boxes(0).is_empty() && fn_ds.train.boxes(1).is_empty());

    let sc = t.join("stale_coco");
    write_png(&sc.join("images/train/a.png"), 40, 40, [10; 3]);
    write_json(
        &sc.join("annotations/instances_train.json"),
        &json!({"images": [{"id": 1, "file_name": "a.png", "width": 1280, "height": 720}], "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 200, 200], "area": 40000, "iscrowd": 0}], "categories": [{"id": 1, "name": "obj"}]}),
    );
    let uc = open_with(&sc, &OpenOptions { format: Format::Coco, verify_images: false }).unwrap();
    assert!(
        uc.filter(&FilterConfig {
            min_image_width: Some(1000),
            probe_image_sizes: true,
            ..Default::default()
        })
        .unwrap_err()
        .to_string()
        .contains("verify_images: true")
    );
    let bp = MergeConfig { source_prefixes: vec!["---".into()], ..Default::default() };
    assert!(
        merge_datasets(&[&dst], &bp).is_err() && merge_paths(&[t.join("nope")], &t.join("nc"), &bp).is_err()
    );
    let ne_dir = t.join("non_empty");
    write(&ne_dir.join("k.txt"), "x");
    assert!(write_merged(&[&dst], &ne_dir, &MergeConfig::default()).is_err());
}

#[test]
fn perceptual_dhash_audit_and_deduplication_policies_and_edge_cases() {
    let t = TempDir::new("dhash-dedup");

    // 1. Perceptual dHash leakage across recompressed/resized/cropped copies + legacy serde compat.
    let ar = t.join("audit");
    write(&ar.join("data.yaml"), "train: images/train\nval: images/val\ntest: images/test\nnames: [obj]\n");
    let synth = SyntheticDataset::new(
        SyntheticConfig { images: 8, imgsz: 160, seed: 2026, ..Default::default() },
        Split::Train,
    )
    .unwrap();
    let [s1, s2, s3, s4] = std::array::from_fn(|i| synth.get(i).unwrap().image);
    let (s1_sm, _) = letterbox(&s1, s1.width / 2, s1.height / 2, &LetterboxOptions::default());
    let s2_cr = crop_border(&s2, 4, 4);
    for (sp, name, img, fmt, lbl) in [
        ("train", "s1.png", &s1, ImageFormat::Png, "0 0.5 0.5 0.3 0.3\n"),
        ("val", "s1_rc.jpg", &s1, ImageFormat::Jpeg(75), "0 0.5 0.5 0.3 0.3\n"),
        ("test", "s1_sm.png", &s1_sm, ImageFormat::Png, "0 0.5 0.5 0.3 0.3\n"),
        ("train", "s2.png", &s2, ImageFormat::Png, "0 0.4 0.4 0.2 0.2\n"),
        ("val", "s2_cr.png", &s2_cr, ImageFormat::Png, "0 0.4 0.4 0.2 0.2\n"),
        ("train", "s3.png", &s3, ImageFormat::Png, "0 0.6 0.6 0.2 0.2\n"),
        ("val", "s4_u.png", &s4, ImageFormat::Png, "0 0.5 0.5 0.4 0.4\n"),
    ] {
        save_img(img, &ar.join(format!("images/{sp}/{name}")), fmt);
        let stem = Path::new(name).file_stem().unwrap().to_string_lossy();
        write(&ar.join(format!("labels/{sp}/{stem}.txt")), lbl);
    }
    std::fs::copy(ar.join("images/train/s3.png"), ar.join("images/train/s3_copy.png")).unwrap();
    write(&ar.join("labels/train/s3_copy.txt"), "0 0.6 0.6 0.2 0.2\n");
    let h1 = dhash_image(&s1);
    assert!(
        hamming_distance(h1, dhash_image(&s1_sm)) <= 6
            && h1 == dhash_file(&ar.join("images/train/s1.png")).unwrap()
            && hamming_distance(h1, dhash_image(&s4)) > 10
    );
    let ads = open(&ar).unwrap();
    let ex = ads.audit();
    assert!(ex.duplicate_groups.len() == 1 && !ex.has_split_leakage());
    let rep = ads.audit_with(&AuditOptions::perceptual(8));
    assert_eq!(
        (rep.duplicate_groups.len(), rep.near_duplicate_groups.len(), rep.near_duplicate_leakage.len()),
        (1, 2, 2)
    );
    assert!(rep.has_near_duplicates() && rep.has_train_val_leakage() && !rep.is_clean());
    assert!(
        ads.audit_with(&AuditOptions::perceptual(0))
            .near_duplicate_groups
            .iter()
            .all(|g| g.max_distance == 0)
    );
    write(&ar.join("images/val/s4_u.png"), "corrupt");
    assert_eq!(ads.audit_with(&AuditOptions::perceptual(6)).unreadable.len(), 1);
    let mut leg = serde_json::to_value(&ex).unwrap();
    leg.as_object_mut().unwrap().remove("near_duplicate_groups");
    leg.as_object_mut().unwrap().remove("near_duplicate_leakage");
    assert!(serde_json::from_value::<AuditReport>(leg).unwrap().near_duplicate_groups.is_empty());

    // 2. Deduplication dry_run, materialization, keep & cross-split policies, unreadable & collision handling.
    let (dsrc, dout) = (t.join("dsrc"), t.join("dout"));
    build_dedup_fixture(&dsrc);
    let dds = open(&dsrc).unwrap();
    let dry_opts = DedupOptions {
        perceptual: true,
        max_hamming_distance: 6,
        keep: DedupKeepPolicy::KeepLargestResolution,
        cross_split: CrossSplitPolicy::PreferTrain,
        dry_run: true,
        ..Default::default()
    };
    let prev = write_deduplicated(&dds, &dout, &dry_opts).unwrap();
    assert!(!dout.exists() && prev.dry_run && prev.total_dropped() == 4 && prev.output_splits == [3, 1, 0]);
    let perc_kept = &prev.groups.iter().find(|g| g.kind == DedupMatchKind::Perceptual).unwrap().kept;
    assert!(perc_kept.path.ends_with("a_hi.png") && perc_kept.resolution == Some((64, 48)));
    let w_opts = DedupOptions { dry_run: false, ..dry_opts };
    let wr = deduplicate_path(&dsrc, &dout, &w_opts).unwrap();
    assert_eq!((wr.output_splits, &wr.groups), (prev.output_splits, &prev.groups));
    assert!(open(&dout).unwrap().audit_with(&AuditOptions::perceptual(6)).is_clean());
    assert!(
        write_deduplicated(&dds, &dsrc, &w_opts).is_err()
            && write_deduplicated(&dds, &dout, &w_opts).is_err()
    );

    for (perc, keep, cross, want_splits) in [
        (true, DedupKeepPolicy::KeepMostBoxes, CrossSplitPolicy::PreferTrain, [3, 1, 0]),
        (true, DedupKeepPolicy::KeepFirst, CrossSplitPolicy::PreferVal, [1, 3, 0]),
        (true, DedupKeepPolicy::KeepFirst, CrossSplitPolicy::PreferTest, [1, 2, 1]),
        (true, DedupKeepPolicy::KeepMostBoxes, CrossSplitPolicy::IgnoreSplit, [2, 2, 0]),
        (true, DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::WithinSplitOnly, [3, 3, 1]),
        (false, DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::PreferTrain, [4, 2, 0]),
    ] {
        let (_, r) = deduplicate_dataset(
            &dds,
            &DedupOptions { perceptual: perc, keep, cross_split: cross, ..Default::default() },
        )
        .unwrap();
        assert_eq!(r.output_splits, want_splits, "{perc:?} {keep:?} {cross:?}");
        if perc && matches!((keep, cross), (DedupKeepPolicy::KeepMostBoxes, CrossSplitPolicy::PreferTrain)) {
            let kept = &r.groups.iter().find(|g| g.kind == DedupMatchKind::Perceptual).unwrap().kept;
            assert!(kept.path.ends_with("a_lo.jpg") && kept.boxes == 3);
        }
        if matches!(cross, CrossSplitPolicy::IgnoreSplit) {
            assert_eq!(r.groups.iter().find(|g| g.kind == DedupMatchKind::Exact).unwrap().kept.boxes, 4);
        }
    }

    // Unreadable, corrupt, filename collisions, and test-only refusal.
    std::fs::remove_file(dsrc.join("images/train/unique_t.png")).unwrap();
    let (_, ru) = deduplicate_dataset(&dds, &DedupOptions { dry_run: true, ..Default::default() }).unwrap();
    assert!(ru.unreadable.len() == 1 && !ru.is_clean());

    let (cs, co) = (t.join("c_src"), t.join("c_out"));
    let img_a = encode(&patterned_image(40, 32, 0), ImageFormat::Png).unwrap();
    let img_b = encode(&patterned_image(40, 32, 1), ImageFormat::Jpeg(90)).unwrap();
    write(&cs.join("data.yaml"), "train: images/train\nnames:\n  0: circle\n");
    write(&cs.join("images/train/good.png"), &img_a);
    write(&cs.join("labels/train/good.txt"), "0 0.5 0.5 0.2 0.2\n");
    write(&cs.join("images/train/broken.png"), "bad");
    write(&cs.join("labels/train/broken.txt"), "0 0.5 0.5 0.2 0.2\n");
    let unv_c = open_with(&cs, &OpenOptions { verify_images: false, ..Default::default() }).unwrap();
    assert_eq!(
        write_deduplicated(&unv_c, &co, &DedupOptions { dry_run: true, ..Default::default() })
            .unwrap()
            .unreadable
            .len(),
        1
    );
    for perceptual in [true, false] {
        assert!(
            write_deduplicated(&unv_c, &co, &DedupOptions { perceptual, ..Default::default() }).is_err()
                && !co.exists()
        );
    }

    let (cols, colo) = (t.join("col_s"), t.join("col_o"));
    write(&cols.join("data.yaml"), "train: images/train\nnames:\n  0: circle\n");
    write(&cols.join("images/train/same.png"), &img_a);
    write(&cols.join("labels/train/same.txt"), "0 0.5 0.5 0.2 0.2\n");
    write(&cols.join("images/train/sub/same.jpg"), &img_b);
    write(&cols.join("labels/train/sub/same.txt"), "0 0.4 0.4 0.2 0.2\n");
    let cr = write_deduplicated(&open(&cols).unwrap(), &colo, &DedupOptions::default()).unwrap();
    assert_eq!((cr.output_splits, cr.renamed_collisions), ([2, 0, 0], 2));

    let (tos, too) = (t.join("to_s"), t.join("to_o"));
    write(&tos.join("data.yaml"), "train: images/train\ntest: images/test\nnames:\n  0: circle\n");
    for sp in ["train", "test"] {
        write(&tos.join(format!("images/{sp}/dup.png")), &img_a);
        write(&tos.join(format!("labels/{sp}/dup.txt")), "0 0.5 0.5 0.2 0.2\n");
    }
    assert!(
        write_deduplicated(
            &open(&tos).unwrap(),
            &too,
            &DedupOptions { cross_split: CrossSplitPolicy::PreferTest, ..Default::default() }
        )
        .unwrap_err()
        .to_string()
        .contains("only has test images")
            && !too.exists()
    );
}

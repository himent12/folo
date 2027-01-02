//! Integration tests for dataset merging, class remapping, subset filtering, perceptual `dHash`
//! near-duplicate / cross-split leakage auditing, and exact/perceptual deduplication.

mod common;

use common::{
    TempDir, assert_ds, assert_err_contains, assert_err_uncreated, ccats, cimg, save_img, synth_images,
    with_train_box, write, write_coco, write_png, write_voc_item, write_yolo_ds, write_yolo_encoded, xy_img,
};
use folo_data::{
    AuditOptions, BBox, ClassNormalize, CollisionPolicy, CrossSplitPolicy, DedupKeepPolicy, DedupMatchKind,
    DedupOptions, FilterConfig, Format, Image, ImageFormat, LetterboxOptions, MergeConfig, MergeSplitPolicy,
    OpenOptions, RemapConfig, Split, SplitConfig, deduplicate_dataset, deduplicate_path, encode, letterbox,
    merge_datasets, merge_paths, open, open_with, remap_classes, write_deduplicated, write_filtered,
    write_merged,
};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;

fn patterned_image(w: u32, h: u32, variant: u32) -> Image {
    xy_img(w, h, |x, y| {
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
        [r as u8, g as u8, b as u8]
    })
}

fn build_dedup_fixture(root: &Path) {
    let (a_hi, a_lo, a_leak) = (
        encode(&patterned_image(64, 48, 0), ImageFormat::Png).unwrap(),
        encode(&patterned_image(32, 24, 0), ImageFormat::Jpeg(82)).unwrap(),
        encode(&patterned_image(48, 36, 0), ImageFormat::Jpeg(75)).unwrap(),
    );
    let exact = encode(&patterned_image(40, 32, 1), ImageFormat::Png).unwrap();
    let (ut, uv) = (
        encode(&patterned_image(40, 32, 2), ImageFormat::Png).unwrap(),
        encode(&patterned_image(40, 32, 2).oriented(2), ImageFormat::Png).unwrap(),
    );
    write_yolo_encoded(
        root,
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: circle\n  1: square\n",
        &[
            ("train", "a_hi.png", &a_hi, Some("0 0.5 0.5 0.2 0.2\n")),
            ("train", "a_lo.jpg", &a_lo, Some("0 0.2 0.2 0.1 0.1\n0 0.5 0.5 0.2 0.2\n1 0.8 0.8 0.1 0.1\n")),
            ("train", "exact_1.png", &exact, Some("1 0.5 0.5 0.3 0.3\n")),
            ("train", "unique_t.png", &ut, Some("0 0.4 0.4 0.2 0.2\n")),
            ("val", "a_leak.jpg", &a_leak, Some("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")),
            (
                "val",
                "exact_2.png",
                &exact,
                Some("0 0.2 0.2 0.1 0.1\n0 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.1 0.1\n1 0.8 0.8 0.1 0.1\n"),
            ),
            ("val", "unique_v.png", &uv, Some("1 0.5 0.5 0.2 0.2\n")),
            ("test", "exact_3.png", &exact, Some("1 0.5 0.5 0.3 0.3\n0 0.2 0.2 0.1 0.1\n")),
        ],
    );
}

#[test]
fn merge_remap_filter_and_curation_edge_cases() {
    let t = TempDir::new("curate-all");

    // 1. 3-way merge (YOLO + COCO + VOC) with unification, collision prefixes, PoolToTrain, Stratified.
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
    let cats = ccats(&[(1, "person"), (2, "Truck")]);
    write_coco(
        &coco_d.join("annotations/instances_train.json"),
        json!([cimg(1, "0001.png", 100, 100)]),
        json!([{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}, {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 30, 30], "area": 900, "iscrowd": 0}]),
        cats.clone(),
    );
    write_coco(
        &coco_d.join("annotations/instances_val.json"),
        json!([cimg(2, "v2.png", 100, 100)]),
        json!([{"id": 3, "image_id": 2, "category_id": 2, "bbox": [20, 20, 40, 40], "area": 1600, "iscrowd": 0}]),
        cats,
    );
    write_voc_item(
        &voc_d,
        "0001",
        (80, 80),
        [10, 10, 200],
        &[("  PERSON ", [1.0, 1.0, 40.0, 40.0], false), ("Bicycle", [41.0, 41.0, 80.0, 80.0], false)],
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
    assert!(open(&out).unwrap().stats().class_counts == vec![3, 3, 1]);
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
    assert_eq!(
        (sr.splits, sr.renamed_collisions, open(&strat_out).unwrap().audit().is_clean()),
        ([3, 2, 0], 5, true)
    );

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
                [10; 3],
                Some("0 0.5 0.5 0.04 0.04\n1 0.5 0.5 0.4 0.4\n3 0.2 0.2 0.2 0.2\n"),
            ),
            ("train", "large.png", (200, 100), [40; 3], Some("0 0.3 0.5 0.2 0.4\n2 0.5 0.5 0.9 0.9\n")),
            ("train", "dog.png", (200, 100), [70; 3], Some("3 0.5 0.5 0.5 0.5\n")),
            ("val", "v.png", (200, 100), [100; 3], Some("1 0.5 0.5 0.2 0.3\n")),
            ("test", "te.png", (200, 100), [130; 3], Some("0 0.5 0.5 0.3 0.3\n")),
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
    assert_ds(
        &remap_classes(
            &ds,
            &RemapConfig {
                map: HashMap::from([("PERSON".into(), Some("human".into()))]),
                normalize: ClassNormalize::CaseAndWhitespace,
                drop_unmapped: true,
                drop_empty_images: true,
            },
        )
        .unwrap(),
        &["human"],
        [2, 0, 1],
    );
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
    let fout = t.join("fout");
    assert_eq!(write_filtered(&rem, &fout, Format::Yolo, &sub_cfg).unwrap().boxes, 2);
    assert_ds(&open(&fout).unwrap(), &["person", "vehicle"], [1, 1, 0]);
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

    // 3. Edge cases: NaN/subnormal boxes, stale COCO probe, bad prefix.
    for bad in [BBox::new(0, f32::NAN, 0.5, 0.2, 0.2), BBox::new(0, 0.75, 0.5, 2.0f32.powi(-24), 0.2)] {
        assert_err_uncreated(
            write_merged(&[&with_train_box(&ds, vec![bad])], &t.join("bad_o"), &Default::default()),
            &t.join("bad_o"),
        );
    }
    let sc = t.join("stale_coco");
    write_png(&sc.join("images/train/a.png"), 40, 40, [10; 3]);
    write_coco(
        &sc.join("annotations/instances_train.json"),
        json!([cimg(1, "a.png", 1280, 720)]),
        json!([{"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 200, 200], "area": 40000, "iscrowd": 0}]),
        ccats(&[(1, "obj")]),
    );
    let uc = open_with(&sc, &OpenOptions { format: Format::Coco, verify_images: false }).unwrap();
    assert_err_contains(
        uc.filter(&FilterConfig {
            min_image_width: Some(1000),
            probe_image_sizes: true,
            ..Default::default()
        }),
        "verify_images: true",
    );
    assert!(
        merge_datasets(&[&ds], &MergeConfig { source_prefixes: vec!["---".into()], ..Default::default() })
            .is_err()
    );
}

#[test]
fn perceptual_dhash_audit_and_deduplication_policies_and_edge_cases() {
    let t = TempDir::new("dhash-dedup");
    let ar = t.join("audit");
    write(&ar.join("data.yaml"), "train: images/train\nval: images/val\ntest: images/test\nnames: [obj]\n");
    let [s1, s2, s3, s4] = synth_images(8, 160, 2026, 4).try_into().unwrap();
    let (s1_sm, _) = letterbox(&s1, s1.width / 2, s1.height / 2, &LetterboxOptions::default());
    let s2_cr = xy_img(s2.width - 8, s2.height - 8, |x, y| s2.pixel(x + 4, y + 4));
    for (sp, name, img, fmt) in [
        ("train", "s1.png", &s1, ImageFormat::Png),
        ("val", "s1_rc.jpg", &s1, ImageFormat::Jpeg(75)),
        ("test", "s1_sm.png", &s1_sm, ImageFormat::Png),
        ("train", "s2.png", &s2, ImageFormat::Png),
        ("val", "s2_cr.png", &s2_cr, ImageFormat::Png),
        ("train", "s3.png", &s3, ImageFormat::Png),
        ("val", "s4_u.png", &s4, ImageFormat::Png),
    ] {
        save_img(img, &ar.join(format!("images/{sp}/{name}")), fmt);
        write(
            &ar.join(format!("labels/{sp}/{}.txt", Path::new(name).file_stem().unwrap().to_string_lossy())),
            "0 0.5 0.5 0.3 0.3\n",
        );
    }
    std::fs::copy(ar.join("images/train/s3.png"), ar.join("images/train/s3_copy.png")).unwrap();
    write(&ar.join("labels/train/s3_copy.txt"), "0 0.5 0.5 0.3 0.3\n");
    let ads = open(&ar).unwrap();
    let ex = ads.audit();
    let rep = ads.audit_with(&AuditOptions::perceptual(8));
    assert_eq!(
        (ex.duplicate_groups.len(), rep.near_duplicate_groups.len(), rep.near_duplicate_leakage.len()),
        (1, 2, 2)
    );
    assert!(rep.has_near_duplicates() && rep.has_train_val_leakage());
    write(&ar.join("images/val/s4_u.png"), "corrupt");
    assert_eq!(ads.audit_with(&AuditOptions::perceptual(6)).unreadable.len(), 1);

    // Deduplication dry_run, materialization, keep/cross-split policies, unreadable, test-only refusal.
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
    assert!(
        prev.groups
            .iter()
            .find(|g| g.kind == DedupMatchKind::Perceptual)
            .unwrap()
            .kept
            .path
            .ends_with("a_hi.png")
    );
    let w_opts = DedupOptions { dry_run: false, ..dry_opts };
    let wr = deduplicate_path(&dsrc, &dout, &w_opts).unwrap();
    assert!(
        wr.output_splits == prev.output_splits
            && open(&dout).unwrap().audit_with(&AuditOptions::perceptual(6)).is_clean()
    );
    assert!(
        write_deduplicated(&dds, &dsrc, &w_opts).is_err()
            && write_deduplicated(&dds, &dout, &w_opts).is_err()
    );

    for (perc, keep, cross, want) in [
        (true, DedupKeepPolicy::KeepMostBoxes, CrossSplitPolicy::PreferTrain, [3, 1, 0]),
        (true, DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::WithinSplitOnly, [3, 3, 1]),
        (false, DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::PreferTrain, [4, 2, 0]),
    ] {
        let (_, r) = deduplicate_dataset(
            &dds,
            &DedupOptions { perceptual: perc, keep, cross_split: cross, ..Default::default() },
        )
        .unwrap();
        assert_eq!(r.output_splits, want, "{perc:?} {keep:?} {cross:?}");
    }

    let (cs, co) = (t.join("c_src"), t.join("c_out"));
    let img_a = encode(&patterned_image(40, 32, 0), ImageFormat::Png).unwrap();
    write_yolo_encoded(
        &cs,
        "train: images/train\nnames:\n  0: circle\n",
        &[
            ("train", "good.png", &img_a, Some("0 0.5 0.5 0.2 0.2\n")),
            ("train", "broken.png", b"bad", Some("0 0.5 0.5 0.2 0.2\n")),
        ],
    );
    let unv_c = open_with(&cs, &OpenOptions { verify_images: false, ..Default::default() }).unwrap();
    assert_eq!(
        write_deduplicated(&unv_c, &co, &DedupOptions { dry_run: true, ..Default::default() })
            .unwrap()
            .unreadable
            .len(),
        1
    );
    assert_err_uncreated(
        write_deduplicated(&unv_c, &co, &DedupOptions { perceptual: true, ..Default::default() }),
        &co,
    );

    let (tos, too) = (t.join("to_s"), t.join("to_o"));
    write_yolo_encoded(
        &tos,
        "train: images/train\ntest: images/test\nnames:\n  0: circle\n",
        &[
            ("train", "dup.png", &img_a, Some("0 0.5 0.5 0.2 0.2\n")),
            ("test", "dup.png", &img_a, Some("0 0.5 0.5 0.2 0.2\n")),
        ],
    );
    assert_err_contains(
        write_deduplicated(
            &open(&tos).unwrap(),
            &too,
            &DedupOptions { cross_split: CrossSplitPolicy::PreferTest, ..Default::default() },
        ),
        "only has test images",
    );
    assert!(!too.exists());
}

//! Integration tests for configurable Pascal VOC XML export (`export_voc`) and perceptual `dHash`
//! near-duplicate auditing (`dhash_bytes`, `near_duplicate_image_count`, brightness/EXIF/VOC round-trip).

mod common;

use common::{
    TempDir, assert_boxes_close, assert_ds, assert_no_tmp_files, try_symlink_file, with_exif_orientation,
    write, write_png, write_yolo_ds,
};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    AuditOptions, BBox, Dataset, Format, Image, ImageFormat, Split, VocCoordMode, VocExportOptions,
    VocImageMode, VocOptions, detect_format, dhash_bytes, dhash_file, dhash_image, encode, export_voc,
    hamming_distance, open, open_voc_with, parse_voc_xml,
};
use std::path::Path;

fn make_tricky_yolo_fixture(root: &Path) {
    write_yolo_ds(
        root,
        "train: images/train\nval: images/val\ntest: images/test\n\
         names:\n  0: \"cat & dog\"\n  1: \"A<B>\"\n  2: \"bird's \\\"nest\\\"\"\n  3: \"unused_class\"\n",
        &[
            ("train", "a&b'c.png", (40, 20), [200, 10, 10], Some("0 0.5 0.5 0.5 0.5\n1 0.25 0.5 0.25 0.5\n")),
            ("train", "sub/Frame.jpg.png", (32, 24), [10, 200, 10], Some("2 0.5 0.5 0.25 0.5\n")),
            ("train", "#bg scene.png", (16, 16), [10, 10, 200], None),
            ("val", "A&B'C.png", (20, 30), [100, 100, 10], Some("1 0.5 0.5 0.4 0.4\n")),
            ("test", "t0.png", (24, 24), [10, 100, 100], Some("2 0.5 0.5 0.5 0.25\n")),
        ],
    );
}

#[test]
fn export_voc_round_trips_copy_link_none_and_xml_special_chars() {
    let t = TempDir::new("voc-export-modes");
    let src = t.join("yolo");
    make_tricky_yolo_fixture(&src);
    let yolo = open(&src).unwrap();
    assert_ds(&yolo, &["cat & dog", "A<B>", "bird's \"nest\"", "unused_class"], [3, 1, 1]);

    for (mode, tag) in
        [(VocImageMode::Copy, "copy"), (VocImageMode::Link, "link"), (VocImageMode::None, "none")]
    {
        let out = t.join(format!("voc-{tag}"));
        let opts = VocExportOptions {
            splits: Vec::new(),
            images: mode,
            coord_mode: VocCoordMode::OneBased,
            write_classes_txt: true,
            write_trainval: true,
            folder: Some("Custom & <Folder>".into()),
        };
        let r = export_voc(&yolo, &out, &opts).unwrap();
        assert_eq!((&r.root, r.image_mode, r.coord_mode), (&out, mode, VocCoordMode::OneBased));
        assert_eq!((r.classes, r.splits, r.boxes, r.exported_splits.len()), (4, [3, 1, 1], 5, 3));
        assert!(r.classes_file.as_ref().is_some_and(|p| p.is_file()));
        assert_eq!(std::fs::read_to_string(r.trainval_file.as_ref().unwrap()).unwrap().lines().count(), 4);

        for s in &r.exported_splits {
            assert!(s.image_set_file.is_file());
            match mode {
                VocImageMode::Copy => {
                    assert_eq!((s.copied_images, s.linked_images, s.skipped_images), (s.images, 0, 0))
                }
                VocImageMode::Link => {
                    assert_eq!((s.linked_images + s.copied_images, s.skipped_images), (s.images, 0))
                }
                VocImageMode::None => {
                    assert_eq!((s.copied_images, s.linked_images, s.skipped_images), (0, 0, s.images))
                }
            }
        }
        assert_no_tmp_files(&out.join("Annotations"));
        assert_no_tmp_files(&out.join("ImageSets/Main"));

        let raw_xml = std::fs::read_to_string(out.join("Annotations/a&b'c.xml")).unwrap();
        for needle in [
            "<folder>Custom &amp; &lt;Folder&gt;</folder>",
            "<filename>a&amp;b&apos;c.png</filename>",
            "<name>cat &amp; dog</name>",
            "<name>A&lt;B&gt;</name>",
        ] {
            assert!(raw_xml.contains(needle), "{raw_xml}");
        }
        let p = parse_voc_xml(&raw_xml).unwrap();
        assert_eq!(
            (p.folder.as_deref(), p.filename.as_deref()),
            (Some("Custom & <Folder>"), Some("a&b'c.png"))
        );
        assert_eq!(
            (p.objects.len(), p.objects[0].name.as_str(), p.objects[1].name.as_str()),
            (2, "cat & dog", "A<B>")
        );

        if mode == VocImageMode::None {
            assert!(!out.join("JPEGImages").exists());
            continue;
        }
        assert_eq!(detect_format(&out, Format::Auto).unwrap(), Format::Voc);
        let reopened = open(&out).unwrap();
        assert_eq!((&reopened.classes, reopened.split_sizes()), (&yolo.classes, [3, 1, 1]));
        assert!(reopened.report.issues.is_empty(), "{tag}: {:?}", reopened.report.issues);

        for split in Split::ALL {
            let (orig, back) = (yolo.split(split), reopened.split(split));
            assert_eq!(orig.len(), back.len(), "{tag} {split}");
            let mut orig_entries: Vec<_> = orig.entries().iter().collect();
            orig_entries.sort_by_key(|e| e.image.to_string_lossy().replace('\\', "/"));
            assert_eq!(orig_entries.len(), back.entries().len());
            for (o, b) in orig_entries.iter().zip(back.entries()) {
                assert_eq!(o.size, b.size, "{tag} {split}");
                assert_boxes_close(&o.boxes, &b.boxes, 1e-4);
            }
        }
    }
}

#[test]
fn export_voc_zero_based_coords_split_filtering_determinism_and_no_classes_txt() {
    let t = TempDir::new("voc-export-det");
    let src = t.join("yolo");
    make_tricky_yolo_fixture(&src);
    let yolo = open(&src).unwrap();

    let (out_a, out_b) = (t.join("a"), t.join("b"));
    let opts = VocExportOptions {
        splits: vec![Split::Test, Split::Train, Split::Train],
        images: VocImageMode::Copy,
        coord_mode: VocCoordMode::ZeroBased,
        write_classes_txt: false,
        write_trainval: true,
        folder: None,
    };
    let (ra, rb) = (export_voc(&yolo, &out_a, &opts).unwrap(), export_voc(&yolo, &out_b, &opts).unwrap());
    assert_eq!((ra.splits, rb.splits), ([3, 0, 1], [3, 0, 1]));
    assert_eq!(
        ra.exported_splits.iter().map(|s| s.split).collect::<Vec<_>>(),
        vec![Split::Train, Split::Test]
    );
    assert!(ra.classes_file.is_none() && ra.trainval_file.is_none());
    for absent in ["classes.txt", "ImageSets/Main/val.txt", "ImageSets/Main/trainval.txt"] {
        assert!(!out_a.join(absent).exists(), "{absent}");
    }
    for rel in
        ["ImageSets/Main/train.txt", "ImageSets/Main/test.txt", "Annotations/a&b'c.xml", "Annotations/t0.xml"]
    {
        assert_eq!(std::fs::read(out_a.join(rel)).unwrap(), std::fs::read(out_b.join(rel)).unwrap(), "{rel}");
    }

    let reopened = open_voc_with(
        &out_a,
        &VocOptions { include_difficult: true, verify_images: true, coord_mode: VocCoordMode::ZeroBased },
    )
    .unwrap();
    assert_eq!(
        (reopened.split_sizes(), &reopened.classes, reopened.stats().boxes),
        ([3, 0, 1], &vec!["A<B>".into(), "bird's \"nest\"".into(), "cat & dog".into()], 4)
    );
    assert!(reopened.report.issues.is_empty(), "{:?}", reopened.report.issues);

    let remap = |b: &BBox| -> BBox {
        let new_cls =
            reopened.classes.iter().position(|c| c == &yolo.classes[b.class as usize]).unwrap() as u32;
        BBox::new(new_cls, b.cx, b.cy, b.w, b.h)
    };
    for split in [Split::Train, Split::Test] {
        let mut orig_entries: Vec<_> = yolo.split(split).entries().iter().collect();
        orig_entries.sort_by_key(|e| e.image.to_string_lossy().replace('\\', "/"));
        let back_entries = reopened.split(split).entries();
        assert_eq!(orig_entries.len(), back_entries.len());
        for (o, b) in orig_entries.iter().zip(back_entries) {
            let expected: Vec<BBox> = o.boxes.iter().map(remap).collect();
            assert_boxes_close(&expected, &b.boxes, 1e-4);
        }
    }
}

#[test]
fn export_voc_rejects_invalid_inputs_before_writing() {
    let t = TempDir::new("voc-export-err");
    let src = t.join("yolo");
    write_yolo_ds(
        &src,
        "train: images/train\nnames: [only]\n",
        &[("train", "a.png", (16, 16), [50; 3], Some("0 0.5 0.5 0.5 0.5\n"))],
    );
    let ds = open(&src).unwrap();

    let out_empty = t.join("no-val");
    let err =
        export_voc(&ds, &out_empty, &VocExportOptions { splits: vec![Split::Val], ..Default::default() })
            .unwrap_err();
    assert!(err.to_string().contains("requested splits") && !out_empty.exists());

    let occupied = t.join("occupied");
    write(&occupied.join("keep.txt"), "hi");
    assert!(export_voc(&ds, &occupied, &VocExportOptions::default()).is_err());

    for bad_name in ["", " lead", "line1\nline2", "bad\x01char", "\u{feff}dog"] {
        let mut bad_ds = ds.clone();
        bad_ds.classes = vec![bad_name.into()];
        let out_bad = t.join("bad-class");
        assert!(export_voc(&bad_ds, &out_bad, &VocExportOptions::default()).is_err() && !out_bad.exists());
    }

    let mut dup_cls = ds.clone();
    dup_cls.classes = vec!["car".into(), "car".into()];
    let out_dup = t.join("dup-classes");
    let err = export_voc(&dup_cls, &out_dup, &VocExportOptions::default()).unwrap_err().to_string();
    assert!(err.contains("#0") && err.contains("#1") && !out_dup.exists(), "{err}");

    for bad_folder in ["", " padded", "a\nb", "bad\x07dir"] {
        let out_bad = t.join("bad-folder");
        assert!(
            export_voc(
                &ds,
                &out_bad,
                &VocExportOptions { folder: Some(bad_folder.into()), ..Default::default() }
            )
            .is_err()
                && !out_bad.exists()
        );
    }

    let mut oob = ds.clone();
    oob.classes.clear();
    let out_oob = t.join("bad-oob");
    assert!(export_voc(&oob, &out_oob, &VocExportOptions::default()).is_err() && !out_oob.exists());

    let mut nan_ds = ds.clone();
    let mut e = nan_ds.train.entries()[0].clone();
    e.boxes = vec![BBox::new(0, f32::NAN, 0.5, 0.5, 0.5)];
    nan_ds.train = folo_data::FileDataset::new(Split::Train, ds.classes.clone(), vec![e]);
    let out_nan = t.join("bad-nan");
    assert!(export_voc(&nan_ds, &out_nan, &VocExportOptions::default()).is_err() && !out_nan.exists());
}

#[test]
fn export_voc_handles_long_colliding_stems_and_leading_bom_filename() {
    let t = TempDir::new("voc-long-bom");
    let src = t.join("yolo");
    let long_png = format!("{}.png", "a".repeat(120));
    write_yolo_ds(
        &src,
        "train: images/train\nval: images/val\nnames: [car]\n",
        &[
            ("train", &long_png, (32, 32), [20, 40, 60], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "\u{feff}frame.png", (32, 32), [60, 40, 20], Some("0 0.5 0.5 0.25 0.25\n")),
            ("val", &long_png, (32, 32), [80, 90, 100], Some("0 0.5 0.5 0.5 0.5\n")),
        ],
    );

    let ds = open(&src).unwrap();
    assert_eq!(ds.split_sizes(), [2, 1, 0]);
    let out = t.join("voc-out");
    let rep = export_voc(&ds, &out, &VocExportOptions::default()).unwrap();
    assert_eq!((rep.splits, rep.boxes), ([2, 1, 0], 3));

    let train_txt = std::fs::read_to_string(out.join("ImageSets/Main/train.txt")).unwrap();
    assert!(!train_txt.starts_with('\u{feff}') && train_txt.lines().all(|l| l.len() <= 210));
    let reopened = open(&out).unwrap();
    assert_eq!((reopened.split_sizes(), reopened.stats().boxes), ([2, 1, 0], 3));
    assert!(reopened.report.issues.is_empty(), "{:?}", reopened.report.issues);
}

#[test]
fn export_voc_link_resolves_relative_symlink_target() {
    let t = TempDir::new("voc-export-symlink");
    write_png(&t.join("blobs/real.png"), 16, 16, [10, 20, 230]);
    let src = t.join("yolo");
    write(&src.join("data.yaml"), "train: images/train\nnames: [thing]\n");
    if !try_symlink_file("../../../blobs/real.png", &src.join("images/train/linked.png")) {
        return;
    }
    write(&src.join("labels/train/linked.txt"), "0 0.5 0.5 0.5 0.5\n");

    let out = t.join("voc-link");
    let report = export_voc(
        &open(&src).unwrap(),
        &out,
        &VocExportOptions { images: VocImageMode::Link, ..Default::default() },
    )
    .unwrap();
    assert_eq!(report.splits, [1, 0, 0]);
    let reopened = open(&out).unwrap();
    assert_eq!(
        (reopened.train.len(), &reopened.train.get(0).unwrap().image.data[..3]),
        (1, &[10, 20, 230][..])
    );
}

fn adjust_brightness_contrast(img: &Image, gain: f32, bias: f32) -> Image {
    let data = img.data.iter().map(|&v| (v as f32 * gain + bias).round().clamp(0.0, 255.0) as u8).collect();
    Image { width: img.width, height: img.height, data }
}

#[test]
fn perceptual_dhash_audit_brightness_exif_exact_dup_cache_and_voc_roundtrip() {
    let t = TempDir::new("dhash-brightness-exif-voc");
    let yolo_dir = t.join("yolo");
    write(&yolo_dir.join("data.yaml"), "train: images/train\nval: images/val\nnames: [obj]\n");

    let synth = SyntheticDataset::new(
        SyntheticConfig { images: 8, imgsz: 160, seed: 2026, ..Default::default() },
        Split::Train,
    )
    .unwrap();
    let (scene_a, scene_b, scene_distinct) =
        (synth.get(0).unwrap().image, synth.get(1).unwrap().image, synth.get(3).unwrap().image);

    let a_png = encode(&scene_a, ImageFormat::Png).unwrap();
    write(&yolo_dir.join("images/train/a.png"), &a_png);
    write(&yolo_dir.join("images/train/a_exact_copy.png"), &a_png);
    let a_bright_jpg =
        encode(&adjust_brightness_contrast(&scene_a, 1.08, 12.0), ImageFormat::Jpeg(82)).unwrap();
    write(&yolo_dir.join("images/val/a_bright.jpg"), &a_bright_jpg);

    let ha = dhash_image(&scene_a);
    assert_eq!(dhash_bytes(&a_png).unwrap(), ha);
    assert_eq!(dhash_file(&yolo_dir.join("images/train/a.png")).unwrap(), ha);
    assert!(hamming_distance(ha, dhash_bytes(&a_bright_jpg).unwrap()) <= 6);

    write(&yolo_dir.join("images/train/b.png"), encode(&scene_b, ImageFormat::Png).unwrap());
    let b_exif_jpg =
        with_exif_orientation(&encode(&scene_b.oriented(3), ImageFormat::Jpeg(85)).unwrap(), 3, false);
    write(&yolo_dir.join("images/val/b_exif.jpg"), &b_exif_jpg);
    assert!(hamming_distance(dhash_image(&scene_b), dhash_bytes(&b_exif_jpg).unwrap()) <= 4);

    write(&yolo_dir.join("images/val/distinct.png"), encode(&scene_distinct, ImageFormat::Png).unwrap());
    assert!(hamming_distance(ha, dhash_image(&scene_distinct)) > 10);

    let voc_dir = t.join("voc");
    export_voc(&open(&yolo_dir).unwrap(), &voc_dir, &VocExportOptions::default()).unwrap();
    let report = open(&voc_dir).unwrap().audit_with(&AuditOptions::perceptual(6));
    assert_eq!(
        (
            report.duplicate_groups.len(),
            report.duplicate_image_count(),
            report.near_duplicate_groups.len(),
            report.near_duplicate_leakage.len(),
            report.near_duplicate_image_count()
        ),
        (1, 1, 2, 2, 3)
    );
    assert!(
        report.has_near_duplicates()
            && report.has_near_duplicate_leakage()
            && report.has_train_val_leakage()
            && !report.is_clean()
    );
}

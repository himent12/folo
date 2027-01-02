//! Integration tests for configurable COCO JSON (`export_coco`) and Pascal VOC XML (`export_voc`)
//! exporters, plus EXIF-oriented perceptual `dHash` VOC round-trip auditing.

mod common;

use common::{
    TempDir, assert_boxes_close, assert_ds, assert_err_uncreated, assert_no_tmp_files,
    assert_splits_boxes_close, open_yolo_ds, synth_images, try_symlink_file, with_exif_orientation,
    with_train_box, write, write_png, write_yolo_ds, write_yolo_encoded,
};
use folo_data::{
    AuditOptions, BBox, CocoExportOptions, CocoImageMode, Dataset, FileDataset, Format, ImageFormat, Split,
    VocCoordMode, VocExportOptions, VocImageMode, VocOptions, detect_format, dhash_bytes, dhash_image,
    encode, export_coco, export_voc, hamming_distance, open, open_coco_ground_truth, open_voc_with,
    parse_voc_xml,
};
use std::path::Path;

fn make_yolo_fixture(root: &Path, tricky: bool) {
    let (yaml, n0, n1, n2, n3, l0, l1) = if tricky {
        (
            "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: \"cat & dog\"\n  1: \"A<B>\"\n  2: \"bird's \\\"nest\\\"\"\n  3: \"unused_class\"\n",
            "a&b'c.png",
            "sub/Frame.jpg.png",
            "#bg scene.png",
            "A&B'C.png",
            "0 0.5 0.5 0.5 0.5\n1 0.25 0.5 0.25 0.5\n",
            "2 0.5 0.5 0.25 0.5\n",
        )
    } else {
        (
            "train: images/train\nval: images/val\ntest: images/test\nnames: [cat, dog, bird]\n",
            "a/Frame.png",
            "b/frame.png",
            "bg.png",
            "v0.png",
            "0 0.5 0.5 0.5 0.5\n2 0.25 0.25 0.25 0.5\n",
            "1 0.5 0.5 0.25 0.5\n",
        )
    };
    write_yolo_ds(
        root,
        yaml,
        &[
            ("train", n0, (40, 20), [200, 10, 10], Some(l0)),
            ("train", n1, (32, 24), [10, 200, 10], Some(l1)),
            ("train", n2, (16, 16), [10, 10, 200], None),
            ("val", n3, (20, 30), [100, 100, 10], Some("1 0.5 0.5 0.4 0.4\n")),
            ("test", "t0.png", (24, 24), [10, 100, 100], Some("2 0.5 0.5 0.5 0.25\n")),
        ],
    );
}

#[test]
fn export_coco_modes_determinism_validation_decoy_and_symlink() {
    let t = TempDir::new("coco-export");
    let src = t.join("yolo");
    make_yolo_fixture(&src, false);
    let yolo = open(&src).unwrap();

    for (mode, tag) in
        [(CocoImageMode::Copy, "copy"), (CocoImageMode::Link, "link"), (CocoImageMode::Reference, "ref")]
    {
        let out = t.join(format!("coco-{tag}"));
        let opts = CocoExportOptions {
            splits: vec![],
            images: mode,
            pretty: mode == CocoImageMode::Reference,
            description: Some(format!("test {tag}")),
        };
        let rep = export_coco(&yolo, &out, &opts).unwrap();
        assert_eq!(
            (&rep.root, rep.image_mode, rep.categories, rep.splits, rep.boxes),
            (&out, mode, 3, [3, 1, 1], 5)
        );
        assert!(mode != CocoImageMode::Reference || !out.join("images").exists());
        assert_no_tmp_files(&out.join("annotations"));
        assert_eq!(detect_format(&out, Format::Auto).unwrap(), Format::Coco);
        let back = open(&out).unwrap();
        assert!(
            back.report.issues.is_empty() && back.classes == yolo.classes && back.split_sizes() == [3, 1, 1]
        );
        assert_splits_boxes_close(&yolo, &back, &Split::ALL, 1e-4);
        let gt = open_coco_ground_truth(&out, Split::Train).unwrap();
        assert!(
            gt.images
                .iter()
                .all(|im| im.path.as_ref().is_some_and(|p| p.is_file()) && !im.file_name.contains('\\'))
        );
    }

    // Split selection, byte determinism, validation.
    let (oa, ob) = (t.join("det_a"), t.join("det_b"));
    let det = CocoExportOptions {
        splits: vec![Split::Test, Split::Train, Split::Train],
        images: CocoImageMode::Copy,
        pretty: false,
        description: Some("det".into()),
    };
    assert_eq!(
        (export_coco(&yolo, &oa, &det).unwrap().splits, export_coco(&yolo, &ob, &det).unwrap().splits),
        ([3, 0, 1], [3, 0, 1])
    );
    assert!(
        !oa.join("annotations/instances_val.json").exists()
            && std::fs::read(oa.join("annotations/instances_train.json")).unwrap()
                == std::fs::read(ob.join("annotations/instances_train.json")).unwrap()
    );

    let mut ds_1 = yolo.clone();
    ds_1.val = FileDataset::new(Split::Val, ds_1.classes.clone(), vec![]);
    let mut bad_cls = ds_1.clone();
    bad_cls.classes.clear();
    let ds_nan = with_train_box(&ds_1, vec![BBox::new(0, f32::NAN, 0.5, 0.5, 0.5)]);
    for (ds, tag, opts) in [
        (&ds_1, "no-val", CocoExportOptions { splits: vec![Split::Val], ..Default::default() }),
        (&bad_cls, "bad-cls", Default::default()),
        (&ds_nan, "bad-nan", Default::default()),
    ] {
        assert_err_uncreated(export_coco(ds, &t.join(tag), &opts), &t.join(tag));
    }

    // Reference mode decoy disambiguation & Link mode relative symlink resolution.
    let dsrc = t.join("work/pictures");
    write(&dsrc.join("data.yaml"), "train: .\nnames: [target]\n");
    write_png(&dsrc.join("a.png"), 16, 16, [220, 10, 10]);
    write(&dsrc.join("a.txt"), "0 0.5 0.5 0.5 0.5\n");
    let dout = t.join("work/exports/batch");
    write_png(&t.join("work/exports/pictures/a.png"), 16, 16, [10, 220, 10]);
    let dds = open(&dsrc).unwrap();
    let ref_opts = CocoExportOptions { images: CocoImageMode::Reference, ..Default::default() };
    export_coco(&dds, &dout, &ref_opts).unwrap();
    assert_eq!(&open(&dout).unwrap().train.get(0).unwrap().image.data[..3], &[220, 10, 10]);
    std::fs::remove_file(dsrc.join("a.png")).unwrap();
    assert!(export_coco(&dds, &t.join("work/exports/miss"), &ref_opts).is_err());

    write_png(&t.join("blobs/real.png"), 16, 16, [10, 20, 230]);
    let ssrc = t.join("sym_yolo");
    write(&ssrc.join("data.yaml"), "train: images/train\nnames: [thing]\n");
    if try_symlink_file("../../../blobs/real.png", &ssrc.join("images/train/linked.png")) {
        write(&ssrc.join("labels/train/linked.txt"), "0 0.5 0.5 0.5 0.5\n");
        let sds = open(&ssrc).unwrap();
        let (cl, vl) = (t.join("coco-lnk"), t.join("voc-lnk"));
        export_coco(&sds, &cl, &CocoExportOptions { images: CocoImageMode::Link, ..Default::default() })
            .unwrap();
        export_voc(&sds, &vl, &VocExportOptions { images: VocImageMode::Link, ..Default::default() })
            .unwrap();
        assert!(
            !std::fs::symlink_metadata(cl.join("images/train/linked.png")).unwrap().file_type().is_symlink()
        );
        assert_eq!(
            (
                &open(&cl).unwrap().train.get(0).unwrap().image.data[..3],
                &open(&vl).unwrap().train.get(0).unwrap().image.data[..3]
            ),
            (&[10, 20, 230][..], &[10, 20, 230][..])
        );
    }
}

#[test]
fn export_voc_modes_zero_based_validation_long_stems_and_dhash_roundtrip() {
    let t = TempDir::new("voc-export");
    let src = t.join("yolo");
    make_yolo_fixture(&src, true);
    let yolo = open(&src).unwrap();
    assert_ds(&yolo, &["cat & dog", "A<B>", "bird's \"nest\"", "unused_class"], [3, 1, 1]);
    let sorted_orig = |s: Split| {
        let mut orig: Vec<_> = yolo.split(s).entries().iter().collect();
        orig.sort_by_key(|e| e.image.to_string_lossy().replace('\\', "/"));
        orig
    };

    for (mode, tag) in
        [(VocImageMode::Copy, "copy"), (VocImageMode::Link, "link"), (VocImageMode::None, "none")]
    {
        let out = t.join(format!("voc-{tag}"));
        let opts = VocExportOptions {
            splits: vec![],
            images: mode,
            coord_mode: VocCoordMode::OneBased,
            write_classes_txt: true,
            write_trainval: true,
            folder: Some("Custom & <Folder>".into()),
        };
        let r = export_voc(&yolo, &out, &opts).unwrap();
        assert_eq!((r.classes, r.splits, r.boxes), (4, [3, 1, 1], 5));
        assert_no_tmp_files(&out.join("Annotations"));
        let raw_xml = std::fs::read_to_string(out.join("Annotations/a&b'c.xml")).unwrap();
        assert!(
            [
                "<folder>Custom &amp; &lt;Folder&gt;</folder>",
                "<filename>a&amp;b&apos;c.png</filename>",
                "<name>cat &amp; dog</name>",
                "<name>A&lt;B&gt;</name>"
            ]
            .iter()
            .all(|n| raw_xml.contains(n))
        );
        assert_eq!(parse_voc_xml(&raw_xml).unwrap().objects.len(), 2);
        if mode == VocImageMode::None {
            assert!(!out.join("JPEGImages").exists());
            continue;
        }
        let back = open(&out).unwrap();
        assert!(
            back.report.issues.is_empty() && back.classes == yolo.classes && back.split_sizes() == [3, 1, 1]
        );
        for split in Split::ALL {
            for (o, b) in sorted_orig(split).iter().zip(back.split(split).entries()) {
                assert_boxes_close(&o.boxes, &b.boxes, 1e-4);
            }
        }
    }

    // Zero-based coords, determinism, validation, long/BOM stems.
    let (oa, ob) = (t.join("zb_a"), t.join("zb_b"));
    let zb_opts = VocExportOptions {
        splits: vec![Split::Test, Split::Train],
        images: VocImageMode::Copy,
        coord_mode: VocCoordMode::ZeroBased,
        write_classes_txt: false,
        write_trainval: true,
        folder: None,
    };
    let (ra, rb) = (export_voc(&yolo, &oa, &zb_opts).unwrap(), export_voc(&yolo, &ob, &zb_opts).unwrap());
    assert_eq!(
        (ra.splits, rb.splits, ra.classes_file.is_none(), ra.trainval_file.is_none()),
        ([3, 0, 1], [3, 0, 1], true, true)
    );
    assert_eq!(
        std::fs::read(oa.join("Annotations/a&b'c.xml")).unwrap(),
        std::fs::read(ob.join("Annotations/a&b'c.xml")).unwrap()
    );
    let back_zb = open_voc_with(
        &oa,
        &VocOptions { include_difficult: true, verify_images: true, coord_mode: VocCoordMode::ZeroBased },
    )
    .unwrap();
    assert!(
        back_zb.report.issues.is_empty() && back_zb.split_sizes() == [3, 0, 1] && back_zb.stats().boxes == 4
    );

    let ds1 = open_yolo_ds(
        &t.join("y1"),
        "train: images/train\nnames: [only]\n",
        &[("train", "a.png", (16, 16), [50; 3], Some("0 0.5 0.5 0.5 0.5\n"))],
    );
    assert_err_uncreated(
        export_voc(
            &with_train_box(&ds1, vec![BBox::new(0, f32::NAN, 0.5, 0.5, 0.5)]),
            &t.join("vn"),
            &Default::default(),
        ),
        &t.join("vn"),
    );

    let lb = t.join("long_bom");
    let long_png = format!("{}.png", "a".repeat(120));
    write_yolo_ds(
        &lb,
        "train: images/train\nval: images/val\nnames: [car]\n",
        &[
            ("train", &long_png, (32, 32), [20; 3], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "\u{feff}frame.png", (32, 32), [60; 3], Some("0 0.5 0.5 0.25 0.25\n")),
            ("val", &long_png, (32, 32), [80; 3], Some("0 0.5 0.5 0.5 0.5\n")),
        ],
    );
    let lb_out = t.join("voc-lb");
    export_voc(&open(&lb).unwrap(), &lb_out, &Default::default()).unwrap();
    let tr_txt = std::fs::read_to_string(lb_out.join("ImageSets/Main/train.txt")).unwrap();
    assert!(
        !tr_txt.starts_with('\u{feff}')
            && tr_txt.lines().all(|l| l.len() <= 210)
            && open(&lb_out).unwrap().report.issues.is_empty()
    );

    // EXIF-oriented dHash VOC round-trip audit.
    let dy = t.join("dhash-y");
    let imgs = synth_images(4, 160, 2026, 2);
    let b_png = encode(&imgs[1], ImageFormat::Png).unwrap();
    let b_exif =
        with_exif_orientation(&encode(&imgs[1].oriented(3), ImageFormat::Jpeg(85)).unwrap(), 3, false);
    assert!(hamming_distance(dhash_image(&imgs[1]), dhash_bytes(&b_exif).unwrap()) <= 4);
    write_yolo_encoded(
        &dy,
        "train: images/train\nval: images/val\nnames: [obj]\n",
        &[("train", "b.png", &b_png, None), ("val", "b_exif.jpg", &b_exif, None)],
    );
    let dv = t.join("dhash-v");
    export_voc(&open(&dy).unwrap(), &dv, &Default::default()).unwrap();
    let rep = open(&dv).unwrap().audit_with(&AuditOptions::perceptual(6));
    assert_eq!((rep.near_duplicate_groups.len(), rep.near_duplicate_leakage.len()), (1, 1));
}

#[test]
fn colliding_names_are_resolved_alike_in_parallel_and_one_by_one() {
    let t = TempDir::new("export-names");
    let names: Vec<String> = (0..15)
        .map(|i| match i % 3 {
            0 => format!("d{i:02}/frame_1.png"),
            1 => format!("d{i:02}/FRAME.png"),
            _ => format!("d{i:02}/frame.png"),
        })
        .collect();
    let open_with_last = |tag: &str, last: &str| {
        let items: Vec<_> = names
            .iter()
            .map(String::as_str)
            .chain([last])
            .enumerate()
            .map(|(i, n)| ("train", n, (16, 16), [i as u8 * 7, 90, 7], Some("0 0.5 0.5 0.5 0.5\n")))
            .collect();
        open_yolo_ds(&t.join(tag), "train: images/train\nval: images/train\nnames: [a]\n", &items)
    };
    let sets = [open_with_last("plain", "z/last_one.png"), open_with_last("odd", "z/last öne.png")];
    let written = |export: &dyn Fn(&folo_data::LoadedDataset, &Path), tag: &str| {
        let [plain, odd] = [0, 1].map(|k| {
            let out = t.join(format!("{tag}-{k}"));
            export(&sets[k], &out);
            let mut files = Vec::new();
            for dir in ["images/train", "images/val", "JPEGImages", "Annotations"] {
                for e in std::fs::read_dir(out.join(dir)).into_iter().flatten().map(Result::unwrap) {
                    let name = e.file_name().into_string().unwrap();
                    if !name.starts_with("last") && !name.ends_with(".json") {
                        files.push((dir, name, std::fs::read(e.path()).unwrap()));
                    }
                }
            }
            files.sort();
            files
        });
        assert_eq!(plain, odd, "{tag}");
        plain.len()
    };
    assert_eq!(
        written(
            &|ds, out| drop(
                export_coco(
                    ds,
                    out,
                    &CocoExportOptions { images: CocoImageMode::Copy, ..Default::default() }
                )
                .unwrap()
            ),
            "coco"
        ),
        30
    );
    assert_eq!(
        written(
            &|ds, out| drop(
                export_voc(ds, out, &VocExportOptions { images: VocImageMode::Copy, ..Default::default() })
                    .unwrap()
            ),
            "voc"
        ),
        60
    );
    let missing = "d07/FRAME.png";
    std::fs::remove_file(t.join("plain/images/train").join(missing)).unwrap();
    let err = export_coco(
        &sets[0],
        &t.join("m-ref"),
        &CocoExportOptions { images: CocoImageMode::Reference, ..Default::default() },
    )
    .unwrap_err()
    .to_string();
    assert!(err.replace('\\', "/").contains(missing));
}

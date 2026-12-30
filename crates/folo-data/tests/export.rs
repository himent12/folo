//! Integration tests for configurable COCO JSON (`export_coco`) and Pascal VOC XML (`export_voc`)
//! exporters, plus perceptual `dHash` brightness/EXIF/VOC round-trip auditing.

mod common;

use common::{
    TempDir, assert_boxes_close, assert_ds, assert_err_uncreated, assert_no_tmp_files, open_yolo_ds,
    synth_images, try_symlink_file, with_exif_orientation, with_train_box, write, write_png, write_yolo_ds,
    write_yolo_encoded,
};
use folo_data::{
    AuditOptions, BBox, CocoExportOptions, CocoImageMode, Dataset, FileDataset, Format, Image, ImageFormat,
    Split, VocCoordMode, VocExportOptions, VocImageMode, VocOptions, detect_format, dhash_bytes, dhash_file,
    dhash_image, encode, export_coco, export_voc, hamming_distance, open, open_coco_ground_truth,
    open_voc_with, parse_voc_xml,
};
use std::path::Path;

fn make_yolo_fixture(root: &Path, tricky: bool) {
    let (yaml, items) = if tricky {
        (
            "train: images/train\nval: images/val\ntest: images/test\n\
             names:\n  0: \"cat & dog\"\n  1: \"A<B>\"\n  2: \"bird's \\\"nest\\\"\"\n  3: \"unused_class\"\n",
            [
                (
                    "train",
                    "a&b'c.png",
                    (40, 20),
                    [200, 10, 10],
                    Some("0 0.5 0.5 0.5 0.5\n1 0.25 0.5 0.25 0.5\n"),
                ),
                ("train", "sub/Frame.jpg.png", (32, 24), [10, 200, 10], Some("2 0.5 0.5 0.25 0.5\n")),
                ("train", "#bg scene.png", (16, 16), [10, 10, 200], None),
                ("val", "A&B'C.png", (20, 30), [100, 100, 10], Some("1 0.5 0.5 0.4 0.4\n")),
                ("test", "t0.png", (24, 24), [10, 100, 100], Some("2 0.5 0.5 0.5 0.25\n")),
            ],
        )
    } else {
        (
            "train: images/train\nval: images/val\ntest: images/test\nnames: [cat, dog, bird]\n",
            [
                (
                    "train",
                    "a/Frame.png",
                    (40, 20),
                    [200, 10, 10],
                    Some("0 0.5 0.5 0.5 0.5\n2 0.25 0.25 0.25 0.5\n"),
                ),
                ("train", "b/frame.png", (32, 24), [10, 200, 10], Some("1 0.5 0.5 0.25 0.5\n")),
                ("train", "bg.png", (16, 16), [10, 10, 200], None),
                ("val", "v0.png", (20, 30), [100, 100, 10], Some("1 0.5 0.5 0.4 0.4\n")),
                ("test", "t0.png", (24, 24), [10, 100, 100], Some("2 0.5 0.5 0.5 0.25\n")),
            ],
        )
    };
    write_yolo_ds(root, yaml, &items);
}

#[test]
fn export_coco_modes_determinism_validation_decoy_and_symlink() {
    let t = TempDir::new("coco-export");
    let src = t.join("yolo");
    make_yolo_fixture(&src, false);
    let yolo = open(&src).unwrap();

    for (mode, tag) in [
        (CocoImageMode::Copy, "copy"),
        (CocoImageMode::Link, "link"),
        (CocoImageMode::Reference, "reference"),
    ] {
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
        for s in &rep.exported_splits {
            assert!(s.annotation_file.is_file());
            match mode {
                CocoImageMode::Copy => {
                    assert_eq!((s.copied_images, s.linked_images, s.referenced_images), (s.images, 0, 0))
                }
                CocoImageMode::Link => {
                    assert_eq!((s.linked_images + s.copied_images, s.referenced_images), (s.images, 0))
                }
                CocoImageMode::Reference => {
                    assert_eq!((s.copied_images, s.linked_images, s.referenced_images), (0, 0, s.images))
                }
            }
        }
        if mode == CocoImageMode::Reference {
            assert!(!out.join("images").exists());
        }
        assert_no_tmp_files(&out.join("annotations"));
        assert_eq!(detect_format(&out, Format::Auto).unwrap(), Format::Coco);
        let back = open(&out).unwrap();
        assert!(
            back.report.issues.is_empty() && back.classes == yolo.classes && back.split_sizes() == [3, 1, 1]
        );
        for split in Split::ALL {
            let (o, b) = (yolo.split(split), back.split(split));
            for i in 0..o.len() {
                assert_eq!(o.entries()[i].size, b.entries()[i].size);
                assert_boxes_close(o.boxes(i), b.boxes(i), 1e-4);
            }
            let gt = open_coco_ground_truth(&out, split).unwrap();
            assert_eq!(gt.categories, vec![(1, "cat".into()), (2, "dog".into()), (3, "bird".into())]);
            for (idx, im) in gt.images.iter().enumerate() {
                assert!(
                    im.id == (idx + 1) as u64
                        && im.path.as_ref().is_some_and(|p| p.is_file())
                        && !im.file_name.contains('\\')
                );
                assert!(
                    im.annotations
                        .iter()
                        .all(|a| !a.iscrowd && (a.area - a.bbox[2] * a.bbox[3]).abs() < 1e-6)
                );
            }
        }
    }

    // Split selection, byte determinism, and pretty formatting.
    let (oa, ob, op) = (t.join("det_a"), t.join("det_b"), t.join("pretty"));
    let det_opts = CocoExportOptions {
        splits: vec![Split::Test, Split::Train, Split::Train],
        images: CocoImageMode::Copy,
        pretty: false,
        description: Some("det".into()),
    };
    let (ra, rb) = (export_coco(&yolo, &oa, &det_opts).unwrap(), export_coco(&yolo, &ob, &det_opts).unwrap());
    assert_eq!((ra.splits, rb.splits), ([3, 0, 1], [3, 0, 1]));
    assert!(!oa.join("annotations/instances_val.json").exists());
    for sp in ["train", "test"] {
        let ja = std::fs::read(oa.join(format!("annotations/instances_{sp}.json"))).unwrap();
        assert!(
            ja == std::fs::read(ob.join(format!("annotations/instances_{sp}.json"))).unwrap()
                && !ja.contains(&b'\n')
        );
    }
    export_coco(
        &yolo,
        &op,
        &CocoExportOptions {
            splits: vec![Split::Val],
            images: CocoImageMode::Reference,
            pretty: true,
            description: Some("pretty desc".into()),
        },
    )
    .unwrap();
    let raw = std::fs::read_to_string(op.join("annotations/instances_val.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert!(
        raw.contains('\n')
            && v["info"]["description"] == "pretty desc"
            && v["images"].as_array().unwrap().len() == 1
    );

    // Invalid inputs rejected before writing.
    let mut ds_1 = open(&src).unwrap();
    ds_1.val = FileDataset::new(Split::Val, ds_1.classes.clone(), vec![]);
    let occ = t.join("occ");
    write(&occ.join("keep.txt"), "hi");
    assert!(export_coco(&ds_1, &occ, &CocoExportOptions::default()).is_err());
    let mut bad_cls = ds_1.clone();
    bad_cls.classes.clear();
    let ds_nan = with_train_box(&ds_1, vec![BBox::new(0, f32::NAN, 0.5, 0.5, 0.5)]);
    for (ds, tag, opts) in [
        (&ds_1, "no-val", CocoExportOptions { splits: vec![Split::Val], ..Default::default() }),
        (&bad_cls, "bad-cls", CocoExportOptions::default()),
        (&ds_nan, "bad-nan", CocoExportOptions::default()),
    ] {
        assert_err_uncreated(export_coco(ds, &t.join(tag), &opts), &t.join(tag));
    }

    // Reference mode decoy disambiguation & missing source error.
    let dsrc = t.join("work/pictures");
    write(&dsrc.join("data.yaml"), "train: .\nnames: [target]\n");
    write_png(&dsrc.join("a.png"), 16, 16, [220, 10, 10]);
    write(&dsrc.join("a.txt"), "0 0.5 0.5 0.5 0.5\n");
    let dout = t.join("work/exports/batch");
    write_png(&t.join("work/exports/pictures/a.png"), 16, 16, [10, 220, 10]);
    let dds = open(&dsrc).unwrap();
    let ref_opts = CocoExportOptions { images: CocoImageMode::Reference, ..Default::default() };
    export_coco(&dds, &dout, &ref_opts).unwrap();
    for target in [dout.clone(), dout.join("annotations/instances_train.json")] {
        assert_eq!(&open(&target).unwrap().train.get(0).unwrap().image.data[..3], &[220, 10, 10]);
    }
    assert_eq!(
        std::fs::canonicalize(
            open_coco_ground_truth(&dout, Split::Train).unwrap().images[0].path.as_ref().unwrap()
        )
        .unwrap(),
        std::fs::canonicalize(dsrc.join("a.png")).unwrap()
    );
    std::fs::remove_file(dsrc.join("a.png")).unwrap();
    assert!(export_coco(&dds, &t.join("work/exports/miss"), &ref_opts).is_err());

    // Link mode relative symlink target resolution (shared check for COCO + VOC).
    write_png(&t.join("blobs/real.png"), 16, 16, [10, 20, 230]);
    let ssrc = t.join("sym_yolo");
    write(&ssrc.join("data.yaml"), "train: images/train\nnames: [thing]\n");
    if try_symlink_file("../../../blobs/real.png", &ssrc.join("images/train/linked.png")) {
        write(&ssrc.join("labels/train/linked.txt"), "0 0.5 0.5 0.5 0.5\n");
        let sds = open(&ssrc).unwrap();
        let cl = t.join("coco-lnk");
        export_coco(&sds, &cl, &CocoExportOptions { images: CocoImageMode::Link, ..Default::default() })
            .unwrap();
        assert!(
            !std::fs::symlink_metadata(cl.join("images/train/linked.png")).unwrap().file_type().is_symlink()
        );
        assert_eq!(&open(&cl).unwrap().train.get(0).unwrap().image.data[..3], &[10, 20, 230]);
        let vl = t.join("voc-lnk");
        export_voc(&sds, &vl, &VocExportOptions { images: VocImageMode::Link, ..Default::default() })
            .unwrap();
        assert_eq!(&open(&vl).unwrap().train.get(0).unwrap().image.data[..3], &[10, 20, 230]);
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

    // Copy / Link / None + XML escaping + round-trip.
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
        assert_eq!(std::fs::read_to_string(r.trainval_file.as_ref().unwrap()).unwrap().lines().count(), 4);
        assert_no_tmp_files(&out.join("Annotations"));
        assert_no_tmp_files(&out.join("ImageSets/Main"));
        let raw_xml = std::fs::read_to_string(out.join("Annotations/a&b'c.xml")).unwrap();
        for needle in [
            "<folder>Custom &amp; &lt;Folder&gt;</folder>",
            "<filename>a&amp;b&apos;c.png</filename>",
            "<name>cat &amp; dog</name>",
            "<name>A&lt;B&gt;</name>",
        ] {
            assert!(raw_xml.contains(needle));
        }
        let p = parse_voc_xml(&raw_xml).unwrap();
        assert_eq!(
            (p.folder.as_deref(), p.filename.as_deref(), p.objects.len()),
            (Some("Custom & <Folder>"), Some("a&b'c.png"), 2)
        );
        if mode == VocImageMode::None {
            assert!(!out.join("JPEGImages").exists());
            continue;
        }
        assert_eq!(detect_format(&out, Format::Auto).unwrap(), Format::Voc);
        let back = open(&out).unwrap();
        assert!(
            back.report.issues.is_empty() && back.classes == yolo.classes && back.split_sizes() == [3, 1, 1]
        );
        for split in Split::ALL {
            for (o, b) in sorted_orig(split).iter().zip(back.split(split).entries()) {
                assert_eq!(o.size, b.size);
                assert_boxes_close(&o.boxes, &b.boxes, 1e-4);
            }
        }
    }

    // Zero-based coords, split filtering, determinism, no classes.txt.
    let (oa, ob) = (t.join("zb_a"), t.join("zb_b"));
    let zb_opts = VocExportOptions {
        splits: vec![Split::Test, Split::Train, Split::Train],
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
    for rel in
        ["ImageSets/Main/train.txt", "ImageSets/Main/test.txt", "Annotations/a&b'c.xml", "Annotations/t0.xml"]
    {
        assert_eq!(std::fs::read(oa.join(rel)).unwrap(), std::fs::read(ob.join(rel)).unwrap());
    }
    let back_zb = open_voc_with(
        &oa,
        &VocOptions { include_difficult: true, verify_images: true, coord_mode: VocCoordMode::ZeroBased },
    )
    .unwrap();
    assert!(
        back_zb.report.issues.is_empty() && back_zb.split_sizes() == [3, 0, 1] && back_zb.stats().boxes == 4
    );
    for split in [Split::Train, Split::Test] {
        for (o, b) in sorted_orig(split).iter().zip(back_zb.split(split).entries()) {
            let expected: Vec<BBox> = o
                .boxes
                .iter()
                .map(|bx| {
                    let cname = &yolo.classes[bx.class as usize];
                    let mapped = back_zb.classes.iter().position(|c| c == cname).unwrap() as u32;
                    BBox::new(mapped, bx.cx, bx.cy, bx.w, bx.h)
                })
                .collect();
            assert_boxes_close(&expected, &b.boxes, 1e-4);
        }
    }

    // Invalid inputs rejected before writing.
    let ds1 = open_yolo_ds(
        &t.join("y1"),
        "train: images/train\nnames: [only]\n",
        &[("train", "a.png", (16, 16), [50; 3], Some("0 0.5 0.5 0.5 0.5\n"))],
    );
    let occ = t.join("v-occ");
    write(&occ.join("keep.txt"), "x");
    assert!(export_voc(&ds1, &occ, &VocExportOptions::default()).is_err());
    let reject_voc = |ds: &folo_data::LoadedDataset, tag: &str, opts: &VocExportOptions| {
        assert_err_uncreated(export_voc(ds, &t.join(tag), opts), &t.join(tag));
    };
    reject_voc(&ds1, "v-no-val", &VocExportOptions { splits: vec![Split::Val], ..Default::default() });
    for bad in ["", " lead", "a\nb", "bad\x01c", "\u{feff}dog"] {
        let mut bd = ds1.clone();
        bd.classes = vec![bad.into()];
        reject_voc(&bd, "v-bad-cls", &VocExportOptions::default());
    }
    let mut dup = ds1.clone();
    dup.classes = vec!["car".into(), "car".into()];
    reject_voc(&dup, "v-dup", &VocExportOptions::default());
    for bf in ["", " pad", "a\nb", "bad\x07"] {
        reject_voc(&ds1, "v-bf", &VocExportOptions { folder: Some(bf.into()), ..Default::default() });
    }
    let mut oob = ds1.clone();
    oob.classes.clear();
    reject_voc(&oob, "v-oob", &VocExportOptions::default());
    reject_voc(
        &with_train_box(&ds1, vec![BBox::new(0, f32::NAN, 0.5, 0.5, 0.5)]),
        "v-nan",
        &VocExportOptions::default(),
    );

    // Long colliding stems + leading BOM filename.
    let lb = t.join("long_bom");
    let long_png = format!("{}.png", "a".repeat(120));
    write_yolo_ds(
        &lb,
        "train: images/train\nval: images/val\nnames: [car]\n",
        &[
            ("train", &long_png, (32, 32), [20, 40, 60], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "\u{feff}frame.png", (32, 32), [60, 40, 20], Some("0 0.5 0.5 0.25 0.25\n")),
            ("val", &long_png, (32, 32), [80, 90, 100], Some("0 0.5 0.5 0.5 0.5\n")),
        ],
    );
    let lb_out = t.join("voc-lb");
    export_voc(&open(&lb).unwrap(), &lb_out, &VocExportOptions::default()).unwrap();
    let tr_txt = std::fs::read_to_string(lb_out.join("ImageSets/Main/train.txt")).unwrap();
    assert!(!tr_txt.starts_with('\u{feff}') && tr_txt.lines().all(|l| l.len() <= 210));
    assert!(open(&lb_out).unwrap().report.issues.is_empty());

    // Perceptual dHash brightness / EXIF / VOC round-trip audit.
    let dy = t.join("dhash-y");
    let imgs = synth_images(8, 160, 2026, 4);
    let (sa, sb, sd) = (&imgs[0], &imgs[1], &imgs[3]);
    let a_png = encode(sa, ImageFormat::Png).unwrap();
    let a_br = encode(
        &Image {
            width: sa.width,
            height: sa.height,
            data: sa.data.iter().map(|&v| (v as f32 * 1.08 + 12.0).round().clamp(0.0, 255.0) as u8).collect(),
        },
        ImageFormat::Jpeg(82),
    )
    .unwrap();
    let b_png = encode(sb, ImageFormat::Png).unwrap();
    let b_exif = with_exif_orientation(&encode(&sb.oriented(3), ImageFormat::Jpeg(85)).unwrap(), 3, false);
    let d_png = encode(sd, ImageFormat::Png).unwrap();
    write_yolo_encoded(
        &dy,
        "train: images/train\nval: images/val\nnames: [obj]\n",
        &[
            ("train", "a.png", &a_png, None),
            ("train", "a_copy.png", &a_png, None),
            ("val", "a_bright.jpg", &a_br, None),
            ("train", "b.png", &b_png, None),
            ("val", "b_exif.jpg", &b_exif, None),
            ("val", "distinct.png", &d_png, None),
        ],
    );
    let ha = dhash_image(sa);
    assert_eq!((dhash_bytes(&a_png).unwrap(), dhash_file(&dy.join("images/train/a.png")).unwrap()), (ha, ha));
    assert!(hamming_distance(ha, dhash_bytes(&a_br).unwrap()) <= 6);
    assert!(hamming_distance(dhash_image(sb), dhash_bytes(&b_exif).unwrap()) <= 4);
    assert!(hamming_distance(ha, dhash_image(sd)) > 10);
    let dv = t.join("dhash-v");
    export_voc(&open(&dy).unwrap(), &dv, &VocExportOptions::default()).unwrap();
    let rep = open(&dv).unwrap().audit_with(&AuditOptions::perceptual(6));
    assert_eq!(
        (
            rep.duplicate_groups.len(),
            rep.duplicate_image_count(),
            rep.near_duplicate_groups.len(),
            rep.near_duplicate_leakage.len(),
            rep.near_duplicate_image_count()
        ),
        (1, 1, 2, 2, 3)
    );
}

/// Plain names are chosen before any file exists and created in parallel, others one by one against the folder: an
/// unusual name at the end of a split must not change what the images before it are called or hold.
#[test]
fn colliding_names_are_resolved_alike_in_parallel_and_one_by_one() {
    let t = TempDir::new("export-names");
    let names: Vec<String> = (0..40)
        .map(|i| match i % 5 {
            0 => format!("d{i:02}/frame_1.png"),
            1 => format!("d{i:02}/FRAME.png"),
            2 => format!("d{i:02}/{i}.png"),
            3 => format!("d{i:02}/frame_{}.png", i / 5),
            _ => format!("d{i:02}/frame.png"),
        })
        .collect();
    let open_with_last = |tag: &str, last: &str| {
        let labels: Vec<String> =
            (0..=names.len()).map(|i| format!("0 0.5 0.5 0.5 0.{}\n", i + 10)).collect();
        let items: Vec<_> = names
            .iter()
            .map(String::as_str)
            .chain([last])
            .zip(&labels)
            .enumerate()
            .map(|(i, (name, label))| ("train", name, (16, 16), [i as u8 * 5, 90, 7], Some(label.as_str())))
            .collect();
        open_yolo_ds(&t.join(tag), "train: images/train\nval: images/train\nnames: [a]\n", &items)
    };
    let sets = [open_with_last("plain", "z/last_one.png"), open_with_last("odd", "z/last öne.png")];
    // Every written file but those of the last image, with its content.
    let written = |export: &dyn Fn(&folo_data::LoadedDataset, &Path), tag: &str| {
        let [plain, odd] = [0, 1].map(|k| {
            let out = t.join(format!("{tag}-{k}"));
            export(&sets[k], &out);
            let mut files = Vec::new();
            for dir in ["images/train", "images/val", "JPEGImages", "Annotations"] {
                for e in std::fs::read_dir(out.join(dir)).into_iter().flatten().map(Result::unwrap) {
                    let name = e.file_name().into_string().unwrap();
                    // `annotations/*.json` holds the source folder.
                    if !name.starts_with("last") && !name.ends_with(".json") {
                        files.push((dir, name, std::fs::read(e.path()).unwrap()));
                    }
                }
            }
            files.sort();
            files
        });
        assert!(plain == odd, "{tag}");
        plain.len()
    };
    for images in [CocoImageMode::Copy, CocoImageMode::Link] {
        let opts = CocoExportOptions { images, ..Default::default() };
        let n = written(&|ds, out| drop(export_coco(ds, out, &opts).unwrap()), &format!("coco-{images:?}"));
        assert_eq!(n, 80);
    }
    for (images, want) in [(VocImageMode::Copy, 160), (VocImageMode::Link, 160), (VocImageMode::None, 80)] {
        let opts = VocExportOptions { images, ..Default::default() };
        let n = written(&|ds, out| drop(export_voc(ds, out, &opts).unwrap()), &format!("voc-{images:?}"));
        assert_eq!(n, want);
    }
    // The first missing image is the one reported.
    for missing in ["d32/32.png", "d11/FRAME.png"] {
        let image = t.join("plain/images/train").join(missing);
        std::fs::remove_file(&image).unwrap();
        for images in [CocoImageMode::Link, CocoImageMode::Reference] {
            let opts = CocoExportOptions { images, ..Default::default() };
            let out = t.join(format!("missing-{images:?}-{}", missing.len()));
            let err = export_coco(&sets[0], &out, &opts).unwrap_err().to_string();
            assert!(err.replace('\\', "/").contains(missing), "{images:?}: {err}");
        }
    }
}

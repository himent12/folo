//! Pascal VOC XML import, deterministic multi-label stratified splitting, and duplicate / split-leakage auditing.

mod common;

use common::{
    TempDir, assert_boxes_close, assert_ds, voc_xml, write, write_png, write_yolo_ds, write_yolo_item,
};
use folo_data::check::{CheckKind, CheckOptions, check};
use folo_data::convert::convert;
use folo_data::{
    DataError, Dataset, Format, IssueKind, OpenOptions, Split, SplitConfig, VocCoordMode, VocOptions,
    detect_format, open, open_splits, open_voc_with, open_with, parse_voc_xml, split_dataset,
    split_file_dataset, split_indices, write_split,
};

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn voc_classic_layout_with_imagesets_entities_difficult_one_based_and_roundtrip() {
    let t = TempDir::new("voc-classic");
    let r = t.path();
    for (n, w, h, rgb) in [
        ("000001.png", 100, 50, [200, 10, 10]),
        ("000002.png", 80, 40, [10, 200, 10]),
        ("000003.png", 60, 60, [10, 10, 200]),
        ("000004.png", 40, 40, [100, 100, 100]),
    ] {
        write_png(&r.join("JPEGImages").join(n), w, h, rgb);
    }
    write(
        &r.join("Annotations/000001.xml"),
        voc_xml(
            "000001.png",
            Some((100, 50)),
            &[
                ("cat &amp; kitten", [11.0, 6.0, 50.0, 25.0], false),
                ("dog", [1.0, 1.0, 100.0, 50.0], true),
                ("dog", [1.0, 1.0, 1.0, 1.0], false),
            ],
        ),
    );
    write(
        &r.join("Annotations/000002.xml"),
        "\u{feff}<!-- comment -->\n<annotation><filename>000002.png</filename>\
         <object><name><![CDATA[dog]]></name><difficult>0</difficult>\
         <bndbox><xmin>9.0</xmin><ymin>5.0</ymin><xmax>48.0</xmax><ymax>24.0</ymax></bndbox></object></annotation>\n",
    );
    write(&r.join("Annotations/000003.xml"), voc_xml("000003.png", Some((60, 60)), &[]));
    write(
        &r.join("Annotations/000004.xml"),
        voc_xml("000004.png", Some((40, 40)), &[("cat &amp; kitten", [5.0, 5.0, 20.0, 20.0], false)]),
    );
    for (set, body) in [
        ("train.txt", "000001 1\n000002 -1\n"),
        ("val.txt", "000003\n"),
        ("trainval.txt", "000001\n000002\n000003\n"),
        ("test.txt", "000004\n"),
    ] {
        write(&r.join("ImageSets/Main").join(set), body);
    }

    assert_eq!(detect_format(r, Format::Auto).unwrap(), Format::Voc);
    let ds = open(r).unwrap();
    assert_eq!(
        (ds.format, &ds.classes, ds.split_sizes()),
        (Format::Voc, &vec!["cat & kitten".into(), "dog".into()], [2, 1, 1])
    );
    assert!(ds.report.issues.is_empty(), "{:#?}", ds.report);

    let b0 = ds.train.boxes(0);
    assert_eq!(b0.len(), 3);
    assert!(
        b0[0].class == 0
            && approx(b0[0].cx, 0.3)
            && approx(b0[0].cy, 0.3)
            && approx(b0[0].w, 0.4)
            && approx(b0[0].h, 0.4)
    );
    assert!(
        b0[1].class == 1
            && approx(b0[1].cx, 0.5)
            && approx(b0[1].cy, 0.5)
            && approx(b0[1].w, 1.0)
            && approx(b0[1].h, 1.0)
    );
    assert!(b0[2].class == 1 && approx(b0[2].w, 0.01) && approx(b0[2].h, 0.02));
    assert_eq!(ds.train.image_size(1), Some((80, 40)));
    assert!(ds.val.boxes(0).is_empty());

    let zb = open_voc_with(
        r,
        &VocOptions { include_difficult: true, verify_images: true, coord_mode: VocCoordMode::ZeroBased },
    )
    .unwrap();
    assert_eq!(zb.train.boxes(0).len(), 2);
    assert!(approx(zb.train.boxes(0)[0].w, 0.39));

    let no_diff = open_voc_with(
        r,
        &VocOptions { include_difficult: false, verify_images: true, coord_mode: VocCoordMode::OneBased },
    )
    .unwrap();
    assert_eq!(
        (no_diff.classes, no_diff.train.boxes(0).len(), no_diff.train.boxes(0)[0].class),
        (ds.classes.clone(), 2, 0)
    );

    let val_only = open_splits(r, &OpenOptions::default(), &[Split::Val]).unwrap();
    assert_eq!((&val_only.classes, val_only.split_sizes()), (&ds.classes, [0, 1, 0]));

    for (sub, fmt) in [("as_yolo", Format::Yolo), ("as_coco", Format::Coco)] {
        let out = t.join(sub);
        convert(&ds, &out, fmt).unwrap();
        let back = open(&out).unwrap();
        assert_eq!((&back.classes, back.split_sizes()), (&ds.classes, ds.split_sizes()));
    }
    let from_yolo = open(t.join("as_yolo")).unwrap();
    let voc2_dir = t.join("as_voc2");
    let conv_voc = convert(&from_yolo, &voc2_dir, Format::Voc).unwrap();
    assert_eq!(
        (conv_voc.splits, detect_format(&voc2_dir, Format::Auto).unwrap()),
        (ds.split_sizes(), Format::Voc)
    );
    let raw_xml = std::fs::read_to_string(voc2_dir.join("Annotations/000001.xml")).unwrap();
    for needle in ["<xmin>1</xmin>", "<xmax>100</xmax>", "<xmax>1</xmax>"] {
        assert!(raw_xml.contains(needle), "{raw_xml}");
    }
    assert!(!raw_xml.contains(".0000"), "{raw_xml}");
    let from_voc2 = open(&voc2_dir).unwrap();
    assert_eq!((&from_voc2.classes, from_voc2.split_sizes()), (&ds.classes, ds.split_sizes()));
    for split in Split::ALL {
        let (a_ds, b_ds) = (ds.split(split), from_voc2.split(split));
        assert_eq!(a_ds.len(), b_ds.len(), "split {split}");
        for i in 0..a_ds.len() {
            assert_boxes_close(a_ds.boxes(i), b_ds.boxes(i), 1e-4);
        }
    }
}

#[test]
fn voc_convert_roundtrip_handles_spaces_dots_and_hash_filenames() {
    let t = TempDir::new("voc-tricky-names");
    let src = t.join("yolo");
    write_yolo_ds(
        &src,
        "train: images/train\nval: images/val\nnames: [zebra, apple]\n",
        &[
            ("train", "street scene.png", (40, 40), [10, 20, 30], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "frame.jpg.png", (40, 40), [40, 50, 60], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "#1.png", (40, 40), [70, 80, 90], Some("0 0.5 0.5 0.5 0.5\n")),
            ("val", "foo 1.png", (40, 40), [100, 110, 120], Some("0 0.5 0.5 0.5 0.5\n")),
            ("val", "street scene.png", (40, 40), [130, 140, 150], Some("0 0.5 0.5 0.5 0.5\n")),
        ],
    );
    let ds = open(&src).unwrap();
    assert_eq!(ds.split_sizes(), [3, 2, 0]);
    let voc_out = t.join("voc");
    let c = convert(&ds, &voc_out, Format::Voc).unwrap();
    assert_eq!((c.splits, c.boxes), ([3, 2, 0], 5));
    let back = open(&voc_out).unwrap();
    assert!(back.report.issues.is_empty(), "{:#?}", back.report);
    assert_ds(&back, &["zebra", "apple"], [3, 2, 0]);
    assert_eq!(back.stats().boxes, 5);
}

#[test]
fn voc_trainval_fallback_colocated_split_dirs_stem_only_and_unfinished_marker() {
    let t = TempDir::new("voc-layouts");
    let tv = t.join("trainval");
    write_png(&tv.join("JPEGImages/a.png"), 32, 32, [1, 2, 3]);
    write_png(&tv.join("JPEGImages/bg_only.png"), 32, 32, [4, 5, 6]);
    write(
        &tv.join("Annotations/a.xml"),
        voc_xml("a.png", Some((32, 32)), &[("bird", [2.0, 2.0, 16.0, 16.0], false)]),
    );
    write(&tv.join("ImageSets/Main/trainval.txt"), "a\nbg_only\nmissing_id\n");
    let ds = open(&tv).unwrap();
    assert_eq!(
        (ds.format, ds.split_sizes(), ds.report.count(IssueKind::MissingImage)),
        (Format::Voc, [2, 0, 0], 1)
    );
    assert!(ds.train.boxes(1).is_empty());

    let rf = t.join("roboflow");
    for (dir, stem, rgb, bx) in [
        ("train", "x", [10, 20, 30], [1.0, 1.0, 10.0, 10.0]),
        ("valid", "y", [40, 50, 60], [5.0, 5.0, 15.0, 15.0]),
    ] {
        write_png(&rf.join(format!("{dir}/{stem}.png")), 20, 20, rgb);
        write(
            &rf.join(format!("{dir}/{stem}.xml")),
            voc_xml(&format!("{stem}.png"), Some((20, 20)), &[("car", bx, false)]),
        );
    }
    assert_eq!((open(&rf).unwrap().format, open(&rf).unwrap().split_sizes()), (Format::Voc, [1, 1, 0]));

    let flat = t.join("flat");
    write_png(&flat.join("img.png"), 16, 16, [5; 3]);
    write(&flat.join("img.xml"), voc_xml("img", None, &[("cone", [2.0, 2.0, 10.0, 10.0], false)]));
    let ds = open(&flat).unwrap();
    assert_eq!((ds.format, ds.split_sizes()), (Format::Voc, [1, 0, 0]));
    let single = open(flat.join("img.xml")).unwrap();
    assert_eq!((single.format, single.split_sizes()), (Format::Voc, [1, 0, 0]));
    let err = open_with(flat.join("img.xml"), &OpenOptions { format: Format::Yolo, verify_images: true })
        .unwrap_err()
        .to_string();
    assert!(err.contains("is a Pascal VOC .xml file, not YOLO"), "{err}");

    let other = t.join("not-voc");
    write(&other.join("pom.xml"), "<project><modelVersion>4.0.0</modelVersion></project>");
    assert!(detect_format(&other, Format::Auto).is_err());

    let ym = t.join("yolo-meta");
    write_yolo_item(&ym, "train", "a.png", 16, 16, [1, 2, 3], Some("0 0.5 0.5 0.5 0.5\n"));
    write(&ym.join("Annotations/metadata.xml"), "<metadata><version>1</version></metadata>");
    assert_eq!(
        (detect_format(&ym, Format::Auto).unwrap(), detect_format(&ym, Format::Voc).unwrap()),
        (Format::Yolo, Format::Voc)
    );

    let mut bad_cls = ds.clone();
    bad_cls.classes = vec!["line1\nline2".into()];
    let bad_out = t.join("bad-classes");
    assert!(convert(&bad_cls, &bad_out, Format::Voc).is_err() && !bad_out.exists());

    write(&tv.join(folo_data::unfinished::MARKER), "wip");
    for p in [tv.clone(), tv.join("Annotations"), tv.join("Annotations/a.xml")] {
        assert!(matches!(detect_format(&p, Format::Auto), Err(DataError::Unfinished(_))));
        assert!(matches!(open(&p), Err(DataError::Unfinished(_))));
        assert!(matches!(open_voc_with(&p, &VocOptions::default()), Err(DataError::Unfinished(_))));
    }
}

#[test]
fn voc_rejects_path_traversal_and_drive_prefix_escape() {
    let t = TempDir::new("voc-traversal");
    write_png(&t.join("outside.png"), 16, 16, [255, 0, 0]);
    let r = t.join("ds");
    write_png(&r.join("JPEGImages/legit.png"), 16, 16, [0, 255, 0]);
    write(
        &r.join("Annotations/legit.xml"),
        voc_xml("legit.png", Some((16, 16)), &[("ok", [1.0, 1.0, 10.0, 10.0], false)]),
    );
    let obj = "<object><name>bad</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>";
    for (name, hdr) in [
        ("evil_rel.xml", "<folder>..</folder><filename>../outside.png</filename>"),
        ("evil_drive.xml", "<filename>C:outside.png</filename>"),
        ("evil_dot_drive.xml", "<folder>./C:</folder><filename>./C:outside.png</filename>"),
    ] {
        write(&r.join("Annotations").join(name), format!("<annotation>{hdr}{obj}</annotation>"));
    }
    write_png(&r.join("JPEGImages/sub/bg.png"), 16, 16, [12, 34, 56]);
    write_png(&r.join("JPEGImages/frame.jpg.png"), 24, 12, [77, 88, 99]);
    write_png(&r.join("JPEGImages/frame.jpg"), 16, 16, [11, 22, 33]);
    write(
        &r.join("ImageSets/Main/train.txt"),
        "legit\n../../outside\n../../legit.jpg\n/abs/outside\nC:outside\n./C:outside\nsub/C:outside\n\
         evil_rel\nevil_drive\nevil_dot_drive\nsub/bg.png\nframe.jpg\n",
    );
    let ds = open(&r).unwrap();
    assert_eq!(ds.train.len(), 3, "{:#?}", ds.train.entries());
    for (i, tail) in ["legit.png", "bg.png", "frame.jpg.png"].into_iter().enumerate() {
        assert!(ds.train.entries()[i].image.ends_with(tail));
    }
    assert!(ds.report.issues.iter().filter(|i| i.message.contains("unsafe image ID")).count() >= 5);
}

#[test]
fn voc_malformed_xml_errors_check_reconciliation_and_shared_file_leakage() {
    for (xml, needle) in [
        (
            "<annotation><object><name>a</name><bndbox><xmin>10</xmax></bndbox></object></annotation>",
            "mismatched",
        ),
        ("<root/>", "expected root element <annotation>"),
        (
            "<annotation><object><name>a</name><bndbox><xmin>20</xmin><ymin>0</ymin><xmax>10</xmax><ymax>5</ymax></bndbox></object></annotation>",
            "max < min",
        ),
        (
            "<annotation><object><name>a</name><difficult>maybe</difficult><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object></annotation>",
            "invalid <difficult>",
        ),
    ] {
        let err = parse_voc_xml(xml).unwrap_err();
        assert!(err.contains(needle), "{err}");
    }

    let t = TempDir::new("voc-check");
    let r = t.path();
    write_png(&r.join("JPEGImages/good.png"), 32, 32, [200, 0, 0]);
    write_png(&r.join("JPEGImages/mismatch.png"), 16, 16, [0, 200, 0]);
    write_png(&r.join("JPEGImages/bad.png"), 16, 16, [0, 0, 200]);
    write(
        &r.join("Annotations/good.xml"),
        voc_xml("good.png", Some((32, 32)), &[("cat", [2.0, 2.0, 12.0, 12.0], false)]),
    );
    write(
        &r.join("Annotations/mismatch.xml"),
        voc_xml("mismatch.png", Some((64, 64)), &[("cat", [25.0, 2.0, 40.0, 12.0], false)]),
    );
    write(&r.join("Annotations/bad.xml"), "<annotation><object><name>cat</object></annotation>");
    write(&r.join("ImageSets/Main/train.txt"), "good\nmismatch\nbad\n");
    write(&r.join("ImageSets/Main/val.txt"), "good\n");

    let ds = open(r).unwrap();
    assert_eq!(
        (ds.split_sizes(), ds.report.count(IssueKind::BrokenLabel), ds.report.count(IssueKind::Other)),
        ([2, 1, 0], 1, 1)
    );
    assert!(ds.train.boxes(1).is_empty());

    let rep = check(r, &CheckOptions::default()).unwrap();
    assert_eq!(rep.format, Format::Voc);
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::BrokenLabel));
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::Other
        && i.message.contains("XML says 64x64")
        && i.message.contains("16x16")));
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::ZeroSizeBox && i.file.ends_with("mismatch.xml")));
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::EmptyImage && i.file.ends_with("mismatch.png")));

    write_png(&r.join("JPEGImages/copy_of_good.png"), 32, 32, [200, 0, 0]);
    write(
        &r.join("Annotations/copy_of_good.xml"),
        voc_xml("copy_of_good.png", Some((32, 32)), &[("cat", [2.0, 2.0, 12.0, 12.0], false)]),
    );
    write(&r.join("ImageSets/Main/train.txt"), "copy_of_good\ngood\nmismatch\nbad\n");
    write(&r.join("ImageSets/Main/val.txt"), "good\n");
    let rep2 = check(r, &CheckOptions::default()).unwrap();
    let val_leak = rep2
        .issues
        .iter()
        .find(|i| i.kind == CheckKind::DuplicateImage && i.message.contains("split leakage"))
        .unwrap();
    let fix = val_leak.fix.as_deref().unwrap();
    assert!(fix.contains("from the val split list") && !fix.contains("remove this val copy"), "{fix}");

    let intra = TempDir::new("intra-same-file");
    write(&intra.join("data.yaml"), "train: train.txt\nnames: [a]\n");
    write_png(&intra.join("images/a.png"), 16, 16, [1, 2, 3]);
    write(&intra.join("labels/a.txt"), "0 0.5 0.5 0.4 0.4\n");
    write(&intra.join("train.txt"), "images/a.png\nimages/a.png\n");
    let intra_rep = check(intra.path(), &CheckOptions::default()).unwrap();
    let intra_dup = intra_rep.issues.iter().find(|i| i.kind == CheckKind::DuplicateImage).unwrap();
    assert!(intra_dup.fix.as_deref().unwrap().contains("from the train split list"));
}

#[test]
fn stratified_split_end_to_end_and_materialize_on_disk() {
    let t = TempDir::new("split-e2e");
    let src = t.join("src");
    write(&src.join("data.yaml"), "train: images/train\nnames: [common, medium, rare]\n");
    for i in 0..24u8 {
        let lbl = match i {
            0..14 => "0 0.5 0.5 0.4 0.4\n",
            14..20 => "0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n",
            20..22 => "0 0.2 0.2 0.2 0.2\n2 0.8 0.8 0.2 0.2\n",
            _ => "",
        };
        write_yolo_item(
            &src,
            "train",
            &format!("img_{i:02}.png"),
            16,
            16,
            [i * 10, i * 5, 255 - i * 8],
            Some(lbl),
        );
    }
    let ds = open(&src).unwrap();
    assert_eq!(ds.split_sizes(), [24, 0, 0]);
    let cfg = SplitConfig::train_val_test(0.75, 0.125, 0.125, 123);
    let split = ds.split_stratified(&cfg).unwrap();
    assert_eq!(split.split_sizes(), [18, 3, 3]);
    assert_eq!(split.split_sizes(), split_dataset(&ds, &cfg).unwrap().split_sizes());
    assert_eq!(split_indices(&ds.train, &cfg).unwrap(), split_indices(&ds.train, &cfg).unwrap());

    let has_c = |f: &folo_data::FileDataset, c: u32| {
        (0..f.len()).filter(|&i| f.boxes(i).iter().any(|b| b.class == c)).count()
    };
    let rare = [has_c(&split.train, 2), has_c(&split.val, 2), has_c(&split.test, 2)];
    assert!(rare.iter().sum::<usize>() == 2 && rare.iter().all(|&n| n <= 1), "{rare:?}");

    let (tr, va, te) = split_file_dataset(&ds.train, &SplitConfig::train_val(0.75, 0.25, 5)).unwrap();
    assert_eq!((tr.len(), va.len(), te.len()), (18, 6, 0));

    let out = t.join("materialized");
    assert_eq!(
        write_split(&ds, &out, Format::Yolo, &SplitConfig::train_val(0.75, 0.25, 9)).unwrap().splits,
        [18, 6, 0]
    );
    let reloaded = open(&out).unwrap();
    assert_eq!(reloaded.split_sizes(), [18, 6, 0]);
    let audit = reloaded.audit();
    assert!(audit.is_clean() && !audit.has_split_leakage() && audit.empty_classes.is_empty());
}

#[test]
fn audit_and_check_detect_duplicates_and_cross_split_leakage() {
    let t = TempDir::new("audit-leakage");
    let r = t.path();
    write_yolo_ds(
        r,
        "train: images/train\nval: images/val\ntest: images/test\nnames: [cat, dog, unused]\n",
        &[
            ("train", "t1.png", (16, 16), [10, 20, 30], Some("0 0.5 0.5 0.4 0.4\n")),
            ("train", "t1_copy.png", (16, 16), [10, 20, 30], Some("0 0.5 0.5 0.4 0.4\n")),
            ("train", "leaked.png", (16, 16), [200, 100, 50], Some("1 0.5 0.5 0.3 0.3\n")),
            ("val", "leaked_in_val.png", (16, 16), [200, 100, 50], Some("1 0.5 0.5 0.3 0.3\n")),
            ("test", "leaked_in_test.png", (16, 16), [200, 100, 50], Some("1 0.5 0.5 0.3 0.3\n")),
            ("val", "unique_val.png", (16, 16), [7, 8, 9], Some("0 0.5 0.5 0.2 0.2\n")),
        ],
    );

    let ds = open(r).unwrap();
    let audit = ds.audit();
    assert!(
        !audit.is_clean()
            && audit.has_duplicates()
            && audit.has_split_leakage()
            && audit.has_train_val_leakage()
    );
    assert_eq!(
        (audit.duplicate_groups.len(), audit.duplicate_image_count(), audit.split_leakage.len()),
        (2, 3, 1)
    );
    assert_eq!(audit.split_leakage[0].splits, vec![Split::Train, Split::Val, Split::Test]);
    assert_eq!((audit.split_leakage[0].images.len(), audit.empty_classes), (3, vec![2]));

    let rep = check(r, &CheckOptions::default()).unwrap();
    let dups: Vec<_> = rep.issues.iter().filter(|i| i.kind == CheckKind::DuplicateImage).collect();
    assert_eq!(dups.len(), 3, "{dups:#?}");
    assert!(dups.iter().any(|i| i.file.ends_with("t1_copy.png") && !i.message.contains("split leakage")));
    assert!(dups.iter().any(|i| i.file.ends_with("leaked_in_val.png")
        && i.message.contains("split leakage (val duplicates train)")));
    assert!(dups.iter().any(|i| i.file.ends_with("leaked_in_test.png")
        && i.message.contains("split leakage (test duplicates train)")));

    std::fs::remove_file(r.join("images/val/unique_val.png")).unwrap();
    let after = ds.audit();
    assert_eq!((after.unreadable.len(), after.unreadable[0].split), (1, Split::Val));
}

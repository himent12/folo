//! Pascal VOC XML import, deterministic multi-label stratified splitting, and duplicate / split-leakage auditing.

mod common;

use common::{
    TempDir, assert_box_approx, assert_ds, assert_err_contains, assert_err_uncreated,
    assert_splits_boxes_close, check_default, open_yolo_ds, voc_xml, write, write_png, write_voc_item,
    write_yolo_item,
};
use folo_data::check::CheckKind;
use folo_data::convert::convert;
use folo_data::{
    DataError, Dataset, Format, IssueKind, OpenOptions, Split, SplitConfig, VocCoordMode, VocOptions,
    detect_format, open, open_splits, open_voc_with, open_with, parse_voc_xml, split_dataset,
    split_file_dataset, split_indices, write_split,
};

#[test]
fn voc_classic_layouts_tricky_names_difficult_coords_and_roundtrip() {
    let t = TempDir::new("voc-classic");
    let r = t.path();
    write_voc_item(
        r,
        "000001",
        (100, 50),
        [200, 10, 10],
        &[
            ("cat &amp; kitten", [11.0, 6.0, 50.0, 25.0], false),
            ("dog", [1.0, 1.0, 100.0, 50.0], true),
            ("dog", [1.0, 1.0, 1.0, 1.0], false),
        ],
    );
    write_png(&r.join("JPEGImages/000002.png"), 80, 40, [10, 200, 10]);
    write(
        &r.join("Annotations/000002.xml"),
        "\u{feff}<!-- c -->\n<annotation><filename>000002.png</filename><object><name><![CDATA[dog]]></name><difficult>0</difficult><bndbox><xmin>9.0</xmin><ymin>5.0</ymin><xmax>48.0</xmax><ymax>24.0</ymax></bndbox></object></annotation>\n",
    );
    write_voc_item(r, "000003", (60, 60), [10, 10, 200], &[]);
    write_voc_item(r, "000004", (40, 40), [100; 3], &[("cat &amp; kitten", [5.0, 5.0, 20.0, 20.0], false)]);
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
    assert_ds(&ds, &["cat & kitten", "dog"], [2, 1, 1]);
    assert!(ds.report.issues.is_empty());
    assert_box_approx(ds.train.boxes(0)[0], 0, [0.3, 0.3, 0.4, 0.4], 1e-4);
    assert_box_approx(ds.train.boxes(0)[1], 1, [0.5, 0.5, 1.0, 1.0], 1e-4);
    assert_box_approx(ds.train.boxes(0)[2], 1, [0.005, 0.01, 0.01, 0.02], 1e-4);
    let zb =
        open_voc_with(r, &VocOptions { coord_mode: VocCoordMode::ZeroBased, ..Default::default() }).unwrap();
    assert!(zb.train.boxes(0).len() == 2 && (zb.train.boxes(0)[0].w - 0.39).abs() < 1e-4);
    assert_eq!(
        open_voc_with(r, &VocOptions { include_difficult: false, ..Default::default() })
            .unwrap()
            .train
            .boxes(0)
            .len(),
        2
    );
    assert_eq!(open_splits(r, &OpenOptions::default(), &[Split::Val]).unwrap().split_sizes(), [0, 1, 0]);

    for (sub, fmt) in [("as_yolo", Format::Yolo), ("as_coco", Format::Coco)] {
        convert(&ds, &t.join(sub), fmt).unwrap();
        assert_eq!(open(t.join(sub)).unwrap().split_sizes(), ds.split_sizes());
    }
    let voc2 = t.join("as_voc2");
    convert(&open(t.join("as_yolo")).unwrap(), &voc2, Format::Voc).unwrap();
    let raw_xml = std::fs::read_to_string(voc2.join("Annotations/000001.xml")).unwrap();
    assert!(
        raw_xml.contains("<xmin>1</xmin>")
            && raw_xml.contains("<xmax>100</xmax>")
            && !raw_xml.contains(".0000")
    );
    assert_splits_boxes_close(&ds, &open(&voc2).unwrap(), &Split::ALL, 1e-4);

    // Tricky filenames round-trip + trainval/roboflow/flat layouts + unfinished refusal.
    let tr = open_yolo_ds(
        &t.join("tr"),
        "train: images/train\nval: images/val\nnames: [zebra, apple]\n",
        &[
            ("train", "street scene.png", (40, 40), [10; 3], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "frame.jpg.png", (40, 40), [40; 3], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "#1.png", (40, 40), [70; 3], Some("0 0.5 0.5 0.5 0.5\n")),
            ("val", "street scene.png", (40, 40), [130; 3], Some("0 0.5 0.5 0.5 0.5\n")),
        ],
    );
    convert(&tr, &t.join("tr_voc"), Format::Voc).unwrap();
    assert_ds(&open(t.join("tr_voc")).unwrap(), &["zebra", "apple"], [3, 1, 0]);

    let tv = t.join("tv");
    write_voc_item(&tv, "a", (32, 32), [1; 3], &[("bird", [2.0, 2.0, 16.0, 16.0], false)]);
    write_png(&tv.join("JPEGImages/bg.png"), 32, 32, [4; 3]);
    write(&tv.join("ImageSets/Main/trainval.txt"), "a\nbg\nmissing_id\n");
    let tv_ds = open(&tv).unwrap();
    assert_eq!((tv_ds.split_sizes(), tv_ds.report.count(IssueKind::MissingImage)), ([2, 0, 0], 1));

    let rf = t.join("rf");
    for (dir, stem) in [("train", "x"), ("valid", "y")] {
        write_png(&rf.join(format!("{dir}/{stem}.png")), 20, 20, [10; 3]);
        write(
            &rf.join(format!("{dir}/{stem}.xml")),
            voc_xml(&format!("{stem}.png"), Some((20, 20)), &[("car", [1.0, 1.0, 10.0, 10.0], false)]),
        );
    }
    assert_eq!(open(&rf).unwrap().split_sizes(), [1, 1, 0]);
    assert_err_contains(
        open_with(rf.join("train/x.xml"), &OpenOptions { format: Format::Yolo, verify_images: true }),
        "is a Pascal VOC .xml file, not YOLO",
    );
    write(&t.join("not-voc/pom.xml"), "<project/>");
    assert!(detect_format(t.join("not-voc"), Format::Auto).is_err());

    let mut bad_cls = tv_ds;
    bad_cls.classes = vec!["line1\nline2".into()];
    assert_err_uncreated(convert(&bad_cls, &t.join("bad-cls"), Format::Voc), &t.join("bad-cls"));
    write(&tv.join(folo_data::unfinished::MARKER), "wip");
    assert!(
        matches!(open(&tv), Err(DataError::Unfinished(_)))
            && matches!(
                open_voc_with(tv.join("Annotations/a.xml"), &Default::default()),
                Err(DataError::Unfinished(_))
            )
    );
}

#[test]
fn voc_traversal_malformed_xml_check_and_shared_file_leakage() {
    let t = TempDir::new("voc-sec");
    write_png(&t.join("outside.png"), 16, 16, [255, 0, 0]);
    let r = t.join("ds");
    write_voc_item(&r, "legit", (16, 16), [0, 255, 0], &[("ok", [1.0, 1.0, 10.0, 10.0], false)]);
    let obj = "<object><name>bad</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>";
    for (name, hdr) in [
        ("evil_rel.xml", "<folder>..</folder><filename>../outside.png</filename>"),
        ("evil_drive.xml", "<filename>C:outside.png</filename>"),
    ] {
        write(&r.join("Annotations").join(name), format!("<annotation>{hdr}{obj}</annotation>"));
    }
    write_png(&r.join("JPEGImages/sub/bg.png"), 16, 16, [12, 34, 56]);
    write_png(&r.join("JPEGImages/frame.jpg.png"), 24, 12, [77, 88, 99]);
    write(
        &r.join("ImageSets/Main/train.txt"),
        "legit\n../../outside\n/abs/outside\nC:outside\nevil_rel\nevil_drive\nsub/bg.png\nframe.jpg\n",
    );
    let ds = open(&r).unwrap();
    assert_eq!(ds.train.len(), 3);
    assert!(ds.report.issues.iter().filter(|i| i.message.contains("unsafe image ID")).count() >= 3);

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
        assert_err_contains(parse_voc_xml(xml), needle);
    }

    let c = t.join("check");
    write_voc_item(&c, "good", (32, 32), [200, 0, 0], &[("cat", [2.0, 2.0, 12.0, 12.0], false)]);
    write_voc_item(&c, "copy_of_good", (32, 32), [200, 0, 0], &[("cat", [2.0, 2.0, 12.0, 12.0], false)]);
    write_png(&c.join("JPEGImages/mismatch.png"), 16, 16, [0, 200, 0]);
    write(
        &c.join("Annotations/mismatch.xml"),
        voc_xml("mismatch.png", Some((64, 64)), &[("cat", [25.0, 2.0, 40.0, 12.0], false)]),
    );
    write_png(&c.join("JPEGImages/bad.png"), 16, 16, [0, 0, 200]);
    write(&c.join("Annotations/bad.xml"), "<annotation><object><name>cat</object></annotation>");
    write(&c.join("ImageSets/Main/train.txt"), "copy_of_good\ngood\nmismatch\nbad\n");
    write(&c.join("ImageSets/Main/val.txt"), "good\n");
    let rep = check_default(&c);
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::BrokenLabel));
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::Other && i.message.contains("XML says 64x64")));
    assert!(rep.issues.iter().any(|i| i.kind == CheckKind::ZeroSizeBox));
    let leak = rep
        .issues
        .iter()
        .find(|i| i.kind == CheckKind::DuplicateImage && i.message.contains("split leakage"))
        .unwrap();
    assert!(leak.fix.as_deref().unwrap().contains("from the val split list"));
}

#[test]
fn stratified_split_and_audit_leakage() {
    let t = TempDir::new("split-audit");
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
    let cfg = SplitConfig::train_val_test(0.75, 0.125, 0.125, 123);
    let split = ds.split_stratified(&cfg).unwrap();
    assert_eq!(
        (split.split_sizes(), split_dataset(&ds, &cfg).unwrap().split_sizes()),
        ([18, 3, 3], [18, 3, 3])
    );
    assert_eq!(split_indices(&ds.train, &cfg).unwrap(), split_indices(&ds.train, &cfg).unwrap());
    let has_c = |f: &folo_data::FileDataset| {
        (0..f.len()).filter(|&i| f.boxes(i).iter().any(|b| b.class == 2)).count()
    };
    assert!([has_c(&split.train), has_c(&split.val), has_c(&split.test)].iter().all(|&n| n <= 1));
    assert_eq!(split_file_dataset(&ds.train, &SplitConfig::train_val(0.75, 0.25, 5)).unwrap().0.len(), 18);

    let out = t.join("mat");
    assert_eq!(
        write_split(&ds, &out, Format::Yolo, &SplitConfig::train_val(0.75, 0.25, 9)).unwrap().splits,
        [18, 6, 0]
    );
    assert!(open(&out).unwrap().audit().is_clean());

    // Audit & check duplicate/leakage detection.
    let ldir = t.join("leak");
    let lds = open_yolo_ds(
        &ldir,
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
    let audit = lds.audit();
    assert!(
        audit.has_duplicates()
            && audit.has_train_val_leakage()
            && audit.duplicate_groups.len() == 2
            && audit.split_leakage[0].splits == [Split::Train, Split::Val, Split::Test]
            && audit.empty_classes == [2]
    );
    assert_eq!(check_default(&ldir).issues.iter().filter(|i| i.kind == CheckKind::DuplicateImage).count(), 3);
    std::fs::remove_file(ldir.join("images/val/unique_val.png")).unwrap();
    assert_eq!(lds.audit().unreadable[0].split, Split::Val);
}

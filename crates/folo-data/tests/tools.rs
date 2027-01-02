//! `check` (dataset validation), `convert` (YOLO <-> COCO) and synthetic class names.

mod common;

use common::{
    TempDir, assert_err_contains, assert_splits_boxes_close, ccats, check_default, cimg, link_folder, write,
    write_coco, write_png, write_yolo_ds, write_yolo_item,
};
use folo_data::check::{CheckKind, CheckOptions, Severity, check};
use folo_data::convert::convert;
use folo_data::synthetic::{SyntheticConfig, shapes_for, write_yolo};
use folo_data::{Format, ImageFormat, Split, detect_format, open};
use serde_json::json;

fn kinds(report: &folo_data::check::CheckReport) -> Vec<(CheckKind, String, Option<usize>)> {
    report
        .issues
        .iter()
        .map(|i| (i.kind, i.file.file_name().unwrap().to_string_lossy().into_owned(), i.line))
        .collect()
}

fn coco_test_only(t: &TempDir, declared: (u32, u32)) -> std::path::PathBuf {
    let root = t.join("coco");
    write_png(&root.join("images/test/a.png"), 16, 16, [10, 200, 10]);
    write_coco(
        &root.join("annotations/instances_test.json"),
        json!([cimg(1, "a.png", declared.0, declared.1)]),
        json!([{"id": 1, "image_id": 1, "category_id": 3, "bbox": [2, 2, 8, 8], "iscrowd": 0}]),
        ccats(&[(3, "thing")]),
    );
    root
}

#[test]
fn check_problems_orphans_linked_folders_and_coco_size_mismatch() {
    let t = TempDir::new("check-all");
    let c1 = t.join("c1");
    write_yolo_ds(
        &c1,
        "train: images/train\nval: images/val\nnames: [a, b]\n",
        &[
            ("train", "ok.png", (16, 16), [200, 0, 0], Some("0 0.5 0.5 0.5 0.5\n")),
            ("train", "copy.png", (16, 16), [200, 0, 0], Some("1 0.5 0.5 0.5 0.5\n")),
            (
                "train",
                "lines.png",
                (16, 8),
                [0, 200, 0],
                Some(
                    "0 0.5 0.5 0.2 0.2\n7 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.2 0.2\n0 40 40 10 10\n0 0.5\n0 0.995 0.5 0.02 0.1\n",
                ),
            ),
            ("val", "empty.png", (8, 8), [0, 0, 200], None),
        ],
    );
    write(&c1.join("images/train/corrupt.jpg"), b"\xFF\xD8\xFF\xE0 bad");
    let rep = check_default(&c1);
    let got = kinds(&rep);
    let want = [
        (CheckKind::CorruptImage, "corrupt.jpg", None),
        (CheckKind::ClassOverflow, "lines.txt", Some(2)),
        (CheckKind::DuplicateLabel, "lines.txt", Some(3)),
        (CheckKind::OutOfRangeBox, "lines.txt", Some(4)),
        (CheckKind::BrokenLabel, "lines.txt", Some(5)),
        (CheckKind::ClippedBox, "lines.txt", Some(6)),
        (CheckKind::DuplicateImage, "ok.png", None),
        (CheckKind::EmptyImage, "empty.png", None),
    ];
    assert!(got.len() == want.len() && want.iter().all(|(k, f, l)| got.contains(&(*k, (*f).into(), *l))));
    assert!(
        !rep.is_clean()
            && rep.count(Severity::Info) == 1
            && rep.issues.iter().all(|i| i.fix.is_some() == (i.severity() != Severity::Info))
    );
    assert_eq!(serde_json::to_value(&rep.issues[0]).unwrap()["kind"], "corrupt_image");

    // Orphan labels & non-orphan layouts (curated/mixed/linked).
    let ds = t.join("orph");
    let box0 = "0 0.5 0.5 0.3 0.3\n";
    write(&ds.join("classes.txt"), "object\n");
    write_yolo_item(&ds, "train", "kept.png", 16, 16, [200, 0, 0], Some(box0));
    write(&ds.join("labels/train/missing-photo.txt"), "99 0.5 0.5 0.30 0.30\n");
    write(&ds.join("labels/train/classes.txt"), "object\n");
    write(&ds.join("labels/train.cache"), "x");
    write(&ds.join("images/train/raw.heic"), "x");
    write(&ds.join("labels/train/raw.txt"), box0);
    write_png(&ds.join("images/train/Upper.png"), 16, 16, [0, 200, 0]);
    write(&ds.join("labels/train/upper.txt"), box0);
    let orphs: Vec<_> = check_default(&ds)
        .issues
        .into_iter()
        .filter(|i| i.kind == CheckKind::MissingImage)
        .map(|i| i.file.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(orphs, ["missing-photo.txt"]);

    let mixed = t.join("mixed");
    write(&mixed.join("data.yaml"), "train: [images/train, labels/train]\nnames: [a]\n");
    write_png(&mixed.join("images/train/a.png"), 16, 16, [200, 0, 0]);
    write_png(&mixed.join("labels/train/b.png"), 16, 16, [0, 200, 0]);
    for s in ["a", "b"] {
        write(&mixed.join(format!("labels/train/{s}.txt")), box0);
    }
    assert!(check_default(&mixed).issues.iter().all(|i| i.kind != CheckKind::MissingImage));

    let lnk = t.join("lnk");
    for s in ["a", "b", "c"] {
        write(&lnk.join(format!("shared/{s}.txt")), box0);
    }
    write_png(&lnk.join("images/train/a.png"), 16, 16, [200, 0, 0]);
    write_png(&lnk.join("images/val/b.png"), 16, 16, [0, 200, 0]);
    write(&lnk.join("data.yaml"), "train: images/train\nval: images/val\nnames: [a]\n");
    std::fs::create_dir_all(lnk.join("labels")).unwrap();
    if link_folder(&lnk.join("labels/train"), &lnk.join("shared")).is_ok()
        && link_folder(&lnk.join("labels/val"), &lnk.join("shared")).is_ok()
    {
        assert_eq!(kinds(&check_default(&lnk)), [(CheckKind::MissingImage, "c.txt".into(), None)]);
    }

    // COCO declared vs actual size mismatch.
    let (t_bad, t_ok) = (TempDir::new("cs-bad"), TempDir::new("cs-ok"));
    let cbad = coco_test_only(&t_bad, (32, 16));
    for decode in [true, false] {
        let r = check(&cbad, &CheckOptions { decode, ..Default::default() }).unwrap();
        assert!(r.issues.iter().any(|i| i.kind == CheckKind::Other && i.message.contains("32x16")));
    }
    assert!(check_default(coco_test_only(&t_ok, (16, 16))).is_clean());
}

#[test]
fn synthetic_convert_roundtrip_shape_rules_and_edge_cases() {
    let t = TempDir::new("conv");
    let names = vec!["apple".into(), "Square".into(), "pear".into()];
    let classes = shapes_for(&names).unwrap();
    assert_eq!(
        (&classes, shapes_for(&["star", "x"]).unwrap()),
        (&vec!["circle".into(), "square".into(), "triangle".into()], vec!["star".into(), "circle".into()])
    );
    for bad in [&[][..], &["a", "a"], &["circle", "CIRCLE"], &["a", "b", "c", "d", "e", "f", "g", "h", "i"]] {
        assert!(shapes_for(bad).is_err());
    }
    assert!(
        folo_data::synthetic::SyntheticDataset::new(
            SyntheticConfig { names: vec!["one".into()], ..Default::default() },
            Split::Train
        )
        .is_err()
    );

    write_yolo(
        &SyntheticConfig {
            images: 12,
            imgsz: 64,
            seed: 3,
            classes,
            names: names.clone(),
            ..Default::default()
        },
        &t.join("yolo"),
        ImageFormat::Png,
    )
    .unwrap();
    assert!(check_default(t.join("yolo")).is_clean());
    let yolo = open(t.join("yolo")).unwrap();
    convert(&yolo, &t.join("coco"), Format::Coco).unwrap();
    assert_eq!(detect_format(t.join("coco"), Format::Auto).unwrap(), Format::Coco);
    let back = open(t.join("coco")).unwrap();
    convert(&back, &t.join("yolo2"), Format::Yolo).unwrap();
    assert_splits_boxes_close(&yolo, &open(t.join("yolo2")).unwrap(), &[Split::Train, Split::Val], 1e-4);
    assert!(convert(&yolo, &t.join("coco"), Format::Yolo).is_err());

    // Test-only refusal for YOLO, empty dataset refusal, extensionless image naming.
    let t_cto = TempDir::new("cto");
    let to = open(coco_test_only(&t_cto, (16, 16))).unwrap();
    assert_err_contains(convert(&to, &t.join("to_yolo"), Format::Yolo), "test images");
    assert!(
        !t.join("to_yolo").exists()
            && convert(&to, &t.join("to_coco"), Format::Coco).unwrap().splits == [0, 0, 1]
    );

    let emp = t.join("emp");
    write(&emp.join("data.yaml"), "train: images/train\nnames: [a]\n");
    write(&emp.join("images/train/bad.jpg"), b"bad");
    assert_err_contains(
        convert(&open(emp.join("data.yaml")).unwrap(), &t.join("emp_out"), Format::Coco),
        "no readable images",
    );

    let ext = t.join("ext");
    write_png(&ext.join("images/train/plain"), 16, 16, [10, 10, 200]);
    write(
        &ext.join("images/train/odd.bin"),
        folo_data::encode(&folo_data::Image::new(16, 16, [200, 10, 10]), ImageFormat::Jpeg(90)).unwrap(),
    );
    write_coco(
        &ext.join("annotations/instances_train.json"),
        json!([cimg(1, "plain", 16, 16), cimg(2, "odd.bin", 16, 16)]),
        json!([{"id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 2, 8, 8], "iscrowd": 0}]),
        ccats(&[(1, "thing")]),
    );
    convert(&open(&ext).unwrap(), &t.join("ext_y"), Format::Yolo).unwrap();
    assert!(
        t.join("ext_y/images/train/plain.png").is_file() && t.join("ext_y/images/train/odd.jpg").is_file()
    );
}

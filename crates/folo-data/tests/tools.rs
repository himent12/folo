//! `check` (dataset validation), `convert` (YOLO <-> COCO) and synthetic class names.

mod common;

use common::{TempDir, assert_boxes_close, write, write_json, write_png, write_yolo_item};
use folo_data::check::{CheckKind, CheckOptions, Severity, check};
use folo_data::convert::convert;
use folo_data::synthetic::{SyntheticConfig, shapes_for, write_yolo};
use folo_data::{Dataset, Format, ImageFormat, Split, detect_format, open};
use serde_json::json;

fn kinds(report: &folo_data::check::CheckReport) -> Vec<(CheckKind, String, Option<usize>)> {
    report
        .issues
        .iter()
        .map(|i| (i.kind, i.file.file_name().unwrap().to_string_lossy().into_owned(), i.line))
        .collect()
}

#[test]
fn check_finds_every_kind_of_problem() {
    let t = TempDir::new("check");
    write(&t.join("data.yaml"), "train: images/train\nval: images/val\nnames: [a, b]\n");
    write_yolo_item(t.path(), "train", "ok.png", 16, 16, [200, 0, 0], Some("0 0.5 0.5 0.5 0.5\n"));
    write_yolo_item(t.path(), "train", "copy.png", 16, 16, [200, 0, 0], Some("1 0.5 0.5 0.5 0.5\n"));
    write_yolo_item(
        t.path(),
        "train",
        "lines.png",
        16,
        8,
        [0, 200, 0],
        Some(
            "0 0.5 0.5 0.2 0.2\n7 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.2 0.2\n0 40 40 10 10\n0 0.5\n0 0.995 0.5 0.02 0.1\n",
        ),
    );
    write(&t.join("images/train/corrupt.jpg"), b"\xFF\xD8\xFF\xE0 definitely not a jpeg");
    write_yolo_item(t.path(), "val", "empty.png", 8, 8, [0, 0, 200], None);

    let report = check(t.path(), &CheckOptions::default()).unwrap();
    assert_eq!(
        (report.format, &report.classes, report.splits),
        (Format::Yolo, &vec!["a".into(), "b".into()], [4, 1, 0])
    );
    let got = kinds(&report);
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
    for (k, f, l) in want {
        assert!(got.contains(&(k, f.to_string(), l)), "missing ({k:?}, {f}, {l:?}) in {got:?}");
    }
    assert_eq!(got.len(), want.len(), "{got:?}");
    assert!(
        report
            .issues
            .iter()
            .find(|i| i.kind == CheckKind::DuplicateImage)
            .unwrap()
            .message
            .contains("copy.png")
    );
    assert!(!report.is_clean() && report.count(Severity::Info) == 1);
    assert!(report.issues.iter().all(|i| i.fix.is_some() == (i.severity() != Severity::Info)));
    assert_eq!(serde_json::to_value(&report.issues[0]).unwrap()["kind"], "corrupt_image");
}

#[test]
fn check_finds_label_files_whose_image_is_gone() {
    let t = TempDir::new("check-orphans");
    let ds = t.join("ds");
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
    std::fs::create_dir_all(ds.join("images/val")).unwrap();
    write(&ds.join("labels/val/gone.txt"), box0);

    let report = check(&ds, &CheckOptions::default()).unwrap();
    let orphans: Vec<_> = report.issues.iter().filter(|i| i.kind == CheckKind::MissingImage).collect();
    let names: Vec<_> = orphans.iter().map(|i| i.file.file_name().unwrap().to_string_lossy()).collect();
    assert_eq!(names, ["missing-photo.txt"], "{:?}", report.issues);
    assert!(orphans[0].message.contains("missing-photo in images/train"));
    assert_eq!(
        orphans[0].fix.as_deref(),
        Some(
            "delete the label file, or put its image back in images/train (and in the split's image list, if it has one)"
        )
    );
    assert!(!report.is_clean());

    let listed = t.join("listed");
    write(&listed.join("data.yaml"), "train: train.txt\nnames: [a]\n");
    write(&listed.join("train.txt"), "images/a.png\n");
    for stem in ["a", "b"] {
        write_png(&listed.join(format!("images/{stem}.png")), 16, 16, [0, 0, 200]);
        write(&listed.join(format!("labels/{stem}.txt")), box0);
    }
    assert!(check(&listed, &CheckOptions::default()).unwrap().is_clean());
    write(&listed.join("labels/c.txt"), box0);
    assert_eq!(
        kinds(&check(&listed, &CheckOptions::default()).unwrap()),
        [(CheckKind::MissingImage, "c.txt".into(), None)]
    );
}

#[test]
fn check_never_calls_a_label_training_reads_an_orphan() {
    let t = TempDir::new("check-orphans-clean");
    let box0 = "0 0.5 0.5 0.3 0.3\n";
    let orphans = |ds: &std::path::Path| {
        check(ds, &CheckOptions::default())
            .unwrap()
            .issues
            .into_iter()
            .filter(|i| i.kind == CheckKind::MissingImage)
            .collect::<Vec<_>>()
    };

    let curated = t.join("curated");
    write(&curated.join("data.yaml"), "train: curated/images\nnames: [a]\n");
    write_png(&curated.join("curated/images/a.png"), 16, 16, [200, 0, 0]);
    write(&curated.join("curated/labels/a.txt"), box0);
    std::fs::create_dir_all(curated.join("images/train")).unwrap();
    write(&curated.join("labels/train/old.txt"), box0);
    assert_eq!(orphans(&curated), []);

    let mixed = t.join("mixed");
    write(&mixed.join("data.yaml"), "train: [images/train, labels/train]\nnames: [a]\n");
    write_png(&mixed.join("images/train/a.png"), 16, 16, [200, 0, 0]);
    write_png(&mixed.join("labels/train/b.png"), 16, 16, [0, 200, 0]);
    for stem in ["a", "b"] {
        write(&mixed.join(format!("labels/train/{stem}.txt")), box0);
    }
    assert_eq!(orphans(&mixed), []);

    let beside = t.join("beside");
    write(&beside.join("data.yaml"), "train: [images/train, labels/train/c.png]\nnames: [a]\n");
    write_png(&beside.join("images/train/a.png"), 16, 16, [200, 0, 0]);
    for stem in ["a", "b", "c"] {
        write(&beside.join(format!("labels/train/{stem}.txt")), box0);
    }
    write_png(&beside.join("labels/train/b.png"), 16, 16, [0, 200, 0]);
    write_png(&beside.join("labels/train/c.png"), 16, 16, [0, 0, 200]);
    assert_eq!(orphans(&beside), []);

    let gone = t.join("gone");
    write(&gone.join("data.yaml"), "train: train.txt\nval: images/val\nnames: [a]\n");
    write(&gone.join("train.txt"), "images/empty/gone.png\n");
    std::fs::create_dir_all(gone.join("images/empty")).unwrap();
    write(&gone.join("labels/empty/other.txt"), box0);
    write_png(&gone.join("images/val/v.png"), 16, 16, [200, 0, 0]);
    let issues = orphans(&gone);
    assert!(
        issues.iter().all(|i| !i.file.ends_with("other.txt"))
            && issues.iter().any(|i| i.file.ends_with("gone.png"))
    );
}

#[cfg(windows)]
fn link_folder(link: &std::path::Path, target: &std::path::Path) -> Result<(), String> {
    let o = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .args([link, target].map(|p| p.to_string_lossy().replace('/', "\\")))
        .output()
        .map_err(|e| e.to_string())?;
    o.status.success().then_some(()).ok_or_else(|| {
        format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
            .trim()
            .to_string()
    })
}

#[cfg(unix)]
fn link_folder(link: &std::path::Path, target: &std::path::Path) -> Result<(), String> {
    std::os::unix::fs::symlink(target, link).map_err(|e| e.to_string())
}

#[test]
fn check_treats_linked_label_folders_as_one() {
    let t = TempDir::new("check-orphans-linked");
    let ds = t.join("ds");
    for stem in ["a", "b", "c"] {
        write(&ds.join(format!("shared/{stem}.txt")), "0 0.5 0.5 0.3 0.3\n");
    }
    write_png(&ds.join("images/train/a.png"), 16, 16, [200, 0, 0]);
    write_png(&ds.join("images/val/b.png"), 16, 16, [0, 200, 0]);
    write(&ds.join("data.yaml"), "train: images/train\nval: images/val\nnames: [a]\n");
    std::fs::create_dir_all(ds.join("labels")).unwrap();
    for split in ["train", "val"] {
        if link_folder(&ds.join("labels").join(split), &ds.join("shared")).is_err() {
            return;
        }
    }
    assert_eq!(
        kinds(&check(&ds, &CheckOptions::default()).unwrap()),
        [(CheckKind::MissingImage, "c.txt".into(), None)]
    );

    let out = t.join("linked-out");
    for stem in ["a", "b"] {
        write(&t.join(format!("archive/labels/train/{stem}.txt")), "0 0.5 0.5 0.3 0.3\n");
    }
    write_png(&out.join("images/train/a.png"), 16, 16, [200, 0, 0]);
    std::fs::create_dir_all(out.join("labels")).unwrap();
    if link_folder(&out.join("labels/train"), &t.join("archive/labels/train")).is_err() {
        return;
    }
    assert!(
        check(&out, &CheckOptions::default())
            .unwrap()
            .issues
            .iter()
            .all(|i| i.kind != CheckKind::MissingImage)
    );
}

#[test]
fn synthetic_datasets_check_clean_and_convert_round_trip() {
    let t = TempDir::new("convert");
    let names = vec!["apple".into(), "Square".into(), "pear".into()];
    let classes = shapes_for(&names).unwrap();
    assert_eq!(classes, vec!["circle", "square", "triangle"]);
    let cfg = SyntheticConfig {
        images: 12,
        imgsz: 64,
        seed: 3,
        classes,
        names: names.clone(),
        ..Default::default()
    };
    write_yolo(&cfg, &t.join("yolo"), ImageFormat::Png).unwrap();
    let report = check(t.join("yolo"), &CheckOptions::default()).unwrap();
    assert!(report.is_clean() && report.images() == 12);

    let yolo = open(t.join("yolo")).unwrap();
    assert_eq!(yolo.classes, names);
    let coco = convert(&yolo, &t.join("coco"), Format::Coco).unwrap();
    assert_eq!(
        (coco.splits, detect_format(t.join("coco"), Format::Auto).unwrap()),
        ([yolo.train.len(), yolo.val.len(), 0], Format::Coco)
    );
    let back = open(t.join("coco")).unwrap();
    assert!(back.classes == names && back.report.issues.is_empty());
    let yolo2 = convert(&back, &t.join("yolo2"), Format::Yolo).unwrap();
    assert_eq!(yolo2.boxes, coco.boxes);
    let again = open(t.join("yolo2")).unwrap();
    for split in [Split::Train, Split::Val] {
        let (a, b) = (yolo.split(split), again.split(split));
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() {
            assert_boxes_close(a.boxes(i), b.boxes(i), 1e-4);
        }
    }
    assert!(convert(&yolo, &t.join("coco"), Format::Yolo).is_err());
}

#[test]
fn shape_assignment_rules() {
    assert_eq!(shapes_for(&["star", "x"]).unwrap(), vec!["star", "circle"]);
    for bad in
        [&[][..], &["a", "a"], &["circle", "CIRCLE"], &["a", "b", "c", "d", "e", "f", "g", "h", "i"], &[" "]]
    {
        assert!(shapes_for(bad).is_err(), "{bad:?}");
    }
    let cfg = SyntheticConfig { names: vec!["one".into()], ..Default::default() };
    assert!(folo_data::synthetic::SyntheticDataset::new(cfg, Split::Train).is_err());
}

fn coco_test_only(t: &TempDir, declared: (u32, u32)) -> std::path::PathBuf {
    let root = t.join("coco");
    write_png(&root.join("images/test/a.png"), 16, 16, [10, 200, 10]);
    write_json(
        &root.join("annotations/instances_test.json"),
        &json!({
            "images": [{ "id": 1, "file_name": "a.png", "width": declared.0, "height": declared.1 }],
            "annotations": [{ "id": 1, "image_id": 1, "category_id": 3, "bbox": [2, 2, 8, 8], "iscrowd": 0 }],
            "categories": [{ "id": 3, "name": "thing" }],
        }),
    );
    root
}

#[test]
fn check_reports_coco_size_mismatches() {
    let t = TempDir::new("coco-size");
    let root = coco_test_only(&t, (32, 16));
    for decode in [true, false] {
        let report = check(&root, &CheckOptions { decode, ..Default::default() }).unwrap();
        let other: Vec<_> = report.issues.iter().filter(|i| i.kind == CheckKind::Other).collect();
        assert_eq!((report.format, other.len()), (Format::Coco, 1));
        assert!(
            other[0].message.contains("32x16") && other[0].message.contains("16x16") && !report.is_clean()
        );
    }
    let t = TempDir::new("coco-size-ok");
    assert!(check(coco_test_only(&t, (16, 16)), &CheckOptions::default()).unwrap().is_clean());
}

#[test]
fn convert_refuses_outputs_it_cannot_read_back() {
    let t = TempDir::new("convert-test-only");
    let ds = open(coco_test_only(&t, (16, 16))).unwrap();
    assert_eq!(ds.split_sizes(), [0, 0, 1]);
    let err = convert(&ds, &t.join("yolo"), Format::Yolo).unwrap_err();
    assert!(err.to_string().contains("test images") && !t.join("yolo").exists());
    assert_eq!(convert(&ds, &t.join("coco2"), Format::Coco).unwrap().splits, [0, 0, 1]);
    let back = open(t.join("coco2")).unwrap();
    assert_eq!((back.split_sizes(), back.classes), ([0, 0, 1], vec!["thing".into()]));

    let t = TempDir::new("convert-empty");
    write(&t.join("data.yaml"), "train: images/train\nnames: [a]\n");
    write(&t.join("images/train/bad.jpg"), b"not an image");
    let ds = open(t.join("data.yaml")).unwrap();
    assert_eq!(ds.split_sizes(), [0, 0, 0]);
    assert!(
        convert(&ds, &t.join("out"), Format::Coco).unwrap_err().to_string().contains("no readable images")
    );
    assert!(!t.join("out").exists());
}

#[test]
fn convert_gives_extensionless_images_a_readable_extension() {
    let t = TempDir::new("convert-ext");
    let root = t.join("coco");
    write_png(&root.join("images/train/plain"), 16, 16, [10, 10, 200]);
    write(
        &root.join("images/train/odd.bin"),
        folo_data::encode(&folo_data::Image::new(16, 16, [200, 10, 10]), ImageFormat::Jpeg(90)).unwrap(),
    );
    write_json(
        &root.join("annotations/instances_train.json"),
        &json!({
            "images": [
                { "id": 1, "file_name": "plain", "width": 16, "height": 16 },
                { "id": 2, "file_name": "odd.bin", "width": 16, "height": 16 },
            ],
            "annotations": [{ "id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 2, 8, 8], "iscrowd": 0 }],
            "categories": [{ "id": 1, "name": "thing" }],
        }),
    );
    let ds = open(&root).unwrap();
    assert_eq!(ds.split_sizes(), [2, 0, 0]);
    convert(&ds, &t.join("yolo"), Format::Yolo).unwrap();
    assert!(t.join("yolo/images/train/plain.png").is_file() && t.join("yolo/images/train/odd.jpg").is_file());
    let back = open(t.join("yolo")).unwrap();
    assert_eq!((back.split_sizes(), back.stats().boxes), ([2, 0, 0], 1));
}

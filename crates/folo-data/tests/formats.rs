//! YOLO and COCO parsing, auto-detection, robustness and EXIF orientation. Fixtures are written by the tests.

mod common;

use common::*;
use folo_data::{
    BBox, Dataset, Format, Image, ImageFormat, IssueKind, OpenOptions, Split, encode, jpeg_exif_orientation,
    open, open_splits, open_with, probe_size, read_image,
};
use serde_json::json;

#[test]
fn yolo_yaml_lists_segments_broken_files_bom_and_empty_splits() {
    let t = TempDir::new("yolo");
    let r = t.path();
    write_yolo_ds(
        r,
        "path: .\ntrain: images/train\nval: val.txt\ntest:\nnames: ['cat', 'dog', \"bird\"]\n",
        &[
            ("train", "a.png", (40, 20), [10; 3], Some("0 0.5 0.5 0.5 0.5\n1 0.25 0.5 0.4 0.5\n")),
            ("train", "b.png", (30, 30), [10; 3], Some("2 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6\n")),
            ("train", "c.png", (30, 30), [10; 3], None),
            ("train", "d.png", (30, 30), [10; 3], Some("0 0.5 0.5 0.2 zz\n")),
            ("train", "e.png", (30, 30), [10; 3], Some("5 0.5 0.5 0.2 0.2\n")),
            ("val", "v1.png", (16, 16), [0; 3], Some("1 0.5 0.5 1 1\n1 0.5 0.5 1 1\n")),
            ("val", "v2.png", (16, 16), [0; 3], None),
        ],
    );
    write(&r.join("images/train/f.jpg"), b"\xFF\xD8 bad");
    write(&r.join("labels/train/f.txt"), "0 0.5 0.5 0.2 0.2\n");
    write(&r.join("val.txt"), "./images/val/v1.png\nimages/val/v2.png\nimages/val/missing.png\n");

    let ds = open(r).unwrap();
    assert_eq!(ds.format, Format::Yolo);
    assert_ds(&ds, &["cat", "dog", "bird"], [3, 2, 0]);
    let rep = &ds.report;
    assert_eq!(
        (
            rep.broken_labels(),
            rep.count(IssueKind::CorruptImage),
            rep.count(IssueKind::MissingImage),
            rep.count(IssueKind::LabelWarning)
        ),
        (2, 1, 1, 1)
    );
    assert_eq!(ds.train.boxes(0), &[BBox::new(0, 0.5, 0.5, 0.5, 0.5), BBox::new(1, 0.25, 0.5, 0.4, 0.5)]);
    assert_box_approx(ds.train.boxes(1)[0], 2, [0.3, 0.4, 0.4, 0.4], 1e-5);
    assert!(
        ds.train.boxes(2).is_empty()
            && ds.train.image_size(0) == Some((40, 20))
            && ds.val.boxes(0).len() == 1
    );
    let stats = ds.stats();
    assert_eq!(
        (stats.boxes, stats.empty_images, stats.broken_labels, &stats.class_counts),
        (4, 2, 2, &vec![1, 2, 1])
    );

    // Roboflow map names, verify_images=false, nc mismatch, classes.txt, wrong format & BOM.
    let rf = t.join("rf");
    write(
        &rf.join("Shapes.YAML"),
        "train: ../train/images\nval: ../valid/images\nnc: 3\nnames:\n  0: a\n  2: c\n  1: b\n",
    );
    write_png(&t.join("train/images/x.png"), 10, 10, [1, 2, 3]);
    write(&t.join("train/labels/x.txt"), "2 0.5 0.5 0.5 0.5\n");
    write_png(&t.join("valid/images/y.png"), 10, 10, [1, 2, 3]);
    assert_ds(&open(rf.join("Shapes.YAML")).unwrap(), &["a", "b", "c"], [1, 1, 0]);
    let nv = open_with(&rf, &OpenOptions { verify_images: false, ..Default::default() }).unwrap();
    assert_eq!((nv.train.image_size(0), nv.train.boxes(0).len()), (None, 1));
    write(&rf.join("Shapes.YAML"), "train: ../train/images\nnc: 2\nnames: [a, b, c]\n");
    assert!(open(&rf).is_err());

    let yd = t.join("yolo-dir");
    write_yolo_ds(
        &yd,
        "",
        &[
            ("train", "1.png", (8, 8), [0; 3], Some("1000000000 0.5 0.5 0.2 0.2\n")),
            ("train", "2.png", (8, 8), [0; 3], Some("3 0.5 0.5 0.5 0.5\n")),
            ("val", "3.png", (8, 8), [0; 3], None),
        ],
    );
    assert_eq!((open(&yd).unwrap().classes.len(), open(&yd).unwrap().report.broken_labels()), (4, 1));
    write(&yd.join("classes.txt"), "\u{feff}w\r\nx\r\ny\r\nz\r\nextra\r\n");
    assert_eq!(open(&yd).unwrap().classes.len(), 5);
    assert!(open_with(&yd, &OpenOptions { format: Format::Coco, ..Default::default() }).is_err());
    write(&yd.join("data.yaml"), "train: images/train\nnc: 4000000000\n");
    assert!(open(&yd).is_err() && open(t.join("empty_dir")).is_err());

    const BOM: &str = "\u{feff}";
    let bom = t.join("bom");
    write_yolo_ds(
        &bom,
        &format!(
            "{BOM}path: \"\"\ntrain: [images/train, \"\"]\nval: val.txt\ntest: \"\"\nnames: ['cat', 'dog']\n"
        ),
        &[
            ("train", "a.png", (20, 20), [10; 3], Some(&format!("{BOM}1 0.5 0.5 0.5 0.5\r\n"))),
            ("val", "v.png", (20, 20), [10; 3], None),
        ],
    );
    write(&bom.join("val.txt"), format!("{BOM}images/val/v.png\r\n"));
    let bds = open(&bom).unwrap();
    assert_eq!(
        (bds.report.broken_labels(), bds.split_sizes(), bds.train.boxes(0)),
        (0, [1, 1, 0], &[BBox::new(1, 0.5, 0.5, 0.5, 0.5)][..])
    );
    assert!(check_default(&bom).issues.iter().all(|i| i.kind != folo_data::check::CheckKind::BrokenLabel));
    write(
        &bom.join("data.yaml"),
        "train: images/train\nval: missing_split\ntest: [\"\", \"   \"]\nnames: [cat, dog]\n",
    );
    let bds2 = open(&bom).unwrap();
    assert!(
        bds2.split_sizes() == [1, 0, 0]
            && bds2
                .report
                .issues
                .iter()
                .any(|i| i.kind == IssueKind::Other && i.message.contains("missing_split"))
    );
}

#[test]
fn label_layouts_beside_mirrored_and_linked() {
    let t = TempDir::new("labels-layouts");
    let line = "0 0.5 0.5 0.2 0.2\n";
    let beside = t.join("images/birds");
    write_png(&beside.join("train/a.png"), 8, 8, [0; 3]);
    write(&beside.join("train/a.txt"), line);
    write(&beside.join("data.yaml"), "train: train\nnames: [bird]\n");
    let ds = open(&beside).unwrap();
    assert_eq!(
        (ds.train.boxes(0).len(), ds.train.entries()[0].label.as_deref()),
        (1, Some(beside.join("train/a.txt").as_path()))
    );
    assert!(ds.sources.contains(&t.join("labels/birds")));
    assert_check_clean(&beside);

    for (dir, img, lbl, yaml, content, open_rel) in [
        (
            "images/standard",
            "images/train/a.png",
            "labels/train/a.txt",
            "data.yaml",
            "train: images/train\nnames: [x]\n",
            ".",
        ),
        (
            "rooted",
            "images/train/a.png",
            "labels/train/a.txt",
            "data.yaml",
            "path: images\ntrain: train\nnames: [x]\n",
            ".",
        ),
        (
            "mirrored",
            "images/set/train/a.png",
            "labels/set/train/a.txt",
            "images/set/data.yaml",
            "train: train\nnames: [x]\n",
            "images/set",
        ),
    ] {
        let base = t.join(dir);
        write_png(&base.join(img), 8, 8, [0; 3]);
        write(&base.join(lbl), line);
        write(&base.join(yaml), content);
        assert_eq!(open(base.join(open_rel)).unwrap().train.boxes(0).len(), 1, "{dir}");
    }
    let mirrored = t.join("mirrored/images/set");
    write_png(&mirrored.join("train/b.png"), 8, 8, [0; 3]);
    write(&mirrored.join("train/b.txt"), line);
    let mds = open(&mirrored).unwrap();
    assert_eq!((mds.train.boxes(0).len(), mds.train.boxes(1).len()), (1, 0));

    #[cfg(unix)]
    {
        let rel = t.join("releases/v7");
        write_png(&rel.join("images/birds/train/a.png"), 8, 8, [0; 3]);
        write(&rel.join("labels/birds/train/a.txt"), line);
        write(&rel.join("meta/data.yaml"), "path: ../images/birds\ntrain: train\nnames: [bird]\n");
        std::fs::create_dir_all(t.join("work")).unwrap();
        std::os::unix::fs::symlink(rel.join("meta"), t.join("work/current")).unwrap();
        assert_eq!(open(t.join("work/current/data.yaml")).unwrap().train.boxes(0).len(), 1);
    }
}

#[test]
fn coco_parsing_remap_splits_float_ids_crowd_duplicates_and_ground_truth() {
    let t = TempDir::new("coco-all");
    let r = t.join("main");
    write_png(&r.join("images/train2017/1.png"), 100, 50, [5; 3]);
    for i in 2..=5 {
        write_png(&r.join(format!("images/train2017/{i}.png")), 64, 64, [5; 3]);
    }
    write_png(&r.join("images/val2017/9.png"), 20, 20, [5; 3]);
    let cats = ccats(&[(7, "dog"), (1, "cat"), (3, "bird")]);
    write_coco(
        &r.join("annotations/instances_train2017.json"),
        json!([cimg(1, "1.png", 100, 50), cimg(2, "2.png", 64, 64), cimg(3, "3.png", 64, 64), {"id": 4, "file_name": "4.png"}, cimg(5, "5.png", 64, 64)]),
        json!([
            {"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 5, 20, 10], "iscrowd": 0},
            cann(1, 1, [90.0, 40.0, 30.0, 30.0]),
            {"id": 3, "image_id": 1, "category_id": 3, "bbox": [0, 0, 100, 50], "iscrowd": 1},
            {"id": 4, "image_id": 2, "category_id": 3, "bbox": [1, 2, 3]},
            cann(3, 99, [1.0, 2.0, 3.0, 4.0]),
            cann(4, 3, [0.0, 0.0, 32.0, 16.0]),
            {"id": 7, "image_id": 5, "category_id": 3, "bbox": [10, null, 20, 30, 40]}
        ]),
        cats.clone(),
    );
    write_coco(
        &r.join("annotations/instances_val2017.json"),
        json!([cimg("a", "9.png", 20, 20)]),
        json!([cann("a", 7, [0.0, 0.0, 10.0, 10.0])]),
        cats,
    );
    let ds = open(&r).unwrap();
    assert_eq!((ds.format, ds.report.broken_labels()), (Format::Coco, 3));
    assert_ds(&ds, &["cat", "bird", "dog"], [2, 1, 0]);
    assert_box_approx(ds.train.boxes(0)[0], 2, [0.2, 0.2, 0.2, 0.2], 1e-5);
    assert_box_approx(ds.train.boxes(0)[1], 0, [0.95, 0.9, 0.1, 0.2], 1e-5);
    assert_eq!(
        (ds.train.image_size(1), ds.train.boxes(1)[0], ds.val.boxes(0)[0].class),
        (Some((64, 64)), BBox::new(1, 0.25, 0.125, 0.5, 0.25), 2)
    );

    use Split::{Test, Train, Val};
    for (i, (path, split)) in [
        ("annotations/instances_trainval35k.json", Train),
        ("annotations/instances_minival2014.json", Val),
        ("annotations/image_info_test-dev2017.json", Test),
        ("valves/annotations.json", Train),
    ]
    .into_iter()
    .enumerate()
    {
        let jp = t.join(format!("sp/{i}")).join(path);
        write_png(&jp.with_file_name("a.png"), 8, 8, [0; 3]);
        write_coco(
            &jp,
            json!([cimg(1, "a.png", 8, 8)]),
            json!([cann(1, 1, [1.0, 1.0, 4.0, 4.0])]),
            ccats(&[(1, "x")]),
        );
        assert_eq!(open(&jp).unwrap().split(split).len(), 1, "{path}");
    }

    // Integral float IDs, crowd flag spellings, duplicate image IDs, ground truth & wrong-format errors.
    let fl = t.join("float");
    write_pngs(&fl.join("train"), &["a.png", "b.png", "c.png", "d.png"], (10, 10), [0; 3]);
    write_coco(
        &fl.join("train/_annotations.coco.json"),
        json!([
            cimg(1, "a.png", 10, 10),
            cimg(2.0, "b.png", 10, 10),
            cimg(3, "c.png", 10, 10),
            cimg(4, "d.png", 10, 10)
        ]),
        json!([
            cann(1.0, 7.0, [0.0, 0.0, 5.0, 5.0]),
            cann(2, 9, [0.0, 0.0, 5.0, 5.0]),
            cann(3, 7.5, [0.0, 0.0, 5.0, 5.0]),
            cann(4, -7.0, [0.0, 0.0, 5.0, 5.0])
        ]),
        json!([{"id": 7, "name": "seven"}, {"id": 9.0, "name": "nine"}]),
    );
    let fds = open(&fl).unwrap();
    assert_ds(&fds, &["seven", "nine"], [2, 0, 0]);
    assert_eq!(fds.report.count(IssueKind::BrokenLabel), 2);

    let cr = t.join("crowd");
    write_pngs(&cr.join("train"), &["a.png", "b.png"], (10, 10), [0; 3]);
    let ann = |v: serde_json::Value, x: u32| json!({"image_id": 7, "category_id": 1, "bbox": [x, 0, 1, 5], "iscrowd": v});
    write_coco(
        &cr.join("train/_annotations.coco.json"),
        json!([cimg(7, "a.png", 10, 10), cimg(7, "b.png", 10, 10)]),
        json!([
            ann(1.into(), 0),
            ann(1.0.into(), 1),
            ann(true.into(), 2),
            ann(0.into(), 3),
            ann(0.0.into(), 4),
            ann(false.into(), 5),
            ann(serde_json::Value::Null, 6)
        ]),
        ccats(&[(1, "thing")]),
    );
    let cds = open(&cr).unwrap();
    let left: Vec<u32> = cds.train.boxes(0).iter().map(|b| (b.cx * 10.0 - 0.5).round() as u32).collect();
    assert_eq!((cds.split_sizes(), left), ([1, 0, 0], vec![3, 4, 5, 6]));
    assert!(cds.report.issues.iter().any(|i| i.kind == IssueKind::Other && i.message.contains("b.png")));

    let gt_dir = t.join("gt");
    write_pngs(&gt_dir.join("val2017"), &["a.png", "dir/a.png"], (16, 16), [10; 3]);
    write_coco(
        &gt_dir.join("annotations/instances_val2017.json"),
        json!([cimg(10, "a.png", 16, 16), cimg(11, "dir/a.png", 16, 16)]),
        json!([{"id": 1, "image_id": 11, "category_id": 1, "bbox": [1, 1, 5, 5], "area": 20, "iscrowd": 1}]),
        ccats(&[(1, "x")]),
    );
    let (gds, gt) = (open(&gt_dir).unwrap(), folo_data::open_coco_ground_truth(&gt_dir, Val).unwrap());
    assert!(
        gds.val.entries().iter().all(|e| gt
            .images
            .iter()
            .filter(|im| im.path.as_deref() == Some(e.image.as_path()))
            .count()
            == 1)
    );
    assert!(
        gt.images.iter().find(|im| im.id == 11).unwrap().annotations[0].iscrowd
            && folo_data::open_coco_ground_truth(&gt_dir, Train).is_err()
    );

    let y = t.join("gt-yolo");
    write_yolo_ds(
        &y,
        "val: images/val\nnames: [a]\n",
        &[("val", "a.png", (8, 8), [0; 3], Some("0 0.5 0.5 0.2 0.2\n"))],
    );
    assert_err_contains(folo_data::open_coco_ground_truth(&y, Val), "is a YOLO dataset, not a COCO one");
    assert_err_contains(
        folo_data::open_coco_ground_truth(TempDir::new("gt-none").path(), Val),
        folo_data::UNDETECTED,
    );
}

#[test]
fn jpeg_exif_orientation_and_open_splits() {
    let mut img = Image::new(64, 32, [0, 0, 250]);
    img.fill_rect(0, 0, 32, 32, [250, 0, 0]);
    let jpeg = encode(&img, ImageFormat::Jpeg(95)).unwrap();
    assert_eq!(jpeg_exif_orientation(&jpeg), None);
    let t = TempDir::new("exif");
    let (red, blue) = (|p: [u8; 3]| p[0] > 200 && p[2] < 60, |p: [u8; 3]| p[2] > 200 && p[0] < 60);
    for (o, be) in [(6u16, false), (6, true), (8, false), (3, true)] {
        let bytes = with_exif_orientation(&jpeg, o, be);
        assert_eq!(jpeg_exif_orientation(&bytes), Some(o as u8));
        let p = t.join(format!("o{o}{be}.jpg"));
        write(&p, &bytes);
        let d = read_image(&p).unwrap();
        assert_eq!(
            ((d.width, d.height), probe_size(&p).unwrap()),
            (if o != 3 { (32, 64) } else { (64, 32) }, (d.width, d.height))
        );
        match o {
            6 => assert!(red(d.pixel(16, 8)) && blue(d.pixel(16, 56))),
            8 => assert!(blue(d.pixel(16, 8)) && red(d.pixel(16, 56))),
            _ => assert!(blue(d.pixel(8, 16)) && red(d.pixel(56, 16))),
        }
    }

    // EXIF after APP3 scan marker + large APP segments.
    let j2 = encode(&Image::new(40, 20, [21; 3]), ImageFormat::Jpeg(90)).unwrap();
    let sos = j2.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let mut b_scan = j2[..sos].to_vec();
    b_scan.extend_from_slice(&[0xFF, 0xE3, 0, 6, 0xFF, 0xDA, 0, 2]);
    b_scan.extend_from_slice(&with_exif_orientation(&j2[..2], 6, false)[2..]);
    b_scan.extend_from_slice(&j2[sos..]);
    write(&t.join("coco/train2017/a.jpg"), b_scan);
    write_coco(
        &t.join("coco/annotations/instances_train2017.json"),
        json!([cimg(1, "a.jpg", 40, 20)]),
        json!([cann(1, 1, [0.0, 0.0, 20.0, 40.0])]),
        ccats(&[(1, "x")]),
    );
    let ds = open(t.join("coco")).unwrap();
    assert_eq!(ds.train.entries()[0].size, Some((20, 40)));
    assert_box_approx(ds.train.boxes(0)[0], 0, [0.5, 0.5, 1.0, 1.0], 1e-6);

    let we = with_exif_orientation(&j2, 6, false);
    let mut far = we[..2].to_vec();
    for _ in 0..3 {
        far.extend_from_slice(&[0xFF, 0xE2]);
        far.extend_from_slice(&60_002u16.to_be_bytes());
        far.extend(std::iter::repeat_n(0u8, 60_000));
    }
    far.extend_from_slice(&we[2..]);
    write(&t.join("far.jpg"), &far);
    assert_eq!(probe_size(&t.join("far.jpg")).unwrap(), (20, 40));

    // open_splits reads only requested splits while preserving class inventory.
    let y = t.join("yolo");
    write_yolo_ds(
        &y,
        "train: images/train\nval: images/val\ntest: images/test\n",
        &[
            ("train", "1.png", (8, 8), [0; 3], Some("4 0.5 0.5 0.5 0.5\n")),
            ("val", "3.png", (12, 10), [0; 3], Some("1 0.5 0.5 0.5 0.5\n")),
            ("test", "4.png", (8, 8), [0; 3], None),
        ],
    );
    write(&y.join("images/train/2.jpg"), b"\xFF\xD8 bad");
    let opts = OpenOptions::default();
    let (full, val) = (open(&y).unwrap(), open_splits(&y, &opts, &[Split::Val]).unwrap());
    assert_eq!((val.classes.len(), val.val.entries(), val.report.left_out()), (5, full.val.entries(), 0));

    let c = t.join("coco_sp");
    write_png(&c.join("val2017/9.png"), 20, 20, [5; 3]);
    write_json(
        &c.join("annotations/instances_train2017.json"),
        &json!({"images": [cimg(1, "missing.png", 10, 10)], "annotations": [], "categories": [{"id": 2, "name": "zebra"}, {"id": 7, "name": "dog"}]}),
    );
    write_coco(
        &c.join("annotations/instances_val2017.json"),
        json!([cimg("a", "9.png", 20, 20)]),
        json!([cann("a", 7, [0.0, 0.0, 10.0, 10.0])]),
        ccats(&[(7, "dog")]),
    );
    let only = open_splits(&c, &opts, &[Split::Val]).unwrap();
    assert_eq!(
        (
            only.report.count(IssueKind::MissingImage),
            &only.classes,
            only.split_sizes(),
            only.val.boxes(0)[0].class
        ),
        (0, &vec!["zebra".into(), "dog".into()], [0, 1, 0], 1)
    );
    write(&c.join("annotations/instances_train2017.json"), "{ broken");
    assert_eq!(open_splits(&c, &opts, &[Split::Val]).unwrap().classes, open(&c).unwrap().classes);
}

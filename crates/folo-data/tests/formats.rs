//! YOLO and COCO parsing, auto-detection, robustness and EXIF orientation. Fixtures are written by the tests.

mod common;

use common::*;
use folo_data::{
    BBox, Dataset, Format, Image, ImageFormat, IssueKind, OpenOptions, Split, encode, jpeg_exif_orientation,
    open, open_splits, open_with, probe_size, read_image,
};
use serde_json::json;

#[test]
fn yolo_yaml_with_lists_segments_and_broken_files() {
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
    write(&r.join("images/train/f.jpg"), b"\xFF\xD8 definitely not a jpeg");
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
    let train = &ds.train;
    let names: Vec<_> = train.entries().iter().map(|e| e.image.file_name().unwrap().to_owned()).collect();
    assert_eq!(names, ["a.png", "b.png", "c.png"]);
    assert_eq!(train.boxes(0), &[BBox::new(0, 0.5, 0.5, 0.5, 0.5), BBox::new(1, 0.25, 0.5, 0.4, 0.5)]);
    let poly = train.boxes(1)[0];
    assert_box_approx(poly, 2, [0.3, 0.4, 0.4, 0.4], 1e-5);
    assert!(train.boxes(2).is_empty() && train.image_size(0) == Some((40, 20)) && ds.val.boxes(0).len() == 1);
    let img0 = train.get(0).unwrap().image;
    assert_eq!((img0.width, img0.height), (40, 20));

    let stats = ds.stats();
    assert_eq!(
        (stats.boxes, stats.empty_images, stats.broken_labels, &stats.class_counts),
        (4, 2, 2, &vec![1, 2, 1])
    );
    assert_eq!(stats.boxes_per_image_hist.counts, vec![2, 2, 1, 0, 0, 0]);
    assert!(
        serde_json::to_string(&stats)
            .unwrap()
            .contains("\"box_size_hist\":{\"edges\":[0.0,0.01,0.02,0.05,0.1,0.2,0.5,1.0]")
    );
}

#[test]
fn yolo_names_map_roboflow_paths_and_no_verify() {
    let t = TempDir::new("yolo-map");
    let r = t.path();
    write(
        &r.join("data.yaml"),
        "train: ../train/images\nval: ../valid/images\nnc: 3\nnames:\n  0: a\n  2: c\n  1: b\n",
    );
    write_png(&r.join("train/images/x.png"), 10, 10, [1, 2, 3]);
    write(&r.join("train/labels/x.txt"), "2 0.5 0.5 0.5 0.5\n");
    write_png(&r.join("valid/images/y.png"), 10, 10, [1, 2, 3]);
    let ds = open(r.join("data.yaml")).unwrap();
    assert_ds(&ds, &["a", "b", "c"], [1, 1, 0]);
    assert_eq!(ds.train.boxes(0)[0].class, 2);
    let ds = open_with(r, &OpenOptions { verify_images: false, ..Default::default() }).unwrap();
    assert_eq!((ds.train.image_size(0), ds.train.boxes(0).len()), (None, 1));
    write(&r.join("data.yaml"), "train: ../train/images\nnc: 2\nnames: [a, b, c]\n");
    assert!(open(r).is_err());
}

#[test]
fn a_file_read_in_the_wrong_format_says_so_in_plain_words() {
    let t = TempDir::new("wrong-format");
    write(&t.join("instances_train.json"), "{}");
    write(&t.join("data.yaml"), "names: [a]\n");
    let msg = |p: &str, format| {
        open_with(t.join(p), &OpenOptions { format, ..Default::default() }).unwrap_err().to_string()
    };
    let json = msg("instances_train.json", Format::Yolo);
    assert!(json.contains("is a COCO .json file, not YOLO") && !json.contains("Yolo"), "{json}");
    assert!(msg("data.yaml", Format::Coco).contains("is a YOLO data.yaml, not COCO"));
}

#[test]
fn yaml_extension_case_does_not_matter() {
    for name in ["Shapes.YAML", "shapes.Yml"] {
        let t = TempDir::new("yolo-yaml-case");
        write_yolo_item(t.path(), "train", "1.png", 8, 8, [0; 3], Some("1 0.5 0.5 0.5 0.5\n"));
        write(&t.join(name), "train: images/train\nval: images/train\nnames: [ring, cross]\n");
        assert_ds(&open(t.path()).unwrap(), &["ring", "cross"], [1, 1, 0]);
    }
}

#[test]
fn yolo_dir_without_yaml() {
    let t = TempDir::new("yolo-dir");
    write_yolo_item(t.path(), "train", "1.png", 8, 8, [0; 3], Some("3 0.5 0.5 0.5 0.5\n"));
    write_yolo_item(t.path(), "val", "2.png", 8, 8, [0; 3], None);
    assert_ds(&open(t.path()).unwrap(), &["class0", "class1", "class2", "class3"], [1, 1, 0]);
    write(&t.join("classes.txt"), "w\nx\ny\nz\nextra\n");
    assert_eq!(open(t.path()).unwrap().classes.len(), 5);
    assert!(open_with(t.path(), &OpenOptions { format: Format::Coco, ..Default::default() }).is_err());
}

#[test]
fn coco_instances_with_category_remap() {
    let t = TempDir::new("coco");
    let r = t.path();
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

    let ds = open(r).unwrap();
    assert_eq!((ds.format, ds.report.broken_labels()), (Format::Coco, 3));
    assert_ds(&ds, &["cat", "bird", "dog"], [2, 1, 0]);
    let b = ds.train.boxes(0);
    assert_eq!(b.len(), 2);
    assert_box_approx(b[0], 2, [0.2, 0.2, 0.2, 0.2], 1e-5);
    assert_box_approx(b[1], 0, [0.95, 0.9, 0.1, 0.2], 1e-5);
    assert_eq!(
        (ds.train.image_size(1), ds.train.boxes(1)[0], ds.val.boxes(0)[0].class, ds.stats().class_counts),
        (Some((64, 64)), BBox::new(1, 0.25, 0.125, 0.5, 0.25), 2, vec![1, 1, 2])
    );
}

#[test]
fn labels_beside_images_below_a_folder_called_images() {
    let t = TempDir::new("labels-beside");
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
    write(&t.join("labels/dogs/train/b.txt"), line);
    assert_eq!(open(&beside).unwrap().train.boxes(0).len(), 1);
}

#[test]
fn label_layouts_that_pair_images_with_labels() {
    let t = TempDir::new("labels-paired");
    let line = "0 0.5 0.5 0.2 0.2\n";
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
    let ds = open(&mirrored).unwrap();
    assert_eq!((ds.train.boxes(0).len(), ds.train.boxes(1).len()), (1, 0));
}

#[cfg(unix)]
#[test]
fn mirrored_labels_through_a_linked_yaml_folder() {
    let t = TempDir::new("labels-linked");
    let release = t.join("releases/v7");
    write_png(&release.join("images/birds/train/a.png"), 8, 8, [0; 3]);
    write(&release.join("labels/birds/train/a.txt"), "0 0.5 0.5 0.2 0.2\n");
    write(&release.join("meta/data.yaml"), "path: ../images/birds\ntrain: train\nnames: [bird]\n");
    std::fs::create_dir_all(t.join("work")).unwrap();
    std::os::unix::fs::symlink(release.join("meta"), t.join("work/current")).unwrap();
    assert_eq!(open(t.join("work/current/data.yaml")).unwrap().train.boxes(0).len(), 1);
}

fn assert_coco_splits(tag: &str, cases: &[(&str, Split)]) {
    let t = TempDir::new(tag);
    for (i, &(path, split)) in cases.iter().enumerate() {
        let json_path = t.join(i.to_string()).join(path);
        write_png(&json_path.with_file_name("a.png"), 8, 8, [0; 3]);
        write_coco(
            &json_path,
            json!([cimg(1, "a.png", 8, 8)]),
            json!([cann(1, 1, [1.0, 1.0, 4.0, 4.0])]),
            ccats(&[(1, "thing")]),
        );
        let ds = open(&json_path).unwrap();
        assert_eq!(ds.split(split).len(), 1, "{path} should be {split}: {:?}", ds.split_sizes());
    }
}

#[test]
fn coco_split_names_that_keep_their_split() {
    use Split::{Test, Train, Val};
    assert_coco_splits(
        "coco-split-keep",
        &[
            ("annotations/instances_train2017.json", Train),
            ("annotations/instances_val2017.json", Val),
            ("annotations/instances_minival2014.json", Val),
            ("annotations/instances_valminusminival2014.json", Val),
            ("annotations/instances_trainval35k.json", Train),
            ("annotations/image_info_test-dev2017.json", Test),
            ("annotations/instances_Validation.json", Val),
            ("annotations/instances_default.json", Train),
            ("valid/_annotations.coco.json", Val),
            ("test/_annotations.coco.json", Test),
            ("d/valAnnotations.json", Val),
            ("d/valannotations.json", Val),
            ("d/cocotest.json", Test),
            ("d/train_val.json", Train),
            ("coco_val/annotations.json", Val),
            ("annotations/instances_VALSubset.json", Val),
            ("d/valsplit.json", Val),
            ("d/trainsplit.json", Train),
            ("annotations/instances_myval.json", Val),
            ("d/valimages.json", Val),
            ("d/valsubset.json", Val),
            ("d/testa.json", Test),
            ("evaluate/annotations.json", Val),
            ("valsubset/annotations.json", Val),
            ("myval/annotations.json", Val),
            ("testa/annotations.json", Test),
            ("festival_val/annotations.json", Val),
            ("val/festival.json", Val),
            ("d/latest_train.json", Train),
        ],
    );
}

#[test]
fn coco_split_ordinary_words_are_not_splits() {
    use Split::{Test, Train};
    assert_coco_splits(
        "coco-split-words",
        &[
            ("valves/annotations.json", Train),
            ("festival/_annotations.coco.json", Train),
            ("latest/annotations.json", Train),
            ("contest-2024/annotations.json", Train),
            ("protest/annotations.json", Train),
            ("Intervals/annotations.json", Train),
            ("d/valves.json", Train),
            ("d/protest_coco.json", Train),
            ("test/valves.json", Test),
            ("train/latest.json", Train),
        ],
    );
}

#[test]
fn coco_integral_float_ids_and_categories_match_integer_ids() {
    let t = TempDir::new("coco-float-id");
    write_pngs(&t.join("train"), &["a.png", "b.png"], (10, 10), [0; 3]);
    write_coco(
        &t.join("train/_annotations.coco.json"),
        json!([cimg(1, "a.png", 10, 10), cimg(2.0, "b.png", 10, 10)]),
        json!([cann(1.0, 0, [0.0, 0.0, 5.0, 5.0]), cann(2, 0, [5.0, 5.0, 5.0, 5.0])]),
        ccats(&[(0, "thing")]),
    );
    let ds = open(t.path()).unwrap();
    assert!(
        ds.report.issues.is_empty()
            && ds.split_sizes() == [2, 0, 0]
            && (ds.train.boxes(0).len(), ds.train.boxes(1).len()) == (1, 1)
    );

    let tc = TempDir::new("coco-float-category");
    write_pngs(&tc.join("train"), &["a.png", "b.png", "c.png", "d.png"], (10, 10), [0; 3]);
    write_coco(
        &tc.join("train/_annotations.coco.json"),
        json!([
            cimg(1, "a.png", 10, 10),
            cimg(2, "b.png", 10, 10),
            cimg(3, "c.png", 10, 10),
            cimg(4, "d.png", 10, 10)
        ]),
        json!([
            cann(1, 7.0, [0.0, 0.0, 5.0, 5.0]),
            cann(2, 9, [0.0, 0.0, 5.0, 5.0]),
            cann(3, 7.5, [0.0, 0.0, 5.0, 5.0]),
            cann(4, -7.0, [0.0, 0.0, 5.0, 5.0])
        ]),
        json!([{"id": 7, "name": "seven"}, {"id": 9.0, "name": "nine"}]),
    );
    let ds = open(tc.path()).unwrap();
    assert_ds(&ds, &["seven", "nine"], [2, 0, 0]);
    assert_eq!((ds.train.boxes(0)[0].class, ds.train.boxes(1)[0].class), (0, 1));
    let broken: Vec<_> = ds.report.issues.iter().filter(|i| i.kind == IssueKind::BrokenLabel).collect();
    assert_eq!(broken.len(), 2);
    assert!(broken.iter().all(|i| i.message.ends_with("category_id is missing or not a whole number")));
}

#[test]
fn coco_crowd_flag_in_every_spelling() {
    let t = TempDir::new("coco-crowd");
    write_png(&t.join("train/a.png"), 10, 10, [0; 3]);
    let ann = |iscrowd: serde_json::Value, x: u32| json!({"image_id": 1, "category_id": 1, "bbox": [x, 0, 1, 5], "iscrowd": iscrowd});
    write_coco(
        &t.join("train/_annotations.coco.json"),
        json!([cimg(1, "a.png", 10, 10)]),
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
    let left: Vec<u32> =
        open(t.path()).unwrap().train.boxes(0).iter().map(|b| (b.cx * 10.0 - 0.5).round() as u32).collect();
    assert_eq!(left, [3, 4, 5, 6]);
}

#[test]
fn coco_duplicate_image_ids_are_reported() {
    let t = TempDir::new("coco-dup-id");
    write_pngs(&t.join("train"), &["a.png", "b.png"], (10, 10), [0; 3]);
    write_coco(
        &t.join("train/_annotations.coco.json"),
        json!([cimg(7, "a.png", 10, 10), cimg(7, "b.png", 10, 10)]),
        json!([cann(7, 0, [0.0, 0.0, 5.0, 5.0])]),
        ccats(&[(0, "thing")]),
    );
    let ds = open(t.path()).unwrap();
    assert!(
        ds.split_sizes() == [1, 0, 0]
            && ds.train.entries()[0].image.ends_with("a.png")
            && ds.train.boxes(0).len() == 1
    );
    let issue = ds.report.issues.iter().find(|i| i.message.contains("b.png")).expect("duplicate reported");
    assert!(issue.kind == IssueKind::Other && issue.message.contains("a.png") && issue.message.contains('7'));
}

#[test]
fn coco_roboflow_layout_and_single_json() {
    let t = TempDir::new("coco-rf");
    for (dir, img) in [("train", "a.png"), ("valid", "b.png")] {
        write_png(&t.join(format!("{dir}/{img}")), 10, 10, [0; 3]);
        write_coco(
            &t.join(format!("{dir}/_annotations.coco.json")),
            json!([cimg(0, img, 10, 10)]),
            json!([cann(0, 0, [0.0, 0.0, 5.0, 5.0])]),
            ccats(&[(0, "thing")]),
        );
    }
    let ds = open(t.path()).unwrap();
    assert_eq!((ds.format, ds.split_sizes()), (Format::Coco, [1, 1, 0]));
    assert_eq!(open(t.join("valid/_annotations.coco.json")).unwrap().split_sizes(), [0, 1, 0]);
    write(&t.join("valid/_annotations.coco.json"), "{ not json");
    let ds = open(t.path()).unwrap();
    assert_eq!((ds.split_sizes(), ds.report.broken_labels()), ([1, 0, 0], 1));
}

#[test]
fn unknown_layout_is_an_error() {
    let t = TempDir::new("empty");
    assert!(open(t.path()).is_err() && open(t.join("nope")).is_err());
}

#[test]
fn jpeg_exif_orientation_is_applied() {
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
}

#[test]
fn coco_verifies_jpeg_dimensions_with_exif_after_the_frame() {
    let t = TempDir::new("coco-exif");
    let jpeg = encode(&Image::new(40, 20, [21; 3]), ImageFormat::Jpeg(90)).unwrap();
    let sos = jpeg.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    // A scan marker inside metadata must not hide the subsequent orientation tag.
    let mut bytes = jpeg[..sos].to_vec();
    bytes.extend_from_slice(&[0xFF, 0xE3, 0, 6, 0xFF, 0xDA, 0, 2]);
    bytes.extend_from_slice(&with_exif_orientation(&jpeg[..2], 6, false)[2..]);
    bytes.extend_from_slice(&jpeg[sos..]);
    write(&t.join("train2017/a.jpg"), bytes);
    write_coco(
        &t.join("annotations/instances_train2017.json"),
        json!([cimg(1, "a.jpg", 40, 20)]),
        json!([cann(1, 1, [0.0, 0.0, 20.0, 40.0])]),
        ccats(&[(1, "thing")]),
    );
    let ds = open(t.path()).unwrap();
    assert_eq!(ds.train.entries()[0].size, Some((20, 40)));
    assert_box_approx(ds.train.boxes(0)[0], 0, [0.5, 0.5, 1.0, 1.0], 1e-6);
}

#[test]
fn exif_after_large_app_segments() {
    let mut img = Image::new(40, 20, [0, 0, 250]);
    img.fill_rect(0, 0, 20, 20, [250, 0, 0]);
    let with_exif = with_exif_orientation(&encode(&img, ImageFormat::Jpeg(95)).unwrap(), 6, false);
    let mut bytes = with_exif[..2].to_vec();
    for _ in 0..3 {
        bytes.extend_from_slice(&[0xFF, 0xE2]);
        bytes.extend_from_slice(&60_002u16.to_be_bytes());
        bytes.extend(std::iter::repeat_n(0u8, 60_000));
    }
    bytes.extend_from_slice(&with_exif[2..]);
    let t = TempDir::new("exif-far");
    let p = t.join("far.jpg");
    write(&p, &bytes);
    let d = read_image(&p).unwrap();
    assert_eq!((probe_size(&p).unwrap(), (d.width, d.height)), ((20, 40), (20, 40)));
}

#[test]
fn coco_image_dir_found_past_missing_files() {
    let t = TempDir::new("coco-missing");
    let images: Vec<_> = (0..40).map(|i| cimg(i, &format!("{i}.png"), 8, 8)).collect();
    for i in 36..40 {
        write_png(&t.join(format!("images/train2017/{i}.png")), 8, 8, [0; 3]);
    }
    write_coco(
        &t.join("annotations/instances_train2017.json"),
        json!(images),
        json!([]),
        json!([{"id": 1, "name": "x"}]),
    );
    let ds = open(t.path()).unwrap();
    assert_eq!((ds.train.len(), ds.report.count(IssueKind::MissingImage)), (4, 36));
}

#[test]
fn absurd_class_counts_are_rejected_not_allocated() {
    let t = TempDir::new("yolo-huge");
    write_yolo_ds(
        t.path(),
        "",
        &[
            ("train", "a.png", (8, 8), [0; 3], Some("1000000000 0.5 0.5 0.2 0.2\n")),
            ("train", "b.png", (8, 8), [0; 3], Some("1 0.5 0.5 0.2 0.2\n")),
        ],
    );
    let ds = open(t.path()).unwrap();
    assert_eq!((ds.classes.len(), ds.report.broken_labels()), (2, 1));
    write(&t.join("data.yaml"), "train: images/train\nnc: 4000000000\n");
    assert!(open(t.path()).is_err());
}

#[test]
fn coco_ground_truth_paths_match_the_loader() {
    let t = TempDir::new("coco-gt-paths");
    let names = ["a.png", "dir/a.png", "x/y/z/w/d.png"];
    write_pngs(&t.join("val2017"), &names, (16, 16), [10; 3]);
    let images: Vec<_> = names.iter().enumerate().map(|(i, n)| cimg(i + 10, n, 16, 16)).collect();
    write_coco(
        &t.join("annotations/instances_val2017.json"),
        json!(images),
        json!([{"id": 1, "image_id": 11, "category_id": 1, "bbox": [1, 1, 5, 5], "area": 20, "iscrowd": 1}]),
        json!([{"id": 1, "name": "x"}]),
    );
    let (ds, gt) =
        (open(t.path()).unwrap(), folo_data::open_coco_ground_truth(t.path(), Split::Val).unwrap());
    assert_eq!(ds.val.len(), 3);
    for e in ds.val.entries() {
        let hits: Vec<_> =
            gt.images.iter().filter(|im| im.path.as_deref() == Some(e.image.as_path())).collect();
        assert!(hits.len() == 1 && e.image.ends_with(&hits[0].file_name));
    }
    let crowd = &gt.images.iter().find(|im| im.id == 11).unwrap().annotations[0];
    assert!(crowd.iscrowd && crowd.area == 20.0 && crowd.bbox == [1.0, 1.0, 5.0, 5.0]);
    assert!(folo_data::open_coco_ground_truth(t.path(), Split::Train).is_err());
}

#[test]
fn coco_ground_truth_of_a_yolo_dataset_says_it_is_yolo() {
    let t = TempDir::new("coco-gt-of-yolo");
    write_yolo_ds(
        t.path(),
        "val: images/val\nnames: [a]\n",
        &[("val", "a.png", (8, 8), [0; 3], Some("0 0.5 0.5 0.2 0.2\n"))],
    );
    for err in [
        folo_data::open_coco_ground_truth(t.path(), Split::Val).unwrap_err().to_string(),
        folo_data::coco_annotation_files(t.path()).unwrap_err().to_string(),
    ] {
        assert!(
            err.contains("is a YOLO dataset, not a COCO one") && !err.contains(folo_data::UNDETECTED),
            "{err}"
        );
    }
    let empty = TempDir::new("coco-gt-of-nothing");
    assert!(
        folo_data::open_coco_ground_truth(empty.path(), Split::Val)
            .unwrap_err()
            .to_string()
            .contains(folo_data::UNDETECTED)
    );
}

#[test]
fn open_splits_reads_only_the_asked_splits() {
    let t = TempDir::new("splits");
    let y = t.join("yolo");
    write_yolo_ds(
        &y,
        "train: images/train\nval: images/val\ntest: images/test\nnames: [a, b]\n",
        &[
            ("train", "1.png", (8, 8), [0; 3], None),
            ("val", "3.png", (12, 10), [0; 3], Some("1 0.5 0.5 0.5 0.5\n")),
            ("test", "4.png", (8, 8), [0; 3], None),
        ],
    );
    write(&y.join("images/train/2.jpg"), b"\xFF\xD8 not a jpeg");
    let opts = OpenOptions::default();
    let (full, val) = (open(&y).unwrap(), open_splits(&y, &opts, &[Split::Val]).unwrap());
    assert_eq!(
        (&val.classes, val.split_sizes(), val.val.entries()),
        (&full.classes, [0, 1, 0], full.val.entries())
    );
    assert_eq!(
        (full.report.count(IssueKind::CorruptImage), val.report.count(IssueKind::CorruptImage)),
        (1, 0)
    );
    let both = open_splits(&y, &opts, &[Split::Train, Split::Val]).unwrap();
    assert_eq!((both.split_sizes(), both.train.entries()), ([1, 1, 0], full.train.entries()));
    write(&y.join("data.yaml"), "train: images/train\nval: images/val\n");
    write(&y.join("labels/train/1.txt"), "4 0.5 0.5 0.5 0.5\n");
    write_png(&y.join("images/train/3.png"), 8, 8, [0; 3]);
    write(&y.join("labels/train/3.txt"), "0 0.5 abc 0.5 0.5\n");
    let (full, val) = (open(&y).unwrap(), open_splits(&y, &opts, &[Split::Val]).unwrap());
    assert_eq!((val.classes.len(), &val.classes), (5, &full.classes));
    // The classes come from every split, the left out images only from the asked one.
    assert_eq!((full.report.left_out(), val.report.left_out(), val.val.entries().len()), (2, 0, 1));
    assert_eq!(val.report.left_out_warning(), None, "{:?}", val.report);

    let c = t.join("coco");
    write_png(&c.join("val2017/9.png"), 20, 20, [5; 3]);
    let train_doc = json!({"images": [cimg(1, "missing.png", 10, 10)], "annotations": [{"image_id": 1, "category_id": 2, "bbox": [0, 0, 5, 5]}], "categories": [{"id": 2, "name": "zebra"}, {"id": 7, "name": "dog"}]});
    write_json(&c.join("annotations/instances_train2017.json"), &train_doc);
    write_coco(
        &c.join("annotations/instances_val2017.json"),
        json!([cimg("a", "9.png", 20, 20)]),
        json!([cann("a", 7, [0.0, 0.0, 10.0, 10.0])]),
        ccats(&[(7, "dog")]),
    );
    let (full, only) = (open(&c).unwrap(), open_splits(&c, &opts, &[Split::Val]).unwrap());
    assert_eq!(
        (full.report.count(IssueKind::MissingImage), only.report.count(IssueKind::MissingImage)),
        (1, 0)
    );
    assert_eq!(
        (&only.classes, only.split_sizes(), only.val.entries(), only.val.boxes(0)[0].class),
        (&vec!["zebra".into(), "dog".into()], [0, 1, 0], full.val.entries(), 1)
    );
    for text in [
        r#"{"images": {"not": "an array"}, "categories": [{"id": 1, "name": "cat"}]}"#,
        r#"{"images": [], "images": [], "categories": [{"id": 1, "name": "cat"}]}"#,
        r#"[1, 2]"#,
        r#"{ broken"#,
    ] {
        write(&c.join("annotations/instances_train2017.json"), text);
        let (full, only) = (open(&c).unwrap(), open_splits(&c, &opts, &[Split::Val]).unwrap());
        assert_eq!((&only.classes, only.val.entries()), (&full.classes, full.val.entries()), "{text}");
    }
    std::fs::remove_file(c.join("annotations/instances_val2017.json")).unwrap();
    write_json(&c.join("annotations/instances_train2017.json"), &train_doc);
    let only = open_splits(&c, &opts, &[Split::Val]).unwrap();
    assert_eq!((only.split_sizes(), only.classes.len()), ([0, 0, 0], 2));
}

#[test]
fn utf8_bom_is_ignored() {
    const BOM: &str = "\u{feff}";
    let t = TempDir::new("bom");
    write_yolo_ds(
        t.path(),
        &format!("{BOM}train: images/train\nval: val.txt\nnames: ['cat', 'dog']\n"),
        &[
            ("train", "a.png", (20, 20), [10; 3], Some(&format!("{BOM}1 0.5 0.5 0.5 0.5\r\n"))),
            ("val", "v.png", (20, 20), [10; 3], None),
        ],
    );
    write(&t.join("val.txt"), format!("{BOM}images/val/v.png\r\n"));
    let ds = open(t.path()).unwrap();
    assert_eq!(
        (ds.report.broken_labels(), ds.split_sizes(), ds.train.boxes(0)),
        (0, [1, 1, 0], &[BBox::new(1, 0.5, 0.5, 0.5, 0.5)][..])
    );
    assert!(
        folo_data::check::check(t.path(), &Default::default())
            .unwrap()
            .issues
            .iter()
            .all(|i| i.kind != folo_data::check::CheckKind::BrokenLabel)
    );

    let d = TempDir::new("bom-dir");
    write_yolo_item(d.path(), "train", "a.png", 20, 20, [10; 3], Some("0 0.5 0.5 0.5 0.5\n"));
    write(&d.join("labels/classes.txt"), format!("{BOM}person\r\ncar\r\n"));
    assert_eq!(open(d.path()).unwrap().classes, ["person", "car"]);
}

#[test]
fn yolo_empty_split_paths_do_not_scan_dataset_root() {
    let t = TempDir::new("yolo-empty-split");
    write_yolo_ds(
        t.path(),
        "path: \"\"\ntrain: [images/train, \"\"]\nval: images/val\ntest: \"\"\nnames: [thing]\n",
        &[
            ("train", "a.png", (16, 16), [10, 20, 30], Some("0 0.5 0.5 0.4 0.4\n")),
            ("val", "v.png", (16, 16), [30, 20, 10], Some("0 0.5 0.5 0.4 0.4\n")),
        ],
    );
    let ds = open(t.path()).unwrap();
    assert!(ds.split_sizes() == [1, 1, 0] && ds.report.issues.is_empty());
    let report = folo_data::check::check(t.path(), &Default::default()).unwrap();
    assert!(report.splits == [1, 1, 0] && report.is_clean());

    write(
        &t.join("data.yaml"),
        "train: images/train\nval: missing_split\ntest: [\"\", \"   \"]\nnames: [thing]\n",
    );
    let ds = open(t.path()).unwrap();
    assert_eq!(ds.split_sizes(), [1, 0, 0]);
    assert!(
        ds.report.issues.iter().any(|i| i.kind == IssueKind::Other && i.message.contains("missing_split"))
    );
    #[cfg(not(windows))]
    assert!(ds.report.issues.iter().any(|i| i.kind == IssueKind::Other && i.message.contains("\"   \"")));

    let flat = TempDir::new("yolo-dot-split");
    write_png(&flat.join("a.png"), 16, 16, [10, 20, 30]);
    write(&flat.join("a.txt"), "0 0.5 0.5 0.4 0.4\n");
    write(&flat.join("data.yaml"), "train: .\ntest: \"\"\nnames: [thing]\n");
    assert_eq!(open(flat.path()).unwrap().split_sizes(), [1, 0, 0]);
}

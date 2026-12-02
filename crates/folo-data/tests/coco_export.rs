//! Integration tests for spec-compliant COCO JSON export (`export_coco`).

mod common;

use common::{
    TempDir, assert_boxes_close, assert_no_tmp_files, try_symlink_file, write, write_png, write_yolo_ds,
};
use folo_data::{
    BBox, CocoExportOptions, CocoImageMode, Dataset, Format, Split, detect_format, export_coco, open,
    open_coco_ground_truth,
};
use std::path::Path;

fn make_yolo_fixture(root: &Path) {
    write_yolo_ds(
        root,
        "train: images/train\nval: images/val\ntest: images/test\nnames: [cat, dog, bird]\n",
        &[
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
    );
}

#[test]
fn export_coco_round_trips_all_image_modes_via_open_and_ground_truth() {
    let t = TempDir::new("coco-export-modes");
    let src = t.join("yolo");
    make_yolo_fixture(&src);
    let yolo = open(&src).unwrap();
    assert_eq!(yolo.split_sizes(), [3, 1, 1]);

    for (mode, tag) in [
        (CocoImageMode::Copy, "copy"),
        (CocoImageMode::Link, "link"),
        (CocoImageMode::Reference, "reference"),
    ] {
        let out = t.join(format!("coco-{tag}"));
        let opts = CocoExportOptions {
            splits: Vec::new(),
            images: mode,
            pretty: mode == CocoImageMode::Reference,
            description: Some(format!("test export {tag}")),
        };
        let report = export_coco(&yolo, &out, &opts).unwrap();
        assert_eq!(
            (
                &report.root,
                report.image_mode,
                report.categories,
                report.splits,
                report.boxes,
                report.exported_splits.len()
            ),
            (&out, mode, 3, [3, 1, 1], 5, 3)
        );

        for s in &report.exported_splits {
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
        let reopened = open(&out).unwrap();
        assert_eq!((&reopened.classes, reopened.split_sizes()), (&yolo.classes, [3, 1, 1]));
        assert!(reopened.report.issues.is_empty(), "{tag}: {:?}", reopened.report.issues);

        for split in Split::ALL {
            let (orig, back) = (yolo.split(split), reopened.split(split));
            assert_eq!(orig.len(), back.len(), "{tag} {split}");
            for i in 0..orig.len() {
                assert_eq!(orig.entries()[i].size, back.entries()[i].size, "{tag} {split}[{i}]");
                assert_boxes_close(orig.boxes(i), back.boxes(i), 1e-4);
            }
            let gt = open_coco_ground_truth(&out, split).unwrap();
            assert_eq!(gt.categories, vec![(1, "cat".into()), (2, "dog".into()), (3, "bird".into())]);
            assert_eq!(gt.images.len(), orig.len());
            for (idx, im) in gt.images.iter().enumerate() {
                assert_eq!(im.id, (idx + 1) as u64);
                assert!(im.path.as_ref().is_some_and(|p| p.is_file()) && !im.file_name.contains('\\'));
                for ann in &im.annotations {
                    assert!(!ann.iscrowd && ann.bbox.iter().all(|&v| v >= 0.0));
                    assert!((ann.area - ann.bbox[2] * ann.bbox[3]).abs() < 1e-6);
                }
            }
        }
    }
}

#[test]
fn export_coco_split_selection_determinism_and_formatting() {
    let t = TempDir::new("coco-export-det");
    let src = t.join("yolo");
    make_yolo_fixture(&src);
    let yolo = open(&src).unwrap();

    let (out_a, out_b) = (t.join("a"), t.join("b"));
    let opts = CocoExportOptions {
        splits: vec![Split::Test, Split::Train, Split::Train],
        images: CocoImageMode::Copy,
        pretty: false,
        description: Some("deterministic-export".into()),
    };
    let (ra, rb) = (export_coco(&yolo, &out_a, &opts).unwrap(), export_coco(&yolo, &out_b, &opts).unwrap());
    assert_eq!((ra.splits, rb.splits), ([3, 0, 1], [3, 0, 1]));
    assert_eq!(
        ra.exported_splits.iter().map(|s| s.split).collect::<Vec<_>>(),
        vec![Split::Train, Split::Test]
    );
    assert!(!out_a.join("annotations/instances_val.json").exists());

    for split in ["train", "test"] {
        let (ja, jb) = (
            std::fs::read(out_a.join(format!("annotations/instances_{split}.json"))).unwrap(),
            std::fs::read(out_b.join(format!("annotations/instances_{split}.json"))).unwrap(),
        );
        assert!(ja == jb && !ja.contains(&b'\n'), "{split}");
    }

    let out_pretty = t.join("pretty");
    let rp = export_coco(
        &yolo,
        &out_pretty,
        &CocoExportOptions {
            splits: vec![Split::Val],
            images: CocoImageMode::Reference,
            pretty: true,
            description: Some("custom pretty desc".into()),
        },
    )
    .unwrap();
    assert_eq!(rp.splits, [0, 1, 0]);
    let raw = std::fs::read_to_string(out_pretty.join("annotations/instances_val.json")).unwrap();
    assert!(raw.contains('\n'));
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["info"]["description"], "custom pretty desc");
    assert_eq!(
        (
            v["images"].as_array().unwrap().len(),
            v["annotations"].as_array().unwrap().len(),
            v["categories"].as_array().unwrap().len()
        ),
        (1, 1, 3)
    );
}

#[test]
fn export_coco_rejects_invalid_inputs_before_writing() {
    let t = TempDir::new("coco-export-err");
    let src = t.join("yolo");
    write_yolo_ds(
        &src,
        "train: images/train\nnames: [only]\n",
        &[("train", "a.png", (16, 16), [50; 3], Some("0 0.5 0.5 0.5 0.5\n"))],
    );
    let mut ds = open(&src).unwrap();

    let out_empty = t.join("no-val");
    let err =
        export_coco(&ds, &out_empty, &CocoExportOptions { splits: vec![Split::Val], ..Default::default() })
            .unwrap_err();
    assert!(err.to_string().contains("requested splits") && !out_empty.exists());

    let existing = t.join("occupied");
    write(&existing.join("keep.txt"), "hi");
    assert!(export_coco(&ds, &existing, &CocoExportOptions::default()).is_err());

    let mut bad_cls = ds.clone();
    bad_cls.classes.clear();
    let out_bad_cls = t.join("bad-cls");
    let err = export_coco(&bad_cls, &out_bad_cls, &CocoExportOptions::default()).unwrap_err();
    assert!(err.to_string().contains("out of range") && !out_bad_cls.exists());

    let mut e = ds.train.entries()[0].clone();
    e.boxes = vec![BBox::new(0, f32::NAN, 0.5, 0.5, 0.5)];
    ds.train = folo_data::dataset::FileDataset::new(Split::Train, ds.classes.clone(), vec![e]);
    let out_nan = t.join("bad-box");
    let err = export_coco(&ds, &out_nan, &CocoExportOptions::default()).unwrap_err();
    assert!(err.to_string().contains("invalid box") && !out_nan.exists());
}

#[test]
fn export_coco_reference_resolves_unambiguously_even_with_decoy_image() {
    let t = TempDir::new("coco-export-decoy");
    let src = t.join("work/pictures");
    write(&src.join("data.yaml"), "train: .\nnames: [target]\n");
    write_png(&src.join("a.png"), 16, 16, [220, 10, 10]);
    write(&src.join("a.txt"), "0 0.5 0.5 0.5 0.5\n");
    let out = t.join("work/exports/batch");
    write_png(&t.join("work/exports/pictures/a.png"), 16, 16, [10, 220, 10]);

    let ds = open(&src).unwrap();
    let ref_opts = CocoExportOptions { images: CocoImageMode::Reference, ..Default::default() };
    assert_eq!(export_coco(&ds, &out, &ref_opts).unwrap().splits, [1, 0, 0]);

    for target in [out.clone(), out.join("annotations/instances_train.json")] {
        let reopened = open(&target).unwrap();
        assert_eq!(
            (reopened.train.len(), &reopened.train.get(0).unwrap().image.data[..3]),
            (1, &[220, 10, 10][..])
        );
    }
    let gt = open_coco_ground_truth(&out, Split::Train).unwrap();
    assert_eq!(gt.images.len(), 1);
    assert_eq!(
        std::fs::canonicalize(gt.images[0].path.as_ref().unwrap()).unwrap(),
        std::fs::canonicalize(src.join("a.png")).unwrap()
    );

    std::fs::remove_file(src.join("a.png")).unwrap();
    assert!(export_coco(&ds, &t.join("work/exports/missing"), &ref_opts).is_err());
}

#[test]
fn export_coco_link_resolves_relative_symlink_target() {
    let t = TempDir::new("coco-export-symlink");
    write_png(&t.join("blobs/real.png"), 16, 16, [10, 20, 230]);
    let src = t.join("yolo");
    write(&src.join("data.yaml"), "train: images/train\nnames: [thing]\n");
    if !try_symlink_file("../../../blobs/real.png", &src.join("images/train/linked.png")) {
        return;
    }
    write(&src.join("labels/train/linked.txt"), "0 0.5 0.5 0.5 0.5\n");

    let ds = open(&src).unwrap();
    assert_eq!(ds.train.len(), 1);
    let out = t.join("coco-linked");
    assert_eq!(
        export_coco(&ds, &out, &CocoExportOptions { images: CocoImageMode::Link, ..Default::default() })
            .unwrap()
            .splits,
        [1, 0, 0]
    );
    assert!(
        !std::fs::symlink_metadata(out.join("images/train/linked.png")).unwrap().file_type().is_symlink()
    );
    let reopened = open(&out).unwrap();
    assert!(reopened.train.len() == 1 && reopened.report.issues.is_empty());
    assert_eq!(&reopened.train.get(0).unwrap().image.data[..3], &[10, 20, 230]);
}

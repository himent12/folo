//! Deterministic unit and headless UI tests for the Dataset Curate & Export CLI Builder.

use super::*;
use crate::api::{Backend, DatasetFormat, Split, mock::MockBackend};
use crate::app::test_helpers::AppHarness;
use crate::app::{DsTab, Route};

#[test]
fn curate_cli_builds_quoted_commands_blocks_unsafe_and_strips_empty_splits() {
    let mut ds = MockBackend::new(4200, true).dataset("ds_3b91").unwrap();
    (ds.path, ds.format, ds.classes) =
        ("/data/my shapes/data.yaml".into(), DatasetFormat::Yolo, vec!["circle".into(), "stop sign".into()]);

    let mut st = DatasetCliState::default();
    st.sync_dataset(&ds);
    assert_eq!(st.convert_to, DatasetTargetFormat::Coco);
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset convert \"/data/my shapes/data.yaml\" \"/data/my shapes-coco\" --from yolo --to coco"
    );

    (st.mode, st.split_val_idx, st.split_test_idx, st.split_to) =
        (DatasetCliMode::Split, 1, 1, Some(DatasetTargetFormat::Voc));
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset split \"/data/my shapes/data.yaml\" --out \"/data/my shapes-split\" --from yolo --val 0.2 --test 0.1 --to voc"
    );

    (
        st.mode,
        st.filter_split,
        st.filter_class_mode,
        st.filter_class,
        st.filter_drop_tiny,
        st.filter_drop_empty,
    ) = (DatasetCliMode::Filter, Some(Split::Train), FilterClassMode::Include, Some(1), true, true);
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset filter \"/data/my shapes/data.yaml\" --out \"/data/my shapes-filtered\" --from yolo --split train --include-class \"stop sign\" --min-box-area 0.0025 --drop-empty-images"
    );

    (st.mode, st.check_perceptual, st.check_dhash_idx, st.check_fix_dry_run) =
        (DatasetCliMode::DedupCheck, true, 0, true);
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset check \"/data/my shapes/data.yaml\" --format yolo --perceptual --dhash-threshold 4 --fix-dry-run"
    );
    ds.format = DatasetFormat::Auto;
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset check \"/data/my shapes/data.yaml\" --perceptual --dhash-threshold 4 --fix-dry-run"
    );
    ds.format = DatasetFormat::Yolo;

    (st.mode, st.export_coco_split, st.export_coco_images, st.export_coco_pretty) =
        (DatasetCliMode::ExportCoco, Some(Split::Val), CocoImageMode::Reference, true);
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset export \"/data/my shapes/data.yaml\" --out \"/data/my shapes-coco-export\" --format coco --from yolo --split val --images reference --pretty"
    );
    (st.export_coco_images, st.export_coco_split, ds.format) =
        (CocoImageMode::Link, Some(Split::Test), DatasetFormat::Auto);
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset export \"/data/my shapes/data.yaml\" --out \"/data/my shapes-coco-export\" --format coco --split test --images link --pretty"
    );

    // Unsafe shell metacharacters & commas in class names block copy and emit placeholders.
    (ds.format, ds.path, st.mode) =
        (DatasetFormat::Yolo, "/data/bad`$(rm -rf)/data.yaml".into(), DatasetCliMode::Convert);
    let u = build_dataset_cli(&ds, &st);
    assert!(
        u.command == "folo dataset convert <dataset> <output> --from yolo --to coco"
            && u.quote_note.is_some()
            && u.copy_blocked.is_some()
    );
    (st.mode, st.export_coco_split, st.export_coco_images, st.export_coco_pretty) =
        (DatasetCliMode::ExportCoco, None, CocoImageMode::Copy, false);
    assert!(build_dataset_cli(&ds, &st).copy_blocked.is_some());

    (ds.path, ds.format, st.mode, st.convert_to) = (
        "/data/coco/annotations/instances_train.json".into(),
        DatasetFormat::Coco,
        DatasetCliMode::Convert,
        DatasetTargetFormat::Yolo,
    );
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset convert /data/coco/annotations/instances_train.json /data/coco-yolo --from coco --to yolo"
    );
    (ds.classes, st.mode, st.filter_class) =
        (vec!["circle".into(), "person, ped".into()], DatasetCliMode::Filter, Some(1));
    let cf = build_dataset_cli(&ds, &st);
    assert!(cf.copy_blocked.is_some() && cf.command.contains("--include-class <class>"));

    // Empty test split is stripped across dataset switches.
    let mut ds_a = MockBackend::new(4200, true).dataset("ds_3b91").unwrap();
    (ds_a.id, ds_a.path, ds_a.format, ds_a.splits.test) =
        ("ds_a".into(), "/data/a/data.yaml".into(), DatasetFormat::Yolo, 20);
    let mut ds_b = ds_a.clone();
    (ds_b.id, ds_b.path, ds_b.splits.test) = ("ds_b".into(), "/data/b/data.yaml".into(), 0);
    st = DatasetCliState {
        mode: DatasetCliMode::ExportCoco,
        export_coco_split: Some(Split::Test),
        ..Default::default()
    };
    st.sync_dataset(&ds_a);
    assert!(
        build_dataset_cli(&ds_a, &st).command.contains("--split test")
            && !build_dataset_cli(&ds_b, &st).command.contains("--split test")
    );
    st.sync_dataset(&ds_b);
    assert_eq!(st.export_coco_split, None);
}

#[test]
fn export_coco_panel_controls_wire_into_dataset_statistics_tab() {
    let mut h = AppHarness::open();
    h.drive_settle(|this, w, cx| {
        this.navigate(Route::Dataset("ds_8f2c".into()), w, cx);
        (this.ds_tab, this.ds_cli.mode) = (DsTab::Statistics, DatasetCliMode::ExportCoco);
        cx.notify();
    });
    h.assert_keys(&[
        "ds-cli-mode",
        "ds-cli-coco-split-0",
        "ds-cli-coco-img-copy",
        "ds-cli-coco-img-link",
        "ds-cli-coco-img-reference",
        "ds-cli-coco-pretty",
        "ds-cli-copy",
    ]);
}

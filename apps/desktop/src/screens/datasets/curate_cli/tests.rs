//! Deterministic unit and headless UI tests for the Dataset Curate & Export CLI Builder.

use super::*;
use crate::api::{Backend, DatasetFormat, Split, mock::MockBackend};
use crate::app::test_helpers::AppHarness;
use crate::app::{DsTab, Route};

#[test]
fn builds_verified_convert_split_filter_dedup_and_export_coco_cli_commands() {
    let api = MockBackend::new(4200, true);
    let mut ds = api.dataset("ds_3b91").unwrap();
    ds.path = "/data/my shapes/data.yaml".into();
    ds.format = DatasetFormat::Yolo;
    ds.classes = vec!["circle".into(), "stop sign".into()];

    let mut st = DatasetCliState::default();
    st.sync_dataset(&ds);
    assert_eq!(st.convert_to, DatasetTargetFormat::Coco);

    let conv = build_dataset_cli(&ds, &st);
    assert_eq!(
        conv.command,
        "folo dataset convert \"/data/my shapes/data.yaml\" \"/data/my shapes-coco\" --from yolo --to coco"
    );
    assert!(conv.quote_note.is_none());

    st.mode = DatasetCliMode::Split;
    (st.split_val_idx, st.split_test_idx, st.split_to) = (1, 1, Some(DatasetTargetFormat::Voc));
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset split \"/data/my shapes/data.yaml\" --out \"/data/my shapes-split\" --from yolo --val 0.2 --test 0.1 --to voc"
    );

    st.mode = DatasetCliMode::Filter;
    (st.filter_split, st.filter_class_mode, st.filter_class, st.filter_drop_tiny, st.filter_drop_empty) =
        (Some(Split::Train), FilterClassMode::Include, Some(1), true, true);
    assert_eq!(
        build_dataset_cli(&ds, &st).command,
        "folo dataset filter \"/data/my shapes/data.yaml\" --out \"/data/my shapes-filtered\" --from yolo --split train --include-class \"stop sign\" --min-box-area 0.0025 --drop-empty-images"
    );

    st.mode = DatasetCliMode::DedupCheck;
    (st.check_perceptual, st.check_dhash_idx, st.check_fix_dry_run) = (true, 0, true);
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

    st.mode = DatasetCliMode::ExportCoco;
    (st.export_coco_split, st.export_coco_images, st.export_coco_pretty) = (None, CocoImageMode::Copy, false);
    let coco_default = build_dataset_cli(&ds, &st);
    assert_eq!(
        coco_default.command,
        "folo dataset export \"/data/my shapes/data.yaml\" --out \"/data/my shapes-coco-export\" --format coco --from yolo --images copy"
    );
    assert!(coco_default.copy_blocked.is_none());

    (st.export_coco_split, st.export_coco_images, st.export_coco_pretty) =
        (Some(Split::Val), CocoImageMode::Reference, true);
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
    ds.format = DatasetFormat::Yolo;

    ds.path = "<bad;id>/data.yaml".into();
    st.mode = DatasetCliMode::Convert;
    let angle_cmd = build_dataset_cli(&ds, &st);
    assert_eq!(
        angle_cmd.command,
        "folo dataset convert \"<bad;id>/data.yaml\" \"<bad;id>-coco\" --from yolo --to coco"
    );
    assert!(angle_cmd.copy_blocked.is_none());

    ds.path = "/data/bad`$(rm -rf)/data.yaml".into();
    let unsafe_cmd = build_dataset_cli(&ds, &st);
    assert_eq!(unsafe_cmd.command, "folo dataset convert <dataset> <output> --from yolo --to coco");
    assert!(unsafe_cmd.quote_note.is_some() && unsafe_cmd.copy_blocked.is_some());

    st.mode = DatasetCliMode::ExportCoco;
    (st.export_coco_split, st.export_coco_images, st.export_coco_pretty) = (None, CocoImageMode::Copy, false);
    let unsafe_coco = build_dataset_cli(&ds, &st);
    assert_eq!(
        unsafe_coco.command,
        "folo dataset export <dataset> --out <output> --format coco --from yolo --images copy"
    );
    assert!(unsafe_coco.copy_blocked.is_some());

    ds.path = "/data/coco/annotations/instances_train.json".into();
    ds.format = DatasetFormat::Coco;
    (st.mode, st.convert_to) = (DatasetCliMode::Convert, DatasetTargetFormat::Yolo);
    let coco_conv = build_dataset_cli(&ds, &st);
    assert_eq!(
        coco_conv.command,
        "folo dataset convert /data/coco/annotations/instances_train.json /data/coco-yolo --from coco --to yolo"
    );
    assert!(coco_conv.copy_blocked.is_none());

    ds.classes = vec!["circle".into(), "person, ped".into()];
    (st.mode, st.filter_class) = (DatasetCliMode::Filter, Some(1));
    let comma_flt = build_dataset_cli(&ds, &st);
    assert!(comma_flt.copy_blocked.is_some() && comma_flt.command.contains("--include-class <class>"));
}

#[test]
fn export_coco_panel_controls_wire_into_dataset_statistics_tab() {
    let mut h = AppHarness::open();
    h.drive_settle(|this, w, cx| {
        this.navigate(Route::Dataset("ds_8f2c".into()), w, cx);
        this.ds_tab = DsTab::Statistics;
        this.ds_cli.mode = DatasetCliMode::ExportCoco;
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

#[test]
fn export_coco_disables_and_strips_empty_splits_across_datasets() {
    let api = MockBackend::new(4200, true);
    let mut ds_with_test = api.dataset("ds_3b91").unwrap();
    (ds_with_test.id, ds_with_test.path, ds_with_test.format, ds_with_test.splits.test) =
        ("ds_a".into(), "/data/a/data.yaml".into(), DatasetFormat::Yolo, 20);
    let mut ds_no_test = ds_with_test.clone();
    (ds_no_test.id, ds_no_test.path, ds_no_test.splits.test) = ("ds_b".into(), "/data/b/data.yaml".into(), 0);

    let mut st = DatasetCliState {
        mode: DatasetCliMode::ExportCoco,
        export_coco_split: Some(Split::Test),
        ..Default::default()
    };
    st.sync_dataset(&ds_with_test);
    assert_eq!(st.export_coco_split, Some(Split::Test));
    assert!(build_dataset_cli(&ds_with_test, &st).command.contains("--split test"));
    assert!(!build_dataset_cli(&ds_no_test, &st).command.contains("--split test"));

    st.sync_dataset(&ds_no_test);
    assert_eq!(st.export_coco_split, None);
    assert!(!build_dataset_cli(&ds_no_test, &st).command.contains("--split"));
}

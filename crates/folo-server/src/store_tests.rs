use super::*;
use folo_api::{DatasetIssue, IssueSeverity};

#[test]
fn issue_query_page_counts_and_pages_in_one_pass() {
    let make = |kind: &str, severity: IssueSeverity, file: &str| DatasetIssue {
        kind: kind.into(),
        severity,
        file: file.into(),
        line: None,
        message: String::new(),
        fix: None,
    };
    let all = [
        make("broken_label", IssueSeverity::Error, "a.txt"),
        make("clipped_box", IssueSeverity::Warning, "b.txt"),
        make("clipped_box", IssueSeverity::Warning, "c.txt"),
        make("clipped_box", IssueSeverity::Warning, "d.txt"),
        make("empty_image", IssueSeverity::Info, "e.jpg"),
    ];
    let mut idx = 0usize;
    let iter = std::iter::from_fn(|| {
        let item = all.get(idx)?;
        idx += 1;
        Some(item)
    });
    let page = IssueQuery {
        kind: Some("clipped_box".into()),
        severity: Some(IssueSeverity::Warning),
        offset: 1,
        limit: 1,
    }
    .page(iter);
    assert_eq!(
        (idx, page.total, page.issues.len(), page.issues[0].file.as_str()),
        (all.len(), 3, 1, "c.txt")
    );
    assert_eq!((page.counts.error, page.counts.warning, page.counts.info), (1, 3, 1));
    assert_eq!(
        [("broken_label", Some(&1)), ("clipped_box", Some(&3)), ("empty_image", Some(&1))]
            .map(|(k, v)| (page.counts.by_kind.get(k), v)),
        [(Some(&1), Some(&1)), (Some(&3), Some(&3)), (Some(&1), Some(&1))]
    );
}

#[test]
fn check_predict_workload_caps_tile_count_and_crop_bytes() {
    let tiled = |w, h, ov, batch| PredictOptions {
        tile: Some(TileConfig {
            tile_width: w,
            tile_height: h,
            overlap_x: ov,
            overlap_y: ov,
            tile_batch: batch,
            ..Default::default()
        }),
        tta: None,
    };
    assert_eq!(
        check_predict_workload(&tiled(32, 32, 0.0, 4), 640, Some((640, 640))).unwrap_err().body.code,
        "invalid_config"
    );
    let err = check_predict_workload(&tiled(4096, 4096, 0.5, 9), 640, Some((8192, 8192))).unwrap_err();
    assert_eq!(err.body.code, "invalid_config");
    assert!(err.body.message.contains("MiB"), "{}", err.body.message);
    check_predict_workload(&tiled(4096, 4096, 0.5, 4), 640, Some((8192, 8192))).unwrap();
}

#[test]
fn check_val_diag_config_enforces_bounds() {
    check_val_diag_config(&ValDiagConfig::default()).unwrap();
    for bad in [
        ValDiagConfig { worst: 0, ..Default::default() },
        ValDiagConfig { worst: MAX_VAL_DIAG_WORST + 1, ..Default::default() },
        ValDiagConfig { conf: -0.1, ..Default::default() },
        ValDiagConfig { conf: f32::NAN, ..Default::default() },
        ValDiagConfig { tp_iou: 1.1, ..Default::default() },
        ValDiagConfig { bg_iou: 0.6, tp_iou: 0.5, ..Default::default() },
    ] {
        let e = check_val_diag_config(&bad).unwrap_err();
        assert_eq!((e.status, e.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
    }
}

#[test]
fn check_export_axes_rejects_dynamic_axes_for_folo_f16() {
    let f16 = ExportSpec { format: folo_api::ExportFormat::FoloF16, onnx: folo_api::OnnxSwitches::default() };
    check_export_axes(&f16, DynamicAxes::STATIC).unwrap();
    let e = check_export_axes(&f16, DynamicAxes::BATCH).unwrap_err();
    assert_eq!((e.status, e.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));

    let onnx = ExportSpec { format: folo_api::ExportFormat::Onnx, onnx: folo_api::OnnxSwitches::default() };
    check_export_axes(&onnx, DynamicAxes::BATCH).unwrap();
    check_export_axes(&onnx, DynamicAxes::HW).unwrap();
}

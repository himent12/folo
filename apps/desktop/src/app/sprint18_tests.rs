//! Sprint 18 end-to-end tests: Playground per-class confidence thresholds, Models calibrated
//! thresholds CLI & Playground handoff, and Cloud spot preemption auto-resume status.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::api::mock::MockBackend;
use crate::api::{Backend, CloudPhase, RunStatus, Split};
use crate::app::Route;
use crate::app::test_helpers::{AppHarness, mk_batch_done, mk_scored};
use crate::screens::models::export_builder::{ModelCliMode, build_model_cli_with_arch};
use crate::screens::playground::{
    BatchQaFilter, CompareClassFilter, PlayBatchItem, PlayBatchSource, PlayBatchState,
    filter_detections_with_per_class,
};
use crate::screens::runs::{SpotRecoveryState, spot_recovery_status};

#[test]
fn playground_per_class_thresholds_drive_overlays_compare_batch_and_remap_on_model_switch() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.pick_play_model("m_44c0".into(), cx);
        t.play_conf = 0.40;
        t.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    h.settle();

    h.drive(|t, _, cx| {
        t.play_thresholds.expanded = true;
        t.set_play_class_conf(0, 0.85, cx);
        t.set_play_class_conf(1, 0.20, cx);
    });
    h.settle();
    h.read(|t| {
        assert_eq!(
            (t.play_thresholds.per_class.get(&0), t.play_thresholds.per_class.get(&1)),
            (Some(&0.85), Some(&0.20))
        );
        assert_eq!(
            (t.play_fetched_per_class.get(&0), t.play_fetched_per_class.get(&1)),
            (Some(&0.85), Some(&0.20))
        );
    });
    h.assert_keys(&[
        "play-per-class-toggle",
        "play-thr-import",
        "play-thr-copy",
        "play-thr-export",
        "play-thr-reset-all",
        "play-cls-thr-dec-0",
        "play-cls-thr-inc-0",
        "play-cls-thr-rst-0",
    ]);

    h.drive(|t, _, cx| {
        let cal: folo_vision::ThresholdCalibration =
            serde_json::from_str(&t.build_play_thresholds_export().unwrap().0).unwrap();
        cal.validate().unwrap();
        assert_eq!(cal.per_class.len(), 2);
        assert!((cal.global.best_conf - 0.40).abs() < 1e-4 && (cal.threshold_for(0) - 0.85).abs() < 1e-4);
        assert!((cal.threshold_for(1) - 0.20).abs() < 1e-4 && (cal.threshold_for(2) - 0.40).abs() < 1e-4);
        let val: serde_json::Value =
            serde_json::from_str(&t.build_play_export_json().unwrap().unwrap().0).unwrap();
        assert!(val.get("per_class_conf").is_some());
        t.set_play_compare(true, cx);
    });
    h.settle();
    h.notify(|t, _| {
        let val: serde_json::Value =
            serde_json::from_str(&t.build_play_export_json().unwrap().unwrap().0).unwrap();
        assert!(val["mode"] == "compare" && val["a"].get("per_class_conf").is_some());
        t.play_compare.class_filter = CompareClassFilter::OnlyA;
    });
    h.frame();

    h.drive(|t, _, cx| {
        assert!(!t.apply_play_thresholds_json("{not valid", cx) && t.play_thresholds.import_error.is_some());
        assert!(t.apply_play_thresholds_json(
            r#"{"default_conf": 0.30, "per_class": {"circle": 0.70, "star": 0.15}}"#,
            cx
        ));
        assert!(t.play_thresholds.import_error.is_none() && (t.play_conf - 0.30).abs() < 1e-6);
        assert_eq!(t.play_thresholds.per_class.len(), 2);
        assert_eq!(
            (t.play_thresholds.per_class.get(&0), t.play_thresholds.per_class.get(&3)),
            (Some(&0.70), Some(&0.15))
        );
    });

    let per_class = BTreeMap::from([(0u32, 0.90f32), (1u32, 0.15f32)]);
    let boxes = vec![
        mk_scored(0, "circle", 0.75, 0., 0., 10., 10.),
        mk_scored(1, "square", 0.20, 20., 20., 40., 40.),
    ];
    let kept = filter_detections_with_per_class(&boxes, 0.40, &per_class, None);
    assert!(kept.len() == 1 && kept[0].class == 1);

    let mut batch = PlayBatchState::default();
    for (name, b) in [("img_1.png", boxes), ("img_2.png", vec![])] {
        batch.items.push(PlayBatchItem {
            name: name.into(),
            source: PlayBatchSource::File(PathBuf::from(name)),
            status: mk_batch_done("m_44c0", 100, 100, 0.40, per_class.clone(), b),
        });
    }
    for (filter, want) in [
        (BatchQaFilter::WithDetections, vec![0]),
        (BatchQaFilter::Empty, vec![1]),
        (BatchQaFilter::ByClass(0), vec![]),
        (BatchQaFilter::ByClass(1), vec![0]),
    ] {
        batch.qa_filter = filter;
        assert_eq!(batch.filtered_indices(Some("m_44c0"), 0.70, None, 0.40, &per_class, None, true), want);
    }

    h.drive(|t, _, cx| {
        t.set_play_compare(false, cx);
        (t.play_conf, t.play_thresholds.per_class, t.play_class) = (0.40, per_class.clone(), None);
        t.play_batch = batch;
        t.play_batch.qa_filter = BatchQaFilter::All;
        let bj: serde_json::Value =
            serde_json::from_str(&t.build_play_batch_export_json().unwrap().unwrap().0).unwrap();
        assert!(
            bj.get("per_class_conf").is_some()
                && bj["total_detections"] == 1
                && bj["images"][0]["detections"][0]["name"] == "square"
        );
        let csv = t.build_play_batch_summary_csv().unwrap().0;
        assert!(csv.contains("square") && !csv.contains("circle"));

        t.play_conf = 0.70;
        t.reset_all_play_class_conf(cx);
        let exported = t.build_play_thresholds_export().unwrap().0;
        let cal: folo_vision::ThresholdCalibration = serde_json::from_str(&exported).unwrap();
        cal.validate().unwrap();
        assert!(
            !cal.is_empty()
                && (cal.global.best_conf - 0.70).abs() < 1e-4
                && (cal.threshold_for(0) - 0.70).abs() < 1e-4
        );
        assert!(
            t.apply_play_thresholds_json(&exported, cx)
                && (t.play_conf - 0.70).abs() < 1e-4
                && t.play_thresholds.per_class.is_empty()
        );

        (t.play_conf, t.play_target) = (0.50, None);
        let ov = BTreeMap::from([(0u32, 0.15f32)]);
        let (rc, rm, inc, fl) = t.play_predict_threshold_params(&ov);
        assert!((rc - 0.50).abs() < 1e-6 && rm.is_some() && inc && (fl - 0.50).abs() < 1e-6);
        t.store.features.retain(|f| f != crate::api::FEATURE_THRESHOLD_CALIBRATION);
        let (oc, om, oi, of) = t.play_predict_threshold_params(&ov);
        assert!((0.049..0.05).contains(&oc) && om.is_none() && !oi && (of - 0.50).abs() < 1e-6);

        assert!(!t.apply_play_thresholds_json(
            r#"{"global":{"best_conf":0,"best_f1":0,"precision":0,"recall":0},"macro_f1":0,"per_class":[]}"#,
            cx
        ));
        assert!((t.play_conf - 0.50).abs() < 1e-6 && t.play_thresholds.import_error.is_some());

        t.set_play_compare(true, cx);
        t.pick_play_model("m_44c0".into(), cx);
        t.set_play_class_conf(3, 0.95, cx);
        t.play_compare.pred_b_pending = true;
        let seq = t.play_compare.pred_b_seq;
        if let Some(id) = t
            .store
            .models
            .ready()
            .unwrap()
            .iter()
            .find(|m| !m.classes.iter().any(|c| c == "star"))
            .map(|m| m.id.clone())
        {
            t.pick_play_model(id, cx);
            assert!(t.play_compare.pred_b_seq > seq);
        }
        if let Some(id) = t
            .store
            .models
            .ready()
            .unwrap()
            .iter()
            .find(|m| !m.classes.iter().any(|c| c == "circle" || c == "square"))
            .map(|m| m.id.clone())
        {
            t.pick_play_model(id, cx);
            assert!(t.play_thresholds.per_class.is_empty());
        }
    });
}

#[test]
fn models_calibration_cli_and_playground_handoff_carry_calibrated_thresholds() {
    let mut h = AppHarness::open();
    let (mid, dsid) = h.read(|t| {
        let m = t.store.models.ready().unwrap().iter().find(|m| m.run_id.is_some()).unwrap();
        let dsid = t.store.run(m.run_id.as_deref().unwrap()).unwrap().config.dataset_id.clone();
        (m.id.clone(), dsid)
    });
    h.nav(Route::Model(mid.clone()));

    h.notify(|t, _| {
        assert!(t.store.supports_threshold_calibration());
        (t.model_cli.mode, t.model_cli.val_save_thresholds) = (ModelCliMode::Validate, true);
        let m = t.store.model(&mid).unwrap();
        let built = build_model_cli_with_arch(m, t.store.model_arch(m), Some("D:/data/shapes"), &t.model_cli);
        assert!(built.command.starts_with("folo val ") && built.command.contains("--save-thresholds "));
        t.focus.borrow_mut().clear();
    });
    h.frame();
    h.assert_keys(&[
        "pr-calibrate-thresholds",
        "pr-open-playground",
        "model-cli-val-split",
        "model-cli-save-thresholds",
    ]);

    h.drive(|t, _, cx| t.calibrate_model_thresholds(mid.clone(), dsid.clone(), Split::Val, cx));
    h.settle();
    let expected = h.read(|t| {
        let cal = t.store.calibrations.get(&mid).and_then(|l| l.ready()).expect("calibrated");
        cal.validate().unwrap();
        assert!(!cal.per_class.is_empty());
        cal.global.best_conf
    });
    h.assert_keys(&["pr-copy-thresholds"]);

    h.drive(|t, w, cx| t.open_model_in_playground(mid.clone(), true, w, cx));
    h.settle();
    h.read(|t| {
        assert_eq!((t.route.clone(), t.play_model.as_deref()), (Route::Playground, Some(mid.as_str())));
        assert!((t.play_conf - crate::screens::playground::round_conf(expected)).abs() < 1e-4);
        assert!(!t.play_thresholds.per_class.is_empty());
    });

    h.drive(|t, w, cx| {
        t.play_conf = 0.35;
        t.play_thresholds.per_class.clear();
        t.store
            .calibrations
            .insert(mid.clone(), crate::store::Load::Ready(folo_vision::ThresholdCalibration::default()));
        t.open_model_in_playground(mid.clone(), true, w, cx);
        assert!(t.play_conf > 0.05 && t.play_thresholds.per_class.is_empty());
    });
}

#[test]
fn cloud_spot_preemption_auto_resume_renders_cleanly_in_run_detail() {
    let api = Arc::new(MockBackend::with_cloud_runs(4180, true).cloud_preempted());
    let mut h = AppHarness::open_with(api.clone());
    h.drive(|t, w, cx| {
        t.cloud.providers = api.cloud_providers().into();
        t.cloud.connections = api.cloud_connections().into();
        t.cloud.instances = api.cloud_instances().into();
        t.navigate(Route::Run("run_c2e1".into()), w, cx);
    });
    h.settle();
    h.read(|t| {
        let r = t.store.run("run_c2e1").unwrap();
        let logs = t.store.logs.get("run_c2e1").and_then(|l| l.ready()).map(|h| h.lines.as_slice());
        let spot = spot_recovery_status(
            r,
            r.cloud.as_ref().unwrap(),
            true,
            logs,
            t.cloud.instances.ready().map(|v| v.as_slice()),
        );
        assert_eq!(
            (spot.state, spot.retries, spot.max_retries, spot.replaced_instances),
            (SpotRecoveryState::Recovered, 1, 3, 1)
        );
        assert!(spot.resume_epoch.is_some() && spot.banner().is_some() && spot.header_badge().is_some());
    });

    for (status, phase, err) in [
        (RunStatus::Queued, CloudPhase::Syncing, None),
        (
            RunStatus::Failed,
            CloudPhase::Released,
            Some((
                "cloud_instance_lost",
                "spot instance reclaimed; automatic checkpoint resume exhausted all 3 attempt(s) — the weights copied so far stay",
            )),
        ),
    ] {
        h.notify(|t, _| {
            if let Some(r) =
                t.store.runs.ready_mut().and_then(|rs| rs.iter_mut().find(|r| r.id == "run_c2e1"))
            {
                r.status = status;
                if let Some((code, msg)) = err {
                    (r.error_code, r.error) = (Some(code.into()), Some(msg.into()));
                }
                if let Some(c) = r.cloud.as_mut() {
                    c.phase = phase;
                }
            }
        });
        h.frame();
    }
}

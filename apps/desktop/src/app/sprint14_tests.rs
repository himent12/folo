//! End-to-end UI tests for Sprint 14 Desktop features: Model Detail Export & CLI Command Builder,
//! Dataset Class-Balance & Annotation Quality Strip, and Run Detail Validation Error Explorer.

use crate::api::{RunSamples, RunStatus, Split};
use crate::app::test_helpers::{AppHarness, mk_box, mk_sample, mk_scored};
use crate::app::{DsTab, Route, SampleView};
use crate::screens::models::export_builder::{CliExportFormat, ModelCliMode, PredictPrecision, QuantMethod};
use crate::screens::runs::{SampleErrorFilter, SampleSort};
use crate::store::Load;

#[test]
fn model_export_cli_builder_toggles_copies_and_triggers_server_export() {
    let mut h = AppHarness::open();
    let mid = h.drive(|t, w, cx| {
        let mut list = t.store.models.ready().unwrap().clone();
        list[0].path = Some("D:/folo/runs/demo/weights/best.folo".into());
        let id = list[0].id.clone();
        t.store.models = Load::Ready(list);
        t.navigate(Route::Model(id.clone()), w, cx);
        id
    });
    h.settle();

    for key in ["model-cli-dyn-batch", "model-cli-dyn-hw", "model-cli-decode", "model-cli-half"] {
        h.activate(key);
    }
    h.read(|t| {
        let c = &t.model_cli;
        assert!(c.onnx_dynamic_batch && c.onnx_dynamic_hw && c.onnx_decode && c.onnx_half);
    });

    let n = h.read(|t| t.toasts.len());
    h.activate("model-cli-copy");
    assert_eq!(
        (h.read(|t| t.toasts.len()), h.last_toast().as_deref()),
        (n + 1, Some("Copied export command"))
    );
    assert_eq!(
        h.clipboard(),
        "folo export --model D:/folo/runs/demo/weights/best.folo --format onnx --dynamic --decode --half"
    );

    let n = h.read(|t| t.toasts.len());
    h.activate("model-cli-server-export");
    h.read(|t| {
        let toast = t.toasts.last().unwrap();
        assert!(
            t.exporting.is_empty() && t.toasts.len() == n + 1 && toast.title.as_ref() == "Export complete"
        );
        assert!(toast.body.as_deref().is_some_and(|b| b.contains("-decoded-f16.onnx")));
    });

    h.notify(|t, _| {
        t.model_cli.mode = ModelCliMode::Predict;
        t.model_cli.predict_precision = PredictPrecision::F16;
    });
    h.frame();
    h.activate("model-cli-sahi");
    assert!(h.read(|t| t.model_cli.predict_sahi && !t.model_cli.predict_tta));
    h.activate("model-cli-tta");
    assert!(h.read(|t| t.model_cli.predict_tta && !t.model_cli.predict_sahi));
    h.activate("model-cli-track");
    assert!(h.read(|t| t.model_cli.predict_track));
    h.activate("model-cli-copy");
    assert_eq!(
        h.clipboard(),
        "folo predict --model D:/folo/runs/demo/weights/best.folo <images> --precision f16 --tta --track"
    );

    h.notify(|t, _| {
        t.model_cli.mode = ModelCliMode::Export;
        t.model_cli.export_format = CliExportFormat::Onnx;
        t.model_cli.onnx_decode = true;
        t.store.features.retain(|f| f != folo_api::FEATURE_EXPORT_ONNX_SWITCHES);
    });
    for _ in 0..3 {
        h.frame();
    }
    h.drive(|t, w, cx| {
        let fh = t.fh("model-cli-server-export-disabled", cx);
        assert!(fh.tab_stop && w.is_focus_mounted(&fh));
        t.model_cli.export_format = CliExportFormat::Int8Quantize;
        t.model_cli.quant_method = QuantMethod::MinMax;
        cx.notify();
    });
    h.frame();
    h.activate("model-cli-copy");
    assert_eq!(h.last_toast().as_deref(), Some("Copied quantize command"));
    let clip = h.clipboard();
    assert!(clip.starts_with("folo quantize --model D:/folo/runs/demo/weights/best.folo --data "));
    assert!(clip.ends_with("--method minmax --output D:/folo/runs/demo/weights/best-int8-minmax.folo"));
    assert_eq!(h.read(|t| t.route.clone()), Route::Model(mid));

    h.notify(|t, _| {
        t.model_cli.mode = ModelCliMode::Predict;
        t.model_cli.predict_precision = PredictPrecision::Int8;
        (t.model_cli.predict_tta, t.model_cli.predict_sahi, t.model_cli.predict_track) =
            (false, false, false);
    });
    h.frame();
    assert!(h.is_mounted("model-cli-predict-quant-method"));
    h.activate("model-cli-copy");
    assert_eq!(
        h.clipboard(),
        "folo predict --model D:/folo/runs/demo/weights/best-int8-minmax.folo <images> --precision int8"
    );
}

#[test]
fn dataset_balance_strip_jumps_to_rarest_class_and_empty_images() {
    let mut h = AppHarness::open();
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));

    h.notify(|t, cx| {
        let mut d = t.store.dataset.get(&ds).unwrap().ready().unwrap().clone();
        d.classes = vec!["circle".into(), "square".into(), "triangle".into()];
        let st = d.stats.as_mut().unwrap();
        (st.class_counts, st.boxes, st.empty_images) = (vec![450, 200, 15], 665, 6);
        t.store.dataset.insert(ds.clone(), Load::Ready(d));
        (t.ds_split, t.ds_img_dataset, t.ds_img_query, t.ds_tab) =
            (Some(Split::Val), Some(ds.clone()), "nonexistent-file".into(), DsTab::Statistics);
        t.ds_img_search.update(cx, |i, cx| i.set_text("nonexistent-file", cx));
    });
    h.frame();

    h.activate("ds-balance-rarest");
    h.read(|t| {
        assert_eq!(
            (t.ds_tab, t.class_filter(&ds), t.empty_only(&ds), t.ds_split),
            (DsTab::Images, Some(2), false, None)
        );
        assert!(t.img_query(&ds).is_empty());
    });

    h.notify(|t, _| t.ds_split = Some(Split::Val));
    h.frame();
    h.activate("ds-balance-rarest-pill");
    assert_eq!(h.read(|t| (t.class_filter(&ds), t.ds_split)), (Some(2), None));

    h.notify(|t, cx| {
        (t.ds_split, t.ds_img_query) = (Some(Split::Train), "only-train".into());
        t.ds_img_search.update(cx, |i, cx| i.set_text("only-train", cx));
    });
    h.frame();
    h.activate("ds-balance-empty-pill");
    h.read(|t| {
        assert_eq!(
            (t.ds_tab, t.empty_only(&ds), t.class_filter(&ds), t.ds_split),
            (DsTab::Images, true, None, None)
        );
        assert!(t.img_query(&ds).is_empty());
    });

    h.notify(|t, _| (t.ds_empty_of, t.ds_tab) = (None, DsTab::Statistics));
    h.frame();
    h.activate("ds-balance-empty");
    assert_eq!(h.read(|t| (t.ds_tab, t.empty_only(&ds))), (DsTab::Images, true));
}

#[test]
fn run_samples_error_explorer_filters_sorts_and_resets_on_navigation() {
    let mut h = AppHarness::open();
    let rid = h.read(|t| t.store.runs.ready().unwrap().iter().find(|r| r.epoch > 0).unwrap().id.clone());
    h.nav(Route::Run(rid.clone()));

    let clean = || {
        mk_sample(
            "ds_3b91",
            "img_clean",
            vec![mk_box(0, 10., 10., 110., 110.)],
            vec![mk_scored(0, "c0", 0.90, 10., 10., 110., 110.)],
        )
    };
    let samples = vec![
        clean(),
        mk_sample(
            "ds_3b91",
            "img_fn",
            vec![mk_box(0, 10., 10., 80., 80.), mk_box(1, 200., 200., 280., 280.)],
            vec![],
        ),
        mk_sample(
            "ds_3b91",
            "img_fp",
            vec![],
            vec![
                mk_scored(0, "c0", 0.85, 10., 10., 60., 60.),
                mk_scored(0, "c0", 0.70, 100., 10., 150., 60.),
                mk_scored(0, "c0", 0.40, 200., 10., 250., 60.),
            ],
        ),
    ];
    h.notify(|t, _| {
        t.store.samples.insert(rid.clone(), Load::Ready(RunSamples { epoch: 5, samples }));
    });
    h.frame();

    h.activate("smp-filter-fp");
    assert_eq!(h.read(|t| t.sample_error_filter), SampleErrorFilter::Fp);

    h.notify(|t, _| t.sample_conf = 0.95);
    h.frame();
    h.activate("smp-filter-reset");
    assert_eq!(h.read(|t| t.sample_error_filter), SampleErrorFilter::All);
    assert!(h.is_focused("smp-filter-all"));
    h.notify(|t, _| (t.sample_conf, t.sample_sort) = (0.25, SampleSort::WorstErrors));
    h.frame();

    let fp_two = vec![
        clean(),
        mk_sample("ds_3b91", "img_fp_one", vec![], vec![mk_scored(0, "c0", 0.80, 10., 10., 60., 60.)]),
        mk_sample(
            "ds_3b91",
            "img_fp_three",
            vec![],
            vec![
                mk_scored(0, "c0", 0.85, 10., 10., 60., 60.),
                mk_scored(0, "c0", 0.75, 80., 10., 130., 60.),
                mk_scored(0, "c0", 0.65, 150., 10., 200., 60.),
            ],
        ),
    ];
    h.drive(|t, w, cx| {
        t.store.samples.insert(rid.clone(), Load::Ready(RunSamples { epoch: 5, samples: fp_two }));
        (t.sample_error_filter, t.sample_sort) = (SampleErrorFilter::Fp, SampleSort::MostFp);
        t.open_sample("ds_3b91".into(), "img_fp_three".into(), rid.clone(), w, cx);
        t.store.samples.insert(rid.clone(), Load::Ready(RunSamples { epoch: 6, samples: vec![] }));
        let snap = t.inspector.as_ref().unwrap().sample_snapshot.as_ref().unwrap();
        let ids: Vec<_> = snap.samples.iter().map(|s| s.image_id.as_str()).collect();
        assert_eq!((snap.epoch, ids), (5, vec!["img_fp_three", "img_fp_one"]));
        t.step_inspector(1, cx);
        assert_eq!(t.inspector.as_ref().unwrap().want.as_deref(), Some("img_fp_one"));
        t.step_inspector(1, cx);
        assert_eq!(t.inspector.as_ref().unwrap().want.as_deref(), Some("img_fp_three"));
        t.close_inspector(w, cx);
    });

    h.drive(|t, w, cx| {
        (t.sample_error_filter, t.sample_sort) = (SampleErrorFilter::Fn, SampleSort::MostFn);
        t.navigate(Route::Runs, w, cx);
        assert_eq!((t.sample_error_filter, t.sample_sort), (SampleErrorFilter::All, SampleSort::Default));
    });
}

#[test]
fn playtest_r14_truth_mode_keeps_conf_slider_and_inspector_respects_predicted_view() {
    let mut h = AppHarness::open();
    let rid = h.read(|t| {
        t.store.runs.ready().unwrap().iter().find(|r| r.status == RunStatus::Completed).unwrap().id.clone()
    });
    h.nav(Route::Run(rid.clone()));

    h.notify(|t, _| t.sample_view = SampleView::Truth);
    h.frame();
    assert!(h.is_mounted("sample-conf"));

    let (ds, img) = h.read(|t| {
        let s = t.store.samples.get(&rid).and_then(|l| l.ready()).unwrap();
        let smp = s.samples.iter().find(|x| !x.truth.is_empty() && !x.pred.is_empty()).unwrap();
        (smp.dataset_id.clone(), smp.image_id.clone())
    });
    h.drive(|t, w, cx| {
        (t.sample_view, t.sample_conf) = (SampleView::Predictions, 0.25);
        t.open_sample(ds, img, rid.clone(), w, cx);
    });
    h.settle();
    h.settle();
    assert!(!h.is_mounted("insp-box-0") && h.is_mounted("insp-pred-0") && h.is_mounted("insp-sample-view"));

    h.focus_key("insp-sample-view");
    for (keys, view, has_box, has_pred) in [
        (&["left"][..], SampleView::Both, true, true),
        (&["right", "right"][..], SampleView::Truth, true, false),
    ] {
        for k in keys {
            h.press(k);
        }
        let got = h.read(|t| t.inspector.as_ref().and_then(|i| i.sample.as_ref()).map(|(_, v)| *v));
        assert_eq!(got, Some(view));
        assert_eq!((h.is_mounted("insp-box-0"), h.is_mounted("insp-pred-0")), (has_box, has_pred));
    }
    h.drive(|t, w, cx| t.close_inspector(w, cx));
}

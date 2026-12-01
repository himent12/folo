//! Stop and Resume on a run's page, cloned multi-GPU config handling, and remote/local export toasts.

use std::sync::Arc;

use super::test_helpers::AppHarness;
use super::{Route, ServerMode};
use crate::api::http::HttpBackend;
use crate::api::mock::MockBackend;
use crate::api::{
    ApiError, ApiResult, Backend, ExportResult, GpuInfo, Run, RunEvent, RunStatus, StatusEvent, Subscription,
};
use crate::store::Load;

const LIVE: &str = "run_a19f";

fn stop_toast(status: RunStatus, kept: bool, dequeued: bool) -> Option<(String, Option<&'static str>)> {
    let mut r: Run = Backend::run(&MockBackend::new(4200, true), LIVE).unwrap();
    (r.status, r.model_id) = (status, None);
    if !kept {
        r.best = None;
    }
    super::actions::stop_toast(&r, dequeued)
}

#[test]
fn stop_race_guards_stream_completion_stale_lists_active_reentry_and_toasts() {
    for with_earlier_list in [false, true] {
        let api = Arc::new(MockBackend::new(4200, true));
        let mut h = AppHarness::open_with(api.clone());
        let stop = api.hold("stop");
        let before = with_earlier_list.then(|| api.hold("runs"));
        let (end_l, after_l) = (api.hold("runs"), api.hold("runs"));
        let tx = h.step_held(1, |t, _, cx| {
            let (tx, rx) = std::sync::mpsc::channel();
            t.subscriptions.insert(LIVE.into(), Subscription::new(rx).0);
            t.stop_run(LIVE.into(), cx);
            tx
        });
        stop.wait_held();
        let held_n = if let Some(ref b) = before {
            h.step_held(2, |t, _, cx| t.refresh_runs(cx));
            b.wait_held();
            3
        } else {
            2
        };
        h.step_held(held_n, |t, _, cx| {
            if !with_earlier_list {
                assert_eq!(t.store.run(LIVE).unwrap().status, RunStatus::Stopping);
            }
            tx.send(RunEvent::Status(StatusEvent::new(RunStatus::Completed, None))).unwrap();
            t.drain_streams(cx);
        });
        if let Some(b) = before {
            end_l.wait_held();
            b.release();
            h.app.run_until_held(2);
        }
        stop.release();
        h.wait_for_held(&after_l, false, "stop's run list");
        let name = h.step_held(2, |t, _, _| {
            let r = t.store.run(LIVE).unwrap();
            let titles: Vec<_> = t.toasts.iter().map(|x| x.title.to_string()).collect();
            assert!(
                r.status == RunStatus::Completed
                    && !titles.iter().any(|x| x.starts_with("Stop"))
                    && (with_earlier_list || titles.contains(&format!("{} finished", r.name)))
            );
            r.name.clone()
        });
        drop((end_l, after_l));
        h.app.run_until_idle();
        if !with_earlier_list {
            assert_eq!(h.toast_titles(), [format!("{name} finished")]);
        }
    }

    let mut h = AppHarness::open();
    h.drive(|t, _, cx| t.stop_run(LIVE.into(), cx));
    h.read(|t| {
        let r = t.store.run(LIVE).unwrap();
        assert!(
            r.status == RunStatus::Stopped
                && t.toasts.len() == 1
                && (t.toasts[0].title.as_ref(), t.toasts[0].body.as_deref())
                    == (format!("Stopped {}", r.name).as_str(), Some("Last checkpoint kept."))
        );
    });

    for again in [RunStatus::Running, RunStatus::Queued] {
        let api = Arc::new(MockBackend::new(4200, true));
        let mut h = AppHarness::open_with(api.clone());
        let (stop, list) = (api.hold("stop"), api.hold("runs"));
        h.step_held(1, |t, _, cx| t.stop_run(LIVE.into(), cx));
        stop.wait_held();
        h.step_held(1, |t, _, _| {
            t.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.id == LIVE).unwrap().status = again
        });
        stop.release();
        h.wait_for_held(&list, false, "stop's run list");
        h.step_held(1, |t, _, _| assert!(t.store.run(LIVE).unwrap().status == again && t.toasts.is_empty()));
        drop(list);
        h.app.run_until_idle();
    }

    assert_eq!(
        stop_toast(RunStatus::Stopping, false, false),
        Some((
            "Stopping shapes-hard-m".into(),
            Some(
                "Finishing the current batch. No epoch had finished yet. Unless one finishes before it stops, nothing is saved."
            )
        ))
    );
    assert!(stop_toast(RunStatus::Stopping, true, false).unwrap().1.unwrap().contains("checkpoint is kept"));
    for (kept, deq, want) in [
        (true, false, Some("Last checkpoint kept.")),
        (false, false, None),
        (true, true, Some("It keeps what it trained so far.")),
        (false, true, None),
    ] {
        assert_eq!(stop_toast(RunStatus::Stopped, kept, deq).unwrap().1, want);
    }
    for status in [RunStatus::Completed, RunStatus::Failed, RunStatus::Running, RunStatus::Queued] {
        assert_eq!(stop_toast(status, true, false), None);
    }
}

#[test]
fn demo_data_offers_no_resume_and_says_why() {
    let mut h = AppHarness::open();
    assert!(h.read(|t| t.store.health.ready().is_some_and(|x| x.mock)));
    h.nav(Route::Run("run_0b5e".into()));
    h.assert_keys(&["run-resume-disabled"]);
    h.assert_no_keys(&["run-resume"]);
    h.notify_settle(|t, _| {
        let Load::Ready(health) = &mut t.store.health else { panic!("health") };
        health.mock = false;
    });
    h.assert_keys(&["run-resume"]);
}

#[test]
fn clone_config_preserves_gpu1_when_available_and_blocks_when_unavailable() {
    let mut h = AppHarness::open();
    h.settle();
    let mut cfg = h.read(|t| t.store.runs.ready().unwrap()[0].config.clone());
    cfg.device = "gpu:1".into();

    h.drive_frame({
        let cfg = cfg.clone();
        move |t, w, cx| {
            let sys = t.store.system.ready_mut().unwrap();
            let g0 = sys.gpus[0].clone();
            sys.gpus = vec![g0.clone(), GpuInfo { name: "RTX 4090 Secondary".into(), ..g0 }];
            t.open_new_run_from(&cfg, None, w, cx);
        }
    });
    h.drive(|t, w, cx| {
        assert!(t.nr_device_gone(cx).is_none() && t.form_config(cx).unwrap().device == "gpu:1");
        let mut est = t.form_config(cx).unwrap();
        est.name = "estimate".into();
        t.nr_estimate = Some((
            serde_json::to_string(&est).unwrap(),
            Load::Failed(ApiError::new("device_not_found", "GPU 1 has no backend")),
        ));
        assert!(t.nr_device_gone(cx).unwrap().contains("GPU 1"));
        t.submit_new_run(w, cx);
        assert!(!t.new_run.as_ref().unwrap().submitting);
    });

    for (raw, expected) in [
        ("gpu", "gpu:0"),
        ("cuda", "gpu:0"),
        ("CUDA:0", "gpu:0"),
        ("  CPU  ", "cpu"),
        ("", "auto"),
        ("CUDA:1", "gpu:1"),
    ] {
        let mut alias_cfg = cfg.clone();
        alias_cfg.device = raw.into();
        h.drive(move |t, w, cx| {
            t.nr_estimate = None;
            t.open_new_run_from(&alias_cfg, None, w, cx);
            assert!(t.nr_device_gone(cx).is_none() && t.form_config(cx).unwrap().device == expected);
        });
    }

    let runs_before = h.drive_frame(|t, w, cx| {
        t.store.system.ready_mut().unwrap().gpus.truncate(1);
        (t.store.last_gpu_count, t.nr_estimate, t.nr_estimate_last) = (Some(1), None, None);
        t.open_new_run_from(&cfg, None, w, cx);
        t.store.runs.ready().unwrap().len()
    });
    h.drive(|t, w, cx| {
        assert!(t.nr_device_gone(cx).unwrap().contains("GPU 1") && t.nr_estimate.is_none());
        t.submit_new_run(w, cx);
        assert!(!t.new_run.as_ref().unwrap().submitting);
        t.new_run.as_mut().unwrap().pick_device(0);
        assert!(
            t.nr_device_gone(cx).is_none()
                && t.form_config(cx).unwrap().device == "auto"
                && t.store.runs.ready().unwrap().len() == runs_before
        );

        let mut bad = cfg;
        bad.device = "mps".into();
        t.open_new_run_from(&bad, None, w, cx);
        assert!(t.nr_device_gone(cx).unwrap().contains("mps") && t.form_config(cx).unwrap().device == "mps");
    });
}

#[test]
fn remote_export_offers_download_and_local_export_offers_show_in_folder() {
    let remote_http = HttpBackend::new("http://192.168.1.50:7878");
    assert!(
        remote_http.is_remote()
            && !HttpBackend::new("http://127.0.0.1:7878").is_remote()
            && remote_http.export_download_url("mdl 1", "onnx").as_deref()
                == Some("http://192.168.1.50:7878/api/models/mdl%201/weights?format=onnx")
            && remote_http.export_download_url("mdl_1", "folo-f16").as_deref()
                == Some("http://192.168.1.50:7878/api/models/mdl_1/weights?format=f16")
    );

    struct ExportStub {
        inner: MockBackend,
        remote: bool,
        path: String,
        url: Option<String>,
    }
    macro_rules! fwd { ($($fn:ident($($a:ident : $t:ty),*) -> $r:ty;)*) => { $(fn $fn(&self $(, $a: $t)*) -> $r { self.inner.$fn($($a),*) })* }; }
    impl Backend for ExportStub {
        fwd! {
            describe() -> String; now() -> i64;
            health() -> ApiResult<crate::api::Health>; system() -> ApiResult<crate::api::SystemResponse>;
            datasets() -> ApiResult<Vec<crate::api::Dataset>>; dataset(id: &str) -> ApiResult<crate::api::Dataset>;
            images(id: &str, q: &crate::api::ImageQuery) -> ApiResult<crate::api::ImagePage>;
            image(d: &str, i: &str, t: Option<u32>) -> ApiResult<crate::api::ImageData>;
            models() -> ApiResult<Vec<crate::api::Model>>; model_eval(id: &str) -> ApiResult<crate::api::ModelEval>;
            runs() -> ApiResult<Vec<Run>>; run(id: &str) -> ApiResult<Run>;
            create_run(c: crate::api::TrainConfig) -> ApiResult<Run>; stop_run(id: &str) -> ApiResult<Run>;
            delete_run(id: &str) -> ApiResult<()>; delete_dataset(id: &str, f: bool) -> ApiResult<()>;
            metrics(id: &str) -> ApiResult<crate::api::RunMetrics>; samples(id: &str, e: Option<u32>) -> ApiResult<crate::api::RunSamples>;
            logs(id: &str) -> ApiResult<crate::api::RunLogs>; events(id: &str) -> ApiResult<Subscription>;
            predict(req: &crate::api::PredictRequest) -> ApiResult<crate::api::PredictResponse>;
        }
        fn export_model(&self, _: &str, _: &str) -> ApiResult<ExportResult> {
            Ok(ExportResult { path: self.path.clone(), bytes: 4096 })
        }
        fn is_remote(&self) -> bool {
            self.remote
        }
        fn export_download_url(&self, _: &str, _: &str) -> Option<String> {
            self.url.clone()
        }
    }

    let mut h = AppHarness::open();
    let dir = folo_test_support::TestDir::new("export-local");
    let local_file = dir.path().join("round4.onnx");
    std::fs::write(&local_file, b"onnx").unwrap();
    for (remote, path, url, expected_action) in [
        (
            true,
            "/srv/folo/exports/round4.onnx".to_string(),
            "http://gpu-box:7878/api/models/m1/weights?format=onnx",
            "Download",
        ),
        (
            false,
            local_file.to_string_lossy().into_owned(),
            "http://127.0.0.1:7878/api/models/m1/weights?format=onnx",
            "Show in folder",
        ),
    ] {
        let p = path.clone();
        h.drive_frame(move |t, _, cx| {
            t.toasts.clear();
            t.set_backend(
                Arc::new(ExportStub {
                    inner: MockBackend::new(4200, true),
                    remote,
                    path: p,
                    url: Some(url.into()),
                }),
                ServerMode::Local,
                cx,
            );
            t.export_model("m1".into(), "onnx", cx);
        });
        h.read(|t| {
            let toast = t.toasts.last().unwrap();
            assert!(
                (toast.title.as_ref(), toast.action.as_ref().map(|(l, _)| l.as_ref()))
                    == ("Export complete", Some(expected_action))
                    && (!remote || toast.body.as_deref().unwrap_or("").starts_with(&path))
            );
        });
    }
}

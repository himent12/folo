//! Run actions (stop races & toasts, demo resume guard, clone config, multi-GPU clone config,
//! remote/local export toasts), deterministic headless live-run render, and Multi-Run Comparison
//! (`Route::RunCompare`).

use std::sync::Arc;
use std::time::Duration;

use folo_ui::Primitive;

use super::test_helpers::{AppHarness, delegate_backend_core, is_ready, mock, rect_of};
use super::{Route, Section, ServerMode};
use crate::api::http::HttpBackend;
use crate::api::mock::MockBackend;
use crate::api::{
    ApiError, ApiResult, Backend, ExportResult, GpuInfo, Health, Optimizer, ResolvedOptimizer, Run, RunEvent,
    RunStatus, StatusEvent, SystemResponse,
};
use crate::screens::runs::compare_data::{
    CompareMapMetric, CompareXAxis, RUN_COMPARE_MAX, default_compare_runs, hyperparam_rows, same_dataset,
};
use crate::screens::runs::{compare_best_badge_label, compare_legend_scope};
use crate::store::Load;
use crate::theme::Mode;

const LIVE: &str = "run_a19f";

fn stop_toast(status: RunStatus, kept: bool, dequeued: bool) -> Option<(String, Option<&'static str>)> {
    let mut r: Run = Backend::run(&MockBackend::new(4200, true), LIVE).unwrap();
    (r.status, r.model_id) = (status, None);
    if !kept {
        r.best = None;
    }
    super::actions::stop_toast(&r, dequeued)
}

fn wide_paths(h: &mut AppHarness) -> Vec<(f32, f32, f32, f32)> {
    h.scene()
        .primitives
        .iter()
        .filter_map(|p| match p {
            Primitive::Path(path) => {
                let (x0, y0, x1, y1) = rect_of(path.bounds);
                (x1 - x0 > 120.).then_some((x0, y0, x1 - x0, y1 - y0))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn stop_race_guards_stream_completion_stale_lists_active_reentry_and_toasts() {
    for with_earlier_list in [false, true] {
        let (api, mut h) = AppHarness::open_mock();
        let stop = api.hold("stop");
        let before = with_earlier_list.then(|| api.hold("runs"));
        let (end_l, after_l) = (api.hold("runs"), api.hold("runs"));
        let tx = h.step_held(1, |t, _, cx| {
            let tx = t.add_run_stream(LIVE);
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
            assert!(r.status == RunStatus::Completed && !titles.iter().any(|x| x.starts_with("Stop")));
            assert!(with_earlier_list || titles.contains(&format!("{} finished", r.name)));
            r.name.clone()
        });
        h.release((end_l, after_l));
        if !with_earlier_list {
            assert_eq!(h.toast_titles(), [format!("{name} finished")]);
        }
    }

    let mut h = AppHarness::open();
    h.drive(|t, _, cx| t.stop_run(LIVE.into(), cx));
    h.read(|t| {
        let r = t.store.run(LIVE).unwrap();
        assert_eq!(
            (r.status, t.toasts.len(), t.toasts[0].title.as_ref(), t.toasts[0].body.as_deref()),
            (RunStatus::Stopped, 1, format!("Stopped {}", r.name).as_str(), Some("Last checkpoint kept."))
        );
    });

    for again in [RunStatus::Running, RunStatus::Queued] {
        let (api, mut h) = AppHarness::open_mock();
        let (stop, list) = (api.hold("stop"), api.hold("runs"));
        h.step_held(1, |t, _, cx| t.stop_run(LIVE.into(), cx));
        stop.wait_held();
        h.step_held(1, |t, _, _| t.run_item_mut(LIVE).status = again);
        stop.release();
        h.wait_for_held(&list, false, "stop's run list");
        h.step_held(1, |t, _, _| assert!(t.store.run(LIVE).unwrap().status == again && t.toasts.is_empty()));
        h.release(list);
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
fn demo_resume_disabled_clone_gpu1_aliases_and_remote_local_export_toasts() {
    // 1. Demo data offers no Resume and enables it once health.mock is false.
    let mut h = AppHarness::open();
    h.check(|t| t.store.health.ready().is_some_and(|x| x.mock));
    h.nav(Route::Run("run_0b5e".into()));
    h.assert_keys(&["run-resume-disabled"]);
    h.assert_no_keys(&["run-resume"]);
    h.notify_settle(|t, _| t.store.health.ready_mut().unwrap().mock = false);
    h.assert_keys(&["run-resume"]);

    // 2. Clone config preserves gpu:1 when available, resolves aliases, and blocks unavailable devices.
    let mut h = AppHarness::open();
    h.settle();
    let mut cfg = h.read(|t| t.run_list()[0].config.clone());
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
        let err = Load::Failed(ApiError::new("device_not_found", "GPU 1 has no backend"));
        t.nr_estimate = Some((serde_json::to_string(&est).unwrap(), err));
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
        t.run_list().len()
    });
    h.drive(|t, w, cx| {
        assert!(t.nr_device_gone(cx).unwrap().contains("GPU 1") && t.nr_estimate.is_none());
        t.submit_new_run(w, cx);
        assert!(!t.new_run.as_ref().unwrap().submitting);
        t.new_run.as_mut().unwrap().pick_device(0);
        assert!(t.nr_device_gone(cx).is_none() && t.form_config(cx).unwrap().device == "auto");
        assert_eq!(t.run_list().len(), runs_before);
        let mut bad = cfg;
        bad.device = "mps".into();
        t.open_new_run_from(&bad, None, w, cx);
        assert!(t.nr_device_gone(cx).unwrap().contains("mps") && t.form_config(cx).unwrap().device == "mps");
    });

    // 3. Remote export offers Download; local export offers Show in folder.
    let remote_http = HttpBackend::new("http://192.168.1.50:7878");
    assert!(remote_http.is_remote() && !HttpBackend::new("http://127.0.0.1:7878").is_remote());
    assert_eq!(
        remote_http.export_download_url("mdl 1", "onnx").as_deref(),
        Some("http://192.168.1.50:7878/api/models/mdl%201/weights?format=onnx")
    );
    assert_eq!(
        remote_http.export_download_url("mdl_1", "folo-f16").as_deref(),
        Some("http://192.168.1.50:7878/api/models/mdl_1/weights?format=f16")
    );
    struct ExportStub {
        inner: MockBackend,
        remote: bool,
        path: String,
        url: Option<String>,
    }
    impl Backend for ExportStub {
        delegate_backend_core!();
        fn health(&self) -> ApiResult<Health> {
            self.inner.health()
        }
        fn system(&self) -> ApiResult<SystemResponse> {
            self.inner.system()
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
            let stub =
                ExportStub { inner: MockBackend::new(4200, true), remote, path: p, url: Some(url.into()) };
            t.set_backend(Arc::new(stub), ServerMode::Local, cx);
            t.export_model("m1".into(), "onnx", cx);
        });
        h.read(|t| {
            let toast = t.toasts.last().unwrap();
            assert_eq!(
                (toast.title.as_ref(), toast.action.as_ref().map(|(l, _)| l.as_ref())),
                ("Export complete", Some(expected_action))
            );
            assert!(!remote || toast.body.as_deref().unwrap_or("").starts_with(&path));
        });
    }
}

#[test]
fn run_compare_routing_pinning_hyperparams_controls_tooltips_and_viewports() {
    assert_eq!(
        (Route::parse("runs-compare"), Route::parse("run-compare"), Route::RunCompare.section()),
        (Some(Route::RunCompare), Some(Route::RunCompare), Section::Runs)
    );

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::Runs);
    h.assert_keys(&["runs-compare", "runs-select-cmp"]);
    let all_runs = h.read(|t| t.run_list().to_vec());
    assert!(all_runs.len() >= 3);

    h.drive_settle(|t, _, cx| {
        t.run_compare.select_mode = true;
        t.toggle_run_compare_pin(all_runs[0].id.clone(), cx);
        t.toggle_run_compare_pin(all_runs[1].id.clone(), cx);
        assert_eq!(t.run_compare.ids, [all_runs[0].id.clone(), all_runs[1].id.clone()]);
        t.toggle_run_compare_pin(all_runs[0].id.clone(), cx);
        assert_eq!(t.run_compare.ids, [all_runs[1].id.clone()]);
        for r in all_runs.iter().take(RUN_COMPARE_MAX + 2) {
            if !t.run_compare.ids.contains(&r.id) {
                t.toggle_run_compare_pin(r.id.clone(), cx);
            }
        }
        assert!(t.run_compare.ids.len() <= RUN_COMPARE_MAX);
    });
    h.drive_settle(|t, w, cx| {
        t.open_run_compare(None, w, cx);
        assert_eq!((&t.route, t.parent_route()), (&Route::RunCompare, Some(Route::Runs)));
    });
    let prior = h.read(|t| t.run_compare.styles.slot(&t.run_compare.ids[1]));
    assert_eq!(prior, 1);
    let (second_id, removed_id) = h.drive_settle(|t, _, cx| {
        let ids = t.run_compare.ids.clone();
        assert!(ids.len() >= 2);
        let second = ids[1].clone();
        t.run_compare_make_baseline(&second, cx);
        assert_eq!(t.run_compare.ids[0], second);
        let last = t.run_compare.ids.last().unwrap().clone();
        t.run_compare_remove(&last, cx);
        assert_eq!(t.run_compare.ids.len(), ids.len() - 1);
        (second, last)
    });
    assert_eq!(h.read(|t| t.run_compare.styles.slot(&second_id)), prior);
    h.assert_keys(&["run-cmp-add"]);
    h.drive_settle(|t, _, cx| {
        t.run_compare_add(removed_id.clone(), cx);
        assert!(t.run_compare.ids.contains(&removed_id) && t.run_compare.ids[0] == second_id);
    });
    h.open_palette();
    h.check(|t| {
        t.palette.as_ref().unwrap().shown.iter().any(|(g, s)| *g == "Actions" && s == "Compare runs")
    });
    h.close_palette();

    let target = all_runs.last().unwrap().id.clone();
    h.nav(Route::Run(target.clone()));
    h.assert_keys(&["run-compare"]);
    h.drive_settle(|t, w, cx| {
        t.open_run_compare(Some(&target), w, cx);
        assert_eq!(
            (&t.route, t.run_compare.ids.first().map(String::as_str)),
            (&Route::RunCompare, Some(target.as_str()))
        );
    });
    if let Some(del_id) = h.read(|t| {
        t.run_list()
            .iter()
            .find(|r| !r.status.is_active() && t.run_compare.ids.contains(&r.id))
            .map(|r| r.id.clone())
    }) {
        h.delete_run(&del_id);
        h.settle();
        h.check(|t| !t.run_compare.ids.contains(&del_id));
    }

    // Pure compare data helpers: default runs, hyperparam canonicalization, badge/scope labels.
    let runs = mock().runs().unwrap();
    let defaults = default_compare_runs(&runs, None);
    assert!(defaults.len() >= 2 && defaults.len() <= RUN_COMPARE_MAX);
    let selected: Vec<_> =
        defaults.iter().filter_map(|id| runs.iter().find(|r| &r.id == id).cloned()).collect();
    let rows = hyperparam_rows(&selected, |r| r.config.dataset_id.clone(), |m| m.to_string());
    assert!(["Architecture", "Learning rate", "Batch"].iter().all(|l| rows.iter().any(|r| r.label == *l)));
    let _ = same_dataset(&selected);
    let (mut r_a, mut r_b) = (selected[0].clone(), selected[0].clone());
    (r_a.config.dataset_id, r_b.config.dataset_id) = ("ds_one".into(), "ds_two".into());
    (r_a.config.lr0, r_a.config.optimizer, r_a.resolved) = (0.01_f32, Optimizer::Sgd, None);
    (r_b.config.lr0, r_b.config.optimizer) = (0.01_f32, Optimizer::Sgd);
    if let Some(res) = r_b.resolved.as_mut() {
        (res.lr0, res.optimizer) = (0.01_f64, ResolvedOptimizer::Sgd);
    }
    let canon = hyperparam_rows(&[r_a, r_b], |_| "same-name".into(), |m| m.to_string());
    let ds_row = canon.iter().find(|r| r.label == "Dataset").unwrap();
    assert!(ds_row.differs && ds_row.off_base == [false, true]);
    assert!(!canon.iter().find(|r| r.label == "Learning rate").unwrap().differs);
    assert!(!canon.iter().find(|r| r.label == "Optimizer").unwrap().differs);
    assert_eq!(
        (
            compare_best_badge_label(true),
            compare_best_badge_label(false),
            compare_legend_scope(None, true),
            compare_legend_scope(Some(0.5), true),
            compare_legend_scope(Some(f32::NAN), true),
            compare_legend_scope(None, false),
            compare_legend_scope(Some(0.5), false),
        ),
        ("best", "best in dataset", Some("latest"), Some("cursor"), Some("latest"), None, None)
    );

    // Viewport matrix: memoized loss Arc, mixed-dataset tooltip stability, controls, partial failure retry, external delete.
    for (w, ht, mode) in [(960., 620., Mode::Dark), (1120., 780., Mode::Light), (1280., 800., Mode::Dark)] {
        let mut h = AppHarness::open_keys(w, ht, mode);
        h.drive_settle(|t, w, cx| t.open_run_compare(None, w, cx));

        let ptr =
            |t: &super::FoloApp| t.run_compare.loss_cache.as_ref().map(|(_, v)| Arc::as_ptr(&v[0]) as usize);
        let p0 = h.drive_settle(|t, _, cx| {
            let p = ptr(t);
            (t.run_compare.hover, t.run_compare.hover_on) = (Some(0.45), Some("cmp-loss"));
            cx.notify();
            p
        });
        assert!(p0.is_some() && p0 == h.read(ptr));

        h.notify_settle(|t, _| {
            let runs = t.run_list_mut();
            for (i, r) in runs.iter_mut().take(RUN_COMPARE_MAX).enumerate() {
                r.device = if i % 2 == 0 {
                    "NVIDIA GeForce RTX 4080 SUPER (16 GB)"
                } else {
                    "AMD Ryzen 9 7950X (32 threads)"
                }
                .into();
            }
            let chosen: Vec<_> = runs.iter().take(RUN_COMPARE_MAX).cloned().collect();
            assert!(!same_dataset(&chosen));
            t.run_compare.ids = chosen.into_iter().map(|r| r.id).collect();
            (t.run_compare.show_identical, t.run_compare.hover, t.run_compare.hover_on) = (true, None, None);
        });
        let paths0 = wide_paths(&mut h);
        assert!(!paths0.is_empty());
        let (x, y, pw, ph) = paths0[0];
        h.hover(x + pw * 0.5, y + ph * 0.5);
        h.settle();
        h.check(|t| t.run_compare.hover.is_some() && t.run_compare.hover_on.is_some());
        let paths1 = wide_paths(&mut h);
        assert_eq!(paths0.len(), paths1.len());
        assert!(paths0.iter().zip(&paths1).all(|(a, b)| (a.1 - b.1).abs() < 0.5));

        let fid = h.drive_settle(|t, _, cx| {
            let c = &mut t.run_compare;
            (c.map_metric, c.x_axis) = (CompareMapMetric::Map50, CompareXAxis::Progress);
            (c.loss_part, c.loss_smooth, c.loss_log_y, c.show_identical) = (1, false, true, true);
            c.pinned_run = c.ids.first().cloned();
            let fid = c.ids[1].clone();
            t.store
                .run_data
                .insert(fid.clone(), Load::Failed(ApiError::new("not_found", "Metrics file unreadable")));
            cx.notify();
            fid
        });
        h.assert_keys(&[&format!("run-cmp-mretry-{fid}")]);
        h.drive_settle(|t, _, cx| {
            t.store.run_data.remove(&fid);
            t.ensure_run_data(&fid, cx);
        });
        h.check(|t| is_ready(&t.store.run_data, &fid));

        h.drive_settle(|t, _, cx| {
            let live = t.run_list().to_vec();
            let mut ids: Vec<_> = live.iter().take(3).map(|r| r.id.clone()).collect();
            ids.push("run_deleted_externally".into());
            t.run_compare.ids = ids;
            let fourth = live[3].id.clone();
            t.toggle_run_compare_pin(fourth.clone(), cx);
            assert!(t.run_compare.ids.contains(&fourth) && t.run_compare.ids.len() == RUN_COMPARE_MAX);
            for id in t.run_compare.ids.clone() {
                t.run_compare_remove(&id, cx);
            }
        });
        h.check(|t| t.run_compare.ids.is_empty());
        h.assert_keys(&["run-cmp-empty-back"]);
    }

    // Clone config from completed/stopped runs prefills batch/imgsz into New Run.
    let mut h = AppHarness::open();
    for status in [RunStatus::Completed, RunStatus::Stopped] {
        let run = h.drive_settle(|t, w, cx| {
            let r = t.run_list_mut().iter_mut().find(|r| r.status == status).unwrap();
            (r.config.batch, r.config.imgsz) = (12, 512);
            let run = r.clone();
            (t.new_run, t.new_run_draft) = (None, None);
            t.clear_focus();
            t.navigate(Route::Run(run.id.clone()), w, cx);
            run
        });
        h.assert_keys(&["run-clone-cfg"]);
        h.activate_enter("run-clone-cfg");
        h.drive(|t, _, cx| {
            let c = t.form_config(cx).unwrap();
            assert_eq!(
                (c.dataset_id, c.arch, c.epochs, c.batch, c.imgsz),
                (run.config.dataset_id, run.config.arch, run.config.epochs, 12, 512)
            );
        });
    }

    // Headless live-run render is byte-identical across runs.
    let _rm = crate::ui::override_reduce_motion_for_test(false);
    let render_once = || {
        let mut h = AppHarness::open_scaled(Arc::new(MockBackend::new(40, true)), 1280., 800., 1.5);
        let rid =
            h.read(|t| t.run_list().iter().find(|r| r.status == RunStatus::Running).unwrap().id.clone());
        h.nav(Route::Run(rid.clone()));
        let init = h.app.frame(h.window.into()).pixels.clone();
        h.notify_frame(|t, _| {
            assert_eq!(t.store.run(&rid).unwrap().status, RunStatus::Running);
            let hist = t.run_data_of(&rid);
            assert!(!hist.metrics.steps.is_empty() && hist.metrics.steps.len() < 512);
            let mut next = *hist.metrics.steps.last().unwrap();
            next.step += 1;
            let l = &mut next.loss;
            (l.box_, l.cls, l.dfl, l.total) = (l.box_ * 0.25, l.cls * 0.25, l.dfl * 0.25, l.total * 0.25);
            t.store.apply(&rid, RunEvent::Step(next));
        });
        h.advance(Duration::from_millis(80));
        let mid = h.app.frame(h.window.into()).pixels.clone();
        h.advance(Duration::from_millis(300));
        let settled = h.app.frame(h.window.into()).pixels.clone();
        (init, mid, settled)
    };
    let (a, b) = (render_once(), render_once());
    assert!(!a.1.is_empty() && a.1 != a.0 && a.1 != a.2 && a == b);
}

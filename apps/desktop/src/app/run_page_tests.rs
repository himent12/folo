//! A run's page: history on completion, cloud phases/billing/instances, validation samples, and logs.

use std::sync::Arc;

use folo_ui::px;

use super::test_helpers::{AppHarness, down_err};
use super::{FoloApp, LogFilter, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{
    ApiError, BestEpoch, CloudInstanceStatus, CloudPhase, Epoch, LogLevel, LogLine, Loss, RunCloud, RunEvent,
    RunLogs, RunMetrics, RunStatus, StatusEvent, ValMetrics,
};
use crate::cloud::{PhaseState, panel_cost, panel_warning, phase_states};
use crate::store::{Load, RunData};

fn mk_epoch(epoch: u32, map50: f32, map50_95: f32) -> Epoch {
    let train_loss = Loss { box_: 0.5, cls: 0.5, dfl: 0.5, total: 1.5 };
    let val = ValMetrics {
        map50,
        map50_95,
        precision: 0.7,
        recall: 0.7,
        best_f1_conf: Some(0.4),
        per_class: Vec::new(),
    };
    Epoch { epoch, train_loss, val, duration_s: 1.0 }
}
fn cloud_run(t: &FoloApp) -> RunCloud {
    t.store.runs.ready().unwrap().iter().find(|r| r.id == "run_c2e1").unwrap().cloud.clone().unwrap()
}
fn running_id(t: &FoloApp) -> String {
    t.store.runs.ready().unwrap().iter().find(|r| r.status == RunStatus::Running).unwrap().id.clone()
}
fn log_line(t: &str, level: LogLevel, message: &str) -> LogLine {
    LogLine { t: t.into(), level, message: message.into() }
}

#[test]
fn run_history_on_completion_supersedes_held_and_failed_reads_and_draws_retry() {
    let mut h = AppHarness::open();
    let id = h.drive(|t, _, cx| {
        let id = t.store.runs.ready().unwrap().iter().find(|r| !r.status.is_active()).unwrap().id.clone();
        t.ensure_run_data(&id, cx);
        id
    });
    let all = h.read(|t| t.store.api.metrics(&id).unwrap().steps.len());
    h.drive(|t, _, cx| {
        let Some(Load::Ready(d)) = t.store.run_data.get_mut(&id) else { panic!("loaded") };
        d.metrics.steps = d.metrics.steps.iter().step_by(5).cloned().collect();
        t.run_ended(&id, RunStatus::Completed, cx);
    });
    assert_eq!(
        h.read(|t| t.store.run_data.get(&id).and_then(|l| l.ready()).unwrap().metrics.steps.len()),
        all
    );

    for fail_final in [false, true] {
        let api = Arc::new(MockBackend::new(4200, true));
        let mut h = AppHarness::open_with(api.clone());
        let held = api.hold("metrics run_52e8");
        h.step_held(1, |t, _, cx| t.ensure_run_data("run_52e8", cx));
        held.wait_held();
        if fail_final {
            api.fail_metrics_once();
        }
        let key = ("run_52e8".to_string(), "metrics");
        let (asked, final_read) = h.update(|t, _, cx| {
            let asked = t.history_tickets.get(&key).copied();
            t.run_ended("run_52e8", RunStatus::Completed, cx);
            (asked, t.history_tickets.get(&key).copied())
        });
        assert_ne!(asked, final_read);
        drop(held);
        h.app.run_until_idle();
        assert!(h.read(|t| matches!(t.store.run_data.get("run_52e8"), Some(Load::Failed(_)) if fail_final)
            || matches!(t.store.run_data.get("run_52e8"), Some(Load::Ready(_)) if !fail_final)));
    }

    let mut h = AppHarness::open();
    h.nav(Route::Run("run_52e8".into()));
    h.assert_no_keys(&["per-class-retry"]);
    h.notify_frame(|t, _| {
        t.store.run_data.insert("run_52e8".into(), Load::Failed(down_err()));
    });
    h.assert_keys(&["run-data-retry", "per-class-retry"]);
}

#[test]
fn a_cloud_run_that_failed_uploading_did_not_train() {
    use PhaseState::*;
    let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4200, true)));
    h.read(|t| {
        let mut r = t.store.runs.ready().unwrap().iter().find(|r| r.cloud.is_some()).unwrap().clone();
        let mut c = r.cloud.clone().unwrap();
        let marks = |c: &RunCloud, r: &crate::api::Run| -> Vec<PhaseState> {
            phase_states(c, r, false).into_iter().map(|(_, s)| s).collect()
        };
        c.phase = CloudPhase::Released;
        for (ended_in, status, code, want) in [
            (
                Some(CloudPhase::Syncing),
                RunStatus::Failed,
                Some("cloud_sync_failed"),
                [Done, Done, Failed, Skipped, Skipped, Done, Done],
            ),
            (
                Some(CloudPhase::Collecting),
                RunStatus::Failed,
                Some("cloud_sync_failed"),
                [Done, Done, Done, Done, Failed, Done, Done],
            ),
            (
                Some(CloudPhase::Collecting),
                RunStatus::Failed,
                Some("cloud_instance_lost"),
                [Done, Done, Done, Done, Failed, Done, Done],
            ),
            (
                Some(CloudPhase::Collecting),
                RunStatus::Failed,
                Some("oom"),
                [Done, Done, Done, Failed, Done, Done, Done],
            ),
            (
                Some(CloudPhase::Booting),
                RunStatus::Stopped,
                None,
                [Done, Skipped, Skipped, Skipped, Skipped, Done, Done],
            ),
            (None, RunStatus::Stopped, None, [Done, Done, Done, Done, Done, Done, Done]),
        ] {
            (c.ended_in, r.status, r.error_code) = (ended_in, status, code.map(str::to_string));
            assert_eq!(marks(&c, &r), want);
        }
        c.phase = CloudPhase::Training;
        assert_eq!(marks(&c, &r), [Done, Done, Done, Now, Next, Next, Next]);

        let provider = t.provider_name(&c.provider);
        r.device = format!("{} at {provider}", c.offer.gpu);
        let said = t.cloud_device(&r, &c);
        assert!(
            said == format!("{provider} · {}", crate::ui::device_label(&c.offer.gpu))
                && !said.contains(" at ")
        );
    });
}

#[test]
fn cloud_instance_billing_warnings_silent_worker_and_ledger_reconciliation() {
    use PhaseState::*;
    let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_trouble()));
    h.drive(|t, _, cx| t.ensure_cloud(cx));
    h.drive(|t, _, _| {
        let r = t.store.runs.ready().unwrap().iter().find(|r| r.id == "run_c2e1").unwrap().clone();
        let c = r.cloud.clone().unwrap();
        let i = t.released_instance(&c).unwrap().clone();
        let marks: Vec<_> = phase_states(&c, &r, true).into_iter().map(|(_, s)| s).collect();
        assert!(c.phase == CloudPhase::Released && i.status.is_alive() && marks[5..] == [Now, Next]);

        let w = panel_warning(&c, true, false, 0).unwrap();
        assert!(w.1 == "Termination not confirmed: the instance may still be billed." && w.2);
        let inst_cost = crate::ui::fmt_cost(i.cost_usd.unwrap());
        assert_eq!(panel_cost(&c, Some(&i), false), format!("{inst_cost} so far"));
        let mut gone = i;
        gone.status = CloudInstanceStatus::Terminated;
        assert!(
            panel_cost(&c, Some(&gone), false) == inst_cost && panel_warning(&c, false, false, 0).is_none()
        );

        assert_eq!(
            panel_warning(&c, false, true, 0).unwrap().1,
            "Could not check that the instance is terminated."
        );
        let usd = crate::ui::fmt_cost(c.cost_usd.unwrap());
        assert_eq!(
            (panel_cost(&c, None, true), panel_cost(&c, None, false)),
            (format!("{usd} so far"), usd.clone())
        );
        let mut own = c.clone();
        own.offer.price_per_hour = None;
        assert_eq!(panel_cost(&own, None, true), "not billed");

        t.cloud.instances = Load::Loading;
        assert!(
            t.released_instance_unverified(&c)
                && !t.released_instance_unknown(&c)
                && panel_cost(&c, None, true) == format!("{usd} so far")
        );
    });

    let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_silent()));
    h.read(|t| {
        let c = cloud_run(t);
        assert_eq!(c.phase, CloudPhase::Training);
        let since = c.unanswered_since.as_deref().and_then(crate::api::time::parse).unwrap();
        let (mark, words, to_settings) = panel_warning(&c, false, false, since).unwrap();
        let at = crate::api::time::local_deadline(since, since);
        assert!(
            (mark, to_settings) == ("icons/wifi-off.svg", false)
                && words == format!("The worker has not answered since {at}. FOLO keeps asking; the run may still be training or waiting there.")
                && panel_warning(&c, true, true, since).unwrap().0 == "icons/wifi-off.svg"
        );
    });

    let api = Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_trouble());
    let mut h = AppHarness::open_with(api.clone());
    h.drive(|t, _, _| {
        t.cloud.instances = Load::Ready(Vec::new());
        let c = cloud_run(t);
        assert!(
            !t.instance_alive()
                && t.instances_missing()
                && t.released_instance_unverified(&c)
                && !t.released_instance_unknown(&c)
        );
    });
    api.fail_instances_once();
    h.drive(|t, _, cx| t.refresh_instances(cx));
    h.read(|t| assert!(t.instances_missing() && t.released_instance_unknown(&cloud_run(t))));
    h.drive(|t, _, cx| t.refresh_instances(cx));
    h.drive(|t, _, _| {
        let c = cloud_run(t);
        assert!(
            t.released_instance(&c).unwrap().status.is_alive()
                && !t.released_instance_unverified(&c)
                && !t.instances_missing()
        );
        t.cloud.instances = Load::Ready(Vec::new());
        assert!(!t.instances_missing() && !t.released_instance_unverified(&c));
    });

    let held = api.hold("instances");
    h.step_held(1, |t, _, cx| t.refresh_instances(cx));
    held.wait_held();
    h.step_held(1, |t, _, cx| t.refresh_instances(cx));
    h.update(|t, _, _| {
        assert!(t.cloud.instances.ready().is_some_and(|l| !l.is_empty()));
        t.cloud.instances = Load::Ready(Vec::new());
    });
    drop(held);
    h.app.run_until_idle();
    assert!(h.read(|t| t.cloud.instances.ready().is_some_and(Vec::is_empty)));
}

#[test]
fn validation_samples_start_at_every_prediction_the_server_keeps() {
    let mut h = AppHarness::open();
    h.read(|t| assert!(t.sample_conf == crate::screens::runs::SAMPLE_CONF.0 && t.sample_conf == 0.25));
}

#[test]
fn log_filtering_copy_empty_state_retry_and_cached_scroll_to_bottom() {
    let mut h = AppHarness::open();
    let id = "run_52e8";
    h.nav(Route::Run(id.into()));

    let lines = vec![
        log_line("2026-11-10T10:00:00Z", LogLevel::Info, "loaded dataset"),
        log_line("2026-11-10T10:00:01Z", LogLevel::Warn, "slow dataloader"),
        log_line("2026-11-10T10:00:02Z", LogLevel::Error, "CUDA out of memory"),
        log_line("2026-11-10T10:00:03Z", LogLevel::Info, "memory check ok"),
    ];
    h.notify_frame(|t, _| t.store.install_logs(id, Ok(RunLogs { lines, total: 4 })));

    for (query, filter, want_n, must_have, must_not, toast) in [
        ("", LogFilter::All, 4, &["loaded dataset", "CUDA out of memory"][..], &[][..], "Copied 4 log lines"),
        (
            "MEMORY",
            LogFilter::All,
            2,
            &["CUDA out of memory", "memory check ok"][..],
            &["loaded dataset"][..],
            "Copied 2 matching log lines",
        ),
        (
            "MEMORY",
            LogFilter::Error,
            1,
            &["ERR CUDA out of memory"][..],
            &[][..],
            "Copied 1 matching log line",
        ),
    ] {
        h.drive(|t, _, cx| {
            t.log_filter = filter;
            t.log_search.update(cx, |i, cx| i.set_text(query, cx));
            t.copy_log(id, cx);
        });
        let clip = h.clipboard();
        assert_eq!(clip.lines().count(), want_n);
        assert!(must_have.iter().all(|s| clip.contains(s)), "{clip}");
        assert!(must_not.iter().all(|s| !clip.contains(s)), "{clip}");
        assert_eq!(h.last_toast().as_deref(), Some(toast));
    }

    h.notify_frame(|t, cx| {
        t.log_search.update(cx, |i, cx| i.set_text("no-such-token", cx));
        t.focus.borrow_mut().clear();
    });
    h.assert_keys(&["log-clear-filters"]);
    h.assert_no_keys(&["log-copy"]);
    h.drive(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        assert!(t.log_filter == LogFilter::All && t.log_search.read(cx).text().is_empty());
    });

    h.nav(Route::Run(id.into()));
    h.notify_frame(|t, _| {
        t.store.install_logs(id, Ok(RunLogs { lines: Vec::new(), total: 0 }));
        t.focus.borrow_mut().clear();
    });
    h.assert_no_keys(&["log-clear-filters", "log-copy"]);
    h.drive(|t, _, cx| {
        t.log_filter = LogFilter::Warn;
        t.log_search.update(cx, |i, cx| i.set_text("spike", cx));
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Mock, cx);
        assert!(t.log_filter == LogFilter::All && t.log_search.read(cx).text().is_empty());
    });

    h.nav(Route::Run(id.into()));
    h.notify_frame(|t, _| {
        t.hold_loading = true;
        t.store
            .samples
            .insert(id.into(), Load::Failed(ApiError::new("server_unreachable", "samples timeout")));
        t.store.logs.insert(id.into(), Load::Failed(ApiError::new("server_unreachable", "logs timeout")));
        t.focus.borrow_mut().clear();
    });
    h.assert_keys(&["run-samples-retry", "run-logs-retry"]);
    h.drive(|t, _, _| t.hold_loading = false);
    h.activate_enter("run-samples-retry");
    h.settle();
    assert!(h.read(|t| t.store.samples.get(id).is_some_and(|l| l.ready().is_some())));
    h.activate_enter("run-logs-retry");
    h.settle();
    assert!(h.read(|t| t.store.logs.get(id).is_some_and(|l| l.ready().is_some())));

    let (run_a, run_b) = h.read(|t| {
        let runs = t.store.runs.ready().unwrap();
        (runs[0].id.clone(), runs[1].id.clone())
    });
    let mk_logs = |p: &str, n: usize| RunLogs {
        lines: (0..n)
            .map(|i| {
                log_line(
                    &format!("2026-11-10T10:{:02}:{:02}Z", i / 60, i % 60),
                    LogLevel::Info,
                    &format!("{p} {i}"),
                )
            })
            .collect(),
        total: n as u64,
    };
    h.drive_settle(|t, w, cx| {
        t.store.install_logs(&run_a, Ok(mk_logs("A", 3)));
        t.store.install_logs(&run_b, Ok(mk_logs("B", 120)));
        t.navigate(Route::Run(run_a), w, cx);
    });
    h.nav(Route::Run(run_b));
    h.read(|t| {
        let (max, y) = (t.log_scroll.max_offset().height, -t.log_scroll.offset().y);
        assert!(max > px(100.) && t.log_follow && max - y < px(8.));
    });
}

#[test]
fn validation_samples_staleness_waiting_live_refresh_and_evaluated_epoch_fallbacks() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let held = api.hold("samples run_52e8");
    h.step_held(1, |t, _, cx| {
        t.sample_epoch = Some(5);
        t.ensure_samples("run_52e8", cx);
    });
    held.wait_held();
    h.update(|t, w, cx| t.navigate(Route::Runs, w, cx));
    drop(held);
    h.app.run_until_idle();
    h.read(|t| assert!(t.sample_epoch.is_none() && !t.store.samples.contains_key("run_52e8")));

    let mut h = AppHarness::open();
    let id = h.drive(|t, _, _| {
        let r =
            t.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.status == RunStatus::Running).unwrap();
        (r.epoch, r.best) = (1, None);
        let (id, spe) = (r.id.clone(), r.steps_per_epoch);
        t.store.run_data.insert(
            id.clone(),
            Load::Ready(RunData::new(RunMetrics { steps: Vec::new(), epochs: Vec::new() }, spe)),
        );
        t.store.samples.remove(&id);
        t.store.samples_stale.remove(&id);
        id
    });
    h.nav(Route::Run(id.clone()));
    h.read(|t| {
        assert!(t.evaluated_epoch(t.store.run(&id).unwrap()) == 0 && !t.store.samples.contains_key(&id))
    });
    h.notify_settle(|t, _| {
        t.store
            .samples
            .insert(id.clone(), Load::Failed(ApiError::new("not_found", "no samples for epoch 0")));
        t.store.apply(&id, RunEvent::Epoch(mk_epoch(1, 0.5, 0.3)));
    });
    assert!(h.read(|t| t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())));

    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let id = h.read(running_id);
    h.nav(Route::Run(id.clone()));
    assert!(h.read(|t| t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())));
    let hold_key: &'static str = Box::leak(format!("samples {id}").into_boxed_str());
    let held = api.hold(hold_key);
    h.update(|t, _, cx| {
        t.store.apply(&id, RunEvent::Epoch(mk_epoch(99, 0.8, 0.55)));
        cx.notify();
    });
    h.frame();
    h.app.run_until_held(1);
    held.wait_held();
    h.frame();
    h.update(|t, _, _| {
        assert!(
            t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())
                && t.focus.borrow().contains_key("smp-0")
        )
    });
    drop(held);
    h.app.run_until_idle();
    h.frame();
    h.read(|t| {
        assert!(
            t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())
                && !t.store.samples_stale.contains(&id)
        )
    });

    let mut h = AppHarness::open();
    h.drive(|t, _, _| {
        let mut r = t.store.runs.ready().unwrap()[0].clone();
        t.store.run_data.remove(&r.id);
        t.store.samples.remove(&r.id);
        (r.status, r.epoch) = (RunStatus::Running, 0);
        t.store.run_data.insert(
            r.id.clone(),
            Load::Ready(RunData::new(
                RunMetrics { steps: Vec::new(), epochs: vec![mk_epoch(1, 0.5, 0.3)] },
                10,
            )),
        );
        assert_eq!(t.evaluated_epoch(&r), 1);
        t.store.run_data.remove(&r.id);
        for (status, epoch, best_ep, expected) in [
            (RunStatus::Queued, 0, Some(BestEpoch { epoch: 5, map50_95: 0.4 }), 0),
            (RunStatus::Failed, 1, None, 0),
            (RunStatus::Stopped, 0, None, 0),
            (RunStatus::Stopped, 3, None, 3),
            (RunStatus::Completed, 10, Some(BestEpoch { epoch: 1, map50_95: 0.4 }), 10),
            (RunStatus::Running, 10, Some(BestEpoch { epoch: 1, map50_95: 0.4 }), 9),
        ] {
            (r.status, r.epoch, r.best) = (status, epoch, best_ep);
            assert_eq!(t.evaluated_epoch(&r), expected);
        }
    });
    let id = h.read(running_id);
    h.nav(Route::Run(id.clone()));
    h.notify_settle(|t, _| {
        t.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.id == id).unwrap().epoch = 0;
        t.store.samples.insert(id.clone(), Load::Loading);
        t.store.apply(&id, RunEvent::Epoch(mk_epoch(5, 0.7, 0.45)));
        assert!(t.store.run(&id).unwrap().epoch == 5 && t.store.samples_stale.contains(&id));
        t.store.samples.insert(id.clone(), Load::Failed(ApiError::new("not_found", "stale epoch failed")));
    });
    assert!(h.read(|t| t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())));

    h.notify_settle(|t, _| {
        t.store.samples_refreshing.insert(id.clone());
        t.store.apply(&id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
        assert!(t.store.samples_stale.contains(&id));
    });
    h.read(|t| {
        assert!(
            !t.store.samples_stale.contains(&id)
                && !t.store.samples_refreshing.contains(&id)
                && !t.store.samples_refresh_error.contains_key(&id)
                && t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())
        )
    });

    h.notify_frame(|t, _| {
        t.store
            .samples_refresh_error
            .insert(id.clone(), ApiError::new("server_unreachable", "refresh timed out"));
        t.focus.borrow_mut().clear();
    });
    h.assert_keys(&["smp-0", "run-samples-retry"]);
    h.drive_frame(|t, _, cx| t.retry_samples(&id, cx));
    h.read(|t| {
        assert!(
            !t.store.samples_refresh_error.contains_key(&id)
                && t.store.samples.get(&id).is_some_and(|l| l.ready().is_some())
        )
    });
}

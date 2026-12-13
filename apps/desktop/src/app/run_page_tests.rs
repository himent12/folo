//! Run detail page: history completion/retry, cloud phases/billing/spot preemption, logs,
//! validation samples & error explorer, charts keyboard cursor/toggles, and Per class painting.

use std::sync::Arc;

use folo_ui::px;

use super::test_helpers::{
    AppHarness, api_err, down_err, err_load, glyphs_in, is_ready, mk_box, mk_sample, mk_scored, px_rect,
    rect_of, sp,
};
use super::{FoloApp, LogFilter, Route, SampleView, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{
    Backend, BestEpoch, CloudInstanceStatus, CloudPhase, Epoch, LogLevel, LogLine, Loss, RunCloud, RunEvent,
    RunLogs, RunMetrics, RunSamples, RunStatus, StatusEvent, ValMetrics,
};
use crate::cloud::{PhaseState, panel_cost, panel_warning, phase_states};
use crate::screens::runs::{SampleErrorFilter, SampleSort, SpotRecoveryState, spot_recovery_status};
use crate::store::{Load, RunData};
use crate::theme::Mode;

const RUN: &str = "run_52e8";

#[test]
fn run_history_completion_supersedes_held_reads_draws_retry_and_memory_diagnostic() {
    let mut h = AppHarness::open();
    let id = h.act(|t, cx| {
        let id = t.run_list().iter().find(|r| !r.status.is_active()).unwrap().id.clone();
        t.ensure_run_data(&id, cx);
        id
    });
    let all = h.read(|t| t.store.api.metrics(&id).unwrap().steps.len());
    h.act(|t, cx| {
        let Load::Ready(d) = t.store.run_data.get_mut(&id).unwrap() else { panic!("loaded") };
        d.metrics.steps = d.metrics.steps.iter().step_by(5).cloned().collect();
        t.run_ended(&id, RunStatus::Completed, cx);
    });
    h.check_eq(|t| t.run_data_of(&id).metrics.steps.len(), all);

    for fail_final in [false, true] {
        let (api, mut h) = AppHarness::open_mock();
        let held = h.hold_step(&api, "metrics run_52e8", |t, _, cx| t.ensure_run_data(RUN, cx));
        if fail_final {
            api.fail_metrics_once();
        }
        let key = (RUN.to_string(), "metrics");
        let (asked, final_read) = h.upd_cx(|t, cx| {
            let asked = t.history_tickets.get(&key).copied();
            t.run_ended(RUN, RunStatus::Completed, cx);
            (asked, t.history_tickets.get(&key).copied())
        });
        assert_ne!(asked, final_read);
        h.release(held);
        h.check(|t| matches!(t.store.run_data.get(RUN), Some(Load::Failed(_))) == fail_final);
        h.check(|t| t.run_data_ready(RUN) == !fail_final);
    }

    let mut h = AppHarness::on(Route::Run(RUN.into()));
    h.assert_no_keys(&["per-class-retry"]);
    h.mutate_frame(|t| {
        t.store.run_data.insert(RUN.into(), Load::Failed(down_err()));
    });
    h.assert_keys(&["run-data-retry", "per-class-retry"]);

    let mut h = AppHarness::at_on(960., 620., Route::Run("run_e4f0".into()));
    h.assert_keys(&["run-retry-cfg", "run-error-details"]);
    for want in [Some("run_e4f0"), None] {
        h.activate_settle("run-error-details");
        h.check(|t| t.run_error_details.as_deref() == want);
    }
}

#[test]
fn cloud_instance_link_phases_billing_warnings_silent_worker_ledger_and_spot_preemption() {
    use CloudPhase as CP;
    use PhaseState::*;
    use RunStatus as RS;
    let crun = |t: &FoloApp| t.run_of("run_c2e1").cloud.clone().unwrap();

    let api = Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_trouble());
    let mut h = AppHarness::open_api_keys(api, 960., 620., Mode::Dark);
    h.nav(Route::Run("run_c2e1".into()));
    let id = h.read(|t| crun(t).instance_id.unwrap());
    h.activate_settle("cloud-instance");
    h.check(|t| t.route == Route::Settings && t.page_scroll_y() > 0.);
    h.assert_focused(&format!("cloud-run-{id}"));
    h.nav(Route::Overview);
    h.drive_settle(|t, w, cx| t.open_cloud_settings(Some("no-longer-listed".into()), w, cx));
    h.assert_focused("set-jump-Cloud");
    h.check(|t| t.cloud.reveal_instance.is_none() && t.page_scroll_y() > 0.);

    let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4200, true)));
    h.read(|t| {
        let mut r = t.run_list().iter().find(|r| r.cloud.is_some()).unwrap().clone();
        let mut c = r.cloud.clone().unwrap();
        let marks = |c: &RunCloud, r: &crate::api::Run| -> Vec<PhaseState> {
            phase_states(c, r, false).into_iter().map(|(_, s)| s).collect()
        };
        c.phase = CP::Released;
        for (ended_in, status, code, want) in [
            (
                Some(CP::Syncing),
                RS::Failed,
                Some("cloud_sync_failed"),
                [Done, Done, Failed, Skipped, Skipped, Done, Done],
            ),
            (
                Some(CP::Collecting),
                RS::Failed,
                Some("cloud_sync_failed"),
                [Done, Done, Done, Done, Failed, Done, Done],
            ),
            (
                Some(CP::Collecting),
                RS::Failed,
                Some("cloud_instance_lost"),
                [Done, Done, Done, Done, Failed, Done, Done],
            ),
            (Some(CP::Collecting), RS::Failed, Some("oom"), [Done, Done, Done, Failed, Done, Done, Done]),
            (Some(CP::Booting), RS::Stopped, None, [Done, Skipped, Skipped, Skipped, Skipped, Done, Done]),
            (None, RS::Stopped, None, [Done, Done, Done, Done, Done, Done, Done]),
        ] {
            (c.ended_in, r.status, r.error_code) = (ended_in, status, code.map(str::to_string));
            assert_eq!(marks(&c, &r), want);
        }
        c.phase = CP::Training;
        assert_eq!(marks(&c, &r), [Done, Done, Done, Now, Next, Next, Next]);

        let prov = t.provider_name(&c.provider);
        r.device = format!("{} at {prov}", c.offer.gpu);
        let said = t.cloud_device(&r, &c);
        assert!(
            said == format!("{prov} · {}", crate::ui::device_label(&c.offer.gpu)) && !said.contains(" at ")
        );
    });

    let api = Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_trouble());
    let mut h = AppHarness::open_with(api.clone());
    h.act(|t, cx| t.ensure_cloud(cx));
    h.act(|t, _| {
        let r = t.run_of("run_c2e1").clone();
        let c = r.cloud.clone().unwrap();
        let i = t.released_instance(&c).unwrap().clone();
        let marks: Vec<_> = phase_states(&c, &r, true).into_iter().map(|(_, s)| s).collect();
        assert!(c.phase == CP::Released && i.status.is_alive() && marks[5..] == [Now, Next]);

        let w = panel_warning(&c, true, false, 0).unwrap();
        assert!(w.1 == "Termination not confirmed: the instance may still be billed." && w.2);
        let inst_cost = crate::ui::fmt_cost(i.cost_usd.unwrap());
        assert_eq!(panel_cost(&c, Some(&i), false), format!("{inst_cost} so far"));
        let mut gone = i.clone();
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
        own.provider = "colab".into();
        assert_eq!(
            (panel_cost(&own, None, false), panel_cost(&own, Some(&i), true)),
            ("Compute units".into(), "Compute units".into())
        );

        t.cloud.instances = Load::Loading;
        assert!(t.released_instance_unverified(&c) && !t.released_instance_unknown(&c));
        assert_eq!(panel_cost(&c, None, true), format!("{usd} so far"));
    });

    let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_silent()));
    h.read(|t| {
        let c = crun(t);
        assert_eq!(c.phase, CP::Training);
        let mut run = t.run_of("run_c2e1").clone();
        assert!(t.store.run_is_stale(&run));
        run.cloud.as_mut().unwrap().unanswered_since = None;
        assert!(!t.store.run_is_stale(&run));
        let since = c.unanswered_since.as_deref().and_then(crate::api::time::parse).unwrap();
        let (mark, words, to_settings) = panel_warning(&c, false, false, since).unwrap();
        let at = crate::api::time::local_deadline(since, since);
        assert_eq!((mark, to_settings), ("icons/wifi-off.svg", false));
        assert_eq!(words, format!("The worker has not answered since {at}. FOLO keeps asking; the run may still be training or waiting there."));
        assert_eq!(panel_warning(&c, true, true, since).unwrap().0, "icons/wifi-off.svg");
    });

    let mut h = AppHarness::open_with(api.clone());
    h.act(|t, _| {
        t.cloud.instances = Load::Ready(Vec::new());
        let c = crun(t);
        assert!(!t.instance_alive() && t.instances_missing());
        assert!(t.released_instance_unverified(&c) && !t.released_instance_unknown(&c));
    });
    api.fail_instances_once();
    h.act(|t, cx| t.refresh_instances(cx));
    h.check(|t| t.instances_missing() && t.released_instance_unknown(&crun(t)));
    h.act(|t, cx| t.refresh_instances(cx));
    h.act(|t, _| {
        let c = crun(t);
        assert!(t.released_instance(&c).unwrap().status.is_alive() && !t.released_instance_unverified(&c));
        assert!(!t.instances_missing());
        t.cloud.instances = Load::Ready(Vec::new());
        assert!(!t.instances_missing() && !t.released_instance_unverified(&c));
    });
    let held = h.hold_step(&api, "instances", |t, _, cx| t.refresh_instances(cx));
    h.step_cx(1, |t, cx| t.refresh_instances(cx));
    h.upd(|t| {
        assert!(t.cloud.instances.ready().is_some_and(|l| !l.is_empty()));
        t.cloud.instances = Load::Ready(Vec::new());
    });
    h.release(held);
    h.check(|t| t.cloud.instances.ready().is_some_and(Vec::is_empty));

    let api = Arc::new(MockBackend::with_cloud_runs(4180, true).cloud_preempted());
    let mut h = AppHarness::open_with(api.clone());
    h.drive_settle(|t, w, cx| {
        t.cloud.providers = api.cloud_providers().into();
        t.cloud.connections = api.cloud_connections().into();
        t.cloud.instances = api.cloud_instances().into();
        t.navigate(Route::Run("run_c2e1".into()), w, cx);
    });
    h.read(|t| {
        let r = t.run_of("run_c2e1");
        let logs = t.store.logs.get("run_c2e1").and_then(|l| l.ready()).map(|h| h.lines.as_slice());
        let s = spot_recovery_status(
            r,
            r.cloud.as_ref().unwrap(),
            true,
            logs,
            t.cloud.instances.ready().map(Vec::as_slice),
            Some(t.cloud.preemption.ready().copied().flatten().unwrap()),
        );
        assert_eq!(
            (s.state, s.retries, s.max_retries, s.replaced_instances),
            (SpotRecoveryState::Recovered, 1, 3, 1)
        );
        assert!(s.resume_epoch.is_some() && s.banner().is_some() && s.header_badge().is_some());
    });
    let exhausted = (
        "cloud_instance_lost",
        "spot instance reclaimed; automatic checkpoint resume exhausted all 3 attempt(s) — the weights copied so far stay",
    );
    for (status, phase, err) in [(RS::Queued, CP::Syncing, None), (RS::Failed, CP::Released, Some(exhausted))]
    {
        h.mutate_frame(|t| {
            let r = t.run_item_mut("run_c2e1");
            r.status = status;
            if let Some((code, msg)) = err {
                (r.error_code, r.error) = (Some(code.into()), Some(msg.into()));
            }
            if let Some(c) = r.cloud.as_mut() {
                c.phase = phase;
            }
        });
    }
}

#[test]
fn log_filtering_copy_empty_state_retry_and_cached_scroll_to_bottom() {
    let ll = |t: &str, level, msg: &str| LogLine { t: t.into(), level, message: msg.into() };
    let mut h = AppHarness::on(Route::Run(RUN.into()));
    let lines = vec![
        ll("2026-11-10T10:00:00Z", LogLevel::Info, "loaded dataset"),
        ll("2026-11-10T10:00:01Z", LogLevel::Warn, "slow dataloader"),
        ll("2026-11-10T10:00:02Z", LogLevel::Error, "CUDA out of memory"),
        ll("2026-11-10T10:00:03Z", LogLevel::Info, "memory check ok"),
    ];
    h.mutate_frame(|t| t.store.install_logs(RUN, Ok(RunLogs { lines, total: 4 })));

    for (q, filter, want_n, has, not_has, toast) in [
        ("", LogFilter::All, 4, &["loaded dataset", "CUDA out of memory"][..], &[][..], "Copied 4 log lines"),
        (
            "MEMORY",
            LogFilter::All,
            2,
            &["CUDA out of memory", "memory check ok"],
            &["loaded dataset"],
            "Copied 2 matching log lines",
        ),
        ("MEMORY", LogFilter::Error, 1, &["ERR CUDA out of memory"], &[], "Copied 1 matching log line"),
    ] {
        h.act(|t, cx| {
            t.log_filter = filter;
            t.set_text(&t.log_search, q, cx);
            t.copy_log(RUN, cx);
        });
        let clip = h.clipboard();
        assert_eq!(clip.lines().count(), want_n);
        assert!(has.iter().all(|s| clip.contains(s)) && not_has.iter().all(|s| !clip.contains(s)), "{clip}");
        h.assert_last_toast(toast);
    }

    h.notify_frame(|t, cx| {
        t.set_text(&t.log_search, "no-such-token", cx);
        t.clear_focus();
    });
    h.assert_keys(&["log-clear-filters"]);
    h.assert_no_keys(&["log-copy"]);
    h.drive(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        assert!(t.log_filter == LogFilter::All && t.text_of(&t.log_search, cx).is_empty());
    });

    h.nav(Route::Run(RUN.into()));
    h.mutate_frame(|t| {
        t.store.install_logs(RUN, Ok(RunLogs { lines: Vec::new(), total: 0 }));
        t.clear_focus();
    });
    h.assert_no_keys(&["log-clear-filters", "log-copy"]);
    h.act(|t, cx| {
        t.log_filter = LogFilter::Warn;
        t.set_text(&t.log_search, "spike", cx);
        t.set_mock_backend(ServerMode::Mock, cx);
        assert!(t.log_filter == LogFilter::All && t.text_of(&t.log_search, cx).is_empty());
    });

    h.nav(Route::Run(RUN.into()));
    h.mutate_frame(|t| {
        t.hold_loading = true;
        t.store.samples.insert(RUN.into(), err_load("server_unreachable", "samples timeout"));
        t.store.logs.insert(RUN.into(), err_load("server_unreachable", "logs timeout"));
        t.clear_focus();
    });
    h.assert_keys(&["run-samples-retry", "run-logs-retry"]);
    h.act(|t, _| t.hold_loading = false);
    for (btn, check_logs) in [("run-samples-retry", false), ("run-logs-retry", true)] {
        h.activate_enter(btn);
        h.settle();
        h.check(|t| if check_logs { is_ready(&t.store.logs, RUN) } else { t.samples_ready(RUN) });
    }

    let (run_a, run_b) = h.read(|t| (t.run_list()[0].id.clone(), t.run_list()[1].id.clone()));
    let mk_logs = |p: &str, n: usize| RunLogs {
        lines: (0..n)
            .map(|i| {
                ll(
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
fn validation_samples_staleness_waiting_live_refresh_evaluated_epoch_and_error_explorer() {
    let mk_ep = |epoch, map50, map50_95| Epoch {
        epoch,
        duration_s: 1.0,
        train_loss: Loss { box_: 0.5, cls: 0.5, dfl: 0.5, total: 1.5 },
        val: ValMetrics {
            map50,
            map50_95,
            precision: 0.7,
            recall: 0.7,
            best_f1_conf: Some(0.4),
            per_class: Vec::new(),
        },
    };
    let pbox = |score, x| mk_scored(0, "c0", score, x, 10., x + 50., 60.);
    let put_smp = |t: &mut FoloApp, rid: &str, epoch, samples| {
        t.store.samples.insert(rid.into(), Load::Ready(RunSamples { epoch, samples }));
    };

    let (api, mut h) = AppHarness::open_mock();
    h.check(|t| t.sample_conf == crate::screens::runs::SAMPLE_CONF.0 && t.sample_conf == 0.25);
    let held = h.hold_step(&api, "samples run_52e8", |t, _, cx| {
        t.sample_epoch = Some(5);
        t.ensure_samples(RUN, cx);
    });
    h.update(|t, w, cx| t.navigate(Route::Runs, w, cx));
    h.release(held);
    h.check(|t| t.sample_epoch.is_none() && !t.store.samples.contains_key(RUN));

    let mut h = AppHarness::open();
    let id = h.act(|t, _| {
        let r = t.run_list_mut().iter_mut().find(|r| r.status == RunStatus::Running).unwrap();
        (r.epoch, r.best) = (1, None);
        let (id, spe) = (r.id.clone(), r.steps_per_epoch);
        let empty = RunData::new(RunMetrics { steps: Vec::new(), epochs: Vec::new() }, spe);
        t.store.run_data.insert(id.clone(), Load::Ready(empty));
        t.store.samples.remove(&id);
        t.store.samples_stale.remove(&id);
        id
    });
    h.nav(Route::Run(id.clone()));
    h.check(|t| t.evaluated_epoch(t.run_of(&id)) == 0 && !t.store.samples.contains_key(&id));
    h.mutate_settle(|t| {
        t.store.samples.insert(id.clone(), err_load("not_found", "no samples for epoch 0"));
        t.store.apply(&id, RunEvent::Epoch(mk_ep(1, 0.5, 0.3)));
    });
    h.check(|t| t.samples_ready(&id));

    let (api, mut h) = AppHarness::open_mock();
    let id = h.read(|t| t.run_id_with(RunStatus::Running));
    h.nav(Route::Run(id.clone()));
    h.check(|t| t.samples_ready(&id));
    let held = api.hold(Box::leak(format!("samples {id}").into_boxed_str()));
    h.upd_cx(|t, cx| {
        t.store.apply(&id, RunEvent::Epoch(mk_ep(99, 0.8, 0.55)));
        cx.notify();
    });
    h.frame();
    h.app.run_until_held(1);
    held.wait_held();
    h.frame();
    assert!(h.upd(|t| t.samples_ready(&id) && t.focus.borrow().contains_key("smp-0")));
    h.release(held);
    h.frame();
    h.check(|t| t.samples_ready(&id) && !t.store.samples_stale.contains(&id));

    let mut h = AppHarness::open();
    h.act(|t, _| {
        let mut r = t.run_list()[0].clone();
        t.store.run_data.remove(&r.id);
        t.store.samples.remove(&r.id);
        (r.status, r.epoch) = (RunStatus::Running, 0);
        let rd = RunData::new(RunMetrics { steps: Vec::new(), epochs: vec![mk_ep(1, 0.5, 0.3)] }, 10);
        t.store.run_data.insert(r.id.clone(), Load::Ready(rd));
        assert_eq!(t.evaluated_epoch(&r), 1);
        t.store.run_data.remove(&r.id);
        for (status, epoch, best_ep, want) in [
            (RunStatus::Queued, 0, Some(BestEpoch { epoch: 5, map50_95: 0.4 }), 0),
            (RunStatus::Failed, 1, None, 0),
            (RunStatus::Stopped, 0, None, 0),
            (RunStatus::Stopped, 3, None, 3),
            (RunStatus::Completed, 10, Some(BestEpoch { epoch: 1, map50_95: 0.4 }), 10),
            (RunStatus::Running, 10, Some(BestEpoch { epoch: 1, map50_95: 0.4 }), 9),
        ] {
            (r.status, r.epoch, r.best) = (status, epoch, best_ep);
            assert_eq!(t.evaluated_epoch(&r), want);
        }
    });
    let id = h.read(|t| t.run_id_with(RunStatus::Running));
    h.nav(Route::Run(id.clone()));
    h.mutate_settle(|t| {
        t.run_item_mut(&id).epoch = 0;
        t.store.samples.insert(id.clone(), Load::Loading);
        t.store.apply(&id, RunEvent::Epoch(mk_ep(5, 0.7, 0.45)));
        assert!(t.run_of(&id).epoch == 5 && t.store.samples_stale.contains(&id));
        t.store.samples.insert(id.clone(), err_load("not_found", "stale epoch failed"));
    });
    h.check(|t| t.samples_ready(&id));
    h.mutate_settle(|t| {
        t.store.samples_refreshing.insert(id.clone());
        t.store.apply(&id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
        assert!(t.store.samples_stale.contains(&id));
    });
    h.check(|t| !t.store.samples_stale.contains(&id) && !t.store.samples_refreshing.contains(&id));
    h.check(|t| !t.store.samples_refresh_error.contains_key(&id) && t.samples_ready(&id));
    h.mutate_frame(|t| {
        t.store.samples_refresh_error.insert(id.clone(), api_err("server_unreachable", "refresh timed out"));
        t.clear_focus();
    });
    h.assert_keys(&["smp-0", "run-samples-retry"]);
    h.act_frame(|t, cx| t.retry_samples(&id, cx));
    h.check(|t| !t.store.samples_refresh_error.contains_key(&id) && t.samples_ready(&id));

    let mut h = AppHarness::open();
    let rid = h.read(|t| t.run_list().iter().find(|r| r.epoch > 0).unwrap().id.clone());
    h.nav(Route::Run(rid.clone()));
    let clean = || {
        mk_sample(
            "ds_3b91",
            "img_clean",
            vec![mk_box(0, 10., 10., 110., 110.)],
            vec![mk_scored(0, "c0", 0.90, 10., 10., 110., 110.)],
        )
    };
    h.mutate_frame(|t| {
        put_smp(
            t,
            &rid,
            5,
            (0..10)
                .map(|i| {
                    let mut s = clean();
                    s.image_id = format!("sample-{i}");
                    s
                })
                .collect(),
        )
    });
    h.assert_keys(&["smp-more", "smp-7"]);
    h.assert_unmounted(&["smp-9"]);
    h.activate_settle("smp-more");
    h.assert_mounted(&["smp-9"]);
    h.activate_settle("smp-more");
    h.assert_unmounted(&["smp-9"]);
    let samples = vec![
        clean(),
        mk_sample(
            "ds_3b91",
            "img_fn",
            vec![mk_box(0, 10., 10., 80., 80.), mk_box(1, 200., 200., 280., 280.)],
            vec![],
        ),
        mk_sample("ds_3b91", "img_fp", vec![], vec![pbox(0.85, 10.), pbox(0.70, 100.), pbox(0.40, 200.)]),
    ];
    h.mutate_frame(|t| put_smp(t, &rid, 5, samples));
    h.activate("smp-filter-fp");
    h.check_eq(|t| t.sample_error_filter, SampleErrorFilter::Fp);
    h.mutate_frame(|t| t.sample_conf = 0.95);
    h.activate("smp-filter-reset");
    h.check_eq(|t| t.sample_error_filter, SampleErrorFilter::All);
    h.assert_focused("smp-filter-all");
    h.mutate_frame(|t| (t.sample_conf, t.sample_sort) = (0.25, SampleSort::WorstErrors));

    let fp_two = vec![
        clean(),
        mk_sample("ds_3b91", "img_fp_one", vec![], vec![pbox(0.80, 10.)]),
        mk_sample(
            "ds_3b91",
            "img_fp_three",
            vec![],
            vec![pbox(0.85, 10.), pbox(0.75, 80.), pbox(0.65, 150.)],
        ),
    ];
    h.drive(|t, w, cx| {
        put_smp(t, &rid, 5, fp_two);
        (t.sample_error_filter, t.sample_sort) = (SampleErrorFilter::Fp, SampleSort::MostFp);
        t.open_sample("ds_3b91".into(), "img_fp_three".into(), rid.clone(), w, cx);
        put_smp(t, &rid, 6, vec![]);
        let snap = t.insp().sample_snapshot.as_ref().unwrap();
        let ids: Vec<_> = snap.samples.iter().map(|s| s.image_id.as_str()).collect();
        assert_eq!((snap.epoch, ids), (5, vec!["img_fp_three", "img_fp_one"]));
        t.step_inspector(1, cx);
        assert_eq!(t.insp().want.as_deref(), Some("img_fp_one"));
        t.step_inspector(1, cx);
        assert_eq!(t.insp().want.as_deref(), Some("img_fp_three"));
        t.close_inspector(w, cx);
        (t.sample_error_filter, t.sample_sort) = (SampleErrorFilter::Fn, SampleSort::MostFn);
        t.navigate(Route::Runs, w, cx);
        assert_eq!((t.sample_error_filter, t.sample_sort), (SampleErrorFilter::All, SampleSort::Default));
    });

    let mut h = AppHarness::open();
    let rid = h.read(|t| t.run_id_with(RunStatus::Completed));
    h.nav(Route::Run(rid.clone()));
    h.mutate_frame(|t| t.sample_view = SampleView::Truth);
    h.assert_mounted(&["sample-conf"]);
    let (ds, img) = h.read(|t| {
        let smp =
            t.samples_of(&rid).samples.iter().find(|x| !x.truth.is_empty() && !x.pred.is_empty()).unwrap();
        (smp.dataset_id.clone(), smp.image_id.clone())
    });
    h.drive_settle(|t, w, cx| {
        (t.sample_view, t.sample_conf) = (SampleView::Predictions, 0.25);
        t.open_sample(ds, img, rid.clone(), w, cx);
    });
    h.settle();
    h.assert_unmounted(&["insp-box-0"]);
    h.assert_mounted(&["insp-pred-0", "insp-sample-view"]);
    h.focus("insp-sample-view");
    for (keys, view, has_box, has_pred) in [
        (&["left"][..], SampleView::Both, true, true),
        (&["right", "right"][..], SampleView::Truth, true, false),
    ] {
        h.press_all(keys);
        h.check_eq(|t| t.insp().sample.as_ref().map(|(_, v)| *v), Some(view));
        assert_eq!((h.is_mounted("insp-box-0"), h.is_mounted("insp-pred-0")), (has_box, has_pred));
    }
    h.close_inspector();
}

#[test]
fn run_charts_keyboard_cursor_loss_toggles_narrow_header_and_per_class_painting() {
    let mut h = AppHarness::keys_on(1280., 2400., Mode::Dark, Route::Run(RUN.into()));
    h.drive_frame(|t, w, cx| w.focus(&t.fh("run-charts", cx)));
    let at = |h: &mut AppHarness| h.read(|t| (t.chart_hover, t.chart_hover_on));
    h.press("left");
    let (cursor, on) = at(&mut h);
    assert!(cursor.is_some() && on.is_none());
    for want in ["run-loss", "run-pr", "run-lr", "run-ips", "run-ips"] {
        h.press("down");
        assert_eq!(at(&mut h), (cursor, Some(want)));
    }
    h.press("left");
    let (stepped, on) = at(&mut h);
    assert!(stepped < cursor && on == Some("run-ips"));
    h.press("up");
    assert_eq!(at(&mut h), (stepped, Some("run-lr")));
    h.press("escape");
    assert_eq!(at(&mut h).0, None);

    h.check(|t| t.run_chart_opts.loss_smooth && t.run_chart_opts.loss_log_y);
    h.focus("run-loss-smooth");
    h.press("right");
    h.check(|t| !t.run_chart_opts.loss_smooth);
    h.focus("run-loss-scale");
    h.check_press(&[("right", false), ("left", true)], |t| t.run_chart_opts.loss_log_y);

    h.mutate_settle(|t| t.store.samples.get_mut(RUN).unwrap().ready_mut().unwrap().samples.clear());
    let (list, rows) = h.read(|t| {
        (
            t.per_class_scroll.bounds(),
            t.run_data_of(RUN).metrics.epochs.last().map_or(0, |e| e.val.per_class.len()),
        )
    });
    assert!(rows >= 2);
    let (left, top, right, _) = px_rect(list);
    let glyphs: Vec<_> = glyphs_in(h.scene(), |_| true).into_iter().cloned().collect();
    for i in 0..rows.min(8) {
        let band = top + i as f32 * 32.0..top + (i + 1) as f32 * 32.0;
        let row: Vec<_> = glyphs
            .iter()
            .filter(|g| {
                (left..right).contains(&sp(g.bounds.center().x)) && band.contains(&sp(g.bounds.center().y))
            })
            .collect();
        assert!(!row.is_empty(), "row {i} painted");
        assert!(row.iter().all(|g| {
            let ((_, y0, _, y1), (_, cy0, _, cy1)) = (rect_of(g.bounds), rect_of(g.clip));
            cy0 <= y0 && y1 <= cy1
        }));
    }

    let mut h = AppHarness::keys_on(1120., 620., Mode::Dark, Route::Run(RUN.into()));
    h.focus("run-loss-smooth");
    let clipped = glyphs_in(h.scene(), |s| {
        let ((_, y0, _, y1), (_, cy0, _, cy1)) = (rect_of(s.bounds), rect_of(s.clip));
        y0 >= 40. && y1 <= 300. && (y0 < cy0 - 0.5 || y1 > cy1 + 0.5)
    });
    assert!(clipped.is_empty(), "header clipped at 1120x620: {} sprites", clipped.len());
    h.press("right");
    h.check(|t| !t.run_chart_opts.loss_smooth);
}

#[test]
fn overview_rediscovers_cloud_charges_and_retries_failed_run_details() {
    let api = Arc::new(MockBackend::with_cloud_runs(4200, true).cloud_trouble());
    let mut h = AppHarness::open_with(api.clone());
    h.settle();
    h.mutate_settle(|t| {
        t.store.runs = Load::Ready(Vec::new());
        t.cloud.instances = Load::Ready(Vec::new());
        assert!(!t.instance_alive() && !t.instances_missing());
    });
    h.act_settle(|t, cx| t.poll_cloud_status(false, cx));
    h.check(|t| t.instance_alive());
    h.mutate_settle(|t| t.cloud.instances = err_load("unavailable", "could not refresh"));
    h.act_settle(|t, cx| t.poll_cloud_status(false, cx));
    h.check(|t| t.instance_alive());

    let api = Arc::new(MockBackend::with_cloud_runs(4180, true).cloud_preempted());
    let mut h = AppHarness::open_with(api);
    h.settle();
    let run = Route::Run("run_c2e1".into());
    h.nav(run.clone());
    h.check(|t| t.cloud.preemption.ready().is_some());
    h.mutate_settle(|t| t.cloud.preemption = err_load("unavailable", "detail timed out"));
    h.check(|t| t.cloud.preemption.error().is_some());
    h.act_settle(|t, cx| t.poll_cloud_status(false, cx));
    h.check(|t| t.cloud.preemption.ready().is_some());
    h.nav(Route::Runs);
    h.mutate_settle(|t| t.cloud.preemption = err_load("unavailable", "detail timed out"));
    h.nav(run);
    h.check(|t| t.cloud.preemption.ready().is_some());
}

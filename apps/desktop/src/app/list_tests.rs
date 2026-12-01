//! The lists against a server that answers late and out of order, deleted-resource reconciliation,
//! failed-list retry behavior, `/system` refresh throttling, and table keyboard navigation.

use std::sync::Arc;
use std::time::Duration;

use folo_ui::{px, size};

use super::test_helpers::{AppHarness, down_err};
use super::{DeleteTarget, FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, Backend, RunStatus};
use crate::store::{Load, Store};

fn playground_on_best(h: &mut AppHarness) -> (String, String, String) {
    let (first, run) = h.drive(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.play_dataset_image("ds_3b91", "img_03417", cx);
        let first = t.play_model.clone().unwrap();
        let run = t.store.model(&first).unwrap().run_id.clone().unwrap();
        (first, run)
    });
    let next = h.read(|t| {
        assert_eq!(t.play_pred.ready().map(|p| p.model_id.as_str()), Some(first.as_str()));
        let mut rest = t.store.models.ready().unwrap().clone();
        rest.retain(|m| m.run_id.as_deref() != Some(run.as_str()));
        let mut store = Store::new(t.store.api.clone());
        (store.runs, store.models) = (t.store.runs.clone(), Load::Ready(rest));
        store.best_model(None).unwrap().id.clone()
    });
    (first, run, next)
}

fn playground_state(
    t: &FoloApp,
    title: &str,
) -> (Option<String>, Option<String>, Option<String>, bool, usize) {
    (
        t.play_model.clone(),
        t.play_shown_model().map(|m| m.id.clone()),
        t.play_pred.ready().map(|p| p.model_id.clone()),
        t.play_pred_pending || t.play_pred_dim,
        t.toasts.iter().filter(|x| x.title == title).count(),
    )
}

#[test]
fn stale_list_and_history_answers_never_reinstall_deleted_items() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let id = h.first_ds();
    let held = api.hold("datasets");
    h.step_held(1, |t, _, cx| t.refresh_lists(cx));
    held.wait_held();
    h.step_held(1, |t, w, cx| {
        t.ask_delete(DeleteTarget::Dataset(id.clone()), w, cx);
        t.delete_confirmed(cx);
    });
    assert!(held.is_held() && h.step_held(1, |t, _, _| t.store.dataset_summary(&id).is_none()));
    held.release();
    h.app.run_until_idle();
    h.drive(|t, w, cx| {
        assert!(t.store.dataset_summary(&id).is_none() && t.deleted.get(&id).is_some());
        t.navigate(Route::Dataset(id), w, cx);
        assert_eq!(t.route, Route::Datasets);
    });

    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let made = h.read(|t| {
        t.store
            .models
            .ready()
            .unwrap()
            .iter()
            .find(|m| m.run_id.as_deref() == Some("run_52e8"))
            .unwrap()
            .id
            .clone()
    });
    let held = api.hold("models");
    h.step_held(1, |t, _, cx| t.refresh_lists(cx));
    held.wait_held();
    h.step_held(1, |t, w, cx| {
        t.ask_delete(DeleteTarget::Run("run_52e8".into()), w, cx);
        t.delete_confirmed(cx);
    });
    assert!(held.is_held());
    held.release();
    h.app.run_until_idle();
    h.read(|t| {
        assert!(
            t.store.models.ready().unwrap().iter().all(|m| m.id != made) && t.store.run("run_52e8").is_none()
        )
    });

    let id = h.read(|t| t.store.datasets.ready().unwrap()[1].id.clone());
    let held = api.hold("datasets");
    h.step_held(1, |t, _, cx| t.refresh_lists(cx));
    held.wait_held();
    api.delete_dataset(&id, false).unwrap();
    h.step_held(1, |t, _, cx| t.refresh_lists(cx));
    assert!(held.is_held() && h.step_held(1, |t, _, _| t.store.dataset_summary(&id).is_none()));
    held.release();
    h.app.run_until_idle();
    assert!(h.read(|t| t.store.dataset_summary(&id).is_none()));

    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let held = api.hold("metrics run_52e8");
    h.step_held(1, |t, _, cx| t.ensure_run_data("run_52e8", cx));
    held.wait_held();
    api.delete_run("run_52e8").unwrap();
    h.step_held(1, |t, _, cx| t.refresh_lists(cx));
    h.update(|t, _, _| assert!(t.store.run("run_52e8").is_none()));
    drop(held);
    h.app.run_until_idle();
    assert!(!h.read(|t| t.store.run_data.contains_key("run_52e8")));
}

#[test]
fn deleting_playground_model_locally_or_elsewhere_replaces_it_and_drops_stale_answers() {
    for mode in [0u8, 1, 2] {
        let api = Arc::new(MockBackend::new(4200, true));
        let mut h = AppHarness::open_with(api.clone());
        let (first, run, next) = playground_on_best(&mut h);
        let title = format!("{} was deleted", h.read(|t| t.store.model(&first).unwrap().name.clone()));

        let predict = api.hold("predict");
        h.step_held(1, |t, _, cx| {
            t.play_pred_dim = mode == 0;
            t.run_predict(cx);
        });
        predict.wait_held();

        let reload = (mode == 2).then(|| {
            let reload = api.hold("models");
            let other = h.step_held(1, |t, _, _| {
                t.store
                    .runs
                    .ready()
                    .unwrap()
                    .iter()
                    .find(|r| r.id != run && r.status == RunStatus::Completed)
                    .unwrap()
                    .id
                    .clone()
            });
            h.step_held(2, |t, _, cx| t.run_ended(&other, RunStatus::Completed, cx));
            reload.wait_held();
            reload
        });

        let held_n = 1 + usize::from(reload.is_some());
        if mode == 1 {
            api.delete_run(&run).unwrap();
            h.step_held(held_n, |t, _, cx| t.refresh_lists(cx));
        } else {
            h.step_held(held_n, |t, w, cx| {
                t.ask_delete(DeleteTarget::Run(run.clone()), w, cx);
                t.delete_confirmed(cx);
            });
        }
        assert!(predict.is_held() && reload.as_ref().is_none_or(|r| r.is_held()));
        let want = (Some(next.clone()), Some(next.clone()), Some(next.clone()), false, 1);
        if mode != 0 {
            assert_eq!(h.step_held(held_n, |t, _, _| playground_state(t, &title)), want);
        }
        if let Some(r) = reload {
            r.release();
            h.app.run_until_held(1);
        }
        predict.release();
        h.app.run_until_idle();
        if mode == 1 {
            h.drive(|t, _, cx| t.refresh_lists(cx));
        }
        h.read(|t| {
            assert!(
                t.store.model(&first).is_none()
                    && playground_state(t, &title) == want
                    && t.play_pred_for.as_ref().map(|(_, m)| m) == Some(&next)
            );
            if mode == 1 {
                let body =
                    t.toasts.iter().find(|x| x.title == title.as_str()).and_then(|x| x.body.as_deref());
                assert!(body.is_some_and(|b| b.starts_with("Playground now uses ")));
            }
        });
    }
}

#[test]
fn pages_removed_elsewhere_give_way_to_their_lists_and_block_stale_new_run() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());

    let (id, name) = h.read(|t| {
        let d = &t.store.datasets.ready().unwrap()[0];
        (d.id.clone(), d.name.clone())
    });
    h.nav(Route::Dataset(id.clone()));
    assert!(h.read(|t| t.store.dataset.get(&id).is_some_and(|d| d.ready().is_some())));
    api.delete_dataset(&id, false).unwrap();
    h.drive_frame(|t, _, cx| t.refresh_lists(cx));
    h.read(|t| {
        assert!(
            t.route == Route::Datasets
                && !t.store.dataset.contains_key(&id)
                && t.toasts.iter().any(|x| x.title == format!("{name} was removed").as_str())
        )
    });
    let runs_before = api.runs().unwrap().len();
    h.drive(|t, w, cx| {
        t.open_new_run(Some(&id), w, cx);
        assert!(
            t.nr_dataset_gone()
                && t.nr_gone_name() == name
                && t.nr_dataset().is_none()
                && t.form_config(cx).is_none()
        );
        t.submit_new_run(w, cx);
    });
    assert_eq!(api.runs().unwrap().len(), runs_before);

    let (model, model_name) = h.read(|t| {
        let m =
            t.store.models.ready().unwrap().iter().find(|m| m.run_id.as_deref() == Some("run_52e8")).unwrap();
        (m.id.clone(), m.name.clone())
    });
    h.nav(Route::Model(model.clone()));
    api.delete_run("run_52e8").unwrap();
    h.drive_frame(|t, _, cx| t.refresh_lists(cx));
    h.drive(|t, w, cx| {
        assert!(
            t.route == Route::Models
                && !t.store.evals.contains_key(&model)
                && t.toasts.iter().any(|x| x.title == format!("{model_name} was deleted").as_str())
        );
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        assert_eq!(t.route, Route::Runs);
    });

    let run =
        h.read(|t| t.store.runs.ready().unwrap().iter().find(|r| !r.status.is_active()).unwrap().clone());
    h.nav(Route::Run(run.id.clone()));
    api.delete_run(&run.id).unwrap();
    h.drive_frame(|t, _, cx| t.refresh_lists(cx));
    h.read(|t| {
        assert!(
            t.route == Route::Runs
                && !t.store.run_data.contains_key(&run.id)
                && t.toasts.iter().any(|x| x.title == format!("{} was deleted", run.name).as_str())
        )
    });
}

#[test]
fn a_failed_datasets_list_is_said_on_overview() {
    let mut h = AppHarness::open();
    h.drive_frame(|t, w, cx| {
        t.navigate(Route::Overview, w, cx);
        t.store.datasets = Load::Failed(ApiError::new("internal", "D:/data/datasets.json is malformed"));
    });
    h.assert_keys(&["ov-ds-retry"]);
    h.assert_no_keys(&["ov-empty-ds"]);
}

#[test]
fn failed_list_refresh_error_replacement_retry_and_system_refresh_throttling() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let held = api.hold("datasets");
    h.step_held(1, |t, _, cx| {
        t.store.datasets = Load::Failed(down_err());
        t.refresh_lists(cx);
    });
    held.wait_held();
    h.step_held(1, |t, _, cx| t.refresh_lists(cx));
    assert!(
        held.is_held()
            && h.step_held(
                1,
                |t, _, _| matches!(&t.store.datasets, Load::Failed(e) if e.code == "server_unreachable")
            )
    );
    held.release();
    h.app.run_until_idle();
    assert!(h.read(|t| t.store.datasets.ready().is_some()));

    let held = api.hold("datasets");
    h.step_held(1, |t, _, cx| {
        t.store.datasets = Load::Failed(ApiError::new("internal", "datasets.json is malformed"));
        t.refresh_lists(cx);
    });
    held.wait_held();
    h.step_held(1, |t, _, cx| {
        t.store.api = Arc::new(MockBackend::new(4200, true).failing());
        t.store.runs = Load::Failed(ApiError::new("internal", "runs.json is malformed"));
        t.refresh_lists(cx);
        assert!(t.store.runs.error().is_some_and(|e| e.code == "internal"));
    });
    assert!(held.is_held());
    h.step_held(1, |t, _, cx| {
        assert_eq!(t.store.runs.error().map(|e| e.code.as_str()), Some("server_unreachable"));
        t.retry_all(cx);
        t.ensure_core(cx);
    });
    assert!(held.is_held());
    held.release();
    h.app.run_until_idle();
    h.read(|t| {
        assert_eq!(
            (
                t.store.datasets.error().map(|e| e.code.as_str()),
                t.store.runs.error().map(|e| e.code.as_str())
            ),
            (Some("server_unreachable"), Some("server_unreachable"))
        )
    });

    for use_pump in [false, true] {
        let api = Arc::new(MockBackend::new(4200, true));
        let mut h = AppHarness::open_with(api.clone());
        if use_pump {
            h.drive(|t, _, cx| t.start_pump(cx));
        }
        let asked = api.system_calls();
        let held = api.hold("system");
        let tick = |h: &mut AppHarness| {
            if use_pump {
                h.app.advance_clock_held(Duration::from_secs(2), 1);
            } else {
                h.step_held(1, |t, _, cx| t.refresh_system(cx));
            }
        };
        tick(&mut h);
        held.wait_held();
        for _ in 0..4 {
            tick(&mut h);
            assert!(h.step_held(1, |t, _, _| t.store.system.ready().is_some()));
        }
        assert_eq!(api.system_calls(), asked + 1);
        drop(held);
        h.app.run_until_idle();
        if use_pump {
            h.advance(Duration::from_secs(2));
        } else {
            h.drive(|t, _, cx| t.refresh_system(cx));
        }
        assert!(
            api.system_calls() == asked + 2 && h.read(|t| !t.system_out && t.store.system.ready().is_some())
        );
    }

    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let asked = api.system_calls();
    let held = api.hold("system");
    h.step_held(1, |t, _, cx| t.refresh_system(cx));
    held.wait_held();
    let util = h.step_held(1, |t, _, cx| {
        t.retry_all(cx);
        t.store.gpu_util.len()
    });
    drop(held);
    h.app.run_until_idle();
    h.read(|t| assert!(matches!(t.store.system, Load::Idle) && t.store.gpu_util.len() == util));
    h.drive(|t, _, cx| t.ensure_core(cx));
    assert!(api.system_calls() == asked + 2 && h.read(|t| !t.system_out && t.store.system.ready().is_some()));
}

#[test]
fn runs_and_models_tables_support_arrow_home_end_and_bench_delete_clears_ui_state() {
    let mut h = AppHarness::open();
    h.app.resize_window(h.window.into(), size(px(1280.), px(260.)));
    h.frame();

    h.nav(Route::Runs);
    let run_ids: Vec<_> = h.read(|t| t.store.runs.ready().unwrap().iter().map(|r| r.id.clone()).collect());
    assert!(run_ids.len() >= 2);
    h.focus(&format!("run-row-{}", run_ids[0]));
    h.key_down("end");
    assert!(h.app.wants_frame(h.window.into()));
    h.frame();
    assert!(
        h.is_focused(&format!("run-row-{}", run_ids.last().unwrap()))
            && h.read(|t| -t.page_scroll.offset().y > px(0.))
    );
    h.key_down("home");
    h.frame();
    assert!(h.is_focused(&format!("run-row-{}", run_ids[0])));
    h.app.resize_window(h.window.into(), size(px(1280.), px(800.)));
    h.frame();

    h.nav(Route::Models);
    let model_ids: Vec<_> = h.read(|t| {
        crate::screens::models::group_models(&t.store, t.store.models.ready().unwrap(), t.models_sort)
            .iter()
            .flat_map(|g| g.rows.iter())
            .map(|m| m.id.clone())
            .collect()
    });
    assert!(model_ids.len() >= 2);
    h.focus(&format!("model-row-{}", model_ids[0]));
    for (key, target) in [("end", model_ids.last().unwrap()), ("home", &model_ids[0])] {
        h.key_down(key);
        assert!(h.is_focused(&format!("model-row-{target}")));
    }

    h.nav(Route::Benches);
    let bid = h.read(|t| t.bench.list.ready().unwrap()[0].id.clone());
    h.drive(|t, _, cx| {
        t.bench.pinned_entry = Some((bid.clone(), "e1".into()));
        t.bench.expanded_errors.insert((bid.clone(), "e1".into()));
        t.bench.plan_preview_sev.insert((bid.clone(), "low_light".into()), 3);
        t.bench.selected_entry_image = Some((bid.clone(), "e1".into(), "img1".into()));
        t.bench.confirm_delete = Some((bid, None));
        t.confirm_bench_delete(cx);
    });
    h.read(|t| {
        assert!(
            t.bench.pinned_entry.is_none()
                && t.bench.expanded_errors.is_empty()
                && t.bench.plan_preview_sev.is_empty()
                && t.bench.selected_entry_image.is_none()
        )
    });
}

//! Stale list/history ordering, deleted-resource reconciliation, failed-list retry & `/system`
//! throttling, table nav & filters, Model Export/CLI builder, FOLO v2 parity, Models Compare,
//! and calibrated threshold handoff.

use std::sync::Arc;

use folo_ui::Entity;

use super::test_helpers::{AppHarness, down_err, err_code, err_load, mock, sec};
use super::{DeleteTarget, DsTab, FoloApp, Route, RunFilter, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{Arch, Backend, ConnectCloud, Head, RunStatus, Split, ThroughputSource};
use crate::arch::{ArchFamily, ModelArch};
use crate::input::TextInput;
use crate::screens::datasets::DatasetCliMode;
use crate::screens::models::export_builder::{
    CliExportFormat, ModelCliMode, ModelCliState, PredictPrecision, QuantF32Policy, QuantMethod,
    build_model_cli_with_arch,
};
use crate::screens::models::filter_models;
use crate::screens::runs::filter_runs;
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
        let mut rest = t.model_list().to_vec();
        rest.retain(|m| m.run_id.as_deref() != Some(run.as_str()));
        let mut s = Store::new(t.store.api.clone());
        (s.runs, s.models) = (t.store.runs.clone(), Load::Ready(rest));
        s.best_model(None).unwrap().id.clone()
    });
    (first, run, next)
}
fn play_state(t: &FoloApp, title: &str) -> (Option<String>, Option<String>, Option<String>, bool, usize) {
    (
        t.play_model.clone(),
        t.play_shown_model().map(|m| m.id.clone()),
        t.play_pred.ready().map(|p| p.model_id.clone()),
        t.play_pred_pending || t.play_pred_dim,
        t.toast_count(title),
    )
}
fn assert_clear_btn(h: &mut AppHarness, prefix: &str, btn: &str, input: fn(&FoloApp) -> Entity<TextInput>) {
    h.assert_keys(&[btn]);
    assert!(h.keys_with(prefix).is_empty());
    h.activate_enter(btn);
    assert!(h.text_of(input).is_empty() && h.is_input_focused(input));
}

#[test]
fn stale_list_history_deleted_reconciliation_and_failed_list_retry() {
    let (api, mut h) = AppHarness::open_mock();
    let id = h.first_ds();
    let held = h.hold_step(&api, "datasets", |t, _, cx| t.refresh_lists(cx));
    h.step_held(1, |t, w, cx| {
        t.ask_delete(DeleteTarget::Dataset(id.clone()), w, cx);
        t.delete_confirmed(cx);
    });
    assert!(held.is_held() && h.step_read(1, |t| !t.has_ds(&id)));
    h.release(held);
    h.drive(|t, w, cx| {
        assert!(!t.has_ds(&id) && t.deleted.get(&id).is_some());
        t.navigate(Route::Dataset(id), w, cx);
        assert_eq!(t.route, Route::Datasets);
    });

    let (api, mut h) = AppHarness::open_mock();
    let made = h.read(|t| t.model_for_run("run_52e8").unwrap().id.clone());
    let held = h.hold_step(&api, "models", |t, _, cx| t.refresh_lists(cx));
    h.step_held(1, |t, w, cx| {
        t.ask_delete(DeleteTarget::Run("run_52e8".into()), w, cx);
        t.delete_confirmed(cx);
    });
    assert!(held.is_held());
    h.release(held);
    h.check(|t| !t.has_run("run_52e8") && !t.has_model(&made));

    let id = h.read(|t| t.ds_list()[1].id.clone());
    let held = h.hold_step(&api, "datasets", |t, _, cx| t.refresh_lists(cx));
    api.delete_dataset(&id, false).unwrap();
    h.step_cx(1, |t, cx| t.refresh_lists(cx));
    assert!(held.is_held() && h.step_read(1, |t| !t.has_ds(&id)));
    h.release(held);
    h.check(|t| !t.has_ds(&id));

    let (api, mut h) = AppHarness::open_mock();
    let held = h.hold_step(&api, "metrics run_52e8", |t, _, cx| t.ensure_run_data("run_52e8", cx));
    api.delete_run("run_52e8").unwrap();
    h.step_cx(1, |t, cx| t.refresh_lists(cx));
    assert!(h.upd(|t| !t.has_run("run_52e8")));
    h.release(held);
    h.check(|t| !t.store.run_data.contains_key("run_52e8"));

    for mode in [0u8, 1, 2] {
        let (api, mut h) = AppHarness::open_mock();
        let (first, run, next) = playground_on_best(&mut h);
        let title = format!("{} was deleted", h.read(|t| t.store.model(&first).unwrap().name.clone()));
        let predict = h.hold_step(&api, "predict", |t, _, cx| {
            t.play_pred_dim = mode == 0;
            t.run_predict(cx);
        });
        let reload = (mode == 2).then(|| {
            let reload = api.hold("models");
            let other = h.step_read(1, |t| {
                t.run_list()
                    .iter()
                    .find(|r| r.id != run && r.status == RunStatus::Completed)
                    .unwrap()
                    .id
                    .clone()
            });
            h.step_cx(2, |t, cx| t.run_ended(&other, RunStatus::Completed, cx));
            reload.wait_held();
            reload
        });
        let held_n = 1 + usize::from(reload.is_some());
        if mode == 1 {
            api.delete_run(&run).unwrap();
            h.step_cx(held_n, |t, cx| t.refresh_lists(cx));
        } else {
            h.step_held(held_n, |t, w, cx| {
                t.ask_delete(DeleteTarget::Run(run.clone()), w, cx);
                t.delete_confirmed(cx);
            });
        }
        assert!(predict.is_held() && reload.as_ref().is_none_or(|r| r.is_held()));
        let want = (Some(next.clone()), Some(next.clone()), Some(next.clone()), false, 1);
        if mode != 0 {
            assert_eq!(h.step_read(held_n, |t| play_state(t, &title)), want);
        }
        if let Some(r) = reload {
            r.release();
            h.app.run_until_held(1);
        }
        h.release(predict);
        if mode == 1 {
            h.refresh_lists();
        }
        h.read(|t| {
            assert!(!t.has_model(&first) && play_state(t, &title) == want);
            assert_eq!(t.play_pred_for.as_ref().map(|(_, m)| m), Some(&next));
            if mode == 1 {
                let b = t.toasts.iter().find(|x| x.title == title.as_str()).and_then(|x| x.body.as_deref());
                assert!(b.is_some_and(|s| s.starts_with("Playground now uses ")));
            }
        });
    }

    let (api, mut h) = AppHarness::open_mock();
    let (id, name) = h.read(|t| (t.ds_list()[0].id.clone(), t.ds_list()[0].name.clone()));
    h.nav(Route::Dataset(id.clone()));
    h.check(|t| t.ds_ready(&id));
    api.delete_dataset(&id, false).unwrap();
    h.act_frame(|t, cx| t.refresh_lists(cx));
    h.check(|t| t.route == Route::Datasets && !t.store.dataset.contains_key(&id));
    h.check(|t| t.has_toast(&format!("{name} was removed")));
    let runs_before = api.runs().unwrap().len();
    h.drive(|t, w, cx| {
        t.open_new_run(Some(&id), w, cx);
        assert!(t.nr_dataset_gone() && t.nr_gone_name() == name && t.nr_dataset().is_none());
        assert!(t.form_config(cx).is_none());
        t.submit_new_run(w, cx);
    });
    assert_eq!(api.runs().unwrap().len(), runs_before);

    let (model, mname) = h.read(|t| {
        let m = t.model_for_run("run_52e8").unwrap();
        (m.id.clone(), m.name.clone())
    });
    h.nav(Route::Model(model.clone()));
    api.delete_run("run_52e8").unwrap();
    h.act_frame(|t, cx| t.refresh_lists(cx));
    h.drive(|t, w, cx| {
        assert!(t.route == Route::Models && !t.store.evals.contains_key(&model));
        assert!(t.has_toast(&format!("{mname} was deleted")));
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        assert_eq!(t.route, Route::Runs);
    });

    let run = h.read(|t| t.run_list().iter().find(|r| !r.status.is_active()).unwrap().clone());
    h.nav(Route::Run(run.id.clone()));
    api.delete_run(&run.id).unwrap();
    h.act_frame(|t, cx| t.refresh_lists(cx));
    h.check(|t| t.route == Route::Runs && !t.store.run_data.contains_key(&run.id));
    h.check(|t| t.has_toast(&format!("{} was deleted", run.name)));

    h.drive_frame(|t, w, cx| {
        t.navigate(Route::Overview, w, cx);
        t.store.datasets = err_load("internal", "D:/data/datasets.json is malformed");
    });
    h.assert_keys(&["ov-ds-retry"]);
    h.assert_no_keys(&["ov-empty-ds"]);

    let (api, mut h) = AppHarness::open_mock();
    let held = h.hold_step(&api, "datasets", |t, _, cx| {
        t.store.datasets = Load::Failed(down_err());
        t.refresh_lists(cx);
    });
    h.step_cx(1, |t, cx| t.refresh_lists(cx));
    assert!(held.is_held() && h.step_read(1, |t| err_code(&t.store.datasets) == Some("server_unreachable")));
    h.release(held);
    h.check(|t| t.store.datasets.ready().is_some());

    let held = h.hold_step(&api, "datasets", |t, _, cx| {
        t.store.datasets = err_load("internal", "datasets.json is malformed");
        t.refresh_lists(cx);
    });
    h.step_cx(1, |t, cx| {
        t.store.api = Arc::new(MockBackend::new(4200, true).failing());
        t.store.runs = err_load("internal", "runs.json is malformed");
        t.refresh_lists(cx);
        assert_eq!(err_code(&t.store.runs), Some("internal"));
    });
    assert!(held.is_held());
    h.step_cx(1, |t, cx| {
        assert_eq!(err_code(&t.store.runs), Some("server_unreachable"));
        t.retry_all(cx);
        t.ensure_core(cx);
    });
    assert!(held.is_held());
    h.release(held);
    h.check(|t| err_code(&t.store.datasets) == Some("server_unreachable"));
    h.check(|t| err_code(&t.store.runs) == Some("server_unreachable"));

    for use_pump in [false, true] {
        let (api, mut h) = AppHarness::open_mock();
        if use_pump {
            h.act(|t, cx| t.start_pump(cx));
        }
        let (asked, held) = (api.system_calls(), api.hold("system"));
        let tick = |h: &mut AppHarness| {
            if use_pump {
                h.app.advance_clock_held(sec(2), 1);
            } else {
                h.step_cx(1, |t, cx| t.refresh_system(cx));
            }
        };
        tick(&mut h);
        held.wait_held();
        for _ in 0..4 {
            tick(&mut h);
            assert!(h.step_read(1, |t| t.store.system.ready().is_some()));
        }
        assert_eq!(api.system_calls(), asked + 1);
        h.release(held);
        if use_pump {
            h.advance(sec(2));
        } else {
            h.act(|t, cx| t.refresh_system(cx));
        }
        assert_eq!(api.system_calls(), asked + 2);
        h.check(|t| !t.system_out && t.store.system.ready().is_some());
    }

    let (api, mut h) = AppHarness::open_mock();
    let asked = api.system_calls();
    let held = h.hold_step(&api, "system", |t, _, cx| t.refresh_system(cx));
    let util = h.step_cx(1, |t, cx| {
        t.retry_all(cx);
        t.store.gpu_util.len()
    });
    h.release(held);
    h.check(|t| matches!(t.store.system, Load::Idle) && t.store.gpu_util.len() == util);
    h.ensure_core();
    assert_eq!(api.system_calls(), asked + 2);
    h.check(|t| !t.system_out && t.store.system.ready().is_some());
}

#[test]
fn run_trends_load_on_reveal_and_offscreen_rows_stay_navigable() {
    let mut h = AppHarness::open_at(1280., 410.);
    h.settle();
    let last = h.upd(|t| {
        let queued = t.run_list().iter().find(|r| r.status == RunStatus::Queued).unwrap();
        let mut rows = (0..80)
            .map(|i| {
                let mut r = queued.clone();
                r.id = format!("queued-{i}");
                r
            })
            .collect::<Vec<_>>();
        let done =
            t.run_list().iter().find(|r| r.status == RunStatus::Completed && r.epoch > 0).unwrap().clone();
        let id = done.id.clone();
        rows.push(done);
        t.runs_sort = None;
        t.store.runs = Load::Ready(rows);
        t.store.run_data.remove(&id);
        id
    });
    h.nav(Route::Runs);
    let key = format!("run-row-{last}");
    h.assert_mounted(&["run-row-queued-0", &key]);
    h.check(|t| !t.store.run_data.contains_key(&last));
    h.focus("run-row-queued-0");
    h.press_settle("end");
    h.assert_focused(&key);
    h.check(|t| t.page_scroll_y() > 0. && t.store.run_data.get(&last).and_then(Load::ready).is_some());
    h.press_settle("enter");
    h.check(|t| matches!(&t.route, Route::Run(id) if id == &last));
}

#[test]
fn compare_receives_only_the_models_that_matched_the_class_search() {
    let mut h = AppHarness::keys_on(1280., 800., crate::theme::Mode::Dark, Route::Models);
    h.settle();
    let wanted = h.read(|t| t.model_list().iter().rev().take(2).map(|m| m.id.clone()).collect::<Vec<_>>());
    h.notify_settle(|t, cx| {
        for id in &wanted {
            t.model_item_mut(id).classes.push("orchard-grading".into());
        }
        t.set_text(&t.model_search, "Orchard-Grading", cx);
    });
    let mounted = h.keys_with("model-row-").into_iter().filter(|key| h.is_mounted(key)).collect::<Vec<_>>();
    assert_eq!(mounted.len(), 2);
    for id in &wanted {
        h.assert_mounted(&[&format!("model-row-{id}")]);
    }
    h.activate_settle("models-compare");
    h.check(|t| {
        t.route == Route::ModelCompare
            && t.model_compare.ids.len() == 2
            && wanted.iter().all(|id| t.model_compare.ids.contains(id))
    });
}

#[test]
fn tables_keyboard_nav_live_filters_and_model_classes() {
    let mut h = AppHarness::at_on(1280., 260., Route::Runs);
    let run_ids: Vec<_> = h.read(|t| t.run_list().iter().map(|r| r.id.clone()).collect());
    assert!(run_ids.len() >= 2);
    h.focus(&format!("run-row-{}", run_ids[0]));
    h.key_down("end");
    assert!(h.app.wants_frame(h.window.into()));
    h.frame();
    h.assert_focused(&format!("run-row-{}", run_ids.last().unwrap()));
    h.check(|t| t.page_scroll_y() > 0.);
    h.key_down("home");
    h.frame();
    h.assert_focused(&format!("run-row-{}", run_ids[0]));
    // Row listeners must use the newly sorted order even when the focused run is unchanged.
    h.notify_settle(|t, _| t.runs_sort = Some(("created", false)));
    h.key_down("home");
    h.frame();
    h.assert_focused(&format!("run-row-{}", run_ids.last().unwrap()));
    h.resize(1280., 800.);

    h.assert_keys(&["runs-arch-filter"]);
    let total_runs = h.keys_with("run-row-").len();
    let r0 = h.read(|t| t.run_list()[0].clone());
    h.clear_notify_settle(|t, cx| {
        t.run_arch_filter = Some(r0.config.arch);
        t.set_text(&t.run_search, &r0.name, cx);
    });
    let shown = h.keys_with("run-row-");
    assert!(total_runs >= 2 && shown == [format!("run-row-{}", r0.id)] && shown.len() < total_runs);
    h.assert_keys(&["runs-search-clear"]);
    h.drive(|t, w, cx| {
        t.navigate(Route::Overview, w, cx);
        t.navigate(Route::Runs, w, cx);
        assert!(t.run_filter == RunFilter::All && t.run_arch_filter.is_none());
        assert!(t.text_of(&t.run_search, cx).is_empty());
    });
    h.clear_notify_settle(|t, cx| {
        (t.run_filter, t.run_arch_filter) = (RunFilter::Failed, Some(Arch::X));
        t.set_text(&t.run_search, "no-such-run-xyz", cx);
    });
    assert_clear_btn(&mut h, "run-row-", "runs-show-all", |t| t.run_search.clone());
    h.check(|t| t.run_filter == RunFilter::All && t.run_arch_filter.is_none());

    h.nav(Route::Models);
    let model_ids: Vec<_> = h.read(|t| {
        crate::screens::models::group_models(&t.store, t.model_list(), t.models_sort)
            .iter()
            .flat_map(|g| g.rows.iter())
            .map(|m| m.id.clone())
            .collect()
    });
    assert!(model_ids.len() >= 2);
    h.focus(&format!("model-row-{}", model_ids[0]));
    for (k, id) in [("end", model_ids.last().unwrap()), ("home", &model_ids[0])] {
        h.key_down(k);
        h.assert_focused(&format!("model-row-{id}"));
    }

    h.assert_keys(&["models-arch-filter"]);
    let total_models = h.keys_with("model-row-").len();
    let m0 = h.read(|t| t.model_list()[0].clone());
    h.clear_notify_settle(|t, cx| {
        t.models_arch_filter = Some(m0.arch);
        t.set_text(&t.model_search, &m0.name, cx);
    });
    let shown = h.keys_with("model-row-");
    assert!(total_models >= 2 && shown == [format!("model-row-{}", m0.id)] && shown.len() < total_models);
    h.read(|t| {
        let ds = t.store.run_dataset_name(&t.run_list()[0]);
        assert!(
            !filter_runs(t.run_list(), RunFilter::All, None, &ds, |r| t.store.run_dataset_name(r)).is_empty()
        );
        assert_eq!(filter_models(&t.store, t.model_list(), None, &m0.id).len(), 1);
        let mut published = m0.clone();
        published.name = "folo-n".into();
        published.about = Some("Nano · COCO · 640 px".into());
        let rows = [published];
        assert_eq!(filter_models(&t.store, &rows, None, "coco").len(), 1);
    });
    h.clear_notify_settle(|t, cx| {
        t.models_arch_filter = Some(Arch::X);
        t.set_text(&t.model_search, "no-such-model-xyz", cx);
    });
    assert_clear_btn(&mut h, "model-row-", "models-filter-clear", |t| t.model_search.clone());
    h.check(|t| t.models_arch_filter.is_none());

    h.act(|t, cx| {
        (t.run_arch_filter, t.models_arch_filter) = (Some(Arch::S), Some(Arch::M));
        t.set_text(&t.run_search, "abc", cx);
        t.set_text(&t.model_search, "xyz", cx);
        t.model_classes_expanded.insert("m_1".into());
        t.set_mock_backend(ServerMode::Mock, cx);
        assert!(t.run_arch_filter.is_none() && t.models_arch_filter.is_none());
        assert!(t.model_classes_expanded.is_empty());
        assert!(t.text_of(&t.run_search, cx).is_empty() && t.text_of(&t.model_search, cx).is_empty());
    });
    h.ensure_core();

    let id = h.drive_settle(|t, w, cx| {
        let m = &mut t.model_list_mut()[0];
        m.classes = vec!["circle".into(), "square".into(), "triangle".into()];
        let id = m.id.clone();
        t.clear_focus();
        t.navigate(Route::Model(id.clone()), w, cx);
        id
    });
    h.assert_keys(&["model-classes-copy"]);
    h.assert_no_keys(&["model-classes-toggle"]);
    let expected: Vec<_> = (0..15).map(|i| format!("class_{i}")).collect();
    let expected_clip = expected.join(", ");
    h.mutate_settle(|t| t.model_list_mut()[0].classes = expected);
    h.assert_keys(&["model-classes-toggle", "model-classes-copy"]);
    h.activate_enter("model-classes-toggle");
    h.check(|t| t.model_classes_expanded.contains(&id));
    h.key_down("enter");
    h.check(|t| !t.model_classes_expanded.contains(&id));
    h.activate_enter("model-classes-copy");
    assert!(h.toast_titles().iter().any(|x| x == "Copied 15 classes") && h.clipboard() == expected_clip);
}

#[test]
fn model_export_cli_builder_quantize_and_calibrated_thresholds_handoff() {
    const W: &str = "D:/folo/runs/demo/weights/best.folo";
    let assert_copy = |h: &mut AppHarness, want: &str| {
        h.activate("model-cli-copy");
        assert_eq!(h.clipboard(), want);
    };
    let mut h = AppHarness::open();
    let mid = h.drive_settle(|t, w, cx| {
        let mut list = t.model_list().to_vec();
        list[0].path = Some(W.into());
        let id = list[0].id.clone();
        t.store.models = Load::Ready(list);
        t.navigate(Route::Model(id.clone()), w, cx);
        id
    });
    for key in ["model-cli-dyn-batch", "model-cli-dyn-hw", "model-cli-decode", "model-cli-half"] {
        h.activate(key);
    }
    h.read(|t| {
        let c = &t.model_cli;
        assert!(c.onnx_dynamic_batch && c.onnx_dynamic_hw && c.onnx_decode && c.onnx_half);
    });

    let n = h.read(|t| t.toasts.len());
    assert_copy(&mut h, &format!("folo export --model {W} --format onnx --dynamic --decode --half"));
    assert_eq!(
        (h.read(|t| t.toasts.len()), h.last_toast().as_deref()),
        (n + 1, Some("Copied export command"))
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

    h.mutate_frame(|t| {
        (t.model_cli.mode, t.model_cli.predict_precision) = (ModelCliMode::Predict, PredictPrecision::F16);
    });
    for (k, want) in [
        ("model-cli-sahi", (true, false, false)),
        ("model-cli-tta", (false, true, false)),
        ("model-cli-track", (false, true, true)),
    ] {
        h.activate(k);
        h.check_eq(|t| (t.model_cli.predict_sahi, t.model_cli.predict_tta, t.model_cli.predict_track), want);
    }
    assert_copy(&mut h, &format!("folo predict --model {W} <images> --precision f16 --tta --track"));

    h.mutate_settle(|t| {
        let c = &mut t.model_cli;
        (c.mode, c.export_format, c.onnx_decode) = (ModelCliMode::Export, CliExportFormat::Onnx, true);
        t.store.features.retain(|f| f != folo_api::FEATURE_EXPORT_ONNX_SWITCHES);
    });
    h.drive_frame(|t, w, cx| {
        let fh = t.fh("model-cli-server-export-disabled", cx);
        assert!(fh.tab_stop && w.is_focus_mounted(&fh));
        (t.model_cli.export_format, t.model_cli.quant_method) =
            (CliExportFormat::Int8Quantize, QuantMethod::MinMax);
        cx.notify();
    });
    h.activate("model-cli-copy");
    let clip = h.clipboard();
    h.assert_last_toast("Copied quantize command");
    assert!(clip.starts_with(&format!("folo quantize --model {W} --data ")));
    assert!(clip.ends_with("--method minmax --output D:/folo/runs/demo/weights/best-int8-minmax.folo"));
    h.assert_route(Route::Model(mid));

    h.mutate_frame(|t| {
        let c = &mut t.model_cli;
        (c.mode, c.predict_precision) = (ModelCliMode::Predict, PredictPrecision::Int8);
        (c.predict_tta, c.predict_sahi, c.predict_track) = (false, false, false);
    });
    h.assert_mounted(&["model-cli-predict-quant-method"]);
    assert_copy(
        &mut h,
        "folo predict --model D:/folo/runs/demo/weights/best-int8-minmax.folo <images> --precision int8",
    );

    let mut h = AppHarness::open();
    let (mid, dsid) = h.read(|t| {
        let m = t.model_list().iter().find(|m| m.run_id.is_some()).unwrap();
        (m.id.clone(), t.run_of(m.run_id.as_deref().unwrap()).config.dataset_id.clone())
    });
    h.nav(Route::Model(mid.clone()));
    h.mutate_frame(|t| {
        assert!(t.store.supports_threshold_calibration());
        (t.model_cli.mode, t.model_cli.val_save_thresholds) = (ModelCliMode::Validate, true);
        let m = t.store.model(&mid).unwrap();
        let built = build_model_cli_with_arch(m, t.store.model_arch(m), Some("D:/data/shapes"), &t.model_cli);
        assert!(built.command.starts_with("folo val ") && built.command.contains("--save-thresholds "));
        t.clear_focus();
    });
    h.assert_keys(&[
        "pr-calibrate-thresholds",
        "pr-open-playground",
        "model-cli-val-split",
        "model-cli-save-thresholds",
    ]);

    h.act_settle(|t, cx| t.calibrate_model_thresholds(mid.clone(), dsid.clone(), Split::Val, cx));
    let expected = h.read(|t| {
        let cal = t.store.calibrations.get(&mid).and_then(|l| l.ready()).expect("calibrated");
        cal.validate().unwrap();
        assert!(!cal.per_class.is_empty());
        cal.global.best_conf
    });
    h.assert_keys(&["pr-copy-thresholds"]);

    h.mutate_frame(|t| t.play_conf = 0.53);
    h.activate_settle("model-try");
    h.check(|t| {
        t.route == Route::Playground && t.play_conf == 0.53 && t.play_thresholds.per_class.is_empty()
    });
    h.nav(Route::Model(mid.clone()));
    h.activate_settle("pr-open-playground");
    h.read(|t| {
        let want_conf = crate::screens::playground::round_conf(expected);
        assert!(t.route == Route::Playground && t.play_model_is(&mid));
        assert!((t.play_conf - want_conf).abs() < 1e-4 && !t.play_thresholds.per_class.is_empty());
    });
    h.drive(|t, w, cx| {
        t.play_conf = 0.35;
        t.play_thresholds.per_class.clear();
        t.store.calibrations.insert(mid.clone(), Load::Ready(folo_vision::ThresholdCalibration::default()));
        t.open_model_in_playground(mid.clone(), true, w, cx);
        assert!(t.play_conf > 0.05 && t.play_thresholds.per_class.is_empty());
    });
}

#[test]
fn folo2_new_run_colab_swarm_list_filters_int8_cli_arch_caches_and_models_compare() {
    let api = Arc::new(MockBackend::with_cloud_runs(4180, true));
    let req = ConnectCloud {
        provider: "colab".into(),
        name: "Training".into(),
        values: [("credentials_key".into(), "fixture".into())].into(),
    };
    let colab = api.connect_cloud(&req).unwrap();
    let mut h = AppHarness::open_with(api.clone());
    h.open_new_run(Some("ds_8f2c"));
    h.settle();
    h.act_settle(|t, cx| {
        t.cloud.providers = api.cloud_providers().into();
        t.cloud.connections = api.cloud_connections().into();
        t.nr_mut().run_on = Some(colab.id.clone());
        t.sync_compute(cx);
    });
    h.assert_keys(&["nr-run-on", "nr-gpu", "nr-swarm", "nr-preempt"]);
    h.check_eq(|t| t.preemption_retries(), Some(3));
    h.click_option("nr-preempt", 0);
    h.check_eq(|t| t.preemption_retries(), Some(0));
    h.check_eq(|t| t.colab_swarm_size(), 1);
    h.click_option("nr-swarm", 1);
    h.act(|t, cx| {
        let c = t.form_config(cx).unwrap().compute.unwrap();
        assert_eq!((c.connection_id.as_str(), c.swarm_size), (colab.id.as_str(), 2));
        t.store.features.retain(|s| s != folo_api::FEATURE_COLAB_SWARM);
        assert!(t.compute_blocked().is_some());
        t.store.features.push(folo_api::FEATURE_COLAB_SWARM.into());
        assert_eq!(t.preemption_retries(), Some(0));
        t.store.features.retain(|s| s != crate::cloud::SPOT_RESUME);
        assert_eq!(t.preemption_retries(), None);
        t.store.features.push(crate::cloud::SPOT_RESUME.into());
        let provider = t.cloud.providers.ready_mut().unwrap().iter_mut().find(|p| p.id == "colab").unwrap();
        provider.provisions = false;
        assert_eq!(t.preemption_retries(), None);
    });
    h.click_option("nr-run-on", 0);
    h.check(|t| t.nr().run_on.is_none() && t.nr().swarm_size == 1 && t.preemption_retries().is_none());
    h.assert_unmounted(&["nr-preempt"]);

    let mut h = AppHarness::open();
    h.check(|t| t.store.supports_folo2());
    h.open_new_run(Some("ds_8f2c"));
    h.settle();
    h.assert_keys(&["nr-arch-fam"]);
    h.act(|t, cx| {
        t.nr_set_arch_family(ArchFamily::Folo2, cx);
        t.nr_set_arch(2, cx);
        assert_eq!(t.nr().model_arch(), ModelArch::v2(Arch::M));
        assert!(t.nr().name.read(cx).text().starts_with("shapes-folo2-m-") && t.nr_folo2_blocked().is_none());
        t.nr_mut().run_on = Some("conn_runpod".into());
        assert!(t.nr_folo2_blocked().is_some_and(|m| m.contains("local-only")));
        t.nr_mut().run_on = None;
    });
    h.submit_new_run();
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none() && t.new_run_last.map(|x| (x.0, x.1)) == Some((ArchFamily::Folo2, 2)));
        let created = t.run_list()[0].clone();
        let arch = t.store.run_arch(&created);
        assert_eq!(arch, ModelArch::v2(Arch::M));
        assert!(t.store.api.run_cli(&created.id).unwrap().cli.contains("folo2-m"));
        t.open_new_run_from_arch(&created.config, arch, None, w, cx);
        assert_eq!(t.nr().model_arch(), ModelArch::v2(Arch::M));
    });

    let mut h = AppHarness::on(Route::Runs);
    h.assert_keys(&["runs-family-filter"]);
    h.clear_notify_settle(|t, _| t.run_family_filter = Some(ArchFamily::Folo2));
    assert_eq!(h.keys_with("run-row-"), vec!["run-row-run_d204"]);
    h.clear_notify_settle(|t, cx| {
        t.run_family_filter = None;
        t.set_text(&t.run_search, "folo2", cx);
    });
    assert_eq!(h.keys_with("run-row-"), vec!["run-row-run_d204"]);

    h.nav(Route::Models);
    h.assert_keys(&["models-family-filter", "models-compare"]);
    h.clear_notify_settle(|t, _| t.models_family_filter = Some(ArchFamily::Folo2));
    assert_eq!(h.keys_with("model-row-"), vec!["model-row-m_7c12"]);

    h.act(|t, cx| {
        (t.run_family_filter, t.models_family_filter) = (Some(ArchFamily::Folo2), Some(ArchFamily::Folo2));
        t.model_compare.ids = vec!["m_7c12".into(), "m_44c0".into()];
        t.set_mock_backend(ServerMode::Mock, cx);
    });
    h.check(|t| t.run_family_filter.is_none() && t.models_family_filter.is_none());
    h.check(|t| t.model_compare.ids.is_empty());
    h.ensure_core();

    let api = mock();
    let mut m = api.models().unwrap().into_iter().find(|m| m.id == "m_7c12").unwrap();
    assert_eq!(m.params, 1_980_992);
    m.path = Some("/weights/shapes-folo2-n.folo".into());
    for (policy, prefix, cmd_has, hint_has) in [
        (
            QuantF32Policy::Auto,
            true,
            "folo quantize --model /weights/shapes-folo2-n.folo --data /data/shapes",
            "FOLO v2 selective-f32",
        ),
        (QuantF32Policy::P5Tail, false, "--f32-policy p5-tail", "FOLO v2 P5 neck tail"),
    ] {
        let st = ModelCliState {
            mode: ModelCliMode::Export,
            export_format: CliExportFormat::Int8Quantize,
            quant_f32_policy: policy,
            ..Default::default()
        };
        let b = build_model_cli_with_arch(&m, ModelArch::v2(Arch::N), Some("/data/shapes"), &st);
        let ok = if prefix { b.command.starts_with(cmd_has) } else { b.command.contains(cmd_has) };
        assert!(ok && b.hint.as_deref().is_some_and(|s| s.contains(hint_has)));
    }
    let logs = api.logs("run_d204").unwrap();
    assert!(logs.lines.iter().any(|l| l.message.contains("folo train folo2-n")));
    assert!(logs.lines.iter().any(|l| l.message.contains("model: folo2-n · 2.58 M params")));
    let mut cfg = api.runs().unwrap()[0].config.clone();
    (cfg.arch, cfg.batch, cfg.imgsz, cfg.amp, cfg.compute) = (Arch::S, 16, 640, false, None);
    let est = api.estimate_run_with_arch(&cfg, Some("folo2-s")).unwrap();
    assert_eq!(est.basis.source, ThroughputSource::Reference);
    (cfg.name, cfg.arch, cfg.weights, cfg.compute) =
        ("ft-from-v2-weights".into(), Arch::N, Some("m_7c12".into()), None);
    let created = api.create_run(cfg).unwrap();
    assert!(api.known_archs().0.iter().any(|(id, a)| id == &created.id && a == "folo2-n"));

    h.drive(|t, w, cx| {
        let mut fake = t.run_list()[0].clone();
        (fake.id, fake.model_id, fake.config.arch, fake.config.weights) =
            ("run_ft_v2".into(), None, Arch::N, Some("m_7c12".into()));
        assert_eq!(t.store.run_arch(&fake), ModelArch::v2(Arch::N));

        t.open_new_run(Some("ds_8f2c"), w, cx);
        let f = t.nr_mut();
        (f.arch_family, f.arch, f.weights) = (ArchFamily::Folo, 0, Some("m_late_v2".into()));
        t.store.probing_model_archs.insert("m_late_v2".into());
        assert!(t.nr_arch_probe_pending() && t.nr_folo2_blocked().is_none());

        t.store.probing_model_archs.remove("m_late_v2");
        t.store.probed_model_archs.insert("m_late_v2".into());
        t.store.note_model_arch("m_late_v2", ModelArch::v2(Arch::L));
        t.sync_new_run_arch_after_probe(cx);
        assert!(!t.nr_arch_probe_pending() && t.nr().model_arch() == ModelArch::v2(Arch::L));

        let run_v2 = t.run_of("run_d204").id.clone();
        let f = t.nr_mut();
        (f.arch_family, f.arch, f.weights, f.source_run_id, f.arch_touched) =
            (ArchFamily::Folo, 0, Some("runs/prev/weights/best.folo".into()), Some(run_v2), false);
        t.close_new_run(w, cx);
        t.open_new_run(None, w, cx);
        assert_eq!(t.nr().model_arch(), ModelArch::v2(Arch::N));
        t.close_new_run(w, cx);

        (t.hold_loading, t.server_mode) = (true, ServerMode::Local);
        t.probe_model_arch("m_hold_test", cx);
        t.probe_run_arch("run_d204", cx);
        assert!(!t.store.probing_model_archs.contains("m_hold_test"));
        assert!(!t.store.probing_run_archs.contains("run_d204"));
        (t.hold_loading, t.server_mode) = (false, ServerMode::Mock);

        let gen0 = t.store.arch_probe_gen;
        t.store.probed_model_archs.insert("stale_m".into());
        t.store.probed_run_archs.insert("stale_r".into());
        t.store.run_archs.insert("stale_r".into(), ModelArch::v2(Arch::X));
        t.new_run_last = Some((ArchFamily::Folo2, 3, 2, 100.0));
        t.set_mock_backend(ServerMode::Mock, cx);
        assert!(t.store.arch_probe_gen != gen0 && t.new_run_last.is_none());
        assert!(
            !t.store.probed_model_archs.contains("stale_m") && !t.store.probed_run_archs.contains("stale_r")
        );
        assert!(!t.store.run_archs.contains_key("stale_r"));
        t.open_model_compare(Some("m_7c12".into()), w, cx);
        assert_eq!(t.model_compare.ids, vec!["m_7c12"]);
    });

    let mut h = AppHarness::open();
    h.drive_frame(|t, w, cx| {
        let mut r = t.run_of("run_d204").clone();
        (r.config.epochs, r.config.augment.close_mosaic, r.config.head) = (1, 10, Head::O2o);
        t.open_new_run_from_run(&r, &r.config, None, w, cx);
        let f = t.nr();
        assert!(!f.close_invalid && f.close_mosaic.round() as u32 == 0 && f.e2e);
        assert_eq!(f.model_arch(), ModelArch::v2(Arch::N));
    });
    h.app.run_until_idle();
    h.drive_frame(|t, w, cx| {
        assert!(!t.nr().close_invalid);
        t.submit_new_run(w, cx);
    });
    h.read(|t| {
        let c = &t.run_list()[0];
        let logs = t.store.api.logs(&c.id).unwrap();
        assert!(t.new_run.is_none() && t.store.run_arch(c) == ModelArch::v2(Arch::N));
        assert!(logs.lines.iter().any(|l| l.message.contains("folo train folo2-n")));
        assert!(logs.lines.iter().any(|l| l.message.contains("model: folo2-n · 2.58 M params")));
    });

    let next_cmp = |t: &FoloApp| {
        t.model_list().iter().find(|m| !t.model_compare.ids.contains(&m.id)).unwrap().id.clone()
    };
    h.drive_settle(|t, w, cx| t.open_model_compare(Some("m_7c12".into()), w, cx));
    h.act_settle(|t, cx| {
        let next = next_cmp(t);
        t.model_compare_add(next, cx);
    });
    let req_id = h.drive_frame(|t, w, cx| {
        let fourth = next_cmp(t);
        assert_eq!(t.model_compare.ids.len(), 3);
        t.model_compare_add(fourth.clone(), cx);
        assert!(t.model_compare.ids.len() == 4 && t.model_compare.ids[3] == fourth);
        w.focus(&t.fh(format!("model-cmp-open-{fourth}"), cx));
        fourth
    });
    let key = format!("model-cmp-open-{req_id}");
    h.check(|t| t.model_compare.ids.len() == 4 && t.model_compare.ids[3] == req_id);
    h.assert_mounted(&[&key]);
    h.assert_focused(&key);
    h.assert_unmounted(&["model-cmp-add"]);
    h.drive_settle(|t, w, cx| {
        let gen0 = t.store.arch_probe_gen;
        t.store.probed_model_archs.insert("stale_after_outage".into());
        t.reconnected(cx);
        assert!(t.store.arch_probe_gen != gen0 && !t.store.probed_model_archs.contains("stale_after_outage"));
        t.navigate(Route::Dataset("ds_3b91".into()), w, cx);
        (t.ds_tab, t.ds_cli.mode) = (DsTab::Statistics, DatasetCliMode::ExportCoco);
        cx.notify();
    });
    h.check(|t| t.page_max_y() > 0.0);
}

#[test]
fn replacement_checkpoint_refreshes_evaluation_and_drops_calibrated_cutoffs() {
    let id = "m_31aa";
    let mut h = AppHarness::open_live(mock(), 960., 620., crate::theme::Mode::Dark);
    h.nav(Route::Model(id.into()));
    h.activate_settle("pr-calibrate-thresholds");
    h.assert_mounted(&["pr-copy-thresholds"]);
    // A change to another checkpoint must preserve this calibration.
    h.mutate(|t| t.model_item_mut("m_31ab").bytes += 1);
    h.refresh_lists();
    h.settle();
    h.assert_mounted(&["pr-copy-thresholds"]);
    h.mutate_settle(|t| t.toasts.clear());
    h.capture_live("model-calibrated");

    let mut metrics = h.read(|t| t.store.model(id).unwrap().metrics.unwrap());
    metrics.map50 = 0.81;
    metrics.map50_95 = 0.53;
    metrics.best_f1_conf = Some(0.61);
    let replacement = Arc::new(MockBackend::new(4200, true).with_model_metrics(id, metrics));
    let expected = replacement.model_eval(id).unwrap();
    h.mutate(|t| t.store.api = replacement);
    h.refresh_lists();
    h.settle();
    h.capture_live("model-replaced");
    h.read(|t| {
        assert_eq!(t.store.model(id).unwrap().metrics, Some(metrics));
        let ev = t.store.evals[id].ready().unwrap();
        assert_eq!(ev.best_f1_conf, expected.best_f1_conf);
        assert_eq!(ev.per_class, expected.per_class);
        assert!(!t.store.calibrations.contains_key(id));
    });
    h.assert_unmounted(&["pr-copy-thresholds"]);
    h.activate_settle("pr-open-playground");
    h.check(|t| t.play_conf == 0.61 && t.play_thresholds.per_class.is_empty());
}

#[test]
fn replacement_checkpoint_rejects_old_evaluation_and_calibration_in_flight() {
    let (api, mut h) = AppHarness::open_mock();
    let id = "m_31aa";
    let mut metrics = h.read(|t| t.store.model(id).unwrap().metrics.unwrap());
    metrics.best_f1_conf = Some(0.61);
    let replacement = Arc::new(MockBackend::new(4200, true).with_model_metrics(id, metrics));
    let eval = h.hold_step(&api, "model_eval", |t, _, cx| t.ensure_eval(id, cx));
    let cal = api.hold("val_thresholds");
    let calibrate = |t: &mut FoloApp, cx: &mut folo_ui::Context<FoloApp>| {
        t.calibrate_model_thresholds(id.into(), "ds_8f2c".into(), Split::Val, cx);
    };
    h.step_cx(2, calibrate);
    cal.wait_held();
    h.step_cx(2, |t, cx| {
        t.store.api = replacement.clone();
        t.refresh_lists(cx);
    });
    h.step_read(2, |t| {
        assert!(!t.store.evals.contains_key(id));
        assert!(!t.store.calibrations.contains_key(id));
    });
    h.step_cx(2, |t, cx| t.ensure_eval(id, cx));
    let fresh = replacement.hold("val_thresholds");
    h.step_cx(3, calibrate);
    fresh.wait_held();
    drop((eval, cal));
    h.app.run_until_held(1);
    h.step_read(1, |t| {
        assert_eq!(t.store.evals[id].ready().unwrap().best_f1_conf, Some(0.61));
        assert!(t.store.calibrations[id].is_loading());
    });
    h.release(fresh);
    h.check(|t| t.store.calibrations[id].ready().unwrap().global.best_conf == 0.61);
}

#[test]
fn replacement_checkpoint_updates_active_playground_and_rejects_old_predictions() {
    let (api, mut h) = AppHarness::open_mock();
    let id = "m_31aa";
    h.nav(Route::Model(id.into()));
    h.activate_settle("pr-calibrate-thresholds");
    h.activate_settle("pr-open-playground");
    h.act_settle(|t, cx| t.play_dataset_image("ds_3b91", "img_03417", cx));
    let mut metrics = h.read(|t| {
        assert!(t.play_ready() && t.play_model_is(id));
        assert_eq!(t.play_conf, 0.464);
        assert_eq!(t.play_thresholds.per_class.len(), 3);
        t.store.model(id).unwrap().metrics.unwrap()
    });
    // Refresh another entry while Playground is open. Keep this model's cutoffs.
    h.mutate(|t| t.model_item_mut("m_31ab").bytes += 1);
    h.refresh_lists();
    h.settle();
    h.check(|t| t.play_conf == 0.464 && t.play_thresholds.per_class.len() == 3);
    metrics.best_f1_conf = Some(0.61);
    let replacement = Arc::new(MockBackend::new(4200, true).with_model_metrics(id, metrics));
    let old = h.hold_step(&api, "predict", |t, _, cx| t.run_predict(cx));
    h.step_cx(1, |t, cx| {
        t.store.api = replacement;
        t.refresh_lists(cx);
    });
    h.step_read(1, |t| {
        assert!(!t.store.calibrations.contains_key(id));
        assert_eq!(t.play_conf, 0.61);
        assert!(t.play_thresholds.per_class.is_empty());
        assert!(t.play_thresholds.import_note.is_none());
        assert!(t.play_ready() && !t.play_pred_pending);
    });
    h.release_settle(old);
    h.check(|t| t.play_compare.pred_a_meta.as_ref().unwrap().per_class_conf.is_empty());

    metrics.best_f1_conf = None;
    h.mutate(|t| t.store.api = Arc::new(MockBackend::new(4200, true).with_model_metrics(id, metrics)));
    h.refresh_lists();
    h.check(|t| t.play_conf == 0.25);
}

#[test]
fn replacement_checkpoint_preserves_manual_and_imported_playground_cutoffs() {
    let id = "m_31aa";
    let mut h = AppHarness::open();
    h.nav(Route::Model(id.into()));
    h.activate_settle("pr-calibrate-thresholds");
    h.activate_settle("pr-open-playground");
    h.act_settle(|t, cx| {
        t.set_play_conf(0.7, cx);
        let original = t.play_thresholds.per_class[&1];
        t.set_play_class_conf(1, 0.75, cx);
        t.set_play_class_conf(1, original, cx);
        t.model_item_mut(id).bytes += 1;
    });
    h.refresh_lists();
    h.settle();
    h.read(|t| {
        assert_eq!(t.play_conf, 0.7);
        assert_eq!(t.play_thresholds.per_class, [(1, 0.509)].into());
    });

    // A JSON import is an explicit choice even when it matches the old calibration exactly.
    h.nav(Route::Model(id.into()));
    h.activate_settle("pr-calibrate-thresholds");
    h.activate_settle("pr-open-playground");
    h.act_settle(|t, cx| {
        let (json, _, _) = t.build_play_thresholds_export().unwrap();
        assert!(t.apply_play_thresholds_json(&json, cx));
        let mut metrics = t.store.model(id).unwrap().metrics.unwrap();
        metrics.best_f1_conf = Some(0.61);
        t.store.api = Arc::new(MockBackend::new(4200, true).with_model_metrics(id, metrics));
    });
    h.refresh_lists();
    h.settle();
    h.check(|t| t.play_conf == 0.464 && t.play_thresholds.per_class.len() == 3);
}

//! Runs and Models live search + architecture filtering, completed/stopped run config cloning,
//! and Model Details inline class expansion + copy.

use std::sync::Arc;

use folo_ui::Focusable;

use super::test_helpers::AppHarness;
use super::{Route, RunFilter, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{Arch, RunStatus};
use crate::screens::models::filter_models;
use crate::screens::runs::filter_runs;

#[test]
fn runs_and_models_list_filters_reset_on_clear_reentry_and_backend_switch() {
    let mut h = AppHarness::open();

    // 1. Runs filter by arch & search, reset on re-entry, and empty Clear filters focuses run_search.
    h.nav(Route::Runs);
    h.assert_keys(&["runs-arch-filter"]);
    let total_runs = h.focus_keys().iter().filter(|k| k.starts_with("run-row-")).count();
    assert!(total_runs >= 2);
    let (r_id, r_arch, r_name) = h.read(|t| {
        let r = &t.store.runs.ready().unwrap()[0];
        (r.id.clone(), r.config.arch, r.name.clone())
    });
    h.notify_settle(|t, cx| {
        t.focus.borrow_mut().clear();
        t.run_arch_filter = Some(r_arch);
        t.run_search.update(cx, |i, cx| i.set_text(r_name, cx));
    });
    let shown: Vec<_> = h.focus_keys().into_iter().filter(|k| k.starts_with("run-row-")).collect();
    assert!(shown == [format!("run-row-{r_id}")] && shown.len() < total_runs);
    h.assert_keys(&["runs-search-clear"]);

    h.drive(|t, w, cx| {
        t.navigate(Route::Overview, w, cx);
        t.navigate(Route::Runs, w, cx);
    });
    h.drive(|t, _, cx| {
        assert!(
            t.run_filter == RunFilter::All
                && t.run_arch_filter.is_none()
                && t.run_search.read(cx).text().is_empty()
        )
    });

    h.notify_settle(|t, cx| {
        t.focus.borrow_mut().clear();
        (t.run_filter, t.run_arch_filter) = (RunFilter::Failed, Some(Arch::X));
        t.run_search.update(cx, |i, cx| i.set_text("no-such-run-xyz", cx));
    });
    h.assert_keys(&["runs-show-all"]);
    assert!(!h.focus_keys().iter().any(|k| k.starts_with("run-row-")));
    h.activate_enter("runs-show-all");
    h.drive(|t, w, cx| {
        assert!(t.run_filter == RunFilter::All && t.run_arch_filter.is_none());
        assert!(
            t.run_search.read(cx).text().is_empty() && t.run_search.read(cx).focus_handle(cx).is_focused(w)
        );
    });

    // 2. Models filter by arch & search, pure helpers match, empty Clear filters focuses model_search, backend switch resets all.
    h.nav(Route::Models);
    h.assert_keys(&["models-arch-filter"]);
    let total_models = h.focus_keys().iter().filter(|k| k.starts_with("model-row-")).count();
    assert!(total_models >= 2);
    let (m_id, m_arch, m_name) = h.read(|t| {
        let m = &t.store.models.ready().unwrap()[0];
        (m.id.clone(), m.arch, m.name.clone())
    });
    h.notify_settle(|t, cx| {
        t.focus.borrow_mut().clear();
        t.models_arch_filter = Some(m_arch);
        t.model_search.update(cx, |i, cx| i.set_text(m_name, cx));
    });
    let shown: Vec<_> = h.focus_keys().into_iter().filter(|k| k.starts_with("model-row-")).collect();
    assert!(shown == [format!("model-row-{m_id}")] && shown.len() < total_models);

    h.read(|t| {
        let runs = t.store.runs.ready().unwrap();
        assert!(
            !filter_runs(runs, RunFilter::All, None, &t.store.run_dataset_name(&runs[0]), |r| t
                .store
                .run_dataset_name(r))
            .is_empty()
        );
        let models = t.store.models.ready().unwrap();
        assert_eq!(filter_models(&t.store, models, None, &models[0].id).len(), 1);
    });

    h.notify_settle(|t, cx| {
        t.focus.borrow_mut().clear();
        t.models_arch_filter = Some(Arch::X);
        t.model_search.update(cx, |i, cx| i.set_text("no-such-model-xyz", cx));
    });
    h.assert_keys(&["models-filter-clear"]);
    assert!(!h.focus_keys().iter().any(|k| k.starts_with("model-row-")));
    h.activate_enter("models-filter-clear");
    h.drive(|t, w, cx| {
        assert!(t.models_arch_filter.is_none() && t.model_search.read(cx).text().is_empty());
        assert!(t.model_search.read(cx).focus_handle(cx).is_focused(w));
    });

    h.drive(|t, _, cx| {
        (t.run_arch_filter, t.models_arch_filter) = (Some(Arch::S), Some(Arch::M));
        t.run_search.update(cx, |i, cx| i.set_text("abc", cx));
        t.model_search.update(cx, |i, cx| i.set_text("xyz", cx));
        t.model_classes_expanded.insert("m_1".into());
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Mock, cx);
    });
    h.drive(|t, _, cx| {
        assert!(t.run_arch_filter.is_none() && t.run_search.read(cx).text().is_empty());
        assert!(
            t.models_arch_filter.is_none()
                && t.model_search.read(cx).text().is_empty()
                && t.model_classes_expanded.is_empty()
        );
    });
}

#[test]
fn clone_config_preserves_custom_batch_imgsz_and_model_details_classes_expand_copy() {
    let mut h = AppHarness::open();
    for status in [RunStatus::Completed, RunStatus::Stopped] {
        let run = h.drive(|t, w, cx| {
            let r = t.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.status == status).unwrap();
            (r.config.batch, r.config.imgsz) = (12, 512);
            let run = r.clone();
            (t.new_run, t.new_run_draft) = (None, None);
            t.focus.borrow_mut().clear();
            t.navigate(Route::Run(run.id.clone()), w, cx);
            run
        });
        h.settle();
        h.assert_keys(&["run-clone-cfg"]);
        h.activate_enter("run-clone-cfg");
        h.drive(|t, _, cx| {
            let cfg = t.form_config(cx).unwrap();
            assert_eq!(
                (cfg.dataset_id, cfg.arch, cfg.epochs, cfg.batch, cfg.imgsz),
                (run.config.dataset_id, run.config.arch, run.config.epochs, 12, 512)
            );
        });
    }

    let id = h.drive(|t, w, cx| {
        let m = &mut t.store.models.ready_mut().unwrap()[0];
        m.classes = vec!["circle".into(), "square".into(), "triangle".into()];
        let id = m.id.clone();
        t.focus.borrow_mut().clear();
        t.navigate(Route::Model(id.clone()), w, cx);
        id
    });
    h.settle();
    h.assert_keys(&["model-classes-copy"]);
    h.assert_no_keys(&["model-classes-toggle"]);

    let expected: Vec<_> = (0..15).map(|i| format!("class_{i}")).collect();
    let expected_clip = expected.join(", ");
    h.notify_settle(|t, _| t.store.models.ready_mut().unwrap()[0].classes = expected);
    h.assert_keys(&["model-classes-toggle", "model-classes-copy"]);

    h.activate_enter("model-classes-toggle");
    assert!(h.read(|t| t.model_classes_expanded.contains(&id)));
    h.key_down("enter");
    assert!(!h.read(|t| t.model_classes_expanded.contains(&id)));

    h.activate_enter("model-classes-copy");
    assert!(h.toast_titles().iter().any(|x| x == "Copied 15 classes") && h.clipboard() == expected_clip);
}

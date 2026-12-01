//! Deterministic tests for side-by-side Multi-Run Comparison (`Route::RunCompare`).

use std::sync::Arc;

use folo_ui::Primitive;

use super::test_helpers::AppHarness;
use super::{Route, Section};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, Backend, Optimizer, ResolvedOptimizer};
use crate::screens::runs::compare_data::{
    CompareMapMetric, CompareXAxis, RUN_COMPARE_MAX, default_compare_runs, hyperparam_rows, same_dataset,
};
use crate::screens::runs::{compare_best_badge_label, compare_legend_scope};
use crate::store::Load;
use crate::theme::Mode;

fn wide_paths(h: &mut AppHarness) -> Vec<(f64, f64, f64, f64)> {
    h.scene()
        .primitives
        .iter()
        .filter_map(|p| match p {
            Primitive::Path(path) if f64::from(path.bounds.size.width) > 120. => Some((
                f64::from(path.bounds.origin.x),
                f64::from(path.bounds.origin.y),
                f64::from(path.bounds.size.width),
                f64::from(path.bounds.size.height),
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn route_parsing_pinning_baseline_add_remove_and_delete_pruning() {
    assert_eq!(
        (Route::parse("runs-compare"), Route::parse("run-compare"), Route::RunCompare.section()),
        (Some(Route::RunCompare), Some(Route::RunCompare), Section::Runs)
    );

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::Runs);
    h.assert_keys(&["runs-compare", "runs-select-cmp"]);
    let all_runs = h.read(|t| t.store.runs.ready().unwrap().clone());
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
    h.assert_keys(&["run-cmp-add"]);
    h.drive_settle(|t, _, cx| {
        t.run_compare_add(removed_id.clone(), cx);
        assert!(t.run_compare.ids.contains(&removed_id) && t.run_compare.ids[0] == second_id);
    });

    h.drive_settle(|t, w, cx| t.open_palette(w, cx));
    assert!(h.read(|t| {
        t.palette.as_ref().unwrap().shown.iter().any(|(g, s)| *g == "Actions" && s == "Compare runs")
    }));
    h.drive(|t, w, cx| t.close_palette(w, cx));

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
        t.store
            .runs
            .ready()
            .unwrap()
            .iter()
            .find(|r| !r.status.is_active() && t.run_compare.ids.contains(&r.id))
            .map(|r| r.id.clone())
    }) {
        h.delete_run(&del_id);
        h.settle();
        assert!(!h.read(|t| t.run_compare.ids.contains(&del_id)));
    }
}

#[test]
fn chart_controls_hyperparam_diff_partial_failure_tooltips_and_viewports() {
    let api = MockBackend::new(4200, true);
    let runs = api.runs().unwrap();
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
    assert!(
        ds_row.differs
            && ds_row.off_base == [false, true]
            && !canon.iter().find(|r| r.label == "Learning rate").unwrap().differs
            && !canon.iter().find(|r| r.label == "Optimizer").unwrap().differs
    );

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

    for (w, ht, mode) in [(960., 620., Mode::Dark), (1120., 780., Mode::Light), (1280., 800., Mode::Dark)] {
        let mut h = AppHarness::open_keys(w, ht, mode);
        h.drive_settle(|t, w, cx| t.open_run_compare(None, w, cx));

        // Hover preserves memoized loss Arc.
        let p0 = h.drive_settle(|t, _, cx| {
            let p = t.run_compare.loss_cache.as_ref().map(|(_, v)| Arc::as_ptr(&v[0]) as usize);
            (t.run_compare.hover, t.run_compare.hover_on) = (Some(0.45), Some("cmp-loss"));
            cx.notify();
            p
        });
        assert!(
            p0.is_some()
                && p0
                    == h.read(|t| t
                        .run_compare
                        .loss_cache
                        .as_ref()
                        .map(|(_, v)| Arc::as_ptr(&v[0]) as usize))
        );

        // Mixed-dataset tooltip stability on 960 Dark and 1280 Light/Dark.
        h.notify_settle(|t, _| {
            let runs = t.store.runs.ready_mut().unwrap();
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
        h.hover((x + pw * 0.5) as f32, (y + ph * 0.5) as f32);
        h.settle();
        assert!(h.read(|t| t.run_compare.hover.is_some() && t.run_compare.hover_on.is_some()));
        let paths1 = wide_paths(&mut h);
        assert!(
            paths0.len() == paths1.len() && paths0.iter().zip(&paths1).all(|(a, b)| (a.1 - b.1).abs() < 0.5)
        );

        // Toggle chart controls, inject partial metric failure + Retry, reconcile external delete & empty state.
        let fid = h.drive_settle(|t, _, cx| {
            (t.run_compare.map_metric, t.run_compare.x_axis) =
                (CompareMapMetric::Map50, CompareXAxis::Progress);
            (
                t.run_compare.loss_part,
                t.run_compare.loss_smooth,
                t.run_compare.loss_log_y,
                t.run_compare.show_identical,
            ) = (1, false, true, true);
            t.run_compare.pinned_run = t.run_compare.ids.first().cloned();
            let fid = t.run_compare.ids[1].clone();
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
        assert!(h.read(|t| t.store.run_data.get(&fid).and_then(|l| l.ready()).is_some()));

        h.drive_settle(|t, _, cx| {
            let live = t.store.runs.ready().unwrap().clone();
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
        assert!(h.read(|t| t.run_compare.ids.is_empty()));
        h.assert_keys(&["run-cmp-empty-back"]);
    }
}

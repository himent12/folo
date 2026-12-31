//! Models of other vision tasks (`task`): listed with the others, never picked or offered where a detector is needed.

use super::Route;
use super::test_helpers::AppHarness;
use crate::api::{Model, ModelMetrics};
use crate::bench::Contender;
use crate::screens::playground::pick_default_model_b;
use crate::store::Load;

/// The app with a segmentation model as its first model: with a detector's classes and the best score, a default or a
/// ranking would pick it.
fn with_segmentation_model() -> (AppHarness, Model) {
    let mut h = AppHarness::open();
    let seg = h.drive_settle(|t, _, _| {
        let mut list = t.model_list().to_vec();
        let like = list.iter().find(|m| m.metrics.is_some() && m.fused != Some(true)).unwrap().clone();
        let metrics = like.metrics.map(|m| ModelMetrics { map50_95: 0.999, ..m });
        let task = Some("segment".to_string());
        let seg =
            Model { id: "m_seg".into(), name: "shapes-seg".into(), run_id: None, metrics, task, ..like };
        list.insert(0, seg.clone());
        t.store.models = Load::Ready(list);
        seg
    });
    (h, seg)
}

#[test]
fn models_of_other_tasks_are_listed_but_not_picked() {
    let (mut h, seg) = with_segmentation_model();
    h.nav(Route::Models);
    h.assert_keys(&["models-compare", "model-row-m_seg"]);

    h.read(|t| {
        let all = t.model_list();
        let detector = all.iter().find(|m| m.id != seg.id && m.classes == seg.classes).unwrap();
        assert!(t.store.best_model(None).is_some_and(|m| m.task.is_none()));
        assert!(pick_default_model_b(Some(detector), all).is_some_and(|m| m.task.is_none()));
        assert!(pick_default_model_b(None, all).is_some_and(|m| m.task.is_none()));

        assert!(t.comparison_options(None).iter().all(|m| m.task.is_none()));
    });

    // Compare from its page, and from a filtered list that has it first.
    let compared = |h: &mut AppHarness| {
        let ids = h.read(|t| t.model_compare.ids.clone());
        assert!(ids.len() == 2 && !ids.contains(&seg.id), "{ids:?}");
    };
    h.drive_settle(|t, w, cx| t.open_model_compare(Some(seg.id.clone()), w, cx));
    compared(&mut h);
    h.drive_settle(|t, _, cx| {
        t.model_compare.from_filter = Some(t.model_list().iter().map(|m| m.id.clone()).collect());
        cx.notify();
    });
    compared(&mut h);

    h.open_new_run(None);
    let weights = h.read(|t| t.nr_start_choices().into_iter().filter_map(|c| c.id).collect::<Vec<_>>());
    assert!(!weights.is_empty() && !weights.contains(&seg.id), "{weights:?}");
    h.dismiss();

    h.nav(Route::Benches);
    h.read(|t| {
        let mut bench = t.bench.list.ready().unwrap()[0].clone();
        bench.classes.clone_from(&seg.classes);
        let (teachers, entries) = (t.bench_teachers(&bench), t.bench_contenders(&bench));
        assert!(!teachers.is_empty() && teachers.iter().all(|m| m.task.is_none()));
        let models = entries.iter().filter(|c| matches!(c, Contender::Model(_))).count();
        assert!(models > 0 && !entries.contains(&Contender::Model(seg.id.clone())));
        // Nor as an option that is off, whose reason would name its classes: they fit here, and do not below.
        assert!(t.bench_non_teachers(&bench).iter().all(|m| m.task.is_none()));
        bench.classes = vec!["no model knows this".into()];
        let (others, unfit) = (t.bench_non_teachers(&bench), t.bench_unfit(&bench));
        assert!(!others.is_empty() && others.iter().all(|m| m.task.is_none()));
        assert!(!unfit.is_empty() && !unfit.contains(&Contender::Model(seg.id.clone())));
    });
}

#[test]
fn the_playground_offers_detectors_only() {
    let (mut h, seg) = with_segmentation_model();
    h.nav(Route::Playground);
    h.check(|t| t.play_model.as_ref().is_some_and(|id| *id != seg.id));
    let first = h.read(|t| t.store.detectors().next().unwrap().id.clone());
    h.click_option("play-model", 0);
    h.check_eq(|t| t.play_model.clone(), Some(first));

    // An image opened from the page of a segmentation model keeps the model of the Playground.
    h.read(|t| {
        assert_eq!(t.model_in_context(&Route::Model(seg.id.clone())), None);
        assert!(t.model_in_context(&Route::Model("m_not_loaded".into())).is_some());
    });

    h.mutate_settle(|t| t.store.models = Load::Ready(vec![seg]));
    h.check_eq(|t| t.open_image_blocked(), Some("Train a model first"));
    h.assert_unmounted(&["play-model"]);
}

#[test]
fn the_page_of_a_segmentation_model_has_no_detector_actions() {
    let (mut h, seg) = with_segmentation_model();
    let actions = ["model-compare", "model-export", "model-try", "model-cli-copy"];
    let detector = h.read(|t| t.store.detectors().next().unwrap().id.clone());
    h.nav(Route::Model(detector));
    h.assert_mounted(&actions);
    h.nav(Route::Model(seg.id.clone()));
    h.assert_unmounted(&actions);
    h.check(|t| !t.store.evals.contains_key(&seg.id));
}

//! Deterministic state, navigation, mutation, conflict, focus, and render tests for Agent Labeling.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;

use super::test_helpers::AppHarness;
use super::{FoloApp, Route, Section};
use crate::api::mock::MockBackend;
use crate::api::{
    Backend, FEATURE_AGENT_LABELING, ImportLabelImages, LabelEvent, LabelImage, LabelImageStatus,
    LabelJobStatus, LabelOutcome, LabelScope, LabelSource, LabelSubscription, LogLevel, LogLine,
    UpdateLabelImage, label_box_revision,
};
use crate::label::{
    LabelImageFilter, LabelJobFilter, SelectedBox, filter_label_images, filter_label_jobs, merge_log_lines,
    parse_class_list, route_label, validate_new_job,
};
use crate::store::Load;
use crate::theme::Mode;

const JOB: &str = "lb_4f10";

fn imgs<'a>(t: &'a FoloApp, id: &str) -> &'a [LabelImage] {
    t.label.images.get(id).and_then(|l| l.ready()).unwrap()
}

fn label_img<'a>(t: &'a FoloApp, id: &str) -> &'a LabelImage {
    imgs(t, JOB).iter().find(|i| i.id == id).unwrap()
}

#[test]
fn validation_routing_palette_job_crud_and_unsupported_backends() {
    assert_eq!(parse_class_list(" car, person , , bike\ntruck "), ["car", "person", "bike", "truck"]);
    for (n, c) in [("", "car"), ("job", "   ,  "), ("job", "car, Car"), ("job", "bad:class")] {
        assert!(validate_new_job(n, c, "").is_err());
    }
    assert_eq!(validate_new_job("line-check", "scratch, dent", "Tight boxes").unwrap(), ["scratch", "dent"]);
    assert_eq!(
        (
            Route::parse("labeling"),
            Route::parse("label"),
            Route::parse("label:lb_4f10"),
            Route::parse("label:"),
            Route::LabelJobs.section(),
            Route::LabelJob(JOB.into()).section(),
            route_label(&Route::LabelJob(JOB.into())),
            route_label(&Route::LabelJobs),
        ),
        (
            Some(Route::LabelJobs),
            Some(Route::LabelJobs),
            Some(Route::LabelJob(JOB.into())),
            None,
            Section::Labeling,
            Section::Labeling,
            Some(JOB),
            None,
        )
    );

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.press("ctrl-7");
    h.settle();
    assert_eq!(h.read(|t| t.route.clone()), Route::LabelJobs);
    h.drive_settle(|t, w, cx| t.open_palette(w, cx));
    let shown = h.read(|t| t.palette.as_ref().unwrap().shown.clone());
    assert!(
        [("Go to", "Labeling"), ("Actions", "New labeling job"), ("Labeling", "line-rejects")]
            .iter()
            .all(|w| shown.iter().any(|(g, s)| *g == w.0 && s == w.1))
    );
    h.drive(|t, w, cx| t.close_palette(w, cx));
    h.nav(Route::LabelJob(JOB.into()));
    assert_eq!(h.read(|t| t.parent_route()), Some(Route::LabelJobs));
    h.press("escape");
    assert_eq!(h.read(|t| t.route.clone()), Route::LabelJobs);

    let jobs = h.read(|t| t.label.jobs.ready().unwrap().clone());
    assert!(
        !jobs.is_empty()
            && (
                filter_label_jobs(&jobs, LabelJobFilter::All, "reject").len(),
                filter_label_jobs(&jobs, LabelJobFilter::All, "circle").len(),
                filter_label_jobs(&jobs, LabelJobFilter::Active, "").len(),
            ) == (1, 1, 0)
    );

    h.drive_settle(|t, w, cx| {
        t.open_new_label_job(w, cx);
        t.submit_new_label_job(cx);
    });
    assert!(h.read(|t| t.label.new_job.as_ref().and_then(|f| f.error.as_ref()).is_some()));
    h.drive_settle(|t, _, cx| {
        let f = t.label.new_job.as_ref().unwrap();
        for (ti, v) in [
            (&f.name, "pcb-defects"),
            (&f.classes, "solder_bridge, missing_pin"),
            (&f.path, "D:/images/pcb-batch-1"),
            (&f.instructions, "Tight boxes around defects."),
        ] {
            ti.clone().update(cx, |i, cx| i.set_text(v, cx));
        }
        t.submit_new_label_job(cx);
    });
    let (new_id, imgs_before) = h.read(|t| {
        let Route::LabelJob(id) = &t.route else { panic!("expected LabelJob") };
        assert!(t.label.new_job.is_none());
        (id.clone(), imgs(t, id).len())
    });
    assert!(imgs_before > 0);
    h.drive_settle(|t, w, cx| {
        t.open_add_label_folder(&new_id, w, cx);
        t.label
            .add_folder
            .as_ref()
            .unwrap()
            .path
            .clone()
            .update(cx, |i, cx| i.set_text("D:/images/pcb-batch-2", cx));
        t.submit_add_label_folder(cx);
    });
    assert!(h.read(|t| imgs(t, &new_id).len()) > imgs_before);
    h.drive_settle(|t, _, cx| t.delete_label_job(&new_id, cx));
    h.read(|t| assert!(t.route == Route::LabelJobs && t.label.removed.contains(&new_id)));

    let mut unsup = AppHarness::open_api_keys(
        Arc::new(MockBackend::new(4200, true).without_bench()),
        1120.,
        720.,
        Mode::Dark,
    );
    assert!(!unsup.read(|t| t.store.features.iter().any(|f| f == FEATURE_AGENT_LABELING)));
    unsup.nav(Route::LabelJobs);
    unsup.read(|t| assert!(t.label_unsupported() && matches!(t.label.jobs, Load::Idle)));

    let mut fail =
        AppHarness::open_api_keys(Arc::new(MockBackend::new(4200, true).failing()), 1120., 720., Mode::Light);
    fail.nav(Route::LabelJobs);
    fail.nav(Route::LabelJob(JOB.into()));
    assert!(fail.read(|t| t.store.system.error().is_some()));
}

#[test]
fn review_workspace_keyboard_mutations_conflicts_agent_and_export() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Light);
    h.nav(Route::LabelJob(JOB.into()));

    h.notify_settle(|t, _| {
        t.label.img_filter = LabelImageFilter::ToReview;
        t.reconcile_selected_label_image(JOB);
    });
    let (id0, id1) = h.read(|t| {
        let s = t.current_filtered_label_images(JOB);
        assert!(s.len() >= 2 && t.label.selected_image.as_deref() == Some(s[0].id.as_str()));
        (s[0].id.clone(), s[1].id.clone())
    });

    h.press("right");
    assert_eq!(h.read(|t| t.label.selected_image.clone()), Some(id1));
    h.press("left");
    assert_eq!(h.read(|t| t.label.selected_image.clone()), Some(id0));
    h.press("b");
    assert!(!h.read(|t| t.label.show_boxes));
    h.press("b");
    h.press("l");
    assert!(!h.read(|t| t.label.show_labels));
    h.press("+");
    assert!(h.read(|t| t.label.zoom > 1.0));
    h.press("0");
    assert_eq!(h.read(|t| t.label.zoom), 1.0);

    let (target_img, orig_boxes) = h.drive_settle(|t, _, cx| {
        let im = imgs(t, JOB)
            .iter()
            .find(|i| i.status == LabelImageStatus::Labeled && !i.reviewed && !i.boxes.is_empty())
            .unwrap()
            .clone();
        t.select_label_image(im.id.clone(), cx);
        t.label.selected_box =
            Some(SelectedBox { image_id: im.id.clone(), index: 0, revision: label_box_revision(&im.boxes) });
        cx.notify();
        (im.id, im.boxes)
    });

    let next_cls = u32::from(orig_boxes[0].class != 1);
    h.press(&(next_cls + 1).to_string());
    h.settle();
    h.read(|t| {
        assert!(t.label.editor.is_dirty_for(JOB, &target_img) && t.label.editor.draft[0].class == next_cls)
    });
    h.press("ctrl-s");
    h.settle();
    h.read(|t| {
        let im = label_img(t, &target_img);
        assert!(
            !t.label.editor.is_dirty_for(JOB, &target_img)
                && im.boxes[0].class == next_cls
                && im.source == Some(LabelSource::Manual)
        );
    });

    h.press("delete");
    h.settle();
    h.read(|t| {
        assert!(
            t.label.editor.draft.len() == orig_boxes.len() - 1
                && t.label.editor.is_dirty_for(JOB, &target_img)
        )
    });
    h.press("ctrl-s");
    h.settle();
    assert_eq!(h.read(|t| label_img(t, &target_img).boxes.len()), orig_boxes.len() - 1);

    let unrev = h.drive_settle(|t, _, cx| {
        let id = imgs(t, JOB)
            .iter()
            .find(|i| i.status == LabelImageStatus::Labeled && !i.reviewed && i.id != target_img)
            .unwrap()
            .id
            .clone();
        t.select_label_image(id.clone(), cx);
        id
    });
    h.press("enter");
    h.settle();
    assert!(!h.read(|t| label_img(t, &unrev).reviewed));
    h.press("a");
    h.settle();
    assert!(h.read(|t| label_img(t, &unrev).reviewed));

    let err = api
        .update_label_image(
            JOB,
            &target_img,
            &UpdateLabelImage { boxes: Some(Vec::new()), reviewed: Some(true), expect: Some("stale".into()) },
        )
        .unwrap_err();
    assert_eq!((err.code.as_str(), err.status), ("label_boxes_changed", Some(409)));
    assert!(h.read(|t| {
        filter_label_images(imgs(t, JOB), LabelImageFilter::All, Some(0))
            .iter()
            .all(|im| im.boxes.iter().any(|b| b.class == 0))
    }));

    assert!(h.read(|t| {
        let j = t.label_job_by_id(JOB).unwrap();
        j.counts.pending + j.counts.failed > 0
    }));
    h.drive_settle(|t, _, cx| t.start_label_run(JOB, LabelScope::Unlabeled, cx));
    h.read(|t| {
        let j = t.label_job_by_id(JOB).unwrap();
        assert_eq!(
            (j.counts.pending, j.counts.failed, j.counts.labeled, j.run.as_ref().and_then(|r| r.outcome)),
            (0, 0, j.counts.images, Some(LabelOutcome::Completed))
        );
    });

    let ds_before = h.read(|t| t.store.datasets.ready().map_or(0, Vec::len));
    h.drive_settle(|t, w, cx| {
        let job = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&job, w, cx);
        t.label
            .export_ds
            .as_ref()
            .unwrap()
            .name
            .clone()
            .update(cx, |i, cx| i.set_text("line-rejects-v1", cx));
        t.submit_export_label_dataset(cx);
    });
    h.read(|t| {
        assert!(
            t.store.datasets.ready().map_or(0, Vec::len) == ds_before + 1
                && t.label_job_by_id(JOB).and_then(|j| j.dataset_id.as_ref()).is_some()
        )
    });
}

#[test]
fn labeling_regressions_focus_restoration_locked_guard_sse_cleanup_and_viewports() {
    for rw in [668.0_f32, 708.0, 822.0, 852.0, 1000.0] {
        let n = crate::screens::label::filmstrip_max_tiles(rw);
        assert!(n as f32 * 72.0 + n.saturating_sub(1) as f32 * 6.0 <= rw - 30.0);
    }
    let api = Arc::new(MockBackend::new(4200, true));
    let before = api.label_images(JOB, 0, 500).unwrap().images;
    api.delete_label_image(JOB, &before[0].id).unwrap();
    assert!(
        !api.import_label_images(JOB, &ImportLabelImages { path: "D:/more".into() })
            .unwrap()
            .added
            .is_empty()
    );
    let after = api.label_images(JOB, 0, 500).unwrap().images;
    assert_eq!(
        after.iter().map(|i| i.id.as_str()).collect::<std::collections::HashSet<_>>().len(),
        after.len()
    );

    let mut h = AppHarness::open_api_keys(api, 1280., 800., Mode::Dark);
    h.nav(Route::LabelJob(JOB.into()));
    let (tid, orig_len) = h.drive_settle(|t, _, cx| {
        let im = imgs(t, JOB).iter().find(|i| !i.boxes.is_empty()).unwrap().clone();
        t.select_label_image(im.id.clone(), cx);
        t.label.selected_box =
            Some(SelectedBox { image_id: im.id.clone(), index: 0, revision: "stale-rev".into() });
        t.delete_selected_label_box(JOB, &im.id, cx);
        (im.id, im.boxes.len())
    });
    h.read(|t| {
        assert!(
            label_img(t, &tid).boxes.len() == orig_len
                && t.label.selected_box.is_none()
                && t.label.review_error.as_ref().map(|e| e.code.as_str()) == Some("label_boxes_changed")
        )
    });

    h.drive_frame(|t, w, cx| {
        t.open_add_label_folder(JOB, w, cx);
        t.label.add_folder.as_ref().unwrap().path.clone().update(cx, |i, cx| i.set_text("D:/extra", cx));
        t.menu_open = Some("label-agent");
        cx.notify();
    });
    h.press("ctrl-enter");
    h.read(|t| assert!(t.menu_open.is_none() && t.label.add_folder.as_ref().is_some_and(|f| !f.submitting)));
    h.press("escape");

    let line =
        |m: &str| LogLine { t: "2026-01-01T00:00:00Z".into(), level: LogLevel::Info, message: m.into() };
    let mut snap = vec![line("a"), line("b"), line("c")];
    merge_log_lines(&mut snap, vec![line("b"), line("c"), line("d")]);
    merge_log_lines(&mut snap, vec![line("b"), line("c")]);
    assert_eq!(snap.iter().map(|l| l.message.as_str()).collect::<Vec<_>>(), ["a", "b", "c", "d"]);
    assert_eq!(
        h.drive(|t, _, _| {
            let g0 = t.label.epoch;
            t.clear_label();
            (g0 + 1, t.label.epoch)
        }),
        h.read(|t| (t.label.epoch, t.label.epoch))
    );

    // Focus restoration across LabelJobs and LabelJob forms, delete confirms, empty CTAs, and unmounted opener fallback.
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::LabelJobs);
    h.drive_frame(|t, w, cx| {
        t.open_new_label_job(w, cx);
        t.close_new_label_job(w, cx);
    });
    assert!(h.is_focused("label-new"));
    h.drive_frame(|t, w, cx| t.open_new_label_job(w, cx));
    h.press("escape");
    assert!(h.is_focused("label-new"));

    h.nav(Route::LabelJob(JOB.into()));
    for (close_directly, key) in [(true, "label-add-folder"), (false, "label-add-folder")] {
        h.drive_frame(|t, w, cx| {
            t.open_add_label_folder(JOB, w, cx);
            if close_directly {
                t.close_add_label_folder(w, cx);
            }
        });
        if !close_directly {
            h.press("escape");
        }
        assert!(h.is_focused(key));
    }
    h.drive_frame(|t, w, cx| {
        let j = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&j, w, cx);
        t.close_export_label_dataset(w, cx);
    });
    assert!(h.is_focused("label-export-open"));
    h.notify_frame(|t, _| t.label.confirm_delete_job = Some(JOB.into()));
    h.press("escape");
    assert!(h.is_focused("label-del-job"));
    h.notify_frame(|t, _| {
        t.label.confirm_delete_image = Some((JOB.into(), t.label.selected_image.clone().unwrap()))
    });
    h.press("escape");
    assert!(h.is_focused("label-rm-img"));

    h.drive_frame(|t, w, cx| {
        t.navigate(Route::LabelJobs, w, cx);
        (t.label.list_stale, t.label.jobs) = (false, Load::Ready(Vec::new()));
        cx.notify();
    });
    h.drive_frame(|t, w, cx| {
        t.focus_key("label-empty-new", w, cx);
        t.open_new_label_job(w, cx);
    });
    h.press("escape");
    assert!(h.is_focused("label-empty-new"));

    h.drive_frame(|t, w, cx| {
        t.label.jobs = t.store.api.label_jobs().into();
        t.navigate(Route::LabelJob(JOB.into()), w, cx);
        t.label.images.insert(JOB.into(), Load::Ready(Vec::new()));
        cx.notify();
    });
    h.drive_frame(|t, w, cx| {
        t.focus_key("label-imgs-empty-add", w, cx);
        t.open_add_label_folder(JOB, w, cx);
    });
    h.press("escape");
    assert!(h.is_focused("label-imgs-empty-add"));

    h.drive_frame(|t, w, cx| {
        t.focus_key("label-export-open", w, cx);
        let j = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&j, w, cx);
        t.label.jobs.ready_mut().unwrap().iter_mut().find(|x| x.id == JOB).unwrap().status =
            LabelJobStatus::Running;
        cx.notify();
    });
    h.press("escape");
    assert!(h.drive(|t, w, _| t.root_focus.is_focused(w)));

    // Locked Labeling image blocks Delete and 1-9; leaving LabelJob drops SSE; viewports render cleanly.
    let (locked_id, locked_boxes) = h.drive_frame(|t, _, cx| {
        t.label.jobs.ready_mut().unwrap().iter_mut().find(|x| x.id == JOB).unwrap().status =
            LabelJobStatus::Idle;
        t.label.images.insert(JOB.into(), t.store.api.label_images(JOB, 0, 500).map(|p| p.images).into());
        let im = t
            .label
            .images
            .get_mut(JOB)
            .and_then(|l| l.ready_mut())
            .unwrap()
            .iter_mut()
            .find(|i| !i.boxes.is_empty())
            .unwrap();
        im.status = LabelImageStatus::Labeling;
        let (id, boxes) = (im.id.clone(), im.boxes.clone());
        t.label.selected_image = Some(id.clone());
        t.label.selected_box =
            Some(SelectedBox { image_id: id.clone(), index: 0, revision: label_box_revision(&boxes) });
        t.label.review_error = None;
        cx.notify();
        (id, boxes)
    });
    let key = (u32::from(locked_boxes[0].class != 1) + 1).to_string();
    for k in ["delete", key.as_str()] {
        h.drive(|t, _, _| t.label.review_error = None);
        h.press(k);
        h.read(|t| {
            let im = label_img(t, &locked_id);
            assert!(
                im.boxes.len() == locked_boxes.len()
                    && im.boxes[0].class == locked_boxes[0].class
                    && t.label.review_error.as_ref().map(|e| e.code.as_str()) == Some("label_job_active")
                    && !t.label.mutating
            );
        });
    }

    let (_tx, rx) = channel::<LabelEvent>();
    let (sub, cancel) = LabelSubscription::new(rx);
    h.drive(|t, w, cx| {
        (t.label.events, t.label.sub_for, t.label.pending_advance) =
            (Some((JOB.into(), sub)), Some(JOB.into()), Some((JOB.into(), locked_id, "next".into())));
        t.navigate(Route::Overview, w, cx);
    });
    assert!(
        h.read(|t| t.label.events.is_none()
            && t.label.sub_for.is_none()
            && t.label.selected_image.is_none()
            && t.label.pending_advance.is_none())
            && cancel.load(Ordering::Relaxed)
    );

    for (w, ht) in [(780., 700.), (1120., 760.), (1440., 900.)] {
        let mut s = AppHarness::open_keys(w, ht, Mode::Light);
        s.nav(Route::LabelJobs);
        s.nav(Route::LabelJob(JOB.into()));
    }
}

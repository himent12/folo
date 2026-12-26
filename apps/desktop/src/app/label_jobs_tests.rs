//! Deterministic state, navigation, CRUD, review workspace, conflict, focus restoration,
//! locked-image guard, SSE cleanup, and viewport tests for Agent Labeling jobs.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;

use super::test_helpers::{AppHarness, mock};
use super::{Route, Section};
use crate::api::mock::MockBackend;
use crate::api::{
    Backend, FEATURE_AGENT_LABELING, ImportLabelImages, LabelEvent, LabelImageStatus, LabelJobStatus,
    LabelOutcome, LabelScope, LabelSource, LabelSubscription, LogLevel, LogLine, UpdateLabelImage,
    label_box_revision,
};
use crate::label::{
    LabelImageFilter, LabelJobFilter, SelectedBox, filter_label_images, filter_label_jobs, merge_log_lines,
    parse_class_list, route_label, validate_new_job,
};
use crate::store::Load;
use crate::theme::Mode;

pub(super) const JOB: &str = "lb_4f10";

/// Open the same seeded job for keyboard review and pointer editing.
pub(super) fn open_job(width: f32, height: f32, mode: Mode) -> (Arc<MockBackend>, AppHarness) {
    let api = mock();
    let mut h = AppHarness::open_api_keys(api.clone(), width, height, mode);
    h.nav(Route::LabelJob(JOB.into()));
    (api, h)
}

#[test]
fn switching_agents_resets_model_fast_and_effort_in_labeling_and_rl() {
    use crate::api::{LabelAgentId, LabelEffort};

    let mut h = AppHarness::open_keys(1440., 960., Mode::Dark);
    for (route, agent, model, fast, effort) in [
        (Route::LabelJob(JOB.into()), "label-agent", "label-model", "label-fast", LabelEffort::Low),
        (Route::Rl, "rl-agent-select", "rl-model-select", "rl-fast", LabelEffort::High),
    ] {
        h.nav(route);
        let settings = |app: &super::FoloApp| match &app.route {
            Route::LabelJob(_) => (app.label.agent_id, app.label.model_idx, app.label.fast, app.label.effort),
            Route::Rl => (Some(app.rl.agent_id), app.rl.model_idx, app.rl.fast, app.rl.effort),
            other => panic!("unexpected route while selecting {agent}: {other:?}"),
        };
        // Pick Codex, then its first non-default model, and enable Fast.
        for menu in [agent, model] {
            h.activate(menu);
            h.assert_menu(Some(menu));
            h.press_all(&["home", "down", "enter"]);
        }
        h.activate(fast);
        assert_eq!(h.read(settings), (Some(LabelAgentId::Codex), 1, true, LabelEffort::Medium), "{agent}");

        h.activate(agent);
        h.press_all(&["end", "enter"]);
        assert_eq!(h.read(settings), (Some(LabelAgentId::Antigravity), 0, false, effort), "{agent}");
        h.assert_unmounted(&[fast]);
    }
}

#[test]
fn validation_routing_palette_job_crud_and_unsupported_backends() {
    assert_eq!(parse_class_list(" car, person , , bike\ntruck "), ["car", "person", "bike", "truck"]);
    for (n, c) in [("", "car"), ("job", "   ,  "), ("job", "car, Car"), ("job", "bad:class")] {
        assert!(validate_new_job(n, c, "").is_err());
    }
    assert_eq!(validate_new_job("line-check", "scratch, dent", "Tight boxes").unwrap(), ["scratch", "dent"]);
    for (raw, want) in [
        ("labeling", Some(Route::LabelJobs)),
        ("label", Some(Route::LabelJobs)),
        ("label:lb_4f10", Some(Route::LabelJob(JOB.into()))),
        ("label:", None),
    ] {
        assert_eq!(Route::parse(raw), want);
    }
    let job_route = Route::LabelJob(JOB.into());
    assert_eq!((Route::LabelJobs.section(), job_route.section()), (Section::Labeling, Section::Labeling));
    assert_eq!((route_label(&job_route), route_label(&Route::LabelJobs)), (Some(JOB), None));

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.press_settle("ctrl-7");
    h.assert_route(Route::LabelJobs);
    h.open_palette();
    let shown = h.read(|t| t.pal().shown.clone());
    for w in [("Go to", "Labeling"), ("Actions", "New labeling job"), ("Labeling", "line-rejects")] {
        assert!(shown.iter().any(|row| row.group == w.0 && row.title == w.1));
    }
    h.close_palette();
    h.nav(job_route);
    h.check_eq(|t| t.parent_route(), Some(Route::LabelJobs));
    h.press("escape");
    h.assert_route(Route::LabelJobs);

    let jobs = h.read(|t| t.label.jobs.ready().unwrap().clone());
    assert!(!jobs.is_empty());
    assert_eq!(filter_label_jobs(&jobs, LabelJobFilter::All, "reject").len(), 1);
    assert_eq!(filter_label_jobs(&jobs, LabelJobFilter::All, "circle").len(), 1);
    assert_eq!(filter_label_jobs(&jobs, LabelJobFilter::Active, "").len(), 0);

    h.drive_settle(|t, w, cx| {
        t.open_new_label_job(w, cx);
        t.submit_new_label_job(cx);
    });
    h.check(|t| t.label.new_job.as_ref().and_then(|f| f.error.as_ref()).is_some());
    h.act_settle(|t, cx| {
        let f = t.label.new_job.as_ref().unwrap();
        for (ti, v) in [
            (&f.name, "pcb-defects"),
            (&f.classes, "solder_bridge, missing_pin"),
            (&f.path, "D:/images/pcb-batch-1"),
            (&f.instructions, "Tight boxes around defects."),
        ] {
            t.set_text(ti, v, cx);
        }
        t.submit_new_label_job(cx);
    });
    let (new_id, imgs_before) = h.read(|t| {
        let Route::LabelJob(id) = &t.route else { panic!("expected LabelJob") };
        assert!(t.label.new_job.is_none());
        (id.clone(), t.label_imgs(id).len())
    });
    assert!(imgs_before > 0);
    h.drive_settle(|t, w, cx| {
        t.open_add_label_folder(&new_id, w, cx);
        t.set_text(&t.label.add_folder.as_ref().unwrap().path, "D:/images/pcb-batch-2", cx);
        t.submit_add_label_folder(cx);
    });
    h.check(|t| t.label_imgs(&new_id).len() > imgs_before);
    h.act_settle(|t, cx| t.delete_label_job(&new_id, cx));
    h.check(|t| t.route == Route::LabelJobs && t.label.removed.contains(&new_id));

    let mut unsup = AppHarness::open_api_keys(
        Arc::new(MockBackend::new(4200, true).without_bench()),
        1120.,
        720.,
        Mode::Dark,
    );
    unsup.check(|t| !t.store.features.iter().any(|f| f == FEATURE_AGENT_LABELING));
    unsup.nav(Route::LabelJobs);
    unsup.check(|t| t.label_unsupported() && matches!(t.label.jobs, Load::Idle));

    let mut fail =
        AppHarness::open_api_keys(Arc::new(MockBackend::new(4200, true).failing()), 1120., 720., Mode::Light);
    fail.nav(Route::LabelJobs);
    fail.nav(Route::LabelJob(JOB.into()));
    fail.check(|t| t.store.system.error().is_some());
}

#[test]
fn edits_keep_box_indices_and_preserve_unrelated_changes_when_reopened() {
    let (api, mut h) = open_job(1120., 720., Mode::Dark);
    let before = h.read(|t| t.label_job_by_id(JOB).unwrap().clone());
    assert!(before.counts.boxes > 0 && before.classes.len() > 1);
    // A job event can omit boxes on non-labeled images from the aggregate.
    // The loaded annotations must still protect class positions.
    h.act(|t, _| {
        t.label_job_mut(JOB).counts.boxes = 0;
        assert!(t.label_job_has_boxes(JOB));
    });
    h.activate_settle("label-edit");
    h.assert_mounted(&["label-edit-submit", "label-edit-cancel"]);
    let assert_error = |h: &mut AppHarness, message: &str| {
        h.read(|app| {
            let error = app.label.new_job.as_ref().unwrap().error.as_ref();
            assert!(
                error.is_some_and(|e| e.message.contains(message)),
                "expected {message:?}, got {error:?}"
            );
        });
    };
    let mut swapped = before.classes.clone();
    swapped.swap(0, 1);
    for text in ["missing classes".to_string(), swapped.join(", ")] {
        h.act_settle(|t, cx| {
            let f = t.label.new_job.as_ref().unwrap();
            t.set_text(&f.classes, &text, cx);
            t.submit_label_form(cx);
        });
        assert_error(&mut h, "class position");
    }
    let mut changed = before.classes.clone();
    changed[0] = "seal".into();
    changed.push("scratch".into());
    h.act_settle(|t, cx| {
        let f = t.label.new_job.as_ref().unwrap();
        t.set_text(&f.name, "Seal review", cx);
        t.set_text(&f.classes, changed.join(", "), cx);
        t.set_text(&f.instructions, "Mark the outer rim.", cx);
        t.submit_label_form(cx);
    });
    h.check(|t| t.label.new_job.is_none());
    h.assert_focused("label-edit");
    let saved = api.label_jobs().unwrap().into_iter().find(|j| j.id == JOB).unwrap();
    assert_eq!(saved.name, "Seal review");
    assert_eq!(saved.classes, changed);
    assert_eq!(saved.instructions, "Mark the outer rim.");
    assert_eq!(saved.counts.boxes, before.counts.boxes);

    h.nav(Route::LabelJobs);
    h.nav(Route::LabelJob(JOB.into()));
    h.activate_settle("label-edit");
    let update = crate::api::UpdateLabelJob {
        instructions: Some("Mark the rim.\nSkip shadows.".into()),
        ..Default::default()
    };
    api.update_label_job(JOB, &update).unwrap();
    // The other client's update is on the server but its event has not arrived.
    h.act_settle(|t, cx| {
        let f = t.label.new_job.as_ref().unwrap();
        t.set_text(&f.instructions, "Stale client", cx);
        t.submit_label_form(cx);
    });
    h.check(|t| t.label.new_job.as_ref().unwrap().error.as_ref().unwrap().code == "label_job_changed");
    let remote = api.label_jobs().unwrap().into_iter().find(|j| j.id == JOB).unwrap();
    assert_eq!(remote.instructions, update.instructions.unwrap());
    h.act_settle(|t, cx| {
        t.label.jobs = t.store.api.label_jobs().into();
        let f = t.label.new_job.as_ref().unwrap();
        t.set_text(&f.instructions, "Overwrite", cx);
        t.submit_label_form(cx);
    });
    assert_error(&mut h, "changed on the server");
    h.press_settle("escape");
    h.assert_route(Route::LabelJob(JOB.into()));
    h.activate_settle("label-edit");
    h.act_settle(|t, cx| {
        t.set_text(&t.label.new_job.as_ref().unwrap().name, "Seals", cx);
        t.submit_label_form(cx);
    });
    let final_job = api.label_jobs().unwrap().into_iter().find(|j| j.id == JOB).unwrap();
    assert_eq!(final_job.name, "Seals");
    assert_eq!(final_job.instructions, "Mark the rim.\nSkip shadows.");
    h.activate_settle("label-edit");
    let seq = h.read(|t| t.label.jobs_seq);
    h.activate_settle("label-edit-submit");
    h.assert_focused("label-edit");
    assert_eq!(h.read(|t| t.label.jobs_seq), seq, "an unchanged form needs no PUT");

    // A relist can drop the previous class. The visible filter and selection
    // must agree even when that class was the only one selected.
    h.act_settle(|t, cx| {
        t.label.class_filter = Some(final_job.classes.len() as u32);
        t.label.selected_image = None;
        t.refresh_label_jobs(cx);
    });
    h.check(|t| t.label.class_filter.is_none() && t.label.selected_image.is_some());
}

#[test]
fn class_changes_discard_incompatible_redo_after_save_relist_or_event() {
    use crate::api::{BBox, CreateLabelJob, UpdateLabelJob};
    let api = mock();
    let job = api
        .create_label_job(&CreateLabelJob {
            name: "Empty images".into(),
            path: Some("D:/images/parts".into()),
            classes: vec!["bolt".into(), "nut".into(), "washer".into()],
            instructions: String::new(),
        })
        .unwrap();
    assert_eq!(job.counts.boxes, 0);
    let mut h = AppHarness::open_api_keys(api.clone(), 1120., 720., Mode::Dark);
    h.nav(Route::LabelJob(job.id.clone()));
    let make_redo = |t: &mut super::FoloApp, class| {
        let ed = &mut t.label.editor;
        assert_eq!(ed.job_id.as_ref(), Some(&job.id));
        ed.draw_class = class;
        ed.add_box(BBox { class, x1: 10., y1: 10., x2: 20., y2: 20. });
        assert!(ed.undo() && !ed.is_dirty() && ed.can_redo());
    };
    h.act(|t, _| make_redo(t, 2));
    h.activate_settle("label-edit");
    h.act_settle(|t, cx| {
        let form = t.label.new_job.as_ref().unwrap();
        t.set_text(&form.classes, "bolt, nut", cx);
        t.submit_label_form(cx);
    });
    h.check(|t| !t.label.editor.can_redo() && t.label.editor.draw_class < 2);
    h.act(|t, _| make_redo(t, 1));
    let update = |classes: &[&str]| {
        api.update_label_job(
            &job.id,
            &UpdateLabelJob {
                classes: Some(classes.iter().map(|c| c.to_string()).collect()),
                ..Default::default()
            },
        )
        .unwrap()
    };
    update(&["bolt", "nut", "screw"]);
    h.act_settle(|t, cx| t.refresh_label_jobs(cx));
    h.check(|t| t.label.editor.can_redo());
    update(&["nut", "bolt", "screw"]);
    h.act_settle(|t, cx| t.refresh_label_jobs(cx));
    h.check(|t| !t.label.editor.can_redo());
    let (tx, rx) = channel();
    let (sub, _cancel) = LabelSubscription::new(rx);
    let changed = update(&["bolt", "nut", "screw"]);
    h.act_settle(|t, cx| {
        make_redo(t, 1);
        t.label.events = Some((job.id.clone(), sub));
        tx.send(LabelEvent::Job(Box::new(changed))).unwrap();
        assert!(t.label_pump(1, cx));
        assert!(!t.label.editor.redo());
    });
    h.act(|t, _| {
        make_redo(t, 2);
        assert!(t.label.editor.redo() && t.label.editor.is_dirty());
    });
    update(&["bolt", "nut"]);
    h.act_settle(|t, cx| t.refresh_label_jobs(cx));
    h.act(|t, cx| {
        assert!(t.label.editor.changed_elsewhere && t.label_draft_has_missing_class(&job.id));
        let id = t.label.editor.image_id.clone().unwrap();
        t.save_label_edits_overwrite(&job.id, &id, cx);
        assert_eq!(t.label.review_error.as_ref().unwrap().code, "label_classes_changed");
        assert!(t.label.editor.is_dirty() && !t.label.editor.can_undo());
    });
}

#[test]
fn review_workspace_keyboard_mutations_conflicts_agent_and_export() {
    let (api, mut h) = open_job(1280., 800., Mode::Light);

    h.mutate_settle(|t| {
        t.label.img_filter = LabelImageFilter::ToReview;
        t.reconcile_selected_label_image(JOB);
    });
    let (id0, id1) = h.read(|t| {
        let s = t.current_filtered_label_images(JOB);
        assert!(s.len() >= 2 && t.label_sel() == Some(s[0].id.as_str()));
        (s[0].id.clone(), s[1].id.clone())
    });

    h.check_press(&[("right", Some(id1)), ("left", Some(id0))], |t| t.label.selected_image.clone());
    let toggles = [("b", (false, true)), ("b", (true, true)), ("l", (true, false))];
    h.check_press(&toggles, |t| (t.label.show_boxes, t.label.show_labels));
    h.press("+");
    h.check(|t| t.label.zoom > 1.0);
    h.press("0");
    h.check_eq(|t| t.label.zoom, 1.0);

    let (target_img, orig_boxes) = h.act_settle(|t, cx| {
        let im = t
            .label_imgs(JOB)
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
    h.press_settle(&(next_cls + 1).to_string());
    h.check(|t| t.label.editor.is_dirty_for(JOB, &target_img) && t.label.editor.draft[0].class == next_cls);
    h.press_settle("ctrl-s");
    h.read(|t| {
        let im = t.label_img(JOB, &target_img);
        assert!(!t.label.editor.is_dirty_for(JOB, &target_img));
        assert_eq!((im.boxes[0].class, im.source), (next_cls, Some(LabelSource::Manual)));
    });

    h.press_settle("delete");
    h.check(|t| {
        t.label.editor.draft.len() == orig_boxes.len() - 1 && t.label.editor.is_dirty_for(JOB, &target_img)
    });
    h.press_settle("ctrl-s");
    h.check_eq(|t| t.label_img(JOB, &target_img).boxes.len(), orig_boxes.len() - 1);

    let unrev = h.act_settle(|t, cx| {
        let id = t
            .label_imgs(JOB)
            .iter()
            .find(|i| i.status == LabelImageStatus::Labeled && !i.reviewed && i.id != target_img)
            .unwrap()
            .id
            .clone();
        t.select_label_image(id.clone(), cx);
        id
    });
    h.press_settle("enter");
    h.check(|t| !t.label_img(JOB, &unrev).reviewed);
    h.press_settle("a");
    h.check(|t| t.label_img(JOB, &unrev).reviewed);

    let upd =
        UpdateLabelImage { boxes: Some(Vec::new()), reviewed: Some(true), expect: Some("stale".into()) };
    let err = api.update_label_image(JOB, &target_img, &upd).unwrap_err();
    assert_eq!((err.code.as_str(), err.status), ("label_boxes_changed", Some(409)));
    h.read(|t| {
        let f = filter_label_images(t.label_imgs(JOB), LabelImageFilter::All, Some(0));
        assert!(f.iter().all(|im| im.boxes.iter().any(|b| b.class == 0)));
    });

    h.check(|t| {
        let j = t.label_job_by_id(JOB).unwrap();
        j.counts.pending + j.counts.failed > 0
    });
    h.act_settle(|t, cx| t.start_label_run(JOB, LabelScope::Unlabeled, cx));
    h.read(|t| {
        let j = t.label_job_by_id(JOB).unwrap();
        assert_eq!((j.counts.pending, j.counts.failed, j.counts.labeled), (0, 0, j.counts.images));
        assert_eq!(j.run.as_ref().and_then(|r| r.outcome), Some(LabelOutcome::Completed));
    });

    let ds_before = h.read(|t| t.store.datasets.ready().map_or(0, Vec::len));
    h.drive_settle(|t, w, cx| {
        let job = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&job, w, cx);
        t.set_text(&t.label.export_ds.as_ref().unwrap().name, "line-rejects-v1", cx);
        t.submit_export_label_dataset(cx);
    });
    h.check(|t| t.store.datasets.ready().map_or(0, Vec::len) == ds_before + 1);
    h.check(|t| t.label_job_by_id(JOB).and_then(|j| j.dataset_id.as_ref()).is_some());
}

#[test]
fn labeling_regressions_focus_restoration_locked_guard_sse_cleanup_and_viewports() {
    for rw in [668.0_f32, 708.0, 822.0, 852.0, 1000.0] {
        let n = crate::screens::label::filmstrip_max_tiles(rw);
        assert!(n as f32 * 72.0 + n.saturating_sub(1) as f32 * 6.0 <= rw - 30.0);
    }
    let api = mock();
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
    let (tid, orig_len) = h.act_settle(|t, cx| {
        let im = t.label_imgs(JOB).iter().find(|i| !i.boxes.is_empty()).unwrap().clone();
        t.select_label_image(im.id.clone(), cx);
        t.label.selected_box =
            Some(SelectedBox { image_id: im.id.clone(), index: 0, revision: "stale-rev".into() });
        t.delete_selected_label_box(JOB, &im.id, cx);
        (im.id, im.boxes.len())
    });
    h.check(|t| t.label_img(JOB, &tid).boxes.len() == orig_len && t.label.selected_box.is_none());
    h.check(|t| t.label_err() == Some("label_boxes_changed"));

    h.drive_frame(|t, w, cx| {
        t.open_add_label_folder(JOB, w, cx);
        t.set_text(&t.label.add_folder.as_ref().unwrap().path, "D:/extra", cx);
        t.menu_open = Some("label-agent");
        cx.notify();
    });
    h.press("ctrl-enter");
    h.check(|t| t.menu_open.is_none() && t.label.add_folder.as_ref().is_some_and(|f| !f.submitting));
    h.press("escape");

    let line =
        |m: &str| LogLine { t: "2026-01-01T00:00:00Z".into(), level: LogLevel::Info, message: m.into() };
    let mut snap = vec![line("a"), line("b"), line("c")];
    merge_log_lines(&mut snap, vec![line("b"), line("c"), line("d")]);
    merge_log_lines(&mut snap, vec![line("b"), line("c")]);
    assert_eq!(snap.iter().map(|l| l.message.as_str()).collect::<Vec<_>>(), ["a", "b", "c", "d"]);
    h.act(|t, _| {
        let g0 = t.label.epoch;
        t.clear_label();
        assert_eq!(t.label.epoch, g0 + 1);
    });

    let esc =
        |h: &mut AppHarness,
         want: &str,
         open: fn(&mut super::FoloApp, &mut folo_ui::Window, &mut folo_ui::Context<super::FoloApp>)| {
            h.drive_frame(open);
            h.press("escape");
            h.assert_focused(want);
        };
    let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::LabelJobs);
    h.drive_frame(|t, w, cx| {
        t.open_new_label_job(w, cx);
        t.close_new_label_job(w, cx);
    });
    h.assert_focused("label-new");
    esc(&mut h, "label-new", |t, w, cx| t.open_new_label_job(w, cx));

    h.nav(Route::LabelJob(JOB.into()));
    h.drive_frame(|t, w, cx| {
        t.open_add_label_folder(JOB, w, cx);
        t.close_add_label_folder(w, cx);
    });
    h.assert_focused("label-add-folder");
    esc(&mut h, "label-add-folder", |t, w, cx| t.open_add_label_folder(JOB, w, cx));
    h.drive_frame(|t, w, cx| {
        let j = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&j, w, cx);
        t.close_export_label_dataset(w, cx);
    });
    h.assert_focused("label-export-open");
    esc(&mut h, "label-del-job", |t, _, cx| {
        t.label.confirm_delete_job = Some(JOB.into());
        cx.notify();
    });
    esc(&mut h, "label-rm-img", |t, _, cx| {
        t.label.confirm_delete_image = Some((JOB.into(), t.label.selected_image.clone().unwrap()));
        cx.notify();
    });

    h.drive_frame(|t, w, cx| {
        t.navigate(Route::LabelJobs, w, cx);
        (t.label.list_stale, t.label.jobs) = (false, Load::Ready(Vec::new()));
        cx.notify();
    });
    esc(&mut h, "label-empty-new", |t, w, cx| {
        t.focus_key("label-empty-new", w, cx);
        t.open_new_label_job(w, cx);
    });

    h.drive_frame(|t, w, cx| {
        t.label.jobs = t.store.api.label_jobs().into();
        t.navigate(Route::LabelJob(JOB.into()), w, cx);
        t.label.images.insert(JOB.into(), Load::Ready(Vec::new()));
        cx.notify();
    });
    esc(&mut h, "label-imgs-empty-add", |t, w, cx| {
        t.focus_key("label-imgs-empty-add", w, cx);
        t.open_add_label_folder(JOB, w, cx);
    });

    h.drive_frame(|t, w, cx| {
        t.focus_key("label-export-open", w, cx);
        let j = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&j, w, cx);
        t.label_job_mut(JOB).status = LabelJobStatus::Running;
        cx.notify();
    });
    h.press("escape");
    assert!(h.drive(|t, w, _| t.root_focus.is_focused(w)));

    let (locked_id, locked_boxes) = h.act_frame(|t, cx| {
        t.label_job_mut(JOB).status = LabelJobStatus::Idle;
        t.label.images.insert(JOB.into(), t.store.api.label_images(JOB, 0, 500).map(|p| p.images).into());
        let im = t.label_imgs_mut(JOB).iter_mut().find(|i| !i.boxes.is_empty()).unwrap();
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
        h.act(|t, _| t.label.review_error = None);
        h.press(k);
        h.read(|t| {
            let im = t.label_img(JOB, &locked_id);
            assert!(im.boxes.len() == locked_boxes.len() && im.boxes[0].class == locked_boxes[0].class);
            assert!(t.label_err() == Some("label_job_active") && !t.label.mutating);
        });
    }

    let (_tx, rx) = channel::<LabelEvent>();
    let (sub, cancel) = LabelSubscription::new(rx);
    h.drive(|t, w, cx| {
        t.label.events = Some((JOB.into(), sub));
        t.label.sub_for = Some(JOB.into());
        t.label.pending_advance = Some((JOB.into(), locked_id, "next".into()));
        t.navigate(Route::Overview, w, cx);
    });
    h.check(|t| t.label.events.is_none() && t.label.sub_for.is_none());
    h.check(|t| t.label.selected_image.is_none() && t.label.pending_advance.is_none());
    assert!(cancel.load(Ordering::Relaxed));

    for (w, ht) in [(780., 700.), (1120., 760.), (1440., 900.)] {
        let mut s = AppHarness::keys_on(w, ht, Mode::Light, Route::LabelJobs);
        s.nav(Route::LabelJob(JOB.into()));
    }
}

#[test]
fn activity_log_error_renders_retry_and_recovers_without_dropping_images() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use super::test_helpers::{
        api_err, assert_ring_unclipped, delegate_backend_core, glyphs_in, quads_in, sp,
    };
    use crate::api::{
        ApiResult, ExportResult, Health, ImageData, LabelAgent, LabelImagePage, LabelJob, RunLogs,
        SystemResponse,
    };

    struct FlakyLabelLogsBackend {
        inner: Arc<MockBackend>,
        fail_logs: AtomicBool,
        log_calls: AtomicUsize,
    }

    impl Backend for FlakyLabelLogsBackend {
        delegate_backend_core! {
            fn health(&self) -> ApiResult<Health>;
            fn system(&self) -> ApiResult<SystemResponse>;
            fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult>;
            fn label_agents(&self) -> ApiResult<Vec<LabelAgent>>;
            fn label_jobs(&self) -> ApiResult<Vec<LabelJob>>;
            fn label_images(&self, id: &str, offset: u32, limit: u32) -> ApiResult<LabelImagePage>;
            fn label_image(&self, job_id: &str, image_id: &str, thumb: Option<u32>) -> ApiResult<ImageData>;
        }

        fn label_logs(&self, id: &str) -> ApiResult<RunLogs> {
            self.log_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_logs.load(Ordering::SeqCst) {
                Err(api_err(
                    "label_logs_unavailable",
                    "Could not reach the server activity log endpoint; connection timed out",
                ))
            } else {
                self.inner.label_logs(id)
            }
        }
    }

    for (w, ht, mode) in [(960., 620., Mode::Dark), (1440., 900., Mode::Light)] {
        let api = Arc::new(FlakyLabelLogsBackend {
            inner: mock(),
            fail_logs: AtomicBool::new(true),
            log_calls: AtomicUsize::new(0),
        });
        let mut h = AppHarness::open_live(api.clone(), w, ht, mode);
        h.nav(Route::LabelJob(JOB.into()));
        h.mutate_settle(|t| t.kb = true);
        let (foc_c, danger_c) = h.theme(|t| (t.focus, t.danger_text));
        h.check(|t| {
            t.label.images.get(JOB).is_some_and(|l| l.ready().is_some())
                && t.label
                    .logs
                    .get(JOB)
                    .and_then(|l| l.error())
                    .is_some_and(|e| e.code == "label_logs_unavailable")
        });
        h.assert_mounted(&["label-logs-retry"]);
        h.scroll_page_to_bottom();
        h.focus("label-logs-retry");
        assert!(
            !glyphs_in(h.scene(), |g| g.color == danger_c).is_empty(),
            "expected danger-colored error glyphs in activity log card at {w}x{ht}"
        );
        assert!(
            quads_in(h.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= w + 2.0),
            "activity log error card overflowed {w}x{ht}"
        );
        let rings = quads_in(h.scene(), |q| {
            q.border_color == foc_c && sp(q.border_widths.top) >= 2. && sp(q.bounds.size.width) > 40.
        });
        let ring = assert_ring_unclipped(&rings, false, &format!("{w}x{ht} label-logs-retry"));
        assert!(sp(ring.right()) <= w + 1.0 && sp(ring.bottom()) < ht, "{w}x{ht}: {ring:?}");

        h.mutate_settle(|t| {
            t.label.editor.add_box(crate::api::BBox { class: 0, x1: 12., y1: 12., x2: 52., y2: 52. });
        });
        let (sel_before, imgs_before, draft_len) =
            h.read(|t| (t.label.selected_image.clone(), t.label_imgs(JOB).len(), t.label.editor.draft.len()));
        let calls_before = api.log_calls.load(Ordering::SeqCst);
        api.fail_logs.store(false, Ordering::SeqCst);
        h.activate_settle("label-logs-retry");
        let calls_after = api.log_calls.load(Ordering::SeqCst);
        assert!(calls_after > calls_before);
        h.check(|t| {
            t.label.logs.get(JOB).is_some_and(|l| l.ready().is_some())
                && t.label_imgs(JOB).len() == imgs_before
                && t.label.selected_image == sel_before
                && t.label.editor.is_dirty()
                && t.label.editor.draft.len() == draft_len
        });
        // Passing anchor holds focus at the card, and Retry is a no-op once Ready or Loading.
        h.assert_focused("label-logs-retry");
        h.press_settle("enter");
        h.act_settle(|t, cx| t.retry_label_logs(JOB, cx));
        h.act_settle(|t, cx| {
            t.label.logs.insert(JOB.into(), Load::Loading);
            t.retry_label_logs(JOB, cx);
        });
        assert_eq!(api.log_calls.load(Ordering::SeqCst), calls_after);
    }
}

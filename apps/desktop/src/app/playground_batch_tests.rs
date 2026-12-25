//! Playground multi-image / folder batch filmstrip, Run All cancellation & staleness guards,
//! QA filtering (Sprint 16 & Playtest r16), and per-class confidence thresholds (Sprint 18).

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::test_helpers::{
    AppHarness, api_err, json, json_file, mk_batch_done, mk_batch_ds, mk_batch_res, mk_pred, mk_scored,
    png64, write_png,
};
use super::{FoloApp, PLAY_CONF_FLOOR, Route, ServerMode};
use crate::screens::playground::{
    BatchItemResult, BatchItemStatus, BatchQaFilter, CompareClassFilter, PlayBatchItem, PlayBatchSource,
    PlayBatchState, PlayPredMeta, batch_action_labels, filter_detections_with_per_class,
};
use crate::store::Load;
use crate::theme::Mode;

fn fake_batch_result(model_id: &str, iou: f32, floor: f32, n: usize) -> BatchItemResult {
    let boxes = (0..n)
        .map(|i| {
            let x = 10.0 + i as f32 * 5.0;
            mk_scored((i % 3) as u32, &format!("cls_{}", i % 3), 0.9 - i as f32 * 0.05, x, 12., x + 30., 42.)
        })
        .collect();
    mk_batch_res(model_id, 64, 48, iou, floor, Default::default(), boxes)
}
fn start_run(t: &mut FoloApp) -> u64 {
    t.play_batch.running = true;
    t.play_batch.run_gen += 1;
    t.play_batch.run_gen
}
fn st_of(t: &FoloApp, i: usize) -> &'static str {
    match t.play_batch.items[i].status {
        BatchItemStatus::Pending => "pending",
        BatchItemStatus::Running => "running",
        BatchItemStatus::Done(_) => "done",
        BatchItemStatus::Failed(_) => "failed",
    }
}

#[test]
fn playground_batch_filmstrip_folder_pick_cancellation_staleness_and_exports() {
    let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Playground);
    let dir = folo_test_support::TestDir::new("desktop-play-batch-ui");
    h.load_demo_batch();
    h.assert_keys(&[
        "play-batch-prev",
        "play-batch-next",
        "play-batch-run-all",
        "play-batch-clear",
        "play-export-batch-json",
        "play-export-batch-csv",
    ]);
    let total = h.read(|t| {
        assert!(t.play_batch.is_active() && t.play_batch.active == 0);
        assert!(t.play_image.is_some() && st_of(t, 0) == "done");
        t.play_batch.items.len()
    });
    assert!(total >= 2);

    h.check_press(&[("right", 1), ("left", 0), ("]", 1), ("[", 0)], |t| t.play_batch.active);
    h.mutate_settle(|t| t.play_zoom = 2.0);
    h.check_press(&[("right", 0), ("]", 1)], |t| t.play_batch.active);
    h.open_palette();
    h.press("]");
    h.check_eq(|t| t.play_batch.active, 1);
    h.close_palette();

    h.act_settle(|t, cx| t.start_play_batch(false, cx));
    h.check(|t| !t.play_batch.running && (0..t.play_batch.items.len()).all(|i| st_of(t, i) == "done"));

    let (json_out, csv_out) = (dir.path().join("batch-out.json"), dir.path().join("batch-out.csv"));
    h.save_prompt(&json_out, |t, cx| t.export_play_batch_json(cx));
    let p = json_file(&json_out);
    assert_eq!(
        (p["mode"].as_str(), p["total_images"].as_u64(), p["exported_images"].as_u64()),
        (Some("batch"), Some(total as u64), Some(total as u64))
    );
    h.save_prompt(&csv_out, |t, cx| t.export_play_batch_csv(cx));
    let csv_text = std::fs::read_to_string(&csv_out).unwrap();
    let mut lines = csv_text.lines();
    assert!(
        lines.next() == Some("filename,class,confidence,x1,y1,x2,y2,width,height") && lines.next().is_some()
    );

    let mut h = AppHarness::on(Route::Playground);
    let dir = folo_test_support::TestDir::new("desktop-play-batch-files");
    let [img_a, img_b, img_c] =
        [("01_alpha.png", [200, 40, 40]), ("02_beta.png", [40, 200, 40]), ("03_gamma.png", [40, 40, 200])]
            .map(|(n, c)| png64(dir.path(), n, c));
    std::fs::write(dir.path().join("readme.txt"), b"ignored").unwrap();

    h.pick_folder(dir.path());
    let model_a = h.read(|t| {
        let names: Vec<_> = t.play_batch.items.iter().map(|i| i.name.as_ref()).collect();
        assert_eq!(names, ["01_alpha.png", "02_beta.png", "03_gamma.png"]);
        t.play_model.clone().unwrap()
    });
    let model_b = h.other_model(&model_a);

    h.drive(|t, w, cx| {
        let bogus = fake_batch_result(&model_a, t.play_iou, PLAY_CONF_FLOOR, 5);
        let stale_gen = start_run(t);
        t.play_batch.items[1].status = BatchItemStatus::Running;
        t.cancel_play_batch();
        assert!(!t.play_batch.running && st_of(t, 1) == "pending");
        t.play_batch_step_answered(stale_gen, 1, &model_a, Ok(bogus.clone()), cx);
        assert_eq!(st_of(t, 1), "pending");

        let gen0 = start_run(t);
        t.play_batch.items[0].status = BatchItemStatus::Done(Box::new(bogus.clone()));
        t.pick_play_model(model_b, cx);
        assert!(!t.play_batch.running && t.play_batch.run_gen > gen0 && st_of(t, 0) == "pending");
        t.play_batch_step_answered(gen0, 0, &model_a, Ok(bogus), cx);
        assert_eq!(st_of(t, 0), "pending");

        for step in [0u8, 1, 2] {
            let prev = start_run(t);
            match step {
                0 => t.set_play_conf(0.42, cx),
                1 => t.set_play_compare(true, cx),
                _ => t.navigate(Route::Overview, w, cx),
            }
            assert!(!t.play_batch.running && t.play_batch.run_gen > prev, "trigger {step}");
        }
    });

    h.pick_paths(vec![img_a, img_c]);
    h.check_eq(|t| t.play_batch.items.len(), 2);
    h.pick_paths(vec![img_b]);
    h.check(|t| {
        !t.play_batch.is_active() && t.play_image.as_ref().map(|i| i.name.as_ref()) == Some("02_beta.png")
    });
    h.load_demo_batch();
    h.act(|t, cx| {
        assert!(t.play_batch.is_active());
        t.set_mock_backend(ServerMode::Local, cx);
        assert!(!t.play_batch.is_active() && !t.play_batch.running);
    });
}

#[test]
fn playground_batch_corrupt_basename_iou_hash_and_playtest_r13_compare_guards() {
    let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Playground);
    let dir = folo_test_support::TestDir::new("desktop-play-batch-corrupt-first");
    let bad = dir.path().join("01_corrupt.png");
    std::fs::write(&bad, b"\x89PNG\r\n\x1a\nnot-a-real-png").unwrap();
    let _ = png64(dir.path(), "02_valid.png", [30, 180, 90]);

    h.check(|t| t.play_image.is_none());
    h.pick_folder(dir.path());
    h.check(|t| t.play_batch.is_active() && t.play_image.is_none() && st_of(t, 0) == "failed");
    h.press_settle("]");
    h.check(|t| {
        t.play_batch.active == 1 && t.play_image.as_ref().map(|i| i.name.as_ref()) == Some("02_valid.png")
    });
    h.pick_paths(vec![bad]);
    h.check(|t| t.play_batch.is_active());

    let (sub_a, sub_b) = (dir.path().join("dir_a"), dir.path().join("dir_b"));
    std::fs::create_dir_all(&sub_a).unwrap();
    std::fs::create_dir_all(&sub_b).unwrap();
    let (file_a, file_b) =
        (png64(&sub_a, "frame.png", [220, 40, 40]), png64(&sub_b, "frame.png", [40, 40, 220]));

    h.pick_paths(vec![file_a, file_b]);
    h.act(|t, cx| {
        let names: Vec<_> = t.play_batch.items.iter().map(|i| i.name.as_ref()).collect();
        assert_eq!(names, ["dir_a/frame.png", "dir_b/frame.png"]);
        assert_eq!(t.play_image.as_ref().and_then(|i| i.batch_ref), Some((t.play_batch.batch_id, 0)));

        let model_id = t.play_model.clone().unwrap();
        t.play_batch.active = 1;
        t.play_batch.items[1].status = BatchItemStatus::Pending;
        let meta = PlayPredMeta {
            image_gen: t.play_image_gen,
            model_id: model_id.clone(),
            iou: t.play_iou_setting(),
            target: t.play_target,
            floor: PLAY_CONF_FLOOR,
            candidate_cutoff: None,
            per_class_conf: Default::default(),
        };
        let pred_a = fake_batch_result(&model_id, t.play_iou, PLAY_CONF_FLOOR, 3).pred;
        t.sync_stage_pred_to_batch(Some(&meta), &Ok(pred_a));
        assert_eq!((st_of(t, 1), st_of(t, 0)), ("pending", "done"));

        let stage_boxes = t.play_pred.ready().map(|p| p.boxes.len());
        let rgen = start_run(t);
        let res7 = fake_batch_result(&model_id, t.play_iou, PLAY_CONF_FLOOR, 7);
        t.play_batch_step_answered(rgen, 1, &model_id, Ok(res7), cx);
        assert!(t.play_pred.ready().map(|p| p.boxes.len()) == stage_boxes && st_of(t, 1) == "done");

        let _ = start_run(t);
        t.on_play_iou_changed(cx);
        assert_eq!(st_of(t, 1), "done");
        t.set_slider("play-iou", 0.1, cx);
        assert!(!t.play_batch.running);
        t.on_play_iou_changed(cx);
        assert_eq!(st_of(t, 1), "pending");

        t.play_batch.running = true;
        t.play_batch.items[0].status =
            BatchItemStatus::Done(Box::new(fake_batch_result(&model_id, t.play_iou, PLAY_CONF_FLOOR, 2)));
        t.set_play_target(Some(crate::local::Target::Cpu), cx);
        assert!(!t.play_batch.running && st_of(t, 0) == "pending");
        t.set_play_target(None, cx);
    });

    h.load_demo_batch();
    h.act(|t, cx| {
        let PlayBatchSource::Dataset { dataset_id, .. } = &t.play_batch.items[0].source else {
            panic!("dataset")
        };
        let ds_id = dataset_id.clone();
        let _ = t.forget_play_dataset(&ds_id, cx);
        assert!(!t.play_batch.is_active());
    });

    let (repl_a, repl_b) =
        (png64(dir.path(), "repl_a.png", [200, 20, 20]), png64(dir.path(), "repl_b.png", [20, 20, 200]));
    h.pick_paths(vec![repl_a.clone(), repl_b]);
    let item0_hash = |h: &mut AppHarness| {
        h.read(|t| match &t.play_batch.items[0].status {
            BatchItemStatus::Done(r) => r.content_hash.expect("content_hash"),
            other => panic!("expected Done, got {other:?}"),
        })
    };
    let old_hash = item0_hash(&mut h);
    h.select_batch(1);
    write_png(&repl_a, 64, 48, [10, 240, 10]);
    h.select_batch(0);
    assert_ne!(old_hash, item0_hash(&mut h));

    let cur = h.read(|t| t.play_model.clone().unwrap());
    let other = h.other_model(&cur);
    h.act_settle(|t, cx| {
        t.select_play_batch_item(1, cx);
        t.pick_play_model(other.clone(), cx);
    });
    h.check(|t| t.play_loading.is_none());
    h.check(|t| t.play_image.as_ref().and_then(|i| i.batch_ref) == Some((t.play_batch.batch_id, 1)));

    for (cmp, rerun, want) in [
        (false, false, ("Run all", "Batch JSON", "Batch CSV")),
        (false, true, ("Re-run all", "Batch JSON", "Batch CSV")),
        (true, false, ("Run all (A)", "Batch JSON (A)", "Batch CSV (A)")),
        (true, true, ("Re-run all (A)", "Batch JSON (A)", "Batch CSV (A)")),
    ] {
        assert_eq!(batch_action_labels(cmp, rerun), want);
    }

    let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Playground);
    let dir = folo_test_support::TestDir::new("desktop-playtest-r13-batch");
    let good_a = png64(dir.path(), "01-good.png", [200, 40, 40]);
    std::fs::write(dir.path().join("02-broken.png"), b"\x89PNG\r\n\x1a\ncorrupt-payload").unwrap();
    let good_b = png64(dir.path(), "03-good.png", [40, 200, 40]);

    h.set_play_compare(true);
    h.pick_folder(dir.path());
    h.act_settle(|t, cx| {
        assert!(t.play_compare.enabled && t.play_batch.active == 0 && t.play_image.is_some());
        t.select_play_batch_item(1, cx);
    });
    h.assert_keys(&["play-batch-retry-active", "play-batch-skip-next"]);
    let cur = h.read(|t| {
        assert!(t.play_batch.active == 1 && st_of(t, 1) == "failed");
        t.play_model.clone().unwrap()
    });
    let other = h.other_model(&cur);
    h.pick_play_model(&other);
    h.check(|t| st_of(t, 1) == "failed");
    h.assert_keys(&["play-batch-retry-active"]);

    h.set_play_compare(false);
    h.load_demo_batch();
    h.act_settle(|t, cx| {
        t.toasts.clear();
        t.start_play_batch(true, cx);
    });
    h.act(|t, cx| {
        assert!(!t.play_batch.running && t.toasts.is_empty());
        let mid = t.play_model.clone().unwrap();
        let e2e = t.play_shown_model().is_some_and(|m| t.model_e2e(m));
        let s = t.play_batch.summary(
            Some(&mid),
            t.play_iou_setting(),
            t.play_target,
            t.play_conf,
            &t.play_thresholds.per_class,
            t.play_class,
            e2e,
        );
        assert_eq!((s.done, s.failed), (s.total, 0));
        let (last, rgen) = (t.play_batch.items.len() - 1, start_run(t));
        t.play_batch_step_answered(rgen, last, &mid, Err(api_err("decode_failed", "corrupt")), cx);
        assert!(t.toasts.iter().any(|x| x.tone == crate::ui::Tone::Warning));
    });

    for (idx, reload_files) in [(2, false), (1, true)] {
        if reload_files {
            h.pick_paths(vec![good_a.clone(), good_b.clone()]);
        }
        h.act_settle(|t, cx| {
            t.select_play_batch_item(idx, cx);
            assert!(t.play_loading.is_some());
            t.clear_play_batch();
        });
        h.check(|t| t.play_loading.is_none());
    }

    let txt = dir.path().join("notes.txt");
    std::fs::write(&txt, b"hello").unwrap();
    h.drive(|t, w, cx| {
        t.store.models = Load::Ready(Vec::new());
        for (paths, want) in [
            (vec![good_a.clone(), good_b, txt.clone()], "Can't open images yet"),
            (vec![good_a, txt], "Can't open an image yet"),
        ] {
            t.toasts.clear();
            let req = super::playground::OpenRequest { ticket: t.play_open_seq, model: None };
            t.open_play_paths(paths, req, w, cx);
            assert_eq!((t.toasts.len(), t.toasts[0].title.as_ref()), (1, want));
        }
    });
}

#[test]
fn playground_batch_qa_filters_byclass_sync_and_per_class_thresholds() {
    fn sc(cls: u32, name: &str, score: f32, x: f32) -> crate::api::ScoredBox {
        mk_scored(cls, name, score, x, 10., x + 50., 60.)
    }
    let csv = |t: &FoloApp| {
        t.build_play_batch_summary_csv()
            .unwrap()
            .0
            .split("\r\n")
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    let pjson = |t: &FoloApp| json(&t.build_play_export_json().unwrap().unwrap().0);

    let mut h = AppHarness::keys_on(1280., 800., Mode::Light, Route::Playground);
    let mid = h.read(|t| t.play_model.clone().expect("default model"));
    let done = |boxes| mk_batch_done(&mid, 640, 480, 0.05, Default::default(), boxes);
    let (circle, square) = (|| vec![sc(0, "circle", 0.91, 10.)], || vec![sc(1, "square", 0.84, 20.)]);
    h.mutate_settle(|t| {
        t.play_batch.clear();
        t.play_batch.items = vec![
            mk_batch_ds("shapes / a.png", "ds_3b91", "img_00801", done(circle())),
            mk_batch_ds("shapes / b.png", "ds_3b91", "img_00802", done(vec![])),
            mk_batch_ds("shapes / c.png", "ds_3b91", "img_00803", done(square())),
        ];
        t.play_batch.active = 0;
    });

    h.act_settle(|t, cx| {
        t.set_play_batch_qa_filter(BatchQaFilter::WithDetections, cx);
        let l = csv(t);
        assert!(l.len() == 3 && l[1].starts_with("a.png,done,1,circle,0.9100,6.50,640,480,"));
        assert!(l[2].starts_with("c.png,done,1,square,0.8400,6.50,640,480,"));
        t.step_play_batch(1, cx);
    });
    h.check_eq(|t| t.play_batch.active, 2);

    h.act(|t, cx| {
        t.play_class = Some(0);
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(1), cx);
        assert_eq!(t.play_class, None);
        t.play_class = Some(0);
        let l = csv(t);
        assert!(l.len() == 2 && l[1].starts_with("c.png,done,1,square,0.8400,6.50,640,480,"));
        t.play_class = None;
    });
    h.qa_filter(BatchQaFilter::ByClass(99));
    h.activate("play-batch-qa-reset");
    h.check_eq(|t| t.play_batch.qa_filter, BatchQaFilter::All);
    h.assert_focused("play-batch-qa-all");

    h.act(|t, cx| {
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(1), cx);
        assert_eq!(t.play_batch.qa_filter, BatchQaFilter::ByClass(1));
        match t.model_list().iter().find(|m| m.id != mid).map(|m| m.id.clone()) {
            Some(id) => t.pick_play_model(id, cx),
            None => t.invalidate_play_batch(),
        }
        assert_eq!(t.play_batch.qa_filter, BatchQaFilter::All);
    });
    h.act_settle(|t, cx| {
        t.play_model = Some(mid.clone());
        t.play_batch.items[0].status = done(circle());
        t.play_batch.items[1].status = done(vec![]);
        t.play_batch.items[2].status = done(square());
        t.set_play_batch_qa_filter(BatchQaFilter::Empty, cx);
    });
    h.read(|t| {
        let l = csv(t);
        assert!(t.play_batch.active == 1 && l.len() == 2 && l[1].starts_with("b.png,done,0,,"));
    });
    h.assert_keys(&["play-batch-qa-empty", "play-batch-qa-cls-0"]);

    let mut h = AppHarness::keys_on(960., 620., Mode::Light, Route::Playground);
    let mid = h.read(|t| t.play_model.clone().expect("default model"));
    let done = |boxes| mk_batch_done(&mid, 640, 480, 0.05, Default::default(), boxes);
    let b0 = vec![sc(0, "circle", 0.50, 10.), sc(1, "square", 0.92, 60.)];
    let b1 = vec![sc(0, "circle", 0.90, 15.), sc(1, "square", 0.85, 70.), sc(2, "star", 0.88, 130.)];
    h.act_settle(|t, cx| {
        t.play_conf = 0.35;
        t.play_batch.clear();
        t.play_batch.items = vec![
            mk_batch_ds("shapes / img_0.jpg", "ds_3b91", "img_00801", done(b0)),
            mk_batch_ds("shapes / img_1.jpg", "ds_3b91", "img_00802", done(b1)),
        ];
        t.play_batch.active = 0;
        t.select_play_batch_item(0, cx);
    });
    h.act_settle(|t, cx| {
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(0), cx);
        t.step_play_batch(1, cx);
    });
    h.read(|t| {
        let (vis, v) = (t.visible_boxes(t.play_pred.ready().unwrap(), None), pjson(t));
        assert!(t.play_batch.active == 1 && vis.len() == 1 && vis[0].class == 0);
        assert!(v["detections"].as_array().unwrap().len() == 1 && v["detections"][0]["name"] == "circle");
    });

    h.set_play_compare(true);
    h.mutate_frame(|t| {
        let mb = t.play_compare.model_b.clone().unwrap_or_else(|| "m_b".into());
        let boxes = vec![sc(7, "circle", 0.87, 20.), sc(0, "square", 0.91, 80.)];
        t.play_compare.pred_b = Load::Ready(mk_pred(&mb, 640, 480, boxes));
    });
    h.read(|t| {
        let vis_b = t.visible_boxes_b(t.play_compare.pred_b.ready().unwrap(), None);
        assert!(vis_b.len() == 1 && vis_b[0].class == 7 && vis_b[0].label.as_deref() == Some("circle"));
    });
    h.assert_keys(&["play-cmp-class-clear"]);

    h.set_play_compare(false);
    h.select_batch(0);
    h.act_settle(|t, cx| {
        assert_eq!(t.play_batch.active, 0);
        t.set_play_conf(0.82, cx);
        assert!(t.play_batch.active == 1 && t.play_stage_excluded_by_qa() && !t.has_play_export_json());
    });
    h.act_settle(|t, cx| {
        assert!(t.play_batch.active == 1 && !t.play_stage_excluded_by_qa() && !t.play_batch_qa_zero_match());
        t.set_play_conf(0.95, cx);
    });
    h.mutate_frame(|t| {
        assert!(t.play_batch_qa_zero_match() && !t.has_play_export_json());
        t.play_pred = Load::Loading;
    });
    h.act_settle(|t, cx| {
        t.set_play_conf(0.35, cx);
        t.play_class = Some(0);
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(0), cx);
        assert_eq!(t.play_class, None);
        t.set_play_batch_qa_filter(BatchQaFilter::All, cx);
        assert_eq!(t.play_effective_class(), None);

        t.play_batch.items[0].status = done(vec![sc(1, "square", 0.9, 10.)]);
        t.play_batch.items[1].status = done(vec![]);
        t.play_class = Some(0);
        t.select_play_batch_item(0, cx);
        t.set_play_batch_qa_filter(BatchQaFilter::Empty, cx);
        assert_eq!(t.play_batch.active, 0);
        t.set_play_compare(true, cx);
        assert_eq!(t.play_batch.active, 1);
        t.set_play_compare(false, cx);
    });
    h.notify_settle(|t, cx| {
        t.set_play_conf(0.25, cx);
        t.set_play_batch_qa_filter(BatchQaFilter::All, cx);
        t.play_batch.items[0].status = done(vec![sc(9, "rare", 0.9, 10.)]);
        t.play_batch.items[1].status = BatchItemStatus::Pending;
    });
    h.focus("play-batch-qa-cls-9");
    h.assert_focused("play-batch-qa-cls-9");
    h.mutate_settle(|t| {
        let top8 = |extra| {
            let mut v: Vec<_> = (0..8u32).map(|c| sc(c, &format!("c{c}"), 0.9, 10.)).collect();
            v.extend(extra);
            v
        };
        t.play_batch.items[0].status = done(top8(Some(sc(9, "rare", 0.9, 10.))));
        t.play_batch.items[1].status = done(top8(None));
    });
    h.assert_focused("play-batch-qa-all");

    let mut h = AppHarness::open();
    h.drive_settle(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.pick_play_model("m_44c0".into(), cx);
        t.play_conf = 0.40;
        t.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    h.act_settle(|t, cx| {
        t.play_thresholds.expanded = true;
        t.set_play_class_conf(0, 0.85, cx);
        t.set_play_class_conf(1, 0.20, cx);
    });
    h.read(|t| {
        assert_eq!(
            (t.play_thresholds.per_class.get(&0), t.play_thresholds.per_class.get(&1)),
            (Some(&0.85), Some(&0.20))
        );
        assert_eq!(
            (t.play_fetched_per_class.get(&0), t.play_fetched_per_class.get(&1)),
            (Some(&0.85), Some(&0.20))
        );
    });
    h.assert_keys(&[
        "play-per-class-toggle",
        "play-thr-import",
        "play-thr-copy",
        "play-thr-export",
        "play-thr-reset-all",
        "play-cls-thr-dec-0",
        "play-cls-thr-inc-0",
        "play-cls-thr-rst-0",
    ]);

    h.act_settle(|t, cx| {
        let cal: folo_vision::ThresholdCalibration =
            serde_json::from_str(&t.build_play_thresholds_export().unwrap().0).unwrap();
        cal.validate().unwrap();
        assert!(cal.per_class.len() == 2 && (cal.global.best_conf - 0.40).abs() < 1e-4);
        assert!((cal.threshold_for(0) - 0.85).abs() < 1e-4 && (cal.threshold_for(1) - 0.20).abs() < 1e-4);
        assert!((cal.threshold_for(2) - 0.40).abs() < 1e-4 && pjson(t).get("per_class_conf").is_some());
        t.set_play_compare(true, cx);
    });
    h.mutate_frame(|t| {
        let val = pjson(t);
        assert!(val["mode"] == "compare" && val["a"].get("per_class_conf").is_some());
        t.play_compare.class_filter = CompareClassFilter::OnlyA;
    });
    h.act(|t, cx| {
        assert!(!t.apply_play_thresholds_json("{not valid", cx) && t.play_thresholds.import_error.is_some());
        let ok = t.apply_play_thresholds_json(
            r#"{"default_conf": 0.30, "per_class": {"circle": 0.70, "star": 0.15}}"#,
            cx,
        );
        let p = &t.play_thresholds.per_class;
        assert!(ok && t.play_thresholds.import_error.is_none() && (t.play_conf - 0.30).abs() < 1e-6);
        assert_eq!((p.len(), p.get(&0), p.get(&3)), (2, Some(&0.70), Some(&0.15)));
    });

    let per_class = BTreeMap::from([(0u32, 0.90f32), (1u32, 0.15f32)]);
    let boxes = vec![sc(0, "circle", 0.75, 0.), sc(1, "square", 0.20, 20.)];
    let kept = filter_detections_with_per_class(&boxes, 0.40, &per_class, None);
    assert!(kept.len() == 1 && kept[0].class == 1);

    let mut batch = PlayBatchState::default();
    for (name, b) in [("img_1.png", boxes), ("img_2.png", vec![])] {
        batch.items.push(PlayBatchItem {
            name: name.into(),
            source: PlayBatchSource::File(PathBuf::from(name)),
            status: mk_batch_done("m_44c0", 100, 100, 0.40, per_class.clone(), b),
        });
    }
    for (filter, want) in [
        (BatchQaFilter::WithDetections, vec![0]),
        (BatchQaFilter::Empty, vec![1]),
        (BatchQaFilter::ByClass(0), vec![]),
        (BatchQaFilter::ByClass(1), vec![0]),
    ] {
        batch.qa_filter = filter;
        assert_eq!(
            batch.filtered_indices(
                Some("m_44c0"),
                crate::screens::playground::PlayIou::new(0.70, false),
                None,
                0.40,
                &per_class,
                None,
                true
            ),
            want
        );
    }

    h.act(|t, cx| {
        t.set_play_compare(false, cx);
        (t.play_conf, t.play_thresholds.per_class, t.play_class) = (0.40, per_class.clone(), None);
        t.play_batch = batch;
        t.play_batch.qa_filter = BatchQaFilter::All;
        let bj = json(&t.build_play_batch_export_json().unwrap().unwrap().0);
        assert!(bj.get("per_class_conf").is_some() && bj["total_detections"] == 1);
        assert_eq!(bj["images"][0]["detections"][0]["name"], "square");
        let csv_s = t.build_play_batch_summary_csv().unwrap().0;
        assert!(csv_s.contains("square") && !csv_s.contains("circle"));

        t.play_conf = 0.70;
        t.reset_all_play_class_conf(cx);
        let exported = t.build_play_thresholds_export().unwrap().0;
        let cal: folo_vision::ThresholdCalibration = serde_json::from_str(&exported).unwrap();
        cal.validate().unwrap();
        assert!(!cal.is_empty() && (cal.global.best_conf - 0.70).abs() < 1e-4);
        assert!((cal.threshold_for(0) - 0.70).abs() < 1e-4 && t.apply_play_thresholds_json(&exported, cx));
        assert!((t.play_conf - 0.70).abs() < 1e-4 && t.play_thresholds.per_class.is_empty());

        (t.play_conf, t.play_target) = (0.50, None);
        let ov = BTreeMap::from([(0u32, 0.15f32)]);
        let (rc, rm, inc, fl) = t.play_predict_threshold_params(&ov);
        assert!((rc - 0.50).abs() < 1e-6 && rm.is_some() && inc && (fl - 0.50).abs() < 1e-6);
        t.store.features.retain(|f| f != crate::api::FEATURE_THRESHOLD_CALIBRATION);
        let (oc, om, oi, of) = t.play_predict_threshold_params(&ov);
        assert!((0.049..0.05).contains(&oc) && om.is_none() && !oi && (of - 0.50).abs() < 1e-6);

        let empty_cal =
            r#"{"global":{"best_conf":0,"best_f1":0,"precision":0,"recall":0},"macro_f1":0,"per_class":[]}"#;
        assert!(!t.apply_play_thresholds_json(empty_cal, cx) && (t.play_conf - 0.50).abs() < 1e-6);
        assert!(t.play_thresholds.import_error.is_some());

        t.set_play_compare(true, cx);
        t.pick_play_model("m_44c0".into(), cx);
        t.set_play_class_conf(3, 0.95, cx);
        t.play_compare.pred_b_pending = true;
        let seq = t.play_compare.pred_b_seq;
        if let Some(id) =
            t.model_list().iter().find(|m| !m.classes.iter().any(|c| c == "star")).map(|m| m.id.clone())
        {
            t.pick_play_model(id, cx);
            assert!(t.play_compare.pred_b_seq > seq);
        }
        if let Some(id) = t
            .model_list()
            .iter()
            .find(|m| !m.classes.iter().any(|c| c == "circle" || c == "square"))
            .map(|m| m.id.clone())
        {
            t.pick_play_model(id, cx);
            assert!(t.play_thresholds.per_class.is_empty());
        }
    });
}

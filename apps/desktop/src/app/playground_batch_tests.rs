//! Headless UI tests for Sprint 13 Playground multi-image / folder batch filmstrip, sequential
//! Run All with cancellation/staleness guards, keyboard navigation, and Batch JSON / CSV export.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::test_helpers::{AppHarness, mk_pred, mk_scored, write_png};
use super::{FoloApp, PLAY_CONF_FLOOR, Route, ServerMode};
use crate::api::ApiError;
use crate::api::mock::MockBackend;
use crate::screens::playground::{
    BatchItemResult, BatchItemStatus, PlayBatchSource, PlayPredMeta, batch_action_labels,
};
use crate::theme::Mode;

fn png64(dir: &Path, name: &str, rgb: [u8; 3]) -> PathBuf {
    let p = dir.join(name);
    write_png(&p, 64, 48, rgb);
    p
}

fn fake_batch_result(model_id: &str, iou: f32, floor: f32, n: usize) -> BatchItemResult {
    let boxes = (0..n)
        .map(|i| {
            let x = 10.0 + i as f32 * 5.0;
            mk_scored(
                (i % 3) as u32,
                &format!("cls_{}", i % 3),
                0.9 - i as f32 * 0.05,
                x,
                12.0,
                x + 30.0,
                42.0,
            )
        })
        .collect();
    BatchItemResult {
        pred: mk_pred(model_id, 64, 48, boxes),
        width: 64,
        height: 48,
        model_id: model_id.into(),
        iou_bits: iou.to_bits(),
        target: None,
        floor,
        per_class_conf: Default::default(),
        content_hash: None,
    }
}

fn start_run(t: &mut FoloApp) -> u64 {
    t.play_batch.running = true;
    t.play_batch.run_gen += 1;
    t.play_batch.run_gen
}

fn is_done(t: &FoloApp, i: usize) -> bool {
    matches!(t.play_batch.items[i].status, BatchItemStatus::Done(_))
}
fn is_pending(t: &FoloApp, i: usize) -> bool {
    matches!(t.play_batch.items[i].status, BatchItemStatus::Pending)
}
fn is_failed(t: &FoloApp, i: usize) -> bool {
    matches!(t.play_batch.items[i].status, BatchItemStatus::Failed(_))
}

#[test]
fn playground_demo_batch_filmstrip_navigation_run_all_and_exports() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let dir = folo_test_support::TestDir::new("desktop-play-batch-ui");
    h.nav(Route::Playground);
    h.drive_settle(|t, w, cx| t.load_play_demo_batch(w, cx));

    h.assert_keys(&[
        "play-batch-prev",
        "play-batch-next",
        "play-batch-run-all",
        "play-batch-clear",
        "play-export-batch-json",
        "play-export-batch-csv",
    ]);
    let total = h.read(|t| {
        assert!(
            t.play_batch.is_active() && t.play_batch.active == 0 && t.play_image.is_some() && is_done(t, 0)
        );
        t.play_batch.items.len()
    });
    assert!(total >= 2);

    for (key, expect) in [("right", 1), ("left", 0), ("]", 1), ("[", 0)] {
        h.press(key);
        assert_eq!(h.read(|t| t.play_batch.active), expect, "key {key}");
    }

    // Zoomed: Right pans instead of stepping; ']' still steps; Palette blocks ']'.
    h.notify_settle(|t, _| t.play_zoom = 2.0);
    h.press("right");
    assert_eq!(h.read(|t| t.play_batch.active), 0);
    h.press("]");
    assert_eq!(h.read(|t| t.play_batch.active), 1);
    h.drive_settle(|t, w, cx| t.open_palette(w, cx));
    h.press("]");
    assert_eq!(h.read(|t| t.play_batch.active), 1);
    h.drive_settle(|t, w, cx| t.close_palette(w, cx));

    // Run All completes all items; Export Batch JSON & CSV.
    h.drive_settle(|t, _, cx| t.start_play_batch(false, cx));
    h.read(|t| {
        assert!(!t.play_batch.running && (0..t.play_batch.items.len()).all(|i| is_done(t, i)));
    });

    let (json_out, csv_out) = (dir.path().join("batch-out.json"), dir.path().join("batch-out.csv"));
    h.save_prompt(&json_out, |t, cx| t.export_play_batch_json(cx));
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(
        (parsed["mode"].as_str(), parsed["total_images"].as_u64(), parsed["exported_images"].as_u64()),
        (Some("batch"), Some(total as u64), Some(total as u64))
    );

    h.save_prompt(&csv_out, |t, cx| t.export_play_batch_csv(cx));
    let csv_text = std::fs::read_to_string(&csv_out).unwrap();
    let mut lines = csv_text.lines();
    assert!(
        lines.next() == Some("filename,class,confidence,x1,y1,x2,y2,width,height") && lines.next().is_some()
    );
}

#[test]
fn playground_folder_and_multifile_pick_and_cancellation_staleness_guards() {
    let mut h = AppHarness::open();
    let dir = folo_test_support::TestDir::new("desktop-play-batch-files");
    let img_a = png64(dir.path(), "01_alpha.png", [200, 40, 40]);
    let img_b = png64(dir.path(), "02_beta.png", [40, 200, 40]);
    let img_c = png64(dir.path(), "03_gamma.png", [40, 40, 200]);
    std::fs::write(dir.path().join("readme.txt"), b"ignored").unwrap();

    h.nav(Route::Playground);
    h.pick_folder(dir.path());
    let model_a = h.read(|t| {
        let names: Vec<_> = t.play_batch.items.iter().map(|i| i.name.as_ref()).collect();
        assert_eq!(names, ["01_alpha.png", "02_beta.png", "03_gamma.png"]);
        t.play_model.clone().unwrap()
    });
    let model_b = h.other_model(&model_a);

    // Every cancellation trigger stops running, bumps run_gen, and drops stale callbacks.
    h.drive(|t, w, cx| {
        let bogus = fake_batch_result(&model_a, t.play_iou, PLAY_CONF_FLOOR, 5);
        let stale_gen = start_run(t);
        t.play_batch.items[1].status = BatchItemStatus::Running;
        t.cancel_play_batch();
        assert!(!t.play_batch.running && is_pending(t, 1));
        t.play_batch_step_answered(stale_gen, 1, &model_a, Ok(bogus.clone()), cx);
        assert!(is_pending(t, 1));

        let gen0 = start_run(t);
        t.play_batch.items[0].status = BatchItemStatus::Done(bogus.clone());
        t.pick_play_model(model_b, cx);
        assert!(!t.play_batch.running && t.play_batch.run_gen > gen0 && is_pending(t, 0));
        t.play_batch_step_answered(gen0, 0, &model_a, Ok(bogus), cx);
        assert!(is_pending(t, 0));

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
    assert_eq!(h.read(|t| t.play_batch.items.len()), 2);
    h.pick_paths(vec![img_b]);
    h.read(|t| {
        assert!(
            !t.play_batch.is_active()
                && t.play_image.as_ref().map(|i| i.name.as_ref()) == Some("02_beta.png")
        )
    });
    h.drive_settle(|t, w, cx| t.load_play_demo_batch(w, cx));
    h.drive(|t, _, cx| {
        assert!(t.play_batch.is_active());
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Local, cx);
        assert!(!t.play_batch.is_active() && !t.play_batch.running);
    });
}

#[test]
fn playground_batch_same_basename_corrupt_first_iou_and_dataset_refresh_guards() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let dir = folo_test_support::TestDir::new("desktop-play-batch-corrupt-first");
    let bad = dir.path().join("01_corrupt.png");
    std::fs::write(&bad, b"\x89PNG\r\n\x1a\nnot-a-real-png").unwrap();
    let _ = png64(dir.path(), "02_valid.png", [30, 180, 90]);

    h.nav(Route::Playground);
    assert!(h.read(|t| t.play_image.is_none()));
    h.pick_folder(dir.path());
    h.read(|t| assert!(t.play_batch.is_active() && t.play_image.is_none() && is_failed(t, 0)));

    h.press("]");
    h.settle();
    h.read(|t| {
        assert!(
            t.play_batch.active == 1
                && t.play_image.as_ref().map(|i| i.name.as_ref()) == Some("02_valid.png")
        )
    });
    h.pick_paths(vec![bad]);
    assert!(h.read(|t| t.play_batch.is_active()));

    // Same-basename files from different dirs never cross-contaminate cache or stage.
    let (sub_a, sub_b) = (dir.path().join("dir_a"), dir.path().join("dir_b"));
    std::fs::create_dir_all(&sub_a).unwrap();
    std::fs::create_dir_all(&sub_b).unwrap();
    let (file_a, file_b) =
        (png64(&sub_a, "frame.png", [220, 40, 40]), png64(&sub_b, "frame.png", [40, 40, 220]));

    h.pick_paths(vec![file_a, file_b]);
    h.drive(|t, _, cx| {
        assert_eq!(
            (
                t.play_batch.items.len(),
                t.play_batch.items[0].name.as_ref(),
                t.play_batch.items[1].name.as_ref()
            ),
            (2, "dir_a/frame.png", "dir_b/frame.png")
        );
        assert_eq!(t.play_image.as_ref().and_then(|i| i.batch_ref), Some((t.play_batch.batch_id, 0)));

        let model_id = t.play_model.clone().unwrap();
        t.play_batch.active = 1;
        t.play_batch.items[1].status = BatchItemStatus::Pending;
        let meta = PlayPredMeta {
            image_gen: t.play_image_gen,
            model_id: model_id.clone(),
            iou_bits: t.play_iou.to_bits(),
            target: t.play_target,
            floor: PLAY_CONF_FLOOR,
            per_class_conf: Default::default(),
        };
        let pred_a = fake_batch_result(&model_id, t.play_iou, PLAY_CONF_FLOOR, 3).pred;
        t.sync_stage_pred_to_batch(Some(&meta), &Ok(pred_a));
        assert!(is_pending(t, 1) && is_done(t, 0));

        let stage_boxes = t.play_pred.ready().map(|p| p.boxes.len());
        let rgen = start_run(t);
        t.play_batch_step_answered(
            rgen,
            1,
            &model_id,
            Ok(fake_batch_result(&model_id, t.play_iou, PLAY_CONF_FLOOR, 7)),
            cx,
        );
        assert!(t.play_pred.ready().map(|p| p.boxes.len()) == stage_boxes && is_done(t, 1));

        // IoU slider no-op preserves Done; changing IoU or inference target cancels & invalidates.
        let _ = start_run(t);
        t.on_play_iou_changed(cx);
        assert!(is_done(t, 1));
        t.set_slider("play-iou", 0.1, cx);
        assert!(!t.play_batch.running);
        t.on_play_iou_changed(cx);
        assert!(is_pending(t, 1));

        t.play_batch.running = true;
        t.play_batch.items[0].status =
            BatchItemStatus::Done(fake_batch_result(&model_id, t.play_iou, PLAY_CONF_FLOOR, 2));
        t.set_play_target(Some(crate::local::Target::Cpu), cx);
        assert!(!t.play_batch.running && is_pending(t, 0));
        t.set_play_target(None, cx);
    });

    // Dataset refresh clears affected dataset batch; in-place replacement invalidates hash; model switch mid-load settles.
    h.drive_settle(|t, w, cx| t.load_play_demo_batch(w, cx));
    h.drive(|t, _, cx| {
        let PlayBatchSource::Dataset { dataset_id, .. } = &t.play_batch.items[0].source else {
            panic!("dataset batch")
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
    h.drive_settle(|t, _, cx| t.select_play_batch_item(1, cx));
    write_png(&repl_a, 64, 48, [10, 240, 10]);
    h.drive_settle(|t, _, cx| t.select_play_batch_item(0, cx));
    assert_ne!(old_hash, item0_hash(&mut h));

    let cur = h.read(|t| t.play_model.clone().unwrap());
    let other = h.other_model(&cur);
    h.drive_settle(|t, _, cx| {
        t.select_play_batch_item(1, cx);
        t.pick_play_model(other, cx);
    });
    h.read(|t| {
        assert!(
            t.play_loading.is_none()
                && t.play_image.as_ref().and_then(|i| i.batch_ref) == Some((t.play_batch.batch_id, 1))
        )
    });
}

#[test]
fn playtest_r13_compare_failed_banner_model_a_labels_inline_completion_and_mid_load_close() {
    for (cmp, rerun, want) in [
        (false, false, ("Run all", "Batch JSON", "Batch CSV")),
        (false, true, ("Re-run all", "Batch JSON", "Batch CSV")),
        (true, false, ("Run all (A)", "Batch JSON (A)", "Batch CSV (A)")),
        (true, true, ("Re-run all (A)", "Batch JSON (A)", "Batch CSV (A)")),
    ] {
        assert_eq!(batch_action_labels(cmp, rerun), want);
    }

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let dir = folo_test_support::TestDir::new("desktop-playtest-r13-batch");
    let good_a = png64(dir.path(), "01-good.png", [200, 40, 40]);
    std::fs::write(dir.path().join("02-broken.png"), b"\x89PNG\r\n\x1a\ncorrupt-payload").unwrap();
    let good_b = png64(dir.path(), "03-good.png", [40, 200, 40]);

    h.drive_settle(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.set_play_compare(true, cx);
    });
    h.pick_folder(dir.path());
    h.drive_settle(|t, _, cx| {
        assert!(t.play_compare.enabled && t.play_batch.active == 0 && t.play_image.is_some());
        t.select_play_batch_item(1, cx);
    });
    h.assert_keys(&["play-batch-retry-active", "play-batch-skip-next"]);
    let cur = h.read(|t| {
        assert!(t.play_batch.active == 1 && is_failed(t, 1));
        t.play_model.clone().unwrap()
    });
    let other = h.other_model(&cur);
    h.drive_settle(|t, _, cx| t.pick_play_model(other, cx));
    assert!(h.read(|t| is_failed(t, 1)));
    h.assert_keys(&["play-batch-retry-active"]);

    // Clean Run All updates inline summary with zero toasts; partial failure emits Warning toast.
    h.drive_settle(|t, w, cx| {
        t.set_play_compare(false, cx);
        t.load_play_demo_batch(w, cx);
    });
    h.drive_settle(|t, _, cx| {
        t.toasts.clear();
        t.start_play_batch(true, cx);
    });
    h.drive(|t, _, cx| {
        assert!(!t.play_batch.running && t.toasts.is_empty());
        let model_id = t.play_model.clone().unwrap();
        let e2e = t.play_shown_model().is_some_and(|m| t.model_e2e(m));
        let s = t.play_batch.summary(
            Some(&model_id),
            t.play_iou,
            t.play_target,
            t.play_conf,
            &t.play_thresholds.per_class,
            t.play_class,
            e2e,
        );
        assert_eq!((s.done, s.failed), (s.total, 0));
        let (last, rgen) = (t.play_batch.items.len() - 1, start_run(t));
        t.play_batch_step_answered(rgen, last, &model_id, Err(ApiError::new("decode_failed", "corrupt")), cx);
        assert!(t.toasts.iter().any(|x| x.tone == crate::ui::Tone::Warning));
    });

    // Closing batch strip mid-load clears play_loading for both Dataset and File sources.
    for (idx, reload_files) in [(2, false), (1, true)] {
        if reload_files {
            h.pick_paths(vec![good_a.clone(), good_b.clone()]);
        }
        h.drive_settle(|t, _, cx| {
            t.select_play_batch_item(idx, cx);
            assert!(t.play_loading.is_some());
            t.clear_play_batch();
        });
        assert!(h.read(|t| t.play_loading.is_none()));
    }

    // Blocked intake emits only the blocked toast before skipped-file toasts.
    let txt = dir.path().join("notes.txt");
    std::fs::write(&txt, b"hello").unwrap();
    h.drive(|t, w, cx| {
        t.store.models = crate::store::Load::Ready(Vec::new());
        for (paths, expected) in [
            (vec![good_a.clone(), good_b, txt.clone()], "Can't open images yet"),
            (vec![good_a, txt], "Can't open an image yet"),
        ] {
            t.toasts.clear();
            let req = super::playground::OpenRequest { ticket: t.play_open_seq, model: None };
            t.open_play_paths(paths, req, w, cx);
            assert_eq!((t.toasts.len(), t.toasts[0].title.as_ref()), (1, expected));
        }
    });
}

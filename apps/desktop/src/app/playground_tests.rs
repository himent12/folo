//! The Playground against the demo data: sample selection, local run input, outage recovery,
//! file-change staleness, open-image routing, overlays, hover, and keyboard shortcuts.

use std::sync::Arc;

use folo_ui::{px, size};

use super::test_helpers::{AppHarness, down_err, mk_scored, write_png};
use super::{FoloApp, PlayImage, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, ApiResult, Head, PredictInput, RunStatus};
use crate::store::Load;

fn png_file(tag: &str, name: &str) -> folo_test_support::TestFile {
    let file = folo_test_support::TestFile::new(tag, name);
    write_png(file.path(), 8, 8, [0, 0, 0]);
    file
}

fn playground(t: &FoloApp) -> (Option<String>, Option<String>, u64, u64) {
    (
        t.play_model.clone(),
        t.play_image.as_ref().map(|i| i.name.to_string()),
        t.play_image_gen,
        t.play_pred_seq,
    )
}

fn decoded(name: &str) -> ApiResult<PlayImage> {
    let image = Arc::new(folo_ui::RenderImage::new(vec![image::Frame::new(image::RgbaImage::new(1, 1))]));
    let input = PredictInput::File { name: name.into(), bytes: Arc::new(Vec::new()) };
    Ok(PlayImage {
        name: name.to_string().into(),
        input,
        encoded: None,
        image,
        width: 1,
        height: 1,
        batch_ref: None,
    })
}

fn done_run_other(h: &mut AppHarness, not_model: &str) -> (String, String) {
    h.read(|t| {
        let r = t
            .store
            .runs
            .ready()
            .unwrap()
            .iter()
            .find(|r| {
                r.status == RunStatus::Completed && r.model_id.as_deref().is_some_and(|m| m != not_model)
            })
            .unwrap();
        (r.id.clone(), r.model_id.clone().unwrap())
    })
}

#[test]
fn sample_dataset_selection_local_input_and_outage_recovery() {
    let mut h = AppHarness::open();
    h.drive(|t, _, _| {
        let model = t.store.models.ready().unwrap()[0].clone();
        let of_run = t.store.run(model.run_id.as_deref().unwrap()).unwrap().config.dataset_id.clone();
        t.play_model = Some(model.id.clone());
        assert_eq!(t.play_sample_dataset(), Some(of_run));

        let first =
            t.store.datasets.ready().unwrap().iter().find(|d| d.classes == model.classes).unwrap().id.clone();
        let (mut file, mut coco) = (model.clone(), model.clone());
        (file.id, file.run_id) = ("m_file".into(), None);
        (coco.id, coco.run_id, coco.classes) =
            ("m_coco".into(), None, vec!["person".into(), "bicycle".into()]);
        t.store.models.ready_mut().unwrap().extend([file, coco]);

        t.play_model = Some("m_file".into());
        assert_eq!(t.play_sample_dataset(), Some(first));
        t.play_model = Some("m_coco".into());
        assert_eq!(t.play_sample_dataset(), None);

        t.play_model = Some(model.id);
        t.store.datasets.ready_mut().unwrap().iter_mut().for_each(|ds| ds.splits.val = 0);
        assert_eq!(t.play_sample_dataset(), None);
    });

    let input = PredictInput::Dataset { dataset_id: "ds_1".into(), image_id: "205".into() };
    let image = Arc::new(folo_ui::RenderImage::new(vec![image::Frame::new(image::RgbaImage::new(1, 1))]));
    let shown = PlayImage {
        name: "bccd / 205".into(),
        input: input.clone(),
        encoded: Some(Arc::new(vec![0xFF, 0xD8, 1, 2])),
        image,
        width: 1,
        height: 1,
        batch_ref: None,
    };
    assert_eq!(shown.predict_input(false), input);
    assert!(
        matches!(shown.predict_input(true), PredictInput::File { bytes, .. } if *bytes == [0xFF, 0xD8, 1, 2])
    );
    assert_eq!((PlayImage { encoded: None, ..shown }).predict_input(true), input);

    for pred_only in [false, true] {
        let mut h = AppHarness::open();
        h.drive(|t, _, cx| {
            t.play_model = Some("m_44c0".into());
            t.play_dataset_image("ds_3b91", "img_03417", cx);
        });
        let down = down_err();
        h.drive(|t, _, cx| {
            assert!(t.play_pred.ready().is_some());
            if pred_only {
                let key = t.play_pred_for.clone().unwrap();
                t.play_pred_seq += 1;
                t.play_pred_answered(t.play_pred_seq, key, Err(down));
                assert!(t.play_pred.error().is_some() && t.store.unreachable());
            } else {
                (t.play_pred, t.store.health) = (Load::Failed(down.clone()), Load::Failed(down));
            }
            t.store.system = Load::Idle;
            t.ensure_core(cx);
        });
        h.read(|t| assert!(!t.store.unreachable() && t.play_pred.ready().is_some()));
    }
}

#[test]
fn a_playground_image_of_a_dataset_whose_files_changed_is_read_again() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let id = "ds_3b91";
    let stage_id = |h: &mut AppHarness| {
        h.update(|t, _, _| {
            t.play_image.as_ref().map(|p| match &p.input {
                PredictInput::Dataset { image_id, .. } => image_id.clone(),
                _ => "a file".to_string(),
            })
        })
    };
    let forget = |h: &mut AppHarness| {
        h.update(|t, _, cx| {
            t.forget_dataset_contents(id, cx);
            assert!(t.play_image.is_none() && t.play_pred.ready().is_none() && !t.play_pred_pending);
        });
    };

    h.drive(|t, _, cx| {
        t.play_model = Some("m_44c0".into());
        t.play_dataset_image(id, "img_03417", cx);
    });
    assert!(h.read(|t| t.play_pred.ready().is_some()));
    let again = api.hold("pixels ds_3b91 img_03417");
    forget(&mut h);
    h.app.run_until_held(1);
    again.wait_held();
    drop(again);
    h.app.run_until_idle();
    assert!(stage_id(&mut h).as_deref() == Some("img_03417") && h.read(|t| t.play_pred.ready().is_some()));

    let (a, b) = (api.hold("pixels ds_3b91 img_03418"), api.hold("pixels ds_3b91 img_03418"));
    h.step_held(1, |t, _, cx| t.play_dataset_image(id, "img_03418", cx));
    a.wait_held();
    forget(&mut h);
    h.app.run_until_held(2);
    b.wait_held();
    drop(a);
    h.app.run_until_held(1);
    assert_eq!(stage_id(&mut h), None);
    drop(b);
    h.app.run_until_idle();
    assert_eq!(stage_id(&mut h).as_deref(), Some("img_03418"));
}

#[test]
fn reads_left_on_the_old_server_leave_no_tickets_behind() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let id = "ds_3b91";
    let (read, check) = (api.hold("dataset"), api.hold("issues"));
    h.step_held(2, |t, _, cx| {
        t.store.dataset.remove(id);
        t.store.issues.remove(id);
        t.ensure_dataset(id, cx);
        t.ensure_issues(id, cx);
    });
    read.wait_held();
    check.wait_held();
    let (ds_seq, issue_seq) = h.update(|t, _, cx| {
        let seqs = (t.ds_read_seq, t.issue_read_seq);
        assert!(t.ds_reads.contains_key(id) && t.issue_reads.contains_key(id));
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Local, cx);
        seqs
    });
    drop((read, check));
    h.app.run_until_idle();
    h.read(|t| {
        assert!(
            t.ds_reads.values().all(|seq| *seq > ds_seq)
                && t.issue_reads.values().all(|seq| *seq > issue_seq)
                && t.ds_read_seq >= ds_seq
                && t.issue_read_seq >= issue_seq
        )
    });
}

#[test]
fn open_image_routing_drop_cancel_and_missing_page_model_guards() {
    let mut h = AppHarness::open();
    let file = png_file("desktop-open-image", "cells.png");
    h.answer_prompts(Some(vec![file.path().to_path_buf()]));
    let cur = h.read(|t| t.play_model.clone().unwrap());
    let other = h.other_model(&cur);
    let page = Route::Model(other.clone());
    h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        t.pick_image(w, cx);
    });
    h.read(|t| {
        assert!(
            t.route == Route::Playground
                && t.play_model.as_ref() == Some(&other)
                && t.play_image.as_ref().map(|i| i.name.as_ref()) == Some("cells.png")
                && t.play_pred_for.as_ref().map(|(_, m)| m) == Some(&other)
        )
    });
    h.drive(|t, w, cx| t.back(w, cx));
    assert_eq!(h.read(|t| t.route.clone()), page);

    let (run, of_run) = done_run_other(&mut h, &other);
    h.drive(|t, w, cx| {
        t.navigate(Route::Run(run.clone()), w, cx);
        t.pick_image(w, cx);
    });
    h.read(|t| assert!(t.route == Route::Playground && t.play_model.as_ref() == Some(&of_run)));
    h.drive(|t, w, cx| t.back(w, cx));
    assert_eq!(h.read(|t| t.route.clone()), Route::Run(run));

    for nav_ov in [true, false] {
        h.drive(|t, w, cx| {
            if nav_ov {
                t.navigate(Route::Overview, w, cx);
            }
            t.pick_image(w, cx);
        });
        h.read(|t| assert!(t.route == Route::Playground && t.play_model.as_ref() == Some(&of_run)));
    }

    // Dropped image on Model page runs that model and Back returns.
    let mut h = AppHarness::open();
    let cur = h.read(|t| t.play_model.clone().unwrap());
    let other = h.other_model(&cur);
    let page = Route::Model(other.clone());
    h.drive_frame(|t, w, cx| t.navigate(page.clone(), w, cx));
    h.drop_files(vec![file.path().to_path_buf()], 640., 400.);
    h.read(|t| {
        assert!(
            t.route == Route::Playground
                && t.play_model.as_ref() == Some(&other)
                && t.play_pred_for.as_ref().map(|(_, m)| m) == Some(&other)
        )
    });
    h.drive(|t, w, cx| t.back(w, cx));
    assert_eq!(h.read(|t| t.route.clone()), page);

    // Cancelled picker changes nothing (empty and staged); removed model/checkpoint refuses cleanly.
    let mut h = AppHarness::open();
    let cur = h.read(|t| t.play_model.clone().unwrap());
    let other = h.other_model(&cur);
    let page = Route::Model(other);
    let hist = h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        t.history.len()
    });
    h.answer_prompts(None);
    h.drive(|t, w, cx| t.pick_image(w, cx));
    h.read(|t| {
        assert!(
            t.route == page
                && t.play_model.as_ref() == Some(&cur)
                && t.history.len() == hist
                && t.play_image.is_none()
        )
    });
    let (_, other) = h.stage_play_image();
    let before = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other), w, cx);
        playground(t)
    });
    h.drive(|t, w, cx| t.pick_image(w, cx));
    assert_eq!(h.read(playground), before);

    h.answer_prompts(Some(vec![file.path().to_path_buf()]));
    let (cur, other) = h.stage_play_image();
    let page = Route::Model(other.clone());
    let (before, name) = h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        (playground(t), t.store.model(&other).unwrap().name.clone())
    });
    h.drive(|t, w, cx| {
        t.pick_image(w, cx);
        t.store.models.ready_mut().unwrap().retain(|m| m.id != other);
    });
    assert!(
        h.read(playground) == before
            && h.read(|t| t.route.clone()) == page
            && h.last_toast_pair()
                == ("The image was not opened".into(), format!("Model {name} is no longer available."))
    );

    let (run, of_run) = done_run_other(&mut h, &cur);
    h.drive(|t, w, cx| {
        t.store.models.ready_mut().unwrap().retain(|m| m.id != of_run);
        t.navigate(Route::Run(run.clone()), w, cx);
        t.pick_image(w, cx);
    });
    assert!(
        h.read(playground) == before
            && h.read(|t| t.route.clone()) == Route::Run(run)
            && h.last_toast_pair().1 == format!("Model {of_run} is no longer available.")
    );
}

#[test]
fn open_image_staleness_and_single_prediction_guards() {
    let (newer, older) =
        (png_file("desktop-open-newer", "cells.png"), png_file("desktop-open-older", "older.png"));

    let mut h = AppHarness::open();
    let (current, other) = h.stage_play_image();
    let (first, seq) = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other.clone()), w, cx);
        let first = t.open_request();
        t.navigate(Route::Overview, w, cx);
        (first, t.play_pred_seq)
    });
    h.pick_paths(vec![newer.path().to_path_buf()]);
    let shown = h.read(|t| {
        assert_eq!(t.play_image.as_ref().map(|i| i.name.as_ref()), Some("cells.png"));
        playground(t)
    });
    h.drive(|t, w, cx| t.open_play_file(older.path().to_path_buf(), first, w, cx));
    h.read(|t| {
        assert!(
            playground(t) == shown && t.play_model.as_ref() == Some(&current) && t.play_pred_seq == seq + 1
        )
    });

    let seq2 = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other.clone()), w, cx);
        t.play_pred_seq
    });
    h.pick_paths(vec![newer.path().to_path_buf()]);
    h.read(|t| {
        assert!(
            (t.play_pred_seq, t.play_pred_for.clone()) == (seq2 + 1, Some((t.play_image_gen, other)))
                && t.play_image.as_ref().map(|i| i.name.as_ref()) == Some("cells.png")
        )
    });

    // Older decoding open / picker answered after newer file, validation sample, or Try in Playground is dropped.
    for mode in [0u8, 1, 2] {
        let mut h = AppHarness::open();
        let (current, other) = h.stage_play_image();
        let (release, held) = folo_ui::oneshot::channel::<()>();
        let picker = h.drive(|t, w, cx| {
            t.navigate(Route::Model(other), w, cx);
            let req = t.open_request();
            let ret = if mode == 1 {
                Some(req)
            } else {
                t.open_decoding(
                    req,
                    async move {
                        held.await.ok();
                        decoded("older.png")
                    },
                    w,
                    cx,
                );
                None
            };
            match mode {
                0 => t.navigate(Route::Playground, w, cx),
                1 => {
                    t.navigate(Route::Playground, w, cx);
                    t.play_dataset_image("ds_3b91", "img_03418", cx);
                }
                _ => {
                    t.navigate(Route::Model(current.clone()), w, cx);
                    t.play_pred = Load::Idle;
                    t.navigate(Route::Playground, w, cx);
                    t.pick_play_model(current.clone(), cx);
                }
            }
            ret
        });
        if mode == 0 {
            h.pick_paths(vec![newer.path().to_path_buf()]);
            assert_eq!(
                h.read(|t| t.play_image.as_ref().map(|i| i.name.to_string())).as_deref(),
                Some("cells.png")
            );
        } else if mode == 1 {
            assert!(h.read(|t| matches!(t.play_image.as_ref().map(|i| &i.input), Some(PredictInput::Dataset { image_id, .. }) if image_id == "img_03418")));
        }
        let shown = h.read(playground);
        if let Some(req) = picker {
            h.drive(|t, w, cx| t.open_play_file(older.path().to_path_buf(), req, w, cx));
        } else {
            release.send(()).unwrap();
            h.app.run_until_idle();
        }
        h.read(|t| {
            assert_eq!(playground(t), shown);
            assert_eq!(t.play_model.as_ref(), Some(&current));
            assert_eq!(t.route, Route::Playground);
            assert!(t.play_loading.is_none());
        });
    }
}

#[test]
fn playground_boxes_labels_class_filter_copy_json_and_failed_datasets_retry() {
    let mut h = AppHarness::open();
    let (_, other) = h.stage_play_image();
    let pred = h.drive_frame(|t, _, cx| {
        let mut pred = t.play_pred.ready().unwrap().clone();
        pred.boxes = vec![
            mk_scored(0, "rbc", 0.92, 10., 10., 50., 50.),
            mk_scored(1, "wbc", 0.78, 60., 60., 120., 120.),
            mk_scored(0, "rbc", 0.12, 2., 2., 8., 8.),
        ];
        (t.play_conf, t.play_pred) = (0.25, Load::Ready(pred.clone()));
        cx.notify();
        pred
    });
    h.assert_keys(&[
        "play-boxes",
        "play-labels",
        "play-copy-json",
        "play-class-all",
        "play-class-0",
        "play-class-1",
    ]);
    h.drive(|t, _, cx| {
        assert!(
            t.play_boxes
                && t.play_labels
                && t.play_class.is_none()
                && t.visible_boxes(&pred, None).len() == 2
        );
        t.play_class = Some(1);
        assert_eq!(t.visible_boxes(&pred, None).len(), 1);
        t.copy_play_json(cx);
    });
    assert_eq!(h.last_toast_pair(), ("Copied detection JSON".into(), "1 detection".into()));
    let parsed: serde_json::Value = serde_json::from_str(&h.clipboard()).unwrap();
    assert_eq!(
        (
            parsed["class_filter"].as_u64(),
            parsed["detections"].as_array().unwrap().len(),
            parsed["detections"][0]["name"].as_str(),
        ),
        (Some(1), 1, Some("wbc"))
    );

    for (head, expect_iou) in [(Head::O2o, false), (Head::O2m, true)] {
        h.drive(|t, _, cx| {
            let id = t.play_model.clone().unwrap();
            t.store.models.ready_mut().unwrap().iter_mut().find(|m| m.id == id).unwrap().head = head;
            t.copy_play_json(cx);
        });
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&h.clipboard()).unwrap().get("iou").is_some(),
            expect_iou
        );
    }

    h.drive(|t, w, cx| {
        (t.play_class, t.play_hover) = (None, Some(99));
        assert!(t.play_active(w, cx).is_none() && t.visible_boxes(&pred, None).iter().all(|b| !b.dim));
        t.play_hover = Some(1);
        t.set_play_conf(0.85, cx);
        assert_eq!(t.play_hover, None);

        (t.play_boxes, t.play_labels, t.play_class, t.play_hover) = (false, false, Some(1), Some(0));
        t.pick_play_model(other, cx);
        assert!(t.play_class.is_none() && t.play_hover.is_none());
        t.play_hover = Some(0);
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Local, cx);
        assert!(t.play_boxes && t.play_labels && t.play_class.is_none() && t.play_hover.is_none());
    });

    h.drive_frame(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        t.store.datasets = Load::Failed(ApiError::new("io_error", "dataset catalog unreadable"));
        cx.notify();
    });
    h.assert_keys(&["runs-retry-ds"]);
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        let toast = t.toasts.last().unwrap();
        assert!(
            t.new_run.is_none()
                && toast.title.as_ref() == "Datasets didn't load"
                && toast.body.as_deref() == Some("dataset catalog unreadable")
        );
        let (lbl, retry) = toast.action.as_ref().unwrap().clone();
        assert_eq!(lbl.as_ref(), "Retry");
        retry(t, w, cx);
    });
    assert!(h.read(|t| t.store.datasets.ready().is_some()));

    h.drive(|t, w, cx| {
        let err = down_err();
        (t.store.datasets, t.store.runs) = (Load::Failed(err.clone()), Load::Failed(err));
        t.open_new_run(None, w, cx);
        (t.toasts.last().unwrap().action.as_ref().unwrap().1.clone())(t, w, cx);
    });
    assert!(h.read(|t| t.store.datasets.ready().is_some() && t.store.runs.ready().is_some()));
}

#[test]
fn hovering_downward_across_playground_and_inspector_rows_preserves_highlight() {
    let mut h = AppHarness::open();
    h.drive_settle(|t, w, cx| {
        (t.play_model, t.play_conf) = (Some("m_44c0".into()), 0.05);
        t.play_dataset_image("ds_3b91", "img_03417", cx);
        t.navigate(Route::Playground, w, cx);
    });

    let y0 = (200..780)
        .step_by(14)
        .find_map(|y| {
            h.hover(1120., y as f32);
            (h.read(|t| t.play_hover) == Some(0)).then_some(y as f32)
        })
        .unwrap();
    let (sx, sy) = (160..700)
        .step_by(24)
        .flat_map(|y| (280..860).step_by(24).map(move |x| (x as f32, y as f32)))
        .find(|&(x, y)| {
            h.hover(x, y);
            h.read(|t| t.play_hover.is_some() && t.play_hover_from_stage)
        })
        .unwrap();

    h.hover(1120., y0);
    assert_eq!(h.read(|t| (t.play_hover, t.play_hover_from_stage)), (Some(0), false));
    h.hover(1120., y0 + 29.);
    assert_eq!(h.read(|t| t.play_hover), Some(1));
    h.hover(sx, sy);
    assert!(h.read(|t| t.play_hover.is_some() && t.play_hover_from_stage));
    h.hover(260., 70.);
    assert_eq!(h.read(|t| (t.play_hover, t.play_hover_from_stage)), (None, false));

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.drive_settle(|t, w, cx| {
        let idx = t
            .filtered_indices("ds_8f2c")
            .iter()
            .enumerate()
            .find_map(|(pos, &raw)| {
                (t.store.images.get("ds_8f2c")?.ready()?.get(raw)?.boxes.len() >= 2).then_some(pos)
            })
            .unwrap();
        t.open_inspector("ds_8f2c".into(), idx, w, cx);
    });
    let (first_id, iy0) = (80..720)
        .step_by(12)
        .find_map(|y| {
            h.hover(1120., y as f32);
            h.read(|t| t.inspector.as_ref().and_then(|i| i.hover_box)).map(|id| (id, y as f32))
        })
        .unwrap();
    h.hover(1120., iy0 + 32.);
    assert!(h.read(|t| t.inspector.as_ref().and_then(|i| i.hover_box)).is_some_and(|id| id != first_id));
}

#[test]
fn playground_shortcuts_iou_noop_detection_keys_and_stage_margin_hover() {
    let mut h = AppHarness::open();
    let _ = h.stage_play_image();
    h.frame();

    h.notify_frame(|t, _| t.menu_open = Some("play-model"));
    h.key_down("=");
    assert_eq!(h.read(|t| t.play_zoom), 1.0);
    h.notify_frame(|t, _| t.menu_open = None);

    let seq0 = h.drive_frame(|t, w, cx| {
        t.play_iou = 0.30;
        t.focus_key("play-iou", w, cx);
        t.play_pred_seq
    });
    h.key_down("left");
    assert_eq!(h.read(|t| t.play_pred_seq), seq0);

    h.app.resize_window(h.window.into(), size(px(1280.), px(420.)));
    h.frame();
    let n_vis = h.drive_frame(|t, w, cx| {
        let n = t.play_pred.ready().map_or(0, |p| {
            crate::screens::playground::filter_detections(&p.boxes, t.play_conf, t.play_class).len()
        });
        if n >= 2 {
            (t.play_zoom, t.play_pan) = (2.0, (0., 0.));
            t.focus_key("det-0", w, cx);
        }
        n
    });
    assert!(n_vis >= 2);
    h.key_down("up");
    assert_eq!(h.read(|t| t.play_pan), (0., 0.));
    for (key, expected) in
        [("down", "det-1".to_string()), ("end", format!("det-{}", n_vis - 1)), ("home", "det-0".to_string())]
    {
        h.key_down(key);
        if key == "end" {
            assert!(h.app.wants_frame(h.window.into()));
            h.frame();
            assert!(h.read(|t| -t.play_side_scroll.offset().y > px(0.)));
        }
        assert!(h.is_focused(&expected));
    }
    h.app.resize_window(h.window.into(), size(px(1280.), px(800.)));
    h.frame();

    let (mx, my) = h.drive_frame(|t, _, cx| {
        (t.play_zoom, t.play_hover, t.play_hover_from_stage) = (3.0, Some(0), true);
        cx.notify();
        let inner = t.play_view.get().unwrap();
        (f32::from(inner.left() - px(8.)), f32::from(inner.top() + inner.size.height * 0.5))
    });
    h.hover(mx, my);
    assert_eq!(h.read(|t| t.play_hover), None);
}

//! Playground core: sample selection, local run input, outage recovery, file-change staleness,
//! open-image routing & cancellation, overlays/JSON, hover, shortcuts, and A/B visual compare + export.

use std::sync::Arc;

use folo_ui::px;

use super::test_helpers::{AppHarness, down_err, json, mk_pred, mk_scored, write_png};
use super::{FoloApp, PLAY_CONF_FLOOR, PlayImage, Route, ServerMode};
use crate::api::{ApiError, ApiResult, Head, PredictInput, RunStatus};
use crate::store::Load;
use crate::viz::{Fit, clamp_pan};

fn png_file(tag: &str, name: &str) -> folo_test_support::TestFile {
    let file = folo_test_support::TestFile::new(tag, name);
    write_png(file.path(), 8, 8, [0, 0, 0]);
    file
}
fn play_name(t: &FoloApp) -> Option<&str> {
    t.play_image.as_ref().map(|i| i.name.as_ref())
}
fn pred_model(t: &FoloApp) -> Option<&str> {
    t.play_pred_for.as_ref().map(|(_, m)| m.as_str())
}
fn playground(t: &FoloApp) -> (Option<String>, Option<String>, u64, u64) {
    (t.play_model.clone(), play_name(t).map(str::to_string), t.play_image_gen, t.play_pred_seq)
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
        let r = t.run_list().iter().find(|r| {
            r.status == RunStatus::Completed && r.model_id.as_deref().is_some_and(|m| m != not_model)
        });
        let r = r.unwrap();
        (r.id.clone(), r.model_id.clone().unwrap())
    })
}
fn open_and_other() -> (AppHarness, String, String) {
    let mut h = AppHarness::open();
    let cur = h.read(|t| t.play_model.clone().unwrap());
    let other = h.other_model(&cur);
    (h, cur, other)
}
fn pick_on(h: &mut AppHarness, route: Route) {
    h.drive(move |t, w, cx| {
        t.navigate(route, w, cx);
        t.pick_image(w, cx);
    });
}
fn back_to(h: &mut AppHarness, route: Route) {
    h.back();
    h.check_eq(|t| t.route.clone(), route);
}

#[test]
fn sample_dataset_selection_local_input_outage_recovery_and_staleness() {
    let mut h = AppHarness::open();
    h.drive(|t, _, _| {
        let model = t.model_list()[0].clone();
        let of_run = t.store.run(model.run_id.as_deref().unwrap()).unwrap().config.dataset_id.clone();
        t.play_model = Some(model.id.clone());
        assert_eq!(t.play_sample_dataset(), Some(of_run));

        let first = t.ds_list().iter().find(|d| d.classes == model.classes).unwrap().id.clone();
        let (mut file, mut coco) = (model.clone(), model.clone());
        (file.id, file.run_id) = ("m_file".into(), None);
        (coco.id, coco.run_id, coco.classes) =
            ("m_coco".into(), None, vec!["person".into(), "bicycle".into()]);
        t.model_list_mut().extend([file, coco]);

        for (mid, want) in [("m_file", Some(first)), ("m_coco", None)] {
            t.play_model = Some(mid.into());
            assert_eq!(t.play_sample_dataset(), want);
        }
        t.play_model = Some(model.id);
        t.ds_list_mut().iter_mut().for_each(|ds| ds.splits.val = 0);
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
        h.stage_play("m_44c0", "ds_3b91", "img_03417");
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
        h.check(|t| !t.store.unreachable() && t.play_pred.ready().is_some());
    }

    let mut h = AppHarness::open();
    h.nav(Route::Playground);
    for state in [Load::Loading, Load::Failed(down_err())] {
        h.notify_settle(|t, _| t.store.models = state);
        assert!(h.read(|t| t.open_image_blocked().is_some()) && !h.is_mounted("play-open"));
    }

    // Playground image of a dataset whose files changed is read again; reads left on old server leave no tickets.
    let (api, mut h) = AppHarness::open_mock();
    let id = "ds_3b91";
    let stage_id = |h: &mut AppHarness| {
        h.update(|t, _, _| {
            t.play_image.as_ref().map(|p| match &p.input {
                PredictInput::Dataset { image_id, .. } => image_id.clone(),
                _ => "a file".into(),
            })
        })
    };
    let forget = |h: &mut AppHarness| {
        h.update(|t, _, cx| {
            t.forget_dataset_contents(id, cx);
            assert!(t.play_image.is_none() && t.play_pred.ready().is_none() && !t.play_pred_pending);
        });
    };
    h.stage_play("m_44c0", id, "img_03417");
    h.check(|t| t.play_pred.ready().is_some());
    let again = api.hold("pixels ds_3b91 img_03417");
    forget(&mut h);
    h.app.run_until_held(1);
    again.wait_held();
    h.release(again);
    assert_eq!(stage_id(&mut h).as_deref(), Some("img_03417"));
    h.check(|t| t.play_pred.ready().is_some());

    let (a, b) = (api.hold("pixels ds_3b91 img_03418"), api.hold("pixels ds_3b91 img_03418"));
    h.step_held(1, |t, _, cx| t.play_dataset_image(id, "img_03418", cx));
    a.wait_held();
    forget(&mut h);
    h.app.run_until_held(2);
    b.wait_held();
    drop(a);
    h.app.run_until_held(1);
    assert_eq!(stage_id(&mut h), None);
    h.release(b);
    assert_eq!(stage_id(&mut h).as_deref(), Some("img_03418"));

    let (api, mut h) = AppHarness::open_mock();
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
        assert!(t.ds_reads.contains_key(id) && t.issue_reads.contains_key(id));
        let seqs = (t.ds_read_seq, t.issue_read_seq);
        t.set_mock_backend(ServerMode::Local, cx);
        seqs
    });
    h.release((read, check));
    h.read(|t| {
        assert!(t.ds_reads.values().all(|s| *s > ds_seq) && t.issue_reads.values().all(|s| *s > issue_seq));
        assert!(t.ds_read_seq >= ds_seq && t.issue_read_seq >= issue_seq);
    });
}

#[test]
fn open_image_routing_drop_cancel_missing_model_and_staleness_guards() {
    let (mut h, _, other) = open_and_other();
    let file = png_file("desktop-open-image", "cells.png");
    h.answer_prompts(Some(vec![file.path().to_path_buf()]));
    let page = Route::Model(other.clone());
    pick_on(&mut h, page.clone());
    h.read(|t| {
        assert!(t.route == Route::Playground && t.play_model.as_deref() == Some(other.as_str()));
        assert_eq!((play_name(t), pred_model(t)), (Some("cells.png"), Some(other.as_str())));
    });
    back_to(&mut h, page);

    let (run, of_run) = done_run_other(&mut h, &other);
    pick_on(&mut h, Route::Run(run.clone()));
    h.check(|t| t.route == Route::Playground && t.play_model.as_deref() == Some(of_run.as_str()));
    back_to(&mut h, Route::Run(run));

    for nav_ov in [true, false] {
        h.drive(|t, w, cx| {
            if nav_ov {
                t.navigate(Route::Overview, w, cx);
            }
            t.pick_image(w, cx);
        });
        h.check(|t| t.route == Route::Playground && t.play_model.as_deref() == Some(of_run.as_str()));
    }

    // Dropped image on Model page runs that model and Back returns.
    let (mut h, _, other) = open_and_other();
    let page = Route::Model(other.clone());
    h.drive_frame(|t, w, cx| t.navigate(page.clone(), w, cx));
    h.drop_files(vec![file.path().to_path_buf()], 640., 400.);
    h.read(|t| {
        assert!(t.route == Route::Playground && t.play_model.as_deref() == Some(other.as_str()));
        assert_eq!(pred_model(t), Some(other.as_str()));
    });
    back_to(&mut h, page);

    // Cancelled picker & removed model/checkpoint guards.
    let (mut h, cur, other) = open_and_other();
    let page = Route::Model(other);
    let hist = h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        t.history.len()
    });
    h.answer_prompts(None);
    h.drive(|t, w, cx| t.pick_image(w, cx));
    h.read(|t| {
        assert!(t.route == page && t.play_model.as_deref() == Some(cur.as_str()));
        assert!(t.history.len() == hist && t.play_image.is_none());
    });
    let (_, other) = h.stage_play_image();
    let before = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other), w, cx);
        playground(t)
    });
    h.drive(|t, w, cx| t.pick_image(w, cx));
    h.check_eq(playground, before);

    h.answer_prompts(Some(vec![file.path().to_path_buf()]));
    let (cur, other) = h.stage_play_image();
    let page = Route::Model(other.clone());
    let (before, name) = h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        (playground(t), t.store.model(&other).unwrap().name.clone())
    });
    h.drive(|t, w, cx| {
        t.pick_image(w, cx);
        t.model_list_mut().retain(|m| m.id != other);
    });
    h.check(|t| playground(t) == before && t.route == page);
    assert_eq!(
        h.last_toast_pair(),
        ("The image was not opened".into(), format!("Model {name} is no longer available."))
    );

    let (run, of_run) = done_run_other(&mut h, &cur);
    h.drive(|t, w, cx| {
        t.model_list_mut().retain(|m| m.id != of_run);
        t.navigate(Route::Run(run.clone()), w, cx);
        t.pick_image(w, cx);
    });
    h.check(|t| playground(t) == before && t.route == Route::Run(run));
    assert_eq!(h.last_toast_pair().1, format!("Model {of_run} is no longer available."));

    // Staleness & single prediction guards.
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
        assert_eq!(play_name(t), Some("cells.png"));
        playground(t)
    });
    h.drive(|t, w, cx| t.open_play_file(older.path().to_path_buf(), first, w, cx));
    h.read(|t| {
        assert!(
            playground(t) == shown
                && t.play_model.as_deref() == Some(current.as_str())
                && t.play_pred_seq == seq + 1
        )
    });

    let seq2 = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other.clone()), w, cx);
        t.play_pred_seq
    });
    h.pick_paths(vec![newer.path().to_path_buf()]);
    h.read(|t| {
        assert_eq!(
            (t.play_pred_seq, pred_model(t), play_name(t)),
            (seq2 + 1, Some(other.as_str()), Some("cells.png"))
        );
        assert_eq!(t.play_pred_for.as_ref().map(|(g, _)| *g), Some(t.play_image_gen));
    });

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
            h.check(|t| play_name(t) == Some("cells.png"));
        } else if mode == 1 {
            h.check(|t| matches!(t.play_image.as_ref().map(|i| &i.input), Some(PredictInput::Dataset { image_id, .. }) if image_id == "img_03418"));
        }
        let shown = h.read(playground);
        if let Some(req) = picker {
            h.drive(|t, w, cx| t.open_play_file(older.path().to_path_buf(), req, w, cx));
        } else {
            release.send(()).unwrap();
            h.app.run_until_idle();
        }
        h.read(|t| {
            assert!(playground(t) == shown && t.play_model.as_deref() == Some(current.as_str()));
            assert!(t.route == Route::Playground && t.play_loading.is_none());
        });
    }
}

#[test]
fn playground_overlays_copy_json_hover_shortcuts_and_failed_datasets_retry() {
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
        assert!(t.play_boxes && t.play_labels && t.play_class.is_none());
        assert_eq!(t.visible_boxes(&pred, None).len(), 2);
        t.play_class = Some(1);
        assert_eq!(t.visible_boxes(&pred, None).len(), 1);
        t.copy_play_json(cx);
    });
    assert_eq!(h.last_toast_pair(), ("Copied detection JSON".into(), "1 detection".into()));
    let v = json(&h.clipboard());
    assert_eq!(v["class_filter"].as_u64(), Some(1));
    assert_eq!(
        (v["detections"].as_array().unwrap().len(), v["detections"][0]["name"].as_str()),
        (1, Some("wbc"))
    );

    for (head, expect_iou) in [(Head::O2o, false), (Head::O2m, true)] {
        h.drive(|t, _, cx| {
            let id = t.play_model.clone().unwrap();
            t.model_list_mut().iter_mut().find(|m| m.id == id).unwrap().head = head;
            t.copy_play_json(cx);
        });
        assert_eq!(json(&h.clipboard()).get("iou").is_some(), expect_iou);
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
        t.set_mock_backend(ServerMode::Local, cx);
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
        assert!(t.new_run.is_none() && toast.title.as_ref() == "Datasets didn't load");
        assert_eq!(toast.body.as_deref(), Some("dataset catalog unreadable"));
        let (lbl, retry) = toast.action.as_ref().unwrap().clone();
        assert_eq!(lbl.as_ref(), "Retry");
        retry(t, w, cx);
    });
    h.check(|t| t.store.datasets.ready().is_some());

    h.drive(|t, w, cx| {
        let err = down_err();
        (t.store.datasets, t.store.runs) = (Load::Failed(err.clone()), Load::Failed(err));
        t.open_new_run(None, w, cx);
        (t.toasts.last().unwrap().action.as_ref().unwrap().1.clone())(t, w, cx);
    });
    h.check(|t| t.store.datasets.ready().is_some() && t.store.runs.ready().is_some());

    // Hover downward across Playground & Inspector rows; shortcuts, IoU no-op, det keys, stage margin hover.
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
    h.check_eq(|t| (t.play_hover, t.play_hover_from_stage), (Some(0), false));
    h.hover(1120., y0 + 29.);
    h.check_eq(|t| t.play_hover, Some(1));
    h.hover(sx, sy);
    h.check(|t| t.play_hover.is_some() && t.play_hover_from_stage);
    h.hover(260., 70.);
    h.check_eq(|t| (t.play_hover, t.play_hover_from_stage), (None, false));

    let mut h = AppHarness::open();
    let _ = h.stage_play_image();
    h.frame();

    h.notify_frame(|t, _| t.menu_open = Some("play-model"));
    h.key_down("=");
    h.check_eq(|t| t.play_zoom, 1.0);
    h.notify_frame(|t, _| t.menu_open = None);

    let seq0 = h.drive_frame(|t, w, cx| {
        assert!(!t.play_a_e2e(), "expected NMS model so play-iou slider is mounted");
        t.play_iou = 0.30;
        t.focus_key("play-iou", w, cx);
        cx.notify();
        t.play_pred_seq
    });
    assert!(h.is_mounted("play-iou") && h.is_focused("play-iou"));
    h.key_down("left");
    h.check_eq(|t| (t.play_iou, t.play_pred_seq), (0.30, seq0));
    h.key_down("right");
    h.check(|t| (t.play_iou - 0.31).abs() < 1e-4 && t.play_pred_seq == seq0 + 1);
    h.settle();

    h.resize(1280., 420.);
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
    h.check_eq(|t| t.play_pan, (0., 0.));
    for (key, expected) in
        [("down", "det-1".to_string()), ("end", format!("det-{}", n_vis - 1)), ("home", "det-0".to_string())]
    {
        h.key_down(key);
        if key == "end" {
            assert!(h.app.wants_frame(h.window.into()));
            h.frame();
            h.check(|t| -t.play_side_scroll.offset().y > px(0.));
        }
        assert!(h.is_focused(&expected));
    }
    h.resize(1280., 800.);
    let (mx, my) = h.drive_frame(|t, _, cx| {
        (t.play_zoom, t.play_hover, t.play_hover_from_stage) = (3.0, Some(0), true);
        cx.notify();
        let inner = t.play_view.get().unwrap();
        (f32::from(inner.left() - px(8.)), f32::from(inner.top() + inner.size.height * 0.5))
    });
    h.hover(mx, my);
    h.check_eq(|t| t.play_hover, None);

    h.nav(Route::Dataset("ds_8f2c".into()));
    h.drive_settle(|t, w, cx| {
        let idx = t
            .filtered_indices("ds_8f2c")
            .iter()
            .enumerate()
            .find_map(|(pos, &raw)| (t.imgs("ds_8f2c").get(raw)?.boxes.len() >= 2).then_some(pos))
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
    h.check(|t| t.inspector.as_ref().and_then(|i| i.hover_box).is_some_and(|id| id != first_id));
}

#[test]
fn compare_pane_shortcuts_reveal_the_matching_detection_and_follow_focus() {
    let mut h = AppHarness::open_at(960., 620.);
    h.stage_play_image();
    h.drive_settle(|t, _, cx| t.set_play_compare(true, cx));
    h.activate_settle("play-jump-results");
    assert!(h.is_focused("play-compare-tab"));
    h.check(|t| t.play_side_scroll.offset().y < px(0.));
    h.activate_settle("play-jump-setup");
    assert!(h.is_focused("play-model"));
    h.check_eq(|t| t.play_side_scroll.offset().y, px(0.));
    for (key, row, is_b) in [("play-inspect-b", "det-b-0", true), ("play-inspect-a", "det-0", false)] {
        h.activate_enter(key);
        h.settle();
        assert!(h.is_focused(row));
        h.drive(|t, w, cx| {
            assert!(f32::from(t.play_side_scroll.offset().y) < 0.);
            assert_eq!(if is_b { t.play_active_b(w, cx) } else { t.play_active(w, cx) }, Some(0));
        });
    }
}

#[test]
fn playground_compare_ab_lifecycle_freshness_drag_pan_and_png_json_exports() {
    let mut h = AppHarness::open();
    let (model_a, model_b) = h.stage_play_image();
    h.drive_frame(|t, _, cx| t.set_play_compare(true, cx));
    h.assert_keys(&[
        "play-mode",
        "play-model-b",
        "play-swap-ab",
        "play-export-png",
        "play-export-json",
        "stage-canvas-b",
    ]);
    h.read(|t| {
        assert!(t.play_compare.enabled && t.play_compare.pred_b.ready().is_some());
        assert_ne!(t.play_compare.model_b.as_deref(), Some(model_a.as_str()));
    });

    h.drive(|t, _, cx| {
        t.pick_play_model_b(model_b.clone(), cx);
        assert_eq!(
            (t.play_model.as_deref(), t.play_compare.model_b.as_deref()),
            (Some(model_a.as_str()), Some(model_b.as_str()))
        );
        t.swap_play_models(cx);
        assert_eq!(
            (t.play_model.as_deref(), t.play_compare.model_b.as_deref()),
            (Some(model_b.as_str()), Some(model_a.as_str()))
        );
        assert!(t.play_pred.ready().is_some() && t.play_compare.pred_b.ready().is_some());

        let stale_seq = t.play_compare.pred_b_seq;
        t.play_compare.pred_b_seq += 1;
        let before = t.play_compare.pred_b.ready().unwrap().boxes.len();
        let bogus = mk_pred("stale", 640, 480, vec![mk_scored(9, "bogus", 0.99, 0., 0., 10., 10.)]);
        t.play_pred_b_answered(stale_seq, (t.play_image_gen, "stale".into()), Ok(bogus));
        assert_eq!(t.play_compare.pred_b.ready().unwrap().boxes.len(), before);

        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_compare(false, cx);
        assert!(!t.play_compare.enabled && t.play_compare.pred_b_seq > seq0);

        t.set_play_compare(true, cx);
        let gone_id = t.play_compare.model_b.clone().unwrap();
        t.model_list_mut().retain(|m| m.id != gone_id);
        t.reconcile_play_model(cx);
        assert!(
            t.play_compare.model_b.is_some() && t.play_compare.model_b.as_deref() != Some(gone_id.as_str())
        );

        t.set_mock_backend(ServerMode::Local, cx);
        assert!(
            !t.play_compare.enabled
                && t.play_compare.model_b.is_none()
                && matches!(t.play_compare.pred_b, Load::Idle)
        );
    });

    // Freshness guards, class filter reset, IoU/O2m re-fetch, pending A null in JSON, floor reset, drag-pan.
    let mut h = AppHarness::open();
    h.stage_play("m_31aa", "ds_3b91", "img_03417");
    h.drive(|t, _, cx| {
        assert!(t.play_pred.ready().is_some());
        t.play_class = Some(0);
        t.set_play_compare(true, cx);
        assert_eq!(t.play_class, None);
    });
    h.drive(|t, _, cx| {
        assert!(t.pred_a_is_fresh() && t.pred_b_is_fresh());
        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_compare(false, cx);
        t.play_iou = 0.45;
        if let Some(mb_id) = t.play_compare.model_b.clone()
            && let Some(m) = t.model_list_mut().iter_mut().find(|m| m.id == mb_id)
        {
            m.head = Head::O2m;
        }
        assert!(!t.pred_b_is_fresh());
        t.set_play_compare(true, cx);
        assert!(t.play_compare.pred_b_seq > seq0);
    });
    h.drive(|t, _, cx| {
        assert!(t.pred_b_is_fresh());
        t.play_pred_pending = true;
        assert!(!t.pred_a_is_fresh());
        let v = json(&t.build_play_export_json().unwrap().unwrap().0);
        assert!(v["a"].is_null() && v["b"].is_object());
        t.play_pred_pending = false;

        t.play_compare.fetched_floor_b = 0.01;
        t.set_play_compare(false, cx);
        assert!((t.play_compare.fetched_floor_b - PLAY_CONF_FLOOR).abs() < 1e-6);
        t.set_play_compare(true, cx);
        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_conf(0.02, cx);
        assert!(t.play_compare.pred_b_seq > seq0);
    });

    h.notify_frame(|t, _| (t.play_zoom, t.play_pan) = (2.0, (0.0, 0.0)));
    let (x0, cy, max_x) = h.drive_frame(|t, _, cx| {
        let b = t.play_view.get().expect("Pane A bounds");
        let img = t.play_image.as_ref().unwrap();
        let max_x = clamp_pan(b, img.width as f32, img.height as f32, Fit::Contain, 2.0, (1e6, 0.0)).0;
        assert!(max_x > 30.0);
        t.play_pan = (max_x - 20.0, 0.0);
        cx.notify();
        (f32::from(b.origin.x + px(20.0)), f32::from(b.origin.y + b.size.height / 2.0), max_x)
    });
    h.drag((x0, cy), (x0 + 100.0, cy));
    let clamped_x = h.read(|t| t.play_pan.0);
    assert!((clamped_x - max_x).abs() < 1.0);
    h.mouse_move(x0 + 85.0, cy, true);
    h.frame();
    h.check(|t| (t.play_pan.0 - (clamped_x - 15.0)).abs() < 1.0);

    let mut h = AppHarness::open();
    let dir = folo_test_support::TestDir::new("desktop-play-export-ui");
    let _ = h.stage_play_image();
    let (w, ht) = h.read(|t| {
        let im = t.play_image.as_ref().unwrap();
        (im.width, im.height)
    });
    let (single_png, single_json) = (dir.path().join("single-out.png"), dir.path().join("single-out.json"));
    h.save_prompt(&single_png, |t, cx| t.export_play_png(cx));
    assert_eq!(image::open(&single_png).unwrap().to_rgba8().dimensions(), (w, ht));
    h.save_prompt(&single_json, |t, cx| t.export_play_json(cx));
    assert!(json(&std::fs::read_to_string(&single_json).unwrap()).get("detections").is_some());

    h.drive(|t, _, cx| t.set_play_compare(true, cx));
    h.check(|t| t.play_compare.pred_b.ready().is_some());
    let (cmp_png, cmp_json) = (dir.path().join("compare-out.png"), dir.path().join("compare-out.json"));
    h.save_prompt(&cmp_png, |t, cx| t.export_play_png(cx));
    let cmp_img = image::open(&cmp_png).unwrap().to_rgba8();
    assert!(cmp_img.width() > w * 2 && cmp_img.height() > ht);
    h.save_prompt(&cmp_json, |t, cx| t.export_play_json(cx));
    let vc = json(&std::fs::read_to_string(&cmp_json).unwrap());
    assert!(
        vc["mode"] == "compare"
            && vc["comparison"]["count_a"].is_number()
            && vc["comparison"]["count_b"].is_number()
    );
    assert!(vc["a"]["detections"].is_array() && vc["b"]["detections"].is_array());
}

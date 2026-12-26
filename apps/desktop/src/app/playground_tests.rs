//! Playground core: sample selection, local run input, outage recovery, file-change staleness,
//! open-image routing & cancellation, overlays/JSON, hover, shortcuts, and A/B visual compare + export.

use std::sync::Arc;

use folo_ui::px;

use super::test_helpers::{AppHarness, down_err, err_load, json, json_file, mk_pred, mk_scored, write_png};
use super::{FoloApp, PLAY_CONF_FLOOR, PlayImage, Route, ServerMode};
use crate::api::{Head, PredictInput, RunStatus};
use crate::store::Load;
use crate::viz::{Fit, clamp_pan};

fn mk_play_img(name: &str, input: PredictInput, encoded: Option<Vec<u8>>) -> PlayImage {
    let image = Arc::new(folo_ui::RenderImage::new(vec![image::Frame::new(image::RgbaImage::new(1, 1))]));
    PlayImage {
        name: name.to_string().into(),
        input,
        encoded: encoded.map(Arc::new),
        image,
        width: 1,
        height: 1,
        batch_ref: None,
    }
}

#[test]
fn sample_dataset_selection_local_input_outage_recovery_and_staleness() {
    let mut h = AppHarness::open();
    h.act(|t, _| {
        let model = t.model_list()[0].clone();
        let of_run = t.run_of(model.run_id.as_deref().unwrap()).config.dataset_id.clone();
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
    let shown = mk_play_img("bccd / 205", input.clone(), Some(vec![0xFF, 0xD8, 1, 2]));
    assert_eq!(shown.predict_input(false), input);
    assert!(
        matches!(shown.predict_input(true), PredictInput::File { bytes, .. } if *bytes == [0xFF, 0xD8, 1, 2])
    );
    assert_eq!((PlayImage { encoded: None, ..shown }).predict_input(true), input);

    for pred_only in [false, true] {
        let mut h = AppHarness::open();
        h.stage_play("m_44c0", "ds_3b91", "img_03417");
        let down = down_err();
        h.act(|t, cx| {
            assert!(t.play_ready());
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
        h.check(|t| !t.store.unreachable() && t.play_ready());
    }

    let mut h = AppHarness::on(Route::Playground);
    for state in [Load::Loading, Load::Failed(down_err())] {
        h.mutate_settle(|t| t.store.models = state);
        h.check(|t| t.open_image_blocked().is_some());
        h.assert_unmounted(&["play-open"]);
    }

    let (api, mut h) = AppHarness::open_mock();
    let id = "ds_3b91";
    let stage_id = |h: &mut AppHarness| {
        h.upd(|t| {
            t.play_image.as_ref().map(|p| match &p.input {
                PredictInput::Dataset { image_id, .. } => image_id.clone(),
                _ => "a file".into(),
            })
        })
    };
    let forget = |h: &mut AppHarness| {
        h.upd_cx(|t, cx| {
            t.forget_dataset_contents(id, cx);
            assert!(t.play_image.is_none() && !t.play_ready() && !t.play_pred_pending);
        })
    };
    h.stage_play("m_44c0", id, "img_03417");
    h.check(|t| t.play_ready());
    let again = api.hold("pixels ds_3b91 img_03417");
    forget(&mut h);
    h.app.run_until_held(1);
    again.wait_held();
    h.release(again);
    assert_eq!(stage_id(&mut h).as_deref(), Some("img_03417"));
    h.check(|t| t.play_ready());

    let (a, b) = (api.hold("pixels ds_3b91 img_03418"), api.hold("pixels ds_3b91 img_03418"));
    h.step_cx(1, |t, cx| t.play_dataset_image(id, "img_03418", cx));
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
    h.step_cx(2, |t, cx| {
        t.store.dataset.remove(id);
        t.store.issues.remove(id);
        t.ensure_dataset(id, cx);
        t.ensure_issues(id, cx);
    });
    read.wait_held();
    check.wait_held();
    let (ds_seq, issue_seq) = h.upd_cx(|t, cx| {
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
    let png = |tag, name| {
        let f = folo_test_support::TestFile::new(tag, name);
        write_png(f.path(), 8, 8, [0, 0, 0]);
        f
    };
    fn name_of(t: &FoloApp) -> Option<&str> {
        t.play_image.as_ref().map(|i| i.name.as_ref())
    }
    fn pred_m(t: &FoloApp) -> Option<&str> {
        t.play_pred_for.as_ref().map(|(_, m)| m.as_str())
    }
    let snap = |t: &FoloApp| {
        (t.play_model.clone(), name_of(t).map(str::to_string), t.play_image_gen, t.play_pred_seq)
    };
    let done_other = |h: &mut AppHarness, not_m: &str| {
        h.read(|t| {
            let r = t
                .run_list()
                .iter()
                .find(|r| {
                    r.status == RunStatus::Completed && r.model_id.as_deref().is_some_and(|m| m != not_m)
                })
                .unwrap();
            (r.id.clone(), r.model_id.clone().unwrap())
        })
    };
    let open_other = || {
        let mut h = AppHarness::open();
        let cur = h.read(|t| t.play_model.clone().unwrap());
        let other = h.other_model(&cur);
        (h, cur, other)
    };

    let (mut h, _, other) = open_other();
    let file = png("desktop-open-image", "cells.png");
    h.answer_prompts(Some(vec![file.path().to_path_buf()]));
    let page = Route::Model(other.clone());
    h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        t.pick_image(w, cx);
    });
    h.check(|t| t.route == Route::Playground && t.play_model_is(&other));
    h.check(|t| (name_of(t), pred_m(t)) == (Some("cells.png"), Some(other.as_str())));
    h.back();
    h.assert_route(page);

    let (run, of_run) = done_other(&mut h, &other);
    h.drive(|t, w, cx| {
        t.navigate(Route::Run(run.clone()), w, cx);
        t.pick_image(w, cx);
    });
    h.check(|t| t.route == Route::Playground && t.play_model_is(&of_run));
    h.back();
    h.assert_route(Route::Run(run));

    for nav_ov in [true, false] {
        h.drive(|t, w, cx| {
            if nav_ov {
                t.navigate(Route::Overview, w, cx);
            }
            t.pick_image(w, cx);
        });
        h.check(|t| t.route == Route::Playground && t.play_model_is(&of_run));
    }

    let (mut h, _, other) = open_other();
    let page = Route::Model(other.clone());
    h.drive_frame(|t, w, cx| t.navigate(page.clone(), w, cx));
    h.drop_files(vec![file.path().to_path_buf()], 640., 400.);
    h.check(|t| t.route == Route::Playground && t.play_model_is(&other) && pred_m(t) == Some(other.as_str()));
    h.back();
    h.assert_route(page);

    let (mut h, cur, other) = open_other();
    let page = Route::Model(other);
    let hist = h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        t.history.len()
    });
    h.answer_prompts(None);
    h.drive(|t, w, cx| t.pick_image(w, cx));
    h.check(|t| {
        t.route == page && t.play_model_is(&cur) && t.history.len() == hist && t.play_image.is_none()
    });
    let (_, other) = h.stage_play_image();
    let before = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other), w, cx);
        snap(t)
    });
    h.drive(|t, w, cx| t.pick_image(w, cx));
    h.check_eq(snap, before);

    h.answer_prompts(Some(vec![file.path().to_path_buf()]));
    let (cur, other) = h.stage_play_image();
    let page = Route::Model(other.clone());
    let (before, name) = h.drive(|t, w, cx| {
        t.navigate(page.clone(), w, cx);
        (snap(t), t.store.model(&other).unwrap().name.clone())
    });
    h.drive(|t, w, cx| {
        t.pick_image(w, cx);
        t.model_list_mut().retain(|m| m.id != other);
    });
    h.check(|t| snap(t) == before && t.route == page);
    assert_eq!(
        h.last_toast_pair(),
        ("The image was not opened".into(), format!("Model {name} is no longer available."))
    );

    let (run, of_run) = done_other(&mut h, &cur);
    h.drive(|t, w, cx| {
        t.model_list_mut().retain(|m| m.id != of_run);
        t.navigate(Route::Run(run.clone()), w, cx);
        t.pick_image(w, cx);
    });
    h.check(|t| snap(t) == before && t.route == Route::Run(run));
    assert_eq!(h.last_toast_pair().1, format!("Model {of_run} is no longer available."));

    let (newer, older) = (png("desktop-open-newer", "cells.png"), png("desktop-open-older", "older.png"));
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
        assert_eq!(name_of(t), Some("cells.png"));
        snap(t)
    });
    h.drive(|t, w, cx| t.open_play_file(older.path().to_path_buf(), first, w, cx));
    h.check(|t| snap(t) == shown && t.play_model_is(&current) && t.play_pred_seq == seq + 1);

    let seq2 = h.drive(|t, w, cx| {
        t.navigate(Route::Model(other.clone()), w, cx);
        t.play_pred_seq
    });
    h.pick_paths(vec![newer.path().to_path_buf()]);
    h.check(|t| {
        (t.play_pred_seq, pred_m(t), name_of(t)) == (seq2 + 1, Some(other.as_str()), Some("cells.png"))
    });
    h.check(|t| t.play_pred_for.as_ref().map(|(g, _)| *g) == Some(t.play_image_gen));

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
                        let inp =
                            PredictInput::File { name: "older.png".into(), bytes: Arc::new(Vec::new()) };
                        Ok(mk_play_img("older.png", inp, None))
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
            h.check(|t| name_of(t) == Some("cells.png"));
        } else if mode == 1 {
            h.check(|t| matches!(t.play_image.as_ref().map(|i| &i.input), Some(PredictInput::Dataset { image_id, .. }) if image_id == "img_03418"));
        }
        let shown = h.read(snap);
        if let Some(req) = picker {
            h.drive(|t, w, cx| t.open_play_file(older.path().to_path_buf(), req, w, cx));
        } else {
            release.send(()).unwrap();
            h.app.run_until_idle();
        }
        h.check(|t| snap(t) == shown && t.play_model_is(&current) && t.route == Route::Playground);
        h.check(|t| t.play_loading.is_none());
    }
}

#[test]
fn playground_overlays_copy_json_hover_shortcuts_and_failed_datasets_retry() {
    let mut h = AppHarness::open();
    let (_, other) = h.stage_play_image();
    let pred = h.act_frame(|t, cx| {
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
    h.act(|t, cx| {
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
    let v = json(&h.clipboard());
    assert_eq!(v["class_filter"].as_u64(), Some(1));
    assert_eq!(
        (v["detections"].as_array().unwrap().len(), v["detections"][0]["name"].as_str()),
        (1, Some("wbc"))
    );

    for (head, expect_iou) in [(Head::O2o, false), (Head::O2m, true)] {
        h.act(|t, cx| {
            let id = t.play_model.clone().unwrap();
            t.model_item_mut(&id).head = head;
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
        t.store.datasets = err_load("io_error", "dataset catalog unreadable");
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
    h.mutate_frame(|t| t.menu_open = Some("play-model"));
    h.key_down("=");
    h.check_eq(|t| t.play_zoom, 1.0);
    h.mutate_frame(|t| t.menu_open = None);

    let seq0 = h.drive_frame(|t, w, cx| {
        assert!(!t.play_a_e2e(), "expected NMS model so play-iou slider is mounted");
        t.play_iou = 0.30;
        t.focus_key("play-iou", w, cx);
        cx.notify();
        t.play_pred_seq
    });
    h.assert_mounted(&["play-iou"]);
    h.assert_focused("play-iou");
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
        h.assert_focused(&expected);
    }
    h.resize(1280., 800.);
    let (mx, my) = h.act_frame(|t, cx| {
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
            h.read(|t| t.insp().hover_box).map(|id| (id, y as f32))
        })
        .unwrap();
    h.hover(1120., iy0 + 32.);
    h.check(|t| t.insp().hover_box.is_some_and(|id| id != first_id));
}

#[test]
fn playground_compare_ab_shortcuts_lifecycle_freshness_drag_pan_and_exports() {
    let mut h = AppHarness::open_at(960., 620.);
    h.stage_play_image();
    h.set_play_compare(true);
    h.activate_settle("play-jump-results");
    h.assert_focused("play-compare-tab");
    h.check(|t| t.play_side_scroll.offset().y < px(0.));
    h.activate_settle("play-jump-setup");
    h.assert_focused("play-model");
    h.check_eq(|t| t.play_side_scroll.offset().y, px(0.));
    for (key, row, is_b) in [("play-inspect-b", "det-b-0", true), ("play-inspect-a", "det-0", false)] {
        h.activate_enter(key);
        h.settle();
        h.assert_focused(row);
        h.drive(|t, w, cx| {
            assert!(f32::from(t.play_side_scroll.offset().y) < 0.);
            assert_eq!(if is_b { t.play_active_b(w, cx) } else { t.play_active(w, cx) }, Some(0));
        });
    }

    let mut h = AppHarness::open();
    let (model_a, model_b) = h.stage_play_image();
    h.act_frame(|t, cx| t.set_play_compare(true, cx));
    h.assert_keys(&[
        "play-mode",
        "play-model-b",
        "play-swap-ab",
        "play-export-png",
        "play-export-json",
        "stage-canvas-b",
    ]);
    h.check(|t| {
        t.play_compare.enabled
            && t.play_b_ready()
            && t.play_compare.model_b.as_deref() != Some(model_a.as_str())
    });

    h.act(|t, cx| {
        t.pick_play_model_b(model_b.clone(), cx);
        assert!(t.play_model_is(&model_a) && t.play_compare.model_b.as_deref() == Some(model_b.as_str()));
        t.swap_play_models(cx);
        assert!(t.play_model_is(&model_b) && t.play_compare.model_b.as_deref() == Some(model_a.as_str()));
        assert!(t.play_ready() && t.play_b_ready());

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
        assert!(!t.play_compare.enabled && t.play_compare.model_b.is_none());
        assert!(matches!(t.play_compare.pred_b, Load::Idle));
    });

    h.stage_play("m_31aa", "ds_3b91", "img_03417");
    h.act(|t, cx| {
        assert!(t.play_ready());
        t.play_class = Some(0);
        t.set_play_compare(true, cx);
        assert_eq!(t.play_class, None);
    });
    h.act(|t, cx| {
        assert!(t.pred_a_is_fresh() && t.pred_b_is_fresh());
        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_compare(false, cx);
        t.play_iou = 0.45;
        if let Some(mb_id) = t.play_compare.model_b.clone() {
            t.model_item_mut(&mb_id).head = Head::O2m;
        }
        assert!(!t.pred_b_is_fresh());
        t.set_play_compare(true, cx);
        assert!(t.play_compare.pred_b_seq > seq0);
    });
    h.act(|t, cx| {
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

    h.mutate_frame(|t| (t.play_zoom, t.play_pan) = (2.0, (0.0, 0.0)));
    let (x0, cy, max_x) = h.act_frame(|t, cx| {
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
    assert!(json_file(&single_json).get("detections").is_some());

    h.set_play_compare(true);
    h.check(|t| t.play_b_ready());
    let (cmp_png, cmp_json) = (dir.path().join("compare-out.png"), dir.path().join("compare-out.json"));
    h.save_prompt(&cmp_png, |t, cx| t.export_play_png(cx));
    let cmp_img = image::open(&cmp_png).unwrap().to_rgba8();
    assert!(cmp_img.width() > w * 2 && cmp_img.height() > ht);
    h.save_prompt(&cmp_json, |t, cx| t.export_play_json(cx));
    let vc = json_file(&cmp_json);
    assert!(vc["mode"] == "compare" && vc["comparison"]["count_a"].is_number());
    assert!(vc["comparison"]["count_b"].is_number());
    assert!(vc["a"]["detections"].is_array() && vc["b"]["detections"].is_array());
}

#[test]
fn replacement_model_b_refreshes_compare_and_rejects_old_predictions() {
    let (api, mut h) = AppHarness::open_mock();
    h.nav(Route::Playground);
    h.act_settle(|t, cx| t.play_dataset_image("ds_3b91", "img_03417", cx));
    h.set_play_compare(true);
    let (id_a, id_b, seq_a0, renamed_classes) = h.read(|t| {
        assert!(t.play_ready() && t.play_b_ready() && t.pred_a_is_fresh() && t.pred_b_is_fresh());
        let id_a = t.play_model.clone().unwrap();
        let id_b = t.play_compare.model_b.clone().unwrap();
        assert_ne!(id_a, id_b);
        let n = t.store.model(&id_b).unwrap().classes.len().max(1);
        let renamed: Vec<String> = (0..n).map(|i| format!("replaced_cls_{i}")).collect();
        (id_a, id_b, t.play_pred_seq, renamed)
    });

    let old_b = h.hold_step(&api, "predict", |t, _, cx| t.run_predict_b(cx));
    let replacement = Arc::new(crate::api::mock::MockBackend::new(4200, true).with_model_mut(&id_b, |m| {
        m.bytes += 1;
        m.run_id = Some("run_replaced_b".into());
        m.classes = renamed_classes.clone();
    }));
    h.step_cx(1, |t, cx| {
        t.store.api = replacement;
        t.refresh_lists(cx);
    });
    h.step_read(1, |t| {
        assert_eq!(t.play_model.as_deref(), Some(id_a.as_str()));
        assert_eq!(t.play_pred_seq, seq_a0);
        assert_eq!(t.play_compare.model_b_run.as_deref(), Some("run_replaced_b"));
        assert!(t.pred_b_is_fresh() && !t.play_compare.pred_b_pending);
        let boxes = &t.play_compare.pred_b.ready().unwrap().boxes;
        assert!(!boxes.is_empty() && boxes.iter().all(|b| b.name.starts_with("replaced_cls_")));
    });
    h.release_settle(old_b);
    h.read(|t| {
        let boxes = &t.play_compare.pred_b.ready().unwrap().boxes;
        assert!(!boxes.is_empty() && boxes.iter().all(|b| b.name.starts_with("replaced_cls_")));
    });

    // Replacing Model B while Compare is off still updates model_b_run and clears stale pred_b.
    h.set_play_compare(false);
    let replacement2 = Arc::new(crate::api::mock::MockBackend::new(4200, true).with_model_mut(&id_b, |m| {
        m.bytes += 2;
        m.run_id = Some("run_replaced_b2".into());
    }));
    h.mutate(|t| t.store.api = replacement2);
    h.refresh_lists();
    h.settle();
    h.read(|t| {
        assert_eq!(t.play_compare.model_b_run.as_deref(), Some("run_replaced_b2"));
        assert!(matches!(t.play_compare.pred_b, Load::Idle) && !t.play_compare.pred_b_pending);
    });
}

#[test]
fn replacement_checkpoint_remaps_or_clears_play_class_on_class_list_change() {
    let mut h = AppHarness::open();
    h.nav(Route::Playground);
    h.act_settle(|t, cx| t.play_dataset_image("ds_3b91", "img_03417", cx));
    let (id, classes) = h.read(|t| {
        let id = t.play_model.clone().unwrap();
        let classes = t.store.model(&id).unwrap().classes.clone();
        assert!(classes.len() >= 2);
        (id, classes)
    });
    let chosen_name = classes[1].clone();
    let mut reordered = classes.clone();
    reordered.rotate_left(1);
    let expected_idx = reordered.iter().position(|c| c == &chosen_name).unwrap() as u32;
    assert_ne!(expected_idx, 1);

    h.mutate(|t| {
        t.play_class = Some(1);
        t.store.api = Arc::new(
            crate::api::mock::MockBackend::new(4200, true)
                .with_model_mut(&id, |m| m.classes = reordered.clone()),
        );
    });
    h.refresh_lists();
    h.settle();
    h.check(|t| t.play_class == Some(expected_idx));

    let shrunk = vec![classes[0].clone()];
    assert!(!shrunk.contains(&chosen_name));
    h.mutate(|t| {
        t.store.api = Arc::new(
            crate::api::mock::MockBackend::new(4200, true)
                .with_model_mut(&id, |m| m.classes = shrunk.clone()),
        );
    });
    h.refresh_lists();
    h.settle();
    h.check(|t| t.play_class.is_none());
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
    let replacement =
        Arc::new(crate::api::mock::MockBackend::new(4200, true).with_model_metrics(id, metrics));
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
    h.mutate(|t| {
        t.store.api =
            Arc::new(crate::api::mock::MockBackend::new(4200, true).with_model_metrics(id, metrics));
    });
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
        t.store.api =
            Arc::new(crate::api::mock::MockBackend::new(4200, true).with_model_metrics(id, metrics));
    });
    h.refresh_lists();
    h.settle();
    h.check(|t| t.play_conf == 0.464 && t.play_thresholds.per_class.len() == 3);
}

//! Core app flows over frozen demo data: New Run & Synth forms, deletes & cleanup,
//! concurrent delete reconciliation, toasts, inspector focus recovery, and close confirmation.

use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::time::Duration;

use folo_ui::{point, px};

use super::test_helpers::{AppHarness, down_err, err_load, mk_box, mk_sample, sec};
use super::{
    DeleteTarget, FoloApp, LogFilter, NewRunForm, PaletteTarget, Route, RunFilter, SampleView, ServerMode,
};
use crate::api::{
    Backend, BenchSource, ImageInfo, IssueCounts, Loss, RunExt, RunMetrics, RunSamples, RunStatus, Step,
    Subscription,
};
use crate::bench::{SourceChoice, SourceId};
use crate::input::TextInput;
use crate::store::{ImgKind, Load, RunData};

#[test]
fn new_run_form_suggestions_gpu_empty_server_submit_and_synth_enter() {
    let rname = |h: &mut AppHarness| {
        h.act(|t, cx| t.new_run.as_ref().map(|f| t.text_of(&f.name, cx))).unwrap_or_default()
    };
    let type_nr = |h: &mut AppHarness, which: fn(&NewRunForm) -> folo_ui::Entity<TextInput>, s: &str| {
        h.set_input(|t| which(t.nr()), s)
    };
    let dev_right = |h: &mut AppHarness, from| {
        h.mutate_frame(|t| t.nr_mut().device = from);
        h.focus("nr-device");
        h.press("right");
        h.read(|t| t.nr().device)
    };

    let mut h = AppHarness::open();
    h.open_new_run(None);
    let first = rname(&mut h);
    assert!(first.contains("-s-"), "{first}");
    h.act(|t, cx| {
        t.nr_mut().arch = 0;
        t.resuggest_run_name(cx);
    });
    assert_eq!(rname(&mut h), first.replace("-s-", "-n-"));
    h.act(|t, cx| {
        t.nr_mut().dataset = t.ds_list()[1].id.clone();
        t.resuggest_run_name(cx);
    });
    let other = rname(&mut h);
    assert!(other != first.replace("-s-", "-n-") && other.contains("-n-"));
    type_nr(&mut h, |f| f.name.clone(), "my run");
    h.act(|t, cx| {
        t.nr_mut().arch = 3;
        t.resuggest_run_name(cx);
    });
    assert_eq!(rname(&mut h), "my run");

    let mut h = AppHarness::open();
    h.open_new_run(None);
    let cm = |h: &mut AppHarness| {
        h.act(|t, cx| {
            let f = t.nr();
            (f.close_mosaic as u32, f.close_invalid, t.text_of(&f.close_input, cx))
        })
    };
    assert_eq!(cm(&mut h), (10, false, "10".into()));
    for (ep, want) in [("3", (1, false, "1")), ("50", (10, false, "10"))] {
        type_nr(&mut h, |f| f.epochs_input.clone(), ep);
        assert_eq!(cm(&mut h), (want.0, want.1, want.2.into()));
    }
    type_nr(&mut h, |f| f.close_input.clone(), "20");
    type_nr(&mut h, |f| f.epochs_input.clone(), "15");
    assert_eq!(cm(&mut h), (20, true, "20".into()));

    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        (t.nr_mut().arch, t.nr_mut().imgsz) = (0, 0);
        let ep = t.nr().epochs_input.clone();
        t.set_text(&ep, "30", cx);
        t.submit_new_run(w, cx);
    });
    h.check(|t| t.new_run.is_none());
    h.open_new_run(None);
    assert!(rname(&mut h).contains("-n-"));
    h.act(|t, cx| {
        let f = t.nr();
        assert_eq!((f.arch, f.imgsz, f.epochs as u32, f.close_mosaic as u32), (0, 0, 30, 10));
        assert_eq!(t.text_of(&f.epochs_input, cx), "30");
    });

    let long = "r".repeat(super::forms::MAX_RUN_NAME);
    h.drive(|t, w, cx| {
        let mut cfg = t.run_list()[0].config.clone();
        cfg.name = long.clone();
        t.open_new_run_from(&cfg, None, w, cx);
    });
    let fitted = rname(&mut h);
    assert!(fitted.chars().count() <= 64 && fitted.ends_with("-2"));
    type_nr(&mut h, |f| f.name.clone(), &format!("{long}x"));
    let api = h.drive(|t, w, cx| {
        t.submit_new_run(w, cx);
        t.store.api.clone()
    });
    let runs_n = api.runs().unwrap().len();
    h.read(|t| {
        assert!(!t.nr().submitting);
        assert_eq!(
            t.nr().error.as_ref().map(|e| e.message.as_str()),
            Some("At most 64 characters (this one has 65).")
        );
    });
    assert_eq!(api.runs().unwrap().len(), runs_n);

    let mut h = AppHarness::open();
    h.open_new_run(None);
    assert!(h.read(|t| t.nr_no_gpu()).is_none() && dev_right(&mut h, 0) == 1);
    h.act(|t, _| {
        let (kept, last) =
            (std::mem::replace(&mut t.store.system, Load::Loading), t.store.last_gpu_count.take());
        assert_eq!(t.nr_no_gpu(), None);
        (t.store.system, t.store.last_gpu_count) = (kept, last);
    });
    h.mutate(|t| {
        if let Load::Ready(s) = &mut t.store.system {
            s.gpus.clear();
        }
        assert!(t.nr_no_gpu().is_some_and(|w| w.contains("no GPU")));
    });
    assert_eq!(dev_right(&mut h, 0), 2);
    h.mutate(|t| {
        (t.store.last_gpu_count, t.store.system) = (Some(0), Load::Loading);
        assert!(t.nr_no_gpu().is_some());
    });
    assert_eq!(dev_right(&mut h, 0), 2);
    h.drive_frame(|t, w, cx| {
        t.nr_mut().device = 1;
        assert!(t.nr_device_gone(cx).is_some_and(|w| w.contains("pick Auto or CPU")));
        t.submit_new_run(w, cx);
        assert!(!t.nr().submitting);
        t.nr_mut().device = 2;
        assert_eq!(t.nr_device_gone(cx), None);
    });
    h.check(|t| t.new_run.is_some());

    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.store.datasets = Load::Loading;
        t.open_new_run(None, w, cx);
        assert!(t.new_run.is_none() && t.toasts.is_empty());
        t.store.datasets = Load::Ready(Vec::new());
        t.open_new_run(None, w, cx);
        t.open_new_run(None, w, cx);
    });
    h.read(|t| {
        let shown: Vec<_> = t.toasts.iter().filter(|x| &*x.title == "Add a dataset first").collect();
        assert!(t.new_run.is_none() && shown.len() == 1);
        assert!(shown[0].action.as_ref().is_some_and(|(l, _)| &**l == "Add dataset"));
    });
    h.mutate_frame(|t| {
        t.toasts.clear();
        t.open_new_run_pending = true;
    });
    h.check(|t| !t.open_new_run_pending && t.new_run.is_none() && t.has_toast("Add a dataset first"));

    let mut h = AppHarness::open_empty();
    let start = h.act_frame(|t, _| {
        assert!(t.ds_list().is_empty());
        t.open_new_run_pending = true;
        t.route.clone()
    });
    h.frame();
    h.check(|t| !t.open_new_run_pending && t.new_run.is_none() && t.route == start);
    h.check(|t| t.toast_count("Add a dataset first") == 1);

    let mut h = AppHarness::open_empty();
    h.drive(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.open_new_run(None, w, cx);
        t.open_new_run(None, w, cx);
    });
    let add = h.read(|t| {
        assert!(
            t.new_run.is_none() && t.route == Route::Playground && t.toast_count("Add a dataset first") == 1
        );
        let (lbl, add) =
            t.toasts.iter().find(|x| &*x.title == "Add a dataset first").unwrap().action.clone().unwrap();
        assert_eq!(lbl.as_ref(), "Add dataset");
        add
    });
    h.drive(|t, w, cx| add(t, w, cx));
    h.check(|t| t.route == Route::Datasets && t.has_toast("Registering folders needs folo serve"));

    h.drive_frame(|t, w, cx| {
        t.server_mode = ServerMode::Local;
        t.open_synth(w, cx);
        assert!(t.synth.as_ref().is_some_and(|f| !f.submitting));
    });
    h.press("enter");
    h.check_eq(|t| t.synth.as_ref().unwrap().sent_name.clone(), "shapes".into());

    let mut h = AppHarness::settled();
    let first = h.drive_settle(|t, w, cx| {
        let id = t.run_list()[0].id.clone();
        t.navigate(Route::Run(id.clone()), w, cx);
        (t.log_filter, t.sample_epoch, t.run_x_fit) = (LogFilter::Error, Some(1), Some(true));
        t.set_text(&t.log_search, "OOM", cx);
        t.page_scroll.set_offset(point(px(0.), px(-200.)));
        id
    });
    h.open_new_run(None);
    h.submit_new_run();
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none() && matches!(&t.route, Route::Run(id) if id != &first));
        assert_eq!((t.log_filter, t.sample_epoch, t.run_x_fit), (LogFilter::All, None, None));
        assert!(
            t.text_of(&t.log_search, cx).is_empty() && t.page_scroll_y() == 0. && t.root_focus.is_focused(w)
        );
    });
}

#[test]
fn deletes_cleanup_concurrent_forms_and_palette_survival() {
    let form_ds = |t: &FoloApp| {
        let sources = t.bench_sources();
        let picked = t.bench.new_bench.as_ref().and_then(|f| f.source.as_ref());
        let bench = t.source_choice(&sources, picked).index().map(|i| sources[i].name().to_string());
        (t.nr_dataset().map(|d| d.name.clone()), bench)
    };

    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.navigate(Route::Run("run_52e8".into()), w, cx));
    h.delete_run("run_52e8");
    h.frame();
    h.check(|t| t.confirm_delete.is_none() && !t.has_run("run_52e8") && t.route == Route::Runs);
    h.check(|t| {
        t.model_for_run("run_52e8").is_none() && t.toasts.iter().any(|x| x.title.starts_with("Deleted"))
    });
    h.delete_run("run_a19f");
    h.check(|t| t.has_run("run_a19f") && t.toasts.iter().any(|x| x.title.starts_with("Couldn't delete")));
    h.drive(|t, w, cx| t.navigate(Route::Dataset("ds_3b91".into()), w, cx));
    h.delete_dataset("ds_3b91");
    h.frame();
    h.check(|t| !t.has_ds("ds_3b91") && t.route == Route::Datasets);

    let mut h = AppHarness::open();
    let (id, name) = h.drive(|t, w, cx| {
        let ds = t.ds_list()[0].clone();
        let out = (ds.id.clone(), ds.name.clone());
        t.dataset_added(ds, "Added", cx);
        t.navigate(Route::Dataset(out.0.clone()), w, cx);
        out
    });
    h.delete_dataset(&id);
    h.frame();
    h.drive_frame(|t, w, cx| {
        assert_eq!(t.route, Route::Datasets);
        (t.toasts.iter().find_map(|x| x.action.clone()).unwrap().1)(t, w, cx);
    });
    h.drive(|t, w, cx| {
        assert!(t.route == Route::Datasets && t.has_toast(&format!("{name} was removed")));
        t.back(w, cx);
        assert_ne!(t.route, Route::Dataset(id));
    });

    let mut h = AppHarness::open();
    let id = h.act(|t, _| {
        let runs = t.run_list().to_vec();
        let id = t
            .ds_list()
            .iter()
            .find(|d| !runs.iter().any(|r| r.config.dataset_id == d.id && r.status.is_active()))
            .unwrap()
            .id
            .clone();
        assert!(runs.iter().any(|r| r.status.is_active()) && !t.dataset_files_deletable(&id));
        t.store.data_dir = Some("D:/srv/folo".into());
        t.ds_item_mut(&id).path = r"D:\srv\folo\datasets\shapes".into();
        assert!(!t.dataset_files_deletable(&id));
        t.run_list_mut()
            .iter_mut()
            .filter(|r| r.status.is_active())
            .for_each(|r| r.status = RunStatus::Stopped);
        assert!(t.dataset_files_deletable(&id));
        id
    });
    h.drive(|t, w, cx| {
        t.ask_delete(DeleteTarget::Dataset(id.clone()), w, cx);
        assert!(!t.delete_files);
        t.delete_files = true;
        t.delete_confirmed(cx);
    });
    h.check(|t| t.toasts.last().unwrap().title.starts_with("Couldn't remove") && t.has_ds(&id));
    h.delete_dataset(&id);
    h.read(|t| {
        let toast = t.toasts.last().unwrap();
        assert!(toast.title.as_ref() == "Dataset removed" && !t.has_ds(&id));
        assert!(
            toast
                .body
                .as_deref()
                .is_some_and(|b| b.ends_with("is no longer registered. Files on disk were not touched."))
        );
    });

    let mut h = AppHarness::settled();
    let (rid, cancel, before) = h.act(|t, _| {
        let id = t.run_list()[0].id.clone();
        let (_tx, rx) = channel();
        let (sub, cancel) = Subscription::new(rx);
        t.subscriptions.insert(id.clone(), sub);
        t.stream_lost.insert(id.clone());
        (id.clone(), cancel, t.sub_attempt.get(&id).copied().unwrap_or(0))
    });
    h.act_settle(|t, cx| t.remove_queued(rid.clone(), cx));
    h.check(|t| !t.subscriptions.contains_key(&rid) && !t.stream_lost.contains(&rid));
    h.check(|t| t.sub_attempt.get(&rid).copied().unwrap_or(0) > before);
    assert!(cancel.load(Ordering::Relaxed));
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));
    h.drive_settle(|t, w, cx| {
        t.store.issues.insert(ds.clone(), Load::Ready(IssueCounts::default()));
        t.open_inspector(ds.clone(), 0, w, cx);
        let img = t.filtered_image(&ds, 0).unwrap().id.clone();
        let _ = t.image(&ds, &img, ImgKind::Thumb, cx);
    });
    h.act_settle(|t, cx| {
        t.confirm_delete = Some(DeleteTarget::Dataset(ds.clone()));
        t.delete_confirmed(cx);
    });
    h.act(|t, _| {
        assert!(!t.store.issues.contains_key(&ds) && !t.ds_reads.contains_key(&ds) && t.inspector.is_none());
        assert!(t.store.images_px.forget_dataset(&ds).is_empty());
    });

    let mut h = AppHarness::open();
    let ds: Vec<_> = h.read(|t| t.ds_list().iter().map(|d| (d.id.clone(), d.name.clone())).collect());
    let (a, b, c) = (&ds[0], &ds[1], &ds[2]);
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.open_new_bench(w, cx);
    });
    h.update(|t, w, cx| {
        t.ask_delete(DeleteTarget::Dataset(a.0.clone()), w, cx);
        t.delete_confirmed(cx);
        (t.menu_open, t.menu_hl) = (Some("nr-dataset"), 1);
        t.nr_mut().dataset = b.0.clone();
        t.resuggest_run_name(cx);
        t.pick_bench_source(Some(SourceId::Dataset(b.0.clone())), None, cx);
    });
    h.app.run_until_idle();
    h.act(|t, cx| {
        assert!(
            !t.has_ds(&a.0) && t.menu_open.is_none() && form_ds(t) == (Some(b.1.clone()), Some(b.1.clone()))
        );
        assert!(t.form_config(cx).map(|cfg| cfg.dataset_id) == Some(b.0.clone()));
        assert!(t.text_of(&t.nr().name, cx).starts_with(&b.1));
    });
    h.delete_dataset(&b.0);
    h.drive(|t, w, cx| {
        assert!(t.nr_dataset_gone() && form_ds(t) == (None, None) && t.form_config(cx).is_none());
        let src = t.bench.new_bench.as_ref().and_then(|f| f.source.as_ref());
        assert_eq!(t.source_choice(&t.bench_sources(), src), SourceChoice::Deleted);
        t.submit_new_run(w, cx);
        t.submit_new_bench(cx);
    });
    h.read(|t| {
        assert!(!t.nr().submitting);
        let msg = t.bench.new_bench.as_ref().and_then(|f| f.error.as_ref()).map(|e| e.message.as_str());
        assert_eq!(msg, Some("That source was deleted: pick another"));
    });
    let name = h.drive(|t, w, cx| {
        t.nr_mut().dataset = c.0.clone();
        t.resuggest_run_name(cx);
        t.pick_bench_source(Some(SourceId::Dataset(c.0.clone())), None, cx);
        assert_eq!(form_ds(t), (Some(c.1.clone()), Some(c.1.clone())));
        let name = t.text_of(&t.nr().name, cx);
        t.submit_new_run(w, cx);
        t.submit_new_bench(cx);
        name
    });
    let api = h.read(|t| {
        assert!(t.new_run.is_none() && t.bench.new_bench.is_none());
        t.store.api.clone()
    });
    assert_eq!(api.runs().unwrap().into_iter().find(|r| r.name == name).unwrap().config.dataset_id, c.0);
    let bsrc = api.benches().unwrap().into_iter().find(|x| x.name.starts_with(&c.1)).unwrap().source;
    assert!(matches!(bsrc, BenchSource::Dataset { dataset_id, .. } if dataset_id == c.0));

    let mut h = AppHarness::open();
    h.open_palette();
    let row = h.act_frame(|t, _| {
        let name = t.run_of("run_52e8").name.clone();
        let p = t.pal_mut();
        let at = p.shown.iter().position(|r| r.group == "Runs" && r.title == name).unwrap();
        p.selected = at + 1;
        p.shown[at + 1].clone()
    });
    assert_eq!(row.group, "Runs");
    h.act_frame(|t, cx| {
        t.confirm_delete = Some(DeleteTarget::Run("run_52e8".into()));
        t.delete_confirmed(cx);
    });
    h.check(|t| {
        !t.pal()
            .shown
            .iter()
            .any(|r| matches!(&r.target, PaletteTarget::Route(Route::Run(id)) if id == "run_52e8"))
            && t.pal().shown.get(t.pal().selected) == Some(&row)
    });
}

#[test]
fn runs_filter_recovery_toasts_non_finite_ips_inspector_focus_and_close_confirm() {
    let ensure_3 = |imgs: &mut [ImageInfo]| {
        let b = imgs[0].boxes.first().copied().unwrap_or(mk_box(0, 10., 10., 50., 50.));
        while imgs[0].boxes.len() < 3 {
            imgs[0].boxes.push(b);
        }
    };
    let mut h = AppHarness::open();
    let run_id = h.first_run();
    h.drive(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        t.run_filter = RunFilter::Active;
        t.navigate(Route::Run(run_id), w, cx);
        t.navigate(Route::Runs, w, cx);
        assert_eq!(t.run_filter, RunFilter::Active);
        t.navigate(Route::Overview, w, cx);
        t.navigate(Route::Runs, w, cx);
        assert_eq!(t.run_filter, RunFilter::All);
    });

    let down = down_err();
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.nr_mut().error = Some(down.clone());
        t.nr_estimate = Some(("key".into(), Load::Failed(down.clone())));
        (t.store.health, t.store.system) = (Load::Failed(down), Load::Idle);
        t.ensure_core(cx);
    });
    h.check(|t| !t.store.unreachable() && t.nr().error.is_none() && t.nr_estimate.is_none());

    h.act(|t, cx| {
        t.play_model = Some("m_44c0".into());
        t.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    h.check(|t| t.play_ready());
    let pred_flags = h.upd_cx(|t, cx| {
        t.set_play_target(Some(crate::local::Target::Cpu), cx);
        (t.play_ready(), t.play_pred_dim, t.play_pred_pending)
    });
    assert_eq!(pred_flags, (true, true, true));
    h.app.run_until_idle();
    h.check(|t| !t.play_pred_dim && !t.play_pred_pending);

    let qid = h.read(|t| t.run_list().iter().find(|r| r.never_started()).unwrap().id.clone());
    h.act(|t, cx| t.remove_queued(qid.clone(), cx));
    let api = h.read(|t| {
        assert!(!t.has_run(&qid));
        t.store.api.clone()
    });
    assert!(api.runs().unwrap().iter().all(|r| r.id != qid));

    let done_id = h.act(|t, cx| {
        let r = t
            .run_list_mut()
            .iter_mut()
            .find(|r| r.status == RunStatus::Completed && r.model_id.is_some())
            .unwrap();
        (r.model_id, r.finished) = (None, None);
        let id = r.id.clone();
        t.run_ended(&id, RunStatus::Completed, cx);
        id
    });
    h.read(|t| {
        let r = t.run_of(&done_id);
        assert!(
            r.model_id.is_some()
                && r.finished.is_some()
                && t.toasts.iter().any(|x| x.title.ends_with("finished"))
        );
    });

    let mut h = AppHarness::open();
    let held = h.act(|t, cx| {
        t.frozen = false;
        t.toast(crate::ui::Tone::Info, "plain", None, cx);
        t.toast(crate::ui::Tone::Info, "hovered", None, cx);
        t.frozen = true;
        let id = t.toasts.last().unwrap().id;
        t.toast_hover = Some(id);
        id
    });
    let ttl = super::overlay_state::toast_ttl(false);
    h.advance(ttl - Duration::from_millis(1));
    h.assert_toasts(&["plain", "hovered"]);
    h.advance(Duration::from_millis(1));
    h.assert_toasts(&["hovered"]);
    h.advance(sec(10));
    h.assert_toasts(&["hovered"]);
    h.act(|t, _| {
        assert_eq!(t.toast_hover, Some(held));
        t.toast_hover = None;
    });
    h.advance(Duration::from_millis(800));
    h.assert_toasts(&[]);

    let mk = |step, imgs_per_s| Step {
        epoch: 1,
        step,
        lr: 0.01,
        loss: Loss { box_: 1.0, cls: 0.8, dfl: 0.5, total: 2.3 },
        imgs_per_s,
        eta_s: 12.0,
        steps_per_epoch: 10,
        epochs: 5,
    };
    let steps = vec![mk(1, 100.), mk(2, f32::NAN), mk(3, f32::INFINITY), mk(4, 140.)];
    assert_eq!(RunData::new(RunMetrics { steps, epochs: vec![] }, 10).recent_ips(10), vec![100., 140.]);
    let mut h = AppHarness::settled();
    let live = h.act_settle(|t, _| {
        let id = t.store.live_run().unwrap().id.clone();
        if let Some(Load::Ready(d)) = t.store.run_data.get_mut(&id) {
            let next = d.metrics.steps.last().map_or(1, |s| s.step + 1);
            d.push_step(mk(next, f32::NAN));
        }
        id
    });
    h.nav(Route::Run(live));

    let (api, mut h) = AppHarness::open_mock();
    let (id, run) = h.read(|t| {
        let r = t.run_list().iter().find(|r| t.has_ds(&r.config.dataset_id)).unwrap();
        (r.config.dataset_id.clone(), r.clone())
    });
    api.delete_dataset(&id, false).unwrap();
    h.refresh_lists();
    h.check(|t| !t.has_ds(&id) && t.store.run_dataset_name(&run).contains("removed"));
    api.restore(&id);
    h.refresh_lists();
    h.check(|t| t.has_ds(&id) && !t.store.run_dataset_name(&run).contains("removed"));
    h.delete_dataset(&id);
    api.restore(&id);
    h.act_frame(|t, cx| t.refresh_lists(cx));
    h.drive_frame(|t, w, cx| {
        assert!(t.has_ds(&id));
        t.navigate(Route::Dataset(id.clone()), w, cx);
    });
    h.assert_route(Route::Dataset(id));

    let mut h = AppHarness::open();
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));
    h.drive(|t, w, cx| {
        let first = t.filtered_image(&ds, 0).unwrap().id.clone();
        w.focus(&t.fh(format!("tile-{first}"), cx));
        t.open_inspector(ds.clone(), 0, w, cx);
        for _ in 0..23 {
            t.step_inspector(1, cx);
        }
        let shown = t.filtered_image(&ds, 23).unwrap().id.clone();
        t.close_inspector(w, cx);
        assert!(t.fh(format!("tile-{shown}"), cx).is_focused(w));
    });

    let (img0, img1) = h.drive_settle(|t, w, cx| {
        let imgs = t.imgs_mut(&ds);
        assert!(imgs.len() >= 2);
        ensure_3(imgs);
        imgs[1].boxes.clear();
        let ids = (imgs[0].id.clone(), imgs[1].id.clone());
        t.open_inspector(ds.clone(), 0, w, cx);
        ids
    });
    h.focus("insp-box-2");
    h.settle();
    h.press_settle("right");
    h.drive(|t, w, _| assert!(t.insp().index == 1 && t.inspector_focus.is_focused(w)));
    h.press("b");
    h.check(|t| !t.insp().boxes);
    h.act_settle(|t, cx| t.step_inspector(-1, cx));
    h.act_settle(|t, cx| {
        assert_eq!(t.insp().index, 0);
        t.step_inspector(1, cx);
        let imgs = t.imgs_mut(&ds);
        let mut extra = imgs[0].clone();
        (extra.id, extra.file) = ("img_appended_page".into(), "appended.jpg".into());
        imgs.push(extra);
    });
    assert_eq!(h.read(|t| t.insp_id(&ds).unwrap().to_string()), img1, "must not snap back to {img0}");
    h.close_inspector();

    let rid = h.first_run();
    let img0 = h.drive_settle(|t, w, cx| {
        ensure_3(t.imgs_mut(&ds));
        let id0 = t.imgs(&ds)[0].id.clone();
        let samples =
            vec![mk_sample(&ds, &id0, vec![], vec![]), mk_sample(&ds, "img_unloaded_page_2", vec![], vec![])];
        t.store.samples.insert(rid.clone(), Load::Ready(RunSamples { epoch: 1, samples }));
        t.images_more.insert(ds.clone(), 999);
        t.open_inspector(ds.clone(), 0, w, cx);
        t.insp_mut().sample = Some((rid.clone(), SampleView::Both));
        id0
    });
    h.focus("insp-box-2");
    h.settle();
    h.press_settle("right");
    h.drive(|t, w, _| {
        assert!(t.insp().want.as_deref() == Some("img_unloaded_page_2") && t.inspector_focus.is_focused(w))
    });
    h.press_settle("left");
    h.assert_insp(&ds, &img0);
    h.close_inspector();

    h.nav(Route::Dataset("ds_nope".into()));
    h.assert_keys(&["ds-missing-all"]);
    assert!(h.keys_with("ds-detail-retry").is_empty());
    h.act(|t, cx| {
        t.store.dataset.insert(ds.clone(), err_load("dataset_not_found", "gone"));
        t.ensure_dataset(&ds, cx);
    });
    h.check(|t| t.ds_ready(&ds));
    h.act(|t, cx| {
        t.store.dataset.insert("ds_nope".into(), err_load("dataset_not_found", "gone"));
        t.ensure_dataset("ds_nope", cx);
        assert!(t.store.dataset.get("ds_nope").is_some_and(|l| l.error().is_some()));
    });

    assert!(h.drive(|t, w, cx| t.should_close_with(Some(Vec::new()), w, cx)));
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.ask_stop("run_a19f".into(), w, cx);
    });
    assert!(!h.drive(|t, w, cx| t.should_close_with(Some(vec!["shapes-hard-m".into()]), w, cx)));
    h.drive_frame(|t, w, cx| {
        assert_eq!(t.confirm_close.as_deref(), Some(&["shapes-hard-m".to_string()][..]));
        assert!(t.confirm_stop.is_none() && t.new_run.is_none() && t.new_run_draft.is_some());
        assert!(t.modal_open() && !t.should_close(w, cx));
        t.dismiss(w, cx);
        assert!(t.confirm_close.is_none());
        t.open_new_run_pending = true;
        assert!(!t.should_close_with(Some(vec!["shapes-hard-m".into()]), w, cx));
    });
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none() && t.open_new_run_pending);
        t.dismiss(w, cx);
        assert!(!t.should_close_with(None, w, cx) && t.confirm_close == Some(Vec::new()));
    });
}

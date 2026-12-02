//! Core app flows over frozen demo data: New Run & Synth forms, deletes & cleanup,
//! concurrent delete reconciliation, toasts, inspector focus recovery, and close confirmation.

use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::time::Duration;

use folo_ui::{point, px};

use super::test_helpers::{AppHarness, down_err, is_ready, mk_box, mk_sample, sec};
pub(crate) use super::test_helpers::{drive, open, open_with};
use super::{DeleteTarget, FoloApp, LogFilter, NewRunForm, Route, RunFilter, SampleView, ServerMode};
use crate::api::{
    ApiError, Backend, BenchSource, ImageInfo, IssueCounts, Loss, RunExt, RunMetrics, RunSamples, RunStatus,
    Step, Subscription,
};
use crate::bench::{SourceChoice, SourceId};
use crate::input::TextInput;
use crate::store::{ImgKind, Load, RunData};

fn run_name(h: &mut AppHarness) -> String {
    h.drive(|t, _, cx| t.new_run.as_ref().map(|f| t.text_of(&f.name, cx))).unwrap_or_default()
}
fn type_nr(h: &mut AppHarness, which: fn(&NewRunForm) -> folo_ui::Entity<TextInput>, text: &str) {
    h.set_input(|t| which(t.new_run.as_ref().unwrap()), text);
}
fn device_after_right(h: &mut AppHarness, from: usize) -> usize {
    h.notify_frame(|t, _| t.new_run.as_mut().unwrap().device = from);
    h.focus("nr-device");
    h.press("right");
    h.read(|t| t.new_run.as_ref().unwrap().device)
}
fn form_datasets(t: &FoloApp) -> (Option<String>, Option<String>) {
    let sources = t.bench_sources();
    let picked = t.bench.new_bench.as_ref().and_then(|f| f.source.as_ref());
    let bench = t.source_choice(&sources, picked).index().map(|i| sources[i].name().to_string());
    (t.nr_dataset().map(|d| d.name.clone()), bench)
}
fn ensure_3_boxes(imgs: &mut [ImageInfo]) {
    let b = imgs[0].boxes.first().copied().unwrap_or(mk_box(0, 10., 10., 50., 50.));
    while imgs[0].boxes.len() < 3 {
        imgs[0].boxes.push(b);
    }
}
fn count_toasts(t: &FoloApp, title: &str) -> usize {
    t.toasts.iter().filter(|x| x.title.as_ref() == title).count()
}

#[test]
fn new_run_form_suggestions_gpu_empty_server_submit_and_synth_enter() {
    let mut h = AppHarness::open();
    h.open_new_run(None);
    let first = run_name(&mut h);
    assert!(first.contains("-s-"), "{first}");
    h.drive(|t, _, cx| {
        t.new_run.as_mut().unwrap().arch = 0;
        t.resuggest_run_name(cx);
    });
    assert_eq!(run_name(&mut h), first.replace("-s-", "-n-"));
    h.drive(|t, _, cx| {
        t.new_run.as_mut().unwrap().dataset = t.ds_list()[1].id.clone();
        t.resuggest_run_name(cx);
    });
    let other = run_name(&mut h);
    assert!(other != first.replace("-s-", "-n-") && other.contains("-n-"));
    type_nr(&mut h, |f| f.name.clone(), "my run");
    h.drive(|t, _, cx| {
        t.new_run.as_mut().unwrap().arch = 3;
        t.resuggest_run_name(cx);
    });
    assert_eq!(run_name(&mut h), "my run");

    let mut h = AppHarness::open();
    h.open_new_run(None);
    let cm = |h: &mut AppHarness| {
        h.drive(|t, _, cx| {
            let f = t.new_run.as_ref().unwrap();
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

    // Remembered choices across submit & reopen, plus MAX_RUN_NAME guard.
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        let f = t.new_run.as_mut().unwrap();
        (f.arch, f.imgsz) = (0, 0);
        let ep = f.epochs_input.clone();
        t.set_text(&ep, "30", cx);
        t.submit_new_run(w, cx);
    });
    h.check(|t| t.new_run.is_none());
    h.open_new_run(None);
    assert!(run_name(&mut h).contains("-n-"));
    h.drive(|t, _, cx| {
        let f = t.new_run.as_ref().unwrap();
        assert_eq!((f.arch, f.imgsz, f.epochs as u32, f.close_mosaic as u32), (0, 0, 30, 10));
        assert_eq!(t.text_of(&f.epochs_input, cx), "30");
    });

    let long = "r".repeat(super::forms::MAX_RUN_NAME);
    h.drive(|t, w, cx| {
        let mut cfg = t.run_list()[0].config.clone();
        cfg.name = long.clone();
        t.open_new_run_from(&cfg, None, w, cx);
    });
    let fitted = run_name(&mut h);
    assert!(fitted.chars().count() <= 64 && fitted.ends_with("-2"));
    type_nr(&mut h, |f| f.name.clone(), &format!("{long}x"));
    let api = h.drive(|t, w, cx| {
        t.submit_new_run(w, cx);
        t.store.api.clone()
    });
    let runs_n = api.runs().unwrap().len();
    h.read(|t| {
        let f = t.new_run.as_ref().unwrap();
        assert!(!f.submitting);
        assert_eq!(
            f.error.as_ref().map(|e| e.message.as_str()),
            Some("At most 64 characters (this one has 65).")
        );
    });
    assert_eq!(api.runs().unwrap().len(), runs_n);

    // GPU-0 offered only on a server with a GPU.
    let mut h = AppHarness::open();
    h.open_new_run(None);
    assert!(h.read(|t| t.nr_no_gpu()).is_none() && device_after_right(&mut h, 0) == 1);
    h.drive(|t, _, _| {
        let (kept, last) =
            (std::mem::replace(&mut t.store.system, Load::Loading), t.store.last_gpu_count.take());
        assert_eq!(t.nr_no_gpu(), None);
        (t.store.system, t.store.last_gpu_count) = (kept, last);
    });
    h.notify(|t, _| {
        if let Load::Ready(s) = &mut t.store.system {
            s.gpus.clear();
        }
        assert!(t.nr_no_gpu().is_some_and(|w| w.contains("no GPU")));
    });
    assert_eq!(device_after_right(&mut h, 0), 2);
    h.notify(|t, _| {
        (t.store.last_gpu_count, t.store.system) = (Some(0), Load::Loading);
        assert!(t.nr_no_gpu().is_some());
    });
    assert_eq!(device_after_right(&mut h, 0), 2);
    h.drive_frame(|t, w, cx| {
        t.new_run.as_mut().unwrap().device = 1;
        assert!(t.nr_device_gone(cx).is_some_and(|w| w.contains("pick Auto or CPU")));
        t.submit_new_run(w, cx);
        assert!(!t.new_run.as_ref().unwrap().submitting);
        t.new_run.as_mut().unwrap().device = 2;
        assert_eq!(t.nr_device_gone(cx), None);
    });
    h.check(|t| t.new_run.is_some());

    // Empty-server & loading-datasets toasts, Add dataset CTA, pending launch open, Synth Enter, submit reset.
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
    h.notify_frame(|t, _| {
        t.toasts.clear();
        t.open_new_run_pending = true;
    });
    h.check(|t| !t.open_new_run_pending && t.new_run.is_none() && t.has_toast("Add a dataset first"));

    let mut h = AppHarness::open_empty();
    let start = h.drive_frame(|t, _, _| {
        assert!(t.ds_list().is_empty());
        t.open_new_run_pending = true;
        t.route.clone()
    });
    h.frame();
    h.check(|t| {
        !t.open_new_run_pending
            && t.new_run.is_none()
            && t.route == start
            && count_toasts(t, "Add a dataset first") == 1
    });

    let mut h = AppHarness::open_empty();
    h.drive(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.open_new_run(None, w, cx);
        t.open_new_run(None, w, cx);
    });
    let add = h.read(|t| {
        assert!(t.new_run.is_none() && t.route == Route::Playground);
        assert_eq!(count_toasts(t, "Add a dataset first"), 1);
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

    // submit_new_run resets route state & focus cleanly (Sprint 8).
    let mut h = AppHarness::open();
    h.settle();
    let first = h.drive_settle(|t, w, cx| {
        let id = t.run_list()[0].id.clone();
        t.navigate(Route::Run(id.clone()), w, cx);
        (t.log_filter, t.sample_epoch, t.run_x_fit) = (LogFilter::Error, Some(1), Some(true));
        t.set_text(&t.log_search, "OOM", cx);
        t.page_scroll.set_offset(point(px(0.), px(-200.)));
        id
    });
    h.drive_settle(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.submit_new_run(w, cx);
    });
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none() && matches!(&t.route, Route::Run(id) if id != &first));
        assert_eq!((t.log_filter, t.sample_epoch, t.run_x_fit), (LogFilter::All, None, None));
        assert!(t.text_of(&t.log_search, cx).is_empty() && t.page_scroll.offset().y == px(0.));
        assert!(t.root_focus.is_focused(w));
    });
}

#[test]
fn deletes_cleanup_concurrent_forms_and_palette_survival() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.navigate(Route::Run("run_52e8".into()), w, cx));
    h.delete_run("run_52e8");
    h.frame();
    h.check(|t| {
        t.confirm_delete.is_none()
            && t.store.run("run_52e8").is_none()
            && t.route == Route::Runs
            && t.model_list().iter().all(|m| m.run_id.as_deref() != Some("run_52e8"))
            && t.toasts.iter().any(|x| x.title.starts_with("Deleted"))
    });
    h.delete_run("run_a19f");
    h.check(|t| {
        t.store.run("run_a19f").is_some() && t.toasts.iter().any(|x| x.title.starts_with("Couldn't delete"))
    });
    h.drive(|t, w, cx| t.navigate(Route::Dataset("ds_3b91".into()), w, cx));
    h.delete_dataset("ds_3b91");
    h.frame();
    h.check(|t| t.store.dataset_summary("ds_3b91").is_none() && t.route == Route::Datasets);

    // Stale toast Open goes to list after delete & Back skips deleted route.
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

    // Generated dataset files deletable only under data_dir with no active runs.
    let mut h = AppHarness::open();
    let id = h.drive(|t, _, _| {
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
        t.ds_list_mut().iter_mut().find(|d| d.id == id).unwrap().path = r"D:\srv\folo\datasets\shapes".into();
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
    h.check(|t| {
        t.toasts.last().unwrap().title.starts_with("Couldn't remove")
            && t.store.dataset_summary(&id).is_some()
    });
    h.delete_dataset(&id);
    h.read(|t| {
        let toast = t.toasts.last().unwrap();
        assert_eq!(toast.title.as_ref(), "Dataset removed");
        assert!(
            toast
                .body
                .as_deref()
                .is_some_and(|b| b.ends_with("is no longer registered. Files on disk were not touched."))
        );
        assert!(t.store.dataset_summary(&id).is_none());
    });

    // forget_run & forget_dataset clean up streams, issues, and cached pixels (Sprint 8).
    let mut h = AppHarness::open();
    h.settle();
    let (rid, cancel, before) = h.drive(|t, _, _| {
        let id = t.run_list()[0].id.clone();
        let (_tx, rx) = channel();
        let (sub, cancel) = Subscription::new(rx);
        t.subscriptions.insert(id.clone(), sub);
        t.stream_lost.insert(id.clone());
        (id.clone(), cancel, t.sub_attempt.get(&id).copied().unwrap_or(0))
    });
    h.drive_settle(|t, _, cx| t.remove_queued(rid.clone(), cx));
    h.check(|t| {
        !t.subscriptions.contains_key(&rid)
            && !t.stream_lost.contains(&rid)
            && t.sub_attempt.get(&rid).copied().unwrap_or(0) > before
    });
    assert!(cancel.load(Ordering::Relaxed));
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));
    h.drive_settle(|t, w, cx| {
        t.store.issues.insert(ds.clone(), Load::Ready(IssueCounts::default()));
        t.open_inspector(ds.clone(), 0, w, cx);
        let img = t.filtered_image(&ds, 0).unwrap().id.clone();
        let _ = t.image(&ds, &img, ImgKind::Thumb, cx);
    });
    h.drive_settle(|t, _, cx| {
        t.confirm_delete = Some(DeleteTarget::Dataset(ds.clone()));
        t.delete_confirmed(cx);
    });
    h.drive(|t, _, _| {
        assert!(!t.store.issues.contains_key(&ds) && !t.ds_reads.contains_key(&ds) && t.inspector.is_none());
        assert!(t.store.images_px.forget_dataset(&ds).is_empty());
    });

    // Open forms and palette survive concurrent deletes.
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
        t.new_run.as_mut().unwrap().dataset = b.0.clone();
        t.resuggest_run_name(cx);
        t.pick_bench_source(Some(SourceId::Dataset(b.0.clone())), None, cx);
    });
    h.app.run_until_idle();
    h.drive(|t, _, cx| {
        assert!(t.store.dataset_summary(&a.0).is_none() && t.menu_open.is_none());
        assert_eq!(form_datasets(t), (Some(b.1.clone()), Some(b.1.clone())));
        assert_eq!(t.form_config(cx).map(|cfg| cfg.dataset_id), Some(b.0.clone()));
        assert!(t.text_of(&t.new_run.as_ref().unwrap().name, cx).starts_with(&b.1));
    });
    h.delete_dataset(&b.0);
    h.drive(|t, w, cx| {
        assert!(t.nr_dataset_gone() && form_datasets(t) == (None, None) && t.form_config(cx).is_none());
        let src = t.bench.new_bench.as_ref().and_then(|f| f.source.as_ref());
        assert_eq!(t.source_choice(&t.bench_sources(), src), SourceChoice::Deleted);
        t.submit_new_run(w, cx);
        t.submit_new_bench(cx);
    });
    h.check(|t| {
        t.new_run.as_ref().is_some_and(|f| !f.submitting)
            && t.bench.new_bench.as_ref().and_then(|f| f.error.as_ref()).map(|e| e.message.as_str())
                == Some("That source was deleted: pick another")
    });
    let name = h.drive(|t, w, cx| {
        t.new_run.as_mut().unwrap().dataset = c.0.clone();
        t.resuggest_run_name(cx);
        t.pick_bench_source(Some(SourceId::Dataset(c.0.clone())), None, cx);
        assert_eq!(form_datasets(t), (Some(c.1.clone()), Some(c.1.clone())));
        let name = t.text_of(&t.new_run.as_ref().unwrap().name, cx);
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
    let row = h.drive_frame(|t, _, _| {
        let name = t.store.run("run_52e8").unwrap().name.clone();
        let p = t.palette.as_mut().unwrap();
        let at = p.shown.iter().position(|r| *r == ("Runs", name.clone())).unwrap();
        p.selected = at + 1;
        p.shown[at + 1].clone()
    });
    assert_eq!(row.0, "Runs");
    h.drive_frame(|t, _, cx| {
        t.confirm_delete = Some(DeleteTarget::Run("run_52e8".into()));
        t.delete_confirmed(cx);
    });
    h.read(|t| {
        let p = t.palette.as_ref().unwrap();
        assert!(!p.shown.iter().any(|r| r.1 == "run_52e8") && p.shown.get(p.selected) == Some(&row));
    });
}

#[test]
fn runs_filter_recovery_toasts_non_finite_ips_inspector_focus_and_close_confirm() {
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
        t.new_run.as_mut().unwrap().error = Some(down.clone());
        t.nr_estimate = Some(("key".into(), Load::Failed(down.clone())));
        (t.store.health, t.store.system) = (Load::Failed(down), Load::Idle);
        t.ensure_core(cx);
    });
    h.check(|t| {
        !t.store.unreachable() && t.new_run.as_ref().unwrap().error.is_none() && t.nr_estimate.is_none()
    });

    h.drive(|t, _, cx| {
        t.play_model = Some("m_44c0".into());
        t.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    h.check(|t| t.play_pred.ready().is_some());
    assert_eq!(
        h.update(|t, _, cx| {
            t.set_play_target(Some(crate::local::Target::Cpu), cx);
            (matches!(t.play_pred, Load::Ready(_)), t.play_pred_dim, t.play_pred_pending)
        }),
        (true, true, true)
    );
    h.app.run_until_idle();
    h.check(|t| !t.play_pred_dim && !t.play_pred_pending);

    let qid = h.read(|t| t.run_list().iter().find(|r| r.never_started()).unwrap().id.clone());
    h.drive(|t, _, cx| t.remove_queued(qid.clone(), cx));
    let api = h.read(|t| {
        assert!(t.store.run(&qid).is_none());
        t.store.api.clone()
    });
    assert!(api.runs().unwrap().iter().all(|r| r.id != qid));

    let done_id = h.drive(|t, _, cx| {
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
        let r = t.store.run(&done_id).unwrap();
        assert!(r.model_id.is_some() && r.finished.is_some());
        assert!(t.toasts.iter().any(|x| x.title.ends_with("finished")));
    });

    // Toast TTL & hover pause.
    let mut h = AppHarness::open();
    let held = h.drive(|t, _, cx| {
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
    assert_eq!(h.toast_titles(), ["plain", "hovered"]);
    h.advance(Duration::from_millis(1));
    assert_eq!(h.toast_titles(), ["hovered"]);
    h.advance(sec(10));
    assert_eq!(h.toast_titles(), ["hovered"]);
    h.drive(|t, _, _| {
        assert_eq!(t.toast_hover, Some(held));
        t.toast_hover = None;
    });
    h.advance(Duration::from_millis(800));
    assert!(h.toast_titles().is_empty());

    // Non-finite throughput never poisons recent_ips or Overview KPIs (Sprint 8).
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
    let mut h = AppHarness::open();
    h.settle();
    let live = h.drive_settle(|t, _, _| {
        let id = t.store.live_run().unwrap().id.clone();
        if let Some(Load::Ready(d)) = t.store.run_data.get_mut(&id) {
            let next = d.metrics.steps.last().map_or(1, |s| s.step + 1);
            d.push_step(mk(next, f32::NAN));
        }
        id
    });
    h.nav(Route::Run(live));

    // External delete/restore, inspector focus recovery & waiting-sample step-back (Sprint 8), missing dataset, close confirm.
    let (api, mut h) = AppHarness::open_mock();
    let (id, run) = h.read(|t| {
        let r =
            t.run_list().iter().find(|r| t.store.dataset_summary(&r.config.dataset_id).is_some()).unwrap();
        (r.config.dataset_id.clone(), r.clone())
    });
    api.delete_dataset(&id, false).unwrap();
    h.refresh_lists();
    h.check(|t| t.store.dataset_summary(&id).is_none() && t.store.run_dataset_name(&run).contains("removed"));
    api.restore(&id);
    h.refresh_lists();
    h.check(|t| {
        t.store.dataset_summary(&id).is_some() && !t.store.run_dataset_name(&run).contains("removed")
    });
    h.delete_dataset(&id);
    api.restore(&id);
    h.drive_frame(|t, _, cx| t.refresh_lists(cx));
    h.drive_frame(|t, w, cx| {
        assert!(t.store.dataset_summary(&id).is_some());
        t.navigate(Route::Dataset(id.clone()), w, cx);
    });
    h.check_eq(|t| t.route.clone(), Route::Dataset(id));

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

    // Inspector shortcuts survive unmounted box focus & background page arrival; waiting state steps back.
    let (img0, img1) = h.drive_settle(|t, w, cx| {
        let imgs = t.imgs_mut(&ds);
        assert!(imgs.len() >= 2);
        ensure_3_boxes(imgs);
        imgs[1].boxes.clear();
        let ids = (imgs[0].id.clone(), imgs[1].id.clone());
        t.open_inspector(ds.clone(), 0, w, cx);
        ids
    });
    h.focus("insp-box-2");
    h.settle();
    h.press_settle("right");
    h.drive(|t, w, _| assert!(t.inspector.as_ref().unwrap().index == 1 && t.inspector_focus.is_focused(w)));
    h.press("b");
    h.check(|t| !t.inspector.as_ref().unwrap().boxes);
    h.drive_settle(|t, _, cx| t.step_inspector(-1, cx));
    h.drive_settle(|t, _, cx| {
        assert_eq!(t.inspector.as_ref().unwrap().index, 0);
        t.step_inspector(1, cx);
        let imgs = t.imgs_mut(&ds);
        let mut extra = imgs[0].clone();
        (extra.id, extra.file) = ("img_appended_page".into(), "appended.jpg".into());
        imgs.push(extra);
    });
    assert_eq!(
        h.read(|t| t.filtered_image(&ds, t.inspector.as_ref().unwrap().index).unwrap().id.clone()),
        img1,
        "must not snap back to {img0}"
    );
    h.close_inspector();

    let rid = h.first_run();
    let img0 = h.drive_settle(|t, w, cx| {
        ensure_3_boxes(t.imgs_mut(&ds));
        let id0 = t.imgs(&ds)[0].id.clone();
        let samples =
            vec![mk_sample(&ds, &id0, vec![], vec![]), mk_sample(&ds, "img_unloaded_page_2", vec![], vec![])];
        t.store.samples.insert(rid.clone(), Load::Ready(RunSamples { epoch: 1, samples }));
        t.images_more.insert(ds.clone(), 999);
        t.open_inspector(ds.clone(), 0, w, cx);
        t.inspector.as_mut().unwrap().sample = Some((rid.clone(), SampleView::Both));
        id0
    });
    h.focus("insp-box-2");
    h.settle();
    h.press_settle("right");
    h.drive(|t, w, _| {
        assert!(t.inspector.as_ref().unwrap().want.as_deref() == Some("img_unloaded_page_2"));
        assert!(t.inspector_focus.is_focused(w));
    });
    h.press_settle("left");
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(i.want.is_none() && t.filtered_image(&ds, i.index).unwrap().id == img0);
    });
    h.close_inspector();

    h.nav(Route::Dataset("ds_nope".into()));
    h.assert_keys(&["ds-missing-all"]);
    assert!(h.keys_with("ds-detail-retry").is_empty());
    h.drive(|t, _, cx| {
        t.store.dataset.insert(ds.clone(), Load::Failed(ApiError::new("dataset_not_found", "gone")));
        t.ensure_dataset(&ds, cx);
    });
    h.check(|t| is_ready(&t.store.dataset, &ds));
    h.drive(|t, _, cx| {
        t.store.dataset.insert("ds_nope".into(), Load::Failed(ApiError::new("dataset_not_found", "gone")));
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

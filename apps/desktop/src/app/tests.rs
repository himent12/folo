//! The app driven headless over the frozen demo data: dialogs, forms, deletes, toasts, and inspector.

use std::sync::Arc;
use std::time::Duration;

use super::test_helpers::{AppHarness, down_err};
pub(crate) use super::test_helpers::{drive, open, open_with};
use super::{DeleteTarget, FoloApp, NewRunForm, Route, RunFilter, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, Backend, BenchSource, RunExt, RunStatus};
use crate::bench::{SourceChoice, SourceId};
use crate::input::TextInput;
use crate::store::Load;

fn run_name(h: &mut AppHarness) -> String {
    h.drive(|t, _, cx| t.new_run.as_ref().map(|f| f.name.read(cx).text().to_string())).unwrap_or_default()
}
fn type_nr(h: &mut AppHarness, which: fn(&NewRunForm) -> folo_ui::Entity<TextInput>, text: &str) {
    h.set_input(|t| which(t.new_run.as_ref().unwrap()), text);
}
fn device_after_right(h: &mut AppHarness, from: usize) -> usize {
    h.notify_frame(|t, _| t.new_run.as_mut().unwrap().device = from);
    h.drive_frame(|t, w, cx| w.focus(&t.fh("nr-device", cx)));
    h.press("right");
    h.read(|t| t.new_run.as_ref().unwrap().device)
}
fn form_datasets(t: &FoloApp) -> (Option<String>, Option<String>) {
    let sources = t.bench_sources();
    let picked = t.bench.new_bench.as_ref().and_then(|f| f.source.as_ref());
    let bench = t.source_choice(&sources, picked).index().map(|i| sources[i].name().to_string());
    (t.nr_dataset().map(|d| d.name.clone()), bench)
}

#[test]
fn new_run_form_suggestions_close_mosaic_remembered_choices_and_name_limit() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.open_new_run(None, w, cx));
    let first = run_name(&mut h);
    assert!(first.contains("-s-"), "{first}");
    h.drive(|t, _, cx| {
        t.new_run.as_mut().unwrap().arch = 0;
        t.resuggest_run_name(cx);
    });
    assert_eq!(run_name(&mut h), first.replace("-s-", "-n-"));
    h.drive(|t, _, cx| {
        t.new_run.as_mut().unwrap().dataset = t.store.datasets.ready().unwrap()[1].id.clone();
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
    h.drive(|t, w, cx| t.open_new_run(None, w, cx));
    let cm = |h: &mut AppHarness| {
        h.drive(|t, _, cx| {
            let f = t.new_run.as_ref().unwrap();
            (f.close_mosaic as u32, f.close_invalid, f.close_input.read(cx).text().to_string())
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
        f.epochs_input.clone().update(cx, |i, cx| i.set_text("30", cx));
        t.submit_new_run(w, cx);
    });
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none());
        t.open_new_run(None, w, cx);
    });
    assert!(run_name(&mut h).contains("-n-"));
    h.drive(|t, _, cx| {
        let f = t.new_run.as_ref().unwrap();
        assert_eq!((f.arch, f.imgsz, f.epochs as u32, f.close_mosaic as u32), (0, 0, 30, 10));
        assert_eq!(f.epochs_input.read(cx).text(), "30");
    });

    let long = "r".repeat(super::forms::MAX_RUN_NAME);
    h.drive(|t, w, cx| {
        let mut cfg = t.store.runs.ready().unwrap()[0].config.clone();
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
        assert!(
            !f.submitting
                && f.error.as_ref().map(|e| e.message.as_str())
                    == Some("At most 64 characters (this one has 65).")
        );
    });
    assert_eq!(api.runs().unwrap().len(), runs_n);
}

#[test]
fn new_run_offers_gpu_0_only_on_a_server_that_has_a_gpu() {
    let mut h = AppHarness::open();
    h.drive_frame(|t, w, cx| t.open_new_run(None, w, cx));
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
    assert!(h.read(|t| t.new_run.is_some()));
}

#[test]
fn new_run_on_a_server_without_datasets_says_so_once() {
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
        assert!(
            t.new_run.is_none()
                && shown.len() == 1
                && shown[0].action.as_ref().is_some_and(|(l, _)| &**l == "Add dataset")
        );
    });
    h.notify_frame(|t, _| {
        t.toasts.clear();
        t.open_new_run_pending = true;
    });
    h.read(|t| {
        assert!(
            !t.open_new_run_pending
                && t.new_run.is_none()
                && t.toasts.iter().any(|x| &*x.title == "Add a dataset first")
        )
    });
}

#[test]
fn new_run_without_any_dataset_offers_add_dataset() {
    let mut h = AppHarness::open_empty();
    h.drive(|t, w, cx| {
        assert!(t.store.datasets.ready().is_some_and(Vec::is_empty));
        t.navigate(Route::Playground, w, cx);
        t.open_new_run(None, w, cx);
        t.open_new_run(None, w, cx);
    });
    let add = h.read(|t| {
        let shown: Vec<_> = t.toasts.iter().filter(|x| x.title.as_ref() == "Add a dataset first").collect();
        assert!(t.new_run.is_none() && t.route == Route::Playground && shown.len() == 1);
        let (lbl, add) = shown[0].action.clone().unwrap();
        assert_eq!(lbl.as_ref(), "Add dataset");
        add
    });
    h.drive(|t, w, cx| add(t, w, cx));
    h.read(|t| {
        assert!(
            t.route == Route::Datasets
                && t.toasts.iter().any(|x| x.title.as_ref() == "Registering folders needs folo serve")
        )
    });
}

#[test]
fn open_new_run_on_launch_without_any_dataset_says_so_once_the_list_is_in() {
    let mut h = AppHarness::open_empty();
    let start = h.drive_frame(|t, _, _| {
        assert!(t.store.datasets.ready().is_some_and(Vec::is_empty));
        t.open_new_run_pending = true;
        t.route.clone()
    });
    h.frame();
    h.read(|t| {
        assert!(
            !t.open_new_run_pending
                && t.new_run.is_none()
                && t.route == start
                && t.toasts.iter().filter(|x| x.title.as_ref() == "Add a dataset first").count() == 1
        )
    });
}

#[test]
fn enter_in_the_synth_dialog_generates() {
    let mut h = AppHarness::open_empty();
    h.drive_frame(|t, w, cx| {
        t.server_mode = ServerMode::Local;
        t.open_synth(w, cx);
        assert!(t.synth.as_ref().is_some_and(|f| !f.submitting));
    });
    h.press("enter");
    h.read(|t| assert_eq!(t.synth.as_ref().unwrap().sent_name, "shapes"));
}

#[test]
fn deletes_leave_pages_prune_models_refuse_active_and_handle_stale_toast_and_files() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.navigate(Route::Run("run_52e8".into()), w, cx));
    h.delete_run("run_52e8");
    h.frame();
    h.read(|t| {
        assert!(
            t.confirm_delete.is_none()
                && t.store.run("run_52e8").is_none()
                && t.route == Route::Runs
                && t.store.models.ready().unwrap().iter().all(|m| m.run_id.as_deref() != Some("run_52e8"))
                && t.toasts.iter().any(|x| x.title.starts_with("Deleted"))
        )
    });
    h.delete_run("run_a19f");
    h.read(|t| {
        assert!(
            t.store.run("run_a19f").is_some()
                && t.toasts.iter().any(|x| x.title.starts_with("Couldn't delete"))
        )
    });
    h.drive(|t, w, cx| t.navigate(Route::Dataset("ds_3b91".into()), w, cx));
    h.delete_dataset("ds_3b91");
    h.frame();
    h.read(|t| assert!(t.store.dataset_summary("ds_3b91").is_none() && t.route == Route::Datasets));

    // Earlier toast's Open goes to list after dataset deleted, and Back skips deleted route.
    let mut h = AppHarness::open();
    let (id, name) = h.drive(|t, w, cx| {
        let ds = t.store.datasets.ready().unwrap()[0].clone();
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
        assert!(
            t.route == Route::Datasets
                && t.toasts.iter().any(|x| x.title == format!("{name} was removed").as_str())
        );
        t.back(w, cx);
        assert_ne!(t.route, Route::Dataset(id));
    });

    // Generated dataset files deletable only when under data_dir and no run is active.
    let mut h = AppHarness::open();
    let id = h.drive(|t, _, _| {
        let runs = t.store.runs.ready().unwrap();
        let id = t
            .store
            .datasets
            .ready()
            .unwrap()
            .iter()
            .find(|d| !runs.iter().any(|r| r.config.dataset_id == d.id && r.status.is_active()))
            .unwrap()
            .id
            .clone();
        assert!(runs.iter().any(|r| r.status.is_active()) && !t.dataset_files_deletable(&id));
        t.store.data_dir = Some("D:/srv/folo".into());
        t.store.datasets.ready_mut().unwrap().iter_mut().find(|d| d.id == id).unwrap().path =
            r"D:\srv\folo\datasets\shapes".into();
        assert!(!t.dataset_files_deletable(&id));
        t.store
            .runs
            .ready_mut()
            .unwrap()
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
    h.read(|t| {
        assert!(
            t.toasts.last().unwrap().title.starts_with("Couldn't remove")
                && t.store.dataset_summary(&id).is_some()
        )
    });
    h.delete_dataset(&id);
    h.read(|t| {
        let toast = t.toasts.last().unwrap();
        assert!(
            toast.title.as_ref() == "Dataset removed"
                && toast
                    .body
                    .as_deref()
                    .is_some_and(|b| b.ends_with("is no longer registered. Files on disk were not touched."))
                && t.store.dataset_summary(&id).is_none()
        );
    });
}

#[test]
fn open_forms_and_palette_survive_concurrent_deletes() {
    let mut h = AppHarness::open();
    let ds: Vec<_> = h
        .read(|t| t.store.datasets.ready().unwrap().iter().map(|d| (d.id.clone(), d.name.clone())).collect());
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
        assert!(
            t.store.dataset_summary(&a.0).is_none()
                && t.menu_open.is_none()
                && form_datasets(t) == (Some(b.1.clone()), Some(b.1.clone()))
                && t.form_config(cx).map(|cfg| cfg.dataset_id) == Some(b.0.clone())
                && t.new_run.as_ref().unwrap().name.read(cx).text().starts_with(&b.1)
        );
    });
    h.delete_dataset(&b.0);
    h.drive(|t, w, cx| {
        assert!(
            t.nr_dataset_gone()
                && form_datasets(t) == (None, None)
                && t.form_config(cx).is_none()
                && t.source_choice(
                    &t.bench_sources(),
                    t.bench.new_bench.as_ref().and_then(|f| f.source.as_ref()),
                ) == SourceChoice::Deleted
        );
        t.submit_new_run(w, cx);
        t.submit_new_bench(cx);
    });
    h.read(|t| {
        assert!(
            t.new_run.as_ref().is_some_and(|f| !f.submitting)
                && t.bench.new_bench.as_ref().and_then(|f| f.error.as_ref()).map(|e| e.message.as_str())
                    == Some("That source was deleted: pick another")
        )
    });
    let name = h.drive(|t, w, cx| {
        t.new_run.as_mut().unwrap().dataset = c.0.clone();
        t.resuggest_run_name(cx);
        t.pick_bench_source(Some(SourceId::Dataset(c.0.clone())), None, cx);
        assert_eq!(form_datasets(t), (Some(c.1.clone()), Some(c.1.clone())));
        let name = t.new_run.as_ref().unwrap().name.read(cx).text().to_string();
        t.submit_new_run(w, cx);
        t.submit_new_bench(cx);
        name
    });
    let api = h.read(|t| {
        assert!(t.new_run.is_none() && t.bench.new_bench.is_none());
        t.store.api.clone()
    });
    assert_eq!(api.runs().unwrap().into_iter().find(|r| r.name == name).unwrap().config.dataset_id, c.0);
    assert!(
        matches!(&api.benches().unwrap().into_iter().find(|x| x.name.starts_with(&c.1)).unwrap().source, BenchSource::Dataset { dataset_id, .. } if *dataset_id == c.0)
    );

    // Palette highlight stays on its row when an earlier run is deleted.
    let mut h = AppHarness::open();
    h.drive_frame(|t, w, cx| t.open_palette(w, cx));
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
fn runs_filter_dialog_recovery_device_switch_queue_end_and_toast_timer() {
    let mut h = AppHarness::open();
    let run_id = h.first_run();
    h.drive(|t, w, cx| {
        t.navigate(Route::Runs, w, cx);
        t.run_filter = RunFilter::Active;
        t.navigate(Route::Run(run_id), w, cx);
        t.navigate(Route::Runs, w, cx);
    });
    assert_eq!(h.read(|t| t.run_filter), RunFilter::Active);
    h.drive(|t, w, cx| {
        t.navigate(Route::Overview, w, cx);
        t.navigate(Route::Runs, w, cx);
    });
    assert_eq!(h.read(|t| t.run_filter), RunFilter::All);

    let down = down_err();
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.new_run.as_mut().unwrap().error = Some(down.clone());
        t.nr_estimate = Some(("key".into(), Load::Failed(down.clone())));
        (t.store.health, t.store.system) = (Load::Failed(down), Load::Idle);
        t.ensure_core(cx);
    });
    h.read(|t| {
        assert!(
            !t.store.unreachable() && t.new_run.as_ref().unwrap().error.is_none() && t.nr_estimate.is_none()
        )
    });

    h.drive(|t, _, cx| {
        t.play_model = Some("m_44c0".into());
        t.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    assert!(h.read(|t| t.play_pred.ready().is_some()));
    assert_eq!(
        h.update(|t, _, cx| {
            t.set_play_target(Some(crate::local::Target::Cpu), cx);
            (matches!(t.play_pred, Load::Ready(_)), t.play_pred_dim, t.play_pred_pending)
        }),
        (true, true, true)
    );
    h.app.run_until_idle();
    assert!(h.read(|t| !t.play_pred_dim && !t.play_pred_pending));

    let qid =
        h.read(|t| t.store.runs.ready().unwrap().iter().find(|r| r.never_started()).unwrap().id.clone());
    h.drive(|t, _, cx| t.remove_queued(qid.clone(), cx));
    let api = h.read(|t| {
        assert!(t.store.run(&qid).is_none());
        t.store.api.clone()
    });
    assert!(api.runs().unwrap().iter().all(|r| r.id != qid));

    let done_id = h.drive(|t, _, _| {
        let r = t
            .store
            .runs
            .ready_mut()
            .unwrap()
            .iter_mut()
            .find(|r| r.status == RunStatus::Completed && r.model_id.is_some())
            .unwrap();
        (r.model_id, r.finished) = (None, None);
        r.id.clone()
    });
    h.drive(|t, _, cx| t.run_ended(&done_id, RunStatus::Completed, cx));
    h.read(|t| {
        let r = t.store.run(&done_id).unwrap();
        assert!(
            r.model_id.is_some()
                && r.finished.is_some()
                && t.toasts.iter().any(|x| x.title.ends_with("finished"))
        )
    });

    // Toast leaves on TTL unless hovered.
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
    h.advance(Duration::from_secs(10));
    assert_eq!(h.toast_titles(), ["hovered"]);
    h.drive(|t, _, _| {
        assert_eq!(t.toast_hover, Some(held));
        t.toast_hover = None;
    });
    h.advance(Duration::from_millis(800));
    assert!(h.toast_titles().is_empty());
}

#[test]
fn lists_refresh_inspector_focus_missing_dataset_and_close_confirm() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let (id, run) = h.read(|t| {
        let r = t
            .store
            .runs
            .ready()
            .unwrap()
            .iter()
            .find(|r| t.store.dataset_summary(&r.config.dataset_id).is_some())
            .unwrap();
        (r.config.dataset_id.clone(), r.clone())
    });
    api.delete_dataset(&id, false).unwrap();
    h.drive(|t, _, cx| t.refresh_lists(cx));
    h.read(|t| {
        assert!(t.store.dataset_summary(&id).is_none() && t.store.run_dataset_name(&run).contains("removed"))
    });
    api.restore(&id);
    h.drive(|t, _, cx| t.refresh_lists(cx));
    h.read(|t| {
        assert!(t.store.dataset_summary(&id).is_some() && !t.store.run_dataset_name(&run).contains("removed"))
    });
    h.delete_dataset(&id);
    api.restore(&id);
    h.drive_frame(|t, _, cx| t.refresh_lists(cx));
    h.drive_frame(|t, w, cx| {
        assert!(t.store.dataset_summary(&id).is_some());
        t.navigate(Route::Dataset(id.clone()), w, cx);
    });
    assert_eq!(h.read(|t| t.route.clone()), Route::Dataset(id));

    // Closing inspector focuses last-shown tile; missing dataset shows ds-missing-all; not_found reloads if listed.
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
    });
    h.drive(|t, w, cx| {
        let shown = t.filtered_image(&ds, 23).unwrap().id.clone();
        t.close_inspector(w, cx);
        assert!(t.fh(format!("tile-{shown}"), cx).is_focused(w));
    });

    h.nav(Route::Dataset("ds_nope".into()));
    h.assert_keys(&["ds-missing-all"]);
    assert!(!h.focus_keys().iter().any(|k| k.starts_with("ds-detail-retry")));

    h.drive(|t, _, cx| {
        t.store.dataset.insert(ds.clone(), Load::Failed(ApiError::new("dataset_not_found", "gone")));
        t.ensure_dataset(&ds, cx);
    });
    assert!(h.read(|t| t.store.dataset.get(&ds).is_some_and(|l| l.ready().is_some())));
    h.drive(|t, _, cx| {
        t.store.dataset.insert("ds_nope".into(), Load::Failed(ApiError::new("dataset_not_found", "gone")));
        t.ensure_dataset("ds_nope", cx);
        assert!(t.store.dataset.get("ds_nope").is_some_and(|l| l.error().is_some()));
    });

    // Closing while own server trains confirms alone, keeps draft, blocks pending new-run, handles unknown.
    assert!(h.drive(|t, w, cx| t.should_close_with(Some(Vec::new()), w, cx)));
    h.drive(|t, w, cx| {
        t.open_new_run(None, w, cx);
        t.ask_stop("run_a19f".into(), w, cx);
    });
    assert!(!h.drive(|t, w, cx| t.should_close_with(Some(vec!["shapes-hard-m".into()]), w, cx)));
    h.drive_frame(|t, w, cx| {
        assert!(
            t.confirm_close.as_deref() == Some(&["shapes-hard-m".to_string()][..])
                && t.confirm_stop.is_none()
                && t.new_run.is_none()
                && t.new_run_draft.is_some()
                && t.modal_open()
                && !t.should_close(w, cx)
        );
        t.dismiss(w, cx);
        assert!(t.confirm_close.is_none());
        t.open_new_run_pending = true;
        assert!(!t.should_close_with(Some(vec!["shapes-hard-m".into()]), w, cx));
    });
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none() && t.open_new_run_pending);
        t.dismiss(w, cx);
        assert!(!t.should_close_with(None, w, cx));
        assert_eq!(t.confirm_close, Some(Vec::new()));
    });
}

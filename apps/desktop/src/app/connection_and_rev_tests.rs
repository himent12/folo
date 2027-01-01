//! Server connection, local recovery, data-dir matching, outage recovery, run streams,
//! dataset revision refreshes on window activation, inspector deferrals, scroll anchoring,
//! and list/detail ticket ordering.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use folo_ui::{Context, FocusHandle, ScrollStrategy, point, px};

use super::connection::{same_dir, same_server};
use super::data::DatasetScrollAnchor;
use super::lists::List;
use super::test_helpers::{AppHarness, api_err, down_err, map_err, mock};
use super::{Connector, FoloApp, Reason, Route, ServerMode};
use crate::api::http::{HttpBackend, Probe, Spawned};
use crate::api::mock::{Held, MockBackend};
use crate::api::{
    ApiError, Backend, CloudPhase, Dataset, Epoch, ImageInfo, Loss, RunCloud, RunEvent, RunLogs, RunSamples,
    RunStatus, Split, StatusEvent, Step,
};
use crate::screens::datasets::ImageSort;
use crate::store::Load;

const OLD: &str = "http://127.0.0.1:4000";
const LOCAL: &str = "http://127.0.0.1:4100";
const ID: &str = "ds_8f2c";

type StartFn = fn(Duration) -> Result<Spawned, String>;
type BackendFn = fn(&str) -> Arc<dyn Backend>;

fn demo(_: &str) -> Arc<dyn Backend> {
    mock()
}
fn failing(_: &str) -> Arc<dyn Backend> {
    Arc::new(MockBackend::new(4200, true).failing())
}
fn found_local(_: Duration) -> Result<Spawned, String> {
    Ok(Spawned::Running(LOCAL.into()))
}
fn conn(probe: fn(&str) -> Probe, start: StartFn, backend: BackendFn) -> Connector {
    Connector { probe, start, backend }
}
fn connect_url(h: &mut AppHarness, c: Connector, url: &'static str) {
    h.act(move |t, cx| {
        t.connector = c;
        t.set_text(&t.server_url, url, cx);
        t.switch_source(ServerMode::Local, cx);
    });
}
fn lose_server(local: Option<&str>, c: Connector) -> AppHarness {
    let mut h = AppHarness::open();
    let local = local.map(str::to_string);
    h.act(move |t, cx| {
        (t.connector, t.server_mode, t.local_url) = (c, ServerMode::Local, local);
        t.set_text(&t.server_url, OLD, cx);
        (t.store.api, t.store.system) = (failing(""), Load::Idle);
        t.ensure_core(cx);
    });
    h
}
macro_rules! counting_start {
    () => {{
        static N: AtomicUsize = AtomicUsize::new(0);
        let f: StartFn = |d| {
            N.fetch_add(1, Ordering::SeqCst);
            found_local(d)
        };
        (f, &N)
    }};
}
fn page(paged: bool) -> (Arc<MockBackend>, AppHarness) {
    let api =
        if paged { Arc::new(MockBackend::new(4200, true).with_paged_splits(ID, 10_000, 60)) } else { mock() };
    let mut h = AppHarness::open_with(api.clone());
    h.nav(Route::Dataset(ID.into()));
    (api, h)
}
fn put_ds(t: &mut FoloApp, d: Dataset) {
    t.store.dataset.insert(ID.into(), Load::Ready(d));
}
fn set_old_rev(t: &mut FoloApp, rev: &str) {
    let mut d = t.ds(ID).clone();
    d.revision = Some(rev.into());
    put_ds(t, d);
}
fn shift_box(imgs: &mut [ImageInfo]) -> f32 {
    let b = imgs.iter_mut().find_map(|im| im.boxes.first_mut()).unwrap();
    (b.x1, b.x2) = (b.x1 - 5., b.x2 - 5.);
    b.x1 + 5.
}
fn bounce(h: &mut AppHarness) {
    h.app.platform().set_active(false);
    h.app.platform().set_active(true);
}
fn away_and_back(h: &mut AppHarness) {
    bounce(h);
    h.app.run_until_idle();
}
fn reenter(h: &mut AppHarness) {
    away_and_back(h);
    h.settle();
}

#[test]
fn typed_address_connect_fallback_lost_server_recovery_and_data_dir_matching() {
    let url = |h: &mut AppHarness| h.text_of(|t| t.server_url.clone());
    let refresh = |h: &mut AppHarness| {
        h.act(|t, cx| {
            t.store.system = Load::Idle;
            t.ensure_core(cx);
        })
    };

    let mut h = AppHarness::open();
    connect_url(&mut h, conn(|_| Probe::Nothing, found_local, demo), "http://127.0.0.1:1");
    assert_eq!((url(&mut h), h.read(|t| t.local_url.clone())), (LOCAL.into(), Some(LOCAL.into())));
    assert!(h.toast_titles().contains(&"Nothing answered at 127.0.0.1:1".into()));

    let (start_page, page_n) = counting_start!();
    let mut h = AppHarness::open();
    let sub = "http://127.0.0.1:4100/subpath";
    connect_url(&mut h, conn(|_| Probe::Answered, start_page, demo), sub);
    assert_eq!((page_n.load(Ordering::SeqCst), url(&mut h)), (0, sub.into()));
    h.act(|t, cx| {
        assert_eq!((t.connected_url.as_deref(), t.local_url.as_deref()), (Some(sub), None));
        assert!(!t.toasts.iter().any(|x| x.title.starts_with("Nothing answered")));
        t.autoconnect("http://127.0.0.1:7878".into(), true, Reason::Launch, cx);
    });
    assert_eq!((page_n.load(Ordering::SeqCst), h.read(|t| t.local_url.clone())), (1, Some(LOCAL.into())));

    let (start_remote, remote_n) = counting_start!();
    let mut h = AppHarness::open();
    connect_url(&mut h, conn(|_| Probe::Nothing, start_remote, demo), "http://192.168.9.9:7878");
    assert_eq!((remote_n.load(Ordering::SeqCst), url(&mut h)), (0, "http://192.168.9.9:7878".into()));
    h.check_eq(|t| (t.local_url.clone(), t.server_mode), (None, ServerMode::Local));

    let (start, bad_n) = counting_start!();
    for typed in ["http://127.0.0.1:99999", "localhost:abc", "http://[::1]:0"] {
        let mut h = AppHarness::open();
        h.check(|t| t.spawn_server);
        connect_url(&mut h, conn(|_| Probe::Nothing, start, |u| Arc::new(HttpBackend::new(u))), typed);
        assert_eq!((bad_n.load(Ordering::SeqCst), url(&mut h)), (0, typed.into()));
        h.act(|t, cx| {
            assert_eq!((t.local_url.as_deref(), t.connected_url.as_deref()), (None, Some(typed)));
            assert!(t.store.api.health().unwrap_err().is_bad_address());
            t.ensure_core(cx);
        });
        h.check(|t| t.store.unreachable() && t.store.bad_address() && !t.lost_banner_shown());
    }

    let mut h = lose_server(Some(OLD), conn(|_| Probe::Nothing, found_local, demo));
    assert_eq!(url(&mut h), LOCAL);
    h.check(|t| t.local_url.as_deref() == Some(LOCAL) && !t.store.unreachable());
    h.check(|t| t.has_toast("folo serve stopped"));

    for (local, probe, want_url, want_local, want_unreach) in [
        (Some(OLD), (|_| Probe::Folo) as fn(&str) -> Probe, OLD, Some(OLD), false),
        (Some(LOCAL), |_| Probe::Nothing, OLD, Some(LOCAL), false),
        (None, |_| Probe::Nothing, OLD, None, true),
    ] {
        let mut h = lose_server(local, conn(probe, found_local, demo));
        assert_eq!(url(&mut h), want_url);
        h.read(|t| {
            assert!(t.backend_gen == 0 && t.connecting.is_none() && t.local_url.as_deref() == want_local);
            if want_unreach {
                assert!(t.store.unreachable());
            } else {
                assert!(!t.hold_loading && !t.has_toast("folo serve stopped"));
            }
        });
    }

    static FAILED_STARTS: AtomicUsize = AtomicUsize::new(0);
    let fail = |_| {
        FAILED_STARTS.fetch_add(1, Ordering::SeqCst);
        Err("folo serve did not start in time".into())
    };
    let mut h = lose_server(Some(OLD), conn(|_| Probe::Nothing, fail, failing));
    assert_eq!(FAILED_STARTS.load(Ordering::SeqCst), 1);
    for want in [1, 1, 2] {
        refresh(&mut h);
        assert_eq!(FAILED_STARTS.load(Ordering::SeqCst), want);
    }
    h.read(|t| {
        assert_eq!((t.local_url.as_deref(), t.backend_gen, t.recover_wait), (Some(OLD), 0, 4));
        assert!(t.connecting.is_none() && t.toast_count("Couldn't start folo serve") == 1);
    });

    let mut h = AppHarness::open();
    h.act(|t, _| (t.recover_tries, t.recover_wait) = (3, 7));
    refresh(&mut h);
    h.check_eq(|t| (t.recover_tries, t.recover_wait), (0, 0));

    assert!(same_server("localhost:4100", "http://127.0.0.1:4100/"));
    assert!(same_server("http://[::1]:4100", "127.0.0.1:4100"));
    assert!(!same_server("localhost:4100", "127.0.0.1:4101"));
    assert!(!same_server("http://192.168.9.9:4100", "127.0.0.1:4100"));
    assert!(same_dir("D:/folo/data/", "D:/folo/data") && !same_dir("D:/data", "D:/other"));
    assert_eq!(same_dir("D:/Data", r"d:\data"), cfg!(windows));
    let variant = if cfg!(windows) { "D:/Data/" } else { "D:/data/" };
    h.act(|t, _| {
        (t.server_mode, t.local_url) = (ServerMode::Local, Some(LOCAL.into()));
        assert_eq!(t.local_dir, None);
        t.note_data_dir(Some("D:/data"));
        assert_eq!(t.local_dir.as_deref(), Some("D:/data"));
        t.note_data_dir(Some(variant));
        assert_eq!(t.local_url.as_deref(), Some(LOCAL));
        t.note_data_dir(Some("D:/other"));
        assert_eq!((t.local_url.as_deref(), t.local_dir.as_deref()), (None, Some("D:/data")));
    });
    for (u, dirs, want) in [
        ("127.0.0.1:4100", &["D:/data", variant][..], Some("127.0.0.1:4100")),
        ("127.0.0.1:4100", &["D:/other"][..], None),
        ("http://192.168.9.9:7878", &["D:/data"][..], None),
    ] {
        connect_url(&mut h, conn(|_| Probe::Folo, found_local, demo), u);
        h.act(|t, _| {
            assert_eq!(t.local_url, None);
            for d in dirs {
                t.note_data_dir(Some(d));
                assert_eq!((t.local_url.as_deref(), t.local_dir.as_deref()), (want, Some("D:/data")));
            }
        });
    }

    const BAD_BIN: &str = "FOLO_BIN names D:\\nope\\folo.exe, which isn't a file";
    let mut h = AppHarness::open();
    h.act(|t, cx| {
        t.connector = conn(|_| Probe::Nothing, |_| Err(BAD_BIN.into()), failing);
        t.autoconnect("http://127.0.0.1:1".into(), true, Reason::Launch, cx);
    });
    h.ensure_core();
    h.check(|t| t.start_error.as_deref() == Some(BAD_BIN) && t.store.unreachable());

    assert_eq!(super::render::lost_text(false), "Can't reach folo serve, retrying…");
    assert_eq!(super::render::lost_text(true), "Lost connection to folo serve, retrying…");
    let mut h = AppHarness::open();
    h.check(|t| t.reached);
    h.act(|t, cx| t.set_backend(failing(""), ServerMode::Local, cx));
    h.ensure_core();
    h.check(|t| t.store.unreachable() && t.lost_banner_shown() && !t.reached);

    let mut h = AppHarness::open();
    h.act(|t, cx| {
        if let Load::Ready(s) = &mut t.store.system {
            s.gpus.clear();
        }
        t.store.last_gpu_count = Some(0);
        assert!(t.nr_no_gpu().is_some());
        t.set_backend(failing(""), ServerMode::Local, cx);
        assert!(t.store.last_gpu_count.is_none() && t.nr_no_gpu().is_none());
    });
    h.ensure_core();
    h.check(|t| t.store.system.ready().is_none() && t.nr_no_gpu().is_none());
    h.act(|t, cx| t.set_mock_backend(ServerMode::Local, cx));
    h.ensure_core();
    h.act(|t, _| {
        assert_eq!(t.store.last_gpu_count.map(|n| n > 0), Some(true));
        t.store.system = Load::Loading;
        assert_eq!(t.nr_no_gpu(), None);
    });
}

#[test]
fn outage_recovery_and_run_stream_silent_end_and_lost_stream_recovery() {
    let recover = |seed: fn(&mut FoloApp, &ApiError) -> (String, String)| {
        let mut h = AppHarness::open();
        let down = down_err();
        let out = h.act(|t, cx| {
            t.store.health = Load::Failed(down.clone());
            let out = seed(t, &down);
            t.store.system = Load::Idle;
            t.ensure_core(cx);
            out
        });
        (h, out)
    };
    let fin = |t: &FoloApp, id: &str| t.toast_count(&format!("{} finished", t.run_of(id).name));

    let (mut h, _) = recover(|t, d| {
        t.store.datasets = Load::Failed(d.clone());
        t.store.models = Load::Failed(d.clone());
        t.store.runs = Load::Failed(d.clone());
        Default::default()
    });
    h.check(|t| !t.store.unreachable() && t.store.datasets.ready().is_some());
    h.check(|t| t.store.models.ready().is_some() && t.store.runs.ready().is_some());

    let (mut h, (ds, rid)) = recover(|t, d| {
        let (ds, rid) = (t.ds_list()[0].id.clone(), t.run_list()[0].id.clone());
        let smp = t.store.api.samples(&rid, None).unwrap();
        t.store.dataset.insert(ds.clone(), Load::Failed(d.clone()));
        t.store.samples.insert(rid.clone(), Load::Ready(smp));
        t.store.samples_refresh_error.insert(rid.clone(), d.clone());
        t.bench.list = Load::Failed(d.clone());
        t.bench.results.insert(("bench".into(), "entry".into()), Load::Failed(d.clone()));
        (ds, rid)
    });
    h.act(|t, cx| {
        assert!(!t.store.unreachable() && t.bench.list.error().is_none());
        assert!(!t.bench.results.contains_key(&("bench".into(), "entry".into())));
        assert!(!t.store.samples_refresh_error.contains_key(&rid) && t.store.samples_stale.contains(&rid));
        t.ensure_dataset(&ds, cx);
    });
    h.check(|t| t.ds_ready(&ds));

    let mut h = AppHarness::open();
    let ds = h.act(|t, cx| {
        let (ds, down) = (t.ds_list()[0].id.clone(), down_err());
        t.store.health = Load::Failed(down.clone());
        t.store.dataset.insert(ds.clone(), Load::Loading);
        let k = ds.clone();
        t.fetch(
            cx,
            move |_| Err::<(), _>(down),
            move |t, r, _| {
                if let Err(e) = r {
                    t.store.dataset.insert(k, Load::Failed(e));
                }
            },
        );
        t.store.note_reachability(None);
        t.reconnected(cx);
        ds
    });
    h.act(|t, cx| {
        assert!(t.store.dataset.get(&ds).is_none_or(|l| l.error().is_none()));
        t.ensure_dataset(&ds, cx);
    });
    h.check(|t| t.ds_ready(&ds));

    let id = "run_52e8";
    for send_done in [false, true] {
        let mut h = AppHarness::open();
        h.act(|t, cx| {
            assert!(!t.run_of(id).status.is_active());
            let tx = t.add_run_stream(id);
            if send_done {
                tx.send(RunEvent::Status(StatusEvent::new(RunStatus::Completed, None))).unwrap();
                t.drain_streams(cx);
            }
            drop(tx);
            t.drain_streams(cx);
            assert!(fin(t, id) == 1 && !t.subscriptions.contains_key(id));
        });
    }
    let mut h = AppHarness::open();
    h.act(|t, cx| {
        let smp = t.store.api.samples(id, None).unwrap();
        t.store.samples.insert(id.into(), Load::Ready(smp));
        t.store.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        drop(t.add_run_stream(id));
        t.drain_streams(cx);
        assert!(t.store.samples_stale.contains(id) && t.samples_ready(id));
        t.ensure_samples(id, cx);
        assert!(!t.store.samples_stale.contains(id));
    });
    h.check(|t| matches!(t.store.logs.get(id), Some(Load::Ready(l)) if !l.lines.is_empty()));

    for fail_events in [true, false] {
        let (api, mut h) = AppHarness::open_mock();
        let all = h.act(|t, cx| {
            t.ensure_run_data(id, cx);
            t.store.api.metrics(id).unwrap().steps.len()
        });
        h.act(|t, cx| {
            let Load::Ready(d) = t.store.run_data.get_mut(id).unwrap() else { panic!("loaded") };
            d.edit_metrics(|m| m.steps = m.steps.iter().step_by(5).cloned().collect());
            if fail_events {
                t.run_item_mut(id).status = RunStatus::Running;
                api.fail_events_once();
            } else {
                api.fail_metrics_once();
            }
            drop(t.add_run_stream(id));
            t.drain_streams(cx);
        });
        h.act(|t, cx| {
            if fail_events {
                assert!(!t.subscriptions.contains_key(id) && fin(t, id) == 0);
            }
            t.refresh_runs(cx);
        });
        h.read(|t| {
            assert!(t.run_data_of(id).metrics().steps.len() == all && fin(t, id) == 1);
            assert!(t.stream_lost.is_empty() && t.history_retry.is_empty());
        });
    }
}

#[test]
fn window_activation_refreshes_dataset_page_cards_and_inspector_deferrals() {
    let held_before = |t: &mut FoloApp| {
        set_old_rev(t, "before");
        shift_box(t.imgs_mut(ID))
    };
    let shown =
        |t: &FoloApp| (t.imgs(ID).iter().find_map(|im| im.boxes.first()).map(|b| b.x1), t.imgs(ID).len());
    let read_again = |t: &FoloApp| !t.ds_recheck.contains(ID) && t.ds(ID).revision.is_none();
    let mid_read = |h: &mut AppHarness, api: &MockBackend| -> Held {
        let read = api.hold("dataset");
        away_and_back(h);
        h.wait_for_held(&read, true, "dataset read before inspector");
        h.update(|t, w, cx| t.open_inspector(ID.into(), 700, w, cx));
        read
    };
    let close_one = |h: &mut AppHarness, first: Held, second: Held| {
        h.update(|t, w, cx| t.close_inspector(w, cx));
        h.app.run_until_held(1);
        first.wait_held();
        h.settle_held(1);
        assert!(h.upd(|t| t.ds_reads.contains_key(ID)) && !second.is_held());
        h.release((first, second));
    };
    let sample_back = |h: &mut AppHarness| -> (f32, String) {
        let img = h.drive(|t, w, cx| {
            t.navigate(Route::Run("run_52e8".into()), w, cx);
            t.imgs(ID)[5].id.clone()
        });
        h.open_sample(ID, &img, "run_52e8");
        let now = h.act(|t, _| held_before(t));
        reenter(h);
        h.check(|t| t.ds_recheck.contains(ID) && shown(t) == (Some(now - 5.), 1000));
        (now, img)
    };

    let (_, mut h) = page(false);
    let now = h.act(|t, _| held_before(t));
    reenter(&mut h);
    h.check_eq(shown, (Some(now), 1000));

    for route in [Route::Overview, Route::Datasets] {
        let mut h = AppHarness::on(route);
        let now = h.act(|t, _| {
            set_old_rev(t, "before");
            shift_box(t.store.previews.get_mut(ID).and_then(|l| l.ready_mut()).unwrap())
        });
        reenter(&mut h);
        h.read(|t| {
            let prev = t.store.previews.get(ID).and_then(|l| l.ready()).unwrap();
            assert!(read_again(t) && prev.iter().find_map(|im| im.boxes.first()).map(|b| b.x1) == Some(now));
        });
    }

    let (api, mut h) = page(false);
    let now = h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 700, w, cx);
        held_before(t)
    });
    let (first, second) = (api.hold("dataset"), api.hold("dataset"));
    away_and_back(&mut h);
    h.settle_held(1);
    assert!(!h.upd(|t| t.ds_reads.contains_key(ID)) && !first.is_held());
    h.check(|t| (shown(t), t.insp().index) == ((Some(now - 5.), 1000), 700) && t.ds_recheck.contains(ID));
    close_one(&mut h, first, second);
    h.settle();
    h.check_eq(|t| shown(t).0, Some(now));

    let (api, mut h) = page(false);
    let now = h.act(|t, _| held_before(t));
    let read = mid_read(&mut h, &api);
    h.release_settle(read);
    h.check(|t| shown(t) == (Some(now - 5.), 1000) && t.insp().index == 700);
    h.close_inspector();
    h.check_eq(|t| shown(t).0, Some(now));

    let (api, mut h) = page(false);
    api.break_dataset(ID, "path_not_found", "moved away");
    let read = mid_read(&mut h, &api);
    h.release(read);
    let (first, second) = (api.hold("dataset"), api.hold("dataset"));
    h.settle_held(1);
    assert!(!h.upd(|t| t.ds_reads.contains_key(ID)) && !first.is_held());
    assert!(h.upd(|t| t.ds_ready(ID) && t.ds_recheck.contains(ID)));
    close_one(&mut h, first, second);
    h.check(|t| map_err(&t.store.dataset, ID) == Some("path_not_found"));

    let (_, mut h) = page(false);
    let (now, img) = h.drive(|t, w, cx| {
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        t.ds_recheck.insert(ID.into());
        (held_before(t), t.imgs(ID)[5].id.clone())
    });
    h.drive_settle(|t, w, cx| {
        t.open_sample(ID.into(), img, "run_52e8".into(), w, cx);
        assert!(t.ds_recheck.contains(ID) && !t.ds_reads.contains_key(ID));
    });
    h.check(|t| (t.insp().index, t.insp().want.as_deref(), shown(t)) == (5, None, (Some(now - 5.), 1000)));
    h.close_inspector();
    h.check(read_again);

    let (_, mut h) = page(false);
    let (now, img) = sample_back(&mut h);
    h.close_inspector();
    h.check(read_again);
    h.open_sample(ID, &img, "run_52e8");
    h.check(|t| (t.insp().index, t.insp().want.as_deref(), shown(t)) == (5, None, (Some(now), 1000)));

    let (_, mut h) = page(false);
    sample_back(&mut h);
    h.drive_settle(|t, w, cx| t.should_close_with(None, w, cx));
    h.check(|t| t.inspector.is_none() && t.confirm_close.is_some() && read_again(t));
}

#[test]
fn large_dataset_scroll_anchor_and_list_detail_tickets() {
    let val_page = || {
        let (api, mut h) = page(true);
        h.mutate_settle(|t| t.ds_split = Some(Split::Val));
        (api, h)
    };
    let ih = |t: &FoloApp| f32::from(t.grid_scroll.0.borrow().last_item_height.unwrap());
    let gy = |t: &FoloApp| f32::from(-t.grid_scroll.0.borrow().base_handle.offset().y);
    let set_gy = |t: &FoloApp, y: f32| t.grid_scroll.0.borrow().base_handle.set_offset(point(px(0.), -px(y)));
    fn row_img(t: &FoloApp, r: usize) -> &crate::api::ImageInfo {
        &t.imgs(ID)[t.filtered_indices(ID)[r * t.grid_cols()]]
    }
    let list_train = |t: &FoloApp, train: u64| {
        let mut l = t.ds_list().to_vec();
        l.iter_mut().find(|d| d.id == ID).unwrap().splits.train = train;
        l
    };
    let install = |t: &mut FoloApp, l: Vec<Dataset>, cx: &mut Context<FoloApp>| {
        let tk = t.list_tickets.ask();
        t.list_tickets.installed(List::Datasets, tk);
        t.install_datasets(l, tk, cx);
    };
    let anchor = |file: &str, fallback_row, intra_row, focus_from: Option<FocusHandle>| DatasetScrollAnchor {
        dataset: ID.into(),
        file: file.into(),
        split: Split::Val,
        fallback_row,
        intra_row,
        strategy: focus_from.is_some().then_some(ScrollStrategy::Center),
        pending_recheck: false,
        focus_from,
    };

    let (api, mut h) = val_page();
    let (saved_y, exp_file, exp_row) = h.act_frame(|t, cx| {
        let y = 6. * ih(t) + 37.;
        set_gy(t, y);
        set_old_rev(t, "before");
        cx.notify();
        (y, row_img(t, 6).file.clone(), 6usize)
    });
    let page1 = h.hold_two(&api, "images", true, away_and_back, "grid");
    h.frame();
    bounce(&mut h);
    h.app.run_until_held(1);
    h.settle_held(1);
    h.upd(|t| {
        let a = t.ds_scroll_anchor.as_ref().expect("scroll anchor survives");
        assert!(a.file == exp_file && a.split == Split::Val && !a.pending_recheck);
    });
    h.release_settle(page1);
    h.read(|t| {
        let y = gy(t);
        assert!(
            t.ds_scroll_anchor.is_none()
                && (y / ih(t)).floor() as usize == exp_row
                && (y - saved_y).abs() <= 2.
        );
    });

    let (insp_file, tile_id) = h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 37, w, cx);
        set_old_rev(t, "before-inspector");
        let m = t.filtered_image(ID, 37).unwrap();
        (m.file.clone(), m.id.clone())
    });
    reenter(&mut h);
    let (p0, p1) = (api.hold("images"), api.hold("images"));
    h.update(|t, w, cx| t.close_inspector(w, cx));
    h.wait_for_held(&p0, true, "inspector p0");
    h.upd(|t| {
        let a = t.ds_scroll_anchor.as_ref().unwrap();
        assert!(a.file == insp_file && a.focus_from.is_some());
    });
    drop(p0);
    h.wait_for_held(&p1, true, "inspector p1");
    h.release_settle(p1);
    h.check(|t| t.ds_scroll_anchor.is_none() && gy(t) > 100.);
    h.assert_focused(&format!("tile-{tile_id}"));

    h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 37, w, cx);
        set_old_rev(t, "before-palette");
    });
    reenter(&mut h);
    let pal_p1 =
        h.hold_two(&api, "images", true, |h| h.update(|t, w, cx| t.close_inspector(w, cx)), "palette");
    h.update(|t, w, cx| t.open_palette(w, cx));
    h.release_settle(pal_p1);
    assert!(h.is_input_focused(|t| t.pal().input.clone()));
    h.close_palette();

    let (api, mut h) = val_page();
    h.mutate_frame(|t| {
        set_gy(t, 6. * ih(t));
        set_old_rev(t, "before");
    });
    let page1 = h.hold_two(&api, "images", true, away_and_back, "search");
    h.frame();
    h.upd_cx(|t, cx| {
        assert!(t.ds_scroll_anchor.is_some());
        t.set_text(&t.ds_img_search, "val/", cx);
    });
    h.app.run_until_held(1);
    assert!(h.upd(|t| t.ds_scroll_anchor.is_none()));
    h.release_settle(page1);
    h.check_eq(gy, 0.);

    let (api, mut h) = page(true);
    h.mutate_settle(|t| (t.ds_img_dataset, t.ds_img_sort) = (Some(ID.into()), ImageSort::NameDesc));
    let (anchor_file, exp_row) = h.act_frame(|t, cx| {
        set_gy(t, 20. * ih(t));
        cx.notify();
        let m = row_img(t, 20);
        assert_eq!(m.split, Split::Train);
        (m.file.clone(), 20usize)
    });
    api.fail_images_from_with(super::data::IMAGE_PAGE, api_err("permission_denied", "lock"), false);
    h.act(|t, _| set_old_rev(t, "before"));
    reenter(&mut h);
    h.check(|t| {
        t.failed_image_page(ID).is_some() && t.ds_scroll_anchor.as_ref().unwrap().file == anchor_file
    });
    api.clear_fail_images();
    h.act_settle(|t, cx| t.retry_failed_image_page(ID, cx));
    h.read(|t| {
        let r = (gy(t) / ih(t)).round() as usize;
        assert!(
            t.ds_scroll_anchor.is_none()
                && (r, row_img(t, r).file.as_str()) == (exp_row, anchor_file.as_str())
        );
    });
    h.act_settle(|t, cx| t.set_text(&t.ds_img_search, "no-such-file-xyz", cx));
    h.mutate_settle(|t| {
        assert_eq!(t.filtered_indices(ID).len(), 0);
        t.ds_scroll_anchor = Some(anchor("deleted.jpg", 0, 0., None));
    });
    h.check(|t| t.ds_scroll_anchor.is_none());

    let (_, mut h) = val_page();
    let item_h = h.act_settle(|t, cx| {
        t.ds_scroll_anchor = Some(anchor("images/val/deleted_externally.jpg", 4, 12., None));
        cx.notify();
        ih(t)
    });
    h.read(|t| {
        let (y, max_y) = (gy(t), f32::from(t.grid_scroll.0.borrow().base_handle.max_offset().height));
        assert!(t.ds_scroll_anchor.is_none() && y > 0. && (y - (4. * item_h + 12.).min(max_y)).abs() <= 2.);
    });
    for (focus_back, file, stale_key) in [
        (false, "images/val/deleted_last.jpg", "tile-deleted-last"),
        (true, "images/val/deleted_other.jpg", "tile-deleted-other"),
    ] {
        let want_focus = h.drive_settle(|t, w, cx| {
            let rep = row_img(t, 2).id.clone();
            let stale = t.fh(stale_key, cx);
            if focus_back {
                t.focus_key("ds-back", w, cx);
            } else {
                w.focus(&stale);
            }
            t.ds_scroll_anchor = Some(anchor(file, 2, 0., Some(stale)));
            cx.notify();
            if focus_back { "ds-back".into() } else { format!("tile-{rep}") }
        });
        h.assert_focused(&want_focus);
    }

    let (api, mut h) = AppHarness::open_mock();
    h.nav(Route::Datasets);
    let (first, second) = (api.hold("datasets"), api.hold("datasets"));
    bounce(&mut h);
    h.wait_for_held(&first, true, "first datasets refresh");
    bounce(&mut h);
    h.upd_cx(|t, cx| t.poll_lists(cx));
    h.settle_held(1);
    assert!(!second.is_held());
    h.release_settle((first, second));
    h.act(|t, cx| {
        let list = t.ds_list().to_vec();
        let before = t.datasets_subtitle(&list);
        let mut updated = t.ds(ID).clone();
        updated.splits.train += 50;
        put_ds(t, updated);
        assert_ne!(before, t.datasets_subtitle(&list));

        let mut stale = t.ds(ID).clone();
        stale.splits.train = 111;
        put_ds(t, stale);
        let fresh = list_train(t, 777);
        install(t, fresh, cx);
        assert_eq!(t.effective_dataset(t.ds_list().iter().find(|d| d.id == ID).unwrap()).splits.train, 777);
    });

    let (api, mut h) = page(false);
    h.act_settle(|t, cx| {
        let mut d = t.ds(ID).clone();
        d.revision = Some("rev-1".into());
        t.sync_dataset_summary(&d);
        put_ds(t, d);
        assert!(t.store.dataset_summary(ID).and_then(|d| d.revision.as_ref()).is_none());
        t.poll_lists(cx);
    });
    h.check(|t| t.ds_ready(ID) && t.img_len(ID).is_some());

    let held = api.hold("dataset");
    h.upd_cx(|t, cx| {
        t.store.dataset.remove(ID);
        t.ensure_dataset_record(ID, cx);
    });
    h.wait_for_held(&held, false, "older detail");
    let expected = h.upd_cx(|t, cx| {
        let next = t.store.dataset_summary(ID).unwrap().splits.train + 123;
        let newer = list_train(t, next);
        install(t, newer, cx);
        t.store.dataset_summary(ID).unwrap().splits.train
    });
    h.release(held);
    h.check_eq(|t| t.effective_dataset(t.store.dataset_summary(ID).unwrap()).splits.train, expected);

    h.act(|t, cx| {
        let older_ticket = t.list_tickets.ask();
        let stale = list_train(t, 5);
        let newer_ticket = t.list_tickets.ask();
        let mut newer = t.store.dataset_summary(ID).unwrap().clone();
        newer.splits.train = 999;
        t.list_tickets.note_detail(ID, newer_ticket);
        t.sync_dataset_summary(&newer);
        put_ds(t, newer);
        t.install_datasets(stale, older_ticket, cx);
        assert_eq!(
            (t.ds(ID).splits.train, t.store.dataset_summary(ID).map(|d| d.splits.train)),
            (999, Some(999))
        );
    });
}

const RUN: &str = "run_a19f";

fn cloud_phase(t: &FoloApp, phase: CloudPhase) -> RunEvent {
    RunEvent::Cloud(Box::new(RunCloud { phase, ..t.run_of("run_c1d0").cloud.clone().unwrap() }))
}

/// A cloud run loses its worker while its page is open. The mock's history is what the server then holds.
#[test]
fn a_cloud_run_that_goes_back_loads_its_history_again() {
    const LOST: f32 = 77.;
    let shown = |t: &FoloApp| {
        let m = t.run_data_of(RUN).metrics();
        let steps: Vec<_> = m.steps.iter().map(|s| (s.step, s.loss.total)).collect();
        (steps, m.epochs.iter().map(|e| (e.epoch, e.val.map50)).collect::<Vec<_>>())
    };
    let loading = |t: &FoloApp| matches!(t.store.run_data.get(RUN), Some(Load::Loading));

    let api = Arc::new(MockBackend::with_cloud_runs(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    h.nav(Route::Run(RUN.into()));
    let tx = h.act(|t, _| t.add_run_stream(RUN));
    let server = h.read(shown);
    let last = h.read(|t| *t.run_data_of(RUN).last_step().unwrap());
    let step = |n: u64, total: f32| {
        RunEvent::Step(Step { step: last.step + n, loss: Loss { total, ..last.loss }, ..last })
    };
    let hold_lost_attempt = |t: &mut FoloApp| {
        let Some(Load::Ready(d)) = t.store.run_data.get_mut(RUN) else { panic!("loaded") };
        d.edit_metrics(|m| {
            m.steps.iter_mut().rev().take(20).for_each(|s| s.loss.total = LOST);
            m.epochs.last_mut().unwrap().val.map50 = LOST;
        });
    };
    h.act(|t, cx| {
        hold_lost_attempt(t);
        let samples = t.store.api.samples("run_52e8", None).unwrap();
        t.store.samples.insert(RUN.into(), Load::Ready(samples));
        for ev in
            [cloud_phase(t, CloudPhase::Training), step(1, LOST), cloud_phase(t, CloudPhase::Provisioning)]
        {
            tx.send(ev).unwrap();
        }
        assert!(!t.store.samples_stale.contains(RUN));
        t.drain_streams(cx);
        assert!(t.store.samples_stale.contains(RUN), "the pictures of the lost epochs are gone");
    });
    assert_eq!(h.read(shown), server, "the lost attempt is gone");

    // Every cost update repeats the phase. The new attempt goes on from there.
    h.act(|t, cx| {
        tx.send(cloud_phase(t, CloudPhase::Provisioning)).unwrap();
        t.drain_streams(cx);
        assert!(!loading(t), "one load is enough");
        tx.send(cloud_phase(t, CloudPhase::Training)).unwrap();
        tx.send(step(1, 5.)).unwrap();
        t.drain_streams(cx);
        assert_eq!(shown(t).0.last(), Some(&(last.step + 1, 5.)));
    });

    // Lost once more, while an answer from before is still on its way.
    let old = api.hold("metrics run_a19f");
    h.step_cx(1, |t, cx| {
        t.store.run_data.remove(RUN);
        t.ensure_run_data(RUN, cx);
    });
    h.wait_for_held(&old, false, "the first answer");
    h.step_cx(1, |t, cx| {
        tx.send(step(1, LOST)).unwrap();
        tx.send(cloud_phase(t, CloudPhase::Provisioning)).unwrap();
        t.drain_streams(cx);
    });
    drop(old);
    assert_eq!(h.read(shown), server, "nothing streamed before the loss comes back");

    // A new connection does not know what the last one said: the run may have trained in between.
    drop(tx);
    h.act(|t, cx| t.drain_streams(cx));
    let tx = h.act(|t, _| t.add_run_stream(RUN));
    h.act(|t, cx| {
        hold_lost_attempt(t);
        tx.send(cloud_phase(t, CloudPhase::Provisioning)).unwrap();
        t.drain_streams(cx);
    });
    assert_eq!(h.read(shown), server, "lost again after a reconnect");
}

/// A picked epoch can show pictures of the lost attempt too, whether the app saw the loss or was not connected.
#[test]
fn a_picked_epoch_is_loaded_again_or_given_up_when_its_run_goes_back() {
    for seen in [true, false] {
        for after_checkpoint in [-1, 0, 1] {
            let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4200, true)));
            h.nav(Route::Run(RUN.into()));
            let tx = h.act(|t, _| t.add_run_stream(RUN));
            let checkpoint = h.read(|t| t.run_data_of(RUN).last_epoch().unwrap().epoch);
            let pick = checkpoint.checked_add_signed(after_checkpoint).unwrap();
            h.act_settle(|t, cx| {
                let Some(Load::Ready(d)) = t.store.run_data.get_mut(RUN) else { panic!("loaded") };
                d.edit_metrics(|m| {
                    let last = m.epochs.last().unwrap().clone();
                    m.epochs.extend([1, 2].map(|n| Epoch { epoch: checkpoint + n, ..last.clone() }));
                });
                t.sample_epoch = Some(pick);
                let lost = RunSamples { epoch: 99, samples: Vec::new() };
                t.store.samples.insert(RUN.into(), Load::Ready(lost));
                let on_its_way = t.history_ticket(RUN, "samples");
                if seen {
                    tx.send(cloud_phase(t, CloudPhase::Provisioning)).unwrap();
                } else {
                    drop(tx);
                }
                t.drain_streams(cx);
                if seen {
                    let ticket = t.history_tickets.get(&(RUN.to_string(), "samples"));
                    assert_ne!(ticket, Some(&on_its_way), "an answer from before the loss");
                }
            });
            let stays = (pick <= checkpoint).then_some(pick);
            h.check_eq(
                |t| (t.sample_epoch, t.store.samples[RUN].ready().map(|s| s.epoch)),
                (stays, Some(pick.min(checkpoint))),
            );
        }
    }
}

/// The server cuts its history before it answers a resume. What it sends after that counts in full.
#[test]
fn a_resumed_run_shows_the_steps_of_its_unfinished_epoch() {
    let shown = |t: &FoloApp| t.run_data_of(RUN).metrics().steps.iter().map(|s| s.step).collect::<Vec<_>>();
    let mut h = AppHarness::open_with(Arc::new(MockBackend::with_cloud_runs(4250, true)));
    h.nav(Route::Run(RUN.into()));
    let server = h.read(shown);
    h.check(|t| {
        let d = t.run_data_of(RUN);
        d.last_epoch().unwrap().epoch < d.last_step().unwrap().epoch
    });

    h.act(|t, cx| {
        let on_their_way = ["metrics", "logs", "samples"].map(|what| (what, t.history_ticket(RUN, what)));
        t.follow_resumed(t.run_of(RUN).clone(), cx);
        for (what, ticket) in on_their_way {
            let now = t.history_tickets.get(&(RUN.to_string(), what));
            assert_ne!(now, Some(&ticket), "an answer with {what} from before the resume");
        }
        t.ensure_run_data(RUN, cx);
    });
    assert_eq!(h.read(shown), server, "after the resume");

    h.act(|t, cx| {
        drop(t.add_run_stream(RUN));
        t.drain_streams(cx);
    });
    assert_eq!(h.read(shown), server, "after a reconnect");
    h.act(|t, cx| {
        let tx = t.add_run_stream(RUN);
        tx.send(cloud_phase(t, CloudPhase::Provisioning)).unwrap();
        t.drain_streams(cx);
    });
    assert_eq!(h.read(shown), server, "after a lost machine");
}

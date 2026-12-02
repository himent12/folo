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
use super::test_helpers::{AppHarness, down_err, is_ready, mock};
use super::{Connector, FoloApp, Reason, Route, ServerMode};
use crate::api::http::{HttpBackend, Probe, Spawned};
use crate::api::mock::{Held, MockBackend};
use crate::api::{ApiError, Backend, Dataset, ImageInfo, RunEvent, RunLogs, RunStatus, Split, StatusEvent};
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
    h.drive(move |t, _, cx| {
        t.connector = c;
        t.set_text(&t.server_url, url, cx);
        t.switch_source(ServerMode::Local, cx);
    });
}
fn url_text(h: &mut AppHarness) -> String {
    h.text_of(|t| t.server_url.clone())
}
fn lose_server(local: Option<&str>, c: Connector) -> AppHarness {
    let mut h = AppHarness::open();
    let local = local.map(str::to_string);
    h.drive(move |t, _, cx| {
        (t.connector, t.server_mode, t.local_url) = (c, ServerMode::Local, local);
        t.set_text(&t.server_url, OLD, cx);
        (t.store.api, t.store.system) = (failing(""), Load::Idle);
        t.ensure_core(cx);
    });
    h
}
fn refresh(h: &mut AppHarness) {
    h.drive(|t, _, cx| {
        t.store.system = Load::Idle;
        t.ensure_core(cx);
    });
}
fn finished_toasts(t: &FoloApp, id: &str) -> usize {
    let title = format!("{} finished", t.store.run(id).unwrap().name);
    t.toasts.iter().filter(|x| x.title.as_ref() == title).count()
}
fn recover_after_outage<R>(seed: impl FnOnce(&mut FoloApp, &ApiError) -> R) -> (AppHarness, R) {
    let mut h = AppHarness::open();
    let down = down_err();
    let out = h.drive(|t, _, cx| {
        t.store.health = Load::Failed(down.clone());
        let out = seed(t, &down);
        t.store.system = Load::Idle;
        t.ensure_core(cx);
        out
    });
    (h, out)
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
fn set_old_rev(t: &mut FoloApp, rev: &str) {
    let mut old = t.ds(ID).clone();
    old.revision = Some(rev.into());
    t.store.dataset.insert(ID.into(), Load::Ready(old));
}
fn shift_box(imgs: &mut [ImageInfo]) -> f32 {
    let b = imgs.iter_mut().find_map(|im| im.boxes.first_mut()).expect("a box");
    (b.x1, b.x2) = (b.x1 - 5., b.x2 - 5.);
    b.x1 + 5.
}
fn held_from_before(t: &mut FoloApp) -> f32 {
    set_old_rev(t, "before");
    shift_box(t.imgs_mut(ID))
}
fn shown(t: &FoloApp) -> (Option<f32>, usize) {
    let list = t.imgs(ID);
    (list.iter().find_map(|im| im.boxes.first()).map(|b| b.x1), list.len())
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
fn reading(h: &mut AppHarness) -> bool {
    h.update(|t, _, _| t.ds_reads.contains_key(ID))
}
fn read_again(t: &FoloApp) -> bool {
    !t.ds_recheck.contains(ID)
        && t.store.dataset.get(ID).and_then(|l| l.ready()).is_some_and(|d| d.revision.is_none())
}
fn grid_item_h(t: &FoloApp) -> f32 {
    f32::from(t.grid_scroll.0.borrow().last_item_height.expect("row height"))
}
fn grid_y(t: &FoloApp) -> f32 {
    f32::from(-t.grid_scroll.0.borrow().base_handle.offset().y)
}
fn set_grid_y(t: &FoloApp, y: f32) {
    t.grid_scroll.0.borrow().base_handle.set_offset(point(px(0.), -px(y)));
}
fn list_with_train(t: &FoloApp, train: u64) -> Vec<Dataset> {
    let mut list = t.ds_list().to_vec();
    list.iter_mut().find(|d| d.id == ID).unwrap().splits.train = train;
    list
}
fn install_list(t: &mut FoloApp, list: Vec<Dataset>, cx: &mut Context<FoloApp>) {
    let ticket = t.list_tickets.ask();
    t.list_tickets.installed(List::Datasets, ticket);
    t.install_datasets(list, ticket, cx);
}
fn mk_anchor(
    file: &str,
    fallback_row: usize,
    intra_row: f32,
    focus_from: Option<FocusHandle>,
) -> DatasetScrollAnchor {
    let strategy = focus_from.is_some().then_some(ScrollStrategy::Center);
    DatasetScrollAnchor {
        dataset: ID.into(),
        file: file.into(),
        split: Split::Val,
        fallback_row,
        intra_row,
        strategy,
        pending_recheck: false,
        focus_from,
    }
}
fn open_inspector_mid_read(h: &mut AppHarness, api: &MockBackend) -> Held {
    let read = api.hold("dataset");
    away_and_back(h);
    h.wait_for_held(&read, true, "dataset read before inspector");
    h.update(|t, w, cx| t.open_inspector(ID.into(), 700, w, cx));
    read
}
fn close_triggers_single_read(h: &mut AppHarness, first: Held, second: Held) {
    h.update(|t, w, cx| t.close_inspector(w, cx));
    h.app.run_until_held(1);
    first.wait_held();
    h.settle_held(1);
    assert!(reading(h) && !second.is_held());
    h.release((first, second));
}
fn assert_insp_shown(h: &mut AppHarness, idx: usize, x1: f32) {
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert_eq!((i.index, i.want.as_deref(), shown(t)), (idx, None, (Some(x1), 1000)));
    });
}
fn sample_open_when_back(h: &mut AppHarness) -> (f32, String) {
    let img = h.drive(|t, w, cx| {
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        t.imgs(ID)[5].id.clone()
    });
    let again = img.clone();
    h.drive_settle(|t, w, cx| t.open_sample(ID.into(), again, "run_52e8".into(), w, cx));
    let now = h.drive(|t, _, _| held_from_before(t));
    reenter(h);
    h.check(|t| t.ds_recheck.contains(ID) && shown(t) == (Some(now - 5.), 1000));
    (now, img)
}

#[test]
fn typed_address_connect_fallback_lost_server_recovery_and_data_dir_matching() {
    let mut h = AppHarness::open();
    connect_url(&mut h, conn(|_| Probe::Nothing, found_local, demo), "http://127.0.0.1:1");
    assert_eq!((url_text(&mut h), h.read(|t| t.local_url.clone())), (LOCAL.into(), Some(LOCAL.into())));
    assert!(h.toast_titles().contains(&"Nothing answered at 127.0.0.1:1".into()));

    let (start_page, page_n) = counting_start!();
    let mut h = AppHarness::open();
    let sub = "http://127.0.0.1:4100/subpath";
    connect_url(&mut h, conn(|_| Probe::Answered, start_page, demo), sub);
    assert_eq!((page_n.load(Ordering::SeqCst), url_text(&mut h)), (0, sub.into()));
    h.drive(|t, _, cx| {
        assert_eq!((t.connected_url.as_deref(), t.local_url.as_deref()), (Some(sub), None));
        assert!(!t.toasts.iter().any(|x| x.title.starts_with("Nothing answered")));
        t.autoconnect("http://127.0.0.1:7878".into(), true, Reason::Launch, cx);
    });
    assert_eq!((page_n.load(Ordering::SeqCst), h.read(|t| t.local_url.clone())), (1, Some(LOCAL.into())));

    let (start_remote, remote_n) = counting_start!();
    let mut h = AppHarness::open();
    connect_url(&mut h, conn(|_| Probe::Nothing, start_remote, demo), "http://192.168.9.9:7878");
    assert_eq!((remote_n.load(Ordering::SeqCst), url_text(&mut h)), (0, "http://192.168.9.9:7878".into()));
    h.check_eq(|t| (t.local_url.clone(), t.server_mode), (None, ServerMode::Local));

    let (start, bad_n) = counting_start!();
    for typed in ["http://127.0.0.1:99999", "localhost:abc", "http://[::1]:0"] {
        let mut h = AppHarness::open();
        h.check(|t| t.spawn_server);
        connect_url(&mut h, conn(|_| Probe::Nothing, start, |u| Arc::new(HttpBackend::new(u))), typed);
        assert_eq!((bad_n.load(Ordering::SeqCst), url_text(&mut h)), (0, typed.into()));
        h.drive(|t, _, cx| {
            assert_eq!((t.local_url.as_deref(), t.connected_url.as_deref()), (None, Some(typed)));
            assert!(t.store.api.health().unwrap_err().is_bad_address());
            t.ensure_core(cx);
        });
        h.check(|t| t.store.unreachable() && t.store.bad_address() && !t.lost_banner_shown());
    }

    let mut h = lose_server(Some(OLD), conn(|_| Probe::Nothing, found_local, demo));
    assert_eq!(url_text(&mut h), LOCAL);
    h.check(|t| {
        t.local_url.as_deref() == Some(LOCAL) && !t.store.unreachable() && t.has_toast("folo serve stopped")
    });

    for (local, probe, want_url, want_local, want_unreach) in [
        (Some(OLD), (|_| Probe::Folo) as fn(&str) -> Probe, OLD, Some(OLD), false),
        (Some(LOCAL), |_| Probe::Nothing, OLD, Some(LOCAL), false),
        (None, |_| Probe::Nothing, OLD, None, true),
    ] {
        let mut h = lose_server(local, conn(probe, found_local, demo));
        assert_eq!(url_text(&mut h), want_url);
        h.check(|t| {
            t.backend_gen == 0
                && t.connecting.is_none()
                && t.local_url.as_deref() == want_local
                && if want_unreach {
                    t.store.unreachable()
                } else {
                    !t.hold_loading && !t.has_toast("folo serve stopped")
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
    for expected in [1, 1, 2] {
        refresh(&mut h);
        assert_eq!(FAILED_STARTS.load(Ordering::SeqCst), expected);
    }
    h.read(|t| {
        assert_eq!((t.local_url.as_deref(), t.backend_gen, t.recover_wait), (Some(OLD), 0, 4));
        assert!(t.connecting.is_none());
        assert_eq!(t.toasts.iter().filter(|x| x.title.as_ref() == "Couldn't start folo serve").count(), 1);
    });
    let mut h = AppHarness::open();
    h.drive(|t, _, _| (t.recover_tries, t.recover_wait) = (3, 7));
    refresh(&mut h);
    h.check_eq(|t| (t.recover_tries, t.recover_wait), (0, 0));

    assert!(
        same_server("localhost:4100", "http://127.0.0.1:4100/")
            && same_server("http://[::1]:4100", "127.0.0.1:4100")
    );
    assert!(
        !same_server("localhost:4100", "127.0.0.1:4101")
            && !same_server("http://192.168.9.9:4100", "127.0.0.1:4100")
    );
    assert!(
        same_dir("D:/folo/data/", "D:/folo/data")
            && same_dir("D:/Data", r"d:\data") == cfg!(windows)
            && !same_dir("D:/data", "D:/other")
    );
    let variant = if cfg!(windows) { "D:/Data/" } else { "D:/data/" };
    let mut h = AppHarness::open();
    h.drive(|t, _, _| {
        (t.server_mode, t.local_url) = (ServerMode::Local, Some(LOCAL.into()));
        assert_eq!(t.local_dir, None);
        t.note_data_dir(Some("D:/data"));
        assert_eq!(t.local_dir.as_deref(), Some("D:/data"));
        t.note_data_dir(Some(variant));
        assert_eq!(t.local_url.as_deref(), Some(LOCAL));
        t.note_data_dir(Some("D:/other"));
        assert_eq!((t.local_url.as_deref(), t.local_dir.as_deref()), (None, Some("D:/data")));
    });
    connect_url(&mut h, conn(|_| Probe::Folo, found_local, demo), "127.0.0.1:4100");
    h.drive(|t, _, _| {
        assert_eq!(t.local_url, None);
        for d in ["D:/data", variant] {
            t.note_data_dir(Some(d));
            assert_eq!(t.local_url.as_deref(), Some("127.0.0.1:4100"));
        }
    });
    for (url, dir) in [("127.0.0.1:4100", "D:/other"), ("http://192.168.9.9:7878", "D:/data")] {
        connect_url(&mut h, conn(|_| Probe::Folo, found_local, demo), url);
        h.drive(|t, _, _| {
            t.note_data_dir(Some(dir));
            assert_eq!((t.local_url.as_deref(), t.local_dir.as_deref()), (None, Some("D:/data")));
        });
    }

    const BAD_BIN: &str = "FOLO_BIN names D:\\nope\\folo.exe, which isn't a file";
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        t.connector = conn(|_| Probe::Nothing, |_| Err(BAD_BIN.into()), failing);
        t.autoconnect("http://127.0.0.1:1".into(), true, Reason::Launch, cx);
    });
    h.ensure_core();
    h.check(|t| t.start_error.as_deref() == Some(BAD_BIN) && t.store.unreachable());

    assert_eq!(
        (super::render::lost_text(false), super::render::lost_text(true)),
        ("Can't reach folo serve, retrying…", "Lost connection to folo serve, retrying…")
    );
    let mut h = AppHarness::open();
    h.check(|t| t.reached);
    h.drive(|t, _, cx| t.set_backend(failing(""), ServerMode::Local, cx));
    h.ensure_core();
    h.check(|t| t.store.unreachable() && t.lost_banner_shown() && !t.reached);

    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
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
    h.drive(|t, _, cx| t.set_mock_backend(ServerMode::Local, cx));
    h.ensure_core();
    h.drive(|t, _, _| {
        assert_eq!(t.store.last_gpu_count.map(|n| n > 0), Some(true));
        t.store.system = Load::Loading;
        assert_eq!(t.nr_no_gpu(), None);
    });
}

#[test]
fn outage_recovery_and_run_stream_silent_end_and_lost_stream_recovery() {
    let (mut h, ()) = recover_after_outage(|t, down| {
        (t.store.datasets, t.store.models, t.store.runs) =
            (Load::Failed(down.clone()), Load::Failed(down.clone()), Load::Failed(down.clone()));
    });
    h.check(|t| {
        !t.store.unreachable()
            && [
                t.store.datasets.ready().is_some(),
                t.store.models.ready().is_some(),
                t.store.runs.ready().is_some(),
            ]
            .into_iter()
            .all(|ok| ok)
    });

    let bkey = ("bench".to_string(), "entry".to_string());
    let (mut h, (ds, rid)) = recover_after_outage(|t, down| {
        let (ds, rid) = (t.ds_list()[0].id.clone(), t.run_list()[0].id.clone());
        let smp = t.store.api.samples(&rid, None).unwrap();
        t.store.dataset.insert(ds.clone(), Load::Failed(down.clone()));
        t.store.samples.insert(rid.clone(), Load::Ready(smp));
        t.store.samples_refresh_error.insert(rid.clone(), down.clone());
        t.bench.list = Load::Failed(down.clone());
        t.bench.results.insert(bkey.clone(), Load::Failed(down.clone()));
        (ds, rid)
    });
    h.drive(|t, _, cx| {
        assert!(
            !t.store.unreachable() && t.bench.list.error().is_none() && !t.bench.results.contains_key(&bkey)
        );
        assert!(!t.store.samples_refresh_error.contains_key(&rid) && t.store.samples_stale.contains(&rid));
        t.ensure_dataset(&ds, cx);
    });
    h.check(|t| is_ready(&t.store.dataset, &ds));

    let mut h = AppHarness::open();
    let ds = h.drive(|t, _, cx| {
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
    h.drive(|t, _, cx| {
        assert!(t.store.dataset.get(&ds).is_none_or(|l| l.error().is_none()));
        t.ensure_dataset(&ds, cx);
    });
    h.check(|t| is_ready(&t.store.dataset, &ds));

    let id = "run_52e8";
    for send_done in [false, true] {
        let mut h = AppHarness::open();
        h.drive(|t, _, cx| {
            assert!(!t.store.run(id).unwrap().status.is_active());
            let tx = t.add_run_stream(id);
            if send_done {
                tx.send(RunEvent::Status(StatusEvent::new(RunStatus::Completed, None))).unwrap();
                t.drain_streams(cx);
            }
            drop(tx);
            t.drain_streams(cx);
            assert!(finished_toasts(t, id) == 1 && !t.subscriptions.contains_key(id));
        });
    }
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        let samples = t.store.api.samples(id, None).unwrap();
        t.store.samples.insert(id.into(), Load::Ready(samples));
        t.store.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        drop(t.add_run_stream(id));
        t.drain_streams(cx);
        assert!(t.store.samples_stale.contains(id) && is_ready(&t.store.samples, id));
        t.ensure_samples(id, cx);
        assert!(!t.store.samples_stale.contains(id));
    });
    h.check(|t| matches!(t.store.logs.get(id), Some(Load::Ready(l)) if !l.lines.is_empty()));

    for fail_events in [true, false] {
        let (api, mut h) = AppHarness::open_mock();
        let all = h.drive(|t, _, cx| {
            t.ensure_run_data(id, cx);
            t.store.api.metrics(id).unwrap().steps.len()
        });
        h.drive(|t, _, cx| {
            let Load::Ready(d) = t.store.run_data.get_mut(id).unwrap() else { panic!("loaded") };
            d.metrics.steps = d.metrics.steps.iter().step_by(5).cloned().collect();
            if fail_events {
                t.run_item_mut(id).status = RunStatus::Running;
                api.fail_events_once();
            } else {
                api.fail_metrics_once();
            }
            drop(t.add_run_stream(id));
            t.drain_streams(cx);
        });
        h.drive(|t, _, cx| {
            if fail_events {
                assert!(!t.subscriptions.contains_key(id) && finished_toasts(t, id) == 0);
            }
            t.refresh_runs(cx);
        });
        h.check(|t| {
            t.run_data_of(id).metrics.steps.len() == all
                && finished_toasts(t, id) == 1
                && t.stream_lost.is_empty()
                && t.history_retry.is_empty()
        });
    }
}

#[test]
fn window_activation_refreshes_dataset_page_cards_and_inspector_deferrals() {
    let (_, mut h) = page(false);
    let now = h.drive(|t, _, _| held_from_before(t));
    reenter(&mut h);
    h.check_eq(shown, (Some(now), 1000));

    for route in [Route::Overview, Route::Datasets] {
        let mut h = AppHarness::open();
        h.nav(route);
        let now = h.drive(|t, _, _| {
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
        held_from_before(t)
    });
    let (first, second) = (api.hold("dataset"), api.hold("dataset"));
    away_and_back(&mut h);
    h.settle_held(1);
    assert!(!reading(&mut h) && !first.is_held());
    h.check(|t| {
        (shown(t), t.inspector.as_ref().map(|i| i.index)) == ((Some(now - 5.), 1000), Some(700))
            && t.ds_recheck.contains(ID)
    });
    close_triggers_single_read(&mut h, first, second);
    h.settle();
    h.check_eq(|t| shown(t).0, Some(now));

    let (api, mut h) = page(false);
    let now = h.drive(|t, _, _| held_from_before(t));
    let read = open_inspector_mid_read(&mut h, &api);
    h.release_settle(read);
    h.check(|t| shown(t) == (Some(now - 5.), 1000) && t.inspector.as_ref().map(|i| i.index) == Some(700));
    h.close_inspector();
    h.check_eq(|t| shown(t).0, Some(now));

    let (api, mut h) = page(false);
    api.break_dataset(ID, "path_not_found", "moved away");
    let read = open_inspector_mid_read(&mut h, &api);
    h.release(read);
    let (first, second) = (api.hold("dataset"), api.hold("dataset"));
    h.settle_held(1);
    assert!(!reading(&mut h) && !first.is_held());
    assert!(h.update(|t, _, _| is_ready(&t.store.dataset, ID) && t.ds_recheck.contains(ID)));
    close_triggers_single_read(&mut h, first, second);
    h.check_eq(
        |t| t.store.dataset.get(ID).and_then(|l| l.error()).map(|e| e.code.clone()),
        Some("path_not_found".into()),
    );

    let (_, mut h) = page(false);
    let (now, img) = h.drive(|t, w, cx| {
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        t.ds_recheck.insert(ID.into());
        (held_from_before(t), t.imgs(ID)[5].id.clone())
    });
    h.drive_settle(|t, w, cx| {
        t.open_sample(ID.into(), img, "run_52e8".into(), w, cx);
        assert!(t.ds_recheck.contains(ID) && !t.ds_reads.contains_key(ID));
    });
    assert_insp_shown(&mut h, 5, now - 5.);
    h.close_inspector();
    h.check(read_again);

    let (_, mut h) = page(false);
    let (now, img) = sample_open_when_back(&mut h);
    h.close_inspector();
    h.check(read_again);
    h.drive_settle(|t, w, cx| t.open_sample(ID.into(), img, "run_52e8".into(), w, cx));
    assert_insp_shown(&mut h, 5, now);

    let (_, mut h) = page(false);
    sample_open_when_back(&mut h);
    h.drive_settle(|t, w, cx| t.should_close_with(None, w, cx));
    h.check(|t| t.inspector.is_none() && t.confirm_close.is_some() && read_again(t));
}

#[test]
fn large_dataset_scroll_anchor_and_list_detail_tickets() {
    let (api, mut h) = page(true);
    h.notify_settle(|t, _| t.ds_split = Some(Split::Val));

    let (saved_y, expected_file, expected_row) = h.drive_frame(|t, _, cx| {
        let (cols, want_row) = (t.grid_cols(), 6usize);
        let want_y = want_row as f32 * grid_item_h(t) + 37.;
        set_grid_y(t, want_y);
        set_old_rev(t, "before");
        cx.notify();
        (want_y, t.imgs(ID)[t.filtered_indices(ID)[want_row * cols]].file.clone(), want_row)
    });

    let page1 = h.hold_two(&api, "images", true, away_and_back, "grid");
    h.frame();
    bounce(&mut h);
    h.app.run_until_held(1);
    h.settle_held(1);
    h.update(|t, _, _| {
        let a = t.ds_scroll_anchor.as_ref().expect("scroll anchor survives");
        assert!(a.file == expected_file && a.split == Split::Val && !a.pending_recheck);
    });
    h.release_settle(page1);
    h.check(|t| {
        let y = grid_y(t);
        t.ds_scroll_anchor.is_none()
            && (y / grid_item_h(t)).floor() as usize == expected_row
            && (y - saved_y).abs() <= 2.0
    });

    let (inspected_file, tile_id) = h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 37, w, cx);
        set_old_rev(t, "before-inspector");
        let m = t.filtered_image(ID, 37).unwrap();
        (m.file.clone(), m.id.clone())
    });
    reenter(&mut h);
    let (p0, p1) = (api.hold("images"), api.hold("images"));
    h.update(|t, w, cx| t.close_inspector(w, cx));
    h.wait_for_held(&p0, true, "inspector p0");
    h.update(|t, _, _| {
        let a = t.ds_scroll_anchor.as_ref().unwrap();
        assert!(a.file == inspected_file && a.focus_from.is_some());
    });
    drop(p0);
    h.wait_for_held(&p1, true, "inspector p1");
    h.release_settle(p1);
    assert!(
        h.read(|t| t.ds_scroll_anchor.is_none() && grid_y(t) > 100.)
            && h.is_focused(&format!("tile-{tile_id}"))
    );

    h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 37, w, cx);
        set_old_rev(t, "before-palette");
    });
    reenter(&mut h);
    let pal_p1 =
        h.hold_two(&api, "images", true, |h| h.update(|t, w, cx| t.close_inspector(w, cx)), "palette");
    h.update(|t, w, cx| t.open_palette(w, cx));
    h.release_settle(pal_p1);
    assert!(h.is_input_focused(|t| t.palette.as_ref().unwrap().input.clone()));
    h.close_palette();

    let (api, mut h) = page(true);
    h.notify_settle(|t, _| t.ds_split = Some(Split::Val));
    h.notify_frame(|t, _| {
        set_grid_y(t, 6. * grid_item_h(t));
        set_old_rev(t, "before");
    });
    let page1 = h.hold_two(&api, "images", true, away_and_back, "search");
    h.frame();
    h.update(|t, _, cx| {
        assert!(t.ds_scroll_anchor.is_some());
        t.set_text(&t.ds_img_search, "val/", cx);
    });
    h.app.run_until_held(1);
    assert!(h.update(|t, _, _| t.ds_scroll_anchor.is_none()));
    h.release_settle(page1);
    h.check_eq(grid_y, 0.);

    let (api, mut h) = page(true);
    h.notify_settle(|t, _| (t.ds_img_dataset, t.ds_img_sort) = (Some(ID.into()), ImageSort::NameDesc));
    let (anchor_file, expected_row) = h.drive_frame(|t, _, cx| {
        let (cols, row) = (t.grid_cols(), 20usize);
        set_grid_y(t, row as f32 * grid_item_h(t));
        cx.notify();
        let meta = &t.imgs(ID)[t.filtered_indices(ID)[row * cols]];
        assert_eq!(meta.split, Split::Train);
        (meta.file.clone(), row)
    });
    api.fail_images_from_with(super::data::IMAGE_PAGE, ApiError::new("permission_denied", "lock"), false);
    h.drive(|t, _, _| set_old_rev(t, "before"));
    reenter(&mut h);
    h.check(|t| {
        t.failed_image_page(ID).is_some() && t.ds_scroll_anchor.as_ref().unwrap().file == anchor_file
    });
    api.clear_fail_images();
    h.drive_settle(|t, _, cx| t.retry_failed_image_page(ID, cx));
    h.read(|t| {
        let row = (grid_y(t) / grid_item_h(t)).round() as usize;
        let f = t.imgs(ID)[t.filtered_indices(ID)[row * t.grid_cols()]].file.as_str();
        assert!(t.ds_scroll_anchor.is_none() && (row, f) == (expected_row, anchor_file.as_str()));
    });
    h.drive_settle(|t, _, cx| t.set_text(&t.ds_img_search, "no-such-file-xyz", cx));
    h.notify_settle(|t, _| {
        assert_eq!(t.filtered_indices(ID).len(), 0);
        t.ds_scroll_anchor = Some(mk_anchor("deleted.jpg", 0, 0., None));
    });
    h.check(|t| t.ds_scroll_anchor.is_none());

    let (_, mut h) = page(true);
    h.notify_settle(|t, _| t.ds_split = Some(Split::Val));
    let item_h = h.drive_settle(|t, _, cx| {
        t.ds_scroll_anchor = Some(mk_anchor("images/val/deleted_externally.jpg", 4, 12., None));
        cx.notify();
        grid_item_h(t)
    });
    h.read(|t| {
        let (y, max_y) = (grid_y(t), f32::from(t.grid_scroll.0.borrow().base_handle.max_offset().height));
        assert!(t.ds_scroll_anchor.is_none() && y > 0. && (y - (4. * item_h + 12.).min(max_y)).abs() <= 2.0);
    });
    for (focus_back, file, stale_key) in [
        (false, "images/val/deleted_last.jpg", "tile-deleted-last"),
        (true, "images/val/deleted_other.jpg", "tile-deleted-other"),
    ] {
        let want_focus = h.drive_settle(|t, w, cx| {
            let rep = t.imgs(ID)[t.filtered_indices(ID)[2 * t.grid_cols()]].id.clone();
            let stale = t.fh(stale_key, cx);
            if focus_back {
                t.focus_key("ds-back", w, cx);
            } else {
                w.focus(&stale);
            }
            t.ds_scroll_anchor = Some(mk_anchor(file, 2, 0., Some(stale)));
            cx.notify();
            if focus_back { "ds-back".into() } else { format!("tile-{rep}") }
        });
        assert!(h.is_focused(&want_focus));
    }

    // List/detail ticket ordering & deduplicated refresh.
    let (api, mut h) = AppHarness::open_mock();
    h.nav(Route::Datasets);
    let (first, second) = (api.hold("datasets"), api.hold("datasets"));
    bounce(&mut h);
    h.wait_for_held(&first, true, "first datasets refresh");
    bounce(&mut h);
    h.update(|t, _, cx| t.poll_lists(cx));
    h.settle_held(1);
    assert!(!second.is_held());
    h.release_settle((first, second));
    h.drive(|t, _, cx| {
        let list = t.ds_list().to_vec();
        let before = t.datasets_subtitle(&list);
        let mut updated = t.ds(ID).clone();
        updated.splits.train += 50;
        t.store.dataset.insert(ID.into(), Load::Ready(updated));
        assert_ne!(before, t.datasets_subtitle(&list));

        let mut stale = t.ds(ID).clone();
        stale.splits.train = 111;
        t.store.dataset.insert(ID.into(), Load::Ready(stale));
        let fresh = list_with_train(t, 777);
        install_list(t, fresh, cx);
        assert_eq!(t.effective_dataset(t.ds_list().iter().find(|d| d.id == ID).unwrap()).splits.train, 777);
    });

    let (api, mut h) = page(false);
    h.drive_settle(|t, _, cx| {
        let mut d = t.ds(ID).clone();
        d.revision = Some("rev-1".into());
        t.sync_dataset_summary(&d);
        t.store.dataset.insert(ID.into(), Load::Ready(d));
        assert!(t.store.dataset_summary(ID).and_then(|d| d.revision.as_ref()).is_none());
        t.poll_lists(cx);
    });
    h.check(|t| is_ready(&t.store.dataset, ID) && is_ready(&t.store.images, ID));

    let held = api.hold("dataset");
    h.update(|t, _, cx| {
        t.store.dataset.remove(ID);
        t.ensure_dataset_record(ID, cx);
    });
    h.wait_for_held(&held, false, "older detail");
    let expected = h.update(|t, _, cx| {
        let next = t.store.dataset_summary(ID).unwrap().splits.train + 123;
        let newer = list_with_train(t, next);
        install_list(t, newer, cx);
        t.store.dataset_summary(ID).unwrap().splits.train
    });
    h.release(held);
    h.check_eq(|t| t.effective_dataset(t.store.dataset_summary(ID).unwrap()).splits.train, expected);

    h.drive(|t, _, cx| {
        let older_ticket = t.list_tickets.ask();
        let stale = list_with_train(t, 5);
        let newer_ticket = t.list_tickets.ask();
        let mut newer = t.store.dataset_summary(ID).unwrap().clone();
        newer.splits.train = 999;
        t.list_tickets.note_detail(ID, newer_ticket);
        t.sync_dataset_summary(&newer);
        t.store.dataset.insert(ID.into(), Load::Ready(newer));
        t.install_datasets(stale, older_ticket, cx);
        assert_eq!(
            (t.ds(ID).splits.train, t.store.dataset_summary(ID).map(|d| d.splits.train)),
            (999, Some(999))
        );
    });
}

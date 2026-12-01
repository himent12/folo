//! Connecting from Settings, losing/recovering the local server, silent/dropped run streams,
//! reconnect recovery, and image retry/backoff tests.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use super::connection::{same_dir, same_server};
use super::test_helpers::{AppHarness, down_err};
use super::{Connector, FoloApp, Reason, ServerMode};
use crate::api::http::{HttpBackend, Probe, Spawned};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, Backend, ImageData, RunEvent, RunLogs, RunStatus, StatusEvent, Subscription};
use crate::store::{ImageCache, ImgKey, ImgKind, ImgSlot, Load};

const OLD: &str = "http://127.0.0.1:4000";
const LOCAL: &str = "http://127.0.0.1:4100";

fn demo(_: &str) -> Arc<dyn Backend> {
    Arc::new(MockBackend::new(4200, true))
}
fn failing(_: &str) -> Arc<dyn Backend> {
    Arc::new(MockBackend::new(4200, true).failing())
}
fn found_local(_: Duration) -> Result<Spawned, String> {
    Ok(Spawned::Running(LOCAL.into()))
}
fn conn(
    probe: fn(&str) -> Probe,
    start: fn(Duration) -> Result<Spawned, String>,
    backend: fn(&str) -> Arc<dyn Backend>,
) -> Connector {
    Connector { probe, start, backend }
}
fn connect_url(h: &mut AppHarness, c: Connector, url: &'static str) {
    h.drive(move |t, _, cx| {
        t.connector = c;
        t.server_url.update(cx, |i, cx| i.set_text(url, cx));
        t.switch_source(ServerMode::Local, cx);
    });
}
fn url_text(h: &mut AppHarness) -> String {
    h.drive(|t, _, cx| t.server_url.read(cx).text().to_string())
}
fn lose_server(local: Option<&str>, c: Connector) -> AppHarness {
    let mut h = AppHarness::open();
    let local = local.map(str::to_string);
    h.drive(move |t, _, cx| {
        (t.connector, t.server_mode, t.local_url) = (c, ServerMode::Local, local);
        t.server_url.update(cx, |i, cx| i.set_text(OLD, cx));
        t.store.api = failing("");
        t.store.system = Load::Idle;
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
fn stream_of(t: &mut FoloApp, id: &str) -> mpsc::Sender<RunEvent> {
    let (tx, rx) = mpsc::channel();
    t.subscriptions.insert(id.into(), Subscription::new(rx).0);
    tx
}
fn finished_toasts(t: &FoloApp, id: &str) -> usize {
    let title = format!("{} finished", t.store.run(id).unwrap().name);
    t.toasts.iter().filter(|x| x.title.as_ref() == title).count()
}
fn thinned_run(id: &str) -> (Arc<MockBackend>, AppHarness, usize) {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let all = h.drive(|t, _, cx| {
        t.ensure_run_data(id, cx);
        t.store.api.metrics(id).unwrap().steps.len()
    });
    h.drive(|t, _, _| {
        let Some(Load::Ready(d)) = t.store.run_data.get_mut(id) else { panic!("loaded") };
        d.metrics.steps = d.metrics.steps.iter().step_by(5).cloned().collect();
    });
    (api, h, all)
}
fn img_key(ds: &str, im: &str, kind: ImgKind) -> ImgKey {
    ImgKey { dataset: ds.into(), image: im.into(), kind }
}
fn img_failed(h: &mut AppHarness, key: &ImgKey) -> bool {
    h.read(|t| matches!(t.store.images_px.get(key), Some(ImgSlot::Failed)))
}
fn fail_img(h: &mut AppHarness, key: &ImgKey, code: &'static str) {
    let k = key.clone();
    h.drive(move |t, _, cx| {
        assert!(t.store.images_px.begin(&k));
        let err = ApiError::new(code, "folo serve's answer was cut off");
        t.load_cached_image(k, move |_: &dyn Backend| Err(err), cx);
    });
}
fn assert_backoff_then_retry(
    h: &mut AppHarness,
    ds: &str,
    im: &str,
    kind: ImgKind,
    waits: &[u64],
    mut trigger: impl FnMut(&mut AppHarness, usize),
) {
    let key = img_key(ds, im, kind);
    for (i, &w) in waits.iter().enumerate() {
        trigger(h, i);
        assert!(img_failed(h, &key) && !h.read(|t| t.store.unreachable()));
        h.advance(Duration::from_secs(w) - Duration::from_millis(1));
        assert!(img_failed(h, &key));
        h.advance(Duration::from_millis(1));
        assert!(h.read(|t| t.store.images_px.get(&key).is_none()));
    }
    trigger(h, waits.len());
    h.advance(Duration::from_secs(3600));
    assert!(img_failed(h, &key) && h.read(|t| t.image_failed(ds, im, kind)));
    h.drive(|t, _, cx| {
        t.retry_failed_image(ds, im, cx);
        assert!(t.image(ds, im, kind, cx).is_none());
    });
    assert!(h.read(|t| matches!(t.store.images_px.get(&key), Some(ImgSlot::Ready(_)))));
    assert!(!h.read(|t| t.image_failed(ds, im, kind)));
}

macro_rules! counting_start {
    () => {{
        static N: AtomicUsize = AtomicUsize::new(0);
        let f: fn(Duration) -> Result<Spawned, String> = |d| {
            N.fetch_add(1, Ordering::SeqCst);
            found_local(d)
        };
        (f, &N)
    }};
}

#[test]
fn typed_address_connect_fallback_and_isolation() {
    // 1. Nothing answers on localhost: falls back to local server and announces where it went.
    let mut h = AppHarness::open();
    connect_url(&mut h, conn(|_| Probe::Nothing, found_local, demo), "http://127.0.0.1:1");
    assert_eq!((url_text(&mut h), h.read(|t| t.local_url.clone())), (LOCAL.into(), Some(LOCAL.into())));
    assert!(h.toast_titles().contains(&"Nothing answered at 127.0.0.1:1".into()));

    // 2. Non-FOLO web page is kept as typed (starts nothing); Launch still falls through.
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

    // 3. Another machine's address is kept and never replaced by local server.
    let (start_remote, remote_n) = counting_start!();
    let mut h = AppHarness::open();
    connect_url(&mut h, conn(|_| Probe::Nothing, start_remote, demo), "http://192.168.9.9:7878");
    assert_eq!((remote_n.load(Ordering::SeqCst), url_text(&mut h)), (0, "http://192.168.9.9:7878".into()));
    assert_eq!(h.read(|t| (t.local_url.clone(), t.server_mode)), (None, ServerMode::Local));
}

#[test]
fn a_local_address_that_is_not_one_is_kept_and_starts_nothing() {
    let (start, bad_n) = counting_start!();
    for typed in ["http://127.0.0.1:99999", "localhost:abc", "http://[::1]:0"] {
        let mut h = AppHarness::open();
        assert!(h.read(|t| t.spawn_server));
        connect_url(&mut h, conn(|_| Probe::Nothing, start, |u| Arc::new(HttpBackend::new(u))), typed);
        assert_eq!((bad_n.load(Ordering::SeqCst), url_text(&mut h)), (0, typed.into()));
        h.drive(|t, _, cx| {
            assert_eq!((t.local_url.as_deref(), t.connected_url.as_deref()), (None, Some(typed)));
            assert!(t.store.api.health().unwrap_err().is_bad_address());
            t.ensure_core(cx);
        });
        assert!(h.read(|t| t.store.unreachable() && t.store.bad_address() && !t.lost_banner_shown()));
    }
}

#[test]
fn lost_local_server_recovery_and_backoff_variants() {
    // 1. Lost local server is found/started at new address with toast.
    let mut h = lose_server(Some(OLD), conn(|_| Probe::Nothing, found_local, demo));
    assert_eq!(url_text(&mut h), LOCAL);
    assert!(h.read(|t| t.local_url.as_deref() == Some(LOCAL) && !t.store.unreachable()));
    assert!(h.toast_titles().contains(&"folo serve stopped".into()));

    // 2. Slow local server (Probe::Folo), same data-dir address, and non-local server stay unswitched.
    for (local, probe, want_url, want_local, want_unreach) in [
        (Some(OLD), (|_| Probe::Folo) as fn(&str) -> Probe, OLD, Some(OLD), false),
        (Some(LOCAL), |_| Probe::Nothing, OLD, Some(LOCAL), false),
        (None, |_| Probe::Nothing, OLD, None, true),
    ] {
        let mut h = lose_server(local, conn(probe, found_local, demo));
        assert_eq!(url_text(&mut h), want_url);
        assert!(
            h.read(|t| t.backend_gen == 0 && t.connecting.is_none() && t.local_url.as_deref() == want_local)
        );
        if want_unreach {
            assert!(h.read(|t| t.store.unreachable()));
        } else {
            assert!(h.read(|t| !t.hold_loading) && !h.toast_titles().contains(&"folo serve stopped".into()));
        }
    }

    // 3. Recovery that fails backs off, retries after 2 refreshes, and toasts once; good refresh clears backoff.
    static FAILED_STARTS: AtomicUsize = AtomicUsize::new(0);
    let fail = |_| {
        FAILED_STARTS.fetch_add(1, Ordering::SeqCst);
        Err("folo serve did not start in time".into())
    };
    let mut h = lose_server(Some(OLD), conn(|_| Probe::Nothing, fail, failing));
    assert_eq!(FAILED_STARTS.load(Ordering::SeqCst), 1);
    refresh(&mut h);
    refresh(&mut h);
    assert_eq!(FAILED_STARTS.load(Ordering::SeqCst), 1);
    refresh(&mut h);
    assert_eq!(FAILED_STARTS.load(Ordering::SeqCst), 2);
    h.read(|t| {
        assert_eq!((t.local_url.as_deref(), t.backend_gen, t.recover_wait), (Some(OLD), 0, 4));
        assert!(t.connecting.is_none());
        assert_eq!(t.toasts.iter().filter(|x| x.title.as_ref() == "Couldn't start folo serve").count(), 1);
    });
    let mut h = AppHarness::open();
    h.drive(|t, _, _| (t.recover_tries, t.recover_wait) = (3, 7));
    refresh(&mut h);
    assert_eq!(h.read(|t| (t.recover_tries, t.recover_wait)), (0, 0));
}

#[test]
fn data_dir_matching_and_start_error() {
    // 1. Address and folder name normalization.
    assert!(same_server("localhost:4100", "http://127.0.0.1:4100/"));
    assert!(same_server("http://[::1]:4100", "127.0.0.1:4100"));
    assert!(!same_server("localhost:4100", "127.0.0.1:4101"));
    assert!(!same_server("http://192.168.9.9:4100", "127.0.0.1:4100"));
    assert!(same_dir("D:/folo/data/", "D:/folo/data"));
    assert_eq!(same_dir("D:/Data", r"d:\data"), cfg!(windows));
    assert!(!same_dir("D:/data", "D:/other"));

    // 2. Both FoloApp::note_data_dir branches:
    //    (a) local_url set: records local_dir, keeps local_url for same-folder variants, clears local_url
    //        directly if another folder answers on the same port while keeping local_dir.
    let variant = if cfg!(windows) { "D:/Data/" } else { "D:/data/" };
    let mut h = AppHarness::open();
    h.drive(|t, _, _| {
        t.server_mode = ServerMode::Local;
        t.local_url = Some(LOCAL.into());
        assert_eq!(t.local_dir, None);
        t.note_data_dir(Some("D:/data"));
        assert_eq!(t.local_dir.as_deref(), Some("D:/data"));
        t.note_data_dir(Some(variant));
        assert_eq!(t.local_url.as_deref(), Some(LOCAL));
        t.note_data_dir(Some("D:/other"));
        assert_eq!(t.local_url, None);
        assert_eq!(t.local_dir.as_deref(), Some("D:/data"));
    });
    //    (b) local_url unset: recognizes a loopback server serving the local folder, ignores other/remote.
    connect_url(&mut h, conn(|_| Probe::Folo, found_local, demo), "127.0.0.1:4100");
    h.drive(|t, _, _| {
        assert_eq!(t.local_url, None);
        t.note_data_dir(Some("D:/data"));
        assert_eq!(t.local_url.as_deref(), Some("127.0.0.1:4100"));
        t.note_data_dir(Some(variant));
        assert_eq!(t.local_url.as_deref(), Some("127.0.0.1:4100"));
    });
    for (url, dir) in [("127.0.0.1:4100", "D:/other"), ("http://192.168.9.9:7878", "D:/data")] {
        connect_url(&mut h, conn(|_| Probe::Folo, found_local, demo), url);
        h.drive(|t, _, _| {
            t.note_data_dir(Some(dir));
            assert_eq!((t.local_url.as_deref(), t.local_dir.as_deref()), (None, Some("D:/data")));
        });
    }

    // 3. Local server start error stays on error panels.
    let mut h = AppHarness::open();
    let msg = "FOLO_BIN names D:\\nope\\folo.exe, which isn't a file";
    let fail = |_| Err("FOLO_BIN names D:\\nope\\folo.exe, which isn't a file".into());
    h.drive(|t, _, cx| {
        t.connector = conn(|_| Probe::Nothing, fail, failing);
        t.autoconnect("http://127.0.0.1:1".into(), true, Reason::Launch, cx);
    });
    h.drive(|t, _, cx| t.ensure_core(cx));
    assert!(h.read(|t| t.start_error.as_deref() == Some(msg) && t.store.unreachable()));
}

#[test]
fn a_server_that_never_answered_was_not_lost() {
    assert_eq!(super::render::lost_text(false), "Can't reach folo serve, retrying…");
    assert_eq!(super::render::lost_text(true), "Lost connection to folo serve, retrying…");
    let mut h = AppHarness::open();
    assert!(h.read(|t| t.reached));
    h.drive(|t, _, cx| t.set_backend(failing(""), ServerMode::Local, cx));
    h.drive(|t, _, cx| t.ensure_core(cx));
    assert!(h.read(|t| t.store.unreachable() && t.lost_banner_shown() && !t.reached));
}

#[test]
fn a_cpu_only_server_does_not_take_gpu_0_from_the_next_one() {
    let mut h = AppHarness::open();
    h.drive(|t, _, _| {
        if let Load::Ready(s) = &mut t.store.system {
            s.gpus.clear();
        }
        t.store.last_gpu_count = Some(0);
        assert!(t.nr_no_gpu().is_some());
    });
    h.drive(|t, _, cx| {
        t.set_backend(failing(""), ServerMode::Local, cx);
        assert!(t.store.last_gpu_count.is_none() && t.nr_no_gpu().is_none());
    });
    h.drive(|t, _, cx| t.ensure_core(cx));
    assert!(h.read(|t| t.store.system.ready().is_none() && t.nr_no_gpu().is_none()));
    h.drive(|t, _, cx| t.set_backend(demo(""), ServerMode::Local, cx));
    h.drive(|t, _, cx| t.ensure_core(cx));
    h.drive(|t, _, _| {
        assert_eq!(t.store.last_gpu_count.map(|n| n > 0), Some(true));
        t.store.system = Load::Loading;
        assert_eq!(t.nr_no_gpu(), None);
    });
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

#[test]
fn every_list_that_failed_is_read_again_once_the_server_answers() {
    let (mut h, ()) = recover_after_outage(|t, down| {
        t.store.datasets = Load::Failed(down.clone());
        t.store.models = Load::Failed(down.clone());
        t.store.runs = Load::Failed(down.clone());
    });
    assert!(h.read(|t| {
        !t.store.unreachable()
            && t.store.datasets.ready().is_some()
            && t.store.models.ready().is_some()
            && t.store.runs.ready().is_some()
    }));
}

#[test]
fn a_page_that_failed_while_the_server_was_away_loads_once_it_is_back() {
    let (mut h, (ds, rid)) = recover_after_outage(|t, down| {
        let (ds, rid) =
            (t.store.datasets.ready().unwrap()[0].id.clone(), t.store.runs.ready().unwrap()[0].id.clone());
        let smp = t.store.api.samples(&rid, None).unwrap();
        t.store.dataset.insert(ds.clone(), Load::Failed(down.clone()));
        t.store.samples.insert(rid.clone(), Load::Ready(smp));
        t.store.samples_refresh_error.insert(rid.clone(), down.clone());
        t.bench.list = Load::Failed(down.clone());
        (ds, rid)
    });
    h.drive(|t, _, cx| {
        assert!(!t.store.unreachable() && t.bench.list.error().is_none());
        assert!(!t.store.samples_refresh_error.contains_key(&rid) && t.store.samples_stale.contains(&rid));
        t.ensure_dataset(&ds, cx);
    });
    assert!(h.read(|t| t.store.dataset.get(&ds).and_then(|l| l.ready()).is_some()));
}

#[test]
fn a_request_that_fails_after_the_server_is_back_is_asked_again() {
    let mut h = AppHarness::open();
    let ds = h.drive(|t, _, cx| {
        let ds = t.store.datasets.ready().unwrap()[0].id.clone();
        let down = down_err();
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
    assert!(h.read(|t| t.store.dataset.get(&ds).and_then(|l| l.ready()).is_some()));
}

#[test]
fn a_benchmark_result_that_failed_while_the_server_was_away_is_asked_again() {
    let bkey = ("bench".to_string(), "entry".to_string());
    let (mut h, ()) = recover_after_outage(|t, down| {
        t.bench.results.insert(bkey.clone(), Load::Failed(down.clone()));
    });
    assert!(h.read(|t| !t.store.unreachable() && !t.bench.results.contains_key(&bkey)));
}

#[test]
fn a_stream_that_ends_silently_after_its_run_finished_still_ends_the_run() {
    let id = "run_52e8";
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        assert!(!t.store.run(id).unwrap().status.is_active());
        drop(stream_of(t, id));
        t.drain_streams(cx);
        assert!(finished_toasts(t, id) == 1 && !t.subscriptions.contains_key(id));
    });
}

#[test]
fn a_delivered_end_is_handled_once() {
    let id = "run_52e8";
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        let tx = stream_of(t, id);
        tx.send(RunEvent::Status(StatusEvent::new(RunStatus::Completed, None))).unwrap();
        t.drain_streams(cx);
        drop(tx);
        t.drain_streams(cx);
        assert_eq!(finished_toasts(t, id), 1);
    });
}

#[test]
fn a_silent_end_reads_the_log_and_latest_samples_again() {
    let id = "run_52e8";
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        let samples = t.store.api.samples(id, None).unwrap();
        t.store.samples.insert(id.into(), Load::Ready(samples));
        t.store.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        drop(stream_of(t, id));
        t.drain_streams(cx);
        assert!(
            t.store.samples_stale.contains(id) && matches!(t.store.samples.get(id), Some(Load::Ready(_)))
        );
        t.ensure_samples(id, cx);
        assert!(!t.store.samples_stale.contains(id));
    });
    assert!(h.read(|t| matches!(t.store.logs.get(id), Some(Load::Ready(l)) if !l.lines.is_empty())));
}

fn assert_lost_stream_recovery(fail_events: bool) {
    let id = "run_52e8";
    let (api, mut h, all) = thinned_run(id);
    h.drive(|t, _, cx| {
        if fail_events {
            t.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.id == id).unwrap().status =
                RunStatus::Running;
            api.fail_events_once();
        } else {
            api.fail_metrics_once();
        }
        drop(stream_of(t, id));
        t.drain_streams(cx);
    });
    h.drive(|t, _, cx| {
        if fail_events {
            assert!(!t.subscriptions.contains_key(id) && finished_toasts(t, id) == 0);
        }
        t.refresh_runs(cx);
    });
    h.read(|t| {
        let Some(Load::Ready(d)) = t.store.run_data.get(id) else { panic!("still shown") };
        assert!(d.metrics.steps.len() == all && finished_toasts(t, id) == 1);
        assert!(t.stream_lost.is_empty() && t.history_retry.is_empty());
    });
}

#[test]
fn a_run_that_ends_while_its_lost_stream_cannot_reopen_still_ends() {
    assert_lost_stream_recovery(true);
}

#[test]
fn a_final_history_that_failed_is_read_again_at_the_next_refresh() {
    assert_lost_stream_recovery(false);
}

#[test]
fn images_that_failed_while_the_server_was_away_load_once_it_answers() {
    let mut h = AppHarness::open();
    let key = img_key("ds_3b91", "img_03417", ImgKind::Thumb);
    h.drive(|t, _, _| t.store.api = failing(""));
    fail_img(&mut h, &key, "server_unreachable");
    assert!(img_failed(&mut h, &key));
    h.drive(|t, _, cx| {
        assert!(t.store.unreachable());
        t.store.api = demo("");
        t.store.system = Load::Idle;
        t.ensure_core(cx);
    });
    h.drive(|t, _, cx| {
        assert!(!t.store.unreachable() && t.store.images_px.get(&key).is_none());
        assert!(t.image("ds_3b91", "img_03417", ImgKind::Thumb, cx).is_none());
    });
    assert!(h.read(|t| matches!(t.store.images_px.get(&key), Some(ImgSlot::Ready(_)))));
}

#[test]
fn an_image_that_failed_with_the_server_up_is_asked_for_again_a_few_times() {
    let mut h = AppHarness::open();
    let codes = ["bad_response", "server_unreachable", "server_unreachable", "server_unreachable"];
    let key = img_key("ds_3b91", "img_03417", ImgKind::Full);
    assert_backoff_then_retry(&mut h, "ds_3b91", "img_03417", ImgKind::Full, &[2, 8, 32], |h, i| {
        fail_img(h, &key, codes[i]);
    });
}

#[test]
fn a_thumbnail_past_its_retries_loads_again_once_the_inspector_loads_its_full_size() {
    let mut h = AppHarness::open();
    let ds = "ds_3b91";
    let ready = |h: &mut AppHarness, im: &str, k| {
        h.read(|t| matches!(t.store.images_px.get(&img_key(ds, im, k)), Some(ImgSlot::Ready(_))))
    };
    let show = |h: &mut AppHarness, im: &str, k| {
        h.drive(|t, _, cx| assert!(t.image(ds, im, k, cx).is_none()));
        assert!(ready(h, im, k));
    };
    let exhaust = |h: &mut AppHarness, im: &str| {
        let k = img_key(ds, im, ImgKind::Thumb);
        for w in [2, 8, 32, 0] {
            fail_img(h, &k, "bad_response");
            assert!(img_failed(h, &k));
            h.advance(Duration::from_secs(w));
        }
        h.advance(Duration::from_secs(3600));
        assert!(img_failed(h, &k));
    };

    exhaust(&mut h, "img_03417");
    assert!(h.read(|t| t.thumb_unavailable(ds, "img_03417")));
    show(&mut h, "img_03417", ImgKind::Full);
    assert!(h.read(|t| t.store.images_px.get(&img_key(ds, "img_03417", ImgKind::Thumb)).is_none()));
    assert!(!h.read(|t| t.thumb_unavailable(ds, "img_03417")));
    show(&mut h, "img_03417", ImgKind::Thumb);

    show(&mut h, "img_00001", ImgKind::Full);
    exhaust(&mut h, "img_00001");
    assert!(ready(&mut h, "img_00001", ImgKind::Full));
    h.drive(|t, _, cx| {
        assert!(
            t.image_failed(ds, "img_00001", ImgKind::Thumb)
                && !t.image_failed(ds, "img_00001", ImgKind::Full)
        );
        t.retry_failed_image(ds, "img_00001", cx);
    });
    show(&mut h, "img_00001", ImgKind::Thumb);
}

#[test]
fn a_retry_timer_left_from_before_a_reconnect_leaves_the_next_failure_alone() {
    let mut h = AppHarness::open();
    let key = img_key("ds_3b91", "img_03417", ImgKind::Thumb);
    fail_img(&mut h, &key, "bad_response");
    assert!(img_failed(&mut h, &key));
    h.advance(Duration::from_secs(1));
    h.drive(|t, _, cx| t.reconnected(cx));
    assert!(!img_failed(&mut h, &key));
    fail_img(&mut h, &key, "bad_response");
    assert!(img_failed(&mut h, &key));
    h.advance(Duration::from_secs(1));
    assert!(img_failed(&mut h, &key));
    h.advance(Duration::from_secs(1));
    assert!(!img_failed(&mut h, &key));
}

#[test]
fn a_huge_full_size_image_is_held_at_the_cap_and_its_thumbnail_as_sent() {
    let mut h = AppHarness::open();
    let wide = || ImageData::Rgba { width: 5000, height: 10, pixels: vec![9; 5000 * 10 * 4] };
    h.drive(|t, _, cx| {
        for kind in [ImgKind::Full, ImgKind::Thumb] {
            let k = img_key("ds_3b91", "img_03417", kind);
            assert!(t.store.images_px.begin(&k));
            t.load_cached_image(k, move |_: &dyn Backend| Ok(wide()), cx);
        }
    });
    let side = |h: &mut AppHarness, kind| {
        h.read(|t| match t.store.images_px.get(&img_key("ds_3b91", "img_03417", kind)) {
            Some(ImgSlot::Ready(img)) => (img.size(0).width.0 as u32, img.size(0).height.0 as u32),
            _ => panic!("{kind:?} not loaded"),
        })
    };
    assert_eq!(side(&mut h, ImgKind::Full), (ImageCache::FULL_MAX_SIDE, 8));
    assert_eq!(side(&mut h, ImgKind::Thumb), (5000, 10));
}

#[test]
fn a_thumbnail_cut_off_midway_backs_off_then_waits_for_a_retry() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for _ in 0..4 {
            let Ok((mut sock, _)) = listener.accept() else { return };
            let (mut req, mut buf) = (Vec::new(), [0u8; 1024]);
            while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                match sock.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => req.extend_from_slice(&buf[..n]),
                }
            }
            let body = b"HTTP/1.1 200 OK\r\ncontent-type: image/jpeg\r\ncontent-length: 1000\r\nconnection: close\r\n\r\n\xff\xd8\xff\xe0abcdef";
            let _ = sock.write_all(body).and_then(|_| sock.flush());
        }
    });
    let http = Arc::new(HttpBackend::new(&url));
    let codes = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut h = AppHarness::open();
    let (ds, im) = ("ds_3b91", "img_03417");
    let key = img_key(ds, im, ImgKind::Thumb);
    assert_backoff_then_retry(&mut h, ds, im, ImgKind::Thumb, &[2, 8, 32], |h, _| {
        let (http, codes, k) = (http.clone(), codes.clone(), key.clone());
        h.drive(move |t, _, cx| {
            assert!(t.store.images_px.begin(&k));
            let call = move |_: &dyn Backend| {
                let r = http.image(ds, im, Some(128));
                if let Err(e) = &r {
                    codes.lock().unwrap().push(e.code.clone());
                }
                r
            };
            t.load_cached_image(k, call, cx);
        });
    });
    assert_eq!(*codes.lock().unwrap(), ["server_unreachable"; 4]);
}

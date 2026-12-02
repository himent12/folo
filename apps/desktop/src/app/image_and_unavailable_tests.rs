//! Image fetch queueing, priority, byte budget eviction, failure retry/backoff timers,
//! size caps, cut-off HTTP responses, and painted-scene unavailable image regressions.

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use folo_ui::{Context, Primitive, ScaledPixels, SpriteKind, point, px};

use super::test_helpers::{AppHarness, down_err, mock, quads_in, sec};
use super::{FoloApp, Route};
use crate::api::http::HttpBackend;
use crate::api::mock::MockBackend;
use crate::api::{ApiError, Backend, ImageData};
use crate::store::{ImageCache, ImgKey, ImgKind, ImgSlot, Load, LoadQueue};

const DS: &str = "ds_3b91";
const MAX: usize = LoadQueue::<()>::MAX_IN_FLIGHT;

fn key(i: usize) -> ImgKey {
    ImgKey { dataset: DS.into(), image: format!("img_{:05}", i + 1), kind: ImgKind::Thumb }
}
fn img_key(im: &str, kind: ImgKind) -> ImgKey {
    ImgKey { dataset: DS.into(), image: im.into(), kind }
}
fn keys(ids: impl IntoIterator<Item = usize>) -> Vec<ImgKey> {
    ids.into_iter().map(key).collect()
}
fn bad_resp() -> ApiError {
    ApiError::new("bad_response", "cut off")
}
fn ask_for(t: &mut FoloApp, tiles: usize, fetched: &Arc<Mutex<Vec<usize>>>, cx: &mut Context<FoloApp>) {
    for i in 0..tiles {
        let k = key(i);
        assert!(t.store.images_px.begin(&k));
        let log = fetched.clone();
        t.load_cached_image(
            k,
            move |_| {
                log.lock().unwrap().push(i);
                Ok(ImageData::Rgba { width: 1, height: 1, pixels: vec![0; 4] })
            },
            cx,
        );
    }
}
fn fail(t: &mut FoloApp, i: usize, e: ApiError, cx: &mut Context<FoloApp>) {
    assert!(t.store.images_px.begin(&key(i)));
    t.load_cached_image(key(i), move |_| Err(e), cx);
}
fn fail_key(h: &mut AppHarness, k: &ImgKey, code: &'static str) {
    let k = k.clone();
    h.drive(move |t, _, cx| {
        assert!(t.store.images_px.begin(&k));
        let err = ApiError::new(code, "folo serve's answer was cut off");
        t.load_cached_image(k, move |_: &dyn Backend| Err(err), cx);
    });
}
fn draw(t: &mut FoloApp, ids: &[usize], cx: &mut Context<FoloApp>) -> usize {
    let before = t.store.image_queue.started.len();
    for &i in ids {
        assert!(t.image(DS, &key(i).image, ImgKind::Thumb, cx).is_none());
    }
    t.store.image_queue.started.len() - before
}
fn slot(t: &FoloApp, i: usize) -> &'static str {
    t.slot_state(&key(i))
}

fn assert_backoff_then_retry(
    h: &mut AppHarness,
    im: &str,
    kind: ImgKind,
    waits: &[u64],
    mut trigger: impl FnMut(&mut AppHarness, usize),
) {
    let k = img_key(im, kind);
    for (i, &w) in waits.iter().enumerate() {
        trigger(h, i);
        h.check(|t| t.slot_state(&k) == "failed" && !t.store.unreachable());
        h.advance(sec(w) - Duration::from_millis(1));
        h.check_eq(|t| t.slot_state(&k), "failed");
        h.advance(Duration::from_millis(1));
        h.check_eq(|t| t.slot_state(&k), "none");
    }
    trigger(h, waits.len());
    h.advance(sec(3600));
    h.check(|t| t.slot_state(&k) == "failed" && t.image_failed(DS, im, kind));
    h.drive(|t, _, cx| {
        t.retry_failed_image(DS, im, cx);
        assert!(t.image(DS, im, kind, cx).is_none());
    });
    h.check(|t| t.slot_state(&k) == "ready" && !t.image_failed(DS, im, kind));
}

#[test]
fn fling_priority_scroll_back_skip_eviction_and_evicted_fetch_race_guard() {
    // 1. 3000-tile fling fetches visible tiles first and skips evicted ones.
    let mut h = AppHarness::open();
    const BIG: usize = 3000;
    let fetched = Arc::new(Mutex::new(Vec::new()));
    let (most, started) = h.drive(|t, _, cx| {
        ask_for(t, BIG, &fetched, cx);
        (t.store.image_queue.in_flight(), t.store.image_queue.started.clone())
    });
    assert!(most == MAX && started == keys(0..MAX));
    h.read(|t| {
        let s = &t.store.image_queue.started;
        assert!(s[MAX..2 * MAX] == keys((BIG - MAX..BIG).rev())[..] && s.len() <= ImageCache::BUDGET + MAX);
        assert!(
            fetched.lock().unwrap().len() == s.len() && slot(t, BIG - 1) == "ready" && slot(t, MAX) == "none"
        );
        assert_eq!((t.store.image_queue.in_flight(), t.store.image_queue.waiting()), (0, 0));
    });

    // 2. Tiles scrolled back to are promoted ahead of queued offscreen tiles.
    let mut h = AppHarness::open();
    const MED: usize = 500;
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.drive(|t, _, cx| {
        ask_for(t, MED, &fetched, cx);
        for i in [20, 8, 0] {
            assert!(t.image(DS, &key(i).image, ImgKind::Thumb, cx).is_none());
        }
    });
    h.read(|t| {
        let s = &t.store.image_queue.started;
        assert!(s[..MAX] == keys(0..MAX)[..] && s[MAX..MAX + 3] == keys([8, 20, MED - 1])[..]);
        assert!(
            s.len() == MED && fetched.lock().unwrap().len() == MED && (0..MED).all(|i| slot(t, i) == "ready")
        );
    });

    // 3. Dropped/skipped loads are not failures and leave no retry timer behind.
    let mut h = AppHarness::open();
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.drive(|t, _, cx| {
        fail(t, BIG, bad_resp(), cx);
        assert_eq!(t.store.image_queue.in_flight(), 1);
        for i in BIG + 1..BIG + 1 + ImageCache::BUDGET {
            assert!(t.store.images_px.begin(&key(i)));
            t.store.images_px.finish(key(i), None);
        }
        assert_eq!(slot(t, BIG), "none");
        ask_for(t, BIG, &fetched, cx);
    });
    let (skipped, started_n) = h.read(|t| {
        assert_eq!((t.store.image_queue.in_flight(), t.store.image_queue.waiting()), (0, 0));
        assert_eq!(t.store.images_px.slots.values().filter(|s| matches!(s, ImgSlot::Loading)).count(), 0);
        let skipped: Vec<_> = (0..=BIG).filter(|&i| slot(t, i) == "none").collect();
        assert!(skipped.contains(&MAX) && skipped.contains(&BIG));
        assert!(skipped.iter().all(|&i| {
            t.store.images_px.retry_delay(&key(i)).is_none()
                && !t.image_failed(DS, &key(i).image, ImgKind::Thumb)
        }));
        (skipped, t.store.image_queue.started.len())
    });
    h.advance(sec(3600));
    h.drive(|t, _, cx| {
        assert!(
            t.store.image_queue.started.len() == started_n && skipped.iter().all(|&i| slot(t, i) == "none")
        );
        assert_eq!(draw(t, &[MAX, MAX], cx), 1);
    });
    h.check_eq(|t| slot(t, MAX), "ready");

    // 4. Byte budget evicts with loads queued and queue skips dropped ones.
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        t.store.images_px = ImageCache::with_byte_budget(5 * 400);
        for i in 0..30 {
            assert!(t.store.images_px.begin(&key(i)));
            t.load_cached_image(
                key(i),
                move |_| Ok(ImageData::Rgba { width: 10, height: 10, pixels: vec![7; 400] }),
                cx,
            );
        }
    });
    h.read(|t| {
        let ready: Vec<_> = (0..30).filter(|&i| slot(t, i) == "ready").collect();
        assert_eq!((t.store.image_queue.in_flight(), t.store.image_queue.waiting()), (0, 0));
        assert!(ready.len() == 5 && ready.contains(&29) && t.store.image_queue.started.len() < 30);
        assert!(
            (0..30).all(|i| matches!(slot(t, i), "ready" | "none")
                && t.store.images_px.retry_delay(&key(i)).is_none())
        );
    });

    // 5. Evicted fetch finishing late does not undo newer fetch for the same tile.
    let mut h = AppHarness::open();
    let (a, (release, held)) = (0, std::sync::mpsc::channel::<()>());
    h.update(|t, _, cx| {
        fail(t, a, bad_resp(), cx);
        for i in 1..=ImageCache::BUDGET {
            assert!(t.store.images_px.begin(&key(i)));
            t.store.images_px.finish(key(i), None);
        }
        assert!(slot(t, a) == "none" && t.store.images_px.begin(&key(a)));
        t.load_cached_image(
            key(a),
            move |_| {
                held.recv().ok();
                Ok(ImageData::Rgba { width: 1, height: 1, pixels: vec![0; 4] })
            },
            cx,
        );
        assert_eq!(t.store.image_queue.in_flight(), 2);
    });
    for _ in 0..1000 {
        if h.update(|t, _, _| t.store.image_queue.in_flight()) == 1 {
            break;
        }
        h.app.run_until_held(1);
    }
    assert_eq!(h.update(|t, _, _| t.store.image_queue.in_flight()), 1);
    h.update(|t, _, _| assert!(slot(t, a) == "loading" && t.store.images_px.retry_delay(&key(a)).is_none()));
    release.send(()).unwrap();
    h.app.run_until_idle();
    h.check_eq(|t| slot(t, a), "ready");
    h.advance(sec(3600));
    h.check_eq(|t| slot(t, a), "ready");
}

#[test]
fn retry_timers_backoff_reconnect_full_cap_and_cutoff_http_thumbnail() {
    // 1. Failed thumbnail retries at 2s both after unseen outage and after reconnected() ran.
    for after_reconnect in [false, true] {
        let mut h = AppHarness::open();
        if after_reconnect {
            h.drive(|t, _, cx| {
                (t.store.health, t.store.system) = (Load::Failed(down_err()), Load::Idle);
                t.ensure_core(cx);
            });
        }
        h.drive(|t, _, cx| {
            assert!(!t.store.unreachable());
            fail(t, 0, down_err(), cx);
        });
        h.drive(|t, _, cx| {
            assert!(!t.store.unreachable() && slot(t, 0) == "failed" && draw(t, &[0], cx) == 0)
        });
        h.advance(Duration::from_millis(1999));
        h.check_eq(|t| slot(t, 0), "failed");
        h.advance(Duration::from_millis(1));
        h.drive(|t, _, cx| assert!(slot(t, 0) == "none" && draw(t, &[0], cx) == 1));
        h.check_eq(|t| slot(t, 0), "ready");
    }

    // 2. reconnected() & retry_all() forget failed images; timers obey MAX_IN_FLIGHT; queued retry survives reconnect.
    let mut h = AppHarness::open();
    let broken = || ApiError::new("decode_failed", "not an image");
    h.drive(|t, _, cx| {
        fail(t, 0, broken(), cx);
        fail(t, 1, broken(), cx);
    });
    h.drive(|t, _, cx| {
        assert_eq!((slot(t, 0), slot(t, 1)), ("failed", "failed"));
        t.reconnected(cx);
        assert_eq!((slot(t, 0), slot(t, 1)), ("none", "none"));
        fail(t, 2, broken(), cx);
        fail(t, 3, broken(), cx);
    });
    h.drive(|t, _, cx| {
        assert_eq!((slot(t, 2), slot(t, 3)), ("failed", "failed"));
        t.retry_all(cx);
        assert!((slot(t, 2), slot(t, 3)) == ("none", "none") && draw(t, &[0, 1, 2, 3], cx) == 4);
    });
    h.check(|t| (0..4).all(|i| slot(t, i) == "ready"));

    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        (0..30).for_each(|i| fail(t, i, bad_resp(), cx));
        assert_eq!(t.store.image_queue.in_flight(), MAX);
    });
    h.check(|t| (0..30).all(|i| slot(t, i) == "failed") && t.store.image_queue.started.len() == 30);
    h.advance(sec(2));
    h.drive(|t, _, cx| {
        assert!((0..30).all(|i| slot(t, i) == "none") && t.store.image_queue.started.len() == 30);
        let ids: Vec<usize> = (0..30).collect();
        assert_eq!(draw(t, &ids, cx), MAX);
        assert_eq!((t.store.image_queue.in_flight(), t.store.image_queue.waiting()), (MAX, 30 - MAX));
    });
    h.check(|t| t.store.image_queue.started.len() == 60 && (0..30).all(|i| slot(t, i) == "ready"));

    let mut h = AppHarness::open();
    let k = 40;
    h.drive(|t, _, cx| fail(t, k, bad_resp(), cx));
    h.check_eq(|t| slot(t, k), "failed");
    h.advance(sec(1));
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.drive(|t, _, cx| {
        ask_for(t, MAX, &fetched, cx);
        t.retry_failed_image(DS, &key(k).image, cx);
        assert!(draw(t, &[k], cx) == 0 && slot(t, k) == "loading");
        t.reconnected(cx);
        assert_eq!(slot(t, k), "loading");
    });
    h.check(|t| {
        slot(t, k) == "ready" && t.store.image_queue.started.iter().filter(|s| **s == key(k)).count() == 2
    });
    for secs in [1, 3600] {
        h.advance(sec(secs));
        h.check_eq(|t| slot(t, k), "ready");
    }

    // 3. Failed while server away reloads on reconnect; exponential backoff (2/8/32s); full-size clears thumb exhaustion.
    let mut h = AppHarness::open();
    let tk = img_key("img_03417", ImgKind::Thumb);
    h.drive(|t, _, _| t.store.api = Arc::new(MockBackend::new(4200, true).failing()));
    fail_key(&mut h, &tk, "server_unreachable");
    h.check_eq(|t| t.slot_state(&tk), "failed");
    h.drive(|t, _, cx| {
        assert!(t.store.unreachable());
        (t.store.api, t.store.system) = (mock(), Load::Idle);
        t.ensure_core(cx);
    });
    h.drive(|t, _, cx| {
        assert!(!t.store.unreachable() && t.slot_state(&tk) == "none");
        assert!(t.image(DS, "img_03417", ImgKind::Thumb, cx).is_none());
    });
    h.check_eq(|t| t.slot_state(&tk), "ready");

    let mut h = AppHarness::open();
    let codes = ["bad_response", "server_unreachable", "server_unreachable", "server_unreachable"];
    let fk = img_key("img_03417", ImgKind::Full);
    assert_backoff_then_retry(&mut h, "img_03417", ImgKind::Full, &[2, 8, 32], |h, i| {
        fail_key(h, &fk, codes[i])
    });

    let mut h = AppHarness::open();
    let show = |h: &mut AppHarness, im: &str, kind| {
        h.drive(|t, _, cx| assert!(t.image(DS, im, kind, cx).is_none()));
        h.check_eq(|t| t.slot_state(&img_key(im, kind)), "ready");
    };
    let exhaust = |h: &mut AppHarness, im: &str| {
        let k = img_key(im, ImgKind::Thumb);
        for w in [2, 8, 32, 0] {
            fail_key(h, &k, "bad_response");
            h.check_eq(|t| t.slot_state(&k), "failed");
            h.advance(sec(w));
        }
        h.advance(sec(3600));
        h.check_eq(|t| t.slot_state(&k), "failed");
    };
    exhaust(&mut h, "img_03417");
    h.check(|t| t.thumb_unavailable(DS, "img_03417"));
    show(&mut h, "img_03417", ImgKind::Full);
    h.check(|t| t.slot_state(&tk) == "none" && !t.thumb_unavailable(DS, "img_03417"));
    show(&mut h, "img_03417", ImgKind::Thumb);

    show(&mut h, "img_00001", ImgKind::Full);
    exhaust(&mut h, "img_00001");
    h.check_eq(|t| t.slot_state(&img_key("img_00001", ImgKind::Full)), "ready");
    h.drive(|t, _, cx| {
        assert!(
            t.image_failed(DS, "img_00001", ImgKind::Thumb)
                && !t.image_failed(DS, "img_00001", ImgKind::Full)
        );
        t.retry_failed_image(DS, "img_00001", cx);
    });
    show(&mut h, "img_00001", ImgKind::Thumb);

    // Retry timer from before reconnect leaves next failure alone.
    let mut h = AppHarness::open();
    fail_key(&mut h, &tk, "bad_response");
    h.check_eq(|t| t.slot_state(&tk), "failed");
    h.advance(sec(1));
    h.drive(|t, _, cx| t.reconnected(cx));
    h.check(|t| t.slot_state(&tk) != "failed");
    fail_key(&mut h, &tk, "bad_response");
    h.advance(sec(1));
    h.check_eq(|t| t.slot_state(&tk), "failed");
    h.advance(sec(1));
    h.check(|t| t.slot_state(&tk) != "failed");

    // 4. Huge full-size image capped at FULL_MAX_SIDE, thumbnail kept as sent.
    let mut h = AppHarness::open();
    let wide = || ImageData::Rgba { width: 5000, height: 10, pixels: vec![9; 5000 * 10 * 4] };
    h.drive(|t, _, cx| {
        for kind in [ImgKind::Full, ImgKind::Thumb] {
            let k = img_key("img_03417", kind);
            assert!(t.store.images_px.begin(&k));
            t.load_cached_image(k, move |_: &dyn Backend| Ok(wide()), cx);
        }
    });
    let side = |h: &mut AppHarness, kind| {
        h.read(|t| match t.store.images_px.get(&img_key("img_03417", kind)) {
            Some(ImgSlot::Ready(img)) => (img.size(0).width.0 as u32, img.size(0).height.0 as u32),
            _ => panic!("{kind:?} not loaded"),
        })
    };
    assert_eq!(
        (side(&mut h, ImgKind::Full), side(&mut h, ImgKind::Thumb)),
        ((ImageCache::FULL_MAX_SIDE, 8), (5000, 10))
    );

    // 5. Cut-off HTTP thumbnail backs off then waits for retry.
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
    assert_backoff_then_retry(&mut h, "img_03417", ImgKind::Thumb, &[2, 8, 32], |h, _| {
        let (http, codes, k) = (http.clone(), codes.clone(), tk.clone());
        h.drive(move |t, _, cx| {
            assert!(t.store.images_px.begin(&k));
            t.load_cached_image(
                k,
                move |_: &dyn Backend| {
                    let r = http.image(DS, "img_03417", Some(128));
                    if let Err(e) = &r {
                        codes.lock().unwrap().push(e.code.clone());
                    }
                    r
                },
                cx,
            );
        });
    });
    assert_eq!(*codes.lock().unwrap(), ["server_unreachable"; 4]);
}

fn marks(h: &mut AppHarness) -> (usize, usize) {
    h.settle();
    h.frame();
    h.scene().primitives.iter().fold((0, 0), |mut n, p| {
        if let Primitive::MonoSprite(s) = p {
            match s.kind {
                SpriteKind::Svg => n.0 += 1,
                SpriteKind::Glyph => n.1 += 1,
            }
        }
        n
    })
}
fn exhaust_retries(h: &mut AppHarness, step: impl Fn(&mut AppHarness)) {
    for _ in 0..6 {
        step(h);
        h.advance_idle(sec(40));
    }
}
struct Painted {
    failed: (usize, usize),
    failed_keys: Vec<String>,
    loading: (usize, usize),
    loaded: (usize, usize),
}
fn paint_unavailable(route: Route, setup: impl Fn(&mut FoloApp)) -> (AppHarness, Arc<MockBackend>, Painted) {
    let api = mock();
    let mut h = AppHarness::open_icons(api.clone(), 1280., 3200.);
    api.fail_pixels(true);
    h.drive(|t, w, cx| t.navigate(route, w, cx));
    let look = |h: &mut AppHarness| {
        for _ in 0..2 {
            h.notify(|t, _| setup(t));
            marks(h);
        }
        marks(h)
    };
    exhaust_retries(&mut h, |h| {
        look(h);
    });
    let (failed, failed_keys) = (look(&mut h), h.focus_keys());
    h.notify(|t, _| {
        t.hold_loading = true;
        t.store.images_px.forget_failed();
    });
    let loading = look(&mut h);
    api.fail_pixels(false);
    h.notify(|t, _| t.hold_loading = false);
    let loaded = look(&mut h);
    (h, api, Painted { failed, failed_keys, loading, loaded })
}

#[test]
fn painted_unavailable_tiles_run_samples_bench_previews_and_playground_samples() {
    let words = crate::screens::TILE_UNAVAILABLE.chars().filter(|c| !c.is_whitespace()).count();

    let (_, _, p) = paint_unavailable(Route::Dataset(DS.into()), |_| {});
    let tiles = p.failed.0 - p.loading.0;
    assert!(tiles > 0 && p.failed.1 - p.loading.1 == tiles * words && p.loaded == p.loading);

    let (_, _, p) = paint_unavailable(Route::Run("run_52e8".into()), |t| {
        t.page_scroll.set_offset(point(px(0.), -t.page_scroll.max_offset().height));
    });
    let cells = p.failed.0 - p.loading.0;
    assert!(cells >= 4 && p.failed.1 - p.loading.1 == cells * words && p.loaded == p.loading);

    // Bench Plan previews: failed badge, keyboard focus ring, Enter retry, Tab to next failed preview.
    let (mut h, api, p) =
        paint_unavailable(Route::Bench("bn_7a04".into()), |t| t.bench.tab = crate::bench::BenchTab::Plan);
    let previews = p.failed.0 - p.loading.0;
    assert!(previews > 0 && p.failed.1 == p.loading.1 && p.loaded == p.loading);
    assert!(p.failed_keys.iter().filter(|k| k.starts_with("bench-preview-retry")).count() >= previews);
    h.check(|t| {
        t.bench.previews["bn_7a04"]
            .ready()
            .unwrap()
            .images
            .iter()
            .all(|i| !t.bench_image_failed("bn_7a04", &i.id, None))
    });
    api.fail_pixels(true);
    h.notify(|t, _| {
        t.store.images_px.forget_failed();
        t.store.images_px.clear();
    });
    exhaust_retries(&mut h, |h| {
        marks(h);
    });
    let image = h.read(|t| {
        let im = t.bench.previews["bn_7a04"].ready().unwrap().images[0].id.clone();
        assert!(t.bench_image_failed("bn_7a04", &im, None));
        im
    });
    api.fail_pixels(false);
    h.advance(sec(3600));
    h.check(|t| t.bench_image_failed("bn_7a04", &image, None));
    h.app.update(super::bind_keys);
    h.drive(|t, w, cx| {
        t.kb = true;
        t.focus_key("bench-preview-retry", w, cx);
        cx.notify();
    });
    marks(&mut h);
    let focus = h.drive(|_, _, cx| crate::theme::theme(cx).focus);
    let rings =
        quads_in(h.scene(), |q| q.border_color == focus && q.border_widths.top >= ScaledPixels::from(2.));
    let ring = rings.first().expect("focused Retry ring").bounds;
    assert!(rings.iter().all(|r| r.bounds == ring));
    assert_eq!(rings.iter().skip(1).fold(rings[0].clip, |u, r| u.union(&r.clip)), ring);
    h.press("enter");
    marks(&mut h);
    h.check(|t| !t.bench_image_failed("bn_7a04", &image, None));
    h.press("tab");
    let focused = h.drive(|t, w, _| {
        t.focus.borrow().iter().find(|(_, fh)| fh.is_focused(w)).map(|(k, _)| k.to_string())
    });
    assert!(focused.as_deref().is_some_and(|k| k.starts_with("bench-preview-retry-")), "{focused:?}");

    // Playground sample picker: failed thumb marked, opening reloads thumbnail.
    let (mut h, api, p) = paint_unavailable(Route::Playground, |t| t.play_picker_open = true);
    assert!(p.failed.0 - p.loading.0 > 0 && p.failed.1 == p.loading.1 && p.loaded == p.loading);
    api.fail_pixels(true);
    h.notify(|t, _| {
        t.store.images_px.clear();
    });
    exhaust_retries(&mut h, |h| {
        marks(h);
    });
    let ds = h.read(|t| t.play_sample_dataset()).expect("sample dataset");
    let im = h
        .focus_keys()
        .into_iter()
        .find_map(|k| k.strip_prefix("play-sample-").map(str::to_string))
        .expect("sample");
    h.check(|t| t.thumb_unavailable(&ds, &im));
    api.fail_pixels(false);
    h.advance(sec(3600));
    h.check(|t| t.thumb_unavailable(&ds, &im));
    h.drive(|t, _, cx| t.play_dataset_image(&ds, &im, cx));
    marks(&mut h);
    h.check(|t| {
        let k = ImgKey { dataset: ds.clone(), image: im.clone(), kind: ImgKind::Thumb };
        t.play_image.is_some() && t.slot_state(&k) == "ready"
    });
}

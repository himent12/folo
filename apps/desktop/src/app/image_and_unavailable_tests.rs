//! Image fetch queueing, priority, byte budget eviction, failure retry/backoff timers,
//! size caps, cut-off HTTP responses, and painted-scene unavailable image regressions.

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use folo_ui::{Context, Primitive, ScaledPixels, SpriteKind, point, px};

use super::test_helpers::{AppHarness, api_err, assert_ring_unclipped, down_err, mock, quads_in, sec};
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
fn bad_resp() -> ApiError {
    api_err("bad_response", "cut off")
}
fn ask_for(t: &mut FoloApp, tiles: usize, fetched: &Arc<Mutex<Vec<usize>>>, cx: &mut Context<FoloApp>) {
    for i in 0..tiles {
        let (k, log) = (key(i), fetched.clone());
        assert!(t.store.images_px.begin(&k));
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

#[test]
fn fling_priority_scroll_back_skip_eviction_and_evicted_fetch_race_guard() {
    const BIG: usize = 3000;
    const MED: usize = 500;
    let keys = |ids: Vec<usize>| ids.into_iter().map(key).collect::<Vec<_>>();
    let q_idle = |t: &FoloApp| (t.store.image_queue.in_flight(), t.store.image_queue.waiting()) == (0, 0);
    let evict = |t: &mut FoloApp, r: std::ops::Range<usize>| {
        for i in r {
            assert!(t.store.images_px.begin(&key(i)));
            t.store.images_px.finish(key(i), None);
        }
    };

    let mut h = AppHarness::open();
    let fetched = Arc::new(Mutex::new(Vec::new()));
    let (most, started) = h.act(|t, cx| {
        ask_for(t, BIG, &fetched, cx);
        (t.store.image_queue.in_flight(), t.store.image_queue.started.clone())
    });
    assert!(most == MAX && started == keys((0..MAX).collect()));
    h.read(|t| {
        let s = &t.store.image_queue.started;
        assert!(
            s[MAX..2 * MAX] == keys((BIG - MAX..BIG).rev().collect())[..]
                && s.len() <= ImageCache::BUDGET + MAX
        );
        assert!(fetched.lock().unwrap().len() == s.len() && slot(t, BIG - 1) == "ready");
        assert!(slot(t, MAX) == "none" && q_idle(t));
    });

    let mut h = AppHarness::open();
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.act(|t, cx| {
        ask_for(t, MED, &fetched, cx);
        for i in [20, 8, 0] {
            assert!(t.image(DS, &key(i).image, ImgKind::Thumb, cx).is_none());
        }
    });
    h.read(|t| {
        let s = &t.store.image_queue.started;
        assert!(
            s[..MAX] == keys((0..MAX).collect())[..] && s[MAX..MAX + 3] == keys(vec![8, 20, MED - 1])[..]
        );
        assert!(
            s.len() == MED && fetched.lock().unwrap().len() == MED && (0..MED).all(|i| slot(t, i) == "ready")
        );
    });

    let mut h = AppHarness::open();
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.act(|t, cx| {
        fail(t, BIG, bad_resp(), cx);
        assert_eq!(t.store.image_queue.in_flight(), 1);
        evict(t, BIG + 1..BIG + 1 + ImageCache::BUDGET);
        assert_eq!(slot(t, BIG), "none");
        ask_for(t, BIG, &fetched, cx);
    });
    let (skipped, started_n) = h.read(|t| {
        assert!(q_idle(t) && !t.store.images_px.slots.values().any(|s| matches!(s, ImgSlot::Loading)));
        let sk: Vec<_> = (0..=BIG).filter(|&i| slot(t, i) == "none").collect();
        assert!(sk.contains(&MAX) && sk.contains(&BIG));
        assert!(sk.iter().all(|&i| t.store.images_px.retry_delay(&key(i)).is_none()));
        assert!(sk.iter().all(|&i| !t.image_failed(DS, &key(i).image, ImgKind::Thumb)));
        (sk, t.store.image_queue.started.len())
    });
    h.advance(sec(3600));
    h.act(|t, cx| {
        assert!(
            t.store.image_queue.started.len() == started_n && skipped.iter().all(|&i| slot(t, i) == "none")
        );
        assert_eq!(draw(t, &[MAX, MAX], cx), 1);
    });
    h.check_eq(|t| slot(t, MAX), "ready");

    let mut h = AppHarness::open();
    h.act(|t, cx| {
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
        assert!(
            q_idle(t) && ready.len() == 5 && ready.contains(&29) && t.store.image_queue.started.len() < 30
        );
        assert!(
            (0..30).all(|i| matches!(slot(t, i), "ready" | "none")
                && t.store.images_px.retry_delay(&key(i)).is_none())
        );
    });

    let mut h = AppHarness::open();
    let (release, held) = std::sync::mpsc::channel::<()>();
    h.upd_cx(|t, cx| {
        fail(t, 0, bad_resp(), cx);
        evict(t, 1..ImageCache::BUDGET + 1);
        assert!(slot(t, 0) == "none" && t.store.images_px.begin(&key(0)));
        t.load_cached_image(
            key(0),
            move |_| {
                held.recv().ok();
                Ok(ImageData::Rgba { width: 1, height: 1, pixels: vec![0; 4] })
            },
            cx,
        );
        assert_eq!(t.store.image_queue.in_flight(), 2);
    });
    for _ in 0..1000 {
        if h.upd(|t| t.store.image_queue.in_flight()) == 1 {
            break;
        }
        h.app.run_until_held(1);
    }
    assert_eq!(h.upd(|t| t.store.image_queue.in_flight()), 1);
    h.upd(|t| assert!(slot(t, 0) == "loading" && t.store.images_px.retry_delay(&key(0)).is_none()));
    release.send(()).unwrap();
    h.app.run_until_idle();
    h.check_eq(|t| slot(t, 0), "ready");
    h.advance(sec(3600));
    h.check_eq(|t| slot(t, 0), "ready");
}

#[test]
fn retry_timers_backoff_reconnect_full_cap_and_cutoff_http_thumbnail() {
    let fail_key = |h: &mut AppHarness, k: &ImgKey, code: &'static str| {
        let k = k.clone();
        h.act(move |t, cx| {
            assert!(t.store.images_px.begin(&k));
            let err = api_err(code, "folo serve's answer was cut off");
            t.load_cached_image(k, move |_: &dyn Backend| Err(err), cx);
        });
    };
    fn backoff_retry(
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
        h.act(|t, cx| {
            t.retry_failed_image(DS, im, cx);
            assert!(t.image(DS, im, kind, cx).is_none());
        });
        h.check(|t| t.slot_state(&k) == "ready" && !t.image_failed(DS, im, kind));
    }

    for after_reconnect in [false, true] {
        let mut h = AppHarness::open();
        if after_reconnect {
            h.act(|t, cx| {
                (t.store.health, t.store.system) = (Load::Failed(down_err()), Load::Idle);
                t.ensure_core(cx);
            });
        }
        h.act(|t, cx| {
            assert!(!t.store.unreachable());
            fail(t, 0, down_err(), cx);
        });
        h.act(|t, cx| assert!(!t.store.unreachable() && slot(t, 0) == "failed" && draw(t, &[0], cx) == 0));
        h.advance(Duration::from_millis(1999));
        h.check_eq(|t| slot(t, 0), "failed");
        h.advance(Duration::from_millis(1));
        h.act(|t, cx| assert!(slot(t, 0) == "none" && draw(t, &[0], cx) == 1));
        h.check_eq(|t| slot(t, 0), "ready");
    }

    let mut h = AppHarness::open();
    let broken = || api_err("decode_failed", "not an image");
    h.act(|t, cx| {
        fail(t, 0, broken(), cx);
        fail(t, 1, broken(), cx);
    });
    h.act(|t, cx| {
        assert_eq!((slot(t, 0), slot(t, 1)), ("failed", "failed"));
        t.reconnected(cx);
        assert_eq!((slot(t, 0), slot(t, 1)), ("none", "none"));
        fail(t, 2, broken(), cx);
        fail(t, 3, broken(), cx);
    });
    h.act(|t, cx| {
        assert_eq!((slot(t, 2), slot(t, 3)), ("failed", "failed"));
        t.retry_all(cx);
        assert!((slot(t, 2), slot(t, 3)) == ("none", "none") && draw(t, &[0, 1, 2, 3], cx) == 4);
    });
    h.check(|t| (0..4).all(|i| slot(t, i) == "ready"));

    let mut h = AppHarness::open();
    h.act(|t, cx| {
        (0..30).for_each(|i| fail(t, i, bad_resp(), cx));
        assert_eq!(t.store.image_queue.in_flight(), MAX);
    });
    h.check(|t| (0..30).all(|i| slot(t, i) == "failed") && t.store.image_queue.started.len() == 30);
    h.advance(sec(2));
    h.act(|t, cx| {
        let ids: Vec<usize> = (0..30).collect();
        assert!((0..30).all(|i| slot(t, i) == "none") && t.store.image_queue.started.len() == 30);
        assert_eq!(
            (draw(t, &ids, cx), t.store.image_queue.in_flight(), t.store.image_queue.waiting()),
            (MAX, MAX, 30 - MAX)
        );
    });
    h.check(|t| t.store.image_queue.started.len() == 60 && (0..30).all(|i| slot(t, i) == "ready"));

    let mut h = AppHarness::open();
    let k = 40;
    h.act(|t, cx| fail(t, k, bad_resp(), cx));
    h.check_eq(|t| slot(t, k), "failed");
    h.advance(sec(1));
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.act(|t, cx| {
        ask_for(t, MAX, &fetched, cx);
        t.retry_failed_image(DS, &key(k).image, cx);
        assert!(draw(t, &[k], cx) == 0 && slot(t, k) == "loading");
        t.reconnected(cx);
        assert_eq!(slot(t, k), "loading");
    });
    h.check(|t| {
        slot(t, k) == "ready" && t.store.image_queue.started.iter().filter(|s| **s == key(k)).count() == 2
    });
    for s in [1, 3600] {
        h.advance(sec(s));
        h.check_eq(|t| slot(t, k), "ready");
    }

    let mut h = AppHarness::open();
    let tk = img_key("img_03417", ImgKind::Thumb);
    h.act(|t, _| t.store.api = Arc::new(MockBackend::new(4200, true).failing()));
    fail_key(&mut h, &tk, "server_unreachable");
    h.check_eq(|t| t.slot_state(&tk), "failed");
    h.act(|t, cx| {
        assert!(t.store.unreachable());
        (t.store.api, t.store.system) = (mock(), Load::Idle);
        t.ensure_core(cx);
    });
    h.act(|t, cx| {
        assert!(!t.store.unreachable() && t.slot_state(&tk) == "none");
        assert!(t.image(DS, "img_03417", ImgKind::Thumb, cx).is_none());
    });
    h.check_eq(|t| t.slot_state(&tk), "ready");

    let mut h = AppHarness::open();
    let codes = ["bad_response", "server_unreachable", "server_unreachable", "server_unreachable"];
    let fk = img_key("img_03417", ImgKind::Full);
    backoff_retry(&mut h, "img_03417", ImgKind::Full, &[2, 8, 32], |h, i| fail_key(h, &fk, codes[i]));

    let mut h = AppHarness::open();
    let show = |h: &mut AppHarness, im: &str, kind| {
        h.act(|t, cx| assert!(t.image(DS, im, kind, cx).is_none()));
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
    h.act(|t, cx| {
        assert!(
            t.image_failed(DS, "img_00001", ImgKind::Thumb)
                && !t.image_failed(DS, "img_00001", ImgKind::Full)
        );
        t.retry_failed_image(DS, "img_00001", cx);
    });
    show(&mut h, "img_00001", ImgKind::Thumb);

    let mut h = AppHarness::open();
    fail_key(&mut h, &tk, "bad_response");
    h.check_eq(|t| t.slot_state(&tk), "failed");
    h.advance(sec(1));
    h.reconnected();
    h.check(|t| t.slot_state(&tk) != "failed");
    fail_key(&mut h, &tk, "bad_response");
    h.advance(sec(1));
    h.check_eq(|t| t.slot_state(&tk), "failed");
    h.advance(sec(1));
    h.check(|t| t.slot_state(&tk) != "failed");

    let mut h = AppHarness::open();
    let wide = || ImageData::Rgba { width: 5000, height: 10, pixels: vec![9; 5000 * 10 * 4] };
    h.act(|t, cx| {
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
    backoff_retry(&mut h, "img_03417", ImgKind::Thumb, &[2, 8, 32], |h, _| {
        let (http, codes, k) = (http.clone(), codes.clone(), tk.clone());
        h.act(move |t, cx| {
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

#[test]
fn painted_unavailable_tiles_run_samples_bench_previews_and_playground_samples() {
    let marks = |h: &mut AppHarness| -> (usize, usize) {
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
    };
    let paint_unavail = |route: Route, setup: fn(&mut FoloApp)| {
        let api = mock();
        let mut h = AppHarness::open_icons(api.clone(), 1280., 3200.);
        api.fail_pixels(true);
        h.drive(|t, w, cx| t.navigate(route, w, cx));
        let look = |h: &mut AppHarness| {
            for _ in 0..2 {
                h.mutate(setup);
                marks(h);
            }
            marks(h)
        };
        for _ in 0..6 {
            look(&mut h);
            h.advance_idle(sec(40));
        }
        let (failed, failed_keys) = (look(&mut h), h.focus_keys());
        h.mutate(|t| {
            t.hold_loading = true;
            t.store.images_px.forget_failed();
        });
        let loading = look(&mut h);
        api.fail_pixels(false);
        h.mutate(|t| t.hold_loading = false);
        let loaded = look(&mut h);
        (h, api, (failed, failed_keys, loading, loaded))
    };
    let words = crate::screens::TILE_UNAVAILABLE.chars().filter(|c| !c.is_whitespace()).count();

    let (_, _, (failed, _, loading, loaded)) = paint_unavail(Route::Dataset(DS.into()), |_| {});
    let tiles = failed.0 - loading.0;
    assert!(tiles > 0 && failed.1 - loading.1 == tiles * words && loaded == loading);

    let (_, _, (failed, _, loading, loaded)) = paint_unavail(Route::Run("run_52e8".into()), |t| {
        t.page_scroll.set_offset(point(px(0.), -t.page_scroll.max_offset().height));
    });
    let cells = failed.0 - loading.0;
    assert!(cells >= 4 && failed.1 - loading.1 == cells * words && loaded == loading);

    let (mut h, api, (failed, fkeys, loading, loaded)) =
        paint_unavail(Route::Bench("bn_7a04".into()), |t| t.bench.tab = crate::bench::BenchTab::Plan);
    let previews = failed.0 - loading.0;
    assert!(previews > 0 && failed.1 == loading.1 && loaded == loading);
    assert!(fkeys.iter().filter(|k| k.starts_with("bench-preview-retry")).count() >= previews);
    h.read(|t| {
        let imgs = &t.bench.previews["bn_7a04"].ready().unwrap().images;
        assert!(imgs.iter().all(|i| !t.bench_image_failed("bn_7a04", &i.id, None)));
    });
    api.fail_pixels(true);
    h.mutate(|t| {
        t.store.images_px.forget_failed();
        t.store.images_px.clear();
    });
    for _ in 0..6 {
        marks(&mut h);
        h.advance_idle(sec(40));
    }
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
    let focus = h.theme(|t| t.focus);
    let rings =
        quads_in(h.scene(), |q| q.border_color == focus && q.border_widths.top >= ScaledPixels::from(2.));
    assert_ring_unclipped(&rings, true, "focused Retry ring");
    h.press("enter");
    marks(&mut h);
    h.check(|t| !t.bench_image_failed("bn_7a04", &image, None));
    h.press("tab");
    assert!(h.drive(|t, w, _| {
        t.focus.borrow().iter().any(|(k, fh)| fh.is_focused(w) && k.starts_with("bench-preview-retry-"))
    }));

    let (mut h, api, (failed, _, loading, loaded)) =
        paint_unavail(Route::Playground, |t| t.play_picker_open = true);
    assert!(failed.0 - loading.0 > 0 && failed.1 == loading.1 && loaded == loading);
    api.fail_pixels(true);
    h.mutate(|t| {
        t.store.images_px.clear();
    });
    for _ in 0..6 {
        marks(&mut h);
        h.advance_idle(sec(40));
    }
    let ds = h.read(|t| t.play_sample_dataset()).expect("sample dataset");
    let im =
        h.focus_keys().into_iter().find_map(|k| k.strip_prefix("play-sample-").map(str::to_string)).unwrap();
    h.check(|t| t.thumb_unavailable(&ds, &im));
    api.fail_pixels(false);
    h.advance(sec(3600));
    h.check(|t| t.thumb_unavailable(&ds, &im));
    h.act(|t, cx| t.play_dataset_image(&ds, &im, cx));
    marks(&mut h);
    let k = ImgKey { dataset: ds, image: im, kind: ImgKind::Thumb };
    h.check(|t| t.play_image.is_some() && t.slot_state(&k) == "ready");
}

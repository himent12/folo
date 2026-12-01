//! Image fetch queueing, priority, byte budget eviction, and failure retry timers (stress x4-soak-2).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use folo_ui::Context;

use super::FoloApp;
use super::test_helpers::{AppHarness, down_err};
use crate::api::{ApiError, ImageData};
use crate::store::{ImageCache, ImgKey, ImgKind, ImgSlot, Load, LoadQueue};

const DS: &str = "ds_3b91";
const MAX: usize = LoadQueue::<()>::MAX_IN_FLIGHT;

fn key(i: usize) -> ImgKey {
    ImgKey { dataset: DS.into(), image: format!("img_{:05}", i + 1), kind: ImgKind::Thumb }
}

fn keys(ids: impl IntoIterator<Item = usize>) -> Vec<ImgKey> {
    ids.into_iter().map(key).collect()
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

fn draw(t: &mut FoloApp, ids: &[usize], cx: &mut Context<FoloApp>) -> usize {
    let before = t.store.image_queue.started.len();
    for &i in ids {
        assert!(t.image(DS, &key(i).image, ImgKind::Thumb, cx).is_none());
    }
    t.store.image_queue.started.len() - before
}

fn slot(t: &FoloApp, i: usize) -> &'static str {
    match t.store.images_px.get(&key(i)) {
        None => "none",
        Some(ImgSlot::Loading) => "loading",
        Some(ImgSlot::Ready(_)) => "ready",
        Some(ImgSlot::Failed) => "failed",
    }
}

#[test]
fn fling_priority_scroll_back_skip_and_byte_budget_eviction() {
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
        fail(t, BIG, ApiError::new("bad_response", "cut off"), cx);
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
        assert!(skipped.iter().all(|&i| t.store.images_px.retry_delay(&key(i)).is_none()
            && !t.image_failed(DS, &key(i).image, ImgKind::Thumb)));
        (skipped, t.store.image_queue.started.len())
    });
    h.advance(Duration::from_secs(3600));
    h.drive(|t, _, cx| {
        assert!(
            t.store.image_queue.started.len() == started_n && skipped.iter().all(|&i| slot(t, i) == "none")
        );
        assert_eq!(draw(t, &[MAX, MAX], cx), 1);
    });
    assert_eq!(h.read(|t| slot(t, MAX)), "ready");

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
}

#[test]
fn retry_timers_reconnections_and_queued_retry_race_guards() {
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
        assert_eq!(h.read(|t| slot(t, 0)), "failed");
        h.advance(Duration::from_millis(1));
        h.drive(|t, _, cx| assert!(slot(t, 0) == "none" && draw(t, &[0], cx) == 1));
        assert_eq!(h.read(|t| slot(t, 0)), "ready");
    }

    // 2. reconnected() and retry_all() both forget failed images.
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
    assert!(h.read(|t| (0..4).all(|i| slot(t, i) == "ready")));

    // 3. Retry timers start no fetch until redrawn, and redrawn tiles obey MAX_IN_FLIGHT.
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        for i in 0..30 {
            fail(t, i, ApiError::new("bad_response", "cut off"), cx);
        }
        assert_eq!(t.store.image_queue.in_flight(), MAX);
    });
    h.read(|t| assert!((0..30).all(|i| slot(t, i) == "failed") && t.store.image_queue.started.len() == 30));
    h.advance(Duration::from_secs(2));
    h.drive(|t, _, cx| {
        assert!((0..30).all(|i| slot(t, i) == "none") && t.store.image_queue.started.len() == 30);
        let ids: Vec<usize> = (0..30).collect();
        assert_eq!(draw(t, &ids, cx), MAX);
        assert_eq!((t.store.image_queue.in_flight(), t.store.image_queue.waiting()), (MAX, 30 - MAX));
    });
    h.read(|t| assert!(t.store.image_queue.started.len() == 60 && (0..30).all(|i| slot(t, i) == "ready")));

    // 4. Queued retry surviving reconnect is not undone by old timer.
    let mut h = AppHarness::open();
    let k = 40;
    h.drive(|t, _, cx| fail(t, k, ApiError::new("bad_response", "cut"), cx));
    assert_eq!(h.read(|t| slot(t, k)), "failed");
    h.advance(Duration::from_secs(1));
    let fetched = Arc::new(Mutex::new(Vec::new()));
    h.drive(|t, _, cx| {
        ask_for(t, MAX, &fetched, cx);
        t.retry_failed_image(DS, &key(k).image, cx);
        assert!(draw(t, &[k], cx) == 0 && slot(t, k) == "loading");
        t.reconnected(cx);
        assert_eq!(slot(t, k), "loading");
    });
    h.read(|t| {
        assert!(
            slot(t, k) == "ready"
                && t.store.image_queue.started.iter().filter(|s| **s == key(k)).count() == 2
        )
    });
    for secs in [1, 3600] {
        h.advance(Duration::from_secs(secs));
        assert_eq!(h.read(|t| slot(t, k)), "ready");
    }
}

#[test]
fn a_fetch_for_a_tile_evicted_and_drawn_again_does_not_undo_the_newer_fetch() {
    let mut h = AppHarness::open();
    let (a, (release, held)) = (0, std::sync::mpsc::channel::<()>());
    h.update(|t, _, cx| {
        fail(t, a, ApiError::new("bad_response", "cut off"), cx);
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
    assert_eq!(h.read(|t| slot(t, a)), "ready");
    h.advance(Duration::from_secs(3600));
    assert_eq!(h.read(|t| slot(t, a)), "ready");
}

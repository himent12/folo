//! Painted-scene regression tests for unavailable image tiles/previews/samples across
//! Datasets, Run samples, Benchmarks Plan previews (with keyboard Retry), and Playground samples.

use std::sync::Arc;
use std::time::Duration;

use folo_ui::{Primitive, ScaledPixels, SpriteKind, point, px};

use super::test_helpers::{AppHarness, quads_in};
use super::{FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::store::{ImgKey, ImgKind, ImgSlot};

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
        h.advance(Duration::from_secs(40));
        h.app.run_until_idle();
    }
}

struct Painted {
    failed: (usize, usize),
    failed_keys: Vec<String>,
    loading: (usize, usize),
    loaded: (usize, usize),
}

fn paint(route: Route, setup: impl Fn(&mut FoloApp)) -> (AppHarness, Arc<MockBackend>, Painted) {
    let api = Arc::new(MockBackend::new(4200, true));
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
    let failed = look(&mut h);
    let failed_keys = h.focus_keys();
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

fn words() -> usize {
    crate::screens::TILE_UNAVAILABLE.chars().filter(|c| !c.is_whitespace()).count()
}

#[test]
fn a_failed_dataset_tile_says_image_unavailable_and_a_loading_or_loaded_one_does_not() {
    let (_, _, p) = paint(Route::Dataset("ds_3b91".into()), |_| {});
    let tiles = p.failed.0 - p.loading.0;
    assert!(tiles > 0 && p.failed.1 - p.loading.1 == tiles * words() && p.loaded == p.loading);
}

#[test]
fn a_failed_run_sample_says_image_unavailable() {
    let (_, _, p) = paint(Route::Run("run_52e8".into()), |this| {
        let max = this.page_scroll.max_offset().height;
        this.page_scroll.set_offset(point(px(0.), -max));
    });
    let cells = p.failed.0 - p.loading.0;
    assert!(cells >= 4 && p.failed.1 - p.loading.1 == cells * words() && p.loaded == p.loading);
}

#[test]
fn a_failed_bench_preview_is_marked_and_is_a_retry() {
    let (mut h, api, p) =
        paint(Route::Bench("bn_7a04".into()), |t| t.bench.tab = crate::bench::BenchTab::Plan);
    let previews = p.failed.0 - p.loading.0;
    assert!(previews > 0 && p.failed.1 == p.loading.1 && p.loaded == p.loading);
    assert!(p.failed_keys.iter().filter(|k| k.starts_with("bench-preview-retry")).count() >= previews);
    assert!(h.read(|t| {
        t.bench.previews["bn_7a04"]
            .ready()
            .unwrap()
            .images
            .iter()
            .all(|i| !t.bench_image_failed("bn_7a04", &i.id, None))
    }));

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
    h.advance(Duration::from_secs(3600));
    assert!(h.read(|t| t.bench_image_failed("bn_7a04", &image, None)));

    // Focused Retry paints whole unclipped ring; Enter loads; Tab moves to next failed preview.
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
    assert!(!h.read(|t| t.bench_image_failed("bn_7a04", &image, None)));
    h.press("tab");
    let focused = h.drive(|t, w, _| {
        t.focus.borrow().iter().find(|(_, fh)| fh.is_focused(w)).map(|(k, _)| k.to_string())
    });
    assert!(focused.as_deref().is_some_and(|k| k.starts_with("bench-preview-retry-")), "{focused:?}");
}

#[test]
fn a_failed_playground_sample_is_marked_and_opening_it_loads_its_thumbnail_again() {
    let (mut h, api, p) = paint(Route::Playground, |t| t.play_picker_open = true);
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
        .expect("sample drawn");
    assert!(h.read(|t| t.thumb_unavailable(&ds, &im)));
    api.fail_pixels(false);
    h.advance(Duration::from_secs(3600));
    assert!(h.read(|t| t.thumb_unavailable(&ds, &im)));

    h.drive(|t, _, cx| t.play_dataset_image(&ds, &im, cx));
    marks(&mut h);
    h.read(|t| {
        let key = ImgKey { dataset: ds.clone(), image: im.clone(), kind: ImgKind::Thumb };
        assert!(t.play_image.is_some() && matches!(t.store.images_px.get(&key), Some(ImgSlot::Ready(_))));
    });
}

//! Cache bounds: byte budgets hold under churn, and hits come back without re-rendering.

use crate::scenes::{Rng, alpha_mask, dsize, image, rect, sp};
use folo_ui::raster::{GlyphMask, MaskCache, Renderer};
use folo_ui::*;

#[test]
fn mask_cache_holds_its_budget_under_churn() {
    let budget = 64 << 10;
    let mut cache: MaskCache<u32> = MaskCache::with_budget(budget, 1000);
    let mut made = 0;
    for frame in 0..200u32 {
        cache.begin_frame();
        let mut used = 0;
        for k in (0..4).chain(frame * 10 + 1000..frame * 10 + 1010) {
            let m = cache
                .get_or_insert_with(&k, || {
                    made += 1;
                    Ok(Some(alpha_mask(32, 32, 7)))
                })
                .unwrap()
                .unwrap();
            used += m.byte_size() + 128;
        }
        cache.end_frame();
        assert!(cache.bytes() <= budget + used, "frame {frame}: {} bytes", cache.bytes());
    }
    assert_eq!(made, 4 + 200 * 10);
    let mut calls = 0;
    for _ in 0..2 {
        assert!(
            cache
                .get_or_insert_with(&7, || {
                    calls += 1;
                    Ok(None)
                })
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(calls, 2);
}

#[test]
fn mask_cache_drops_idle_entries() {
    let mut cache: MaskCache<u32> = MaskCache::with_budget(1 << 30, 3);
    cache.get_or_insert_with(&1, || Ok(Some(alpha_mask(4, 4, 0)))).unwrap();
    for _ in 0..5 {
        cache.end_frame();
    }
    assert!(cache.is_empty());
}

#[test]
fn glyph_mask_cache_stores_bounds_and_empty_glyphs_and_evicts_idle() {
    let mut cache: MaskCache<u32, GlyphMask> = MaskCache::with_budget(1 << 20, 2);
    let bounds = Bounds::new(point(DevicePixels(3), DevicePixels(-7)), dsize(4, 5));
    let (mut present_calls, mut empty_calls) = (0, 0);
    for _ in 0..3 {
        let entry = cache
            .get_or_insert_with(&1, || {
                present_calls += 1;
                Ok(Some(GlyphMask::Present { raster_bounds: bounds, mask: alpha_mask(4, 5, 255) }))
            })
            .unwrap()
            .unwrap();
        let GlyphMask::Present { raster_bounds, mask } = entry else { panic!("expected Present") };
        assert_eq!((raster_bounds, mask.into_alpha().unwrap().size), (bounds, dsize(4, 5)));

        let empty = cache
            .get_or_insert_with(&2, || {
                empty_calls += 1;
                Ok(Some(GlyphMask::Empty))
            })
            .unwrap()
            .unwrap();
        assert!(matches!(empty, GlyphMask::Empty));
    }
    assert_eq!((present_calls, empty_calls, cache.len()), (1, 1, 2));
    for _ in 0..4 {
        cache.end_frame();
    }
    assert!(cache.is_empty());
}

#[test]
fn renderer_caches_hold_their_budget_under_image_churn() {
    let mut rng = Rng(77);
    let budget = 2 << 20;
    let mut r = Renderer::with_threads(1);
    r.set_cache_budget(budget);
    let mut fb = Framebuffer::new(400, 300);
    let mut peak = 0;
    for frame in 0..40 {
        let mut s = Scene::new();
        for i in 0..4 {
            s.push_image(Image {
                bounds: rect((i * 100) as f32, 0., 200., 150.),
                clip: rect(0., 0., 400., 300.),
                corner_radii: Corners::default(),
                image: image(&mut rng, 30, 20, false),
                frame: 0,
                grayscale: false,
                opacity: 1.,
            });
            s.push_shadow(Shadow {
                bounds: rect(20. + frame as f32 * 3. + i as f32, 160., 300., 100.),
                clip: rect(0., 0., 400., 300.),
                corner_radii: Corners::all(sp(6.)),
                color: hsla(0., 0., 0., 0.3),
                blur_radius: sp(8.),
            });
        }
        r.render(&s, GlyphBlend::IDENTITY, &mut fb);
        peak = peak.max(r.cache_bytes());
    }
    assert!(peak <= budget + (1 << 20), "peak {peak}");
}

#[test]
fn png_round_trip() {
    let file = folo_test_support::TestFile::new("raster-png", "frame.png");
    let mut fb = Framebuffer::new(5, 3);
    for (i, p) in fb.pixels.iter_mut().enumerate() {
        *p = (i as u32 * 0x0012_3457) & 0x00ff_ffff;
    }
    folo_ui::raster::debug::write_png(&fb, file.path()).unwrap();
    assert_eq!(folo_ui::raster::debug::read_png(file.path()).unwrap(), fb);
}

#[test]
fn mask_cache_throttles_long_idle_sweeps_and_reclaims_under_budget() {
    let mut cache: MaskCache<u32> = MaskCache::with_budget(1 << 30, 64);
    cache.get_or_insert_with(&1, || Ok(Some(alpha_mask(4, 4, 1)))).unwrap();
    for _ in 0..=64 {
        cache.end_frame();
    }
    assert_eq!(cache.len(), 1);
    for _ in 65..=128 {
        cache.end_frame();
    }
    assert!(cache.is_empty());

    // Under budget on a non-sweep frame: both expired entries drop immediately (leaving only key 3).
    let mut tight: MaskCache<u32> = MaskCache::with_budget(310, 64);
    for key in [1u32, 2u32] {
        tight.get_or_insert_with(&key, || Ok(Some(alpha_mask(8, 8, key as u8)))).unwrap();
    }
    for _ in 0..66 {
        tight.end_frame();
    }
    assert_eq!(tight.len(), 2);
    tight.get_or_insert_with(&3, || Ok(Some(alpha_mask(10, 10, 3)))).unwrap();
    tight.end_frame();
    assert_eq!(tight.len(), 1);
    let mut rebuilt = false;
    tight
        .get_or_insert_with(&3, || {
            rebuilt = true;
            Ok(None)
        })
        .unwrap();
    assert!(!rebuilt);
}

#[test]
fn mask_cache_get_or_insert_with_by_avoids_key_construction_on_hit() {
    let mut cache: MaskCache<String> = MaskCache::with_budget(1 << 20, 64);
    let (mut key_builds, mut val_builds) = (0, 0);
    for _ in 0..4 {
        let mask = cache
            .get_or_insert_with_by(
                "icons/check.svg",
                || {
                    key_builds += 1;
                    String::from("icons/check.svg")
                },
                || {
                    val_builds += 1;
                    Ok(Some(alpha_mask(4, 4, 9)))
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(mask.into_alpha().unwrap().size, dsize(4, 4));
    }
    assert_eq!((key_builds, val_builds), (1, 1));

    let res = cache
        .get_or_insert_with_by(
            "icons/missing.svg",
            || {
                key_builds += 1;
                String::from("icons/missing.svg")
            },
            || Ok(None),
        )
        .unwrap();
    assert!(res.is_none() && key_builds == 1);
}

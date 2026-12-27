//! Cache bounds: byte budgets hold under churn, idle eviction, and zero-alloc hits.

use crate::scenes::{Rng, alpha_mask, dsize, image, rect, sp};
use folo_ui::raster::{GlyphMask, MaskCache, Renderer};
use folo_ui::*;

#[test]
fn mask_and_glyph_caches_budget_idle_eviction_and_borrowed_lookup() {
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

    // Idle eviction + long-idle sweep throttling + under-budget reclamation.
    let mut idle: MaskCache<u32> = MaskCache::with_budget(1 << 30, 3);
    idle.get_or_insert_with(&1, || Ok(Some(alpha_mask(4, 4, 0)))).unwrap();
    for _ in 0..5 {
        idle.end_frame();
    }
    assert!(idle.is_empty());

    let mut sweep: MaskCache<u32> = MaskCache::with_budget(1 << 30, 64);
    sweep.get_or_insert_with(&1, || Ok(Some(alpha_mask(4, 4, 1)))).unwrap();
    for _ in 0..=64 {
        sweep.end_frame();
    }
    assert_eq!(sweep.len(), 1);
    for _ in 65..=128 {
        sweep.end_frame();
    }
    assert!(sweep.is_empty());

    let mut tight: MaskCache<u32> = MaskCache::with_budget(310, 64);
    for k in [1u32, 2] {
        tight.get_or_insert_with(&k, || Ok(Some(alpha_mask(8, 8, k as u8)))).unwrap();
    }
    for _ in 0..66 {
        tight.end_frame();
    }
    assert_eq!(tight.len(), 2);
    tight.get_or_insert_with(&3, || Ok(Some(alpha_mask(10, 10, 3)))).unwrap();
    tight.end_frame();
    let mut rebuilt = false;
    tight
        .get_or_insert_with(&3, || {
            rebuilt = true;
            Ok(None)
        })
        .unwrap();
    assert!(tight.len() == 1 && !rebuilt);

    // GlyphMask cache stores bounds + empty glyphs and evicts idle.
    let mut gcache: MaskCache<u32, GlyphMask> = MaskCache::with_budget(1 << 20, 2);
    let bounds = Bounds::new(point(DevicePixels(3), DevicePixels(-7)), dsize(4, 5));
    let (mut pc, mut ec) = (0, 0);
    for _ in 0..3 {
        let GlyphMask::Present { raster_bounds, mask } = gcache
            .get_or_insert_with(&1, || {
                pc += 1;
                Ok(Some(GlyphMask::Present { raster_bounds: bounds, mask: alpha_mask(4, 5, 255) }))
            })
            .unwrap()
            .unwrap()
        else {
            panic!("expected Present")
        };
        assert_eq!((raster_bounds, mask.into_alpha().unwrap().size), (bounds, dsize(4, 5)));
        assert!(matches!(
            gcache
                .get_or_insert_with(&2, || {
                    ec += 1;
                    Ok(Some(GlyphMask::Empty))
                })
                .unwrap()
                .unwrap(),
            GlyphMask::Empty
        ));
    }
    assert_eq!((pc, ec, gcache.len()), (1, 1, 2));
    for _ in 0..4 {
        gcache.end_frame();
    }
    assert!(gcache.is_empty());

    // Borrowed lookup avoids key construction on hit or None.
    let mut bcache: MaskCache<String> = MaskCache::with_budget(1 << 20, 64);
    let (mut kb, mut vb) = (0, 0);
    for _ in 0..4 {
        let m = bcache
            .get_or_insert_with_by(
                "icons/check.svg",
                || {
                    kb += 1;
                    "icons/check.svg".into()
                },
                || {
                    vb += 1;
                    Ok(Some(alpha_mask(4, 4, 9)))
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(m.into_alpha().unwrap().size, dsize(4, 4));
    }
    let res = bcache
        .get_or_insert_with_by(
            "icons/missing.svg",
            || {
                kb += 1;
                "icons/missing.svg".into()
            },
            || Ok(None),
        )
        .unwrap();
    assert!(res.is_none() && (kb, vb) == (1, 1));
}

#[test]
fn renderer_cache_budget_and_png_round_trip() {
    let (mut rng, budget) = (Rng::new(77), 2 << 20);
    let mut r = Renderer::with_threads(1);
    r.set_cache_budget(budget);
    let (mut fb, mut peak) = (Framebuffer::new(400, 300), 0);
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

    let file = folo_test_support::TestFile::new("raster-png", "frame.png");
    let mut fb = Framebuffer::new(5, 3);
    for (i, p) in fb.pixels.iter_mut().enumerate() {
        *p = (i as u32 * 0x0012_3457) & 0x00ff_ffff;
    }
    folo_ui::raster::debug::write_png(&fb, file.path()).unwrap();
    assert_eq!(folo_ui::raster::debug::read_png(file.path()).unwrap(), fb);
}

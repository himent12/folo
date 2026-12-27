//! DESIGN.md's incremental invariant (random scenes, multi-threaded, resize, degenerate inputs).

use crate::scenes::{
    Assets, Rng, TEST_BLEND, dsize, fresh_render, mutate, plain_quad, rect, scene, scene_of, sp,
};
use folo_ui::raster::Renderer;
use folo_ui::*;
use std::sync::{Arc, Barrier};

const W: u32 = 333;
const H: u32 = 211;
const DW: u32 = 128;
const DH: u32 = 96;

fn covered(damage: &[Bounds<DevicePixels>], x: u32, y: u32) -> bool {
    let (x, y) = (x as i32, y as i32);
    damage.iter().any(|b| {
        x >= b.origin.x.0
            && y >= b.origin.y.0
            && x < b.origin.x.0 + b.size.width.0
            && y < b.origin.y.0 + b.size.height.0
    })
}

fn dquad(b: Bounds<ScaledPixels>, bg: impl Into<Background>) -> Quad {
    plain_quad(b, rect(0., 0., DW as f32, DH as f32), bg)
}

fn incremental_check(a: &Scene, b: &Scene, ba: GlyphBlend, bb: GlyphBlend) -> Result<(), String> {
    let (mut r, mut fb) = (Renderer::with_threads(1), Framebuffer::new(DW, DH));
    r.render(a, ba, &mut fb);
    r.render(b, bb, &mut fb);
    let want = fresh_render(b, DW, DH, 1, bb);
    assert_eq!(fb.pixels.len(), want.pixels.len());
    match fb.pixels.iter().zip(&want.pixels).position(|(g, w)| g != w) {
        None => Ok(()),
        Some(i) => Err(format!(
            "({}, {}): {:#08x} != {:#08x}",
            i as u32 % DW,
            i as u32 / DW,
            fb.pixels[i],
            want.pixels[i]
        )),
    }
}

#[test]
fn incremental_equals_fresh_for_every_thread_count() {
    for seed in 0..12u64 {
        let mut rng = Rng::new(seed * 7919 + 1);
        let assets = Assets::new(&mut rng);
        let n = 60 + rng.int(0, 60) as usize;
        let mut s = scene(&mut rng, &assets, n, W as f32, H as f32);
        let (mut incr, mut fbs, first) = (
            [Renderer::with_threads(1), Renderer::with_threads(4)],
            [Framebuffer::new(W, H), Framebuffer::new(W, H)],
            s.clone(),
        );
        for step in 0..6 {
            if step == 4 {
                s = first.clone();
            } else if step > 0 {
                s = mutate(&mut rng, &assets, &s, W as f32, H as f32);
            }
            let want = fresh_render(&s, W, H, 1, TEST_BLEND);
            assert_eq!(fresh_render(&s, W, H, 4, TEST_BLEND).pixels, want.pixels, "seed {seed} step {step}");
            for (r, fb) in incr.iter_mut().zip(fbs.iter_mut()) {
                let before = fb.pixels.clone();
                let dmg = r.render(&s, TEST_BLEND, fb);
                assert_eq!(fb.pixels, want.pixels, "seed {seed} step {step} threads {}", r.threads());
                for y in 0..H {
                    for x in 0..W {
                        let i = (y * W + x) as usize;
                        assert!(before[i] == fb.pixels[i] || covered(&dmg, x, y));
                    }
                }
                for b in &dmg {
                    assert!(
                        b.origin.x.0 % 64 == 0
                            && b.origin.y.0 % 64 == 0
                            && b.origin.x.0 + b.size.width.0 <= W as i32
                            && b.origin.y.0 + b.size.height.0 <= H as i32
                    );
                }
                assert!(r.render(&s.clone(), TEST_BLEND, fb).is_empty() && fb.pixels == want.pixels);
            }
        }
    }
}

#[test]
fn parallel_front_end_and_concurrent_multi_render_match_reference() {
    let mut rng = Rng::new(2024);
    let assets = Assets::new(&mut rng);
    let mut s = scene(&mut rng, &assets, 6500, W as f32, H as f32);
    let (mut one, mut many) = (Renderer::with_threads(1), Renderer::with_threads(6));
    let (mut a, mut b) = (Framebuffer::new(W, H), Framebuffer::new(W, H));
    for step in 0..3 {
        if step > 0 {
            s = mutate(&mut rng, &assets, &s, W as f32, H as f32);
        }
        let (da, db) = (one.render(&s, TEST_BLEND, &mut a), many.render(&s, TEST_BLEND, &mut b));
        assert_eq!((&a.pixels, &da), (&b.pixels, &db), "step {step}");
        assert_eq!(fresh_render(&s, W, H, 1, TEST_BLEND).pixels, a.pixels, "step {step}");
    }

    let s = Arc::new(s);
    let reference = Arc::new(fresh_render(&s, W, H, 1, TEST_BLEND).pixels);
    let counts = [1usize, 2, 4, 8, 2, 4];
    let barrier = Arc::new(Barrier::new(counts.len()));
    let handles: Vec<_> = counts
        .into_iter()
        .map(|threads| {
            let (s, want, barrier) = (Arc::clone(&s), Arc::clone(&reference), Arc::clone(&barrier));
            std::thread::spawn(move || {
                let (mut r, mut fb) = (Renderer::with_threads(threads), Framebuffer::new(W, H));
                barrier.wait();
                for iter in 0..3 {
                    fb.fill(0x0013_579b ^ (iter * 0x0101_0101));
                    r.invalidate();
                    r.render(&s, TEST_BLEND, &mut fb);
                    assert_eq!(fb.pixels, *want, "threads={threads} iter={iter}");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn resize_invalidate_blend_zero_sized_and_degenerate_floats() {
    let mut rng = Rng::new(99);
    let assets = Assets::new(&mut rng);
    let s = scene(&mut rng, &assets, 80, W as f32, H as f32);
    let (mut r, mut fb) = (Renderer::with_threads(2), Framebuffer::new(W, H));
    r.render(&s, TEST_BLEND, &mut fb);

    // Resize + invalidate + blend switch.
    let (w2, h2) = (W - 50, H + 13);
    let mut fb2 = Framebuffer::new(w2, h2);
    fb2.fill(0x0012_3456);
    let dmg = r.render(&s, TEST_BLEND, &mut fb2);
    let want = fresh_render(&s, w2, h2, 1, TEST_BLEND);
    assert_eq!(
        (dmg.iter().map(|b| b.size.width.0 * b.size.height.0).sum::<i32>(), &fb2.pixels),
        ((w2 * h2) as i32, &want.pixels)
    );
    fb2.fill(0x00ff_00ff);
    r.invalidate();
    r.render(&s, TEST_BLEND, &mut fb2);
    assert_eq!(fb2.pixels, want.pixels);
    assert!(!r.render(&s, GlyphBlend::IDENTITY, &mut fb2).is_empty());
    assert_eq!(fb2.pixels, fresh_render(&s, w2, h2, 1, GlyphBlend::IDENTITY).pixels);

    // Zero-sized frames draw nothing and next frame repaints.
    let sq = scene_of([Primitive::Quad(dquad(rect(4., 4., 100., 70.), rgb(0x336699)))]);
    let (mut rz, mut fbz) = (Renderer::with_threads(2), Framebuffer::new(DW, DH));
    rz.render(&sq, GlyphBlend::IDENTITY, &mut fbz);
    for (w, h) in [(0, 0), (DW, 0), (0, DH), (0, 0)] {
        assert!(
            rz.render(&sq, GlyphBlend::IDENTITY, &mut Framebuffer::new(w, h)).is_empty()
                && rz.stats().tiles == 0
        );
    }
    fbz.fill(0x00ff_00ff);
    let dmg = rz.render(&sq, GlyphBlend::IDENTITY, &mut fbz);
    assert_eq!(
        (dmg.iter().map(|b| b.size.width.0 * b.size.height.0).sum::<i32>(), &fbz.pixels),
        ((DW * DH) as i32, &fresh_render(&sq, DW, DH, 1, GlyphBlend::IDENTITY).pixels)
    );

    // NaN alpha doesn't hide underneath + non-finite quad fields preserve invariant.
    let opaque = dquad(rect(0., 0., 64., 64.), white());
    let mut nan = opaque.clone();
    nan.background.solid.a = f32::NAN;
    incremental_check(
        &scene_of([Primitive::Quad(opaque)]),
        &scene_of([Primitive::Quad(nan.clone())]),
        GlyphBlend::IDENTITY,
        GlyphBlend::IDENTITY,
    )
    .unwrap();
    assert_eq!(
        fresh_render(
            &scene_of([Primitive::Quad(dquad(rect(0., 0., 64., 64.), rgb(0x336699))), Primitive::Quad(nan)]),
            DW,
            DH,
            1,
            GlyphBlend::IDENTITY
        )
        .pixel(10, 10),
        0x336699
    );

    let base = || {
        let mut q = dquad(rect(3., 5., 90., 70.), white());
        q.corner_radii = Corners::all(sp(6.));
        q.border_widths = Edges::all(sp(2.));
        q.border_color = hsla(0.6, 0.5, 0.5, 1.);
        q
    };
    type Poke = (&'static str, fn(&mut Quad, f32));
    let pokes: [Poke; 9] = [
        ("bg.a", |q, v| q.background.solid.a = v),
        ("r.tl", |q, v| q.corner_radii.top_left = sp(v)),
        ("r.br", |q, v| q.corner_radii.bottom_right = sp(v)),
        ("w.l", |q, v| q.border_widths.left = sp(v)),
        ("w.t", |q, v| q.border_widths.top = sp(v)),
        ("bc.a", |q, v| q.border_color.a = v),
        ("w", |q, v| q.bounds.size.width = sp(v)),
        ("x", |q, v| q.bounds.origin.x = sp(v)),
        ("plain_r", |q, v| {
            q.border_widths = Edges::default();
            q.corner_radii = Corners::all(sp(v));
        }),
    ];
    for (what, poke) in pokes {
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut q = base();
            poke(&mut q, v);
            let a = scene_of([Primitive::Quad(base())]);
            let b = scene_of([
                Primitive::Quad(dquad(rect(0., 0., DW as f32, DH as f32), white())),
                Primitive::Quad(q),
            ]);
            incremental_check(&a, &b, GlyphBlend::IDENTITY, GlyphBlend::IDENTITY)
                .unwrap_or_else(|e| panic!("{what}={v} on: {e}"));
            incremental_check(&b, &a, GlyphBlend::IDENTITY, GlyphBlend::IDENTITY)
                .unwrap_or_else(|e| panic!("{what}={v} back: {e}"));
        }
    }

    // Glyph blend `apply` flag distinguishes blends.
    let off = GlyphBlend { gamma_ratios: [0., 0., 0., 1.], grayscale_enhanced_contrast: 1., apply: false };
    let on = GlyphBlend {
        gamma_ratios: [f32::from_bits(1), 0., 0., 1.],
        grayscale_enhanced_contrast: 1.,
        apply: true,
    };
    let sg = scene_of([Primitive::MonoSprite(MonoSprite {
        bounds: rect(10., 10., 8., 8.),
        clip: rect(0., 0., DW as f32, DH as f32),
        color: white(),
        mask: Arc::new(AlphaMask::new(dsize(8, 8), vec![128u8; 64])),
        kind: SpriteKind::Glyph,
    })]);
    assert_ne!(
        fresh_render(&sg, DW, DH, 1, off).pixel(12, 12),
        fresh_render(&sg, DW, DH, 1, on).pixel(12, 12)
    );
    incremental_check(&sg, &sg, off, on).unwrap();
    incremental_check(&sg, &sg, on, off).unwrap();
}

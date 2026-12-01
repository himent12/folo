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
    damage.iter().any(|b| {
        let (x, y) = (x as i32, y as i32);
        x >= b.origin.x.0
            && y >= b.origin.y.0
            && x < b.origin.x.0 + b.size.width.0
            && y < b.origin.y.0 + b.size.height.0
    })
}

fn dquad(b: Bounds<ScaledPixels>, bg: impl Into<Background>) -> Quad {
    plain_quad(b, rect(0., 0., DW as f32, DH as f32), bg)
}

fn incremental_check(a: &Scene, b: &Scene, blend_a: GlyphBlend, blend_b: GlyphBlend) -> Result<(), String> {
    let mut r = Renderer::with_threads(1);
    let mut fb = Framebuffer::new(DW, DH);
    r.render(a, blend_a, &mut fb);
    r.render(b, blend_b, &mut fb);
    let want = fresh_render(b, DW, DH, 1, blend_b);
    assert_eq!(fb.pixels.len(), want.pixels.len());
    match fb.pixels.iter().zip(&want.pixels).position(|(g, w)| g != w) {
        None => Ok(()),
        Some(i) => Err(format!(
            "({}, {}): incremental {:#08x}, fresh {:#08x}",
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
        let mut rng = Rng(seed * 7919 + 1);
        let assets = Assets::new(&mut rng);
        let n = 60 + rng.i(0, 60) as usize;
        let mut s = scene(&mut rng, &assets, n, W as f32, H as f32);
        let mut incr = [Renderer::with_threads(1), Renderer::with_threads(4)];
        let mut fbs = [Framebuffer::new(W, H), Framebuffer::new(W, H)];
        let first = s.clone();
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
                let damage = r.render(&s, TEST_BLEND, fb);
                assert_eq!(fb.pixels, want.pixels, "seed {seed} step {step} threads {}", r.threads());
                for y in 0..H {
                    for x in 0..W {
                        let i = (y * W + x) as usize;
                        assert!(
                            before[i] == fb.pixels[i] || covered(&damage, x, y),
                            "({x}, {y}) outside damage"
                        );
                    }
                }
                for b in &damage {
                    assert!(b.origin.x.0 % 64 == 0 && b.origin.y.0 % 64 == 0);
                    assert!(
                        b.origin.x.0 + b.size.width.0 <= W as i32
                            && b.origin.y.0 + b.size.height.0 <= H as i32
                    );
                }
                assert!(r.render(&s.clone(), TEST_BLEND, fb).is_empty(), "unchanged scene returned damage");
                assert_eq!(fb.pixels, want.pixels);
            }
        }
    }
}

#[test]
fn resize_and_invalidate_repaint_everything() {
    let mut rng = Rng(99);
    let assets = Assets::new(&mut rng);
    let s = scene(&mut rng, &assets, 80, W as f32, H as f32);
    let mut r = Renderer::with_threads(2);
    let mut fb = Framebuffer::new(W, H);
    r.render(&s, TEST_BLEND, &mut fb);

    let (w2, h2) = (W - 50, H + 13);
    let mut fb2 = Framebuffer::new(w2, h2);
    fb2.fill(0x0012_3456);
    let damage = r.render(&s, TEST_BLEND, &mut fb2);
    assert_eq!(damage.iter().map(|b| b.size.width.0 * b.size.height.0).sum::<i32>(), (w2 * h2) as i32);
    let want = fresh_render(&s, w2, h2, 1, TEST_BLEND);
    assert_eq!(fb2.pixels, want.pixels);

    fb2.fill(0x00ff_00ff);
    r.invalidate();
    r.render(&s, TEST_BLEND, &mut fb2);
    assert_eq!(fb2.pixels, want.pixels);
}

#[test]
fn a_new_glyph_blend_repaints() {
    let mut rng = Rng(5);
    let assets = Assets::new(&mut rng);
    let s = scene(&mut rng, &assets, 40, W as f32, H as f32);
    let mut r = Renderer::with_threads(1);
    let mut fb = Framebuffer::new(W, H);
    r.render(&s, TEST_BLEND, &mut fb);
    assert!(!r.render(&s, GlyphBlend::IDENTITY, &mut fb).is_empty());
    assert_eq!(fb.pixels, fresh_render(&s, W, H, 1, GlyphBlend::IDENTITY).pixels);
}

#[test]
fn big_scenes_take_the_parallel_front_end_identically() {
    let mut rng = Rng(2024);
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
}

#[test]
fn concurrent_multi_render_is_byte_identical_across_thread_counts_and_workers() {
    let mut rng = Rng(308_006);
    let assets = Assets::new(&mut rng);
    let s = Arc::new(scene(&mut rng, &assets, 6200, W as f32, H as f32));
    let reference = Arc::new(fresh_render(&s, W, H, 1, TEST_BLEND).pixels);
    let thread_counts = [1usize, 2, 4, 8, 2, 4];
    let barrier = Arc::new(Barrier::new(thread_counts.len()));

    let handles: Vec<_> = thread_counts
        .into_iter()
        .map(|threads| {
            let (s, want, barrier) = (Arc::clone(&s), Arc::clone(&reference), Arc::clone(&barrier));
            std::thread::spawn(move || -> Result<(), String> {
                let mut r = Renderer::with_threads(threads);
                let mut fb = Framebuffer::new(W, H);
                barrier.wait();
                for iter in 0..3 {
                    fb.fill(0x0013_579b ^ (iter * 0x0101_0101));
                    r.invalidate();
                    r.render(&s, TEST_BLEND, &mut fb);
                    if fb.pixels != *want {
                        return Err(format!("threads={threads} iter={iter}: diverged"));
                    }
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join().expect("render worker panicked").expect("concurrent render matched 1-thread reference");
    }
}

#[test]
fn zero_sized_frames_draw_nothing_and_the_next_frame_repaints() {
    let s = scene_of([Primitive::Quad(dquad(rect(4., 4., 100., 70.), rgb(0x336699)))]);
    let mut r = Renderer::with_threads(2);
    let mut fb = Framebuffer::new(DW, DH);
    r.render(&s, GlyphBlend::IDENTITY, &mut fb);
    for (w, h) in [(0, 0), (DW, 0), (0, DH), (0, 0)] {
        let mut empty = Framebuffer::new(w, h);
        assert!(r.render(&s, GlyphBlend::IDENTITY, &mut empty).is_empty());
        assert_eq!(r.stats().tiles, 0);
    }
    fb.fill(0x00ff_00ff);
    let damage = r.render(&s, GlyphBlend::IDENTITY, &mut fb);
    assert_eq!(damage.iter().map(|b| b.size.width.0 * b.size.height.0).sum::<i32>(), (DW * DH) as i32);
    assert_eq!(fb.pixels, fresh_render(&s, DW, DH, 1, GlyphBlend::IDENTITY).pixels);
}

#[test]
fn a_nan_alpha_quad_does_not_hide_what_is_under_it() {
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

    let under = dquad(rect(0., 0., 64., 64.), rgb(0x336699));
    let fb = fresh_render(
        &scene_of([Primitive::Quad(under), Primitive::Quad(nan)]),
        DW,
        DH,
        1,
        GlyphBlend::IDENTITY,
    );
    assert_eq!(fb.pixel(10, 10), 0x336699);
}

#[test]
fn non_finite_quad_fields_keep_the_invariant() {
    let base = || {
        let mut q = dquad(rect(3., 5., 90., 70.), white());
        q.corner_radii = Corners::all(sp(6.));
        q.border_widths = Edges::all(sp(2.));
        q.border_color = hsla(0.6, 0.5, 0.5, 1.);
        q
    };
    type Poke = fn(&mut Quad, f32);
    let pokes: [(&str, Poke); 9] = [
        ("background alpha", |q, v| q.background.solid.a = v),
        ("top-left radius", |q, v| q.corner_radii.top_left = sp(v)),
        ("bottom-right radius", |q, v| q.corner_radii.bottom_right = sp(v)),
        ("left border", |q, v| q.border_widths.left = sp(v)),
        ("top border", |q, v| q.border_widths.top = sp(v)),
        ("border alpha", |q, v| q.border_color.a = v),
        ("width", |q, v| q.bounds.size.width = sp(v)),
        ("x", |q, v| q.bounds.origin.x = sp(v)),
        ("plain radius", |q, v| {
            q.border_widths = Edges::default();
            q.corner_radii = Corners::all(sp(v));
        }),
    ];
    let mut failures = Vec::new();
    for (what, poke) in pokes {
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut q = base();
            poke(&mut q, v);
            let a = scene_of([Primitive::Quad(base())]);
            let b = scene_of([
                Primitive::Quad(dquad(rect(0., 0., DW as f32, DH as f32), white())),
                Primitive::Quad(q),
            ]);
            for (from, to, dir) in [(&a, &b, "on"), (&b, &a, "back")] {
                if let Err(e) = incremental_check(from, to, GlyphBlend::IDENTITY, GlyphBlend::IDENTITY) {
                    failures.push(format!("{what} = {v} ({dir}): {e}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn glyph_tables_tell_blends_apart_by_apply() {
    let off = GlyphBlend { gamma_ratios: [0., 0., 0., 1.], grayscale_enhanced_contrast: 1., apply: false };
    let on = GlyphBlend {
        gamma_ratios: [f32::from_bits(1), 0., 0., 1.],
        grayscale_enhanced_contrast: 1.,
        apply: true,
    };
    let s = scene_of([Primitive::MonoSprite(MonoSprite {
        bounds: rect(10., 10., 8., 8.),
        clip: rect(0., 0., DW as f32, DH as f32),
        color: white(),
        mask: Arc::new(AlphaMask::new(dsize(8, 8), vec![128u8; 64])),
        kind: SpriteKind::Glyph,
    })]);
    assert_ne!(fresh_render(&s, DW, DH, 1, off).pixel(12, 12), fresh_render(&s, DW, DH, 1, on).pixel(12, 12));
    incremental_check(&s, &s, off, on).unwrap();
    incremental_check(&s, &s, on, off).unwrap();
}

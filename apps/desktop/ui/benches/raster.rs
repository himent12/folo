//! The tile renderer on a synthetic busy frame resembling FOLO Desktop at scale 1.5.
//! Run: `cargo bench -p folo-ui --bench raster` (release). `-- 1080`, `-- 4k`, or `-- breakdown`.

use folo_ui::raster::Renderer;
use folo_ui::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SCALE: f32 = 1.5;
const WARMUP: usize = 3;
const BLEND: GlyphBlend = GlyphBlend::new([0.149_355_4, -0.226_006_7, 0.026_559_83, -0.034_591_47], 1.0);

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn i(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo) as u64) as i32
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn sp(v: f32) -> ScaledPixels {
    ScaledPixels::from(v)
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(sp(x), sp(y)), size(sp(w), sp(h)))
}

struct Assets {
    glyphs: Vec<Arc<AlphaMask>>,
    icons: Vec<Arc<AlphaMask>>,
    images: Vec<Arc<RenderImage>>,
    paths: Vec<Vec<(f32, f32)>>,
}

impl Assets {
    fn generate(random_walk_paths: bool) -> Self {
        let mut rng = Rng(7);
        let paths = (0..32)
            .map(|_| {
                let mut y = 0.5f32;
                (0..500)
                    .map(|i| {
                        let py = if random_walk_paths {
                            y = (y + (rng.f() - 0.5) * 0.08).clamp(0., 1.);
                            y
                        } else {
                            rng.f()
                        };
                        (i as f32 / 499., py)
                    })
                    .collect()
            })
            .collect();
        let glyphs = (0..120)
            .map(|_| {
                let (w, h) = (rng.i(5, 13), rng.i(11, 19));
                let mut d = vec![0f32; (w * h) as usize];
                for _ in 0..rng.i(1, 4) {
                    let (kind, at, width) = (rng.i(0, 3), rng.f(), 1.2 + rng.f() * 1.3);
                    for y in 0..h {
                        for x in 0..w {
                            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                            let dist = match kind {
                                0 => (fx - (1. + at * (w as f32 - 2.))).abs(),
                                1 => (fy - (2. + at * (h as f32 - 4.))).abs(),
                                _ => (fx - (1. + at * 2.) - (fy * (w as f32 - 4.) / h as f32)).abs(),
                            };
                            let v = &mut d[(y * w + x) as usize];
                            *v = v.max((width / 2. + 0.5 - dist).clamp(0., 1.));
                        }
                    }
                }
                let bytes: Vec<u8> = d.iter().map(|v| (v * 255. + 0.5) as u8).collect();
                Arc::new(AlphaMask::new(size(DevicePixels(w), DevicePixels(h)), bytes))
            })
            .collect();
        let icons = (0..8)
            .map(|_| {
                let d: Vec<u8> =
                    (0..48 * 48).map(|_| if rng.i(0, 3) == 0 { 0 } else { rng.i(0, 256) as u8 }).collect();
                Arc::new(AlphaMask::new(size(DevicePixels(48), DevicePixels(48)), d))
            })
            .collect();
        let images = (0..96)
            .map(|_| {
                let mut buf = ::image::RgbaImage::new(320, 240);
                let base = [rng.i(0, 256) as u8, rng.i(0, 256) as u8, rng.i(0, 256) as u8];
                for (x, y, p) in buf.enumerate_pixels_mut() {
                    *p = ::image::Rgba([base[0] ^ (x as u8), base[1] ^ (y as u8), base[2], 255]);
                }
                Arc::new(RenderImage::new(vec![::image::Frame::new(buf)]))
            })
            .collect();
        Self { glyphs, icons, images, paths }
    }
}

struct SceneGen<'a> {
    s: Scene,
    a: &'a Assets,
    clip: Bounds<ScaledPixels>,
}

impl<'a> SceneGen<'a> {
    fn q(&mut self, b: Bounds<ScaledPixels>, bg: Hsla, border: Option<Hsla>, rad: f32) {
        self.s.push_quad(Quad {
            bounds: b,
            clip: self.clip,
            background: bg.into(),
            border_color: border.unwrap_or_default(),
            corner_radii: Corners::all(sp(rad)),
            border_widths: Edges::all(sp(if border.is_some() { SCALE } else { 0. })),
            border_style: BorderStyle::Solid,
        });
    }

    fn glyphs(&mut self, rng: &mut Rng, x: f32, y: f32, n: usize, color: Hsla) {
        let mut gx = x.round();
        for _ in 0..n {
            let m = self.a.glyphs[rng.i(0, self.a.glyphs.len() as i32) as usize].clone();
            let (mw, mh) = (m.size.width.0 as f32, m.size.height.0 as f32);
            self.s.push_mono_sprite(MonoSprite {
                bounds: rect(gx, (y - mh).round(), mw, mh),
                clip: self.clip,
                color,
                mask: m,
                kind: SpriteKind::Glyph,
            });
            gx += mw - 1.;
        }
    }
}

fn busy_scene(a: &Assets, w: f32, h: f32, scroll: f32, hover: bool) -> Scene {
    let frame = rect(0., 0., w, h);
    let mut g = SceneGen { s: Scene::new(), a, clip: frame };
    let mut rng = Rng(1234);
    let text =
        [hsla(0., 0., 0.92, 1.), hsla(0., 0., 0.62, 1.), hsla(0.58, 0.8, 0.65, 1.), hsla(0., 0., 0.45, 1.)];
    let (panel, border) = (hsla(0.62, 0.1, 0.12, 1.), hsla(0., 0., 1., 0.08));
    let (title_h, side_w, insp_w) = (40. * SCALE, 240. * SCALE, (200. * w / 1920.).round());

    g.q(frame, hsla(0.62, 0.12, 0.09, 1.), None, 0.);
    g.q(rect(0., 0., w, title_h), hsla(0.62, 0.12, 0.07, 1.), None, 0.);
    for k in 0..(w / 64.) as i32 {
        let x = 300. + k as f32 * 54.;
        if x + 48. < w {
            g.q(rect(x, 12., 46., 36.), hsla(0.62, 0.1, 0.13, 1.), None, 6.);
            g.glyphs(&mut rng, x + 8., 36., 2, text[1]);
        }
    }
    g.glyphs(&mut rng, 20., 38., 14, text[0]);

    // Sidebar.
    let side = rect(0., title_h, side_w, h - title_h);
    g.q(side, hsla(0.62, 0.12, 0.08, 1.), None, 0.);
    g.q(rect(side_w - SCALE, title_h, SCALE, h - title_h), border, None, 0.);
    g.clip = side;
    let (mut y, mut k) = (title_h + 12., 0);
    while y + 40. < h {
        if k % 6 == 0 {
            g.q(rect(8., y, side_w - 16., 6. * 42. + 30.), panel, Some(border), 8. * SCALE);
            g.glyphs(&mut rng, 20., y + 22., 12, text[3]);
            y += 30.;
        }
        g.q(rect(14., y, side_w - 28., 36.), hsla(0.62, 0.1, 0.15, 0.5), None, 6.);
        g.s.push_mono_sprite(MonoSprite {
            bounds: rect(22., y + 6., 24., 24.),
            clip: side,
            color: text[1],
            mask: a.icons[k % 8].clone(),
            kind: SpriteKind::Svg,
        });
        g.glyphs(&mut rng, 56., y + 25., 22, text[1]);
        g.q(rect(side_w - 64., y + 8., 36., 20.), hsla(0.58, 0.4, 0.3, 1.), None, 10.);
        g.glyphs(&mut rng, side_w - 58., y + 24., 3, text[0]);
        y += 42.;
        k += 1;
    }

    // Scrolling card grid.
    let grid = rect(side_w, title_h, w - side_w - insp_w, h - title_h);
    g.clip = grid;
    let (cw, ch, gap) = (248., 228., 8.);
    let cols = ((w - side_w - insp_w - gap) / (cw + gap)) as i32;
    let first_row = (scroll / (ch + gap)) as i32;
    let rows = ((h - title_h) / (ch + gap)).ceil() as i32 + 1;
    for row in first_row..first_row + rows {
        for col in 0..cols {
            let mut crng = Rng((row * 1000 + col) as u64);
            let x = side_w + gap + col as f32 * (cw + gap);
            let y = title_h + gap + row as f32 * (ch + gap) - scroll;
            g.q(rect(x, y, cw, ch), panel, Some(border), 8. * SCALE);
            g.s.push_image(Image {
                bounds: rect(x + 4., y + 4., 240., 180.),
                clip: grid,
                corner_radii: Corners::all(sp(6.)),
                image: a.images[(row * cols + col) as usize % a.images.len()].clone(),
                frame: 0,
                grayscale: false,
                opacity: 1.,
            });
            for _ in 0..12 {
                let (bx, by) = (x + 4. + crng.f() * 180., y + 18. + crng.f() * 120.);
                let (bw, bh) = (20. + crng.f() * 50., 20. + crng.f() * 40.);
                let color = hsla(crng.f(), 0.8, 0.55, 1.);
                g.q(rect(bx, by, bw, bh), transparent_black(), Some(color), 2.);
                g.q(rect(bx, by - 14., 40., 14.), color, None, 0.);
                g.glyphs(&mut crng, bx + 2., by - 1., 6, hsla(0., 0., 0.05, 1.));
            }
            g.q(rect(x + 1., y + 188., cw - 2., SCALE), border, None, 0.);
            g.glyphs(&mut crng, x + 8., y + 206., 25, text[0]);
            for c in 0..3 {
                let cx = x + 8. + c as f32 * 60.;
                g.q(rect(cx, y + 210., 54., 14.), hsla(0.58, 0.5, 0.3, 0.6), None, 7.);
                g.glyphs(&mut crng, cx + 4., y + 223., 5, text[2]);
            }
            g.q(rect(x + 1., y + ch - 3., cw - 2., SCALE), border, None, 0.);
        }
    }

    // Inspector column: buttons and elevated chart panels.
    let ix = w - insp_w;
    let insp = rect(ix, title_h, insp_w, h - title_h);
    g.clip = frame;
    g.q(insp, hsla(0.62, 0.12, 0.08, 1.), None, 0.);
    g.clip = insp;
    for b in 0..3 {
        let bcol = if b == 0 && hover { hsla(0.58, 0.6, 0.5, 1.) } else { hsla(0.58, 0.5, 0.4, 1.) };
        let by = title_h + 12. + b as f32 * 48.;
        g.q(rect(ix + 16., by, 200., 40.), bcol, Some(border), 6. * SCALE);
        g.glyphs(&mut rng, ix + 30., by + 27., 12, text[0]);
    }
    let charts = ((w * h) / (1920. * 1200.) * 8.).round() as usize;
    let chart_cols = (insp_w / 200.).floor().max(1.) as usize;
    let chart_w = insp_w / chart_cols as f32 - 16.;
    let chart_h = (h - title_h - 170.) / (charts as f32 / chart_cols as f32).ceil() - 12.;
    for c in 0..charts {
        let cx = ix + 8. + (c % chart_cols) as f32 * (chart_w + 16.);
        let cy = title_h + 160. + (c / chart_cols) as f32 * (chart_h + 12.);
        if c % 4 < 3 {
            g.s.push_shadow(Shadow {
                bounds: rect(cx, cy + 6., chart_w, chart_h),
                clip: insp,
                corner_radii: Corners::all(sp(12.)),
                color: hsla(0., 0., 0., 0.4),
                blur_radius: sp(18.),
            });
        }
        g.q(rect(cx, cy, chart_w, chart_h), panel, Some(border), 12.);
        g.glyphs(&mut rng, cx + 12., cy + 22., 20, text[0]);
        for i in 0..12 {
            g.q(
                rect(cx + 8., cy + 30. + i as f32 * (chart_h - 40.) / 12., chart_w - 16., SCALE),
                border,
                None,
                0.,
            );
        }
        for bar in 0..60 {
            let bh = 4. + rng.f() * 24.;
            g.q(
                rect(cx + 8. + bar as f32 * (chart_w - 16.) / 60., cy + chart_h - 8. - bh, 2., bh),
                hsla(0.55, 0.6, 0.45, 0.8),
                None,
                0.,
            );
        }
        for l in 0..10 {
            g.glyphs(&mut rng, cx + 10. + l as f32 * (chart_w - 20.) / 10., cy + chart_h - 10., 4, text[3]);
        }
        for l in 0..3 {
            g.glyphs(&mut rng, cx + 12., cy + 44. + l as f32 * 20., 20, text[1]);
        }
        let mut b = PathBuilder::stroke(px(1.5));
        for (i, &(x, y)) in a.paths[c % a.paths.len()].iter().enumerate() {
            let pt = point(
                px((cx + 8. + x * (chart_w - 16.)) / SCALE),
                px((cy + 30. + y * (chart_h - 70.)) / SCALE),
            );
            if i == 0 {
                b.move_to(pt);
            } else {
                b.line_to(pt);
            }
        }
        let built = b.build().expect("a chart line tessellates").scale(SCALE);
        g.s.push_path(Path {
            bounds: built.bounds,
            clip: insp,
            path: Arc::new(built.to_path_data()),
            paint: hsla(0.55, 0.8, 0.6, 1.).into(),
        });
    }
    g.s
}

fn p50_p95(mut v: Vec<Duration>) -> (Duration, Duration) {
    v.sort();
    let pct = |p: usize| {
        if v.is_empty() {
            return Duration::ZERO;
        }
        let rank = (v.len() as u128 * p.min(100) as u128).div_ceil(100) as usize;
        v[rank.saturating_sub(1).min(v.len() - 1)]
    };
    (pct(50), pct(95))
}

fn ms(d: Duration) -> String {
    format!("{:7.3} ms", d.as_secs_f64() * 1000.)
}

fn measure(warmup: usize, iters: usize, mut step: impl FnMut(usize)) -> (Duration, Duration) {
    for k in 0..warmup {
        step(k);
    }
    let mut v = Vec::with_capacity(iters);
    for k in 0..iters {
        let t = Instant::now();
        step(k);
        v.push(t.elapsed());
    }
    p50_p95(v)
}

fn measure_full(r: &mut Renderer, s: &Scene, fb: &mut Framebuffer, iters: usize) -> (Duration, Duration) {
    for _ in 0..WARMUP {
        r.invalidate();
        r.render(s, BLEND, fb);
    }
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        r.invalidate();
        let t = Instant::now();
        r.render(s, BLEND, fb);
        v.push(t.elapsed());
    }
    p50_p95(v)
}

fn run(name: &str, w: u32, h: u32, a: &Assets) {
    let (wf, hf, iters) = (w as f32, h as f32, 40usize);
    let (base, hover) = (busy_scene(a, wf, hf, 0., false), busy_scene(a, wf, hf, 0., true));
    let mut c = [0usize; 5];
    for p in &base.primitives {
        match p {
            Primitive::Quad(_) => c[0] += 1,
            Primitive::MonoSprite(_) => c[1] += 1,
            Primitive::Image(_) => c[2] += 1,
            Primitive::Shadow(_) => c[3] += 1,
            Primitive::Path(_) => c[4] += 1,
            _ => {}
        }
    }
    println!(
        "\n{name}: {w}x{h} at scale {SCALE}: {} primitives ({} quads, {} sprites, {} images, {} shadows, {} paths)",
        base.len(),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4]
    );

    let (mut pool, mut fb) = (Renderer::new(), Framebuffer::new(w, h));
    let t = Instant::now();
    pool.render(&base, BLEND, &mut fb);
    let cold = t.elapsed();
    let st = pool.stats().clone();
    println!(
        "  cold first frame (pool):     {}  (prepare {}, raster {})",
        ms(cold),
        ms(st.prepare),
        ms(st.raster)
    );

    let (mut one, mut fb1) = (Renderer::with_threads(1), Framebuffer::new(w, h));
    one.render(&base, BLEND, &mut fb1);
    for (label, r, buf, show_tiles) in [
        ("full repaint, 1 thread:     ", &mut one, &mut fb1, false),
        (&format!("full repaint, pool ({}):     ", pool.stats().threads_used), &mut pool, &mut fb, true),
    ] {
        let (d50, d95) = measure_full(r, &base, buf, iters);
        let st = r.stats();
        let extra = if show_tiles { format!("; {} tiles", st.dirty_tiles) } else { String::new() };
        println!(
            "  {label} p50 {} p95 {}  (bin+hash {}, prepare {}, raster {}{extra})",
            ms(d50),
            ms(d95),
            ms(st.bin_hash),
            ms(st.prepare),
            ms(st.raster)
        );
    }
    assert_eq!(fb.pixels, fb1.pixels, "pool and single thread differ");

    for _ in 0..WARMUP {
        pool.render(&base, BLEND, &mut fb);
    }
    let (mut v, mut bh, mut rs, mut bi) = (Vec::with_capacity(iters * 5), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..iters * 5 {
        let t = Instant::now();
        assert!(pool.render(&base, BLEND, &mut fb).is_empty());
        v.push(t.elapsed());
        bh.push(pool.stats().bin_hash);
        rs.push(pool.stats().resolve);
        bi.push(pool.stats().bin);
    }
    println!(
        "  bin + hash:                  {}  (resolve {}, bin {})",
        ms(p50_p95(bh).0),
        ms(p50_p95(rs).0),
        ms(p50_p95(bi).0)
    );
    let (u50, u95) = p50_p95(v);
    println!("  unchanged frame:             p50 {} p95 {}", ms(u50), ms(u95));

    for k in 0..WARMUP {
        pool.render(if k.is_multiple_of(2) { &hover } else { &base }, BLEND, &mut fb);
    }
    pool.render(&base, BLEND, &mut fb);
    let (s50, s95) = measure(0, iters * 5, |k| {
        pool.render(if k.is_multiple_of(2) { &hover } else { &base }, BLEND, &mut fb);
    });
    println!(
        "  small change (200x40):       p50 {} p95 {}  ({} tiles)",
        ms(s50),
        ms(s95),
        pool.stats().dirty_tiles
    );

    let scenes: Vec<Scene> = (1..=iters).map(|k| busy_scene(a, wf, hf, k as f32 * 11., false)).collect();
    for s in scenes.iter().take(WARMUP) {
        pool.render(s, BLEND, &mut fb);
    }
    pool.render(&base, BLEND, &mut fb);
    let (sc50, sc95) = measure(0, scenes.len(), |k| {
        pool.render(&scenes[k], BLEND, &mut fb);
    });
    let st = pool.stats();
    println!(
        "  scroll ({:.0}% of tiles):       p50 {} p95 {}  (bin+hash {}, prepare {}, raster {}; {} of {} tiles)",
        st.dirty_tiles as f64 * 100. / st.tiles as f64,
        ms(sc50),
        ms(sc95),
        ms(st.bin_hash),
        ms(st.prepare),
        ms(st.raster),
        st.dirty_tiles,
        st.tiles
    );
    println!("  renderer caches:             {:.1} MB", pool.cache_bytes() as f64 / (1 << 20) as f64);
}

fn breakdown(a: &Assets) {
    let (w, h) = (3840, 2160);
    let base = busy_scene(a, w as f32, h as f32, 0., false);
    fn plain(q: &Quad) -> bool {
        q.corner_radii == Corners::default() && q.border_widths == Edges::default()
    }
    type Keep = fn(&Primitive) -> bool;
    let kinds: [(&str, Keep); 9] = [
        ("all", |_| true),
        ("quads", |p| matches!(p, Primitive::Quad(_))),
        ("plain", |p| matches!(p, Primitive::Quad(q) if plain(q))),
        ("rounded", |p| matches!(p, Primitive::Quad(q) if !plain(q))),
        ("glyphs", |p| matches!(p, Primitive::MonoSprite(s) if s.kind == SpriteKind::Glyph)),
        ("svgs", |p| matches!(p, Primitive::MonoSprite(s) if s.kind == SpriteKind::Svg)),
        ("images", |p| matches!(p, Primitive::Image(_))),
        ("shadows", |p| matches!(p, Primitive::Shadow(_))),
        ("paths", |p| matches!(p, Primitive::Path(_))),
    ];
    println!("\n4K breakdown, full repaint on 1 thread (p50/p95 of 15, after {WARMUP} warm-up):");
    for (name, keep) in kinds {
        let mut s = Scene::new();
        s.primitives = base.primitives.iter().filter(|p| keep(p)).cloned().collect();
        let (mut r, mut fb) = (Renderer::with_threads(1), Framebuffer::new(w, h));
        r.render(&s, BLEND, &mut fb);
        let (b50, b95) = measure_full(&mut r, &s, &mut fb, 15);
        let st = r.stats();
        println!(
            "  {name:8} p50 {} p95 {}  (raster {}, prepare {})",
            ms(b50),
            ms(b95),
            ms(st.raster),
            ms(st.prepare)
        );
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    if arg == "breakdown" {
        breakdown(&Assets::generate(false));
        return;
    }
    let a = Assets::generate(true);
    if arg != "4k" {
        run("1080p", 1920, 1200, &a);
    }
    if arg != "1080" {
        run("4K", 3840, 2160, &a);
    }
}

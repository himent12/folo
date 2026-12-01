//! The int8 kernels against a scalar integer reference: the same codes bit for bit, on every path (VNNI or
//! portable kernel, vectorised or portable epilogue), at several thread counts.

use super::conv::{TASK_MACS, TEST_TASK_MACS, plan};
use super::kernel::{MR, NR, Tile, kernel_scalar};
use super::*;
use crate::rng::Rng;
use std::sync::atomic::Ordering;

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}

fn codes(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n).map(|_| (rng.next_u64() >> 7) as u32).chain(std::iter::repeat_n(0xDEAD_BEEF, SLACK)).collect()
}

fn byte_of(w: &[u32], g: usize, hw: usize, p: usize, t: usize) -> u8 {
    w[g * hw + p].to_le_bytes()[t]
}

fn assert_panics_with(expected: &str, f: impl FnOnce()) {
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("expected panic");
    if !expected.is_empty() {
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| err.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(msg.contains(expected), "panic `{msg}` did not contain `{expected}`");
    }
}

#[derive(Clone, Copy)]
struct Case {
    n: usize,
    parts: &'static [usize],
    o: usize,
    h: usize,
    w: usize,
    k: usize,
    s: usize,
    pad: usize,
    silu: bool,
    res: bool,
    f32_out: bool,
    gap: usize,
}

impl Default for Case {
    fn default() -> Self {
        Self {
            n: 1,
            parts: &[8],
            o: 8,
            h: 7,
            w: 9,
            k: 3,
            s: 1,
            pad: 1,
            silu: true,
            res: false,
            f32_out: false,
            gap: 0,
        }
    }
}

fn spread(rng: &mut Rng, dense: &[u32], n: usize, per_img: usize, gap: usize) -> Vec<u32> {
    let mut v = Vec::new();
    for img in 0..n {
        v.extend((0..gap).map(|_| rng.next_u64() as u32));
        v.extend_from_slice(&dense[img * per_img..(img + 1) * per_img]);
    }
    v.extend((0..SLACK).map(|_| rng.next_u64() as u32));
    v
}

/// Independent reference: the conv sum per output in i64 from the codes, then the epilogue written out.
fn reference(
    c: &Case,
    xs: &[(Vec<u32>, Grid)],
    wt: &[f32],
    bias: &[f32],
    res: Option<&(Vec<u32>, Grid)>,
    out: Grid,
) -> (Vec<u32>, Vec<f32>) {
    let (cin, hw, taps) = (c.parts.iter().sum::<usize>(), c.h * c.w, c.k * c.k);
    let (oh, ow) = ((c.h + 2 * c.pad - c.k) / c.s + 1, (c.w + 2 * c.pad - c.k) / c.s + 1);
    let ohw = oh * ow;
    let chan: Vec<(usize, usize)> =
        c.parts.iter().enumerate().flat_map(|(pi, &pc)| (0..pc).map(move |j| (pi, j))).collect();
    let folded: Vec<f32> =
        wt.iter().enumerate().map(|(i, &v)| v * xs[chan[(i / taps) % cin].0].1.scale).collect();
    let (q, sw) = quantize_weights(&folded, c.o);
    let (mut qout, mut fout) = (vec![0u32; c.n * c.o / 4 * ohw], vec![0f32; c.n * c.o * ohw]);
    for img in 0..c.n {
        for o in 0..c.o {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (mut acc, mut corr) = (0i64, 0i64);
                    for (ci, &(pi, j)) in chan.iter().enumerate() {
                        let ((data, g), per_img) = ((&xs[pi].0, xs[pi].1), c.parts[pi] / 4 * hw);
                        for ky in 0..c.k {
                            let y = (oy * c.s + ky) as isize - c.pad as isize;
                            for kx in 0..c.k {
                                let x = (ox * c.s + kx) as isize - c.pad as isize;
                                let wq = q[(o * cin + ci) * taps + ky * c.k + kx] as i64;
                                let v = if y < 0 || x < 0 || y >= c.h as isize || x >= c.w as isize {
                                    g.zero
                                } else {
                                    byte_of(
                                        &data[img * per_img..],
                                        j / 4,
                                        hw,
                                        y as usize * c.w + x as usize,
                                        j % 4,
                                    )
                                };
                                acc += wq * v as i64;
                                corr += wq * g.zero as i64;
                            }
                        }
                    }
                    let p = oy * ow + ox;
                    let mut yv = super::silu::fmadd((acc - corr) as i32 as f32, sw[o], bias[o]);
                    if c.silu {
                        yv = silu_q8(yv);
                    }
                    if let Some((r, rg)) = res {
                        let b = byte_of(&r[img * c.o / 4 * ohw..], o / 4, ohw, p, o % 4);
                        yv = super::silu::fmadd(rg.scale, (b as i32 - rg.zero as i32) as f32, yv);
                    }
                    if c.f32_out {
                        fout[(img * c.o + o) * ohw + p] = yv;
                    } else {
                        qout[(img * c.o / 4 + o / 4) * ohw + p] |= (out.quantize(yv) as u32) << (8 * (o % 4));
                    }
                }
            }
        }
    }
    (qout, fout)
}

fn run_case(c: &Case, seed: u64) {
    let mut rng = Rng::seed(seed);
    let (cin, hw) = (c.parts.iter().sum::<usize>(), c.h * c.w);
    let xs: Vec<(Vec<u32>, Grid)> = c
        .parts
        .iter()
        .map(|&pc| {
            (
                codes(&mut rng, c.n * pc / 4 * hw),
                Grid { scale: rng.uniform(0.01, 0.06), zero: (rng.next_u64() % 256) as u8 },
            )
        })
        .collect();
    let wt: Vec<f32> = (0..c.o * cin * c.k * c.k).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let bias: Vec<f32> = (0..c.o).map(|_| rng.uniform(-2.0, 2.0)).collect();
    let (oh, ow) = ((c.h + 2 * c.pad - c.k) / c.s + 1, (c.w + 2 * c.pad - c.k) / c.s + 1);
    let ohw = oh * ow;
    let res = c.res.then(|| (codes(&mut rng, c.n * c.o / 4 * ohw), Grid { scale: 0.03, zero: 17 }));
    let out_grid = Grid { scale: 0.05, zero: 40 };
    let grids: Vec<Grid> =
        xs.iter().zip(c.parts).flat_map(|((_, g), &pc)| std::iter::repeat_n(*g, pc)).collect();
    let cv = QConv::new(&wt, &bias, (c.o, cin, c.k), c.s, c.pad, c.silu, &grids);
    let (want_q, want_f) = reference(c, &xs, &wt, &bias, res.as_ref(), out_grid);
    let xs_v: Vec<Vec<u32>> =
        xs.iter().zip(c.parts).map(|((d, _), &pc)| spread(&mut rng, d, c.n, pc / 4 * hw, c.gap)).collect();
    let res_v = res.as_ref().map(|(d, _)| spread(&mut rng, d, c.n, c.o / 4 * ohw, c.gap));
    for threads in [1, 3, 8] {
        let views: Vec<C4> = xs_v
            .iter()
            .zip(xs.iter().zip(c.parts))
            .map(|(d, ((_, g), &pc))| C4 {
                data: d,
                offset: c.gap,
                img_stride: pc / 4 * hw + c.gap,
                c: pc,
                zero: g.zero,
            })
            .collect();
        let rv = res.as_ref().zip(res_v.as_ref()).map(|((_, g), d)| {
            (C4 { data: d, offset: c.gap, img_stride: c.o / 4 * ohw + c.gap, c: c.o, zero: g.zero }, *g)
        });
        if c.f32_out {
            let mut got = vec![0f32; c.n * c.o * ohw];
            pool(threads).install(|| conv(&views, c.n, c.h, c.w, &cv, rv, QOut::F32 { data: &mut got }));
            assert!(
                got.iter().zip(&want_f).all(|(a, b)| a.to_bits() == b.to_bits()),
                "f32 differs at {threads}t"
            );
        } else {
            let mut got = alloc(c.n, c.o, ohw);
            pool(threads).install(|| {
                conv(&views, c.n, c.h, c.w, &cv, rv, QOut::U8 { data: &mut got, grid: out_grid })
            });
            assert_eq!(
                got[..want_q.len()].iter().zip(&want_q).position(|(a, b)| a != b),
                None,
                "u8 differs at {threads}t"
            );
        }
    }
}

fn check_grid_roundtrip_and_ops(
    rng: &mut Rng,
    g: Grid,
    (n, c, h, w): (usize, usize, usize, usize),
    ks: &[usize],
    step: usize,
) {
    let hw = h * w;
    let x: Vec<f32> = (0..n * c * hw).map(|_| rng.uniform(-2.0, 3.8)).collect();
    let (mut q, mut back) = (alloc(n, c, hw), vec![0f32; n * c * hw]);
    quantize(&x, n, c, hw, g, &mut q);
    let view = C4 { data: &q, offset: 0, img_stride: c / 4 * hw, c, zero: g.zero };
    dequantize(view, n, hw, g, &mut back);
    for (a, b) in x.iter().zip(&back) {
        assert_eq!(g.dequantize(g.quantize(*a)), *b);
    }
    for &k in ks {
        let (mut mp, r) = (alloc(n, c, hw), k / 2);
        max_pool(view, n, h, w, k, &mut mp);
        for img in 0..n {
            for ch in 0..c {
                let plane = &back[(img * c + ch) * hw..][..hw];
                for y in (0..h).step_by(step) {
                    for xo in (0..w).step_by(step) {
                        let mut m = f32::NEG_INFINITY;
                        for yy in y.saturating_sub(r)..=y.saturating_add(r).min(h - 1) {
                            for xx in xo.saturating_sub(r)..=xo.saturating_add(r).min(w - 1) {
                                m = m.max(plane[yy * w + xx]);
                            }
                        }
                        let got = (mp[(img * c / 4 + ch / 4) * hw + y * w + xo] >> (8 * (ch % 4))) as u8;
                        assert_eq!(g.dequantize(got), m, "max_pool k={k} ({h}x{w})");
                    }
                }
            }
        }
    }
    let mut up = alloc(n, c, 4 * hw);
    upsample2(view, n, h, w, &mut up);
    for img in 0..n {
        for ch in 0..c {
            let plane = &back[(img * c + ch) * hw..][..hw];
            for y in (0..h).step_by(step) {
                for xo in (0..w).step_by(step) {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let u = (up[(img * c / 4 + ch / 4) * 4 * hw + (2 * y + dy) * 2 * w + 2 * xo + dx]
                            >> (8 * (ch % 4))) as u8;
                        assert_eq!(g.dequantize(u), plane[y * w + xo]);
                    }
                }
            }
        }
    }
}

#[test]
fn conv_matches_the_integer_reference() {
    let cases = [
        Case { res: true, ..Default::default() },
        Case { n: 2, s: 2, h: 11, w: 10, parts: &[12], o: 16, ..Default::default() },
        Case {
            k: 1,
            pad: 0,
            parts: &[4, 8, 4],
            o: 12,
            silu: false,
            res: true,
            h: 13,
            w: 13,
            ..Default::default()
        },
        Case { n: 2, k: 1, pad: 0, parts: &[8, 4], res: true, gap: 37, h: 6, w: 11, ..Default::default() },
        Case { n: 2, res: true, gap: 5, ..Default::default() },
        Case { k: 1, pad: 0, parts: &[16], silu: false, f32_out: true, ..Default::default() },
        Case { parts: &[64], o: 4, h: 5, w: 6, ..Default::default() },
        Case { s: 2, f32_out: true, h: 9, w: 9, ..Default::default() },
    ];
    for task_macs in [0, 1] {
        TEST_TASK_MACS.store(task_macs, Ordering::Relaxed);
        for (i, c) in cases.iter().enumerate() {
            run_case(c, 100 + i as u64);
        }
    }
    TEST_TASK_MACS.store(0, Ordering::Relaxed);
}

#[test]
fn plan_covers_the_conv_in_few_big_tasks() {
    let cases = [
        (1, 67, 32, 4608, 28),
        (1, 17, 64, 3072, 28),
        (1, 1067, 16, 1152, 28),
        (2, 5, 3, 100, 8),
        (1, 9, 40, 9216, 1),
    ];
    for ((n, chunks, og, unit, threads), (input, min_og_blk)) in
        cases.into_iter().flat_map(|c| [(c, (1 << 10, 1)), (c, (1 << 10, 4)), (c, (1 << 30, 1))])
    {
        let (cb, ob) = plan(n, chunks, og, unit, input, min_og_blk, (threads, TASK_MACS));
        assert!((1..=chunks).contains(&cb) && (1..=og).contains(&ob));
        let (tasks, macs) = (n * chunks.div_ceil(cb) * og.div_ceil(ob), n * chunks * og * unit);
        assert!(tasks <= (3 * threads).max(1) && (tasks <= n || macs / tasks >= TASK_MACS / 2));
        if threads == 1 {
            assert_eq!(tasks, 1);
        }
    }
}

#[test]
fn kernels_agree() {
    let (mut rng, ks) = (Rng::seed(3), 37usize);
    let a: Vec<i32> = (0..ks * MR)
        .map(
            |i| if i % 5 == 0 { i32::from_le_bytes([0x81, 0x7F, 0x81, 0x7F]) } else { rng.next_u64() as i32 },
        )
        .collect();
    let rows_data: Vec<Vec<u32>> = (0..ks)
        .map(|i| {
            (0..NR + 5).map(|j| if (i + j) % 3 == 0 { u32::MAX } else { rng.next_u64() as u32 }).collect()
        })
        .collect();
    let rows: Vec<*const u32> = rows_data.iter().map(|r| r.as_ptr()).collect();
    let (mut want, mut got): (Tile, Tile) = ([[0; NR]; MR], [[0; NR]; MR]);
    for col in [0, 5] {
        // SAFETY: `a` has ks · MR words and every row col + NR.
        unsafe {
            kernel_scalar(ks, a.as_ptr(), rows.as_ptr(), col, &mut want);
            super::kernel::kernel()(ks, a.as_ptr(), rows.as_ptr(), col, &mut got);
        }
        assert_eq!(want, got);
    }
}

#[test]
fn silu_q8_is_silu() {
    let mut rng = Rng::seed(9);
    for _ in 0..20_000 {
        let x = rng.uniform(-90.0, 90.0);
        let (want, got) = (x as f64 / (1.0 + (-(x as f64)).exp()), silu_q8(x) as f64);
        assert!((got - want).abs() <= 2e-6 * want.abs().max(1.0), "silu_q8({x}) = {got}, want {want}");
    }
    assert_eq!((silu_q8(f32::MAX), silu_q8(0.0)), (f32::MAX, 0.0));
    assert!(silu_q8(f32::MIN).abs() < 1e-30 && silu_q8(-200.0).abs() < 1e-30 && silu_q8(f32::NAN).is_nan());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn silu_q8_scalar_and_vector_agree() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    let mut rng = Rng::seed(10);
    let mut xs: Vec<f32> = (0..4096).map(|_| rng.uniform(-100.0, 100.0)).collect();
    xs.extend([
        0.0,
        -0.0,
        1e-30,
        -1e-30,
        86.9,
        -86.9,
        87.0,
        -87.0,
        88.0,
        -88.0,
        -200.0,
        200.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
    ]);
    xs.resize(xs.len().next_multiple_of(32), 0.37);
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_both(src: &[f32]) -> (Vec<f32>, Vec<f32>) {
        use std::arch::x86_64::*;
        let (mut d1, mut d4) = (vec![0f32; src.len()], vec![0f32; src.len()]);
        for ((sc, c1), c4) in
            src.as_chunks::<32>().0.iter().zip(d1.as_chunks_mut::<32>().0).zip(d4.as_chunks_mut::<32>().0)
        {
            // SAFETY: chunks are 32 floats and AVX2+FMA are enabled.
            unsafe {
                let x = [0, 8, 16, 24].map(|o| _mm256_loadu_ps(sc.as_ptr().add(o)));
                let y = super::silu::silu_q8_avx2_x4(x);
                for i in 0..4 {
                    _mm256_storeu_ps(c1.as_mut_ptr().add(8 * i), super::kernel::silu_q8_avx2(x[i]));
                    _mm256_storeu_ps(c4.as_mut_ptr().add(8 * i), y[i]);
                }
            }
        }
        (d1, d4)
    }
    // SAFETY: AVX2+FMA detected above.
    let (g1, g4) = unsafe { eval_both(&xs) };
    for ((&x, &y1), &y4) in xs.iter().zip(&g1).zip(&g4) {
        let want = silu_q8(x);
        if want.is_nan() {
            assert!(y1.is_nan() && y4.is_nan());
        } else {
            assert_eq!((y1.to_bits(), y4.to_bits()), (want.to_bits(), want.to_bits()), "x={x}");
        }
    }
}

#[test]
fn grid_round_trips_and_pools_are_exact() {
    let g = Grid::from_range(-0.3, 5.0);
    assert_eq!(g.dequantize(g.zero), 0.0);
    for q in 0..=255u8 {
        assert_eq!(g.quantize(g.dequantize(q)), q);
    }
    check_grid_roundtrip_and_ops(&mut Rng::seed(4), g, (2, 8, 6, 7), &[5], 1);
    // Multi-block quantize (> 4096 pixels per plane).
    let (g2, n, c, hw, mut rng) = (Grid::from_range(-1.0, 3.0), 2usize, 8usize, 4096 + 1500, Rng::seed(9));
    let x: Vec<f32> = (0..n * c * hw).map(|_| rng.uniform(-1.5, 3.5)).collect();
    let mut q = alloc(n, c, hw);
    quantize(&x, n, c, hw, g2, &mut q);
    for img in 0..n {
        for ch in 0..c {
            for p in (0..hw).step_by(7) {
                assert_eq!(
                    byte_of(&q[img * c / 4 * hw..], ch / 4, hw, p, ch % 4),
                    g2.quantize(x[(img * c + ch) * hw + p])
                );
            }
        }
    }
}

#[test]
fn conv_and_public_apis_reject_invalid_inputs_and_overflows() {
    let g = Grid { scale: 0.1, zero: 0 };
    assert_panics_with("zero point", || {
        let grids: Vec<Grid> = (1..=4).map(|z| Grid { scale: 0.05, zero: z }).collect();
        let cv = QConv::new(&[0.1; 144], &[0.0; 4], (4, 4, 3), 1, 1, false, &grids);
        let (x, mut out) = (codes(&mut Rng::seed(1), 9), alloc(1, 4, 9));
        conv(
            &[C4 { data: &x, offset: 0, img_stride: 9, c: 4, zero: 1 }],
            1,
            3,
            3,
            &cv,
            None,
            QOut::U8 { data: &mut out, grid: g },
        );
    });
    assert_panics_with("c · k²", || {
        let c = 4 * 1024;
        QConv::new(
            &vec![1.0; 4 * c * 9],
            &[0.0; 4],
            (4, c, 3),
            1,
            1,
            false,
            &vec![Grid { scale: 1.0, zero: 255 }; c],
        );
    });
    assert_panics_with("under a 3×3 kernel", || {
        let cv =
            QConv::new(&[0.1; 144], &[0.0; 4], (4, 4, 3), 1, 0, false, &[Grid { scale: 0.05, zero: 3 }; 4]);
        let (x, mut out) = (codes(&mut Rng::seed(2), 2), alloc(1, 4, 1));
        conv(
            &[C4 { data: &x, offset: 0, img_stride: 2, c: 4, zero: 3 }],
            1,
            1,
            2,
            &cv,
            None,
            QOut::U8 { data: &mut out, grid: g },
        );
    });
    assert_panics_with("C4: buffer", || {
        let data = vec![0u32; 128 + SLACK];
        C4 { data: &data, offset: 128, img_stride: usize::MAX - 127, c: 4, zero: 0 }.check(2, 64);
    });
    let (big_n, x_f, in_q) = ((usize::MAX / 4) + 10_000, vec![0.0f32; 64], vec![0u32; 64 + SLACK]);
    let (mut out_q, mut out_f, mut out_mp) = (vec![0u32; 64 + SLACK], vec![0.0f32; 64], vec![0u32; 64]);
    let view = C4 { data: &in_q, offset: 0, img_stride: 0, c: 4, zero: 0 };
    assert_panics_with("", || quantize(&x_f, big_n, 4, 1, g, &mut out_q));
    assert_panics_with("", || quantize_per_channel(&x_f, big_n, 4, 1, &[g; 4], &mut out_q));
    assert_panics_with("", || dequantize(view, big_n, 1, g, &mut out_f));
    assert_panics_with("", || dequantize_per_channel(view, big_n, 1, &[g; 4], &mut out_f));
    assert_panics_with("", || max_pool(view, usize::MAX, 1, 2, 3, &mut out_mp));
    assert_panics_with("", || upsample2(view, big_n, 1, 1, &mut out_mp));
    assert_panics_with("", || pack_f32_to_rgb0_u8(&x_f, (usize::MAX / 3) + 4, 1, 1, &mut out_mp));
}

#[test]
fn supports_out_size_and_conv_size_limits() {
    assert!(QConv::supports((4, 4, 3), 1, 1) && QConv::supports((8, 4, 1), MAX_STRIDE, MAX_PAD));
    for (shape, s, p) in [
        ((6, 4, 1), 1, 0),
        ((4, 4, 0), 1, 0),
        ((4, 4, 1), 0, 0),
        ((4, 4, 1), MAX_STRIDE + 1, 0),
        ((4, 4, 1), 1, MAX_PAD + 1),
        ((4, 4 * 1024, 3), 1, 1),
        ((4, 4, usize::MAX), 1, 0),
        ((0, 4, 3), 1, 1),
        ((4, 0, 3), 1, 1),
        ((usize::MAX & !3, 4, 1), 1, 0),
        (((usize::MAX / 4) & !3, 4, 1), 1, 0),
        ((((isize::MAX as usize) / 4) & !3, 4, 1), 1, 0),
        (((((isize::MAX as usize) / 16) + 4) & !3, 4, 1), 1, 0),
    ] {
        assert!(!QConv::supports(shape, s, p), "{shape:?} s={s} p={p}");
    }
    assert_eq!(out_size(80, 80, 3, 1, 1), Some((80, 80)));
    assert_eq!(out_size(80, 81, 3, 2, 1), Some((40, 41)));
    assert_eq!(out_size(2, 2, 1, 65, 32), Some((2, 2)));
    assert_eq!(
        (out_size(1, 2, 3, 1, 0), out_size(4, 4, 1, 0, 0), out_size(usize::MAX, 4, 1, 1, 1)),
        (None, None, None)
    );
    assert_eq!(conv_size(2, 64, 32, 80, 80, 3, 1, 1), Some((80, 80)));
    let (big, n, side) =
        (1usize << (usize::BITS / 2 - 1), usize::MAX / 64 + 1, 1usize << (usize::BITS / 2 - 3));
    assert!(out_size(big, big, 1, 64, 0).is_some() && conv_size(1, 64, 4, big, big, 1, 64, 0).is_none());
    assert!(
        conv_size(n, 4, 64, 1, 1, 1, 1, 0).is_none() && conv_size(1, 8, 4, side, side, 1, 1, 0).is_none()
    );
    assert!(conv_size(1, 8, 4, side / 2, side / 2, 1, 1, 0).is_some());
    assert_eq!(conv_size(1, 32, 4, 1, 1, 1, 1, 4096).is_none(), usize::BITS == 32);
    assert_eq!(conv_size(1, 4, 4, 1, 2, 3, 1, 0), None);
    // Empty batch conv runs cleanly.
    let g = Grid { scale: 0.05, zero: 10 };
    let cv = QConv::new(&[0.1; 144], &[0.0; 4], (4, 4, 3), 1, 1, true, &[g; 4]);
    let (x, mut out) = (vec![0u32; SLACK], vec![0u32; SLACK]);
    conv(
        &[C4 { data: &x, offset: 0, img_stride: 0, c: 4, zero: g.zero }],
        0,
        8,
        8,
        &cv,
        None,
        QOut::U8 { data: &mut out, grid: g },
    );
}

#[test]
fn quantize_weights_and_epilogue_ties_to_even() {
    let (q, s) = quantize_weights(&[127.0, -127.0, 2.5, -2.5, 0.5, -0.5, 1.49, 0.0], 1);
    assert_eq!((s, q), (vec![1.0], vec![127, -127, 3, -3, 1, -1, 1, 0]));
    for m in [1.0f32, 0.1, 3.3, 1e-20, 1e30, f32::MAX] {
        let (q, s) = quantize_weights(&[m, -m, m / 2.0, 0.0], 1);
        assert_eq!((q[0], q[1], s[0]), (127, -127, m / 127.0));
        assert!((q[2] - 64).abs() <= 1);
    }
    assert_eq!(quantize_weights(&[0.0; 8], 2), (vec![0; 8], vec![1.0, 1.0]));

    use super::kernel::{Epi, Out};
    let (corr, scale, bias, zero) = ([24; MR], [0.5; MR], [0.0; MR], 128);
    let mut acc: Tile = [[0; NR]; MR];
    for row in &mut acc {
        for (j, a) in row.iter_mut().enumerate() {
            *a = 2 * j as i32 + 1;
        }
    }
    let epi = Epi {
        corr: &corr,
        scale: &scale,
        bias: &bias,
        silu: false,
        res: None,
        out: Out::U8 { inv: &[1.0; MR], zero: &[zero; MR] },
    };
    let want: Vec<u32> = (0..NR)
        .map(|j| {
            let lo = (2 * j as i32 + 1 - 24).div_euclid(2);
            u32::from_le_bytes([((if lo % 2 == 0 { lo } else { lo + 1 }) + zero) as u8; 4])
        })
        .collect();
    let (res, mut f, mut q) = ([0u32; NR], [[0f32; NR]; MR], [0u32; NR]);
    epi.apply(&acc, NR, &res, &mut q, &mut f);
    assert_eq!(q.to_vec(), want, "portable epilogue");
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        let mut q = [0u32; NR];
        // SAFETY: AVX2 and FMA were detected.
        unsafe { epi.apply_avx2(&acc, &res, &mut q, &mut f) };
        assert_eq!(q.to_vec(), want, "AVX2 epilogue");
    }
}

fn check_thread_det(n: usize, c: usize, hw: usize, threads: usize, run: impl Fn(&mut [u32]) + Sync) {
    let (mut a, mut b) = (alloc(n, c, hw), alloc(n, c, hw));
    pool(1).install(|| run(&mut a));
    pool(threads).install(|| run(&mut b));
    assert_eq!(a[..n * (c / 4) * hw], b[..n * (c / 4) * hw]);
}

#[test]
fn wide_avx2_helpers_and_k3_direct_store_match_reference() {
    let mut rng = Rng::seed(42);
    for (h, w) in [(11usize, 27usize), (27, 35)] {
        check_grid_roundtrip_and_ops(
            &mut rng,
            Grid::from_range(-1.2, 3.4),
            (2, 8, h, w),
            &[3, 5, usize::MAX],
            3,
        );
    }
    // Parallel per-channel quantize/dequantize (>= PAR_MIN = 32768).
    let (n, c, hw) = (2usize, 16usize, 1200usize);
    let grids: Vec<Grid> =
        (0..c).map(|i| Grid::from_range(-0.5 - 0.1 * i as f32, 2.0 + 0.2 * i as f32)).collect();
    let x: Vec<f32> = (0..n * c * hw).map(|_| rng.uniform(-2.0, 4.0)).collect();
    let (mut q, mut back) = (alloc(n, c, hw), vec![0f32; n * c * hw]);
    quantize_per_channel(&x, n, c, hw, &grids, &mut q);
    dequantize_per_channel(
        C4 { data: &q, offset: 0, img_stride: c / 4 * hw, c, zero: grids[0].zero },
        n,
        hw,
        &grids,
        &mut back,
    );
    for img in 0..n {
        for (ch, grid) in grids.iter().enumerate() {
            for p in (0..hw).step_by(17) {
                let idx = (img * c + ch) * hw + p;
                assert_eq!(back[idx], grid.dequantize(grid.quantize(x[idx])));
            }
        }
    }
    let wide = Case { h: 9, w: 35, ..Default::default() };
    for (i, c) in [
        wide,
        Case { res: true, ..wide },
        Case { res: true, silu: false, w: 27, ..wide },
        Case { s: 2, h: 15, w: 55, ..wide },
        Case { s: 2, pad: 0, h: 15, w: 55, res: true, ..wide },
        Case { s: 2, h: 11, w: 34, parts: &[4, 8], o: 12, ..wide },
    ]
    .iter()
    .enumerate()
    {
        run_case(c, 500 + i as u64);
    }
    // Wide decoupled multi-part k=3 + wide stem_u8 (w = 54, ow = 27 >= NR) thread determinism.
    for has_res in [false, true] {
        let (h, w, o, hw) = (7usize, 31usize, 8usize, 7 * 31);
        let (g0, g1, gout, gres) = (
            Grid { scale: 0.01, zero: 15 },
            Grid { scale: 0.25, zero: 90 },
            Grid { scale: 0.05, zero: 32 },
            Grid { scale: 0.04, zero: 20 },
        );
        let (x0, x1, res_buf) = (codes(&mut rng, hw), codes(&mut rng, 2 * hw), codes(&mut rng, o / 4 * hw));
        let wt: Vec<f32> = (0..o * 108).map(|_| rng.uniform(-0.4, 0.4)).collect();
        let bias: Vec<f32> = (0..o).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let cv = QConv::new_parts(&wt, &bias, (o, 12, 3), 1, 1, true, &[&[g0; 4], &[g1; 8]], true);
        assert_eq!(cv.num_parts(), 2);
        let views = [
            C4 { data: &x0, offset: 0, img_stride: hw, c: 4, zero: g0.zero },
            C4 { data: &x1, offset: 0, img_stride: 2 * hw, c: 8, zero: g1.zero },
        ];
        let rv = has_res.then_some((
            C4 { data: &res_buf, offset: 0, img_stride: o / 4 * hw, c: o, zero: gres.zero },
            gres,
        ));
        check_thread_det(1, o, hw, 8, |out| {
            conv(&views, 1, h, w, &cv, rv, QOut::U8 { data: out, grid: gout })
        });
    }
    let (h, w, o) = (14usize, 54usize, 8usize);
    let rgb: Vec<f32> = (0..3 * h * w).map(|_| rng.uniform(0.0, 1.0)).collect();
    let mut rgb0 = alloc(1, 4, h * w);
    pack_f32_to_rgb0_u8(&rgb, 1, h, w, &mut rgb0);
    let wt: Vec<f32> = (0..o * 27).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let bias: Vec<f32> = (0..o).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let qs = QStem::new(&wt, &bias, (o, 3), 2, 1, true);
    let (oh, ow) = qs.out_hw(h, w);
    assert_eq!((oh, ow), (7, 27));
    let gout = Grid::from_range(-0.3, 4.0);
    check_thread_det(1, o, oh * ow, 4, |out| {
        stem_u8(&rgb0, 1, h, w, &qs, QOut::U8 { data: out, grid: gout })
    });
}

#[test]
fn parallel_max_pool_and_cacheline_padded_image_rows_match_reference() {
    let mut rng = Rng::seed(808);
    for (n, c, h, w, k) in [(2usize, 256usize, 20usize, 20usize, 5usize), (2, 32, 64, 65, 3)] {
        let hw = h * w;
        assert!(n * (c / 4) * hw >= crate::cpu::PAR_MIN);
        let q = codes(&mut rng, n * (c / 4) * hw);
        let view = C4 { data: &q, offset: 0, img_stride: (c / 4) * hw, c, zero: 0 };
        check_thread_det(n, c, hw, 4, |out| max_pool(view, n, h, w, k, out));
    }
    for (c, h, w, s) in [(320usize, 40usize, 40usize, 1usize), (160, 40, 40, 2)] {
        let (o, g_in, g_out) = (8, Grid { scale: 0.05, zero: 17 }, Grid { scale: 0.1, zero: 33 });
        let wt: Vec<f32> = (0..o * c * 9).map(|_| rng.uniform(-0.2, 0.2)).collect();
        let bias: Vec<f32> = (0..o).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let cv = QConv::new(&wt, &bias, (o, c, 3), s, 1, true, &vec![g_in; c]);
        let (oh, ow) = cv.out_hw(h, w);
        let x = codes(&mut rng, (c / 4) * h * w);
        let view = C4 { data: &x, offset: 0, img_stride: (c / 4) * h * w, c, zero: g_in.zero };
        check_thread_det(1, o, oh * ow, 4, |out| {
            conv(&[view], 1, h, w, &cv, None, QOut::U8 { data: out, grid: g_out })
        });
    }
}

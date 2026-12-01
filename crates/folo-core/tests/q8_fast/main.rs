//! Tests for CPU int8 kernels: fast SiLU, direct u8 stem, per-channel C4 grids, and decoupled multi-part convs.

use folo_core::cpu::q8::{
    self, C4, Grid, PIXEL_SCALE, QConv, QOut, QStem, alloc, conv_per_channel, dequantize_per_channel,
    pack_f32_to_rgb0_u8, quantize_per_channel, quantize_weights, should_decouple_parts, silu_q8, stem_u8,
};
use folo_core::rng::Rng;

fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "wasm32")]
    {
        a * b + c
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        a.mul_add(b, c)
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}
fn c4<'a>(data: &'a [u32], offset: usize, img_stride: usize, c: usize, zero: u8) -> C4<'a> {
    C4 { data, offset, img_stride, c, zero }
}
fn rand_vec(rng: &mut Rng, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|_| rng.uniform(lo, hi)).collect()
}
fn range_grids(len: usize, lo: f32, lo_step: f32, hi: f32, hi_step: f32) -> Vec<Grid> {
    (0..len).map(|i| Grid::from_range(lo + lo_step * i as f32, hi + hi_step * i as f32)).collect()
}
fn lin_grids(len: usize, s0: f32, ds: f32, z0: usize, dz: usize) -> Vec<Grid> {
    (0..len).map(|i| Grid { scale: s0 + ds * i as f32, zero: (z0 + i * dz) as u8 }).collect()
}
fn quant_rand(
    rng: &mut Rng,
    n: usize,
    c: usize,
    hw: usize,
    lo: f32,
    hi: f32,
    gs: &[Grid],
) -> (Vec<f32>, Vec<u32>, Vec<u8>) {
    let (f, mut q) = (rand_vec(rng, n * c * hw, lo, hi), alloc(n, c, hw));
    quantize_per_channel(&f, n, c, hw, gs, &mut q);
    (f, q, gs.iter().map(|g| g.zero).collect())
}
fn assert_f32_bits(got: &[f32], want: &[f32], msg: &str) {
    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{msg}");
}

/// Walk each `(tap, Option<in_pixel>)` inside a `k x k` window at `(oy, ox)`.
fn for_win(
    hw: (usize, usize),
    ksp: (usize, usize, usize),
    out: (usize, usize),
    mut f: impl FnMut(usize, Option<usize>),
) {
    let ((h, w), (k, s, pad), (oy, ox)) = (hw, ksp, out);
    for ky in 0..k {
        for kx in 0..k {
            let (iy, ix) = ((oy * s + ky) as isize - pad as isize, (ox * s + kx) as isize - pad as isize);
            let px = (iy >= 0 && ix >= 0 && iy < h as isize && ix < w as isize)
                .then(|| iy as usize * w + ix as usize);
            f(ky * k + kx, px);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conv_both(
    threads: usize,
    views: &[C4<'_>],
    zs: &[&[u8]],
    (n, h, w, o, ohw): (usize, usize, usize, usize, usize),
    cv: &QConv,
    res: Option<(C4<'_>, &[Grid])>,
    out_g: &[Grid],
) -> (Vec<u32>, Vec<f32>) {
    let (mut got_q, mut got_f) = (alloc(n, o, ohw), vec![f32::NAN; n * o * ohw]);
    pool(threads).install(|| {
        conv_per_channel(views, zs, n, h, w, cv, res, QOut::U8PerChannel { data: &mut got_q, grids: out_g });
        conv_per_channel(views, zs, n, h, w, cv, res, QOut::F32 { data: &mut got_f });
    });
    (got_q, got_f)
}

#[test]
fn fast_silu_accuracy_and_extremes() {
    let (mut rng, bound, mut max_rel) =
        (Rng::seed(7001), if cfg!(target_arch = "wasm32") { 3e-7 } else { 2.5e-7 }, 0.0f64);
    for _ in 0..50_000 {
        let x = rng.uniform(-86.0, 86.0);
        let want = x as f64 / (1.0 + (-(x as f64)).exp());
        let err = (silu_q8(x) as f64 - want).abs() / want.abs().max(1.0);
        max_rel = max_rel.max(err);
        assert!(err <= 2e-6, "silu_q8({x}): rel {err:e}");
    }
    assert!(max_rel <= bound, "max_rel {max_rel:e} > {bound:e}");
    for x in [f32::from_bits(0x3fc8_331e), 0.5 / std::f32::consts::LOG2_E, -0.5 / std::f32::consts::LOG2_E] {
        let want = x as f64 / (1.0 + (-(x as f64)).exp());
        assert!((silu_q8(x) as f64 - want).abs() / want.abs().max(1.0) <= bound);
    }
    assert_eq!((silu_q8(0.0).to_bits(), silu_q8(-0.0).to_bits()), (0.0f32.to_bits(), (-0.0f32).to_bits()));
    assert_eq!((silu_q8(f32::MAX), silu_q8(f32::INFINITY)), (f32::MAX, f32::INFINITY));
    assert!(
        silu_q8(f32::NEG_INFINITY).abs() < 1e-30
            && silu_q8(f32::MIN).abs() < 1e-30
            && silu_q8(-200.0).abs() < 1e-30
            && silu_q8(f32::NAN).is_nan()
    );
}

#[test]
fn u8_stem_matches_exact_integer_and_f32_reference() {
    let mut rng = Rng::seed(7002);
    for &(n, h, w, o, k, s, p, silu) in &[
        (1, 32, 32, 16, 3, 2, 1, true),
        (1, 16, 64, 12, 3, 2, 1, true),
        (1, 16, 80, 12, 3, 2, 1, false),
        (2, 29, 35, 12, 3, 2, 1, true),
        (1, 17, 19, 8, 3, 1, 1, false),
        (2, 16, 16, 20, 1, 1, 0, true),
    ] {
        let (hw, taps, (oh, ow)) = (h * w, k * k, q8::out_size(h, w, k, s, p).unwrap());
        let (ohw, mut rgb0, mut planar) = (oh * ow, vec![0u32; n * hw], vec![0f32; n * 3 * hw]);
        for img in 0..n {
            for px in 0..hw {
                let [r, g, b] = std::array::from_fn(|_| (rng.next_u64() % 256) as u8);
                rgb0[img * hw + px] = u32::from_le_bytes([r, g, b, 0]);
                for (ch, v) in [r, g, b].into_iter().enumerate() {
                    planar[(img * 3 + ch) * hw + px] = v as f32 * PIXEL_SCALE;
                }
            }
        }
        let mut repacked = vec![u32::MAX; n * hw];
        pack_f32_to_rgb0_u8(&planar, n, h, w, &mut repacked);
        assert_eq!(repacked, rgb0);

        let wt = rand_vec(&mut rng, o * 3 * taps, -0.4, 0.4);
        let (bias, out_g) = (rand_vec(&mut rng, o, -0.5, 0.5), range_grids(o, -0.5, -0.1, 2.0, 0.2));
        let stem = QStem::new(&wt, &bias, (o, k), s, p, silu);
        let (qw, sw) = quantize_weights(&wt.iter().map(|&v| v * PIXEL_SCALE).collect::<Vec<_>>(), o);
        let (mut want_f, mut want_q) = (vec![0f32; n * o * ohw], vec![0u32; n * o / 4 * ohw]);
        for img in 0..n {
            for oc in 0..o {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut acc = 0i32;
                        for_win((h, w), (k, s, p), (oy, ox), |tap, px| {
                            if let Some(px) = px {
                                let bytes = rgb0[img * hw + px].to_le_bytes();
                                for c in 0..3 {
                                    acc += bytes[c] as i32 * qw[(oc * 3 + c) * taps + tap] as i32;
                                }
                            }
                        });
                        let y = fmadd(acc as f32, sw[oc], bias[oc]);
                        let y = if silu { silu_q8(y) } else { y };
                        let pos = oy * ow + ox;
                        want_f[(img * o + oc) * ohw + pos] = y;
                        want_q[(img * o / 4 + oc / 4) * ohw + pos] |=
                            (out_g[oc].quantize(y) as u32) << (8 * (oc % 4));
                    }
                }
            }
        }
        for threads in [1, 4] {
            let (mut got_f, mut got_q) = (vec![f32::NAN; n * o * ohw], alloc(n, o, ohw));
            pool(threads).install(|| {
                stem_u8(&rgb0, n, h, w, &stem, QOut::F32 { data: &mut got_f });
                stem_u8(&rgb0, n, h, w, &stem, QOut::U8PerChannel { data: &mut got_q, grids: &out_g });
            });
            assert_f32_bits(&got_f, &want_f, &format!("stem f32 thr={threads}"));
            assert_eq!(&got_q[..want_q.len()], &want_q[..], "stem u8 thr={threads}");
        }
    }
}

#[test]
fn per_channel_c4_and_decoupled_concat_tile_f32_are_bit_exact_and_accurate() {
    let (mut rng, n, h, w, c0, c1, o) = (Rng::seed(7003), 2, 11, 13, 8, 8, 12);
    let hw = h * w;
    let (g0, g1) = (lin_grids(c0, 0.002, 0.0005, 20, 7), lin_grids(c1, 0.04, 0.006, 80, 9));
    let (out_g, res_g) = (lin_grids(o, 0.015, 0.003, 40, 5), lin_grids(o, 0.02, 0.002, 100, 3));
    assert!(should_decouple_parts(&[&g0, &g1]));

    let (x0_f, x0_q, z0) = quant_rand(&mut rng, n, c0, hw, -0.1, 0.3, &g0);
    let (_, x1_q, z1) = quant_rand(&mut rng, n, c1, hw, -2.0, 6.0, &g1);
    let (_, res_q, _) = quant_rand(&mut rng, n, o, hw, -1.0, 2.0, &res_g);
    let (v0, v1, vr) = (
        c4(&x0_q, 0, c0 / 4 * hw, c0, z0[0]),
        c4(&x1_q, 0, c1 / 4 * hw, c1, z1[0]),
        c4(&res_q, 0, o / 4 * hw, o, res_g[0].zero),
    );
    let mut x0_dq = vec![0f32; x0_f.len()];
    dequantize_per_channel(v0, n, hw, &g0, &mut x0_dq);
    for img in 0..n {
        for (ch, g) in g0.iter().enumerate() {
            for p in 0..hw {
                let idx = (img * c0 + ch) * hw + p;
                assert_eq!(x0_dq[idx].to_bits(), g.dequantize(g.quantize(x0_f[idx])).to_bits());
            }
        }
    }

    let mut zeros_p1 = alloc(n, c1, hw);
    for g in 0..c1 / 4 {
        let zw =
            u32::from_le_bytes([g1[4 * g].zero, g1[4 * g + 1].zero, g1[4 * g + 2].zero, g1[4 * g + 3].zero]);
        for img in 0..n {
            zeros_p1[(img * c1 / 4 + g) * hw..(img * c1 / 4 + g + 1) * hw].fill(zw);
        }
    }
    let v1_zero = c4(&zeros_p1, 0, c1 / 4 * hw, c1, z1[0]);

    for &(k, pad, silu) in &[(1, 0, true), (3, 1, false)] {
        let (taps, cin) = (k * k, c0 + c1);
        let (wt, bias) = (rand_vec(&mut rng, o * cin * taps, -0.5, 0.5), rand_vec(&mut rng, o, -0.5, 0.5));
        let cv_dec = QConv::new_parts(&wt, &bias, (o, cin, k), 1, pad, silu, &[&g0, &g1], true);
        let cv_cpl = QConv::new_parts(&wt, &bias, (o, cin, k), 1, pad, silu, &[&g0, &g1], false);
        assert_eq!((cv_dec.num_parts(), cv_cpl.num_parts()), (2, 1));
        let (out_t1, _) =
            run_conv_both(1, &[v0, v1], &[&z0, &z1], (n, h, w, o, hw), &cv_dec, Some((vr, &res_g)), &out_g);
        let (out_t4, _) =
            run_conv_both(4, &[v0, v1], &[&z0, &z1], (n, h, w, o, hw), &cv_dec, Some((vr, &res_g)), &out_g);
        assert_eq!(&out_t1[..n * o / 4 * hw], &out_t4[..n * o / 4 * hw]);

        let (mut dec_p0, mut cpl_p0, mut ref_p0) =
            (vec![0f32; n * o * hw], vec![0f32; n * o * hw], vec![0f32; n * o * hw]);
        conv_per_channel(
            &[v0, v1_zero],
            &[&z0, &z1],
            n,
            h,
            w,
            &cv_dec,
            None,
            QOut::F32 { data: &mut dec_p0 },
        );
        conv_per_channel(
            &[v0, v1_zero],
            &[&z0, &z1],
            n,
            h,
            w,
            &cv_cpl,
            None,
            QOut::F32 { data: &mut cpl_p0 },
        );
        for img in 0..n {
            for oc in 0..o {
                for oy in 0..h {
                    for ox in 0..w {
                        let mut s = bias[oc];
                        for ic in 0..c0 {
                            for_win((h, w), (k, 1, pad), (oy, ox), |tap, px| {
                                if let Some(px) = px {
                                    s += x0_dq[(img * c0 + ic) * hw + px] * wt[(oc * cin + ic) * taps + tap];
                                }
                            });
                        }
                        ref_p0[(img * o + oc) * hw + oy * w + ox] = if silu { silu_q8(s) } else { s };
                    }
                }
            }
        }
        let rmse = |a: &[f32], b: &[f32]| {
            (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64)
                .sqrt()
        };
        assert!(rmse(&dec_p0, &ref_p0) * 3.0 < rmse(&cpl_p0, &ref_p0));
    }
}

#[test]
fn stem_u8_rejects_overflowing_output_extent_before_writes() {
    let (stem, mut out) = (QStem::new(&[0.1f32; 12], &[0.0f32; 4], (4, 1), 1, 1, false), vec![0u32; 4]);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stem_u8(
            &[],
            usize::MAX / 4 + 2,
            0,
            0,
            &stem,
            QOut::U8 { data: &mut out, grid: Grid { scale: 1.0, zero: 0 } },
        );
    }));
    assert!(r.is_err());
}

struct RefConv<'a> {
    parts: &'a [(&'a [u32], &'a [Grid])],
    nhw: (usize, usize, usize),
    wt: &'a [f32],
    bias: &'a [f32],
    geom: (usize, usize, usize, usize),
    silu: bool,
    decouple: bool,
    res: Option<(&'a [u32], &'a [Grid])>,
    out_grids: &'a [Grid],
}

/// Independent scalar integer reference for single- or multi-part per-channel conv.
fn ref_conv_parts(r: &RefConv<'_>) -> (Vec<u32>, Vec<f32>) {
    let ((n, h, w), (o, k, s, pad)) = (r.nhw, r.geom);
    let (hw, taps, (oh, ow)) = (h * w, k * k, q8::out_size(h, w, k, s, pad).unwrap());
    let (ohw, cin): (usize, usize) = (oh * ow, r.parts.iter().map(|(_, gs)| gs.len()).sum());
    let part_slices: Vec<(usize, Vec<Grid>)> = if r.decouple && r.parts.len() > 1 {
        let mut ch0 = 0;
        r.parts
            .iter()
            .map(|(_, gs)| {
                let st = ch0;
                ch0 += gs.len();
                (st, gs.to_vec())
            })
            .collect()
    } else {
        vec![(0, r.parts.iter().flat_map(|(_, gs)| gs.iter().copied()).collect())]
    };
    let packed: Vec<_> = part_slices
        .into_iter()
        .map(|(ch0, gs)| {
            let mut folded = Vec::with_capacity(o * gs.len() * taps);
            for oc in 0..o {
                let base = (oc * cin + ch0) * taps;
                for (ic, g) in gs.iter().enumerate() {
                    folded
                        .extend(r.wt[base + ic * taps..base + (ic + 1) * taps].iter().map(|&v| v * g.scale));
                }
            }
            let (qw, sw) = quantize_weights(&folded, o);
            (ch0, gs, qw, sw)
        })
        .collect();
    let input_byte = |img: usize, ci: usize, p: usize| -> u8 {
        let mut off = 0;
        for (buf, gs) in r.parts {
            if ci < off + gs.len() {
                let j = ci - off;
                return buf[img * (gs.len() / 4) * hw + (j / 4) * hw + p].to_le_bytes()[j % 4];
            }
            off += gs.len();
        }
        unreachable!()
    };
    let (mut qout, mut fout, single) =
        (vec![0u32; n * (o / 4) * ohw], vec![0f32; n * o * ohw], packed.len() == 1);
    for img in 0..n {
        for oc in 0..o {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut yv = 0.0f32;
                    for (ch0, gs, qw, sw) in &packed {
                        let (pc, mut acc, mut corr) = (gs.len(), 0i64, 0i64);
                        for (ic, g) in gs.iter().enumerate() {
                            for_win((h, w), (k, s, pad), (oy, ox), |tap, px| {
                                let wq = qw[(oc * pc + ic) * taps + tap] as i64;
                                let v = px.map_or(g.zero, |px| input_byte(img, ch0 + ic, px));
                                acc += wq * v as i64;
                                corr += wq * g.zero as i64;
                            });
                        }
                        let diff = (acc - corr) as i32 as f32;
                        yv = if single { fmadd(diff, sw[oc], r.bias[oc]) } else { fmadd(diff, sw[oc], yv) };
                    }
                    if !single {
                        yv += r.bias[oc];
                    }
                    if r.silu {
                        yv = silu_q8(yv);
                    }
                    let pos = oy * ow + ox;
                    if let Some((rbuf, rgs)) = r.res {
                        let b = rbuf[(img * (o / 4) + oc / 4) * ohw + pos].to_le_bytes()[oc % 4];
                        yv = fmadd(rgs[oc].scale, (b as i32 - rgs[oc].zero as i32) as f32, yv);
                    }
                    fout[(img * o + oc) * ohw + pos] = yv;
                    qout[(img * (o / 4) + oc / 4) * ohw + pos] |=
                        (r.out_grids[oc].quantize(yv) as u32) << (8 * (oc % 4));
                }
            }
        }
    }
    (qout, fout)
}

mod fused;

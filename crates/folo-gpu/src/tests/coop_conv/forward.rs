//! Tensor-core forward conv2d tests: variants, split-K, tap masks, slices/concatenation, and tile selection.

use super::{
    cd, conv_ref_tol, coop, embed, f16_rand, gemm_dims, picked_config, planned_splits, run_conv,
    run_conv_split, traced_tile,
};
use crate::kernels::conv::{self, Conv2dDesc, ConvInput, ConvPart, split};
use crate::kernels::coop::{self, CoopConfig};
use crate::tests::coop::{CONFIGS, assert_within};
use crate::tests::{Rng, conv_desc, draw, empty, sq, traced_splits, upload_tensor, win};
use crate::{DType, GpuContext as Ctx, GpuTensor as T, UnaryOp};

type PartsOut = (Vec<T>, Vec<(ConvInput, usize)>);
fn upload_parts(
    ctx: &Ctx,
    xs: &[Vec<f32>],
    cs: &[usize],
    (n, hw): (usize, usize),
    rng: &mut Rng,
) -> PartsOut {
    xs.iter()
        .zip(cs)
        .enumerate()
        .map(|(j, (x, &ci))| {
            let (data, at) = if j % 2 == 0 {
                (
                    embed(x, (n, ci, hw), (ci + 5, 3), rng),
                    ConvInput { offset: 3 * hw, n_stride: (ci + 5) * hw },
                )
            } else {
                (x.clone(), ConvInput { offset: 0, n_stride: ci * hw })
            };
            (upload_tensor(ctx, &data, DType::F16), (at, ci))
        })
        .unzip()
}

fn make_parts<'a>(bufs: &'a [T], meta: &[(ConvInput, usize)]) -> Vec<ConvPart<'a>> {
    bufs.iter().zip(meta).map(|(g, &(at, channels))| ConvPart { buf: g.raw(), channels, at }).collect()
}

#[test]
fn coop_conv_variants() {
    let (ctx, _g) = coop!();
    let (s1, s2, p1) = (sq(3, 1, 1), sq(3, 2, 1), sq(1, 1, 0));
    let (dil, rect) = (win((3, 3), (1, 1), (2, 2), (2, 2)), win((1, 3), (2, 1), (0, 1), (1, 1)));
    let cases = [
        ((2, 16, 20, 20, 32, 1, s1), true, 1),
        ((2, 16, 13, 17, 32, 1, s2), true, 2),
        ((1, 3, 33, 31, 16, 1, s2), true, 3),
        ((2, 24, 7, 9, 40, 1, p1), true, 4),
        ((1, 64, 20, 20, 64, 1, p1), true, 5),
        ((3, 20, 11, 10, 70, 1, s1), false, 6),
        ((1, 32, 9, 9, 130, 1, s1), true, 7),
        ((2, 6, 9, 9, 4, 1, sq(1, 2, 0)), true, 8),
        ((1, 8, 12, 9, 24, 1, dil), true, 9),
        ((2, 5, 7, 8, 12, 1, rect), true, 10),
        ((2, 16, 10, 10, 32, 2, s1), true, 11),
        ((1, 3, 17, 17, 8, 1, sq(7, 2, 3)), true, 13),
    ];
    for out in [DType::F16, DType::F32] {
        cases.iter().for_each(|&(c, bias, seed)| run_conv(&ctx, &cd(c), bias, out, None, seed));
    }
    run_conv(&ctx, &cd((2, 32, 10, 10, 32, 32, s1)), true, DType::F16, None, 12);
}

#[test]
fn coop_conv_split_k() {
    let (ctx, _g) = coop!();
    let s1 = sq(3, 1, 1);
    let run = |c, b, out, seed, sp| run_conv_split(&ctx, &cd(c), (b, out, None), (seed, sp));
    let specs = [(2, [[2, 1], [2, 1], [2, 2]]), (3, [[2, 1], [3, 1], [3, 2]]), (8, [[2, 1], [5, 1], [6, 2]])];
    for (sp, chunks) in specs {
        let s = 30 + sp as u64;
        let got = [
            run((2, 5, 13, 13, 7, 1, sq(3, 2, 1)), true, DType::F16, s, Some(sp)),
            run((2, 32, 8, 8, 40, 2, s1), false, DType::F16, s + 10, Some(sp)),
            run((1, 64, 10, 10, 130, 1, s1), true, DType::F16, s + 20, Some(sp)),
        ];
        assert_eq!(got, chunks, "splits={sp}");
    }
    assert_eq!(run((1, 128, 6, 6, 40, 1, s1), true, DType::F16, 39, Some(8)), [8, 1]);
    assert_eq!(run((2, 1, 9, 9, 4, 1, sq(1, 2, 0)), true, DType::F16, 40, Some(4)), [1, 1]);
    for (out, chunks) in [(DType::F16, [2, 2]), (DType::F32, [0, 2])] {
        assert_eq!(run((1, 64, 20, 20, 64, 1, s1), true, out, 41, None), chunks);
    }
}

#[test]
fn coop_conv_tap_mask_windows() {
    let (ctx, _g) = coop!();
    let (k4x8, k4x8_s2) = (win((4, 8), (1, 1), (1, 3), (1, 1)), win((4, 8), (2, 2), (2, 4), (1, 1)));
    let cases = [
        ((2, 3, 9, 13, 6, 1, k4x8), true, 90),
        ((1, 4, 11, 12, 40, 1, k4x8_s2), true, 91),
        ((2, 4, 11, 11, 24, 1, sq(5, 1, 2)), true, 92),
        ((1, 5, 12, 10, 8, 1, sq(5, 2, 2)), false, 93),
    ];
    for out in [DType::F16, DType::F32] {
        cases.iter().for_each(|&(c, bias, seed)| run_conv(&ctx, &cd(c), bias, out, None, seed));
    }
}

#[test]
fn coop_conv_tile_multiples() {
    let (ctx, _g) = coop!();
    let d = cd((1, 32, 16, 16, 128, 1, sq(3, 1, 1)));
    let ((m, n, k, batch), cfg) = (gemm_dims(&d), picked_config(&d));
    let (bm, bn, bk) = (cfg.bm as usize, cfg.bn as usize, cfg.bk as usize);
    assert!(m % bm == 0 && n % bn == 0 && k % bk == 0);
    assert_eq!(split::plan(bk, k, (m / bm) * (n / bn), batch, m * n, Some(2)), (2, 5 * bk));
    for (out, r) in [(DType::F16, 1), (DType::F32, 0)] {
        assert_eq!(run_conv_split(&ctx, &d, (true, out, None), (94, None)), [r, 1]);
    }
    assert_eq!(run_conv_split(&ctx, &d, (true, DType::F16, None), (95, Some(2))), [2, 1]);
}

#[test]
fn coop_conv_ragged_k_slice_before_nan() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(96));
    let (n, c, c_all, c0, hw) = (2, 5, 12, 3, 63);
    let d = Conv2dDesc { act: UnaryOp::Identity, ..cd((n, c, 7, 9, 24, 1, sq(3, 1, 1))) };
    assert!(!gemm_dims(&d).2.is_multiple_of(picked_config(&d).bk as usize));
    let (x, wt, b) = (f16_rand(&mut rng, n * c * hw), f16_rand(&mut rng, 24 * c * 9), f16_rand(&mut rng, 24));
    let (want, tol) = conv_ref_tol(&d, &x, &wt, Some(&b), DType::F16);
    let mut full = embed(&x, (n, c, hw), (c_all, c0), &mut rng);
    (0..n).for_each(|i| full[(i * c_all + c0 + c) * hw..(i + 1) * c_all * hw].fill(f32::NAN));
    let up = |v: &[f32]| upload_tensor(&ctx, v, DType::F16);
    let (gx, gw, gb, gy) = (up(&full), up(&wt), up(&b), empty(&ctx, want.len(), DType::F16));
    let at = ConvInput { offset: c0 * hw, n_stride: c_all * hw };
    conv::conv2d_input(&ctx, &d, (gx.raw(), at), gw.raw(), Some(gb.raw()), gy.raw(), None).unwrap();
    assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
    let got = gy.to_vec().unwrap();
    assert!(got.iter().all(|v| v.is_finite()));
    assert_within(&got, &want, &tol, "ragged-K slice before NaN");
}

#[test]
fn coop_conv_every_config() {
    let (ctx, _g) = coop!();
    let cases = [
        ((2, 16, 12, 12, 40, 1, sq(3, 1, 1)), true, DType::F16, 20),
        ((1, 8, 16, 16, 128, 1, sq(3, 2, 1)), false, DType::F32, 21),
        ((2, 12, 6, 6, 9, 1, sq(1, 1, 0)), true, DType::F16, 22),
    ];
    for cfg in CONFIGS {
        cases.iter().for_each(|&(c, bias, out, seed)| run_conv(&ctx, &cd(c), bias, out, Some(cfg), seed));
    }
}

#[test]
fn conv_routing_matches_regular_kernel() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(50));
    let d = cd((2, 32, 20, 20, 64, 1, sq(3, 1, 1)));
    let up = |n, s, r: &mut Rng| upload_tensor(&ctx, &draw(r, n, s, DType::F16), DType::F16);
    let (x, w, b) = (up(2 * 32 * 400, 1.0, &mut rng), up(64 * 32 * 9, 0.2, &mut rng), up(64, 0.5, &mut rng));
    let run = |on| {
        ctx.set_tensor_cores(on);
        let y = empty(&ctx, 2 * 64 * 400, DType::F16);
        conv::conv2d(&ctx, &d, x.raw(), w.raw(), Some(b.raw()), y.raw()).unwrap();
        y.to_vec().unwrap()
    };
    let (tc, p1, p2) = (run(true), run(false), run(false));
    ctx.set_tensor_cores(true);
    assert!(p1 == p2 && p1.iter().zip(&tc).all(|(&p, &t)| (p - t).abs() <= 2e-3 * (1.0 + p.abs())));
}

#[test]
fn coop_conv_reads_parts_and_slices_in_place() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(77));
    let up = |v: &[f32]| upload_tensor(&ctx, v, DType::F16);
    for (n, h, w) in [(1, 20, 20), (2, 5, 7), (2, 4, 4)] {
        let hw = h * w;
        for chans in [&[16usize, 16][..], &[8, 5, 12], &[16, 32, 16, 16]] {
            let c: usize = chans.iter().sum();
            let d = cd((n, c, h, w, 24, 1, sq(1, 1, 0)));
            let xs: Vec<_> = chans.iter().map(|&ci| f16_rand(&mut rng, n * ci * hw)).collect();
            let mut cat = vec![0f32; n * c * hw];
            for i in 0..n {
                let mut ch = 0;
                for (x, &ci) in xs.iter().zip(chans) {
                    let dst = &mut cat[(i * c + ch) * hw..(i * c + ch + ci) * hw];
                    dst.copy_from_slice(&x[i * ci * hw..(i + 1) * ci * hw]);
                    ch += ci;
                }
            }
            let (wt, b) = (f16_rand(&mut rng, 24 * c), f16_rand(&mut rng, 24));
            let (want, tol) = conv_ref_tol(&d, &cat, &wt, Some(&b), DType::F16);
            let (bufs, meta) = upload_parts(&ctx, &xs, chans, (n, hw), &mut rng);
            let (gw, gb, gy) = (up(&wt), up(&b), empty(&ctx, want.len(), DType::F16));
            conv::conv2d_cat(&ctx, &d, &make_parts(&bufs, &meta), gw.raw(), Some(gb.raw()), gy.raw())
                .unwrap();
            assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
            assert_within(&gy.to_vec().unwrap(), &want, &tol, "conv_cat");
        }
    }
    for (d, big, off, with_bias, check_split) in [
        (cd((2, 16, 9, 10, 32, 1, sq(3, 1, 1))), 24, 4, true, false),
        (cd((2, 16, 9, 10, 32, 1, sq(1, 1, 0))), 24, 4, true, false),
        (cd((2, 64, 10, 10, 40, 1, sq(3, 1, 1))), 96, 16, false, true),
    ] {
        let (hw, (kh, kw)) = (d.h * d.w, d.win.kernel);
        let x = f16_rand(&mut rng, d.n * d.c_in * hw);
        let (wt, b) = (f16_rand(&mut rng, d.c_out * d.c_in * kh * kw), f16_rand(&mut rng, d.c_out));
        let (want, tol) = conv_ref_tol(&d, &x, &wt, with_bias.then_some(b.as_slice()), DType::F16);
        let gx = up(&embed(&x, (d.n, d.c_in, hw), (big, off), &mut rng));
        let (gw, gb, gy) = (up(&wt), up(&b), empty(&ctx, want.len(), DType::F16));
        let (at, bp) = (ConvInput { offset: off * hw, n_stride: big * hw }, with_bias.then(|| gb.raw()));
        let run = || conv::conv2d_input(&ctx, &d, (gx.raw(), at), gw.raw(), bp, gy.raw(), None).unwrap();
        if check_split {
            let chunks = traced_splits(&ctx, run);
            assert!(chunks == planned_splits(&d, None, None) && chunks > 1);
        } else {
            run();
        }
        assert_within(&gy.to_vec().unwrap(), &want, &tol, "coop slice");
    }
}

#[test]
fn coop_pointwise_convs_take_the_forward_tiles() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(97));
    let (c0, c1, up) = (4, 8, |v: &[f32]| upload_tensor(&ctx, v, DType::F16));
    // 128 and 600 groups of 64x128: only the second crowds the GPU enough for the wide tile.
    for (n, size, c_out, cfg) in [(4, 64, 64, CoopConfig::C64X64), (6, 80, 128, CoopConfig::C64X128_S4)] {
        let hw = size * size;
        let d = cd((n, c0 + c1, size, size, c_out, 1, sq(1, 1, 0)));
        let x = f16_rand(&mut rng, n * (c0 + c1) * hw);
        let (wt, b) = (f16_rand(&mut rng, c_out * (c0 + c1)), f16_rand(&mut rng, c_out));
        let (want, tol) = conv_ref_tol(&d, &x, &wt, Some(&b), DType::F16);
        let (gx, gw, gb) = (up(&x), up(&wt), up(&b));
        let check = |what: &str, encode: &dyn Fn(&wgpu::Buffer) -> (usize, usize)| {
            let gy = empty(&ctx, want.len(), DType::F16);
            assert_eq!(traced_tile(&ctx, || encode(gy.raw())), (cfg.bm, cfg.bn), "{what}");
            assert_within(&gy.to_vec().unwrap(), &want, &tol, what);
        };
        check("routed 1x1", &|y| conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), y).unwrap());
        check("coop 1x1", &|y| {
            coop::conv2d(&ctx, &d, DType::F16, gx.raw(), gw.raw(), Some(gb.raw()), y, None).unwrap()
        });
        let part = |from, c| -> Vec<f32> {
            (0..n)
                .flat_map(|i| x[(i * (c0 + c1) + from) * hw..(i * (c0 + c1) + from + c) * hw].iter().copied())
                .collect()
        };
        let (bufs, meta) = upload_parts(&ctx, &[part(0, c0), part(c0, c1)], &[c0, c1], (n, hw), &mut rng);
        check("cat 1x1", &|y| {
            conv::conv2d_cat(&ctx, &d, &make_parts(&bufs, &meta), gw.raw(), Some(gb.raw()), y).unwrap()
        });
    }
}

/// An output that is also an input goes through a temporary when the launch does not split `K` (which already
/// writes partial slabs first): one buffer cannot be bound for reading and writing in a dispatch.
#[test]
fn convs_write_over_their_own_inputs() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(98));
    let up = |v: &[f32]| upload_tensor(&ctx, v, DType::F16);
    // Whether the forward passes and the input gradient split: 600 and 300 groups, 400 in both, few in both.
    let shapes = [(2, 192, 80, [false, true]), (4, 64, 80, [false, false]), (2, 192, 20, [true, true])];
    for (n, c, side, splits) in shapes {
        let d = cd((n, c, side, side, c, 1, sq(3, 1, 1)));
        let len = n * c * side * side;
        let [x, res] = [0, 1].map(|_| draw(&mut rng, len, 1.0, DType::F16));
        let (gw, b) = (up(&draw(&mut rng, c * c * 9, 0.1, DType::F16)), draw(&mut rng, c, 1.0, DType::F16));
        let (gx, gres, gb) = (up(&x), up(&res), up(&b));
        type Run<'a> = &'a dyn Fn(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer);
        let coop_conv: Run = &|x, _, y| {
            coop::conv2d(&ctx, &d, DType::F16, x, gw.raw(), Some(gb.raw()), y, None).unwrap();
        };
        let routed: Run = &|x, _, y| {
            conv::conv2d(&ctx, &d, x, gw.raw(), Some(gb.raw()), y).unwrap();
        };
        let input_grad: Run = &|x, _, y| conv::conv2d_backward_input(&ctx, &d, x, gw.raw(), y).unwrap();
        let residual: Run = &|x, r, y| {
            let at = ConvInput { offset: 0, n_stride: c * side * side };
            conv::conv2d_input_add(&ctx, &d, (x, at), gw.raw(), Some(gb.raw()), r, y).unwrap();
        };
        let cases = [("coop", coop_conv), ("routed", routed), ("dX", input_grad), ("residual", residual)];
        for (tc, (what, run)) in [true, false].into_iter().flat_map(|tc| cases.map(|c| (tc, c))) {
            if !tc && what == "coop" {
                continue;
            }
            ctx.set_tensor_cores(tc);
            let gy = empty(&ctx, len, DType::F16);
            let chunks = traced_splits(&ctx, || run(gx.raw(), gres.raw(), gy.raw()));
            let split = splits[usize::from(what == "dX")];
            assert!(!tc || (chunks > 1) == split, "{what}: {chunks} chunks for {n}x{c} at {side} px");
            let want: Vec<u32> = gy.to_vec().unwrap().iter().map(|v| v.to_bits()).collect();
            for over_res in [false, true].into_iter().take(1 + usize::from(what == "residual")) {
                let io = up(if over_res { &res } else { &x });
                let (x, r) = if over_res { (gx.raw(), io.raw()) } else { (io.raw(), gres.raw()) };
                run(x, r, io.raw());
                let same = io.to_vec().unwrap().iter().zip(&want).all(|(v, w)| v.to_bits() == *w);
                assert!(
                    same,
                    "{what} over its input (residual {over_res}, tensor cores {tc}) for {n}x{c} at {side} px"
                );
            }
        }
        ctx.set_tensor_cores(true);
    }
}

/// Forward, stride-1 and stride-2 input-gradient launches with enough groups for the 128-long tiles.
#[test]
fn busy_windowed_passes_take_the_large_tiles() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(99));
    // Small integers keep every sum exact, so both kernels must give the same values.
    let mut ints = |n| {
        let v: Vec<f32> = rng.vec(n, -2.49, 2.49).iter().map(|v| v.round()).collect();
        upload_tensor(&ctx, &v, DType::F16)
    };
    let cases = [
        (true, (3, 5, 80, 80, 128, 1, sq(3, 1, 1)), (128, 64)),
        (false, (5, 64, 80, 80, 5, 1, sq(3, 1, 1)), (64, 128)),
        (false, (20, 32, 80, 80, 9, 1, sq(3, 2, 1)), (64, 128)),
    ];
    for (forward, case, tile) in cases {
        let d = conv_desc(case, UnaryOp::Identity, DType::F16);
        let (oh, ow) = d.output().unwrap();
        let (x_len, y_len) = (d.n * d.c_in * d.h * d.w, d.n * d.c_out * oh * ow);
        let (from, to) = if forward { (x_len, y_len) } else { (y_len, x_len) };
        let (gi, gw) = (ints(from), ints(d.c_out * d.c_in * 9));
        let run = |tc: bool| {
            ctx.set_tensor_cores(tc);
            let go = empty(&ctx, to, DType::F16);
            let pass = || {
                if forward {
                    conv::conv2d(&ctx, &d, gi.raw(), gw.raw(), None, go.raw()).unwrap();
                } else {
                    conv::conv2d_backward_input(&ctx, &d, gi.raw(), gw.raw(), go.raw()).unwrap();
                }
            };
            if tc {
                assert_eq!(traced_tile(&ctx, pass), tile, "{case:?}")
            } else {
                pass()
            }
            go.to_vec().unwrap()
        };
        assert!(run(true) == run(false), "{case:?}");
    }
    ctx.set_tensor_cores(true);
}

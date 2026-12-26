//! Tensor-core backward conv2d tests: input/weight gradients, split-K, sub-pixel dX, pointwise dW, AMP scale.

use super::{assert_trace_spec, cd, coop, run_conv, traced_tile};
use crate::kernels::conv::{self, Conv2dDesc};
use crate::kernels::coop::{self, CoopConfig};
use crate::tests::coop::{assert_within, bound};
use crate::tests::{
    ConvSpec, Rng, close, empty, f16_round, sg_guard, sq, trace_names, upload_pod, upload_tensor, win, zeros,
};
use crate::{DType, GpuContext as Ctx};

pub(crate) type ConvGrads = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Parallel f64 CPU reference for conv2d gradients and absolute-term sums: `(gx, gw, sum_x, sum_w)`.
pub(crate) fn cpu_conv_grads(d: &Conv2dDesc, x: &[f32], w: &[f32], g: &[f32]) -> ConvGrads {
    let ((oh, ow), (kh, kw), (sh, sw_s)) = (d.output().unwrap(), d.win.kernel, d.win.stride);
    let ((ph, pw_p), (dh, dw_d)) = (d.win.padding, d.win.dilation);
    let (cg, cog, per_co) = (d.c_in / d.groups, d.c_out / d.groups, (d.c_in / d.groups) * kh * kw);
    let cos = d.c_out.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()).min(d.c_out));
    let (mut gw, mut sw) = (vec![0f64; w.len()], vec![0f64; w.len()]);
    let partial_x: Vec<_> = std::thread::scope(|scope| {
        let hs: Vec<_> = gw
            .chunks_mut(cos * per_co)
            .zip(sw.chunks_mut(cos * per_co))
            .enumerate()
            .map(|(t, (gw, sw))| {
                scope.spawn(move || {
                    let (mut gx, mut sx) = (vec![0f64; x.len()], vec![0f64; x.len()]);
                    for n in 0..d.n {
                        for co in t * cos..((t + 1) * cos).min(d.c_out) {
                            let g0 = (co / cog) * cg;
                            for p in 0..oh * ow {
                                let (oy, ox) = (p / ow, p % ow);
                                let gv = g[(n * d.c_out + co) * oh * ow + p] as f64;
                                for k in 0..kh * kw {
                                    let (ky, kx) = (k / kw, k % kw);
                                    let iy = (oy * sh + ky * dh) as isize - ph as isize;
                                    let ix = (ox * sw_s + kx * dw_d) as isize - pw_p as isize;
                                    if (0..d.h as isize).contains(&iy) && (0..d.w as isize).contains(&ix) {
                                        for ci in 0..cg {
                                            let xi = ((n * d.c_in + g0 + ci) * d.h + iy as usize) * d.w
                                                + ix as usize;
                                            let wi = ((co * cg + ci) * kh + ky) * kw + kx;
                                            let (px, pw) = (gv * w[wi] as f64, gv * x[xi] as f64);
                                            (gx[xi], sx[xi]) = (gx[xi] + px, sx[xi] + px.abs());
                                            let j = wi - t * cos * per_co;
                                            (gw[j], sw[j]) = (gw[j] + pw, sw[j] + pw.abs());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (gx, sx)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut gx, mut sx) = (vec![0f64; x.len()], vec![0f64; x.len()]);
    for (px, ps) in &partial_x {
        (0..x.len()).for_each(|i| (gx[i], sx[i]) = (gx[i] + px[i], sx[i] + ps[i]));
    }
    let cast = |v: Vec<f64>| v.into_iter().map(|s| s as f32).collect();
    (cast(gx), cast(gw), cast(sx), cast(sw))
}

fn conv_grads(ctx: &Ctx, d: &Conv2dDesc, seed: u64, exact: bool) -> Vec<conv::WgradRoute> {
    let (mut rng, (oh, ow), (kh, kw)) = (Rng::new(seed), d.output().unwrap(), d.win.kernel);
    let mut dv = |n: usize| {
        let v = rng.vec(n, -1.0, 1.0);
        if exact { v.iter().map(|v| (v * 2.49).round()).collect() } else { f16_round(&v) }
    };
    let (x, w) = (dv(d.n * d.c_in * d.h * d.w), dv(d.c_out * (d.c_in / d.groups) * kh * kw));
    let g = dv(d.n * d.c_out * oh * ow);
    let (want_x, want_w, sum_x, sum_w) = cpu_conv_grads(d, &x, &w, &g);
    let up = |v: &[f32]| upload_tensor(ctx, v, DType::F16);
    let (gx, gw, gg) = (up(&x), up(&w), up(&g));
    let (kx, kw_) = if exact { (1, 1) } else { (d.c_out / d.groups * kh * kw, d.n * oh * ow) };
    let tol = |ws: &[f32], ss: &[f32], k, dt| -> Vec<f64> {
        ws.iter().zip(ss).map(|(&y, &s)| bound(y, s as f64, k, 0.0, dt)).collect()
    };
    let tol_x = tol(&want_x, &sum_x, kx, DType::F16);
    let mut routes = Vec::new();
    for tc in [true, false] {
        ctx.set_tensor_cores(tc);
        for w_out in [DType::F32, DType::F16] {
            let (dx, dw) = (empty(ctx, x.len(), DType::F16), empty(ctx, w.len(), w_out));
            conv::conv2d_backward_input(ctx, d, gg.raw(), gw.raw(), dx.raw()).unwrap();
            conv::LAST_ROUTE.set(None);
            conv::conv2d_backward_weight_as(ctx, d, gx.raw(), gg.raw(), dw.raw(), w_out).unwrap();
            routes.push(conv::LAST_ROUTE.take());
            assert_eq!(ctx.tensor_cores(), tc, "{}", ctx.tensor_cores_status());
            assert_within(&dx.to_vec().unwrap(), &want_x, &tol_x, "dX");
            assert_within(&dw.to_vec().unwrap(), &want_w, &tol(&want_w, &sum_w, kw_, w_out), "dW");
        }
    }
    routes
}

fn run_cases(ctx: &Ctx, cases: &[ConvSpec], seed0: u64) {
    cases.iter().enumerate().for_each(|(i, &c)| _ = conv_grads(ctx, &cd(c), seed0 + i as u64, false));
}

fn zero_bwd(ctx: &Ctx, d: &Conv2dDesc) -> (crate::GpuTensor, crate::GpuTensor, crate::GpuTensor) {
    let ((oh, ow), (kh, kw)) = (d.output().unwrap(), d.win.kernel);
    let gg = zeros(ctx, d.n * d.c_out * oh * ow, DType::F16);
    let gw = zeros(ctx, d.c_out * (d.c_in / d.groups) * kh * kw, DType::F16);
    (gg, gw, zeros(ctx, d.n * d.c_in * d.h * d.w, DType::F16))
}

fn check_wgrad_scale(ctx: &Ctx, d: &Conv2dDesc, expect: f64, rel: f64) {
    let ((oh, ow), (kh, kw)) = (d.output().unwrap(), d.win.kernel);
    let gx = upload_tensor(ctx, &vec![60000f32; d.n * d.c_in * d.h * d.w], DType::F16);
    let gg = upload_tensor(ctx, &vec![60000f32; d.n * d.c_out * oh * ow], DType::F16);
    let dw = empty(ctx, d.c_out * d.c_in * kh * kw, DType::F32);
    conv::conv2d_backward_weight_as(ctx, d, gx.raw(), gg.raw(), dw.raw(), DType::F32).unwrap();
    let got = dw.to_vec().unwrap();
    assert!(got.iter().all(|v| v.is_finite()) && (got[kh * kw / 2] as f64 / expect - 1.0).abs() < rel);
}

#[test]
fn coop_conv_gradients() {
    let (ctx, _g) = coop!();
    let (s1, s2, p1) = (sq(3, 1, 1), sq(3, 2, 1), sq(1, 1, 0));
    let (dil, rect) = (win((3, 3), (1, 1), (2, 2), (2, 2)), win((1, 3), (2, 1), (0, 1), (1, 1)));
    let cases = [
        (2, 16, 20, 20, 32, 1, s1),
        (2, 16, 13, 17, 32, 1, s2),
        (1, 3, 33, 31, 16, 1, s2),
        (2, 24, 7, 9, 40, 1, p1),
        (3, 20, 11, 10, 70, 1, s1),
        (1, 130, 6, 6, 33, 1, p1),
        (1, 8, 12, 9, 24, 1, dil),
        (2, 5, 7, 8, 12, 1, rect),
        (2, 6, 9, 9, 4, 1, sq(1, 2, 0)),
        (2, 16, 10, 10, 32, 2, s1),
        (2, 32, 10, 10, 32, 32, s1),
        (4, 16, 40, 40, 128, 1, s1),
        (2, 16, 11, 9, 24, 2, s2),
        (2, 12, 13, 12, 20, 1, sq(3, 2, 0)),
        (1, 8, 14, 13, 12, 1, sq(2, 3, 1)),
        (2, 8, 12, 15, 16, 1, sq(4, 2, 1)),
        (2, 160, 34, 34, 136, 1, s2),
        (2, 8, 17, 19, 12, 1, sq(1, 4, 0)),
        (1, 8, 23, 21, 12, 1, sq(3, 5, 1)),
        (1, 2, 4, 4, 3, 1, sq(1, 65536, 0)),
    ];
    run_cases(&ctx, &cases, 100);
    ctx.set_tensor_cores(true);
}

#[test]
fn coop_conv_weight_gradient_stem_split_k() {
    let (ctx, _g) = coop!();
    let rs = conv_grads(&ctx, &cd((4, 3, 160, 160, 16, 1, sq(3, 2, 1))), 200, true);
    let ok = |(i, r): (usize, &conv::WgradRoute)| matches!(r, Some((tc, (16, 32), s)) if *tc == (i < 2) && *s >= 40);
    assert!(rs.iter().enumerate().all(ok));
    ctx.set_tensor_cores(true);
}

#[test]
fn coop_conv_weight_gradient_long_split_k() {
    let (ctx, _g) = coop!();
    let rs = conv_grads(&ctx, &cd((6, 4, 160, 160, 8, 1, sq(3, 1, 1))), 201, true);
    let ok =
        |(i, r): (usize, &conv::WgradRoute)| matches!(r, Some((tc, _, s)) if *tc == (i < 2) && *s >= 200);
    assert!(rs.iter().enumerate().all(ok));
    ctx.set_tensor_cores(true);
}

#[test]
fn coop_weight_gradient_f32_output_does_not_overflow() {
    let (ctx, _g) = coop!();
    let d = cd((4, 8, 32, 32, 16, 1, sq(3, 1, 1)));
    check_wgrad_scale(&ctx, &d, 1.47456e13, 1e-3);
    let (x, g) = (zeros(&ctx, 4 * 8 * 1024, DType::F32), zeros(&ctx, 4 * 16 * 1024, DType::F32));
    let (dw, d32) = (empty(&ctx, 16 * 8 * 9, DType::F32), Conv2dDesc { dtype: DType::F32, ..d });
    assert!(conv::conv2d_backward_weight_as(&ctx, &d32, x.raw(), g.raw(), dw.raw(), DType::F16).is_err());
}

#[test]
fn coop_conv_backward_tap_mask_and_c32x32() {
    let (ctx, _g) = coop!();
    let (k4x8, dil) = (win((4, 8), (1, 1), (1, 3), (1, 1)), win((3, 3), (1, 1), (2, 2), (2, 2)));
    let cases = [
        (2, 16, 11, 13, 24, 1, sq(3, 1, 1)),
        (1, 8, 9, 10, 16, 1, sq(5, 1, 2)),
        (1, 4, 10, 11, 12, 1, k4x8),
        (1, 4, 13, 13, 8, 1, sq(7, 1, 3)),
        (2, 8, 12, 10, 16, 1, dil),
    ];
    run_cases(&ctx, &cases, 300);
    let rs = conv_grads(&ctx, &cd((2, 16, 16, 16, 128, 1, sq(3, 1, 1))), 310, false);
    assert!(rs[..2].iter().all(|r| matches!(r, Some((true, (64, 128), _)))));
    ctx.set_tensor_cores(true);
    assert_eq!(coop::pick_config_conv_batched(128, 400, 1), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 400, 16), CoopConfig::C64X64);
    for (seed, c) in
        [(311u64, (1, 64, 20, 20, 128, 1, sq(1, 1, 0))), (312, (1, 48, 19, 17, 50, 1, sq(1, 1, 0)))]
    {
        let d = cd(c);
        run_conv(&ctx, &d, false, DType::F16, Some(CoopConfig::C32X32), seed);
        let (gy, gw, gx) = zero_bwd(&ctx, &d);
        let tile = traced_tile(&ctx, || conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), None, gy.raw()).unwrap());
        assert_eq!(tile, (32, 32));
    }
}

#[test]
fn coop_conv_subpixel_stride2_input_grad() {
    let (ctx, _g) = coop!();
    let s2 = |ph, pw| win((3, 3), (2, 2), (ph, pw), (1, 1));
    let rows = [
        [2, 16, 16, 16, 32, 1, 1, 1],
        [2, 16, 20, 20, 32, 1, 1, 1],
        [2, 32, 16, 16, 64, 1, 1, 1],
        [1, 64, 20, 20, 64, 1, 1, 1],
        [2, 16, 15, 16, 32, 1, 1, 1],
        [2, 8, 13, 17, 16, 1, 1, 1],
        [1, 16, 16, 17, 24, 1, 1, 1],
        [2, 4, 1, 1, 8, 1, 1, 1],
        [2, 4, 2, 2, 8, 1, 1, 1],
        [2, 4, 3, 3, 8, 1, 0, 0],
        [2, 16, 16, 16, 16, 1, 0, 0],
        [2, 16, 15, 17, 16, 1, 0, 0],
        [2, 16, 16, 16, 16, 1, 2, 2],
        [2, 12, 13, 15, 16, 1, 2, 2],
        [1, 8, 12, 12, 12, 1, 3, 3],
        [2, 16, 15, 16, 24, 1, 0, 1],
        [2, 12, 16, 13, 20, 1, 2, 1],
        [2, 16, 16, 20, 32, 2, 1, 1],
        [2, 24, 15, 13, 36, 4, 0, 1],
        [1, 256, 8, 8, 256, 1, 1, 1],
        [1, 32, 80, 80, 64, 1, 1, 1],
        [1, 32, 64, 128, 64, 1, 1, 1],
    ];
    let cases: Vec<_> =
        rows.into_iter().map(|[n, ci, h, w, co, g, ph, pw]| (n, ci, h, w, co, g, s2(ph, pw))).collect();
    run_cases(&ctx, &cases, 400);
    ctx.set_tensor_cores(true);
    let d = cd((2, 16, 20, 20, 32, 1, s2(1, 1)));
    let (gg, gw, dx) = zero_bwd(&ctx, &d);
    let ns =
        trace_names(&ctx, || conv::conv2d_backward_input(&ctx, &d, gg.raw(), gw.raw(), dx.raw()).unwrap());
    assert!(ns == ["conv2d_subpixel_pack", "coop_gemm"] && ctx.kernels_without_registry().is_empty());
}

#[test]
fn coop_conv_pointwise_split_k_weight_grad() {
    let (ctx, _g) = coop!();
    let p1 = sq(1, 1, 0);
    let rows = [
        [1, 32, 16, 16, 32, 1],
        [1, 64, 40, 40, 64, 1],
        [4, 16, 20, 20, 16, 1],
        [4, 48, 20, 20, 16, 1],
        [4, 16, 20, 20, 32, 1],
        [4, 32, 20, 20, 32, 1],
        [4, 32, 20, 20, 64, 1],
        [4, 64, 20, 20, 32, 1],
        [4, 96, 20, 20, 32, 1],
        [4, 48, 40, 40, 64, 1],
        [4, 64, 16, 16, 128, 1],
        [4, 96, 16, 16, 128, 1],
        [4, 128, 20, 20, 128, 1],
        [2, 256, 8, 8, 256, 1],
        [5, 64, 16, 16, 128, 1],
        [4, 32, 32, 32, 64, 2],
        [3, 24, 13, 11, 40, 4],
        [4, 5, 16, 16, 7, 1],
    ];
    let mut cases: Vec<_> = rows.into_iter().map(|[n, ci, h, w, co, g]| (n, ci, h, w, co, g, p1)).collect();
    cases.extend([(3, 64, 16, 16, 64, 1, sq(3, 1, 1)), (4, 3, 32, 32, 32, 1, sq(3, 2, 1))]);
    run_cases(&ctx, &cases, 500);
    let r0 = conv_grads(&ctx, &cd((2, 96, 16, 16, 128, 1, p1)), 540, false)[0];
    let r1 = conv_grads(&ctx, &cd((2, 128, 16, 16, 128, 1, p1)), 541, false)[0];
    let r2 = conv_grads(&ctx, &cd((4, 3, 64, 64, 32, 1, sq(3, 2, 1))), 542, true)[0];
    assert!(matches!(r0, Some((true, (64, 64), _))) && matches!(r1, Some((true, (64, 128), _))));
    assert!(matches!(r2, Some((true, (32, 32), s)) if s >= 4));
    let d = cd((4, 48, 40, 40, 64, 1, p1));
    let rs = conv_grads(&ctx, &d, 550, true);
    assert!(rs[..2].iter().all(|r| matches!(r, Some((true, (64, 64), s)) if *s >= 16)));
    assert!(rs[2..].iter().all(|r| matches!(r, Some((false, _, s)) if *s >= 16)));
    ctx.set_tensor_cores(true);
    let ((gg, _, gx), dw) = (zero_bwd(&ctx, &d), empty(&ctx, 64 * 48, DType::F32));
    let run = || conv::conv2d_backward_weight_as(&ctx, &d, gx.raw(), gg.raw(), dw.raw(), DType::F32).unwrap();
    assert!(
        trace_names(&ctx, run) == ["coop_gemm", "conv2d_wgrad_reduce"]
            && ctx.kernels_without_registry().is_empty()
    );
}

#[test]
fn wgrad_reduce_flat_subgroup_and_portable_match_cpu() {
    let ((ctx, _g), mut rng) = (coop!(), Rng::new(711));
    let cases = [
        (2051, 5, true),
        (4099, 7, true),
        (2051, 3, true),
        (1, 2, false),
        (7, 5, false),
        (8, 31, false),
        (19, 32, false),
        (64, 33, false),
        (513, 67, false),
    ];
    for (wn4, splits, flat) in cases {
        let (wn, p) = (wn4 * 4, rng.vec(splits * wn4 * 4, -2.0, 2.0));
        let want: Vec<f32> =
            (0..wn).map(|c| (0..splits).map(|s| p[s * wn + c] as f64).sum::<f64>() as f32).collect();
        let tmp = upload_pod(&ctx, &p);
        for out in [DType::F32, DType::F16] {
            let want_out = if out == DType::F16 { f16_round(&want) } else { want.clone() };
            let (atol, rtol) = if out == DType::F16 { (1e-2, 2e-3) } else { (1e-4, 1e-5) };
            for &fb in if flat { &[false][..] } else { &[false, true][..] } {
                let (_fg, gw) = (sg_guard(fb), empty(&ctx, wn, out));
                ctx.trace_begin();
                conv::finish_wgrad(&ctx, tmp.raw(), splits, wn, gw.raw(), out).unwrap();
                let ops = ctx.trace_end();
                assert_eq!((ops.len(), ops[0].name), (1, "conv2d_wgrad_reduce"));
                assert!(ops[0].spec.contains(if flat { "FLAT=1" } else { "FLAT=0" }));
                assert!(flat || ops[0].spec.contains("subgroups") == crate::kernels::use_subgroups(&ctx));
                close(&gw.to_vec().unwrap(), &want_out, atol, rtol);
            }
        }
    }
}

#[test]
fn coop_conv_backward_large_scale_stays_finite() {
    let (ctx, _g) = coop!();
    ctx.set_tensor_cores(true);
    let d_sp = cd((1, 32, 80, 80, 64, 1, sq(3, 2, 1)));
    let gg = upload_tensor(&ctx, &vec![60000f32; 64 * 1600], DType::F16);
    let gw = upload_tensor(&ctx, &vec![0.001f32; 64 * 32 * 9], DType::F16);
    let dx = zeros(&ctx, 32 * 6400, DType::F16);
    let tile =
        traced_tile(&ctx, || conv::conv2d_backward_input(&ctx, &d_sp, gg.raw(), gw.raw(), dx.raw()).unwrap());
    assert!(tile == (64, 128) && dx.to_vec().unwrap().iter().all(|v| v.is_finite()));
    for (c, expect) in [
        ((16, 64, 40, 40, 128, 1, sq(1, 1, 0)), 16.0 * 1600.0 * 3.6e9),
        ((16, 3, 64, 64, 32, 1, sq(3, 2, 1)), 16.0 * 1024.0 * 3.6e9),
    ] {
        check_wgrad_scale(&ctx, &cd(c), expect, 1e-2);
    }
}

#[test]
fn coop_conv_pointwise_dx_uses_trans_a_directly() {
    let (ctx, _g) = coop!();
    let p1 = sq(1, 1, 0);
    let rows = [
        [1, 64, 20, 20, 64, 1],
        [2, 128, 80, 80, 64, 1],
        [2, 12, 15, 13, 24, 1],
        [2, 5, 11, 13, 7, 1],
        [3, 15, 9, 11, 21, 3],
        [2, 32, 16, 16, 48, 4],
    ];
    let cases: Vec<_> = rows.into_iter().map(|[n, ci, h, w, co, g]| (n, ci, h, w, co, g, p1)).collect();
    run_cases(&ctx, &cases, 600);
    ctx.set_tensor_cores(true);
    let d = cd((2, 64, 20, 20, 128, 2, p1));
    let (gg, gw, dx) = zero_bwd(&ctx, &d);
    let f = || conv::conv2d_backward_input(&ctx, &d, gg.raw(), gw.raw(), dx.raw()).unwrap();
    assert_trace_spec(&ctx, f, &["coop_gemm"], 0, "TRANS_A=1");
}

#[test]
fn stride1_dx_split_k_and_direct_f16_wgrad() {
    let (ctx, _g) = coop!();
    let s1 = sq(3, 1, 1);
    let d_split = cd((1, 64, 20, 20, 128, 1, s1));
    conv_grads(&ctx, &d_split, 650, true);
    conv_grads(&ctx, &cd((1, 35, 13, 11, 96, 1, s1)), 651, true);
    let (gg, gw, dx) = zero_bwd(&ctx, &d_split);
    for (tc, expect, idx) in [
        (true, &["coop_gemm", "conv_split_finish"][..], 0),
        (false, &["permute", "gemm", "conv_split_finish"][..], 1),
    ] {
        ctx.set_tensor_cores(tc);
        let f = || conv::conv2d_backward_input(&ctx, &d_split, gg.raw(), gw.raw(), dx.raw()).unwrap();
        assert_trace_spec(&ctx, f, expect, idx, "SPLIT=1");
    }
    let (d32, mut rng) = (Conv2dDesc { dtype: DType::F32, ..d_split }, Rng::new(652));
    let mut dv = |n| rng.vec(n, -1.0, 1.0).into_iter().map(|v| (v * 2.49).round()).collect::<Vec<_>>();
    let (x32, w32, g32) = (dv(64 * 400), dv(128 * 64 * 9), dv(128 * 400));
    let want_x = cpu_conv_grads(&d32, &x32, &w32, &g32).0;
    let (gg32, gw32) = (upload_tensor(&ctx, &g32, DType::F32), upload_tensor(&ctx, &w32, DType::F32));
    let dx32 = empty(&ctx, want_x.len(), DType::F32);
    let run32 = || conv::conv2d_backward_input(&ctx, &d32, gg32.raw(), gw32.raw(), dx32.raw()).unwrap();
    assert_eq!(trace_names(&ctx, run32), ["permute", "gemm", "conv_split_finish"]);
    assert_within(&dx32.to_vec().unwrap(), &want_x, &vec![1e-3f64; want_x.len()], "f32 dX split-K");
    ctx.set_tensor_cores(true);
    let d_w1 = cd((2, 16, 4, 4, 32, 1, s1));
    conv_grads(&ctx, &d_w1, 653, false);
    ctx.set_tensor_cores(true);
    let (gg1, dw1, gx1) = zero_bwd(&ctx, &d_w1);
    let f =
        || conv::conv2d_backward_weight_as(&ctx, &d_w1, gx1.raw(), gg1.raw(), dw1.raw(), DType::F16).unwrap();
    assert_trace_spec(&ctx, f, &["coop_gemm"], 0, "OUT_F16=1");
}

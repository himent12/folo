//! conv2d (implicit GEMM, pointwise GEMM and depthwise paths, f32 and f16) against a direct CPU loop.

use super::coop_conv::cpu_conv_grads;
use super::{
    ConvSpec, Rng, close, conv_desc, draw, empty, f16_round, gpu, private_gpu, sq, tensor, traced_splits,
    upload_tensor, win, zeros,
};
use crate::kernels::conv::{self, Conv2dDesc, ConvPlan, split};
use crate::kernels::gemm::{self, TileConfig};
use crate::{DType, GpuContext as Ctx, UnaryOp};

/// Independent f64-accumulated CPU conv2d forward reference (when `abs` is true, sums `|x·w|`).
pub(crate) fn cpu_conv(d: &Conv2dDesc, x: &[f32], w: &[f32], bias: Option<&[f32]>, abs: bool) -> Vec<f32> {
    let ((oh, ow), (kh, kw), (sh, sw)) = (d.output().unwrap(), d.win.kernel, d.win.stride);
    let ((ph, pw), (dh, dw), cg, cog) =
        (d.win.padding, d.win.dilation, d.c_in / d.groups, d.c_out / d.groups);
    let mut y = vec![0f32; d.n * d.c_out * oh * ow];
    for n in 0..d.n {
        for co in 0..d.c_out {
            let g0 = (co / cog) * cg;
            for p in 0..oh * ow {
                let (oy, ox, mut s) = (p / ow, p % ow, 0f64);
                for k in 0..kh * kw {
                    let (ky, kx) = (k / kw, k % kw);
                    let iy = (oy * sh + ky * dh) as isize - ph as isize;
                    let ix = (ox * sw + kx * dw) as isize - pw as isize;
                    if (0..d.h as isize).contains(&iy) && (0..d.w as isize).contains(&ix) {
                        for ci in 0..cg {
                            let xi = ((n * d.c_in + g0 + ci) * d.h + iy as usize) * d.w + ix as usize;
                            let prod = x[xi] as f64 * w[((co * cg + ci) * kh + ky) * kw + kx] as f64;
                            s += if abs { prod.abs() } else { prod };
                        }
                    }
                }
                let i = (n * d.c_out + co) * oh * ow + p;
                y[i] = if abs { s as f32 } else { d.act.apply(s as f32 + bias.map_or(0.0, |b| b[co])) };
            }
        }
    }
    y
}

fn dc(c: ConvSpec) -> Conv2dDesc {
    conv_desc(c, UnaryOp::Identity, DType::F32)
}

fn conv_tol(d: &Conv2dDesc) -> (f32, f32) {
    let k = (d.c_in / d.groups * d.win.kernel.0 * d.win.kernel.1) as f32;
    if d.dtype == DType::F16 { (3e-3, 2e-3) } else { (2e-5 * k.sqrt(), 1e-5) }
}

fn run(d: &Conv2dDesc, bias: bool, cfg: Option<TileConfig>, seed: u64) {
    run_plan(&gpu!(), d, bias, ConvPlan { tiles: cfg, splits: None }, seed, false);
}

fn run_plan(ctx: &Ctx, d: &Conv2dDesc, bias: bool, plan: ConvPlan, seed: u64, trace: bool) -> usize {
    if d.dtype == DType::F16 && !ctx.caps().shader_f16 {
        return 0;
    }
    let (mut rng, (kh, kw)) = (Rng::new(seed), d.win.kernel);
    let x = draw(&mut rng, d.n * d.c_in * d.h * d.w, 1.0, d.dtype);
    let w = draw(&mut rng, d.c_out * (d.c_in / d.groups) * kh * kw, 1.0, d.dtype);
    let b = draw(&mut rng, d.c_out, 1.0, d.dtype);
    let want = cpu_conv(d, &x, &w, bias.then_some(b.as_slice()), false);
    let up = |v: &[f32]| upload_tensor(ctx, v, d.dtype);
    let (gx, gw, gb, gy) = (up(&x), up(&w), up(&b), empty(ctx, want.len(), d.dtype));
    let bp = bias.then(|| gb.raw());
    let enc = || conv::conv2d_with_plan(ctx, d, gx.raw(), gw.raw(), bp, gy.raw(), plan).unwrap();
    let splits = if trace {
        traced_splits(ctx, enc)
    } else {
        enc();
        0
    };
    let (atol, rtol) = conv_tol(d);
    close(&gy.to_vec().unwrap(), &want, atol, rtol);
    if trace {
        assert_eq!(splits, planned_splits(ctx, d, plan));
    }
    splits
}

fn planned_splits(ctx: &Ctx, d: &Conv2dDesc, plan: ConvPlan) -> usize {
    if d.is_depthwise() || d.is_pointwise() {
        return 1;
    }
    let (oh, ow) = d.output().unwrap();
    let g = d.gemm_view(oh, ow, false);
    let cfg = plan.tiles.unwrap_or_else(|| gemm::pick_config_conv(ctx, &g));
    let tiles = g.m.div_ceil(cfg.bm as usize) * g.n.div_ceil(cfg.bn as usize);
    split::plan(cfg.bk as usize, g.k, tiles, d.n * d.groups, d.n * d.c_out * oh * ow, plan.splits).0
}

type SliceOpt = (Option<TileConfig>, u64, Option<usize>);
fn run_slice(ctx: &Ctx, d: &Conv2dDesc, (c_all, c0, nan): (usize, usize, bool), (cfg, seed, exp): SliceOpt) {
    let (hw, (kh, kw), mut rng) = (d.h * d.w, d.win.kernel, Rng::new(seed));
    let mut full = draw(&mut rng, d.n * c_all * hw, 1.0, d.dtype);
    let wt = draw(&mut rng, d.c_out * d.c_in * kh * kw, 1.0, d.dtype);
    let b = draw(&mut rng, d.c_out, 1.0, d.dtype);
    let slice: Vec<f32> = (0..d.n)
        .flat_map(|i| full[(i * c_all + c0) * hw..(i * c_all + c0 + d.c_in) * hw].iter().copied())
        .collect();
    if nan {
        (0..d.n).for_each(|i| full[(i * c_all + c0 + d.c_in) * hw..(i + 1) * c_all * hw].fill(f32::NAN));
    }
    let want = cpu_conv(d, &slice, &wt, Some(&b), false);
    let up = |v: &[f32]| upload_tensor(ctx, v, d.dtype);
    let (gx, gw, gb, gy) = (up(&full), up(&wt), up(&b), empty(ctx, want.len(), d.dtype));
    let at = conv::ConvInput { offset: c0 * hw, n_stride: c_all * hw };
    let enc = || conv::conv2d_input(ctx, d, (gx.raw(), at), gw.raw(), Some(gb.raw()), gy.raw(), cfg).unwrap();
    if let Some(exp) = exp {
        assert_eq!(traced_splits(ctx, enc), exp);
    } else {
        enc();
    }
    let (got, (atol, rtol)) = (gy.to_vec().unwrap(), conv_tol(d));
    assert!(got.iter().all(|v| v.is_finite()));
    close(&got, &want, atol, rtol);
}

#[test]
fn spatial_tiles_use_32_rows_and_match_the_ordinary_kernel() {
    let ctx = private_gpu!();
    ctx.set_tensor_cores(false);
    let mut rng = Rng::new(893713);
    for &dtype in super::f16_dtypes(&ctx) {
        for (ci, co, h, w, act) in [(16, 16, 12, 12, UnaryOp::Silu), (64, 64, 10, 16, UnaryOp::Identity)] {
            let d = conv_desc((1, ci, h, w, co, 1, sq(3, 1, 1)), act, dtype);
            let base = gemm::pick_config_conv(&ctx, &d.gemm_view(h, w, true));
            let x = draw(&mut rng, ci * h * w, 0.2, dtype);
            let weights = draw(&mut rng, co * ci * 9, 0.2, dtype);
            let bias = draw(&mut rng, co, 0.1, dtype);
            let data = |v: &[f32]| upload_tensor(&ctx, v, dtype);
            let (gx, gw, gb) = (data(&x), data(&weights), data(&bias));
            let poison = vec![f32::NAN; co * h * w];
            let run = |p| {
                // Every store must overwrite its own sentinel, including the tail.
                let y = data(&poison);
                let tile = super::traced_gemm_tile(&ctx, "gemm", || {
                    conv::conv2d_with_plan(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), y.raw(), p).unwrap();
                });
                let values = y.to_vec().unwrap();
                assert!(values.iter().all(|v| v.is_finite()));
                (tile, values)
            };
            let (old, reference) = run(ConvPlan::default());
            assert_eq!(old, (base.bm, base.bn, base.bk));
            let _ng = folo_core::no_grad();
            let (tile, actual) = run(ConvPlan::default());
            let narrow = ctx.summary().vendor == 0x10de
                && ctx.summary().backend == "Vulkan"
                && base == TileConfig::SMALL;
            assert_eq!(tile, if narrow { (32, base.bn, base.bk) } else { old });
            let (atol, rtol) = conv_tol(&d);
            let want = cpu_conv(&d, &x, &weights, Some(&bias), false);
            close(&actual, &want, atol, rtol);
            assert!(actual.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits()));
            // Exercise both tails on adapters that keep the ordinary plan.
            let half = TileConfig::COMPACT_32X64;
            if !narrow && ctx.caps().max_workgroup_storage >= half.workgroup_bytes() {
                let (explicit, values) = run(ConvPlan { tiles: Some(half), splits: None });
                assert_eq!(explicit, (half.bm, half.bn, half.bk));
                close(&values, &want, atol, rtol);
            }
            let manual = ConvPlan { tiles: Some(base), splits: None };
            assert_eq!(run(manual).0, old);
            let fixed = ConvPlan { tiles: None, splits: Some(1) };
            assert_eq!(run(fixed).0, old);
        }
    }
}

#[test]
fn conv_implicit_gemm() {
    let (dil, rect) = (win((3, 3), (1, 1), (2, 2), (2, 2)), win((1, 3), (2, 1), (0, 1), (1, 1)));
    let cases = [
        ((2, 5, 9, 9, 7, 1, sq(3, 1, 1)), UnaryOp::Silu, true),
        ((2, 8, 10, 11, 16, 1, sq(3, 2, 1)), UnaryOp::Identity, true),
        ((1, 4, 12, 9, 6, 1, dil), UnaryOp::Identity, false),
        ((2, 3, 7, 8, 5, 1, rect), UnaryOp::Identity, true),
        ((2, 6, 9, 9, 4, 1, sq(1, 2, 0)), UnaryOp::Identity, true),
        ((1, 3, 17, 17, 8, 1, sq(7, 2, 3)), UnaryOp::Identity, true),
    ];
    for (i, &(c, act, bias)) in cases.iter().enumerate() {
        run(&Conv2dDesc { act, ..dc(c) }, bias, None, 1 + i as u64);
    }
}

#[test]
fn conv_tap_mask_windows() {
    let (k4x8, k4x8_s2) = (win((4, 8), (1, 1), (1, 3), (1, 1)), win((4, 8), (2, 2), (2, 4), (1, 1)));
    let cases = [
        ((2, 3, 9, 13, 6, 1, k4x8), 80),
        ((1, 4, 11, 12, 8, 1, k4x8_s2), 81),
        ((2, 4, 11, 11, 6, 1, sq(5, 1, 2)), 82),
        ((1, 5, 12, 10, 8, 1, sq(5, 2, 2)), 83),
    ];
    for (c, seed) in cases {
        let d = dc(c);
        run(&d, true, None, seed);
        run(&Conv2dDesc { dtype: DType::F16, ..d }, true, Some(TileConfig::MEDIUM), seed + 10);
    }
}

#[test]
fn conv_ragged_k_slice_before_nan() {
    let ctx = gpu!();
    for (dt, cfg, seed) in [(DType::F32, None, 84), (DType::F16, Some(TileConfig::MEDIUM), 85)] {
        if dt == DType::F32 || ctx.caps().shader_f16 {
            let d = conv_desc((2, 5, 7, 9, 24, 1, sq(3, 1, 1)), UnaryOp::Identity, dt);
            run_slice(&ctx, &d, (12, 3, true), (cfg, seed, None));
        }
    }
}

#[test]
fn conv_both_tile_configs() {
    let cases = [
        (conv_desc((2, 16, 12, 12, 20, 1, sq(3, 1, 1)), UnaryOp::Relu, DType::F32), true, 7),
        (dc((1, 8, 16, 16, 128, 1, sq(3, 1, 1))), false, 8),
        (dc((2, 12, 6, 6, 9, 1, sq(1, 1, 0))), true, 9),
        (dc((2, 3, 18, 18, 16, 1, sq(3, 2, 1))), true, 10),
        (dc((2, 16, 14, 14, 32, 1, sq(3, 2, 1))), true, 11),
    ];
    let cfgs = [
        TileConfig::SMALL,
        TileConfig::MEDIUM,
        TileConfig::LARGE,
        TileConfig::TALL_16K,
        TileConfig::SMALL_8X8,
        TileConfig::ROWS32,
        TileConfig::HALF,
        TileConfig::ROWS16,
        TileConfig::DEEP,
    ];
    for cfg in cfgs {
        cases.iter().for_each(|(d, bias, seed)| run(d, *bias, Some(cfg), *seed));
    }
}

/// Tiles whose sides are no powers of two, so that three, five, seven or nine threads share the columns of a `vec4`.
/// Every device has the memory for the first three.
#[test]
fn conv_uneven_tile_configs() {
    let ctx = gpu!();
    let tiles =
        [(24, 16, 12, 4, 4), (40, 16, 20, 4, 8), (28, 16, 28, 4, 4), (72, 16, 36, 8, 4), (60, 48, 20, 12, 4)]
            .map(|(bm, bn, bk, tm, tn)| TileConfig { bm, bn, bk, tm, tn });
    let fit = |limit| tiles.into_iter().filter(move |t| t.workgroup_bytes() <= limit);
    assert!(fit(16_384).eq(tiles[..3].iter().copied()));
    let cases = [
        dc((1, 3, 5, 5, 24, 1, sq(2, 1, 0))),
        conv_desc((2, 16, 12, 12, 20, 1, sq(3, 1, 1)), UnaryOp::Relu, DType::F32),
        dc((2, 3, 18, 18, 75, 1, sq(3, 2, 1))),
        dc((1, 5, 12, 10, 8, 1, sq(7, 2, 3))),
        dc((2, 12, 6, 6, 9, 1, sq(1, 1, 0))),
    ];
    for cfg in fit(ctx.caps().max_workgroup_storage) {
        for (d, seed) in cases.iter().zip(90..) {
            run(d, true, Some(cfg), seed);
            run(&Conv2dDesc { dtype: DType::F16, ..*d }, false, Some(cfg), seed);
        }
    }
}

#[test]
fn conv_split_k() {
    let ctx = private_gpu!();
    let plan = |tiles, splits| ConvPlan { tiles, splits: Some(splits) };
    let rt = |d: &Conv2dDesc, bias, p, seed| run_plan(&ctx, d, bias, p, seed, true);
    let (s1, s2) = (sq(3, 1, 1), sq(3, 2, 1));
    let d0 = conv_desc((2, 5, 13, 13, 7, 1, s2), UnaryOp::Silu, DType::F32);
    let (d1, d2) = (dc((2, 8, 9, 9, 12, 2, s1)), dc((3, 32, 8, 8, 40, 1, s1)));
    let (d3, d5) =
        (dc((1, 24, 10, 10, 16, 1, s2)), conv_desc((2, 16, 7, 7, 24, 1, s1), UnaryOp::Silu, DType::F16));
    for (i, (sp, chunks)) in [(2, [2; 6]), (3, [3; 6]), (8, [3, 3, 6, 7, 7, 5])].into_iter().enumerate() {
        let s = 30 + i as u64 * 10;
        let got = [
            rt(&d0, true, plan(None, sp), s),
            rt(&d1, true, plan(None, sp), s + 1),
            rt(&d2, false, plan(None, sp), s + 2),
            rt(&d3, true, plan(Some(TileConfig::LARGE), sp), s + 3),
            rt(&d3, true, plan(Some(TileConfig::ROWS16), sp), s + 3),
            rt(&d5, true, plan(Some(TileConfig::MEDIUM), sp), s + 4),
        ];
        assert!(got.iter().zip(&chunks).all(|(&g, &c)| g == c || g == 0), "splits={sp}: {got:?}");
    }
    for (i, cfg) in [TileConfig::LARGE, TileConfig::SMALL].into_iter().enumerate() {
        assert_eq!(rt(&dc((1, 64, 6, 6, 24, 1, s1)), true, plan(Some(cfg), 8), 60 + i as u64), 8);
    }
    assert_eq!(rt(&dc((2, 1, 9, 9, 4, 1, sq(1, 2, 0))), true, plan(None, 4), 70), 1);
    let ds = conv_desc((1, 64, 20, 20, 64, 1, s1), UnaryOp::Silu, DType::F32);
    assert_eq!(rt(&ds, true, ConvPlan::default(), 71), 4);
    run_slice(&ctx, &Conv2dDesc { n: 2, ..ds }, (96, 16, false), (None, 72, Some(4)));
}

#[test]
fn conv_groups_and_pointwise() {
    let p1 = sq(1, 1, 0);
    let cases = [
        ((2, 6, 7, 7, 4, 2, sq(3, 1, 1)), true),
        ((1, 8, 5, 6, 12, 4, sq(3, 2, 0)), false),
        ((2, 16, 7, 7, 24, 1, p1), true),
        ((2, 16, 8, 8, 24, 1, p1), true),
        ((2, 16, 8, 8, 24, 2, p1), true),
    ];
    cases.iter().enumerate().for_each(|(i, &(c, bias))| run(&dc(c), bias, None, 10 + i as u64));
}

#[test]
fn conv_depthwise() {
    let dil = win((3, 3), (1, 1), (2, 2), (2, 2));
    let (k3x5, k5x3) = (win((3, 5), (1, 1), (1, 2), (1, 1)), win((5, 3), (1, 1), (2, 1), (1, 1)));
    let cases = [
        ((2, 8, 9, 10, 8, 8, sq(3, 1, 1)), true, UnaryOp::Hardswish, false),
        ((2, 8, 9, 10, 16, 8, sq(3, 2, 1)), true, UnaryOp::Identity, false),
        ((1, 4, 11, 11, 4, 4, sq(5, 1, 2)), false, UnaryOp::Identity, false),
        ((1, 3, 8, 8, 3, 3, dil), true, UnaryOp::Identity, false),
        ((2, 7, 17, 36, 7, 7, sq(3, 1, 1)), true, UnaryOp::Silu, true),
        ((2, 5, 17, 33, 5, 5, sq(3, 1, 1)), true, UnaryOp::Relu, true),
        ((2, 4, 20, 32, 8, 4, sq(5, 1, 2)), true, UnaryOp::Silu, true),
        ((2, 3, 18, 35, 3, 3, sq(7, 1, 3)), false, UnaryOp::Identity, true),
        ((2, 6, 32, 64, 6, 6, sq(7, 1, 3)), true, UnaryOp::Silu, true),
        ((1, 4, 9, 8, 4, 4, sq(2, 1, 0)), true, UnaryOp::Hardswish, true),
        ((2, 5, 19, 36, 5, 5, k3x5), true, UnaryOp::Silu, true),
        ((1, 4, 17, 33, 4, 4, k5x3), false, UnaryOp::Identity, true),
        ((2, 4, 3, 3, 4, 4, sq(3, 1, 1)), true, UnaryOp::Silu, true),
        ((2, 4, 16, 16, 4, 4, sq(3, 2, 1)), true, UnaryOp::Silu, true),
        ((1, 3, 11, 12, 3, 3, sq(9, 1, 4)), false, UnaryOp::Identity, true),
    ];
    for (i, &(c, bias, act, also_f16)) in cases.iter().enumerate() {
        let d = conv_desc(c, act, DType::F32);
        run(&d, bias, None, 15 + i as u64);
        if also_f16 {
            run(&Conv2dDesc { dtype: DType::F16, ..d }, bias, None, 130 + i as u64);
        }
    }
    let ctx = gpu!();
    for (h, w) in [(4usize, 4usize), (4, 5)] {
        let (d, x) = (dc((1, 2, h, w, 2, 2, sq(3, 1, 1))), vec![1.0f32; 2 * h * w]);
        let gx = upload_tensor(&ctx, &x, DType::F32);
        assert!(d.is_depthwise());
        for tap in [1usize, 3] {
            let mut wt = vec![0.0f32; 18];
            (wt[tap], wt[9 + tap]) = (f32::INFINITY, f32::INFINITY);
            let want = cpu_conv(&d, &x, &wt, None, false);
            let (gw, gy) = (upload_tensor(&ctx, &wt, DType::F32), empty(&ctx, want.len(), DType::F32));
            conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), None, gy.raw()).unwrap();
            close(&gy.to_vec().unwrap(), &want, 0.0, 0.0);
        }
    }
}

#[test]
fn conv_f16() {
    let cases = [
        ((2, 8, 10, 10, 16, 1, sq(3, 1, 1)), true),
        ((1, 5, 9, 9, 7, 1, sq(3, 2, 1)), false),
        ((2, 16, 8, 8, 24, 1, sq(1, 1, 0)), true),
        ((2, 8, 9, 9, 8, 8, sq(3, 1, 1)), true),
        ((2, 8, 13, 11, 8, 8, sq(3, 2, 1)), false),
        ((1, 6, 7, 18, 12, 6, sq(5, 1, 2)), true),
    ];
    cases.iter().for_each(|&(c, bias)| run(&conv_desc(c, UnaryOp::Silu, DType::F16), bias, None, 19));
}

#[test]
fn conv_tensor_api() {
    let (ctx, mut rng) = (gpu!(), Rng::new(20));
    let (x, w, b) = (rng.vec(2 * 4 * 36, -1.0, 1.0), rng.vec(8 * 4 * 9, -1.0, 1.0), rng.vec(8, -1.0, 1.0));
    let (gx, gw) = (tensor(&ctx, &x, &[2, 4, 6, 6]), tensor(&ctx, &w, &[8, 4, 3, 3]));
    let gb = tensor(&ctx, &b, &[8]);
    let y = gx.conv2d(&gw, Some(&gb), (2, 2), (1, 1), (1, 1), 1, UnaryOp::Silu).unwrap();
    assert_eq!(y.shape(), &[2, 8, 3, 3]);
    let d = conv_desc((2, 4, 6, 6, 8, 1, sq(3, 2, 1)), UnaryOp::Silu, DType::F32);
    close(&y.to_vec().unwrap(), &cpu_conv(&d, &x, &w, Some(&b), false), 1e-4, 1e-5);
    assert!(gx.conv2d(&gw, None, (1, 1), (0, 0), (1, 1), 2, UnaryOp::Identity).is_err());
}

#[test]
fn conv_rejects_bad_configs() {
    let ctx = gpu!();
    let (b, bad) = (zeros(&ctx, 4096, DType::F32), TileConfig { bm: 36, bn: 144, bk: 16, tm: 8, tn: 4 });
    let d1 = dc((1, 4, 8, 8, 8, 1, sq(3, 1, 1)));
    let d2 = dc((1, 1 << 20, 1 << 20, 1 << 20, 8, 1, sq(3, 1, 1)));
    assert!(conv::conv2d_with_config(&ctx, &d1, b.raw(), b.raw(), None, b.raw(), Some(bad)).is_err());
    assert!(conv::conv2d(&ctx, &d2, b.raw(), b.raw(), None, b.raw()).is_err());
}

/// Checks both gradients of `d` against the CPU reference and returns the weight gradient's tile.
fn check_grads(ctx: &Ctx, d: &Conv2dDesc, seed: u64) -> (u32, u32) {
    let ((oh, ow), (kh, kw), mut rng) = (d.output().unwrap(), d.win.kernel, Rng::new(seed));
    let f16 = d.dtype == DType::F16;
    let mut values = |n: usize| {
        let v = rng.vec(n, -1.0, 1.0);
        if f16 { f16_round(&v) } else { v }
    };
    let x = values(d.n * d.c_in * d.h * d.w);
    let w = values(d.c_out * (d.c_in / d.groups) * kh * kw);
    let g = values(d.n * d.c_out * oh * ow);
    let (want_x, want_w, _, _) = cpu_conv_grads(d, &x, &w, &g);
    let up = |v: &[f32]| upload_tensor(ctx, v, d.dtype);
    let (gx, gw, gg) = (up(&x), up(&w), up(&g));
    let (dx, dw) = (empty(ctx, x.len(), d.dtype), empty(ctx, w.len(), DType::F32));
    conv::conv2d_backward_input(ctx, d, gg.raw(), gw.raw(), dx.raw()).unwrap();
    conv::LAST_ROUTE.set(None);
    conv::conv2d_backward_weight_as(ctx, d, gx.raw(), gg.raw(), dw.raw(), DType::F32).unwrap();
    let rtol_x = if f16 { 1e-3 } else { 1e-5 };
    close(&dx.to_vec().unwrap(), &want_x, 2e-5 * ((d.c_out / d.groups * kh * kw) as f32).sqrt(), rtol_x);
    close(&dw.to_vec().unwrap(), &want_w, 2e-5 * ((d.n * oh * ow) as f32).sqrt(), 1e-5);
    conv::LAST_ROUTE.take().map_or((0, 0), |(_, tile, _)| tile)
}

/// One shape for every weight-gradient tile of the regular kernels, most with planes that leave tiles partly empty.
#[test]
fn conv_gradients_on_every_weight_gradient_tile() {
    let ctx = private_gpu!();
    ctx.set_tensor_cores(false);
    let (s1, s2, p1) = (sq(3, 1, 1), sq(3, 2, 1), sq(1, 1, 0));
    let cases = [
        ((2, 3, 21, 19, 16, 1, s2), (16, 32)),
        ((2, 3, 21, 19, 40, 1, s2), (32, 32)),
        ((2, 8, 11, 13, 16, 1, s1), (16, 64)),
        ((2, 16, 11, 13, 24, 1, s1), (32, 64)),
        ((2, 8, 11, 13, 40, 1, s1), (64, 64)),
        ((2, 16, 11, 13, 120, 1, s1), (64, 64)),
        ((2, 116, 6, 7, 260, 1, s1), (64, 128)),
        ((2, 48, 11, 13, 30, 1, p1), (32, 32)),
        ((2, 130, 11, 13, 70, 1, p1), (64, 64)),
        ((2, 130, 5, 5, 70, 1, p1), (64, 64)),
        ((2, 30, 5, 5, 130, 1, p1), (32, 64)),
        ((1, 100, 64, 65, 70, 1, p1), (32, 32)),
        ((1, 120, 64, 65, 70, 1, p1), (32, 64)),
        // Input gradients on `SMALL`, on `SMALL_8X8`, and on `SMALL_8X8` one phase at a time.
        ((8, 128, 20, 20, 64, 1, p1), (64, 64)),
        ((4, 256, 32, 33, 40, 1, p1), (64, 64)),
        ((4, 256, 64, 66, 16, 1, s2), (16, 64)),
    ];
    for (i, (c, want)) in cases.into_iter().enumerate() {
        for &dtype in super::f16_dtypes(&ctx) {
            let tile = check_grads(&ctx, &Conv2dDesc { dtype, ..dc(c) }, 800 + i as u64);
            if ctx.caps().max_workgroup_storage >= 32768 {
                assert_eq!(tile, want, "{c:?} {dtype:?}");
            }
        }
    }
}

/// `1×1` convolutions to and from more channels than 65,535 small tiles cover, with and without tensor cores. Every
/// output is one product, so rounding stays out of the comparison.
#[test]
fn conv_and_gradients_with_millions_of_channels() {
    let (ctx, mut rng) = (private_gpu!(), Rng::new(830));
    for channels in [2_100_000, 4_194_304] {
        for &dtype in super::f16_dtypes(&ctx) {
            let (many, one) = (draw(&mut rng, channels, 1.0, dtype), draw(&mut rng, 1, 1.0, dtype));
            let want: Vec<f32> = many.iter().map(|v| v * one[0]).collect();
            let (many, one) = (upload_tensor(&ctx, &many, dtype), upload_tensor(&ctx, &one, dtype));
            let (many, one, out) = (many.raw(), one.raw(), empty(&ctx, channels, dtype));
            let desc = |ci, co| Conv2dDesc { dtype, ..dc((1, ci, 1, 1, co, 1, sq(1, 1, 0))) };
            let (to, from) = (desc(1, channels), desc(channels, 1));
            for tensor_cores in [true, false] {
                let on = ctx.set_tensor_cores(tensor_cores);
                let check = |what: &str, result: crate::error::Result<()>| {
                    let what = format!("{what}, {channels} channels, {dtype:?}, tensor cores {on}");
                    result.unwrap_or_else(|e| panic!("{what}: {e}"));
                    let (atol, rtol) = if dtype == DType::F16 { (1e-4, 1e-3) } else { (1e-7, 1e-6) };
                    super::assert_close(&out.to_vec().unwrap(), &want, atol, rtol, &what);
                };
                check("forward", conv::conv2d(&ctx, &to, one, many, None, out.raw()).map(drop));
                check("dW, tall", conv::conv2d_backward_weight(&ctx, &to, one, many, out.raw()));
                check("dX", conv::conv2d_backward_input(&ctx, &from, one, many, out.raw()));
                check("dW, wide", conv::conv2d_backward_weight(&ctx, &from, many, one, out.raw()));
            }
        }
    }
}

/// Tensor cores compute four rows per channel of a stride-2 input gradient at once, here 4.4 million. Every output
/// is one product again: a `2×2` input meets the last four taps of its one kernel position.
#[test]
fn stride_2_input_gradient_with_a_million_channels() {
    let (ctx, mut rng, channels) = (private_gpu!(), Rng::new(831), 1_100_000);
    for &dtype in super::f16_dtypes(&ctx) {
        let d = Conv2dDesc { dtype, ..dc((1, channels, 2, 2, 1, 1, sq(3, 2, 1))) };
        let (w, g) = (draw(&mut rng, channels * 9, 1.0, dtype), draw(&mut rng, 1, 1.0, dtype));
        let want: Vec<f32> = w.chunks(9).flat_map(|w| [4, 5, 7, 8].map(|tap| w[tap] * g[0])).collect();
        let (w, g) = (upload_tensor(&ctx, &w, dtype), upload_tensor(&ctx, &g, dtype));
        let out = empty(&ctx, want.len(), dtype);
        for tensor_cores in [true, false] {
            let on = ctx.set_tensor_cores(tensor_cores) && dtype == DType::F16;
            ctx.trace_begin();
            conv::conv2d_backward_input(&ctx, &d, g.raw(), w.raw(), out.raw()).unwrap();
            let tall = ctx.trace_end().iter().any(|op| op.spec.split_whitespace().any(|p| p == "BM=128"));
            assert_eq!(tall, on, "{dtype:?}: one pass with 128-row tiles");
            let (atol, rtol) = if dtype == DType::F16 { (1e-4, 1e-3) } else { (1e-7, 1e-6) };
            super::assert_close(&out.to_vec().unwrap(), &want, atol, rtol, &format!("{dtype:?}, {on}"));
        }
    }
}

/// Windows with more taps than one mask holds, with gaps or uneven steps, and larger than the image.
#[test]
fn conv_gradients_of_unusual_windows() {
    let ctx = private_gpu!();
    let dilated = |s, p| win((3, 3), (s, s), (p, p), (2, 2));
    let cases = [
        (2, 6, 13, 12, 20, 1, sq(7, 1, 3)),
        (1, 5, 17, 18, 36, 1, sq(7, 2, 3)),
        (2, 40, 9, 10, 72, 1, sq(7, 1, 3)),
        (2, 12, 14, 13, 40, 1, dilated(1, 2)),
        (1, 20, 15, 16, 33, 1, dilated(2, 1)),
        (2, 16, 12, 9, 24, 2, win((1, 3), (2, 1), (0, 1), (1, 1))),
        (1, 9, 11, 20, 64, 1, win((5, 3), (1, 3), (2, 0), (1, 2))),
        (3, 8, 3, 2, 48, 1, sq(5, 1, 2)),
        (2, 8, 1, 7, 16, 1, sq(3, 1, 1)),
    ];
    for tensor_cores in [false, true] {
        if ctx.set_tensor_cores(tensor_cores) != tensor_cores {
            continue;
        }
        // Tensor cores only take part in F16.
        let dtypes = super::f16_dtypes(&ctx).iter().filter(|&&dt| !tensor_cores || dt == DType::F16);
        for (&dtype, (i, c)) in dtypes.flat_map(|dt| cases.into_iter().enumerate().map(move |c| (dt, c))) {
            check_grads(&ctx, &Conv2dDesc { dtype, ..dc(c) }, 900 + i as u64);
        }
    }
}

#[test]
fn conv_f32_backward_formulas() {
    let ctx = gpu!();
    let s2 = |ph, pw| win((3, 3), (2, 2), (ph, pw), (1, 1));
    let (s1, p1, k4x8) = (sq(3, 1, 1), sq(1, 1, 0), win((4, 8), (1, 1), (1, 3), (1, 1)));
    let cases = [
        (2, 16, 20, 20, 32, 1, s2(1, 1)),
        (2, 16, 15, 16, 32, 1, s2(1, 1)),
        (2, 12, 13, 17, 20, 1, s2(1, 1)),
        (2, 8, 12, 12, 16, 1, s2(0, 0)),
        (2, 8, 13, 15, 12, 1, s2(2, 1)),
        (2, 16, 16, 20, 24, 2, s2(1, 1)),
        (2, 16, 16, 16, 32, 1, s1),
        (2, 32, 13, 15, 32, 1, s1),
        (1, 8, 11, 12, 16, 1, sq(5, 1, 2)),
        (1, 4, 10, 11, 12, 1, k4x8),
        (1, 32, 16, 16, 32, 1, p1),
        (4, 32, 20, 20, 64, 1, p1),
        (4, 64, 20, 20, 32, 1, p1),
        (4, 48, 32, 32, 64, 1, p1),
        (4, 32, 24, 24, 64, 2, p1),
        (3, 5, 11, 13, 7, 1, p1),
    ];
    for (i, &c) in cases.iter().enumerate() {
        check_grads(&ctx, &dc(c), 700 + i as u64);
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

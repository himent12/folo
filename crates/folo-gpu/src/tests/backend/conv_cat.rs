//! Convs that read their input in place: a 1×1 conv over a channel concatenation (`conv2d_act_cat`, the parts
//! never copied into one tensor) and any non-depthwise conv on a channel slice (`narrow` along dim 1), against the
//! CPU backend.

use std::sync::Mutex;

use folo_core::backend::{Conv2dParams, UnaryOp, View};
use folo_core::{DType, Device, Error, Result, Storage, Tensor, no_grad};

use super::fixtures::{assert_close_t, dev, f16_dtypes, f16_round, randn};
use crate::DType as GpuDType;
use crate::backend::storage_buffer;
use crate::kernels::gemm::{BatchStrides, GemmBias, GemmDesc, TileConfig};
use crate::kernels::gemm_cat::{CAT_STORAGE_BUFFERS, CatPart, gemm_cat};
use crate::tests::gemm::cpu_gemm;
use crate::tests::{Rng, assert_close, gpu, on_dev, tensor, zeros};

/// One test traces at a time: [`crate::GpuContext::trace_begin`] restarts the shared context's trace.
static TRACE: Mutex<()> = Mutex::new(());

fn traced<R>(ts: &[&Tensor], f: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
    let ctx = crate::tests::ctx().expect("a GPU test");
    let bufs: Vec<wgpu::Buffer> = ts.iter().map(|t| storage_buffer(t)).collect();
    let _g = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops.iter().filter(|o| bufs.iter().any(|b| o.touches(b))).map(|o| o.name).collect())
}

fn one_cat_gemm(ops: &[&str]) -> bool {
    matches!(ops, ["gemm_cat" | "coop_gemm_cat"])
}
fn rounded(t: Tensor, dtype: DType) -> Tensor {
    if dtype == DType::F16 { f16_round(&t) } else { t }
}
fn with_views<R>(ts: &[&Tensor], acc: &[View<'_>], f: impl FnOnce(&[View<'_>]) -> R) -> R {
    match ts.split_first() {
        None => f(acc),
        Some((t, rest)) => t.with_view(|v| {
            let mut next = acc.to_vec();
            next.push(v);
            with_views(rest, &next, f)
        }),
    }
}
fn direct(xs: &[&Tensor], w: &Tensor, b: &Tensor, p: &Conv2dParams, act: Option<UnaryOp>) -> Result<Storage> {
    let be = folo_core::backend::backend(xs[0].device())?;
    let mut ts = xs.to_vec();
    ts.extend([w, b]);
    with_views(&ts, &[], |v| be.conv2d_act_cat(&v[..xs.len()], v[xs.len()], Some(v[xs.len() + 1]), p, act))
}
fn cpu_cat(xs: &[&Tensor], w: &Tensor, b: &Tensor, p: &Conv2dParams, act: Option<UnaryOp>) -> Tensor {
    let cpu = |t: &Tensor| on_dev(t.clone(), Device::Cpu).to_dtype(DType::F32).unwrap();
    let parts: Vec<Tensor> = xs.iter().map(|t| cpu(t)).collect();
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::conv2d_act_cat(&refs, &cpu(w), Some(&cpu(b)), p, act).unwrap()
}

#[test]
fn pointwise_conv_reads_a_concatenation_in_place() {
    let (dev, _g) = (dev!(), no_grad());
    let (act, p) = (Some(UnaryOp::Silu), Conv2dParams::default());
    for dtype in f16_dtypes(dev) {
        let (atol, rtol) = if dtype == DType::F16 { (1e-2, 1e-2) } else { (1e-4, 1e-4) };
        for (n, h, w) in [(1, 4, 5), (2, 4, 5), (2, 3, 5), (1, 20, 20)] {
            let to = |t: Tensor| on_dev(rounded(t, dtype), dev).to_dtype(dtype).unwrap();
            let (big, whole, other) =
                (to(randn(&[n, 12, h, w], 1)), to(randn(&[n, 3, h, w], 2)), to(randn(&[n, 8, h, w], 3)));
            let s =
                [big.narrow(1, 2, 5).unwrap(), big.narrow(1, 9, 3).unwrap(), other.narrow(1, 0, 4).unwrap()];
            for (i, parts) in [&[&s[0], &whole][..], &[&whole, &s[1], &s[0]], &[&s[0], &whole, &s[2], &s[1]]]
                .into_iter()
                .enumerate()
            {
                let c: usize = parts.iter().map(|t| t.dims()[1]).sum();
                let (wt, bias) = (to(randn(&[7, c, 1, 1], 10 + i as u64)), to(randn(&[7], 20 + i as u64)));
                let what = format!("{dtype:?} n{n} {h}x{w} case {i}");
                let cpu = cpu_cat(parts, &wt, &bias, &p, act);
                let (out, ops) = traced(parts, || direct(parts, &wt, &bias, &p, act));
                assert!(one_cat_gemm(&ops), "{what}: the hook encoded {ops:?}");
                let got = Tensor::from_storage(out.expect("read in place"), [n, 7, h, w]).unwrap();
                assert_close_t(
                    &got.to_dtype(DType::F32).unwrap(),
                    &cpu,
                    atol,
                    rtol,
                    &format!("{what} (hook)"),
                );
                let (gpu, ops) = traced(parts, || Tensor::conv2d_act_cat(parts, &wt, Some(&bias), &p, act));
                assert!(one_cat_gemm(&ops), "{what}: Tensor::conv2d_act_cat encoded {ops:?}");
                let gpu = gpu.unwrap();
                assert_eq!(gpu.device(), dev, "{what}");
                assert_close_t(&gpu.to_dtype(DType::F32).unwrap(), &cpu, atol, rtol, &what);
            }
        }
    }
}

#[test]
fn concatenations_it_cannot_read_in_place_fall_back() {
    let (dev, _g) = (dev!(), no_grad());
    let (a, b, e) = (
        on_dev(randn(&[2, 4, 6, 6], 1), dev),
        on_dev(randn(&[2, 4, 6, 6], 2), dev),
        on_dev(randn(&[2, 2, 6, 6], 8), dev),
    );
    let (p, t) = (Conv2dParams::default(), b.transpose(2, 3).unwrap());
    let w = |co, ci, k, seed| on_dev(randn(&[co, ci, k, k], seed), dev);
    let bias = |co, seed| on_dev(randn(&[co], seed), dev);
    let (w3, b3) = (w(5, 8, 3, 4), bias(5, 3));
    if crate::tests::ctx().expect("a GPU test").caps().max_storage_buffers >= CAT_STORAGE_BUFFERS {
        let (out3, ops3) = traced(&[&a, &b], || direct(&[&a, &b], &w3, &b3, &p, None));
        assert!(one_cat_gemm(&ops3), "3x3 conv_cat should run in place, got {ops3:?}");
        let got3 = Tensor::from_storage(out3.expect("3x3 read in place"), [2, 5, 4, 4]).unwrap();
        assert_close_t(&got3, &cpu_cat(&[&a, &b], &w3, &b3, &p, None), 1e-4, 1e-4, "3x3 in-place");
    } else {
        assert!(matches!(direct(&[&a, &b], &w3, &b3, &p, None).err(), Some(Error::NotSupported { .. })));
        let gpu3 = Tensor::conv2d_act_cat(&[&a, &b], &w3, Some(&b3), &p, None).unwrap();
        assert_close_t(&gpu3, &cpu_cat(&[&a, &b], &w3, &b3, &p, None), 1e-4, 1e-4, "3x3 fallback");
    }

    for (what, parts, wt, bt, pp) in [
        ("grouped", vec![&a, &b], w(4, 4, 1, 5), bias(4, 6), Conv2dParams { groups: 2, ..p }),
        ("depthwise", vec![&a, &b], w(8, 1, 3, 5), bias(8, 6), Conv2dParams { groups: 8, ..p }),
        ("strided part", vec![&a, &t], w(5, 8, 1, 7), bias(5, 3), p),
        ("five parts", vec![&a, &b, &e, &a, &e], w(5, 16, 1, 9), bias(5, 3), p),
    ] {
        let err = direct(&parts, &wt, &bt, &pp, None).err();
        assert!(matches!(err, Some(Error::NotSupported { .. })), "{what}: {err:?}");
        let gpu = Tensor::conv2d_act_cat(&parts, &wt, Some(&bt), &pp, None).unwrap();
        assert_eq!(gpu.device(), dev, "{what}");
        assert_close_t(&gpu, &cpu_cat(&parts, &wt, &bt, &pp, None), 1e-4, 1e-4, what);
    }
    let (w1, b1) = (w(5, 8, 1, 7), bias(5, 3));
    for (what, other) in
        [("batch", on_dev(randn(&[1, 4, 6, 6], 10), dev)), ("size", on_dev(randn(&[2, 4, 5, 6], 11), dev))]
    {
        assert!(
            matches!(direct(&[&a, &other], &w1, &b1, &p, None).err(), Some(Error::NotSupported { .. })),
            "mismatched {what}"
        );
    }
}

#[test]
fn empty_batches_images_and_parts() {
    let (dev, _g, p) = (dev!(), no_grad(), Conv2dParams::default());
    let (w4, b4) = (on_dev(randn(&[4, 4, 1, 1], 1), dev), on_dev(randn(&[4], 2), dev));
    for dims in [[0, 2, 3, 3], [0, 2, 4, 4]] {
        let (x, y) = (on_dev(randn(&dims, 3), dev), on_dev(randn(&dims, 4), dev));
        let want = [dims[0], 4, dims[2], dims[3]];
        assert_eq!(
            Tensor::from_storage(direct(&[&x, &y], &w4, &b4, &p, None).unwrap(), want).unwrap().dims(),
            want
        );
        let got = Tensor::conv2d_act_cat(&[&x, &y], &w4, Some(&b4), &p, Some(UnaryOp::Silu)).unwrap();
        assert_eq!((got.dims(), got.numel()), (&want[..], 0), "cat {dims:?}");
    }
    let (w3, b3, pad) = (
        on_dev(randn(&[5, 3, 3, 3], 5), dev),
        on_dev(randn(&[5], 6), dev),
        Conv2dParams { padding: [1, 1], ..p },
    );
    let x = on_dev(randn(&[0, 6, 5, 7], 7), dev);
    for (what, x) in
        [("dense", x.narrow(1, 0, 3).unwrap().contiguous().unwrap()), ("slice", x.narrow(1, 2, 3).unwrap())]
    {
        let got = x.conv2d_act(&w3, Some(&b3), &pad, Some(UnaryOp::Silu)).unwrap();
        assert_eq!((got.dims(), got.numel()), (&[0, 5, 5, 7][..], 0), "{what}");
    }
    let (none, two, more) = (
        on_dev(randn(&[1, 0, 4, 4], 10), dev),
        on_dev(randn(&[1, 2, 4, 4], 11), dev),
        on_dev(randn(&[1, 3, 4, 4], 12), dev),
    );
    let (w2, b2) = (on_dev(randn(&[3, 2, 1, 1], 8), dev), on_dev(randn(&[3], 9), dev));
    let (w5, b5) = (on_dev(randn(&[4, 5, 1, 1], 13), dev), on_dev(randn(&[4], 14), dev));
    for (i, (parts, wt, bt, kernels)) in [
        (&[&none, &two][..], &w2, &b2, &["gemm", "coop_gemm"][..]),
        (&[&two, &none, &more, &none][..], &w5, &b5, &["gemm_cat", "coop_gemm_cat"][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let (out, ops) = traced(&[&two, &more], || direct(parts, wt, bt, &p, None));
        assert!(matches!(&ops[..], [k] if kernels.contains(k)), "empty parts {i}: {ops:?}");
        let got = Tensor::from_storage(out.unwrap(), [1, wt.dims()[0], 4, 4]).unwrap();
        assert_close_t(&got, &cpu_cat(parts, wt, bt, &p, None), 1e-4, 1e-4, &format!("empty parts {i}"));
    }
}

#[test]
fn conv_reads_a_channel_slice_in_place() {
    let (dev, _g) = (dev!(), no_grad());
    for dtype in f16_dtypes(dev) {
        let (atol, rtol) = if dtype == DType::F16 { (1e-2, 1e-2) } else { (1e-4, 1e-4) };
        for (n, k, pad) in [(1, 1, 0), (2, 1, 0), (1, 3, 1), (2, 3, 1)] {
            let big = rounded(randn(&[n, 10, 7, 9], 30), dtype);
            let slice = big.narrow(1, 3, 6).unwrap();
            let (wt, bias) = (rounded(randn(&[5, 6, k, k], 31), dtype), rounded(randn(&[5], 32), dtype));
            let (p, act) =
                (Conv2dParams { padding: [pad, pad], ..Conv2dParams::default() }, Some(UnaryOp::Silu));
            let cpu = slice.conv2d_act(&wt, Some(&bias), &p, act).unwrap();
            let to = |t: &Tensor| on_dev(t.clone(), dev).to_dtype(dtype).unwrap();
            let gbig = to(&big);
            let gslice = gbig.narrow(1, 3, 6).unwrap();
            assert_eq!(
                gslice.with_view(|v| crate::backend::conv_input(&v)).expect("addressable").offset,
                3 * 7 * 9
            );
            let (gw, gb, what) = (to(&wt), to(&bias), format!("{dtype:?} n{n} k{k}"));
            let (gpu, ops) = traced(&[&gbig], || gslice.conv2d_act(&gw, Some(&gb), &p, act));
            assert!(
                matches!(&ops[..], [k] if !["copy", "move", "scatter", "cast_any"].contains(k)),
                "{what}: {ops:?}"
            );
            assert_close_t(&gpu.unwrap().to_dtype(DType::F32).unwrap(), &cpu, atol, rtol, &what);
        }
    }
}

#[test]
fn compact_projection_cat_and_plain_match_cpu_at_partial_tiles() {
    use crate::UnaryOp as Act;
    use crate::kernels::conv::{Conv2dDesc, conv2d, conv2d_with_config};
    use crate::kernels::gemm::{pick_config_conv, pointwise_config};
    use crate::kernels::pooling::Window2d;
    use crate::tests::{draw, empty, private_gpu, traced_gemm_tile, upload_tensor};

    let ctx = private_gpu!();
    ctx.set_tensor_cores(false);
    let mut rng = Rng::new(771);
    for &dtype in crate::tests::f16_dtypes(&ctx) {
        // Partial rows and columns, and parts crossing K-tile boundaries.
        let (m, n, k) = (80, 20 * 13, 128);
        let d = GemmDesc {
            dtype,
            act: Act::Silu,
            bias: GemmBias::Row,
            ..GemmDesc::new(m, n, k, false, false, 1)
        };
        let ordinary = pick_config_conv(&ctx, &d);
        assert_eq!(pointwise_config(&ctx, &d), ordinary);
        let _ng = no_grad();
        let cfg = pointwise_config(&ctx, &d);
        if ctx.summary().vendor == 0x10de
            && ctx.summary().backend == "Vulkan"
            && ctx.caps().max_workgroup_storage >= 16896
        {
            assert_eq!((cfg.bm, cfg.bn, cfg.bk), (32, 32, 32));
        }
        let a = draw(&mut rng, m * k, 0.25, dtype);
        let b = draw(&mut rng, k * n, 0.25, dtype);
        let bias = draw(&mut rng, m, 0.1, dtype);
        let want = cpu_gemm(&d, &a, &b, Some(&bias));
        let up = |data: &[f32]| upload_tensor(&ctx, data, dtype);
        let (w, x, z, y) = (up(&a), up(&b), up(&bias), empty(&ctx, m * n, dtype));
        let (atol, rtol) = if dtype == GpuDType::F32 { (2e-5, 1e-5) } else { (6e-4, 1e-3) };
        let conv = Conv2dDesc {
            n: 1,
            c_in: k,
            h: 20,
            w: 13,
            c_out: m,
            groups: 1,
            win: Window2d::square(1, 1, 0),
            act: d.act,
            dtype,
        };
        let tile = traced_gemm_tile(&ctx, "gemm", || {
            conv2d(&ctx, &conv, x.raw(), w.raw(), Some(z.raw()), y.raw()).unwrap();
        });
        assert_eq!(tile, (cfg.bm, cfg.bn, cfg.bk));
        assert_close(&y.to_vec().unwrap(), &want, atol, rtol, "pointwise 1×1");
        let parts = [0, 15, 48, 79, k];
        let inputs: Vec<_> = parts.windows(2).map(|p| up(&b[p[0] * n..p[1] * n])).collect();
        let cat: Vec<_> = inputs
            .iter()
            .zip(parts.windows(2))
            .map(|(t, p)| CatPart { buf: t.raw(), rows: p[1] - p[0], offset: 0, outer: 0 })
            .collect();
        let out = empty(&ctx, m * n, dtype);
        let tile = traced_gemm_tile(&ctx, "gemm_cat", || {
            gemm_cat(&ctx, &d, w.raw(), &cat, Some(z.raw()), out.raw(), None).unwrap();
        });
        assert_eq!(tile, (cfg.bm, cfg.bn, cfg.bk));
        assert_close(&out.to_vec().unwrap(), &want, atol, rtol, "pointwise 4-part");
        // Exercise tails on non-NVIDIA hardware even when the selector
        // leaves it on the ordinary tile.
        let tile = TileConfig { bm: 32, bn: 32, bk: 32, tm: 4, tn: 4 };
        if cfg != tile && ctx.caps().max_workgroup_storage >= tile.workgroup_bytes() {
            let z1 = empty(&ctx, m * n, dtype);
            let z2 = empty(&ctx, m * n, dtype);
            conv2d_with_config(&ctx, &conv, x.raw(), w.raw(), Some(z.raw()), z1.raw(), Some(tile)).unwrap();
            gemm_cat(&ctx, &d, w.raw(), &cat, Some(z.raw()), z2.raw(), Some(tile)).unwrap();
            assert_close(&z1.to_vec().unwrap(), &want, atol, rtol, "explicit compact 1×1");
            assert_close(&z2.to_vec().unwrap(), &want, atol, rtol, "explicit compact 4-part");
        }
    }
}

#[test]
fn gemm_cat_tile_multiples_bias_strides_and_misuse() {
    let (ctx, cfg, mut rng) = (gpu!(), TileConfig::SMALL, Rng::new(9));
    let (m, n, batch, rows) = (cfg.bm as usize, 2 * cfg.bn as usize, 2, [cfg.bk as usize; 2]);
    let mut d = GemmDesc::new(m, n, rows[0] + rows[1], false, false, batch);
    d.a = BatchStrides { offset: 0, outer: 0, inner: 0 };
    d.bias = GemmBias::Row;
    d.bias_strides = BatchStrides { offset: 3, outer: m, inner: 0 };
    let (a, bias, off0, outer0) = (
        rng.vec(m * (rows[0] + rows[1]), -1.0, 1.0),
        rng.vec(3 + batch * m, -1.0, 1.0),
        4,
        (rows[0] + 8) * n,
    );
    let (p0, p1) = (rng.vec(off0 + batch * outer0, -1.0, 1.0), rng.vec(batch * rows[1] * n, -1.0, 1.0));
    let mut dense = Vec::with_capacity(batch * (rows[0] + rows[1]) * n);
    for b1 in 0..batch {
        dense.extend_from_slice(&p0[off0 + b1 * outer0..][..rows[0] * n]);
        dense.extend_from_slice(&p1[b1 * rows[1] * n..][..rows[1] * n]);
    }
    let want = cpu_gemm(&d, &a, &dense, Some(&bias));
    let (ga, gbias, g0, g1) = (
        tensor(&ctx, &a, &[a.len()]),
        tensor(&ctx, &bias, &[bias.len()]),
        tensor(&ctx, &p0, &[p0.len()]),
        tensor(&ctx, &p1, &[p1.len()]),
    );
    let gc = zeros(&ctx, want.len(), GpuDType::F32);
    let parts = [
        CatPart { buf: g0.raw(), rows: rows[0], offset: off0, outer: outer0 },
        CatPart { buf: g1.raw(), rows: rows[1], offset: 0, outer: rows[1] * n },
    ];
    gemm_cat(&ctx, &d, ga.raw(), &parts, Some(gbias.raw()), gc.raw(), Some(cfg)).unwrap();
    assert_close(&gc.to_vec().unwrap(), &want, 1e-4, 1e-5, "gemm_cat on tile multiples");

    let short = tensor(&ctx, &bias[..3 + m], &[3 + m]);
    assert!(
        gemm_cat(&ctx, &d, ga.raw(), &parts, Some(short.raw()), gc.raw(), Some(cfg)).is_err(),
        "bias extent"
    );
    assert!(
        gemm_cat(&ctx, &d, ga.raw(), &parts, Some(gbias.raw()), g1.raw(), Some(cfg))
            .unwrap_err()
            .to_string()
            .contains("must not share a buffer")
    );
    let empty = [parts[0], CatPart { rows: 0, ..parts[1] }, parts[1]];
    assert!(
        gemm_cat(&ctx, &d, ga.raw(), &empty, Some(gbias.raw()), gc.raw(), Some(cfg)).is_err(),
        "empty part"
    );
    let tiny = zeros(&ctx, 1, GpuDType::F32);
    for (bm, bn, bb) in [(0, n, batch), (m, 0, batch), (m, n, 0)] {
        let e = GemmDesc { m: bm, n: bn, batch: (bb, 1), ..d.clone() };
        gemm_cat(&ctx, &e, tiny.raw(), &parts, Some(tiny.raw()), tiny.raw(), None).unwrap();
    }
}

#[test]
fn coarse_projection_leaves_f32_autocast_to_the_convolution() {
    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let _ng = no_grad();
    let low = on_dev(randn(&[1, 256, 20, 20], 13), dev);
    let skip = on_dev(randn(&[1, 128, 40, 40], 14), dev);
    let w = on_dev(randn(&[128, 384, 1, 1], 15), dev);
    let b = on_dev(randn(&[128], 16), dev);
    let project = || crate::try_project_upcat2x(&low, &skip, None, &w, &b).unwrap();
    let ctx = crate::context_for(dev).unwrap();
    if ctx.summary().vendor == 0x10de
        && ctx.summary().backend == "Vulkan"
        && ctx.caps().max_storage_buffers >= 6
        && ctx.caps().max_workgroup_storage >= 8256
    {
        assert_eq!(project().unwrap().dtype(), DType::F32);
    }
    let _amp = folo_core::autocast();
    assert!(project().is_none());
    let up = low.upsample_nearest2d(2).unwrap();
    let y =
        Tensor::conv2d_act_cat(&[&up, &skip], &w, Some(&b), &Conv2dParams::default(), Some(UnaryOp::Silu))
            .unwrap();
    assert_eq!(y.dtype(), DType::F16);
}

#[test]
fn conv2d_act_and_cat_non_recording_autocast() {
    use folo_core::autocast;

    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("skipping conv2d_act_and_cat_non_recording_autocast: GPU does not support shader f16");
        return;
    }
    let (p, act) = (Conv2dParams::default(), Some(UnaryOp::Silu));
    let (a, b) = (on_dev(randn(&[1, 4, 6, 6], 61), dev), on_dev(randn(&[1, 4, 6, 6], 62), dev));
    let x = Tensor::cat(&[&a, &b], 1).unwrap();
    let (w, bias) = (on_dev(randn(&[6, 8, 1, 1], 63), dev), on_dev(randn(&[6], 64), dev));
    let ref_y = {
        let _ng = no_grad();
        x.conv2d_act(&w, Some(&bias), &p, act).unwrap()
    };
    assert_eq!(ref_y.dtype(), DType::F32);
    let (a16, b16, x16) =
        (a.to_dtype(DType::F16).unwrap(), b.to_dtype(DType::F16).unwrap(), x.to_dtype(DType::F16).unwrap());
    let (y_act, y_cat) = {
        let _a = autocast();
        (
            x.conv2d_act(&w, Some(&bias), &p, act).unwrap(),
            Tensor::conv2d_act_cat(&[&a, &b], &w, Some(&bias), &p, act).unwrap(),
        )
    };
    let (ym_act, ym_cat, ym_mix) = {
        let (_ng, _a) = (no_grad(), autocast());
        (
            x16.conv2d_act(&w, Some(&bias), &p, act).unwrap(),
            Tensor::conv2d_act_cat(&[&a16, &b16], &w, Some(&bias), &p, act).unwrap(),
            Tensor::conv2d_act_cat(&[&a, &b16], &w, Some(&bias), &p, act).unwrap(),
        )
    };
    for (y, label) in [
        (&y_act, "conv2d_act !records autocast"),
        (&y_cat, "conv2d_act_cat !records autocast"),
        (&ym_act, "conv2d_act mixed !records"),
        (&ym_cat, "conv2d_act_cat mixed !records"),
        (&ym_mix, "conv2d_act_cat mixed F32+F16 parts !records"),
    ] {
        assert_eq!(y.dtype(), DType::F16, "{label}");
        assert_close_t(&y.to_dtype(DType::F32).unwrap(), &ref_y, 2e-2, 2e-2, label);
    }

    // Recording path under autocast still returns F16 and keeps F32 weight/bias grads.
    let (wr, br) = (w.detach().requires_grad_(), bias.detach().requires_grad_());
    let yr = {
        let _a = autocast();
        Tensor::conv2d_act_cat(&[&a16, &b16], &wr, Some(&br), &p, act).unwrap()
    };
    assert_eq!(yr.dtype(), DType::F16);
    let gr = yr.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    assert_eq!((gr.get(&wr).unwrap().dtype(), gr.get(&br).unwrap().dtype()), (DType::F32, DType::F32));

    // CPU stays F32 under autocast.
    let _a = autocast();
    let (xc, wc) = (randn(&[1, 4, 4, 4], 65), randn(&[4, 4, 1, 1], 66));
    assert_eq!(xc.conv2d_act(&wc, None, &p, act).unwrap().dtype(), DType::F32);
    assert_eq!(
        Tensor::conv2d_act_cat(&[&xc, &xc], &randn(&[4, 8, 1, 1], 67), None, &p, act).unwrap().dtype(),
        DType::F32
    );
}

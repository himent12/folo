//! Convs that read their input in place: a 1×1 conv over a channel concatenation (`conv2d_act_cat`, the parts
//! never copied into one tensor) and any non-depthwise conv on a channel slice (`narrow` along dim 1), against the
//! CPU backend.

use std::sync::Mutex;

use folo_core::backend::{Conv2dParams, UnaryOp, View};
use folo_core::{DType, Device, Error, Result, Storage, Tensor, no_grad};

use super::fixtures::{close_t, dev, f16_dtypes, f16_round, f32_t, randn};
use crate::DType as GpuDType;
use crate::backend::storage_buffer;
use crate::kernels::gemm::{BatchStrides, GemmBias, GemmDesc, TileConfig};
use crate::kernels::gemm_cat::{CAT_STORAGE_BUFFERS, CatPart, gemm_cat};
use crate::tests::gemm::cpu_gemm;
use crate::tests::{Rng, assert_close, gpu, on_dev, tensor, zeros};

static TRACE: Mutex<()> = Mutex::new(());

fn traced<R>(ts: &[&Tensor], f: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
    let ctx = crate::tests::ctx().expect("a GPU test");
    let bufs: Vec<wgpu::Buffer> = ts.iter().map(|t| storage_buffer(t)).collect();
    let _g = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    ctx.trace_begin();
    let r = f();
    (r, ctx.trace_end().iter().filter(|o| bufs.iter().any(|b| o.touches(b))).map(|o| o.name).collect())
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
    let cpu = |t: &Tensor| f32_t(&on_dev(t.clone(), Device::Cpu));
    let parts: Vec<Tensor> = xs.iter().map(|t| cpu(t)).collect();
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::conv2d_act_cat(&refs, &cpu(w), Some(&cpu(b)), p, act).unwrap()
}

#[test]
fn pointwise_conv_reads_a_concatenation_in_place() {
    let (dev, _g, act, p) = (dev!(), no_grad(), Some(UnaryOp::Silu), Conv2dParams::default());
    for &dtype in f16_dtypes(dev) {
        let tol = if dtype == DType::F16 { 1e-2 } else { 1e-4 };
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
                let (what, cpu) =
                    (format!("{dtype:?} n{n} {h}x{w} case {i}"), cpu_cat(parts, &wt, &bias, &p, act));
                let (out, ops) = traced(parts, || direct(parts, &wt, &bias, &p, act));
                assert!(one_cat_gemm(&ops), "{what}: hook encoded {ops:?}");
                let got_d = f32_t(&Tensor::from_storage(out.expect("in place"), [n, 7, h, w]).unwrap());
                close_t(&got_d, &cpu, tol, &what);
                let (gpu, ops) = traced(parts, || Tensor::conv2d_act_cat(parts, &wt, Some(&bias), &p, act));
                let gpu = gpu.unwrap();
                assert!(one_cat_gemm(&ops) && gpu.device() == dev, "{what}: {ops:?}");
                close_t(&f32_t(&gpu), &cpu, tol, &what);
            }
        }
    }
}

#[test]
fn concatenations_it_cannot_read_in_place_fall_back() {
    let (dev, _g, p) = (dev!(), no_grad(), Conv2dParams::default());
    let (a, b, e) = (
        on_dev(randn(&[2, 4, 6, 6], 1), dev),
        on_dev(randn(&[2, 4, 6, 6], 2), dev),
        on_dev(randn(&[2, 2, 6, 6], 8), dev),
    );
    let t = b.transpose(2, 3).unwrap();
    let w = |co, ci, k, s| on_dev(randn(&[co, ci, k, k], s), dev);
    let bias = |co, s| on_dev(randn(&[co], s), dev);
    let (w3, b3) = (w(5, 8, 3, 4), bias(5, 3));
    let cpu3 = cpu_cat(&[&a, &b], &w3, &b3, &p, None);
    if crate::tests::ctx().expect("GPU").caps().max_storage_buffers >= CAT_STORAGE_BUFFERS {
        let (out3, ops3) = traced(&[&a, &b], || direct(&[&a, &b], &w3, &b3, &p, None));
        assert!(one_cat_gemm(&ops3), "3x3 conv_cat: {ops3:?}");
        close_t(&Tensor::from_storage(out3.unwrap(), [2, 5, 4, 4]).unwrap(), &cpu3, 1e-4, "3x3 in-place");
    } else {
        assert!(matches!(direct(&[&a, &b], &w3, &b3, &p, None).err(), Some(Error::NotSupported { .. })));
        close_t(
            &Tensor::conv2d_act_cat(&[&a, &b], &w3, Some(&b3), &p, None).unwrap(),
            &cpu3,
            1e-4,
            "3x3 fallback",
        );
    }

    for (what, parts, wt, bt, pp) in [
        ("grouped", vec![&a, &b], w(4, 4, 1, 5), bias(4, 6), Conv2dParams { groups: 2, ..p }),
        ("depthwise", vec![&a, &b], w(8, 1, 3, 5), bias(8, 6), Conv2dParams { groups: 8, ..p }),
        ("strided part", vec![&a, &t], w(5, 8, 1, 7), bias(5, 3), p),
        ("five parts", vec![&a, &b, &e, &a, &e], w(5, 16, 1, 9), bias(5, 3), p),
    ] {
        assert!(
            matches!(direct(&parts, &wt, &bt, &pp, None).err(), Some(Error::NotSupported { .. })),
            "{what}"
        );
        let gpu = Tensor::conv2d_act_cat(&parts, &wt, Some(&bt), &pp, None).unwrap();
        assert_eq!(gpu.device(), dev, "{what}");
        close_t(&gpu, &cpu_cat(&parts, &wt, &bt, &pp, None), 1e-4, what);
    }
    let (w1, b1) = (w(5, 8, 1, 7), bias(5, 3));
    for other in [on_dev(randn(&[1, 4, 6, 6], 10), dev), on_dev(randn(&[2, 4, 5, 6], 11), dev)] {
        assert!(matches!(direct(&[&a, &other], &w1, &b1, &p, None).err(), Some(Error::NotSupported { .. })));
    }
}

#[test]
fn empty_batches_images_and_parts() {
    let (dev, _g, p) = (dev!(), no_grad(), Conv2dParams::default());
    let (w4, b4) = (on_dev(randn(&[4, 4, 1, 1], 1), dev), on_dev(randn(&[4], 2), dev));
    for dims in [[0, 2, 3, 3], [0, 2, 4, 4]] {
        let (x, y) = (on_dev(randn(&dims, 3), dev), on_dev(randn(&dims, 4), dev));
        let want = [dims[0], 4, dims[2], dims[3]];
        let d_out = Tensor::from_storage(direct(&[&x, &y], &w4, &b4, &p, None).unwrap(), want).unwrap();
        assert_eq!(d_out.dims(), want);
        let got = Tensor::conv2d_act_cat(&[&x, &y], &w4, Some(&b4), &p, Some(UnaryOp::Silu)).unwrap();
        assert_eq!((got.dims(), got.numel()), (&want[..], 0));
    }
    let (w3, b3) = (on_dev(randn(&[5, 3, 3, 3], 5), dev), on_dev(randn(&[5], 6), dev));
    let (pad, x) = (Conv2dParams { padding: [1, 1], ..p }, on_dev(randn(&[0, 6, 5, 7], 7), dev));
    for x in [x.narrow(1, 0, 3).unwrap().contiguous().unwrap(), x.narrow(1, 2, 3).unwrap()] {
        let got = x.conv2d_act(&w3, Some(&b3), &pad, Some(UnaryOp::Silu)).unwrap();
        assert_eq!((got.dims(), got.numel()), (&[0, 5, 5, 7][..], 0));
    }
    let (none, two, more) = (
        on_dev(randn(&[1, 0, 4, 4], 10), dev),
        on_dev(randn(&[1, 2, 4, 4], 11), dev),
        on_dev(randn(&[1, 3, 4, 4], 12), dev),
    );
    let (w2, b2) = (on_dev(randn(&[3, 2, 1, 1], 8), dev), on_dev(randn(&[3], 9), dev));
    let (w5, b5) = (on_dev(randn(&[4, 5, 1, 1], 13), dev), on_dev(randn(&[4], 14), dev));
    for (parts, wt, bt, kernels) in [
        (&[&none, &two][..], &w2, &b2, &["gemm", "coop_gemm"][..]),
        (&[&two, &none, &more, &none][..], &w5, &b5, &["gemm_cat", "coop_gemm_cat"][..]),
    ] {
        let (out, ops) = traced(&[&two, &more], || direct(parts, wt, bt, &p, None));
        assert!(matches!(&ops[..], [k] if kernels.contains(k)), "{ops:?}");
        let got = Tensor::from_storage(out.unwrap(), [1, wt.dims()[0], 4, 4]).unwrap();
        close_t(&got, &cpu_cat(parts, wt, bt, &p, None), 1e-4, "empty parts");
    }
}

#[test]
fn conv_reads_a_channel_slice_in_place() {
    let (dev, _g) = (dev!(), no_grad());
    for &dtype in f16_dtypes(dev) {
        let tol = if dtype == DType::F16 { 1e-2 } else { 1e-4 };
        for (n, k, pad) in [(1, 1, 0), (2, 1, 0), (1, 3, 1), (2, 3, 1)] {
            let big = rounded(randn(&[n, 10, 7, 9], 30), dtype);
            let slice = big.narrow(1, 3, 6).unwrap();
            let (wt, bias) = (rounded(randn(&[5, 6, k, k], 31), dtype), rounded(randn(&[5], 32), dtype));
            let p = Conv2dParams { padding: [pad, pad], ..Conv2dParams::default() };
            let act = Some(UnaryOp::Silu);
            let cpu = slice.conv2d_act(&wt, Some(&bias), &p, act).unwrap();
            let to = |t: &Tensor| on_dev(t.clone(), dev).to_dtype(dtype).unwrap();
            let (gbig, gw, gb) = (to(&big), to(&wt), to(&bias));
            let gslice = gbig.narrow(1, 3, 6).unwrap();
            assert_eq!(
                gslice.with_view(|v| crate::backend::conv_input(&v)).expect("addressable").offset,
                3 * 7 * 9
            );
            let (gpu, ops) = traced(&[&gbig], || gslice.conv2d_act(&gw, Some(&gb), &p, act));
            assert!(
                matches!(&ops[..], [k] if !["copy", "move", "scatter", "cast_any"].contains(k)),
                "{ops:?}"
            );
            close_t(&f32_t(&gpu.unwrap()), &cpu, tol, "channel slice");
        }
    }
}

#[test]
fn compact_projection_cat_and_plain_match_cpu_at_partial_tiles() {
    use crate::UnaryOp as Act;
    use crate::kernels::conv::{Conv2dDesc, ConvInput, conv2d, conv2d_input_add, conv2d_with_config};
    use crate::kernels::gemm::{pick_config_conv, pointwise_config};
    use crate::kernels::pooling::Window2d;
    use crate::tests::{draw, empty, private_gpu, traced_gemm_tile, upload_tensor};

    let (ctx, mut rng) = (private_gpu!(), Rng::new(771));
    ctx.set_tensor_cores(false);
    let cases = [
        (20, 13, 80, 128, Act::Silu, 32),
        (20, 13, 64, 128, Act::Silu, 32),
        (12, 20, 64, 128, Act::Silu, 16),
        (20, 13, 64, 64, Act::Silu, 16),
        (20, 13, 64, 96, Act::Silu, 16),
        (20, 13, 128, 128, Act::Identity, 16),
    ];
    for (dtype, (h, w_dim, m, k, act, bn)) in
        crate::tests::f16_dtypes(&ctx).iter().flat_map(|&dtype| cases.map(|case| (dtype, case)))
    {
        let n = h * w_dim;
        let d = GemmDesc { dtype, act, bias: GemmBias::Row, ..GemmDesc::new(m, n, k, false, false, 1) };
        assert_eq!(pointwise_config(&ctx, &d), pick_config_conv(&ctx, &d));
        let _ng = no_grad();
        let cfg = pointwise_config(&ctx, &d);
        let tile = TileConfig { bm: 32, bn, bk: 32, tm: 4, tn: 4 };
        if ctx.summary().vendor == 0x10de
            && ctx.summary().backend == "Vulkan"
            && ctx.caps().max_workgroup_storage >= tile.workgroup_bytes()
        {
            assert_eq!(cfg, tile);
        }
        let a = draw(&mut rng, m * k, 0.25, dtype);
        let (b, bias) = (draw(&mut rng, k * n, 0.25, dtype), draw(&mut rng, m, 0.1, dtype));
        let want = cpu_gemm(&d, &a, &b, Some(&bias));
        let up = |data: &[f32]| upload_tensor(&ctx, data, dtype);
        let (w, x, z, y) = (up(&a), up(&b), up(&bias), empty(&ctx, m * n, dtype));
        let (atol, rtol) = if dtype == GpuDType::F32 { (2e-5, 1e-5) } else { (6e-4, 1e-3) };
        let conv = Conv2dDesc {
            n: 1,
            c_in: k,
            h,
            w: w_dim,
            c_out: m,
            groups: 1,
            win: Window2d::square(1, 1, 0),
            act: d.act,
            dtype,
        };
        let t1 = traced_gemm_tile(&ctx, "gemm", || {
            conv2d(&ctx, &conv, x.raw(), w.raw(), Some(z.raw()), y.raw()).unwrap();
        });
        assert_eq!(t1, (cfg.bm, cfg.bn, cfg.bk));
        assert_close(&y.to_vec().unwrap(), &want, atol, rtol, "pointwise 1x1");
        let parts = [0, 15, 33, 49, k];
        let inputs: Vec<_> = parts.windows(2).map(|p| up(&b[p[0] * n..p[1] * n])).collect();
        let cat: Vec<_> = inputs
            .iter()
            .zip(parts.windows(2))
            .map(|(t, p)| CatPart { buf: t.raw(), rows: p[1] - p[0], offset: 0, outer: 0 })
            .collect();
        let out = empty(&ctx, m * n, dtype);
        let t2 = traced_gemm_tile(&ctx, "gemm_cat", || {
            gemm_cat(&ctx, &d, w.raw(), &cat, Some(z.raw()), out.raw(), None).unwrap();
        });
        assert_eq!(t2, (cfg.bm, cfg.bn, cfg.bk));
        assert_close(&out.to_vec().unwrap(), &want, atol, rtol, "pointwise 4-part");
        if cfg != tile && ctx.caps().max_workgroup_storage >= tile.workgroup_bytes() {
            let (z1, z2) = (empty(&ctx, m * n, dtype), empty(&ctx, m * n, dtype));
            conv2d_with_config(&ctx, &conv, x.raw(), w.raw(), Some(z.raw()), z1.raw(), Some(tile)).unwrap();
            gemm_cat(&ctx, &d, w.raw(), &cat, Some(z.raw()), z2.raw(), Some(tile)).unwrap();
            assert_close(&z1.to_vec().unwrap(), &want, atol, rtol, "explicit compact 1x1");
            assert_close(&z2.to_vec().unwrap(), &want, atol, rtol, "explicit compact 4-part");
        }
        if act == Act::Identity && ctx.caps().max_storage_buffers >= 5 {
            let res = draw(&mut rng, m * n, 0.2, dtype);
            let r = up(&res);
            let at = ConvInput { offset: 0, n_stride: k * n };
            let t = traced_gemm_tile(&ctx, "gemm_res", || {
                conv2d_input_add(&ctx, &conv, (x.raw(), at), w.raw(), Some(z.raw()), r.raw(), y.raw())
                    .unwrap();
            });
            assert_eq!(t, (cfg.bm, cfg.bn, cfg.bk));
            let expected: Vec<_> = want.iter().zip(res).map(|(v, r)| v + r).collect();
            assert_close(&y.to_vec().unwrap(), &expected, atol, rtol, "pointwise residual");
        }
    }
}

#[test]
fn gemm_cat_tile_multiples_bias_strides_and_misuse() {
    let (ctx, cfg, mut rng) = (gpu!(), TileConfig::SMALL, Rng::new(9));
    let (m, n, batch, rows) = (cfg.bm as usize, 2 * cfg.bn as usize, 2, [cfg.bk as usize; 2]);
    let d = GemmDesc {
        a: BatchStrides { offset: 0, outer: 0, inner: 0 },
        bias: GemmBias::Row,
        bias_strides: BatchStrides { offset: 3, outer: m, inner: 0 },
        ..GemmDesc::new(m, n, rows[0] + rows[1], false, false, batch)
    };
    let (a, bias) = (rng.vec(m * (rows[0] + rows[1]), -1.0, 1.0), rng.vec(3 + batch * m, -1.0, 1.0));
    let (off0, outer0) = (4, (rows[0] + 8) * n);
    let (p0, p1) = (rng.vec(off0 + batch * outer0, -1.0, 1.0), rng.vec(batch * rows[1] * n, -1.0, 1.0));
    let mut dense = Vec::with_capacity(batch * (rows[0] + rows[1]) * n);
    for b1 in 0..batch {
        dense.extend_from_slice(&p0[off0 + b1 * outer0..][..rows[0] * n]);
        dense.extend_from_slice(&p1[b1 * rows[1] * n..][..rows[1] * n]);
    }
    let want = cpu_gemm(&d, &a, &dense, Some(&bias));
    let (ga, gbias) = (tensor(&ctx, &a, &[a.len()]), tensor(&ctx, &bias, &[bias.len()]));
    let (g0, g1) = (tensor(&ctx, &p0, &[p0.len()]), tensor(&ctx, &p1, &[p1.len()]));
    let gc = zeros(&ctx, want.len(), GpuDType::F32);
    let parts = [
        CatPart { buf: g0.raw(), rows: rows[0], offset: off0, outer: outer0 },
        CatPart { buf: g1.raw(), rows: rows[1], offset: 0, outer: rows[1] * n },
    ];
    gemm_cat(&ctx, &d, ga.raw(), &parts, Some(gbias.raw()), gc.raw(), Some(cfg)).unwrap();
    assert_close(&gc.to_vec().unwrap(), &want, 1e-4, 1e-5, "gemm_cat on tile multiples");

    let short = tensor(&ctx, &bias[..3 + m], &[3 + m]);
    assert!(gemm_cat(&ctx, &d, ga.raw(), &parts, Some(short.raw()), gc.raw(), Some(cfg)).is_err());
    let alias_err = gemm_cat(&ctx, &d, ga.raw(), &parts, Some(gbias.raw()), g1.raw(), Some(cfg)).unwrap_err();
    assert!(alias_err.to_string().contains("must not share a buffer"));
    let empty_p = [parts[0], CatPart { rows: 0, ..parts[1] }, parts[1]];
    assert!(gemm_cat(&ctx, &d, ga.raw(), &empty_p, Some(gbias.raw()), gc.raw(), Some(cfg)).is_err());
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
    let (low, skip) = (on_dev(randn(&[1, 256, 20, 20], 13), dev), on_dev(randn(&[1, 128, 40, 40], 14), dev));
    let (w, b) = (on_dev(randn(&[128, 384, 1, 1], 15), dev), on_dev(randn(&[128], 16), dev));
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
    let [a16, b16, x16] = [&a, &b, &x].map(|t| t.to_dtype(DType::F16).unwrap());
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
    for (y, label) in
        [(&y_act, "act"), (&y_cat, "cat"), (&ym_act, "m_act"), (&ym_cat, "m_cat"), (&ym_mix, "m_mix")]
    {
        assert_eq!(y.dtype(), DType::F16, "{label}");
        close_t(&f32_t(y), &ref_y, 2e-2, label);
    }

    let (wr, br) = (w.detach().requires_grad_(), bias.detach().requires_grad_());
    let yr = {
        let _a = autocast();
        Tensor::conv2d_act_cat(&[&a16, &b16], &wr, Some(&br), &p, act).unwrap()
    };
    assert_eq!(yr.dtype(), DType::F16);
    let gr = f32_t(&yr).sum_all().unwrap().backward().unwrap();
    assert_eq!((gr.get(&wr).unwrap().dtype(), gr.get(&br).unwrap().dtype()), (DType::F32, DType::F32));

    let _a = autocast();
    let (xc, wc) = (randn(&[1, 4, 4, 4], 65), randn(&[4, 4, 1, 1], 66));
    assert_eq!(xc.conv2d_act(&wc, None, &p, act).unwrap().dtype(), DType::F32);
    let yc = Tensor::conv2d_act_cat(&[&xc, &xc], &randn(&[4, 8, 1, 1], 67), None, &p, act).unwrap();
    assert_eq!(yc.dtype(), DType::F32);
}

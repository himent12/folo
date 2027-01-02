//! Parity and dispatch tests for `coop` small-`N` batched tile selection, split-K thresholds, and zero-permute
//! `dx` weight loading on a private Tensor Core `GpuContext`.

use folo_core::backend::Conv2dParams;
use folo_core::rng::Rng;
use folo_core::{Tensor, with_no_grad};
use folo_gpu::kernels::conv::{self, Conv2dDesc, ConvInput, ConvPart, Up2xDesc};
use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::gemm::{GemmBias, GemmDesc};
use folo_gpu::kernels::gemm_cat::{CAT_STORAGE_BUFFERS, CatPart, gemm_cat};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuTensor, TracedOp, UnaryOp};

use super::{TEST_LOCK, assert_slice_close, f32s, private_coop_ctx, trace_ops};

fn cpu_conv(
    d: &Conv2dDesc,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    g: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let p = Conv2dParams {
        stride: [d.win.stride.0, d.win.stride.1],
        padding: [d.win.padding.0, d.win.padding.1],
        dilation: [d.win.dilation.0, d.win.dilation.1],
        groups: d.groups,
    };
    let (oh, ow) = d.output().unwrap();
    let w_sh = [d.c_out, d.c_in / d.groups, d.win.kernel.0, d.win.kernel.1];
    let xt = Tensor::from_slice(x, [d.n, d.c_in, d.h, d.w]).unwrap().requires_grad_();
    let wt = Tensor::from_slice(w, w_sh).unwrap().requires_grad_();
    let bt = Tensor::from_slice(b, [d.c_out]).unwrap();
    let y = xt.conv2d_with(&wt, Some(&bt), &p).unwrap();
    let mut yv = f32s(&y);
    if d.act == UnaryOp::Silu {
        yv.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
    }
    if let Some(go) = g {
        let gs = y.backward_with(&Tensor::from_slice(go, [d.n, d.c_out, oh, ow]).unwrap()).unwrap();
        (yv, f32s(gs.get(&xt).unwrap()), f32s(gs.get(&wt).unwrap()))
    } else {
        (yv, Vec::new(), Vec::new())
    }
}

fn cdesc(
    [n, c_in, h, w, c_out, groups]: [usize; 6],
    win: Window2d,
    act: UnaryOp,
    dtype: DType,
) -> Conv2dDesc {
    Conv2dDesc { n, c_in, h, w, c_out, groups, win, act, dtype }
}

fn up_dt(ctx: &GpuContext, data: &[f32], dt: DType) -> GpuTensor {
    let t = GpuTensor::from_slice(ctx, data, &[data.len()]).unwrap();
    if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
}

fn rand_dt(len: usize, bound: f32, dt: DType, rng: &mut Rng) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let v = rng.uniform(-bound, bound);
            if dt == DType::F16 { half::f16::from_f32(v).to_f32() } else { v }
        })
        .collect()
}

fn check_spec(ops: &[TracedOp], name: &str, want: &[&str], label: &str) {
    let op = ops.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("{label}: missing {name}"));
    assert!(
        want.iter().all(|s| op.spec.split_whitespace().any(|tok| tok == *s)),
        "{label}: spec `{}` missing {want:?}",
        op.spec
    );
}

fn check_fwd_parity(
    ctx: &GpuContext,
    (dims, win, act): ([usize; 6], Window2d, UnaryOp),
    (wk, want): (&str, &[&str]),
    seed: u64,
    lbl: &str,
) -> Vec<TracedOp> {
    let [n, ci, h, w, co, _] = dims;
    let (d, mut rng) = (cdesc(dims, win, act, DType::F16), Rng::seed(seed));
    let x = rand_dt(n * ci * h * w, 0.25, DType::F16, &mut rng);
    let wt = rand_dt(co * ci * win.kernel.0 * win.kernel.1, 0.25, DType::F16, &mut rng);
    let bias = rand_dt(co, 0.25, DType::F16, &mut rng);
    let (wy, _, _) = with_no_grad(|| cpu_conv(&d, &x, &wt, &bias, None));
    let [gx, gw, gb, gy] = [&x[..], &wt, &bias, &vec![f32::NAN; wy.len()]].map(|v| up_dt(ctx, v, DType::F16));
    let (_, ops) =
        trace_ops(ctx, || conv::conv2d(ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap());
    check_spec(&ops, wk, want, lbl);
    assert_slice_close(&gy.to_vec().unwrap(), &wy, 2e-2, 2e-2, lbl);
    ops
}

#[test]
fn coop_conv_small_n_and_dx_parity_vs_cpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((ctx, _guard)) = private_coop_ctx() else { return };
    let (s1, s2, p1, pad0) = (
        Window2d::square(3, 1, 1),
        Window2d::square(3, 2, 1),
        Window2d::square(1, 1, 0),
        Window2d::square(3, 1, 0),
    );
    let dil = Window2d { kernel: (3, 3), stride: (1, 1), padding: (2, 2), dilation: (2, 2) };
    let dil_s2 = Window2d { kernel: (3, 3), stride: (2, 2), padding: (2, 2), dilation: (2, 2) };
    let rect = Window2d { kernel: (1, 3), stride: (1, 1), padding: (0, 1), dilation: (1, 1) };
    let (f16, f32_) = (DType::F16, DType::F32);
    let cases = [
        ([1, 64, 8, 8, 64, 1], s1, f16),
        ([8, 64, 8, 8, 64, 1], s1, f16),
        ([1, 128, 2, 2, 128, 1], s1, f16),
        ([8, 128, 4, 4, 128, 1], s1, f16),
        ([8, 16, 4, 4, 16, 1], s1, f16),
        ([8, 32, 4, 4, 32, 1], s1, f16),
        ([8, 64, 4, 4, 128, 1], p1, f16),
        ([16, 128, 2, 2, 64, 1], p1, f16),
        ([8, 64, 8, 8, 128, 1], s2, f16),
        ([4, 64, 16, 16, 64, 1], s1, f16),
        ([4, 64, 8, 8, 96, 2], s1, f16),
        ([4, 32, 8, 8, 48, 1], dil, f16),
        ([2, 19, 8, 8, 29, 1], dil_s2, f16),
        ([4, 35, 6, 6, 43, 1], rect, f16),
        ([4, 24, 6, 6, 36, 1], pad0, f16),
        ([1, 64, 20, 20, 128, 1], s1, f16),
        ([4, 32, 8, 8, 64, 1], s1, f32_),
        ([4, 32, 8, 8, 64, 2], s2, f32_),
    ];
    for (i, &(dims, win, dt)) in cases.iter().enumerate() {
        let [n, ci, h, w, co, g] = dims;
        let (d, mut rng) = (cdesc(dims, win, UnaryOp::Identity, dt), Rng::seed(2000 + i as u64));
        let (oh, ow) = d.output().unwrap();
        let x = rand_dt(n * ci * h * w, 0.5, dt, &mut rng);
        let wt = rand_dt(co * (ci / g) * win.kernel.0 * win.kernel.1, 0.5, dt, &mut rng);
        let bias = rand_dt(co, 0.5, dt, &mut rng);
        let grad = rand_dt(n * co * oh * ow, 0.5, dt, &mut rng);
        let (wy, wdx, wdw) = cpu_conv(&d, &x, &wt, &bias, Some(&grad));
        let [gx, gw, gb, gg] = [&x[..], &wt, &bias, &grad].map(|v| up_dt(&ctx, v, dt));
        let (gy, gdx, gdw) = (
            GpuTensor::zeros(&ctx, &[wy.len()], dt).unwrap(),
            GpuTensor::zeros(&ctx, &[wdx.len()], dt).unwrap(),
            GpuTensor::zeros(&ctx, &[wdw.len()], DType::F32).unwrap(),
        );
        conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap();
        conv::conv2d_backward_input(&ctx, &d, gg.raw(), gw.raw(), gdx.raw()).unwrap();
        conv::conv2d_backward_weight_as(&ctx, &d, gx.raw(), gg.raw(), gdw.raw(), DType::F32).unwrap();
        let (atol, rtol) = if dt == DType::F16 { (2e-2, 2e-2) } else { (1e-3, 1e-4) };
        for (nm, got, want) in [("fwd", gy, &wy), ("dx", gdx, &wdx), ("dw", gdw, &wdw)] {
            assert_slice_close(&got.to_vec().unwrap(), want, atol, rtol, &format!("case {i} {nm}"));
        }
    }
}

#[test]
fn coop_tile_selection_zero_permute_dx_and_p5_bypass() {
    let _lk = TEST_LOCK.read().unwrap();
    use CoopConfig as C;
    for (m, n, b, want) in [
        (16, 4, 8, C::C16X32),
        (16, 64, 8, C::C16X64),
        (32, 16, 8, C::C32X32),
        (32, 64, 8, C::C32X64),
        (128, 16, 8, C::C32X32),
        (128, 400, 1, C::C32X32),
        (512, 400, 1, C::C32X32),
        (128, 1600, 1, C::C32X64),
        (128, 400, 16, C::C64X64),
        (128, 6400, 16, C::C64X128),
    ] {
        assert_eq!(coop::pick_config_conv_batched(m, n, b), want);
    }
    let Some((ctx, _guard)) = private_coop_ctx() else { return };
    let (s1, s2, p1) = (Window2d::square(3, 1, 1), Window2d::square(3, 2, 1), Window2d::square(1, 1, 0));
    let (si, id) = (UnaryOp::Silu, UnaryOp::Identity);
    for (n, ci, h, w, co, wbm, wbn, wsplit) in [
        (1, 256, 2, 2, 256, "BM=32", "BN=32", false),
        (8, 128, 4, 4, 128, "BM=32", "BN=32", true),
        (8, 64, 8, 8, 64, "BM=32", "BN=64", true),
        (8, 16, 4, 4, 16, "BM=16", "BN=32", false),
        (1, 64, 20, 20, 128, "BM=32", "BN=32", true),
    ] {
        let d = cdesc([n, ci, h, w, co, 1], s1, id, DType::F16);
        let [x, wt, y] = [n * ci * h * w, co * ci * 9, n * co * h * w]
            .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        let (_, fwd) = trace_ops(&ctx, || conv::conv2d(&ctx, &d, x.raw(), wt.raw(), None, y.raw()).unwrap());
        assert!(!(n == 1 && co * h * w < 8_000) || !fwd.iter().any(|o| o.name == "conv_split_finish"));
        let (_, dx) =
            trace_ops(&ctx, || conv::conv2d_backward_input(&ctx, &d, y.raw(), wt.raw(), x.raw()).unwrap());
        assert!(!dx.iter().any(|o| o.name == "permute"));
        check_spec(&dx, "coop_gemm", &["DX_DIRECT_W=1", wbm, wbn], "dx");
        assert_eq!(dx.iter().any(|o| o.name == "conv_split_finish"), wsplit);
    }

    let _ng = folo_core::no_grad();
    let p5_cases = [
        ([1, 768, 20, 20, 384, 1], p1, si, "coop_gemm", &["BM=32", "BN=32", "DOUBLE_BUF=1"][..]),
        ([1, 256, 40, 40, 128, 1], p1, si, "coop_gemm", &["BM=32", "BN=64", "DOUBLE_BUF=1"][..]),
        ([1, 12, 32, 32, 32, 1], p1, si, "coop_gemm", &["BK=16", "DOUBLE_BUF=0"][..]),
        ([16, 12, 32, 32, 16, 1], p1, si, "coop_gemm", &["BK=16", "DOUBLE_BUF=0"][..]),
        ([1, 32, 20, 20, 384, 1], s1, si, "coop_gemm", &["BM=32", "BN=32", "FAST_DIV9=1"][..]),
        ([1, 144, 20, 20, 384, 1], s1, si, "coop_gemm", &["BM=64", "BN=64", "FAST_DIV9=1"][..]),
        ([1, 19, 13, 15, 29, 1], s1, id, "coop_gemm", &["FAST_DIV9=1"][..]),
        ([16, 16, 16, 16, 32, 1], s2, id, "coop_gemm", &["FAST_DIV9=1"][..]),
        ([1, 3, 48, 64, 16, 1], s2, si, "coop_gemm", &["DOUBLE_BUF=0", "FAST_DIV9=1"][..]),
        ([1, 16, 64, 64, 8, 1], s1, si, "conv_halo_silu", &["MODE=2"][..]),
        ([2, 8, 64, 64, 16, 1], s1, si, "conv_halo_silu", &["MODE=2"][..]),
    ];
    for (i, &(dims, win, act, wk, ws)) in p5_cases.iter().enumerate() {
        check_fwd_parity(&ctx, (dims, win, act), (wk, ws), 9000 + i as u64, &format!("p5 {i}"));
    }
}

#[test]
fn coop_experimental_short_conv_tiles_opt_in_guards_and_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((ctx, _guard)) = private_coop_ctx() else { return };
    struct Restore<'a>(&'a GpuContext, bool);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set_experimental_short_conv_tiles(self.1);
        }
    }
    let _restore = Restore(&ctx, ctx.experimental_short_conv_tiles());
    let (s1, s2, p1, si) =
        (Window2d::square(3, 1, 1), Window2d::square(3, 2, 1), Window2d::square(1, 1, 0), UnaryOp::Silu);
    let trace_zero = |dims: [usize; 6], win: Window2d| {
        let [n, ci, h, w, co, g] = dims;
        let d = cdesc(dims, win, si, DType::F16);
        let (oh, ow) = d.output().unwrap();
        let [gx, gw, gb, gy] =
            [n * ci * h * w, co * (ci / g) * win.kernel.0 * win.kernel.1, co, n * co * oh * ow]
                .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        trace_ops(&ctx, || conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap()).1
    };

    for (dims, win, want) in [
        ([1, 32, 40, 40, 32, 1], s1, &["BM=32", "BN=128"][..]),
        ([1, 32, 80, 80, 16, 1], s1, &["BM=16", "BN=256"][..]),
        ([1, 16, 40, 40, 16, 1], p1, &["BM=16", "BN=256", "BK=16"][..]),
    ] {
        ctx.set_experimental_short_conv_tiles(false);
        with_no_grad(|| check_spec(&trace_zero(dims, win), "coop_gemm", want, "default"));
        ctx.set_experimental_short_conv_tiles(true);
        folo_core::with_grad(|| check_spec(&trace_zero(dims, win), "coop_gemm", want, "grad-on"));
    }

    let _ng = folo_core::no_grad();
    for (i, &(dims, win, want)) in [
        ([1, 32, 40, 40, 32, 1], s1, &["BM=32", "BN=32", "DOUBLE_BUF=1", "FAST_DIV9=1"][..]),
        ([1, 64, 40, 40, 32, 1], s1, &["BM=32", "BN=32", "SPLIT=1"][..]),
        ([1, 64, 40, 40, 32, 1], p1, &["BM=32", "BN=32", "DOUBLE_BUF=1"][..]),
        ([1, 16, 80, 80, 32, 1], s1, &["BM=32", "BN=64", "DOUBLE_BUF=1"][..]),
        ([1, 32, 80, 80, 16, 1], s1, &["BM=16", "BN=64", "DOUBLE_BUF=1"][..]),
        ([1, 16, 40, 40, 16, 1], p1, &["BM=16", "BN=32", "BK=16", "DOUBLE_BUF=0"][..]),
    ]
    .iter()
    .enumerate()
    {
        let ops = check_fwd_parity(&ctx, (dims, win, si), ("coop_gemm", want), 9500 + i as u64, "opt-in");
        if want.contains(&"SPLIT=1") {
            check_spec(&ops, "conv_split_finish", &["S=2"], "opt-in split");
        }
    }

    for (lbl, dims, win, want, sw) in [
        ("batch4", [4, 32, 40, 40, 24, 1], s1, &["BM=32", "BN=128"][..], None),
        ("16x6400 B2", [2, 32, 80, 80, 16, 1], s1, &["BM=16", "BN=256"][..], None),
        ("grouped", [1, 32, 40, 40, 64, 2], s1, &["BM=32", "BN=128"][..], None),
        ("stride2", [1, 3, 48, 64, 16, 1], s2, &["BM=16", "BN=256"][..], None),
        ("split-k", [1, 256, 80, 80, 32, 1], s1, &["BM=32", "BN=128", "SPLIT=1"][..], Some("S=8")),
    ] {
        let ops = trace_zero(dims, win);
        check_spec(&ops, "coop_gemm", want, lbl);
        if let Some(s) = sw {
            check_spec(&ops, "conv_split_finish", &[s], lbl);
        }
    }

    let d_dx = cdesc([1, 32, 40, 40, 32, 1], s1, UnaryOp::Identity, DType::F16);
    let [gg, gw, gx] =
        [32 * 1600, 32 * 32 * 9, 32 * 1600].map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
    let (_, ops) =
        trace_ops(&ctx, || conv::conv2d_backward_input(&ctx, &d_dx, gg.raw(), gw.raw(), gx.raw()).unwrap());
    check_spec(&ops, "coop_gemm", &["BM=32", "BN=128"], "dx");
    for (u, wc, ws) in [
        (
            Up2xDesc { n: 1, c_in: 32, h: 80, w: 80, c_out: 144, dtype: DType::F16 },
            &["BM=32", "BN=128", "SPLIT=1"][..],
            Some("S=8"),
        ),
        (
            Up2xDesc { n: 1, c_in: 32, h: 40, w: 40, c_out: 16, dtype: DType::F16 },
            &["BM=32", "BN=128"][..],
            None,
        ),
    ] {
        let [gr, wt, out] = [u.n * u.c_out * 4 * u.h * u.w, u.c_out * u.c_in * 9, u.n * u.c_in * u.h * u.w]
            .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        let (_, ops) = trace_ops(&ctx, || {
            conv::conv2d_up2x_backward_input(&ctx, u, gr.raw(), wt.raw(), out.raw()).unwrap()
        });
        check_spec(&ops, "coop_gemm", wc, "up2x_dx");
        if let Some(s) = ws {
            check_spec(&ops, "conv_split_finish", &[s], "up2x_dx");
        }
    }

    if ctx.caps().max_storage_buffers >= CAT_STORAGE_BUFFERS {
        let check_3modes = |lbl: &str, short_want: &[&str], mut run: Box<dyn FnMut()>| {
            ctx.set_experimental_short_conv_tiles(false);
            check_spec(&trace_ops(&ctx, &mut run).1, "coop_gemm_cat", &["BM=32", "BN=128"], lbl);
            ctx.set_experimental_short_conv_tiles(true);
            folo_core::with_grad(|| {
                check_spec(&trace_ops(&ctx, &mut run).1, "coop_gemm_cat", &["BM=32", "BN=128"], lbl)
            });
            check_spec(&trace_ops(&ctx, &mut run).1, "coop_gemm_cat", short_want, lbl);
        };
        let mut rng = Rng::seed(9700);
        let (a_v, b0_v, b1_v, bias_v) = (
            rand_dt(32 * 64, 0.25, DType::F16, &mut rng),
            rand_dt(32 * 1600, 0.25, DType::F16, &mut rng),
            rand_dt(32 * 1600, 0.25, DType::F16, &mut rng),
            rand_dt(32, 0.25, DType::F16, &mut rng),
        );
        let [ga, gb0, gb1, gbias] = [&a_v[..], &b0_v, &b1_v, &bias_v].map(|v| up_dt(&ctx, v, DType::F16));
        let mut cat_b = b0_v.clone();
        cat_b.extend_from_slice(&b1_v);
        let d_pw = cdesc([1, 64, 40, 40, 32, 1], p1, si, DType::F16);
        let (want_pw, _, _) = cpu_conv(&d_pw, &cat_b, &a_v, &bias_v, None);
        let mut gd = GemmDesc::new(32, 1600, 64, false, false, 1);
        (gd.dtype, gd.bias, gd.act) = (DType::F16, GemmBias::Row, si);
        let gparts = [
            CatPart { buf: gb0.raw(), rows: 32, offset: 0, outer: 0 },
            CatPart { buf: gb1.raw(), rows: 32, offset: 0, outer: 0 },
        ];
        let gc = up_dt(&ctx, &vec![f32::NAN; 32 * 1600], DType::F16);
        check_3modes(
            "gemm_cat",
            &["BM=32", "BN=128"],
            Box::new(|| gemm_cat(&ctx, &gd, ga.raw(), &gparts, Some(gbias.raw()), gc.raw(), None).unwrap()),
        );
        assert_slice_close(&gc.to_vec().unwrap(), &want_pw, 2e-2, 2e-2, "gemm_cat parity");

        let cparts = [
            ConvPart { buf: gb0.raw(), channels: 32, at: ConvInput { offset: 0, n_stride: 32 * 1600 } },
            ConvPart { buf: gb1.raw(), channels: 32, at: ConvInput { offset: 0, n_stride: 32 * 1600 } },
        ];
        let gc_s = up_dt(&ctx, &vec![f32::NAN; 32 * 1600], DType::F16);
        check_3modes(
            "conv2d_cat 1x1",
            &["BM=32", "BN=32"],
            Box::new(|| {
                conv::conv2d_cat(&ctx, &d_pw, &cparts, ga.raw(), Some(gbias.raw()), gc_s.raw()).unwrap();
            }),
        );
        assert_slice_close(&gc_s.to_vec().unwrap(), &want_pw, 2e-2, 2e-2, "conv2d_cat 1x1 parity");

        let [p0_b2, p1_b2, y_b2] =
            [2 * 32 * 1600; 3].map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        let parts_b2 = [
            ConvPart { buf: p0_b2.raw(), channels: 32, at: ConvInput { offset: 0, n_stride: 32 * 1600 } },
            ConvPart { buf: p1_b2.raw(), channels: 32, at: ConvInput { offset: 0, n_stride: 32 * 1600 } },
        ];
        let d_b2 = cdesc([2, 64, 40, 40, 32, 1], p1, si, DType::F16);
        let (_, ops) = trace_ops(&ctx, || {
            conv::conv2d_cat(&ctx, &d_b2, &parts_b2, ga.raw(), Some(gbias.raw()), y_b2.raw()).unwrap()
        });
        check_spec(&ops, "coop_gemm_cat", &["BM=32", "BN=128"], "cat 1x1 b2");

        let (c0_v, c1_v, w3_v) = (
            rand_dt(16 * 1600, 0.25, DType::F16, &mut rng),
            rand_dt(16 * 1600, 0.25, DType::F16, &mut rng),
            rand_dt(32 * 32 * 9, 0.25, DType::F16, &mut rng),
        );
        let mut cat_x3 = c0_v.clone();
        cat_x3.extend_from_slice(&c1_v);
        let d_s1 = cdesc([1, 32, 40, 40, 32, 1], s1, si, DType::F16);
        let (want_s1, _, _) = cpu_conv(&d_s1, &cat_x3, &w3_v, &bias_v, None);
        let [gc0, gc1, gw3, gy3] =
            [&c0_v[..], &c1_v, &w3_v, &vec![f32::NAN; 32 * 1600]].map(|v| up_dt(&ctx, v, DType::F16));
        let ps1 = [
            ConvPart { buf: gc0.raw(), channels: 16, at: ConvInput { offset: 0, n_stride: 16 * 1600 } },
            ConvPart { buf: gc1.raw(), channels: 16, at: ConvInput { offset: 0, n_stride: 16 * 1600 } },
        ];
        check_3modes(
            "conv2d_cat 3x3",
            &["BM=32", "BN=32"],
            Box::new(|| {
                conv::conv2d_cat(&ctx, &d_s1, &ps1, gw3.raw(), Some(gbias.raw()), gy3.raw()).unwrap();
            }),
        );
        assert_slice_close(&gy3.to_vec().unwrap(), &want_s1, 2e-2, 2e-2, "conv2d_cat 3x3 parity");

        let [sp0, sp1, spw, spy] = [128 * 6400, 128 * 6400, 32 * 256 * 9, 32 * 6400]
            .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        let pspl = [
            ConvPart { buf: sp0.raw(), channels: 128, at: ConvInput { offset: 0, n_stride: 128 * 6400 } },
            ConvPart { buf: sp1.raw(), channels: 128, at: ConvInput { offset: 0, n_stride: 128 * 6400 } },
        ];
        let d_sp = cdesc([1, 256, 80, 80, 32, 1], s1, si, DType::F16);
        let (_, ops) = trace_ops(&ctx, || {
            conv::conv2d_cat(&ctx, &d_sp, &pspl, spw.raw(), Some(gbias.raw()), spy.raw()).unwrap()
        });
        check_spec(&ops, "coop_gemm_cat", &["BM=32", "BN=128", "SPLIT=1"], "cat 3x3 split");
        check_spec(&ops, "conv_split_finish", &["S=8"], "cat 3x3 split");
    }
}

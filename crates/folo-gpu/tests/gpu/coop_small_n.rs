//! Parity and dispatch tests for `coop` small-`N` batched tile selection, split-K thresholds, and zero-permute
//! `dx` weight loading on a private Tensor Core `GpuContext`.

use folo_core::rng::Rng;
use folo_gpu::kernels::conv::{self, Conv2dDesc, Up2xDesc};
use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuTensor, UnaryOp};

use super::{TEST_LOCK, assert_slice_close, private_coop_ctx, trace_ops};

fn cpu_conv_ref(
    d: &Conv2dDesc,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    g: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ((oh, ow), (kh, kw), (sh, sw)) = (d.output().unwrap(), d.win.kernel, d.win.stride);
    let ((ph, pw), (dh, dw), cg, cog) =
        (d.win.padding, d.win.dilation, d.c_in / d.groups, d.c_out / d.groups);
    let (per_co, hw_out) = (cg * kh * kw, oh * ow);
    let cos =
        d.c_out.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()).min(d.c_out).max(1));
    let mut gw = vec![0.0f64; w.len()];
    let parts: Vec<_> = std::thread::scope(|scope| {
        let hs: Vec<_> = gw
            .chunks_mut(cos * per_co)
            .enumerate()
            .map(|(t, gwc)| {
                scope.spawn(move || {
                    let (c0, c1) = (t * cos, ((t + 1) * cos).min(d.c_out));
                    let (mut yp, mut gxp) = (vec![0.0f32; d.n * (c1 - c0) * hw_out], vec![0.0f64; x.len()]);
                    for n in 0..d.n {
                        for (off, &bv) in b[c0..c1].iter().enumerate() {
                            let (co, g0) = (c0 + off, ((c0 + off) / cog) * cg);
                            let (go, yo, wb) =
                                ((n * d.c_out + co) * hw_out, (n * (c1 - c0) + off) * hw_out, off * per_co);
                            for p in 0..hw_out {
                                let (oy, ox, mut acc, gv) = (p / ow, p % ow, bv as f64, g[go + p] as f64);
                                for k in 0..kh * kw {
                                    let (ky, kx) = (k / kw, k % kw);
                                    let iy = (oy * sh + ky * dh) as isize - ph as isize;
                                    let ix = (ox * sw + kx * dw) as isize - pw as isize;
                                    if (0..d.h as isize).contains(&iy) && (0..d.w as isize).contains(&ix) {
                                        for ci in 0..cg {
                                            let xi = ((n * d.c_in + g0 + ci) * d.h + iy as usize) * d.w
                                                + ix as usize;
                                            let (wr, wi) = (
                                                (ci * kh + ky) * kw + kx,
                                                co * per_co + (ci * kh + ky) * kw + kx,
                                            );
                                            acc += x[xi] as f64 * w[wi] as f64;
                                            gxp[xi] += gv * w[wi] as f64;
                                            gwc[wb + wr] += gv * x[xi] as f64;
                                        }
                                    }
                                }
                                yp[yo + p] = acc as f32;
                            }
                        }
                    }
                    (c0, c1, yp, gxp)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut y, mut gx) = (vec![0.0f32; d.n * d.c_out * hw_out], vec![0.0f64; x.len()]);
    for (c0, c1, yp, gxp) in &parts {
        for n in 0..d.n {
            y[(n * d.c_out + c0) * hw_out..(n * d.c_out + c1) * hw_out]
                .copy_from_slice(&yp[n * (c1 - c0) * hw_out..(n + 1) * (c1 - c0) * hw_out]);
        }
        gx.iter_mut().zip(gxp).for_each(|(a, &v)| *a += v);
    }
    (y, gx.into_iter().map(|v| v as f32).collect(), gw.into_iter().map(|v| v as f32).collect())
}

fn cdesc(
    [n, c_in, h, w, c_out, groups]: [usize; 6],
    win: Window2d,
    act: UnaryOp,
    dtype: DType,
) -> Conv2dDesc {
    Conv2dDesc { n, c_in, h, w, c_out, groups, win, act, dtype }
}
fn upload_dt(ctx: &GpuContext, data: &[f32], dt: DType) -> GpuTensor {
    let t = GpuTensor::from_slice(ctx, data, &[data.len()]).unwrap();
    if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
}
fn rand_vec_dt(len: usize, lo: f32, hi: f32, dt: DType, rng: &mut Rng) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let v = rng.uniform(lo, hi);
            if dt == DType::F16 { half::f16::from_f32(v).to_f32() } else { v }
        })
        .collect()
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
        ([1, 128, 4, 4, 128, 1], s1, f16),
        ([8, 128, 4, 4, 128, 1], s1, f16),
        ([1, 128, 2, 2, 128, 1], s1, f16),
        ([8, 128, 2, 2, 128, 1], s1, f16),
        ([8, 16, 4, 4, 16, 1], s1, f16),
        ([8, 16, 8, 8, 16, 1], s1, f16),
        ([8, 32, 4, 4, 32, 1], s1, f16),
        ([8, 64, 4, 4, 128, 1], p1, f16),
        ([16, 128, 2, 2, 64, 1], p1, f16),
        ([8, 64, 8, 8, 128, 1], s2, f16),
        ([8, 128, 4, 4, 128, 1], s2, f16),
        ([4, 64, 16, 16, 64, 1], s1, f16),
        ([4, 128, 8, 8, 128, 1], s1, f16),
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
        let x = rand_vec_dt(n * ci * h * w, -0.5, 0.5, dt, &mut rng);
        let wt = rand_vec_dt(co * (ci / g) * win.kernel.0 * win.kernel.1, -0.5, 0.5, dt, &mut rng);
        let bias = rand_vec_dt(co, -0.5, 0.5, dt, &mut rng);
        let grad = rand_vec_dt(n * co * oh * ow, -0.5, 0.5, dt, &mut rng);
        let (wy, wdx, wdw) = cpu_conv_ref(&d, &x, &wt, &bias, &grad);
        let (gx, gw, gb, gg) = (
            upload_dt(&ctx, &x, dt),
            upload_dt(&ctx, &wt, dt),
            upload_dt(&ctx, &bias, dt),
            upload_dt(&ctx, &grad, dt),
        );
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
fn coop_tile_selection_zero_permute_dx_and_split_threshold() {
    let _lk = TEST_LOCK.read().unwrap();
    use CoopConfig as C;
    for (m, n, b, want) in [
        (16, 4, 8, C::C16X32),
        (16, 16, 16, C::C16X32),
        (16, 64, 8, C::C16X64),
        (32, 16, 8, C::C32X32),
        (32, 64, 8, C::C32X64),
        (128, 4, 16, C::C32X32),
        (128, 16, 8, C::C32X32),
        (128, 64, 8, C::C32X64),
        (128, 400, 1, C::C32X32),
        (384, 400, 1, C::C32X32),
        (512, 400, 1, C::C32X32),
        (128, 1600, 1, C::C32X64),
        (256, 1600, 1, C::C32X64),
        (128, 400, 16, C::C64X64),
        (384, 400, 16, C::C64X64),
        (128, 6400, 16, C::C64X128),
    ] {
        assert_eq!(coop::pick_config_conv_batched(m, n, b), want);
    }
    let Some((ctx, _guard)) = private_coop_ctx() else { return };
    let s1 = Window2d::square(3, 1, 1);
    for (n, ci, h, w, co, wbm, wbn, wsplit) in [
        (1, 256, 2, 2, 256, 32, 32, false),
        (1, 128, 4, 4, 128, 32, 32, false),
        (8, 128, 4, 4, 128, 32, 32, true),
        (8, 64, 8, 8, 64, 32, 64, true),
        (8, 16, 4, 4, 16, 16, 32, false),
        (1, 64, 20, 20, 128, 32, 32, true),
    ] {
        let d = cdesc([n, ci, h, w, co, 1], s1, UnaryOp::Identity, DType::F16);
        let [x, wt, y] = [n * ci * h * w, co * ci * 9, n * co * h * w]
            .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        let (_, fwd) = trace_ops(&ctx, || conv::conv2d(&ctx, &d, x.raw(), wt.raw(), None, y.raw()).unwrap());
        assert!(!(n == 1 && co * h * w < 8_000) || !fwd.iter().any(|o| o.name == "conv_split_finish"));
        let (_, dx) =
            trace_ops(&ctx, || conv::conv2d_backward_input(&ctx, &d, y.raw(), wt.raw(), x.raw()).unwrap());
        assert!(!dx.iter().any(|o| o.name == "permute"));
        let op = dx.iter().find(|o| o.name == "coop_gemm").expect("expected coop_gemm in dx");
        assert!(
            op.spec.contains("DX_DIRECT_W=1")
                && op.spec.contains(&format!("BM={wbm}"))
                && op.spec.contains(&format!("BN={wbn}"))
                && dx.iter().any(|o| o.name == "conv_split_finish") == wsplit
        );
    }
}

#[test]
fn coop_p5_bk16_single_buf_and_thin_bypass_parity_vs_cpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((ctx, _guard)) = private_coop_ctx() else { return };
    let (s1, s2, p1) = (Window2d::square(3, 1, 1), Window2d::square(3, 2, 1), Window2d::square(1, 1, 0));
    let (si, id) = (UnaryOp::Silu, UnaryOp::Identity);
    let cases = [
        ([1, 768, 20, 20, 384, 1], p1, si, "coop_gemm", &["BM=32", "BN=32", "DOUBLE_BUF=1"][..]),
        ([1, 256, 40, 40, 128, 1], p1, si, "coop_gemm", &["BM=32", "BN=64", "DOUBLE_BUF=1"][..]),
        ([1, 12, 32, 32, 32, 1], p1, si, "coop_gemm", &["BK=16", "DOUBLE_BUF=0"][..]),
        ([16, 12, 32, 32, 16, 1], p1, si, "coop_gemm", &["BK=16", "DOUBLE_BUF=0"][..]),
        ([1, 16, 20, 20, 32, 1], p1, id, "coop_gemm", &["BK=16", "DOUBLE_BUF=0"][..]),
        ([1, 32, 20, 20, 384, 1], s1, si, "coop_gemm", &["BM=32", "BN=32", "FAST_DIV9=1"][..]),
        ([1, 144, 20, 20, 384, 1], s1, si, "coop_gemm", &["BM=64", "BN=64", "FAST_DIV9=1"][..]),
        ([16, 32, 16, 16, 64, 1], s1, si, "coop_gemm", &["FAST_DIV9=1"][..]),
        ([1, 19, 13, 15, 29, 1], s1, id, "coop_gemm", &["FAST_DIV9=1"][..]),
        ([16, 16, 16, 16, 32, 1], s2, id, "coop_gemm", &["FAST_DIV9=1"][..]),
        ([1, 3, 48, 64, 16, 1], s2, si, "coop_gemm", &["DOUBLE_BUF=0", "FAST_DIV9=1"][..]),
        ([1, 3, 256, 256, 16, 1], s2, si, "coop_gemm", &["DOUBLE_BUF=0", "FAST_DIV9=1"][..]),
        ([1, 16, 64, 64, 8, 1], s1, si, "conv_halo_silu", &["MODE=2"][..]),
        ([4, 16, 64, 64, 8, 1], s1, si, "conv_halo_silu", &["MODE=2"][..]),
        ([2, 8, 64, 64, 16, 1], s1, si, "conv_halo_silu", &["MODE=2"][..]),
    ];
    let _ng = folo_core::no_grad();
    for (i, &(dims, win, act, wk, wspecs)) in cases.iter().enumerate() {
        let [n, ci, h, w, co, _] = dims;
        let (d, mut rng) = (cdesc(dims, win, act, DType::F16), Rng::seed(9000 + i as u64));
        let (oh, ow) = d.output().unwrap();
        let x = rand_vec_dt(n * ci * h * w, -0.25, 0.25, DType::F16, &mut rng);
        let wt = rand_vec_dt(co * ci * win.kernel.0 * win.kernel.1, -0.25, 0.25, DType::F16, &mut rng);
        let bias = rand_vec_dt(co, -0.25, 0.25, DType::F16, &mut rng);
        let (mut wy, _, _) = cpu_conv_ref(&d, &x, &wt, &bias, &vec![0.0f32; n * co * oh * ow]);
        if act == UnaryOp::Silu {
            wy.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
        }
        let [gx, gw, gb, gy] =
            [&x[..], &wt, &bias, &vec![f32::NAN; wy.len()]].map(|v| upload_dt(&ctx, v, DType::F16));
        let (_, ops) =
            trace_ops(&ctx, || conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap());
        let op = ops.iter().find(|o| o.name == wk).unwrap_or_else(|| panic!("case {i} expected {wk}"));
        assert!(wspecs.iter().all(|s| op.spec.contains(s)), "case {i} spec `{}` missing {wspecs:?}", op.spec);
        assert_slice_close(&gy.to_vec().unwrap(), &wy, 2e-2, 2e-2, &format!("case {i}"));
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
    let (s1, s2, p1) = (Window2d::square(3, 1, 1), Window2d::square(3, 2, 1), Window2d::square(1, 1, 0));
    let si = UnaryOp::Silu;

    let check_spec = |ops: &[folo_gpu::TracedOp], name: &str, want: &[&str], label: &str| {
        let op = ops.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("{label}: missing {name}"));
        assert!(
            want.iter().all(|s| op.spec.split_whitespace().any(|tok| tok == *s)),
            "{label}: spec `{}` missing {want:?}",
            op.spec
        );
    };
    let trace_zero = |dims: [usize; 6], win: Window2d| {
        let [n, ci, h, w, co, g] = dims;
        let d = cdesc(dims, win, si, DType::F16);
        let (oh, ow) = d.output().unwrap();
        let [gx, gw, gb, gy] =
            [n * ci * h * w, co * (ci / g) * win.kernel.0 * win.kernel.1, co, n * co * oh * ow]
                .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        trace_ops(&ctx, || conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap()).1
    };

    // Default (opt-in off) and training forward (grad enabled) both keep the wide tiles.
    let guard_cases = [
        ([1, 32, 40, 40, 32, 1], s1, &["BM=32", "BN=128"][..]),
        ([1, 32, 80, 80, 16, 1], s1, &["BM=16", "BN=256"][..]),
        ([1, 16, 40, 40, 16, 1], p1, &["BM=16", "BN=256", "BK=16"][..]),
    ];
    ctx.set_experimental_short_conv_tiles(false);
    folo_core::with_no_grad(|| {
        for (i, &(dims, win, want)) in guard_cases.iter().enumerate() {
            check_spec(&trace_zero(dims, win), "coop_gemm", want, &format!("default {i}"));
        }
    });
    ctx.set_experimental_short_conv_tiles(true);
    folo_core::with_grad(|| {
        for (i, &(dims, win, want)) in guard_cases.iter().enumerate() {
            check_spec(&trace_zero(dims, win), "coop_gemm", want, &format!("grad-enabled {i}"));
        }
    });

    // Opt-in under no_grad(): eligible batch-1 1x1 and 3x3 s1 layers shorten and match the CPU reference.
    let _ng = folo_core::no_grad();
    let opt_in_cases = [
        ([1, 32, 40, 40, 32, 1], s1, &["BM=32", "BN=32", "DOUBLE_BUF=1", "FAST_DIV9=1"][..]),
        ([1, 64, 40, 40, 32, 1], s1, &["BM=32", "BN=32", "SPLIT=1"][..]),
        ([1, 64, 40, 40, 32, 1], p1, &["BM=32", "BN=32", "DOUBLE_BUF=1"][..]),
        ([1, 16, 80, 80, 32, 1], s1, &["BM=32", "BN=64", "DOUBLE_BUF=1"][..]),
        ([1, 32, 80, 80, 16, 1], s1, &["BM=16", "BN=64", "DOUBLE_BUF=1"][..]),
        ([1, 16, 40, 40, 16, 1], p1, &["BM=16", "BN=32", "BK=16", "DOUBLE_BUF=0"][..]),
        ([1, 16, 80, 80, 16, 1], p1, &["BM=16", "BN=64", "BK=16", "DOUBLE_BUF=0"][..]),
    ];
    for (i, &(dims, win, want)) in opt_in_cases.iter().enumerate() {
        let [n, ci, h, w, co, _] = dims;
        let (d, mut rng) = (cdesc(dims, win, si, DType::F16), Rng::seed(9500 + i as u64));
        let (oh, ow) = d.output().unwrap();
        let x = rand_vec_dt(n * ci * h * w, -0.25, 0.25, DType::F16, &mut rng);
        let wt = rand_vec_dt(co * ci * win.kernel.0 * win.kernel.1, -0.25, 0.25, DType::F16, &mut rng);
        let bias = rand_vec_dt(co, -0.25, 0.25, DType::F16, &mut rng);
        let (mut wy, _, _) = cpu_conv_ref(&d, &x, &wt, &bias, &vec![0.0f32; n * co * oh * ow]);
        wy.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
        let [gx, gw, gb, gy] =
            [&x[..], &wt, &bias, &vec![f32::NAN; wy.len()]].map(|v| upload_dt(&ctx, v, DType::F16));
        let (_, ops) =
            trace_ops(&ctx, || conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap());
        check_spec(&ops, "coop_gemm", want, &format!("opt-in {i}"));
        if want.contains(&"SPLIT=1") {
            check_spec(&ops, "conv_split_finish", &["S=2"], &format!("opt-in split {i}"));
        }
        assert_slice_close(&gy.to_vec().unwrap(), &wy, 2e-2, 2e-2, &format!("opt-in {i}"));
    }

    // Batch > 1 (including 16x6400 B2), grouped convs, stride-2, and split-K boundary mismatches stay wide.
    for (label, dims, win, want, split_want) in [
        ("batch4", [4, 32, 40, 40, 24, 1], s1, &["BM=32", "BN=128"][..], None),
        ("16x6400 B2", [2, 32, 80, 80, 16, 1], s1, &["BM=16", "BN=256"][..], None),
        ("grouped", [1, 32, 40, 40, 64, 2], s1, &["BM=32", "BN=128"][..], None),
        ("stride2", [1, 3, 48, 64, 16, 1], s2, &["BM=16", "BN=256"][..], None),
        ("split-k mismatch", [1, 256, 80, 80, 32, 1], s1, &["BM=32", "BN=128", "SPLIT=1"][..], Some("S=8")),
    ] {
        let ops = trace_zero(dims, win);
        check_spec(&ops, "coop_gemm", want, label);
        if let Some(sw) = split_want {
            check_spec(&ops, "conv_split_finish", &[sw], label);
        }
    }

    // Input gradients stay wide even under opt-in + no_grad(), including conv2d_up2x_backward_input.
    let d_dx = cdesc([1, 32, 40, 40, 32, 1], s1, UnaryOp::Identity, DType::F16);
    let [gg, gw, gx] =
        [32 * 40 * 40, 32 * 32 * 9, 32 * 40 * 40].map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
    let (_, dx_ops) =
        trace_ops(&ctx, || conv::conv2d_backward_input(&ctx, &d_dx, gg.raw(), gw.raw(), gx.raw()).unwrap());
    check_spec(&dx_ops, "coop_gemm", &["BM=32", "BN=128"], "conv2d_backward_input");

    for (label, u, want_coop, want_split) in [
        (
            "up2x_dx B1 Cin32 Cout144 80x80",
            Up2xDesc { n: 1, c_in: 32, h: 80, w: 80, c_out: 144, dtype: DType::F16 },
            &["BM=32", "BN=128", "SPLIT=1"][..],
            Some("S=8"),
        ),
        (
            "up2x_dx B1 Cin32 Cout16 40x40",
            Up2xDesc { n: 1, c_in: 32, h: 40, w: 40, c_out: 16, dtype: DType::F16 },
            &["BM=32", "BN=128"][..],
            None,
        ),
    ] {
        let [grad, wt, out] = [u.n * u.c_out * 4 * u.h * u.w, u.c_out * u.c_in * 9, u.n * u.c_in * u.h * u.w]
            .map(|l| GpuTensor::zeros(&ctx, &[l], DType::F16).unwrap());
        let (_, ops) = trace_ops(&ctx, || {
            conv::conv2d_up2x_backward_input(&ctx, u, grad.raw(), wt.raw(), out.raw()).unwrap()
        });
        check_spec(&ops, "coop_gemm", want_coop, label);
        if let Some(sw) = want_split {
            check_spec(&ops, "conv_split_finish", &[sw], label);
        }
    }
}

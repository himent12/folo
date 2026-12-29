//! GPU integration tests for differentiable WebGPU-portable 2-D bilinear point sampling
//! (`folo_gpu::try_bilinear_pts_sample`).

use std::collections::HashSet;

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{set_storage_preflight_cap, try_bilinear_pts_sample};

use super::{
    PoisonGuard, TEST_LOCK, assert_modified_in_place, assert_nan_pattern_matches, assert_ops,
    assert_registered, assert_slice_close, check_nan_grads, check_replay, dev_unif, f32_bits, f32s, full_on,
    gpu_finite_diff_sampled, gpu_vec, leaf, leaf_vec, measure_vram_delta, private_dev_with_buffers,
    private_no_f16_dev, rounded, to_dev, zeros_on,
};

struct PreflightCapGuard(Option<u64>);
impl PreflightCapGuard {
    fn set(cap: u64) -> Self {
        Self(set_storage_preflight_cap(Some(cap)))
    }
}
impl Drop for PreflightCapGuard {
    fn drop(&mut self) {
        set_storage_preflight_cap(self.0);
    }
}

fn unfused_bilinear_pts_ref(feat: &Tensor, px: &Tensor, py: &Tensor, stride: f32, pts: usize) -> Tensor {
    let (b, c, h, w) = feat.dims4().unwrap();
    let (_, m) = px.dims2().unwrap();
    let k = m / pts;
    let feat_f32 = if feat.dtype() == DType::F32 { feat.clone() } else { feat.to_dtype(DType::F32).unwrap() };
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let gx = px.div_scalar(stride).unwrap().sub_scalar(0.5).unwrap().clamp(0.0, max_x).unwrap();
    let gy = py.div_scalar(stride).unwrap().sub_scalar(0.5).unwrap().clamp(0.0, max_y).unwrap();
    let (x0_f, y0_f, idx_4) = with_no_grad(|| {
        let x0_f = gx.floor().unwrap();
        let y0_f = gy.floor().unwrap();
        let x1_f = x0_f.add_scalar(1.0).unwrap().clamp(0.0, max_x).unwrap();
        let y1_f = y0_f.add_scalar(1.0).unwrap().clamp(0.0, max_y).unwrap();
        let wf = w as f32;
        let y0_row = y0_f.mul_scalar(wf).unwrap();
        let y1_row = y1_f.mul_scalar(wf).unwrap();
        let i00 = y0_row.add(&x0_f).unwrap().to_dtype(DType::U32).unwrap();
        let i01 = y0_row.add(&x1_f).unwrap().to_dtype(DType::U32).unwrap();
        let i10 = y1_row.add(&x0_f).unwrap().to_dtype(DType::U32).unwrap();
        let i11 = y1_row.add(&x1_f).unwrap().to_dtype(DType::U32).unwrap();
        (x0_f, y0_f, Tensor::cat(&[&i00, &i01, &i10, &i11], 1).unwrap())
    });
    let wx1 = gx.sub(&x0_f).unwrap();
    let wy1 = gy.sub(&y0_f).unwrap();
    let wx0 = wx1.rsub_scalar(1.0).unwrap();
    let wy0 = wy1.rsub_scalar(1.0).unwrap();
    let weights = Tensor::stack(
        &[&wy0.mul(&wx0).unwrap(), &wy0.mul(&wx1).unwrap(), &wy1.mul(&wx0).unwrap(), &wy1.mul(&wx1).unwrap()],
        1,
    )
    .unwrap()
    .unsqueeze(1)
    .unwrap();
    let idx_exp = idx_4.unsqueeze(1).unwrap().broadcast_to([b, c, 4 * m]).unwrap().contiguous().unwrap();
    let gathered =
        feat_f32.reshape([b, c, h * w]).unwrap().gather(2, &idx_exp).unwrap().reshape([b, c, 4, m]).unwrap();
    let sampled = gathered.mul(&weights).unwrap().sum(2, false).unwrap();
    sampled
        .reshape([b, c, k, pts])
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape([b, k, c * pts])
        .unwrap()
}

fn make_coords_with_edges(
    b: usize,
    m: usize,
    h: usize,
    w: usize,
    stride: f32,
    rng: &mut Rng,
) -> (Tensor, Tensor) {
    let max_px = (w as f32) * stride;
    let max_py = (h as f32) * stride;
    let mut px_v = Vec::with_capacity(b * m);
    let mut py_v = Vec::with_capacity(b * m);
    for i in 0..b * m {
        let (x, y) = match i % 13 {
            0 => (-4.0, -4.0),
            1 => (max_px + 8.0, max_py + 8.0),
            2 => (0.5 * stride, 0.5 * stride), // exact raw == 0.0 boundary
            3 => ((w as f32 - 0.5) * stride, (h as f32 - 0.5) * stride), // exact raw == max boundary
            4 => (0.0, max_py),
            5 => (max_px, 0.0),
            6 => (f32::NEG_INFINITY, rng.uniform(0.0, max_py)),
            7 => (rng.uniform(0.0, max_px), f32::INFINITY),
            _ => (rng.uniform(-2.0, max_px + 2.0), rng.uniform(-2.0, max_py + 2.0)),
        };
        px_v.push(x);
        py_v.push(y);
    }
    (Tensor::from_vec(px_v, [b, m]).unwrap(), Tensor::from_vec(py_v, [b, m]).unwrap())
}

#[test]
fn bilinear_pts_parity_dtypes_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, has_f16) = (Rng::seed(5610), ctx.caps().shader_f16);

    // 1. F32, F16, and mixed-dtype forward + backward parity across DIRECT, DIRECT+C4, BUCKETED, 1x1, and pts=1/9.
    let combos: &[(DType, DType)] = if has_f16 {
        &[
            (DType::F32, DType::F32),
            (DType::F16, DType::F16),
            (DType::F16, DType::F32),
            (DType::F32, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32)]
    };
    let shapes: &[(usize, usize, usize, usize, usize, usize, f32)] = &[
        (2, 8, 6, 7, 5, 9, 8.0),      // DIRECT small
        (2, 16, 40, 40, 17, 9, 16.0), // DIRECT + C4 (HW=1600 <= 2048)
        (1, 8, 50, 50, 11, 9, 8.0),   // BUCKETED (HW=2500 > 2048)
        (1, 4, 1, 1, 4, 9, 32.0),     // 1x1 heavy collision
        (2, 6, 5, 4, 13, 1, 1.0),     // general pts=1 -> [B, M, C]
    ];
    for &(f_dt, u_dt) in combos {
        let all_f32 = f_dt == DType::F32 && u_dt == DType::F32;
        let (ft, dft, dct) = if all_f32 { (2e-5, 1e-4, 1e-4) } else { (1e-4, 3e-2, 5e-3) };
        for &(b, c, h, w, k, pts, stride) in shapes {
            if !all_f32 && h * w > 1600 {
                continue;
            }
            let f_cpu = Tensor::rand_uniform([b, c, h, w], -1.5, 1.5, &mut rng);
            let (px_cpu, py_cpu) = make_coords_with_edges(b, k * pts, h, w, stride, &mut rng);
            let u_cpu = Tensor::rand_uniform([b, k, c * pts], -1.0, 1.0, &mut rng);

            let (fr, pxr, pyr) = (
                rounded(&f_cpu, f_dt).detach().requires_grad_(),
                px_cpu.detach().requires_grad_(),
                py_cpu.detach().requires_grad_(),
            );
            let yr = unfused_bilinear_pts_ref(&fr, &pxr, &pyr, stride, pts);
            let gr = yr.backward_with(&rounded(&u_cpu, u_dt)).unwrap();

            let (fg, pxg, pyg) =
                (leaf(&f_cpu, dev, f_dt), leaf(&px_cpu, dev, DType::F32), leaf(&py_cpu, dev, DType::F32));
            let yg = try_bilinear_pts_sample(&fg, &pxg, &pyg, stride, pts).unwrap().unwrap();
            assert_eq!((yg.dtype(), yg.dims()), (DType::F32, &[b, k, c * pts][..]));
            let gg = yg.backward_with(&to_dev(&u_cpu, dev, u_dt)).unwrap();
            let (dfg, dpxg, dpyg) = (gg.get(&fg).unwrap(), gg.get(&pxg).unwrap(), gg.get(&pyg).unwrap());
            assert_eq!((dfg.dtype(), dpxg.dtype(), dpyg.dtype()), (f_dt, DType::F32, DType::F32));

            let tag = format!("b={b} c={c} {h}x{w} k={k} pts={pts} {f_dt:?}/{u_dt:?}");
            assert_slice_close(&f32s(&yg), &f32s(&yr), ft, ft, &format!("{tag} fwd"));
            assert_slice_close(&f32s(dfg), &f32s(gr.get(&fr).unwrap()), dft, dft, &format!("{tag} df"));
            assert_slice_close(&f32s(dpxg), &f32s(gr.get(&pxr).unwrap()), dct, dct, &format!("{tag} dpx"));
            assert_slice_close(&f32s(dpyg), &f32s(gr.get(&pyr).unwrap()), dct, dct, &format!("{tag} dpy"));
        }
    }

    // 2. Non-contiguous / offset-narrow feat, px, py, and upstream grad.
    {
        let (b, c, h, w, k, pts, stride) = (2usize, 8usize, 5usize, 6usize, 4usize, 9usize, 8.0f32);
        let m = k * pts;
        let f_cpu = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);
        let (px_cpu, py_cpu) = make_coords_with_edges(b, m, h, w, stride, &mut rng);
        let u_cpu = Tensor::rand_uniform([b, k, c * pts], -0.8, 0.8, &mut rng);

        let (fr, pxr, pyr) = (
            f_cpu.detach().requires_grad_(),
            px_cpu.detach().requires_grad_(),
            py_cpu.detach().requires_grad_(),
        );
        let yr = unfused_bilinear_pts_ref(&fr, &pxr, &pyr, stride, pts);
        let gr = yr.backward_with(&u_cpu).unwrap();

        let f_pad = Tensor::cat(&[&Tensor::zeros([1, c, h, w]), &f_cpu], 0).unwrap();
        let f_src = leaf(&f_pad.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32);
        let px_src = leaf(&Tensor::cat(&[&Tensor::zeros([b, 3]), &px_cpu], 1).unwrap(), dev, DType::F32);
        let py_src = leaf(&Tensor::cat(&[&Tensor::zeros([b, 2]), &py_cpu], 1).unwrap(), dev, DType::F32);
        let y_nc = try_bilinear_pts_sample(
            &f_src.transpose(2, 3).unwrap().narrow(0, 1, b).unwrap(),
            &px_src.narrow(1, 3, m).unwrap(),
            &py_src.narrow(1, 2, m).unwrap(),
            stride,
            pts,
        )
        .unwrap()
        .unwrap();
        let up_t = to_dev(&u_cpu.transpose(1, 2).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(1, 2)
            .unwrap();
        let g_nc = y_nc.backward_with(&up_t).unwrap();
        assert_slice_close(&f32s(&y_nc), &f32s(&yr), 2e-5, 2e-5, "nc fwd");
        assert_slice_close(
            &f32s(&g_nc.get(&f_src).unwrap().transpose(2, 3).unwrap().narrow(0, 1, b).unwrap()),
            &f32s(gr.get(&fr).unwrap()),
            5e-5,
            5e-5,
            "nc df",
        );
        assert_slice_close(
            &f32s(&g_nc.get(&px_src).unwrap().narrow(1, 3, m).unwrap()),
            &f32s(gr.get(&pxr).unwrap()),
            5e-5,
            5e-5,
            "nc dpx",
        );
        assert_slice_close(
            &f32s(&g_nc.get(&py_src).unwrap().narrow(1, 2, m).unwrap()),
            &f32s(gr.get(&pyr).unwrap()),
            5e-5,
            5e-5,
            "nc dpy",
        );
    }

    // 3. CPU returns Ok(None); `!shader_f16` device supports F32 & F16 feat/grad seamlessly.
    let f_cpu = Tensor::rand_uniform([2, 8, 4, 5], -1.0, 1.0, &mut rng).requires_grad_();
    let (px_cpu, py_cpu) = make_coords_with_edges(2, 27, 4, 5, 8.0, &mut rng);
    assert!(try_bilinear_pts_sample(&f_cpu, &px_cpu, &py_cpu, 8.0, 9).unwrap().is_none());
    if let Some((nf_dev, nf_ctx)) = private_no_f16_dev() {
        assert!(!nf_ctx.caps().shader_f16);
        let u_cpu = Tensor::rand_uniform([2, 3, 72], -0.8, 0.8, &mut rng);
        let (fr, pxr, pyr) = (
            rounded(&f_cpu, DType::F16).detach().requires_grad_(),
            px_cpu.detach().requires_grad_(),
            py_cpu.detach().requires_grad_(),
        );
        let yr = unfused_bilinear_pts_ref(&fr, &pxr, &pyr, 8.0, 9);
        let gr = yr.backward_with(&rounded(&u_cpu, DType::F16)).unwrap();
        let (f16, pxg, pyg) = (
            leaf(&f_cpu, nf_dev, DType::F16),
            leaf(&px_cpu, nf_dev, DType::F32),
            leaf(&py_cpu, nf_dev, DType::F32),
        );
        let y16 = try_bilinear_pts_sample(&f16, &pxg, &pyg, 8.0, 9).unwrap().unwrap();
        assert_eq!(y16.dtype(), DType::F32);
        let g16 = y16.backward_with(&to_dev(&u_cpu, nf_dev, DType::F16)).unwrap();
        assert_eq!(g16.get(&f16).unwrap().dtype(), DType::F16);
        assert_slice_close(&f32s(&y16), &f32s(&yr), 2e-4, 2e-4, "nof16 fwd");
        assert_slice_close(
            &f32s(g16.get(&f16).unwrap()),
            &f32s(gr.get(&fr).unwrap()),
            3e-2,
            3e-2,
            "nof16 df",
        );
        assert_slice_close(
            &f32s(g16.get(&pxg).unwrap()),
            &f32s(gr.get(&pxr).unwrap()),
            5e-3,
            5e-3,
            "nof16 dpx",
        );
        assert_slice_close(
            &f32s(g16.get(&pyg).unwrap()),
            &f32s(gr.get(&pyr).unwrap()),
            5e-3,
            5e-3,
            "nof16 dpy",
        );
        assert_registered(&nf_ctx, "bilinear_pts no_f16");
    }
    assert_registered(&ctx, "bilinear_pts parity");
}

#[test]
fn bilinear_pts_fd_edges_nan_poison_partial_grads_and_determinism() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(5620);

    // 1. GPU finite-difference check on feat, px, py (strictly interior non-integer coords).
    {
        let (b, c, h, w, k, pts, stride) = (2usize, 4usize, 6usize, 7usize, 3usize, 9usize, 8.0f32);
        let m = k * pts;
        let f_g = dev_unif([b, c, h, w], -0.8, 0.8, dev, DType::F32, &mut rng).requires_grad_();
        let mut px_v = Vec::with_capacity(b * m);
        let mut py_v = Vec::with_capacity(b * m);
        for _ in 0..b * m {
            let ix = (rng.next_u64() as usize % (w - 2)) as f32;
            let iy = (rng.next_u64() as usize % (h - 2)) as f32;
            px_v.push((ix + rng.uniform(0.2, 0.8) + 0.5) * stride);
            py_v.push((iy + rng.uniform(0.2, 0.8) + 0.5) * stride);
        }
        let px_g = leaf_vec(px_v, [b, m], dev, DType::F32);
        let py_g = leaf_vec(py_v, [b, m], dev, DType::F32);
        let wt = dev_unif([b, k, c * pts], -0.6, 0.6, dev, DType::F32, &mut rng);
        gpu_finite_diff_sampled(
            &[f_g, px_g, py_g],
            |xs| {
                try_bilinear_pts_sample(&xs[0], &xs[1], &xs[2], stride, pts)
                    .unwrap()
                    .unwrap()
                    .mul(&wt)
                    .unwrap()
            },
            Some(24),
            1e-2,
            "bilinear_pts fd",
        );
    }

    // 2. Partial requires_grad subsets + ModifiedInPlace + DeviceMismatch + InvalidArg + overflow.
    {
        let (b, c, h, w, k, pts, stride) = (2usize, 8usize, 5usize, 6usize, 3usize, 9usize, 8.0f32);
        let m = k * pts;
        let f_cpu = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);
        let (px_cpu, py_cpu) = make_coords_with_edges(b, m, h, w, stride, &mut rng);
        let u_cpu = Tensor::rand_uniform([b, k, c * pts], -0.8, 0.8, &mut rng);
        let (fr, pxr, pyr) = (
            f_cpu.detach().requires_grad_(),
            px_cpu.detach().requires_grad_(),
            py_cpu.detach().requires_grad_(),
        );
        let gr = unfused_bilinear_pts_ref(&fr, &pxr, &pyr, stride, pts).backward_with(&u_cpu).unwrap();
        let ug = to_dev(&u_cpu, dev, DType::F32);

        for (rf, rx, ry) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (false, true, true),
            (true, true, false),
            (true, false, true),
            (false, false, false),
        ] {
            let mk = |t: &Tensor, req: bool| {
                if req { leaf(t, dev, DType::F32) } else { to_dev(t, dev, DType::F32).detach() }
            };
            let (fg, pxg, pyg) = (mk(&f_cpu, rf), mk(&px_cpu, rx), mk(&py_cpu, ry));
            let y = try_bilinear_pts_sample(&fg, &pxg, &pyg, stride, pts).unwrap().unwrap();
            if !(rf || rx || ry) {
                assert!(!y.requires_grad());
                continue;
            }
            let gs = y.backward_with(&ug).unwrap();
            assert_eq!((gs.get(&fg).is_some(), gs.get(&pxg).is_some(), gs.get(&pyg).is_some()), (rf, rx, ry));
            if rf {
                assert_slice_close(
                    &f32s(gs.get(&fg).unwrap()),
                    &f32s(gr.get(&fr).unwrap()),
                    5e-5,
                    5e-5,
                    "p df",
                );
            }
            if rx {
                assert_slice_close(
                    &f32s(gs.get(&pxg).unwrap()),
                    &f32s(gr.get(&pxr).unwrap()),
                    5e-5,
                    5e-5,
                    "p dpx",
                );
            }
            if ry {
                assert_slice_close(
                    &f32s(gs.get(&pyg).unwrap()),
                    &f32s(gr.get(&pyr).unwrap()),
                    5e-5,
                    5e-5,
                    "p dpy",
                );
            }
        }

        let fg = leaf(&f_cpu, dev, DType::F32);
        let pxg = leaf(&px_cpu, dev, DType::F32);
        let pyg = leaf(&py_cpu, dev, DType::F32);
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &px_cpu, &pyg, stride, pts),
            Err(CoreError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &pxg, &py_cpu, stride, pts),
            Err(CoreError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &pxg, &pyg, stride, 0),
            Err(CoreError::InvalidArgument { .. })
        ));
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &pxg, &pyg, 0.0, pts),
            Err(CoreError::InvalidArgument { .. })
        ));
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &pxg, &pyg, -2.0, pts),
            Err(CoreError::InvalidArgument { .. })
        ));
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &pxg, &pyg, f32::NAN, pts),
            Err(CoreError::InvalidArgument { .. })
        ));

        // ModifiedInPlace on feat (when coords require grad) and on px/py (including narrow view!).
        assert_modified_in_place(
            &fg,
            &try_bilinear_pts_sample(&fg, &pxg, &pyg, stride, pts).unwrap().unwrap().sum_all().unwrap(),
        );
        let px_big = leaf(&Tensor::cat(&[&Tensor::zeros([b, 2]), &px_cpu], 1).unwrap(), dev, DType::F32);
        let px_n = px_big.narrow(1, 2, m).unwrap();
        let y_n = try_bilinear_pts_sample(&fg, &px_n, &pyg, stride, pts).unwrap().unwrap().sum_all().unwrap();
        assert_modified_in_place(&px_big, &y_n);

        // When coords are frozen (e.g. CDN), feat is NOT saved on tape (mutating feat in-place does not fail).
        let fg_cdn = leaf(&f_cpu, dev, DType::F32);
        let y_cdn = try_bilinear_pts_sample(&fg_cdn, &pxg.detach(), &pyg.detach(), stride, pts)
            .unwrap()
            .unwrap()
            .sum_all()
            .unwrap();
        with_no_grad(|| fg_cdn.copy_from(&fg_cdn.add_scalar(1.0).unwrap()).unwrap());
        assert!(y_cdn.backward().is_ok());

        // Exact folo-core NaN-coordinate parity (px=NaN, py=NaN, and both=NaN clamp cleanly to 0.0
        // with zero coord grad on the NaN axis while preserving the finite axis and d_feat).
        {
            let f_nan_c = Tensor::rand_uniform([1, 3, 3, 4], -1.2, 1.2, &mut rng);
            let mut px_nan_v = vec![12.0f32; 9];
            let mut py_nan_v = vec![10.0f32; 9];
            px_nan_v[1] = f32::NAN;
            py_nan_v[2] = f32::NAN;
            px_nan_v[3] = f32::NAN;
            py_nan_v[3] = f32::NAN;
            let px_nan_c = Tensor::from_vec(px_nan_v, [1, 9]).unwrap();
            let py_nan_c = Tensor::from_vec(py_nan_v, [1, 9]).unwrap();
            let u_nan_c = Tensor::rand_uniform([1, 1, 27], -0.8, 0.8, &mut rng);

            let (fr, pxr, pyr) = (
                f_nan_c.detach().requires_grad_(),
                px_nan_c.detach().requires_grad_(),
                py_nan_c.detach().requires_grad_(),
            );
            let yr = unfused_bilinear_pts_ref(&fr, &pxr, &pyr, 8.0, 9);
            let gr = yr.backward_with(&u_nan_c).unwrap();

            let (fg_n, pxg_n, pyg_n) = (
                leaf(&f_nan_c, dev, DType::F32),
                leaf(&px_nan_c, dev, DType::F32),
                leaf(&py_nan_c, dev, DType::F32),
            );
            let yg_n = try_bilinear_pts_sample(&fg_n, &pxg_n, &pyg_n, 8.0, 9).unwrap().unwrap();
            let gg_n = yg_n.backward_with(&to_dev(&u_nan_c, dev, DType::F32)).unwrap();
            assert_slice_close(&f32s(&yg_n), &f32s(&yr), 2e-5, 2e-5, "nan coord fwd");
            assert_slice_close(
                &f32s(gg_n.get(&fg_n).unwrap()),
                &f32s(gr.get(&fr).unwrap()),
                5e-5,
                5e-5,
                "nan coord df",
            );
            assert_slice_close(
                &f32s(gg_n.get(&pxg_n).unwrap()),
                &f32s(gr.get(&pxr).unwrap()),
                5e-5,
                5e-5,
                "nan coord dpx",
            );
            assert_slice_close(
                &f32s(gg_n.get(&pyg_n).unwrap()),
                &f32s(gr.get(&pyr).unwrap()),
                5e-5,
                5e-5,
                "nan coord dpy",
            );
            assert_eq!(f32s(gg_n.get(&pxg_n).unwrap())[1], 0.0);
            assert_eq!(f32s(gg_n.get(&pyg_n).unwrap())[2], 0.0);
            assert_eq!(f32s(gg_n.get(&pxg_n).unwrap())[3], 0.0);
            assert_eq!(f32s(gg_n.get(&pyg_n).unwrap())[3], 0.0);
        }

        // Real grad_out = NaN propagation across interior, clamped OOB, and singleton 1x1 axes.
        for &(h_n, w_n, px_vals, py_vals, tag) in &[
            (
                3usize,
                3usize,
                [10.0f32, -8.0, 14.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                [10.0f32, -8.0, 14.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                "grad_nan interior+oob",
            ),
            (
                1usize,
                1usize,
                [4.0f32, -4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
                [4.0f32, -4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
                "grad_nan singleton 1x1",
            ),
        ] {
            let f_c = Tensor::rand_uniform([1, 2, h_n, w_n], -1.0, 1.0, &mut rng);
            let px_c = Tensor::from_vec(px_vals.to_vec(), [1, 9]).unwrap();
            let py_c = Tensor::from_vec(py_vals.to_vec(), [1, 9]).unwrap();
            let mut u_v = vec![0.5f32; 18];
            u_v[0] = f32::NAN;
            u_v[1] = f32::NAN;
            let u_c = Tensor::from_vec(u_v, [1, 1, 18]).unwrap();

            let (fr, pxr, pyr) = (
                f_c.detach().requires_grad_(),
                px_c.detach().requires_grad_(),
                py_c.detach().requires_grad_(),
            );
            let yr = unfused_bilinear_pts_ref(&fr, &pxr, &pyr, 8.0, 9);
            let gr = yr.backward_with(&u_c).unwrap();

            let (fg_u, pxg_u, pyg_u) =
                (leaf(&f_c, dev, DType::F32), leaf(&px_c, dev, DType::F32), leaf(&py_c, dev, DType::F32));
            let yg_u = try_bilinear_pts_sample(&fg_u, &pxg_u, &pyg_u, 8.0, 9).unwrap().unwrap();
            let gg_u = yg_u.backward_with(&gpu_vec(f32s(&u_c), [1, 1, 18], dev, DType::F32)).unwrap();
            assert_nan_pattern_matches(&yg_u, &yr, 2e-5, 2e-5, tag);
            check_nan_grads(&gg_u, &gr, &[(&fg_u, &fr), (&pxg_u, &pxr), (&pyg_u, &pyr)], 5e-5, tag);
            assert!(f32s(gg_u.get(&pxg_u).unwrap())[0].is_nan());
            assert_eq!(f32s(gg_u.get(&pxg_u).unwrap())[1], 0.0);
            assert_eq!(f32s(gg_u.get(&pyg_u).unwrap())[1], 0.0);
        }

        // Documented finite-gradient scope on singleton 1x1 maps: DIRECT folds colliding duplicate tap
        // weights (`w_hit = 1.0`) before `fma(g, w_hit, acc)`, yielding exact `+Inf * 1.0 = +Inf`
        // rather than per-tap `0.0 * Inf = NaN` (whereas `NaN` upstream grads match identically above).
        {
            let f1 = leaf(&Tensor::from_vec(vec![0.5f32, -0.25], [1, 2, 1, 1]).unwrap(), dev, DType::F32);
            let px1 = leaf(&Tensor::from_vec(vec![4.0f32; 9], [1, 9]).unwrap(), dev, DType::F32);
            let py1 = leaf(&Tensor::from_vec(vec![4.0f32; 9], [1, 9]).unwrap(), dev, DType::F32);
            let mut u_inf = vec![0.0f32; 18];
            u_inf[0] = f32::INFINITY;
            let y1 = try_bilinear_pts_sample(&f1, &px1, &py1, 8.0, 9).unwrap().unwrap();
            let g1 = y1.backward_with(&gpu_vec(u_inf, [1, 1, 18], dev, DType::F32)).unwrap();
            let df1 = f32s(g1.get(&f1).unwrap());
            assert_eq!(df1[0], f32::INFINITY, "DIRECT folded 1x1 +Inf should be +Inf, got {:?}", df1);
            assert_eq!(df1[1], 0.0);
        }

        // Reverse-order AB-BA `Tensor::scale_many_` deadlock regression on GPU forward & backward.
        {
            use std::sync::mpsc;
            use std::time::Duration;

            let f_ab = to_dev(&f_cpu, dev, DType::F32).detach();
            let px_ab = to_dev(&px_cpu, dev, DType::F32).detach();
            let py_ab = to_dev(&py_cpu, dev, DType::F32).detach();
            let up_ab = to_dev(&u_cpu, dev, DType::F32).detach();
            let s1 = full_on([1], 1.0, DType::F32, dev).detach();
            let s2 = full_on([1], 1.0, DType::F32, dev).detach();
            let (tx_ab, rx_ab) = mpsc::channel();
            std::thread::spawn(move || {
                let (fw, pxw, pyw, upw) = (f_ab.clone(), px_ab.clone(), py_ab.clone(), up_ab.clone());
                let writer = std::thread::spawn(move || {
                    with_no_grad(|| {
                        for _ in 0..40 {
                            assert!(Tensor::scale_many_(&[&pyw, &pxw, &fw], &s1, &s2).unwrap());
                            assert!(Tensor::scale_many_(&[&fw, &pyw, &pxw, &upw], &s1, &s2).unwrap());
                        }
                    });
                });
                let (fl, pxl, pyl) = (f_ab.requires_grad_(), px_ab.requires_grad_(), py_ab.requires_grad_());
                for _ in 0..25 {
                    let y = try_bilinear_pts_sample(&fl, &pxl, &pyl, stride, pts).unwrap().unwrap();
                    match y.backward_with(&up_ab) {
                        Ok(gs) => {
                            assert!(
                                gs.get(&fl).is_some() && gs.get(&pxl).is_some() && gs.get(&pyl).is_some()
                            );
                        }
                        // Concurrent `scale_many_` bumps `storage_write_generation`; backward acquires all
                        // read locks deadlock-free and cleanly rejects the intervened write.
                        Err(CoreError::ModifiedInPlace { .. }) => {}
                        Err(e) => panic!("unexpected GPU AB-BA backward error: {e:?}"),
                    }
                }
                writer.join().unwrap();
                let _ = tx_ab.send(());
            });
            rx_ab
                .recv_timeout(Duration::from_secs(5))
                .expect("GPU AB-BA deadlock against reverse scale_many_");
        }

        // Zero-dim cases under PoisonGuard: B=0, C=0, K=0, H=0.
        let zf_c = zeros_on([1, 0, 3, 3], DType::F32, dev).requires_grad_();
        let zpx = leaf_vec(vec![8.0f32; 9], [1, 9], dev, DType::F32);
        let zpy = leaf_vec(vec![8.0f32; 9], [1, 9], dev, DType::F32);
        let zy_c = try_bilinear_pts_sample(&zf_c, &zpx, &zpy, 8.0, 9).unwrap().unwrap();
        assert_eq!(zy_c.dims(), &[1, 1, 0]);
        let zg_c = zy_c.backward_with(&zeros_on([1, 1, 0], DType::F32, dev)).unwrap();
        assert_eq!(
            (f32s(zg_c.get(&zpx).unwrap()), f32s(zg_c.get(&zpy).unwrap())),
            (vec![0.0; 9], vec![0.0; 9])
        );

        let zf_k = dev_unif([1, 2, 3, 3], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        let zpx_k = zeros_on([1, 0], DType::F32, dev).requires_grad_();
        let zpy_k = zeros_on([1, 0], DType::F32, dev).requires_grad_();
        let zy_k = try_bilinear_pts_sample(&zf_k, &zpx_k, &zpy_k, 8.0, 9).unwrap().unwrap();
        assert_eq!(zy_k.dims(), &[1, 0, 18]);
        let zg_k = zy_k.backward_with(&zeros_on([1, 0, 18], DType::F32, dev)).unwrap();
        assert_eq!(f32s(zg_k.get(&zf_k).unwrap()), vec![0.0; 18]);

        // Empty spatial map with non-empty output returns Ok(None) cleanly; overflow subproducts return Ok(None).
        let zf_hw = zeros_on([1, 2, 0, 3], DType::F32, dev);
        assert!(try_bilinear_pts_sample(&zf_hw, &zpx.detach(), &zpy.detach(), 8.0, 9).unwrap().is_none());
        let ovf_l = Tensor::zeros_with([2, 1, 0, 1], DType::F32, dev)
            .unwrap()
            .broadcast_to([2, usize::MAX, 0, 1])
            .unwrap();
        let zc2 = zeros_on([2, 0], DType::F32, dev);
        assert!(try_bilinear_pts_sample(&ovf_l, &zc2, &zc2, 8.0, 9).unwrap().is_none());
        let ovf_r = Tensor::zeros_with([0, 1, 1, 1], DType::F32, dev)
            .unwrap()
            .broadcast_to([0, usize::MAX / 2, 1, 1])
            .unwrap();
        let zc0 = zeros_on([0, 9], DType::F32, dev);
        assert!(try_bilinear_pts_sample(&ovf_r, &zc0, &zc0, 8.0, 9).unwrap().is_none());

        // Bitmap-only storage cap fallback: B=64, C=H=W=M=pts=1 -> feat/px/py/out are 256 B each (fit 512 B),
        // while even the R=1 occupancy bitmap is 64 * 1 * 1 * 16 = 1024 B > 512 B -> Ok(None).
        {
            let _cap = PreflightCapGuard::set(512);
            let f_bm = dev_unif([64, 1, 1, 1], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
            let px_bm = dev_unif([64, 1], 0.0, 1.0, dev, DType::F32, &mut rng);
            let py_bm = dev_unif([64, 1], 0.0, 1.0, dev, DType::F32, &mut rng);
            assert!(try_bilinear_pts_sample(&f_bm, &px_bm, &py_bm, 1.0, 1).unwrap().is_none());
            // Under no_grad (no bitmap needed), the same 256 B tensors succeed!
            assert!(
                with_no_grad(|| try_bilinear_pts_sample(&f_bm, &px_bm, &py_bm, 1.0, 1).unwrap()).is_some()
            );
        }
    }

    // 3. 16-replay bitwise determinism under heavy collisions (DIRECT 4x4 & BUCKETED 60x60).
    for &(h, w, k) in &[(4usize, 4usize, 64usize), (60, 60, 64)] {
        let f_cpu = Tensor::rand_uniform([2, 8, h, w], -1.0, 1.0, &mut rng);
        let (px_cpu, py_cpu) = make_coords_with_edges(2, k * 9, h, w, 8.0, &mut rng);
        let u_gpu = dev_unif([2, k, 72], -1.0, 1.0, dev, DType::F32, &mut rng);
        let mut hashes = HashSet::new();
        for _ in 0..16 {
            let fg = leaf(&f_cpu, dev, DType::F32);
            let pxg = leaf(&px_cpu, dev, DType::F32);
            let pyg = leaf(&py_cpu, dev, DType::F32);
            let gs = try_bilinear_pts_sample(&fg, &pxg, &pyg, 8.0, 9)
                .unwrap()
                .unwrap()
                .backward_with(&u_gpu)
                .unwrap();
            let mut bits = f32_bits(gs.get(&fg).unwrap());
            bits.extend(f32_bits(gs.get(&pxg).unwrap()));
            bits.extend(f32_bits(gs.get(&pyg).unwrap()));
            hashes.insert(bits);
        }
        assert_eq!(hashes.len(), 1, "expected 1/16 bit-exact replay for {h}x{w}");
    }

    // 4. Dispatch collapse, ForwardPlans replay, and tape VRAM savings (without poison_uninit noise).
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    {
        let (b, c, h, w, k) = (2usize, 16usize, 20usize, 20usize, 32usize);
        let fg = dev_unif([b, c, h, w], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        let pxg = dev_unif([b, k * 9], 0.0, 160.0, dev, DType::F32, &mut rng).requires_grad_();
        let pyg = dev_unif([b, k * 9], 0.0, 160.0, dev, DType::F32, &mut rng).requires_grad_();
        let ug = full_on([b, k, 9 * c], 1.0, DType::F32, dev);

        // Full (feat + px + py) -> 1 fwd, 3 compute dispatches + 1 bitmap clear (DIRECT skips d_feat clear).
        let y = assert_ops(&ctx, &["bilinear_pts_fwd"], "bpts fwd", || {
            try_bilinear_pts_sample(&fg, &pxg, &pyg, 8.0, 9).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &["bilinear_pts_bwd_coords", "clear", "bilinear_pts_bwd_mark", "bilinear_pts_bwd_accum"],
            "bpts bwd all",
            || y.backward_with(&ug).unwrap(),
        );

        // CDN-style (feat only, frozen coords) -> 1 fwd, 2 compute dispatches + 1 bitmap clear (skips bwd_coords).
        let y_cdn = assert_ops(&ctx, &["bilinear_pts_fwd"], "bpts cdn fwd", || {
            try_bilinear_pts_sample(&fg, &pxg.detach(), &pyg.detach(), 8.0, 9).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &["clear", "bilinear_pts_bwd_mark", "bilinear_pts_bwd_accum"],
            "bpts cdn bwd",
            || y_cdn.backward_with(&ug).unwrap(),
        );

        // Coords-only (frozen feat) -> 1 fwd, 1 bwd dispatch.
        let y_c = assert_ops(&ctx, &["bilinear_pts_fwd"], "bpts coords fwd", || {
            try_bilinear_pts_sample(&fg.detach(), &pxg, &pyg, 8.0, 9).unwrap().unwrap()
        });
        assert_ops(&ctx, &["bilinear_pts_bwd_coords"], "bpts coords bwd", || y_c.backward_with(&ug).unwrap());

        // ForwardPlans replay under no_grad (exact 1 dispatch).
        let (fd, pxd, pyd) = (fg.detach(), pxg.detach(), pyg.detach());
        let want = with_no_grad(|| try_bilinear_pts_sample(&fd, &pxd, &pyd, 8.0, 9).unwrap().unwrap());
        check_replay(&ctx, 1, &[&want], |plans| {
            plans.run(&[56], &fd, &|f| [&pxd, &pyd].into_iter().for_each(f), |inp| {
                Ok(vec![try_bilinear_pts_sample(inp, &pxd, &pyd, 8.0, 9)?.unwrap()])
            })
        });

        // Tape VRAM savings vs unfused reference.
        let fb = dev_unif([8, 48, 40, 40], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        let pxb = dev_unif([8, 300 * 9], 0.0, 640.0, dev, DType::F32, &mut rng).requires_grad_();
        let pyb = dev_unif([8, 300 * 9], 0.0, 640.0, dev, DType::F32, &mut rng).requires_grad_();
        let unfused = measure_vram_delta(&ctx, || unfused_bilinear_pts_ref(&fb, &pxb, &pyb, 16.0, 9));
        let fused =
            measure_vram_delta(&ctx, || try_bilinear_pts_sample(&fb, &pxb, &pyb, 16.0, 9).unwrap().unwrap());
        assert!(fused * 3 < unfused, "expected >3x tape VRAM savings: unfused={unfused}B vs fused={fused}B");
    }
    assert_registered(&ctx, "bilinear_pts edges");
}

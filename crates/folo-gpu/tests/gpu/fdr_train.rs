//! GPU integration tests for differentiable fused FOLO v2 `LoopedFdrHead` training ops:
//! `try_fdr_summary` (`fdr_summary` + `fdr_summary_bwd`) and `try_fdr_film_silu`
//! (`fdr_film_silu_fwd` + `fdr_film_silu_bwd_dx_part` + `fdr_film_silu_bwd_reduce`).

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{try_fdr_film_silu, try_fdr_summary};

use super::{
    PoisonGuard, TEST_LOCK, assert_all_finite, assert_close, assert_modified_in_place,
    assert_nan_pattern_matches, assert_ops, assert_registered, check_grad, check_nan_grads, check_replay,
    close, dev_unif, f32_bits, f32s, full_on, gpu_finite_diff_check, gpu_vec, leaf, leaf_vec,
    measure_vram_delta, private_dev_with_buffers, private_no_f16_dev, rounded, rounded_leaf, to_dev,
    to_f32_t, zeros_on,
};

fn fdr_s(x: &Tensor, rm: usize, dt: DType) -> Tensor {
    try_fdr_summary(x, rm, dt).unwrap().unwrap()
}
fn fdr_f(h: &Tensor, g: &Tensor, b: &Tensor) -> Tensor {
    try_fdr_film_silu(h, g, b).unwrap().unwrap()
}

fn fdr_summary_ref(box_logits: &Tensor, reg_max: usize, out_dt: DType) -> Tensor {
    let (b, _, h, w) = box_logits.dims4().unwrap();
    let bins = with_no_grad(|| {
        let v: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
        gpu_vec(v, [1, 1, reg_max, 1, 1], box_logits.device(), DType::F32)
    });
    let l5 = to_f32_t(box_logits).reshape([b, 4, reg_max, h, w]).unwrap();
    let (p, log_p) = (l5.softmax(2).unwrap(), l5.log_softmax(2).unwrap());
    let dist = p.mul(&bins).unwrap().sum(2, false).unwrap();
    let zeros = with_no_grad(|| Tensor::zeros_like(&p).unwrap());
    let safe_lp = p.gt_scalar(0.0).unwrap().where_cond(&log_p, &zeros).unwrap();
    let ent =
        p.mul(&safe_lp).unwrap().sum(2, false).unwrap().mul_scalar(-1.0 / (reg_max as f32).ln()).unwrap();
    let out = Tensor::cat(&[&dist, &ent], 1).unwrap();
    if out_dt == DType::F32 { out } else { out.to_dtype(out_dt).unwrap() }
}

fn fdr_film_ref(h: &Tensor, step_gamma: &Tensor, bias: &Tensor) -> Tensor {
    let (dt, c) = (h.dtype(), step_gamma.numel());
    let scale = to_f32_t(step_gamma).tanh().unwrap().add_scalar(1.0).unwrap().reshape([1, c, 1, 1]).unwrap();
    let shift = to_f32_t(bias).reshape([1, c, 1, 1]).unwrap();
    let out = to_f32_t(h).mul(&scale).unwrap().add(&shift).unwrap().silu().unwrap();
    if dt == DType::F32 { out } else { out.to_dtype(dt).unwrap() }
}

fn check_summary(
    dev: Device,
    (x_cpu, up_cpu): (&Tensor, &Tensor),
    rm: usize,
    (in_dt, out_dt, up_dt): (DType, DType, DType),
    (ft, bt): (f32, f32),
    lbl: &str,
) {
    let x_ref = rounded_leaf(x_cpu, in_dt);
    let y_ref = fdr_summary_ref(&x_ref, rm, DType::F32);
    let g_ref = y_ref.backward_with(&rounded(up_cpu, up_dt)).unwrap();
    let x_gpu = leaf(x_cpu, dev, in_dt);
    let y_gpu = fdr_s(&x_gpu, rm, out_dt);
    assert_eq!((y_gpu.dtype(), y_gpu.dims()), (out_dt, up_cpu.dims()));
    let g_gpu = y_gpu.backward_with(&to_dev(up_cpu, dev, up_dt)).unwrap();
    let dx = g_gpu.get(&x_gpu).unwrap();
    assert_eq!(dx.dtype(), in_dt);
    close(&y_gpu, &y_ref, ft, &format!("{lbl} fwd"));
    close(dx, g_ref.get(&x_ref).unwrap(), bt, &format!("{lbl} bwd"));
}

#[test]
fn fdr_summary_diff_parity_dtypes_reg_max_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(3) else { return };
    let (mut rng, has_f16) = (Rng::seed(3310), ctx.caps().shader_f16);
    let combos: &[(DType, DType, DType)] = if has_f16 {
        &[
            (DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F32),
            (DType::F32, DType::F16, DType::F16),
            (DType::F16, DType::F16, DType::F32),
        ]
    } else {
        &[(DType::F32, DType::F32, DType::F32)]
    };

    for &dts @ (in_dt, out_dt, up_dt) in combos {
        let tols =
            if [in_dt, out_dt, up_dt].iter().all(|&d| d == DType::F32) { (2e-5, 2e-5) } else { (2e-3, 3e-3) };
        for &(b, rm, h, w) in &[(2usize, 4usize, 4usize, 4usize), (2, 16, 5, 7), (1, 32, 4, 4), (1, 36, 3, 5)]
        {
            let x_cpu = Tensor::rand_uniform([b, 4 * rm, h, w], -4.5, 4.5, &mut rng);
            let up_cpu = Tensor::rand_uniform([b, 8, h, w], -1.5, 1.5, &mut rng);
            check_summary(dev, (&x_cpu, &up_cpu), rm, dts, tols, &format!("fdr_summary rm={rm} {h}x{w}"));
        }
    }

    // 2. Non-contiguous / offset-narrow input AND non-contiguous upstream grad.
    let (b, rm, h, w) = (2usize, 16usize, 4usize, 5usize);
    let (x_cpu, up_cpu) = (
        Tensor::rand_uniform([b, 4 * rm, h, w], -3.0, 3.0, &mut rng),
        Tensor::rand_uniform([b, 8, h, w], -1.0, 1.0, &mut rng),
    );
    let x_pad = Tensor::cat(&[&Tensor::zeros([1, 4 * rm, h, w]), &x_cpu], 0).unwrap();
    let x_src = leaf(&x_pad.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32);
    let y_gpu = fdr_s(&x_src.transpose(2, 3).unwrap().narrow(0, 1, b).unwrap(), rm, DType::F32);
    let up_t = to_dev(&up_cpu.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32)
        .transpose(2, 3)
        .unwrap();
    let g_gpu = y_gpu.backward_with(&up_t).unwrap();

    let x_ref = x_cpu.detach().requires_grad_();
    let y_ref = fdr_summary_ref(&x_ref, rm, DType::F32);
    let g_ref = y_ref.backward_with(&up_cpu).unwrap();
    close(&y_gpu, &y_ref, 2e-5, "fdr_summary noncontig fwd");
    close(
        &g_gpu.get(&x_src).unwrap().transpose(2, 3).unwrap().narrow(0, 1, b).unwrap(),
        g_ref.get(&x_ref).unwrap(),
        2e-5,
        "fdr_summary noncontig bwd",
    );

    let check_ng = |d, (cb, crm, ch, cw), (cidt, codt), tol, rng: &mut Rng, tag: &str| {
        let xc = Tensor::rand_uniform([cb, 4 * crm, ch, cw], -3.0, 3.0, rng);
        let xpad = Tensor::cat(&[&Tensor::zeros([1, 4 * crm, ch, cw]), &xc], 0).unwrap();
        let xsrc = to_dev(&xpad.transpose(2, 3).unwrap().contiguous().unwrap(), d, cidt);
        let yg = fdr_s(&xsrc.transpose(2, 3).unwrap().narrow(0, 1, cb).unwrap(), crm, codt);
        close(&yg, &fdr_summary_ref(&rounded(&xc, cidt), crm, DType::F32), tol, tag);
    };
    with_no_grad(|| {
        check_ng(dev, (1, 2, 2, 2), (DType::F32, DType::F32), 2e-5, &mut rng, "ng nc rm=2");
        check_ng(dev, (1, 4, 2, 2), (DType::F32, DType::F32), 2e-5, &mut rng, "ng nc rm=4");
        if has_f16 {
            check_ng(dev, (2, 4, 4, 4), (DType::F16, DType::F32), 3e-3, &mut rng, "ng nc f16->f32");
        }
    });

    // 3. CPU returns Ok(None); `!shader_f16` device supports both F32 and F16 training.
    let x_cpu2 = Tensor::rand_uniform([2, 64, 4, 4], -3.0, 3.0, &mut rng).requires_grad_();
    assert!(try_fdr_summary(&x_cpu2, 16, DType::F32).unwrap().is_none());
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let up_cpu2 = Tensor::rand_uniform([2, 8, 4, 4], -1.0, 1.0, &mut rng);
        for dt in [DType::F32, DType::F16] {
            let tol = if dt == DType::F32 { 2e-5 } else { 3e-3 };
            check_summary(dev_nf, (&x_cpu2, &up_cpu2), 16, (dt, dt, dt), (tol, tol), "!f16 fdr_summary");
        }
        with_no_grad(|| {
            check_ng(dev_nf, (2, 4, 4, 4), (DType::F16, DType::F32), 3e-3, &mut rng, "!f16 ng nc")
        });
        ctx_nf.sync().unwrap();
        assert_registered(&ctx_nf, "fdr_summary !f16");
    }
    assert_registered(&ctx, "fdr_summary parity");
}

fn check_film_pair(
    dev: Device,
    (h_cpu, g_cpu, b_cpu, up_cpu): (&Tensor, &Tensor, &Tensor, &Tensor),
    (h_dt, g_dt, b_dt, up_dt): (DType, DType, DType, DType),
    (y_tol, p_tol): (f32, f32),
    lbl: &str,
) -> (Tensor, Tensor, Tensor) {
    let (hr, gr, br) = (rounded_leaf(h_cpu, h_dt), rounded_leaf(g_cpu, g_dt), rounded_leaf(b_cpu, b_dt));
    let yr = fdr_film_ref(&hr, &gr, &br);
    let g_ref = yr.backward_with(&rounded(up_cpu, up_dt)).unwrap();
    let (hg, gg, bg) = (leaf(h_cpu, dev, h_dt), leaf(g_cpu, dev, g_dt), leaf(b_cpu, dev, b_dt));
    let yg = fdr_f(&hg, &gg, &bg);
    assert_eq!((yg.dtype(), yg.dims()), (h_dt, h_cpu.dims()));
    let g_gpu = yg.backward_with(&to_dev(up_cpu, dev, up_dt)).unwrap();
    let (dh, dg, db) = (g_gpu.get(&hg).unwrap(), g_gpu.get(&gg).unwrap(), g_gpu.get(&bg).unwrap());
    assert_eq!((dh.dtype(), dg.dtype(), db.dtype()), (h_dt, g_dt, b_dt));
    close(&yg, &yr, y_tol, &format!("{lbl} y"));
    close(dh, g_ref.get(&hr).unwrap(), y_tol, &format!("{lbl} dh"));
    assert_close(dg, g_ref.get(&gr).unwrap(), p_tol, 3e-3, &format!("{lbl} dg"));
    assert_close(db, g_ref.get(&br).unwrap(), p_tol, 3e-3, &format!("{lbl} db"));
    (yg, dg.clone(), db.clone())
}

#[test]
fn fdr_film_silu_parity_dtypes_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(3320);
    let dtype_modes: &[(DType, DType, DType, DType)] = if ctx.caps().shader_f16 {
        &[
            (DType::F32, DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F32, DType::F32, DType::F16),
            (DType::F16, DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16, DType::F16),
            (DType::F32, DType::F16, DType::F32, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32, DType::F32, DType::F32)]
    };

    for &dts @ (h_dt, g_dt, b_dt, up_dt) in dtype_modes {
        let all_f32 = [h_dt, g_dt, b_dt, up_dt].iter().all(|&d| d == DType::F32);
        let tols = if all_f32 { (2e-5, 5e-4) } else { (3e-3, 5e-2) };
        for &(b, c, hh, ww) in &[(2usize, 8usize, 4usize, 4usize), (2, 7, 5, 7), (8, 16, 32, 32)] {
            let h_cpu = Tensor::rand_uniform([b, c, hh, ww], -3.0, 3.0, &mut rng);
            let g_cpu = Tensor::rand_uniform([c], -2.0, 2.0, &mut rng);
            let b_cpu = Tensor::rand_uniform([c], -1.0, 1.0, &mut rng);
            let up_cpu = Tensor::rand_uniform([b, c, hh, ww], -1.0, 1.0, &mut rng);
            let lbl = format!("film {b}x{c}x{hh}x{ww} {h_dt}/{g_dt}/{b_dt}");
            let (yg, dg, db) = check_film_pair(dev, (&h_cpu, &g_cpu, &b_cpu, &up_cpu), dts, tols, &lbl);
            if hh == 32 && all_f32 {
                let (_, dg2, db2) = check_film_pair(dev, (&h_cpu, &g_cpu, &b_cpu, &up_cpu), dts, tols, &lbl);
                assert_eq!((f32_bits(&dg), f32_bits(&db)), (f32_bits(&dg2), f32_bits(&db2)));
                let _ = yg;
            }
        }
    }

    // 2. Non-contiguous / offset inputs & non-contiguous upstream grad.
    {
        let (b, c, hh, ww) = (2usize, 6usize, 4usize, 5usize);
        let h_cpu = Tensor::rand_uniform([b, c, hh, ww], -2.0, 2.0, &mut rng);
        let g_cpu = Tensor::rand_uniform([c], -1.0, 1.0, &mut rng);
        let b_cpu = Tensor::rand_uniform([c], -0.5, 0.5, &mut rng);
        let up_cpu = Tensor::rand_uniform([b, c, hh, ww], -1.0, 1.0, &mut rng);

        let h_src = leaf(&h_cpu.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32);
        let g_src = leaf(&Tensor::cat(&[&Tensor::zeros([2]), &g_cpu], 0).unwrap(), dev, DType::F32);
        let b_src = leaf(&Tensor::cat(&[&Tensor::zeros([3]), &b_cpu], 0).unwrap(), dev, DType::F32);
        let y_gpu = fdr_f(
            &h_src.transpose(2, 3).unwrap(),
            &g_src.narrow(0, 2, c).unwrap(),
            &b_src.narrow(0, 3, c).unwrap(),
        );
        let up_t = to_dev(&up_cpu.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(2, 3)
            .unwrap();
        let g_gpu = y_gpu.backward_with(&up_t).unwrap();

        let (hr, gr, br) = (
            h_cpu.detach().requires_grad_(),
            g_cpu.detach().requires_grad_(),
            b_cpu.detach().requires_grad_(),
        );
        let yr = fdr_film_ref(&hr, &gr, &br);
        let g_ref = yr.backward_with(&up_cpu).unwrap();
        close(&y_gpu, &yr, 2e-5, "film noncontig y");
        close(
            &g_gpu.get(&h_src).unwrap().transpose(2, 3).unwrap(),
            g_ref.get(&hr).unwrap(),
            2e-5,
            "film nc dh",
        );
        close(
            &g_gpu.get(&g_src).unwrap().narrow(0, 2, c).unwrap(),
            g_ref.get(&gr).unwrap(),
            5e-5,
            "film nc dg",
        );
        close(
            &g_gpu.get(&b_src).unwrap().narrow(0, 3, c).unwrap(),
            g_ref.get(&br).unwrap(),
            5e-5,
            "film nc db",
        );
    }

    // 3. CPU returns Ok(None); `!shader_f16` runs F32 fused and returns Ok(None) cleanly for any F16 input.
    let h_cpu = Tensor::rand_uniform([2, 8, 4, 4], -2.0, 2.0, &mut rng).requires_grad_();
    let g_cpu = Tensor::rand_uniform([8], -1.0, 1.0, &mut rng).requires_grad_();
    let b_cpu = Tensor::rand_uniform([8], -0.5, 0.5, &mut rng).requires_grad_();
    assert!(try_fdr_film_silu(&h_cpu, &g_cpu, &b_cpu).unwrap().is_none());

    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let [hg, gg, bg] = [&h_cpu, &g_cpu, &b_cpu].map(|t| leaf(t, dev_nf, DType::F32));
        let (y_nf, y_r) = (fdr_f(&hg, &gg, &bg), fdr_film_ref(&h_cpu, &g_cpu, &b_cpu));
        close(&y_nf, &y_r, 2e-5, "!f16 film f32 fwd");
        let (gs, gr) =
            (y_nf.sum_all().unwrap().backward().unwrap(), y_r.sum_all().unwrap().backward().unwrap());
        check_grad(&gs, &gr, &hg, &h_cpu, 2e-5, 2e-5, "!f16 film dh");
        check_grad(&gs, &gr, &gg, &g_cpu, 1e-4, 1e-4, "!f16 film dg");
        check_grad(&gs, &gr, &bg, &b_cpu, 1e-4, 1e-4, "!f16 film db");
        let [h16, g16, b16] = [&h_cpu, &g_cpu, &b_cpu].map(|t| to_dev(t, dev_nf, DType::F16));
        assert!(try_fdr_film_silu(&h16, &gg, &bg).unwrap().is_none());
        assert!(try_fdr_film_silu(&hg, &g16, &bg).unwrap().is_none());
        assert!(try_fdr_film_silu(&hg, &gg, &b16).unwrap().is_none());
        ctx_nf.sync().unwrap();
        assert_registered(&ctx_nf, "fdr_film_silu !f16");
    }
    assert_registered(&ctx, "fdr_film_silu parity");
}

#[test]
fn fdr_train_finite_diff_grad_checks_on_gpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(3330);
    let opts = GradCheck { eps: 5e-3, atol: 2e-3, rtol: 1e-2, max_checks: 64, seed: 3331 };

    for &(b, rm, h, w) in &[(1usize, 4usize, 2usize, 2usize), (1, 16, 2, 3)] {
        let x_cpu = Tensor::rand_uniform([b, 4 * rm, h, w], -2.5, 2.5, &mut rng);
        grad_check_with(
            |v| try_fdr_summary(&v[0].to_device(dev)?, rm, DType::F32)?.unwrap().to_device(Device::Cpu),
            std::slice::from_ref(&x_cpu),
            &opts,
        )
        .unwrap();
        if rm == 4 {
            let wt = Tensor::randn([b, 8, h, w], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
            gpu_finite_diff_check(
                &[x_cpu.to_device(dev).unwrap()],
                |v| fdr_s(&v[0], rm, DType::F32).mul(&wt).unwrap(),
                2e-3,
                "fdr_summary fd rm=4",
            );
        }
    }

    for &(b, c, hh, ww) in &[(1usize, 3usize, 2usize, 2usize), (1, 3, 2, 3)] {
        let h_cpu = Tensor::rand_uniform([b, c, hh, ww], -2.5, 2.5, &mut rng);
        let g_cpu = Tensor::rand_uniform([c], -1.5, 1.5, &mut rng);
        let b_cpu = Tensor::rand_uniform([c], -1.0, 1.0, &mut rng);
        grad_check_with(
            |v| {
                try_fdr_film_silu(&v[0].to_device(dev)?, &v[1].to_device(dev)?, &v[2].to_device(dev)?)?
                    .unwrap()
                    .to_device(Device::Cpu)
            },
            &[h_cpu.clone(), g_cpu.clone(), b_cpu.clone()],
            &opts,
        )
        .unwrap();
        let wt = Tensor::randn([b, c, hh, ww], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let ins = [&h_cpu, &g_cpu, &b_cpu].map(|t| t.to_device(dev).unwrap());
        gpu_finite_diff_check(
            &ins,
            |v| fdr_f(&v[0], &v[1], &v[2]).mul(&wt).unwrap(),
            2e-3,
            &format!("fdr_film_silu fd {hh}x{ww}"),
        );
    }
    assert_registered(&ctx, "fdr_train fd");
}

#[test]
fn fdr_train_extremes_nan_inf_partial_grad_scaler_inplace_and_poison() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    // 1. fdr_summary extreme logits & non-finite upstream grads.
    {
        let (b, rm, h, w, hw) = (1usize, 4usize, 2usize, 4usize, 8usize);
        let mut x_data = vec![0.5f32; b * 4 * rm * hw];
        (x_data[hw], x_data[2 * hw], x_data[1], x_data[hw + 1], x_data[2 * hw + 2], x_data[3]) =
            (f32::NEG_INFINITY, 1.5, 500.0, -500.0, f32::NAN, f32::INFINITY);
        (0..rm).for_each(|k| x_data[k * hw + 4] = f32::NEG_INFINITY);
        let mut up_data = vec![0.75f32; b * 8 * hw];
        (up_data[hw + 5], up_data[5 * hw + 6], up_data[hw + 7], up_data[6 * hw + 7]) =
            (f32::NAN, f32::NAN, f32::INFINITY, f32::NEG_INFINITY);

        let (x_cpu, up_cpu) = (
            Tensor::from_vec(x_data, [b, 4 * rm, h, w]).unwrap(),
            Tensor::from_vec(up_data, [b, 8, h, w]).unwrap(),
        );
        let x_ref = x_cpu.detach().requires_grad_();
        let y_ref = fdr_summary_ref(&x_ref, rm, DType::F32);
        let g_ref = y_ref.backward_with(&up_cpu).unwrap();
        let x_gpu = leaf(&x_cpu, dev, DType::F32);
        let y_gpu = fdr_s(&x_gpu, rm, DType::F32);
        let g_gpu = y_gpu.backward_with(&to_dev(&up_cpu, dev, DType::F32)).unwrap();
        assert_nan_pattern_matches(&y_gpu, &y_ref, 2e-5, 2e-5, "fdr_summary extreme fwd");
        check_nan_grads(&g_gpu, &g_ref, &[(&x_gpu, &x_ref)], 2e-5, "fdr_summary extreme bwd");
    }

    // 2. fdr_film_silu extreme values.
    {
        let (b, c, hh, ww) = (1usize, 9usize, 2usize, 2usize);
        let mut h_data = vec![0.5f32; b * c * 4];
        h_data[..4].copy_from_slice(&[500.0, -500.0, 25.0, -25.0]);
        (h_data[4], h_data[8], h_data[9]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        let g_data = vec![0.3f32, 0.2, 0.5, 50.0, -50.0, 0.4, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let b_data = vec![0.1f32, -0.2, 0.0, 0.5, -0.5, 0.2, 0.1, 0.25, -0.35];
        let mut up_data = vec![1.25f32; b * c * 4];
        (up_data[3 * 4 + 1], up_data[5 * 4]) = (f32::NAN, f32::INFINITY);

        let up_gpu = gpu_vec(up_data, [b, c, hh, ww], dev, DType::F32);
        let mk = || {
            (
                leaf_vec(h_data.clone(), [b, c, hh, ww], dev, DType::F32),
                leaf_vec(g_data.clone(), [c], dev, DType::F32),
                leaf_vec(b_data.clone(), [c], dev, DType::F32),
            )
        };
        let ((hr, gr, br), (hg, gg, bg)) = (mk(), mk());
        let (yr, yg) = (fdr_film_ref(&hr, &gr, &br), fdr_f(&hg, &gg, &bg));
        let (g_ref, g_gpu) = (yr.backward_with(&up_gpu).unwrap(), yg.backward_with(&up_gpu).unwrap());
        assert_nan_pattern_matches(&yg, &yr, 2e-5, 2e-5, "film extreme y");
        check_nan_grads(&g_gpu, &g_ref, &[(&hg, &hr)], 2e-5, "film extreme dh");
        check_nan_grads(&g_gpu, &g_ref, &[(&gg, &gr), (&bg, &br)], 5e-5, "film extreme dgb");

        let (yv, dh, dg, db) = (
            f32s(&yg),
            f32s(g_gpu.get(&hg).unwrap()),
            f32s(g_gpu.get(&gg).unwrap()),
            f32s(g_gpu.get(&bg).unwrap()),
        );
        assert!(dh[0..4].iter().all(|v| v.is_finite()) && dg[0].is_finite() && db[0].is_finite());
        assert_eq!(
            (&dh[16..20], dg[4], dg[7], &dh[32..36], dg[8]),
            (&[0.0; 4][..], 0.0, 0.0, &[0.0; 4][..], 0.0)
        );
        assert!(
            db[4].is_finite() && dg[5].is_infinite() && dg[5] > 0.0 && db[5].is_infinite() && db[5] > 0.0
        );
        assert!(
            yv[28..32].iter().all(|v| v.is_finite()) && dh[28..32].iter().all(|v| v.is_finite() && *v > 0.0)
        );
        assert!(db[7].is_finite() && yv[32..36].iter().all(|v| v.is_finite()) && db[8].is_finite());
    }

    // 3. Partial requires_grad subsets on try_fdr_film_silu + dispatch count check for only-h.
    {
        let mut rng = Rng::seed(3340);
        let h_cpu = Tensor::rand_uniform([2, 8, 4, 4], -1.5, 1.5, &mut rng);
        let g_cpu = Tensor::rand_uniform([8], -0.8, 0.8, &mut rng);
        let b_cpu = Tensor::rand_uniform([8], -0.4, 0.4, &mut rng);
        let up_cpu = Tensor::rand_uniform([2, 8, 4, 4], -1.0, 1.0, &mut rng);
        let (hr, gr, br) = (
            h_cpu.detach().requires_grad_(),
            g_cpu.detach().requires_grad_(),
            b_cpu.detach().requires_grad_(),
        );
        let g_ref = fdr_film_ref(&hr, &gr, &br).backward_with(&up_cpu).unwrap();
        let up_gpu = to_dev(&up_cpu, dev, DType::F32);

        for (rh, rg, rb) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (false, true, true),
            (true, true, false),
            (false, false, false),
        ] {
            let mk = |t: &Tensor, req: bool| {
                if req { leaf(t, dev, DType::F32) } else { to_dev(t, dev, DType::F32).detach() }
            };
            let (ht, gt, bt) = (mk(&h_cpu, rh), mk(&g_cpu, rg), mk(&b_cpu, rb));
            let out = fdr_f(&ht, &gt, &bt);
            if !(rh || rg || rb) {
                assert!(!out.requires_grad());
                continue;
            }
            let want_ops: &[&str] = if rh && !rg && !rb {
                &["fdr_film_silu_bwd_dx_part"]
            } else {
                &["fdr_film_silu_bwd_dx_part", "fdr_film_silu_bwd_reduce"]
            };
            let gs = assert_ops(&ctx, want_ops, "film partial", || out.backward_with(&up_gpu).unwrap());
            assert_eq!((gs.get(&ht).is_some(), gs.get(&gt).is_some(), gs.get(&bt).is_some()), (rh, rg, rb));
            if rh {
                check_grad(&gs, &g_ref, &ht, &hr, 2e-5, 2e-5, "partial dh");
            }
            if rg {
                check_grad(&gs, &g_ref, &gt, &gr, 5e-5, 5e-5, "partial dg");
            }
            if rb {
                check_grad(&gs, &g_ref, &bt, &br, 5e-5, 5e-5, "partial db");
            }
        }
    }

    // 4. DeviceMismatch, ModifiedInPlace, GradScaler, and zero-dim under poison_uninit.
    {
        let mut rng = Rng::seed(3350);
        let x_g = dev_unif([1, 16, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        assert!(matches!(
            fdr_s(&x_g, 4, DType::F32).backward_with(&Tensor::ones([1, 8, 2, 2])),
            Err(CoreError::DeviceMismatch { .. })
        ));

        let h_g = dev_unif([1, 4, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        let g_g = dev_unif([4], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
        let b_g = dev_unif([4], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
        assert!(matches!(
            try_fdr_film_silu(&h_g, &Tensor::zeros([4]), &b_g),
            Err(CoreError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            fdr_f(&h_g, &g_g, &b_g).backward_with(&Tensor::ones([1, 4, 2, 2])),
            Err(CoreError::DeviceMismatch { .. })
        ));

        let x_m = dev_unif([1, 16, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        assert_modified_in_place(&x_m, &fdr_s(&x_m, 4, DType::F32).sum_all().unwrap());
        let h_m = dev_unif([1, 4, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
        assert_modified_in_place(&h_m, &fdr_f(&h_m, &g_g, &b_g).sum_all().unwrap());

        let (z_h, z_g, z_b) = (
            zeros_on([0, 4, 2, 2], DType::F32, dev).requires_grad_(),
            leaf_vec(vec![0.1, -0.2, 0.3, 0.0], [4], dev, DType::F32),
            zeros_on([4], DType::F32, dev).requires_grad_(),
        );
        let z_y = fdr_f(&z_h, &z_g, &z_b);
        assert_eq!(z_y.dims(), &[0, 4, 2, 2]);
        let z_up = zeros_on([0, 4, 2, 2], DType::F32, dev);
        let z_gs = z_y.backward_with(&z_up).unwrap();
        assert_eq!(
            (f32s(z_gs.get(&z_g).unwrap()), f32s(z_gs.get(&z_b).unwrap())),
            (vec![0.0; 4], vec![0.0; 4])
        );
        let z_gs2 = fdr_f(&z_h.detach(), &z_g.detach(), &z_b).backward_with(&z_up).unwrap();
        assert_eq!(f32s(z_gs2.get(&z_b).unwrap()), vec![0.0; 4]);

        if ctx.caps().shader_f16 {
            let x16 = dev_unif([2, 64, 4, 4], -1.0, 1.0, dev, DType::F16, &mut rng).requires_grad_();
            let gs16 = fdr_s(&x16, 16, DType::F16)
                .backward_with(&full_on([2, 8, 4, 4], 16_384.0, DType::F16, dev))
                .unwrap();
            assert_all_finite(gs16.get(&x16).unwrap(), "fdr_summary GradScaler");

            let h16 = dev_unif([2, 8, 4, 4], -0.5, 0.5, dev, DType::F16, &mut rng).requires_grad_();
            let gf = dev_unif([8], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
            let bf = dev_unif([8], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
            let gsf =
                fdr_f(&h16, &gf, &bf).backward_with(&full_on([2, 8, 4, 4], 1024.0, DType::F16, dev)).unwrap();
            [&h16, &gf, &bf]
                .into_iter()
                .for_each(|t| assert_all_finite(gsf.get(t).unwrap(), "fdr_film GradScaler"));
        }
    }
    assert_registered(&ctx, "fdr_train edges");
}

#[test]
fn fdr_train_forward_plans_dispatch_collapse_and_tape_vram_savings() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (dt, mut rng) = (if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 }, Rng::seed(3360));

    // 1. Dispatch collapse in training.
    {
        let (x, up_s) = (
            dev_unif([2, 64, 16, 16], -2.0, 2.0, dev, dt, &mut rng).requires_grad_(),
            full_on([2, 8, 16, 16], 1.0, dt, dev),
        );
        let y_s = assert_ops(&ctx, &["fdr_summary"], "fdr_summary fwd", || fdr_s(&x, 16, dt));
        assert_ops(&ctx, &["fdr_summary_bwd"], "fdr_summary bwd", || y_s.backward_with(&up_s).unwrap());

        let h = dev_unif([2, 32, 16, 16], -2.0, 2.0, dev, dt, &mut rng).requires_grad_();
        let g = dev_unif([32], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
        let b = dev_unif([32], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
        let up_f = full_on([2, 32, 16, 16], 1.0, dt, dev);
        let y_f = assert_ops(&ctx, &["fdr_film_silu_fwd"], "film fwd", || fdr_f(&h, &g, &b));
        assert_ops(&ctx, &["fdr_film_silu_bwd_dx_part", "fdr_film_silu_bwd_reduce"], "film bwd", || {
            y_f.backward_with(&up_f).unwrap()
        });
    }

    // 2. ForwardPlans bit-exact replay under no_grad for both ops (1 dispatch each).
    {
        let x_d = dev_unif([2, 64, 8, 8], -2.0, 2.0, dev, dt, &mut rng);
        let h_d = dev_unif([2, 16, 8, 8], -2.0, 2.0, dev, dt, &mut rng);
        let g_d = dev_unif([16], -0.5, 0.5, dev, DType::F32, &mut rng);
        let b_d = dev_unif([16], -0.5, 0.5, dev, DType::F32, &mut rng);
        let (ds, df) = with_no_grad(|| (fdr_s(&x_d, 16, dt), fdr_f(&h_d, &g_d, &b_d)));
        check_replay(&ctx, 2, &[&ds, &df], |plans| {
            plans.run(&[33], &x_d, &|f| [&h_d, &g_d, &b_d].into_iter().for_each(f), |inp| {
                Ok(vec![
                    try_fdr_summary(inp, 16, dt)?.unwrap(),
                    try_fdr_film_silu(&h_d, &g_d, &b_d)?.unwrap(),
                ])
            })
        });
    }

    // 3. Tape VRAM savings check.
    let bx = dev_unif([8, 64, 40, 40], -2.0, 2.0, dev, dt, &mut rng).requires_grad_();
    let h = dev_unif([8, 64, 40, 40], -2.0, 2.0, dev, dt, &mut rng).requires_grad_();
    let g = dev_unif([64], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
    let b = dev_unif([64], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_();
    let unfused = measure_vram_delta(&ctx, || (fdr_summary_ref(&bx, 16, dt), fdr_film_ref(&h, &g, &b)));
    let fused = measure_vram_delta(&ctx, || (fdr_s(&bx, 16, dt), fdr_f(&h, &g, &b)));
    assert!(fused * 3 < unfused, "expected >3x tape VRAM savings: unfused={unfused}B vs fused={fused}B");
    assert_registered(&ctx, "fdr_train plans+vram");
}

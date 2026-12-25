//! GPU integration tests for differentiable fused FOLO v2 `LoopedFdrHead` training ops:
//! `try_fdr_summary` (`fdr_summary` + `fdr_summary_bwd`) and `try_fdr_film_silu`
//! (`fdr_film_silu_fwd` + `fdr_film_silu_bwd_dx_part` + `fdr_film_silu_bwd_reduce`).
//!
//! Covers:
//! - Forward & backward parity vs unfused tensor references across `F32`, `F16`, mixed AMP dtypes
//!   (`H=F16, G=F32, B=F32`), `VEC4` (`hw % 4 == 0`) & scalar (`5x7`), `reg_max ∈ {4, 16, 32, 36}`,
//!   multi-tile per-channel reductions, non-contiguous/offset views, `F32`/`F16` upstream grads, and `!shader_f16`
//! - Finite-difference gradient checks (`grad_check_with` + `gpu_finite_diff_check`) for both ops
//! - Extreme values (`±500`, partial/all `-Inf`, `+Inf`, `NaN`, `|g| = 50`), non-finite upstream grads,
//!   partial `requires_grad` subsets, `DeviceMismatch`, `ModifiedInPlace`, `GradScaler`, zero-dim + `poison_uninit`
//! - `ForwardPlans` bit-exact replay, single/minimal dispatch collapse, tape VRAM savings, and registry check.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Tensor, no_grad, with_no_grad};
use folo_gpu::{ForwardPlans, try_fdr_film_silu, try_fdr_summary};

use super::{
    PoisonGuard, TEST_LOCK, assert_close, assert_nan_pattern_matches, assert_registered, f32_bits, f32s,
    gpu_finite_diff_check, leaf, private_dev, private_no_f16_dev, quant_f16, to_dev, trace_ops,
};

fn fdr_summary_ref(box_logits: &Tensor, reg_max: usize, out_dt: DType) -> Tensor {
    let (b, _, h, w) = box_logits.dims4().unwrap();
    let l_f32 = if box_logits.dtype() == DType::F32 {
        box_logits.clone()
    } else {
        box_logits.to_dtype(DType::F32).unwrap()
    };
    let bins = with_no_grad(|| {
        let v: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
        Tensor::from_vec(v, [1, 1, reg_max, 1, 1]).unwrap().to_device(box_logits.device()).unwrap()
    });
    let l5 = l_f32.reshape([b, 4, reg_max, h, w]).unwrap();
    let p = l5.softmax(2).unwrap();
    let log_p = l5.log_softmax(2).unwrap();
    let dist = p.mul(&bins).unwrap().sum(2, false).unwrap();
    let inv_log_r = -1.0f32 / (reg_max as f32).ln();
    let zeros = with_no_grad(|| Tensor::zeros_like(&p).unwrap());
    let safe_log_p = p.gt_scalar(0.0).unwrap().where_cond(&log_p, &zeros).unwrap();
    let ent = p.mul(&safe_log_p).unwrap().sum(2, false).unwrap().mul_scalar(inv_log_r).unwrap();
    let out = Tensor::cat(&[&dist, &ent], 1).unwrap();
    if out_dt == DType::F32 { out } else { out.to_dtype(out_dt).unwrap() }
}

fn fdr_film_ref(h: &Tensor, step_gamma: &Tensor, bias: &Tensor) -> Tensor {
    let dt = h.dtype();
    let c = step_gamma.numel();
    let h_f32 = if dt == DType::F32 { h.clone() } else { h.to_dtype(DType::F32).unwrap() };
    let g_f32 = if step_gamma.dtype() == DType::F32 {
        step_gamma.clone()
    } else {
        step_gamma.to_dtype(DType::F32).unwrap()
    };
    let b_f32 = if bias.dtype() == DType::F32 { bias.clone() } else { bias.to_dtype(DType::F32).unwrap() };
    let scale = g_f32.tanh().unwrap().add_scalar(1.0).unwrap().reshape([1, c, 1, 1]).unwrap();
    let shift = b_f32.reshape([1, c, 1, 1]).unwrap();
    let out = h_f32.mul(&scale).unwrap().add(&shift).unwrap().silu().unwrap();
    if dt == DType::F32 { out } else { out.to_dtype(dt).unwrap() }
}

#[test]
fn fdr_summary_diff_parity_dtypes_reg_max_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 3 {
        return;
    }

    let mut rng = Rng::seed(3310);
    let has_f16 = ctx.caps().shader_f16;

    // 1. Parity across reg_max in {4, 16, 32, 36}, VEC4 & odd spatial sizes, F32/F16 combos & upstream grad dtypes.
    let combos: Vec<(DType, DType, DType)> = if has_f16 {
        vec![
            (DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F32),
            (DType::F32, DType::F16, DType::F16),
            (DType::F16, DType::F16, DType::F32),
        ]
    } else {
        vec![(DType::F32, DType::F32, DType::F32)]
    };

    for &(in_dt, out_dt, up_dt) in &combos {
        for &(b, rm, h, w) in &[(2usize, 4usize, 4usize, 4usize), (2, 16, 5, 7), (1, 32, 4, 4), (1, 36, 3, 5)]
        {
            let x_cpu = Tensor::rand_uniform([b, 4 * rm, h, w], -4.5, 4.5, &mut rng);
            let up_cpu = Tensor::rand_uniform([b, 8, h, w], -1.5, 1.5, &mut rng);

            let q = |t: &Tensor, dt: DType| if dt == DType::F16 { quant_f16(t) } else { t.detach() };
            let x_ref = q(&x_cpu, in_dt).requires_grad_();
            let y_ref = fdr_summary_ref(&x_ref, rm, DType::F32);
            let up_ref = q(&up_cpu, up_dt);
            let g_ref = y_ref.backward_with(&up_ref).unwrap();

            let x_gpu = leaf(&x_cpu, dev, in_dt);
            let y_gpu = try_fdr_summary(&x_gpu, rm, out_dt).unwrap().unwrap();
            assert_eq!(y_gpu.dtype(), out_dt);
            assert_eq!(y_gpu.dims(), &[b, 8, h, w]);
            let up_gpu = to_dev(&up_cpu, dev, up_dt);
            let g_gpu = y_gpu.backward_with(&up_gpu).unwrap();
            let dx_gpu = g_gpu.get(&x_gpu).unwrap();
            assert_eq!(dx_gpu.dtype(), in_dt);

            let (fwd_tol, bwd_tol) = if in_dt == DType::F32 && out_dt == DType::F32 && up_dt == DType::F32 {
                (2e-5, 2e-5)
            } else {
                (2e-3, 3e-3)
            };
            let lbl = format!("fdr_summary rm={rm} {h}x{w} {in_dt}->{out_dt} up={up_dt}");
            assert_close(&y_gpu, &y_ref, fwd_tol, fwd_tol, &format!("{lbl} fwd"));
            assert_close(dx_gpu, g_ref.get(&x_ref).unwrap(), bwd_tol, bwd_tol, &format!("{lbl} bwd"));
        }
    }

    // 2. Non-contiguous / offset-narrow input AND non-contiguous upstream grad.
    {
        let (b, rm, h, w) = (2usize, 16usize, 4usize, 5usize);
        let x_cpu = Tensor::rand_uniform([b, 4 * rm, h, w], -3.0, 3.0, &mut rng);
        let up_cpu = Tensor::rand_uniform([b, 8, h, w], -1.0, 1.0, &mut rng);

        let x_pad = Tensor::cat(&[&Tensor::zeros([1, 4 * rm, h, w]), &x_cpu], 0).unwrap();
        let x_src = leaf(&x_pad.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32);
        let x_view = x_src.transpose(2, 3).unwrap().narrow(0, 1, b).unwrap();
        let y_gpu = try_fdr_summary(&x_view, rm, DType::F32).unwrap().unwrap();

        let up_t = to_dev(&up_cpu.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(2, 3)
            .unwrap();
        let g_gpu = y_gpu.backward_with(&up_t).unwrap();

        let x_ref = x_cpu.detach().requires_grad_();
        let y_ref = fdr_summary_ref(&x_ref, rm, DType::F32);
        let g_ref = y_ref.backward_with(&up_cpu).unwrap();

        assert_close(&y_gpu, &y_ref, 2e-5, 2e-5, "fdr_summary noncontig fwd");
        let dx_got = g_gpu.get(&x_src).unwrap().transpose(2, 3).unwrap().narrow(0, 1, b).unwrap();
        assert_close(&dx_got, g_ref.get(&x_ref).unwrap(), 2e-5, 2e-5, "fdr_summary noncontig bwd");

        // Regression: untracked (`no_grad`) non-contiguous / offset views where input and output
        // share the exact same buffer-pool size class (must keep gathered input alive across dispatch).
        with_no_grad(|| {
            let cases: Vec<(usize, usize, usize, usize, DType, DType, f32)> = {
                let mut v = vec![
                    (1, 2, 2, 2, DType::F32, DType::F32, 2e-5), // 128B in == 128B out
                    (1, 4, 2, 2, DType::F32, DType::F32, 2e-5), // 256B in, 128B out (same min pool class)
                ];
                if has_f16 {
                    v.push((2, 4, 4, 4, DType::F16, DType::F32, 3e-3)); // 1024B in == 1024B out
                }
                v
            };
            for (cb, crm, ch, cw, cidt, codt, tol) in cases {
                let xc = Tensor::rand_uniform([cb, 4 * crm, ch, cw], -3.0, 3.0, &mut rng);
                let xpad = Tensor::cat(&[&Tensor::zeros([1, 4 * crm, ch, cw]), &xc], 0).unwrap();
                let xsrc = to_dev(&xpad.transpose(2, 3).unwrap().contiguous().unwrap(), dev, cidt);
                let xview = xsrc.transpose(2, 3).unwrap().narrow(0, 1, cb).unwrap();
                let yg = try_fdr_summary(&xview, crm, codt).unwrap().unwrap();
                let xr = if cidt == DType::F16 { quant_f16(&xc) } else { xc };
                let yr = fdr_summary_ref(&xr, crm, DType::F32);
                assert_close(&yg, &yr, tol, tol, &format!("no_grad noncontig rm={crm} {cidt}->{codt}"));
            }
        });
    }

    // 3. CPU returns Ok(None); `!shader_f16` device supports both F32 and F16 training (casting cleanly).
    {
        let x_cpu = Tensor::rand_uniform([2, 64, 4, 4], -3.0, 3.0, &mut rng).requires_grad_();
        assert!(try_fdr_summary(&x_cpu, 16, DType::F32).unwrap().is_none());

        if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
            assert!(!ctx_nf.caps().shader_f16);
            let up_cpu = Tensor::rand_uniform([2, 8, 4, 4], -1.0, 1.0, &mut rng);
            for &(in_dt, out_dt) in &[(DType::F32, DType::F32), (DType::F16, DType::F16)] {
                let x_nf = leaf(&x_cpu, dev_nf, in_dt);
                let y_nf = try_fdr_summary(&x_nf, 16, out_dt).unwrap().unwrap();
                assert_eq!(y_nf.dtype(), out_dt);
                let g_nf = y_nf.backward_with(&to_dev(&up_cpu, dev_nf, out_dt)).unwrap();
                let dx_nf = g_nf.get(&x_nf).unwrap();
                assert_eq!(dx_nf.dtype(), in_dt);

                let q = |t: &Tensor, dt: DType| {
                    if dt == DType::F16 { quant_f16(&t.detach()) } else { t.detach() }
                };
                let x_r = q(&x_cpu, in_dt).detach().requires_grad_();
                let y_r = fdr_summary_ref(&x_r, 16, DType::F32);
                let g_r = y_r.backward_with(&q(&up_cpu, out_dt)).unwrap();
                let tol = if in_dt == DType::F32 { 2e-5 } else { 3e-3 };
                assert_close(&y_nf, &y_r, tol, tol, "!f16 fdr_summary fwd");
                assert_close(dx_nf, g_r.get(&x_r).unwrap(), tol, tol, "!f16 fdr_summary bwd");
            }
            // Also verify untracked packed-half non-contiguous view with identical pool size class (1024B in == 1024B out).
            with_no_grad(|| {
                let xc = Tensor::rand_uniform([2, 16, 4, 4], -3.0, 3.0, &mut rng);
                let xpad = Tensor::cat(&[&Tensor::zeros([1, 16, 4, 4]), &xc], 0).unwrap();
                let xsrc = to_dev(&xpad.transpose(2, 3).unwrap().contiguous().unwrap(), dev_nf, DType::F16);
                let xview = xsrc.transpose(2, 3).unwrap().narrow(0, 1, 2).unwrap();
                let yg = try_fdr_summary(&xview, 4, DType::F32).unwrap().unwrap();
                let yr = fdr_summary_ref(&quant_f16(&xc), 4, DType::F32);
                assert_close(&yg, &yr, 3e-3, 3e-3, "!f16 no_grad noncontig packed rm=4");
            });
            ctx_nf.sync().unwrap();
            assert_registered(&ctx_nf, "fdr_summary !f16");
        }
    }
    assert_registered(&ctx, "fdr_summary parity");
}

#[test]
fn fdr_film_silu_parity_dtypes_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    let mut rng = Rng::seed(3320);
    let has_f16 = ctx.caps().shader_f16;

    // 1. Parity across VEC4 (4x4, 32x32 multi-tile) & non-VEC4 (5x7), F32, AMP (H=F16, G/B=F32), full F16, mixed up_dt.
    let dtype_modes: Vec<(DType, DType, DType, DType)> = if has_f16 {
        vec![
            (DType::F32, DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F32, DType::F32, DType::F16),
            (DType::F16, DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16, DType::F16),
            (DType::F32, DType::F16, DType::F32, DType::F16),
        ]
    } else {
        vec![(DType::F32, DType::F32, DType::F32, DType::F32)]
    };

    for &(h_dt, g_dt, b_dt, up_dt) in &dtype_modes {
        for &(b, c, hh, ww) in &[(2usize, 8usize, 4usize, 4usize), (2, 7, 5, 7), (8, 16, 32, 32)] {
            let h_cpu = Tensor::rand_uniform([b, c, hh, ww], -3.0, 3.0, &mut rng);
            let g_cpu = Tensor::rand_uniform([c], -2.0, 2.0, &mut rng);
            let b_cpu = Tensor::rand_uniform([c], -1.0, 1.0, &mut rng);
            let up_cpu = Tensor::rand_uniform([b, c, hh, ww], -1.0, 1.0, &mut rng);

            let q = |t: &Tensor, dt: DType| if dt == DType::F16 { quant_f16(t) } else { t.detach() };
            let hr = q(&h_cpu, h_dt).requires_grad_();
            let gr = q(&g_cpu, g_dt).requires_grad_();
            let br = q(&b_cpu, b_dt).requires_grad_();
            let yr = fdr_film_ref(&hr, &gr, &br);
            let g_ref = yr.backward_with(&q(&up_cpu, up_dt)).unwrap();

            let hg = leaf(&h_cpu, dev, h_dt);
            let gg = leaf(&g_cpu, dev, g_dt);
            let bg = leaf(&b_cpu, dev, b_dt);
            let yg = try_fdr_film_silu(&hg, &gg, &bg).unwrap().unwrap();
            assert_eq!(yg.dtype(), h_dt);
            assert_eq!(yg.dims(), &[b, c, hh, ww]);
            let g_gpu = yg.backward_with(&to_dev(&up_cpu, dev, up_dt)).unwrap();

            let dh = g_gpu.get(&hg).unwrap();
            let dg = g_gpu.get(&gg).unwrap();
            let db = g_gpu.get(&bg).unwrap();
            assert_eq!((dh.dtype(), dg.dtype(), db.dtype()), (h_dt, g_dt, b_dt));

            let all_f32 =
                h_dt == DType::F32 && g_dt == DType::F32 && b_dt == DType::F32 && up_dt == DType::F32;
            let (y_tol, p_tol) = if all_f32 { (2e-5, 5e-4) } else { (3e-3, 5e-2) };
            let lbl = format!("film {b}x{c}x{hh}x{ww} {h_dt}/{g_dt}/{b_dt} up={up_dt}");
            assert_close(&yg, &yr, y_tol, y_tol, &format!("{lbl} y"));
            assert_close(dh, g_ref.get(&hr).unwrap(), y_tol, y_tol, &format!("{lbl} dh"));
            assert_close(dg, g_ref.get(&gr).unwrap(), p_tol, 3e-3, &format!("{lbl} dg"));
            assert_close(db, g_ref.get(&br).unwrap(), p_tol, 3e-3, &format!("{lbl} db"));

            // Deterministic repeatability on multi-tile reduction!
            if hh == 32 && all_f32 {
                let g_gpu2 = yg.backward_with(&to_dev(&up_cpu, dev, up_dt)).unwrap();
                assert_eq!(f32_bits(dg), f32_bits(g_gpu2.get(&gg).unwrap()), "{lbl} dg deterministic");
                assert_eq!(f32_bits(db), f32_bits(g_gpu2.get(&bg).unwrap()), "{lbl} db deterministic");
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
        let h_v = h_src.transpose(2, 3).unwrap();
        let g_pad = Tensor::cat(&[&Tensor::zeros([2]), &g_cpu], 0).unwrap();
        let g_src = leaf(&g_pad, dev, DType::F32);
        let g_v = g_src.narrow(0, 2, c).unwrap();
        let b_pad = Tensor::cat(&[&Tensor::zeros([3]), &b_cpu], 0).unwrap();
        let b_src = leaf(&b_pad, dev, DType::F32);
        let b_v = b_src.narrow(0, 3, c).unwrap();

        let y_gpu = try_fdr_film_silu(&h_v, &g_v, &b_v).unwrap().unwrap();
        let up_t = to_dev(&up_cpu.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(2, 3)
            .unwrap();
        let g_gpu = y_gpu.backward_with(&up_t).unwrap();

        let hr = h_cpu.detach().requires_grad_();
        let gr = g_cpu.detach().requires_grad_();
        let br = b_cpu.detach().requires_grad_();
        let yr = fdr_film_ref(&hr, &gr, &br);
        let g_ref = yr.backward_with(&up_cpu).unwrap();

        assert_close(&y_gpu, &yr, 2e-5, 2e-5, "film noncontig y");
        assert_close(
            &g_gpu.get(&h_src).unwrap().transpose(2, 3).unwrap(),
            g_ref.get(&hr).unwrap(),
            2e-5,
            2e-5,
            "film noncontig dh",
        );
        assert_close(
            &g_gpu.get(&g_src).unwrap().narrow(0, 2, c).unwrap(),
            g_ref.get(&gr).unwrap(),
            5e-5,
            5e-5,
            "film noncontig dg",
        );
        assert_close(
            &g_gpu.get(&b_src).unwrap().narrow(0, 3, c).unwrap(),
            g_ref.get(&br).unwrap(),
            5e-5,
            5e-5,
            "film noncontig db",
        );
    }

    // 3. CPU returns Ok(None); `!shader_f16` runs F32 fused and returns Ok(None) cleanly for any F16 input.
    {
        let h_cpu = Tensor::rand_uniform([2, 8, 4, 4], -2.0, 2.0, &mut rng).requires_grad_();
        let g_cpu = Tensor::rand_uniform([8], -1.0, 1.0, &mut rng).requires_grad_();
        let b_cpu = Tensor::rand_uniform([8], -0.5, 0.5, &mut rng).requires_grad_();
        assert!(try_fdr_film_silu(&h_cpu, &g_cpu, &b_cpu).unwrap().is_none());

        if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
            assert!(!ctx_nf.caps().shader_f16);
            let hg = leaf(&h_cpu, dev_nf, DType::F32);
            let gg = leaf(&g_cpu, dev_nf, DType::F32);
            let bg = leaf(&b_cpu, dev_nf, DType::F32);
            let y_nf = try_fdr_film_silu(&hg, &gg, &bg).unwrap().unwrap();
            let y_r = fdr_film_ref(&h_cpu, &g_cpu, &b_cpu);
            assert_close(&y_nf, &y_r, 2e-5, 2e-5, "!f16 film f32 fwd");
            let gs = y_nf.sum_all().unwrap().backward().unwrap();
            let gr = y_r.sum_all().unwrap().backward().unwrap();
            assert_close(gs.get(&hg).unwrap(), gr.get(&h_cpu).unwrap(), 2e-5, 2e-5, "!f16 film dh");
            assert_close(gs.get(&gg).unwrap(), gr.get(&g_cpu).unwrap(), 1e-4, 1e-4, "!f16 film dg");
            assert_close(gs.get(&bg).unwrap(), gr.get(&b_cpu).unwrap(), 1e-4, 1e-4, "!f16 film db");

            // Any F16 input on `!shader_f16` returns Ok(None) cleanly.
            let h16 = to_dev(&h_cpu, dev_nf, DType::F16);
            let g16 = to_dev(&g_cpu, dev_nf, DType::F16);
            let b16 = to_dev(&b_cpu, dev_nf, DType::F16);
            assert!(try_fdr_film_silu(&h16, &gg, &bg).unwrap().is_none());
            assert!(try_fdr_film_silu(&hg, &g16, &bg).unwrap().is_none());
            assert!(try_fdr_film_silu(&hg, &gg, &b16).unwrap().is_none());
            ctx_nf.sync().unwrap();
            assert_registered(&ctx_nf, "fdr_film_silu !f16");
        }
    }
    assert_registered(&ctx, "fdr_film_silu parity");
}

#[test]
fn fdr_train_finite_diff_grad_checks_on_gpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    let mut rng = Rng::seed(3330);
    let opts = GradCheck { eps: 5e-3, atol: 2e-3, rtol: 1e-2, max_checks: 64, seed: 3331 };

    // 1. fdr_summary finite-difference check via both `grad_check_with` (rm=4, 16) and exhaustive `gpu_finite_diff_check` (rm=4).
    for &(b, rm, h, w) in &[(1usize, 4usize, 2usize, 2usize), (1, 16, 2, 3)] {
        let x_cpu = Tensor::rand_uniform([b, 4 * rm, h, w], -2.5, 2.5, &mut rng);
        grad_check_with(
            |v| {
                let xg = v[0].to_device(dev)?;
                try_fdr_summary(&xg, rm, DType::F32)?.unwrap().to_device(Device::Cpu)
            },
            std::slice::from_ref(&x_cpu),
            &opts,
        )
        .unwrap();
        if rm == 4 {
            let x = x_cpu.to_device(dev).unwrap();
            let wt = Tensor::randn([b, 8, h, w], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
            gpu_finite_diff_check(
                &[x],
                |v| try_fdr_summary(&v[0], rm, DType::F32).unwrap().unwrap().mul(&wt).unwrap(),
                2e-3,
                "fdr_summary fd rm=4",
            );
        }
    }

    // 2. fdr_film_silu finite-difference check for both VEC4 (2x2=4) and non-VEC4 (2x3=6).
    for &(b, c, hh, ww) in &[(1usize, 3usize, 2usize, 2usize), (1, 3, 2, 3)] {
        let h_cpu = Tensor::rand_uniform([b, c, hh, ww], -2.5, 2.5, &mut rng);
        let g_cpu = Tensor::rand_uniform([c], -1.5, 1.5, &mut rng);
        let b_cpu = Tensor::rand_uniform([c], -1.0, 1.0, &mut rng);
        grad_check_with(
            |v| {
                let (hg, gg, bg) = (v[0].to_device(dev)?, v[1].to_device(dev)?, v[2].to_device(dev)?);
                try_fdr_film_silu(&hg, &gg, &bg)?.unwrap().to_device(Device::Cpu)
            },
            &[h_cpu.clone(), g_cpu.clone(), b_cpu.clone()],
            &opts,
        )
        .unwrap();
        let wt = Tensor::randn([b, c, hh, ww], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        gpu_finite_diff_check(
            &[h_cpu.to_device(dev).unwrap(), g_cpu.to_device(dev).unwrap(), b_cpu.to_device(dev).unwrap()],
            |v| try_fdr_film_silu(&v[0], &v[1], &v[2]).unwrap().unwrap().mul(&wt).unwrap(),
            2e-3,
            &format!("fdr_film_silu fd {hh}x{ww}"),
        );
    }
    assert_registered(&ctx, "fdr_train fd");
}

#[test]
fn fdr_train_extremes_nan_inf_partial_grad_scaler_inplace_and_poison() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    // 1. fdr_summary extreme logits (±500, partial -Inf, all -Inf, +Inf, NaN) + non-finite upstream grads.
    {
        let (b, rm, h, w) = (1usize, 4usize, 2usize, 4usize); // hw = 8
        let hw = h * w;
        let mut x_data = vec![0.5f32; b * 4 * rm * hw];
        // Pixel 0, side 0: partial -Inf + normal
        x_data[hw] = f32::NEG_INFINITY;
        x_data[2 * hw] = 1.5;
        // Pixel 1, side 0: extreme ±500
        x_data[1] = 500.0;
        x_data[hw + 1] = -500.0;
        // Pixel 2, side 0: NaN
        x_data[2 * hw + 2] = f32::NAN;
        // Pixel 3, side 0: +Inf
        x_data[3] = f32::INFINITY;
        // Pixel 4, side 0: all -Inf
        for k in 0..rm {
            x_data[k * hw + 4] = f32::NEG_INFINITY;
        }
        // Pixel 5..7, side 0..3: normal, with non-finite upstream grads on pixel 5,6,7 side 1
        let mut up_data = vec![0.75f32; b * 8 * hw];
        up_data[hw + 5] = f32::NAN; // gd = NaN on side 1, px 5
        up_data[5 * hw + 6] = f32::NAN; // ge = NaN on side 1, px 6
        up_data[hw + 7] = f32::INFINITY; // gd = +Inf on side 1, px 7
        up_data[6 * hw + 7] = f32::NEG_INFINITY; // ge = -Inf on side 2, px 7

        let x_cpu = Tensor::from_vec(x_data, [b, 4 * rm, h, w]).unwrap();
        let up_cpu = Tensor::from_vec(up_data, [b, 8, h, w]).unwrap();

        let x_ref = x_cpu.detach().requires_grad_();
        let y_ref = fdr_summary_ref(&x_ref, rm, DType::F32);
        let g_ref = y_ref.backward_with(&up_cpu).unwrap();

        let x_gpu = leaf(&x_cpu, dev, DType::F32);
        let y_gpu = try_fdr_summary(&x_gpu, rm, DType::F32).unwrap().unwrap();
        let g_gpu = y_gpu.backward_with(&to_dev(&up_cpu, dev, DType::F32)).unwrap();

        assert_nan_pattern_matches(&y_gpu, &y_ref, 2e-5, 2e-5, "fdr_summary extreme fwd");
        assert_nan_pattern_matches(
            g_gpu.get(&x_gpu).unwrap(),
            g_ref.get(&x_ref).unwrap(),
            2e-5,
            2e-5,
            "fdr_summary extreme bwd",
        );
    }

    // 2. fdr_film_silu extreme values (h=±500, ±Inf, NaN; g=±50, ±Inf, NaN; dy=NaN/±Inf).
    {
        let (b, c, hh, ww) = (1usize, 9usize, 2usize, 2usize); // VEC4 = true (hw=4)
        let mut h_data = vec![0.5f32; b * c * 4];
        h_data[0] = 500.0; // ch 0: large positive u -> dsilu = 1.0
        h_data[1] = -500.0; // ch 0: large negative u -> dsilu = 0.0
        h_data[2] = 25.0; // ch 0: > 20 -> dsilu = 1.0
        h_data[3] = -25.0; // ch 0: < -20 -> dsilu = 0.0
        h_data[4] = f32::NAN; // ch 1: NaN input
        h_data[8] = f32::INFINITY; // ch 2: +Inf input
        h_data[9] = f32::NEG_INFINITY; // ch 2: -Inf input
        let g_data = vec![0.3f32, 0.2, 0.5, 50.0, -50.0, 0.4, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let b_data = vec![0.1f32, -0.2, 0.0, 0.5, -0.5, 0.2, 0.1, 0.25, -0.35];
        let mut up_data = vec![1.25f32; b * c * 4];
        up_data[3 * 4 + 1] = f32::NAN; // ch 3: NaN upstream grad with |g|=50
        up_data[5 * 4] = f32::INFINITY; // ch 5: +Inf upstream grad with normal g=0.4

        let h_cpu = Tensor::from_vec(h_data, [b, c, hh, ww]).unwrap();
        let g_cpu = Tensor::from_vec(g_data, [c]).unwrap();
        let b_cpu = Tensor::from_vec(b_data, [c]).unwrap();
        let up_cpu = Tensor::from_vec(up_data, [b, c, hh, ww]).unwrap();

        let hr = leaf(&h_cpu, dev, DType::F32);
        let gr = leaf(&g_cpu, dev, DType::F32);
        let br = leaf(&b_cpu, dev, DType::F32);
        let yr = fdr_film_ref(&hr, &gr, &br);
        let up_gpu = to_dev(&up_cpu, dev, DType::F32);
        let g_ref = yr.backward_with(&up_gpu).unwrap();

        let hg = leaf(&h_cpu, dev, DType::F32);
        let gg = leaf(&g_cpu, dev, DType::F32);
        let bg = leaf(&b_cpu, dev, DType::F32);
        let yg = try_fdr_film_silu(&hg, &gg, &bg).unwrap().unwrap();
        let g_gpu = yg.backward_with(&up_gpu).unwrap();

        assert_nan_pattern_matches(&yg, &yr, 2e-5, 2e-5, "film extreme y");
        assert_nan_pattern_matches(
            g_gpu.get(&hg).unwrap(),
            g_ref.get(&hr).unwrap(),
            2e-5,
            2e-5,
            "film extreme dh",
        );
        assert_nan_pattern_matches(
            g_gpu.get(&gg).unwrap(),
            g_ref.get(&gr).unwrap(),
            5e-5,
            5e-5,
            "film extreme dg",
        );
        assert_nan_pattern_matches(
            g_gpu.get(&bg).unwrap(),
            g_ref.get(&br).unwrap(),
            5e-5,
            5e-5,
            "film extreme db",
        );
        // Verify ch 0 (h = ±500, ±25), ch 4 (g = -50), ch 5 (up = +Inf), and ch 7/8 (g = ±Inf -> tanh_safe = ±1.0).
        let yv = f32s(&yg);
        let dh = f32s(g_gpu.get(&hg).unwrap());
        let dg = f32s(g_gpu.get(&gg).unwrap());
        let db = f32s(g_gpu.get(&bg).unwrap());
        assert!(dh[0..4].iter().all(|v| v.is_finite()), "ch 0 dh must be finite: {:?}", &dh[0..4]);
        assert!(dg[0].is_finite() && db[0].is_finite());
        assert_eq!(&dh[16..20], &[0.0; 4]);
        assert_eq!(dg[4], 0.0);
        assert!(db[4].is_finite());
        assert!(dg[5].is_infinite() && dg[5] > 0.0);
        assert!(db[5].is_infinite() && db[5] > 0.0);
        // ch 7: g = +Inf -> tanh_safe(+Inf) = +1.0, scale = 2.0, sech^2 = 0.0
        assert!(yv[28..32].iter().all(|v| v.is_finite()));
        assert!(dh[28..32].iter().all(|v| v.is_finite() && *v > 0.0));
        assert_eq!(dg[7], 0.0);
        assert!(db[7].is_finite());
        // ch 8: g = -Inf -> tanh_safe(-Inf) = -1.0, scale = 0.0, sech^2 = 0.0
        assert!(yv[32..36].iter().all(|v| v.is_finite()));
        assert_eq!(&dh[32..36], &[0.0; 4]);
        assert_eq!(dg[8], 0.0);
        assert!(db[8].is_finite());
    }

    // 3. Partial requires_grad subsets on try_fdr_film_silu + dispatch count check for only-h.
    {
        let mut rng = Rng::seed(3340);
        let h_cpu = Tensor::rand_uniform([2, 8, 4, 4], -1.5, 1.5, &mut rng);
        let g_cpu = Tensor::rand_uniform([8], -0.8, 0.8, &mut rng);
        let b_cpu = Tensor::rand_uniform([8], -0.4, 0.4, &mut rng);
        let up_cpu = Tensor::rand_uniform([2, 8, 4, 4], -1.0, 1.0, &mut rng);
        let hr = h_cpu.detach().requires_grad_();
        let gr = g_cpu.detach().requires_grad_();
        let br = b_cpu.detach().requires_grad_();
        let g_ref = fdr_film_ref(&hr, &gr, &br).backward_with(&up_cpu).unwrap();
        let up_gpu = to_dev(&up_cpu, dev, DType::F32);

        for (req_h, req_g, req_b) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (false, true, true),
            (true, true, false),
            (false, false, false),
        ] {
            let mut ht = to_dev(&h_cpu, dev, DType::F32).detach();
            let mut gt = to_dev(&g_cpu, dev, DType::F32).detach();
            let mut bt = to_dev(&b_cpu, dev, DType::F32).detach();
            if req_h {
                ht = ht.requires_grad_();
            }
            if req_g {
                gt = gt.requires_grad_();
            }
            if req_b {
                bt = bt.requires_grad_();
            }
            let out = try_fdr_film_silu(&ht, &gt, &bt).unwrap().unwrap();
            if !req_h && !req_g && !req_b {
                assert!(!out.requires_grad());
                continue;
            }
            let (gs, ops) = trace_ops(&ctx, || out.backward_with(&up_gpu).unwrap());
            let names: Vec<_> = ops.iter().map(|o| o.name).collect();
            if req_h && !req_g && !req_b {
                assert_eq!(names, vec!["fdr_film_silu_bwd_dx_part"], "only-h must skip reduce");
            } else {
                assert_eq!(names, vec!["fdr_film_silu_bwd_dx_part", "fdr_film_silu_bwd_reduce"]);
            }
            assert_eq!(gs.get(&ht).is_some(), req_h);
            assert_eq!(gs.get(&gt).is_some(), req_g);
            assert_eq!(gs.get(&bt).is_some(), req_b);
            if req_h {
                assert_close(gs.get(&ht).unwrap(), g_ref.get(&hr).unwrap(), 2e-5, 2e-5, "partial dh");
            }
            if req_g {
                assert_close(gs.get(&gt).unwrap(), g_ref.get(&gr).unwrap(), 5e-5, 5e-5, "partial dg");
            }
            if req_b {
                assert_close(gs.get(&bt).unwrap(), g_ref.get(&br).unwrap(), 5e-5, 5e-5, "partial db");
            }
        }
    }

    // 4. DeviceMismatch, ModifiedInPlace, GradScaler, and zero-dim under poison_uninit.
    {
        let mut rng = Rng::seed(3350);
        let x_g = leaf(&Tensor::rand_uniform([1, 16, 2, 2], -1.0, 1.0, &mut rng), dev, DType::F32);
        let y_s = try_fdr_summary(&x_g, 4, DType::F32).unwrap().unwrap();
        let up_cpu = Tensor::ones([1, 8, 2, 2]);
        assert!(matches!(y_s.backward_with(&up_cpu), Err(CoreError::DeviceMismatch { .. })));

        let h_g = leaf(&Tensor::rand_uniform([1, 4, 2, 2], -1.0, 1.0, &mut rng), dev, DType::F32);
        let g_g = leaf(&Tensor::rand_uniform([4], -0.5, 0.5, &mut rng), dev, DType::F32);
        let b_g = leaf(&Tensor::rand_uniform([4], -0.5, 0.5, &mut rng), dev, DType::F32);
        assert!(matches!(
            try_fdr_film_silu(&h_g, &Tensor::zeros([4]), &b_g),
            Err(CoreError::DeviceMismatch { .. })
        ));
        let y_f = try_fdr_film_silu(&h_g, &g_g, &b_g).unwrap().unwrap();
        assert!(matches!(
            y_f.backward_with(&Tensor::ones([1, 4, 2, 2])),
            Err(CoreError::DeviceMismatch { .. })
        ));

        // ModifiedInPlace catches mutation of saved inputs!
        let x_m = leaf(&Tensor::rand_uniform([1, 16, 2, 2], -1.0, 1.0, &mut rng), dev, DType::F32);
        let l_s = try_fdr_summary(&x_m, 4, DType::F32).unwrap().unwrap().sum_all().unwrap();
        {
            let _ng = no_grad();
            x_m.copy_from(&x_m.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(matches!(l_s.backward(), Err(CoreError::ModifiedInPlace { .. })));

        let h_m = leaf(&Tensor::rand_uniform([1, 4, 2, 2], -1.0, 1.0, &mut rng), dev, DType::F32);
        let l_f = try_fdr_film_silu(&h_m, &g_g, &b_g).unwrap().unwrap().sum_all().unwrap();
        {
            let _ng = no_grad();
            h_m.copy_from(&h_m.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(matches!(l_f.backward(), Err(CoreError::ModifiedInPlace { .. })));

        // Zero-dim film under poison_uninit (must zero out dg/db without reading uninitialized memory).
        let z_h = Tensor::zeros_with([0, 4, 2, 2], DType::F32, dev).unwrap().requires_grad_();
        let z_g = leaf(&Tensor::from_vec(vec![0.1, -0.2, 0.3, 0.0], [4]).unwrap(), dev, DType::F32);
        let z_b = leaf(&Tensor::zeros([4]), dev, DType::F32);
        let z_y = try_fdr_film_silu(&z_h, &z_g, &z_b).unwrap().unwrap();
        assert_eq!(z_y.dims(), &[0, 4, 2, 2]);
        let z_gs = z_y.backward_with(&Tensor::zeros_with([0, 4, 2, 2], DType::F32, dev).unwrap()).unwrap();
        assert_eq!(f32s(z_gs.get(&z_g).unwrap()), vec![0.0; 4]);
        assert_eq!(f32s(z_gs.get(&z_b).unwrap()), vec![0.0; 4]);
        // Also partial zero-dim (only db, so dg=None tests non-aliasing of PART vs DG dummy!).
        let z_y2 = try_fdr_film_silu(&z_h.detach(), &z_g.detach(), &z_b).unwrap().unwrap();
        let z_gs2 = z_y2.backward_with(&Tensor::zeros_with([0, 4, 2, 2], DType::F32, dev).unwrap()).unwrap();
        assert_eq!(f32s(z_gs2.get(&z_b).unwrap()), vec![0.0; 4]);

        // GradScaler high scale in F16 AMP.
        if ctx.caps().shader_f16 {
            let x16 = leaf(&Tensor::rand_uniform([2, 64, 4, 4], -1.0, 1.0, &mut rng), dev, DType::F16);
            let y16 = try_fdr_summary(&x16, 16, DType::F16).unwrap().unwrap();
            let gs16 = y16
                .backward_with(&Tensor::full_with([2, 8, 4, 4], 16_384.0, DType::F16, dev).unwrap())
                .unwrap();
            assert!(f32s(gs16.get(&x16).unwrap()).iter().all(|v| v.is_finite()));

            let h16 = leaf(&Tensor::rand_uniform([2, 8, 4, 4], -0.5, 0.5, &mut rng), dev, DType::F16);
            let gf = leaf(&Tensor::rand_uniform([8], -0.5, 0.5, &mut rng), dev, DType::F32);
            let bf = leaf(&Tensor::rand_uniform([8], -0.5, 0.5, &mut rng), dev, DType::F32);
            let yf = try_fdr_film_silu(&h16, &gf, &bf).unwrap().unwrap();
            let gsf =
                yf.backward_with(&Tensor::full_with([2, 8, 4, 4], 1024.0, DType::F16, dev).unwrap()).unwrap();
            assert!(f32s(gsf.get(&h16).unwrap()).iter().all(|v| v.is_finite()));
            assert!(f32s(gsf.get(&gf).unwrap()).iter().all(|v| v.is_finite()));
            assert!(f32s(gsf.get(&bf).unwrap()).iter().all(|v| v.is_finite()));
        }
    }
    assert_registered(&ctx, "fdr_train edges");
}

#[test]
fn fdr_train_forward_plans_dispatch_collapse_and_tape_vram_savings() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let mut rng = Rng::seed(3360);

    // 1. Dispatch collapse in training (fdr_summary: 1 fwd + 1 bwd; fdr_film_silu: 1 fwd + 2 bwd).
    {
        let x = leaf(&Tensor::rand_uniform([2, 64, 16, 16], -2.0, 2.0, &mut rng), dev, dt);
        let (y_s, fwd_s) = trace_ops(&ctx, || try_fdr_summary(&x, 16, dt).unwrap().unwrap());
        assert_eq!(fwd_s.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["fdr_summary"]);
        let up_s = Tensor::full_with([2, 8, 16, 16], 1.0, dt, dev).unwrap();
        let (_, bwd_s) = trace_ops(&ctx, || y_s.backward_with(&up_s).unwrap());
        assert_eq!(bwd_s.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["fdr_summary_bwd"]);

        let h = leaf(&Tensor::rand_uniform([2, 32, 16, 16], -2.0, 2.0, &mut rng), dev, dt);
        let g = leaf(&Tensor::rand_uniform([32], -0.5, 0.5, &mut rng), dev, DType::F32);
        let b = leaf(&Tensor::rand_uniform([32], -0.5, 0.5, &mut rng), dev, DType::F32);
        let (y_f, fwd_f) = trace_ops(&ctx, || try_fdr_film_silu(&h, &g, &b).unwrap().unwrap());
        assert_eq!(fwd_f.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["fdr_film_silu_fwd"]);
        let up_f = Tensor::full_with([2, 32, 16, 16], 1.0, dt, dev).unwrap();
        let (_, bwd_f) = trace_ops(&ctx, || y_f.backward_with(&up_f).unwrap());
        assert_eq!(
            bwd_f.iter().map(|o| o.name).collect::<Vec<_>>(),
            vec!["fdr_film_silu_bwd_dx_part", "fdr_film_silu_bwd_reduce"]
        );
    }

    // 2. ForwardPlans bit-exact replay under no_grad for both ops (1 dispatch each).
    {
        let x_d = to_dev(&Tensor::rand_uniform([2, 64, 8, 8], -2.0, 2.0, &mut rng), dev, dt);
        let h_d = to_dev(&Tensor::rand_uniform([2, 16, 8, 8], -2.0, 2.0, &mut rng), dev, dt);
        let g_d = to_dev(&Tensor::rand_uniform([16], -0.5, 0.5, &mut rng), dev, DType::F32);
        let b_d = to_dev(&Tensor::rand_uniform([16], -0.5, 0.5, &mut rng), dev, DType::F32);

        let direct_s = with_no_grad(|| try_fdr_summary(&x_d, 16, dt).unwrap().unwrap());
        let direct_f = with_no_grad(|| try_fdr_film_silu(&h_d, &g_d, &b_d).unwrap().unwrap());

        let plans = ForwardPlans::with_enabled(true);
        let run = || {
            with_no_grad(|| {
                plans
                    .run::<CoreError>(
                        &[33u64],
                        &x_d,
                        &|f| {
                            f(&h_d);
                            f(&g_d);
                            f(&b_d);
                        },
                        |inp| {
                            Ok(vec![
                                try_fdr_summary(inp, 16, dt)?.unwrap(),
                                try_fdr_film_silu(&h_d, &g_d, &b_d)?.unwrap(),
                            ])
                        },
                    )
                    .unwrap()
            })
        };
        let (_r1, r2) = (run(), run());
        assert!(plans.refusal().is_none());
        ctx.sync().unwrap();
        let (rep0, disp0) = (plans.replays(), ctx.work_stats().dispatches);
        let r3 = run();
        ctx.sync().unwrap();
        assert_eq!((plans.replays(), ctx.work_stats().dispatches - disp0), (rep0 + 1, 2));
        assert_eq!(f32_bits(&r2[0]), f32_bits(&direct_s));
        assert_eq!(f32_bits(&r2[1]), f32_bits(&direct_f));
        assert_eq!(f32_bits(&r3[0]), f32_bits(&r2[0]));
        assert_eq!(f32_bits(&r3[1]), f32_bits(&r2[1]));
    }

    // 3. Tape VRAM savings check (unfused saves F32 intermediates; fused saves ZERO intermediates!).
    {
        let bx = leaf(&Tensor::rand_uniform([8, 64, 40, 40], -2.0, 2.0, &mut rng), dev, dt);
        let h = leaf(&Tensor::rand_uniform([8, 64, 40, 40], -2.0, 2.0, &mut rng), dev, dt);
        let g = leaf(&Tensor::rand_uniform([64], -0.5, 0.5, &mut rng), dev, DType::F32);
        let b = leaf(&Tensor::rand_uniform([64], -0.5, 0.5, &mut rng), dev, DType::F32);
        ctx.sync().unwrap();

        let base = ctx.vram_stats().live_bytes;
        let u_s = fdr_summary_ref(&bx, 16, dt);
        let u_f = fdr_film_ref(&h, &g, &b);
        ctx.sync().unwrap();
        let unfused_delta = ctx.vram_stats().live_bytes.saturating_sub(base);
        drop((u_s, u_f));
        ctx.sync().unwrap();

        let base_f = ctx.vram_stats().live_bytes;
        let f_s = try_fdr_summary(&bx, 16, dt).unwrap().unwrap();
        let f_f = try_fdr_film_silu(&h, &g, &b).unwrap().unwrap();
        ctx.sync().unwrap();
        let fused_delta = ctx.vram_stats().live_bytes.saturating_sub(base_f);
        drop((f_s, f_f));
        ctx.sync().unwrap();

        assert!(
            fused_delta * 3 < unfused_delta,
            "expected >3x tape VRAM savings: unfused={unfused_delta}B vs fused={fused_delta}B"
        );
    }
    assert_registered(&ctx, "fdr_train plans+vram");
}

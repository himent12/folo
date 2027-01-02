//! Integration tests for differentiable ViT QKV/windowed FlashAttention GPU kernels:
//! `try_qkv_split_heads`, `try_vit_window_qkv_split`, `try_vit_window_unpartition`, `try_vit_qkv_flash_attn`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::{
    try_qkv_split_heads, try_vit_qkv_flash_attn, try_vit_window_qkv_split, try_vit_window_unpartition,
};

use crate::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_all_finite, assert_close, assert_deterministic,
    assert_modified_in_place, assert_nan_pattern_matches, assert_plan_replays, assert_registered, check_grad,
    check_unscaled_grads, f32_bits, f32s, gpu_finite_diff_sampled, leaf, measure_vram_delta, op_names,
    private_dev, private_no_f16_dev, randn, randn_s, rounded, rounded_leaf, to_dev, trace_ops, zeros_on,
};

type WinSpec = Option<(usize, usize, usize, usize, usize)>;

fn vit_attn(qkv: &Tensor, heads: usize, scale: f32, win: WinSpec) -> Tensor {
    try_vit_qkv_flash_attn(qkv, heads, scale, win).unwrap().unwrap()
}

fn unf_split(qkv: &Tensor, h: usize) -> (Tensor, Tensor, Tensor) {
    let (b, n, c3) = qkv.dims3().unwrap();
    let (c, hd) = (c3 / 3, c3 / (3 * h));
    let p = |o| {
        qkv.narrow(2, o, c)
            .unwrap()
            .reshape([b, n, h, hd])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
    };
    (p(0), p(c), p(2 * c))
}

fn unf_part(qkv: &Tensor, gh: usize, gw: usize, wh: usize, ww: usize, nr: usize) -> Tensor {
    let (b, _, c3) = qkv.dims3().unwrap();
    let (nwh, nww, wt) = (gh / wh, gw / ww, wh * ww);
    let nw = nwh * nww;
    let psp = |sp: &Tensor| {
        sp.reshape([b * nwh, wh, nww, ww * c3])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b * nw, wt, c3])
            .unwrap()
    };
    if nr == 0 {
        psp(qkv)
    } else {
        let rw = qkv
            .narrow(1, 0, nr)
            .unwrap()
            .unsqueeze(1)
            .unwrap()
            .repeat(&[1, nw, 1, 1])
            .unwrap()
            .reshape([b * nw, nr, c3])
            .unwrap();
        Tensor::cat(&[&rw, &psp(&qkv.narrow(1, nr, gh * gw).unwrap())], 1).unwrap()
    }
}

fn unf_unpart(ow: &Tensor, b: usize, gh: usize, gw: usize, wh: usize, ww: usize, nr: usize) -> Tensor {
    let (_, _, c) = ow.dims3().unwrap();
    let (nwh, nww, wt) = (gh / wh, gw / ww, wh * ww);
    let usp = |wsp: &Tensor| {
        wsp.reshape([b * nwh, nww, wh, ww * c])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b, gh * gw, c])
            .unwrap()
    };
    if nr == 0 {
        usp(ow)
    } else {
        let or = ow.narrow(1, 0, nr).unwrap().reshape([b, nwh * nww, nr, c]).unwrap().mean(1, false).unwrap();
        Tensor::cat(&[&or, &usp(&ow.narrow(1, nr, wt).unwrap())], 1).unwrap()
    }
}

fn unf_attn(qkv: &Tensor, h: usize, sc: f32, win: WinSpec) -> Tensor {
    let (b, n, c3) = qkv.dims3().unwrap();
    let c = c3 / 3;
    match win {
        None => {
            let (q, k, v) = unf_split(qkv, h);
            Tensor::flash_attn_with(&q, &k, &v, sc, false, 0, true).unwrap().reshape([b, n, c]).unwrap()
        }
        Some((gh, gw, wh, ww, nr)) => {
            let qw = unf_part(qkv, gh, gw, wh, ww, nr);
            let (bw, sw, _) = qw.dims3().unwrap();
            let (q, k, v) = unf_split(&qw, h);
            let ow = Tensor::flash_attn_with(&q, &k, &v, sc, false, 0, true)
                .unwrap()
                .reshape([bw, sw, c])
                .unwrap();
            unf_unpart(&ow, b, gh, gw, wh, ww, nr)
        }
    }
}

#[test]
fn vit_qkv_split_window_and_flash_attn_parity_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some(tc) = TcDevs::new() else { return };
    if tc.ctx_tc.caps().max_storage_buffers < 8 {
        return;
    }
    let Some((dev_nf, ctx_nf)) = private_no_f16_dev() else { return };

    // 1. Parity across vec4 & odd head dims, global & windowed, num_reg ∈ {0, 2, 4}, F32 / F16 non-TC / F16 TC.
    for (ci, &(b, n, h, hd, win)) in [
        (2usize, 16usize, 6usize, 64usize, None),
        (2, 11, 3, 10, None),
        (2, 64, 6, 64, Some((8usize, 8usize, 4usize, 4usize, 0usize))),
        (2, 68, 6, 64, Some((8, 8, 4, 4, 4))),
        (2, 26, 3, 10, Some((4, 6, 2, 3, 2))),
    ]
    .iter()
    .enumerate()
    {
        let (c, sc) = (h * hd, (hd as f32).powf(-0.5));
        let (qc, gc) = (
            randn_s(&[b, n, 3 * c], 12000 + ci as u64 * 17, 0.4),
            randn_s(&[b, n, c], 12001 + ci as u64 * 17, 0.4),
        );
        for (_, dev, dt, _, _) in tc.parity_targets(1e-3, 3e-2) {
            let tol = if dt == DType::F16 { 3e-2 } else { 1e-3 };
            let (qr, gr_in) = (rounded_leaf(&qc, dt), rounded(&gc, dt));
            let yr = unf_attn(&qr, h, sc, win);
            let gref = yr.backward_with(&gr_in).unwrap();
            let (qg, gg_in) = (leaf(&qc, dev, dt), to_dev(&gc, dev, dt));
            let yg = vit_attn(&qg, h, sc, win);
            assert_eq!(yg.dtype(), dt);
            assert_close(&yg, &yr, tol, tol, "vit fwd");
            check_grad(&yg.backward_with(&gg_in).unwrap(), &gref, &qg, &qr, tol, tol, "vit bwd");

            let (qsr, qsg) = (rounded_leaf(&qc, dt), leaf(&qc, dev, dt));
            let (q0, k0, v0) = match win {
                None => unf_split(&qsr, h),
                Some((gh, gw, wh, ww, nr)) => unf_split(&unf_part(&qsr, gh, gw, wh, ww, nr), h),
            };
            let (q1, k1, v1) = match win {
                None => try_qkv_split_heads(&qsg, h).unwrap().unwrap(),
                Some((gh, gw, wh, ww, nr)) => {
                    try_vit_window_qkv_split(&qsg, h, gh, gw, wh, ww, nr).unwrap().unwrap()
                }
            };
            let stol = if dt == DType::F16 { 1e-2 } else { 1e-5 };
            for (g, r) in [(&q1, &q0), (&k1, &k0), (&v1, &v0)] {
                assert_close(g, r, stol, stol, "split");
            }
            let wc = randn_s(q1.dims(), 12500 + ci as u64, 0.3);
            let (wr, wg) = (rounded(&wc, dt), to_dev(&wc, dev, dt));
            for mask in if ci == 0 || ci == 3 { &[1u8, 2, 4, 7][..] } else { &[7u8][..] } {
                let comb = |ts: [&Tensor; 3], w: &Tensor| {
                    [1u8, 2, 4]
                        .into_iter()
                        .zip(ts)
                        .filter(|&(bit, _)| (mask & bit) != 0)
                        .map(|(_, t)| t.mul(w).unwrap().sum_all().unwrap())
                        .reduce(|a, b| a.add(&b).unwrap())
                        .unwrap()
                };
                check_grad(
                    &comb([&q1, &k1, &v1], &wg).backward().unwrap(),
                    &comb([&q0, &k0, &v0], &wr).backward().unwrap(),
                    &qsg,
                    &qsr,
                    stol,
                    stol,
                    "split bwd",
                );
            }
            if let Some((gh, gw, wh, ww, nr)) = win {
                let owc = randn_s(&[b * (gh / wh) * (gw / ww), nr + wh * ww, c], 12700 + ci as u64, 0.4);
                let (owr, owg) = (rounded_leaf(&owc, dt), leaf(&owc, dev, dt));
                let (ur, ug) = (
                    unf_unpart(&owr, b, gh, gw, wh, ww, nr),
                    try_vit_window_unpartition(&owg, b, gh, gw, wh, ww, nr).unwrap().unwrap(),
                );
                assert_close(&ug, &ur, stol, stol, "unpart fwd");
                check_grad(
                    &ug.backward_with(&gg_in).unwrap(),
                    &ur.backward_with(&gr_in).unwrap(),
                    &owg,
                    &owr,
                    stol,
                    stol,
                    "unpart bwd",
                );
            }
        }
    }

    // 2. Non-contig view, GPU FD, GradScaler, NaN, MIP, !f16, ForwardPlans, determinism, dispatch, VRAM.
    let (dev, ctx) = (tc.dev_tc, &*tc.ctx_tc);
    let qw = randn_s(&[3, 20, 96], 13001, 0.3);
    let (qsr, qsg) = (
        qw.narrow(0, 1, 2).unwrap().detach().requires_grad_(),
        to_dev(&qw, dev, DType::F32).narrow(0, 1, 2).unwrap().detach().requires_grad_(),
    );
    let (ync, yncr) = (
        vit_attn(&qsg, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4))),
        unf_attn(&qsr, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4))),
    );
    assert_close(&ync, &yncr, 1e-4, 1e-4, "nc fwd");
    check_grad(
        &ync.mul(&ync).unwrap().sum_all().unwrap().backward().unwrap(),
        &yncr.mul(&yncr).unwrap().sum_all().unwrap().backward().unwrap(),
        &qsg,
        &qsr,
        1e-3,
        1e-3,
        "nc bwd",
    );

    for (sh, h, win) in [([1usize, 6, 48], 2usize, None), ([1, 13, 36], 2, Some((2, 6, 2, 3, 1)))] {
        let q0 = to_dev(&randn_s(&sh, 13100 + sh[1] as u64, 0.35), dev, DType::F32);
        let w = to_dev(&randn_s(&[sh[0], sh[1], sh[2] / 3], 13109, 0.5), dev, DType::F32);
        let sc = ((sh[2] / (3 * h)) as f32).powf(-0.5);
        gpu_finite_diff_sampled(
            &[q0],
            |x| vit_attn(&x[0], h, sc, win).mul(&w).unwrap(),
            Some(48),
            5e-3,
            "vit fd",
        );
    }

    if tc.has_f16() {
        for win in [None, Some((4, 4, 2, 2, 4))] {
            let n = if win.is_some() { 20 } else { 16 };
            let (qc, gc) = (randn_s(&[2, n, 384], 13201, 0.25), randn_s(&[2, n, 128], 13202, 0.25));
            let (qr, qg) = (rounded_leaf(&qc, DType::F16), leaf(&qc, dev, DType::F16));
            let gr = unf_attn(&qr, 2, 0.125, win).backward_with(&rounded(&gc, DType::F16)).unwrap();
            let gg = vit_attn(&qg, 2, 0.125, win)
                .backward_with(&to_dev(&gc.mul_scalar(65536.0).unwrap(), dev, DType::F16))
                .unwrap();
            check_unscaled_grads(&gg, &gr, 65536.0, &[("dqkv", &qg, &qr)], 4e-2, "scaler");
        }
    }

    let mut qv = f32s(&randn_s(&[1, 8, 48], 13301, 0.3));
    qv[17] = f32::NAN;
    let qcn = Tensor::from_vec(qv, [1, 8, 48]).unwrap();
    assert_nan_pattern_matches(
        &vit_attn(&to_dev(&qcn, dev, DType::F32), 2, 8.0f32.powf(-0.5), None),
        &unf_attn(&qcn, 2, 8.0f32.powf(-0.5), None),
        1e-4,
        1e-4,
        "vit NaN",
    );
    let om = vit_attn(&leaf(&randn(&[1, 8, 48], 13302), dev, DType::F32), 2, 8.0f32.powf(-0.5), None);
    assert_modified_in_place(&om, &om.sum_all().unwrap());
    assert_all_finite(
        &vit_attn(&leaf(&randn(&[1, 8, 48], 13303), dev_nf, DType::F32), 2, 8.0f32.powf(-0.5), None),
        "!f16",
    );
    let q16no = to_dev(&randn(&[1, 8, 48], 13303), dev_nf, DType::F16);
    assert!(
        try_qkv_split_heads(&q16no, 2).unwrap().is_none()
            && try_vit_qkv_flash_attn(&q16no, 2, 8.0f32.powf(-0.5), None).unwrap().is_none()
    );

    let mut srng = Rng::seed(13304);
    assert_plan_replays(
        701,
        &[],
        || to_dev(&Tensor::randn([1, 20, 96], 0.0, 0.3, &mut srng), dev, DType::F32),
        |x| Ok(try_vit_qkv_flash_attn(x, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4)))?.unwrap()),
        "plan win",
    );

    let (win, qb, go) = (
        Some((8, 8, 4, 4, 4)),
        to_dev(&randn_s(&[2, 68, 1152], 13401, 0.3), dev, DType::F32),
        to_dev(&randn_s(&[2, 68, 384], 13402, 0.3), dev, DType::F32),
    );
    assert_deterministic(4, "vit det", || {
        let q = qb.detach().requires_grad_();
        let y = vit_attn(&q, 6, 0.125, win);
        (f32_bits(&y), f32_bits(y.backward_with(&go).unwrap().get(&q).unwrap()))
    });
    let qtr = qb.detach().requires_grad_();
    let (ytr, fops) = trace_ops(ctx, || vit_attn(&qtr, 6, 0.125, win));
    let fnm = op_names(&fops);
    assert_eq!((fnm.len(), fnm[0], fnm[2]), (3, "vit_qkv_split", "vit_win_unpart_fwd"));
    let (_, bops) = trace_ops(ctx, || ytr.backward_with(&go).unwrap());
    let bnm = op_names(&bops);
    assert_eq!(
        (bnm[0], *bnm.last().unwrap(), bnm.iter().filter(|&&o| o == "vit_qkv_pack_bwd").count()),
        ("vit_win_unpart_bwd", "vit_qkv_pack_bwd", 1)
    );

    assert_eq!(
        measure_vram_delta(ctx, || try_qkv_split_heads(&qb.detach().requires_grad_(), 6).unwrap().unwrap()),
        measure_vram_delta(ctx, || with_no_grad(|| try_qkv_split_heads(&qb.detach(), 6).unwrap().unwrap()))
    );
    let meas = |f: fn(&Tensor, usize, f32, WinSpec) -> Tensor| {
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;
        ctx.reset_peak_memory();
        let q = qb.detach().requires_grad_();
        let (y, fo) = trace_ops(ctx, || f(&q, 6, 0.125, win));
        ctx.sync().unwrap();
        let (t, p) = (
            ctx.vram_stats().live_bytes.saturating_sub(base),
            ctx.peak_memory().peak_live_bytes.saturating_sub(base),
        );
        let (gs, bo) = trace_ops(ctx, || y.backward_with(&go).unwrap());
        drop((gs, y, q));
        ctx.sync().unwrap();
        (t, p, fo.len(), bo.len())
    };
    let ((tu, pu, dfu, dbu), (tf, pf, dff, dbf)) = (meas(unf_attn), meas(vit_attn));
    assert!(tf <= tu && pf < pu && dff < dfu && dbf < dbu);
    tc.assert_all_registered(&ctx_nf);
}

#[test]
fn vit_qkv_poison_zero_dim_and_f32_register_division() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }

    for (b, n, win) in [(0usize, 16usize, None), (2, 0, None), (0, 20, Some((4, 4, 2, 2, 4)))] {
        let qkv = zeros_on([b, n, 96], DType::F32, dev).requires_grad_();
        let y = vit_attn(&qkv, 4, 8.0f32.powf(-0.5), win);
        assert_eq!(
            (
                y.dims(),
                y.backward_with(&zeros_on([b, n, 32], DType::F32, dev)).unwrap().get(&qkv).unwrap().dims()
            ),
            (&[b, n, 32][..], &[b, n, 96][..])
        );
    }

    // `vit_win_unpart_bwd` divides register gradients in F32 before casting to F16 (`65536 / 4 = 16384`).
    if ctx.caps().shader_f16 {
        let mut gv = vec![2.0f32; 18 * 16];
        gv[..32].fill(65536.0);
        let gout = Tensor::from_vec(gv, [1, 18, 16]).unwrap().to_device(dev).unwrap();
        let ow = leaf(&randn_s(&[4, 6, 16], 15201, 0.25), dev, DType::F16);
        let dow = try_vit_window_unpartition(&ow, 1, 4, 4, 2, 2, 2)
            .unwrap()
            .unwrap()
            .backward_with(&gout)
            .unwrap()
            .get(&ow)
            .unwrap()
            .clone();
        assert_eq!(dow.dtype(), DType::F16);
        for (idx, chunk) in f32s(&dow).as_chunks::<16>().0.iter().enumerate() {
            let want = if (idx % 6) < 2 { 16384.0f32 } else { 2.0f32 };
            assert!(chunk.iter().all(|&v| v == want));
        }
        let win = Some((4, 4, 2, 2, 2));
        let q16 = leaf(&randn_s(&[1, 18, 48], 15202, 0.05), dev, DType::F16);
        let dq16 = vit_attn(&q16, 2, 8.0f32.powf(-0.5), win)
            .backward_with(&gout)
            .unwrap()
            .get(&q16)
            .unwrap()
            .clone();
        assert_eq!(dq16.dtype(), DType::F16);
        let q32 = q16.detach().to_dtype(DType::F32).unwrap().requires_grad_();
        let dq32 = vit_attn(&q32, 2, 8.0f32.powf(-0.5), win)
            .backward_with(&gout)
            .unwrap()
            .get(&q32)
            .unwrap()
            .clone();
        assert_close(&dq16, &dq32, 50.0, 2e-2, "F32->F16 dqkv");
    }
    assert_registered(&ctx, "vit_train_ops");
}

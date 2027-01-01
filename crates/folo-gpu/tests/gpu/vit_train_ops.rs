//! Integration tests for differentiable ViT QKV/windowed FlashAttention GPU kernels:
//! `try_qkv_split_heads`, `try_vit_window_qkv_split`, `try_vit_window_unpartition`, and
//! `try_vit_qkv_flash_attn` (forward/backward F32 & F16 TC/non-TC parity, partial grads, FD checks,
//! `GradScaler`, `NaN`, `ModifiedInPlace`, zero-dim `PoisonGuard`, `!shader_f16`, `ForwardPlans`,
//! 16-replay bitwise determinism, dispatch collapse, and tape/peak VRAM savings).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::{
    try_qkv_split_heads, try_vit_qkv_flash_attn, try_vit_window_qkv_split, try_vit_window_unpartition,
};

use crate::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_all_finite, assert_close, assert_modified_in_place,
    assert_nan_pattern_matches, assert_plan_replays, assert_registered, check_grad, check_unscaled_grads,
    f32_bits, f32s, gpu_finite_diff_sampled, leaf, measure_vram_delta, op_names, private_dev,
    private_no_f16_dev, randn, rounded, rounded_leaf, to_dev, trace_ops, zeros_on,
};

fn unfused_qkv_split(qkv: &Tensor, heads: usize) -> (Tensor, Tensor, Tensor) {
    let (b, n, c3) = qkv.dims3().unwrap();
    let c = c3 / 3;
    let hd = c / heads;
    let part = |off| {
        qkv.narrow(2, off, c)
            .unwrap()
            .reshape([b, n, heads, hd])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
    };
    (part(0), part(c), part(2 * c))
}

fn unfused_win_partition(qkv: &Tensor, gh: usize, gw: usize, wh: usize, ww: usize, num_reg: usize) -> Tensor {
    let (b, _, c3) = qkv.dims3().unwrap();
    let (nw_h, nw_w) = (gh / wh, gw / ww);
    let num_win = nw_h * nw_w;
    let win_tok = wh * ww;
    let part_sp = |sp: &Tensor| {
        sp.reshape([b * nw_h, wh, nw_w, ww * c3])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b * num_win, win_tok, c3])
            .unwrap()
    };
    if num_reg == 0 {
        part_sp(qkv)
    } else {
        let reg = qkv.narrow(1, 0, num_reg).unwrap();
        let sp = qkv.narrow(1, num_reg, gh * gw).unwrap();
        let reg_w = reg
            .unsqueeze(1)
            .unwrap()
            .repeat(&[1, num_win, 1, 1])
            .unwrap()
            .reshape([b * num_win, num_reg, c3])
            .unwrap();
        Tensor::cat(&[&reg_w, &part_sp(&sp)], 1).unwrap()
    }
}

fn unfused_win_unpartition(
    out_w: &Tensor,
    b: usize,
    gh: usize,
    gw: usize,
    wh: usize,
    ww: usize,
    num_reg: usize,
) -> Tensor {
    let (_, _, c) = out_w.dims3().unwrap();
    let (nw_h, nw_w) = (gh / wh, gw / ww);
    let num_win = nw_h * nw_w;
    let win_tok = wh * ww;
    let sp_n = gh * gw;
    let unpart_sp = |w_sp: &Tensor| {
        w_sp.reshape([b * nw_h, nw_w, wh, ww * c])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b, sp_n, c])
            .unwrap()
    };
    if num_reg == 0 {
        unpart_sp(out_w)
    } else {
        let out_reg = out_w
            .narrow(1, 0, num_reg)
            .unwrap()
            .reshape([b, num_win, num_reg, c])
            .unwrap()
            .mean(1, false)
            .unwrap();
        let out_sp = unpart_sp(&out_w.narrow(1, num_reg, win_tok).unwrap());
        Tensor::cat(&[&out_reg, &out_sp], 1).unwrap()
    }
}

fn unfused_vit_attn(
    qkv: &Tensor,
    heads: usize,
    scale: f32,
    window: Option<(usize, usize, usize, usize, usize)>,
) -> Tensor {
    let (b, n, c3) = qkv.dims3().unwrap();
    let c = c3 / 3;
    match window {
        None => {
            let (q, k, v) = unfused_qkv_split(qkv, heads);
            Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true).unwrap().reshape([b, n, c]).unwrap()
        }
        Some((gh, gw, wh, ww, num_reg)) => {
            let qkv_w = unfused_win_partition(qkv, gh, gw, wh, ww, num_reg);
            let (bw, seq_w, _) = qkv_w.dims3().unwrap();
            let (q, k, v) = unfused_qkv_split(&qkv_w, heads);
            let ow = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)
                .unwrap()
                .reshape([bw, seq_w, c])
                .unwrap();
            unfused_win_unpartition(&ow, b, gh, gw, wh, ww, num_reg)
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
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };

    // 1. Forward + backward parity across vec4 (`hd=64`, `dim=384`) and scalar odd (`hd=10`, `dim=30`),
    //    global + divisible windowed, `num_reg ∈ {0, 4}`, F32 / F16 non-TC / F16 TC.
    type VitCase<'a> = (&'a str, usize, usize, usize, usize, usize, usize, usize, Option<(usize, usize)>);
    let cases: &[VitCase<'_>] = &[
        ("global vec4", 2, 16, 6, 64, 0, 0, 0, None),
        ("global odd", 2, 11, 3, 10, 0, 0, 0, None),
        ("win vec4 r=0", 2, 64, 6, 64, 8, 8, 0, Some((4, 4))),
        ("win vec4 r=4", 2, 68, 6, 64, 8, 8, 4, Some((4, 4))),
        ("win odd r=2", 2, 26, 3, 10, 4, 6, 2, Some((2, 3))),
    ];
    for (ci, &(label, b, n, heads, hd, gh, gw, num_reg, win_hw)) in cases.iter().enumerate() {
        let c = heads * hd;
        let scale = (hd as f32).powf(-0.5);
        let win = win_hw.map(|(wh, ww)| (gh, gw, wh, ww, num_reg));
        let qkv_c = randn(&[b, n, 3 * c], 12000 + ci as u64 * 17).mul_scalar(0.4).unwrap();
        let go_c = randn(&[b, n, c], 12001 + ci as u64 * 17).mul_scalar(0.4).unwrap();

        for (mode_name, dev, dt, _, _) in tc.parity_targets(1e-3, 3e-2) {
            let (atol, rtol) = if dt == DType::F16 { (3e-2, 3e-2) } else { (1e-3, 1e-3) };
            let qkv_ref = rounded_leaf(&qkv_c, dt);
            let go_ref = rounded(&go_c, dt);
            let y_ref = unfused_vit_attn(&qkv_ref, heads, scale, win);
            let g_ref = y_ref.backward_with(&go_ref).unwrap();

            let qkv_g = leaf(&qkv_c, dev, dt);
            let go_g = to_dev(&go_c, dev, dt);
            let y_g = try_vit_qkv_flash_attn(&qkv_g, heads, scale, win).unwrap().expect("fused attn");
            assert_eq!(y_g.dtype(), dt);
            assert_close(&y_g, &y_ref, atol, rtol, &format!("attn fwd {label} {mode_name}"));
            let g_g = y_g.backward_with(&go_g).unwrap();
            check_grad(&g_g, &g_ref, &qkv_g, &qkv_ref, atol, rtol, &format!("attn bwd {label} {mode_name}"));

            // Standalone `try_qkv_split_heads` / `try_vit_window_qkv_split` + partial grads (`q`, `k`, `v`, `q+k`).
            let (qkv_s_ref, qkv_s_g) = (rounded_leaf(&qkv_c, dt), leaf(&qkv_c, dev, dt));
            let (qr, kr, vr) = match win {
                None => unfused_qkv_split(&qkv_s_ref, heads),
                Some((gh, gw, wh, ww, nr)) => {
                    unfused_qkv_split(&unfused_win_partition(&qkv_s_ref, gh, gw, wh, ww, nr), heads)
                }
            };
            let (qg, kg, vg) = match win {
                None => try_qkv_split_heads(&qkv_s_g, heads).unwrap().unwrap(),
                Some((gh, gw, wh, ww, nr)) => {
                    try_vit_window_qkv_split(&qkv_s_g, heads, gh, gw, wh, ww, nr).unwrap().unwrap()
                }
            };
            let split_tol = if dt == DType::F16 { 1e-2 } else { 1e-5 };
            assert_close(&qg, &qr, split_tol, split_tol, &format!("q {label} {mode_name}"));
            assert_close(&kg, &kr, split_tol, split_tol, &format!("k {label} {mode_name}"));
            assert_close(&vg, &vr, split_tol, split_tol, &format!("v {label} {mode_name}"));

            let wg_c = randn(qg.dims(), 12500 + ci as u64).mul_scalar(0.3).unwrap();
            let (wg_r, wg_g) = (rounded(&wg_c, dt), to_dev(&wg_c, dev, dt));
            for mask in [1u8, 2, 4, 3, 7] {
                let comb = |q: &Tensor, k: &Tensor, v: &Tensor, w: &Tensor| {
                    let mut acc: Option<Tensor> = None;
                    for (bit, t) in [(1u8, q), (2, k), (4, v)] {
                        if (mask & bit) != 0 {
                            let term = t.mul(w).unwrap().sum_all().unwrap();
                            acc = Some(match acc {
                                Some(prev) => prev.add(&term).unwrap(),
                                None => term,
                            });
                        }
                    }
                    acc.unwrap()
                };
                let gr = comb(&qr, &kr, &vr, &wg_r).backward().unwrap();
                let gg = comb(&qg, &kg, &vg, &wg_g).backward().unwrap();
                check_grad(
                    &gg,
                    &gr,
                    &qkv_s_g,
                    &qkv_s_ref,
                    split_tol,
                    split_tol,
                    &format!("split mask={mask} {label} {mode_name}"),
                );
            }
            if let Some((gh, gw, wh, ww, nr)) = win {
                let bw = b * (gh / wh) * (gw / ww);
                let seq_w = nr + wh * ww;
                let ow_c = randn(&[bw, seq_w, c], 12700 + ci as u64).mul_scalar(0.4).unwrap();
                let (ow_r, ow_g) = (rounded_leaf(&ow_c, dt), leaf(&ow_c, dev, dt));
                let ur = unfused_win_unpartition(&ow_r, b, gh, gw, wh, ww, nr);
                let ug = try_vit_window_unpartition(&ow_g, b, gh, gw, wh, ww, nr).unwrap().unwrap();
                assert_close(&ug, &ur, split_tol, split_tol, &format!("unpart fwd {label} {mode_name}"));
                let gr = ur.backward_with(&go_ref).unwrap();
                let gg = ug.backward_with(&go_g).unwrap();
                check_grad(
                    &gg,
                    &gr,
                    &ow_g,
                    &ow_r,
                    split_tol,
                    split_tol,
                    &format!("unpart bwd {label} {mode_name}"),
                );
            }
        }
    }

    // 2. Non-contiguous offset view on `qkv` + GPU finite-difference checks (global & windowed `num_reg=4`).
    let (dev, ctx) = (tc.dev_tc, &*tc.ctx_tc);
    let qkv_wide = randn(&[3, 20, 3 * 32], 13001).mul_scalar(0.3).unwrap();
    let qkv_slice_c = qkv_wide.narrow(0, 1, 2).unwrap().narrow(1, 0, 20).unwrap();
    let qkv_wide_g = to_dev(&qkv_wide, dev, DType::F32);
    let qkv_slice_g = qkv_wide_g.narrow(0, 1, 2).unwrap().detach().requires_grad_();
    let y_nc =
        try_vit_qkv_flash_attn(&qkv_slice_g, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4))).unwrap().unwrap();
    let qkv_slice_r = qkv_slice_c.detach().requires_grad_();
    let y_nc_r = unfused_vit_attn(&qkv_slice_r, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4)));
    assert_close(&y_nc, &y_nc_r, 1e-4, 1e-4, "non-contiguous view fwd");
    let g_nc = y_nc.mul(&y_nc).unwrap().sum_all().unwrap().backward().unwrap();
    let g_nc_r = y_nc_r.mul(&y_nc_r).unwrap().sum_all().unwrap().backward().unwrap();
    check_grad(&g_nc, &g_nc_r, &qkv_slice_g, &qkv_slice_r, 1e-3, 1e-3, "non-contiguous view bwd");

    // Finite-difference checks on global + windowed `try_vit_qkv_flash_attn` (including odd scalar `hd=6` & `vec4 hd=8`).
    for (tag, shape, heads, win) in [
        ("fd global vec4", [1usize, 6, 3 * 16], 2usize, None),
        ("fd win vec4 reg=2", [1, 18, 3 * 16], 2, Some((4, 4, 2, 2, 2))),
        ("fd win odd reg=1", [1, 13, 3 * 12], 2, Some((2, 6, 2, 3, 1))),
    ] {
        let qkv0 = to_dev(&randn(&shape, 13100 + heads as u64).mul_scalar(0.35).unwrap(), dev, DType::F32);
        let w = to_dev(
            &randn(&[shape[0], shape[1], shape[2] / 3], 13109).mul_scalar(0.5).unwrap(),
            dev,
            DType::F32,
        );
        let scale = ((shape[2] / (3 * heads)) as f32).powf(-0.5);
        gpu_finite_diff_sampled(
            &[qkv0],
            |xs| try_vit_qkv_flash_attn(&xs[0], heads, scale, win).unwrap().unwrap().mul(&w).unwrap(),
            Some(48),
            5e-3,
            tag,
        );
    }

    // 3. GradScaler(65536.0) in F16 (global & windowed `num_reg = 4`).
    if tc.has_f16() {
        let scale = 64.0f32.powf(-0.5);
        let loss_scale = 65536.0f32;
        for (tag, win) in [("scaler global", None), ("scaler win r=4", Some((4, 4, 2, 2, 4)))] {
            let n = if win.is_some() { 20 } else { 16 };
            let qkv_c = randn(&[2, n, 3 * 128], 13201).mul_scalar(0.25).unwrap();
            let go_c = randn(&[2, n, 128], 13202).mul_scalar(0.25).unwrap();
            let qkv_r = rounded_leaf(&qkv_c, DType::F16);
            let gr =
                unfused_vit_attn(&qkv_r, 2, scale, win).backward_with(&rounded(&go_c, DType::F16)).unwrap();
            let qkv_g = leaf(&qkv_c, dev, DType::F16);
            let y = try_vit_qkv_flash_attn(&qkv_g, 2, scale, win).unwrap().unwrap();
            let gg =
                y.backward_with(&to_dev(&go_c.mul_scalar(loss_scale).unwrap(), dev, DType::F16)).unwrap();
            check_unscaled_grads(&gg, &gr, loss_scale, &[("dqkv", &qkv_g, &qkv_r)], 4e-2, tag);
        }
    }

    // 4. NaN propagation + ModifiedInPlace on global output + `!shader_f16` fallback + `ForwardPlans` replay.
    {
        let mut qv = f32s(&randn(&[1, 8, 3 * 16], 13301).mul_scalar(0.3).unwrap());
        qv[17] = f32::NAN;
        let qkv_c = Tensor::from_vec(qv, [1, 8, 3 * 16]).unwrap();
        let y_r = unfused_vit_attn(&qkv_c, 2, 8.0f32.powf(-0.5), None);
        let y_g = try_vit_qkv_flash_attn(&to_dev(&qkv_c, dev, DType::F32), 2, 8.0f32.powf(-0.5), None)
            .unwrap()
            .unwrap();
        assert_nan_pattern_matches(&y_g, &y_r, 1e-4, 1e-4, "vit_qkv_flash_attn NaN");

        let qkv_m = leaf(&randn(&[1, 8, 3 * 16], 13302), dev, DType::F32);
        let out_m = try_vit_qkv_flash_attn(&qkv_m, 2, 8.0f32.powf(-0.5), None).unwrap().unwrap();
        let loss_m = out_m.sum_all().unwrap();
        assert_modified_in_place(&out_m, &loss_m);

        // `!shader_f16`: F32 works, F16 returns `Ok(None)`.
        let q32_no = leaf(&randn(&[1, 8, 3 * 16], 13303), dev_nof16, DType::F32);
        let y_no = try_vit_qkv_flash_attn(&q32_no, 2, 8.0f32.powf(-0.5), None).unwrap().expect("!f16 F32");
        assert_all_finite(&y_no, "!f16 F32 fwd");
        let q16_no = to_dev(&randn(&[1, 8, 3 * 16], 13303), dev_nof16, DType::F16);
        assert!(try_qkv_split_heads(&q16_no, 2).unwrap().is_none());
        assert!(try_vit_qkv_flash_attn(&q16_no, 2, 8.0f32.powf(-0.5), None).unwrap().is_none());

        // `ForwardPlans` bit-exact replay (global & windowed).
        let mut s_rng = Rng::seed(13304);
        assert_plan_replays(
            701,
            &[],
            || to_dev(&Tensor::randn([1, 20, 3 * 32], 0.0, 0.3, &mut s_rng), dev, DType::F32),
            |x| Ok(try_vit_qkv_flash_attn(x, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4)))?.unwrap()),
            "plan vit_qkv_flash_attn win",
        );
        assert_plan_replays(
            702,
            &[],
            || to_dev(&Tensor::randn([1, 16, 3 * 32], 0.0, 0.3, &mut s_rng), dev, DType::F32),
            |x| Ok(try_vit_qkv_flash_attn(x, 4, 8.0f32.powf(-0.5), None)?.unwrap()),
            "plan vit_qkv_flash_attn global",
        );
    }

    // 5. 16-replay bitwise determinism + dispatch count collapse + tape VRAM reduction.
    {
        let (b, gh, gw, wh, ww, nr, heads, hd) = (2, 8, 8, 4, 4, 4, 6, 64);
        let n = nr + gh * gw;
        let c = heads * hd;
        let scale = (hd as f32).powf(-0.5);
        let win = Some((gh, gw, wh, ww, nr));
        let qkv_base = to_dev(&randn(&[b, n, 3 * c], 13401).mul_scalar(0.3).unwrap(), dev, DType::F32);
        let go = to_dev(&randn(&[b, n, c], 13402).mul_scalar(0.3).unwrap(), dev, DType::F32);

        let run_once = || {
            let q = qkv_base.detach().requires_grad_();
            let y = try_vit_qkv_flash_attn(&q, heads, scale, win).unwrap().unwrap();
            let g = y.backward_with(&go).unwrap().get(&q).unwrap().clone();
            (f32_bits(&y), f32_bits(&g))
        };
        let (ref_y, ref_g) = run_once();
        for rep in 1..16 {
            let (yy, gg) = run_once();
            assert_eq!(yy, ref_y, "win fwd determinism rep {rep}");
            assert_eq!(gg, ref_g, "win bwd determinism rep {rep}");
        }

        // Dispatch counts: 3 fwd dispatches for windowed (2 for global), single `vit_qkv_pack_bwd` in bwd!
        let q_tr = qkv_base.detach().requires_grad_();
        let (y_tr, fwd_ops) =
            trace_ops(ctx, || try_vit_qkv_flash_attn(&q_tr, heads, scale, win).unwrap().unwrap());
        let fwd_names = op_names(&fwd_ops);
        assert_eq!(fwd_names.len(), 3, "windowed fwd dispatches: {fwd_names:?}");
        assert_eq!(fwd_names[0], "vit_qkv_split");
        assert_eq!(fwd_names[2], "vit_win_unpart_fwd");
        let (_, bwd_ops) = trace_ops(ctx, || y_tr.backward_with(&go).unwrap());
        let bwd_names = op_names(&bwd_ops);
        assert_eq!(bwd_names[0], "vit_win_unpart_bwd");
        assert_eq!(*bwd_names.last().unwrap(), "vit_qkv_pack_bwd");
        assert_eq!(bwd_names.iter().filter(|&&o| o == "vit_qkv_pack_bwd").count(), 1);

        // Standalone `try_qkv_split_heads` saves ZERO extra tape tensors beyond `(q, k, v)`.
        let split_vram_nograd = measure_vram_delta(ctx, || {
            with_no_grad(|| {
                let q = qkv_base.detach();
                try_qkv_split_heads(&q, heads).unwrap().unwrap()
            })
        });
        let split_vram_train = measure_vram_delta(ctx, || {
            let q = qkv_base.detach().requires_grad_();
            try_qkv_split_heads(&q, heads).unwrap().unwrap()
        });
        assert_eq!(
            split_vram_train, split_vram_nograd,
            "try_qkv_split_heads should save zero extra tape buffers (train={split_vram_train}, nograd={split_vram_nograd})"
        );

        // End-to-end windowed attention: zero extra tape VRAM, strictly lower peak VRAM, and
        // collapsed forward & backward dispatch counts vs unfused composite.
        type WinSpec = Option<(usize, usize, usize, usize, usize)>;
        let measure_peak_and_ops = |run_fn: fn(&Tensor, usize, f32, WinSpec) -> Tensor| {
            ctx.sync().unwrap();
            let base = ctx.vram_stats().live_bytes;
            ctx.reset_peak_memory();
            let q = qkv_base.detach().requires_grad_();
            let (y, f_ops) = trace_ops(ctx, || run_fn(&q, heads, scale, win));
            ctx.sync().unwrap();
            let tape = ctx.vram_stats().live_bytes.saturating_sub(base);
            let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
            let (gs, b_ops) = trace_ops(ctx, || y.backward_with(&go).unwrap());
            drop((gs, y, q));
            ctx.sync().unwrap();
            (tape, peak, f_ops.len(), b_ops.len())
        };
        let (tape_u, peak_u, df_u, db_u) = measure_peak_and_ops(unfused_vit_attn);
        let (tape_f, peak_f, df_f, db_f) =
            measure_peak_and_ops(|q, h, s, w| try_vit_qkv_flash_attn(q, h, s, w).unwrap().unwrap());
        assert!(tape_f <= tape_u, "fused tape VRAM ({tape_f}) must be <= unfused ({tape_u})");
        assert!(peak_f < peak_u, "fused peak VRAM ({peak_f}) must be < unfused ({peak_u})");
        assert!(
            df_f < df_u && db_f < db_u,
            "dispatches must collapse: fwd {df_u}->{df_f}, bwd {db_u}->{db_f}"
        );
    }

    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn vit_qkv_poison_guard_and_zero_dim() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }

    // Zero-dim ViT QKV & FlashAttention (`B=0`, `N=0`).
    for (b, n, win) in [(0usize, 16usize, None), (2, 0, None), (0, 20, Some((4, 4, 2, 2, 4)))] {
        let qkv = zeros_on([b, n, 3 * 32], DType::F32, dev).requires_grad_();
        let y = try_vit_qkv_flash_attn(&qkv, 4, 8.0f32.powf(-0.5), win).unwrap().unwrap();
        assert_eq!(y.dims(), &[b, n, 32]);
        let g = y.backward_with(&zeros_on([b, n, 32], DType::F32, dev)).unwrap();
        assert_eq!(g.get(&qkv).unwrap().dims(), &[b, n, 3 * 32]);
    }

    // Non-empty poisoned training forward + backward + `no_grad` overwrite every element cleanly.
    let qkv = leaf(&randn(&[2, 20, 3 * 32], 15101).mul_scalar(0.3).unwrap(), dev, DType::F32);
    let y_q = try_vit_qkv_flash_attn(&qkv, 4, 8.0f32.powf(-0.5), Some((4, 4, 2, 2, 4))).unwrap().unwrap();
    assert_all_finite(&y_q, "poison vit_qkv_flash_attn fwd");
    let g_q = y_q.backward_with(&to_dev(&randn(&[2, 20, 32], 15102), dev, DType::F32)).unwrap();
    assert_all_finite(g_q.get(&qkv).unwrap(), "poison vit_qkv_flash_attn bwd");

    let y_ng = with_no_grad(|| try_vit_qkv_flash_attn(&qkv, 4, 8.0f32.powf(-0.5), None).unwrap().unwrap());
    assert_all_finite(&y_ng, "poison vit_qkv_flash_attn no_grad");
    assert_registered(&ctx, "vit_train_ops poison");
}

#[test]
fn vit_win_unpart_bwd_divides_registers_in_f32_before_f16_cast() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if !ctx.caps().shader_f16 || ctx.caps().max_storage_buffers < 8 {
        return;
    }
    // 4 windows of 2×2 + 2 register tokens -> `num_win = 4`, `total_n = 18`, `seq_w = 6`.
    // An `F32` upstream register gradient of `65536.0` exceeds `F16` max (`65504.0`), whereas
    // `65536.0 / 4 = 16384.0` is exact in `F16`. `vit_win_unpart_bwd` must divide in `F32`
    // before casting to `F16` in both standalone and combined attention paths.
    let (b, gh, gw, wh, ww, num_reg, heads, hd) =
        (1usize, 4usize, 4usize, 2usize, 2usize, 2usize, 2usize, 8usize);
    let (c, num_win, seq_w, total_n) = (heads * hd, 4usize, num_reg + wh * ww, num_reg + gh * gw);
    let mut g_vec = vec![2.0f32; total_n * c];
    for elem in &mut g_vec[..num_reg * c] {
        *elem = 65536.0;
    }
    let g_out = Tensor::from_vec(g_vec, [b, total_n, c]).unwrap().to_device(dev).unwrap();

    // 1. Standalone `try_vit_window_unpartition` backward (`F32` upstream grad -> `F16` `d_out_w`).
    let out_w = leaf(&randn(&[b * num_win, seq_w, c], 15201).mul_scalar(0.25).unwrap(), dev, DType::F16);
    let y_unp = try_vit_window_unpartition(&out_w, b, gh, gw, wh, ww, num_reg).unwrap().unwrap();
    let d_out_w = y_unp.backward_with(&g_out).unwrap().get(&out_w).unwrap().clone();
    assert_eq!(d_out_w.dtype(), DType::F16);
    assert_all_finite(&d_out_w, "standalone vit_win_unpart_bwd F32->F16");
    let got_vals = d_out_w.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    for w in 0..num_win {
        for t in 0..seq_w {
            let want = if t < num_reg { 16384.0f32 } else { 2.0f32 };
            for ch in 0..c {
                let got = got_vals[(w * seq_w + t) * c + ch];
                assert_eq!(got, want, "win={w} tok={t} ch={ch}: got {got}, want {want}");
            }
        }
    }

    // 2. Combined `try_vit_qkv_flash_attn` backward (`F16` QKV, `F32` `g_out` with `65536` registers).
    let scale = (hd as f32).powf(-0.5);
    let qkv_cpu = randn(&[b, total_n, 3 * c], 15202).mul_scalar(0.05).unwrap();
    let qkv_f16 = leaf(&qkv_cpu, dev, DType::F16);
    let y_f16 =
        try_vit_qkv_flash_attn(&qkv_f16, heads, scale, Some((gh, gw, wh, ww, num_reg))).unwrap().unwrap();
    let dqkv_f16 = y_f16.backward_with(&g_out).unwrap().get(&qkv_f16).unwrap().clone();
    assert_eq!(dqkv_f16.dtype(), DType::F16);
    assert_all_finite(&dqkv_f16, "combined vit_qkv_flash_attn F32->F16 reg inv_win");

    // Compare against the exact `F32` reference on the same F16-rounded inputs.
    let qkv_ref = qkv_f16.detach().to_dtype(DType::F32).unwrap().requires_grad_();
    let y_ref =
        try_vit_qkv_flash_attn(&qkv_ref, heads, scale, Some((gh, gw, wh, ww, num_reg))).unwrap().unwrap();
    let dqkv_ref = y_ref.backward_with(&g_out).unwrap().get(&qkv_ref).unwrap().clone();
    assert_close(&dqkv_f16, &dqkv_ref, 50.0, 2e-2, "combined vit_qkv_flash_attn F32->F16 dqkv");
    assert_registered(&ctx, "vit_win_unpart_bwd F32->F16");
}

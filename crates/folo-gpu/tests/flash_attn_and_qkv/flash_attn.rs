//! FlashAttention GPU parity (F32, F16 non-TC, F16 TC), `GradScaler(65536)` safety, finite-difference
//! grad check, `ForwardPlans` replay, `MultiHeadAttention` dispatch audit, and VRAM materialisation check.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, autocast, no_grad, with_no_grad};
use folo_gpu::{ForwardPlans, GpuOptions};
use folo_nn::{Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};

use super::{
    TEST_LOCK, assert_close, f32s, gpu_finite_diff_check, private_dev, private_dev_opts, trace_ops,
    unfused_attn_ref,
};

#[test]
fn flash_attn_gpu_parity_f32_f16_tc_nontc_and_grad_check() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(22, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(23) else { return };
    ctx_notc.set_tensor_cores(false);
    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    if folo_gpu::kernels::coop::adapter_unavailable_reason(ctx_tc.adapter()).is_none() && has_f16 {
        assert!(
            has_tc,
            "adapter supports tensor cores but context disabled them: {}",
            ctx_tc.tensor_cores_status()
        );
    }
    let mut rng = Rng::seed(3030);

    // Sweep small/odd N (p5_attn: 1, 13, 36, 49, 64) + large N (144, 256, 576), all Omni head dims (16, 32, 48, 64, 128)
    // plus non-16-aligned (12), general non-4-aligned (10), and streaming hd>128 (160).
    let shapes = [
        (1usize, 2usize, 1usize, 1usize, 16usize, false, 0usize, false),
        (1, 2, 13, 13, 32, false, 0, true),
        (2, 4, 36, 36, 48, false, 0, true),   // p5_attn Nano
        (1, 4, 49, 49, 64, true, 0, false),   // odd causal
        (1, 4, 64, 64, 48, false, 0, true),   // p5_attn 8x8 Nano
        (1, 2, 144, 144, 32, true, 0, false), // causal 144
        (1, 2, 256, 256, 64, false, 0, true), // BottleneckAttnBlock 16x16
        (1, 2, 576, 576, 48, false, 0, true), // BottleneckAttnBlock 24x24 Nano
        (1, 2, 16, 24, 64, true, 8, true),    // KV-cache past_len=8
        (1, 2, 36, 36, 128, false, 0, false), // hd=128
        (1, 2, 13, 13, 12, false, 0, false),  // vec4 non-16-aligned
        (1, 2, 13, 13, 10, true, 0, true),    // gen non-4-aligned
        (1, 2, 9, 9, 160, false, 0, false),   // gen hd > 128
    ];

    for &(b, h, nq, nkv, hd, causal, past_len, out_bnhd) in &shapes {
        let scale = (hd as f32).powf(-0.5);
        let q_cpu = Tensor::randn([b, h, nq, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let k_cpu = Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let v_cpu = Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let o_ref = unfused_attn_ref(&q_cpu, &k_cpu, &v_cpu, scale, causal, past_len, out_bnhd);
        let go_cpu = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = o_ref.mul(&go_cpu).unwrap().sum_all().unwrap().backward().unwrap();

        let tag =
            format!("flash b={b} h={h} {nq}x{nkv} hd={hd} causal={causal} past={past_len} bnhd={out_bnhd}");

        // 1. GPU F32
        let q_g = q_cpu.detach().to_device(dev_tc).unwrap().requires_grad_();
        let k_g = k_cpu.detach().to_device(dev_tc).unwrap().requires_grad_();
        let v_g = v_cpu.detach().to_device(dev_tc).unwrap().requires_grad_();
        let go_g = go_cpu.to_device(dev_tc).unwrap();
        let (o_g, ops_f32) = trace_ops(&ctx_tc, || {
            Tensor::flash_attn_with(&q_g, &k_g, &v_g, scale, causal, past_len, out_bnhd).unwrap()
        });
        if ctx_tc.caps().max_storage_buffers >= 5 {
            assert_eq!(ops_f32.len(), 1, "{tag} F32: expected 1 flash_attn dispatch");
        }
        assert_close(&o_g, &o_ref, 2e-4, 2e-4, &format!("{tag} F32 fwd"));
        let g_g = o_g.mul(&go_g).unwrap().sum_all().unwrap().backward().unwrap();
        assert_close(g_g.get(&q_g).unwrap(), gr.get(&q_cpu).unwrap(), 5e-4, 5e-4, &format!("{tag} F32 dQ"));
        assert_close(g_g.get(&k_g).unwrap(), gr.get(&k_cpu).unwrap(), 5e-4, 5e-4, &format!("{tag} F32 dK"));
        assert_close(g_g.get(&v_g).unwrap(), gr.get(&v_cpu).unwrap(), 5e-4, 5e-4, &format!("{tag} F32 dV"));

        // 2. GPU F16 non-TC (portable scalar/vec4 F16 path)
        if has_f16 {
            let q16 =
                q_cpu.detach().to_device(dev_notc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let k16 =
                k_cpu.detach().to_device(dev_notc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let v16 =
                v_cpu.detach().to_device(dev_notc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let go16 = go_cpu.to_device(dev_notc).unwrap().to_dtype(DType::F16).unwrap();
            let (o16, ops_notc) = trace_ops(&ctx_notc, || {
                Tensor::flash_attn_with(&q16, &k16, &v16, scale, causal, past_len, out_bnhd).unwrap()
            });
            if ctx_notc.caps().max_storage_buffers >= 5 {
                assert_eq!(ops_notc.len(), 1);
                assert!(
                    ops_notc[0].name.starts_with("flash_attn_fwd_scalar")
                        || ops_notc[0].name.starts_with("flash_attn_fwd_gen"),
                    "{tag} non-TC dispatched {}",
                    ops_notc[0].name
                );
            }
            assert_close(&o16, &o_ref, 1e-2, 1e-2, &format!("{tag} F16 non-TC fwd"));
            let g16 =
                o16.mul(&go16).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
            assert_close(
                g16.get(&q16).unwrap(),
                gr.get(&q_cpu).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} F16 non-TC dQ"),
            );
            assert_close(
                g16.get(&k16).unwrap(),
                gr.get(&k_cpu).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} F16 non-TC dK"),
            );
            assert_close(
                g16.get(&v16).unwrap(),
                gr.get(&v_cpu).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} F16 non-TC dV"),
            );
        }

        // 3. GPU F16 TC (`coop_f16` path)
        if has_tc && hd <= 128 && hd.is_multiple_of(16) {
            let q16 =
                q_cpu.detach().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let k16 =
                k_cpu.detach().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let v16 =
                v_cpu.detach().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let go16 = go_cpu.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();
            let (o16, ops_tc) = trace_ops(&ctx_tc, || {
                Tensor::flash_attn_with(&q16, &k16, &v16, scale, causal, past_len, out_bnhd).unwrap()
            });
            assert_eq!(ops_tc.len(), 1);
            assert_eq!(ops_tc[0].name, "flash_attn_fwd_coop_lse", "{tag} TC expected coop kernel");
            assert_close(&o16, &o_ref, 1e-2, 1e-2, &format!("{tag} F16 TC fwd"));
            let (g16, bwd_ops) = trace_ops(&ctx_tc, || {
                o16.mul(&go16).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap()
            });
            assert!(
                bwd_ops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                    && bwd_ops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
                "{tag} TC backward did not use coop kernels: {:?}",
                bwd_ops.iter().map(|o| o.name).collect::<Vec<_>>()
            );
            assert_close(
                g16.get(&q16).unwrap(),
                gr.get(&q_cpu).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} F16 TC dQ"),
            );
            assert_close(
                g16.get(&k16).unwrap(),
                gr.get(&k_cpu).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} F16 TC dK"),
            );
            assert_close(
                g16.get(&v16).unwrap(),
                gr.get(&v_cpu).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} F16 TC dV"),
            );
        }
    }

    // 4. GradScaler(65536.0) AMP overflow safety test on F16 TC backward (dynamic dS scaling).
    if has_tc {
        let (b, h, n, hd) = (2usize, 4usize, 64usize, 48usize);
        let scale = (hd as f32).powf(-0.5);
        let q_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng).requires_grad_();
        let k_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng).requires_grad_();
        let v_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng).requires_grad_();
        let o_ref = unfused_attn_ref(&q_cpu, &k_cpu, &v_cpu, scale, false, 0, false);
        let go_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.05, &mut rng);
        let gr = o_ref.mul(&go_cpu).unwrap().sum_all().unwrap().backward().unwrap();

        let q16 = q_cpu.detach().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let k16 = k_cpu.detach().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let v16 = v_cpu.detach().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let o16 = Tensor::flash_attn(&q16, &k16, &v16, scale, false).unwrap();
        let loss_scale = 65536.0f32;
        let scaled_go =
            go_cpu.mul_scalar(loss_scale).unwrap().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();
        let gs = o16.backward_with(&scaled_go).unwrap();
        for (name, got_t, want_t) in [
            ("dQ", gs.get(&q16).unwrap(), gr.get(&q_cpu).unwrap()),
            ("dK", gs.get(&k16).unwrap(), gr.get(&k_cpu).unwrap()),
            ("dV", gs.get(&v16).unwrap(), gr.get(&v_cpu).unwrap()),
        ] {
            let unscaled = got_t.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
            assert_close(&unscaled, want_t, 3e-2, 3e-2, &format!("GradScaler(65536) F16 TC {name}"));
        }
    }

    // 5. Finite-difference gradient check on GPU (F32 max_abs < 1e-3, non-causal and causal).
    for (causal, out_bnhd) in [(false, false), (true, true)] {
        let (b, h, n, hd) = (1usize, 2usize, 6usize, 16usize);
        let scale = (hd as f32).powf(-0.5);
        let q = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_device(dev_tc).unwrap();
        let k = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_device(dev_tc).unwrap();
        let v = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_device(dev_tc).unwrap();
        let w = Tensor::randn(if out_bnhd { [b, n, h, hd] } else { [b, h, n, hd] }, 0.0, 0.5, &mut rng)
            .to_device(dev_tc)
            .unwrap();
        gpu_finite_diff_check(
            &[q, k, v],
            |xs| {
                Tensor::flash_attn_with(&xs[0], &xs[1], &xs[2], scale, causal, 0, out_bnhd)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
            },
            1e-3,
            &format!("gpu flash_attn grad_check causal={causal} bnhd={out_bnhd}"),
        );
    }

    assert!(
        ctx_tc.kernels_without_registry().is_empty(),
        "unregistered TC kernels: {:?}",
        ctx_tc.kernels_without_registry()
    );
    assert!(
        ctx_notc.kernels_without_registry().is_empty(),
        "unregistered non-TC kernels: {:?}",
        ctx_notc.kernels_without_registry()
    );
}

#[test]
fn forward_plans_replay_qkv_flash_attn_and_mha() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev, ctx)) = private_dev_opts(24, tc_opts) else { return };
    let has_f16 = ctx.caps().shader_f16;
    let mut rng = Rng::seed(4040);

    // 1. Standalone qkv_qk_norm_rope2d + flash_attn ForwardPlans replay.
    let (b, h, gh, gw, hd) = (1usize, 4usize, 8usize, 8usize, 48usize);
    let n = gh * gw;
    let d = h * hd;
    let dt = if has_f16 { DType::F16 } else { DType::F32 };
    let wq = Tensor::randn([hd], 1.0, 0.2, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
    let wk = Tensor::randn([hd], 1.0, 0.2, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
    let mut rope = RoPE2d::new(hd, gh, gw).unwrap();
    rope.to_dtype(dt).unwrap();
    rope.to_device(dev).unwrap();
    let scale = (hd as f32).powf(-0.5);

    let plans = ForwardPlans::new();
    let exts = [
        wq.clone(),
        wk.clone(),
        rope.cos_h.clone(),
        rope.sin_h.clone(),
        rope.cos_w.clone(),
        rope.sin_w.clone(),
    ];
    let list_ext = |f: &mut dyn FnMut(&Tensor)| exts.iter().for_each(f);
    for step in 0..4 {
        let qkv =
            Tensor::randn([b, n, 3 * d], 0.0, 0.8, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let _g = no_grad();
        let eager = qkv
            .fused_qkv_flash_attn(
                h,
                true,
                Some(&wq),
                Some(&wk),
                1e-6,
                1e-6,
                Some((&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, gh, gw)),
                scale,
                false,
                true,
            )
            .unwrap();
        let planned = plans
            .run(&[1], &qkv, &list_ext, |x| {
                x.fused_qkv_flash_attn(
                    h,
                    true,
                    Some(&wq),
                    Some(&wk),
                    1e-6,
                    1e-6,
                    Some((&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, gh, gw)),
                    scale,
                    false,
                    true,
                )
                .map(|o| vec![o])
            })
            .unwrap();
        assert_eq!(f32s(&planned[0]), f32s(&eager), "fused_qkv_flash_attn plan step {step} mismatch");
    }
    assert!(
        plans.replays() >= 2,
        "expected ForwardPlans replays >= 2, got {} (refusal={:?})",
        plans.replays(),
        plans.refusal()
    );

    // 2. End-to-end MultiHeadAttention::forward_2d dispatch audit + ForwardPlans replay.
    let cfg = MultiHeadAttentionConfig::new(d, h).qk_norm(true);
    let mha_cpu = MultiHeadAttention::new(cfg, &mut Rng::seed(777));
    let mut mha_gpu = MultiHeadAttention::new(cfg, &mut Rng::seed(888));
    let rope_cpu = RoPE2d::new(hd, gh, gw).unwrap();
    let mut rope_gpu = RoPE2d::new(hd, gh, gw).unwrap();
    with_no_grad(|| {
        for (dst, src) in mha_gpu.named_tensors().iter().zip(mha_cpu.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    });
    if has_f16 {
        mha_gpu.to_dtype(DType::F16).unwrap();
        rope_gpu.to_dtype(DType::F16).unwrap();
    }
    mha_gpu.to_device(dev).unwrap();
    rope_gpu.to_device(dev).unwrap();

    let x_cpu = Tensor::randn([b, d, gh, gw], 0.0, 0.8, &mut rng);
    let y_ref = with_no_grad(|| mha_cpu.forward_2d(&x_cpu, Some(&rope_cpu)).unwrap());
    let x_gpu = x_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();

    let (y_gpu, ops) =
        trace_ops(&ctx, || with_no_grad(|| mha_gpu.forward_2d(&x_gpu, Some(&rope_gpu)).unwrap()));
    assert_close(
        &y_gpu,
        &y_ref,
        if has_f16 { 2e-2 } else { 2e-4 },
        if has_f16 { 2e-2 } else { 2e-4 },
        "MHA forward_2d",
    );
    let names: Vec<&str> = ops.iter().map(|o| o.name).collect();
    if ctx.caps().max_storage_buffers >= 4 {
        assert_eq!(
            names.iter().filter(|&&n| n.starts_with("flash_attn_fwd_")).count(),
            1,
            "expected 1 flash_attn_fwd_*, got {names:?}"
        );
    }
    if ctx.caps().max_storage_buffers >= 10 {
        assert_eq!(
            names.iter().filter(|&&n| n == "qkv_norm_rope2d_fwd").count(),
            1,
            "expected 1 qkv_norm_rope2d_fwd, got {names:?}"
        );
        assert_eq!(
            names.iter().filter(|&&n| n.starts_with("cast")).count(),
            0,
            "expected 0 casts, got {names:?}"
        );
        assert_eq!(
            names.iter().filter(|&&n| n == "rope2d").count(),
            0,
            "expected 0 standalone rope2d, got {names:?}"
        );
        assert!(
            ops.len() <= 8,
            "expected <= 8 total dispatches for MHA forward_2d (including NCHW<->NLC + qkv + out_proj), got {}: {names:?}",
            ops.len()
        );
    }

    let mha_plans = ForwardPlans::new();
    let mut mha_exts: Vec<Tensor> = mha_gpu.named_tensors().into_iter().map(|nt| nt.tensor).collect();
    mha_exts.extend(rope_gpu.named_tensors().into_iter().map(|nt| nt.tensor));
    let mha_list = |f: &mut dyn FnMut(&Tensor)| mha_exts.iter().for_each(f);
    for step in 0..4 {
        let inp =
            Tensor::randn([b, d, gh, gw], 0.0, 0.8, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let _g = no_grad();
        let eager = mha_gpu.forward_2d(&inp, Some(&rope_gpu)).unwrap();
        let planned = mha_plans
            .run(&[2], &inp, &mha_list, |t| {
                mha_gpu
                    .forward_2d(t, Some(&rope_gpu))
                    .map(|o| vec![o])
                    .map_err(|e| CoreError::Autograd(e.to_string()))
            })
            .unwrap();
        assert_eq!(f32s(&planned[0]), f32s(&eager), "MHA forward_2d plan step {step} mismatch");
    }
    assert!(
        mha_plans.replays() >= 2,
        "expected MHA ForwardPlans replays >= 2, got {} (refusal={:?})",
        mha_plans.replays(),
        mha_plans.refusal()
    );

    // 3. Training-mode AMP autocast MHA parity.
    if has_f16 {
        let mut mha_amp = MultiHeadAttention::new(cfg, &mut Rng::seed(999));
        with_no_grad(|| {
            for (dst, src) in mha_amp.named_tensors().iter().zip(mha_cpu.named_tensors()) {
                dst.tensor.copy_from(&src.tensor).unwrap();
            }
        });
        mha_amp.to_device(dev).unwrap();
        let mut rope_amp = RoPE2d::new(hd, gh, gw).unwrap();
        rope_amp.to_device(dev).unwrap();
        let x_leaf = x_cpu.detach().requires_grad_();
        let w_loss = Tensor::randn([b, d, gh, gw], 0.0, 0.5, &mut rng);
        let y_r = mha_cpu.forward_2d(&x_leaf, Some(&rope_cpu)).unwrap();
        let g_r = y_r.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

        let x_a = x_cpu.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let w_loss_g = w_loss.to_device(dev).unwrap();
        let y_a = {
            let _a = autocast();
            mha_amp.forward_2d(&x_a, Some(&rope_amp)).unwrap()
        };
        assert_close(&y_a, &y_r, 2e-2, 2e-2, "MHA AMP fwd");
        let g_a =
            y_a.to_dtype(DType::F32).unwrap().mul(&w_loss_g).unwrap().sum_all().unwrap().backward().unwrap();
        assert_close(g_a.get(&x_a).unwrap(), g_r.get(&x_leaf).unwrap(), 4e-2, 5e-2, "MHA AMP dx");
    }
}

#[test]
fn flash_attn_vram_avoids_n_by_n_materialization() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(25) else { return };
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let mut rng = Rng::seed(5050);

    // At B=8, H=4, N=1024, hd=64: an unfused [B, H, N, N] F32 score + softmax + F16 attn matrix would
    // consume 8 * 4 * 1024 * 1024 * (4 + 4 + 2) = 320 MiB per attention layer!
    // FlashAttention stores only [B, H, N] F32 LSE = 0.125 MiB (plus Q, K, V, O = ~16 MiB in F16).
    let (b, h, gh, gw, hd) = (8usize, 4usize, 32usize, 32usize, 64usize);
    let n = gh * gw;
    let d = h * hd;
    let qkv = Tensor::randn([b, n, 3 * d], 0.0, 0.5, &mut rng)
        .to_device(dev)
        .unwrap()
        .to_dtype(dt)
        .unwrap()
        .requires_grad_();
    let wq = Tensor::ones([hd]).to_device(dev).unwrap().requires_grad_();
    let wk = Tensor::ones([hd]).to_device(dev).unwrap().requires_grad_();
    let mut rope = RoPE2d::new(hd, gh, gw).unwrap();
    rope.to_device(dev).unwrap();
    let scale = (hd as f32).powf(-0.5);

    ctx.sync().unwrap();
    ctx.reset_peak_memory();
    let before_live = ctx.peak_memory().live_bytes;
    let out = qkv
        .fused_qkv_flash_attn(
            h,
            true,
            Some(&wq),
            Some(&wk),
            1e-6,
            1e-6,
            Some((&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, gh, gw)),
            scale,
            false,
            true,
        )
        .unwrap();
    ctx.sync().unwrap();
    let pm = ctx.peak_memory();
    let fwd_live_delta = pm.live_bytes.saturating_sub(before_live);
    let peak_bytes = pm.peak_live_bytes.saturating_sub(before_live);
    let mib = |x: u64| x as f64 / (1024.0 * 1024.0);
    eprintln!(
        "FlashAttention VRAM @ B={b} H={h} N={n} hd={hd} ({dt:?}): saved_live_delta={:.2} MiB, peak_delta={:.2} MiB (unfused [B,H,N,N] would be ~320 MiB!)",
        mib(fwd_live_delta),
        mib(peak_bytes)
    );
    // Even in F32 (2x F16), Q+K+V+O+LSE+rstd is ~32.5 MiB (F16: ~16.5 MiB) — vastly below 320 MiB!
    let cap_mib = if dt == DType::F16 { 48 } else { 80 };
    assert!(
        peak_bytes < cap_mib * 1024 * 1024,
        "peak delta {:.2} MiB exceeded {cap_mib} MiB cap — [B, H, N, N] matrix was materialised!",
        mib(peak_bytes)
    );

    // Run full backward as well and verify no OOM / no [B, H, N, N] spike!
    let go = Tensor::full_with(out.dims(), 1.0, dt, dev).unwrap();
    let gs = out.backward_with(&go).unwrap();
    assert!(gs.get(&qkv).is_some() && gs.get(&wq).is_some() && gs.get(&wk).is_some());
    ctx.sync().unwrap();
    let total_peak = ctx.peak_memory().peak_live_bytes.saturating_sub(before_live);
    eprintln!("FlashAttention fwd+bwd peak_delta={:.2} MiB", mib(total_peak));
    assert!(
        total_peak < (cap_mib * 2) * 1024 * 1024,
        "fwd+bwd peak delta {:.2} MiB exceeded {} MiB cap!",
        mib(total_peak),
        cap_mib * 2
    );
}

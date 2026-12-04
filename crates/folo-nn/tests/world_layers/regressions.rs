//! Round-1 review regression tests: F32 attention logits under AMP/F16, transactional `KvCache`,
//! strict `attn_mask` broadcast validation + fully-masked rows, upload-free causal `ForwardPlans::run_many`,
//! standalone contiguous `forward_2d` replay, F32-phase `SinusoidalTimeEmbedding` at F16, trainable F16
//! `Embedding` backward, `GRUCell` mixed-dtype carried state, checked constructor dimensions, and
//! `checkpoint_module` with non-leaf inputs and training-mode `BatchNorm2d`.

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::*;

use crate::{assert_close, bits, core, f32s, gpu};

#[test]
fn attention_mask_validation_fully_masked_rows_and_transactional_kv_cache() {
    let mut rng = Rng::seed(201);
    let mha =
        MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2).qk_norm(true).causal(false), &mut rng);
    let x = Tensor::randn([1, 4, 8], 0.0, 1.0, &mut rng).requires_grad_();

    // Rank-5 mask must be rejected rather than silently scrambling `[H, N, hd]`.
    let rank5_mask = Tensor::zeros([1, 1, 1, 4, 4]);
    assert!(mha.forward_with(&x, None, None, None, Some(&rank5_mask)).is_err());

    // Expanding batch dim mask (`B=2` for `B=1` input) must be rejected.
    let expand_mask = Tensor::zeros([2, 1, 4, 4]);
    assert!(mha.forward_with(&x, None, None, None, Some(&expand_mask)).is_err());

    // Failed forward must NOT mutate `KvCache`.
    let mut cache = KvCache::new();
    let chunk0 = x.narrow(1, 0, 2).unwrap();
    let _ = mha.forward_with(&chunk0, None, None, Some(&mut cache), None).unwrap();
    assert_eq!(cache.len(), 2);
    let chunk1 = x.narrow(1, 2, 2).unwrap();
    let bad_mask = Tensor::zeros([1, 1, 2, 99]);
    assert!(mha.forward_with(&chunk1, None, None, Some(&mut cache), Some(&bad_mask)).is_err());
    assert_eq!(cache.len(), 2, "failed forward must leave KvCache unchanged");

    // Appending a zero-length chunk to an empty cache keeps `keys().is_none()`.
    let mut empty = KvCache::new();
    let zk = Tensor::zeros([1, 2, 0, 4]);
    let zv = Tensor::zeros([1, 2, 0, 4]);
    let _ = empty.append(zk, zv).unwrap();
    assert!(empty.is_empty());
    assert!(empty.keys().is_none());

    // Valid additive mask matching causal lower-triangle equals `causal = true`.
    let mut mask_vals = vec![0.0f32; 16];
    for i in 0..4 {
        for j in (i + 1)..4 {
            mask_vals[i * 4 + j] = f32::NEG_INFINITY;
        }
    }
    let manual_causal = Tensor::from_vec(mask_vals, [1, 1, 4, 4]).unwrap();
    let y_manual = mha.forward_with(&x, None, None, None, Some(&manual_causal)).unwrap();
    let causal_mha = MultiHeadAttention::from_parts(
        mha.config().causal(true),
        Linear::from_tensors(mha.qkv.weight.clone(), mha.qkv.bias.clone()).unwrap(),
        mha.q_norm.as_ref().map(|n| RmsNorm::from_tensors(n.dim(), n.weight.clone(), n.epsilon()).unwrap()),
        mha.k_norm.as_ref().map(|n| RmsNorm::from_tensors(n.dim(), n.weight.clone(), n.epsilon()).unwrap()),
        Linear::from_tensors(mha.out_proj.weight.clone(), mha.out_proj.bias.clone()).unwrap(),
    )
    .unwrap();
    let y_causal = causal_mha.forward_with(&x, None, None, None, None).unwrap();
    assert_close(&y_manual, &y_causal, 1e-6, 1e-6, "manual causal mask == causal flag");

    // Fully masked query row (`-inf` across all keys) must produce finite output and finite gradients.
    let mut pad_vals = vec![0.0f32; 16];
    for j in 0..4 {
        pad_vals[3 * 4 + j] = f32::NEG_INFINITY;
    }
    let pad_mask = Tensor::from_vec(pad_vals, [1, 1, 4, 4]).unwrap();
    let y_pad = mha.forward_with(&x, None, None, None, Some(&pad_mask)).unwrap();
    assert!(f32s(&y_pad).iter().all(|v| v.is_finite()), "fully masked row must not produce NaN");
    let g_pad = y_pad.sum_all().unwrap().backward().unwrap();
    assert!(
        f32s(g_pad.get(&x).unwrap()).iter().all(|v| v.is_finite()),
        "fully masked row must produce finite input gradients"
    );
}

#[test]
fn checked_dimensions_and_f16_embedding_sinusoidal_gru_cpu() {
    let mut rng = Rng::seed(202);
    // Overflow checks in fallible constructors.
    assert!(MultiHeadAttention::try_new(MultiHeadAttentionConfig::new(usize::MAX, 1), &mut rng).is_err());
    let dummy_lin = Linear::new(2, 6, false, &mut rng);
    let dummy_norm = LayerNorm::new(6).unwrap();
    assert!(NormGRUCell::from_parts(usize::MAX, 2, dummy_lin, dummy_norm, -1.0).is_err());

    // `MultiHeadAttention::from_parts` rejects bias mismatch against `config.bias`.
    let qkv_no_bias = Linear::new(8, 24, false, &mut rng);
    let out_no_bias = Linear::new(8, 8, false, &mut rng);
    assert!(
        MultiHeadAttention::from_parts(
            MultiHeadAttentionConfig::new(8, 2).qk_norm(false).bias(true),
            qkv_no_bias,
            None,
            None,
            out_no_bias,
        )
        .is_err()
    );

    // Trainable F16 Embedding forward + backward on CPU.
    let emb_f16 = Embedding::from_tensor(
        Tensor::randn([8, 4], 0.0, 0.1, &mut rng).to_dtype(DType::F16).unwrap().requires_grad_(),
    )
    .unwrap();
    let idx = Tensor::from_slice(&[0i64, 3, 7, 3], [2, 2]).unwrap();
    let out = emb_f16.forward(&idx).unwrap();
    assert_eq!(out.dtype(), DType::F16);
    assert_eq!(out.dims(), &[2, 2, 4]);
    let grads = out.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    let gw = grads.get(&emb_f16.weight).expect("F16 embedding weight grad");
    assert_eq!(gw.dims(), &[8, 4]);
    assert!(f32s(&gw.to_dtype(DType::F32).unwrap()).iter().all(|v| v.is_finite()));

    // Pure-F16 SinusoidalTimeEmbedding at large diffusion timesteps on CPU: phases & trig run in F32
    // (avoiding both CPU F16 trig errors and F16 angle quantization at `t = 500, 999`).
    let mut sin_emb = SinusoidalTimeEmbedding::new(16).unwrap();
    sin_emb.to_dtype(DType::F16).unwrap();
    let t_f16 = Tensor::from_slice(&[500.0f32, 999.0], [2]).unwrap().to_dtype(DType::F16).unwrap();
    let got_sin = sin_emb.forward(&t_f16).unwrap();
    assert_eq!(got_sin.dtype(), DType::F16);
    let ref_angles = t_f16
        .to_dtype(DType::F32)
        .unwrap()
        .reshape([2, 1])
        .unwrap()
        .mul(&sin_emb.freqs.to_dtype(DType::F32).unwrap().reshape([1, 8]).unwrap())
        .unwrap();
    let want_sin = Tensor::cat(&[ref_angles.cos().unwrap(), ref_angles.sin().unwrap()], 1).unwrap();
    assert_close(&got_sin.to_dtype(DType::F32).unwrap(), &want_sin, 1e-3, 1e-3, "cpu pure-f16 sinusoidal");

    // GRUCell carried F16 hidden state passed into an F32 step (autocast off).
    let gru = GRUCell::new(4, 6, &mut rng).unwrap();
    let x_f32 = Tensor::randn([2, 4], 0.0, 1.0, &mut rng);
    let h_f32 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng);
    let h_f16 = h_f32.to_dtype(DType::F16).unwrap();
    let y_from_f16 = gru.step(&x_f32, Some(&h_f16)).unwrap();
    let y_from_f32 = gru.step(&x_f32, Some(&h_f16.to_dtype(DType::F32).unwrap())).unwrap();
    assert_close(&y_from_f16, &y_from_f32, 1e-6, 1e-6, "gru carried f16 hidden");
}

#[test]
fn checkpoint_module_non_leaf_detached_and_batchnorm_single_stat_update() {
    let mut rng = Rng::seed(203);
    // 1. Non-leaf intermediate activation + detached second input.
    let pre = Linear::new(8, 8, true, &mut rng);
    let mid = Arc::new(Linear::new(8, 8, true, &mut rng));
    let x = Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_();
    let detached = Tensor::randn([2, 8], 0.0, 1.0, &mut rng); // requires_grad = false

    let h_ref = pre.forward(&x).unwrap().gelu().unwrap();
    let y_ref = mid.forward(&h_ref.add(&detached).unwrap()).unwrap().silu().unwrap();
    let g_ref = y_ref.sum_all().unwrap().backward().unwrap();

    let h_ck = pre.forward(&x).unwrap().gelu().unwrap();
    let mid_cl = Arc::clone(&mid);
    let y_ck = checkpoint_module(mid.as_ref(), &[&h_ck, &detached], move |ins| {
        Ok(mid_cl.forward(&ins[0].add(&ins[1])?)?.silu()?)
    })
    .unwrap();
    let g_ck = y_ck.sum_all().unwrap().backward().unwrap();
    assert_close(&y_ck, &y_ref, 1e-6, 1e-6, "ckpt non-leaf forward");
    assert_close(g_ck.get(&x).unwrap(), g_ref.get(&x).unwrap(), 1e-6, 1e-6, "ckpt non-leaf gx");
    assert_close(
        g_ck.get(&mid.weight).unwrap(),
        g_ref.get(&mid.weight).unwrap(),
        1e-6,
        1e-6,
        "ckpt non-leaf gw",
    );

    // 2. Training-mode BatchNorm2d updates running_mean / running_var ONCE (never twice on replay).
    let bn_ref = BatchNorm2d::new(4);
    let bn_ck = Arc::new(BatchNorm2d::new(4));
    let img = Tensor::randn([2, 4, 4, 4], 1.5, 0.8, &mut rng).requires_grad_();

    let out_ref = bn_ref.forward(&img).unwrap();
    let g_bn_ref = out_ref.square().unwrap().sum_all().unwrap().backward().unwrap();

    let bn_cl = Arc::clone(&bn_ck);
    let out_ck = checkpoint_module(bn_ck.as_ref(), &[&img], move |ins| bn_cl.forward(&ins[0])).unwrap();
    let g_bn_ck = out_ck.square().unwrap().sum_all().unwrap().backward().unwrap();

    assert_eq!(bits(&bn_ck.running_mean), bits(&bn_ref.running_mean), "BN running_mean updated once");
    assert_eq!(bits(&bn_ck.running_var), bits(&bn_ref.running_var), "BN running_var updated once");
    assert_close(g_bn_ck.get(&img).unwrap(), g_bn_ref.get(&img).unwrap(), 1e-5, 1e-5, "BN ckpt gx");
    assert_close(
        g_bn_ck.get(&bn_ck.weight).unwrap(),
        g_bn_ref.get(&bn_ref.weight).unwrap(),
        1e-5,
        1e-5,
        "BN ckpt gw",
    );
}

#[test]
fn gpu_amp_large_logits_causal_replay_and_extra_layer_parity() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(204);

    // 1. Attention logits without QK-norm under AMP (`q, k ~ 40`, `head_dim = 64`): raw dot product
    //    `64 * 1600 = 102_400 > F16::MAX`, yet scaled logit fits cleanly -> must NOT overflow to inf/NaN!
    let mut big_mha = MultiHeadAttention::from_parts(
        MultiHeadAttentionConfig::new(64, 1).qk_norm(false).bias(false).causal(true),
        Linear::from_tensors(
            Tensor::cat(&[Tensor::ones([64, 64]), Tensor::ones([64, 64]), Tensor::ones([64, 64])], 0)
                .unwrap()
                .mul_scalar(1.0 / 64.0)
                .unwrap()
                .detach()
                .requires_grad_(),
            None,
        )
        .unwrap(),
        None,
        None,
        Linear::from_tensors(
            Tensor::ones([64, 64]).mul_scalar(1.0 / 64.0).unwrap().detach().requires_grad_(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let big_x_cpu = Tensor::full([1, 4, 64], 40.0);
    let want_big = big_mha.forward(&big_x_cpu).unwrap();
    big_mha.to_device(dev).unwrap();
    let big_x_gpu = big_x_cpu.to_device(dev).unwrap().requires_grad_();
    {
        let _amp = folo_core::autocast();
        let got_big = big_mha.forward(&big_x_gpu).unwrap();
        let got_f32 = got_big.to_dtype(DType::F32).unwrap();
        assert!(f32s(&got_f32).iter().all(|v| v.is_finite()), "AMP attention logits overflowed");
        assert_close(&got_f32, &want_big, 5e-2, 5e-2, "gpu amp large-logit causal mha");
        let g = got_f32.sum_all().unwrap().backward().unwrap();
        assert!(f32s(g.get(&big_x_gpu).unwrap()).iter().all(|v| v.is_finite()));
    }

    // 2. Causal MultiHeadAttention (`causal = true, n > 1`) + standalone `forward_2d` in `ForwardPlans::run_many`!
    let mut causal_mha =
        MultiHeadAttention::new(MultiHeadAttentionConfig::new(16, 4).qk_norm(true).causal(true), &mut rng);
    let mut rope = RoPE::new(4, 16).unwrap();
    let seq_cpu = Tensor::randn([2, 6, 16], 0.0, 1.0, &mut rng);
    let want_causal = causal_mha.forward_with(&seq_cpu, Some(&rope), None, None, None).unwrap();
    causal_mha.to_device(dev).unwrap();
    rope.to_device(dev).unwrap();
    let seq_gpu = seq_cpu.to_device(dev).unwrap();

    let mut sp_mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(16, 4).qk_norm(true), &mut rng);
    let mut rope2d = RoPE2d::new(4, 4, 4).unwrap();
    let fmap_cpu = Tensor::randn([2, 16, 4, 4], 0.0, 1.0, &mut rng);
    let want_2d = sp_mha.forward_2d(&fmap_cpu, Some(&rope2d)).unwrap();
    sp_mha.to_device(dev).unwrap();
    rope2d.to_device(dev).unwrap();
    let fmap_gpu = fmap_cpu.to_device(dev).unwrap();

    {
        let _g = no_grad();
        let plans = folo_gpu::ForwardPlans::new();
        let mut exts: Vec<Tensor> = causal_mha.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        exts.extend(rope.named_tensors().into_iter().map(|nt| nt.tensor));
        let list_ext = |f: &mut dyn FnMut(&Tensor)| exts.iter().for_each(f);
        let mut last = Vec::new();
        for _ in 0..4 {
            last = plans
                .run_many(&[1], &[&seq_gpu], &list_ext, |ins| {
                    causal_mha
                        .forward_with(ins[0], Some(&rope), None, None, None)
                        .map(|o| vec![o])
                        .map_err(core)
                })
                .unwrap();
        }
        assert!(
            plans.replays() >= 1,
            "causal MultiHeadAttention must replay cleanly (replays={}, refusal={:?})",
            plans.replays(),
            plans.refusal()
        );
        assert_close(&last[0], &want_causal, 1e-4, 1e-4, "gpu ForwardPlans causal mha");

        // Standalone `forward_2d` directly at a `ForwardPlans` output boundary (must be contiguous).
        let plans2d = folo_gpu::ForwardPlans::new();
        let mut exts2d: Vec<Tensor> = sp_mha.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        exts2d.extend(rope2d.named_tensors().into_iter().map(|nt| nt.tensor));
        let list_ext2d = |f: &mut dyn FnMut(&Tensor)| exts2d.iter().for_each(f);
        let mut last2d = Vec::new();
        for _ in 0..4 {
            last2d = plans2d
                .run_many(&[2], &[&fmap_gpu], &list_ext2d, |ins| {
                    sp_mha.forward_2d(ins[0], Some(&rope2d)).map(|o| vec![o]).map_err(core)
                })
                .unwrap();
        }
        assert!(
            plans2d.replays() >= 1,
            "standalone forward_2d must replay cleanly (replays={}, refusal={:?})",
            plans2d.replays(),
            plans2d.refusal()
        );
        assert_close(&last2d[0], &want_2d, 1e-4, 1e-4, "gpu ForwardPlans standalone forward_2d");
    }

    // 3. GPU parity for Embedding (incl. trainable F16), pure-F16 SinusoidalTimeEmbedding, AdaLNZero,
    //    LayerNorm, GRUCell, and NormGRUCell.
    let mut emb = Embedding::new(12, 8, &mut rng).unwrap();
    let idx_cpu = Tensor::from_slice(&[1i64, 5, 11, 2], [2, 2]).unwrap();
    let want_emb = emb.forward(&idx_cpu).unwrap();
    emb.to_device(dev).unwrap();
    let idx_gpu = idx_cpu.to_device(dev).unwrap();
    assert_close(&emb.forward(&idx_gpu).unwrap(), &want_emb, 1e-6, 1e-6, "gpu embedding");

    let emb_f16 = Embedding::from_tensor(
        Tensor::randn([8, 4], 0.0, 0.1, &mut rng)
            .to_device(dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .requires_grad_(),
    )
    .unwrap();
    let idx_f16_gpu = Tensor::from_slice(&[0i64, 2, 5, 2], [2, 2]).unwrap().to_device(dev).unwrap();
    let out_f16 = emb_f16.forward(&idx_f16_gpu).unwrap();
    let g_f16 = out_f16.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    assert!(
        f32s(&g_f16.get(&emb_f16.weight).unwrap().to_dtype(DType::F32).unwrap())
            .iter()
            .all(|v| v.is_finite())
    );

    let mut sin_emb = SinusoidalTimeEmbedding::new(16).unwrap();
    let t_cpu_f16 = Tensor::from_slice(&[500.0f32, 999.0], [2]).unwrap().to_dtype(DType::F16).unwrap();
    sin_emb.to_dtype(DType::F16).unwrap();
    let want_sin = sin_emb.forward(&t_cpu_f16).unwrap().to_dtype(DType::F32).unwrap();
    sin_emb.to_device(dev).unwrap();
    let t_gpu_f16 = t_cpu_f16.to_device(dev).unwrap();
    assert_close(
        &sin_emb.forward(&t_gpu_f16).unwrap().to_dtype(DType::F32).unwrap(),
        &want_sin,
        1e-3,
        1e-3,
        "gpu pure-f16 sinusoidal",
    );

    let mut adaln = AdaLNZero::new(8, 12).unwrap();
    {
        let _g = no_grad();
        adaln.proj.weight.copy_from(&Tensor::randn([72, 8], 0.0, 0.2, &mut rng)).unwrap();
    }
    let mut ln = LayerNorm::new(12).unwrap();
    let mut gru = GRUCell::new(8, 12, &mut rng).unwrap();
    let mut ngru = NormGRUCell::new(8, 12, &mut rng).unwrap();
    let cond_cpu = Tensor::randn([2, 8], 0.0, 1.0, &mut rng);
    let tok_cpu = Tensor::randn([2, 3, 12], 0.0, 1.0, &mut rng);
    let h_cpu = Tensor::randn([2, 12], 0.0, 1.0, &mut rng);

    let m_cpu = adaln.forward(&cond_cpu).unwrap();
    let want_adaln =
        AdaLNZero::modulate(&ln.forward(&tok_cpu).unwrap(), &m_cpu.shift_msa, &m_cpu.scale_msa).unwrap();
    let want_gru = gru.step(&cond_cpu, Some(&h_cpu)).unwrap();
    let want_ngru = ngru.step(&cond_cpu, Some(&h_cpu)).unwrap();

    adaln.to_device(dev).unwrap();
    ln.to_device(dev).unwrap();
    gru.to_device(dev).unwrap();
    ngru.to_device(dev).unwrap();
    let cond_gpu = cond_cpu.to_device(dev).unwrap();
    let tok_gpu = tok_cpu.to_device(dev).unwrap();
    let h_gpu = h_cpu.to_device(dev).unwrap();

    let m_gpu = adaln.forward(&cond_gpu).unwrap();
    let got_adaln =
        AdaLNZero::modulate(&ln.forward(&tok_gpu).unwrap(), &m_gpu.shift_msa, &m_gpu.scale_msa).unwrap();
    assert_close(&got_adaln, &want_adaln, 1e-4, 1e-4, "gpu adaln+ln");
    assert_close(&gru.step(&cond_gpu, Some(&h_gpu)).unwrap(), &want_gru, 1e-4, 1e-4, "gpu gru");
    assert_close(&ngru.step(&cond_gpu, Some(&h_gpu)).unwrap(), &want_ngru, 1e-4, 1e-4, "gpu norm-gru");
}

use super::*;
use crate::cpu::test_support::{
    assert_tensor_bits_eq, assert_tensor_same, sparse_tensor, to_f32, with_poison_uninit,
    with_threads_no_grad,
};
use crate::{no_grad, rng::Rng};

fn params(out_bnhd: bool) -> FlashAttnParams {
    FlashAttnParams { scale: -0.135, out_bnhd, save_lse: false, causal: false, past_len: 0 }
}

#[test]
fn snapshots_release_shared_storage_and_keep_the_pre_update_values() -> Result<()> {
    let x = Tensor::arange(0., 24., 1.)?.reshape([3, 8])?;
    let (a, b) = (x.narrow(1, 2, 4)?.transpose(0, 1)?, x.narrow(0, 1, 1)?.broadcast_to([3, 8])?);
    let [flat, transposed, repeated] = snapshots_f32([&x, &a, &b], "attention")?;
    let _ng = no_grad();
    x.mul_scalar_assign(-1.)?;
    assert_eq!(
        (flat[23], &transposed[..]),
        (23., &[2., 10., 18., 3., 11., 19., 4., 12., 20., 5., 13., 21.][..])
    );
    assert!(repeated.chunks(8).all(|row| row == &flat[8..16]));
    Ok(())
}

#[test]
fn interleaved_heads_match_scalar_on_shared_strided_storage() -> Result<()> {
    let mut rng = Rng::seed(2316);
    let t = Tensor::randn([2, 72, 3, 3 * 24], 0., 1.2, &mut rng).transpose(1, 2)?;
    let [q, k, v] = [0, 1, 2].map(|i| t.narrow(3, i * 24, 24).unwrap());
    let inputs = [&q, &k, &v];
    assert!(forward(inputs, params(true))?.is_none());
    for layout in [false, true] {
        let p = params(layout);
        let call = || Tensor::flash_attn_with(&q, &k, &v, p.scale, false, 0, layout);
        let reference = call()?;
        for workers in [1, 4] {
            with_threads_no_grad(workers, || -> Result<()> {
                assert_tensor_same(&forward(inputs, p)?.unwrap(), &reference, "direct");
                assert_tensor_same(&forward_impl(inputs, p, false)?.unwrap(), &reference, "portable");
                assert_tensor_same(&call()?, &reference, "auto");
                Ok(())
            })?;
        }
    }
    Ok(())
}

#[test]
fn fused_qkv_and_scalar_reference_agree_at_supported_depths() -> Result<()> {
    let mut rng = Rng::seed(7989);
    for d in [12, 16, 48, 64, 128] {
        let qkv = Tensor::randn([2, 72, 3 * 2 * d + 3], 0., 0.8, &mut rng).narrow(2, 3, 3 * 2 * d)?;
        let [a, b] = [0, 1].map(|_| Tensor::randn([d], 1., 0.15, &mut rng));
        let [th, tw] = [9, 8].map(|dim| Tensor::randn([dim, d / 4], 0., 0.5, &mut rng));
        let (ch, sh, cw, sw) = (th.cos()?, th.sin()?, tw.cos()?, tw.sin()?);
        let call = || {
            qkv.fused_qkv_flash_attn(
                2,
                true,
                Some(&a),
                Some(&b),
                1e-6,
                1e-6,
                Some((&ch, &sh, &cw, &sw, 9, 8)),
                0.125,
                false,
                true,
            )
        };
        let reference = call()?;
        let _guard = no_grad();
        assert_tensor_same(&call()?, &reference, "fused_qkv");
    }
    Ok(())
}

#[test]
fn promoted_half_inputs_match_a_single_rounded_scalar_result() -> Result<()> {
    use crate::DType::{F16, F32};
    let mut rng = Rng::seed(57120);
    let [q, k, v] = [0, 1, 2].map(|_| Tensor::randn([1, 2, 64, 24], 0., 1., &mut rng).to_dtype(F16).unwrap());
    let [q32, k32, v32] = [&q, &k, &v].map(|x| x.to_dtype(F32).unwrap());
    let p = params(true);
    let reference = Tensor::flash_attn_with(&q32, &k32, &v32, p.scale, false, 0, true)?;
    let _guard = no_grad();
    let got = Tensor::flash_attn_with(&q, &k, &v, p.scale, false, 0, true)?;
    assert_eq!(got.dtype(), F16);
    assert_tensor_same(&got.to_dtype(F32)?, &reference.to_dtype(F16)?.to_dtype(F32)?, "half");
    Ok(())
}

#[test]
fn extreme_logits_and_nan_queries_do_not_leak_to_other_lanes() -> Result<()> {
    let mut rng = Rng::seed(75134);
    let custom_nan = f32::from_bits(0x7fc0_1234);
    for (n_q, n_kv, d, causal, past_len) in [
        (64, 64, 16, false, 0),
        (13, 19, 12, false, 0),
        (1, 25, 64, false, 0),
        (13, 19, 20, true, 3),
        (8, 8, 64, true, 0),
        (9, 9, 64, true, 0),
    ] {
        let mut q_vals = vec![(0, -0.0f32)];
        if n_q > 1 {
            q_vals.push((d, custom_nan));
        }
        if n_q > 2 {
            q_vals.push((2 * d, 1e20));
        }
        if n_q > 3 {
            q_vals.push((3 * d, -1e20));
        }
        let q = sparse_tensor([1, 1, n_q, d], &q_vals);
        let k = Tensor::randn([1, 1, n_kv, d], 0., 0.5, &mut rng);
        let mut v_vec = to_f32(&Tensor::randn([1, 1, n_kv, d], 0., 0.5, &mut rng));
        // Put NaN and +Inf in the last key's V to ensure causal masking never touches future V via `0 * Inf`.
        if causal && n_kv > 1 {
            v_vec[(n_kv - 1) * d] = custom_nan;
            if d > 1 {
                v_vec[(n_kv - 1) * d + 1] = f32::INFINITY;
            }
        }
        let v = Tensor::from_vec(v_vec, [1, 1, n_kv, d])?;
        let reference = Tensor::flash_attn_with(&q, &k, &v, 1., causal, past_len, false)?;
        let _guard = no_grad();
        for allow_avx2 in [false, true] {
            let p = FlashAttnParams { scale: 1., causal, past_len, out_bnhd: false, save_lse: false };
            let got = forward_impl([&q, &k, &v], p, allow_avx2)?.unwrap();
            assert_tensor_bits_eq(&got, &reference, "extreme");
            if !causal && n_q > 3 {
                for (i, row) in to_f32(&got).chunks_exact(d).enumerate() {
                    assert!(row.iter().all(|x| if i == 1 { x.is_nan() } else { x.is_finite() }));
                }
            }
            if causal && past_len == 0 && (n_q == 8 || n_q == 9) {
                // Row 0 sees only key 0 (finite V); future NaN/Inf at the final key must not leak into earlier rows.
                let rows = to_f32(&got);
                assert!(rows[..d].iter().all(|x| x.is_finite()));
                if n_q == 8 {
                    // In the single-block diagonal (k_common=1, k_limit=8), rows 0..7 never see key 7.
                    assert!(rows[2 * d..7 * d].iter().all(|x| x.is_finite()));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn general_shapes_causal_kv_cache_and_deep_heads_match_reference_bitwise() -> Result<()> {
    let mut rng = Rng::seed(202604);
    let cases: &[(usize, usize, usize, usize, usize, bool, usize)] = &[
        // (b, h, n_q, n_kv, d, causal, past_len)
        (1, 2, 1, 1, 1, false, 0),
        (1, 2, 1, 17, 7, false, 0),
        (1, 4, 1, 64, 64, true, 63), // KV-cache single-token decode (d == 64 register fast path)
        (2, 3, 1, 75, 48, true, 40), // KV-cache single-token decode (general d, past_len < n_kv - 1)
        (1, 2, 1, 13, 160, false, 0), // single-query deep head (> 128)
        (1, 2, 2, 15, 20, true, 2),  // m == 2 tail + causal diagonal
        (2, 3, 3, 11, 13, false, 0), // m == 3 small partial query + odd d
        (2, 2, 4, 7, 12, true, 3),   // m == 4 KV-cache chunked prefill + DiffAttn d = 12
        (1, 4, 5, 5, 20, true, 0),   // m == 5 small causal with diagonal band
        (1, 2, 6, 13, 5, false, 0),  // m == 6 with d < 8 (d_vec == 0)
        (1, 2, 7, 19, 29, true, 4),  // m == 7 with odd d + causal diagonal
        (1, 3, 9, 13, 36, true, 0),  // 8 + 1 query tail with causal diagonal + single-query tail
        (1, 2, 12, 12, 64, true, 0), // 8 + 4 query tail (m == 4 specialized path)
        (1, 2, 12, 12, 64, true, 20), // past_len >= n_kv disables causal masking
        (1, 2, 12, 145, 12, false, 0), // multi-tile P@V (145 > pv_kv_tile(12) == 128) with d % 8 != 0
        (1, 2, 9, 45, 141, true, 32), // multi-tile P@V (k_common=33 > pv_kv_tile(141)==29) with d > 128 & odd d
        (2, 3, 100, 100, 64, false, 0), // VitStaBackbone 10x10 window (100 % 8 == 4)
        (1, 4, 65, 73, 24, true, 8),  // parallel multi-block causal + n_q % 8 == 1
        (1, 2, 36, 36, 136, false, 0), // d > 128 with d % 8 == 0
        (1, 1, 1, 5120, 8, false, 0), // exceeds TLS_SCRATCH_CAP (exercises pooled RecycleGuard fallback)
    ];
    for &(b, h, n_q, n_kv, d, causal, past_len) in cases {
        let scale = (d as f64).powf(-0.5) as f32;
        let q = Tensor::randn([b, h, n_q, d], 0., 0.9, &mut rng);
        let k = Tensor::randn([b, h, n_kv, d], 0., 0.9, &mut rng);
        let v = Tensor::randn([b, h, n_kv, d], 0., 0.9, &mut rng);
        for out_bnhd in [false, true] {
            let p = FlashAttnParams { scale, causal, past_len, out_bnhd, save_lse: false };
            let reference = Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, out_bnhd)?;
            let label = format!(
                "b={b} h={h} nq={n_q} nkv={n_kv} d={d} causal={causal} past={past_len} bnhd={out_bnhd}"
            );
            for workers in [1, 4] {
                with_threads_no_grad(workers, || -> Result<()> {
                    let portable = forward_impl([&q, &k, &v], p, false)?.expect("portable fast path");
                    let native = forward([&q, &k, &v], p)?.expect("native fast path");
                    let auto = Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, out_bnhd)?;
                    assert_tensor_same(&portable, &reference, &format!("{label} portable w={workers}"));
                    assert_tensor_same(&native, &reference, &format!("{label} native w={workers}"));
                    assert_tensor_same(&auto, &reference, &format!("{label} auto w={workers}"));
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

#[test]
fn zero_copy_serial_handles_aliased_inputs_and_declines_write_locked_storage() -> Result<()> {
    let mut rng = Rng::seed(4102);
    for (n_q, d) in [(1usize, 64usize), (4, 20)] {
        let x = Tensor::randn([1, 2, n_q, d], 0., 0.8, &mut rng);
        let p = FlashAttnParams {
            scale: (d as f64).powf(-0.5) as f32,
            causal: true,
            past_len: 0,
            out_bnhd: true,
            save_lse: false,
        };
        let reference = Tensor::flash_attn_with(&x, &x, &x, p.scale, p.causal, p.past_len, p.out_bnhd)?;
        let _ng = no_grad();
        assert_tensor_same(&forward([&x, &x, &x], p)?.expect("aliased zero-copy"), &reference, "aliased");
        assert_tensor_same(
            &forward_impl([&x, &x, &x], p, false)?.expect("aliased portable"),
            &reference,
            "aliased portable",
        );
        // If another thread/caller holds a write lock on an input, `zero_copy_serial` declines cleanly
        // without blocking or deadlocking.
        let k = Tensor::randn([1, 2, n_q, d], 0., 0.8, &mut rng);
        let v = Tensor::randn([1, 2, n_q, d], 0., 0.8, &mut rng);
        let busy = k.update_f32(|_| forward([&x, &k, &v], p))??;
        assert!(busy.is_none(), "write-locked zero_copy_serial input must decline cleanly");
    }
    Ok(())
}

#[test]
fn signed_zero_scores_and_peak_match_reference_bitwise() -> Result<()> {
    // Exercise -0.0 dot products and peak transitions across single-query and multi-query tiles.
    for n_q in [1usize, 4, 8, 9] {
        let d = 8usize;
        let n_kv = 17usize;
        let q = Tensor::zeros([1, 1, n_q, d]);
        let mut kv = vec![0.0f32; n_kv * d];
        kv[0] = -0.0;
        kv[d] = 0.0;
        kv[8 * d] = -0.0;
        let k = Tensor::from_vec(kv, [1, 1, n_kv, d])?;
        let v = Tensor::arange(1.0, (n_kv * d + 1) as f32, 1.0)?.reshape([1, 1, n_kv, d])?;
        for scale in [1.0f32, -1.0f32] {
            let reference = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, false)?;
            let _guard = no_grad();
            for allow_avx2 in [false, true] {
                let p =
                    FlashAttnParams { scale, causal: false, past_len: 0, out_bnhd: false, save_lse: false };
                let got = forward_impl([&q, &k, &v], p, allow_avx2)?.unwrap();
                assert_tensor_same(&got, &reference, "signed_zero");
            }
        }
    }
    Ok(())
}

#[test]
fn saved_lse_grad_mode_and_oversized_guards_use_reference() -> Result<()> {
    let q = Tensor::zeros([1, 1, 16, 16]);
    // Grad enabled returns None (reference path).
    assert!(forward([&q; 3], params(false))?.is_none());

    let _guard = no_grad();
    // save_lse returns None.
    assert!(forward([&q; 3], FlashAttnParams { save_lse: true, ..params(false) })?.is_none());
    // past_len >= n_kv disables causal masking cleanly even near usize::MAX.
    let huge_past = FlashAttnParams { causal: true, past_len: usize::MAX - 2, ..params(false) };
    let got_huge = forward([&q; 3], huge_past)?.expect("past_len >= n_kv fast path");
    assert_tensor_same(&got_huge, &forward([&q; 3], params(false))?.unwrap(), "huge_past");
    // Zero dims return None.
    for z in [Tensor::zeros([0, 1, 8, 8]), Tensor::zeros([1, 0, 8, 8]), Tensor::zeros([1, 1, 8, 0])] {
        assert!(forward([&z; 3], params(false))?.is_none());
    }
    // Depth above MAX_DEPTH returns None.
    let deep = Tensor::zeros([1, 1, 4, MAX_DEPTH + 1]);
    assert!(forward([&deep; 3], params(false))?.is_none());
    // Keys above MAX_KEYS return None.
    let many_k = Tensor::zeros([1, 1, MAX_KEYS + 1, 4]);
    let one_q = Tensor::zeros([1, 1, 1, 4]);
    assert!(forward([&one_q, &many_k, &many_k], params(false))?.is_none());
    Ok(())
}

#[test]
fn poisoned_uninit_buffers_never_leak_into_outputs() -> Result<()> {
    let mut rng = Rng::seed(991133);
    // Cover m=1 (d==64 & general d), m=4, m=3, m=8, odd d, multi-tile P@V with d % 8 != 0,
    // deep d > 128, causal diagonal, and both layouts.
    let cases = [
        (1usize, 2usize, 1usize, 19usize, 64usize, true, 12usize),
        (1, 2, 1, 17, 13, false, 0),
        (1, 2, 4, 15, 20, true, 2),
        (1, 2, 11, 19, 13, true, 3),
        (1, 2, 16, 16, 64, false, 0),
        (1, 2, 12, 145, 12, false, 0),
        (1, 2, 12, 45, 140, true, 32),
        (1, 1, 1, 5120, 8, false, 0),
    ];
    let refs: Vec<_> = cases
        .iter()
        .map(|&(b, h, n_q, n_kv, d, causal, past_len)| -> Result<_> {
            let scale = (d as f64).powf(-0.5) as f32;
            let q = Tensor::randn([b, h, n_q, d], 0., 0.8, &mut rng);
            let k = Tensor::randn([b, h, n_kv, d], 0., 0.8, &mut rng);
            let v = Tensor::randn([b, h, n_kv, d], 0., 0.8, &mut rng);
            let r_bhnd = Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, false)?;
            let r_bnhd = Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, true)?;
            Ok((q, k, v, scale, causal, past_len, r_bhnd, r_bnhd))
        })
        .collect::<Result<_>>()?;

    with_poison_uninit(|| -> Result<()> {
        let _ng = no_grad();
        for (q, k, v, scale, causal, past_len, r_bhnd, r_bnhd) in &refs {
            for (out_bnhd, want) in [(false, r_bhnd), (true, r_bnhd)] {
                let p = FlashAttnParams {
                    scale: *scale,
                    causal: *causal,
                    past_len: *past_len,
                    out_bnhd,
                    save_lse: false,
                };
                for allow_avx2 in [false, true] {
                    let got = forward_impl([q, k, v], p, allow_avx2)?.expect("fast path");
                    assert_tensor_same(&got, want, "poison_uninit");
                }
            }
        }
        Ok(())
    })
}

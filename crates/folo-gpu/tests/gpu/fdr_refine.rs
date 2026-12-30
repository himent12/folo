//! Parity of the fused `LoopedFdrHead` edge kernels with the separate summary and edge-sampling ops, which
//! `fdr_train.rs` checks against the CPU, and of the differentiable channel gate with separate casts and products.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{
    fdr_dwfilm, fdr_dwfilm_table, fdr_edge_feat_backward, fdr_edge_summary, fdr_edge_summary_backward,
    fdr_refine_supported, try_channel_scale_f32_gate, try_fdr_edge_sample, try_fdr_summary,
};

use super::{
    PoisonGuard, TEST_LOCK, assert_close_scaled, assert_ops, assert_registered, check_replay, close,
    dev_unif, f32s, float_dtypes, gpu_finite_diff_check, gpu_vec, leaf, leaf_vec, private_dev_with_buffers,
    private_no_f16_dev, to_dev, zeros_on,
};

/// Fused forward and backward of one step's inputs against summary + sampling run separately.
fn check_edges(dev: Device, dims: [usize; 4], c_e: usize, spread: f32, dt: DType, rng: &mut Rng) {
    let [b, r, h, w] = dims;
    let tag = format!("{dims:?} ce={c_e} spread={spread} {dt:?}");
    let ch = 8 + 4 * c_e;
    let (bx, ef) = (
        Tensor::rand_uniform([b, 4 * r, h, w], -spread, spread, rng),
        Tensor::rand_uniform([b, c_e, h, w], -1.5, 1.5, rng),
    );
    let (g, res) = (
        to_dev(&Tensor::rand_uniform([b, ch, h, w], -1.0, 1.0, rng), dev, dt),
        to_dev(&Tensor::rand_uniform([b, 4 * r, h, w], -1.0, 1.0, rng), dev, dt),
    );
    let (bx, ef) = (leaf(&bx, dev, dt), leaf(&ef, dev, dt));
    let scale = (r - 1) as f32;
    let summary = try_fdr_summary(&bx, r, DType::F32).unwrap().unwrap();
    let edges = try_fdr_edge_sample(&ef, &summary, scale).unwrap().unwrap();
    let want = Tensor::cat(&[&summary.to_dtype(dt).unwrap(), &edges], 1).unwrap();
    let loss = |t: &Tensor, g: &Tensor| t.mul(g).unwrap().sum_all().unwrap();
    let grads = loss(&want, &g).add(&loss(&bx, &res)).unwrap().backward().unwrap();

    let (got, dist) = fdr_edge_summary(&bx, &ef, true).unwrap();
    let dist = dist.unwrap();
    let (tol, gtol) = if dt == DType::F32 { (3e-5, 6e-5) } else { (2e-3, 1e-2) };
    close(&got, &want, tol, &format!("fwd {tag}"));
    close(&dist, &summary.narrow(1, 0, 4).unwrap(), 1e-6, &format!("distances {tag}"));
    assert_eq!(
        f32s(&fdr_edge_summary(&bx, &ef, false).unwrap().0),
        f32s(&got),
        "fwd without distances {tag}"
    );
    let d_box = fdr_edge_summary_backward(&bx, &ef, &g, &res).unwrap();
    assert_close_scaled(&d_box, grads.get(&bx).unwrap(), gtol, gtol, &format!("d_box {tag}"));
    let d_feat = fdr_edge_feat_backward(&dist, &g, r).unwrap();
    assert_eq!((d_box.dtype(), d_feat.dtype()), (dt, dt));
    assert_close_scaled(&d_feat, grads.get(&ef).unwrap(), gtol, gtol, &format!("d_feat {tag}"));
}

#[test]
fn fused_edge_kernels_match_separate_ops() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let mut rng = Rng::seed(2911);
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        // Channel groups of 16, 8, 4 and 1; bin counts either side of the cached-softmax limit; near-uniform
        // and peaked distributions, which put samples mid-map and against both map edges.
        for (dims, c_e) in [
            ([2, 16, 20, 20], 16),
            ([2, 4, 6, 7], 8),
            ([1, 20, 5, 9], 4),
            ([1, 2, 1, 3], 3),
            ([1, 16, 9, 1], 32),
        ] {
            for spread in [0.5, 9.0] {
                check_edges(dev, dims, c_e, spread, dt, &mut rng);
            }
        }
    }
    assert_registered(&ctx, "fdr_refine");
}

#[test]
fn fused_edge_kernels_keep_nan_local_and_reject_bad_inputs() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, _ctx)) = private_dev_with_buffers(7) else { return };
    let mut rng = Rng::seed(2912);
    let mut logits = vec![0.0f32; 16 * 9];
    logits[4] = f32::NAN; // side 0 at the centre pixel
    let bx = gpu_vec(logits, [1, 16, 3, 3], dev, DType::F32);
    let ef = dev_unif([1, 2, 3, 3], -1.0, 1.0, dev, DType::F32, &mut rng);
    let (out, dist) = fdr_edge_summary(&bx, &ef, true).unwrap();
    let nan_at: Vec<usize> =
        f32s(&out).iter().enumerate().filter(|(_, v)| v.is_nan()).map(|(i, _)| i).collect();
    assert_eq!(nan_at, [0, 4, 8, 9].map(|c| c * 9 + 4), "distance, entropy and both samples of that side");
    let g = dev_unif([1, 16, 3, 3], -1.0, 1.0, dev, DType::F32, &mut rng);
    let d_box =
        f32s(&fdr_edge_summary_backward(&bx, &ef, &g, &zeros_on([1, 16, 3, 3], DType::F32, dev)).unwrap());
    assert!((0..16 * 9).all(|i| d_box[i].is_nan() == (i % 9 == 4 && i / 9 < 4)));
    let d_feat = fdr_edge_feat_backward(&dist.unwrap(), &g, 4).unwrap();
    assert!(f32s(&d_feat).iter().all(|v| v.is_finite()), "an undefined sample reads no feature");

    let cpu = Tensor::zeros([1, 2, 3, 3]);
    assert!(matches!(fdr_edge_summary(&bx, &cpu, false), Err(CoreError::DeviceMismatch { .. })));
    let small = zeros_on([1, 2, 3, 2], DType::F32, dev);
    assert!(fdr_edge_summary(&bx, &small, false).is_err());
    assert!(fdr_edge_summary_backward(&bx, &ef, &g.narrow(1, 0, 8).unwrap(), &bx).is_err());
    assert!(!fdr_refine_supported(Device::Cpu, DType::F32, [1, 64, 8, 8], 16, 16));
    assert!(!fdr_refine_supported(dev, DType::F32, [0, 64, 8, 8], 16, 16));
    assert!(!fdr_refine_supported(dev, DType::F32, [1, 64, 8, 8], 16, 65));
    if let Some((nf, nf_ctx)) = private_no_f16_dev() {
        assert!(!fdr_refine_supported(nf, DType::F16, [1, 64, 8, 8], 16, 16));
        if fdr_refine_supported(nf, DType::F32, [2, 64, 6, 7], 16, 16) {
            check_edges(nf, [2, 16, 6, 7], 16, 2.0, DType::F32, &mut rng);
        }
        assert_registered(&nf_ctx, "fdr_refine no_f16");
    }
}

#[test]
fn fused_step_dispatches_once_per_op_and_replays() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let (mut rng, dt) = (Rng::seed(2913), *float_dtypes(ctx.caps().shader_f16).last().unwrap());
    let bx = dev_unif([2, 64, 8, 8], -2.0, 2.0, dev, dt, &mut rng);
    let ef = dev_unif([2, 16, 8, 8], -1.0, 1.0, dev, dt, &mut rng);
    let g = dev_unif([2, 72, 8, 8], -1.0, 1.0, dev, dt, &mut rng);
    let (_, dist) =
        assert_ops(&ctx, &["fdr_edge_summary_fwd"], "fwd", || fdr_edge_summary(&bx, &ef, true).unwrap());
    assert_ops(&ctx, &["fdr_edge_summary_bwd"], "d_box", || {
        fdr_edge_summary_backward(&bx, &ef, &g, &bx).unwrap()
    });
    assert_ops(&ctx, &["fdr_edge_feat_bwd"], "d_feat", || {
        fdr_edge_feat_backward(&dist.unwrap(), &g, 16).unwrap()
    });

    let f = |s: &[usize], rng: &mut Rng| dev_unif(s, -0.5, 0.5, dev, DType::F32, rng);
    let (w, b, gm, sh) =
        (f(&[64, 1, 3, 3], &mut rng), f(&[64], &mut rng), f(&[64], &mut rng), f(&[64], &mut rng));
    let table = fdr_dwfilm_table(&w, &b, &gm, &sh).unwrap();
    let step = |x: &Tensor| {
        let (se, _) = fdr_edge_summary(x, &ef, false)?;
        fdr_dwfilm(&se.narrow(1, 8, 64)?.contiguous()?, None, &table)
    };
    let eager = with_no_grad(|| step(&bx).unwrap());
    check_replay(&ctx, 3, &[&eager], |plans| {
        plans.run(&[45], &bx, &|v| [&ef, &table].into_iter().for_each(v), |x| Ok(vec![step(x)?]))
    });
}

/// The gathered feature gradient uses the taps' own weights: `1 - |u - x|` would round the right one away here.
#[test]
fn edge_gather_keeps_tiny_interpolation_weights() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, _ctx)) = private_dev_with_buffers(7) else { return };
    let (tiny, huge) = (2f32.powi(-26), 2f32.powi(26));
    // Pixel 0 samples `tiny` to its right (side 2) on a 1×2 map; every other sample sits on its own pixel.
    let mut d = vec![0.0f32; 4 * 2];
    d[2 * 2] = tiny;
    let off = gpu_vec(d, [1, 4, 1, 2], dev, DType::F32);
    let feat = leaf_vec(vec![0.25, 0.5], [1, 1, 1, 2], dev, DType::F32);
    let seed = |lead: usize| {
        let mut g = vec![0.0f32; (lead + 4) * 2];
        g[(lead + 2) * 2] = huge;
        gpu_vec(g, [1, lead + 4, 1, 2], dev, DType::F32)
    };
    let y = try_fdr_edge_sample(&feat, &off, 1.0).unwrap().unwrap();
    let grads = y.backward_with(&seed(0)).unwrap();
    assert_eq!(f32s(grads.get(&feat).unwrap()), [huge, 1.0]);
    // The fused step reads the same distances with `reg_max - 1 = 1` as their scale.
    assert_eq!(f32s(&fdr_edge_feat_backward(&off, &seed(8), 2).unwrap()), [huge, 1.0]);
}

/// `cast(f32(x) · gate)` from separate ops.
fn gate_ref(x: &Tensor, gate: &Tensor) -> Tensor {
    let [b, c] = [0, 1].map(|i| x.dims()[i]);
    let y = x.to_dtype(DType::F32).unwrap().mul(&gate.reshape([b, c, 1, 1]).unwrap()).unwrap();
    y.to_dtype(x.dtype()).unwrap()
}

#[test]
fn channel_gate_trains_like_separate_ops_in_one_backward_pass() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let mut rng = Rng::seed(2914);
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for dims @ [b, c, _, _] in [[2, 8, 16, 16], [3, 5, 7, 3], [1, 4, 40, 40]] {
            let tag = format!("{dims:?} {dt:?}");
            let (x, gate) = (Tensor::rand_uniform(dims, -2.0, 2.0, &mut rng), [b, c]);
            let gate = Tensor::rand_uniform(gate, 0.1, 1.9, &mut rng);
            let g = dev_unif(dims, -1.0, 1.0, dev, dt, &mut rng);
            let (x, gate) = (leaf(&x, dev, dt), leaf(&gate, dev, DType::F32));
            let y = assert_ops(&ctx, &["channel_scale_f32_gate"], &tag, || {
                try_channel_scale_f32_gate(&x, &gate).unwrap().unwrap()
            });
            let got =
                assert_ops(&ctx, &["channel_scale_f32_gate_bwd"], &tag, || y.backward_with(&g).unwrap());
            let want_y = gate_ref(&x, &gate);
            let want = want_y.backward_with(&g).unwrap();
            assert_eq!(f32s(&y), f32s(&want_y), "{tag}: the product rounds once either way");
            assert_eq!(f32s(got.get(&x).unwrap()), f32s(want.get(&x).unwrap()), "{tag} dx");
            close(got.get(&gate).unwrap(), want.get(&gate).unwrap(), 2e-4, &format!("{tag} dgate"));

            // One input frozen: only the other gets a gradient, and `dx` alone needs just the forward kernel.
            let y = try_channel_scale_f32_gate(&x, &gate.detach()).unwrap().unwrap();
            let only_x = assert_ops(&ctx, &["channel_scale_f32_gate"], &tag, || y.backward_with(&g).unwrap());
            assert_eq!(f32s(only_x.get(&x).unwrap()), f32s(want.get(&x).unwrap()), "{tag} dx alone");
            let y = try_channel_scale_f32_gate(&x.detach(), &gate).unwrap().unwrap();
            let only_gate = y.backward_with(&g).unwrap();
            assert_eq!(
                f32s(only_gate.get(&gate).unwrap()),
                f32s(got.get(&gate).unwrap()),
                "{tag} dgate alone"
            );
            assert!(only_gate.get(&x).is_none());
        }
        // Both inputs are read again by the backward, so writing either in between is an error.
        let x = leaf(&Tensor::ones([1, 2, 4, 4]), dev, dt);
        let gate = leaf(&Tensor::ones([1, 2]), dev, DType::F32);
        for t in [&x, &gate] {
            let y = try_channel_scale_f32_gate(&x, &gate).unwrap().unwrap();
            with_no_grad(|| t.copy_from(&t.add_scalar(1.0).unwrap())).unwrap();
            let err = y.backward_with(&zeros_on([1, 2, 4, 4], dt, dev));
            assert!(matches!(err, Err(CoreError::ModifiedInPlace { .. })));
        }
        // Views that are not dense fall back to separate ops.
        let wide = leaf(&Tensor::ones([1, 4, 4, 4]), dev, dt);
        assert!(try_channel_scale_f32_gate(&wide.narrow(1, 1, 2).unwrap(), &gate).unwrap().is_none());
    }
    if let Some((nf, _ctx)) = private_no_f16_dev() {
        let (x, gate) = (Tensor::ones([1, 2, 4, 4]), leaf(&Tensor::ones([1, 2]), nf, DType::F32));
        assert!(try_channel_scale_f32_gate(&leaf(&x, nf, DType::F16), &gate).unwrap().is_none());
        assert!(try_channel_scale_f32_gate(&leaf(&x, nf, DType::F32), &gate).unwrap().is_some());
    }
    assert_registered(&ctx, "channel gate");
}

#[test]
fn channel_gate_passes_finite_differences() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let mut rng = Rng::seed(2915);
    // A vector plane and a scalar one.
    for dims @ [b, c, _, _] in [[1, 2, 2, 4], [2, 2, 1, 3]] {
        let x = dev_unif(dims, -1.5, 1.5, dev, DType::F32, &mut rng);
        let gate = dev_unif([b, c], 0.2, 1.8, dev, DType::F32, &mut rng);
        let wt = dev_unif(dims, -1.0, 1.0, dev, DType::F32, &mut rng);
        gpu_finite_diff_check(
            &[x, gate],
            |v| try_channel_scale_f32_gate(&v[0], &v[1]).unwrap().unwrap().mul(&wt).unwrap(),
            2e-3,
            &format!("channel gate fd {dims:?}"),
        );
    }
    assert_registered(&ctx, "channel gate fd");
}

/// The upstream gradient may start inside a larger buffer, and a root gradient may be wider than the output.
#[test]
fn channel_gate_takes_offset_and_wide_upstream_gradients() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let mut rng = Rng::seed(2916);
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let batch = dev_unif([2, 2, 2, 3], -1.0, 1.0, dev, dt, &mut rng);
        let g = batch.narrow(0, 1, 1).unwrap();
        let dense = gpu_vec(f32s(&g), [1, 2, 2, 3], dev, dt);
        let x = leaf(&Tensor::rand_uniform([1, 2, 2, 3], -2.0, 2.0, &mut rng), dev, dt);
        let gate = leaf(&Tensor::rand_uniform([1, 2], 0.1, 1.9, &mut rng), dev, DType::F32);
        for gate in [gate.clone(), gate.detach()] {
            let y = try_channel_scale_f32_gate(&x, &gate).unwrap().unwrap();
            let (got, want) = (y.backward_with(&g).unwrap(), y.backward_with(&dense).unwrap());
            for t in [&x, &gate] {
                assert_eq!(got.get(t).map(f32s), want.get(t).map(f32s), "{dt:?} offset gradient");
            }
        }
    }
    if ctx.caps().shader_f16 {
        // 65536 overflows `F16`; both products are 32768.
        let x = leaf_vec(vec![0.5], [1, 1, 1, 1], dev, DType::F16);
        let gate = leaf_vec(vec![0.5], [1, 1], dev, DType::F32);
        let seed = gpu_vec(vec![65536.0], [1, 1, 1, 1], dev, DType::F32);
        for (x, gate) in [(x.clone(), gate.clone()), (x.clone(), gate.detach()), (x.detach(), gate.clone())] {
            let grads = try_channel_scale_f32_gate(&x, &gate).unwrap().unwrap().backward_with(&seed).unwrap();
            for t in [&x, &gate].into_iter().filter(|t| t.requires_grad()) {
                assert_eq!(f32s(grads.get(t).unwrap()), [32768.0]);
            }
        }
    }
    // A narrower root gradient widens to the output's dtype.
    let (x, gate) =
        (leaf(&Tensor::ones([1, 1, 1, 2]), dev, DType::F32), leaf(&Tensor::ones([1, 1]), dev, DType::F32));
    let y = try_channel_scale_f32_gate(&x, &gate).unwrap().unwrap();
    let grads = y.backward_with(&gpu_vec(vec![0.5, 0.25], [1, 1, 1, 2], dev, DType::F16)).unwrap();
    assert_eq!(
        (f32s(grads.get(&x).unwrap()), f32s(grads.get(&gate).unwrap())),
        (vec![0.5, 0.25], vec![0.75])
    );
}

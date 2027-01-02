//! Parity of fused `LoopedFdrHead` edge kernels with separate summary + edge-sampling ops,
//! and of the differentiable channel gate with separate casts and products.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{
    fdr_dwfilm, fdr_dwfilm_table, fdr_edge_feat_backward, fdr_edge_summary, fdr_edge_summary_backward,
    fdr_refine_supported, try_channel_scale_f32_gate, try_fdr_edge_sample, try_fdr_summary,
};

use super::{
    PoisonGuard, TEST_LOCK, assert_close_scaled, assert_modified_in_place, assert_ops, assert_registered,
    check_replay, close, dev_unif, f32s, float_dtypes, gpu_finite_diff_check, gpu_vec, leaf, leaf_vec,
    private_dev_with_buffers, private_no_f16_dev, rand_u, zeros_on,
};

fn check_edges(
    dev: Device,
    dims @ [b, r, h, w]: [usize; 4],
    c_e: usize,
    spread: f32,
    dt: DType,
    rng: &mut Rng,
) {
    let tag = format!("{dims:?} ce={c_e} spread={spread} {dt:?}");
    let (bx, ef) = (
        leaf(&rand_u([b, 4 * r, h, w], -spread, spread, rng), dev, dt),
        leaf(&rand_u([b, c_e, h, w], -1.5, 1.5, rng), dev, dt),
    );
    let (g, res) = (
        dev_unif([b, 8 + 4 * c_e, h, w], -1.0, 1.0, dev, dt, rng),
        dev_unif([b, 4 * r, h, w], -1.0, 1.0, dev, dt, rng),
    );
    let summary = try_fdr_summary(&bx, r, DType::F32).unwrap().unwrap();
    let edges = try_fdr_edge_sample(&ef, &summary, (r - 1) as f32).unwrap().unwrap();
    let want = Tensor::cat(&[&summary.to_dtype(dt).unwrap(), &edges], 1).unwrap();
    let dot = |t: &Tensor, w: &Tensor| t.mul(w).unwrap().sum_all().unwrap();
    let grads = dot(&want, &g).add(&dot(&bx, &res)).unwrap().backward().unwrap();

    let (got, dist) = fdr_edge_summary(&bx, &ef, true).unwrap();
    let dist = dist.unwrap();
    let (tol, gtol) = if dt == DType::F32 { (3e-5, 6e-5) } else { (2e-3, 1e-2) };
    close(&got, &want, tol, &format!("fwd {tag}"));
    close(&dist, &summary.narrow(1, 0, 4).unwrap(), 1e-6, &format!("distances {tag}"));
    assert_eq!(f32s(&fdr_edge_summary(&bx, &ef, false).unwrap().0), f32s(&got), "fwd no dist {tag}");
    let (d_box, d_feat) = (
        fdr_edge_summary_backward(&bx, &ef, &g, &res).unwrap(),
        fdr_edge_feat_backward(&dist, &g, r).unwrap(),
    );
    assert_eq!((d_box.dtype(), d_feat.dtype()), (dt, dt));
    assert_close_scaled(&d_box, grads.get(&bx).unwrap(), gtol, gtol, &format!("d_box {tag}"));
    assert_close_scaled(&d_feat, grads.get(&ef).unwrap(), gtol, gtol, &format!("d_feat {tag}"));
}

#[test]
fn fused_edge_kernels_parity_nan_validation_and_tiny_weights() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let mut rng = Rng::seed(2911);

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for (dims, c_e) in [([2, 16, 20, 20], 16), ([2, 4, 6, 7], 8), ([1, 2, 1, 3], 3), ([1, 16, 9, 1], 32)]
        {
            for spread in [0.5, 9.0] {
                check_edges(dev, dims, c_e, spread, dt, &mut rng);
            }
        }
    }

    // NaN locality + validation + !f16.
    let mut logits = vec![0.0f32; 16 * 9];
    logits[4] = f32::NAN;
    let (bx, ef) = (
        gpu_vec(logits, [1, 16, 3, 3], dev, DType::F32),
        dev_unif([1, 2, 3, 3], -1.0, 1.0, dev, DType::F32, &mut rng),
    );
    let (out, dist) = fdr_edge_summary(&bx, &ef, true).unwrap();
    let nan_at: Vec<usize> =
        f32s(&out).iter().enumerate().filter(|(_, v)| v.is_nan()).map(|(i, _)| i).collect();
    assert_eq!(nan_at, [0, 4, 8, 9].map(|c| c * 9 + 4));
    let g = dev_unif([1, 16, 3, 3], -1.0, 1.0, dev, DType::F32, &mut rng);
    let d_box =
        f32s(&fdr_edge_summary_backward(&bx, &ef, &g, &zeros_on([1, 16, 3, 3], DType::F32, dev)).unwrap());
    assert!((0..16 * 9).all(|i| d_box[i].is_nan() == (i % 9 == 4 && i / 9 < 4)));
    assert!(f32s(&fdr_edge_feat_backward(&dist.unwrap(), &g, 4).unwrap()).iter().all(|v| v.is_finite()));

    assert!(matches!(
        fdr_edge_summary(&bx, &Tensor::zeros([1, 2, 3, 3]), false),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(fdr_edge_summary(&bx, &zeros_on([1, 2, 3, 2], DType::F32, dev), false).is_err());
    assert!(fdr_edge_summary_backward(&bx, &ef, &g.narrow(1, 0, 8).unwrap(), &bx).is_err());
    for (d, sh, ce) in [(Device::Cpu, [1, 64, 8, 8], 16), (dev, [0, 64, 8, 8], 16), (dev, [1, 64, 8, 8], 65)]
    {
        assert!(!fdr_refine_supported(d, DType::F32, sh, 16, ce));
    }
    if let Some((nf, nf_ctx)) = private_no_f16_dev() {
        assert!(!fdr_refine_supported(nf, DType::F16, [1, 64, 8, 8], 16, 16));
        if fdr_refine_supported(nf, DType::F32, [2, 64, 6, 7], 16, 16) {
            check_edges(nf, [2, 16, 6, 7], 16, 2.0, DType::F32, &mut rng);
        }
        assert_registered(&nf_ctx, "fdr_refine no_f16");
    }

    // Tiny interpolation weights regression.
    let (tiny, huge) = (2f32.powi(-26), 2f32.powi(26));
    let mut d = vec![0.0f32; 8];
    d[4] = tiny;
    let (off, feat) =
        (gpu_vec(d, [1, 4, 1, 2], dev, DType::F32), leaf_vec(vec![0.25, 0.5], [1, 1, 1, 2], dev, DType::F32));
    let seed = |lead: usize| {
        let mut s = vec![0.0f32; (lead + 4) * 2];
        s[(lead + 2) * 2] = huge;
        gpu_vec(s, [1, lead + 4, 1, 2], dev, DType::F32)
    };
    let y = try_fdr_edge_sample(&feat, &off, 1.0).unwrap().unwrap();
    assert_eq!(f32s(y.backward_with(&seed(0)).unwrap().get(&feat).unwrap()), [huge, 1.0]);
    assert_eq!(f32s(&fdr_edge_feat_backward(&off, &seed(8), 2).unwrap()), [huge, 1.0]);
    assert_registered(&ctx, "fdr_refine");
}

#[test]
fn fused_step_dispatches_once_per_op_and_replays() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let (mut rng, dt) = (Rng::seed(2913), *float_dtypes(ctx.caps().shader_f16).last().unwrap());
    let (bx, ef, g) = (
        dev_unif([2, 64, 8, 8], -2.0, 2.0, dev, dt, &mut rng),
        dev_unif([2, 16, 8, 8], -1.0, 1.0, dev, dt, &mut rng),
        dev_unif([2, 72, 8, 8], -1.0, 1.0, dev, dt, &mut rng),
    );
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
        fdr_dwfilm(&fdr_edge_summary(x, &ef, false)?.0.narrow(1, 8, 64)?.contiguous()?, None, &table)
    };
    let eager = with_no_grad(|| step(&bx).unwrap());
    check_replay(&ctx, 3, &[&eager], |plans| {
        plans.run(&[45], &bx, &|v| [&ef, &table].into_iter().for_each(v), |x| Ok(vec![step(x)?]))
    });
}

fn gate_ref(x: &Tensor, gate: &Tensor) -> Tensor {
    let [b, c] = [0, 1].map(|i| x.dims()[i]);
    x.to_dtype(DType::F32)
        .unwrap()
        .mul(&gate.reshape([b, c, 1, 1]).unwrap())
        .unwrap()
        .to_dtype(x.dtype())
        .unwrap()
}

#[test]
fn channel_gate_parity_fd_offset_wide_and_edges() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let mut rng = Rng::seed(2914);
    let gate_op = |x: &Tensor, g: &Tensor| try_channel_scale_f32_gate(x, g).unwrap().unwrap();

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for dims @ [b, c, _, _] in [[2, 8, 16, 16], [3, 5, 7, 3]] {
            let tag = format!("{dims:?} {dt:?}");
            let (x, gate) = (
                leaf(&rand_u(dims, -2.0, 2.0, &mut rng), dev, dt),
                leaf(&rand_u([b, c], 0.1, 1.9, &mut rng), dev, DType::F32),
            );
            let g = dev_unif(dims, -1.0, 1.0, dev, dt, &mut rng);
            let y = assert_ops(&ctx, &["channel_scale_f32_gate"], &tag, || gate_op(&x, &gate));
            let got =
                assert_ops(&ctx, &["channel_scale_f32_gate_bwd"], &tag, || y.backward_with(&g).unwrap());
            let want_y = gate_ref(&x, &gate);
            let want = want_y.backward_with(&g).unwrap();
            assert_eq!(f32s(&y), f32s(&want_y), "{tag} fwd");
            assert_eq!(f32s(got.get(&x).unwrap()), f32s(want.get(&x).unwrap()), "{tag} dx");
            close(got.get(&gate).unwrap(), want.get(&gate).unwrap(), 2e-4, &format!("{tag} dgate"));

            let y_only_x = gate_op(&x, &gate.detach());
            let only_x =
                assert_ops(&ctx, &["channel_scale_f32_gate"], &tag, || y_only_x.backward_with(&g).unwrap());
            assert_eq!(f32s(only_x.get(&x).unwrap()), f32s(want.get(&x).unwrap()), "{tag} dx alone");
            let only_gate = gate_op(&x.detach(), &gate).backward_with(&g).unwrap();
            assert_eq!(
                f32s(only_gate.get(&gate).unwrap()),
                f32s(got.get(&gate).unwrap()),
                "{tag} dgate alone"
            );
            assert!(only_gate.get(&x).is_none());
        }
        // ModifiedInPlace + non-dense view fallback + offset upstream grad.
        let (x, gate) =
            (leaf(&Tensor::ones([1, 2, 4, 4]), dev, dt), leaf(&Tensor::ones([1, 2]), dev, DType::F32));
        for t in [&x, &gate] {
            assert_modified_in_place(t, &gate_op(&x, &gate).sum_all().unwrap());
        }
        let wide = leaf(&Tensor::ones([1, 4, 4, 4]), dev, dt);
        assert!(try_channel_scale_f32_gate(&wide.narrow(1, 1, 2).unwrap(), &gate).unwrap().is_none());

        let g = dev_unif([2, 2, 2, 3], -1.0, 1.0, dev, dt, &mut rng).narrow(0, 1, 1).unwrap();
        let dense = gpu_vec(f32s(&g), [1, 2, 2, 3], dev, dt);
        let (xo, go) = (
            leaf(&rand_u([1, 2, 2, 3], -2.0, 2.0, &mut rng), dev, dt),
            leaf(&rand_u([1, 2], 0.1, 1.9, &mut rng), dev, DType::F32),
        );
        for gate_in in [go.clone(), go.detach()] {
            let y = gate_op(&xo, &gate_in);
            let (got, want) = (y.backward_with(&g).unwrap(), y.backward_with(&dense).unwrap());
            [&xo, &gate_in].into_iter().for_each(|t| assert_eq!(got.get(t).map(f32s), want.get(t).map(f32s)));
        }
    }

    // Finite differences (vector & scalar planes).
    for dims @ [b, c, _, _] in [[1, 2, 2, 4], [2, 2, 1, 3]] {
        let (x, gate, wt) = (
            dev_unif(dims, -1.5, 1.5, dev, DType::F32, &mut rng),
            dev_unif([b, c], 0.2, 1.8, dev, DType::F32, &mut rng),
            dev_unif(dims, -1.0, 1.0, dev, DType::F32, &mut rng),
        );
        gpu_finite_diff_check(
            &[x, gate],
            |v| gate_op(&v[0], &v[1]).mul(&wt).unwrap(),
            2e-3,
            &format!("channel gate fd {dims:?}"),
        );
    }

    // Wide F32 seed with F16 input (65536 overflows F16, product 32768 fits) + narrow F16 seed with F32 input.
    if ctx.caps().shader_f16 {
        let (x, gate, seed) = (
            leaf_vec(vec![0.5], [1, 1, 1, 1], dev, DType::F16),
            leaf_vec(vec![0.5], [1, 1], dev, DType::F32),
            gpu_vec(vec![65536.0], [1, 1, 1, 1], dev, DType::F32),
        );
        for (xi, gi) in [(x.clone(), gate.clone()), (x.clone(), gate.detach()), (x.detach(), gate.clone())] {
            let grads = gate_op(&xi, &gi).backward_with(&seed).unwrap();
            [&xi, &gi]
                .into_iter()
                .filter(|t| t.requires_grad())
                .for_each(|t| assert_eq!(f32s(grads.get(t).unwrap()), [32768.0]));
        }
    }
    let (x, gate) =
        (leaf(&Tensor::ones([1, 1, 1, 2]), dev, DType::F32), leaf(&Tensor::ones([1, 1]), dev, DType::F32));
    let grads =
        gate_op(&x, &gate).backward_with(&gpu_vec(vec![0.5, 0.25], [1, 1, 1, 2], dev, DType::F16)).unwrap();
    assert_eq!(
        (f32s(grads.get(&x).unwrap()), f32s(grads.get(&gate).unwrap())),
        (vec![0.5, 0.25], vec![0.75])
    );

    if let Some((nf, _ctx)) = private_no_f16_dev() {
        let (x, gate) = (Tensor::ones([1, 2, 4, 4]), leaf(&Tensor::ones([1, 2]), nf, DType::F32));
        assert!(try_channel_scale_f32_gate(&leaf(&x, nf, DType::F16), &gate).unwrap().is_none());
        assert!(try_channel_scale_f32_gate(&leaf(&x, nf, DType::F32), &gate).unwrap().is_some());
    }
    assert_registered(&ctx, "channel gate");
}

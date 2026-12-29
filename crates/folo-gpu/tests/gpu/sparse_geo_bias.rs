//! GPU integration tests for differentiable fused pairwise geometric relation bias
//! (`folo_gpu::try_sparse_geo_bias`).

use std::collections::HashSet;

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{set_storage_preflight_cap, try_sparse_geo_bias};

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

/// Exact unfused reference matching `pairwise_box_relations` + `SparseRefineLayer::project_geo_bias_with_chunk`.
fn unfused_sparse_geo_bias_ref(
    boxes: &Tensor,
    w1: &Tensor,
    b1: &Tensor,
    w2: &Tensor,
    max_rows: usize,
) -> Tensor {
    let (b, n, _) = boxes.dims3().unwrap();
    let (heads, _) = w2.dims2().unwrap();
    let x1 = boxes.narrow(2, 0, 1).unwrap().reshape([b, n]).unwrap();
    let y1 = boxes.narrow(2, 1, 1).unwrap().reshape([b, n]).unwrap();
    let x2 = boxes.narrow(2, 2, 1).unwrap().reshape([b, n]).unwrap();
    let y2 = boxes.narrow(2, 3, 1).unwrap().reshape([b, n]).unwrap();
    let cx = x1.add(&x2).unwrap().mul_scalar(0.5).unwrap();
    let cy = y1.add(&y2).unwrap().mul_scalar(0.5).unwrap();
    let bw = x2.sub(&x1).unwrap().maximum_scalar(1e-3).unwrap();
    let bh = y2.sub(&y1).unwrap().maximum_scalar(1e-3).unwrap();

    let cx_i = cx.unsqueeze(2).unwrap();
    let cx_j = cx.unsqueeze(1).unwrap();
    let cy_i = cy.unsqueeze(2).unwrap();
    let cy_j = cy.unsqueeze(1).unwrap();
    let bw_i = bw.unsqueeze(2).unwrap();
    let bw_j = bw.unsqueeze(1).unwrap();
    let bh_i = bh.unsqueeze(2).unwrap();
    let bh_j = bh.unsqueeze(1).unwrap();

    let abs_dx = cx_i.sub(&cx_j).unwrap().square().unwrap().add_scalar(1e-6).unwrap().sqrt().unwrap();
    let abs_dy = cy_i.sub(&cy_j).unwrap().square().unwrap().add_scalar(1e-6).unwrap().sqrt().unwrap();
    let g0 = abs_dx.div(&bw_i).unwrap().add_scalar(1e-3).unwrap().log().unwrap();
    let g1 = abs_dy.div(&bh_i).unwrap().add_scalar(1e-3).unwrap().log().unwrap();
    let g2 = bw_j.div(&bw_i).unwrap().clamp(1e-4, 1e4).unwrap().log().unwrap();
    let g3 = bh_j.div(&bh_i).unwrap().clamp(1e-4, 1e4).unwrap().log().unwrap();

    let ix1 = x1.unsqueeze(2).unwrap().maximum(&x1.unsqueeze(1).unwrap()).unwrap();
    let iy1 = y1.unsqueeze(2).unwrap().maximum(&y1.unsqueeze(1).unwrap()).unwrap();
    let ix2 = x2.unsqueeze(2).unwrap().minimum(&x2.unsqueeze(1).unwrap()).unwrap();
    let iy2 = y2.unsqueeze(2).unwrap().minimum(&y2.unsqueeze(1).unwrap()).unwrap();
    let inter = ix2.sub(&ix1).unwrap().relu().unwrap().mul(&iy2.sub(&iy1).unwrap().relu().unwrap()).unwrap();
    let area = bw.mul(&bh).unwrap();
    let union = area
        .unsqueeze(2)
        .unwrap()
        .add(&area.unsqueeze(1).unwrap())
        .unwrap()
        .sub(&inter)
        .unwrap()
        .maximum_scalar(1e-6)
        .unwrap();
    let iou = inter.div(&union).unwrap();
    let geo_rel = Tensor::stack(&[&g0, &g1, &g2, &g3, &iou], 3).unwrap();

    let w1_f = if w1.dtype() == DType::F32 { w1.clone() } else { w1.to_dtype(DType::F32).unwrap() };
    let b1_f = if b1.dtype() == DType::F32 { b1.clone() } else { b1.to_dtype(DType::F32).unwrap() };
    let w2_f = if w2.dtype() == DType::F32 { w2.clone() } else { w2.to_dtype(DType::F32).unwrap() };
    let w1_t = w1_f.t().unwrap();
    let w2_t = w2_f.t().unwrap();

    let total_rows = b * n * n;
    let max_rows = max_rows.max(1);
    let geo_flat = geo_rel.reshape([total_rows, 5]).unwrap();
    let out_flat = if total_rows <= max_rows {
        let h = geo_flat.matmul(&w1_t).unwrap().add(&b1_f).unwrap().silu().unwrap();
        h.matmul(&w2_t).unwrap()
    } else {
        let mut parts = Vec::with_capacity(total_rows.div_ceil(max_rows));
        let mut start = 0;
        while start < total_rows {
            let len = max_rows.min(total_rows - start);
            let chunk = geo_flat.narrow(0, start, len).unwrap().contiguous().unwrap();
            let h = chunk.matmul(&w1_t).unwrap().add(&b1_f).unwrap().silu().unwrap();
            parts.push(h.matmul(&w2_t).unwrap());
            start += len;
        }
        Tensor::cat(&parts, 0).unwrap()
    };
    out_flat.reshape([b, n, n, heads]).unwrap().transpose(2, 3).unwrap().transpose(1, 2).unwrap()
}

fn make_boxes_with_edges(b: usize, n: usize, rng: &mut Rng) -> Tensor {
    let mut v = Vec::with_capacity(b * n * 4);
    for idx in 0..b * n {
        let (x1, y1, x2, y2) = match idx % 11 {
            0 => (0.0, 0.0, 0.0, 0.0),           // zero-area degenerate (bw=bh=1e-3)
            1 => (50.0, 40.0, 42.0, 35.0),       // inverted degenerate (bw=bh=1e-3)
            2 => (12.0, 18.0, 64.0, 82.0),       // exact duplicate pair A
            3 => (12.0, 18.0, 64.0, 82.0),       // exact duplicate pair B (tie split!)
            4 => (0.0, 0.0, 640.0, 640.0),       // full-canvas box (hits rw clamp 1e4!)
            5 => (310.0, 310.0, 310.01, 310.01), // tiny box (hits rw clamp 1e-4 / 1e4!)
            6 => (520.0, 520.0, 600.0, 620.0),   // disjoint corner box
            7 => (12.0, 100.0, 64.0, 140.0),     // exact shared x1 & x2, disjoint y
            _ => {
                let x1 = rng.uniform(0.0, 520.0);
                let y1 = rng.uniform(0.0, 520.0);
                (x1, y1, (x1 + rng.uniform(4.0, 180.0)).min(640.0), (y1 + rng.uniform(4.0, 180.0)).min(640.0))
            }
        };
        v.extend_from_slice(&[x1, y1, x2, y2]);
    }
    Tensor::from_vec(v, [b, n, 4]).unwrap()
}

#[test]
fn sparse_geo_bias_parity_dtypes_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, has_f16) = (Rng::seed(7210), ctx.caps().shader_f16);

    // 1. Forward + backward parity vs unfused across F32, F16, mixed dtypes, extreme/degenerate boxes,
    //    N=1, N=300, B=1, B=4, CDN B=20 N=20, and wide H=24..32 / heads=12..32.
    let combos: &[(DType, DType, DType, DType)] = if has_f16 {
        &[
            (DType::F32, DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F16, DType::F32),
            (DType::F32, DType::F32, DType::F32, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32, DType::F32, DType::F32)]
    };
    let shapes: &[(usize, usize, usize, usize, bool)] = &[
        (1, 1, 16, 2, true),    // N=1 singleton, heads=2 tail
        (2, 17, 16, 3, true),   // heads=3 odd tail (P_MODE=0)
        (1, 300, 16, 4, true),  // B=1, N=300 (exceeds GEO_MLP_MAX_ROWS=65520 -> chunked unfused!)
        (4, 64, 16, 6, true),   // B=4, heads=6 tail (folo2-l, P_MODE=1)
        (20, 20, 16, 4, false), // CDN shape (frozen boxes)
        (1, 19, 24, 11, true),  // P_MODE=2 odd heads=11 tail, H_WIDE=true
        (1, 9, 32, 32, true),   // max H=32, heads=32
    ];

    for &(w1_dt, b1_dt, w2_dt, u_dt) in combos {
        let all_f32 = [w1_dt, b1_dt, w2_dt, u_dt].iter().all(|&d| d == DType::F32);
        for &(b, n, h_geo, heads, grad_boxes) in shapes {
            if !all_f32 && (n > 64 || heads > 12) {
                continue;
            }
            let boxes_c = make_boxes_with_edges(b, n, &mut rng);
            let w1_c = Tensor::rand_uniform([h_geo, 5], -0.4, 0.4, &mut rng);
            let b1_c = Tensor::rand_uniform([h_geo], -0.25, 0.25, &mut rng);
            let w2_c = Tensor::rand_uniform([heads, h_geo], -0.4, 0.4, &mut rng);
            // Scale upstream so huge N=300 sums stay in tight F32/F16 precision range.
            let u_scale = 1.0 / ((b * n) as f32).sqrt();
            let u_c = Tensor::rand_uniform([b, heads, n, n], -u_scale, u_scale, &mut rng);

            let (br, w1r, b1r, w2r) = (
                if grad_boxes { boxes_c.detach().requires_grad_() } else { boxes_c.detach() },
                rounded(&w1_c, w1_dt).detach().requires_grad_(),
                rounded(&b1_c, b1_dt).detach().requires_grad_(),
                rounded(&w2_c, w2_dt).detach().requires_grad_(),
            );
            // Run unfused reference on GPU for N=300 so test stays sub-second, CPU for small shapes.
            let (yr, gr) = if n >= 300 {
                let bg = if grad_boxes {
                    leaf(&boxes_c, dev, DType::F32)
                } else {
                    to_dev(&boxes_c, dev, DType::F32).detach()
                };
                let (w1g, b1g, w2g) = (
                    leaf(&rounded(&w1_c, w1_dt), dev, DType::F32),
                    leaf(&rounded(&b1_c, b1_dt), dev, DType::F32),
                    leaf(&rounded(&w2_c, w2_dt), dev, DType::F32),
                );
                let y = unfused_sparse_geo_bias_ref(&bg, &w1g, &b1g, &w2g, 65_520);
                let g = y.backward_with(&to_dev(&rounded(&u_c, u_dt), dev, DType::F32)).unwrap();
                let grads = vec![
                    grad_boxes.then(|| f32s(g.get(&bg).unwrap())),
                    Some(f32s(g.get(&w1g).unwrap())),
                    Some(f32s(g.get(&b1g).unwrap())),
                    Some(f32s(g.get(&w2g).unwrap())),
                ];
                (f32s(&y), grads)
            } else {
                let y = unfused_sparse_geo_bias_ref(&br, &w1r, &b1r, &w2r, 65_520);
                let g = y.backward_with(&rounded(&u_c, u_dt)).unwrap();
                let grads = vec![
                    grad_boxes.then(|| f32s(g.get(&br).unwrap())),
                    Some(f32s(g.get(&w1r).unwrap())),
                    Some(f32s(g.get(&b1r).unwrap())),
                    Some(f32s(g.get(&w2r).unwrap())),
                ];
                (f32s(&y), grads)
            };

            let (bg, w1g, b1g, w2g) = (
                if grad_boxes {
                    leaf(&boxes_c, dev, DType::F32)
                } else {
                    to_dev(&boxes_c, dev, DType::F32).detach()
                },
                leaf(&w1_c, dev, w1_dt),
                leaf(&b1_c, dev, b1_dt),
                leaf(&w2_c, dev, w2_dt),
            );
            let yg = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap();
            assert_eq!((yg.dtype(), yg.dims()), (DType::F32, &[b, heads, n, n][..]));
            let gg = yg.backward_with(&to_dev(&u_c, dev, u_dt)).unwrap();
            assert_eq!(gg.get(&bg).is_some(), grad_boxes);
            assert_eq!(
                (gg.get(&w1g).unwrap().dtype(), gg.get(&b1g).unwrap().dtype(), gg.get(&w2g).unwrap().dtype()),
                (w1_dt, b1_dt, w2_dt)
            );

            let (ft, dbt, dpt) = if all_f32 { (5e-5, 5e-4, 2e-3) } else { (1e-4, 2e-3, 5e-2) };
            let tag = format!("b={b} n={n} h={h_geo} p={heads} {w1_dt:?}/{b1_dt:?}/{w2_dt:?}/{u_dt:?}");
            assert_slice_close(&f32s(&yg), &yr, ft, ft, &format!("{tag} fwd"));
            if grad_boxes {
                assert_slice_close(
                    &f32s(gg.get(&bg).unwrap()),
                    gr[0].as_ref().unwrap(),
                    dbt,
                    dbt,
                    &format!("{tag} d_boxes"),
                );
            }
            assert_slice_close(
                &f32s(gg.get(&w1g).unwrap()),
                gr[1].as_ref().unwrap(),
                dpt,
                dpt,
                &format!("{tag} d_w1"),
            );
            assert_slice_close(
                &f32s(gg.get(&b1g).unwrap()),
                gr[2].as_ref().unwrap(),
                dpt,
                dpt,
                &format!("{tag} d_b1"),
            );
            assert_slice_close(
                &f32s(gg.get(&w2g).unwrap()),
                gr[3].as_ref().unwrap(),
                dpt,
                dpt,
                &format!("{tag} d_w2"),
            );
        }
    }

    // 2. Non-contiguous / offset-narrow inputs and transposed upstream grad.
    {
        let (b, n, h_geo, heads) = (2usize, 13usize, 16usize, 4usize);
        let boxes_c = make_boxes_with_edges(b, n, &mut rng);
        let w1_c = Tensor::rand_uniform([h_geo, 5], -0.4, 0.4, &mut rng);
        let b1_c = Tensor::rand_uniform([h_geo], -0.25, 0.25, &mut rng);
        let w2_c = Tensor::rand_uniform([heads, h_geo], -0.4, 0.4, &mut rng);
        let u_c = Tensor::rand_uniform([b, heads, n, n], -0.2, 0.2, &mut rng);

        let (br, w1r, b1r, w2r) = (
            boxes_c.detach().requires_grad_(),
            w1_c.detach().requires_grad_(),
            b1_c.detach().requires_grad_(),
            w2_c.detach().requires_grad_(),
        );
        let yr = unfused_sparse_geo_bias_ref(&br, &w1r, &b1r, &w2r, 65_520);
        let gr = yr.backward_with(&u_c).unwrap();

        let b_pad = Tensor::cat(&[&Tensor::zeros([1, n, 4]), &boxes_c], 0).unwrap();
        let b_src = leaf(&b_pad.transpose(1, 2).unwrap().contiguous().unwrap(), dev, DType::F32);
        let w1_src = leaf(&Tensor::cat(&[&Tensor::zeros([2, 5]), &w1_c], 0).unwrap(), dev, DType::F32);
        let b1_src = leaf(&Tensor::cat(&[&Tensor::zeros([3]), &b1_c], 0).unwrap(), dev, DType::F32);
        let w2_src = leaf(&w2_c.t().unwrap().contiguous().unwrap(), dev, DType::F32);

        let y_nc = try_sparse_geo_bias(
            &b_src.transpose(1, 2).unwrap().narrow(0, 1, b).unwrap(),
            &w1_src.narrow(0, 2, h_geo).unwrap(),
            &b1_src.narrow(0, 3, h_geo).unwrap(),
            &w2_src.t().unwrap(),
        )
        .unwrap()
        .unwrap();
        let up_t = to_dev(&u_c.transpose(2, 3).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(2, 3)
            .unwrap();
        let g_nc = y_nc.backward_with(&up_t).unwrap();

        assert_slice_close(&f32s(&y_nc), &f32s(&yr), 5e-5, 5e-5, "nc fwd");
        assert_slice_close(
            &f32s(&g_nc.get(&b_src).unwrap().transpose(1, 2).unwrap().narrow(0, 1, b).unwrap()),
            &f32s(gr.get(&br).unwrap()),
            5e-4,
            5e-4,
            "nc d_boxes",
        );
        assert_slice_close(
            &f32s(&g_nc.get(&w1_src).unwrap().narrow(0, 2, h_geo).unwrap()),
            &f32s(gr.get(&w1r).unwrap()),
            1e-3,
            1e-3,
            "nc d_w1",
        );
        assert_slice_close(
            &f32s(&g_nc.get(&b1_src).unwrap().narrow(0, 3, h_geo).unwrap()),
            &f32s(gr.get(&b1r).unwrap()),
            1e-3,
            1e-3,
            "nc d_b1",
        );
        assert_slice_close(
            &f32s(&g_nc.get(&w2_src).unwrap().t().unwrap()),
            &f32s(gr.get(&w2r).unwrap()),
            1e-3,
            1e-3,
            "nc d_w2",
        );
    }

    // 3. CPU & out-of-bounds shapes return Ok(None); `!shader_f16` promotes F16 weights & grad on-device.
    let bx_c = make_boxes_with_edges(2, 8, &mut rng).requires_grad_();
    let w1_c = Tensor::rand_uniform([16, 5], -0.4, 0.4, &mut rng).requires_grad_();
    let b1_c = Tensor::rand_uniform([16], -0.2, 0.2, &mut rng).requires_grad_();
    let w2_c = Tensor::rand_uniform([4, 16], -0.4, 0.4, &mut rng).requires_grad_();
    assert!(try_sparse_geo_bias(&bx_c, &w1_c, &b1_c, &w2_c).unwrap().is_none());
    let bx_g = to_dev(&bx_c, dev, DType::F32);
    assert!(
        try_sparse_geo_bias(
            &bx_g,
            &zeros_on([33, 5], DType::F32, dev),
            &zeros_on([33], DType::F32, dev),
            &zeros_on([4, 33], DType::F32, dev),
        )
        .unwrap()
        .is_none()
    );
    assert!(
        try_sparse_geo_bias(
            &bx_g,
            &zeros_on([16, 5], DType::F32, dev),
            &zeros_on([16], DType::F32, dev),
            &zeros_on([33, 16], DType::F32, dev),
        )
        .unwrap()
        .is_none()
    );
    assert!(
        try_sparse_geo_bias(
            &bx_g,
            &zeros_on([0, 5], DType::F32, dev),
            &zeros_on([0], DType::F32, dev),
            &zeros_on([4, 0], DType::F32, dev),
        )
        .unwrap()
        .is_none()
    );

    if let Some((nf_dev, nf_ctx)) = private_no_f16_dev() {
        assert!(!nf_ctx.caps().shader_f16);
        let u_c = Tensor::rand_uniform([2, 4, 8, 8], -0.25, 0.25, &mut rng);
        let (br, w1r, b1r, w2r) = (
            bx_c.detach().requires_grad_(),
            rounded(&w1_c, DType::F16).detach().requires_grad_(),
            rounded(&b1_c, DType::F16).detach().requires_grad_(),
            rounded(&w2_c, DType::F16).detach().requires_grad_(),
        );
        let yr = unfused_sparse_geo_bias_ref(&br, &w1r, &b1r, &w2r, 65_520);
        let gr = yr.backward_with(&rounded(&u_c, DType::F16)).unwrap();

        let (bg, w1g, b1g, w2g) = (
            leaf(&bx_c, nf_dev, DType::F32),
            leaf(&w1_c, nf_dev, DType::F16),
            leaf(&b1_c, nf_dev, DType::F16),
            leaf(&w2_c, nf_dev, DType::F16),
        );
        let yg = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap();
        assert_eq!(yg.dtype(), DType::F32);
        let gg = yg.backward_with(&to_dev(&u_c, nf_dev, DType::F16)).unwrap();
        assert_eq!(
            (
                gg.get(&bg).unwrap().dtype(),
                gg.get(&w1g).unwrap().dtype(),
                gg.get(&b1g).unwrap().dtype(),
                gg.get(&w2g).unwrap().dtype(),
            ),
            (DType::F32, DType::F16, DType::F16, DType::F16)
        );
        assert_slice_close(&f32s(&yg), &f32s(&yr), 1e-4, 1e-4, "nof16 fwd");
        assert_slice_close(&f32s(gg.get(&bg).unwrap()), &f32s(gr.get(&br).unwrap()), 1e-3, 1e-3, "nof16 db");
        assert_slice_close(
            &f32s(gg.get(&w1g).unwrap()),
            &f32s(gr.get(&w1r).unwrap()),
            5e-2,
            5e-2,
            "nof16 w1",
        );
        assert_slice_close(
            &f32s(gg.get(&b1g).unwrap()),
            &f32s(gr.get(&b1r).unwrap()),
            5e-2,
            5e-2,
            "nof16 b1",
        );
        assert_slice_close(
            &f32s(gg.get(&w2g).unwrap()),
            &f32s(gr.get(&w2r).unwrap()),
            5e-2,
            5e-2,
            "nof16 w2",
        );
        assert_registered(&nf_ctx, "sparse_geo_bias no_f16");
    }
    assert_registered(&ctx, "sparse_geo_bias parity");
}

#[test]
fn sparse_geo_bias_fd_edges_gradscaler_poison_partial_grads_and_determinism() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(7220);

    // 1. GPU finite-difference gradient check on boxes, w1, b1, w2 (smooth distinct non-tied boxes).
    {
        let (b, n, h_geo, heads) = (2usize, 6usize, 8usize, 3usize);
        let mut bv = Vec::with_capacity(b * n * 4);
        for k in 0..b * n {
            // Stagger coordinates so no two boxes share an exact edge (smooth max/min/relu/clamp).
            let off = (k as f32) * 3.7;
            let x1 = 10.0 + off + rng.uniform(0.3, 1.7);
            let y1 = 12.0 + off * 0.9 + rng.uniform(0.3, 1.7);
            let bw = 20.0 + rng.uniform(4.0, 25.0);
            let bh = 18.0 + rng.uniform(4.0, 25.0);
            bv.extend_from_slice(&[x1, y1, x1 + bw, y1 + bh]);
        }
        let boxes_g = leaf_vec(bv, [b, n, 4], dev, DType::F32);
        let w1_g = dev_unif([h_geo, 5], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_();
        let b1_g = dev_unif([h_geo], -0.25, 0.25, dev, DType::F32, &mut rng).requires_grad_();
        let w2_g = dev_unif([heads, h_geo], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_();
        let wt = dev_unif([b, heads, n, n], -0.5, 0.5, dev, DType::F32, &mut rng);
        gpu_finite_diff_sampled(
            &[boxes_g, w1_g, b1_g, w2_g],
            |xs| try_sparse_geo_bias(&xs[0], &xs[1], &xs[2], &xs[3]).unwrap().unwrap().mul(&wt).unwrap(),
            Some(24),
            1e-2,
            "sparse_geo_bias fd",
        );
    }

    // 2. Partial requires_grad subsets, GradScaler, DeviceMismatch, ModifiedInPlace, NaN, zero-dim, overflow.
    {
        let (b, n, h_geo, heads) = (2usize, 11usize, 16usize, 4usize);
        let boxes_c = make_boxes_with_edges(b, n, &mut rng);
        let w1_c = Tensor::rand_uniform([h_geo, 5], -0.4, 0.4, &mut rng);
        let b1_c = Tensor::rand_uniform([h_geo], -0.2, 0.2, &mut rng);
        let w2_c = Tensor::rand_uniform([heads, h_geo], -0.4, 0.4, &mut rng);
        let u_c = Tensor::rand_uniform([b, heads, n, n], -0.2, 0.2, &mut rng);

        let (br, w1r, b1r, w2r) = (
            boxes_c.detach().requires_grad_(),
            w1_c.detach().requires_grad_(),
            b1_c.detach().requires_grad_(),
            w2_c.detach().requires_grad_(),
        );
        let gr = unfused_sparse_geo_bias_ref(&br, &w1r, &b1r, &w2r, 65_520).backward_with(&u_c).unwrap();
        let ug = to_dev(&u_c, dev, DType::F32);

        for &(rb, rw1, rb1, rw2) in &[
            (true, false, false, false),
            (false, true, true, true),   // CDN pattern
            (false, true, false, false), // w1-only (2 omitted outputs -> distinct scratch buffers)
            (false, false, true, false), // b1-only (2 omitted outputs -> distinct scratch buffers)
            (false, false, false, true), // w2-only (2 omitted outputs -> distinct scratch buffers)
            (false, true, true, false),
            (false, true, false, true),
            (false, false, true, true),
            (true, false, false, true), // boxes + w2-only
            (true, true, false, true),
            (false, false, false, false),
        ] {
            let mk = |t: &Tensor, req: bool| {
                if req { leaf(t, dev, DType::F32) } else { to_dev(t, dev, DType::F32).detach() }
            };
            let (bg, w1g, b1g, w2g) = (mk(&boxes_c, rb), mk(&w1_c, rw1), mk(&b1_c, rb1), mk(&w2_c, rw2));
            let y = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap();
            if !(rb || rw1 || rb1 || rw2) {
                assert!(!y.requires_grad());
                continue;
            }
            let gs = y.backward_with(&ug).unwrap();
            assert_eq!(
                (
                    gs.get(&bg).is_some(),
                    gs.get(&w1g).is_some(),
                    gs.get(&b1g).is_some(),
                    gs.get(&w2g).is_some()
                ),
                (rb, rw1, rb1, rw2)
            );
            if rb {
                assert_slice_close(
                    &f32s(gs.get(&bg).unwrap()),
                    &f32s(gr.get(&br).unwrap()),
                    5e-4,
                    5e-4,
                    "p db",
                );
            }
            if rw1 {
                assert_slice_close(
                    &f32s(gs.get(&w1g).unwrap()),
                    &f32s(gr.get(&w1r).unwrap()),
                    1e-3,
                    1e-3,
                    "p w1",
                );
            }
            if rb1 {
                assert_slice_close(
                    &f32s(gs.get(&b1g).unwrap()),
                    &f32s(gr.get(&b1r).unwrap()),
                    1e-3,
                    1e-3,
                    "p b1",
                );
            }
            if rw2 {
                assert_slice_close(
                    &f32s(gs.get(&w2g).unwrap()),
                    &f32s(gr.get(&w2r).unwrap()),
                    1e-3,
                    1e-3,
                    "p w2",
                );
            }
        }

        // GradScaler parity (65536x F32 upstream scaling unscales cleanly).
        {
            let scale = 65536.0f32;
            let (bg, w1g, b1g, w2g) = (
                leaf(&boxes_c, dev, DType::F32),
                leaf(&w1_c, dev, DType::F32),
                leaf(&b1_c, dev, DType::F32),
                leaf(&w2_c, dev, DType::F32),
            );
            let y = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap();
            let gs = y.backward_with(&ug.mul_scalar(scale).unwrap()).unwrap();
            for (tag, g, r) in [
                ("gs db", gs.get(&bg).unwrap(), gr.get(&br).unwrap()),
                ("gs w1", gs.get(&w1g).unwrap(), gr.get(&w1r).unwrap()),
                ("gs b1", gs.get(&b1g).unwrap(), gr.get(&b1r).unwrap()),
                ("gs w2", gs.get(&w2g).unwrap(), gr.get(&w2r).unwrap()),
            ] {
                let unscaled = g.mul_scalar(1.0 / scale).unwrap();
                assert_slice_close(&f32s(&unscaled), &f32s(r), 1e-3, 1e-3, tag);
            }
        }

        // DeviceMismatch checks.
        let (bg, w1g, b1g, w2g) = (
            leaf(&boxes_c, dev, DType::F32),
            leaf(&w1_c, dev, DType::F32),
            leaf(&b1_c, dev, DType::F32),
            leaf(&w2_c, dev, DType::F32),
        );
        assert!(matches!(try_sparse_geo_bias(&bg, &w1_c, &b1g, &w2g), Err(CoreError::DeviceMismatch { .. })));
        assert!(matches!(try_sparse_geo_bias(&bg, &w1g, &b1_c, &w2g), Err(CoreError::DeviceMismatch { .. })));
        assert!(matches!(try_sparse_geo_bias(&bg, &w1g, &b1g, &w2_c), Err(CoreError::DeviceMismatch { .. })));

        // ModifiedInPlace on boxes (including narrow view!), w1, b1, w2.
        let bx_big = leaf(&Tensor::cat(&[&Tensor::zeros([1, n, 4]), &boxes_c], 0).unwrap(), dev, DType::F32);
        let bx_n = bx_big.narrow(0, 1, b).unwrap();
        let loss_b = try_sparse_geo_bias(&bx_n, &w1g, &b1g, &w2g).unwrap().unwrap().sum_all().unwrap();
        assert_modified_in_place(&bx_big, &loss_b);
        let loss_w1 = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap().sum_all().unwrap();
        assert_modified_in_place(&w1g, &loss_w1);
        let loss_b1 = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap().sum_all().unwrap();
        assert_modified_in_place(&b1g, &loss_b1);
        let loss_w2 = try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap().sum_all().unwrap();
        assert_modified_in_place(&w2g, &loss_w2);

        // NaN upstream grad propagation parity.
        {
            let b_n = make_boxes_with_edges(1, 4, &mut rng);
            let mut u_v = vec![0.25f32; 4 * 4 * 4];
            u_v[5] = f32::NAN;
            let u_n = Tensor::from_vec(u_v, [1, 4, 4, 4]).unwrap();
            let (bn_r, w1n_r, b1n_r, w2n_r) = (
                b_n.detach().requires_grad_(),
                w1_c.detach().requires_grad_(),
                b1_c.detach().requires_grad_(),
                w2_c.detach().requires_grad_(),
            );
            let yn_r = unfused_sparse_geo_bias_ref(&bn_r, &w1n_r, &b1n_r, &w2n_r, 65_520);
            let gn_r = yn_r.backward_with(&u_n).unwrap();
            let (bn_g, w1n_g, b1n_g, w2n_g) = (
                leaf(&b_n, dev, DType::F32),
                leaf(&w1_c, dev, DType::F32),
                leaf(&b1_c, dev, DType::F32),
                leaf(&w2_c, dev, DType::F32),
            );
            let yn_g = try_sparse_geo_bias(&bn_g, &w1n_g, &b1n_g, &w2n_g).unwrap().unwrap();
            let gn_g = yn_g.backward_with(&gpu_vec(f32s(&u_n), [1, 4, 4, 4], dev, DType::F32)).unwrap();
            assert_nan_pattern_matches(&yn_g, &yn_r, 5e-5, 5e-5, "nan fwd");
            check_nan_grads(
                &gn_g,
                &gn_r,
                &[(&bn_g, &bn_r), (&w1n_g, &w1n_r), (&b1n_g, &b1n_r), (&w2n_g, &w2n_r)],
                1e-3,
                "nan bwd",
            );
        }

        // Zero-dim shapes under PoisonGuard: B=0 and N=0 cleanly zero all parameter grads.
        for &(zb, zn) in &[(0usize, 8usize), (2, 0)] {
            let zbx = zeros_on([zb, zn, 4], DType::F32, dev).requires_grad_();
            let (zw1, zb1, zw2) =
                (leaf(&w1_c, dev, DType::F32), leaf(&b1_c, dev, DType::F32), leaf(&w2_c, dev, DType::F32));
            let zy = try_sparse_geo_bias(&zbx, &zw1, &zb1, &zw2).unwrap().unwrap();
            assert_eq!(zy.dims(), &[zb, heads, zn, zn]);
            let zg = zy.backward_with(&zeros_on([zb, heads, zn, zn], DType::F32, dev)).unwrap();
            assert_eq!(f32s(zg.get(&zw1).unwrap()), vec![0.0; h_geo * 5]);
            assert_eq!(f32s(zg.get(&zb1).unwrap()), vec![0.0; h_geo]);
            assert_eq!(f32s(zg.get(&zw2).unwrap()), vec![0.0; heads * h_geo]);
        }

        // Zero-dim overflow guard + storage preflight cap fallback (PART exceeds cap).
        let ovf = Tensor::zeros_with([0, 1, 4], DType::F32, dev)
            .unwrap()
            .broadcast_to([0, usize::MAX / 2, 4])
            .unwrap();
        assert!(try_sparse_geo_bias(&ovf, &w1g, &b1g, &w2g).unwrap().is_none());
        {
            // H=16, P=4 -> total_params=160 -> PART for S=1 is 640 B > 512 B, while B=1, N=2 inputs/out <= 64 B.
            let _cap = PreflightCapGuard::set(512);
            let bx_s = dev_unif([1, 2, 4], 0.0, 100.0, dev, DType::F32, &mut rng).requires_grad_();
            let w1_s = dev_unif([16, 5], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_();
            let b1_s = dev_unif([16], -0.2, 0.2, dev, DType::F32, &mut rng).requires_grad_();
            let w2_s = dev_unif([4, 16], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_();
            assert!(try_sparse_geo_bias(&bx_s, &w1_s, &b1_s, &w2_s).unwrap().is_none());
            assert!(with_no_grad(|| try_sparse_geo_bias(&bx_s, &w1_s, &b1_s, &w2_s).unwrap()).is_some());
        }
    }

    // 3. 16-replay bitwise determinism across P_MODE=1/H<=16 and P_MODE=2/H>16.
    for &(b, n, h_geo, heads) in &[(4usize, 64usize, 16usize, 6usize), (2, 37, 24, 12)] {
        let bx_c = make_boxes_with_edges(b, n, &mut rng);
        let w1_c = Tensor::rand_uniform([h_geo, 5], -0.4, 0.4, &mut rng);
        let b1_c = Tensor::rand_uniform([h_geo], -0.2, 0.2, &mut rng);
        let w2_c = Tensor::rand_uniform([heads, h_geo], -0.4, 0.4, &mut rng);
        let u_g = dev_unif([b, heads, n, n], -0.2, 0.2, dev, DType::F32, &mut rng);
        let mut hashes = HashSet::new();
        for _ in 0..16 {
            let (bg, w1g, b1g, w2g) = (
                leaf(&bx_c, dev, DType::F32),
                leaf(&w1_c, dev, DType::F32),
                leaf(&b1_c, dev, DType::F32),
                leaf(&w2_c, dev, DType::F32),
            );
            let gs =
                try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap().backward_with(&u_g).unwrap();
            let mut bits = f32_bits(gs.get(&bg).unwrap());
            bits.extend(f32_bits(gs.get(&w1g).unwrap()));
            bits.extend(f32_bits(gs.get(&b1g).unwrap()));
            bits.extend(f32_bits(gs.get(&w2g).unwrap()));
            hashes.insert(bits);
        }
        assert_eq!(hashes.len(), 1, "expected 1/16 bit-exact replay for b={b} n={n} h={h_geo} p={heads}");
    }

    // 4. Dispatch collapse, ForwardPlans replay, and tape VRAM savings (without poison_uninit noise).
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    {
        let (b, n, h_geo, heads) = (4usize, 64usize, 16usize, 4usize);
        let bg = dev_unif([b, n, 4], 0.0, 400.0, dev, DType::F32, &mut rng).requires_grad_();
        let w1g = dev_unif([h_geo, 5], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_();
        let b1g = dev_unif([h_geo], -0.2, 0.2, dev, DType::F32, &mut rng).requires_grad_();
        let w2g = dev_unif([heads, h_geo], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_();
        let ug = full_on([b, heads, n, n], 0.1, DType::F32, dev);

        // Full (boxes + params) -> 1 fwd, 3 bwd dispatches.
        let y = assert_ops(&ctx, &["sparse_geo_bias_fwd"], "sgb fwd", || {
            try_sparse_geo_bias(&bg, &w1g, &b1g, &w2g).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &[
                "sparse_geo_bias_bwd_boxes",
                "sparse_geo_bias_bwd_params_part",
                "sparse_geo_bias_bwd_params_reduce",
            ],
            "sgb bwd all",
            || y.backward_with(&ug).unwrap(),
        );

        // CDN-style (frozen boxes, params only) -> 1 fwd, 2 bwd dispatches (skips bwd_boxes).
        let y_cdn = assert_ops(&ctx, &["sparse_geo_bias_fwd"], "sgb cdn fwd", || {
            try_sparse_geo_bias(&bg.detach(), &w1g, &b1g, &w2g).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &["sparse_geo_bias_bwd_params_part", "sparse_geo_bias_bwd_params_reduce"],
            "sgb cdn bwd",
            || y_cdn.backward_with(&ug).unwrap(),
        );

        // Boxes-only (frozen params) -> 1 fwd, 1 bwd dispatch.
        let y_b = assert_ops(&ctx, &["sparse_geo_bias_fwd"], "sgb boxes fwd", || {
            try_sparse_geo_bias(&bg, &w1g.detach(), &b1g.detach(), &w2g.detach()).unwrap().unwrap()
        });
        assert_ops(&ctx, &["sparse_geo_bias_bwd_boxes"], "sgb boxes bwd", || y_b.backward_with(&ug).unwrap());

        // ForwardPlans replay under no_grad (exact 1 dispatch).
        let (bd, w1d, b1d, w2d) = (bg.detach(), w1g.detach(), b1g.detach(), w2g.detach());
        let want = with_no_grad(|| try_sparse_geo_bias(&bd, &w1d, &b1d, &w2d).unwrap().unwrap());
        check_replay(&ctx, 1, &[&want], |plans| {
            plans.run(&[72], &bd, &|f| [&w1d, &b1d, &w2d].into_iter().for_each(f), |inp| {
                Ok(vec![try_sparse_geo_bias(inp, &w1d, &b1d, &w2d)?.unwrap()])
            })
        });

        // Tape VRAM savings & dispatch collapse vs unfused at B=4, N=300, H=16, P=4.
        let bx_big = make_boxes_with_edges(4, 300, &mut rng).to_device(dev).unwrap().requires_grad_();
        let (_, unf_ops) =
            super::trace_ops(&ctx, || unfused_sparse_geo_bias_ref(&bx_big, &w1g, &b1g, &w2g, 65_520));
        assert!(unf_ops.len() >= 40, "expected >= 40 unfused fwd dispatches, got {}", unf_ops.len());
        let unfused_vram =
            measure_vram_delta(&ctx, || unfused_sparse_geo_bias_ref(&bx_big, &w1g, &b1g, &w2g, 65_520));
        let fused_vram =
            measure_vram_delta(&ctx, || try_sparse_geo_bias(&bx_big, &w1g, &b1g, &w2g).unwrap().unwrap());
        assert!(
            fused_vram * 4 < unfused_vram,
            "expected >4x tape VRAM savings: unfused={unfused_vram}B vs fused={fused_vram}B"
        );
    }
    assert_registered(&ctx, "sparse_geo_bias edges");
}

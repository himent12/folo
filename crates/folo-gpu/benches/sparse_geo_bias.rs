//! Paired A/B warm timing, dispatch count, and tape/peak VRAM benchmark for the fused
//! differentiable WGSL pairwise geometric relation bias (`folo_gpu::try_sparse_geo_bias`) against
//! the unfused `pairwise_box_relations` + chunked `project_geo_bias_with_chunk` (`GEO_MLP_MAX_ROWS = 65_520`)
//! composite across `B=1, N=300`, `B=16, N=300`, `B=24, N=300`, and CDN `B=24*5, N=20` workloads.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::try_sparse_geo_bias;

const GEO_MLP_MAX_ROWS: usize = 65_520;

struct GeoBench {
    boxes: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    grad_out: Tensor,
    boxes_grad: bool,
}

impl GeoBench {
    fn new(
        dev: Device,
        [b, n, h_geo, heads]: [usize; 4],
        weight_dt: DType,
        boxes_grad: bool,
        rng: &mut Rng,
    ) -> Self {
        let mut bv = Vec::with_capacity(b * n * 4);
        for _ in 0..b * n {
            let cx = rng.uniform(0.0, 640.0);
            let cy = rng.uniform(0.0, 640.0);
            let bw = rng.uniform(8.0, 224.0);
            let bh = rng.uniform(8.0, 224.0);
            bv.extend_from_slice(&[
                (cx - 0.5 * bw).clamp(0.0, 640.0),
                (cy - 0.5 * bh).clamp(0.0, 640.0),
                (cx + 0.5 * bw).clamp(0.0, 640.0),
                (cy + 0.5 * bh).clamp(0.0, 640.0),
            ]);
        }
        let mut boxes = Tensor::from_vec(bv, [b, n, 4]).unwrap().to_device(dev).unwrap().detach();
        if boxes_grad {
            boxes = boxes.requires_grad_();
        }
        let w1 = common::dev_leaf(dev, &[h_geo, 5], 0.0, 0.25, weight_dt, rng);
        let b1 = common::dev_leaf(dev, &[h_geo], 0.0, 0.1, weight_dt, rng);
        let w2 = common::dev_leaf(dev, &[heads, h_geo], 0.0, 0.25, weight_dt, rng);
        let u_std = 0.25 / ((b * n) as f32).sqrt();
        let grad_out = common::dev_randn(dev, &[b, heads, n, n], 0.0, u_std, DType::F32, rng).detach();
        Self { boxes, w1, b1, w2, grad_out, boxes_grad }
    }

    fn forward_unfused(&self) -> Tensor {
        let (b, n, _) = self.boxes.dims3().unwrap();
        let (heads, _) = self.w2.dims2().unwrap();
        let [x1, y1, x2, y2] =
            [0, 1, 2, 3].map(|i| self.boxes.narrow(2, i, 1).unwrap().reshape([b, n]).unwrap());
        let (cx, cy) =
            (x1.add(&x2).unwrap().mul_scalar(0.5).unwrap(), y1.add(&y2).unwrap().mul_scalar(0.5).unwrap());
        let (bw, bh) = (
            x2.sub(&x1).unwrap().maximum_scalar(1e-3).unwrap(),
            y2.sub(&y1).unwrap().maximum_scalar(1e-3).unwrap(),
        );
        let pair_abs = |c: &Tensor| {
            let d = c.unsqueeze(2).unwrap().sub(&c.unsqueeze(1).unwrap()).unwrap().square().unwrap();
            d.add_scalar(1e-6).unwrap().sqrt().unwrap()
        };
        let (bw_i, bh_i) = (bw.unsqueeze(2).unwrap(), bh.unsqueeze(2).unwrap());
        let g0 = pair_abs(&cx).div(&bw_i).unwrap().add_scalar(1e-3).unwrap().log().unwrap();
        let g1 = pair_abs(&cy).div(&bh_i).unwrap().add_scalar(1e-3).unwrap().log().unwrap();
        let g2 = bw.unsqueeze(1).unwrap().div(&bw_i).unwrap().clamp(1e-4, 1e4).unwrap().log().unwrap();
        let g3 = bh.unsqueeze(1).unwrap().div(&bh_i).unwrap().clamp(1e-4, 1e4).unwrap().log().unwrap();

        let ix1 = x1.unsqueeze(2).unwrap().maximum(&x1.unsqueeze(1).unwrap()).unwrap();
        let iy1 = y1.unsqueeze(2).unwrap().maximum(&y1.unsqueeze(1).unwrap()).unwrap();
        let ix2 = x2.unsqueeze(2).unwrap().minimum(&x2.unsqueeze(1).unwrap()).unwrap();
        let iy2 = y2.unsqueeze(2).unwrap().minimum(&y2.unsqueeze(1).unwrap()).unwrap();
        let inter =
            ix2.sub(&ix1).unwrap().relu().unwrap().mul(&iy2.sub(&iy1).unwrap().relu().unwrap()).unwrap();
        let area = bw.mul(&bh).unwrap();
        let union = area.unsqueeze(2).unwrap().add(&area.unsqueeze(1).unwrap()).unwrap();
        let union = union.sub(&inter).unwrap().maximum_scalar(1e-6).unwrap();
        let geo_rel = Tensor::stack(&[&g0, &g1, &g2, &g3, &inter.div(&union).unwrap()], 3).unwrap();

        let (w1_t, b1_f, w2_t) = (
            common::to_f32(&self.w1).t().unwrap(),
            common::to_f32(&self.b1),
            common::to_f32(&self.w2).t().unwrap(),
        );
        let mlp =
            |x: &Tensor| x.matmul(&w1_t).unwrap().add(&b1_f).unwrap().silu().unwrap().matmul(&w2_t).unwrap();
        let total_rows = b * n * n;
        let geo_flat = geo_rel.reshape([total_rows, 5]).unwrap();
        let out_flat = if total_rows <= GEO_MLP_MAX_ROWS {
            mlp(&geo_flat)
        } else {
            let parts: Vec<_> = (0..total_rows)
                .step_by(GEO_MLP_MAX_ROWS)
                .map(|s| {
                    mlp(&geo_flat
                        .narrow(0, s, GEO_MLP_MAX_ROWS.min(total_rows - s))
                        .unwrap()
                        .contiguous()
                        .unwrap())
                })
                .collect();
            Tensor::cat(&parts, 0).unwrap()
        };
        out_flat.reshape([b, n, n, heads]).unwrap().transpose(2, 3).unwrap().transpose(1, 2).unwrap()
    }

    fn forward(&self, fused: bool) -> Tensor {
        if fused {
            try_sparse_geo_bias(&self.boxes, &self.w1, &self.b1, &self.w2).unwrap().unwrap()
        } else {
            self.forward_unfused()
        }
    }

    fn run_fwd(&self, fused: bool) {
        with_no_grad(|| {
            let y = self.forward(fused);
            drop(y);
        });
    }

    fn run_train(&self, fused: bool) {
        let y = self.forward(fused);
        let g = y.backward_with_consuming(&self.grad_out).unwrap();
        drop(g);
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("sparse_geo_bias", 6) else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut rng = Rng::seed(9941);

    println!(
        "\n=== SparseQueryRefiner Pairwise Geometric Relation Bias: Fused WGSL vs Unfused (GEO_MLP_MAX_ROWS=65520) ==="
    );
    common::print_ab_header(34, ("unf_ms", "fus_ms"), ("u", "f"));

    type BenchCase = (&'static str, usize, usize, usize, usize, bool, bool, DType);
    let mut cases: Vec<BenchCase> = vec![
        ("B=1   N=300 P=4 fwd      F32", 1, 300, 16, 4, false, false, DType::F32),
        ("B=1   N=300 P=4 fwd+bwd  F32", 1, 300, 16, 4, true, true, DType::F32),
        ("B=1   N=300 P=6 fwd      F32", 1, 300, 16, 6, false, false, DType::F32),
        ("B=1   N=300 P=6 fwd+bwd  F32", 1, 300, 16, 6, true, true, DType::F32),
        ("B=16  N=300 P=4 fwd      F32", 16, 300, 16, 4, false, false, DType::F32),
        ("B=16  N=300 P=4 fwd+bwd  F32", 16, 300, 16, 4, true, true, DType::F32),
        ("B=16  N=300 P=6 fwd+bwd  F32", 16, 300, 16, 6, true, true, DType::F32),
        ("B=24  N=300 P=4 fwd      F32", 24, 300, 16, 4, false, false, DType::F32),
        ("B=24  N=300 P=4 fwd+bwd  F32", 24, 300, 16, 4, true, true, DType::F32),
        ("B=24  N=300 P=6 fwd+bwd  F32", 24, 300, 16, 6, true, true, DType::F32),
        ("CDN B=120 N=20 P=4 fwd   F32", 120, 20, 16, 4, false, false, DType::F32),
        ("CDN B=120 N=20 P=4 bwd   F32", 120, 20, 16, 4, true, false, DType::F32),
        ("CDN B=120 N=20 P=6 bwd   F32", 120, 20, 16, 6, true, false, DType::F32),
    ];
    if has_f16 {
        cases.push(("B=1   N=300 P=4 fwd      F16", 1, 300, 16, 4, false, false, DType::F16));
        cases.push(("B=24  N=300 P=4 fwd+bwd  F16", 24, 300, 16, 4, true, true, DType::F16));
    }

    for &(label, b, n, h_geo, heads, train, boxes_grad, dt) in &cases {
        let bench = GeoBench::new(dev, [b, n, h_geo, heads], dt, boxes_grad, &mut rng);

        // Verify numerical parity before timing.
        let (o_u, o_f) = (bench.forward(false), bench.forward(true));
        let fwd_err = common::max_abs_err(&o_u, &o_f);
        assert!(fwd_err < 1e-4, "{label}: forward mismatch {fwd_err}");
        if train {
            let g_u = o_u.backward_with_consuming(&bench.grad_out).unwrap();
            let g_f = o_f.backward_with_consuming(&bench.grad_out).unwrap();
            let tol = if dt == DType::F16 { 5e-2 } else { 5e-3 };
            if bench.boxes_grad {
                let err = common::max_abs_err(g_u.get(&bench.boxes).unwrap(), g_f.get(&bench.boxes).unwrap());
                assert!(err < tol, "{label}: d_boxes mismatch {err}");
            }
            for (name, p) in [("w1", &bench.w1), ("b1", &bench.b1), ("w2", &bench.w2)] {
                let err = common::max_abs_err(g_u.get(p).unwrap(), g_f.get(p).unwrap());
                assert!(err < tol, "{label}: d_{name} mismatch {err}");
            }
            drop((g_u, g_f));
        } else {
            drop((o_u, o_f));
        }
        ctx.release_memory().unwrap();

        let (u_m, f_m) = if train {
            common::measure_step_pair(
                &ctx,
                |f| vec![bench.forward(f)],
                |mut os| vec![os.pop().unwrap().backward_with_consuming(&bench.grad_out).unwrap()],
            )
        } else {
            common::trace_count_pair(&ctx, |f| bench.run_fwd(f))
        };
        let reps = if b * n * n <= 100_000 {
            20
        } else if b <= 16 {
            6
        } else {
            4
        };
        let run = |f| if train { bench.run_train(f) } else { bench.run_fwd(f) };
        let ms = common::time_pair::<7, 2>(&ctx, reps, 1e3, || run(false), || run(true));
        common::print_ab_row(34, label, ms, u_m, f_m);
        drop(bench);
        ctx.release_memory().unwrap();
    }
}

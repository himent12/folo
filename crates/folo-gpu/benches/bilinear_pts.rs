//! Paired A/B warm timing, dispatch count, and tape/peak VRAM benchmark for the fused
//! differentiable WGSL bilinear point sampler (`try_bilinear_pts_sample`) against the unfused
//! `sample_9pt_level` composite (with `try_gather_last_shared`) across `folo2-n` / `folo2-l`
//! 640p `P3+P4+P5` inference (`B=1, K=300`) and training (`B=16, K=300` matching + `K=100` CDN)
//! workloads.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::kernels::vision;
use folo_gpu::{GpuContext, try_bilinear_pts_sample, try_gather_last_shared};

struct LevelCase {
    stride: f32,
    feat: Tensor,
    grad_out: Tensor,
}

struct SamplerBench {
    k: usize,
    px: Tensor,
    py: Tensor,
    levels: Vec<LevelCase>,
}

impl SamplerBench {
    fn new(
        dev: Device,
        [b, d, k, img]: [usize; 4],
        feat_dt: DType,
        coords_grad: bool,
        rng: &mut Rng,
    ) -> Self {
        let m = k * 9;
        let mut px_v = Vec::with_capacity(b * m);
        let mut py_v = Vec::with_capacity(b * m);
        let img_f = img as f32;
        for _bi in 0..b {
            for _qi in 0..k {
                let cx = rng.uniform(0.0, img_f);
                let cy = rng.uniform(0.0, img_f);
                let bw = rng.uniform(8.0, img_f * 0.35);
                let bh = rng.uniform(8.0, img_f * 0.35);
                let x1 = (cx - 0.5 * bw).clamp(0.0, img_f);
                let x2 = (cx + 0.5 * bw).clamp(0.0, img_f);
                let y1 = (cy - 0.5 * bh).clamp(0.0, img_f);
                let y2 = (cy + 0.5 * bh).clamp(0.0, img_f);
                let xs = [x1, x2, x1, x2, cx, cx, x1, x2, cx];
                let ys = [y1, y1, y2, y2, y1, y2, cy, cy, cy];
                px_v.extend_from_slice(&xs);
                py_v.extend_from_slice(&ys);
            }
        }
        let mut px = Tensor::from_vec(px_v, [b, m]).unwrap().to_device(dev).unwrap().detach();
        let mut py = Tensor::from_vec(py_v, [b, m]).unwrap().to_device(dev).unwrap().detach();
        if coords_grad {
            px = px.requires_grad_();
            py = py.requires_grad_();
        }
        let levels = [8usize, 16, 32]
            .into_iter()
            .map(|st| {
                let s = img / st;
                LevelCase {
                    stride: st as f32,
                    feat: common::dev_leaf(dev, &[b, d, s, s], 0.0, 0.5, feat_dt, rng),
                    grad_out: common::dev_randn(dev, &[b, k, 9 * d], 0.0, 0.5, DType::F32, rng).detach(),
                }
            })
            .collect();
        Self { k, px, py, levels }
    }

    fn sample_unfused(&self, lv: &LevelCase) -> Tensor {
        let (b, d, h, w) = lv.feat.dims4().unwrap();
        let m = self.k * 9;
        let feat_f32 = if lv.feat.dtype() == DType::F32 {
            lv.feat.clone()
        } else {
            lv.feat.to_dtype(DType::F32).unwrap()
        };
        let max_x = (w - 1) as f32;
        let max_y = (h - 1) as f32;
        let gx = self.px.div_scalar(lv.stride).unwrap().sub_scalar(0.5).unwrap().clamp(0.0, max_x).unwrap();
        let gy = self.py.div_scalar(lv.stride).unwrap().sub_scalar(0.5).unwrap().clamp(0.0, max_y).unwrap();
        let (x0_f, y0_f, idx_4) = with_no_grad(|| {
            let x0_f = gx.floor().unwrap();
            let y0_f = gy.floor().unwrap();
            let x1_f = x0_f.add_scalar(1.0).unwrap().clamp(0.0, max_x).unwrap();
            let y1_f = y0_f.add_scalar(1.0).unwrap().clamp(0.0, max_y).unwrap();
            let wf = w as f32;
            let y0_row = y0_f.mul_scalar(wf).unwrap();
            let y1_row = y1_f.mul_scalar(wf).unwrap();
            let i00 = y0_row.add(&x0_f).unwrap().to_dtype(DType::U32).unwrap();
            let i01 = y0_row.add(&x1_f).unwrap().to_dtype(DType::U32).unwrap();
            let i10 = y1_row.add(&x0_f).unwrap().to_dtype(DType::U32).unwrap();
            let i11 = y1_row.add(&x1_f).unwrap().to_dtype(DType::U32).unwrap();
            (x0_f, y0_f, Tensor::cat(&[&i00, &i01, &i10, &i11], 1).unwrap())
        });
        let wx1 = gx.sub(&x0_f).unwrap();
        let wy1 = gy.sub(&y0_f).unwrap();
        let wx0 = wx1.rsub_scalar(1.0).unwrap();
        let wy0 = wy1.rsub_scalar(1.0).unwrap();
        let weights = Tensor::stack(
            &[
                &wy0.mul(&wx0).unwrap(),
                &wy0.mul(&wx1).unwrap(),
                &wy1.mul(&wx0).unwrap(),
                &wy1.mul(&wx1).unwrap(),
            ],
            1,
        )
        .unwrap()
        .unsqueeze(1)
        .unwrap();
        let feat_3d = feat_f32.reshape([b, d, h * w]).unwrap();
        let gathered = if folo_core::is_grad_enabled()
            && let Some(g) = try_gather_last_shared(&feat_3d, &idx_4).unwrap()
        {
            g.reshape([b, d, 4, m]).unwrap()
        } else {
            let idx_exp =
                idx_4.unsqueeze(1).unwrap().broadcast_to([b, d, 4 * m]).unwrap().contiguous().unwrap();
            feat_3d.gather(2, &idx_exp).unwrap().reshape([b, d, 4, m]).unwrap()
        };
        let sampled = gathered.mul(&weights).unwrap().sum(2, false).unwrap();
        sampled
            .reshape([b, d, self.k, 9])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b, self.k, 9 * d])
            .unwrap()
    }

    fn forward(&self, fused: bool) -> Vec<Tensor> {
        self.levels
            .iter()
            .map(|lv| {
                if fused {
                    try_bilinear_pts_sample(&lv.feat, &self.px, &self.py, lv.stride, 9).unwrap().unwrap()
                } else {
                    self.sample_unfused(lv)
                }
            })
            .collect()
    }

    fn backward(&self, outs: Vec<Tensor>) -> Vec<folo_core::Grads> {
        outs.into_iter()
            .zip(&self.levels)
            .map(|(o, lv)| o.backward_with_consuming(&lv.grad_out).unwrap())
            .collect()
    }

    fn run_train(&self, fused: bool) {
        let outs = self.forward(fused);
        let grads = self.backward(outs);
        drop(grads);
    }

    fn run_infer(&self, fused: bool) {
        with_no_grad(|| {
            let outs = self.forward(fused);
            drop(outs);
        });
    }
}

fn bench_bucket_sweep(ctx: &GpuContext, dev: Device, rng: &mut Rng) {
    println!("\n=== bilinear_pts_bwd_feat Bucket Sweep (B=16, K=300, M=2700, 640p P3/P4/P5, median us) ===");
    println!("{:<22} {:>9} {:>9} {:>9} {:>9}", "case", "R=64", "R=128", "R=256", "R=2048");
    for &(label, b, c, side, stride) in &[
        ("folo2-l P3 80x80", 16usize, 48usize, 80usize, 8.0f32),
        ("folo2-l P4 40x40", 16, 48, 40, 16.0),
        ("folo2-l P5 20x20", 16, 48, 20, 32.0),
        ("folo2-n P3 80x80", 16, 16, 80, 8.0),
        ("folo2-n P4 40x40", 16, 16, 40, 16.0),
        ("folo2-n P5 20x20", 16, 16, 20, 32.0),
    ] {
        let k = 300usize;
        let m = k * 9;
        let px = Tensor::rand_uniform([b, m], 0.0, 640.0, rng).to_device(dev).unwrap();
        let py = Tensor::rand_uniform([b, m], 0.0, 640.0, rng).to_device(dev).unwrap();
        let go = common::dev_randn(dev, &[b, k, 9 * c], 0.0, 0.5, DType::F32, rng).detach();
        let px_b = folo_gpu::dense_buffer(&px).unwrap();
        let py_b = folo_gpu::dense_buffer(&py).unwrap();
        let go_b = folo_gpu::dense_buffer(&go).unwrap();
        let df_b = ctx.alloc((b * c * side * side * 4) as u64).unwrap();

        let mut times = [0.0f64; 4];
        for (slot, &r_cap) in times.iter_mut().zip(&[64usize, 128, 256, 2048]) {
            let run_once = || {
                vision::bilinear_pts_bwd_feat_with_buckets(
                    ctx,
                    &px_b,
                    &py_b,
                    &go_b,
                    df_b.raw(),
                    [b, c, side, side],
                    k,
                    9,
                    stride,
                    folo_gpu::DType::F32,
                    r_cap,
                )
                .unwrap();
            };
            for _ in 0..3 {
                run_once();
            }
            ctx.sync().unwrap();
            let mut samples = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = std::time::Instant::now();
                for _ in 0..8 {
                    run_once();
                }
                ctx.sync().unwrap();
                samples.push(t0.elapsed().as_secs_f64() * 1e6 / 8.0);
            }
            *slot = common::median(samples);
        }
        println!("{:<22} {:>9.1} {:>9.1} {:>9.1} {:>9.1}", label, times[0], times[1], times[2], times[3]);
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("bilinear_pts", 6) else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut rng = Rng::seed(9921);

    println!(
        "\n=== SparseQueryRefiner 3-Level 9-pt Bilinear Sampler: Fused WGSL vs Unfused (640p P3/P4/P5) ==="
    );
    println!(
        "{:<30} {:>8} {:>8} {:>8} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "case",
        "unf_ms",
        "fus_ms",
        "speedup",
        "u_disp",
        "f_disp",
        "u_tapeMB",
        "f_tapeMB",
        "u_peakMB",
        "f_peakMB"
    );

    let cases: &[(&str, usize, usize, usize, bool, bool, DType)] = &[
        ("folo2-l B=1 K=300 infer F32", 1, 48, 300, false, false, DType::F32),
        ("folo2-n B=1 K=300 infer F32", 1, 16, 300, false, false, DType::F32),
        ("folo2-l B=1 K=300 train F32", 1, 48, 300, true, true, DType::F32),
        ("folo2-n B=16 K=300 train F32", 16, 16, 300, true, true, DType::F32),
        ("folo2-l B=16 K=300 train F32", 16, 48, 300, true, true, DType::F32),
        ("folo2-l B=16 K=100 CDN F32", 16, 48, 100, true, false, DType::F32),
    ];
    let mut all_cases = cases.to_vec();
    if has_f16 {
        all_cases.push(("folo2-l B=1 K=300 infer F16", 1, 48, 300, false, false, DType::F16));
        all_cases.push(("folo2-l B=16 K=300 train F16", 16, 48, 300, true, true, DType::F16));
    }

    for &(label, b, d, k, train, coords_grad, dt) in &all_cases {
        let bench = SamplerBench::new(dev, [b, d, k, 640], dt, coords_grad, &mut rng);

        // Verify exact numerical parity before timing.
        let (o_u, o_f) = (bench.forward(false), bench.forward(true));
        for (a, bn) in o_u.iter().zip(&o_f) {
            assert!(common::max_abs_err(a, bn) < 1e-4, "{label}: forward mismatch");
        }
        if train {
            let (g_u, g_f) = (bench.backward(o_u), bench.backward(o_f));
            let tol = if dt == DType::F16 { 5e-2 } else { 5e-4 };
            for ((gu, gf), lv) in g_u.iter().zip(&g_f).zip(&bench.levels) {
                assert!(
                    common::max_abs_err(gu.get(&lv.feat).unwrap(), gf.get(&lv.feat).unwrap()) < tol,
                    "{label}: d_feat mismatch"
                );
                if coords_grad {
                    assert!(
                        common::max_abs_err(gu.get(&bench.px).unwrap(), gf.get(&bench.px).unwrap()) < tol,
                        "{label}: d_px mismatch"
                    );
                    assert!(
                        common::max_abs_err(gu.get(&bench.py).unwrap(), gf.get(&bench.py).unwrap()) < tol,
                        "{label}: d_py mismatch"
                    );
                }
            }
            drop((g_u, g_f));
        } else {
            drop((o_u, o_f));
        }
        ctx.release_memory().unwrap();

        let (u_tape, u_peak, u_disp, f_tape, f_peak, f_disp) = if train {
            let (ut, up, ud) = common::measure_step(&ctx, || bench.forward(false), |o| bench.backward(o));
            ctx.release_memory().unwrap();
            let (ft, fp, fd) = common::measure_step(&ctx, || bench.forward(true), |o| bench.backward(o));
            ctx.release_memory().unwrap();
            (ut, up, ud, ft, fp, fd)
        } else {
            let (_, ud) = common::trace_count(&ctx, || bench.run_infer(false));
            let (_, fd) = common::trace_count(&ctx, || bench.run_infer(true));
            (0.0, 0.0, ud as u64, 0.0, 0.0, fd as u64)
        };

        let reps = if b <= 4 { 20 } else { 8 };
        let (u_ms, f_ms) = if train {
            common::time_pair::<7, 2>(&ctx, reps, 1e3, || bench.run_train(false), || bench.run_train(true))
        } else {
            common::time_pair::<7, 2>(&ctx, reps, 1e3, || bench.run_infer(false), || bench.run_infer(true))
        };
        println!(
            "{:<30} {:>8.3} {:>8.3} {:>7.2}x {:>7} {:>7} {:>9.2} {:>9.2} {:>9.2} {:>9.2}",
            label,
            u_ms,
            f_ms,
            u_ms / f_ms,
            u_disp,
            f_disp,
            u_tape,
            f_tape,
            u_peak,
            f_peak
        );
        drop(bench);
        ctx.release_memory().unwrap();
    }

    bench_bucket_sweep(&ctx, dev, &mut rng);
}

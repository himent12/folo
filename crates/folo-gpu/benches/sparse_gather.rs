//! Paired A/B warm timing, dispatch count, and tape/peak live VRAM benchmark for opt-in compact
//! shared-index gather + deterministic two-pass bucketed bitmap backward (`try_gather_last_shared`)
//! against the expanded `[B, D, 36K]` `gather` + non-deterministic CAS `scatter_add` baseline on
//! `SparseQueryRefiner` 640p (`P3=80×80`, `P4=40×40`, `P5=20×20`) training shapes.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_gpu::kernels::strided;
use folo_gpu::{GpuContext, try_gather_last_shared};

struct LevelCase {
    hw: usize,
    base_feat: Tensor,
    idx: Tensor,
    weights: Tensor,
    grad_out: Tensor,
}

struct SamplerBench {
    b: usize,
    d: usize,
    k: usize,
    e: usize,
    levels: Vec<LevelCase>,
}

impl SamplerBench {
    fn new(dev: Device, b: usize, d: usize, k: usize, img: usize, rng: &mut Rng) -> Self {
        let m = k * 9;
        let e = 4 * m;
        let levels = [8usize, 16, 32]
            .into_iter()
            .map(|st| {
                let side = img / st;
                let hw = side * side;
                // Generate realistic colliding 9-point bilinear box-corner indices across boxes.
                let mut idx_v = Vec::with_capacity(b * e);
                for _bi in 0..b {
                    let mut x0s = Vec::with_capacity(m);
                    let mut y0s = Vec::with_capacity(m);
                    for _qi in 0..k {
                        let cx = rng.uniform(0.0, (side - 1) as f32);
                        let cy = rng.uniform(0.0, (side - 1) as f32);
                        let bw = rng.uniform(0.5, (side as f32 * 0.35).max(1.0));
                        let bh = rng.uniform(0.5, (side as f32 * 0.35).max(1.0));
                        let x1 = (cx - 0.5 * bw).clamp(0.0, (side - 1) as f32);
                        let x2 = (cx + 0.5 * bw).clamp(0.0, (side - 1) as f32);
                        let y1 = (cy - 0.5 * bh).clamp(0.0, (side - 1) as f32);
                        let y2 = (cy + 0.5 * bh).clamp(0.0, (side - 1) as f32);
                        let xs = [x1, x2, x1, x2, cx, cx, x1, x2, cx];
                        let ys = [y1, y1, y2, y2, y1, y2, cy, cy, cy];
                        for (&x, &y) in xs.iter().zip(&ys) {
                            x0s.push(x.floor() as usize);
                            y0s.push(y.floor() as usize);
                        }
                    }
                    let lim = side - 1;
                    for (&x0, &y0) in x0s.iter().zip(&y0s) {
                        idx_v.push((y0 * side + x0) as u32);
                    }
                    for (&x0, &y0) in x0s.iter().zip(&y0s) {
                        idx_v.push((y0 * side + (x0 + 1).min(lim)) as u32);
                    }
                    for (&x0, &y0) in x0s.iter().zip(&y0s) {
                        idx_v.push(((y0 + 1).min(lim) * side + x0) as u32);
                    }
                    for (&x0, &y0) in x0s.iter().zip(&y0s) {
                        idx_v.push(((y0 + 1).min(lim) * side + (x0 + 1).min(lim)) as u32);
                    }
                }
                let base_feat = common::dev_leaf(dev, &[b, d, hw], 0.0, 0.5, DType::F32, rng);
                let idx = Tensor::from_vec(idx_v, [b, e]).unwrap().to_device(dev).unwrap();
                let weights = Tensor::rand_uniform([b, 1, 4, m], 0.0, 1.0, rng)
                    .to_device(dev)
                    .unwrap()
                    .detach()
                    .requires_grad_();
                let grad_out = common::dev_randn(dev, &[b, k, 9 * d], 0.0, 0.5, DType::F32, rng).detach();
                LevelCase { hw, base_feat, idx, weights, grad_out }
            })
            .collect();
        Self { b, d, k, e, levels }
    }

    /// Mirrors `SparseQueryRefiner::refine` sampling scope: upstream projected feat is produced,
    /// gathered + weighted + summed + reshaped, then `feat_proj` is dropped (just like `drop((p3,p4,p5))`).
    fn forward(&self, compact: bool) -> Vec<Tensor> {
        let m = self.k * 9;
        self.levels
            .iter()
            .map(|lv| {
                // Simulate projected feature tensor that is dropped immediately after sampling.
                let feat_proj = lv.base_feat.add_scalar(0.0).unwrap();
                let gathered = if compact {
                    try_gather_last_shared(&feat_proj, &lv.idx)
                        .unwrap()
                        .unwrap()
                        .reshape([self.b, self.d, 4, m])
                        .unwrap()
                } else {
                    let idx_exp = lv
                        .idx
                        .unsqueeze(1)
                        .unwrap()
                        .broadcast_to([self.b, self.d, self.e])
                        .unwrap()
                        .contiguous()
                        .unwrap();
                    feat_proj.gather(2, &idx_exp).unwrap().reshape([self.b, self.d, 4, m]).unwrap()
                };
                drop(feat_proj);
                let sampled = gathered.mul(&lv.weights).unwrap().sum(2, false).unwrap();
                sampled
                    .reshape([self.b, self.d, self.k, 9])
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .reshape([self.b, self.k, 9 * self.d])
                    .unwrap()
            })
            .collect()
    }

    fn backward(&self, outs: Vec<Tensor>) -> Vec<folo_core::Grads> {
        outs.into_iter()
            .zip(&self.levels)
            .map(|(o, lv)| o.backward_with_consuming(&lv.grad_out).unwrap())
            .collect()
    }

    fn run(&self, compact: bool) {
        let outs = self.forward(compact);
        let grads = self.backward(outs);
        drop(grads);
    }
}

fn bench_bucket_sweep(ctx: &GpuContext, dev: Device, rng: &mut Rng) {
    println!("\n=== Backward Bucket Count Sweep (B=16, K=300, E=10800, 640p P3/P4/P5, median us) ===");
    println!("{:<22} {:>9} {:>9} {:>9} {:>9}", "case", "R=64", "R=128", "R=256", "R=512");
    for &(label, b, d, hw) in &[
        ("folo2-n P3 80x80", 16usize, 16usize, 6400usize),
        ("folo2-n P4 40x40", 16, 16, 1600),
        ("folo2-n P5 20x20", 16, 16, 400),
        ("folo2-l P3 80x80", 16, 48, 6400),
        ("folo2-l P4 40x40", 16, 48, 1600),
        ("folo2-l P5 20x20", 16, 48, 400),
        ("folo2-n P5 B=1", 1, 16, 400),
        ("folo2-n P3 B=1", 1, 16, 6400),
    ] {
        let e = 10_800usize;
        let idx_v: Vec<u32> = (0..b * e).map(|_| (rng.next_u64() as usize % hw) as u32).collect();
        let idx = Tensor::from_vec(idx_v, [b, e]).unwrap().to_device(dev).unwrap();
        let dg = common::dev_randn(dev, &[b, d, e], 0.0, 0.5, DType::F32, rng).detach();
        let idx_buf = folo_gpu::dense_buffer(&idx).unwrap();
        let dg_buf = folo_gpu::dense_buffer(&dg).unwrap();
        let dp_buf = ctx.alloc((b * d * hw * 4) as u64).unwrap();

        let mut times = [0.0f64; 4];
        for (slot, &r_cap) in times.iter_mut().zip(&[64usize, 128, 256, 512]) {
            let run_once = || {
                strided::gather_last_shared_backward_with_buckets(
                    ctx,
                    &dg_buf,
                    &idx_buf,
                    (b, d, hw, e),
                    dp_buf.raw(),
                    r_cap,
                )
                .unwrap();
            };
            // Warmup + median of 7 rounds of 8 reps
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
    let Some((dev, ctx)) = common::init_with_buffers("sparse_gather", 4) else { return };
    let mut rng = Rng::seed(9901);

    println!(
        "\n=== SparseQueryRefiner 3-Level 9-pt Bilinear Sampler (640p P3/P4/P5, Fwd+Bwd, alternating paired) ==="
    );
    println!(
        "{:<24} {:>8} {:>8} {:>8} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "case",
        "old_ms",
        "new_ms",
        "speedup",
        "o_disp",
        "n_disp",
        "o_tapeMB",
        "n_tapeMB",
        "o_peakMB",
        "n_peakMB"
    );

    let cases: &[(&str, usize, usize, usize, usize)] = &[
        ("folo2-n B=1 K=300", 1, 16, 300, 640),
        ("folo2-n B=8 K=300", 8, 16, 300, 640),
        ("folo2-n B=16 K=300", 16, 16, 300, 640),
        ("folo2-s B=16 K=300", 16, 24, 300, 640),
        ("folo2-l B=8 K=300", 8, 48, 300, 640),
        ("folo2-l B=16 K=300", 16, 48, 300, 640),
        ("folo2-n B=8 K=512", 8, 16, 512, 640),
    ];

    for &(label, b, d, k, img) in cases {
        let bench = SamplerBench::new(dev, b, d, k, img, &mut rng);
        // Verify numerical agreement before timing.
        let (o_old, o_new) = (bench.forward(false), bench.forward(true));
        for (a, bn) in o_old.iter().zip(&o_new) {
            assert!(common::max_abs_err(a, bn) == 0.0, "{label}: forward mismatch");
        }
        let (g_old, g_new) = (bench.backward(o_old), bench.backward(o_new));
        for ((go, gn), lv) in g_old.iter().zip(&g_new).zip(&bench.levels) {
            let err_f = common::max_abs_err(go.get(&lv.base_feat).unwrap(), gn.get(&lv.base_feat).unwrap());
            assert!(err_f < 1e-3, "{label}: backward d_feat err {err_f} (hw={})", lv.hw);
            let err_w = common::max_abs_err(go.get(&lv.weights).unwrap(), gn.get(&lv.weights).unwrap());
            assert!(err_w < 1e-5, "{label}: backward d_weights err {err_w} (hw={})", lv.hw);
        }
        drop((g_old, g_new));
        ctx.release_memory().unwrap();

        let (o_tape, o_peak, o_disp) =
            common::measure_step(&ctx, || bench.forward(false), |outs| bench.backward(outs));
        ctx.release_memory().unwrap();
        let (n_tape, n_peak, n_disp) =
            common::measure_step(&ctx, || bench.forward(true), |outs| bench.backward(outs));
        ctx.release_memory().unwrap();

        let reps = if b <= 4 { 12 } else { 6 };
        let _ = ctx.profile_take();
        let (old_ms, new_ms) =
            common::time_pair::<7, 2>(&ctx, reps, 1e3, || bench.run(false), || bench.run(true));
        if ctx.profiling() {
            let _ = ctx.profile_take();
            for _ in 0..reps {
                let _s = folo_gpu::profile::scope(|| format!("{label}/old"));
                bench.run(false);
            }
            for _ in 0..reps {
                let _s = folo_gpu::profile::scope(|| format!("{label}/new"));
                bench.run(true);
            }
            for r in ctx.profile_take() {
                eprintln!(
                    "  [prof] {:<48} {:>4}x {:>7.1} us/rep",
                    r.label,
                    r.count,
                    r.ms * 1e3 / reps as f64
                );
            }
        }

        println!(
            "{:<24} {:>8.3} {:>8.3} {:>7.2}x {:>7} {:>7} {:>9.2} {:>9.2} {:>9.2} {:>9.2}",
            label,
            old_ms,
            new_ms,
            old_ms / new_ms,
            o_disp,
            n_disp,
            o_tape,
            n_tape,
            o_peak,
            n_peak
        );
        drop(bench);
        ctx.release_memory().unwrap();
    }

    bench_bucket_sweep(&ctx, dev, &mut rng);
}

//! Paired A/B timing, dispatch count, and peak/tape VRAM benchmark for fused GPU `ws_repconv_fold`
//! against the previous multi-op composite (`pad` x 4, `add` x 4, `mul` with `[C, C]` `eye`)
//! across individual channel shapes and full `folo2-s` / `folo2-l` / `folo2-x` `WsQARepConv3x3` stacks.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::{GpuContext, ws_repconv_fold};

struct Layer {
    w3x3: Tensor,
    w1x3: Tensor,
    w3x1: Tensor,
    w1x1: Tensor,
    gamma_id: Option<Tensor>,
    eye: Option<Tensor>,
    grad_w: Tensor,
}

impl Layer {
    fn new(dev: Device, dt: DType, co: usize, ci: usize, has_gid: bool, rng: &mut Rng) -> Self {
        let mk = |s: &[usize], r: &mut Rng| common::dev_leaf(dev, s, 0.0, 0.25, dt, r);
        let (gamma_id, eye) = if has_gid {
            (
                Some(mk(&[co], rng)),
                Some(with_no_grad(|| Tensor::eye(co).to_device(dev).unwrap().to_dtype(dt).unwrap())),
            )
        } else {
            (None, None)
        };
        let grad_w = with_no_grad(|| common::dev_randn(dev, &[co, ci, 3, 3], 0.0, 0.5, dt, rng));
        Self {
            w3x3: mk(&[co, ci, 3, 3], rng),
            w1x3: mk(&[co, ci, 1, 3], rng),
            w3x1: mk(&[co, ci, 3, 1], rng),
            w1x1: mk(&[co, ci, 1, 1], rng),
            gamma_id,
            eye,
            grad_w,
        }
    }

    fn forward(&self, fused: bool) -> Tensor {
        if fused {
            return ws_repconv_fold(&self.w3x3, &self.w1x3, &self.w3x1, &self.w1x1, self.gamma_id.as_ref())
                .unwrap();
        }
        let mut w = self
            .w3x3
            .add(&self.w1x3.pad(&[(1, 1), (0, 0)], 0.0).unwrap())
            .unwrap()
            .add(&self.w3x1.pad(&[(0, 0), (1, 1)], 0.0).unwrap())
            .unwrap()
            .add(&self.w1x1.pad(&[(1, 1), (1, 1)], 0.0).unwrap())
            .unwrap();
        if let (Some(g), Some(eye)) = (&self.gamma_id, &self.eye) {
            let c = self.w3x3.dims()[0];
            let id = g.reshape([c, 1]).unwrap().mul(eye).unwrap().reshape([c, c, 1, 1]).unwrap();
            w = w.add(&id.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
        }
        w
    }
}

/// Exact `WsQARepConv3x3` layer specs (`(co, ci, has_gamma_id)`) of `folo2-s`, `folo2-l`, and `folo2-x` (O2m).
fn model_specs(scale: &str) -> Vec<(usize, usize, bool)> {
    // Repeats in stage2..5, td4, out3..5 order, stage widths, and box tower width.
    let (repeats, [s2, s3, s4, s5], box_width) = match scale {
        "folo2-s" => ([1, 2, 2, 3, 1, 1, 1, 1], [32, 64, 128, 192], 32),
        "folo2-l" => ([2, 4, 4, 4, 2, 2, 2, 2], [64, 128, 256, 256], 64),
        "folo2-x" => ([2, 4, 4, 4, 2, 2, 2, 3], [80, 160, 320, 320], 64),
        _ => unreachable!(),
    };
    let mut layers = Vec::with_capacity(repeats.iter().sum::<usize>() + 9);
    for (n, c) in repeats.into_iter().zip([s2, s3, s4, s5, s4, s3, s4, s5]) {
        layers.extend(std::iter::repeat_n((c, c, true), n));
    }
    // Keep box0, box1 and cls0 grouped in the original order for seeded initialization.
    for ci in [2 * s3, 2 * s4, 2 * s5] {
        layers.push((box_width, ci, box_width == ci));
    }
    layers.extend([(box_width, box_width, true); 3]);
    layers.extend([(s3, s3, true); 3]);
    layers
}

/// Measure (tape_mb_after_fwd, peak_mb_across_fwd_bwd, dispatches_fwd_bwd).
/// For realistic training tape accounting, each layer's `w_eff` is held until its backward (matching F32 conv2d),
/// while `eye` caches for unfused are counted separately via `extra_eye_mb`.
fn measure_stack(ctx: &GpuContext, layers: &[Layer], fused: bool) -> (f64, f64, u64) {
    common::measure_step(
        ctx,
        || layers.iter().map(|layer| layer.forward(fused)).collect(),
        |roots| layers.iter().zip(roots).map(|(layer, w)| w.backward_with(&layer.grad_w).unwrap()).collect(),
    )
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("ws_repconv", 6) else { return };
    let dtypes = common::training_dtypes(dev);
    let mut rng = Rng::seed(3200);

    println!("\n=== Full-Model WsQARepConv3x3 Stack Fold Forward + Backward (Unfused vs Fused GPU) ===");
    println!(
        "{:<24} {:<4} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "model",
        "dt",
        "unf_ms",
        "fus_ms",
        "speedup",
        "unf_disp",
        "fus_disp",
        "unf_liveMB",
        "fus_liveMB",
        "unf_pkMB",
        "fus_pkMB"
    );

    for &(name, repeats) in &[("folo2-s", 16usize), ("folo2-l", 10), ("folo2-x", 8)] {
        let specs = model_specs(name);
        for &dt in dtypes {
            let layers: Vec<Layer> =
                specs.iter().map(|&(co, ci, gid)| Layer::new(dev, dt, co, ci, gid, &mut rng)).collect();
            let eye_mb: f64 = layers
                .iter()
                .filter_map(|l| l.eye.as_ref().map(|e| e.numel() * dt.size_in_bytes()))
                .sum::<usize>() as f64
                / (1024.0 * 1024.0);

            let (wu, wf) = (layers[0].forward(false), layers[0].forward(true));
            let _ =
                (wu.backward_with(&layers[0].grad_w).unwrap(), wf.backward_with(&layers[0].grad_w).unwrap());
            let diff = common::max_abs_err(&wu, &wf);
            assert!(diff < 2e-3, "{name} {dt:?} parity diff {diff}");
            drop((wu, wf));
            ctx.release_memory().unwrap();

            let ((u_live, u_pk, u_disp), (f_live, f_pk, f_disp)) =
                (measure_stack(&ctx, &layers, false), measure_stack(&ctx, &layers, true));
            let run = |fused| {
                layers.iter().for_each(|l| _ = l.forward(fused).backward_with(&l.grad_w).unwrap());
            };
            let (u_ms, f_ms) = common::time_pair::<7, 3>(&ctx, repeats, 1e3, || run(false), || run(true));
            println!(
                "{:<24} {:<4} {:>8.3} {:>8.3} {:>7.2}x {:>10} {:>10} {:>10.1} {:>10.1} {:>10.1} {:>9.1}",
                format!("{name} ({} blks)", layers.len()),
                common::dt_label(dt),
                u_ms,
                f_ms,
                u_ms / f_ms,
                u_disp,
                f_disp,
                u_live + eye_mb,
                f_live,
                u_pk + eye_mb,
                f_pk,
            );
            drop(layers);
            ctx.release_memory().unwrap();
        }
    }

    // Also measure pure tape growth when w_eff is consumed & dropped (AMP conv2d_with drops F32 w_eff after w16 cast).
    println!("\n=== Pure Autograd Tape VRAM Delta (w_eff consumed via sum_all, folo2-l 31 blocks, F32) ===");
    let layers: Vec<Layer> = model_specs("folo2-l")
        .iter()
        .map(|&(co, ci, gid)| Layer::new(dev, DType::F32, co, ci, gid, &mut rng))
        .collect();
    let eye_bytes: usize = layers.iter().filter_map(|l| l.eye.as_ref().map(|e| e.numel() * 4)).sum();
    let tape_mb = |fused| {
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;
        let mut loss = Tensor::zeros_with([], DType::F32, dev).unwrap();
        for layer in &layers {
            loss = loss.add(&layer.forward(fused).sum_all().unwrap()).unwrap();
        }
        ctx.sync().unwrap();
        ctx.vram_stats().live_bytes.saturating_sub(base) as f64 / (1024.0 * 1024.0)
    };
    let u_tape = tape_mb(false);
    let f_tape = tape_mb(true);
    println!(
        "folo2-l (31 blks F32): unfused eye_cache={:.2} MiB + tape={:.2} MiB vs fused eye_cache=0.00 MiB + tape={:.4} MiB",
        eye_bytes as f64 / (1024.0 * 1024.0),
        u_tape,
        f_tape
    );
}

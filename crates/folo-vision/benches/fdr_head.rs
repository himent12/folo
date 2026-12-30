//! FOLO v2 `LoopedFdrHead` and `LazyAlignHead` on the GPU at the real `folo2-l` + DINOv2 head geometry
//! (P3 80x80, P4 40x40, P5 20x20, `c_box = 64`, `c_cls = 128`, `reg_max = 16`, 80 classes, 2 FDR loops with
//! class context, edge sampling and the IoU head). Reports F16-AMP training (forward + backward) and fused
//! inference time, dispatches and VRAM, and the same for training the neck that feeds the head. Run with
//! `cargo bench -p folo-vision --bench fdr_head` (`FOLO_BENCH_PART=fdr,head,infer,neck`, `FOLO_BENCH_BATCH=24`,
//! `FOLO_BENCH_ITERS=20`; `FOLO_GPU_PROFILE=1` adds GPU time per kernel).
//!
//! Steps repeat with unchanged weights and no optimizer, so the timings leave out what a training step adds after
//! each weight update: rebuilding the fused step's concatenated and packed weights, a few small dispatches.

mod common;

use std::time::Instant;

use common::{env, env_list, gpu_banner, gpu_init, median, mib, ms};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_gpu::GpuContext;
use folo_nn::{Forward, Module};
use folo_vision::model::HeadMode;
use folo_vision::model::blocks::Fuse;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model, FullPadGate, LazyAlignHead, LoopedFdrHead, NeckV2};

const SIZES: [usize; 3] = [80, 40, 20];

/// One pyramid level: box features, class features, box, class and IoU logits.
type Level = [Tensor; 5];

fn randn(dev: Device, shape: &[usize], std: f32, dt: DType, rng: &mut Rng) -> Tensor {
    Tensor::randn(shape, 0.0, std, rng).to_device(dev).expect("upload").to_dtype(dt).expect("dtype")
}

/// The zero-initialized output projections train away from zero, so give every parameter a nonzero value.
fn model(dev: Device, o2o: bool, rng: &mut Rng) -> (LazyAlignHead, NeckV2) {
    let cfg = FoloV2Config::new("l", 80)
        .expect("config")
        .with_vit_backbone(Some("dinov2_s_reg4".into()))
        .with_head(if o2o { HeadMode::O2o } else { HeadMode::O2m })
        .with_iou_head(true)
        .with_fdr_loops(2)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true);
    let FoloV2Model { mut head, mut neck, .. } = FoloV2Model::with_rng(cfg, rng).expect("model");
    {
        let _g = no_grad();
        for (name, p) in head.named_parameters() {
            if name.starts_with("fdr.") && p.to_vec::<f32>().expect("read").iter().all(|&v| v == 0.0) {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.02, rng)).expect("init");
            }
        }
    }
    head.to_device(dev).expect("to_device");
    neck.to_device(dev).expect("to_device");
    (head, neck)
}

struct Report {
    wall: f64,
    gpu: Vec<(String, u64, f64)>,
    dispatches: u64,
    tape: f64,
    peak: f64,
}

fn measure(ctx: &GpuContext, iters: usize, fwd: impl Fn() -> Vec<Tensor>, seeds: &[Tensor]) -> Report {
    // One backward per step: weight every output into a scalar as the detection loss does.
    let step = || {
        let outs = fwd();
        if !seeds.is_empty() {
            drop(total(&outs, seeds).backward().expect("backward"));
        }
    };
    for _ in 0..5 {
        step();
        ctx.sync().expect("sync");
    }
    ctx.sync().expect("sync");
    let _ = ctx.profile_take();
    let mut wall = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        step();
        ctx.sync().expect("sync");
        wall.push(ms(t.elapsed()));
    }
    let gpu = ctx
        .profile_take()
        .into_iter()
        .map(|r| (r.label, r.count / iters as u64, r.ms / iters as f64))
        .collect();
    let (base, d0) = (ctx.vram_stats().live_bytes, ctx.work_stats().dispatches);
    ctx.reset_peak_memory();
    let outs = fwd();
    ctx.sync().expect("sync");
    let tape = ctx.vram_stats().live_bytes.saturating_sub(base);
    if !seeds.is_empty() {
        let loss = total(&outs, seeds);
        drop(outs);
        drop(loss.backward().expect("backward"));
    }
    ctx.sync().expect("sync");
    Report {
        wall: median(&mut wall),
        gpu,
        dispatches: ctx.work_stats().dispatches - d0,
        tape: mib(tape),
        peak: mib(ctx.peak_memory().peak_live_bytes.saturating_sub(base)),
    }
}

fn total(outs: &[Tensor], seeds: &[Tensor]) -> Tensor {
    let mut sum: Option<Tensor> = None;
    for (y, g) in outs.iter().zip(seeds) {
        let t = y.mul(g).expect("mul").sum_all().expect("sum").to_dtype(DType::F32).expect("f32");
        sum = Some(match sum {
            Some(s) => s.add(&t).expect("add"),
            None => t,
        });
    }
    sum.expect("outputs")
}

fn print(name: &str, r: &Report) {
    println!(
        "{name:<34} {:>9.3} {:>9.3} {:>7} {:>10.1} {:>10.1}",
        r.wall,
        r.gpu.iter().map(|g| g.2).sum::<f64>(),
        r.dispatches,
        r.tape,
        r.peak
    );
    let mut rows: Vec<_> = r.gpu.iter().collect();
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (label, n, t) in rows.into_iter().take(env("FOLO_BENCH_ROWS", 45)) {
        println!("      {t:>8.3} ms {n:>4} x {label}");
    }
}

fn levels(dev: Device, b: usize, dt: DType, train: bool, rng: &mut Rng) -> Vec<Level> {
    SIZES
        .into_iter()
        .map(|s| {
            [(64, 0.5), (128, 0.5), (64, 1.0), (80, 0.5), (1, 0.5)].map(|(c, std)| {
                let t = randn(dev, &[b, c, s, s], std, dt, rng).detach();
                if train { t.requires_grad_() } else { t }
            })
        })
        .collect()
}

fn run_fdr(fdr: &LoopedFdrHead, ls: &[Level], record_aux: bool) -> Vec<Tensor> {
    let mut outs = Vec::new();
    for [fb, fc, bx, cx, ix] in ls {
        let (b, c, i, aux) = fdr
            .refine_level_with_cls_feat(fb, Some(fc), bx.clone(), cx.clone(), Some(ix.clone()), record_aux)
            .expect("fdr");
        outs.extend([b, c, i.expect("iou")]);
        drop(aux);
    }
    outs
}

/// The neck as a training step runs it, from space-to-depth P2, P3, P4, P5 and the scene vector.
fn run_neck(n: &NeckV2, [p2, p3, p4, p5, g]: [&Tensor; 5]) -> Vec<Tensor> {
    let up = |t: &Tensor| t.upsample_nearest2d(2).expect("upsample");
    let td4 = n.td4.forward_cat(&[&up(p5), p4]).expect("td4");
    let p2 = n.p2_proj.forward(p2).expect("p2_proj");
    let out3 = n.out3.forward_cat(&[&up(&td4), p3, &p2]).expect("out3");
    let out4 = n.out4.forward_cat(&[&n.down3.forward(&out3).expect("down3"), &td4]).expect("out4");
    let out5 = n.out5.forward_cat(&[&n.down4.forward(&out4).expect("down4"), p5]).expect("out5");
    let gate = |pad: &Option<FullPadGate>, x: Tensor| match pad {
        Some(pad) => pad.forward(&x, g).expect("gate"),
        None => x,
    };
    vec![gate(&n.pad_p3, out3), gate(&n.pad_p4, out4), out5]
}

fn main() {
    let Some((dev, ctx)) = gpu_init("benchmark") else { return };
    if !ctx.caps().shader_f16 {
        println!("fdr_head needs shader-f16; skipping");
        return;
    }
    gpu_banner("folo-vision FDR head bench", &ctx);
    let parts = env_list("FOLO_BENCH_PART", "fdr,head,infer,neck");
    let on = |p: &str| parts.iter().any(|x| x == p);
    let (b, iters): (usize, usize) = (env("FOLO_BENCH_BATCH", 24), env("FOLO_BENCH_ITERS", 20));
    let mut rng = Rng::seed(29);
    let (mut head, neck) = model(dev, true, &mut rng);
    println!(
        "{:<34} {:>9} {:>9} {:>7} {:>10} {:>10}",
        "case", "wall ms", "gpu ms", "disp", "tape MiB", "peak MiB"
    );

    if on("fdr") {
        let ls = levels(dev, b, DType::F16, true, &mut rng);
        let fdr = head.fdr.as_ref().expect("fdr");
        let fwd = || with_autocast(true, || run_fdr(fdr, &ls, true));
        let seeds: Vec<Tensor> =
            fwd().iter().map(|y| randn(dev, y.dims(), 1e-3, y.dtype(), &mut rng).detach()).collect();
        print(&format!("LoopedFdrHead train b{b}"), &measure(&ctx, iters, fwd, &seeds));
        ctx.release_memory().expect("release");
    }
    if on("head") {
        head.train();
        let feats: [Tensor; 3] = std::array::from_fn(|i| {
            let c = head.levels[i].box_branch.conv0.in_channels;
            randn(dev, &[b, c, SIZES[i], SIZES[i]], 0.5, DType::F16, &mut rng).detach().requires_grad_()
        });
        let fwd = || {
            with_autocast(true, || {
                let f = [&feats[0], &feats[1], &feats[2]];
                let ((bx, cx, ix, aux), o2o) = head.forward_train(f, true).expect("head");
                let (ob, oc, _) = o2o.expect("o2o branch");
                let mut v = vec![bx, cx, ix.expect("iou"), ob, oc];
                v.extend(aux);
                v
            })
        };
        let seeds: Vec<Tensor> =
            fwd().iter().map(|y| randn(dev, y.dims(), 1e-3, y.dtype(), &mut rng).detach()).collect();
        print(&format!("LazyAlignHead o2m+o2o train b{b}"), &measure(&ctx, iters, fwd, &seeds));
        ctx.release_memory().expect("release");
    }
    if on("neck") {
        neck.train();
        let width = |w: &Tensor| w.dims()[1];
        let (c2, c3) = (width(&neck.p2_proj.conv.weight), width(&neck.out3.cv1.conv.weight));
        let (c4, c5) = (width(&neck.td4.cv1.conv.weight), width(&neck.out5.cv1.conv.weight));
        let (up4, p2) = (width(&neck.down4.conv.weight), neck.p2_proj.conv.weight.dims()[0]);
        let c5 = c5 - up4;
        let td4 = neck.td4.cv2.conv.weight.dims()[0];
        let shapes = [[c2, 80], [c3 - td4 - p2, 80], [c4 - c5, 40], [c5, 20]];
        let mut leaf =
            |shape: &[usize]| randn(dev, shape, 0.5, DType::F16, &mut rng).detach().requires_grad_();
        let xs = shapes.map(|[c, s]| leaf(&[b, c, s, s]));
        let g = leaf(&[b, neck.pad_p3.as_ref().map_or(1, |p| width(&p.proj.weight))]);
        let fwd = || with_autocast(true, || run_neck(&neck, [&xs[0], &xs[1], &xs[2], &xs[3], &g]));
        let seeds: Vec<Tensor> =
            fwd().iter().map(|y| randn(dev, y.dims(), 1e-3, y.dtype(), &mut rng).detach()).collect();
        print(&format!("NeckV2 train b{b}"), &measure(&ctx, iters, fwd, &seeds));
        ctx.release_memory().expect("release");
    }
    if on("infer") {
        head.eval();
        head.fuse_().expect("fuse");
        head.to_dtype(DType::F16).expect("f16");
        let _g = no_grad();
        for b in [1usize, 16] {
            let n = if b == 1 { 10 * iters } else { 2 * iters };
            let ls = levels(dev, b, DType::F16, false, &mut rng);
            let fdr = head.fdr.as_ref().expect("fdr");
            print(&format!("LoopedFdrHead infer b{b}"), &measure(&ctx, n, || run_fdr(fdr, &ls, false), &[]));
            let feats: [Tensor; 3] = std::array::from_fn(|i| {
                let c = head.levels[i].box_branch.conv0.in_channels;
                randn(dev, &[b, c, SIZES[i], SIZES[i]], 0.5, DType::F16, &mut rng).detach()
            });
            let fwd = || {
                let (bx, cx, ix) = head.forward([&feats[0], &feats[1], &feats[2]]).expect("o2m");
                vec![bx, cx, ix.expect("iou")]
            };
            print(&format!("LazyAlignHead o2m infer b{b}"), &measure(&ctx, n, fwd, &[]));
        }
    }
}

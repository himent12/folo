//! The whole detection objective of one FOLO v2 training step: O2M + O2O + sparse-auxiliary
//! `detection_loss_with_assignment`, two `iou_quality_loss` calls and 2× `go_lsd_loss`, forward and backward, at
//! `B=24, A=8400, nc=80, reg_max=16` with 5 to 30 ground-truth boxes per image.
//!
//! `amp` mirrors a mixed-precision run: the O2M and O2O heads, the IoU logits and the early boxes are F16 and the
//! sparse-auxiliary head is F32 (its scatter runs in F32). `f32` runs every input in F32.
//!
//! The file uses only the public API, so the same source builds against another revision: run the two binaries
//! alternately for a before/after comparison. `FOLO_BENCH_CAST=1` casts F16 heads to F32 before the loss, which is
//! what the trainer did while the loss took only F32. `FOLO_GPU_PROFILE=1` adds GPU time per kernel (timestamps
//! end overlap between dispatches, so read the wall time from a run without it).
//!
//! Each step takes the next of `FOLO_BENCH_BATCHES` (3) prepared batches, like a trainer that never sees the same
//! targets twice in a row: folo-gpu keeps the last two target batches on the device, so three in rotation always
//! upload. `FOLO_BENCH_BATCHES=1` repeats one batch, whose targets then stay cached.
//!
//! `FOLO_BENCH_BATCH` (24 images), `FOLO_BENCH_REPEATS` (21 steps per sample) and `FOLO_BENCH_SAMPLES` (9) override
//! the defaults.

mod common;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor};
use folo_gpu::GpuContext;
use folo_gpu::detect::{
    AnchorTable, BoxLossKind, ClsLossKind, ImageGt, LossSettings, TalSettings,
    detection_loss_with_assignment, go_lsd_loss, iou_quality_loss,
};

const REG_MAX: usize = 16;
const NC: usize = 80;

fn make_anchors(imgsz: usize) -> (Vec<[f32; 2]>, Vec<f32>) {
    let (mut pts, mut strides) = (Vec::new(), Vec::new());
    for s in [8usize, 16, 32] {
        let g = imgsz / s;
        for (y, x) in (0..g).flat_map(|y| (0..g).map(move |x| (y, x))) {
            pts.push([x as f32 + 0.5, y as f32 + 0.5]);
            strides.push(s as f32);
        }
    }
    (pts, strides)
}

/// MAL `γ = 1.5` + CIoU + DFL, or the `frontier` / `vit` recipe, which adds STAL, `eps_free` and OT-DFL.
fn settings(recipe: bool, one_to_one: bool) -> LossSettings {
    let tal = TalSettings {
        topk: if one_to_one { 7 } else { 10 },
        topk2: one_to_one.then_some(1),
        alpha: 0.5,
        beta: 6.0,
        eps: 1e-9,
        min_box_size: 16.0,
        eps_free: recipe,
        nwd_weight: 0.0,
        stal_min_px: if recipe { 16.0 } else { 0.0 },
    };
    LossSettings {
        reg_max: REG_MAX,
        gains: [7.5, 0.5, 1.5],
        tal,
        mal_gamma: 1.5,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: if recipe { 0.25 } else { 0.0 },
        dfl_crps_weight: 0.0,
    }
}

type Gt = (Vec<[f32; 4]>, Vec<u32>);

/// 5 to 30 boxes per image, side lengths log-uniform in 12..400 px (COCO's mix of small, medium and large).
fn make_gts(b: usize, imgsz: usize, rng: &mut Rng) -> Vec<Gt> {
    let size = imgsz as f32;
    (0..b)
        .map(|_| {
            let n = 5 + (rng.next_f32() * 26.0) as usize;
            (0..n.min(30))
                .map(|_| {
                    let mut side = || 12.0 * (rng.next_f32() * (400.0f32 / 12.0).ln()).exp();
                    let (w, h) = (side(), side());
                    let (cx, cy) = (rng.next_f32() * size, rng.next_f32() * size);
                    let lo = |c: f32, s: f32| (c - s / 2.0).clamp(0.0, size - 8.0);
                    let hi = |c: f32, s: f32, l: f32| (c + s / 2.0).clamp(l + 8.0, size);
                    let (x1, y1) = (lo(cx, w), lo(cy, h));
                    let label = ((rng.next_f32() * NC as f32) as u32).min(NC as u32 - 1);
                    ([x1, y1, hi(cx, w, x1), hi(cy, h, y1)], label)
                })
                .unzip()
        })
        .collect()
}

struct Head {
    boxes: Tensor,
    cls: Tensor,
}

/// Head outputs of a partly trained model: background scores near the focal prior, and boxes and classes that
/// roughly fit the smallest ground truth around each anchor.
fn make_head(
    dev: Device,
    (pts, strides): (&[[f32; 2]], &[f32]),
    gts: &[Gt],
    noise: f32,
    dt: DType,
    rng: &mut Rng,
) -> Head {
    let (b, a) = (gts.len(), pts.len());
    let mut boxes = vec![0.0f32; b * 4 * REG_MAX * a];
    let mut cls = vec![0.0f32; b * NC * a];
    boxes.iter_mut().for_each(|v| *v = (rng.next_f32() - 0.5) * 2.0 * noise);
    cls.iter_mut().for_each(|v| *v = -5.0 + (rng.next_f32() - 0.5) * 3.0);
    for (i, (gt, labels)) in gts.iter().enumerate() {
        for (j, (p, &s)) in pts.iter().zip(strides).enumerate() {
            let (x, y) = (p[0] * s, p[1] * s);
            let inside = |g: &[f32; 4]| x > g[0] && x < g[2] && y > g[1] && y < g[3];
            let area = |g: &[f32; 4]| (g[2] - g[0]) * (g[3] - g[1]);
            let hit = (0..gt.len())
                .filter(|&k| inside(&gt[k]))
                .min_by(|&l, &r| area(&gt[l]).total_cmp(&area(&gt[r])));
            let Some(k) = hit else { continue };
            let g = gt[k];
            for (side, d) in [x - g[0], y - g[1], g[2] - x, g[3] - y].into_iter().enumerate() {
                let d = (d / s).min(REG_MAX as f32 - 1.01) + (rng.next_f32() - 0.5) * noise;
                for r in 0..REG_MAX {
                    // A trained DFL head separates its best and worst bin by about ten nats.
                    boxes[((i * 4 + side) * REG_MAX + r) * a + j] -= (r as f32 - d).powi(2).min(10.0);
                }
            }
            cls[(i * NC + labels[k] as usize) * a + j] += 4.0;
        }
    }
    let leaf = |v: Vec<f32>, ch: usize| {
        let t = Tensor::from_vec(v, [b, ch, a]).unwrap().to_device(dev).unwrap();
        t.to_dtype(dt).unwrap().detach().requires_grad_()
    };
    Head { boxes: leaf(boxes, 4 * REG_MAX), cls: leaf(cls, NC) }
}

/// One training batch: its targets and the head outputs that roughly fit them.
struct Bench {
    pts: Vec<[f32; 2]>,
    strides: Vec<f32>,
    gts: Vec<Gt>,
    heads: [Head; 3],
    iou: [Tensor; 2],
    early: [Tensor; 2],
    recipe: bool,
    cast: bool,
}

impl Bench {
    fn new(dev: Device, b: usize, imgsz: usize, recipe: bool, amp: bool, seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        let (pts, strides) = make_anchors(imgsz);
        let gts = make_gts(b, imgsz, &mut rng);
        let half = if amp { DType::F16 } else { DType::F32 };
        let heads = [(0.5, half), (0.8, half), (1.5, DType::F32)]
            .map(|(n, dt)| make_head(dev, (&pts, &strides), &gts, n, dt, &mut rng));
        let a = pts.len();
        let mut leaf = |ch: usize, dt| common::dev_leaf(dev, &[b, ch, a], 0.0, 1.0, dt, &mut rng);
        let iou = [leaf(1, half), leaf(1, DType::F32)];
        let early = [leaf(4 * REG_MAX, half), leaf(4 * REG_MAX, half)];
        Self { pts, strides, gts, heads, iou, early, recipe, cast: common::env_flag("FOLO_BENCH_CAST") }
    }

    fn image_gts(&self) -> Vec<ImageGt<'_>> {
        self.gts.iter().map(|(boxes, labels)| ImageGt { boxes, labels, ..Default::default() }).collect()
    }

    /// The loss terms in the trainer's order (`train/epoch/step.rs`), before they are summed.
    fn terms(&self) -> Vec<(Tensor, f64)> {
        let anchors = AnchorTable { points: &self.pts, strides: &self.strides };
        let gts = self.image_gts();
        let (o2m, o2o) = (settings(self.recipe, false), settings(self.recipe, true));
        let input = |t: &Tensor| if self.cast { common::to_f32(t) } else { t.clone() };
        let run = |h: &Head, s| {
            let (boxes, cls) = (input(&h.boxes), input(&h.cls));
            let (l, asg) = detection_loss_with_assignment(&boxes, &cls, &anchors, &gts, s).unwrap();
            (l, asg, boxes)
        };
        let [h0, h1, h2] = &self.heads;
        let (l0, asg0, box0) = run(h0, &o2m);
        let (l1, ..) = run(h1, &o2o);
        let (l2, asg2, box2) = run(h2, &o2m);
        let aux_iou = iou_quality_loss(&self.iou[1], &box2, &asg2, &l2.stats, 0.5).unwrap();
        let iou = iou_quality_loss(&self.iou[0], &box0, &asg0, &l0.stats, 1.0).unwrap();
        let mut out = vec![(l0.total, 0.8), (l1.total, 0.2), (l2.total, 0.5), (aux_iou, 1.0), (iou, 1.0)];
        for e in &self.early {
            out.push((go_lsd_loss(e, &box0, &asg0, &l0.stats, 2.0, 0.25).unwrap(), 1.0));
        }
        out
    }

    fn forward(&self) -> Tensor {
        let mut terms = self.terms().into_iter().map(|(t, w)| t.mul_scalar(w as f32).unwrap());
        let first = terms.next().unwrap();
        terms.fold(first, |acc, t| acc.add(&t).unwrap())
    }

    fn step(&self) -> (Tensor, Grads) {
        let total = self.forward();
        let grads = total.backward().unwrap();
        (total, grads)
    }

    fn leaves(&self) -> Vec<&Tensor> {
        let heads = self.heads.iter().flat_map(|h| [&h.boxes, &h.cls]);
        heads.chain(&self.iou).chain(&self.early).collect()
    }
}

/// Milliseconds per step, one entry per sample.
fn time_steps(ctx: &GpuContext, samples: usize, repeats: usize, mut step: impl FnMut()) -> Vec<f64> {
    (0..samples)
        .map(|_| {
            ctx.sync().unwrap();
            let t = Instant::now();
            for _ in 0..repeats {
                step();
                ctx.flush();
            }
            ctx.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e3 / repeats as f64
        })
        .collect()
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("detect_loss") else { return };
    let batch = common::env_usize("FOLO_BENCH_BATCH", 24).max(1);
    let repeats = common::env_usize("FOLO_BENCH_REPEATS", 21).max(1);
    let samples = common::env_usize("FOLO_BENCH_SAMPLES", 9).max(1);
    let batches = common::env_usize("FOLO_BENCH_BATCHES", 3).max(1);
    let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);

    let (core, recipe) = ("MAL 1.5 + CIoU + DFL", "frontier recipe (+STAL +OT-DFL)");
    let half = folo_core::backend::computes_f16(dev);
    for (name, is_recipe, amp) in [(core, false, true), (recipe, true, true), (core, false, false)] {
        if amp && !half {
            continue;
        }
        let set: Vec<_> =
            (0..batches).map(|i| Bench::new(dev, batch, 640, is_recipe, amp, 2026 + i as u64)).collect();
        let turn = Cell::new(0);
        let next = || &set[turn.replace(turn.get() + 1) % batches];
        let boxes: Vec<usize> = set.iter().map(|s| s.gts.iter().map(|g| g.0.len()).sum()).collect();
        let a = set[0].pts.len();
        let dt = if amp { "amp" } else { "f32" };
        println!(
            "\n=== {name}, {dt}: B={batch} A={a} nc={NC} reg_max={REG_MAX}, batches of {boxes:?} boxes ==="
        );

        // Compile every pipeline and fill the pool before measuring.
        for bench in &set {
            let (total, grads) = bench.step();
            let hash = |t: &&Tensor| {
                let g = common::to_f32(grads.get(t).expect("leaf gradient")).to_vec::<f32>().unwrap();
                // FNV-1a over the bits: equal hashes mean two revisions computed the same gradient exactly.
                let h = g.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                    (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
                });
                format!("{:08x}", (h ^ (h >> 32)) as u32)
            };
            let hashes: Vec<String> = bench.leaves().iter().map(hash).collect();
            println!("loss {:.7}  gradient bits {}", total.item::<f32>().unwrap(), hashes.join(" "));
        }
        (0..2 * batches).for_each(|_| drop(next().step()));
        ctx.sync().unwrap();

        let base = ctx.vram_stats().live_bytes;
        let w0 = ctx.work_stats();
        ctx.reset_peak_memory();
        ctx.trace_begin();
        let out = next().step();
        let ops = ctx.trace_end();
        ctx.sync().unwrap();
        let w1 = ctx.work_stats();
        let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
        drop(out);
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
        ops.iter().for_each(|op| *by_name.entry(op.name).or_default() += 1);
        let encoder_ops = by_name.get("copy").unwrap_or(&0) + by_name.get("clear").unwrap_or(&0);
        println!(
            "dispatches {}  copies+clears {encoder_ops}  submissions {}  peak {:.1} MiB",
            w1.dispatches - w0.dispatches,
            w1.submissions - w0.submissions,
            mib(peak)
        );
        println!("ops {by_name:?}");

        if ctx.profiling() {
            ctx.profile_take();
            (0..repeats).for_each(|_| drop(next().step()));
            let rows = ctx.profile_take();
            let sum: f64 = rows.iter().map(|r| r.ms).sum::<f64>() / repeats as f64;
            println!("GPU time per step {sum:.3} ms");
            for r in rows {
                let n = repeats as f64;
                println!("  {:<22} {:>5.1}x {:>9.4} ms", r.label, r.count as f64 / n, r.ms / n);
            }
            continue;
        }
        let fwd = time_steps(&ctx, samples, repeats, || drop(next().forward()));
        let all = time_steps(&ctx, samples, repeats, || drop(next().step()));
        let (lo, hi) = all.iter().fold((f64::MAX, 0.0f64), |(l, h), &v| (l.min(v), h.max(v)));
        println!(
            "forward {:.3} ms  step {:.3} ms (min {lo:.3}, max {hi:.3}, {samples} samples of {repeats})",
            common::median(fwd),
            common::median(all)
        );
        drop(set);
        ctx.release_memory().unwrap();
    }
}

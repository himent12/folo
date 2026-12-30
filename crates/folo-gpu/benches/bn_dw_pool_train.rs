//! Training-shape throughput of BatchNorm + SiLU, depthwise convs, nearest upsampling and max pooling at the
//! detector's real batch and resolution (`cargo bench -p folo-gpu --bench bn_dw_pool_train`).
//!
//! Every case prints its time, the dispatches and scratch memory of one call, and the *effective* bandwidth: the
//! bytes a single pass over the operands moves, divided by the time. A kernel that reads an operand twice from
//! VRAM scores lower than the card's memory bandwidth even when it keeps the memory bus busy.
//!
//! `FOLO_BENCH_SIZE` (640), `FOLO_BENCH_BATCH` (24), `FOLO_BENCH_DTYPE` (`f16,f32`) and `FOLO_BENCH_ONLY`
//! (comma-separated substrings of the case names) select the cases. To compare two builds, run their binaries
//! alternately: each prints the best of three timed runs per case. Cases with an operand larger than one storage
//! binding of the adapter are skipped with a note.

mod common;

use folo_core::rng::Rng;
use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::layout;
use folo_gpu::kernels::norm::{self, BnAct, BnDesc, BnRunning, BnView};
use folo_gpu::kernels::pool_grad::{self, Pool2d};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuBuffer, GpuContext, GpuTensor, UnaryOp};

struct Bench {
    ctx: GpuContext,
    only: Vec<String>,
    /// Bytes one storage binding holds.
    limit: usize,
}

impl Bench {
    fn selected(&self, name: &str) -> bool {
        self.only.is_empty() || self.only.iter().any(|o| name.contains(o.as_str()))
    }

    /// Whether to set up the `kinds` of case `label`: one of them is selected and its largest operand of `bytes`
    /// fits in a binding. Says so when only the size is in the way.
    fn wants(&self, kinds: &[&str], label: &str, bytes: usize) -> bool {
        let selected = kinds.iter().any(|k| self.selected(&format!("{k} {label}")));
        let fits = bytes <= self.limit;
        if selected && !fits {
            let (need, have) = (bytes.div_ceil(1 << 20), self.limit >> 20);
            println!("{label:<44} skipped: an operand takes {need} MiB, a binding holds {have} MiB");
        }
        selected && fits
    }

    /// Times `f`, whose operands total `bytes`, unless `FOLO_BENCH_ONLY` excludes `name`.
    fn run(&self, name: &str, bytes: f64, f: &mut dyn FnMut()) {
        if !self.selected(name) {
            return;
        }
        f();
        self.ctx.sync().unwrap();
        let (live, d0) = (self.ctx.vram_stats().live_bytes, self.ctx.work_stats().dispatches);
        self.ctx.reset_peak_memory();
        f();
        let dispatches = self.ctx.work_stats().dispatches - d0;
        self.ctx.sync().unwrap();
        let scratch = self.ctx.peak_memory().peak_live_bytes.saturating_sub(live);
        let secs = common::time_ctx(&self.ctx, common::STD, f);
        println!(
            "{name:<44} {:>9.4} {:>9.0} {dispatches:>5} {:>9.1}",
            secs * 1e3,
            bytes / secs / 1e9,
            scratch as f64 / 1024.0
        );
    }
}

/// `n` values in `[-1, 1)` as `dtype`, from a repeated random block (generating every value would dominate setup).
fn random(ctx: &GpuContext, n: usize, dtype: DType, seed: u64) -> GpuTensor {
    let mut rng = Rng::seed(seed);
    let block: Vec<f32> = (0..(1usize << 20) + 7).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let values = block.iter().copied().cycle().take(n);
    // f16 goes up as f16: an f32 copy might not fit in one binding.
    match dtype {
        DType::F16 => GpuTensor::from_f16(ctx, &values.map(half::f16::from_f32).collect::<Vec<_>>(), &[n]),
        _ => GpuTensor::from_slice(ctx, &values.collect::<Vec<_>>(), &[n]),
    }
    .unwrap()
}

fn batch_norm(b: &Bench, dt: DType, tag: &str, n: usize, size: usize, x: &GpuTensor, g: &GpuTensor) {
    let ctx = &b.ctx;
    // The CNN pyramid's stages, the wide STA / neck stages, and the narrow bottleneck halves of folo2-n/s.
    for (c, div) in
        [(32, 2), (64, 2), (32, 4), (64, 4), (64, 8), (128, 8), (256, 8), (128, 16), (256, 16), (512, 32)]
    {
        let (h, w) = (size / div, size / div);
        let (elems, bytes) = (n * c * h * w, (n * c * h * w * dt.size()) as f64);
        let label = format!("{tag}[{n},{c},{h},{w}]");
        if elems > x.numel() && elems * dt.size() <= b.limit
            || !b.wants(&["bn_fwd", "bn_bwd", "bn_bwd_slice"], &label, elems * dt.size())
        {
            continue;
        }
        let [y, dx] = [0; 2].map(|_| ctx.alloc(dt.bytes(elems)).unwrap());
        let w_buf = GpuTensor::from_slice(ctx, &vec![1.0f32; c], &[c]).unwrap();
        let [b_buf, rm, rv] = [0; 3].map(|_| common::alloc_zeroed(ctx, DType::F32.bytes(c)));
        let [mean, inv, dw, db] = [0; 4].map(|_| ctx.alloc(DType::F32.bytes(c)).unwrap());
        let d = BnDesc { n, c, hw: h * w, act: BnAct::Silu, dtype: dt };
        let mut forward = || {
            let run = BnRunning { mean: rm.raw(), var: rv.raw(), momentum: 0.03 };
            let (w, bias) = (w_buf.raw(), b_buf.raw());
            norm::batch_norm_forward(
                ctx,
                &d,
                x.raw(),
                w,
                bias,
                1e-3,
                Some(run),
                y.raw(),
                mean.raw(),
                inv.raw(),
            )
            .unwrap();
        };
        // The backward needs real statistics even when only its case is selected.
        forward();
        b.run(&format!("bn_fwd {label}"), 2.0 * bytes, &mut forward);
        // A gradient that `cat` hands over as a channel slice of a tensor twice as wide.
        let wide = c * 2 * h * w;
        let slice =
            (n * wide <= g.numel()).then_some(BnView { buf: g.raw(), offset: c * h * w, n_stride: wide });
        for (name, view) in
            [("bn_bwd", Some(BnView::dense(g.raw(), &d))), ("bn_bwd_slice", slice.filter(|_| div >= 8))]
        {
            let Some(gv) = view else { continue };
            b.run(&format!("{name} {label}"), 3.0 * bytes, &mut || {
                norm::batch_norm_backward_strided(
                    ctx,
                    &d,
                    BnView::dense(x.raw(), &d),
                    gv,
                    w_buf.raw(),
                    b_buf.raw(),
                    mean.raw(),
                    inv.raw(),
                    dx.raw(),
                    dw.raw(),
                    db.raw(),
                )
                .unwrap();
            });
        }
    }
}

fn depthwise(b: &Bench, dt: DType, tag: &str, n: usize, size: usize, x: &GpuTensor, g: &GpuTensor) {
    let ctx = &b.ctx;
    for (c, div, k, s) in [
        (64, 4, 3, 1),
        (128, 8, 3, 1),
        (128, 8, 5, 1),
        (128, 8, 7, 1),
        (256, 16, 3, 1),
        (256, 16, 5, 1),
        (256, 16, 7, 1),
        (512, 32, 3, 1),
        (512, 32, 5, 1),
        (512, 32, 7, 1),
        (128, 8, 3, 2),
    ] {
        let (h, w) = (size / div, size / div);
        let d = Conv2dDesc {
            n,
            c_in: c,
            h,
            w,
            c_out: c,
            groups: c,
            win: Window2d::square(k, s, k / 2),
            act: UnaryOp::Identity,
            dtype: dt,
        };
        let ((oh, ow), es) = (d.output().unwrap(), dt.size());
        let bytes = (n * c * (h * w + oh * ow) * es) as f64;
        let label = format!("{tag}k{k}s{s} [{n},{c},{h},{w}]");
        if !b.wants(&["dw_fwd", "dw_dx", "dw_dw"], &label, n * c * (h * w).max(oh * ow) * es) {
            continue;
        }
        let wt = random(ctx, c * k * k, dt, 3);
        let [y, dx] = [oh * ow, h * w].map(|p| ctx.alloc(dt.bytes(n * c * p)).unwrap());
        let dw = ctx.alloc(DType::F32.bytes(c * k * k)).unwrap();
        b.run(&format!("dw_fwd {label}"), bytes, &mut || {
            conv::conv2d(ctx, &d, x.raw(), wt.raw(), None, y.raw()).unwrap();
        });
        b.run(&format!("dw_dx {label}"), bytes, &mut || {
            conv::conv2d_backward_input(ctx, &d, g.raw(), wt.raw(), dx.raw()).unwrap();
        });
        b.run(&format!("dw_dw {label}"), bytes, &mut || {
            conv::conv2d_backward_weight_as(ctx, &d, x.raw(), g.raw(), dw.raw(), DType::F32).unwrap();
        });
    }
}

fn upsample_and_pool(b: &Bench, dt: DType, tag: &str, n: usize, size: usize, x: &GpuTensor, g: &GpuTensor) {
    let ctx = &b.ctx;
    for (c, div) in [(256, 16), (512, 32), (384, 16)] {
        let (h, w) = (size / div, size / div);
        let (fine, coarse) = (n * c * 4 * h * w, n * c * h * w);
        let bytes = ((fine + coarse) * dt.size()) as f64;
        let label = format!("{tag}[{n},{c},{h},{w}]");
        if !b.wants(&["up2_fwd", "up2_bwd"], &label, fine * dt.size()) {
            continue;
        }
        let [up, down] = [fine, coarse].map(|e| ctx.alloc(dt.bytes(e)).unwrap());
        b.run(&format!("up2_fwd {label}"), bytes, &mut || {
            layout::upsample_nearest2d(ctx, x.raw(), up.raw(), n * c, h, w, 2 * h, 2 * w, dt).unwrap();
        });
        b.run(&format!("up2_bwd {label}"), bytes, &mut || {
            pool_grad::upsample_nearest2d_backward(ctx, g.raw(), down.raw(), (n * c, h, w), (2, 2), dt)
                .unwrap();
        });
    }
    for (c, div, k, s) in [(256, 32, 5, 1), (512, 32, 5, 1), (256, 16, 5, 1), (128, 8, 3, 1), (64, 4, 2, 2)] {
        let (h, w) = (size / div, size / div);
        let win = Pool2d { kernel: (k, k), stride: (s, s), padding: ((k - 1) / 2, (k - 1) / 2) };
        let (oh, ow) = win.output(h, w).unwrap();
        let (inp, out) = (n * c * h * w, n * c * oh * ow);
        let label = format!("{tag}k{k}s{s} [{n},{c},{h},{w}]");
        // The indices take 8 bytes per output pixel.
        if !b.wants(&["max_fwd", "max_bwd"], &label, (inp * dt.size()).max(8 * out)) {
            continue;
        }
        let y = ctx.alloc(dt.bytes(out)).unwrap();
        let dx = ctx.alloc(dt.bytes(inp)).unwrap();
        let idx: GpuBuffer = ctx.alloc(DType::F32.bytes(2 * out)).unwrap();
        let bytes = ((inp + out) * dt.size() + 8 * out) as f64;
        b.run(&format!("max_fwd {label}"), bytes, &mut || {
            pool_grad::max_pool2d_indices(ctx, x.raw(), y.raw(), idx.raw(), (n * c, h, w), &win, dt).unwrap();
        });
        // The backward needs real indices even when only its case is selected.
        pool_grad::max_pool2d_indices(ctx, x.raw(), y.raw(), idx.raw(), (n * c, h, w), &win, dt).unwrap();
        b.run(&format!("max_bwd {label}"), bytes, &mut || {
            pool_grad::max_pool2d_backward(ctx, g.raw(), idx.raw(), dx.raw(), (n * c, h, w), &win, dt)
                .unwrap();
        });
    }
}

fn main() {
    let Some(ctx) = common::init_ctx("bn_dw_pool_train") else { return };
    let (n, size) = (common::env_usize("FOLO_BENCH_BATCH", 24), common::env_usize("FOLO_BENCH_SIZE", 640));
    let list = |name: &str, default: &str| -> Vec<String> {
        let v = std::env::var(name).unwrap_or_else(|_| default.into());
        v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()
    };
    let dtypes = list("FOLO_BENCH_DTYPE", "f16,f32");
    let caps = ctx.caps();
    let limit = caps.max_storage_buffer_binding_size.min(caps.max_buffer_size) as usize;
    let b = Bench { ctx: ctx.clone(), only: list("FOLO_BENCH_ONLY", ""), limit };
    println!("batch {n}, {size}x{size}");
    println!("{:<44} {:>9} {:>9} {:>5} {:>9}", "case", "ms", "eff GB/s", "disp", "tmp KiB");
    for &dt in common::dtypes(&ctx).iter().rev() {
        if !dtypes.iter().any(|d| d.eq_ignore_ascii_case(&format!("{dt:?}"))) {
            continue;
        }
        let tag = if dt == DType::F16 { "f16 " } else { "f32 " };
        // One pair of inputs serves every case that fits in a binding. f32 leaves out the P1 64-channel case.
        let elems = n * 32 * (size / 2) * (size / 2) * if dt == DType::F16 { 2 } else { 1 };
        let elems = elems.min(limit / dt.size());
        let (x, g) = (random(&ctx, elems, dt, 1), random(&ctx, elems, dt, 2));
        batch_norm(&b, dt, tag, n, size, &x, &g);
        depthwise(&b, dt, tag, n, size, &x, &g);
        upsample_and_pool(&b, dt, tag, n, size, &x, &g);
    }
}

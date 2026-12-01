//! conv2d throughput at YOLO-typical shapes (`cargo bench -p folo-gpu --bench conv`).

mod common;

use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, UnaryOp};

fn bench_cfg(ctx: &GpuContext, d: &Conv2dDesc, cfg: Option<CoopConfig>) -> (f64, f64) {
    let (x, w, b, y) = common::alloc_conv_bufs(ctx, d);
    let secs = common::time_ctx(ctx, 0.15, 3, 1, 3, 200, || match cfg {
        Some(c) => {
            coop::conv2d(ctx, d, d.dtype, x.raw(), w.raw(), Some(b.raw()), y.raw(), Some(c)).unwrap();
        }
        None => {
            conv::conv2d(ctx, d, x.raw(), w.raw(), Some(b.raw()), y.raw()).unwrap();
        }
    });
    (secs * 1e3, d.flops().unwrap() / secs / 1e9)
}

fn main() {
    let Some(ctx) = common::init_ctx("conv") else { return };
    println!("{:<44} {:>9} {:>9}", "case", "ms", "GFLOPS");
    let base = Conv2dDesc {
        n: 8,
        c_in: 64,
        h: 80,
        w: 80,
        c_out: 128,
        groups: 1,
        win: Window2d::square(3, 1, 1),
        act: UnaryOp::Silu,
        dtype: DType::F32,
    };
    let cases = [
        ("3x3 s1 p1  8x64x80x80 -> 128", base.clone()),
        ("3x3 s2 p1  8x64x80x80 -> 128", Conv2dDesc { win: Window2d::square(3, 2, 1), ..base.clone() }),
        ("1x1 s1     8x64x80x80 -> 128", Conv2dDesc { win: Window2d::square(1, 1, 0), ..base.clone() }),
        ("dw 3x3 s1  8x128x80x80", Conv2dDesc { c_in: 128, groups: 128, ..base.clone() }),
    ];
    for (name, d) in &cases {
        let (ms, gf) = bench_cfg(&ctx, d, None);
        println!("{name:<44} {ms:>9.3} {gf:>9.0}");
    }
    if ctx.caps().shader_f16 {
        let tc = ctx.tensor_cores();
        ctx.set_tensor_cores(false);
        for (name, d) in &cases {
            let (ms, gf) = bench_cfg(&ctx, &Conv2dDesc { dtype: DType::F16, ..d.clone() }, None);
            println!("{:<44} {ms:>9.3} {gf:>9.0}", format!("f16 {name}"));
        }
        ctx.set_tensor_cores(tc);
    }
    if !ctx.caps().coop_f16 {
        println!("tensor cores: {}", ctx.tensor_cores_status());
        return;
    }
    let stem = |c_in, h, c_out| Conv2dDesc {
        n: 16,
        c_in,
        h,
        w: h,
        c_out,
        win: Window2d::square(3, 2, 1),
        dtype: DType::F16,
        ..base.clone()
    };
    let mut tc_cases: Vec<_> = cases
        .iter()
        .filter(|(_, d)| d.groups == 1)
        .map(|(n, d)| (format!("tc f16 {n}"), Conv2dDesc { dtype: DType::F16, ..d.clone() }))
        .collect();
    tc_cases.extend([
        ("tc f16 3x3 s2 16x3x640x640 -> 16".into(), stem(3, 640, 16)),
        ("tc f16 3x3 s2 16x16x320x320 -> 32".into(), stem(16, 320, 32)),
        ("tc f16 3x3 s2 16x32x160x160 -> 64".into(), stem(32, 160, 64)),
    ]);
    for (name, d) in &tc_cases {
        ctx.set_tensor_cores(false);
        let (ms0, _) = bench_cfg(&ctx, d, None);
        ctx.set_tensor_cores(true);
        let (ms, gf) = bench_cfg(&ctx, d, None);
        println!("{name:<44} {ms:>9.3} {gf:>9.0}   (regular f16 {ms0:.3} ms)");
        if std::env::var("FOLO_CONV_TUNE").is_ok() {
            for c in [
                CoopConfig::C128X128,
                CoopConfig::C64X128,
                CoopConfig::C64X64,
                CoopConfig::C32X128,
                CoopConfig::C16X256,
            ] {
                let (ms, gf) = bench_cfg(&ctx, d, Some(c));
                println!("{:<44} {ms:>9.3} {gf:>9.0}", format!("    {}x{}x{}", c.bm, c.bn, c.bk));
            }
        }
    }
}

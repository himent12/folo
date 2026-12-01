//! Forward convs of folo-n and folo-s at batch 16, 640 px (`cargo bench -p folo-gpu --bench conv_model`).

mod common;

use folo_gpu::kernels::conv::{self, Conv2dDesc, ConvPlan};
use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::gemm::{self, TileConfig};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, UnaryOp};

fn bench_with(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    f: impl Fn(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
) -> f64 {
    let (x, w, b, y) = common::alloc_conv_bufs(ctx, d);
    common::time_ctx(ctx, 0.1, 3, 1, 5, 400, || f(x.raw(), w.raw(), b.raw(), y.raw()))
}

fn bench(ctx: &GpuContext, d: &Conv2dDesc, plan: ConvPlan) -> f64 {
    bench_with(ctx, d, |x, w, b, y| {
        conv::conv2d_with_plan(ctx, d, x, w, Some(b), y, plan).unwrap();
    })
}

fn bench_gemm(ctx: &GpuContext, d: &Conv2dDesc) -> f64 {
    let (oh, ow) = d.output().unwrap();
    let (kh, kw) = d.win.kernel;
    let (m, n, k) = (d.c_out, oh * ow, d.c_in * kh * kw);
    let mut g = gemm::GemmDesc::new(m, n, k, false, false, d.n);
    g.a.outer = 0;
    g.dtype = d.dtype;
    g.act = d.act;
    let es = d.dtype.size() as u64;
    let a = common::alloc_zeroed(ctx, es * (m * k) as u64);
    let b = common::alloc_zeroed(ctx, es * (d.n * k * n) as u64);
    let c = ctx.alloc(es * (d.n * m * n) as u64).unwrap();
    common::time_ctx(ctx, 0.1, 3, 1, 50, 50, || {
        gemm::gemm(ctx, &g, a.raw(), b.raw(), None, c.raw()).unwrap();
    })
}

fn main() {
    let Some(ctx) = common::init_ctx("conv_model") else { return };
    let tune = std::env::var("FOLO_CONV_TUNE").is_ok();
    let precisions = std::env::var("FOLO_BENCH_PRECISION").unwrap_or_else(|_| "f32".into());
    let mut cases = vec![
        ("n c3k 3x3 64->64 @20", 64usize, 20usize, 64usize, 1usize, 9usize),
        ("n head 3x3 256->64 @20", 256, 20, 64, 1, 1),
        ("n down5 3x3 s2 128->256 @40", 128, 40, 256, 2, 1),
        ("n neck down 3x3 s2 128->128 @40", 128, 40, 128, 2, 1),
        ("n c3k 3x3 32->32 @40", 32, 40, 32, 1, 4),
        ("n bottleneck 3x3 64->32 @40", 64, 40, 32, 1, 2),
        ("n head 3x3 128->64 @40", 128, 40, 64, 1, 1),
        ("n head 3x3 64->64 @40", 64, 40, 64, 1, 1),
        ("n down4 3x3 s2 64->128 @80", 64, 80, 128, 2, 1),
        ("s c3k 3x3 128->128 @20", 128, 20, 128, 1, 9),
        ("s head 3x3 512->64 @20", 512, 20, 64, 1, 1),
        ("s down5 3x3 s2 256->512 @40", 256, 40, 512, 2, 1),
        ("s neck down 3x3 s2 256->256 @40", 256, 40, 256, 2, 1),
        ("s c3k 3x3 64->64 @40", 64, 40, 64, 1, 4),
        ("s head 3x3 256->64 @40", 256, 40, 64, 1, 1),
        ("s down4 3x3 s2 128->256 @80", 128, 80, 256, 2, 1),
        ("s 1x1 512->512 @20", 512, 20, 512, 1, 4),
    ];
    if std::env::var("FOLO_CONV_BIG").is_ok() {
        cases.extend([
            ("s down2 3x3 s2 32->64 @320", 32, 320, 64, 2, 1),
            ("s down3 3x3 s2 128->128 @160", 128, 160, 128, 2, 1),
            ("s head 3x3 128->64 @80", 128, 80, 64, 1, 1),
            ("s head 3x3 64->64 @80", 64, 80, 64, 1, 1),
            ("s c3k 3x3 64->64 @80", 64, 80, 64, 1, 4),
            ("s 1x1 256->256 @80", 256, 80, 256, 1, 2),
            ("s 1x1 128->128 @160", 128, 160, 128, 1, 2),
        ]);
    }
    for prec in precisions.split(',') {
        let (dtype, tc) = match prec.trim() {
            "f32" => (DType::F32, false),
            "f16" => (DType::F16, false),
            "f16tc" => (DType::F16, true),
            p => panic!("FOLO_BENCH_PRECISION: f32, f16 or f16tc, not {p}"),
        };
        if dtype == DType::F16 && !ctx.caps().shader_f16 || tc && !ctx.caps().coop_f16 {
            println!("{prec}: not available on this adapter");
            continue;
        }
        ctx.set_tensor_cores(tc);
        println!("\n{prec}, batch 16\n{:<36} {:>3} {:>9} {:>8}", "case", "x", "us", "TFLOPS");
        let mut total = 0.0;
        for &(name, c_in, size, c_out, stride, times) in &cases {
            let k = if name.contains("1x1") { 1 } else { 3 };
            let d = Conv2dDesc {
                n: 16,
                c_in,
                h: size,
                w: size,
                c_out,
                groups: 1,
                win: Window2d::square(k, stride, k / 2),
                act: UnaryOp::Silu,
                dtype,
            };
            let flops = d.flops().unwrap();
            let row = |label: &str, secs: f64| {
                println!("{label:<40} {:>9.1} {:>8.1}", secs * 1e6, flops / secs / 1e12)
            };
            let secs = bench(&ctx, &d, ConvPlan::default());
            total += secs * times as f64;
            println!("{name:<36} {times:>3} {:>9.1} {:>8.1}", secs * 1e6, flops / secs / 1e12);
            if std::env::var("FOLO_CONV_GEMM").is_ok() && !tc {
                row("    same-size plain GEMM", bench_gemm(&ctx, &d));
            }
            if tune && !tc {
                for c in [
                    TileConfig::LARGE,
                    TileConfig::MEDIUM,
                    TileConfig::SMALL,
                    TileConfig::ROWS32,
                    TileConfig::ROWS16,
                ] {
                    for splits in [1, 2, 3, 4, 6, 8] {
                        let s = bench(&ctx, &d, ConvPlan { tiles: Some(c), splits: Some(splits) });
                        row(&format!("    {}x{}x{} split {splits}", c.bm, c.bn, c.bk), s);
                    }
                }
            }
            if tune && tc {
                for c in [
                    CoopConfig::C128X128,
                    CoopConfig::C64X128,
                    CoopConfig::C64X64,
                    CoopConfig::C32X128,
                    CoopConfig::C16X256,
                ] {
                    let s = bench_with(&ctx, &d, |x, w, b, y| {
                        coop::conv2d(&ctx, &d, d.dtype, x, w, Some(b), y, Some(c)).unwrap();
                    });
                    row(&format!("    tc {}x{}x{}", c.bm, c.bn, c.bk), s);
                }
                for splits in [1, 2, 3, 4, 6, 8] {
                    let s = bench(&ctx, &d, ConvPlan { tiles: None, splits: Some(splits) });
                    row(&format!("    split {splits}"), s);
                }
            }
        }
        println!("{:<36} {:>3} {:>9.1}", "sum (x occurrences)", "", total * 1e6);
    }
}

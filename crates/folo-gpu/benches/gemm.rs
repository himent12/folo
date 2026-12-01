//! GEMM throughput (GFLOPS) across square, transposed, batched, f16, and tensor-core variants.

mod common;

use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::gemm::{self, GemmDesc, TileConfig};
use folo_gpu::{DType, GpuContext};

fn rand_bytes(n: usize, seed: u64, dtype: DType) -> Vec<u8> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    match dtype {
        DType::F32 => bytemuck::cast_slice(&vals).to_vec(),
        DType::F16 => vals.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect(),
    }
}

#[derive(Clone, Copy)]
enum Path {
    Auto,
    Tiles(TileConfig),
    Coop(Option<CoopConfig>),
}

fn bench_path(ctx: &GpuContext, d: &GemmDesc, path: Path) -> f64 {
    let (ar, ac) = if d.trans_a { (d.k, d.m) } else { (d.m, d.k) };
    let (br, bc) = if d.trans_b { (d.n, d.k) } else { (d.k, d.n) };
    let batch = d.batch.0 * d.batch.1;
    let a = ctx.upload(&rand_bytes(ar * ac * batch, 1, d.dtype)).unwrap();
    let b = ctx.upload(&rand_bytes(br * bc * batch, 2, d.dtype)).unwrap();
    let c = ctx.alloc((d.m * d.n * batch * d.dtype.size()) as u64).unwrap();
    let secs = common::time_ctx(ctx, 0.15, 3, 1, 3, 200, || match path {
        Path::Tiles(cfg) => gemm::gemm_with_config(ctx, d, a.raw(), b.raw(), None, c.raw(), cfg).unwrap(),
        Path::Auto => gemm::gemm(ctx, d, a.raw(), b.raw(), None, c.raw()).unwrap(),
        Path::Coop(cfg) => {
            coop::gemm(ctx, d, d.dtype, a.raw(), b.raw(), None, c.raw(), cfg).unwrap();
        }
    });
    d.flops() / secs / 1e9
}

fn main() {
    let Some(ctx) = common::init_ctx("GEMM") else { return };
    if std::env::var("FOLO_GEMM_TUNE").is_ok() {
        let cfgs = [
            TileConfig { bm: 128, bn: 128, bk: 16, tm: 8, tn: 8 },
            TileConfig { bm: 128, bn: 128, bk: 8, tm: 8, tn: 8 },
            TileConfig { bm: 64, bn: 128, bk: 16, tm: 4, tn: 8 },
            TileConfig { bm: 128, bn: 256, bk: 16, tm: 8, tn: 16 },
            TileConfig { bm: 256, bn: 128, bk: 16, tm: 16, tn: 8 },
            TileConfig { bm: 256, bn: 128, bk: 8, tm: 16, tn: 8 },
            TileConfig { bm: 64, bn: 64, bk: 16, tm: 4, tn: 4 },
            TileConfig { bm: 64, bn: 64, bk: 32, tm: 4, tn: 4 },
            TileConfig { bm: 64, bn: 32, bk: 16, tm: 4, tn: 4 },
            TileConfig { bm: 32, bn: 32, bk: 16, tm: 4, tn: 4 },
        ];
        for &n in &[512usize, 768, 1024, 2048, 4096] {
            let d = GemmDesc::new(n, n, n, false, false, 1);
            for cfg in cfgs {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    bench_path(&ctx, &d, Path::Tiles(cfg))
                })) {
                    Ok(g) => println!("{n:>5} {cfg:?} {g:>8.0}"),
                    Err(_) => println!("{n:>5} {cfg:?} failed"),
                }
            }
        }
        return;
    }
    let only_sq = std::env::args().any(|a| a == "--square");
    println!("{:<34} {:>10}", "case", "GFLOPS");
    let row = |name: &str, g: f64| println!("{name:<34} {g:>10.0}");
    for &n in &[512usize, 1024, 2048, 4096] {
        let d = GemmDesc::new(n, n, n, false, false, 1);
        row(&format!("sgemm {n}x{n}x{n}"), bench_path(&ctx, &d, Path::Auto));
        if std::env::var("FOLO_GEMM_CFG").is_ok() {
            for (name, cfg) in [("large", TileConfig::LARGE), ("small", TileConfig::SMALL)] {
                row(&format!("  {name} tiles"), bench_path(&ctx, &d, Path::Tiles(cfg)));
            }
        }
    }
    if only_sq {
        return;
    }
    for (ta, tb) in [(true, false), (false, true), (true, true)] {
        let d = GemmDesc::new(2048, 2048, 2048, ta, tb, 1);
        let name = format!("sgemm 2048 {}{}", if ta { "A^T" } else { "A" }, if tb { "·B^T" } else { "·B" });
        row(&name, bench_path(&ctx, &d, Path::Auto));
    }
    row(
        "sgemm 1000 (unaligned)",
        bench_path(&ctx, &GemmDesc::new(1000, 1000, 1000, false, false, 1), Path::Auto),
    );
    row("batched 64 x 256^3", bench_path(&ctx, &GemmDesc::new(256, 256, 256, false, false, 64), Path::Auto));
    if ctx.caps().shader_f16 {
        let tc = ctx.tensor_cores();
        ctx.set_tensor_cores(false);
        for &n in &[1024usize, 2048, 4096] {
            let mut d = GemmDesc::new(n, n, n, false, false, 1);
            d.dtype = DType::F16;
            row(&format!("hgemm (f16 io, f32 acc) {n}"), bench_path(&ctx, &d, Path::Auto));
        }
        ctx.set_tensor_cores(tc);
    }
    if !ctx.caps().coop_f16 {
        println!("tensor cores: {}", ctx.tensor_cores_status());
        return;
    }
    for &n in &[512usize, 1024, 2048, 4096] {
        let mut d = GemmDesc::new(n, n, n, false, false, 1);
        d.dtype = DType::F16;
        row(&format!("tensor-core hgemm {n}"), bench_path(&ctx, &d, Path::Coop(None)));
        if std::env::var("FOLO_GEMM_TUNE").is_ok() {
            for cfg in [CoopConfig::C128X128, CoopConfig::C64X128, CoopConfig::C64X64, CoopConfig::C32X128] {
                row(
                    &format!("  {}x{}x{}", cfg.bm, cfg.bn, cfg.bk),
                    bench_path(&ctx, &d, Path::Coop(Some(cfg))),
                );
            }
        }
    }
    for (ta, tb) in [(true, false), (false, true), (true, true)] {
        let mut d = GemmDesc::new(2048, 2048, 2048, ta, tb, 1);
        d.dtype = DType::F16;
        let name =
            format!("tensor-core 2048 {}{}", if ta { "A^T" } else { "A" }, if tb { "·B^T" } else { "·B" });
        row(&name, bench_path(&ctx, &d, Path::Coop(None)));
    }
}

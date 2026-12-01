//! Memory-bound kernels: effective bandwidth in GB/s (`cargo bench -p folo-gpu --bench elementwise`).

mod common;

use folo_gpu::kernels::{elementwise, layout, optim, reduce};
use folo_gpu::{BinaryOp, DType, UnaryOp};

fn main() {
    let Some(ctx) = common::init_ctx("elementwise") else { return };
    let n = 1 << 26; // 64 Mi f32 = 256 MiB
    let bytes = (n * 4) as f64;
    let (a, b, c) = (
        common::alloc_zeroed(&ctx, DType::F32.bytes(n)),
        common::alloc_zeroed(&ctx, DType::F32.bytes(n)),
        ctx.alloc(DType::F32.bytes(n)).unwrap(),
    );
    let bias = common::alloc_zeroed(&ctx, 4 * 256);
    println!("{:<44} {:>9} {:>9}", "case (64 Mi f32)", "ms", "GB/s");
    let run = |name: &str, traffic: f64, f: &mut dyn FnMut()| {
        let secs = common::time_ctx(&ctx, 0.15, 3, 1, 3, 500, f);
        println!("{name:<44} {:>9.3} {:>9.0}", secs * 1e3, traffic / secs / 1e9);
    };
    run("buffer copy (reference)", 2.0 * bytes, &mut || ctx.copy(a.raw(), 0, c.raw(), 0, bytes as u64));
    for op in [UnaryOp::Relu, UnaryOp::Silu, UnaryOp::Exp] {
        run(&format!("unary {op:?}"), 2.0 * bytes, &mut || {
            elementwise::unary(&ctx, op, a.raw(), c.raw(), n).unwrap();
        });
    }
    run("unary Relu, odd length (scalar path)", 2.0 * bytes, &mut || {
        elementwise::unary(&ctx, UnaryOp::Relu, a.raw(), c.raw(), n - 1).unwrap();
    });
    let (shape, x_shape, b_shape) = ([n], [8, 256, 128, 256], [1, 256, 1, 1]);
    run("binary add, same shape", 3.0 * bytes, &mut || {
        elementwise::binary(&ctx, BinaryOp::Add, a.raw(), &shape, b.raw(), &shape, c.raw()).unwrap();
    });
    run("binary mul, [8,256,128,256] * [1,256,1,1]", 2.0 * bytes, &mut || {
        elementwise::binary(&ctx, BinaryOp::Mul, a.raw(), &x_shape, bias.raw(), &b_shape, c.raw()).unwrap();
    });
    run("bias + SiLU (NCHW)", 2.0 * bytes, &mut || {
        elementwise::bias_act(&ctx, a.raw(), Some(bias.raw()), c.raw(), n, 256, 128 * 256, UnaryOp::Silu)
            .unwrap();
    });
    run("sum over last dim (65536 x 1024)", bytes, &mut || {
        reduce::reduce(&ctx, reduce::ReduceOp::Sum, a.raw(), c.raw(), 1 << 16, 1024, 1).unwrap();
    });
    run("sum over middle dim (64 x 1024 x 1024)", bytes, &mut || {
        reduce::reduce(&ctx, reduce::ReduceOp::Sum, a.raw(), c.raw(), 64, 1024, 1024).unwrap();
    });
    run("max over middle dim (64 x 1024 x 1024)", bytes, &mut || {
        reduce::reduce(&ctx, reduce::ReduceOp::Max, a.raw(), c.raw(), 64, 1024, 1024).unwrap();
    });
    run("sum over middle dim split (4x16384x1024)", bytes, &mut || {
        reduce::reduce_split(&ctx, reduce::ReduceOp::Sum, a.raw(), c.raw(), 4, 16384, 1024, DType::F32)
            .unwrap();
    });
    run("softmax rows (65536 x 1024)", 2.0 * bytes, &mut || {
        reduce::softmax(&ctx, a.raw(), c.raw(), 1 << 16, 1024, false).unwrap();
    });
    run("permute NCHW -> NHWC [8,256,128,256]", 2.0 * bytes, &mut || {
        layout::permute(&ctx, a.raw(), c.raw(), &x_shape, &[0, 2, 3, 1], DType::F32).unwrap();
    });
    run("permute generic [1,0,3,2]", 2.0 * bytes, &mut || {
        layout::permute(&ctx, a.raw(), c.raw(), &x_shape, &[1, 0, 3, 2], DType::F32).unwrap();
    });
    run("concat half of 8 rows", bytes, &mut || {
        layout::copy_rows(&ctx, a.raw(), c.raw(), 8, n / 16, n / 8, n / 16, DType::F32).unwrap();
    });
    run("upsample 2x (1024 planes 128 -> 256)", bytes / 4.0 + bytes, &mut || {
        layout::upsample_nearest2d(&ctx, a.raw(), c.raw(), 1024, 128, 128, 256, 256, DType::F32).unwrap();
    });

    let on = 1usize << 24;
    let obytes = (on * 4) as f64;
    let d = common::alloc_zeroed(&ctx, DType::F32.bytes(on));
    let flag = common::alloc_zeroed(&ctx, 4);
    let f1 = ctx.upload(bytemuck::cast_slice(&[0.5f32])).unwrap();
    let f2 = ctx.upload(bytemuck::cast_slice(&[2.0f32])).unwrap();
    let adamw = common::adamw_sample();
    run("adamw step (16 Mi f32)", 7.0 * obytes, &mut || {
        optim::optimizer_step(&ctx, &adamw, a.raw(), b.raw(), Some(c.raw()), Some(d.raw()), on).unwrap();
    });
    run("unscale_check (16 Mi f32)", 2.0 * obytes, &mut || {
        optim::unscale_check(&ctx, a.raw(), on, 0.5, flag.raw()).unwrap();
    });

    let chunk_n = on / 16;
    let mk16 = || (0..16).map(|_| common::alloc_zeroed(&ctx, DType::F32.bytes(chunk_n))).collect::<Vec<_>>();
    let (many_p, many_g, many_s0, many_s1) = (mk16(), mk16(), mk16(), mk16());
    let items: Vec<_> = (0..16)
        .map(|i| optim::ManyItem {
            p: many_p[i].raw(),
            g: many_g[i].raw(),
            s0: Some(many_s0[i].raw()),
            s1: Some(many_s1[i].raw()),
            n: chunk_n,
        })
        .collect();
    let xs: Vec<_> = many_p.iter().map(|b| (b.raw(), chunk_n)).collect();
    let part = ctx.alloc(DType::F32.bytes(optim::norm_partials_len(&[chunk_n; 16]))).unwrap();
    run("adamw step many (16 x 1 Mi f32)", 7.0 * obytes, &mut || {
        optim::optimizer_step_many(&ctx, &adamw, &items).unwrap();
    });
    run("unscale_check_many (16 x 1 Mi f32)", 2.0 * obytes, &mut || {
        optim::unscale_check_many(&ctx, &xs, 0.5, flag.raw()).unwrap();
    });
    run("scale_many (16 x 1 Mi f32)", 2.0 * obytes, &mut || {
        optim::scale_many(&ctx, &xs, f1.raw(), f2.raw()).unwrap();
    });
    run("norm_partials_many sq (16 x 1 Mi f32)", obytes, &mut || {
        optim::norm_partials_many(&ctx, optim::NormPartial::ScaledSquares, &xs, Some(f1.raw()), part.raw())
            .unwrap();
    });
}

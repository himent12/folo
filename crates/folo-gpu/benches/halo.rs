//! Compare the default 3×3 inference path to the ordinary implicit GEMM.
//! Run with cargo bench -p folo-gpu --bench halo.
#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_gpu::kernels::conv::{Conv2dDesc, ConvInput, conv2d_input, conv2d_input_add};
    use folo_gpu::kernels::pooling::Window2d;
    use folo_gpu::{GpuTensor, UnaryOp};

    let Some(ctx) = common::init_ctx("halo") else { return };
    ctx.set_tensor_cores(false);
    assert!(folo_core::is_grad_enabled());
    let batches: Vec<usize> = std::env::var("FOLO_BENCH_BATCHES")
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![1]);
    let only_folos = common::env_flag("FOLO_HALO_FOLOS");
    for &dtype in common::dtypes(&ctx) {
        for &batch in &batches {
            println!("storage {dtype:?}, batch {batch}, median us per conv");
            let flow = [
                (64, 64, 64, 64, false),
                (64, 64, 64, 64, true),
                (128, 64, 64, 64, false),
                (64, 64, 96, 320, true),
                (128, 64, 96, 320, false),
                (96, 96, 48, 160, true),
                (192, 96, 48, 160, false),
                (128, 128, 48, 160, true),
                (256, 128, 48, 160, false),
                (64, 64, 192, 640, true),
                (128, 64, 192, 640, false),
                (128, 128, 24, 160, true),
                (256, 128, 24, 160, false),
                (32, 32, 64, 64, true),
                (64, 32, 128, 128, false),
                (32, 32, 256, 256, true),
                // Controls: small grid, incomplete strip and a split within a packet.
                (96, 96, 32, 32, false),
                (64, 64, 80, 80, false),
                (64, 64, 64, 320, false),
            ];
            let image = [
                (3, 16, 320, 320, 2),
                (3, 16, 192, 320, 2),
                (3, 16, 576, 576, 2),
                (16, 32, 160, 160, 2),
                (16, 32, 96, 160, 2),
                (16, 32, 288, 288, 2),
                (64, 64, 80, 80, 2),
                (64, 64, 48, 80, 2),
                (64, 64, 104, 104, 2),
                (16, 8, 160, 160, 1),
                (8, 16, 160, 160, 1),
                (16, 8, 96, 160, 1),
                (8, 16, 96, 160, 1),
                (16, 8, 288, 288, 1),
                (8, 16, 288, 288, 1),
                (32, 16, 80, 80, 1),
                (16, 32, 80, 80, 1),
                (32, 32, 24, 40, 1),
                (32, 32, 40, 40, 1),
                (64, 32, 40, 40, 1),
                (32, 64, 40, 40, 1),
                (64, 64, 40, 40, 1),
                (64, 64, 80, 80, 1),
                // Controls outside the dispatch range.
                (32, 32, 52, 52, 1),
                (64, 64, 144, 144, 2),
            ];
            let folos = [
                // folo-s / folo2-s-plus 3x3 shapes
                (32, 64, 160, 160, 2),
                (32, 32, 160, 160, 1),
                (64, 128, 80, 80, 2),
                (64, 64, 80, 80, 1),
                (128, 32, 80, 80, 1),
                (128, 64, 80, 80, 1),
                (256, 256, 40, 40, 2),
                (128, 128, 40, 40, 2),
                (128, 128, 40, 40, 1),
                (256, 32, 40, 40, 1),
                (256, 64, 40, 40, 1),
                (256, 384, 20, 20, 2),
                (256, 256, 20, 20, 2),
                (192, 192, 20, 20, 1),
                (384, 32, 20, 20, 1),
                (384, 64, 20, 20, 1),
                (32, 32, 20, 20, 1),
                (64, 64, 20, 20, 1),
                // v1 shapes for batch check
                (3, 16, 320, 320, 2),
                (16, 32, 160, 160, 2),
                (16, 8, 160, 160, 1),
                (8, 16, 160, 160, 1),
                (64, 64, 80, 80, 2),
            ];
            let cases: Vec<_> = if only_folos {
                folos.into_iter().map(|(ci, co, h, w, s)| (ci, co, h, w, s, false, UnaryOp::Silu)).collect()
            } else {
                flow.into_iter()
                    .map(|(ci, co, h, w, res)| (ci, co, h, w, 1, res, UnaryOp::Identity))
                    .chain(image.into_iter().map(|(ci, co, h, w, s)| (ci, co, h, w, s, false, UnaryOp::Silu)))
                    .chain(
                        folos[..18]
                            .iter()
                            .copied()
                            .map(|(ci, co, h, w, s)| (ci, co, h, w, s, false, UnaryOp::Silu)),
                    )
                    .collect()
            };
            for (ci, co, oh, ow, stride, residual, act) in cases {
                let (h, w) = (oh * stride, ow * stride);
                let d = Conv2dDesc {
                    n: batch,
                    c_in: ci,
                    c_out: co,
                    h,
                    w,
                    groups: 1,
                    win: Window2d::square(3, stride, 1),
                    act,
                    dtype,
                };
                let mut rng = folo_core::rng::Rng::seed(91477);
                let (x, weight, bias) = (
                    common::upload_rand(&ctx, batch * ci * h * w, dtype, &mut rng),
                    common::upload_rand(&ctx, co * ci * 9, dtype, &mut rng),
                    common::upload_rand(&ctx, co, dtype, &mut rng),
                );
                let res = residual.then(|| common::upload_rand(&ctx, batch * co * oh * ow, dtype, &mut rng));
                let y = GpuTensor::empty(&ctx, &[batch, co, oh * ow], dtype).unwrap();
                let at = ConvInput { offset: 0, n_stride: ci * h * w };
                let run = |automatic| {
                    let _guard = if automatic { Some(folo_core::no_grad()) } else { None };
                    let (input, wt, b) = ((x.raw(), at), weight.raw(), Some(bias.raw()));
                    if let Some(r) = &res {
                        conv2d_input_add(&ctx, &d, input, wt, b, r.raw(), y.raw()).unwrap();
                    } else {
                        conv2d_input(&ctx, &d, input, wt, b, y.raw(), None).unwrap();
                    }
                };
                ctx.trace_begin();
                run(true);
                let ops = ctx.trace_end();
                let path =
                    if ops.iter().any(|op| op.name.starts_with("conv_halo")) { "halo" } else { "base" };
                let (old, new, delta) = common::conv_pair(&ctx, &y, run);
                assert_eq!(delta, 0.);
                println!(
                    "{path} b{batch} {ci}->{co} {oh}x{ow} s{stride} {act:?} residual={residual} {old:.3} {new:.3} {:.3}x  max abs {delta:e}",
                    old / new
                );
            }
        }
    }
}

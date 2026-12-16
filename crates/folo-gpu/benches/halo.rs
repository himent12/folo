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
    for &dtype in common::dtypes(&ctx) {
        println!("storage {dtype:?}, batch 1, median us per conv, 9 alternating pairs");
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
            // Controls: small grid, incomplete strip and a split within a packet.
            (96, 96, 32, 32, false),
            (64, 64, 80, 80, false),
            (64, 64, 64, 320, false),
        ];
        // Detector rows specify the output grid. The RGB stem, downsamplers
        // and paired bottleneck projections run at several resolutions.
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
            (128, 128, 40, 40, 2),
        ];
        let cases = flow
            .map(|(ci, co, h, w, res)| (ci, co, h, w, 1, res, UnaryOp::Identity))
            .into_iter()
            .chain(image.map(|(ci, co, h, w, s)| (ci, co, h, w, s, false, UnaryOp::Silu)));
        for (ci, co, oh, ow, stride, residual, act) in cases {
            let (h, w) = (oh * stride, ow * stride);
            let d = Conv2dDesc {
                n: 1,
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
            let mut upload = |n| {
                let data = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.25).collect::<Vec<_>>();
                GpuTensor::from_slice(&ctx, &data, &[n]).unwrap().to_dtype(dtype).unwrap()
            };
            let x = upload(ci * h * w);
            let weight = upload(co * ci * 9);
            let bias = upload(co);
            let res = residual.then(|| upload(co * oh * ow));
            let y = GpuTensor::empty(&ctx, &[co, oh * ow], dtype).unwrap();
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
            let path = if ops.iter().any(|op| op.name.starts_with("conv_halo")) { "halo" } else { "base" };
            let (old, new, delta) = common::conv_pair(&ctx, &y, run);
            assert_eq!(delta, 0.);
            println!(
                "{path} {ci}->{co} {oh}x{ow} s{stride} {act:?} residual={residual} {old:.3} {new:.3} {:.3}x  max abs {delta:e}",
                old / new
            );
        }
    }
}

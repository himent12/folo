//! Run the default 3×3 dispatch and an explicit conventional tile on the
//! same device buffers. `cargo bench -p folo-gpu --bench spatial`.
#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_gpu::kernels::conv::{Conv2dDesc, conv2d_with_config};
    use folo_gpu::kernels::gemm::{GemmDesc, pick_config_conv};
    use folo_gpu::kernels::pooling::Window2d;
    use folo_gpu::{
        GpuTensor,
        UnaryOp::{Identity, Silu},
    };
    let Some(ctx) = common::init_ctx("spatial") else { return };
    ctx.set_tensor_cores(false);
    let _ng = folo_core::no_grad();
    for &dtype in common::dtypes(&ctx) {
        println!("storage {dtype:?}, batch 1, median us per conv, 9 alternating pairs");
        for (ci, m, h, w, act) in [
            (16, 16, 80, 80, Silu),
            (32, 32, 80, 80, Silu),
            (32, 32, 40, 40, Silu),
            (64, 32, 40, 40, Silu),
            (64, 64, 40, 40, Silu),
            (64, 64, 20, 20, Silu),
            (64, 64, 15, 20, Silu),
            (64, 64, 30, 30, Silu),
            (32, 32, 60, 60, Silu),
            (64, 64, 80, 80, Silu),
            (32, 32, 64, 64, Identity),
            (64, 64, 32, 32, Identity),
            (96, 96, 16, 16, Identity),
            (128, 128, 8, 8, Identity),
            (64, 64, 24, 80, Identity),
            (128, 128, 12, 40, Identity),
            (256, 256, 8, 8, Identity),
            (64, 64, 48, 160, Identity),
        ] {
            let d = Conv2dDesc {
                n: 1,
                c_in: ci,
                c_out: m,
                h,
                w,
                groups: 1,
                win: Window2d::square(3, 1, 1),
                dtype,
                act,
            };
            let g = GemmDesc {
                dtype,
                act,
                bias: folo_gpu::kernels::gemm::GemmBias::Row,
                ..GemmDesc::new(m, h * w, ci * 9, false, false, 1)
            };
            let base = pick_config_conv(&ctx, &g);
            let mut rng = folo_core::rng::Rng::seed(912);
            let mut upload = |n| {
                let data = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.25).collect::<Vec<_>>();
                GpuTensor::from_slice(&ctx, &data, &[n]).unwrap().to_dtype(dtype).unwrap()
            };
            let (x, a, b) = (upload(h * w * ci), upload(ci * 9 * m), upload(m));
            let y = GpuTensor::empty(&ctx, &[m, h * w], dtype).unwrap();
            let (old, auto, delta) = common::conv_pair(&ctx, &y, |automatic| {
                let cfg = (!automatic).then_some(base);
                conv2d_with_config(&ctx, &d, x.raw(), a.raw(), Some(b.raw()), y.raw(), cfg).unwrap();
            });
            assert_eq!(delta, 0.);
            println!(
                "{act:?} {h}x{w} {ci}->{m}  {old:8.3}  {auto:8.3}  {:.3}x  max abs {delta:e}",
                old / auto
            );
        }
    }
}

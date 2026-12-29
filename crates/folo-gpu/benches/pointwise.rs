//! Time the old convolution tiles and the automatic pointwise dispatch on
//! the same FOLO-n feature sizes. Run with `cargo bench -p folo-gpu --bench pointwise`.
//! Uses F32 and, when available, portable F16 storage. Both accumulate in F32.
//! Set `FOLO_BENCH_P5=1` to compare small maps with the previous NVIDIA Vulkan dispatch.

#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_gpu::kernels::conv::{Conv2dDesc, conv2d_with_config};
    use folo_gpu::kernels::gemm::{GemmBias, GemmDesc, TileConfig, pick_config_conv};
    use folo_gpu::kernels::gemm_cat::{CatPart, gemm_cat};
    use folo_gpu::kernels::pooling::Window2d;
    use folo_gpu::{DType, GpuContext, GpuTensor, UnaryOp};

    let Ok(ctx) = GpuContext::new() else {
        eprintln!("No GPU available");
        return;
    };
    let _ng = folo_core::no_grad();
    ctx.set_tensor_cores(false);
    println!("{}", ctx.summary());
    let ordinary = [
        ("pool", 20, 20, 256, &[128, 128, 128, 128][..]),
        ("neck", 20, 20, 256, &[256, 128]),
        ("neck rectangle", 12, 20, 256, &[256, 128]),
        ("neck 960", 30, 30, 256, &[256, 128]),
        ("neck 1280", 40, 40, 256, &[256, 128]),
        ("projection", 20, 20, 128, &[256]),
        ("up + skip", 40, 40, 128, &[256, 128]),
        ("up + skip", 80, 80, 64, &[128, 64]),
        ("s p5 cv1", 20, 20, 384, &[384]),
        ("s p5 cv2", 20, 20, 384, &[384, 192, 192]),
        ("s p5 out5", 20, 20, 384, &[256, 384]),
        ("s p4 td4", 40, 40, 256, &[384, 256]),
        ("s v1 p5", 20, 20, 512, &[512]),
        ("s v1 sppf", 20, 20, 512, &[256, 256, 256, 256]),
    ];
    let p5 = common::env_flag("FOLO_BENCH_P5");
    let cases: Vec<_> = if p5 {
        if ctx.summary().vendor != 0x10de
            || ctx.summary().backend != "Vulkan"
            || ctx.caps().max_workgroup_storage < 16896
        {
            println!("P5 comparison requires NVIDIA Vulkan with at least 16896 bytes of workgroup storage");
            return;
        }
        use UnaryOp::{Identity, Silu};
        [12, 20]
            .into_iter()
            .flat_map(|h| {
                [
                    ("qkv", h, 20, 256, &[128][..], Identity),
                    ("proj", h, 20, 128, &[128], Identity),
                    ("ffn", h, 20, 128, &[256], Identity),
                    ("box", h, 20, 64, &[64], Identity),
                    ("sppf", h, 20, 256, &[512], Silu),
                    ("neck", h, 20, 256, &[256, 128], Silu),
                    ("bypass", h, 20, 64, &[128], Silu),
                    ("p5", h, 20, 256, &[256], Silu),
                    ("merge", h, 20, 128, &[64, 64], Silu),
                ]
            })
            .collect()
    } else {
        ordinary.into_iter().map(|(name, h, w, m, sizes)| (name, h, w, m, sizes, UnaryOp::Silu)).collect()
    };
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        println!("storage {dtype:?}, batch 1, median us per projection, 9 alternating pairs");
        for &(name, h, w, m, sizes, act) in &cases {
            let (n, k) = (h * w, sizes.iter().sum());
            let g = GemmDesc { act, bias: GemmBias::Row, dtype, ..GemmDesc::new(m, n, k, false, false, 1) };
            let desc = Conv2dDesc {
                n: 1,
                c_in: k,
                h,
                w,
                c_out: m,
                groups: 1,
                win: Window2d::square(1, 1, 0),
                act: g.act,
                dtype,
            };
            let mut rng = folo_core::rng::Rng::seed(771);
            let (a, bias) = (
                common::upload_rand(&ctx, m * k, dtype, &mut rng),
                common::upload_rand(&ctx, m, dtype, &mut rng),
            );
            let buffers: Vec<_> =
                sizes.iter().map(|&size| common::upload_rand(&ctx, size * n, dtype, &mut rng)).collect();
            let parts: Vec<_> = buffers
                .iter()
                .zip(sizes)
                .map(|(b, &rows)| CatPart { buf: b.raw(), rows, offset: 0, outer: rows * n })
                .collect();
            let out = GpuTensor::empty(&ctx, &[m, n], dtype).unwrap();
            let base = if p5 && act == UnaryOp::Silu && k >= 128 {
                TileConfig { bm: 32, bn: 32, bk: 32, tm: 4, tn: 4 }
            } else {
                pick_config_conv(&ctx, &g)
            };
            let dispatch = |automatic: bool| {
                let cfg = (!automatic).then_some(base);
                if parts.len() == 1 {
                    conv2d_with_config(&ctx, &desc, parts[0].buf, a.raw(), Some(bias.raw()), out.raw(), cfg)
                        .unwrap();
                } else {
                    gemm_cat(&ctx, &g, a.raw(), &parts, Some(bias.raw()), out.raw(), cfg).unwrap();
                }
            };
            let (old, auto, max_err) = common::conv_pair(&ctx, &out, dispatch);
            assert_eq!(max_err, 0.);
            println!(
                "{name:<15} {h}x{w} {k}->{m}  {old:8.3}  {auto:8.3}  {:.3}x  max abs {max_err:e}",
                old / auto
            );
        }
    }
}

//! Time the old convolution tiles and the automatic pointwise dispatch on
//! the same FOLO-n feature sizes. Run with `cargo bench -p folo-gpu --bench pointwise`.
//! Uses F32 and, when available, portable F16 storage. Both accumulate in F32.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_gpu::kernels::conv::{Conv2dDesc, conv2d_with_config};
    use folo_gpu::kernels::gemm::{GemmBias, GemmDesc, pick_config_conv};
    use folo_gpu::kernels::gemm_cat::{CatPart, gemm_cat};
    use folo_gpu::kernels::pooling::Window2d;
    use folo_gpu::{DType, GpuContext, GpuTensor, UnaryOp};
    use std::time::Instant;

    let Ok(ctx) = GpuContext::new() else {
        eprintln!("No GPU available");
        return;
    };
    let _ng = folo_core::no_grad();
    ctx.set_tensor_cores(false);
    println!("{}", ctx.summary());
    let cases = [
        ("pool", 20, 20, 256, &[128, 128, 128, 128][..]),
        ("neck", 20, 20, 256, &[256, 128]),
        ("neck rectangle", 12, 20, 256, &[256, 128]),
        ("neck 960", 30, 30, 256, &[256, 128]),
        ("neck 1280", 40, 40, 256, &[256, 128]),
        ("projection", 20, 20, 128, &[256]),
        ("up + skip", 40, 40, 128, &[256, 128]),
        ("up + skip", 80, 80, 64, &[128, 64]),
    ];
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        println!("storage {dtype:?}, batch 1, median us per projection, 9 alternating pairs");
        for (name, h, w, m, sizes) in cases {
            let (n, k) = (h * w, sizes.iter().sum());
            let g = GemmDesc {
                act: UnaryOp::Silu,
                bias: GemmBias::Row,
                dtype,
                ..GemmDesc::new(m, n, k, false, false, 1)
            };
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
            let mut seed = 771_u32;
            let mut upload = |len| {
                let data = (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        ((seed >> 8) as f32 / 16_777_216. - 0.5) * 0.25
                    })
                    .collect::<Vec<_>>();
                GpuTensor::from_slice(&ctx, &data, &[len]).unwrap().to_dtype(dtype).unwrap()
            };
            let a = upload(m * k);
            let bias = upload(m);
            let buffers: Vec<_> = sizes.iter().map(|&size| upload(size * n)).collect();
            let parts: Vec<_> = buffers
                .iter()
                .zip(sizes)
                .map(|(b, &rows)| CatPart { buf: b.raw(), rows, offset: 0, outer: rows * n })
                .collect();
            let out = GpuTensor::empty(&ctx, &[m, n], dtype).unwrap();
            let base = pick_config_conv(&ctx, &g);
            let dispatch = |automatic: bool| {
                let cfg = (!automatic).then_some(base);
                if parts.len() == 1 {
                    conv2d_with_config(&ctx, &desc, parts[0].buf, a.raw(), Some(bias.raw()), out.raw(), cfg)
                        .unwrap();
                } else {
                    gemm_cat(&ctx, &g, a.raw(), &parts, Some(bias.raw()), out.raw(), cfg).unwrap();
                }
            };
            dispatch(false);
            let expected = out.to_vec().unwrap();
            dispatch(true);
            let got = out.to_vec().unwrap();
            let mut max_err = 0.0_f32;
            for (x, y) in expected.into_iter().zip(got) {
                assert!(x.is_finite() && y.is_finite());
                max_err = max_err.max((x - y).abs());
            }
            let mut samples = [[0.0_f64; 2]; 9];
            const REPEATS: usize = 128;
            for (i, pair) in samples.iter_mut().enumerate() {
                for j in 0..2 {
                    let mode = (i + j) % 2;
                    for _ in 0..8 {
                        dispatch(mode == 1);
                    }
                    ctx.sync().unwrap();
                    let now = Instant::now();
                    for _ in 0..REPEATS {
                        dispatch(mode == 1);
                    }
                    ctx.sync().unwrap();
                    pair[mode] = now.elapsed().as_secs_f64() * 1e6 / REPEATS as f64;
                }
            }
            let [old, auto] = [0, 1].map(|mode| {
                let mut x = samples.map(|pair| pair[mode]);
                x.sort_by(f64::total_cmp);
                x[4]
            });
            println!(
                "{name:<15} {h}x{w} {k}->{m}  {old:8.3}  {auto:8.3}  {:.3}x  max abs {max_err:e}",
                old / auto
            );
        }
    }
}

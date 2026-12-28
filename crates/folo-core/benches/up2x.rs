//! Native F32 nearest-neighbor decoder projection versus the unfactored operation.
//! Run RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench up2x.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    use folo_core::{
        Tensor,
        cpu::{in_pool, try_project_up2x},
        no_grad,
        rng::Rng,
    };
    in_pool(|| {
        let (_guard, mut rng) = (no_grad(), Rng::seed(2316));
        println!("CPU F32, {} workers. Median microseconds over 11 pairs", rayon::current_num_threads());
        #[rustfmt::skip]
        let shapes = [
            (192, 128, 8, 8), (128, 96, 16, 16), (96, 64, 32, 32), (192, 128, 12, 40), (128, 96, 24, 80),
            (96, 64, 48, 160), (256, 128, 12, 20), (192, 128, 24, 80), (128, 96, 48, 160), (96, 64, 96, 320),
            (192, 128, 18, 32), (128, 96, 36, 64), (96, 64, 72, 128), (128, 64, 40, 80), (64, 32, 80, 160),
        ];
        for (c, o, h, w) in shapes {
            let (x, wt, bias) = (
                Tensor::randn([1, c, h, w], 0., 1., &mut rng),
                Tensor::randn([o, c, 3, 3], 0., 0.33 / (c as f32).sqrt(), &mut rng),
                Tensor::randn([o], 0., 0.1, &mut rng),
            );
            let run = |auto: bool| -> folo_core::Result<Tensor> {
                if auto {
                    Ok(try_project_up2x(&x, &wt, Some(&bias))?.expect("eligible"))
                } else {
                    x.conv2d_up2x(&wt, Some(&bias))
                }
            };
            let (a, b) = (run(false)?.to_vec::<f32>()?, run(true)?.to_vec::<f32>()?);
            assert_eq!(a.len(), b.len());
            let max = a.iter().zip(b).fold(0f32, |m, (x, y)| {
                assert!(x.is_finite() && y.is_finite());
                m.max((x - y).abs())
            });
            assert!(max < 3e-5, "max {max}");
            let [ta, tb] =
                common::paired_medians(11, 0, (100_000_000 / (o * c * h * w * 9)).clamp(1, 12), 1e6, run)?;
            println!("{c}x{o} {h}x{w} {ta:.1} {tb:.1} {:.2}x max {max:.2e}", ta / tb);
        }
        Ok(())
    })
}

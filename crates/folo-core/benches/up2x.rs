//! Native F32 nearest-neighbor decoder projection versus the unfactored operation.
//! Run RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench up2x.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    use folo_core::{
        Tensor,
        cpu::{in_pool, try_project_up2x},
        no_grad,
        rng::Rng,
    };
    use std::{hint::black_box, time::Instant};
    in_pool(|| {
        let _guard = no_grad();
        let mut rng = Rng::seed(2316);
        println!("CPU F32, {} workers. Median microseconds over 11 pairs", rayon::current_num_threads());
        for (c, o, h, w) in [
            (192, 128, 8, 8),
            (128, 96, 16, 16),
            (96, 64, 32, 32),
            (192, 128, 12, 40),
            (128, 96, 24, 80),
            (96, 64, 48, 160),
            (256, 128, 12, 20),
            (192, 128, 24, 80),
            (128, 96, 48, 160),
            (96, 64, 96, 320),
            (192, 128, 18, 32),
            (128, 96, 36, 64),
            (96, 64, 72, 128),
            (128, 64, 40, 80),
            (64, 32, 80, 160),
        ] {
            let x = Tensor::randn([1, c, h, w], 0., 1., &mut rng);
            let wt = Tensor::randn([o, c, 3, 3], 0., 0.33 / (c as f32).sqrt(), &mut rng);
            let bias = Tensor::randn([o], 0., 0.1, &mut rng);
            let run = |auto: bool| -> folo_core::Result<Tensor> {
                if auto {
                    Ok(try_project_up2x(&x, &wt, Some(&bias))?.expect("eligible"))
                } else {
                    x.conv2d_up2x(&wt, Some(&bias))
                }
            };
            let (a, b) = (run(false)?.to_vec::<f32>()?, run(true)?.to_vec::<f32>()?);
            assert_eq!(a.len(), b.len());
            let mut max = 0f32;
            for (x, y) in a.iter().zip(b) {
                assert!(x.is_finite() && y.is_finite());
                max = max.max((x - y).abs());
            }
            assert!(max < 3e-5, "max {max}");
            let mut times = [[0.; 2]; 11];
            let reps = (100000000 / (o * c * h * w * 9)).clamp(1, 12);
            for (i, pair) in times.iter_mut().enumerate() {
                for j in 0..2 {
                    let k = (i + j) % 2;
                    let t = Instant::now();
                    for _ in 0..reps {
                        black_box(run(k == 1)?);
                    }
                    pair[k] = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                }
            }
            let [a, b] = [0, 1].map(|k| {
                let mut v = times.map(|pair| pair[k]);
                v.sort_by(f64::total_cmp);
                v[5]
            });
            println!("{c}x{o} {h}x{w} {a:.1} {b:.1} {:.2}x max {max:.2e}", a / b);
        }
        Ok(())
    })
}

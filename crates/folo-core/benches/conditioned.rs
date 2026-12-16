//! Native inference costs of the normalization and decoder paths in pixel models.
//! Run with `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench conditioned`.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    native::bench()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use folo_core::{NormAct, Result, Tensor, no_grad, rng::Rng};
    use std::{hint::black_box, time::Instant};

    fn time(name: &str, mut f: impl FnMut(bool) -> Result<Tensor>) -> Result<()> {
        let old = f(false)?.to_vec::<f32>()?;
        let new = f(true)?.to_vec::<f32>()?;
        assert_eq!(old.len(), new.len());
        let mut delta = 0f32;
        for (x, y) in old.into_iter().zip(new) {
            assert!(x.is_finite() && y.is_finite());
            delta = delta.max((x - y).abs());
            assert_eq!(x.to_bits(), y.to_bits(), "{name}: {x} vs {y}");
        }
        let mut times = [[0.; 2]; 17];
        const ITERS: usize = 32;
        for (i, pair) in times.iter_mut().enumerate() {
            for j in 0..2 {
                let k = (i + j) % 2;
                for _ in 0..3 {
                    black_box(f(k == 1)?);
                }
                let t = Instant::now();
                for _ in 0..ITERS {
                    black_box(f(k == 1)?);
                }
                pair[k] = t.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            }
        }
        let [old, new] = [0, 1].map(|k| {
            let mut v = times.map(|pair| pair[k]);
            v.sort_by(f64::total_cmp);
            v[8]
        });
        println!("{name:<32} {old:9.2} {new:9.2}  {:5.2}x  {delta:.3e}", old / new);
        Ok(())
    }

    pub(super) fn bench() -> Result<()> {
        folo_core::cpu::in_pool(run)
    }

    fn run() -> Result<()> {
        let mut rng = Rng::seed(2316);
        let _ng = no_grad();
        println!("{} workers, median microseconds per call, 17 paired samples", rayon::current_num_threads());
        println!("{:<32} {:>9} {:>9}   ratio  max error", "operation", "explicit", "automatic");
        for (b, c, h, w) in [(1, 64, 64, 64), (4, 128, 32, 32), (1, 64, 96, 320), (1, 256, 8, 8)] {
            let x = Tensor::randn([b, c, h, w], 0., 0.7, &mut rng);
            let g = Tensor::randn([c], 1., 0.2, &mut rng);
            let t = Tensor::randn([c], 0., 0.2, &mut rng);
            let p = Tensor::randn([b, 2 * c], 0., 0.3, &mut rng);
            let (a, d) = (p.narrow(1, 0, c)?, p.narrow(1, c, c)?);
            time(&format!("AdaGN {b}×{c}×{h}×{w} + GELU"), |fast| {
                if fast {
                    x.group_norm_film_act(8, Some(&g), Some(&t), Some(&a), Some(&d), 1e-5, NormAct::Gelu)
                } else {
                    x.group_norm(8, Some(&g), Some(&t), 1e-5)?
                        .mul(&a.reshape([b, c, 1, 1])?.add_scalar(1.)?)?
                        .add(&d.reshape([b, c, 1, 1])?)?
                        .gelu()
                }
            })?;
        }
        for (b, n, d) in [(1, 256, 256), (4, 256, 256), (1, 1024, 384)] {
            let x = Tensor::randn([b, n, d], 0., 0.7, &mut rng);
            let p = Tensor::randn([b, 6 * d], 0., 0.3, &mut rng);
            let (a, t) = (p.narrow(1, d, d)?, p.narrow(1, 0, d)?);
            time(&format!("AdaLN {b}×{n}×{d}"), |fast| {
                if fast {
                    x.layer_norm_adaln(None, None, Some(&a), Some(&t), 1e-5)
                } else {
                    x.layer_norm(None, None, 1e-5)?
                        .mul(&a.reshape([b, 1, d])?.add_scalar(1.)?)?
                        .add(&t.reshape([b, 1, d])?)
                }
            })?;
        }
        Ok(())
    }
}

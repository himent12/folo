//! Native inference costs of the normalization and decoder paths in pixel models.
//! Run with `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench conditioned`.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    native::bench()
}

#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::common;
    use folo_core::{NormAct, Result, Tensor, no_grad, rng::Rng};

    fn time(name: &str, mut f: impl FnMut(bool) -> Result<Tensor>) -> Result<()> {
        common::assert_bits_eq(&f(false)?, &f(true)?, name)?;
        let [old, new] = common::paired_medians(17, 3, 32, 1e6, f)?;
        println!("{name:<32} {old:9.2} {new:9.2}  {:5.2}x  0.000e0", old / new);
        Ok(())
    }

    pub(super) fn bench() -> Result<()> {
        folo_core::cpu::in_pool(run)
    }

    fn run() -> Result<()> {
        let (mut rng, _ng) = (Rng::seed(2316), no_grad());
        println!("{} workers, median microseconds per call, 17 paired samples", rayon::current_num_threads());
        println!("{:<32} {:>9} {:>9}   ratio  max error", "operation", "explicit", "automatic");
        for (h, w) in [(64, 64), (96, 96), (128, 256), (256, 256)] {
            let mut rng = Rng::seed(4901);
            let x = Tensor::randn([1, 32, h, w], 0., 0.7, &mut rng);
            let g = Tensor::randn([32], 1., 0.2, &mut rng);
            let b = Tensor::randn([32], 0., 0.2, &mut rng);
            time(&format!("GroupNorm 1×32×{h}×{w} + SiLU"), |fast| {
                if fast {
                    x.group_norm_act(8, Some(&g), Some(&b), 1e-5, NormAct::Silu)
                } else {
                    x.group_norm(8, Some(&g), Some(&b), 1e-5)?.silu()
                }
            })?;
        }
        for (b, c, h, w) in [(1, 64, 64, 64), (4, 128, 32, 32), (1, 64, 96, 320), (1, 256, 8, 8)] {
            let (x, g, t, p) = (
                Tensor::randn([b, c, h, w], 0., 0.7, &mut rng),
                Tensor::randn([c], 1., 0.2, &mut rng),
                Tensor::randn([c], 0., 0.2, &mut rng),
                Tensor::randn([b, 2 * c], 0., 0.3, &mut rng),
            );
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
            let (x, p) =
                (Tensor::randn([b, n, d], 0., 0.7, &mut rng), Tensor::randn([b, 6 * d], 0., 0.3, &mut rng));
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

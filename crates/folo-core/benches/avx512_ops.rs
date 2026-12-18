//! Micro-benchmark for AVX-512F vs AVX2/scalar activations, binary ops, and conditioned GroupNorm+FiLM+GELU.
//!
//! Run twice to compare AVX-512F enabled vs `FOLO_NO_AVX512=1`:
//!   `cargo bench -p folo-core --bench avx512_ops`
//!   `FOLO_NO_AVX512=1 cargo bench -p folo-core --bench avx512_ops`

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    native::run()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::hint::black_box;
    use std::time::Instant;

    use folo_core::rng::Rng;
    use folo_core::{NormAct, Result, Tensor, no_grad};

    fn median_us(
        warmup: usize,
        samples: usize,
        iters: usize,
        mut f: impl FnMut() -> Result<Tensor>,
    ) -> Result<f64> {
        for _ in 0..warmup {
            black_box(f()?);
        }
        let mut times = Vec::with_capacity(samples);
        for _ in 0..samples {
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(f()?);
            }
            times.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        times.sort_by(f64::total_cmp);
        Ok(times[samples / 2])
    }

    fn report(
        name: &str,
        elems: usize,
        warmup: usize,
        samples: usize,
        iters: usize,
        f: impl FnMut() -> Result<Tensor>,
    ) -> Result<()> {
        let us = median_us(warmup, samples, iters, f)?;
        let gelem = (elems as f64) / (us * 1e3);
        println!("{name:<34} {:9.2} us  ({:6.2} Gelem/s)", us, gelem);
        Ok(())
    }

    pub(super) fn run() -> Result<()> {
        folo_core::cpu::in_pool(run_inner)
    }

    fn run_inner() -> Result<()> {
        let _ng = no_grad();
        let mut rng = Rng::seed(2026_0512);
        let no_avx512 = std::env::var_os("FOLO_NO_AVX512").is_some();
        #[cfg(target_arch = "x86_64")]
        let hw_avx512 = std::is_x86_feature_detected!("avx512f");
        #[cfg(not(target_arch = "x86_64"))]
        let hw_avx512 = false;
        println!(
            "mode={} (hw_avx512f={}, FOLO_NO_AVX512={}, threads={})",
            if hw_avx512 && !no_avx512 { "avx512f" } else { "no_avx512" },
            hw_avx512,
            no_avx512,
            rayon::current_num_threads()
        );

        for &(label, n, iters) in &[
            ("16k", 16_384usize, 400usize),
            ("262k", 262_144usize, 60usize),
            ("1M", 1_048_576usize, 20usize),
        ] {
            let x = Tensor::randn([n], 0.0, 2.0, &mut rng);
            let y = Tensor::randn([n], 0.0, 2.0, &mut rng);
            report(&format!("silu_{label}"), n, 4, 9, iters, || x.silu())?;
            report(&format!("gelu_{label}"), n, 4, 9, iters, || x.gelu())?;
            report(&format!("sigmoid_{label}"), n, 4, 9, iters, || x.sigmoid())?;
            report(&format!("exp_{label}"), n, 4, 9, iters, || x.exp())?;
            report(&format!("add_{label}"), n, 4, 9, iters, || x.add(&y))?;
            report(&format!("mul_{label}"), n, 4, 9, iters, || x.mul(&y))?;
        }

        for &(b, c, g, h, w, iters) in &[
            (1usize, 64usize, 8usize, 64usize, 64usize, 30usize),
            (4, 128, 8, 32, 32, 16),
            (1, 64, 8, 96, 320, 12),
            (1, 256, 8, 8, 8, 200),
        ] {
            let x = Tensor::randn([b, c, h, w], 0.0, 0.7, &mut rng);
            let gamma = Tensor::randn([c], 1.0, 0.2, &mut rng);
            let beta = Tensor::randn([c], 0.0, 0.2, &mut rng);
            let pair = Tensor::randn([b, 2 * c], 0.0, 0.3, &mut rng);
            let (scale, shift) = (pair.narrow(1, 0, c)?, pair.narrow(1, c, c)?);
            report(&format!("adagn_gelu_{b}x{c}x{h}x{w}"), b * c * h * w, 3, 9, iters, || {
                x.group_norm_film_act(
                    g,
                    Some(&gamma),
                    Some(&beta),
                    Some(&scale),
                    Some(&shift),
                    1e-5,
                    NormAct::Gelu,
                )
            })?;
        }

        for &(b, n, d, iters) in &[(1usize, 256usize, 256usize, 80usize), (1, 1024, 384, 24)] {
            let x = Tensor::randn([b, n, d], 0.0, 0.7, &mut rng);
            let pair = Tensor::randn([b, 6 * d], 0.0, 0.3, &mut rng);
            let (scale, shift) = (pair.narrow(1, d, d)?, pair.narrow(1, 0, d)?);
            report(&format!("adaln_{b}x{n}x{d}"), b * n * d, 3, 9, iters, || {
                x.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-5)
            })?;
        }

        Ok(())
    }
}

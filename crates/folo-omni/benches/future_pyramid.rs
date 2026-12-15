//! Paired native F32 CPU benchmark for the complete d4 pixel-perception future adapter.
//! Run with RAYON_NUM_THREADS=8 cargo bench -p folo-omni --bench future_pyramid.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_omni::Result<()> {
    native::run()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::hint::black_box;
    use std::time::Instant;

    use folo_core::rng::Rng;
    use folo_core::{NormAct, Tensor, no_grad};
    use folo_omni::{FuturePyramid, FuturePyramidAdapter, OmniModelConfig, Result};

    fn baseline(adapter: &FuturePyramidAdapter, d3: &Tensor, cond: &Tensor) -> Result<FuturePyramid> {
        let (scale, shift) = adapter.film.project(cond)?;
        let h = adapter.norm.forward_film_act(d3, Some(&scale), Some(&shift), NormAct::Silu)?;
        let f5 = adapter.proj5.as_ref().unwrap().forward(&h)?;
        let f4 = adapter.up4.as_ref().unwrap().forward(&f5.upsample_nearest2d(2)?)?;
        let f3 = adapter.up3.as_ref().unwrap().forward(&f4.upsample_nearest2d(2)?)?;
        Ok(FuturePyramid { f3, f4, f5 })
    }

    fn compare(a: FuturePyramid, b: FuturePyramid) -> Result<(f64, f64)> {
        let mut max_err = 0.0_f64;
        let mut err2 = 0.0;
        let mut ref2 = 0.0;
        for (x, y) in [(a.f3, b.f3), (a.f4, b.f4), (a.f5, b.f5)] {
            assert_eq!(x.dims(), y.dims());
            for (u, v) in x.to_vec::<f32>()?.into_iter().zip(y.to_vec::<f32>()?) {
                let e = f64::from(u) - f64::from(v);
                max_err = max_err.max(e.abs());
                err2 += e * e;
                ref2 += f64::from(u).powi(2);
            }
        }
        let relative = (err2 / ref2).sqrt();
        assert!(relative < 1e-5 && max_err < 1e-4);
        Ok((max_err, relative))
    }

    pub(super) fn run() -> Result<()> {
        let _ng = no_grad();
        println!("Nano future pyramid, CPU F32, Rayon threads={}", rayon::current_num_threads());
        for (batch, width, height) in [(1, 256, 256), (1, 512, 288), (1, 640, 384), (4, 512, 288)] {
            let mut rng = Rng::seed(2316);
            let cfg = OmniModelConfig { image_size: [width, height], ..Default::default() }
                .with_latent(4, 4)
                .with_pixel_perception(true);
            cfg.validate()?;
            let spec = cfg.scale.spec();
            let adapter = FuturePyramidAdapter::new(&cfg, &mut rng)?;
            let d3 = Tensor::randn([batch, spec.dynamics[3], height / 32, width / 32], 0.0, 1.0, &mut rng);
            let cond = Tensor::randn([batch, spec.cond_dim], 0.0, 1.0, &mut rng);
            let run = |i| if i == 0 { baseline(&adapter, &d3, &cond) } else { adapter.forward(&d3, &cond) };
            let (max, rel) = compare(run(0)?, run(1)?)?;
            let mut times = [[0.0; 21]; 2];
            for rep in 0..24 {
                for i in [rep % 2, 1 - rep % 2] {
                    let start = Instant::now();
                    black_box(run(i)?);
                    if rep >= 3 {
                        times[i][rep - 3] = start.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
            let [old, new] = times.map(|mut ms| {
                ms.sort_by(f64::total_cmp);
                ms[ms.len() / 2]
            });
            println!(
                "B={batch} {width}x{height} medians {old:.3} -> {new:.3} ms ({:.2}x) max_abs={max:.3e} rel_l2={rel:.3e}",
                old / new
            );
        }
        Ok(())
    }
}

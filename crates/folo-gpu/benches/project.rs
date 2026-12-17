//! Measure complete top-down neck entries, including expansion, bias and SiLU.
//! `cargo bench -p folo-gpu --bench project`
#[cfg(not(target_arch = "wasm32"))]
mod common;
#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    use folo_core::{Conv2dParams, DType, Device, Tensor, UnaryOp, rng::Rng};
    use std::time::Instant;
    let Some((dev, ctx)) = common::init_dev("project") else {
        return Ok(());
    };
    let _guard = folo_core::no_grad();
    ctx.set_tensor_cores(false);
    let mut rng = Rng::seed(783);
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        for (lo, hi, extra, m) in
            [(256, 128, 0, 128), (128, 128, 0, 64), (384, 256, 0, 256), (256, 256, 64, 128)]
        {
            let sizes: &[(usize, usize)] = if lo > hi {
                &[(8, 16), (12, 20), (20, 20), (19, 22), (30, 30), (36, 36)]
            } else {
                &[(24, 40), (40, 40), (48, 48), (60, 60), (72, 72), (80, 80)]
            };
            for &(h, w) in sizes {
                let mut draw =
                    |shape| Tensor::rand_uniform(shape, -0.2, 0.2, &mut rng).to_dtype(dtype)?.to_device(dev);
                let x = draw([1, lo, h, w])?;
                let skip = draw([1, hi, h * 2, w * 2])?;
                let detail = (extra > 0).then(|| draw([1, extra, h * 2, w * 2])).transpose()?;
                let wts = draw([m, lo + hi + extra, 1, 1])?;
                let bias = draw([1, 1, 1, m])?.reshape([m])?;
                let trial = || folo_gpu::try_project_upcat2x(&x, &skip, detail.as_ref(), &wts, &bias);
                let Some(test) = trial()? else {
                    eprintln!("no matching adapter or shape");
                    continue;
                };
                let step = |new: bool| {
                    if new {
                        return Ok(trial()?.unwrap());
                    }
                    let up = x.upsample_nearest2d(2)?;
                    let parts = [&up, &skip, detail.as_ref().unwrap_or(&skip)];
                    Tensor::conv2d_act_cat(
                        &parts[..2 + usize::from(detail.is_some())],
                        &wts,
                        Some(&bias),
                        &Conv2dParams::default(),
                        Some(UnaryOp::Silu),
                    )
                };
                let read = |t: &Tensor| t.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>();
                let a = read(&step(false)?)?;
                let b = read(&test)?;
                assert_eq!(a.len(), b.len());
                assert!(a.iter().zip(&b).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                let measure = |v| -> folo_core::Result<f64> {
                    let start = Instant::now();
                    for _ in 0..64 {
                        std::hint::black_box(step(v)?);
                    }
                    ctx.sync().unwrap();
                    Ok(start.elapsed().as_secs_f64() * 1e6 / 64.)
                };
                let mut times = [Vec::new(), Vec::new()];
                for r in 0..11 {
                    for j in [r % 2, 1 - r % 2] {
                        let t = measure(j == 1)?;
                        if r >= 2 {
                            times[j].push(t);
                        }
                    }
                }
                let [t0, t1] = times.map(common::median);
                println!(
                    "{dtype:?} {lo} + {hi} + {extra} → {m}, {h}×{w}: {t0:.2} → {t1:.2} us ({:.3}×), bitwise equal",
                    t0 / t1
                );
            }
        }
    }
    Ok(())
}

//! Measure complete top-down neck entries, including expansion, bias and SiLU.
//! `cargo bench -p folo-gpu --bench project`
#[cfg(not(target_arch = "wasm32"))]
mod common;
#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> folo_core::Result<()> {
    use folo_core::{Conv2dParams, DType, Device, Tensor, UnaryOp, rng::Rng};
    let Some((dev, ctx)) = common::init_dev("project") else {
        return Ok(());
    };
    let _guard = folo_core::no_grad();
    let mut rng = Rng::seed(783);
    let modes: &[(&str, DType, bool)] =
        &[("f32", DType::F32, false), ("f16", DType::F16, false), ("f16tc", DType::F16, true)];
    for &(label, dtype, tc) in modes {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        ctx.set_tensor_cores(tc);
        if tc && !ctx.tensor_cores() {
            println!("skipping f16tc (set FOLO_GPU_TENSOR_CORES=1)");
            continue;
        }
        #[rustfmt::skip]
        let shapes = [
            (256, 128, 0, 128, 20, 20), (128, 128, 0, 64, 40, 40), (192, 128, 0, 128, 20, 20), (128, 128, 32, 64, 40, 40),
            (384, 256, 0, 256, 20, 20), (256, 256, 64, 128, 40, 40), (512, 256, 0, 256, 20, 20), (256, 256, 0, 128, 40, 40),
        ];
        for batch in [1usize, 16] {
            for (lo, hi, extra, m, h, w) in shapes {
                let mut draw =
                    |shape| Tensor::rand_uniform(shape, -0.2, 0.2, &mut rng).to_dtype(dtype)?.to_device(dev);
                let (x, skip) = (draw([batch, lo, h, w])?, draw([batch, hi, h * 2, w * 2])?);
                let detail = (extra > 0).then(|| draw([batch, extra, h * 2, w * 2])).transpose()?;
                let (wts, bias) = (draw([m, lo + hi + extra, 1, 1])?, draw([1, 1, 1, m])?.reshape([m])?);
                let trial = || {
                    ctx.set_tensor_cores(false);
                    let r = folo_gpu::try_project_upcat2x(&x, &skip, detail.as_ref(), &wts, &bias);
                    ctx.set_tensor_cores(tc);
                    r
                };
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
                let (a, b_out) = (read(&step(false)?)?, read(&test)?);
                let tol = if tc {
                    2e-3
                } else if dtype == DType::F16 {
                    1e-3
                } else {
                    2e-6
                };
                assert!(
                    a.len() == b_out.len()
                        && a.iter().zip(&b_out).all(|(u, v)| u.is_finite() && (u - v).abs() <= tol)
                );
                let (t0, t1) = common::time_pair::<7, 2>(
                    &ctx,
                    if batch == 1 { 64 } else { 24 },
                    1e6,
                    || {
                        std::hint::black_box(step(false).unwrap());
                    },
                    || {
                        std::hint::black_box(step(true).unwrap());
                    },
                );
                println!(
                    "{label:<5} b={batch:<2} {lo}+{hi}+{extra}->{m} {h}x{w}: base {t0:>7.1} -> project {t1:>7.1} us ({:.3}x)",
                    t0 / t1
                );
            }
        }
    }
    Ok(())
}

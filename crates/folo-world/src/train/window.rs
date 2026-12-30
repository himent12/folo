//! Loss readback, backward pass and gradient unscaling shared by the native trainers.
//!
//! On the GPU a gradient window waits for the device once: its losses stay packed on the device
//! until the finite flag of the unscaled gradients is ready, and both are read together. The CPU
//! reads each loss first and skips the backward pass of a non-finite one.

use folo_core::Tensor;
use folo_nn::optim::GradAccumulator;

use crate::codec::PackedScalars;
use crate::error::Result;

/// Add the gradients of `loss * scales[0] * scales[1]...` to `acc`, freeing the graph while walking it.
/// `scalars` holds the reported losses of the same microbatch, with the total in slot 0. Nothing is
/// added when that total is already known to be non-finite.
pub(crate) fn accumulate_loss<const N: usize>(
    acc: &mut GradAccumulator,
    mut loss: Tensor,
    scalars: &PackedScalars<N>,
    scales: &[f32],
) -> Result<()> {
    if scalars.host().is_some_and(|v| !v[0].is_finite()) {
        return Ok(());
    }
    for &s in scales {
        if s != 1.0 {
            loss = loss.mul_scalar(s)?;
        }
    }
    Ok(acc.add_owned(loss.backward_consuming()?)?)
}

/// Read the losses of a gradient window, then unscale and clip its gradients in place. Returns the
/// losses in order and whether every total (slot 0) and every gradient is finite. When it is not, the
/// gradients are unusable and the caller must zero them.
pub(crate) fn finish_window<const N: usize>(
    acc: &mut GradAccumulator,
    losses: Vec<PackedScalars<N>>,
    inv_scale: f32,
    grad_clip: f64,
) -> Result<(Vec<[f32; N]>, bool)> {
    let packed: Vec<&Tensor> = losses.iter().filter_map(PackedScalars::device_tensor).collect();
    if packed.len() == losses.len()
        && let Some(ctx) = packed.first().and_then(|t| folo_gpu::context_for(t.device()))
    {
        let submit = |flag: &Tensor| {
            let mut tensors = packed.clone();
            tensors.push(flag);
            folo_gpu::download_many_deferred(&ctx, &tensors)
        };
        let downloads = if grad_clip > 0.0 {
            match acc.unscale_clip_device_prepare(inv_scale, grad_clip)? {
                Some(plan) => {
                    let downloads = submit(plan.finite_scalar())?;
                    // The GPU clips while the host waits for the flag.
                    plan.apply()?;
                    ctx.flush();
                    Some(downloads)
                }
                None => None,
            }
        } else {
            acc.unscale_prepare_device(inv_scale)?.map(|flag| submit(&flag)).transpose()?
        };
        if let Some(mut downloads) = downloads {
            let flag = downloads.pop().expect("finite flag").finish()?;
            let grads_finite =
                if grad_clip > 0.0 { flag.item::<f32>()?.is_finite() } else { flag.item::<u32>()? == 0 };
            let values = losses
                .iter()
                .zip(downloads)
                .map(|(l, d)| Ok(l.unpack(&d.finish()?.to_vec::<f32>()?)))
                .collect::<Result<Vec<_>>>()?;
            let finite = grads_finite && values.iter().all(|v| v[0].is_finite());
            return Ok((values, finite));
        }
    }
    let values = losses.into_iter().map(PackedScalars::finish).collect::<Result<Vec<_>>>()?;
    let finite = values.iter().all(|v| v[0].is_finite()) && acc.unscale_clip(inv_scale, grad_clip)?;
    Ok((values, finite))
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::{DType, Device};
    use folo_nn::optim::GradSource;

    fn devices() -> Vec<Device> {
        let gpu = folo_gpu::GpuContext::shared()
            .ok()
            .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
            .and_then(|_| folo_gpu::init().ok());
        std::iter::once(Device::Cpu).chain(gpu).collect()
    }

    fn on(values: &[f32], dev: Device) -> Tensor {
        Tensor::from_slice(values, [values.len()]).unwrap().to_device(dev).unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.detach().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
    }

    /// Two parameters and the loss `mean((a * x)^2) + sum(sqrt(b)) * y`.
    struct Problem([Tensor; 2]);

    impl Problem {
        fn new(dev: Device, b: f32) -> Self {
            Self([on(&[0.5, -1.25, 2.0], dev).requires_grad_(), on(&[b, 4.0], dev).requires_grad_()])
        }

        fn loss(&self, x: f32, y: f32) -> (Tensor, Tensor) {
            let [a, b] = &self.0;
            let square = a.mul_scalar(x).unwrap().square().unwrap().mean_all().unwrap();
            let root = b.sqrt().unwrap().sum_all().unwrap().mul_scalar(y).unwrap();
            (square.add(&root).unwrap(), square)
        }

        fn acc(&self) -> GradAccumulator {
            GradAccumulator::new(&self.0)
        }

        fn grads(&self, acc: &GradAccumulator) -> Vec<Vec<f32>> {
            self.0.iter().map(|p| acc.grad(p).map(host).unwrap_or_default()).collect()
        }
    }

    #[test]
    fn packed_scalars_keep_slot_order_and_read_missing_slots_as_zero() {
        for dev in devices() {
            let (a, b) = (on(&[1.5], dev), Tensor::full([], -2.0).to_device(dev).unwrap());
            let packed = PackedScalars::new([None, Some(&a), None, Some(&b)]).unwrap();
            assert_eq!(packed.host().is_some(), dev.is_cpu());
            assert_eq!(packed.device_tensor().is_none(), dev.is_cpu());
            assert_eq!(packed.finish().unwrap(), [0.0, 1.5, 0.0, -2.0]);
        }
        assert_eq!(PackedScalars::new([None; 2]).unwrap().finish().unwrap(), [0.0; 2]);
    }

    #[test]
    fn window_matches_separate_readbacks_bit_for_bit() {
        for dev in devices() {
            for (clip, scale) in [(0.0, 1.0), (0.0, 1024.0), (0.05, 1.0), (0.05, 1024.0), (1e6, 1024.0)] {
                let batches = [(0.7f32, 0.3f32), (-1.1, 0.2)];
                let inv = 1.0 / (scale * 5.0);
                let (p, q) = (Problem::new(dev, 1.0), Problem::new(dev, 1.0));
                let (mut acc, mut want_acc) = (p.acc(), q.acc());
                let (mut pending, mut want) = (Vec::new(), Vec::new());
                for ((x, y), n) in batches.into_iter().zip([2.0f32, 3.0]) {
                    let (loss, part) = p.loss(x, y);
                    let scalars = PackedScalars::new([Some(&loss), None, Some(&part)]).unwrap();
                    drop(part);
                    accumulate_loss(&mut acc, loss, &scalars, &[n, scale]).unwrap();
                    pending.push(scalars);

                    let (loss, part) = q.loss(x, y);
                    want.push([host(&loss)[0], 0.0, host(&part)[0]]);
                    let scaled = loss.mul_scalar(n).unwrap().mul_scalar(scale).unwrap();
                    want_acc.add(&scaled.backward().unwrap()).unwrap();
                }
                let (losses, finite) = finish_window(&mut acc, pending, inv, clip).unwrap();
                assert!(finite && want_acc.unscale_clip(inv, clip).unwrap());
                assert_eq!(losses, want, "{dev:?} clip {clip} scale {scale}");
                assert_eq!(p.grads(&acc), q.grads(&want_acc), "{dev:?} clip {clip} scale {scale}");
            }
        }
    }

    #[test]
    fn window_reports_every_loss_and_rejects_bad_losses_and_gradients() {
        for dev in devices() {
            for clip in [0.0, 1.0] {
                // The second loss is NaN, then only a gradient is infinite: d sqrt(b) / db at 0.
                for (b, x2, want_nan) in [(1.0, f32::NAN, true), (0.0, 0.5, false)] {
                    let p = Problem::new(dev, b);
                    let mut acc = p.acc();
                    let mut pending = Vec::new();
                    for x in [1.0, x2, 2.0] {
                        let (loss, _) = p.loss(x, 1.0);
                        let scalars = PackedScalars::new([Some(&loss)]).unwrap();
                        accumulate_loss(&mut acc, loss, &scalars, &[1.0]).unwrap();
                        pending.push(scalars);
                    }
                    let (losses, finite) = finish_window(&mut acc, pending, 1.0, clip).unwrap();
                    let nan: Vec<bool> = losses.iter().map(|l| l[0].is_nan()).collect();
                    assert_eq!((nan, finite), (vec![false, want_nan, false], false), "{dev:?} clip {clip}");
                }
            }
        }
    }

    #[test]
    fn window_without_gradients_still_reads_its_losses() {
        for dev in devices() {
            let p = Problem::new(dev, 1.0);
            let loss = Tensor::full([], 3.0).to_dtype(DType::F32).unwrap().to_device(dev).unwrap();
            let pending = vec![PackedScalars::new([Some(&loss)]).unwrap()];
            assert_eq!(finish_window(&mut p.acc(), pending, 1.0, 1.0).unwrap(), (vec![[3.0]], true));
        }
    }
}

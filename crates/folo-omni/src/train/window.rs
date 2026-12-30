//! One GPU wait per optimizer step, shared by the joint trainer and imagination RL.
//!
//! Every blocking readback drains the GPU queue. The losses a step reports can stay on the device until the
//! finite flag of its unscaled gradients is ready, so both are read together.

use folo_core::{Device, Tensor};
use folo_nn::optim::GradAccumulator;

use crate::error::Result;

/// Unscale the gradients in `acc` by `inv_scale`, clip them to the norm `clip` (`<= 0` disables clipping) and
/// read `scalars` in the same wait. Returns host copies of `scalars` and whether every gradient is finite.
///
/// Returns `None` with the gradients unchanged when `device` is not a GPU, `acc` is empty or the backend has
/// no device plan. The caller then reads `scalars` itself and calls [`GradAccumulator::unscale_clip`].
pub(crate) fn unscale_and_read(
    acc: &mut GradAccumulator,
    device: Device,
    inv_scale: f32,
    clip: f64,
    scalars: &[&Tensor],
) -> Result<Option<(Vec<Tensor>, bool)>> {
    let Some(ctx) = folo_gpu::context_for(device) else { return Ok(None) };
    let submit = |flag: &Tensor| {
        let tensors: Vec<&Tensor> = scalars.iter().copied().chain([flag]).collect();
        folo_gpu::download_many_deferred(&ctx, &tensors)
    };
    let downloads = if clip > 0.0 {
        let Some(plan) = acc.unscale_clip_device_prepare(inv_scale, clip)? else { return Ok(None) };
        let downloads = submit(plan.finite_scalar())?;
        // The GPU clips while the host waits for the flag.
        plan.apply()?;
        ctx.flush();
        downloads
    } else {
        let Some(flag) = acc.unscale_prepare_device(inv_scale)? else { return Ok(None) };
        submit(&flag)?
    };
    let mut host = downloads.into_iter().map(|d| Ok(d.finish()?)).collect::<Result<Vec<_>>>()?;
    let flag = host.pop().expect("finite flag");
    let finite = if clip > 0.0 { flag.item::<f32>()?.is_finite() } else { flag.to_vec::<u32>()?[0] == 0 };
    Ok(Some((host, finite)))
}

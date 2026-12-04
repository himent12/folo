//! Deterministic counter-based Philox-4x32-10 PRNG kernels (uniform and Box-Muller normal).

use super::check_buf;
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

static PHILOX_RNG: KernelDef = KernelDef {
    name: "philox_rng",
    storage: &[Access::ReadWrite],
    source: Source::Static(include_str!("../shaders/philox_rng.wgsl")),
};

#[allow(clippy::too_many_arguments)]
fn dispatch_philox(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    len: usize,
    mode: u32,
    (p0, p1): (f32, f32),
    clamp: (f32, f32),
    (key, offset): (u64, u64),
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "philox_rng")?;
    check_buf(out, len, dtype, "philox_rng output")?;
    if len == 0 {
        return Ok(());
    }
    let blocks = len.div_ceil(4);
    let spec = Spec::new().u32("MODE", mode).f16(dtype == DType::F16);
    let k = ctx.kernel(&PHILOX_RNG, spec)?;
    let p = Params::new()
        .uz(len)?
        .uz(blocks)?
        .u(key as u32)
        .u((key >> 32) as u32)
        .u(offset as u32)
        .u((offset >> 32) as u32)
        .f(p0)
        .f(p1)
        .f(clamp.0)
        .f(clamp.1);
    ctx.dispatch(&k, &[out], &p, ctx.grid_1d(blocks as u64, 256)?)
}

/// Fills `out` with `len` Philox-4x32-10 uniform samples in `[lo, hi)` (bit-exact with CPU for `[0, 1)`
/// and exact power-of-two spans; within 1 ULP for arbitrary ranges due to GPU FMA contraction).
#[allow(clippy::too_many_arguments)]
pub fn rand_uniform_philox(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    len: usize,
    lo: f32,
    hi: f32,
    key: u64,
    offset: u64,
    dtype: DType,
) -> Result<()> {
    let core_dt = match dtype {
        DType::F32 => folo_core::DType::F32,
        DType::F16 => folo_core::DType::F16,
    };
    let clamp = folo_core::rng::philox::uniform_clamp_bounds(core_dt, lo, hi)
        .map_err(|e| crate::GpuError::Shape(e.to_string()))?;
    dispatch_philox(ctx, out, len, 0, (lo, hi), clamp, (key, offset), dtype)
}

/// Internal helper allowing an explicit `(lo_clamp, hi_clamp)` (e.g. `F16` bounds on an `F32` staging buffer).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rand_uniform_philox_clamped(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    len: usize,
    lo: f32,
    hi: f32,
    clamp: (f32, f32),
    key: u64,
    offset: u64,
    dtype: DType,
) -> Result<()> {
    dispatch_philox(ctx, out, len, 0, (lo, hi), clamp, (key, offset), dtype)
}

/// Fills `out` with `len` Philox-4x32-10 Box-Muller normal samples `(mean, std)`.
#[allow(clippy::too_many_arguments)]
pub fn rand_normal_philox(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    len: usize,
    mean: f32,
    std: f32,
    key: u64,
    offset: u64,
    dtype: DType,
) -> Result<()> {
    dispatch_philox(ctx, out, len, 1, (mean, std), (0.0, 0.0), (key, offset), dtype)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&PHILOX_RNG];

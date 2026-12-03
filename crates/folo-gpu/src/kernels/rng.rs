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

fn dispatch_philox(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    len: usize,
    mode: u32,
    (p0, p1): (f32, f32),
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
        .f(p1);
    ctx.dispatch(&k, &[out], &p, ctx.grid_1d(blocks as u64, 256)?)
}

/// Fills `out` with `len` Philox-4x32-10 uniform samples in `[lo, hi)` (bit-exact with CPU).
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
    dispatch_philox(ctx, out, len, 0, (lo, hi), (key, offset), dtype)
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
    dispatch_philox(ctx, out, len, 1, (mean, std), (key, offset), dtype)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&PHILOX_RNG];

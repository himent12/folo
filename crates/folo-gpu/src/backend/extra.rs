//! Extra [`GpuBackend`] op helpers (Philox-4x32-10 GPU PRNG) kept outside `ops.rs`.

use folo_core::backend::{Backend, View};
use folo_core::{DType as CoreDType, Error, Layout, Result, Shape, Storage};

use super::GpuBackend;
use super::convert::{Core, kdt};
use crate::kernels::rng;
use crate::profile;

impl GpuBackend {
    pub(super) fn run_rand_uniform_philox(
        &self,
        dtype: CoreDType,
        len: usize,
        lo: f32,
        hi: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        let _p = profile::scope(|| format!("philox_uniform {len}"));
        let clamp = folo_core::rng::philox::uniform_clamp_bounds(dtype, lo, hi)?;
        match dtype {
            CoreDType::F32 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_uniform_philox_clamped(&self.ctx, out, len, lo, hi, clamp, key, offset, kdt(dtype))
                    .core()
            }),
            CoreDType::F16 if self.ctx.caps().shader_f16 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_uniform_philox_clamped(&self.ctx, out, len, lo, hi, clamp, key, offset, kdt(dtype))
                    .core()
            }),
            CoreDType::F16 => {
                let tmp = self.alloc_wrap(CoreDType::F32, len, |out| {
                    rng::rand_uniform_philox_clamped(
                        &self.ctx,
                        out,
                        len,
                        lo,
                        hi,
                        clamp,
                        key,
                        offset,
                        kdt(CoreDType::F32),
                    )
                    .core()
                })?;
                self.cast(View::new(&tmp, &Layout::contiguous(Shape::new(&[len]))), CoreDType::F16)
            }
            _ => Err(Error::UnsupportedDType { op: "rand_uniform_philox", dtype }),
        }
    }

    pub(super) fn run_rand_normal_philox(
        &self,
        dtype: CoreDType,
        len: usize,
        mean: f32,
        std: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        let _p = profile::scope(|| format!("philox_normal {len}"));
        match dtype {
            CoreDType::F32 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_normal_philox(&self.ctx, out, len, mean, std, key, offset, kdt(dtype)).core()
            }),
            CoreDType::F16 if self.ctx.caps().shader_f16 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_normal_philox(&self.ctx, out, len, mean, std, key, offset, kdt(dtype)).core()
            }),
            CoreDType::F16 => {
                let tmp = self.run_rand_normal_philox(CoreDType::F32, len, mean, std, key, offset)?;
                self.cast(View::new(&tmp, &Layout::contiguous(Shape::new(&[len]))), CoreDType::F16)
            }
            _ => Err(Error::UnsupportedDType { op: "rand_normal_philox", dtype }),
        }
    }
}

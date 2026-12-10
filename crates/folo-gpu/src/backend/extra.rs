//! Extra [`GpuBackend`] op helpers (Philox-4x32-10 PRNG, mixed-dtype reductions, fused RoPE2d) kept outside `ops.rs`.

use folo_core::backend::{Backend, ReduceOp, View};
use folo_core::{DType as CoreDType, Error, Layout, Result, Shape, Storage};

use super::convert::{Core, kdt, split3};
use super::norm::check_norm_float;
use super::storage::Dense;
use super::{BACKEND_NAME, GpuBackend};
use crate::kernels::cast_many::{self, CastPair};
use crate::kernels::reduce::{self, ReduceOp as GpuReduce};
use crate::kernels::{rng, rope};
use crate::profile;

enum RopeTab<'a> {
    Cast(Storage),
    Dense(Dense<'a>),
}

impl GpuBackend {
    fn rope_tab<'a>(&self, v: &View<'a>, table_dt: CoreDType) -> Result<RopeTab<'a>> {
        if v.storage.dtype() == table_dt {
            Ok(RopeTab::Dense(self.dense(v)?))
        } else {
            Ok(RopeTab::Cast(self.cast(*v, table_dt)?))
        }
    }

    fn rope_tab_buf<'a>(&self, tab: &'a RopeTab<'a>) -> Result<&'a wgpu::Buffer> {
        match tab {
            RopeTab::Cast(st) => self.storage_buf(st),
            RopeTab::Dense(d) => Ok(d.raw()),
        }
    }

    pub(super) fn run_reduce_as(
        &self,
        op: ReduceOp,
        x: View<'_>,
        dim: usize,
        out_dtype: CoreDType,
    ) -> Result<Storage> {
        const OP: &str = "reduce_as";
        if dim >= x.shape().rank() {
            return Err(Error::DimOutOfRange { op: OP, dim: dim as isize, rank: x.shape().rank() });
        }
        self.check_fits(&x, OP)?;
        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
            if out_dtype != CoreDType::I64 {
                return Err(Error::DTypeMismatch { op: OP, expected: CoreDType::I64, got: out_dtype });
            }
            return self.reduce(op, x, dim);
        }
        let xdt = x.storage.dtype();
        if !matches!(xdt, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: xdt });
        }
        if !matches!(out_dtype, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: out_dtype });
        }
        if !self.computes_f16() && (xdt == CoreDType::F16 || out_dtype == CoreDType::F16) {
            let s = if xdt == CoreDType::F16 {
                let wide = self.cast(x, CoreDType::F32)?;
                self.reduce(op, View::new(&wide, &Layout::contiguous(x.shape().clone())), dim)?
            } else {
                self.reduce(op, x, dim)?
            };
            return if out_dtype == CoreDType::F32 {
                Ok(s)
            } else {
                let whole = Layout::contiguous(Shape::new(&[s.len()]));
                self.cast(View::new(&s, &whole), CoreDType::F16)
            };
        }
        if out_dtype == xdt {
            return self.reduce(op, x, dim);
        }
        let (outer, r, inner) = split3(x.shape().dims(), dim);
        let _p = profile::scope(|| {
            format!("reduce_as {op:?} {xdt}->{out_dtype} {:?} dim {dim}", x.shape().dims())
        });
        self.alloc_wrap_nonempty(out_dtype, outer * inner, |out| {
            let xd = self.dense(&x)?;
            let gop = match op {
                ReduceOp::Sum => GpuReduce::Sum,
                ReduceOp::Max => GpuReduce::Max,
                ReduceOp::Min => GpuReduce::Min,
                ReduceOp::ArgMax | ReduceOp::ArgMin => unreachable!(),
            };
            reduce::reduce_split_as(
                &self.ctx,
                gop,
                (xd.raw(), kdt(xdt)),
                (out, kdt(out_dtype)),
                outer,
                r,
                inner,
            )
            .core()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rope2d(
        &self,
        x: View<'_>,
        cos_h: View<'_>,
        sin_h: View<'_>,
        cos_w: View<'_>,
        sin_w: View<'_>,
        inverse: bool,
    ) -> Result<Storage> {
        const OP: &str = "rope2d";
        if self.ctx.caps().max_storage_buffers < 6 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        for v in [&x, &cos_h, &sin_h, &cos_w, &sin_w] {
            self.buf(v)?;
            self.check_fits(v, OP)?;
        }
        let x_dt = check_norm_float(self, &x, OP)?;
        let t_dts = [
            check_norm_float(self, &cos_h, OP)?,
            check_norm_float(self, &sin_h, OP)?,
            check_norm_float(self, &cos_w, OP)?,
            check_norm_float(self, &sin_w, OP)?,
        ];
        if x.shape().rank() != 4 {
            return Err(Error::InvalidShape {
                op: OP,
                shape: x.shape().clone(),
                msg: "expected [B, H, h * w, D]".into(),
            });
        }
        let xd = x.shape().dims();
        let (b, heads, n, d) = (xd[0], xd[1], xd[2], xd[3]);
        if d < 4 || !d.is_multiple_of(4) {
            return Err(Error::InvalidShape {
                op: OP,
                shape: x.shape().clone(),
                msg: format!("head_dim must be >= 4 and divisible by 4 (got {d})"),
            });
        }
        let q = d / 4;
        if cos_h.shape().rank() != 2 || cos_w.shape().rank() != 2 {
            let bad = if cos_h.shape().rank() != 2 { cos_h.shape() } else { cos_w.shape() };
            return Err(Error::InvalidShape {
                op: OP,
                shape: bad.clone(),
                msg: "cos/sin tables must be rank 2".into(),
            });
        }
        let (h, w) = (cos_h.shape().dims()[0], cos_w.shape().dims()[0]);
        for (tab, exp) in [(&cos_h, [h, q]), (&sin_h, [h, q]), (&cos_w, [w, q]), (&sin_w, [w, q])] {
            if tab.shape().dims() != exp {
                return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp), rhs: tab.shape().clone() });
            }
        }
        if h.checked_mul(w) != Some(n) {
            return Err(Error::InvalidShape {
                op: OP,
                shape: x.shape().clone(),
                msg: format!("sequence length {n} != h * w ({h} * {w})"),
            });
        }
        let table_dt = if t_dts.iter().all(|&dt| dt == t_dts[0]) { t_dts[0] } else { CoreDType::F32 };
        let _p = profile::scope(|| {
            format!(
                "rope2d{} {b}x{heads}x{h}x{w}x{d} {x_dt:?}/{table_dt:?}",
                if inverse { "_bwd" } else { "" }
            )
        });
        let len = x.layout.numel();
        self.alloc_wrap_nonempty(x_dt, len, |out| {
            let x_dense = self.dense(&x)?;
            let ch = self.rope_tab(&cos_h, table_dt)?;
            let sh = self.rope_tab(&sin_h, table_dt)?;
            let cw = self.rope_tab(&cos_w, table_dt)?;
            let sw = self.rope_tab(&sin_w, table_dt)?;
            rope::rope2d(
                &self.ctx,
                x_dense.raw(),
                self.rope_tab_buf(&ch)?,
                self.rope_tab_buf(&sh)?,
                self.rope_tab_buf(&cw)?,
                self.rope_tab_buf(&sw)?,
                out,
                b * heads,
                h,
                w,
                q,
                kdt(x_dt),
                kdt(table_dt),
                inverse,
            )
            .core()
        })
    }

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

    pub(super) fn run_cast_many_f32_to_f16(&self, srcs: &[View<'_>]) -> Result<Vec<Storage>> {
        const OP: &str = "cast_many_f32_to_f16";
        if srcs.is_empty() {
            return Ok(Vec::new());
        }
        for v in srcs {
            self.buf(v)?;
            self.check_fits(v, OP)?;
            if v.storage.dtype() != CoreDType::F32 {
                return Err(Error::DTypeMismatch {
                    op: OP,
                    expected: CoreDType::F32,
                    got: v.storage.dtype(),
                });
            }
        }
        let _p = profile::scope(|| format!("cast_many_f16 n={}", srcs.len()));
        let dense: Vec<Dense<'_>> = srcs.iter().map(|v| self.dense(v)).collect::<Result<Vec<_>>>()?;
        let mut dsts = Vec::with_capacity(srcs.len());
        for v in srcs {
            dsts.push((v.layout.numel(), self.alloc(CoreDType::F16, v.layout.numel())?));
        }
        let pairs: Vec<CastPair<'_>> = dense
            .iter()
            .zip(&dsts)
            .filter(|(_, (n, _))| *n > 0)
            .map(|(src, (n, dst))| CastPair { src: src.raw(), dst: dst.raw(), n: *n })
            .collect();
        if !pairs.is_empty() {
            cast_many::cast_many_f32_to_f16(&self.ctx, &pairs).core()?;
        }
        Ok(dsts.into_iter().map(|(n, buf)| self.wrap(CoreDType::F16, n, buf)).collect())
    }
}

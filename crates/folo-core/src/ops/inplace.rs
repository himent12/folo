//! In-place updates for optimizers and buffers (refuse grad tensors outside `no_grad`, bump storage version).

use super::check_inplace_grad;
use crate::backend::{BinaryOp, View};
use crate::cpu::elementwise::{InplaceOp, add_slices_inplace, binary_inplace, mul_scalar_inplace};
use crate::{CpuStorage, DType, Error, Result, Storage, Tensor};

macro_rules! assign_fns {
    ($($doc:literal $name:ident => $op:ident;)*) => {
        impl Tensor {
            $(#[doc = $doc] pub fn $name(&self, other: &Tensor) -> Result<()> { self.binary_assign(BinaryOp::$op, other, stringify!($name)) })*
        }
    };
}

assign_fns! {
    "`self += other` (broadcast)." add_assign => Add;
    "`self -= other` (broadcast)." sub_assign => Sub;
    "`self *= other` (broadcast)." mul_assign => Mul;
    "`self /= other` (broadcast)." div_assign => Div;
}

impl Tensor {
    fn check_inplace(&self, op: &'static str) -> Result<()> {
        check_inplace_grad(op, [self])?;
        if !self.layout().is_non_overlapping() {
            return Err(Error::invalid_shape(op, self.shape(), "cannot write into a broadcast view"));
        }
        Ok(())
    }

    fn check_inplace_f32_pair(&self, other: &Tensor, op: &'static str) -> Result<()> {
        self.check_inplace(op)?;
        self.check_f32(op)?;
        other.check_f32(op)?;
        self.check_same_device(other, op)
    }

    /// Overwrite elements with `src` (broadcast to this shape; same dtype and device).
    pub fn copy_from(&self, src: &Tensor) -> Result<()> {
        self.check_inplace("copy_from")?;
        self.check_same_device(src, "copy_from")?;
        src.check_dtype(self.dtype(), "copy_from")?;
        let src = if self.same_storage(src) { src.copy_contiguous()? } else { src.clone() };
        let ls = src.layout().broadcast_to(self.shape(), "copy_from")?;
        let b = self.backend()?;
        let (sr, mut dst) = (src.cell().read(), self.cell().write());
        b.copy_into(&mut dst, self.layout(), View::new(&sr, &ls))
    }

    /// Copy native-endian F32 or F16 bytes into a contiguous CPU tensor, optionally widening F16 to F32.
    /// Returns `Ok(false)` without writing for unsupported layouts, lengths, dtypes or unaligned widening.
    /// Successful writes follow [`Self::copy_from`]'s gradient and version rules.
    pub fn try_copy_from_float_bytes(&self, bytes: &[u8], src: DType) -> Result<bool> {
        if !self.device().is_cpu()
            || bytes.is_empty()
            || self.numel().checked_mul(src.size_in_bytes()) != Some(bytes.len())
        {
            return Ok(false);
        }
        let Some(range) = self.layout().contiguous_range() else { return Ok(false) };
        let dst = self.dtype();
        if src == DType::F16 && dst == DType::F32 {
            let Ok(values) = bytemuck::try_cast_slice(bytes) else { return Ok(false) };
            // Stay on this thread while holding the storage lock.
            self.update_f32(|out| crate::cpu::cast::f16_to_f32_slice(values, out))?;
        } else if src == dst && src.is_float() {
            self.check_inplace("copy_from")?;
            let mut storage = self.cell().write();
            let cpu = storage.as_cpu_mut("copy_from")?;
            // Another handle can convert the leaf while we wait for the write lock.
            if cpu.dtype() != dst {
                return Err(Error::DTypeMismatch { op: "copy_from", expected: dst, got: cpu.dtype() });
            }
            crate::with_cpu_storage!(cpu, v => bytemuck::cast_slice_mut(&mut v[range]).copy_from_slice(bytes));
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// Set every element to `value`.
    pub fn fill_assign(&self, value: f32) -> Result<()> {
        self.copy_from(&Tensor::full_with(crate::Shape::scalar(), value as f64, self.dtype(), self.device())?)
    }

    fn cpu_binary_inplace(
        &self,
        other: &Tensor,
        lo: &crate::Layout,
        name: &'static str,
        iop: InplaceOp,
    ) -> Result<()> {
        let sr = other.cell().read();
        let src = sr.as_cpu(name)?.as_f32(name)?;
        let mut dst = self.cell().write();
        binary_inplace(iop, dst.as_cpu_mut(name)?.as_f32_mut(name)?, self.layout(), src, lo);
        Ok(())
    }

    fn binary_assign(&self, op: BinaryOp, other: &Tensor, name: &'static str) -> Result<()> {
        self.check_inplace_f32_pair(other, name)?;
        let other = if self.same_storage(other) { other.copy_contiguous()? } else { other.clone() };
        let lo = other.layout().broadcast_to(self.shape(), name)?;
        if self.device().is_cpu() {
            let iop = match op {
                BinaryOp::Add => InplaceOp::Add,
                BinaryOp::Sub => InplaceOp::Sub,
                BinaryOp::Mul => InplaceOp::Mul,
                BinaryOp::Div => InplaceOp::Div,
                _ => unreachable!(),
            };
            return self.cpu_binary_inplace(&other, &lo, name, iop);
        }
        let r = crate::with_no_grad(|| self.binary(op, &other))?;
        self.copy_from(&r)
    }

    /// `self += alpha * other` (broadcast), e.g. `p.add_scaled_assign(&grad, -lr)`.
    pub fn add_scaled_assign(&self, other: &Tensor, alpha: f32) -> Result<()> {
        if self.device().is_cpu() && !self.same_storage(other) {
            self.check_inplace_f32_pair(other, "add_scaled_assign")?;
            let lo = other.layout().broadcast_to(self.shape(), "add_scaled_assign")?;
            return self.cpu_binary_inplace(other, &lo, "add_scaled_assign", InplaceOp::AddScaled(alpha));
        }
        let scaled = crate::with_no_grad(|| other.mul_scalar(alpha))?;
        self.add_assign(&scaled)
    }

    /// `self *= c`.
    pub fn mul_scalar_assign(&self, c: f32) -> Result<()> {
        self.check_inplace("mul_scalar_assign")?;
        self.check_f32("mul_scalar_assign")?;
        if self.device().is_cpu() {
            let mut dst = self.cell().write();
            mul_scalar_inplace(
                dst.as_cpu_mut("mul_scalar_assign")?.as_f32_mut("mul_scalar_assign")?,
                self.layout(),
                c,
            );
            return Ok(());
        }
        self.mul_assign(&Tensor::full_with(crate::Shape::scalar(), c as f64, self.dtype(), self.device())?)
    }

    /// Run `f` on mutable `f32` elements (CPU, `F32`, contiguous; do not read aliasing tensors inside `f`).
    ///
    /// ```
    /// use folo_core::{no_grad, Tensor};
    /// let p = Tensor::ones([4]).requires_grad_();
    /// let g = Tensor::full([4], 0.5);
    /// let _guard = no_grad();
    /// g.with_f32_slice(|g| p.update_f32(|p| p.iter_mut().zip(g).for_each(|(p, g)| *p -= 0.1 * g)))
    ///     .unwrap().unwrap();
    /// assert_eq!(p.to_vec::<f32>().unwrap(), vec![0.95; 4]);
    /// ```
    pub fn update_f32<R>(&self, f: impl FnOnce(&mut [f32]) -> R) -> Result<R> {
        self.check_inplace("update_f32")?;
        let range = self
            .layout()
            .contiguous_range()
            .ok_or_else(|| Error::invalid_shape("update_f32", self.shape(), "tensor must be contiguous"))?;
        let mut dst = self.cell().write();
        Ok(f(&mut dst.as_cpu_mut("update_f32")?.as_f32_mut("update_f32")?[range]))
    }

    /// Maximum element count for serial in-place `add_into_unique` on multi-threaded Rayon pools.
    /// Above this threshold, multi-threaded `Tensor::add` outpaces single-threaded in-place SIMD
    /// on L3/DRAM-resident feature maps; single-threaded pools and Wasm always run in place.
    const INPLACE_UNIQUE_SERIAL_MAX: usize = 131_072;

    fn try_add_into_unique_in_place(&mut self, rhs: &Tensor) -> bool {
        if !crate::is_grad_enabled()
            && !self.requires_grad()
            && !rhs.requires_grad()
            && self.device().is_cpu()
            && rhs.device().is_cpu()
            && self.dtype() == DType::F32
            && rhs.dtype() == DType::F32
            && self.dims() == rhs.dims()
            && self.layout().offset() == 0
            && !self.same_storage(rhs)
            && let (Some(dst_range), Some(src_range)) =
                (self.layout().contiguous_range(), rhs.layout().contiguous_range())
            && (dst_range.len() <= Self::INPLACE_UNIQUE_SERIAL_MAX || rayon::current_num_threads() <= 1)
            && self.is_uniquely_owned()
        {
            // Verify tight CPU F32 storage before taking `write()`, so a uniquely owned
            // prefix-narrowed view (`offset == 0`, `storage.len() > numel()`) falls back
            // without bumping `version`/`write_gen` or clearing caches.
            let tight_cpu_f32 = matches!(
                &*self.cell().read(),
                Storage::Cpu(CpuStorage::F32(buf)) if buf.len() == dst_range.end
            );
            if !tight_cpu_f32 {
                return false;
            }
            // Acquire `self.cell().write()` BEFORE `rhs.cell().read()`: `self` is uniquely
            // owned, so its derived/F16 caches are dropped while no lock on `rhs` is held.
            let mut dst = self.cell().write();
            let sr = rhs.cell().read();
            if let (Storage::Cpu(CpuStorage::F32(dst_buf)), Storage::Cpu(CpuStorage::F32(src))) =
                (&mut *dst, &*sr)
                && dst_buf.len() == dst_range.end
                && src_range.end <= src.len()
            {
                add_slices_inplace(&mut dst_buf[dst_range], &src[src_range]);
                return true;
            }
        }
        false
    }

    /// Compute `self + rhs` bit-for-bit identically to [`Tensor::add`], reusing `self`'s buffer in
    /// place when it is safe to do so.
    ///
    /// Runs a zero-allocation serial SIMD (AVX-512F / AVX2 / Wasm SIMD128 / scalar) in-place CPU
    /// `F32` addition — with no Rayon joins while storage locks are held — only when gradient
    /// recording is disabled (`!is_grad_enabled()`), neither operand requires gradients, both
    /// tensors are contiguous CPU `F32` tensors of the exact same shape (`rhs` may have a non-zero
    /// storage offset), `self` has storage offset `0` and tight backing storage
    /// (`storage.len() == self.numel()`), `self` and `rhs` do not alias the same storage,
    /// `self` holds exclusive ownership of both its tensor handle and storage cell, and either
    /// `self.numel() <= 131_072` or `rayon::current_num_threads() <= 1` (so larger feature maps on
    /// multi-threaded pools keep parallel `Tensor::add` bandwidth). Otherwise falls back to
    /// [`Tensor::add`] without mutating `self`.
    ///
    /// Note: IEEE-754 addition is bitwise commutative for all non-NaN operands (including signed
    /// zeros and infinities), so call sites that reorder `residual + conv_out` into
    /// `conv_out.add_into_unique(&residual)` stay bit-exact on every non-NaN value; if both
    /// operands carry distinct NaN payloads at the same element, x86-64 preserves the first
    /// operand's (`self`'s) payload, and other machines either of them.
    pub fn add_into_unique(mut self, rhs: &Tensor) -> Result<Tensor> {
        if self.try_add_into_unique_in_place(rhs) {
            return Ok(self);
        }
        self.add(rhs)
    }
}

#[cfg(test)]
mod tests {
    use crate::cpu::PAR_MIN;
    use crate::cpu::test_support::{assert_bits_eq, assert_same_slice};
    use crate::ops::test_mock::MockF16Backend;
    use crate::rng::Rng;
    use crate::{DType, Device, Error, Result, Tensor, no_grad};

    #[test]
    fn float_byte_writes_check_layout_dtype_and_grad_before_mutation() -> Result<()> {
        let base = Tensor::ones([2, 3]).requires_grad_();
        let values = [crate::f16::NEG_ZERO; 6];
        let bytes = bytemuck::cast_slice(&values);
        let mut unaligned = [0u8; 13];
        let offset = usize::from(unaligned.as_ptr().cast::<u16>().is_aligned());
        let odd = &mut unaligned[offset..offset + bytes.len()];
        odd.copy_from_slice(bytes);
        assert!(!base.try_copy_from_float_bytes(odd, DType::F16)?);
        assert!(!base.t()?.try_copy_from_float_bytes(bytes, DType::F16)?);
        assert!(!base.try_copy_from_float_bytes(&bytes[..11], DType::F16)?);
        assert!(matches!(base.try_copy_from_float_bytes(bytes, DType::F16), Err(Error::Autograd(_))));
        assert_eq!(base.storage_version(), 0);
        let y = base.mul(&base)?.sum_all()?;
        {
            let _guard = no_grad();
            assert!(base.try_copy_from_float_bytes(bytes, DType::F16)?);
        }
        assert_eq!(base.storage_version(), 1);
        assert!(base.to_vec::<f32>()?.iter().all(|x| x.to_bits() == (-0f32).to_bits()));
        assert!(matches!(y.backward(), Err(Error::ModifiedInPlace { .. })));
        let half = Tensor::zeros_with([2, 3], DType::F16, Device::Cpu)?;
        assert!(!half.try_copy_from_float_bytes(&[0; 24], DType::F32)?);
        assert_eq!(half.storage_version(), 0);
        assert!(half.try_copy_from_float_bytes(odd, DType::F16)?);
        assert_eq!(half.to_cpu_storage()?.as_bytes(), bytes);
        Ok(())
    }

    #[test]
    fn inplace_updates_and_version_detection() -> Result<()> {
        let (p, g) = (Tensor::ones([2, 3]).requires_grad_(), Tensor::full([3], 0.5));
        assert!(p.sub_assign(&g).is_err());
        crate::with_no_grad(|| -> Result<()> {
            p.sub_assign(&g)?;
            assert_eq!(p.to_vec::<f32>()?, [0.5; 6]);
            p.add_scaled_assign(&Tensor::ones([2, 3]), -0.25)?;
            assert_eq!(p.to_vec::<f32>()?, [0.25; 6]);
            p.mul_scalar_assign(4.0)?;
            assert_eq!(p.to_vec::<f32>()?, [1.0; 6]);
            p.narrow(1, 1, 1)?.fill_assign(7.0)?;
            assert_eq!(p.to_vec::<f32>()?, [1., 7., 1., 1., 7., 1.]);
            p.add_assign(&p.t()?.t()?)?;
            assert_eq!(p.to_vec::<f32>()?, [2., 14., 2., 2., 14., 2.]);
            p.copy_from(&Tensor::zeros([2, 3]))?;
            assert_eq!(p.to_vec::<f32>()?, [0.; 6]);
            assert!(Tensor::ones([3]).broadcast_to([2, 3])?.fill_assign(1.0).is_err());
            Ok(())
        })?;
        let w = Tensor::ones([3]).requires_grad_();
        let y = w.mul(&w)?.sum_all()?;
        crate::with_no_grad(|| w.sub_assign(&Tensor::ones([3])))?;
        assert!(matches!(y.backward(), Err(Error::ModifiedInPlace { op: "mul", .. })));
        assert!(w.mul(&w)?.sum_all()?.backward().is_ok());
        Ok(())
    }

    #[test]
    fn add_into_unique_bit_exact_and_reuses_storage() -> Result<()> {
        let mut rng = Rng::seed(20261226);
        let (qnan_a, qnan_b, tiny) =
            (f32::from_bits(0x7fc0_0001), f32::from_bits(0x7fc0_0002), f32::from_bits(1));
        #[rustfmt::skip]
        let (sy, sx) = (
            [-0.0, -0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, qnan_a, 2.5, qnan_a, tiny, -tiny, f32::MAX, -f32::MAX],
            [-0.0, 0.0, -0.0, 2.0, -3.0, f32::NEG_INFINITY, 1.5, qnan_b, qnan_b, tiny, tiny, f32::MAX, -f32::MAX],
        );

        for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 33, PAR_MIN + 19] {
            let mut yv: Vec<f32> = (0..n).map(|_| rng.uniform(-5.0, 5.0)).collect();
            let mut xv: Vec<f32> = (0..n).map(|_| rng.uniform(-5.0, 5.0)).collect();
            if n >= 16 {
                yv[..sy.len()].copy_from_slice(&sy);
                xv[..sx.len()].copy_from_slice(&sx);
            }
            let (y, x) = (Tensor::from_vec(yv, [n])?, Tensor::from_vec(xv.clone(), [n])?);
            let (want_yx, want_xy) = (y.add(&x)?.to_vec::<f32>()?, x.add(&y)?.to_vec::<f32>()?);
            let (ptr, ver, wgen) = (y.storage_ptr_id(), y.storage_version(), y.cell().write_generation());
            let cached_before = y.derived_f32(42, |s| s.first().copied().unwrap_or(0.0))?;
            let f16_before = y.to_f16_cached()?;
            assert!(y.has_f16_cache());
            let out = crate::with_no_grad(|| y.add_into_unique(&x))?;

            assert_eq!(
                (
                    out.storage_ptr_id(),
                    out.storage_version(),
                    out.cell().write_generation(),
                    out.has_f16_cache()
                ),
                (ptr, ver + 1, wgen + 1, false),
                "n={n}"
            );
            let got = out.to_vec::<f32>()?;
            // Which of two NaNs a sum keeps is up to the compiler, except in the x86-64 kernels.
            let same = if cfg!(target_arch = "x86_64") { assert_bits_eq } else { assert_same_slice };
            same(&got, &want_yx, &format!("n={n} y+x"));
            assert_same_slice(&got, &want_xy, &format!("n={n} x+y"));
            let cached_after = out.derived_f32(42, |s| s.first().copied().unwrap_or(0.0))?;
            assert!(
                !std::sync::Arc::ptr_eq(&cached_before, &cached_after)
                    && cached_after.to_bits() == got.first().copied().unwrap_or(0.0).to_bits()
            );
            let f16_after = out.to_f16_cached()?;
            assert!(!f16_after.same_storage(&f16_before));
            let (got_f16, want_f16) =
                (f16_after.to_vec::<half::f16>()?, out.to_dtype(DType::F16)?.to_vec::<half::f16>()?);
            assert!(
                got_f16.len() == want_f16.len()
                    && got_f16
                        .iter()
                        .zip(&want_f16)
                        .all(|(g, w)| (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits())
            );
            assert_bits_eq(&x.to_vec::<f32>()?, &xv, &format!("n={n} x untouched"));
        }

        let _ng = no_grad();
        let (e_y, s_y) = (Tensor::zeros([2, 0]), Tensor::scalar(2.5));
        let (e_ptr, s_ptr) = (e_y.storage_ptr_id(), s_y.storage_ptr_id());
        let (e_out, s_out) =
            (e_y.add_into_unique(&Tensor::zeros([2, 0]))?, s_y.add_into_unique(&Tensor::scalar(-0.75))?);
        assert_eq!((e_out.dims(), e_out.storage_ptr_id()), (&[2, 0][..], e_ptr));
        assert_eq!((s_out.item::<f32>()?, s_out.storage_ptr_id()), (1.75, s_ptr));

        let big = Tensor::from_vec((0..16).map(|i| i as f32).collect(), [1, 2, 2, 4])?;
        let rhs_off = big.narrow(1, 1, 1)?;
        assert!(rhs_off.is_contiguous() && rhs_off.layout().offset() == 8);
        let y_off = Tensor::from_vec(vec![100.0f32; 8], [1, 1, 2, 4])?;
        let (y_off_ptr, want_off) = (y_off.storage_ptr_id(), y_off.add(&rhs_off)?.to_vec::<f32>()?);
        let out_off = y_off.add_into_unique(&rhs_off)?;
        assert_eq!(out_off.storage_ptr_id(), y_off_ptr);
        assert_bits_eq(&out_off.to_vec::<f32>()?, &want_off, "rhs non-zero offset");
        assert_eq!(big.to_vec::<f32>()?, (0..16).map(|i| i as f32).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn add_into_unique_safe_fallbacks() -> Result<()> {
        let base_y = [1.0f32, 2., 3., 4., 5., 6.];
        let base_x = [10.0f32, 20., 30., 40., 50., 60.];
        let sum_yx = [11.0f32, 22., 33., 44., 55., 66.];
        let check_alloc =
            |y: Tensor, x: &Tensor, want: &[f32], keep: Option<(&Tensor, &[f32])>| -> Result<()> {
                let ptr = y.storage_ptr_id();
                let out = y.add_into_unique(x)?;
                assert_ne!(out.storage_ptr_id(), ptr);
                assert_eq!(out.to_vec::<f32>()?, want);
                if let Some((k, kw)) = keep {
                    assert_eq!(k.to_vec::<f32>()?, kw);
                }
                Ok(())
            };

        // 1-3: cloned, detached view, aliased self, non-zero offset, strided self/rhs, broadcasts, requires_grad.
        crate::with_no_grad(|| -> Result<()> {
            let (y1, x) = (Tensor::from_slice(&base_y, [2, 3])?, Tensor::from_slice(&base_x, [2, 3])?);
            let k1 = y1.clone();
            check_alloc(y1, &x, &sum_yx, Some((&k1, &base_y)))?;

            let y2 = Tensor::from_slice(&base_y, [2, 3])?;
            let k2 = y2.detach();
            check_alloc(y2, &x, &sum_yx, Some((&k2, &base_y)))?;

            let y3 = Tensor::from_slice(&base_y, [2, 3])?;
            let k3 = y3.detach();
            check_alloc(y3, &k3, &[2., 4., 6., 8., 10., 12.], Some((&k3, &base_y)))?;

            let p4 = Tensor::from_slice(&base_y, [2, 3])?;
            let y4 = p4.narrow(0, 1, 1)?;
            drop(p4);
            assert!(y4.is_contiguous() && y4.layout().offset() == 3);
            check_alloc(y4, &Tensor::from_slice(&[10., 20., 30.], [1, 3])?, &[14., 25., 36.], None)?;

            // Prefix-narrowed oversized view (offset == 0, storage.len() > numel()): no mutation on fallback.
            let p4b = Tensor::from_slice(&base_y, [2, 3])?;
            let _f16 = p4b.to_f16_cached()?;
            let mut y4b = p4b.narrow(0, 0, 1)?;
            drop(p4b);
            let cached = y4b.derived_f32(7, |s| s[0])?;
            let (vb, wb, ptr) = (y4b.storage_version(), y4b.cell().write_generation(), y4b.storage_ptr_id());
            let x3 = Tensor::from_slice(&[10., 20., 30.], [1, 3])?;
            assert!(
                !y4b.try_add_into_unique_in_place(&x3)
                    && (y4b.storage_version(), y4b.cell().write_generation(), y4b.has_f16_cache())
                        == (vb, wb, true)
                    && std::sync::Arc::ptr_eq(&cached, &y4b.derived_f32(7, |s| s[0])?)
            );
            let out4b = y4b.add_into_unique(&x3)?;
            assert_eq!(
                (
                    out4b.storage_ptr_id() != ptr,
                    out4b.cell().read().len(),
                    out4b.storage_version(),
                    out4b.to_vec::<f32>()?
                ),
                (true, 3, 0, vec![11., 22., 33.])
            );
            let pe = Tensor::from_slice(&base_y, [2, 3])?;
            let mut ye = pe.narrow(0, 0, 0)?;
            drop(pe);
            let (eptr, xe) = (ye.storage_ptr_id(), Tensor::zeros([0, 3]));
            assert!(!ye.try_add_into_unique_in_place(&xe) && ye.storage_version() == 0);
            let oe = ye.add_into_unique(&xe)?;
            assert_eq!((oe.storage_ptr_id() != eptr, oe.cell().read().len()), (true, 0));

            let (yt, x32) = (Tensor::from_slice(&base_y, [2, 3])?.t()?, Tensor::from_slice(&base_x, [3, 2])?);
            let w5a = yt.add(&x32)?.to_vec::<f32>()?;
            check_alloc(yt, &x32, &w5a, None)?;
            let (y32, xt) = (Tensor::from_slice(&base_y, [3, 2])?, Tensor::from_slice(&base_x, [2, 3])?.t()?);
            let w5b = y32.add(&xt)?.to_vec::<f32>()?;
            check_alloc(y32, &xt, &w5b, None)?;

            check_alloc(
                Tensor::from_slice(&base_y, [2, 3])?,
                &Tensor::from_slice(&[10., 20., 30.], [3])?,
                &[11., 22., 33., 14., 25., 36.],
                None,
            )?;
            let out6b = Tensor::from_slice(&[10., 20., 30.], [1, 3])?
                .add_into_unique(&Tensor::from_slice(&base_y, [2, 3])?)?;
            assert_eq!(
                (out6b.dims(), out6b.to_vec::<f32>()?),
                (&[2, 3][..], vec![11., 22., 33., 14., 25., 36.])
            );

            check_alloc(Tensor::from_slice(&base_y, [2, 3])?.requires_grad_(), &x, &sum_yx, None)?;
            check_alloc(Tensor::from_slice(&base_y, [2, 3])?, &x.clone().requires_grad_(), &sum_yx, None)?;

            let dev = Device::Gpu(51);
            MockF16Backend::register(dev)?;
            let (yd, xd) = (Tensor::from_slice(&base_y, [2, 3])?.to_device(dev)?, x.to_device(dev)?);
            check_alloc(yd, &xd, &sum_yx, None)?;
            let out_f16 = Tensor::from_slice(&base_y, [2, 3])?
                .to_device(dev)?
                .to_dtype(DType::F16)?
                .add_into_unique(&xd.to_dtype(DType::F16)?)?;
            assert_eq!(
                (out_f16.dtype(), out_f16.to_dtype(DType::F32)?.to_vec::<f32>()?),
                (DType::F16, sum_yx.to_vec())
            );
            Ok(())
        })?;

        // Grad enabled (even with non-grad leaves) and autograd backward.
        check_alloc(
            Tensor::from_slice(&base_y, [2, 3])?,
            &Tensor::from_slice(&base_x, [2, 3])?,
            &sum_yx,
            None,
        )?;
        let (yg, xg) = (
            Tensor::from_slice(&base_y, [2, 3])?.requires_grad_(),
            Tensor::from_slice(&base_x, [2, 3])?.requires_grad_(),
        );
        let gs = yg.clone().add_into_unique(&xg)?.sum_all()?.backward()?;
        assert_eq!(
            (gs.get(&yg).unwrap().to_vec::<f32>()?, gs.get(&xg).unwrap().to_vec::<f32>()?),
            (vec![1.0; 6], vec![1.0; 6])
        );
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn add_into_unique_concurrency_and_serial_cutoff() -> Result<()> {
        // 1. 1-worker FIFO Rayon pool with queued rhs writer does not deadlock.
        let (lhs, rhs) = (Tensor::full([PAR_MIN + 64], 2.0), Tensor::full([PAR_MIN + 64], 1.0));
        let (rhs_w, ptr) = (rhs.clone(), lhs.storage_ptr_id());
        #[allow(deprecated)]
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn(move || {
            let (out, ()) = rayon::join(
                || crate::with_no_grad(|| lhs.add_into_unique(&rhs).unwrap()),
                || crate::with_no_grad(|| rhs_w.fill_assign(9.0).unwrap()),
            );
            tx.send((out, rhs)).unwrap();
        });
        let (out, rhs_after) = rx.recv_timeout(std::time::Duration::from_secs(5)).expect("FIFO deadlock");
        assert!(
            out.storage_ptr_id() == ptr
                && out.to_vec::<f32>()?.iter().all(|&v| v == 3.0)
                && rhs_after.to_vec::<f32>()?.iter().all(|&v| v == 9.0)
        );

        // 2. Derived cache destructor touching rhs does not deadlock against rhs read guard.
        struct WriteOnDrop(Tensor);
        impl Drop for WriteOnDrop {
            fn drop(&mut self) {
                let _ = crate::with_no_grad(|| self.0.fill_assign(5.0));
            }
        }
        let (y, x) = (Tensor::full([16], 2.0), Tensor::full([16], 1.0));
        let ptr_y = y.storage_ptr_id();
        let _ = y.derived_f32(99, |_| WriteOnDrop(x.clone()))?;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let out = crate::with_no_grad(|| y.add_into_unique(&x).unwrap());
            tx.send((out.storage_ptr_id(), out.to_vec::<f32>().unwrap(), x.to_vec::<f32>().unwrap()))
                .unwrap();
        });
        let (ptr_a, got, x_after) =
            rx.recv_timeout(std::time::Duration::from_secs(5)).expect("drop deadlock");
        assert_eq!((ptr_a, x_after, got), (ptr_y, vec![5.0; 16], vec![7.0; 16]));

        // 3. Multi-thread serial cutoff: 1 thread reuses storage, 2 threads allocate parallel add.
        let n = Tensor::INPLACE_UNIQUE_SERIAL_MAX + 64;
        for (threads, expect_reuse) in [(1, true), (2, false)] {
            let p = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (reused, last) = p.install(|| {
                let (l, r) = (Tensor::full([n], 2.0), Tensor::full([n], 3.0));
                let ptr = l.storage_ptr_id();
                let o = crate::with_no_grad(|| l.add_into_unique(&r).unwrap());
                (o.storage_ptr_id() == ptr, o.to_vec::<f32>().unwrap()[n - 1])
            });
            assert_eq!((reused, last), (expect_reuse, 5.0));
        }
        Ok(())
    }
}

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
    /// operands carry distinct NaN payloads at the same element, the first operand's (`self`'s)
    /// payload is preserved.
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
    use crate::ops::test_mock::MockF16Backend;
    use crate::rng::Rng;
    use crate::{DType, Device, Error, Result, Tensor, no_grad};

    fn assert_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{ctx}[{i}]: got={g:?} ({:#010x}) want={w:?} ({:#010x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    #[test]
    fn inplace_updates_and_version_detection() -> Result<()> {
        let (p, g) = (Tensor::ones([2, 3]).requires_grad_(), Tensor::full([3], 0.5));
        assert!(p.sub_assign(&g).is_err());
        {
            let _ng = no_grad();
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
        }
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
        let qnan_a = f32::from_bits(0x7fc0_0001);
        let qnan_b = f32::from_bits(0x7fc0_0002);
        let tiny = f32::from_bits(1);

        // Cover scalar, odd lengths, AVX2 (8), AVX-512 (16), tails, and large (>= PAR_MIN) buffers.
        for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 33, PAR_MIN + 19] {
            let mut yv: Vec<f32> = (0..n).map(|_| rng.uniform(-5.0, 5.0)).collect();
            let mut xv: Vec<f32> = (0..n).map(|_| rng.uniform(-5.0, 5.0)).collect();
            if n >= 16 {
                let special_y = [
                    -0.0,
                    -0.0,
                    0.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    qnan_a,
                    2.5,
                    qnan_a,
                    tiny,
                    -tiny,
                    f32::MAX,
                    -f32::MAX,
                ];
                let special_x = [
                    -0.0,
                    0.0,
                    -0.0,
                    2.0,
                    -3.0,
                    f32::NEG_INFINITY,
                    1.5,
                    qnan_b,
                    qnan_b,
                    tiny,
                    tiny,
                    f32::MAX,
                    -f32::MAX,
                ];
                yv[..special_y.len()].copy_from_slice(&special_y);
                xv[..special_x.len()].copy_from_slice(&special_x);
            }

            let y = Tensor::from_vec(yv.clone(), [n])?;
            let x = Tensor::from_vec(xv.clone(), [n])?;
            let want_yx = y.add(&x)?.to_vec::<f32>()?;
            let want_xy = x.add(&y)?.to_vec::<f32>()?;

            let ptr_before = y.storage_ptr_id();
            let ver_before = y.storage_version();
            let wgen_before = y.cell().write_generation();
            let cached_before = y.derived_f32(42, |s| s.first().copied().unwrap_or(0.0))?;
            let f16_before = y.to_f16_cached()?;
            assert!(y.has_f16_cache(), "n={n}: should populate cached F16 shadow");
            let out = {
                let _ng = no_grad();
                y.add_into_unique(&x)?
            };

            assert_eq!(out.storage_ptr_id(), ptr_before, "n={n}: should reuse storage");
            assert_eq!(out.storage_version(), ver_before + 1, "n={n}: should bump storage version");
            assert_eq!(out.cell().write_generation(), wgen_before + 1, "n={n}: should bump write_generation");
            assert!(!out.has_f16_cache(), "n={n}: should invalidate cached F16 shadow");
            let got = out.to_vec::<f32>()?;
            assert_bits_eq(&got, &want_yx, &format!("n={n} vs y.add(x)"));
            for (i, (&g, &w)) in got.iter().zip(&want_xy).enumerate() {
                if !(g.is_nan() && w.is_nan()) {
                    assert_eq!(g.to_bits(), w.to_bits(), "n={n}[{i}] vs x.add(y)");
                }
            }
            // Derived and F16 caches on `y` must have been invalidated by the in-place write.
            let cached_after = out.derived_f32(42, |s| s.first().copied().unwrap_or(0.0))?;
            assert!(!std::sync::Arc::ptr_eq(&cached_before, &cached_after));
            assert_eq!(cached_after.to_bits(), got.first().copied().unwrap_or(0.0).to_bits());
            let f16_after = out.to_f16_cached()?;
            assert!(!f16_after.same_storage(&f16_before), "n={n}: should rebuild F16 shadow");
            let got_f16 = f16_after.to_vec::<half::f16>()?;
            let want_f16 = out.to_dtype(DType::F16)?.to_vec::<half::f16>()?;
            assert_eq!(got_f16.len(), want_f16.len(), "n={n}: f16 shadow len mismatch");
            for (i, (&g, &w)) in got_f16.iter().zip(&want_f16).enumerate() {
                if !(g.is_nan() && w.is_nan()) {
                    assert_eq!(g.to_bits(), w.to_bits(), "n={n}[{i}] f16 shadow mismatch");
                }
            }
            // `x` must remain completely untouched.
            assert_bits_eq(&x.to_vec::<f32>()?, &xv, &format!("n={n} x untouched"));
        }

        // Empty multi-dim shape ([2, 0] has zero-stride outer dim) and rank-0 scalar.
        let _ng = no_grad();
        let e_y = Tensor::zeros([2, 0]);
        let e_ptr = e_y.storage_ptr_id();
        let e_out = e_y.add_into_unique(&Tensor::zeros([2, 0]))?;
        assert_eq!((e_out.dims(), e_out.storage_ptr_id()), (&[2, 0][..], e_ptr));

        let s_y = Tensor::scalar(2.5);
        let s_ptr = s_y.storage_ptr_id();
        let s_out = s_y.add_into_unique(&Tensor::scalar(-0.75))?;
        assert_eq!((s_out.item::<f32>()?, s_out.storage_ptr_id()), (1.75, s_ptr));

        // Contiguous `rhs` with non-zero offset (e.g. C3k2/C2Psa batch-1 channel narrow) still hits fast path.
        let big = Tensor::from_vec((0..16).map(|i| i as f32).collect(), [1, 2, 2, 4])?;
        let rhs_off = big.narrow(1, 1, 1)?;
        assert!(rhs_off.is_contiguous() && rhs_off.layout().offset() == 8);
        let y_off = Tensor::from_vec(vec![100.0f32; 8], [1, 1, 2, 4])?;
        let y_off_ptr = y_off.storage_ptr_id();
        let want_off = y_off.add(&rhs_off)?.to_vec::<f32>()?;
        let out_off = y_off.add_into_unique(&rhs_off)?;
        assert_eq!(out_off.storage_ptr_id(), y_off_ptr);
        assert_bits_eq(&out_off.to_vec::<f32>()?, &want_off, "rhs non-zero offset");
        assert_eq!(big.to_vec::<f32>()?, (0..16).map(|i| i as f32).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn add_into_unique_safe_fallbacks() -> Result<()> {
        let base_y = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let base_x = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];

        // 1. Cloned `y` (Arc::strong_count > 1): must allocate and leave clone untouched.
        {
            let _ng = no_grad();
            let y = Tensor::from_slice(&base_y, [2, 3])?;
            let y_keep = y.clone();
            let x = Tensor::from_slice(&base_x, [2, 3])?;
            let ptr = y.storage_ptr_id();
            let out = y.add_into_unique(&x)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(y_keep.to_vec::<f32>()?, base_y);
            assert_eq!(out.to_vec::<f32>()?, [11., 22., 33., 44., 55., 66.]);
        }

        // 2. Shared view / detached `y` (storage strong_count > 1): must not mutate view.
        {
            let _ng = no_grad();
            let y = Tensor::from_slice(&base_y, [2, 3])?;
            let y_det = y.detach();
            let x = Tensor::from_slice(&base_x, [2, 3])?;
            let ptr = y.storage_ptr_id();
            let out = y.add_into_unique(&x)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(y_det.to_vec::<f32>()?, base_y);
            assert_eq!(out.to_vec::<f32>()?, [11., 22., 33., 44., 55., 66.]);
        }

        // 3. Aliased `y.add_into_unique(&y_alias)` (same storage cell).
        {
            let _ng = no_grad();
            let y = Tensor::from_slice(&base_y, [2, 3])?;
            let y_alias = y.detach();
            let ptr = y.storage_ptr_id();
            let out = y.add_into_unique(&y_alias)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(y_alias.to_vec::<f32>()?, base_y);
            assert_eq!(out.to_vec::<f32>()?, [2., 4., 6., 8., 10., 12.]);
        }

        // 4. Non-zero storage offset on `self` (even when uniquely owned after dropping parent).
        {
            let _ng = no_grad();
            let parent = Tensor::from_slice(&base_y, [2, 3])?;
            let y = parent.narrow(0, 1, 1)?;
            drop(parent);
            assert!(y.is_contiguous() && y.layout().offset() == 3);
            let ptr = y.storage_ptr_id();
            let x = Tensor::from_slice(&[10., 20., 30.], [1, 3])?;
            let out = y.add_into_unique(&x)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(out.to_vec::<f32>()?, [14., 25., 36.]);
        }

        // 4b. Uniquely owned prefix-narrowed view (`offset == 0`, `storage.len() > numel()`):
        // must fall back without bumping version/write_gen, clearing caches, or keeping oversized storage.
        {
            let _ng = no_grad();
            let parent = Tensor::from_slice(&base_y, [2, 3])?;
            let _parent_f16 = parent.to_f16_cached()?;
            let mut y = parent.narrow(0, 0, 1)?;
            drop(parent);
            assert_eq!(y.storage_ref_count(), 1);
            assert!(y.is_contiguous() && y.layout().offset() == 0);
            assert_eq!(y.cell().read().len(), 6);
            assert!(y.has_f16_cache());
            let cached_before = y.derived_f32(7, |s| s[0])?;
            let ver_before = y.storage_version();
            let wgen_before = y.cell().write_generation();
            let ptr = y.storage_ptr_id();
            let x = Tensor::from_slice(&[10., 20., 30.], [1, 3])?;

            assert!(!y.try_add_into_unique_in_place(&x));
            assert_eq!(y.storage_version(), ver_before);
            assert_eq!(y.cell().write_generation(), wgen_before);
            assert!(y.has_f16_cache());
            assert!(std::sync::Arc::ptr_eq(&cached_before, &y.derived_f32(7, |s| s[0])?));
            assert_eq!(y.to_vec::<f32>()?, [1., 2., 3.]);

            let out = y.add_into_unique(&x)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(out.cell().read().len(), out.numel());
            assert_eq!(out.storage_version(), 0);
            assert_eq!(out.to_vec::<f32>()?, [11., 22., 33.]);

            // Empty prefix-narrowed view over oversized storage also falls back to tight storage.
            let parent_empty = Tensor::from_slice(&base_y, [2, 3])?;
            let mut y_empty = parent_empty.narrow(0, 0, 0)?;
            drop(parent_empty);
            let empty_ptr = y_empty.storage_ptr_id();
            let x_empty = Tensor::zeros([0, 3]);
            assert!(!y_empty.try_add_into_unique_in_place(&x_empty));
            assert_eq!(y_empty.storage_version(), 0);
            let out_empty = y_empty.add_into_unique(&x_empty)?;
            assert_ne!(out_empty.storage_ptr_id(), empty_ptr);
            assert_eq!(out_empty.cell().read().len(), 0);
        }

        // 5. Strided `self` (transposed, uniquely owned) and strided `rhs`.
        {
            let _ng = no_grad();
            let y_t = Tensor::from_slice(&base_y, [2, 3])?.t()?;
            let x = Tensor::from_slice(&base_x, [3, 2])?;
            let ptr = y_t.storage_ptr_id();
            let want = y_t.add(&x)?.to_vec::<f32>()?;
            let out = y_t.add_into_unique(&x)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(out.to_vec::<f32>()?, want);

            let y = Tensor::from_slice(&base_y, [3, 2])?;
            let x_t = Tensor::from_slice(&base_x, [2, 3])?.t()?;
            let ptr2 = y.storage_ptr_id();
            let want2 = y.add(&x_t)?.to_vec::<f32>()?;
            let out2 = y.add_into_unique(&x_t)?;
            assert_ne!(out2.storage_ptr_id(), ptr2);
            assert_eq!(out2.to_vec::<f32>()?, want2);
        }

        // 6. Broadcast shapes (`[2, 3] + [3]` and `[1, 3] + [2, 3]`).
        {
            let _ng = no_grad();
            let y = Tensor::from_slice(&base_y, [2, 3])?;
            let b = Tensor::from_slice(&[10., 20., 30.], [3])?;
            let ptr = y.storage_ptr_id();
            let out = y.add_into_unique(&b)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(out.to_vec::<f32>()?, [11., 22., 33., 14., 25., 36.]);

            let y2 = Tensor::from_slice(&[10., 20., 30.], [1, 3])?;
            let x2 = Tensor::from_slice(&base_y, [2, 3])?;
            let ptr2 = y2.storage_ptr_id();
            let out2 = y2.add_into_unique(&x2)?;
            assert_ne!(out2.storage_ptr_id(), ptr2);
            assert_eq!(
                (out2.dims(), out2.to_vec::<f32>()?),
                (&[2, 3][..], vec![11., 22., 33., 14., 25., 36.])
            );
        }

        // 7. Grad enabled (even with non-grad leaves) and requires_grad under `no_grad`.
        {
            let y = Tensor::from_slice(&base_y, [2, 3])?;
            let x = Tensor::from_slice(&base_x, [2, 3])?;
            let ptr = y.storage_ptr_id();
            let out = y.add_into_unique(&x)?;
            assert_ne!(out.storage_ptr_id(), ptr);
            assert_eq!(out.to_vec::<f32>()?, [11., 22., 33., 44., 55., 66.]);

            let yg = Tensor::from_slice(&base_y, [2, 3])?.requires_grad_();
            let xg = Tensor::from_slice(&base_x, [2, 3])?.requires_grad_();
            let sum = yg.clone().add_into_unique(&xg)?.sum_all()?;
            let gs = sum.backward()?;
            assert_eq!(gs.get(&yg).unwrap().to_vec::<f32>()?, [1.0; 6]);
            assert_eq!(gs.get(&xg).unwrap().to_vec::<f32>()?, [1.0; 6]);

            let _ng = no_grad();
            let yr = Tensor::from_slice(&base_y, [2, 3])?.requires_grad_();
            let xr = Tensor::from_slice(&base_x, [2, 3])?;
            let ptr_r = yr.storage_ptr_id();
            assert_ne!(yr.add_into_unique(&xr)?.storage_ptr_id(), ptr_r);

            let yn = Tensor::from_slice(&base_y, [2, 3])?;
            let xr2 = Tensor::from_slice(&base_x, [2, 3])?.requires_grad_();
            let ptr_n = yn.storage_ptr_id();
            assert_ne!(yn.add_into_unique(&xr2)?.storage_ptr_id(), ptr_n);
        }

        // 8. Non-CPU device and F16 dtype fall back cleanly.
        {
            let dev = Device::Gpu(51);
            MockF16Backend::register(dev)?;
            let _ng = no_grad();
            let y_dev = Tensor::from_slice(&base_y, [2, 3])?.to_device(dev)?;
            let x_dev = Tensor::from_slice(&base_x, [2, 3])?.to_device(dev)?;
            let ptr_dev = y_dev.storage_ptr_id();
            let out_dev = y_dev.add_into_unique(&x_dev)?;
            assert_ne!(out_dev.storage_ptr_id(), ptr_dev);
            assert_eq!(out_dev.to_vec::<f32>()?, [11., 22., 33., 44., 55., 66.]);

            let y_f16 = Tensor::from_slice(&base_y, [2, 3])?.to_device(dev)?.to_dtype(DType::F16)?;
            let x_f16 = Tensor::from_slice(&base_x, [2, 3])?.to_device(dev)?.to_dtype(DType::F16)?;
            let out_f16 = y_f16.add_into_unique(&x_f16)?;
            assert_eq!(out_f16.dtype(), DType::F16);
            assert_eq!(out_f16.to_dtype(DType::F32)?.to_vec::<f32>()?, [11., 22., 33., 44., 55., 66.]);
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn add_into_unique_fifo_pool_writer_does_not_deadlock() -> Result<()> {
        let n = PAR_MIN + 64;
        let lhs = Tensor::full([n], 2.0);
        let rhs = Tensor::full([n], 1.0);
        let rhs_writer = rhs.clone();
        let ptr_before = lhs.storage_ptr_id();

        // FIFO scheduling exposes any Rayon join under `rhs`'s read guard: a queued writer on
        // `rhs` would run on the same worker before the nested join's remaining chunks.
        #[allow(deprecated)]
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn(move || {
            let (out, ()) = rayon::join(
                || {
                    let _ng = no_grad();
                    lhs.add_into_unique(&rhs).unwrap()
                },
                || {
                    let _ng = no_grad();
                    rhs_writer.fill_assign(9.0).unwrap();
                },
            );
            tx.send((out, rhs)).unwrap();
        });
        let (out, rhs_after) = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("add_into_unique deadlocked on 1-worker FIFO Rayon pool with queued rhs writer");
        assert_eq!(out.storage_ptr_id(), ptr_before);
        let out_vec = out.to_vec::<f32>()?;
        assert!(out_vec.iter().all(|&v| v == 3.0));
        let rhs_vec = rhs_after.to_vec::<f32>()?;
        assert!(rhs_vec.iter().all(|&v| v == 9.0));
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn add_into_unique_derived_drop_touching_rhs_does_not_deadlock() -> Result<()> {
        struct WriteOnDrop(Tensor);
        impl Drop for WriteOnDrop {
            fn drop(&mut self) {
                let _ng = no_grad();
                let _ = self.0.fill_assign(5.0);
            }
        }

        let y = Tensor::full([16], 2.0);
        let x = Tensor::full([16], 1.0);
        let ptr_before = y.storage_ptr_id();
        let _ = y.derived_f32(99, |_| WriteOnDrop(x.clone()))?;
        assert_eq!(x.to_vec::<f32>()?, vec![1.0; 16]);

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ng = no_grad();
            let out = y.add_into_unique(&x).unwrap();
            tx.send((out.storage_ptr_id(), out.to_vec::<f32>().unwrap(), x.to_vec::<f32>().unwrap()))
                .unwrap();
        });
        let (ptr_after, got, x_after) = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("derived cache destructor deadlocked against rhs read guard");
        assert_eq!(ptr_after, ptr_before);
        assert_eq!(x_after, vec![5.0; 16]);
        assert_eq!(got, vec![7.0; 16]);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn add_into_unique_respects_multithread_serial_cutoff() -> Result<()> {
        let n = Tensor::INPLACE_UNIQUE_SERIAL_MAX + 64;
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let multi = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        let (ptr_before_1, out_1) = single.install(|| {
            let _ng = no_grad();
            let lhs = Tensor::full([n], 2.0);
            let rhs = Tensor::full([n], 3.0);
            let ptr = lhs.storage_ptr_id();
            (ptr, lhs.add_into_unique(&rhs).unwrap())
        });
        assert_eq!(out_1.storage_ptr_id(), ptr_before_1);
        assert_eq!(out_1.to_vec::<f32>()?[n - 1], 5.0);

        let (ptr_before_2, out_2) = multi.install(|| {
            let _ng = no_grad();
            let lhs = Tensor::full([n], 2.0);
            let rhs = Tensor::full([n], 3.0);
            let ptr = lhs.storage_ptr_id();
            (ptr, lhs.add_into_unique(&rhs).unwrap())
        });
        assert_ne!(out_2.storage_ptr_id(), ptr_before_2);
        assert_eq!(out_2.to_vec::<f32>()?[n - 1], 5.0);
        Ok(())
    }
}

//! In-place updates for optimizers and buffers (refuse grad tensors outside `no_grad`, bump storage version).

use super::check_inplace_grad;
use crate::backend::{BinaryOp, View};
use crate::cpu::elementwise::{InplaceOp, binary_inplace, mul_scalar_inplace};
use crate::{Error, Result, Tensor};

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
}

#[cfg(test)]
mod tests {
    use crate::{Error, Result, Tensor, no_grad};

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
}

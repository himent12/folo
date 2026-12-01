//! `+ - * /` and unary `-` on `Tensor`, `&Tensor` and `f32` (all returning `Result<Tensor>`).

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::{Result, Tensor};

macro_rules! impl_op {
    ($trait:ident::$method:ident, $lhs:ty, $rhs:ty, |$a:ident, $b:ident| $body:expr) => {
        impl $trait<$rhs> for $lhs {
            type Output = Result<Tensor>;
            fn $method(self, $b: $rhs) -> Result<Tensor> {
                let $a = self;
                $body
            }
        }
    };
}

macro_rules! bin_ops {
    ($($trait:ident, $method:ident, $tfn:ident, $sfn:ident, $rfn:ident;)*) => {$(
        impl_op!($trait::$method, &Tensor, &Tensor, |a, b| Tensor::$tfn(a, b));
        impl_op!($trait::$method, &Tensor, Tensor, |a, b| Tensor::$tfn(a, &b));
        impl_op!($trait::$method, Tensor, &Tensor, |a, b| Tensor::$tfn(&a, b));
        impl_op!($trait::$method, Tensor, Tensor, |a, b| Tensor::$tfn(&a, &b));
        impl_op!($trait::$method, &Tensor, f32, |a, b| Tensor::$sfn(a, b));
        impl_op!($trait::$method, Tensor, f32, |a, b| Tensor::$sfn(&a, b));
        impl_op!($trait::$method, f32, &Tensor, |a, b| Tensor::$rfn(b, a));
        impl_op!($trait::$method, f32, Tensor, |a, b| Tensor::$rfn(&b, a));
    )*};
}

bin_ops! {
    Add, add, add, add_scalar, add_scalar;
    Sub, sub, sub, sub_scalar, rsub_scalar;
    Mul, mul, mul, mul_scalar, mul_scalar;
    Div, div, div, div_scalar, rdiv_scalar;
}

impl Neg for &Tensor {
    type Output = Result<Tensor>;
    fn neg(self) -> Result<Tensor> {
        Tensor::neg(self)
    }
}
impl Neg for Tensor {
    type Output = Result<Tensor>;
    fn neg(self) -> Result<Tensor> {
        Tensor::neg(&self)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Result, Tensor};

    #[test]
    fn operators() -> Result<()> {
        let (a, b) = (Tensor::from_slice(&[1.0f32, 2.0], [2])?, Tensor::from_slice(&[3.0f32, 4.0], [2])?);
        assert_eq!((&a + &b)?.to_vec::<f32>()?, [4.0, 6.0]);
        assert_eq!((&b - &a)?.to_vec::<f32>()?, [2.0, 2.0]);
        assert_eq!((a.clone() * b.clone())?.to_vec::<f32>()?, [3.0, 8.0]);
        assert_eq!((&b / 2.0)?.to_vec::<f32>()?, [1.5, 2.0]);
        assert_eq!((1.0 - &a)?.to_vec::<f32>()?, [0.0, -1.0]);
        assert_eq!((8.0 / &b)?.to_vec::<f32>()?, [8.0 / 3.0, 2.0]);
        assert_eq!((2.0 * a.clone())?.to_vec::<f32>()?, [2.0, 4.0]);
        assert_eq!((-&a)?.to_vec::<f32>()?, [-1.0, -2.0]);
        assert_eq!(((&a + 1.0)? * &b)?.to_vec::<f32>()?, [6.0, 12.0]);
        assert!((&a + &Tensor::zeros([3])).is_err());
        Ok(())
    }
}

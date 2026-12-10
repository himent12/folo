//! Elementwise unary and broadcasting binary ops.

use super::{grads, with_views_of};
use crate::backend::{BinaryOp, UnaryOp};
use crate::{DType, Error, Result, Shape, Tensor};

macro_rules! forward_ops {
    (
        unary { $($un:ident => $uo:expr, $ud:literal;)* }
        scalar { $($sn:ident($sa:ident: f32) => $so:expr, $sd:literal;)* }
        binary { $($bn:ident => $bo:ident, $bd:literal;)* }
        cmp_scalar { $($cn:ident => $co:ident, $cd:literal;)* }
    ) => {
        impl Tensor {
            $(#[doc = $ud] pub fn $un(&self) -> Result<Tensor> { self.unary($uo) })*
            $(#[doc = $sd] pub fn $sn(&self, $sa: f32) -> Result<Tensor> { self.unary($so) })*
            $(#[doc = $bd] pub fn $bn(&self, other: &Tensor) -> Result<Tensor> { self.binary(BinaryOp::$bo, other) })*
            $(#[doc = $cd] pub fn $cn(&self, c: f32) -> Result<Tensor> { self.$co(&self.scalar_like(c)?) })*
        }
    };
}

forward_ops! {
    unary {
        neg => UnaryOp::Neg, "`-x`.";
        abs => UnaryOp::Abs, "`|x|`.";
        exp => UnaryOp::Exp, "`e^x`.";
        log => UnaryOp::Log, "Natural logarithm.";
        sqrt => UnaryOp::Sqrt, "Square root.";
        rsqrt => UnaryOp::Rsqrt, "`1 / sqrt(x)`.";
        recip => UnaryOp::Recip, "`1 / x`.";
        square => UnaryOp::Square, "`x * x`.";
        sin => UnaryOp::Sin, "Sine.";
        cos => UnaryOp::Cos, "Cosine.";
        tanh => UnaryOp::Tanh, "Hyperbolic tangent.";
        atan => UnaryOp::Atan, "Arctangent.";
        asin => UnaryOp::Asin, "Arcsine (NaN outside `[-1, 1]`).";
        acos => UnaryOp::Acos, "Arccosine (NaN outside `[-1, 1]`).";
        erf => UnaryOp::Erf, "Error function.";
        sigmoid => UnaryOp::Sigmoid, "`1 / (1 + e^-x)`.";
        silu => UnaryOp::Silu, "`x * sigmoid(x)`.";
        gelu => UnaryOp::Gelu, "Gaussian error linear unit (tanh approximation).";
        relu => UnaryOp::Relu, "`max(x, 0)`.";
        hardswish => UnaryOp::Hardswish, "`x * relu6(x + 3) / 6`.";
        softplus => UnaryOp::Softplus, "`ln(1 + e^x)`, stable for large `|x|`.";
        floor => UnaryOp::Floor, "Round down (zero gradient).";
        ceil => UnaryOp::Ceil, "Round up (zero gradient).";
        round => UnaryOp::Round, "Round half away from zero (zero gradient).";
        sign => UnaryOp::Sign, "`-1`, `0`, or `1` (zero gradient).";
    }
    scalar {
        leaky_relu(slope: f32) => UnaryOp::LeakyRelu(slope), "`x` for `x > 0`, else `slope * x`.";
        powf(p: f32) => UnaryOp::PowScalar(p), "`x^p` for scalar `p`.";
        add_scalar(c: f32) => UnaryOp::AddScalar(c), "`x + c`.";
        sub_scalar(c: f32) => UnaryOp::AddScalar(-c), "`x - c`.";
        mul_scalar(c: f32) => UnaryOp::MulScalar(c), "`x * c`.";
        div_scalar(c: f32) => UnaryOp::DivScalar(c), "`x / c`.";
        rsub_scalar(c: f32) => UnaryOp::RSubScalar(c), "`c - x`.";
        rdiv_scalar(c: f32) => UnaryOp::RDivScalar(c), "`c / x`.";
        maximum_scalar(c: f32) => UnaryOp::MaxScalar(c), "`max(x, c)`.";
        minimum_scalar(c: f32) => UnaryOp::MinScalar(c), "`min(x, c)`.";
    }
    binary {
        add => Add, "`self + other` with broadcasting.";
        sub => Sub, "`self - other` with broadcasting.";
        mul => Mul, "`self * other` with broadcasting.";
        div => Div, "`self / other` with broadcasting.";
        pow => Pow, "`self ^ other` with broadcasting.";
        maximum => Maximum, "Elementwise maximum (ties split gradient evenly).";
        minimum => Minimum, "Elementwise minimum (ties split gradient evenly).";
        atan2 => Atan2, "`atan2(y = self, x = other)` with broadcasting (0 gradient at origin).";
        eq => Eq, "`self == other` as a 0/1 mask.";
        ne => Ne, "`self != other` as a 0/1 mask.";
        gt => Gt, "`self > other` as a 0/1 mask.";
        ge => Ge, "`self >= other` as a 0/1 mask.";
        lt => Lt, "`self < other` as a 0/1 mask.";
        le => Le, "`self <= other` as a 0/1 mask.";
    }
    cmp_scalar {
        eq_scalar => eq, "`self == c` as a 0/1 mask.";
        gt_scalar => gt, "`self > c` as a 0/1 mask.";
        ge_scalar => ge, "`self >= c` as a 0/1 mask.";
        lt_scalar => lt, "`self < c` as a 0/1 mask.";
        le_scalar => le, "`self <= c` as a 0/1 mask.";
    }
}

impl Tensor {
    /// Apply an elementwise op (`F32`, or `F16` on `F16`-capable backends).
    pub fn unary(&self, op: UnaryOp) -> Result<Tensor> {
        let name = op.name();
        self.check_float(name)?;
        let b = self.backend()?;
        let out = Tensor::wrap(self.with_view(|v| b.unary(op, v))?, self.shape().clone(), name)?;
        Ok(match op {
            UnaryOp::AddScalar(_) => {
                out.maybe_track_none(name, &[self], || |g: &Tensor| Ok(grads![Some(g.clone())]))
            }
            UnaryOp::Neg | UnaryOp::RSubScalar(_) => {
                out.maybe_track_none(name, &[self], || |g: &Tensor| Ok(grads![Some(g.neg()?)]))
            }
            UnaryOp::MulScalar(c) => {
                out.maybe_track_none(name, &[self], || move |g: &Tensor| Ok(grads![Some(g.mul_scalar(c)?)]))
            }
            UnaryOp::DivScalar(c) => {
                out.maybe_track_none(name, &[self], || move |g: &Tensor| Ok(grads![Some(g.div_scalar(c)?)]))
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Sign | UnaryOp::PowScalar(0.0) => {
                out.maybe_track_none(name, &[self], || |g: &Tensor| Ok(grads![Some(g.zeros_like()?)]))
            }
            _ => out.maybe_track_only_saved(name, &[self], &[self], || {
                let x = self.detach();
                move |g| Ok(grads![Some(x.unary_grad(op, g)?)])
            }),
        })
    }

    pub(crate) fn unary_grad(&self, op: UnaryOp, g: &Tensor) -> Result<Tensor> {
        let b = self.backend()?;
        let s = with_views_of([self, g], |[x, g]| b.unary_backward(op, x, g))?;
        Tensor::wrap(s, self.shape().clone(), op.name())
    }

    /// `min(max(x, lo), hi)`.
    pub fn clamp(&self, lo: f32, hi: f32) -> Result<Tensor> {
        if lo > hi {
            return Err(Error::invalid_arg("clamp", format!("min {lo} > max {hi}")));
        }
        self.unary(UnaryOp::Clamp(lo, hi))
    }

    /// Apply a broadcasting binary op (comparisons produce 0/1 masks without gradient).
    pub fn binary(&self, op: BinaryOp, other: &Tensor) -> Result<Tensor> {
        let name = op.name();
        self.check_same_device(other, name)?;
        self.check_float(name)?;
        other.check_float_like(self, name)?;
        let b = self.backend()?;
        let (shape, s) =
            self.with_broadcast(other, name, |shape, va, vb| Ok((shape.clone(), b.binary(op, va, vb)?)))?;
        let out = Tensor::wrap(s, shape, name)?;
        if op.is_comparison() || !Tensor::needs_track(&[self, other]) {
            return Ok(out);
        }
        let (need_a, need_b) = (self.requires_grad(), other.requires_grad());
        Ok(match op {
            BinaryOp::Add => out.maybe_track_none(name, &[self, other], || {
                let sa = need_a.then(|| self.shape().clone());
                let sb = need_b.then(|| other.shape().clone());
                move |g| {
                    let ga = sa.as_ref().map(|s| g.sum_to(s)).transpose()?;
                    let gb = sb.as_ref().map(|s| g.sum_to(s)).transpose()?;
                    Ok(grads![ga, gb])
                }
            }),
            BinaryOp::Sub => out.maybe_track_none(name, &[self, other], || {
                let sa = need_a.then(|| self.shape().clone());
                let sb = need_b.then(|| other.shape().clone());
                move |g| {
                    let ga = sa.as_ref().map(|s| g.sum_to(s)).transpose()?;
                    let gb = sb.as_ref().map(|s| g.neg()?.sum_to(s)).transpose()?;
                    Ok(grads![ga, gb])
                }
            }),
            BinaryOp::Mul => {
                let mut saved: smallvec::SmallVec<[&Tensor; 2]> = smallvec::SmallVec::new();
                if need_a {
                    saved.push(other);
                }
                if need_b {
                    saved.push(self);
                }
                out.maybe_track_only_saved(name, &[self, other], &saved, || {
                    let ga_ctx = need_a.then(|| (self.shape().clone(), other.detach()));
                    let gb_ctx = need_b.then(|| (other.shape().clone(), self.detach()));
                    move |g| {
                        let ga = ga_ctx.as_ref().map(|(s, y)| g.mul(y)?.sum_to(s)).transpose()?;
                        let gb = gb_ctx.as_ref().map(|(s, x)| g.mul(x)?.sum_to(s)).transpose()?;
                        Ok(grads![ga, gb])
                    }
                })
            }
            BinaryOp::Div => {
                let mut saved: smallvec::SmallVec<[&Tensor; 2]> = smallvec::smallvec![other];
                if need_b {
                    saved.push(self);
                }
                out.maybe_track_only_saved(name, &[self, other], &saved, || {
                    let sa = need_a.then(|| self.shape().clone());
                    let gb_ctx = need_b.then(|| (other.shape().clone(), self.detach()));
                    let y = other.detach();
                    move |g| {
                        let ga = sa.as_ref().map(|s| g.div(&y)?.sum_to(s)).transpose()?;
                        let gb = gb_ctx
                            .as_ref()
                            .map(|(s, x)| g.mul(&x.div(&y)?)?.div(&y)?.neg()?.sum_to(s))
                            .transpose()?;
                        Ok(grads![ga, gb])
                    }
                })
            }
            _ => out.maybe_track_only_saved(name, &[self, other], &[self, other], || {
                let (x, y) = (self.detach(), other.detach());
                move |g| binary_backward(op, &x, &y, need_a, need_b, g)
            }),
        })
    }

    /// Sum `self` (a broadcast result) down to `shape` (reverse of broadcasting).
    pub fn sum_to(&self, shape: &Shape) -> Result<Tensor> {
        if self.shape() == shape {
            return Ok(self.clone());
        }
        if !shape.broadcasts_to(self.shape()) {
            return Err(Error::ShapeMismatch { op: "sum_to", lhs: self.shape().clone(), rhs: shape.clone() });
        }
        let off = self.rank() - shape.rank();
        let dims: crate::shape::DimVec =
            (0..self.rank()).filter(|&d| d < off || (shape[d - off] == 1 && self.dims()[d] != 1)).collect();
        let s = if dims.is_empty() { self.clone() } else { self.sum(dims, true)? };
        s.reshape(shape)
    }

    pub(crate) fn scalar_like(&self, v: f32) -> Result<Tensor> {
        let dt = if self.dtype().is_float() { self.dtype() } else { DType::F32 };
        Tensor::full_with(Shape::scalar(), v as f64, dt, self.device())
    }
}

fn binary_backward(
    op: BinaryOp,
    a: &Tensor,
    b: &Tensor,
    need_a: bool,
    need_b: bool,
    g: &Tensor,
) -> Result<smallvec::SmallVec<[Option<Tensor>; 2]>> {
    let (sa, sb) = (a.shape(), b.shape());
    macro_rules! side {
        ($need:expr, $s:expr, $e:expr) => {
            if $need { Some(($e)?.sum_to($s)?) } else { None }
        };
    }
    Ok(match op {
        BinaryOp::Pow => grads![
            side!(
                need_a,
                sa,
                b.eq_scalar(0.0)?
                    .where_cond(&a.scalar_like(0.0)?, &g.mul(b)?.mul(&a.pow(&b.sub_scalar(1.0)?)?)?)
            ),
            side!(need_b, sb, {
                let pos = a.gt_scalar(0.0)?;
                let ln =
                    pos.where_cond(&pos.where_cond(a, &a.scalar_like(1.0)?)?.log()?, &a.scalar_like(0.0)?)?;
                g.mul(&a.pow(b)?)?.mul(&ln)
            })
        ],
        BinaryOp::Atan2 => {
            let (ga, gb) = atan2_grads(a, b, g)?;
            grads![side!(need_a, sa, Ok(ga)), side!(need_b, sb, Ok(gb))]
        }
        BinaryOp::Maximum | BinaryOp::Minimum => {
            let wa =
                if op == BinaryOp::Maximum { a.gt(b)? } else { a.lt(b)? }.add(&a.eq(b)?.mul_scalar(0.5)?)?;
            grads![side!(need_a, sa, g.mul(&wa)), side!(need_b, sb, g.mul(&wa.rsub_scalar(1.0)?))]
        }
        _ => grads![None, None],
    })
}

fn atan2_grads(a: &Tensor, b: &Tensor, g: &Tensor) -> Result<(Tensor, Tensor)> {
    let shape = g.shape().clone();
    if g.device().is_cpu() {
        let (y, x, gv) = (
            a.broadcast_to(&shape)?.to_vec::<f32>()?,
            b.broadcast_to(&shape)?.to_vec::<f32>()?,
            g.to_vec::<f32>()?,
        );
        let (mut ga, mut gb) = (vec![0f32; gv.len()], vec![0f32; gv.len()]);
        for i in 0..gv.len() {
            let (yv, xv, gv) = (y[i] as f64, x[i] as f64, gv[i] as f64);
            let r2 = xv * xv + yv * yv;
            if r2 != 0.0 {
                (ga[i], gb[i]) = ((gv * xv / r2) as f32, (-gv * yv / r2) as f32);
            }
        }
        return Ok((Tensor::from_vec(ga, shape.clone())?, Tensor::from_vec(gb, shape)?));
    }
    let m = a.abs()?.maximum(&b.abs()?)?;
    let origin = m.eq_scalar(0.0)?;
    let m = origin.where_cond(&a.scalar_like(1.0)?, &m)?;
    let (ys, xs) = (a.div(&m)?, b.div(&m)?);
    let r2 = origin.where_cond(&a.scalar_like(1.0)?, &ys.square()?.add(&xs.square()?)?)?;
    let part = |s: &Tensor| g.mul(s)?.div(&r2)?.div(&m);
    Ok((part(&xs)?, part(&ys)?.neg()?))
}

#[cfg(test)]
mod tests {
    use crate::{Grads, Result, Tensor};

    fn t(v: &[f32], s: &[usize]) -> Tensor {
        Tensor::from_slice(v, s).unwrap()
    }
    fn leaf1(v: f32) -> Tensor {
        t(&[v], &[1]).requires_grad_()
    }
    fn v1(x: &Tensor) -> Vec<f32> {
        x.to_vec::<f32>().unwrap()
    }
    fn gi(g: &Grads, x: &Tensor) -> f64 {
        g.get(x).unwrap().item::<f32>().unwrap() as f64
    }
    fn close(got: Tensor, want: &[f32]) {
        let a = v1(&got);
        assert!(a.iter().zip(want).all(|(p, q)| (p - q).abs() < 1e-5), "{a:?} vs {want:?}");
    }

    #[test]
    fn broadcasting_unary_and_parallel() -> Result<()> {
        let a = t(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        assert_eq!(v1(&a.add(&t(&[10., 20., 30.], &[3]))?), [11., 22., 33., 14., 25., 36.]);
        assert_eq!(v1(&a.mul(&t(&[1., 2.], &[2, 1]))?), [1., 2., 3., 8., 10., 12.]);
        assert_eq!(v1(&a.t()?.mul(&t(&[1., -1.], &[2]))?), [1., -4., 2., -5., 3., -6.]);
        let e = a.sub(&t(&[1., 2.], &[2])).unwrap_err().to_string();
        assert!(e.contains("sub") && e.contains("[2, 3]") && e.contains("[2]"), "{e}");
        let outer = t(&[1., 2.], &[2, 1]).add(&t(&[10., 20., 30.], &[1, 3]))?;
        assert_eq!((outer.dims(), v1(&outer)), (&[2, 3][..], vec![11., 21., 31., 12., 22., 32.]));

        let v = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
        let (x, sig) = (t(&v, &[5]), v.map(|z| 1.0 / (1.0 + (-z).exp())));
        close(x.relu()?, &[0., 0., 0., 0.5, 2.]);
        close(x.leaky_relu(0.1)?, &[-0.2, -0.05, 0., 0.5, 2.]);
        close(x.sigmoid()?, &sig);
        close(x.silu()?, &std::array::from_fn::<f32, 5, _>(|i| v[i] * sig[i]));
        close(x.hardswish()?, &[-2. / 6., -0.5 * 2.5 / 6., 0., 0.5 * 3.5 / 6., 2. * 5. / 6.]);
        close(x.softplus()?, &v.map(|z| z.exp().ln_1p()));
        close(x.clamp(-1., 1.)?, &[-1., -0.5, 0., 0.5, 1.]);
        close(x.abs()?.sqrt()?, &v.map(|z| z.abs().sqrt()));
        close(x.tanh()?, &v.map(f32::tanh));
        close(x.gt_scalar(0.)?, &[0., 0., 0., 1., 1.]);
        close(x.le(&t(&[0.], &[1]))?, &[1., 1., 1., 0., 0.]);
        close(x.mul_scalar(2.)?.add_scalar(1.)?, &[-3., 0., 1., 2., 5.]);
        close(x.rsub_scalar(1.)?, &[3., 1.5, 1., 0.5, -1.]);
        close(x.maximum(&t(&[0.25], &[]))?, &[0.25, 0.25, 0.25, 0.5, 2.]);
        close(x.square()?, &[4., 0.25, 0., 0.25, 4.]);
        close(x.exp()?.log()?, &v);
        close(x.atan()?, &v.map(f32::atan));
        close(x.mul_scalar(0.4)?.asin()?, &v.map(|z| (z * 0.4).asin()));
        close(x.mul_scalar(0.4)?.acos()?, &v.map(|z| (z * 0.4).acos()));
        close(x.floor()?, &[-2., -1., 0., 0., 2.]);
        close(x.ceil()?, &[-2., 0., 0., 1., 2.]);
        close(x.round()?, &[-2., -1., 0., 1., 2.]);
        close(x.sign()?, &[-1., -1., 0., 1., 1.]);
        close(x.erf()?, &[-0.995_322_3, -0.520_499_9, 0., 0.520_499_9, 0.995_322_3]);
        close(
            t(&[1., 1., -1., -1., 0., 2.], &[6]).atan2(&t(&[1., -1., -1., 1., -3., 0.], &[6]))?,
            &[(1f32, 1f32), (1., -1.), (-1., -1.), (-1., 1.), (0., -3.), (2., 0.)].map(|(a, b)| a.atan2(b)),
        );
        for v in [1e-30f32, 1e-20, 1.0, 1e20, 3e38] {
            let (yv, xv) = (leaf1(v), leaf1(v));
            let (g, want) = (yv.atan2(&xv)?.sum_all()?.backward()?, 0.5 / v as f64);
            assert!((gi(&g, &yv) - want).abs() <= 1e-6 * want && (gi(&g, &xv) + want).abs() <= 1e-6 * want);
        }
        let tiny = f32::from_bits(1);
        for (yv, xv, gv) in [
            (1e-30f32, 1e-20f32, 1e20f32),
            (1e-39, 0., 1.),
            (3., -4e30, 1e-10),
            (-2e-38, 5e-39, 1.),
            (tiny, tiny, tiny),
            (1e-40, 1e-30, 1e-38),
            (1e30, -1e-30, 3e38),
        ] {
            let (y, x) = (leaf1(yv), leaf1(xv));
            let (g, (y64, x64, g64)) =
                (y.atan2(&x)?.backward_with(&t(&[gv], &[1]))?, (yv as f64, xv as f64, gv as f64));
            let r2 = y64 * y64 + x64 * x64;
            for (got, want) in [(gi(&g, &y), g64 * x64 / r2), (gi(&g, &x), -g64 * y64 / r2)] {
                assert!(got == want as f32 as f64 || (got - want).abs() <= 1e-6 * want.abs() + 1e-44);
            }
        }
        let xa = t(&[1e20, -3e15, 0.5], &[3]).requires_grad_();
        let ga = xa.atan()?.backward_with(&t(&[1e20, 1.0, 2.0], &[3]))?.get(&xa).unwrap().clone();
        let gv = v1(&ga);
        close(ga, &[1e-20, (1.0 / 9e30f64) as f32, 1.6]);
        assert!((gv[0] / 1e-20 - 1.0).abs() < 1e-6 && (gv[1] as f64 * 9e30 - 1.0).abs() < 1e-5);
        for xv in [1.0f32, 11.0] {
            let xe = leaf1(xv);
            let got = gi(&xe.erf()?.backward_with(&t(&[3.2e38], &[1]))?, &xe);
            let want = 3.2e38f64 * std::f64::consts::FRAC_2_SQRT_PI * (-(xv as f64).powi(2)).exp();
            assert!((got - want).abs() <= 1e-6 * want);
        }
        let (yv, xv) = (leaf1(0.), leaf1(0.));
        let g = yv.atan2(&xv)?.sum_all()?.backward()?;
        assert_eq!((gi(&g, &yv), gi(&g, &xv)), (0., 0.));
        assert!(Tensor::from_slice(&[1u8], [1])?.exp().is_err());

        let mut rng = crate::rng::Rng::seed(3);
        let (pa, pb) =
            (Tensor::randn([64, 1024], 0.0, 1.0, &mut rng), Tensor::randn([1024], 0.0, 1.0, &mut rng));
        let (r, av, bv) = (v1(&pa.add(&pb)?), v1(&pa), v1(&pb));
        assert!(r.iter().enumerate().all(|(i, &val)| val == av[i] + bv[i % 1024]));
        assert_eq!(v1(&pa.t()?.silu()?.t()?), v1(&pa.silu()?));
        Ok(())
    }
}

//! ProbIoU: a smooth overlap measure of rotated boxes that has a gradient everywhere.
//!
//! Each box becomes a 2-D Gaussian with its centre as the mean and the variance of a uniform rectangle (`w²/12`, `h²/12`
//! along the sides). ProbIoU is one minus the Hellinger distance of the two Gaussians (Llerena et al., 2021), with the
//! constants of Ultralytics' `probiou`, so losses and assignment scores compare directly.

use folo_core::{Device, Error, Result, Tensor};

use super::ObbBox;

/// Keeps divisions, the logarithm and the square root away from zero, as in Ultralytics.
const EPS: f64 = 1e-7;

/// Covariance terms `(var x, var y, cov xy)` of a box's Gaussian.
#[inline]
fn covariance([_, _, w, h, t]: [f64; 5]) -> [f64; 3] {
    let (s, c) = t.sin_cos();
    let (a, b) = (w * w / 12.0, h * h / 12.0);
    [a * c * c + b * s * s, a * s * s + b * c * c, (a - b) * c * s]
}

/// A rotated box `[cx, cy, w, h, angle]` with the covariance of its Gaussian, for many comparisons.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gaussian {
    pub(crate) at: [f64; 5],
    cov: [f64; 3],
}

impl Gaussian {
    #[inline]
    pub(crate) fn new(at: [f64; 5]) -> Self {
        Gaussian { at, cov: covariance(at) }
    }

    /// The limit for [`Gaussian::probiou_within`] that no pair with a ProbIoU of `least` exceeds.
    pub(crate) fn reach(least: f64) -> f64 {
        if least <= 0.0 {
            return f64::INFINITY;
        }
        // From `probiou >= least` to the distance, of which the centers' share is a quarter of this limit. The other
        // part, half a logarithm, is 0 for equal shapes and else positive. The margin covers rounding and `EPS` for
        // sides from half a pixel.
        -4.0 * (1.0 + EPS - (1.0 - least).powi(2)).ln() + 1e-3
    }

    /// ProbIoU, or none if the squared distance of the centers, in units of the summed covariance, is over `reach`.
    #[inline]
    pub(crate) fn probiou_within(&self, o: &Self, reach: f64) -> Option<f64> {
        let [a, b, c] = [self.cov[0] + o.cov[0], self.cov[1] + o.cov[1], self.cov[2] + o.cov[2]];
        let (dx, dy) = (self.at[0] - o.at[0], self.at[1] - o.at[1]);
        let quad = a * dy * dy + b * dx * dx - 2.0 * c * dx * dy;
        if quad > reach * ((a * b - c * c).max(0.0) + EPS) {
            return None;
        }
        Some(1.0 - Terms::new(self, o).hellinger)
    }
}

/// The parts of the Bhattacharyya distance that the value and the gradient share.
struct Terms {
    /// Covariance of the first box.
    own: [f64; 3],
    /// Sum of both covariances.
    sum: [f64; 3],
    delta: [f64; 2],
    /// Determinant of `sum`.
    det: f64,
    /// `δᵀ adj(sum) δ`.
    quad: f64,
    /// `4 √(det₁ det₂) + eps`.
    norm: f64,
    /// Argument of the logarithm.
    ratio: f64,
    /// `exp(-distance)`, at most 1.
    bc: f64,
    hellinger: f64,
}

impl Terms {
    #[inline]
    fn new(Gaussian { at: p, cov: own }: &Gaussian, Gaussian { at: q, cov: other }: &Gaussian) -> Self {
        let sum @ [a, b, c] = [own[0] + other[0], own[1] + other[1], own[2] + other[2]];
        let delta @ [dx, dy] = [p[0] - q[0], p[1] - q[1]];
        let det = (a * b - c * c).max(0.0);
        let quad = a * dy * dy + b * dx * dx - 2.0 * c * dx * dy;
        // A box's own determinant is (w h / 12)²: no cancellation, unlike `var x · var y - cov²`.
        let norm = 4.0 * (p[2] * p[3] * q[2] * q[3]).abs() / 144.0 + EPS;
        let ratio = det / norm + EPS;
        let distance = 0.25 * quad / (det + EPS) + 0.5 * ratio.ln();
        // `eps` makes the distance of two equal, very small boxes slightly negative; without the limit the square root
        // below would be NaN for them.
        let bc = (-distance).exp().min(1.0);
        Terms { own: *own, sum, delta, det, quad, norm, ratio, bc, hellinger: (1.0 - bc + EPS).sqrt() }
    }
}

/// ProbIoU of two boxes `[cx, cy, w, h, angle]`.
#[inline]
pub(crate) fn probiou_f64(p: [f64; 5], q: [f64; 5]) -> f64 {
    1.0 - Terms::new(&Gaussian::new(p), &Gaussian::new(q)).hellinger
}

/// ProbIoU and its derivative with respect to the five numbers of `p`.
pub(crate) fn probiou_grad(p: [f64; 5], q: [f64; 5]) -> (f64, [f64; 5]) {
    let t = Terms::new(&Gaussian::new(p), &Gaussian::new(q));
    let value = 1.0 - t.hellinger;
    if t.bc >= 1.0 {
        return (value, [0.0; 5]);
    }
    let ([a, b, c], [dx, dy], [va, vb, vc]) = (t.sum, t.delta, t.own);
    let de = t.det + EPS;
    // d distance / d det, then through det, quad and norm to each covariance term, the offset and the sides.
    let d_det = -0.25 * t.quad / (de * de) + 0.5 / (t.ratio * t.norm);
    let k = 0.25 / de;
    let (d_a, d_b, d_c) =
        (k * dy * dy + d_det * b, k * dx * dx + d_det * a, -2.0 * (k * dx * dy + d_det * c));
    let d_norm = -0.5 * t.det / (t.ratio * t.norm * t.norm);
    let (s, co) = p[4].sin_cos();
    let (w, h) = (p[2], p[3]);
    let cross = (co * s) / 6.0;
    let side = 4.0 / 144.0 * (q[2] * q[3]).abs();
    let d = [
        k * 2.0 * (b * dx - c * dy),
        k * 2.0 * (a * dy - c * dx),
        w * (d_a * co * co / 6.0 + d_b * s * s / 6.0 + d_c * cross) + d_norm * side * h.abs() * w.signum(),
        h * (d_a * s * s / 6.0 + d_b * co * co / 6.0 - d_c * cross) + d_norm * side * w.abs() * h.signum(),
        2.0 * vc * (d_b - d_a) + (va - vb) * d_c,
    ];
    // value = 1 - sqrt(1 - exp(-distance) + eps)
    let outer = -0.5 * t.bc / t.hellinger;
    (value, d.map(|v| outer * v))
}

/// ProbIoU of two boxes, in `(0, 1)`: 1 for equal boxes, near 0 for boxes far apart.
///
/// It ignores the angle of a square, whose Gaussian is round. [`obb_loss`](super::obb_loss) has a separate angle term
/// for that.
pub fn probiou(a: &ObbBox, b: &ObbBox) -> f32 {
    probiou_f64(a.to_array().map(f64::from), b.to_array().map(f64::from)) as f32
}

/// `1 - ProbIoU` of each row of `pred` and `target`, both `[N, 5]` (`cx, cy, w, h, angle`), as `[N]`. Differentiable
/// with respect to `pred`; `target` gets no gradient. Computed in `f64` on the host for tensors of any device.
pub fn probiou_loss(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
    let (n, five) = pred.dims2()?;
    if five != 5 || target.dims() != pred.dims() {
        return Err(Error::InvalidArgument {
            op: "probiou_loss",
            msg: format!("expected two [N, 5] tensors, got {:?} and {:?}", pred.dims(), target.dims()),
        });
    }
    let rows = |t: &Tensor| -> Result<Vec<[f64; 5]>> {
        let v = t.detach().to_dtype(folo_core::DType::F32)?.to_vec::<f32>()?;
        Ok(v.as_chunks::<5>().0.iter().map(|r| r.map(f64::from)).collect())
    };
    let (mut value, mut grad) = (Vec::with_capacity(n), Vec::with_capacity(5 * n));
    for (p, q) in rows(pred)?.into_iter().zip(rows(target)?) {
        let (iou, d) = probiou_grad(p, q);
        value.push((1.0 - iou) as f32);
        grad.extend(d.map(|v| -v as f32));
    }
    let (dev, dtype) = (pred.device(), pred.dtype());
    Tensor::custom_op("probiou_loss", &[pred], Tensor::from_vec(value, [n])?.to_device(dev)?, move |g| {
        let g = g.to_dtype(folo_core::DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let scaled = grad.as_chunks::<5>().0.iter().zip(&g).flat_map(|(d, &g)| d.map(|v| v * g)).collect();
        Ok(vec![Some(Tensor::from_vec(scaled, [n, 5])?.to_dtype(dtype)?.to_device(dev)?)])
    })
}

//! Differentiable box regression losses: CIoU, Inner-CIoU, Wise-IoU v3, R-PIoU, S-AEIoU, and NWD.

use folo_core::{DType, Result, Tensor, no_grad};

use super::dfl::exp_neg_f64;
use crate::loss::{BoxLossKind, invalid};

const EPS: f32 = 1e-7;

fn box_cols(b: &Tensor) -> Result<[Tensor; 4]> {
    Ok([
        b.narrow(1, 0, 1)?.squeeze(1)?,
        b.narrow(1, 1, 1)?.squeeze(1)?,
        b.narrow(1, 2, 1)?.squeeze(1)?,
        b.narrow(1, 3, 1)?.squeeze(1)?,
    ])
}

fn box_inter(a: &[Tensor; 4], b: &[Tensor; 4]) -> Result<Tensor> {
    let iw = a[2].minimum(&b[2])?.sub(&a[0].maximum(&b[0])?)?.relu()?;
    let ih = a[3].minimum(&b[3])?.sub(&a[1].maximum(&b[1])?)?.relu()?;
    iw.mul(&ih)
}

fn center_dist_sq(a: &[Tensor; 4], b: &[Tensor; 4]) -> Result<Tensor> {
    let dx = b[0].add(&b[2])?.sub(&a[0])?.sub(&a[2])?;
    let dy = b[1].add(&b[3])?.sub(&a[1])?.sub(&a[3])?;
    dx.square()?.add(&dy.square()?)?.mul_scalar(0.25)
}

#[inline]
fn row_f64(v: &[f32], i: usize) -> [f64; 4] {
    std::array::from_fn(|s| v[4 * i + s] as f64)
}

fn atan(x: &Tensor) -> Result<Tensor> {
    let v: Vec<f32> = x.to_vec::<f32>()?.into_iter().map(f32::atan).collect();
    let out = Tensor::from_vec(v, x.shape())?.to_device(x.device())?;
    let xs = x.detach();
    Tensor::custom_op("atan", &[x], out, move |g| Ok(vec![Some(g.div(&xs.square()?.add_scalar(1.0)?)?)]))
}

pub(super) fn check_box_pair(b1: &Tensor, b2: &Tensor, op: &'static str) -> Result<usize> {
    for t in [b1, b2] {
        if t.dtype() != DType::F32 {
            return Err(folo_core::Error::DTypeMismatch { op, expected: DType::F32, got: t.dtype() });
        }
    }
    if b1.device() != b2.device() {
        return Err(folo_core::Error::DeviceMismatch { op, lhs: b1.device(), rhs: b2.device() });
    }
    let (n1, c1) = b1.dims2().map_err(|_| invalid(format!("{op}: b1 must be [N, 4], got {}", b1.shape())))?;
    let (n2, c2) = b2.dims2().map_err(|_| invalid(format!("{op}: b2 must be [N, 4], got {}", b2.shape())))?;
    if c1 != 4 || c2 != 4 || n1 != n2 {
        return Err(invalid(format!(
            "{op}: b1 {} and b2 {} must be matching [N, 4]",
            b1.shape(),
            b2.shape()
        )));
    }
    Ok(n1)
}

fn nonfinite_box_poison(b1: &Tensor, b2: &Tensor) -> Result<Tensor> {
    let mask = {
        let _g = no_grad();
        b1.mul_scalar(0.0)?.add(&b2.mul_scalar(0.0)?)?.sum(1, false)?.unsqueeze(1)?
    };
    b1.mul(&mask)?.add(&b2.mul(&mask)?)?.sum(1, false)
}

fn nwd_box_f64(a: [f64; 4], b: [f64; 4], c: f64) -> (f64, [f64; 4], f64) {
    if !a.iter().chain(&b).all(|v| v.is_finite()) || !c.is_finite() || c <= 0.0 {
        return (f64::NAN, [f64::NAN; 4], f64::NAN);
    }
    let d = std::array::from_fn(|i| a[i] - b[i]);
    let m = d.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    if m == 0.0 {
        return (0.0, [0.0; 4], 0.0);
    }
    if !m.is_finite() {
        return (f64::NAN, [f64::NAN; 4], f64::NAN);
    }
    let u = d.map(|v| v / m);
    let r = (0.5 * u.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let t = (m * r) / c;
    let e = (-t).exp();
    let (coeff, grad_c) = if e == 0.0 { (0.0, 0.0) } else { (e / (2.0 * c * r), -(e * t) / c) };
    (-(-t).exp_m1(), u.map(|v| coeff * v), grad_c)
}

/// GPU-parity smoothed NWD blend `1 - exp(-sqrt(W_2² + 1e-6) / c)` used by [`super::loss_with_assignment`]
/// for `nwd_weight > 0` blends, matching `det_box.wgsl` / `detect_common.wgsl`.
pub(super) fn nwd_blend_loss_eps(b1: &Tensor, b2: &Tensor, c: &Tensor) -> Result<Tensor> {
    let ([ax1, ay1, ax2, ay2], [bx1, by1, bx2, by2]) = (box_cols(b1)?, box_cols(b2)?);
    // Preserve exact host/GPU FP order (`(a - b) * 0.5` then square, matching `det_box.wgsl`).
    let dcx = ax1.add(&ax2)?.sub(&bx1)?.sub(&bx2)?.mul_scalar(0.5)?;
    let dcy = ay1.add(&ay2)?.sub(&by1)?.sub(&by2)?.mul_scalar(0.5)?;
    let dw = ax2.sub(&ax1)?.sub(&bx2.sub(&bx1)?)?;
    let dh = ay2.sub(&ay1)?.sub(&by2.sub(&by1)?)?;
    let w2_sq =
        dcx.square()?.add(&dcy.square()?)?.add(&dw.square()?.add(&dh.square()?)?.mul_scalar(0.25)?)?;
    w2_sq.add_scalar(1e-6)?.sqrt()?.div(c)?.neg()?.exp()?.rsub_scalar(1.0)
}

/// Differentiable Normalized Wasserstein Distance loss `1 − NWD(b1, b2; c)` (`[N, 4]` `xyxy`, `[N]` scale `c`).
pub fn nwd_loss(b1: &Tensor, b2: &Tensor, c: &Tensor) -> Result<Tensor> {
    let (n, dev) = (check_box_pair(b1, b2, "nwd_loss")?, b1.device());
    if c.dtype() != DType::F32 {
        return Err(folo_core::Error::DTypeMismatch { op: "nwd_loss", expected: DType::F32, got: c.dtype() });
    }
    if c.device() != dev {
        return Err(folo_core::Error::DeviceMismatch { op: "nwd_loss", lhs: dev, rhs: c.device() });
    }
    if c.dims() != [n] {
        return Err(invalid(format!("nwd_loss: c must have shape [{n}], got {}", c.shape())));
    }
    if n == 0 {
        return Tensor::zeros_with([0], DType::F32, dev);
    }
    let cv = c.to_vec::<f32>()?;
    if let Some((i, &ci)) = cv.iter().enumerate().find(|(_, ci)| !ci.is_finite() || **ci <= 0.0) {
        return Err(invalid(format!("nwd_loss: c[{i}] must be finite and > 0, got {ci}")));
    }
    let (av, bv) = (b1.to_vec::<f32>()?, b2.to_vec::<f32>()?);
    let (mut out, mut ga_r, mut gc_r) = (vec![0.0f32; n], vec![[0.0f64; 4]; n], vec![0.0f64; n]);
    for i in 0..n {
        let (lv, ga, gc) = nwd_box_f64(row_f64(&av, i), row_f64(&bv, i), cv[i] as f64);
        (out[i], ga_r[i], gc_r[i]) = (lv as f32, ga, gc);
    }
    let (ra, rb, rc) = (b1.requires_grad(), b2.requires_grad(), c.requires_grad());
    Tensor::custom_op("nwd_loss", &[b1, b2, c], Tensor::from_vec(out, [n])?.to_device(dev)?, move |g| {
        let gv = g.to_vec::<f32>()?;
        let mk_box = |sign: f64| -> Result<Tensor> {
            let mut v = vec![0.0f32; 4 * n];
            for i in 0..n {
                for s in 0..4 {
                    v[4 * i + s] = (sign * gv[i] as f64 * ga_r[i][s]) as f32;
                }
            }
            Tensor::from_vec(v, [n, 4])?.to_device(dev)
        };
        let gc = rc
            .then(|| {
                let v: Vec<f32> = (0..n).map(|i| (gv[i] as f64 * gc_r[i]) as f32).collect();
                Tensor::from_vec(v, [n])?.to_device(dev)
            })
            .transpose()?;
        Ok(vec![ra.then(|| mk_box(1.0)).transpose()?, rb.then(|| mk_box(-1.0)).transpose()?, gc])
    })
}

struct CiouParts {
    a: [Tensor; 4],
    b: [Tensor; 4],
    iou: Tensor,
    rho2_over_c2: Tensor,
    alpha_v: Tensor,
    poison: Tensor,
}

fn ciou_parts(b1: &Tensor, b2: &Tensor, use_clamp: bool) -> Result<CiouParts> {
    let nonneg = |t: Tensor| if use_clamp { t.clamp(0.0, f32::INFINITY) } else { t.relu() };
    let (a, b, poison) = (box_cols(b1)?, box_cols(b2)?, nonfinite_box_poison(b1, b2)?);
    let (w1, h1) = (nonneg(a[2].sub(&a[0])?)?, nonneg(a[3].sub(&a[1])?)?.add_scalar(EPS)?);
    let (w2, h2) = (nonneg(b[2].sub(&b[0])?)?, nonneg(b[3].sub(&b[1])?)?.add_scalar(EPS)?);
    let inter = box_inter(&a, &b)?;
    let iou = inter.div(&nonneg(w1.mul(&h1)?.add(&w2.mul(&h2)?)?.sub(&inter)?)?.add_scalar(EPS)?)?;
    let cw = nonneg(a[2].maximum(&b[2])?.sub(&a[0].minimum(&b[0])?)?)?;
    let ch = nonneg(a[3].maximum(&b[3])?.sub(&a[1].minimum(&b[1])?)?)?;
    let rho2_over_c2 = center_dist_sq(&a, &b)?.div(&cw.square()?.add(&ch.square()?)?.add_scalar(EPS)?)?;
    let v = atan(&w2.div(&h2)?)?
        .sub(&atan(&w1.div(&h1)?)?)?
        .square()?
        .mul_scalar(4.0 / (std::f32::consts::PI * std::f32::consts::PI))?;
    let alpha = {
        let _g = no_grad();
        let raw = v.sub(&iou)?.add_scalar(1.0 + EPS)?;
        v.div(&raw.maximum(&raw.zeros_like()?.add_scalar(EPS)?)?)?
    };
    Ok(CiouParts { a, b, iou, rho2_over_c2, alpha_v: v.mul(&alpha)?, poison })
}

/// Differentiable CIoU (`docs/MODEL.md` §7.2) between rows of `b1` and `b2` (`[N, 4]`, `xyxy`), as `[N]`.
pub fn ciou(b1: &Tensor, b2: &Tensor) -> Result<Tensor> {
    if check_box_pair(b1, b2, "ciou")? == 0 {
        return Tensor::zeros_with([0], DType::F32, b1.device());
    }
    let p = ciou_parts(b1, b2, true)?;
    p.iou.sub(&p.rho2_over_c2.add(&p.alpha_v)?)?.add(&p.poison)
}

/// Differentiable Inner-CIoU loss (Zhang et al. 2023) between rows of `b1` and `b2` (`[N, 4]`, `xyxy`).
pub fn inner_ciou_loss(b1: &Tensor, b2: &Tensor, ratio: f32) -> Result<Tensor> {
    if !(ratio.is_finite() && ratio > 0.0) {
        return Err(invalid(format!("inner_ratio must be finite and > 0, got {ratio}")));
    }
    if check_box_pair(b1, b2, "inner_ciou_loss")? == 0 {
        return Tensor::zeros_with([0], DType::F32, b1.device());
    }
    let p = ciou_parts(b1, b2, false)?;
    let inner_iou = if ratio == 1.0 {
        p.iou
    } else {
        let (ca, cb) = (0.5 * (1.0 + ratio), 0.5 * (1.0 - ratio));
        let scale = |[x1, y1, x2, y2]: &[Tensor; 4]| -> Result<[Tensor; 4]> {
            Ok([
                x1.mul_scalar(ca)?.add(&x2.mul_scalar(cb)?)?,
                y1.mul_scalar(ca)?.add(&y2.mul_scalar(cb)?)?,
                x2.mul_scalar(ca)?.add(&x1.mul_scalar(cb)?)?,
                y2.mul_scalar(ca)?.add(&y1.mul_scalar(cb)?)?,
            ])
        };
        let (ia, ib) = (scale(&p.a)?, scale(&p.b)?);
        let inter = box_inter(&ia, &ib)?;
        let area =
            |bx: &[Tensor; 4]| bx[2].sub(&bx[0])?.relu()?.mul(&bx[3].sub(&bx[1])?.relu()?.add_scalar(EPS)?);
        inter.div(&area(&ia)?.add(&area(&ib)?)?.sub(&inter)?.relu()?.add_scalar(EPS)?)?
    };
    inner_iou.rsub_scalar(1.0)?.add(&p.rho2_over_c2)?.add(&p.alpha_v)?.add(&p.poison)
}

/// Differentiable Wise-IoU v3 loss (Tong et al. 2023) between rows of `b1` and `b2` (`[N, 4]`, `xyxy`).
pub fn wiou_v3_loss(b1: &Tensor, b2: &Tensor, alpha: f32, delta: f32, iou_mean: f32) -> Result<Tensor> {
    Ok(wiou_v3_loss_and_mean(b1, b2, alpha, delta, iou_mean)?.0)
}

pub(super) fn wiou_v3_loss_and_mean(
    b1: &Tensor,
    b2: &Tensor,
    alpha: f32,
    delta: f32,
    iou_mean: f32,
) -> Result<(Tensor, Option<f32>)> {
    if !(alpha.is_finite()
        && alpha > 1.0
        && delta.is_finite()
        && delta > 0.0
        && iou_mean.is_finite()
        && iou_mean > 0.0)
    {
        return Err(invalid(format!(
            "wiou params out of range: alpha={alpha}, delta={delta}, iou_mean={iou_mean}"
        )));
    }
    let n = check_box_pair(b1, b2, "wiou_v3_loss")?;
    if n == 0 {
        return Ok((Tensor::zeros_with([0], DType::F32, b1.device())?, None));
    }
    let (dev, a, b, poison) = (b1.device(), box_cols(b1)?, box_cols(b2)?, nonfinite_box_poison(b1, b2)?);
    let area = |bx: &[Tensor; 4]| bx[2].sub(&bx[0])?.relu()?.mul(&bx[3].sub(&bx[1])?.relu()?);
    let inter = box_inter(&a, &b)?;
    let raw_u = area(&a)?.add(&area(&b)?)?.sub(&inter)?.relu()?;
    let pos_u = raw_u.gt_scalar(0.0)?;
    let iou = pos_u
        .where_cond(&inter.div(&pos_u.where_cond(&raw_u, &raw_u.ones_like()?)?)?, &raw_u.zeros_like()?)?
        .clamp(0.0, 1.0)?;
    let l_iou = iou.rsub_scalar(1.0)?.add(&poison)?;

    let rho2 = center_dist_sq(&a, &b)?;
    let (pos_c2, safe_c2) = {
        let _g = no_grad();
        let cw = a[2].maximum(&b[2])?.sub(&a[0].minimum(&b[0])?)?.relu()?;
        let ch = a[3].maximum(&b[3])?.sub(&a[1].minimum(&b[1])?)?.relu()?;
        let c2 = cw.square()?.add(&ch.square()?)?;
        let pos = c2.gt_scalar(0.0)?;
        (pos.clone(), pos.where_cond(&c2, &c2.ones_like()?)?)
    };
    let r_dist = pos_c2.where_cond(&rho2.div(&safe_c2)?, &rho2.zeros_like()?)?.clamp(0.0, 10.0)?.exp()?;
    let (r_focus, batch_mean) = {
        let _g = no_grad();
        let l_vals = l_iou.to_vec::<f32>()?;
        let mean = l_vals.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let (denom, ln_a, d64, ln_d) =
            ((iou_mean as f64).max(1e-4), (alpha as f64).ln(), delta as f64, (delta as f64).ln());
        let gains: Vec<f32> = l_vals
            .iter()
            .map(|&li| {
                let li = li as f64;
                if !li.is_finite() {
                    f32::NAN
                } else if li <= 0.0 {
                    0.0
                } else {
                    let beta = li / denom;
                    (beta.ln() - ln_d - (beta - d64) * ln_a).min(80.0).exp() as f32
                }
            })
            .collect();
        (Tensor::from_vec(gains, [n])?.to_device(dev)?, mean as f32)
    };
    Ok((r_focus.mul(&r_dist)?.mul(&l_iou)?.add(&poison)?, Some(batch_mean)))
}

#[inline]
fn focal_iou_box_f64(a: [f64; 4], b: [f64; 4], beta: f64, scale_norm: bool) -> (f64, [f64; 4], f64, f64) {
    const EPS_F64: f64 = 1e-7;
    let w_lt = |x: f64, y: f64| {
        if x < y {
            1.0
        } else if x == y {
            0.5
        } else {
            0.0
        }
    };
    let ([ax1, ay1, ax2, ay2], [bx1, by1, bx2, by2]) = (a, b);
    let (w1, h1, w2, h2) =
        ((ax2 - ax1).max(0.0), (ay2 - ay1).max(0.0), (bx2 - bx1).max(0.0), (by2 - by1).max(0.0));
    let (inv_sx, inv_sy, eps_eff) = if scale_norm {
        let sx = if w1.max(w2) > 1e6 { 1.0 / w1.max(w2) } else { 1.0 };
        let sy = if h1.max(h2) > 1e6 { 1.0 / h1.max(h2) } else { 1.0 };
        (sx, sy, (EPS_F64 * sx * sy).max(1e-30))
    } else {
        (1.0, 1.0, EPS_F64)
    };
    let (w1s, w2s, h1s, h2s) = (w1 * inv_sx, w2 * inv_sx, h1 * inv_sy, h2 * inv_sy);
    let (ix, iy) = (ax2.min(bx2) - ax1.max(bx1), ay2.min(by2) - ay1.max(by1));
    let (iws, ihs) = (ix.max(0.0) * inv_sx, iy.max(0.0) * inv_sy);
    let (area1, area2, inter) = (w1s * h1s, w2s * h2s, iws * ihs);
    let uni = area1 + area2 - inter + eps_eff;
    let iou = inter / uni;
    let deficit = (area1 - inter).max(0.0) + (area2 - inter).max(0.0) + eps_eff;
    let g_u = -(1.0 - beta + 2.0 * beta * iou);
    let (gx, gy) = ((g_u * inv_sx) / uni, (g_u * inv_sy) / uni);
    let (h1a, w1a) = (if ax2 > ax1 { h1s } else { 0.0 }, if ay2 > ay1 { w1s } else { 0.0 });
    let (cx1, cx2) = if ix > 0.0 { (w_lt(bx1, ax1), w_lt(ax2, bx2)) } else { (0.0, 0.0) };
    let (cy1, cy2) = if iy > 0.0 { (w_lt(by1, ay1), w_lt(ay2, by2)) } else { (0.0, 0.0) };
    let g = [
        -gx * ((inter * (2.0 * cx1 * ihs - h1a) + deficit * (cx1 * ihs)) / uni),
        -gy * ((inter * (2.0 * cy1 * iws - w1a) + deficit * (cy1 * iws)) / uni),
        gx * ((inter * (2.0 * cx2 * ihs - h1a) + deficit * (cx2 * ihs)) / uni),
        gy * ((inter * (2.0 * cy2 * iws - w1a) + deficit * (cy2 * iws)) / uni),
    ];
    ((deficit / uni) * (1.0 + beta * iou), g, w2, h2)
}

fn rpiou_box_f64(a: [f64; 4], b: [f64; 4], beta: f64, kappa: f64, delta0: f64) -> (f64, [f64; 4]) {
    if !a.iter().chain(&b).all(|v| v.is_finite()) {
        return (f64::NAN, [f64::NAN; 4]);
    }
    const KE2_MAX: f64 = 1e16;
    let (focal, mut g, w2, h2) = focal_iou_box_f64(a, b, beta, false);
    let (dx_den, dy_den) = (w2 * w2 + delta0 * delta0, h2 * h2 + delta0 * delta0);
    let (dx1, dy1, dx2, dy2) = (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]);
    let ke2_raw = kappa * 0.25 * ((dx1 * dx1 + dx2 * dx2) / dx_den + (dy1 * dy1 + dy2 * dy2) / dy_den);
    let edge = if ke2_raw.is_finite() {
        let k = ke2_raw.min(KE2_MAX);
        k / (1.0 + k)
    } else if ke2_raw.is_infinite() {
        1.0
    } else {
        ke2_raw
    };
    if ke2_raw.is_finite() && ke2_raw < KE2_MAX {
        let inv1 = 1.0 / (1.0 + ke2_raw);
        let c = 0.5 * kappa * inv1 * inv1;
        for (gi, (d, den)) in g.iter_mut().zip([(dx1, dx_den), (dy1, dy_den), (dx2, dx_den), (dy2, dy_den)]) {
            if d != 0.0 {
                *gi += c * (d / den);
            }
        }
    }
    (focal + edge, g)
}

pub(crate) fn saeiou_box_f64(
    a: [f64; 4],
    b: [f64; 4],
    beta: f64,
    kappa: f64,
    delta0: f64,
) -> (f64, [f64; 4]) {
    if !a.iter().chain(&b).all(|v| v.is_finite()) {
        return (f64::NAN, [f64::NAN; 4]);
    }
    let (focal, mut g, w2, h2) = focal_iou_box_f64(a, b, beta, true);
    let (sx, sy) = (w2 + delta0, h2 + delta0);
    let inv_sum = 1.0 / (sx + sy);
    let (wx, wy, rk) = (2.0 * sx * inv_sum, 2.0 * sy * inv_sum, kappa.sqrt());
    let qt = |u: f64| {
        if u.abs() > 1e8 {
            (1.0 / u.abs(), if u >= 0.0 { 1.0 } else { -1.0 })
        } else {
            let q = 1.0 / (1.0 + u * u).sqrt();
            (q, u * q)
        }
    };
    let pairs = [
        qt(rk * (a[0] - b[0]) / sx),
        qt(rk * (a[1] - b[1]) / sy),
        qt(rk * (a[2] - b[2]) / sx),
        qt(rk * (a[3] - b[3]) / sy),
    ];
    let phi = |(q, t): (f64, f64)| (t * t) / (1.0 + q);
    let edge = 0.25 * (wx * (phi(pairs[0]) + phi(pairs[2])) + wy * (phi(pairs[1]) + phi(pairs[3])));
    let c = 0.5 * rk * inv_sum;
    g.iter_mut().zip(pairs).for_each(|(gi, (q, t))| *gi += c * t * (q * q));
    (focal + edge, g)
}

type BoxLossF64Fn = fn([f64; 4], [f64; 4], f64, f64, f64) -> (f64, [f64; 4]);

fn algebraic_box_loss(
    op: &'static str,
    b1: &Tensor,
    b2: &Tensor,
    beta: f32,
    kappa: f32,
    delta0: f32,
    box_fn: BoxLossF64Fn,
) -> Result<Tensor> {
    if !(beta.is_finite() && (0.0..=1.0).contains(&beta)) {
        return Err(invalid(format!("{op}: beta must be finite and in 0..=1, got {beta}")));
    }
    if !(kappa.is_finite() && kappa > 0.0) || !(delta0.is_finite() && delta0 > 0.0) {
        return Err(invalid(format!("{op}: kappa ({kappa}) and delta0 ({delta0}) must be finite and > 0")));
    }
    let (n, dev) = (check_box_pair(b1, b2, op)?, b1.device());
    if n == 0 {
        return Tensor::zeros_with([0], DType::F32, dev);
    }
    let (a, b) = (b1.to_vec::<f32>()?, b2.to_vec::<f32>()?);
    let (mut out, mut g_box) = (vec![0.0f32; n], vec![[0.0f64; 4]; n]);
    for i in 0..n {
        let (lv, gv) = box_fn(row_f64(&a, i), row_f64(&b, i), beta as f64, kappa as f64, delta0 as f64);
        (out[i], g_box[i]) = (lv as f32, gv);
    }
    let out_t = Tensor::from_vec(out, [n])?.to_device(dev)?;
    Tensor::custom_op(op, &[b1], out_t, move |g| {
        let gv = g.to_vec::<f32>()?;
        let mut grad = vec![0.0f32; 4 * n];
        for i in 0..n {
            let gi = gv[i] as f64;
            if gi == 0.0 && g_box[i].iter().all(|v| v.is_finite()) {
                continue;
            }
            for s in 0..4 {
                grad[4 * i + s] = (gi * g_box[i][s]) as f32;
            }
        }
        Ok(vec![Some(Tensor::from_vec(grad, [n, 4])?.to_device(dev)?)])
    })
}

/// Differentiable Rational-Focal Edge-Decoupled IoU loss (`R-PIoU`) between rows of `b1` and `b2` (`[N, 4]`).
pub fn rpiou_loss(b1: &Tensor, b2: &Tensor, beta: f32, kappa: f32, delta0: f32) -> Result<Tensor> {
    algebraic_box_loss("rpiou_loss", b1, b2, beta, kappa, delta0, rpiou_box_f64)
}

/// Differentiable Scale-normalized Algebraic Edge IoU loss (`S-AEIoU`) between rows of `b1` and `b2` (`[N, 4]`).
pub fn saeiou_loss(b1: &Tensor, b2: &Tensor, beta: f32, kappa: f32, delta0: f32) -> Result<Tensor> {
    algebraic_box_loss("saeiou_loss", b1, b2, beta, kappa, delta0, saeiou_box_f64)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn algebraic_box_from_logits(
    kind: BoxLossKind,
    logits: &Tensor,
    pd_t: &Tensor,
    tbox: &[f32],
    t_scores: &[f32],
    lams: Option<&[f32]>,
    tss: f32,
    box_gain: f32,
    beta: f32,
    kappa: f32,
    delta0: f32,
) -> Result<Tensor> {
    let (op_name, box_fn): (&'static str, BoxLossF64Fn) = match kind {
        BoxLossKind::Rpiou => ("rpiou_from_logits", rpiou_box_f64),
        BoxLossKind::Saeiou => ("saeiou_from_logits", saeiou_box_f64),
        other => unreachable!("algebraic_box_from_logits called with {other:?}"),
    };
    let ((n, sides, r), dev) = (logits.dims3()?, logits.device());
    debug_assert_eq!(sides, 4);
    if n == 0 {
        return Tensor::zeros_with([], DType::F32, dev);
    }
    let (raw_logits, pds) = (logits.to_vec::<f32>()?, pd_t.to_vec::<f32>()?);
    let (mut sum_w, mut base_d, mut weights) = (0.0f64, vec![0.0f64; n * 4], vec![0.0f64; n]);
    for i in 0..n {
        let (lv, g_xyxy) =
            box_fn(row_f64(&pds, i), row_f64(tbox, i), beta as f64, kappa as f64, delta0 as f64);
        let wi = (t_scores[i] as f64) * lams.map_or(1.0, |v| 1.0 - v[i] as f64);
        (weights[i], sum_w) = (wi, sum_w + wi * lv);
        base_d[4 * i..4 * i + 4].copy_from_slice(&[-g_xyxy[0], -g_xyxy[1], g_xyxy[2], g_xyxy[3]]);
    }
    let out_t = Tensor::scalar(((sum_w / tss as f64) * box_gain as f64) as f32).to_device(dev)?;
    let has_nonfinite = !sum_w.is_finite() || base_d.iter().any(|v| !v.is_finite());
    Tensor::custom_op(op_name, &[logits], out_t, move |g| {
        let scale = g.item::<f32>()? as f64 * (box_gain as f64 / tss as f64);
        let mut grad = vec![0.0f32; n * 4 * r];
        if scale != 0.0 || has_nonfinite {
            let mut p_row = vec![0.0f64; r];
            for i in 0..n {
                let gi = scale * weights[i];
                if gi == 0.0 && base_d[4 * i..4 * i + 4].iter().all(|v| v.is_finite()) {
                    continue;
                }
                for side in 0..4 {
                    let (bd, gd) = (base_d[4 * i + side], gi * base_d[4 * i + side]);
                    if gd == 0.0 && bd.is_finite() {
                        continue;
                    }
                    let row = (4 * i + side) * r..(4 * i + side + 1) * r;
                    if !gd.is_finite() {
                        grad[row].fill(f32::NAN);
                        continue;
                    }
                    let lrow = &raw_logits[row.clone()];
                    let (k_star, m_side) = lrow.iter().enumerate().fold((0, lrow[0]), |(bi, bm), (k, &x)| {
                        if k > 0 && x > bm { (k, x) } else { (bi, bm) }
                    });
                    let mut z_side = 0.0f64;
                    for (pk, &x) in p_row.iter_mut().zip(lrow) {
                        *pk = exp_neg_f64(x, m_side);
                        z_side += *pk;
                    }
                    p_row.iter_mut().for_each(|pk| *pk /= z_side);
                    let delta: f64 = (1..r)
                        .map(|m| {
                            (m as f64)
                                * (p_row.get(k_star + m).copied().unwrap_or(0.0)
                                    - if m <= k_star { p_row[k_star - m] } else { 0.0 })
                        })
                        .sum();
                    for (k, (&pk, gk)) in p_row.iter().zip(&mut grad[row]).enumerate() {
                        let d =
                            if k == k_star { -delta } else { (k as isize - k_star as isize) as f64 - delta };
                        *gk = (gd * pk * d) as f32;
                    }
                }
            }
        }
        Ok(vec![Some(Tensor::from_vec(grad, [n, 4, r])?.to_device(dev)?)])
    })
}

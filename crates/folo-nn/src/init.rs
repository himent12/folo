//! Seeded weight initialisation through [`folo_core::rng::Rng`] (row-major draw order, docs/MODEL.md §2.9).

use folo_core::rng::Rng;
use folo_core::{Shape, Tensor, no_grad};

use crate::{Error, Result};

/// Which fan a Kaiming init preserves the variance of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanMode {
    /// Forward pass (PyTorch's default).
    FanIn,
    /// Backward pass.
    FanOut,
}

/// `(fan_in, fan_out)` of a weight shape (`_calculate_fan_in_and_fan_out`). Rank-1 gives `(n, n)`.
pub fn fans(shape: &Shape) -> (usize, usize) {
    let d = shape.dims();
    match d.len() {
        0 => (1, 1),
        1 => (d[0], d[0]),
        _ => {
            let rf: usize = d[2..].iter().product();
            (d[1] * rf, d[0] * rf)
        }
    }
}

/// Recommended gain for leaky-ReLU slope `a` (`sqrt(2 / (1 + a²))`; `a = 0` is ReLU).
pub fn leaky_relu_gain(a: f64) -> f64 {
    (2.0 / (1.0 + a * a)).sqrt()
}

fn fan(shape: &Shape, mode: FanMode) -> Result<usize> {
    let (fi, fo) = fans(shape);
    let f = match mode {
        FanMode::FanIn => fi,
        FanMode::FanOut => fo,
    };
    if f == 0 {
        return Err(Error::Invalid(format!("init: zero fan for shape {shape}")));
    }
    Ok(f)
}

fn xavier_fan_sum(shape: &Shape) -> Result<f64> {
    let (fi, fo) = fans(shape);
    if fi + fo == 0 {
        return Err(Error::Invalid(format!("init: zero fans for shape {shape}")));
    }
    Ok((fi + fo) as f64)
}

/// `U(-bound, bound)` samples of `shape`.
pub fn uniform(shape: impl Into<Shape>, bound: f64, rng: &mut Rng) -> Tensor {
    let b = bound as f32;
    Tensor::rand_uniform(shape, -b, b, rng)
}

/// `N(0, std²)` samples of `shape`.
pub fn normal(shape: impl Into<Shape>, std: f64, rng: &mut Rng) -> Tensor {
    Tensor::randn(shape, 0.0, std as f32, rng)
}

/// Kaiming (He) uniform: `U(-b, b)`, `b = gain · sqrt(3 / fan)`.
pub fn kaiming_uniform(shape: impl Into<Shape>, a: f64, mode: FanMode, rng: &mut Rng) -> Result<Tensor> {
    let shape = shape.into();
    Ok(uniform(shape.clone(), leaky_relu_gain(a) * (3.0 / fan(&shape, mode)? as f64).sqrt(), rng))
}

/// Kaiming (He) normal: `N(0, std²)`, `std = gain / sqrt(fan)`.
pub fn kaiming_normal(shape: impl Into<Shape>, a: f64, mode: FanMode, rng: &mut Rng) -> Result<Tensor> {
    let shape = shape.into();
    Ok(normal(shape.clone(), leaky_relu_gain(a) / (fan(&shape, mode)? as f64).sqrt(), rng))
}

/// Xavier (Glorot) uniform: `U(-b, b)`, `b = gain · sqrt(6 / (fan_in + fan_out))`.
pub fn xavier_uniform(shape: impl Into<Shape>, gain: f64, rng: &mut Rng) -> Result<Tensor> {
    let shape = shape.into();
    Ok(uniform(shape.clone(), gain * (6.0 / xavier_fan_sum(&shape)?).sqrt(), rng))
}

/// Xavier (Glorot) normal: `N(0, std²)`, `std = gain · sqrt(2 / (fan_in + fan_out))`.
pub fn xavier_normal(shape: impl Into<Shape>, gain: f64, rng: &mut Rng) -> Result<Tensor> {
    let shape = shape.into();
    Ok(normal(shape.clone(), gain * (2.0 / xavier_fan_sum(&shape)?).sqrt(), rng))
}

/// Seeded Orthogonal initialization (Saxe et al. 2014; Mezzadri 2007; thin Householder QR in `f64`).
pub fn orthogonal(shape: impl Into<Shape>, gain: f64, rng: &mut Rng) -> Result<Tensor> {
    let shape = shape.into();
    let dims = shape.dims();
    let bad = |m: String| Error::Invalid(format!("init::orthogonal: {m}"));
    if dims.len() < 2 {
        return Err(bad(format!("expected rank >= 2 tensor, got shape {shape}")));
    }
    if dims.contains(&0) {
        return Err(bad(format!("zero dimension in shape {shape}")));
    }
    if !(gain.is_finite() && (gain as f32).is_finite()) {
        return Err(bad(format!("gain must be finite in f32 range, got {gain}")));
    }
    let rows = dims[0];
    let cols = dims[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| bad(format!("flattened size overflow for shape {shape}")))?;
    let total =
        rows.checked_mul(cols).ok_or_else(|| bad(format!("element count overflow for shape {shape}")))?;
    if total.checked_mul(std::mem::size_of::<f64>()).is_none_or(|b| b > isize::MAX as usize) {
        return Err(bad(format!("workspace byte size overflow for shape {shape}")));
    }
    let transposed = rows < cols;
    let (m, n) = if transposed { (cols, rows) } else { (rows, cols) };

    let mut a: Vec<f64> =
        Tensor::randn([m, n], 0.0, 1.0, rng).to_vec::<f32>()?.into_iter().map(f64::from).collect();
    let q = householder_qr_thin_q(&mut a, m, n, gain);
    let out: Vec<f32> = if transposed {
        let mut t = vec![0.0f32; total];
        for i in 0..m {
            for j in 0..n {
                t[j * m + i] = q[i * n + j] as f32;
            }
        }
        t
    } else {
        q.into_iter().map(|v| v as f32).collect()
    };
    if !out.iter().all(|v| v.is_finite()) {
        return Err(bad(format!("gain {gain} overflowed f32 output for shape {shape}")));
    }
    Ok(Tensor::from_vec(out, shape)?)
}

fn householder_qr_thin_q(a: &mut [f64], m: usize, n: usize, gain: f64) -> Vec<f64> {
    debug_assert!(m >= n && a.len() == m * n);
    let (mut betas, mut r_diag) = (vec![0.0f64; n], vec![0.0f64; n]);
    for k in 0..n {
        let scale = (k..m).fold(0.0f64, |acc, i| acc.max(a[i * n + k].abs()));
        if scale == 0.0 {
            continue;
        }
        let norm = scale * (k..m).map(|i| (a[i * n + k] / scale).powi(2)).sum::<f64>().sqrt();
        let x0 = a[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        r_diag[k] = alpha;

        let mut v_norm_sq = 1.0f64;
        for i in (k + 1)..m {
            let vi = a[i * n + k] / v0;
            a[i * n + k] = vi;
            v_norm_sq += vi * vi;
        }
        let beta = 2.0 / v_norm_sq;
        betas[k] = beta;
        for j in (k + 1)..n {
            let mut dot = a[k * n + j];
            for i in (k + 1)..m {
                dot += a[i * n + k] * a[i * n + j];
            }
            let tau = beta * dot;
            a[k * n + j] -= tau;
            for i in (k + 1)..m {
                a[i * n + j] -= tau * a[i * n + k];
            }
        }
    }

    let mut q = vec![0.0f64; m * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for k in (0..n).rev() {
        let beta = betas[k];
        if beta == 0.0 {
            continue;
        }
        for j in k..n {
            let mut dot = q[k * n + j];
            for i in (k + 1)..m {
                dot += a[i * n + k] * q[i * n + j];
            }
            let tau = beta * dot;
            q[k * n + j] -= tau;
            for i in (k + 1)..m {
                q[i * n + j] -= tau * a[i * n + k];
            }
        }
    }
    for k in 0..n {
        let s = if r_diag[k] < 0.0 { -gain } else { gain };
        for i in 0..m {
            q[i * n + k] *= s;
        }
    }
    q
}

/// Default conv/linear uniform bound `1 / sqrt(fan_in)` (docs/MODEL.md §2.9).
pub fn default_conv_bound(fan_in: usize) -> f64 {
    1.0 / (fan_in.max(1) as f64).sqrt()
}

/// Overwrite every element of `t` with `value` under `no_grad`.
pub fn constant_(t: &Tensor, value: f32) -> Result<()> {
    let _g = no_grad();
    Ok(t.fill_assign(value)?)
}

/// Overwrite `t` with `src` under `no_grad`.
pub fn copy_(t: &Tensor, src: &Tensor) -> Result<()> {
    let _g = no_grad();
    Ok(t.copy_from(src)?)
}

/// Box-regression output bias prior of docs/MODEL.md §6.5 (`2.0`).
pub const BOX_BIAS_PRIOR: f32 = 2.0;

/// Class-output bias prior of docs/MODEL.md §6.5: `ln(5 / nc / (640 / stride)²)`.
pub fn cls_bias_prior(num_classes: usize, stride: u32) -> f32 {
    let cells = 640.0 / stride as f64;
    (5.0 / num_classes as f64 / (cells * cells)).ln() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_and_priors() {
        assert_eq!(fans(&Shape::new(&[16, 3, 3, 3])), (27, 144));
        let mut rng = Rng::seed(1);
        let v = kaiming_uniform([64, 8, 3, 3], 5f64.sqrt(), FanMode::FanIn, &mut rng)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let b = default_conv_bound(72) as f32;
        assert!(v.iter().all(|x| x.abs() <= b * (1.0 + 1e-6)) && v.iter().any(|x| x.abs() > 0.9 * b));
        assert_eq!(uniform([64, 8, 3, 3], 1.0 / 72f64.sqrt(), &mut Rng::seed(1)).to_vec::<f32>().unwrap(), v);
        for (nc, s, want) in [(80, 8, -11.5366), (80, 16, -10.1503), (80, 32, -8.7641), (4, 8, -8.5409)] {
            assert!((cls_bias_prior(nc, s) - want).abs() < 1e-4);
        }
        let n = kaiming_normal([2000, 50], 0.0, FanMode::FanIn, &mut rng).unwrap().to_vec::<f32>().unwrap();
        assert!(
            (n.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / n.len() as f64 - 2.0 / 50.0).abs() < 2e-3
        );
        let x = xavier_uniform([30, 20], 1.0, &mut rng).unwrap().to_vec::<f32>().unwrap();
        assert!(x.iter().all(|v| v.abs() <= (6.0f32 / 50.0).sqrt()));
        let xn = xavier_normal([400, 600], 1.0, &mut rng).unwrap().to_vec::<f32>().unwrap();
        assert!(
            (xn.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / xn.len() as f64 - 2.0 / 1000.0).abs()
                < 1e-4
        );
    }

    fn assert_gram(
        dim: usize,
        inner: usize,
        get: impl Fn(usize, usize) -> f64,
        gain: f64,
        tol: f64,
        tag: &str,
    ) {
        let g2 = gain * gain;
        for i in 0..dim {
            for j in 0..dim {
                let dot: f64 = (0..inner).map(|k| get(i, k) * get(j, k)).sum();
                let want = if i == j { g2 } else { 0.0 };
                assert!((dot - want).abs() <= tol, "{tag}[{i},{j}] = {dot} vs {want}");
            }
        }
    }

    #[test]
    fn orthogonal_2d_4d_orthogonality_gain_and_determinism() {
        let mut rng = Rng::seed(2026);
        let gain_relu = leaky_relu_gain(0.0);
        for &(dims, gain) in &[
            (&[16, 16][..], 1.0),
            (&[16, 16], gain_relu),
            (&[32, 12], 1.0),
            (&[12, 32], 1.5),
            (&[32, 3, 3, 3], gain_relu),
            (&[16, 8, 3, 3], 0.75),
            (&[1, 1], 2.5),
            (&[1, 1, 1, 1], 1.0),
            (&[8, 8], 0.0),
        ] {
            let w = orthogonal(dims, gain, &mut rng).unwrap();
            assert_eq!(w.dims(), dims);
            let data = w.to_vec::<f32>().unwrap();
            assert!(data.iter().all(|v| v.is_finite()));
            let (rows, cols) = (dims[0], dims[1..].iter().product());
            if rows >= cols {
                assert_gram(cols, rows, |i, r| data[r * cols + i] as f64, gain, 1e-5, "W^T W");
            }
            if rows <= cols {
                assert_gram(rows, cols, |i, c| data[i * cols + c] as f64, gain, 1e-5, "W W^T");
            }
        }
        let draw = |seed| {
            orthogonal([12, 4, 3, 3], gain_relu, &mut Rng::seed(seed)).unwrap().to_vec::<f32>().unwrap()
        };
        let (a1, a2, b1) = (draw(77), draw(77), draw(78));
        assert_eq!(
            a1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            a2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_ne!(a1, b1);
    }

    #[test]
    fn householder_qr_positive_diagonal_and_rank_deficient_orthogonality() {
        let (m, n) = (10usize, 6usize);
        let mut rng = Rng::seed(123);
        let orig: Vec<f64> = Tensor::randn([m, n], 0.0, 1.0, &mut rng)
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let mut work = orig.clone();
        let q = householder_qr_thin_q(&mut work, m, n, 1.0);

        let mut r = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                r[i * n + j] = (0..m).map(|row| q[row * n + i] * orig[row * n + j]).sum();
            }
            assert!(r[i * n + i] >= 0.0);
            assert!((0..i).all(|j| r[i * n + j].abs() < 1e-12));
        }
        for row in 0..m {
            for col in 0..n {
                let s: f64 = (0..n).map(|k| q[row * n + k] * r[k * n + col]).sum();
                assert!((s - orig[row * n + col]).abs() < 1e-12);
            }
        }

        let q_zero = householder_qr_thin_q(&mut vec![0.0f64; m * n], m, n, 1.0);
        let mut rank1: Vec<f64> = (0..m * n).map(|idx| ((idx / n + 1) * (idx % n + 1)) as f64).collect();
        let q_rank1 = householder_qr_thin_q(&mut rank1, m, n, 1.0);
        for (label, q_mat) in [("zero", &q_zero), ("rank1", &q_rank1)] {
            assert_gram(n, m, |i, row| q_mat[row * n + i], 1.0, 1e-13, label);
        }
        for dims in [&[][..], &[8], &[4, 0], &[0, 4, 3, 3], &[2, usize::MAX / 2, 2], &[2, usize::MAX / 2]] {
            assert!(orthogonal(dims, 1.0, &mut rng).is_err());
        }
        for gain in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e40] {
            assert!(orthogonal([4, 4], gain, &mut rng).is_err());
        }
    }
}

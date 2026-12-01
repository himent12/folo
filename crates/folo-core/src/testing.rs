//! Test helpers: finite-difference gradient checking.

use crate::rng::Rng;
use crate::{DType, Error, Result, Tensor, no_grad};

/// Tolerances for [`grad_check_with`].
#[derive(Debug, Clone)]
pub struct GradCheck {
    /// Central-difference step.
    pub eps: f64,
    /// Absolute tolerance.
    pub atol: f64,
    /// Relative tolerance against `max(|analytic|, |numeric|)`.
    pub rtol: f64,
    /// Max elements sampled per input (`0` checks all).
    pub max_checks: usize,
    /// Seed for projection weights and element sampling.
    pub seed: u64,
}

impl Default for GradCheck {
    fn default() -> Self {
        GradCheck { eps: 1e-2, atol: 2e-3, rtol: 1e-2, max_checks: 48, seed: 0x5eed }
    }
}

/// [`grad_check_with`] with default tolerances.
pub fn grad_check<F: Fn(&[Tensor]) -> Result<Tensor>>(f: F, inputs: &[Tensor]) -> Result<()> {
    grad_check_with(f, inputs, &GradCheck::default())
}

/// Compare autograd gradients of `f` against central finite differences (projected to a scalar in `f64`).
pub fn grad_check_with<F: Fn(&[Tensor]) -> Result<Tensor>>(
    f: F,
    inputs: &[Tensor],
    opts: &GradCheck,
) -> Result<()> {
    let leaves: Vec<Tensor> = inputs
        .iter()
        .map(|x| {
            if x.dtype() == DType::F32 {
                Ok(Tensor::from_vec(x.to_vec::<f32>()?, x.shape())?.requires_grad_())
            } else {
                Ok(x.clone())
            }
        })
        .collect::<Result<_>>()?;
    let y = f(&leaves)?;
    let mut rng = Rng::seed(opts.seed);
    let weights = Tensor::rand_uniform(y.shape(), -1.0, 1.0, &mut rng);
    let wv: Vec<f64> = weights.to_vec::<f32>()?.iter().map(|&v| v as f64).collect();
    let grads = y.mul(&weights)?.sum_all()?.backward()?;
    if y.to_vec::<f32>()?.iter().any(|v| !v.is_finite()) {
        return Err(Error::Autograd("grad_check: f(inputs) has non-finite values".into()));
    }

    let loss = |xs: &[Tensor]| -> Result<f64> {
        let _g = no_grad();
        Ok(f(xs)?.to_vec::<f32>()?.iter().zip(&wv).map(|(&a, &w)| a as f64 * w).sum())
    };

    for (i, leaf) in leaves.iter().enumerate() {
        if leaf.dtype() != DType::F32 {
            continue;
        }
        let base = leaf.to_vec::<f32>()?;
        let analytic = grads.get(leaf).map_or_else(|| Ok(vec![0.0; base.len()]), Tensor::to_vec::<f32>)?;
        let mut elems: Vec<usize> = (0..base.len()).collect();
        if opts.max_checks > 0 && elems.len() > opts.max_checks {
            rng.shuffle(&mut elems);
            elems.truncate(opts.max_checks);
            elems.sort_unstable();
        }
        for &e in &elems {
            let probe = |delta: f64| -> Result<f64> {
                let mut v = base.clone();
                v[e] = (v[e] as f64 + delta) as f32;
                let mut xs = leaves.clone();
                xs[i] = Tensor::from_vec(v, leaf.shape())?;
                loss(&xs)
            };
            let numeric = (probe(opts.eps)? - probe(-opts.eps)?) / (2.0 * opts.eps);
            let a = analytic[e] as f64;
            if !(a.is_finite()
                && numeric.is_finite()
                && (a - numeric).abs() <= opts.atol + opts.rtol * a.abs().max(numeric.abs()))
            {
                return Err(Error::Autograd(format!(
                    "grad_check: input {i} (shape {}) element {e}: analytic {a:.6} vs numeric {numeric:.6}",
                    leaf.shape()
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_finite_and_wrong_gradients() {
        assert!(grad_check(|v| v[0].log(), &[Tensor::full([1], -1.0)]).is_err());
        assert!(grad_check(|v| v[0].recip(), &[Tensor::full([1], 0.0)]).is_err());
        let x = Tensor::from_slice(&[0.3f32, -0.7], [2]).unwrap();
        assert!(grad_check(|v| v[0].detach().square()?.add(&v[0]), std::slice::from_ref(&x)).is_err());
        assert!(grad_check(|v| v[0].square()?.add(&v[0]), &[x]).is_ok());
    }
}

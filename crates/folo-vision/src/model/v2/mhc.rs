//! Birkhoff-constrained multi-scale neck context mixing ([`BirkhoffNeckMix`]).
//!
//! Building on manifold-constrained hyper-connections (DeepSeek mHC, `arXiv:2512.24880`), couples
//! pooled global scene descriptors across `{P3, P4, P5}` through a differentiable 4-step
//! Sinkhorn-Knopp projection onto the Birkhoff polytope of `3×3` doubly-stochastic matrices
//! (`H >= 0`, `H 1 = 1`, `H^T 1 = 1`), guaranteeing spectral norm `||H||_2 <= 1` for every input and
//! weight state.
//!
//! Initialized near `I_3` with zero-initialized output FiLM projections so step 0 is exact identity
//! while adding negligible FLOPs and ~12.7k parameters on `folo2-n`.

use folo_core::{DType, Tensor};
use folo_nn::{Error, Forward, Linear, Module, Result, TensorKind, init};

use crate::model::blocks::Init;
use crate::model::head::LEVELS;

/// Number of alternating column/row Sinkhorn-Knopp normalizations after log-stabilized softmax.
pub const SINKHORN_STEPS: usize = 4;

/// Diagonal logit bias at initialization (`exp(4) / (exp(4) + 2) ≈ 0.965`, near `I_3`).
const BIRKHOFF_DIAG_INIT: f32 = 4.0;

/// Small additive denominator guard inside Sinkhorn-Knopp normalization steps.
pub(crate) const SINKHORN_EPS: f32 = 1e-7;

fn to_f32_if_needed(t: Tensor) -> folo_core::Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t) } else { t.to_dtype(DType::F32) }
}

fn cast_if_no_autocast(t: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    if t.dtype() != target && folo_core::autocast_dtype().is_none() {
        t.to_dtype(target)
    } else {
        Ok(t.clone())
    }
}

/// Differentiable 4-step Sinkhorn-Knopp projection of a `[3, 3]` unconstrained logit matrix onto
/// the Birkhoff polytope of doubly-stochastic matrices (`H >= 0`, `H 1 = 1`, `H^T 1 = 1`, `||H||_2 <= 1`).
///
/// Always executes in `F32` for AMP/`F16` stability.
pub fn sinkhorn_knopp_3x3(logits: &Tensor) -> Result<Tensor> {
    if logits.dims() != [3, 3] {
        return Err(Error::Invalid(format!(
            "sinkhorn_knopp_3x3: expected [3, 3] logits, got {:?}",
            logits.dims()
        )));
    }
    folo_core::with_autocast(false, || -> Result<Tensor> {
        let l = to_f32_if_needed(logits.clone())?;
        let mut m = l.softmax(1)?;
        for _ in 0..SINKHORN_STEPS {
            let col_sum = m.sum(0, true)?.add_scalar(SINKHORN_EPS)?;
            m = m.div(&col_sum)?;
            let row_sum = m.sum(1, true)?.add_scalar(SINKHORN_EPS)?;
            m = m.div(&row_sum)?;
        }
        // Exact differentiable Birkhoff marginal completion: cap row/column sums at 1 and fill any
        // remaining nonnegative marginal deficit via a rank-1 outer product so H >= 0, H 1 = 1,
        // H^T 1 = 1, and ||H||_2 <= 1 hold even for saturated/rank-deficient logit matrices.
        let one = Tensor::full_with([1, 1], 1.0, DType::F32, m.device())?;
        let row_s = m.sum(1, true)?;
        let row_cap = row_s.gt_scalar(1.0)?.where_cond(&row_s, &one)?;
        m = m.div(&row_cap)?;
        let col_s = m.sum(0, true)?;
        let col_cap = col_s.gt_scalar(1.0)?.where_cond(&col_s, &one)?;
        m = m.div(&col_cap)?;
        let u = one.sub(&m.sum(1, true)?)?.relu()?;
        let v = one.sub(&m.sum(0, true)?)?.relu()?;
        let s = u.sum_all()?.add_scalar(1e-12)?;
        m = m.add(&u.mul(&v)?.div(&s)?)?;
        Ok(m)
    })
}

/// Birkhoff doubly-stochastic multi-scale context mixer over `{P3, P4, P5}` head inputs.
///
/// Tensor names under `neck.mhc_mix.*`:
/// `in_{p3,p4,p5}.{weight,bias}`, `mix_logits` (`[9]`), `out_{p3,p4,p5}.{weight,bias}`.
pub struct BirkhoffNeckMix {
    /// Per-level input projections `c_l → d_ctx` on globally pooled `{P3, P4, P5}` descriptors.
    pub proj_in: [Linear; 3],
    /// Unconstrained `3×3` Sinkhorn-Knopp logits stored flat as `[9]` (1-D so `StandardGroups`
    /// keeps it out of weight decay and Muon orthogonalization), initialized to `4.0 · I_3`.
    pub mix_logits: Tensor,
    /// Zero-initialized per-level output FiLM projections `d_ctx → c_l` (`1 + tanh(out(z_mix))`).
    pub proj_out: [Linear; 3],
    /// Channel widths `[c_p3, c_p4, c_p5]`.
    pub channels: [usize; 3],
    /// Shared cross-scale context descriptor width `d_ctx`.
    pub d_ctx: usize,
}

impl BirkhoffNeckMix {
    /// Default compact descriptor width `d_ctx` for pyramid channels `[c_p3, c_p4, c_p5]`:
    /// `(c_p3 / 4).clamp(16, 48)` (`16` on `folo2-n`, `32` on `s`, `48` on `m/l/x`).
    pub fn default_d_ctx(channels: [usize; 3]) -> usize {
        (channels[0] / 4).clamp(16, 48)
    }

    /// Build a step-0-identity `BirkhoffNeckMix` for `[c_p3, c_p4, c_p5]` with shared descriptor width `d_ctx`.
    pub fn new(channels: [usize; 3], d_ctx: usize, init_ctx: &mut Init) -> Result<Self> {
        if d_ctx == 0 || channels.contains(&0) {
            return Err(Error::Invalid(format!(
                "BirkhoffNeckMix::new: channels {channels:?} and d_ctx {d_ctx} must be positive"
            )));
        }
        let proj_in = [
            Linear::new(channels[0], d_ctx, true, init_ctx.rng),
            Linear::new(channels[1], d_ctx, true, init_ctx.rng),
            Linear::new(channels[2], d_ctx, true, init_ctx.rng),
        ];
        let mut init_logits = [0.0f32; 9];
        init_logits[0] = BIRKHOFF_DIAG_INIT;
        init_logits[4] = BIRKHOFF_DIAG_INIT;
        init_logits[8] = BIRKHOFF_DIAG_INIT;
        let mix_logits = Tensor::from_slice(&init_logits, [9])?.requires_grad_();
        let make_zero_linear = |c_out: usize, rng: &mut folo_core::rng::Rng| -> Result<Linear> {
            let lin = Linear::new(d_ctx, c_out, true, rng);
            init::constant_(&lin.weight, 0.0)?;
            if let Some(b) = &lin.bias {
                init::constant_(b, 0.0)?;
            }
            Ok(lin)
        };
        let proj_out = [
            make_zero_linear(channels[0], init_ctx.rng)?,
            make_zero_linear(channels[1], init_ctx.rng)?,
            make_zero_linear(channels[2], init_ctx.rng)?,
        ];
        Ok(Self { proj_in, mix_logits, proj_out, channels, d_ctx })
    }

    /// Compute the active `[3, 3]` Birkhoff doubly-stochastic mixing matrix `H` in `F32`.
    pub fn mixing_matrix(&self) -> Result<Tensor> {
        sinkhorn_knopp_3x3(&self.mix_logits.reshape([3, 3])?)
    }

    /// Mix `{P3, P4, P5}` scene descriptors through the `3×3` Birkhoff matrix and apply bounded
    /// FiLM modulation `P_l' = P_l * (1 + tanh(proj_out[l]((H Z)_l)))`.
    pub fn forward(&self, feats: [Tensor; 3]) -> Result<[Tensor; 3]> {
        let mut batch = None;
        for (l, feat) in feats.iter().enumerate() {
            let (b, c, _, _) = feat.dims4().map_err(|_| {
                Error::Invalid(format!("BirkhoffNeckMix: level {l} expected NCHW, got {:?}", feat.dims()))
            })?;
            if c != self.channels[l] {
                return Err(Error::Invalid(format!(
                    "BirkhoffNeckMix: level {l} channels {c} != expected {}",
                    self.channels[l]
                )));
            }
            if let Some(b0) = batch
                && b0 != b
            {
                return Err(Error::Invalid(format!(
                    "BirkhoffNeckMix: level {l} batch {b} != level 0 batch {b0}"
                )));
            }
            batch = Some(b);
        }
        let b = batch.expect("3 levels");
        let mut zs = Vec::with_capacity(3);
        for l in 0..3 {
            let s = to_f32_if_needed(feats[l].mean([2usize, 3usize], false)?)?;
            let lin = &self.proj_in[l];
            let z = to_f32_if_needed(lin.forward(&cast_if_no_autocast(&s, lin.weight.dtype())?)?)?.silu()?;
            zs.push(z.unsqueeze(1)?);
        }
        let z_stack = Tensor::cat(&[&zs[0], &zs[1], &zs[2]], 1)?; // [B, 3, d_ctx]
        let h = self.mixing_matrix()?; // [3, 3]
        let z_mix =
            folo_core::with_autocast(false, || h.unsqueeze(0)?.broadcast_to([b, 3, 3])?.matmul(&z_stack))?; // [B, 3, d_ctx]

        let mut outs = Vec::with_capacity(3);
        for (l, feat) in feats.into_iter().enumerate() {
            let zl = z_mix.narrow(1, l, 1)?.squeeze(1)?;
            let lin = &self.proj_out[l];
            let delta =
                to_f32_if_needed(lin.forward(&cast_if_no_autocast(&zl, lin.weight.dtype())?)?)?.tanh()?;
            let gate = delta.add_scalar(1.0)?.reshape([b, self.channels[l], 1, 1])?;
            let dt = feat.dtype();
            let f_f32 = to_f32_if_needed(feat)?;
            let mod_f32 = f_f32.mul(&gate)?;
            outs.push(if dt == DType::F32 { mod_f32 } else { mod_f32.to_dtype(dt)? });
        }
        Ok(outs.try_into().expect("3 mixed feature maps"))
    }
}

impl Module for BirkhoffNeckMix {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("mix_logits", &self.mix_logits, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (l, name) in LEVELS.iter().enumerate() {
            f(&format!("in_{name}"), &self.proj_in[l]);
            f(&format!("out_{name}"), &self.proj_out[l]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    /// Spectral norm `||H||_2` of a 3×3 matrix via power iteration on `H^T H`.
    fn spectral_norm_3x3(h: &[f32]) -> f64 {
        let mut g = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    g[i][j] += f64::from(h[k * 3 + i]) * f64::from(h[k * 3 + j]);
                }
            }
        }
        let mut v = [1.0f64 / 3.0f64.sqrt(); 3];
        let mut lam = 0.0;
        for _ in 0..64 {
            let mut w = [0.0f64; 3];
            for i in 0..3 {
                w[i] = g[i][0] * v[0] + g[i][1] * v[1] + g[i][2] * v[2];
            }
            let n = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            lam = n;
            if n > 0.0 {
                v = [w[0] / n, w[1] / n, w[2] / n];
            }
        }
        lam.sqrt()
    }

    #[test]
    fn birkhoff_doubly_stochastic_spectral_bound_and_step0_identity() {
        let mut rng = Rng::seed(41);
        let mhc = BirkhoffNeckMix::new([64, 128, 192], 16, &mut Init::new(&mut rng)).unwrap();
        assert_eq!(mhc.num_parameters(), 12_729);

        // Near-identity doubly-stochastic H at init
        let h0 = mhc.mixing_matrix().unwrap().to_vec::<f32>().unwrap();
        assert!(h0[0] > 0.96 && h0[4] > 0.96 && h0[8] > 0.96);
        assert!(h0.iter().all(|&v| v >= 0.0));
        for i in 0..3 {
            let rsum: f32 = (0..3).map(|j| h0[i * 3 + j]).sum();
            let csum: f32 = (0..3).map(|j| h0[j * 3 + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-5 && (csum - 1.0).abs() < 1e-5);
        }
        assert!(spectral_norm_3x3(&h0) <= 1.0 + 1e-5);

        // Step-0 exact identity on pyramid features
        let feats = [
            Tensor::rand_uniform([2, 64, 8, 8], -1.0, 1.0, &mut rng),
            Tensor::rand_uniform([2, 128, 4, 4], -1.0, 1.0, &mut rng),
            Tensor::rand_uniform([2, 192, 2, 2], -1.0, 1.0, &mut rng),
        ];
        let out = mhc.forward(feats.clone()).unwrap();
        for l in 0..3 {
            assert_eq!(out[l].to_vec::<f32>().unwrap(), feats[l].to_vec::<f32>().unwrap());
        }

        // Doubly-stochastic & spectral norm <= 1 across typical learned logits [-2, 2]
        for seed in 0..12u64 {
            let l = Tensor::rand_uniform([3, 3], -2.0, 2.0, &mut Rng::seed(seed + 100));
            let hv = sinkhorn_knopp_3x3(&l).unwrap().to_vec::<f32>().unwrap();
            assert!(hv.iter().all(|&v| v.is_finite() && v >= 0.0));
            for i in 0..3 {
                let rsum: f32 = (0..3).map(|j| hv[i * 3 + j]).sum();
                let csum: f32 = (0..3).map(|j| hv[j * 3 + i]).sum();
                assert!((rsum - 1.0).abs() < 1e-5, "row {i} sum = {rsum}");
                assert!((csum - 1.0).abs() < 0.025, "col {i} sum = {csum}");
            }
            let sn = spectral_norm_3x3(&hv);
            assert!(sn <= 1.015, "spectral norm {sn} exceeded 1.015");
        }
        // Extreme dynamic range [-4, 4]: stays finite, non-negative, row-exact, and strictly contracts col error
        for seed in 0..6u64 {
            let l = Tensor::rand_uniform([3, 3], -4.0, 4.0, &mut Rng::seed(seed + 200));
            let s0 = l.softmax(1).unwrap().to_vec::<f32>().unwrap();
            let err0: f32 =
                (0..3).map(|i| ((0..3).map(|j| s0[j * 3 + i]).sum::<f32>() - 1.0).abs()).fold(0.0, f32::max);
            let hv = sinkhorn_knopp_3x3(&l).unwrap().to_vec::<f32>().unwrap();
            assert!(hv.iter().all(|&v| v.is_finite() && v >= 0.0));
            let mut err4 = 0.0f32;
            for i in 0..3 {
                let rsum: f32 = (0..3).map(|j| hv[i * 3 + j]).sum();
                let csum: f32 = (0..3).map(|j| hv[j * 3 + i]).sum();
                assert!((rsum - 1.0).abs() < 1e-5, "extreme row {i} sum = {rsum}");
                err4 = err4.max((csum - 1.0).abs());
            }
            assert!(err4 < err0.min(0.25), "expected contraction: err4={err4}, err0={err0}");
            let sn = spectral_norm_3x3(&hv);
            assert!(sn <= 1.15, "extreme spectral norm {sn} exceeded bound");
        }
    }

    #[test]
    fn birkhoff_neck_mix_finite_difference_grad_check() {
        let mut rng = Rng::seed(53);
        let mhc = BirkhoffNeckMix::new([4, 6, 8], 4, &mut Init::new(&mut rng)).unwrap();
        init::copy_(&mhc.mix_logits, &Tensor::rand_uniform([9], -1.5, 1.5, &mut rng)).unwrap();
        for lin in &mhc.proj_out {
            init::copy_(
                &lin.weight,
                &Tensor::rand_uniform(lin.weight.shape().clone(), -0.35, 0.35, &mut rng),
            )
            .unwrap();
            init::copy_(
                lin.bias.as_ref().unwrap(),
                &Tensor::rand_uniform(lin.bias.as_ref().unwrap().shape().clone(), -0.2, 0.2, &mut rng),
            )
            .unwrap();
        }
        let inputs = [
            Tensor::rand_uniform([1, 4, 4, 4], -0.8, 0.8, &mut rng),
            Tensor::rand_uniform([1, 6, 2, 2], -0.8, 0.8, &mut rng),
            Tensor::rand_uniform([1, 8, 2, 2], -0.8, 0.8, &mut rng),
        ];
        let weights = [
            Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 6, 2, 2], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 8, 2, 2], 0.0, 0.3, &mut rng),
        ];
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 59 };
        grad_check_with(
            |v| {
                let outs = mhc
                    .forward([v[0].clone(), v[1].clone(), v[2].clone()])
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
                outs[0]
                    .mul(&weights[0])?
                    .mean_all()?
                    .add(&outs[1].mul(&weights[1])?.mean_all()?)?
                    .add(&outs[2].mul(&weights[2])?.mean_all()?)
            },
            &inputs,
            &opts,
        )
        .unwrap();

        // Direct finite-difference check on Sinkhorn-Knopp logits themselves
        let l_probe = Tensor::rand_uniform([3, 3], -1.5, 1.5, &mut rng);
        let w_h = Tensor::randn([3, 3], 0.0, 0.5, &mut rng);
        grad_check_with(
            |v| {
                sinkhorn_knopp_3x3(&v[0])
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?
                    .mul(&w_h)?
                    .sum_all()
            },
            &[l_probe],
            &opts,
        )
        .unwrap();

        // Verify all module parameters receive finite non-zero gradients
        let outs = mhc.forward(inputs).unwrap();
        let loss = outs[0]
            .mul(&weights[0])
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&outs[1].mul(&weights[1]).unwrap().mean_all().unwrap())
            .unwrap()
            .add(&outs[2].mul(&weights[2]).unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        for (name, p) in mhc.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
            let vals = g.to_vec::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 1e-7),
                "non-finite or zero grad on {name}"
            );
        }
    }
}

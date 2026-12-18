//! Manifold-Constrained Hyper-Connections ([`ManifoldHyperConnect`]) and differentiable Birkhoff
//! polytope projection via Sinkhorn–Knopp ([`sinkhorn_birkhoff`]).
//!
//! Projects the `N × N` inter-stream residual mixing matrix `H_res` onto the Birkhoff polytope of
//! doubly stochastic matrices (`H_res >= 0`, every row sums to 1, every column sums to 1), ensuring
//! `‖H_res‖₂ <= 1`, non-increasing L2 energy (`‖H_res x‖₂ <= ‖x‖₂`), and mean conservation across
//! arbitrary depth or recurrent loop steps (arXiv:2512.24880, mHC-lite arXiv:2601.05732).

use folo_core::rng::Rng;
use folo_core::{DType, Shape, Tensor};

use crate::layers::match_dtype;
use crate::layers::norm::RmsNorm;
use crate::layers::simple::Linear;
use crate::module::{Forward, Module, TensorKind};
use crate::{Error, Result};

/// Default number of alternating row/column Sinkhorn–Knopp iterations (`20`).
pub const DEFAULT_SINKHORN_ITERS: usize = 20;
/// Default diagonal logit boost for [`ManifoldHyperConnect`] so `H_res ≈ I_N` at initialisation (`14.0`).
pub const DEFAULT_MHC_DIAG_INIT: f32 = 14.0;

/// Project square matrices `[..., N, N]` onto the Birkhoff polytope of doubly stochastic matrices via
/// differentiable `iters`-step log-domain Sinkhorn–Knopp normalisation with exact marginal completion.
///
/// Runs in strict `F32` (disabling autocast internally): alternates `iters` fused `log_softmax` passes
/// over rows (`-1`) and columns (`-2`), caps any finite-iteration row sum `> 1` back to `1`, and adds
/// the nonnegative outer-product completion `(u @ vᵀ) / (Σ u + 1e-12)` of row/column deficits
/// `u = (1 - row_sum)₊`, `v = (1 - col_sum)₊`. Therefore every finite output is non-negative, has
/// exact unit row and column sums (`∈ B_N`), preserves stream means, and satisfies `‖P‖₂ <= 1`
/// (non-increasing L2 energy `‖P x‖₂ <= ‖x‖₂`) for every `iters >= 1`.
///
/// Logits must be finite with pairwise spreads representable in `F32`; non-finite inputs or spreads
/// exceeding `f32::MAX` propagate IEEE-754 `NaN`/`Inf` without panicking.
pub fn sinkhorn_birkhoff(logits: &Tensor, iters: usize) -> Result<Tensor> {
    if iters == 0 {
        return Err(Error::Invalid("sinkhorn_birkhoff: iters must be >= 1".into()));
    }
    if !logits.dtype().is_float() {
        return Err(Error::Invalid(format!(
            "sinkhorn_birkhoff: logits must be floating-point, got {}",
            logits.dtype()
        )));
    }
    let rank = logits.rank();
    if rank < 2 {
        return Err(Error::Invalid(format!(
            "sinkhorn_birkhoff: expected rank >= 2 [..., N, N], got {:?}",
            logits.dims()
        )));
    }
    let (rows, cols) = (logits.dims()[rank - 2], logits.dims()[rank - 1]);
    if rows == 0 || rows != cols {
        return Err(Error::Invalid(format!(
            "sinkhorn_birkhoff: last two dims must be equal and >= 1, got {:?}",
            logits.dims()
        )));
    }

    folo_core::with_autocast(false, || -> Result<Tensor> {
        let mut lp = match_dtype(logits, DType::F32)?;
        for _ in 0..iters {
            lp = lp.log_softmax(-1)?;
            lp = lp.log_softmax(-2)?;
        }
        // Final row-marginal cap + exact Birkhoff deficit completion:
        // After `log_softmax(-2)`, every column sums to 1 and `lp <= 0`. Subtracting `relu(row_lse)`
        // caps every row sum and every column sum to `<= 1`, leaving nonnegative deficits
        // `u = (1 - r)_+`, `v = (1 - c)_+` with equal total mass `s = sum(u) = sum(v)`. Adding
        // `(u @ v) / (s + 1e-12)` restores exact unit row and column sums (`||P||_2 <= 1` and exact
        // mean conservation) for every finite `iters >= 1`.
        let rmax = lp.max(-1, true)?.detach();
        let row_lse = lp.sub(&rmax)?.exp()?.sum(-1, true)?.log()?.add(&rmax)?;
        let p = lp.sub(&row_lse.relu()?)?.exp()?;
        let one = Tensor::full_with([1], 1.0, DType::F32, p.device())?;
        let u = one.sub(&p.sum(-1, true)?)?.relu()?;
        let v = one.sub(&p.sum(-2, true)?)?.relu()?;
        let s = u.sum(-2, true)?;
        let correction = u.matmul(&v)?.div(&s.add_scalar(1e-12)?)?;
        Ok(p.add(&correction)?)
    })
}

/// Configuration for [`ManifoldHyperConnect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManifoldHyperConnectConfig {
    /// Number of parallel residual streams `N >= 1`.
    pub num_streams: usize,
    /// Optional per-stream feature dimension `C`/`D` for dynamic input-conditioned routing.
    /// When `None`, routing uses static learnable parameters only.
    pub feature_dim: Option<usize>,
    /// Number of Sinkhorn–Knopp iterations for Birkhoff projection (default [`DEFAULT_SINKHORN_ITERS`]).
    pub sinkhorn_iters: usize,
    /// Initial diagonal value of `res_bias` so `H_res ≈ I_N` at step 0 (default [`DEFAULT_MHC_DIAG_INIT`]).
    pub diag_init: f32,
}

impl ManifoldHyperConnectConfig {
    /// Static-only `N`-stream configuration (`feature_dim = None`, `sinkhorn_iters = 20`, `diag_init = 14.0`).
    pub fn new(num_streams: usize) -> Self {
        Self {
            num_streams,
            feature_dim: None,
            sinkhorn_iters: DEFAULT_SINKHORN_ITERS,
            diag_init: DEFAULT_MHC_DIAG_INIT,
        }
    }

    /// Enable dynamic input-conditioned routing over pooled per-stream features of width `feature_dim`.
    pub fn dynamic(mut self, feature_dim: usize) -> Self {
        self.feature_dim = Some(feature_dim);
        self
    }

    /// Set the number of Sinkhorn–Knopp iterations (`>= 1`).
    pub fn sinkhorn_iters(mut self, iters: usize) -> Self {
        self.sinkhorn_iters = iters;
        self
    }

    /// Set the initial diagonal logit boost of `res_bias` (finite, typically `10.0..=16.0`).
    pub fn diag_init(mut self, diag_init: f32) -> Self {
        self.diag_init = diag_init;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.num_streams == 0 {
            return Err(Error::Invalid("ManifoldHyperConnect: num_streams must be >= 1".into()));
        }
        if self.sinkhorn_iters == 0 {
            return Err(Error::Invalid("ManifoldHyperConnect: sinkhorn_iters must be >= 1".into()));
        }
        if !self.diag_init.is_finite() {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect: diag_init must be finite, got {}",
                self.diag_init
            )));
        }
        let check_f32_alloc = |elems: usize, what: &str| -> Result<()> {
            elems
                .checked_mul(std::mem::size_of::<f32>())
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .map(|_| ())
                .ok_or_else(|| {
                    Error::Invalid(format!("ManifoldHyperConnect: {what} exceeds allocation limit"))
                })
        };
        let n2 = self
            .num_streams
            .checked_mul(self.num_streams)
            .ok_or_else(|| Error::Invalid("ManifoldHyperConnect: num_streams² overflow".into()))?;
        check_f32_alloc(n2, "res_bias")?;
        let two_n = self
            .num_streams
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("ManifoldHyperConnect: 2 * num_streams overflow".into()))?;
        let out_dim = n2
            .checked_add(two_n)
            .ok_or_else(|| Error::Invalid("ManifoldHyperConnect: routing projection size overflow".into()))?;
        if let Some(fd) = self.feature_dim {
            if fd == 0 {
                return Err(Error::Invalid("ManifoldHyperConnect: feature_dim must be >= 1".into()));
            }
            let in_dim = self.num_streams.checked_mul(fd).ok_or_else(|| {
                Error::Invalid("ManifoldHyperConnect: num_streams * feature_dim overflow".into())
            })?;
            check_f32_alloc(in_dim, "dyn.norm")?;
            let proj_elems = out_dim.checked_mul(in_dim).ok_or_else(|| {
                Error::Invalid("ManifoldHyperConnect: dynamic router weight size overflow".into())
            })?;
            check_f32_alloc(proj_elems, "dyn.proj")?;
        }
        Ok(())
    }
}

/// Resolved `F32` routing matrices for one forward pass of [`ManifoldHyperConnect`].
#[derive(Debug, Clone)]
pub struct RoutingWeights {
    /// Birkhoff doubly stochastic inter-stream mixing matrix (`[1, N, N]` static or `[B, N, N]` dynamic).
    pub h_res: Tensor,
    /// Convex non-negative stream read weights (`[1, 1, N]` static or `[B, 1, N]` dynamic; sum to 1).
    pub h_pre: Tensor,
    /// Bounded stream write weights (`[1, N, 1]` static or `[B, N, 1]` dynamic; zero at initialisation).
    pub h_post: Tensor,
}

/// Dynamic routing parameters for input-conditioned [`ManifoldHyperConnect`].
pub struct DynamicRouter {
    /// RMSNorm applied to flattened pooled stream descriptors `[B, N * feature_dim]`.
    pub norm: RmsNorm,
    /// Bias-free projection `N * feature_dim -> N * N + 2 * N` (`res`, `pre`, `post`).
    pub proj: Linear,
    /// Learnable scalar gate `[1]` for dynamic residual logits (zero-initialised).
    pub alpha_res: Tensor,
    /// Learnable scalar gate `[1]` for dynamic read logits (zero-initialised).
    pub alpha_pre: Tensor,
    /// Learnable scalar gate `[1]` for dynamic write logits (zero-initialised).
    pub alpha_post: Tensor,
}

impl Module for DynamicRouter {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("alpha_res", &self.alpha_res, TensorKind::Parameter);
        f("alpha_pre", &self.alpha_pre, TensorKind::Parameter);
        f("alpha_post", &self.alpha_post, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("proj", &self.proj);
    }
}

/// Manifold-Constrained Hyper-Connection over `N` parallel residual streams `[B, N, ...]`.
///
/// Combines:
/// - **Birkhoff residual mixing** `H_res = sinkhorn_birkhoff(alpha_res * dyn_res + res_bias, K)` (`[N, N]`
///   or `[B, N, N]`), guaranteeing `H_res >= 0`, row/column sums `= 1`, and spectral norm `‖H_res‖₂ <= 1`.
/// - **Convex read weights** `H_pre = softmax(alpha_pre * dyn_pre + pre_bias)` aggregating `N` streams into
///   one branch input `[B, ...]`.
/// - **Zero-initialised write weights** `H_post = 2 * tanh(alpha_post * dyn_post + post_bias)` scattering
///   the branch output back into `N` streams so at step 0 `H_post == 0`, `H_res ≈ I_N`, and residual
///   identity holds cleanly for any branch function.
///
/// Tensor names: `res_bias`, `pre_bias`, `post_bias`, plus (when dynamic) `dyn.alpha_res`, `dyn.alpha_pre`,
/// `dyn.alpha_post`, `dyn.norm.weight`, `dyn.proj.weight`.
pub struct ManifoldHyperConnect {
    /// Static residual mixing logits `[N, N]`, initialised to `diag_init * I_N`.
    pub res_bias: Tensor,
    /// Static read logits `[N]`, zero-initialised (uniform `1/N` convex read at step 0).
    pub pre_bias: Tensor,
    /// Static write logits `[N]`, zero-initialised (`H_post = 0` at step 0).
    pub post_bias: Tensor,
    /// Optional input-conditioned dynamic routing head.
    pub dynamic: Option<DynamicRouter>,
    config: ManifoldHyperConnectConfig,
}

fn identity_logit_matrix(n: usize, diag_init: f32) -> Result<Tensor> {
    let mut data = vec![0.0f32; n * n];
    for i in 0..n {
        data[i * n + i] = diag_init;
    }
    Ok(Tensor::from_vec(data, [n, n])?.requires_grad_())
}

fn check_float_shape(op: &str, name: &str, t: &Tensor, expected: &[usize]) -> Result<()> {
    if !t.dtype().is_float() {
        return Err(Error::Invalid(format!("{op}: {name} must be floating-point, got {}", t.dtype())));
    }
    if t.dims() != expected {
        return Err(Error::Invalid(format!("{op}: {name} shape {:?} != expected {expected:?}", t.dims())));
    }
    Ok(())
}

impl ManifoldHyperConnect {
    /// Initialise a [`ManifoldHyperConnect`] layer. Panics on invalid `config`.
    pub fn new(config: ManifoldHyperConnectConfig, rng: &mut Rng) -> Self {
        Self::try_new(config, rng).expect("ManifoldHyperConnect::new")
    }

    /// Fallible constructor validating `config`.
    pub fn try_new(config: ManifoldHyperConnectConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let n = config.num_streams;
        let res_bias = identity_logit_matrix(n, config.diag_init)?;
        let pre_bias = Tensor::zeros([n]).requires_grad_();
        let post_bias = Tensor::zeros([n]).requires_grad_();
        let dynamic = match config.feature_dim {
            Some(fd) => {
                let in_dim = n * fd;
                let out_dim = n * n + 2 * n;
                Some(DynamicRouter {
                    norm: RmsNorm::new(in_dim)?,
                    proj: Linear::new(in_dim, out_dim, false, rng),
                    alpha_res: Tensor::zeros([1]).requires_grad_(),
                    alpha_pre: Tensor::zeros([1]).requires_grad_(),
                    alpha_post: Tensor::zeros([1]).requires_grad_(),
                })
            }
            None => None,
        };
        Ok(Self { res_bias, pre_bias, post_bias, dynamic, config })
    }

    /// Assemble a [`ManifoldHyperConnect`] from explicit tensors and optional [`DynamicRouter`].
    pub fn from_parts(
        config: ManifoldHyperConnectConfig,
        res_bias: Tensor,
        pre_bias: Tensor,
        post_bias: Tensor,
        dynamic: Option<DynamicRouter>,
    ) -> Result<Self> {
        config.validate()?;
        let n = config.num_streams;
        check_float_shape("ManifoldHyperConnect", "res_bias", &res_bias, &[n, n])?;
        check_float_shape("ManifoldHyperConnect", "pre_bias", &pre_bias, &[n])?;
        check_float_shape("ManifoldHyperConnect", "post_bias", &post_bias, &[n])?;
        match (config.feature_dim, &dynamic) {
            (Some(fd), Some(dr)) => {
                let in_dim = n * fd;
                let out_dim = n * n + 2 * n;
                if dr.norm.dim() != in_dim {
                    return Err(Error::Invalid(format!(
                        "ManifoldHyperConnect: dyn.norm dim {} != {in_dim}",
                        dr.norm.dim()
                    )));
                }
                if !dr.proj.weight.dtype().is_float() || dr.proj.weight.dims() != [out_dim, in_dim] {
                    return Err(Error::Invalid(format!(
                        "ManifoldHyperConnect: dyn.proj weight must be float [{out_dim}, {in_dim}], got {:?} {}",
                        dr.proj.weight.dims(),
                        dr.proj.weight.dtype()
                    )));
                }
                if dr.proj.bias.is_some() {
                    return Err(Error::Invalid("ManifoldHyperConnect: dyn.proj must be bias-free".into()));
                }
                check_float_shape("ManifoldHyperConnect", "alpha_res", &dr.alpha_res, &[1])?;
                check_float_shape("ManifoldHyperConnect", "alpha_pre", &dr.alpha_pre, &[1])?;
                check_float_shape("ManifoldHyperConnect", "alpha_post", &dr.alpha_post, &[1])?;
            }
            (None, None) => {}
            _ => {
                return Err(Error::Invalid(
                    "ManifoldHyperConnect: dynamic router presence must match config.feature_dim".into(),
                ));
            }
        }
        Ok(Self { res_bias, pre_bias, post_bias, dynamic, config })
    }

    /// Layer configuration.
    pub fn config(&self) -> &ManifoldHyperConnectConfig {
        &self.config
    }

    /// Number of parallel residual streams `N`.
    pub fn num_streams(&self) -> usize {
        self.config.num_streams
    }

    /// Whether dynamic input-conditioned routing is enabled.
    pub fn is_dynamic(&self) -> bool {
        self.dynamic.is_some()
    }

    /// Lift a single-stream tensor `[B, ...]` into `N` identical streams `[B, N, ...]`.
    pub fn expand_streams(x: &Tensor, num_streams: usize) -> Result<Tensor> {
        if num_streams == 0 {
            return Err(Error::Invalid(
                "ManifoldHyperConnect::expand_streams: num_streams must be >= 1".into(),
            ));
        }
        if x.rank() < 2 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::expand_streams: expected rank >= 2 [B, ...], got {:?}",
                x.dims()
            )));
        }
        let mut target = Vec::with_capacity(x.rank() + 1);
        target.push(x.dims()[0]);
        target.push(num_streams);
        target.extend_from_slice(&x.dims()[1..]);
        Ok(x.unsqueeze(1)?.broadcast_to(Shape::from(target))?.contiguous()?)
    }

    /// Collapse an `N`-stream tensor `[B, N, ...]` back to `[B, ...]` by averaging across streams.
    pub fn collapse_streams(x: &Tensor) -> Result<Tensor> {
        if x.rank() < 3 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::collapse_streams: expected rank >= 3 [B, N, ...], got {:?}",
                x.dims()
            )));
        }
        if x.dims()[1] == 0 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::collapse_streams: num_streams must be >= 1, got {:?}",
                x.dims()
            )));
        }
        Ok(x.mean(1, false)?)
    }

    /// Compute static routing weights `(H_res, H_pre, H_post)` from `res_bias`, `pre_bias`, `post_bias`.
    pub fn routing_weights_static(&self) -> Result<RoutingWeights> {
        let n = self.config.num_streams;
        folo_core::with_autocast(false, || -> Result<RoutingWeights> {
            let h_res = sinkhorn_birkhoff(&self.res_bias, self.config.sinkhorn_iters)?.reshape([1, n, n])?;
            let h_pre = match_dtype(&self.pre_bias, DType::F32)?.softmax(-1)?.reshape([1, 1, n])?;
            let h_post =
                match_dtype(&self.post_bias, DType::F32)?.tanh()?.mul_scalar(2.0)?.reshape([1, n, 1])?;
            Ok(RoutingWeights { h_res, h_pre, h_post })
        })
    }

    fn routing_weights_from_pooled(&self, pooled: Option<Tensor>) -> Result<RoutingWeights> {
        let Some(dr) = &self.dynamic else {
            return self.routing_weights_static();
        };
        let pooled = pooled.ok_or_else(|| {
            Error::Invalid("ManifoldHyperConnect: dynamic routing requires input tensor".into())
        })?;
        let n = self.config.num_streams;
        let b = pooled.dims()[0];
        let proj_dt = dr.proj.weight.dtype();
        let dyn_raw = folo_core::with_autocast(false, || -> Result<Tensor> {
            let normed = dr.norm.forward(&match_dtype(&pooled, proj_dt)?)?;
            match_dtype(&dr.proj.forward(&normed)?, DType::F32)
        })?;

        folo_core::with_autocast(false, || -> Result<RoutingWeights> {
            let n2 = n * n;
            let dyn_res = dyn_raw.narrow(1, 0, n2)?.reshape([b, n, n])?;
            let dyn_pre = dyn_raw.narrow(1, n2, n)?;
            let dyn_post = dyn_raw.narrow(1, n2 + n, n)?;

            let a_res = match_dtype(&dr.alpha_res, DType::F32)?.reshape([1, 1, 1])?;
            let a_pre = match_dtype(&dr.alpha_pre, DType::F32)?.reshape([1, 1])?;
            let a_post = match_dtype(&dr.alpha_post, DType::F32)?.reshape([1, 1])?;

            let res_logits =
                dyn_res.mul(&a_res)?.add(&match_dtype(&self.res_bias, DType::F32)?.reshape([1, n, n])?)?;
            let pre_logits =
                dyn_pre.mul(&a_pre)?.add(&match_dtype(&self.pre_bias, DType::F32)?.reshape([1, n])?)?;
            let post_logits =
                dyn_post.mul(&a_post)?.add(&match_dtype(&self.post_bias, DType::F32)?.reshape([1, n])?)?;

            let h_res = sinkhorn_birkhoff(&res_logits, self.config.sinkhorn_iters)?;
            let h_pre = pre_logits.softmax(-1)?.reshape([b, 1, n])?;
            let h_post = post_logits.tanh()?.mul_scalar(2.0)?.reshape([b, n, 1])?;
            Ok(RoutingWeights { h_res, h_pre, h_post })
        })
    }

    fn validate_streams(&self, op: &str, x: &Tensor) -> Result<(usize, usize)> {
        if !x.dtype().is_float() {
            return Err(Error::Invalid(format!("{op}: input must be floating-point, got {}", x.dtype())));
        }
        if x.rank() < 3 {
            return Err(Error::Invalid(format!("{op}: expected rank >= 3 [B, N, ...], got {:?}", x.dims())));
        }
        let (b, n) = (x.dims()[0], x.dims()[1]);
        if b == 0 {
            return Err(Error::Invalid(format!("{op}: batch size must be >= 1, got {:?}", x.dims())));
        }
        if n != self.config.num_streams {
            return Err(Error::Invalid(format!(
                "{op}: input has {n} streams, expected {}",
                self.config.num_streams
            )));
        }
        let rest: usize = x.dims()[2..].iter().product();
        if rest == 0 {
            return Err(Error::Invalid(format!(
                "{op}: stream feature dims must be non-empty, got {:?}",
                x.dims()
            )));
        }
        Ok((b, rest))
    }

    fn pool_for_routing(&self, op: &str, x: &Tensor) -> Result<Option<Tensor>> {
        let Some(fd) = self.config.feature_dim else {
            return Ok(None);
        };
        let n = self.config.num_streams;
        let b = x.dims()[0];
        let pooled = match x.dims() {
            [_, _, d] if *d == fd => x.reshape([b, n * fd])?,
            [_, _, t, d] if *t >= 1 && *d == fd => folo_core::with_autocast(false, || -> Result<Tensor> {
                Ok(x.reduce_sum_as(2, false, DType::F32)?
                    .mul_scalar(1.0 / *t as f32)?
                    .reshape([b, n * fd])?)
            })?,
            [_, _, c, h, w] if *c == fd && *h >= 1 && *w >= 1 => {
                folo_core::with_autocast(false, || -> Result<Tensor> {
                    Ok(x.reduce_sum_as([3, 4], false, DType::F32)?
                        .mul_scalar(1.0 / (*h * *w) as f32)?
                        .reshape([b, n * fd])?)
                })?
            }
            dims => {
                return Err(Error::Invalid(format!(
                    "{op}: dynamic routing (feature_dim={fd}) expects [B, N, D], [B, N, T, D], or [B, N, C, H, W], got {dims:?}"
                )));
            }
        };
        Ok(Some(pooled))
    }

    fn validate_routing_weights(&self, op: &str, b: usize, weights: &RoutingWeights) -> Result<()> {
        let n = self.config.num_streams;
        for (name, t, tail) in [
            ("h_res", &weights.h_res, [n, n]),
            ("h_pre", &weights.h_pre, [1, n]),
            ("h_post", &weights.h_post, [n, 1]),
        ] {
            if !t.dtype().is_float() {
                return Err(Error::Invalid(format!(
                    "{op}: weights.{name} must be floating-point, got {}",
                    t.dtype()
                )));
            }
            let ok = t.dims() == [1, tail[0], tail[1]] || t.dims() == [b, tail[0], tail[1]];
            if !ok {
                return Err(Error::Invalid(format!(
                    "{op}: weights.{name} shape {:?} must be [1|{}, {}, {}]",
                    t.dims(),
                    b,
                    tail[0],
                    tail[1]
                )));
            }
        }
        Ok(())
    }

    /// Compute routing weights for a 3-D `[B, N, D]`, 4-D token `[B, N, T, D]`, or 5-D spatial
    /// `[B, N, C, H, W]` stream tensor.
    pub fn routing_weights(&self, x: &Tensor) -> Result<RoutingWeights> {
        self.validate_streams("ManifoldHyperConnect::routing_weights", x)?;
        let pooled = self.pool_for_routing("ManifoldHyperConnect::routing_weights", x)?;
        self.routing_weights_from_pooled(pooled)
    }

    /// Compute routing weights for a 5-D spatial stream tensor `[B, N, C, H, W]`.
    pub fn routing_weights_spatial(&self, x: &Tensor) -> Result<RoutingWeights> {
        if x.rank() != 5 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::routing_weights_spatial: expected [B, N, C, H, W], got {:?}",
                x.dims()
            )));
        }
        self.routing_weights(x)
    }

    /// Compute routing weights for a 4-D token stream tensor `[B, N, T, D]`.
    pub fn routing_weights_tokens(&self, x: &Tensor) -> Result<RoutingWeights> {
        if x.rank() != 4 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::routing_weights_tokens: expected [B, N, T, D], got {:?}",
                x.dims()
            )));
        }
        self.routing_weights(x)
    }

    /// Aggregate `N` streams `[B, N, ...]` into a single branch input `[B, ...]` using `weights.h_pre`.
    pub fn read(&self, x: &Tensor, weights: &RoutingWeights) -> Result<Tensor> {
        let (b, rest) = self.validate_streams("ManifoldHyperConnect::read", x)?;
        self.validate_routing_weights("ManifoldHyperConnect::read", b, weights)?;
        let n = self.config.num_streams;
        let x_f32_flat = folo_core::with_autocast(false, || -> Result<Tensor> {
            Ok(match_dtype(x, DType::F32)?.reshape([b, n, rest])?)
        })?;
        self.read_from_flat(x, &x_f32_flat, weights)
    }

    fn read_from_flat(&self, x: &Tensor, x_f32_flat: &Tensor, weights: &RoutingWeights) -> Result<Tensor> {
        let b = x.dims()[0];
        let mut out_dims = Vec::with_capacity(x.rank() - 1);
        out_dims.push(b);
        out_dims.extend_from_slice(&x.dims()[2..]);
        let dt = x.dtype();
        let y = folo_core::with_autocast(false, || -> Result<Tensor> {
            let h_pre = match_dtype(&weights.h_pre, DType::F32)?;
            Ok(h_pre.matmul(x_f32_flat)?.reshape(Shape::from(out_dims))?)
        })?;
        match_dtype(&y, dt)
    }

    /// Mix `N` streams `[B, N, ...]` via `H_res @ X` and write `branch_out` (`[B, ...]`) via `H_post`.
    pub fn mix_and_write(&self, x: &Tensor, branch_out: &Tensor, weights: &RoutingWeights) -> Result<Tensor> {
        let (b, rest) = self.validate_streams("ManifoldHyperConnect::mix_and_write", x)?;
        self.validate_routing_weights("ManifoldHyperConnect::mix_and_write", b, weights)?;
        let n = self.config.num_streams;
        let x_f32_flat = folo_core::with_autocast(false, || -> Result<Tensor> {
            Ok(match_dtype(x, DType::F32)?.reshape([b, n, rest])?)
        })?;
        self.mix_and_write_from_flat(x, &x_f32_flat, rest, branch_out, weights)
    }

    fn mix_and_write_from_flat(
        &self,
        x: &Tensor,
        x_f32_flat: &Tensor,
        rest: usize,
        branch_out: &Tensor,
        weights: &RoutingWeights,
    ) -> Result<Tensor> {
        let b = x.dims()[0];
        if !branch_out.dtype().is_float() {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::mix_and_write: branch_out must be floating-point, got {}",
                branch_out.dtype()
            )));
        }
        let mut expected_branch = Vec::with_capacity(x.rank() - 1);
        expected_branch.push(b);
        expected_branch.extend_from_slice(&x.dims()[2..]);
        if branch_out.dims() != expected_branch.as_slice() {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::mix_and_write: branch_out shape {:?} != expected {expected_branch:?}",
                branch_out.dims()
            )));
        }
        let dt = x.dtype();
        let y = folo_core::with_autocast(false, || -> Result<Tensor> {
            let h_res = match_dtype(&weights.h_res, DType::F32)?;
            let h_post = match_dtype(&weights.h_post, DType::F32)?;
            let b_flat = match_dtype(branch_out, DType::F32)?.reshape([b, 1, rest])?;
            let mixed = h_res.matmul(x_f32_flat)?;
            let written = h_post.mul(&b_flat)?;
            Ok(mixed.add(&written)?.reshape(x.shape())?)
        })?;
        match_dtype(&y, dt)
    }

    /// Apply only Birkhoff residual stream mixing `H_res @ X` to `[B, N, ...]` (no branch write).
    pub fn mix_streams(&self, x: &Tensor) -> Result<Tensor> {
        let (b, rest) = self.validate_streams("ManifoldHyperConnect::mix_streams", x)?;
        let n = self.config.num_streams;
        let weights = self.routing_weights(x)?;
        let dt = x.dtype();
        let y = folo_core::with_autocast(false, || -> Result<Tensor> {
            let x_flat = match_dtype(x, DType::F32)?.reshape([b, n, rest])?;
            Ok(weights.h_res.matmul(&x_flat)?.reshape(x.shape())?)
        })?;
        match_dtype(&y, dt)
    }

    /// Run a full hyper-connected residual block on `[B, N, ...]`:
    /// `x_in = H_pre @ X`, `y = branch(&x_in)`, `X_out = H_res @ X + H_post * y`.
    ///
    /// Shares a single `F32` view of `x` across read and residual mixing to avoid duplicate AMP copies.
    pub fn forward_with<F>(&self, x: &Tensor, branch: F) -> Result<Tensor>
    where
        F: FnOnce(&Tensor) -> Result<Tensor>,
    {
        let (b, rest) = self.validate_streams("ManifoldHyperConnect::forward_with", x)?;
        let n = self.config.num_streams;
        let pooled = self.pool_for_routing("ManifoldHyperConnect::forward_with", x)?;
        let weights = self.routing_weights_from_pooled(pooled)?;
        let x_f32_flat = folo_core::with_autocast(false, || -> Result<Tensor> {
            Ok(match_dtype(x, DType::F32)?.reshape([b, n, rest])?)
        })?;
        let x_in = self.read_from_flat(x, &x_f32_flat, &weights)?;
        let branch_out = branch(&x_in)?;
        self.mix_and_write_from_flat(x, &x_f32_flat, rest, &branch_out, &weights)
    }

    /// Run a full hyper-connected residual block on a 5-D spatial stream tensor `[B, N, C, H, W]`.
    pub fn forward_spatial<F>(&self, x: &Tensor, branch: F) -> Result<Tensor>
    where
        F: FnOnce(&Tensor) -> Result<Tensor>,
    {
        if x.rank() != 5 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::forward_spatial: expected [B, N, C, H, W], got {:?}",
                x.dims()
            )));
        }
        self.forward_with(x, branch)
    }

    /// Run a full hyper-connected residual block on a 4-D token stream tensor `[B, N, T, D]`.
    pub fn forward_tokens<F>(&self, x: &Tensor, branch: F) -> Result<Tensor>
    where
        F: FnOnce(&Tensor) -> Result<Tensor>,
    {
        if x.rank() != 4 {
            return Err(Error::Invalid(format!(
                "ManifoldHyperConnect::forward_tokens: expected [B, N, T, D], got {:?}",
                x.dims()
            )));
        }
        self.forward_with(x, branch)
    }
}

impl Module for ManifoldHyperConnect {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("res_bias", &self.res_bias, TensorKind::Parameter);
        f("pre_bias", &self.pre_bias, TensorKind::Parameter);
        f("post_bias", &self.post_bias, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        if let Some(dr) = &self.dynamic {
            f("dyn", dr);
        }
    }
}

impl Forward for ManifoldHyperConnect {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.mix_streams(x)
    }
}

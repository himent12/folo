//! Weight-shared recurrent-depth step conditioning ([`LoopedStepModulator`]).
//!
//! Maps a discrete loop step index `k ∈ 0..max_steps` through a learned embedding table, `SiLU`, and a
//! zero-initialised linear projection to `(gamma_k, beta_k)`, modulating `[B, C, H, W]` or `[B, T, D]`
//! activations as `x * (1 + gamma_k) + beta_k`. At initialisation `gamma = 0` and `beta = 0` for every
//! step, giving an exact identity pass with minimal parameters.

use folo_core::rng::Rng;
use folo_core::{DType, Shape, Tensor};

use crate::layers::embed::Embedding;
use crate::layers::match_dtype;
use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

/// Weight-shared recurrent-depth step conditioner: `step_embed[k] -> SiLU -> Linear -> (gamma_k, beta_k)`.
///
/// The output linear projection is zero-initialised (`weight = 0`, `bias = 0`), so at step 0 (and every
/// step prior to training) [`LoopedStepModulator::modulate_4d`] and [`LoopedStepModulator::modulate_3d`]
/// are exact identity maps (`x * (1 + 0) + 0 == x`).
///
/// Tensor names: `step_embed.weight`, `proj.weight`, `proj.bias`.
pub struct LoopedStepModulator {
    /// Learned discrete step embedding table `[max_steps, step_dim]`.
    pub step_embed: Embedding,
    /// Zero-initialised affine projection `step_dim -> 2 * dim` (`gamma`, `beta`).
    pub proj: Linear,
    dim: usize,
}

impl LoopedStepModulator {
    /// Create a zero-initialised [`LoopedStepModulator`] for `max_steps` loop iterations, embedding
    /// width `step_dim`, and feature/channel width `dim`.
    pub fn new(max_steps: usize, step_dim: usize, dim: usize, rng: &mut Rng) -> Result<Self> {
        if max_steps == 0 || step_dim == 0 || dim == 0 {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator: max_steps ({max_steps}), step_dim ({step_dim}), and dim ({dim}) must be > 0"
            )));
        }
        let check_f32_alloc = |elems: usize, what: &str| -> Result<()> {
            elems
                .checked_mul(std::mem::size_of::<f32>())
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .map(|_| ())
                .ok_or_else(|| {
                    Error::Invalid(format!("LoopedStepModulator: {what} exceeds allocation limit"))
                })
        };
        let out_f = dim
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("LoopedStepModulator: 2 * dim overflow".into()))?;
        let emb_elems = max_steps
            .checked_mul(step_dim)
            .ok_or_else(|| Error::Invalid("LoopedStepModulator: max_steps * step_dim overflow".into()))?;
        check_f32_alloc(emb_elems, "step_embed")?;
        let proj_elems = out_f
            .checked_mul(step_dim)
            .ok_or_else(|| Error::Invalid("LoopedStepModulator: 2 * dim * step_dim overflow".into()))?;
        check_f32_alloc(proj_elems, "proj")?;
        let step_embed = Embedding::new(max_steps, step_dim, rng)?;
        let proj = Linear::from_tensors(
            Tensor::zeros([out_f, step_dim]).requires_grad_(),
            Some(Tensor::zeros([out_f]).requires_grad_()),
        )?;
        Ok(Self { step_embed, proj, dim })
    }

    /// Assemble from explicit [`Embedding`] (`[max_steps, step_dim]`) and [`Linear`] (`[2 * dim, step_dim]`).
    pub fn from_parts(step_embed: Embedding, proj: Linear) -> Result<Self> {
        let (out_f, in_f) = proj.weight.dims2()?;
        if in_f != step_embed.embedding_dim() {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator: proj in_features ({in_f}) != step_embed dim ({})",
                step_embed.embedding_dim()
            )));
        }
        if out_f == 0 || !out_f.is_multiple_of(2) {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator: proj out_features ({out_f}) must be positive and even"
            )));
        }
        Ok(Self { step_embed, proj, dim: out_f / 2 })
    }

    /// Maximum number of recurrent loop steps supported (`0..max_steps`).
    pub fn max_steps(&self) -> usize {
        self.step_embed.num_embeddings()
    }

    /// Internal step embedding dimension.
    pub fn step_dim(&self) -> usize {
        self.step_embed.embedding_dim()
    }

    /// Modulated channel / hidden dimension `C` or `D`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Compute `(gamma_k, beta_k)` of shape `[1, dim]` for a scalar loop index `step ∈ 0..max_steps`.
    ///
    /// Slices row `step` directly on-device via `narrow` (zero host-to-device uploads, GPU `ForwardPlans`-safe).
    pub fn project_step(&self, step: usize) -> Result<(Tensor, Tensor)> {
        if step >= self.max_steps() {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::project_step: step ({step}) >= max_steps ({})",
                self.max_steps()
            )));
        }
        let emb = self.step_embed.weight.narrow(0, step, 1)?;
        self.project_embedded(&emb)
    }

    fn validate_step_indices_sync(&self, steps: &Tensor) -> Result<()> {
        let max_steps = self.max_steps();
        match steps.dtype() {
            DType::I64 => {
                for &idx in &steps.to_vec::<i64>()? {
                    if usize::try_from(idx).ok().is_none_or(|u| u >= max_steps) {
                        return Err(Error::Invalid(format!(
                            "LoopedStepModulator::project_steps: step index {idx} out of range 0..{max_steps}"
                        )));
                    }
                }
            }
            DType::U32 => {
                for &idx in &steps.to_vec::<u32>()? {
                    if usize::try_from(idx).ok().is_none_or(|u| u >= max_steps) {
                        return Err(Error::Invalid(format!(
                            "LoopedStepModulator::project_steps: step index {idx} out of range 0..{max_steps}"
                        )));
                    }
                }
            }
            dt => {
                return Err(Error::Invalid(format!(
                    "LoopedStepModulator::project_steps: steps must be I64 or U32, got {dt}"
                )));
            }
        }
        Ok(())
    }

    /// Compute per-sample `(gamma, beta)` of shape `[B, dim]` for batched integer indices `steps`
    /// (`[B]`, `I64` or `U32`).
    ///
    /// CPU indices are bounds-checked directly against `0..max_steps`. Device tensors (GPU/WebGPU)
    /// execute upload- and readback-free on-device lookup (`ForwardPlans`-safe) and must be pre-validated
    /// in `0..max_steps`; call [`Self::project_steps_checked`] to read back and validate device indices.
    pub fn project_steps(&self, steps: &Tensor) -> Result<(Tensor, Tensor)> {
        if steps.rank() != 1 {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::project_steps: steps must be 1-D [B], got {:?}",
                steps.dims()
            )));
        }
        if !matches!(steps.dtype(), DType::I64 | DType::U32) {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::project_steps: steps must be I64 or U32, got {}",
                steps.dtype()
            )));
        }
        if steps.device().is_cpu() {
            self.validate_step_indices_sync(steps)?;
        }
        let emb = self.step_embed.forward(steps)?;
        self.project_embedded(&emb)
    }

    /// Like [`Self::project_steps`], but also reads back and validates device `steps` indices against
    /// `0..max_steps` (returns `Error::Invalid` on out-of-range indices on native GPU as well as CPU).
    pub fn project_steps_checked(&self, steps: &Tensor) -> Result<(Tensor, Tensor)> {
        if steps.rank() != 1 {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::project_steps_checked: steps must be 1-D [B], got {:?}",
                steps.dims()
            )));
        }
        self.validate_step_indices_sync(steps)?;
        let emb = self.step_embed.forward(steps)?;
        self.project_embedded(&emb)
    }

    fn project_embedded(&self, emb: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = match_dtype(emb, self.proj.weight.dtype())?.silu()?;
        let p = self.proj.forward(&h)?;
        Ok((p.narrow(1, 0, self.dim)?, p.narrow(1, self.dim, self.dim)?))
    }

    fn apply_mod(
        op: &str,
        x: &Tensor,
        c: usize,
        dim: usize,
        gamma: &Tensor,
        beta: &Tensor,
        mod_shape: impl Into<Shape>,
    ) -> Result<Tensor> {
        if !x.dtype().is_float() {
            return Err(Error::Invalid(format!("{op}: input must be floating-point, got {}", x.dtype())));
        }
        if c != dim {
            return Err(Error::Invalid(format!("{op}: input dim {c} != layer dim {dim}")));
        }
        let dt: DType = x.dtype();
        let shape = mod_shape.into();
        let g = match_dtype(gamma, dt)?.reshape(shape.clone())?.add_scalar(1.0)?;
        let b = match_dtype(beta, dt)?.reshape(shape)?;
        Ok(x.mul(&g)?.add(&b)?)
    }

    /// Modulate a 4-D `NCHW` feature map `[B, C, H, W]` at loop step `step`:
    /// `x * (1 + gamma_k.reshape([1, C, 1, 1])) + beta_k.reshape([1, C, 1, 1])`.
    pub fn modulate_4d(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let (_, c, _, _) = x.dims4().map_err(|_| {
            Error::Invalid(format!(
                "LoopedStepModulator::modulate_4d: expected [B, C, H, W], got {:?}",
                x.dims()
            ))
        })?;
        let (gamma, beta) = self.project_step(step)?;
        Self::apply_mod("LoopedStepModulator::modulate_4d", x, c, self.dim, &gamma, &beta, [1, c, 1, 1])
    }

    /// Modulate a 3-D token tensor `[B, T, D]` at loop step `step`:
    /// `x * (1 + gamma_k.reshape([1, 1, D])) + beta_k.reshape([1, 1, D])`.
    pub fn modulate_3d(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        let (_, _, d) = x.dims3().map_err(|_| {
            Error::Invalid(format!(
                "LoopedStepModulator::modulate_3d: expected [B, T, D], got {:?}",
                x.dims()
            ))
        })?;
        let (gamma, beta) = self.project_step(step)?;
        Self::apply_mod("LoopedStepModulator::modulate_3d", x, d, self.dim, &gamma, &beta, [1, 1, d])
    }

    /// Modulate either a 3-D `[B, T, D]` token tensor or a 4-D `[B, C, H, W]` feature map at loop `step`.
    pub fn modulate(&self, x: &Tensor, step: usize) -> Result<Tensor> {
        match x.rank() {
            3 => self.modulate_3d(x, step),
            4 => self.modulate_4d(x, step),
            _ => Err(Error::Invalid(format!(
                "LoopedStepModulator::modulate: expected 3-D [B, T, D] or 4-D [B, C, H, W], got {:?}",
                x.dims()
            ))),
        }
    }

    /// Modulate a 4-D `NCHW` tensor `[B, C, H, W]` with per-sample step indices `steps` (`[B]`).
    pub fn modulate_4d_steps(&self, x: &Tensor, steps: &Tensor) -> Result<Tensor> {
        let (b, c, _, _) = x.dims4().map_err(|_| {
            Error::Invalid(format!(
                "LoopedStepModulator::modulate_4d_steps: expected [B, C, H, W], got {:?}",
                x.dims()
            ))
        })?;
        let (gamma, beta) = self.project_steps(steps)?;
        if gamma.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::modulate_4d_steps: batch mismatch (input {b}, steps {})",
                gamma.dims()[0]
            )));
        }
        Self::apply_mod("LoopedStepModulator::modulate_4d_steps", x, c, self.dim, &gamma, &beta, [b, c, 1, 1])
    }

    /// Modulate a 4-D `NCHW` tensor `[B, C, H, W]` with per-sample step indices `steps` (`[B]`),
    /// explicitly reading back and validating device indices against `0..max_steps`.
    pub fn modulate_4d_steps_checked(&self, x: &Tensor, steps: &Tensor) -> Result<Tensor> {
        let (b, c, _, _) = x.dims4().map_err(|_| {
            Error::Invalid(format!(
                "LoopedStepModulator::modulate_4d_steps_checked: expected [B, C, H, W], got {:?}",
                x.dims()
            ))
        })?;
        let (gamma, beta) = self.project_steps_checked(steps)?;
        if gamma.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::modulate_4d_steps_checked: batch mismatch (input {b}, steps {})",
                gamma.dims()[0]
            )));
        }
        Self::apply_mod(
            "LoopedStepModulator::modulate_4d_steps_checked",
            x,
            c,
            self.dim,
            &gamma,
            &beta,
            [b, c, 1, 1],
        )
    }

    /// Modulate a 3-D token tensor `[B, T, D]` with per-sample step indices `steps` (`[B]`).
    pub fn modulate_3d_steps(&self, x: &Tensor, steps: &Tensor) -> Result<Tensor> {
        let (b, _, d) = x.dims3().map_err(|_| {
            Error::Invalid(format!(
                "LoopedStepModulator::modulate_3d_steps: expected [B, T, D], got {:?}",
                x.dims()
            ))
        })?;
        let (gamma, beta) = self.project_steps(steps)?;
        if gamma.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::modulate_3d_steps: batch mismatch (input {b}, steps {})",
                gamma.dims()[0]
            )));
        }
        Self::apply_mod("LoopedStepModulator::modulate_3d_steps", x, d, self.dim, &gamma, &beta, [b, 1, d])
    }

    /// Modulate a 3-D token tensor `[B, T, D]` with per-sample step indices `steps` (`[B]`),
    /// explicitly reading back and validating device indices against `0..max_steps`.
    pub fn modulate_3d_steps_checked(&self, x: &Tensor, steps: &Tensor) -> Result<Tensor> {
        let (b, _, d) = x.dims3().map_err(|_| {
            Error::Invalid(format!(
                "LoopedStepModulator::modulate_3d_steps_checked: expected [B, T, D], got {:?}",
                x.dims()
            ))
        })?;
        let (gamma, beta) = self.project_steps_checked(steps)?;
        if gamma.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "LoopedStepModulator::modulate_3d_steps_checked: batch mismatch (input {b}, steps {})",
                gamma.dims()[0]
            )));
        }
        Self::apply_mod(
            "LoopedStepModulator::modulate_3d_steps_checked",
            x,
            d,
            self.dim,
            &gamma,
            &beta,
            [b, 1, d],
        )
    }
}

impl Module for LoopedStepModulator {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("step_embed", &self.step_embed);
        f("proj", &self.proj);
    }
}

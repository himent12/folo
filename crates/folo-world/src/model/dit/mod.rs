//! Native Diffusion Transformer (DiT) world model backbone ([`DiTWorldModel`]) and latent-space
//! wrapper ([`LatentDiTWorldModel`]) implementing [`WorldModel`] and [`Module`].
//!
//! Built directly on `folo-nn`'s [`folo_nn::AdaLNZero`], [`folo_nn::RoPE2d`],
//! [`folo_nn::MultiHeadAttention`] (`qk_norm = true`), [`folo_nn::LayerNorm`], [`folo_nn::FiLM`],
//! [`Conv2d`], and [`Linear`] with SwiGLU feed-forward blocks, optional midpoint
//! [`SpatialMemoryCell`] (ConvGRU recurrent spatial memory on the patch grid), and optional
//! token-pooled symlog reward & done heads.
//!
//! Every parameter and precomputed table (`SinusoidalTimeEmbedding::freqs`, `RoPE2d::{cos_h, sin_h,
//! cos_w, sin_w}`) is registered via [`Module`], so moving the model to GPU performs zero host
//! uploads during forward passes, compiles cleanly to `wasm32-unknown-unknown`, and replays under
//! [`folo_gpu::ForwardPlans::run_many`].

pub mod blocks;
pub mod config;

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, LayerNorm, Linear, Module, RoPE2d, checkpoint_module};

use super::blocks::CondEmbed;
use super::memory::SpatialMemoryCell;
use super::{VelocityOutput, WorldModel, match_dtype};
use crate::codec::SpatialCodec;
use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

pub use blocks::{DiTBlock, DiTRewardDoneHead, SwiGluFfn};
use config::validate_attention_score_budget;
pub use config::{DEFAULT_DIT_MLP_RATIO, DiTScale, DiTWorldConfig};

/// Helper module pairing a [`DiTBlock`] and its shared [`RoPE2d`] tables for [`checkpoint_module`]
/// so storage versions of both weights and RoPE buffers are tracked.
struct DiTBlockCheckpointPair {
    block: Arc<DiTBlock>,
    rope: Arc<RoPE2d>,
}

impl Module for DiTBlockCheckpointPair {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("block", self.block.as_ref());
        f("rope", self.rope.as_ref());
    }
}

fn world_to_nn_err(e: WorldError) -> folo_nn::Error {
    match e {
        WorldError::Core(c) => folo_nn::Error::Core(c),
        WorldError::Nn(n) => n,
        other => folo_nn::Error::Invalid(other.to_string()),
    }
}

fn run_dit_block(
    block: &Arc<DiTBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    cond: &Tensor,
    grid_h: usize,
    grid_w: usize,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let pair = DiTBlockCheckpointPair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[x, cond], move |xs| {
            b.forward(&xs[0], &xs[1], r.as_ref(), grid_h, grid_w).map_err(world_to_nn_err)
        })?)
    } else {
        block.forward(x, cond, rope.as_ref(), grid_h, grid_w)
    }
}

/// Rearrange token patches `[B, h_p * w_p, c_z * p * p]` back to `[B, c_z, h_p * p, w_p * p]`.
fn unpatchify(patches: &Tensor, b: usize, c_z: usize, h_p: usize, w_p: usize, p: usize) -> Result<Tensor> {
    if p == 1 {
        return Ok(patches.transpose(1, 2)?.contiguous()?.reshape([b, c_z, h_p, w_p])?);
    }
    let h = h_p * p;
    let w = w_p * p;
    Ok(patches.reshape([b, h_p, w_p, c_z, p, p])?.permute([0, 3, 1, 4, 2, 5])?.reshape([b, c_z, h, w])?)
}

fn validate_scalar_cond(name: &str, t: &Tensor, batch: usize) -> Result<()> {
    match t.dims() {
        [bt] if *bt == batch => Ok(()),
        [bt, 1] if *bt == batch => Ok(()),
        dims => Err(WorldError::Invalid(format!(
            "DiTWorldModel: {name} must have shape [{batch}] or [{batch}, 1], got {dims:?}"
        ))),
    }
}

/// Native Diffusion Transformer (DiT) world model implementing [`WorldModel`] and [`Module`].
///
/// Architecture:
/// - **Patchify stem**: `Conv2d(C_z * (1 + L) -> D, kernel = p, stride = p)` mapping
///   `[B, C_z * (1 + L), H, W] -> [B, N, D]` where `N = (H / p) * (W / p)`.
/// - **Joint conditioning**: [`CondEmbed`] encoding `(t, tau, action_history) -> [B, D]`.
/// - **Transformer stack**: `depth` [`DiTBlock`] layers (zero-init [`folo_nn::AdaLNZero`],
///   non-affine [`LayerNorm`], QK-RMSNorm [`folo_nn::MultiHeadAttention`] with precomputed
///   [`RoPE2d`], and [`SwiGluFfn`]), with optional activation checkpointing via
///   [`checkpoint_module`].
/// - **Optional recurrent spatial memory**: when `config.base.memory_channels > 0`, a ConvGRU
///   [`SpatialMemoryCell`] operates on the `[B, D, H_p, W_p]` patch grid at the midpoint
///   (`depth / 2`) of the transformer stack.
/// - **Final AdaLN + zero-init unpatchify head**: `LayerNorm(affine = false)` -> `FiLM::modulate_3d`
///   -> zero-initialised `Linear(D -> C_z * p * p)` -> unpatchify to `delta [B, C_z, H, W]`.
/// - **Rectified-Flow `x1`-residual parameterization**:
///   `x1_hat = (1 - tau) * c_last + delta`, `velocity = (x1_hat - x_t) / max(1 - t, 0.05)`.
/// - **Optional auxiliary head**: [`DiTRewardDoneHead`] pooling mean + max tokens + `cond` into
///   separate contiguous `reward [B, 1]` and `done_logits [B, 2]` tensors.
pub struct DiTWorldModel {
    config: DiTWorldConfig,
    patch_embed: Conv2d,
    cond_embed: CondEmbed,
    rope2d: Arc<RoPE2d>,
    blocks: Vec<Arc<DiTBlock>>,
    spatial_memory: Option<SpatialMemoryCell>,
    final_norm: LayerNorm,
    final_film: FiLM,
    final_proj: Linear,
    reward_done_head: Option<DiTRewardDoneHead>,
}

impl DiTWorldModel {
    /// Construct and validate a new [`DiTWorldModel`] initialised deterministically from `rng`.
    pub fn new(config: DiTWorldConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let d = config.embed_dim;
        let p = config.patch_size;
        let c_z = config.base.latent_channels;
        let in_channels = config.base.in_channels();

        let patch_embed = Conv2d::try_new(Conv2dConfig::new(in_channels, d, p).stride(p).padding(0), rng)?;
        let cond_embed =
            CondEmbed::new(config.time_dim(), d, config.base.context_len, &config.base.action, rng)?;

        let head_dim = d / config.num_heads;
        let rope2d = Arc::new(RoPE2d::new(head_dim, config.base.max_grid_hw, config.base.max_grid_hw)?);

        let ffn_hidden = config.ffn_hidden_dim();
        let mut blocks = Vec::with_capacity(config.depth);
        for _ in 0..config.depth {
            blocks.push(Arc::new(DiTBlock::new(d, d, config.num_heads, ffn_hidden, rng)?));
        }

        let spatial_memory = if config.base.memory_channels > 0 {
            Some(SpatialMemoryCell::new(d, config.base.memory_channels, rng)?)
        } else {
            None
        };

        let final_norm = LayerNorm::new(d)?.affine(false);
        let final_film = FiLM::new(d, d)?;
        let patch_out_dim = c_z * p * p;
        // Zero-initialise unpatchify projection so initial residual `delta = 0` (`x1_hat = (1 - tau) * c_last`).
        let final_proj = Linear::from_tensors(
            Tensor::zeros([patch_out_dim, d]).requires_grad_(),
            Some(Tensor::zeros([patch_out_dim]).requires_grad_()),
        )?;

        let reward_done_head =
            if config.base.predict_reward_done { Some(DiTRewardDoneHead::new(d, d, rng)?) } else { None };

        Ok(Self {
            config,
            patch_embed,
            cond_embed,
            rope2d,
            blocks,
            spatial_memory,
            final_norm,
            final_film,
            final_proj,
            reward_done_head,
        })
    }

    /// Borrow the full [`DiTWorldConfig`].
    pub fn dit_config(&self) -> &DiTWorldConfig {
        &self.config
    }

    /// Enable or disable activation checkpointing across [`DiTBlock`] layers during training.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.config.base.grad_checkpoint = on;
    }

    /// Create a new independent [`DiTWorldModel`] with the same config, device, and dtype as `self`,
    /// freshly initialised from `seed` (useful for EMA shadow allocation before copying tensors).
    pub fn clone_structure(&self, seed: u64) -> Result<Self> {
        let mut copy = Self::new(self.config.clone(), &mut Rng::seed(seed))?;
        let dev = self.device();
        let dt = self.weight_dtype();
        if dt != DType::F32 {
            copy.to_dtype(dt)?;
        }
        if !dev.is_cpu() {
            copy.to_device(dev)?;
        }
        Ok(copy)
    }
}

impl Module for DiTWorldModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("patch_embed", &self.patch_embed);
        f("cond_embed", &self.cond_embed);
        f("rope2d", self.rope2d.as_ref());
        for (i, blk) in self.blocks.iter().enumerate() {
            f(&format!("blocks.{i}"), blk.as_ref());
        }
        if let Some(mem) = &self.spatial_memory {
            f("spatial_memory", mem);
        }
        f("final_norm", &self.final_norm);
        f("final_film", &self.final_film);
        f("final_proj", &self.final_proj);
        if let Some(head) = &self.reward_done_head {
            f("reward_done_head", head);
        }
    }
}

impl WorldModel for DiTWorldModel {
    fn config(&self) -> &WorldModelConfig {
        &self.config.base
    }

    fn supports_action_history(&self) -> bool {
        true
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        if self.config.base.memory_channels == 0 {
            None
        } else {
            let p = self.config.patch_size;
            let [h, w] = latent_hw;
            if h < p
                || w < p
                || !h.is_multiple_of(p)
                || !w.is_multiple_of(p)
                || (h / p) > self.rope2d.max_h()
                || (w / p) > self.rope2d.max_w()
            {
                // Signal invalid operating grid with a zero spatial extent so `RolloutEngine` /
                // `BatchedRolloutEngine` reject mismatched resets early while distinguishing stateful
                // (`Some`) from stateless (`None`) models.
                return Some([batch, self.config.base.memory_channels, 0, 0]);
            }
            Some([batch, self.config.base.memory_channels, h / p, w / p])
        }
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        self.predict_velocity_with_memory(x_t, context, t, tau, action, None)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        let c_z = self.config.base.latent_channels;
        let p = self.config.patch_size;
        let d = self.config.embed_dim;

        let (b, cx, h, w) = x_t.dims4().map_err(|_| {
            WorldError::Invalid(format!("DiTWorldModel: x_t must be [B, {c_z}, H, W], got {:?}", x_t.dims()))
        })?;
        if cx != c_z {
            return Err(WorldError::Invalid(format!(
                "DiTWorldModel: x_t must have {c_z} channels, got {cx}"
            )));
        }
        if h < p || w < p || !h.is_multiple_of(p) || !w.is_multiple_of(p) {
            return Err(WorldError::Invalid(format!(
                "DiTWorldModel: spatial size {h}x{w} must be >= patch_size ({p}) and divisible by {p}"
            )));
        }
        let (h_p, w_p) = (h / p, w / p);
        if h_p > self.rope2d.max_h() || w_p > self.rope2d.max_w() {
            return Err(WorldError::Invalid(format!(
                "DiTWorldModel: patch grid {h_p}x{w_p} exceeds precomputed RoPE2d max {}x{}",
                self.rope2d.max_h(),
                self.rope2d.max_w()
            )));
        }
        let n_tokens = h_p
            .checked_mul(w_p)
            .ok_or_else(|| WorldError::Invalid("DiTWorldModel: token count overflows usize".into()))?;
        validate_attention_score_budget(b, self.config.num_heads, n_tokens)?;
        let expected_cc = self.config.base.context_channels();
        let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "DiTWorldModel: context must be [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if (bc, cc, hc, wc) != (b, expected_cc, h, w) {
            return Err(WorldError::Invalid(format!(
                "DiTWorldModel: context shape [{bc}, {cc}, {hc}, {wc}] does not match expected [{b}, {expected_cc}, {h}, {w}]"
            )));
        }
        validate_scalar_cond("t", t, b)?;
        validate_scalar_cond("tau", tau, b)?;
        if self.spatial_memory.is_none() && memory.is_some() {
            return Err(WorldError::Invalid(
                "DiTWorldModel: received memory tensor for stateless model (memory_channels = 0)".into(),
            ));
        }

        let ckpt = self.config.base.grad_checkpoint;
        let cond = self.cond_embed.forward(t, tau, action, b)?;

        // Patchify `[B, C_z * (1 + L), H, W] -> [B, D, H_p, W_p] -> [B, N, D]`.
        let ctx_cast = match_dtype(context, x_t.dtype())?;
        let inp = Tensor::cat(&[x_t.clone(), ctx_cast], 1)?;
        let grid = self.patch_embed.forward(&inp)?;
        let mut tokens = grid.reshape([b, d, n_tokens])?.transpose(1, 2)?.contiguous()?;

        let mid_idx = self.blocks.len().div_ceil(2);
        for blk in &self.blocks[..mid_idx] {
            tokens = run_dit_block(blk, &self.rope2d, &tokens, &cond, h_p, w_p, ckpt)?;
        }

        let memory_out = match &self.spatial_memory {
            Some(cell) => {
                let expected = [b, self.config.base.memory_channels, h_p, w_p];
                let h_in = match memory {
                    Some(h_prev) => {
                        if h_prev.dims() != expected {
                            return Err(WorldError::Invalid(format!(
                                "DiTWorldModel: memory shape {:?} does not match expected {expected:?}",
                                h_prev.dims()
                            )));
                        }
                        if h_prev.device() != tokens.device() {
                            return Err(WorldError::Invalid(format!(
                                "DiTWorldModel: memory device {:?} does not match model device {:?}",
                                h_prev.device(),
                                tokens.device()
                            )));
                        }
                        h_prev.clone()
                    }
                    None => Tensor::zeros_with(expected, tokens.dtype(), tokens.device())?,
                };
                let feat_grid = tokens.transpose(1, 2)?.contiguous()?.reshape([b, d, h_p, w_p])?;
                let (fused, h_next) = cell.forward(&feat_grid, &h_in)?;
                tokens = fused.reshape([b, d, n_tokens])?.transpose(1, 2)?.contiguous()?;
                Some(h_next)
            }
            None => None,
        };

        for blk in &self.blocks[mid_idx..] {
            tokens = run_dit_block(blk, &self.rope2d, &tokens, &cond, h_p, w_p, ckpt)?;
        }

        // Final AdaLN + optional reward/done head + zero-init unpatchify projection.
        let (final_scale, final_shift) = self.final_film.project(&cond)?;
        let h_final = self.final_norm.forward_adaln(&tokens, Some(&final_scale), Some(&final_shift))?;
        let (reward, done_logits) = match &self.reward_done_head {
            Some(head) => {
                let (r, d_out) = head.forward(&h_final, &cond)?;
                (Some(r), Some(d_out))
            }
            None => (None, None),
        };
        let patches = self.final_proj.forward(&h_final)?;
        let delta = unpatchify(&patches, b, c_z, h_p, w_p, p)?;

        // Rectified-Flow x1-residual parameterization (matching `FlowWorldModel`):
        //   x1_hat = (1 - tau) * c_last + delta,   v = (x1_hat - x_t) / max(1 - t, 0.05)
        let out_dt = delta.dtype();
        let c_last = context.narrow(1, c_z * (self.config.base.context_len - 1), c_z)?;
        let c_last = match_dtype(&c_last, out_dt)?;
        let x_t_c = match_dtype(x_t, out_dt)?;
        let keep_ctx = match_dtype(&tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
        let x1_hat = c_last.mul(&keep_ctx)?.add(&delta)?;
        let denom = match_dtype(&t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
        let velocity = x1_hat.sub(&x_t_c)?.div(&denom)?;
        Ok(VelocityOutput { velocity, reward, done_logits, memory_out })
    }
}

/// Latent-space Diffusion Transformer world model pairing a [`DiTWorldModel`] operating on
/// `[B, C_z, H / s, W / s]` latents with an owned [`WorldVae`] [`SpatialCodec`] decoding predicted
/// latents back to `[B, 3, H, W]` RGB frames.
pub struct LatentDiTWorldModel {
    dit: DiTWorldModel,
    vae: WorldVae,
}

impl LatentDiTWorldModel {
    /// Pair a validated latent-space [`DiTWorldModel`] (`config.base.latent_space == true`) with an
    /// owned compatible [`WorldVae`].
    pub fn new(dit: DiTWorldModel, vae: WorldVae) -> Result<Self> {
        let dcfg = dit.dit_config();
        let fcfg = &dcfg.base;
        let vcfg = vae.config();
        if !fcfg.latent_space {
            return Err(WorldError::Invalid(
                "LatentDiTWorldModel: DiTWorldModel config must have latent_space = true (use with_latent_channels or with_latent_space(true))".into(),
            ));
        }
        if fcfg.latent_channels != vcfg.latent_channels {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: DiTWorldModel latent_channels ({}) != WorldVae latent_channels ({})",
                fcfg.latent_channels, vcfg.latent_channels
            )));
        }
        let ds = vae.spatial_downsample();
        let [w, h] = fcfg.image_size;
        if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
            )));
        }
        let (lw, lh) = ((w as usize) / ds, (h as usize) / ds);
        let p = dcfg.patch_size;
        if lw < p || lh < p || !lw.is_multiple_of(p) || !lh.is_multiple_of(p) {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= patch_size ({p}) and divisible by {p}"
            )));
        }
        if (lw / p) > dit.rope2d.max_w() || (lh / p) > dit.rope2d.max_h() {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: latent patch grid {}x{} exceeds precomputed RoPE2d max {}x{}",
                lh / p,
                lw / p,
                dit.rope2d.max_h(),
                dit.rope2d.max_w()
            )));
        }
        let latent_tokens = (lh / p)
            .checked_mul(lw / p)
            .ok_or_else(|| WorldError::Invalid("LatentDiTWorldModel: token count overflows usize".into()))?;
        validate_attention_score_budget(1, dcfg.num_heads, latent_tokens)?;
        if dit.device() != vae.device() {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: DiTWorldModel device ({:?}) != WorldVae device ({:?})",
                dit.device(),
                vae.device()
            )));
        }
        if dit.weight_dtype() != vae.weight_dtype() {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: DiTWorldModel dtype ({}) != WorldVae dtype ({})",
                dit.weight_dtype(),
                vae.weight_dtype()
            )));
        }
        Ok(Self { dit, vae })
    }

    /// Borrow the underlying latent-space [`DiTWorldModel`].
    pub fn dit(&self) -> &DiTWorldModel {
        &self.dit
    }

    /// Borrow the underlying [`WorldVae`] spatial codec.
    pub fn vae(&self) -> &WorldVae {
        &self.vae
    }

    /// Consume `self` and return `(dit, vae)`.
    pub fn into_parts(self) -> (DiTWorldModel, WorldVae) {
        (self.dit, self.vae)
    }
}

impl Module for LatentDiTWorldModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("dit", &self.dit);
        f("vae", &self.vae);
    }
}

impl WorldModel for LatentDiTWorldModel {
    fn config(&self) -> &WorldModelConfig {
        self.dit.config()
    }

    fn codec(&self) -> &dyn SpatialCodec {
        &self.vae
    }

    fn supports_action_history(&self) -> bool {
        self.dit.supports_action_history()
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.dit.memory_shape(batch, latent_hw)
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        self.dit.predict_velocity(x_t, context, t, tau, action)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        self.dit.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }
}

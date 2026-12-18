//! Native Diffusion Transformer (DiT) world model backbone ([`DiTWorldModel`]) and latent-space
//! wrapper ([`LatentDiTWorldModel`]) implementing [`WorldModel`] and [`Module`].
//!
//! Built directly on `folo-nn`'s [`folo_nn::AdaLNZero`], [`folo_nn::RoPE2d`],
//! [`folo_nn::MultiHeadAttention`] (`qk_norm = true`), [`folo_nn::LayerNorm`], [`folo_nn::FiLM`],
//! [`Conv2d`], and [`Linear`] with SwiGLU feed-forward blocks, optional midpoint recurrent memory
//! ([`crate::SpatialMemoryCell`] ConvGRU or [`crate::DeltaMemoryCell`] DeltaNet), and optional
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
use folo_nn::{
    Conv2d, Conv2dConfig, FiLM, Forward, LayerNorm, Linear, LoopedStepModulator, ManifoldHyperConnect,
    Module, RoPE2d, checkpoint_module,
};

use super::blocks::CondEmbed;
use super::{
    BlockRopePair, BottleneckMemory, VelocityOutput, VelocityRequest, WorldModel, impl_latent_world_model,
    match_dtype, prepare_spatial_memory_input, validate_latent_vae_pair, validate_xt_and_context,
    world_to_nn_err, zero_linear,
};
use crate::codec::move_module_to;
use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

pub use blocks::{DiTAttention, DiTBlock, DiTRewardDoneHead, SwiGluFfn};
use config::validate_attention_score_budget;
pub use config::{DEFAULT_DIT_MLP_RATIO, DiTScale, DiTWorldConfig};

fn run_dit_block(
    block: &Arc<DiTBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    cond: &Tensor,
    [grid_h, grid_w]: [usize; 2],
    ckpt: bool,
    req: &mut VelocityRequest<'_>,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let pair = BlockRopePair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[x, cond], move |xs| {
            b.forward(&xs[0], &xs[1], r.as_ref(), grid_h, grid_w).map_err(world_to_nn_err)
        })?)
    } else {
        block.forward_projected(x, req.norm(&block.adaln, cond)?, rope, grid_h, grid_w)
    }
}

fn run_dit_block_streams(
    block: &Arc<DiTBlock>,
    rope: &Arc<RoPE2d>,
    streams: &Tensor,
    cond: &Tensor,
    [grid_h, grid_w]: [usize; 2],
    ckpt: bool,
    req: &mut VelocityRequest<'_>,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let pair = BlockRopePair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[streams, cond], move |xs| {
            b.forward_streams(&xs[0], &xs[1], r.as_ref(), grid_h, grid_w).map_err(world_to_nn_err)
        })?)
    } else {
        block.forward_streams_projected(streams, req.norm(&block.adaln, cond)?, rope, grid_h, grid_w)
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
/// - **Optional recurrent spatial memory**: when `config.base.memory_channels > 0`, a
///   [`crate::SpatialMemoryCell`] (ConvGRU) or [`crate::DeltaMemoryCell`] (DeltaNet) operates on
///   the `[B, D, H_p, W_p]` patch grid at the midpoint (`depth / 2`) of the transformer stack.
/// - **Final AdaLN + zero-init unpatchify head**: `LayerNorm(affine = false)` -> `FiLM::modulate_3d`
///   -> zero-initialised `Linear(D -> C_z * p * p)` -> unpatchify to `delta [B, C_z, H, W]`.
/// - **Rectified-Flow `x1`-residual parameterization**:
///   `x1_hat = (1 - tau) * c_last + delta`, `velocity = (x1_hat - x_t) / max(1 - t, 0.05)`.
/// - **Optional auxiliary head**: [`DiTRewardDoneHead`] pooling mean + max tokens + `cond` into
///   separate contiguous `reward [B, 1]` and `done_logits [B, 2]` tensors.
pub struct DiTWorldModel {
    config: DiTWorldConfig,
    patch_embed: Conv2d,
    pub(super) cond_embed: CondEmbed,
    rope2d: Arc<RoPE2d>,
    loop_mod: Option<LoopedStepModulator>,
    blocks: Vec<Arc<DiTBlock>>,
    spatial_memory: Option<BottleneckMemory>,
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
        let rope_head_dim = if config.diff_attn { head_dim / 2 } else { head_dim };
        let rope2d = Arc::new(RoPE2d::new(rope_head_dim, config.base.max_grid_hw, config.base.max_grid_hw)?);

        let loop_mod = if config.loop_steps > 1 {
            Some(LoopedStepModulator::new(config.loop_steps, config.time_dim(), d, rng)?)
        } else {
            None
        };

        let ffn_hidden = config.ffn_hidden_dim();
        let mut blocks = Vec::with_capacity(config.depth);
        for layer_idx in 0..config.depth {
            blocks.push(Arc::new(DiTBlock::new_configured(
                d,
                d,
                config.num_heads,
                ffn_hidden,
                config.diff_attn,
                config.mhc_streams,
                layer_idx,
                rng,
            )?));
        }

        let spatial_memory = if config.base.memory_channels > 0 {
            Some(BottleneckMemory::new(config.base.memory_kind, d, config.base.memory_channels, rng)?)
        } else {
            None
        };

        let final_norm = LayerNorm::new(d)?.affine(false);
        let final_film = FiLM::new(d, d)?;
        // Zero-initialise unpatchify projection so initial residual `delta = 0` (`x1_hat = (1 - tau) * c_last`).
        let final_proj = zero_linear(d, c_z * p * p)?;

        let reward_done_head =
            if config.base.predict_reward_done { Some(DiTRewardDoneHead::new(d, d, rng)?) } else { None };

        Ok(Self {
            config,
            patch_embed,
            cond_embed,
            rope2d,
            loop_mod,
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
        move_module_to(&mut copy, self.weight_dtype(), self.device())?;
        Ok(copy)
    }
}

impl Module for DiTWorldModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("patch_embed", &self.patch_embed);
        f("cond_embed", &self.cond_embed);
        f("rope2d", self.rope2d.as_ref());
        if let Some(lm) = &self.loop_mod {
            f("loop_mod", lm);
        }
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
        let cell = self.spatial_memory.as_ref()?;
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
        Some(cell.state_shape(batch, h / p, w / p))
    }

    fn memory_dtype(&self, default_dtype: DType) -> DType {
        self.spatial_memory.as_ref().map_or(default_dtype, |cell| cell.init_dtype(default_dtype))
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
        self.forward_velocity(VelocityRequest::single(x_t, context, t, tau, action, memory))
    }

    fn native_sampler(&self) -> Option<super::NativeSampler<'_>> {
        Some(super::NativeSampler::Dit(self))
    }
}

impl DiTWorldModel {
    pub(super) fn forward_velocity(&self, mut req: VelocityRequest<'_>) -> Result<VelocityOutput> {
        let VelocityRequest { x_t, context, memory, t, tau, .. } = req;
        let c_z = self.config.base.latent_channels;
        let p = self.config.patch_size;
        let d = self.config.embed_dim;

        let (b, h, w) = validate_xt_and_context(
            x_t,
            context,
            c_z,
            self.config.base.context_channels(),
            p,
            format_args!("patch_size ({p})"),
            self.spatial_memory.is_none() && memory.is_some(),
            "DiTWorldModel",
        )?;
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
        let attn_heads =
            if self.config.diff_attn { self.config.num_heads * 2 } else { self.config.num_heads };
        validate_attention_score_budget(if req.paired() { 2 } else { b }, attn_heads, n_tokens)?;
        validate_scalar_cond("t", t, b)?;
        validate_scalar_cond("tau", tau, b)?;

        let ckpt = self.config.base.grad_checkpoint;
        let cond = req.condition(&self.cond_embed, b)?;

        // Patchify `[B, C_z * (1 + L), H, W] -> [B, D, H_p, W_p] -> [B, N, D]`.
        let mut tokens = req.stem(&self.patch_embed, |grid| {
            Ok(grid.reshape([b, d, n_tokens])?.transpose(1, 2)?.contiguous()?)
        })?;
        let lanes = tokens.dims()[0];

        let mid_idx = self.blocks.len().div_ceil(2);
        let mut memory_out = None;
        if self.config.mhc_streams >= 2 {
            let s = self.config.mhc_streams;
            let mut streams = ManifoldHyperConnect::expand_streams(&tokens, s)?;
            for loop_step in 0..self.config.loop_steps {
                if let Some(lm) = &self.loop_mod {
                    streams = lm
                        .modulate_3d(&streams.reshape([lanes * s, n_tokens, d])?, loop_step)?
                        .reshape([lanes, s, n_tokens, d])?;
                }
                for blk in &self.blocks[..mid_idx] {
                    streams = run_dit_block_streams(
                        blk,
                        &self.rope2d,
                        &streams,
                        &cond,
                        [h_p, w_p],
                        ckpt,
                        &mut req,
                    )?;
                }
                if loop_step == 0
                    && let Some(cell) = &self.spatial_memory
                {
                    let mean_tok = ManifoldHyperConnect::collapse_streams(&streams)?;
                    let h_in = prepare_spatial_memory_input(
                        memory,
                        cell.state_shape(b, h_p, w_p),
                        cell.init_dtype(mean_tok.dtype()),
                        mean_tok.device(),
                        "DiTWorldModel",
                    )?;
                    let feat_grid = mean_tok.transpose(1, 2)?.contiguous()?.reshape([lanes, d, h_p, w_p])?;
                    let (fused, h_next) = req.memory_step(cell, &feat_grid, &h_in)?;
                    let fused_tok = fused.reshape([lanes, d, n_tokens])?.transpose(1, 2)?.contiguous()?;
                    let delta = match_dtype(&fused_tok, streams.dtype())?
                        .sub(&match_dtype(&mean_tok, streams.dtype())?)?;
                    streams = streams.add(&delta.unsqueeze(1)?)?;
                    memory_out = Some(h_next);
                }
                for blk in &self.blocks[mid_idx..] {
                    streams = run_dit_block_streams(
                        blk,
                        &self.rope2d,
                        &streams,
                        &cond,
                        [h_p, w_p],
                        ckpt,
                        &mut req,
                    )?;
                }
            }
            tokens = ManifoldHyperConnect::collapse_streams(&streams)?;
        } else {
            for loop_step in 0..self.config.loop_steps {
                if let Some(lm) = &self.loop_mod {
                    tokens = lm.modulate_3d(&tokens, loop_step)?;
                }
                for blk in &self.blocks[..mid_idx] {
                    tokens = run_dit_block(blk, &self.rope2d, &tokens, &cond, [h_p, w_p], ckpt, &mut req)?;
                }
                if loop_step == 0
                    && let Some(cell) = &self.spatial_memory
                {
                    let h_in = prepare_spatial_memory_input(
                        memory,
                        cell.state_shape(b, h_p, w_p),
                        cell.init_dtype(tokens.dtype()),
                        tokens.device(),
                        "DiTWorldModel",
                    )?;
                    let feat_grid = tokens.transpose(1, 2)?.contiguous()?.reshape([lanes, d, h_p, w_p])?;
                    let (fused, h_next) = req.memory_step(cell, &feat_grid, &h_in)?;
                    tokens = fused.reshape([lanes, d, n_tokens])?.transpose(1, 2)?.contiguous()?;
                    memory_out = Some(h_next);
                }
                for blk in &self.blocks[mid_idx..] {
                    tokens = run_dit_block(blk, &self.rope2d, &tokens, &cond, [h_p, w_p], ckpt, &mut req)?;
                }
            }
        }

        // Final AdaLN + optional reward/done head + zero-init unpatchify projection.
        let (final_scale, final_shift) = req.film(&self.final_film, &cond)?;
        let h_final = self.final_norm.forward_adaln(&tokens, Some(&final_scale), Some(&final_shift))?;
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| req.need_heads) {
            Some(head) => {
                req.heads(|start| head.forward(&h_final.narrow(0, start, b)?, &cond.narrow(0, start, b)?))?
            }
            None => (None, None),
        };
        let patches = self.final_proj.forward(&h_final)?;
        let delta = unpatchify(&patches, lanes, c_z, h_p, w_p, p)?;
        let velocity = req.velocity(&delta, self.config.base.context_len)?;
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
        let (lw, lh) = validate_latent_vae_pair(
            &dcfg.base,
            dit.device(),
            dit.weight_dtype(),
            &vae,
            "LatentDiTWorldModel",
            "DiTWorldModel",
        )?;
        let p = dcfg.patch_size;
        if lw < p || lh < p || !lw.is_multiple_of(p) || !lh.is_multiple_of(p) {
            return Err(WorldError::Invalid(format!(
                "LatentDiTWorldModel: latent spatial size {lw}x{lh} must be >= patch_size ({p}) and divisible by {p}"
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
        let attn_heads = if dcfg.diff_attn { dcfg.num_heads * 2 } else { dcfg.num_heads };
        validate_attention_score_budget(1, attn_heads, latent_tokens)?;
        Ok(Self { dit, vae })
    }

    /// Borrow the underlying latent-space [`DiTWorldModel`].
    pub fn dit(&self) -> &DiTWorldModel {
        &self.dit
    }
}

impl_latent_world_model!(LatentDiTWorldModel, dit, "dit", DiTWorldModel);
